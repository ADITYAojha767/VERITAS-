"""FastAPI + WebSocket real-time voice authentication backend for VERITAS."""

from __future__ import annotations

import asyncio
import base64
import gc
import math
import os
import sys
import tempfile
import uuid
from pathlib import Path
from typing import Any, Literal

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
from fastapi import FastAPI, Header, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.exceptions import HTTPException as StarletteHTTPException

from backend.pattern_memory import PatternMemoryStore, extract_acoustic_fingerprint
from backend.report_pdf import build_forensic_pdf_bytes
from backend.security import (
    EphemeralSandboxManager,
    PathSecurityError,
    SecurityConfig,
    SlidingWindowRateLimiter,
    UploadValidationError,
    check_pcm_duration_bytes,
    decode_base64_audio_bytes,
    mask_error_detail,
    resolve_sandboxed_path,
    sanitize_display_text,
    sanitize_filename,
    sniff_audio_format,
    validate_and_decode_container,
)

from ml.challenge import ChallengeManager, decode_audio_payload
from ml.explain import ExplainabilityEngine
from ml.extract_features import (
    DEFAULT_WINDOW_SEC,
    TARGET_SAMPLE_RATE,
    load_audio,
    slice_sliding_windows,
)
from ml.inference import (
    DEFAULT_ARTIFACTS_DIR,
    DEFAULT_THRESHOLD,
    SILENCE_RMS_THRESHOLD,
    VeritasDetector,
    _sigmoid_neg_llr,
    load_calibration_config,
)
from ml.prosody import ProsodyTracker

SAMPLES_DIR = PROJECT_ROOT / "samples"
FRONTEND_DIR = PROJECT_ROOT / "frontend"

# Section 5 & evaluation-aligned parameters
STREAM_HOP_SEC = 0.5
EVAL_HOP_SEC = 1.0
EMA_WINDOW = 3
EMA_ALPHA = 2.0 / (EMA_WINDOW + 1.0)
TRIM_FRACTION = 0.20
WEIGHT_LAYER1 = 0.65
WEIGHT_LAYER2 = 0.15
WEIGHT_LAYER3 = 0.20
TANDEM_L1_REJECT_THRESHOLD = 0.88
TANDEM_CONSECUTIVE_MIN = 0.78
TANDEM_CONSECUTIVE_WINDOWS = 2
CALIBRATED_GENUINE_MARGIN = 0.125


def compute_calibrated_genuine_max(spoof_threshold: float) -> float:
    """Derive genuine/borderline upper cutoff cleanly from calibrated_threshold (e.g. 0.512 -> 0.387)."""
    return round(max(0.30, float(spoof_threshold) - CALIBRATED_GENUINE_MARGIN), 3)


def _resolve_default_band_cutoffs() -> tuple[float, float]:
    """Derive default verdict bands from calibration.json instead of a hardcoded 0.35 cap."""
    cal_path = DEFAULT_ARTIFACTS_DIR / "calibration.json"
    spoof_max = float(DEFAULT_THRESHOLD)
    if cal_path.is_file():
        try:
            spoof_max = float(load_calibration_config(cal_path)["calibrated_threshold"])
        except Exception:
            spoof_max = float(DEFAULT_THRESHOLD)
    return compute_calibrated_genuine_max(spoof_max), spoof_max


BAND_GENUINE_MAX, BAND_SUSPICIOUS_MAX = _resolve_default_band_cutoffs()


class ChallengeIssueRequest(BaseModel):
    ttl_seconds: int = Field(default=120, ge=15, le=600)


class ChallengeVerifyRequest(BaseModel):
    challenge_id: str
    audio_b64: str | None = None
    sample_rate: int = Field(default=TARGET_SAMPLE_RATE, ge=8000, le=96000)
    telephony: bool = False
    transcript_hint: str | None = None


class FileAnalyzeDecodeRequest(BaseModel):
    filename: str
    audio_b64: str


class ClipScoreRequest(BaseModel):
    audio_b64: str
    filename: str | None = None
    sample_rate: int = Field(default=TARGET_SAMPLE_RATE, ge=8000, le=96000)
    telephony: bool = False
    max_windows: int = Field(default=120, ge=1, le=160)
    hop_sec: float | None = Field(default=None, ge=0.25, le=2.0)
    include_details: bool = False


class VerdictFeedbackRequest(BaseModel):
    analysis_id: str = Field(..., min_length=4, max_length=64)
    accurate: bool
    actual_label: Literal["real", "spoof"] | None = None
    tag: str | None = Field(default=None, max_length=48)
    notes: str | None = Field(default=None, max_length=160)
    consent: bool = False
    reviewer_token: str | None = Field(default=None, max_length=128)
    acoustic_summary: dict[str, Any] | None = None


class SessionLLRAggregator:
    """Maintains active-speech LLR history for 20% trimmed mean, 3-window EMA, and tightened tandem gating."""

    def __init__(self, ema_alpha: float = EMA_ALPHA, trim_fraction: float = TRIM_FRACTION):
        self.ema_alpha = float(ema_alpha)
        self.trim_fraction = float(trim_fraction)
        self.active_llrs: list[float] = []
        self.ema_llr: float | None = None
        self.consecutive_high_windows: int = 0
        self.high_windows: int = 0
        self.tandem_event_seen: bool = False
        self.tandem_peak_p: float = 0.0
        self.tandem_triggered: bool = False

    def reset(self) -> None:
        self.active_llrs.clear()
        self.ema_llr = None
        self.consecutive_high_windows = 0
        self.high_windows = 0
        self.tandem_event_seen = False
        self.tandem_peak_p = 0.0
        self.tandem_triggered = False

    def update(
        self,
        llr: float,
        raw_p_spoof: float | None = None,
        single_threshold: float = TANDEM_L1_REJECT_THRESHOLD,
        consecutive_threshold: float = TANDEM_CONSECUTIVE_MIN,
        consecutive_required: int = TANDEM_CONSECUTIVE_WINDOWS,
        genuine_max: float = BAND_GENUINE_MAX,
        spoof_threshold: float = BAND_SUSPICIOUS_MAX,
    ) -> dict[str, Any]:
        self.active_llrs.append(float(llr))
        n = len(self.active_llrs)

        p_val = float(raw_p_spoof) if raw_p_spoof is not None else _sigmoid_neg_llr(float(llr))
        if p_val >= consecutive_threshold or p_val >= single_threshold:
            self.high_windows += 1
        if p_val >= consecutive_threshold:
            self.consecutive_high_windows += 1
        else:
            self.consecutive_high_windows = 0
        if p_val >= single_threshold or self.consecutive_high_windows >= consecutive_required:
            self.tandem_event_seen = True
            self.tandem_peak_p = max(self.tandem_peak_p, p_val)

        if self.ema_llr is None:
            self.ema_llr = float(llr)
        else:
            self.ema_llr = self.ema_alpha * float(llr) + (1.0 - self.ema_alpha) * self.ema_llr

        if n >= 3:
            sorted_llrs = sorted(self.active_llrs)
            k = int(math.floor(self.trim_fraction * n))
            if k > 0 and 2 * k < n:
                trimmed = sorted_llrs[k : n - k]
            elif n >= 5:
                trimmed = sorted_llrs[1 : n - 1]
            else:
                trimmed = sorted_llrs
            trimmed_mean_llr = float(sum(trimmed) / len(trimmed))
        else:
            trimmed_mean_llr = float(sum(self.active_llrs) / n)

        trimmed_p_spoof = _sigmoid_neg_llr(trimmed_mean_llr)
        ema_p_spoof = _sigmoid_neg_llr(self.ema_llr)

        # In short sessions (<5 windows), an active tandem hit triggers immediately;
        # in longer sessions, require corroboration so isolated transient bursts don't override genuinely low trimmed LLR.
        corroborated = (
            n < 5
            or trimmed_p_spoof >= genuine_max
            or ema_p_spoof >= spoof_threshold
            or (self.high_windows / n) >= 0.25
        )
        self.tandem_triggered = bool((self.tandem_event_seen and corroborated) or trimmed_p_spoof >= single_threshold)

        return {
            "active_windows": n,
            "trimmed_mean_llr": round(trimmed_mean_llr, 4),
            "ema_llr": round(self.ema_llr, 4),
            "trimmed_p_spoof": round(trimmed_p_spoof, 4),
            "ema_p_spoof": round(ema_p_spoof, 4),
            "consecutive_high_windows": self.consecutive_high_windows,
            "high_windows": self.high_windows,
            "tandem_event_seen": self.tandem_event_seen,
            "tandem_peak_p": round(self.tandem_peak_p, 4),
            "tandem_triggered": self.tandem_triggered,
        }


def classify_verdict_band(
    risk_score: float,
    genuine_max: float = BAND_GENUINE_MAX,
    suspicious_max: float = BAND_SUSPICIOUS_MAX,
) -> tuple[str, str]:
    """Map risk_score to three-tier bands (<genuine_max Genuine, genuine_max..suspicious_max Suspicious, >suspicious_max Spoof)."""
    if risk_score < genuine_max:
        return "trusted", "GENUINE"
    if risk_score <= suspicious_max:
        return "elevated_risk", "SUSPICIOUS"
    return "high_risk", "SYNTHETIC_SPOOF"


def _combine_risk_layers(
    acoustic_risk: float,
    prosody_risk: float,
    challenge_risk: float | None = None,
    raw_l1_p_spoof: float | None = None,
    spoof_threshold: float = BAND_SUSPICIOUS_MAX,
    tandem_threshold: float = TANDEM_L1_REJECT_THRESHOLD,
) -> tuple[float, str, str, bool]:
    """Fuse Layer 1 (0.65), Layer 2 (0.15), and optional Layer 3 (0.20) with tandem gating."""
    l1_check = raw_l1_p_spoof if raw_l1_p_spoof is not None else acoustic_risk
    tandem_rejected = bool(l1_check > tandem_threshold)

    if challenge_risk is None:
        denom = WEIGHT_LAYER1 + WEIGHT_LAYER2
        combined = (WEIGHT_LAYER1 * acoustic_risk + WEIGHT_LAYER2 * prosody_risk) / denom
    else:
        combined = (
            WEIGHT_LAYER1 * acoustic_risk
            + WEIGHT_LAYER2 * prosody_risk
            + WEIGHT_LAYER3 * challenge_risk
        )

    combined = float(np.clip(combined, 0.0, 1.0))
    if tandem_rejected:
        combined = max(combined, float(l1_check))
        return round(combined, 4), "high_risk", "SYNTHETIC_SPOOF", True

    genuine_max = compute_calibrated_genuine_max(spoof_threshold)
    status, verdict = classify_verdict_band(combined, genuine_max=genuine_max, suspicious_max=spoof_threshold)
    return round(combined, 4), status, verdict, False


def create_app(
    artifacts_dir: str | Path = DEFAULT_ARTIFACTS_DIR,
    security_config: SecurityConfig | None = None,
    pattern_store: PatternMemoryStore | None = None,
) -> FastAPI:
    app = FastAPI(
        title="VERITAS — Vocal Entropy & Real-time Inference Toolkit for Audio Security",
        version="0.3.0",
    )
    sec_cfg = security_config or SecurityConfig.from_env()
    sandbox = EphemeralSandboxManager(sec_cfg.runtime_dir, ttl_seconds=sec_cfg.temp_ttl_seconds)
    rate_limiter = SlidingWindowRateLimiter()
    memory_store = pattern_store or PatternMemoryStore.from_env()

    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(sec_cfg.allowed_origins),
        allow_credentials=False,
        allow_methods=["GET", "HEAD", "POST", "OPTIONS"],
        allow_headers=["Content-Type", "X-Reviewer-Token"],
    )

    @app.middleware("http")
    async def security_headers_middleware(request: Request, call_next: Any) -> Response:
        content_len_hdr = request.headers.get("content-length")
        if content_len_hdr and request.method in {"POST", "PUT", "PATCH"}:
            try:
                content_len = int(content_len_hdr)
            except ValueError:
                return JSONResponse(status_code=400, content={"detail": "Invalid Content-Length header."})
            # Allow headroom for base64 JSON wrappers (~1.4x) while blocking giant pre-parse bodies
            max_http_body = int(sec_cfg.max_upload_bytes * 1.6) + 524288
            if content_len > max_http_body:
                return JSONResponse(status_code=413, content={"detail": "Request payload exceeds upload limit."})

        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        response.headers.setdefault("Permissions-Policy", "camera=(), geolocation=(), microphone=(self)")
        response.headers.setdefault(
            "Content-Security-Policy",
            "default-src 'self'; "
            "script-src 'self' 'unsafe-inline' https://unpkg.com; "
            "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; "
            "font-src 'self' https://fonts.gstatic.com data:; "
            "img-src 'self' data: blob:; "
            "media-src 'self' blob: data:; "
            "connect-src 'self' blob: ws: wss:; "
            "object-src 'none'; "
            "frame-ancestors 'none'; "
            "base-uri 'self'",
        )
        return response

    @app.exception_handler(StarletteHTTPException)
    async def http_exception_handler(_request: Request, exc: StarletteHTTPException) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={"detail": mask_error_detail(str(exc.detail))},
            headers=getattr(exc, "headers", None),
        )

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(_request: Request, _exc: RequestValidationError) -> JSONResponse:
        return JSONResponse(status_code=422, content={"detail": "Invalid request parameters."})

    @app.exception_handler(UploadValidationError)
    async def upload_validation_handler(_request: Request, exc: UploadValidationError) -> JSONResponse:
        return JSONResponse(status_code=exc.status_code, content={"detail": mask_error_detail(str(exc))})

    @app.exception_handler(PathSecurityError)
    async def path_security_handler(_request: Request, exc: PathSecurityError) -> JSONResponse:
        return JSONResponse(
            status_code=400,
            content={"detail": mask_error_detail(str(exc), fallback="Invalid path reference.")},
        )

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(_request: Request, _exc: Exception) -> JSONResponse:
        return JSONResponse(status_code=500, content={"detail": "Internal server error."})

    def _client_key(request: Request) -> str:
        return request.client.host if request.client and request.client.host else "unknown"

    def _enforce_rate_limit(request: Request, bucket: str, limit: int) -> None:
        if not sec_cfg.rate_limit_enabled:
            return
        allowed, retry_after = rate_limiter.check(_client_key(request), bucket, limit)
        if not allowed:
            raise HTTPException(
                status_code=429,
                detail=f"Rate limit exceeded. Retry in {retry_after}s.",
                headers={"Retry-After": str(retry_after)},
            )

    art_dir = Path(artifacts_dir).resolve()
    detector = VeritasDetector(
        int8_model_path=art_dir / "veritas_model_int8.onnx",
        fp32_model_path=art_dir / "veritas_model.onnx",
        calibration_path=art_dir / "calibration.json",
        silence_rms_threshold=SILENCE_RMS_THRESHOLD,
        require_int8=True,
        require_calibration=True,
    )
    calibrated_threshold = detector.threshold
    calibrated_genuine_max = compute_calibrated_genuine_max(calibrated_threshold)
    tandem_threshold = max(TANDEM_L1_REJECT_THRESHOLD, calibrated_threshold)
    tandem_consecutive_threshold = max(TANDEM_CONSECUTIVE_MIN, calibrated_threshold)
    challenge_manager = ChallengeManager(default_ttl_seconds=120)
    explainer = ExplainabilityEngine(checkpoint_path=art_dir / "veritas_lcnn_resnet.pt")

    app.state.detector = detector
    app.state.challenge_manager = challenge_manager
    app.state.explainer = explainer
    app.state.security_config = sec_cfg
    app.state.sandbox = sandbox
    app.state.rate_limiter = rate_limiter
    app.state.pattern_store = memory_store

    @app.api_route("/api/status", methods=["GET", "HEAD"])
    @app.api_route("/health", methods=["GET", "HEAD"])
    def service_status() -> JSONResponse:
        return JSONResponse(
            content={
                "status": "ok",
                "model_loaded": detector.session is not None,
                "backend": detector.backend,
                "model_artifact": detector.int8_model_path.name,
                "calibration_loaded": detector.calibration_loaded,
                "explain_method": "grad_cam" if explainer.torch_model is not None else "spectral_phase_fallback",
                "sample_rate": TARGET_SAMPLE_RATE,
                "window_sec": DEFAULT_WINDOW_SEC,
                "hop_sec": STREAM_HOP_SEC,
                "temperature": detector.temperature,
                "calibrated_threshold": detector.threshold,
                "calibrated_genuine_max": calibrated_genuine_max,
                "tandem_l1_reject_threshold": tandem_threshold,
                "tandem_consecutive_threshold": tandem_consecutive_threshold,
                "tandem_consecutive_windows": TANDEM_CONSECUTIVE_WINDOWS,
                "silence_rms_threshold": detector.silence_rms_threshold,
                "active_challenges": challenge_manager.active_count,
                "pattern_memory_active": memory_store.stats(recent_limit=0)["active_patterns"],
            },
            headers={"Cache-Control": "no-store"},
        )

    @app.api_route("/", methods=["GET", "HEAD"])
    def serve_dashboard() -> FileResponse:
        index_path = FRONTEND_DIR / "index.html"
        if not index_path.is_file():
            raise HTTPException(status_code=404, detail="Frontend index.html not found")
        return FileResponse(str(index_path))

    @app.get("/report")
    def serve_report() -> FileResponse:
        report_path = FRONTEND_DIR / "report.html"
        if not report_path.is_file():
            raise HTTPException(status_code=404, detail="Frontend report.html not found")
        return FileResponse(str(report_path))

    @app.get("/samples/edge_tts_demos/{filename:path}")
    def download_edge_tts_sample(filename: str) -> FileResponse:
        demo_dir = SAMPLES_DIR / "edge_tts_demos"
        demo_path = resolve_sandboxed_path(
            demo_dir,
            filename,
            single_segment=True,
            allowed_extensions={".mp3", ".wav"},
        )
        if not demo_path.is_file():
            raise HTTPException(status_code=404, detail="Demo sample not found")
        media = "audio/mpeg" if demo_path.suffix.lower() == ".mp3" else "audio/wav"
        return FileResponse(str(demo_path), media_type=media, filename=sanitize_filename(demo_path.name))

    @app.get("/samples/{filename:path}")
    def serve_sample_audio(filename: str) -> FileResponse:
        safe_path = resolve_sandboxed_path(
            SAMPLES_DIR,
            filename,
            single_segment=True,
            allowed_extensions={".wav", ".zip"},
        )
        safe_name = safe_path.name
        if safe_name == "edge_tts_demos.zip":
            if not safe_path.is_file():
                raise HTTPException(status_code=404, detail="Sample zip missing on disk")
            return FileResponse(str(safe_path), media_type="application/zip", filename="edge_tts_demos.zip")
        if safe_name not in {"sample_human_like.wav", "sample_synthetic_like.wav"}:
            raise HTTPException(status_code=404, detail="Sample audio not found")
        if not safe_path.is_file():
            raise HTTPException(status_code=404, detail="Sample file missing on disk")
        return FileResponse(str(safe_path), media_type="audio/wav")

    @app.post("/challenge/issue")
    def issue_challenge(request: Request, payload: ChallengeIssueRequest | None = None) -> dict[str, Any]:
        _enforce_rate_limit(request, "inference", sec_cfg.inference_rpm)
        ttl = payload.ttl_seconds if payload else 120
        return challenge_manager.issue_challenge(ttl_seconds=ttl)

    def _reject_duration() -> UploadValidationError:
        msg = (
            "Audio duration exceeds the 60-second maximum limit."
            if abs(sec_cfg.max_audio_seconds - 60.0) < 0.01
            else f"Audio duration exceeds the {sec_cfg.max_audio_seconds:.0f}-second maximum limit."
        )
        return UploadValidationError(msg, status_code=400)

    def _verify_challenge_sync(payload: ChallengeVerifyRequest) -> dict[str, Any]:
        if payload.audio_b64:
            raw_bytes = decode_base64_audio_bytes(payload.audio_b64, max_bytes=sec_cfg.max_upload_bytes)
            check_pcm_duration_bytes(len(raw_bytes), payload.sample_rate, sec_cfg.max_audio_seconds)
        result = challenge_manager.verify_challenge(
            challenge_id=payload.challenge_id,
            audio_b64=payload.audio_b64,
            sample_rate=payload.sample_rate,
            transcript_hint=sanitize_display_text(payload.transcript_hint or "", max_len=240) if payload.transcript_hint else None,
        )
        result["tandem_rejected"] = False
        if payload.audio_b64:
            audio, sr = decode_audio_payload(audio_b64=payload.audio_b64, sample_rate=payload.sample_rate)
            if audio.size > 0:
                if float(audio.size / max(sr, 1)) > sec_cfg.max_audio_seconds:
                    del audio
                    gc.collect()
                    raise _reject_duration()
                acoustic = detector.predict_window(audio, sample_rate=sr, telephony=payload.telephony)
                result["acoustic_risk"] = round(acoustic["risk_score"], 4)
                result["acoustic_llr"] = acoustic["llr"]
                result["acoustic_label"] = acoustic["label"]
                result["is_silence"] = acoustic["is_silence"]
                # Tighten single-window challenge tandem gate (>= 0.88)
                if not acoustic["is_silence"] and acoustic["risk_score"] >= tandem_threshold:
                    result["verified"] = False
                    result["tandem_rejected"] = True
                    result["notes"] = f"tandem_rejected_layer1_spoof ({result.get('notes', '')})"
                del audio
        return result

    @app.post("/challenge/verify")
    async def verify_challenge(request: Request, payload: ChallengeVerifyRequest) -> dict[str, Any]:
        _enforce_rate_limit(request, "inference", sec_cfg.inference_rpm)
        return await asyncio.to_thread(_verify_challenge_sync, payload)

    def _analyze_uploaded_file_sync(payload: FileAnalyzeDecodeRequest) -> dict[str, Any]:
        sandbox.sweep_expired()
        raw_bytes = decode_base64_audio_bytes(payload.audio_b64, max_bytes=sec_cfg.max_upload_bytes)
        audio, sr, safe_name = validate_and_decode_container(
            raw_bytes,
            claimed_filename=payload.filename,
            sandbox=sandbox,
            max_duration_sec=sec_cfg.max_audio_seconds,
            target_sr=TARGET_SAMPLE_RATE,
        )
        del raw_bytes
        duration_sec = round(float(audio.size / sr), 2)
        pcm16 = (np.clip(audio, -1.0, 1.0) * 32767.0).astype(np.int16)
        pcm16_b64 = base64.b64encode(pcm16.tobytes()).decode("ascii")
        del audio, pcm16
        gc.collect()
        return {
            "filename": safe_name,
            "sample_rate": sr,
            "duration_sec": duration_sec,
            "pcm16_b64": pcm16_b64,
        }

    @app.post("/api/analyze-file")
    async def analyze_uploaded_file(request: Request, payload: FileAnalyzeDecodeRequest) -> dict[str, Any]:
        """Server-side decode fallback for uploaded audio containers (.wav, .mp3, .ogg, .m4a, .webm)."""
        _enforce_rate_limit(request, "inference", sec_cfg.inference_rpm)
        return await asyncio.to_thread(_analyze_uploaded_file_sync, payload)

    def _score_clip_sync(payload: ClipScoreRequest) -> dict[str, Any]:
        sandbox.sweep_expired()
        raw_b64 = payload.audio_b64.split(",", 1)[-1].strip()
        raw_bytes = decode_base64_audio_bytes(raw_b64, max_bytes=sec_cfg.max_upload_bytes)
        audio: np.ndarray | None = None
        sr = int(payload.sample_rate)

        claimed_ext = Path(payload.filename or "").suffix.lower()
        sniffed_ext = sniff_audio_format(raw_bytes)
        is_container = bool(sniffed_ext) or claimed_ext in {".wav", ".flac", ".mp3", ".ogg", ".m4a", ".webm"}
        if is_container:
            audio, sr, _ = validate_and_decode_container(
                raw_bytes,
                claimed_filename=payload.filename,
                sandbox=sandbox,
                max_duration_sec=sec_cfg.max_audio_seconds,
                target_sr=TARGET_SAMPLE_RATE,
            )

        if audio is None:
            check_pcm_duration_bytes(len(raw_bytes), sr, sec_cfg.max_audio_seconds)
            audio, sr = decode_audio_payload(audio_b64=raw_b64, sample_rate=sr)
            if audio.size > 0 and float(audio.size / max(sr, 1)) > sec_cfg.max_audio_seconds:
                del audio, raw_bytes, raw_b64
                gc.collect()
                raise _reject_duration()
        del raw_bytes, raw_b64

        if audio.size == 0:
            raise HTTPException(status_code=400, detail="Empty audio payload")

        duration_sec = round(float(audio.size / sr), 3)
        hop = float(payload.hop_sec) if payload.hop_sec is not None else EVAL_HOP_SEC
        windows = slice_sliding_windows(
            audio,
            sample_rate=sr,
            window_sec=DEFAULT_WINDOW_SEC,
            hop_sec=hop,
        )

        aggregator = SessionLLRAggregator(trim_fraction=TRIM_FRACTION)
        clip_prosody = ProsodyTracker(sample_rate=TARGET_SAMPLE_RATE)
        window_results: list[dict[str, Any]] = []
        agg_state: dict[str, Any] | None = None
        fp_vectors: list[np.ndarray] = []
        last_traits: list[str] = []
        last_l2: dict[str, Any] | None = None
        peak_explain_risk = -1.0
        rep_win_audio: np.ndarray | None = None
        rep_stacked_feat: np.ndarray | None = None
        silence_count = 0

        if payload.include_details:
            rms_list = [float(np.sqrt(np.mean(w[0] ** 2))) for w in windows]
            active_indices = [i for i, r in enumerate(rms_list) if r >= detector.silence_rms_threshold]
            if len(active_indices) > payload.max_windows:
                sel = np.linspace(0, len(active_indices) - 1, num=payload.max_windows, dtype=int)
                selected_active = {active_indices[int(i)] for i in sel}
            else:
                selected_active = set(active_indices)

            for idx, (win_audio, start_s, end_s) in enumerate(windows):
                rms_val = rms_list[idx]
                if rms_val < detector.silence_rms_threshold:
                    silence_count += 1
                    window_results.append(
                        {
                            "window_index": idx,
                            "window_sec": [start_s, end_s],
                            "risk_score": 0.0,
                            "llr": 0.0,
                            "is_silence": True,
                            "rms": round(rms_val, 6),
                            "label": "silence",
                            "inference_ms": 0.0,
                            "feature_ms": 0.0,
                            "model_ms": 0.0,
                            "backend": detector.backend,
                        }
                    )
                    continue
                if idx not in selected_active:
                    continue
                res = detector.predict_window(win_audio, sample_rate=sr, telephony=payload.telephony, return_features=True)
                prepared_win = res.pop("_window")
                stacked_feat = res.pop("_stacked")
                if not res["is_silence"]:
                    agg_state = aggregator.update(
                        res["llr"],
                        raw_p_spoof=res["risk_score"],
                        single_threshold=tandem_threshold,
                        consecutive_threshold=tandem_consecutive_threshold,
                        consecutive_required=TANDEM_CONSECUTIVE_WINDOWS,
                        genuine_max=calibrated_genuine_max,
                        spoof_threshold=calibrated_threshold,
                    )
                    last_l2 = clip_prosody.update(prepared_win, sample_rate=TARGET_SAMPLE_RATE)
                    fp_vec, fp_traits = extract_acoustic_fingerprint(
                        prepared_win,
                        stacked_features=stacked_feat,
                        prosody_metrics=last_l2.get("metrics"),
                        model_risk=float(res["risk_score"]),
                        llr=float(res["llr"]),
                        sample_rate=TARGET_SAMPLE_RATE,
                        telephony=payload.telephony,
                    )
                    fp_vectors.append(np.asarray(fp_vec, dtype=np.float64))
                    last_traits = fp_traits
                    if float(res["risk_score"]) > peak_explain_risk:
                        peak_explain_risk = float(res["risk_score"])
                        rep_win_audio = prepared_win
                        rep_stacked_feat = stacked_feat
                else:
                    silence_count += 1
                window_results.append(
                    {
                        "window_index": idx,
                        "window_sec": [start_s, end_s],
                        "risk_score": round(res["risk_score"], 4),
                        "llr": res["llr"],
                        "is_silence": res["is_silence"],
                        "rms": res["rms"],
                        "label": res["label"],
                        "inference_ms": round(res["inference_ms"], 2),
                        "feature_ms": round(res["feature_ms"], 2),
                        "model_ms": round(res["model_ms"], 2),
                        "backend": res["backend"],
                        "prosody_risk": round(float((last_l2 or {}).get("prosody_risk", 0.0)), 4),
                        "prosody_notes": list((last_l2 or {}).get("notes") or []),
                        "prosody_summary": str((last_l2 or {}).get("summary") or ""),
                        "prosody_metrics": dict((last_l2 or {}).get("metrics") or {}),
                    }
                )
        else:
            active_windows = [
                w for w in windows if float(np.sqrt(np.mean(w[0] ** 2))) >= detector.silence_rms_threshold
            ]
            chosen = active_windows if active_windows else windows
            if len(chosen) > payload.max_windows:
                indices = np.linspace(0, len(chosen) - 1, num=payload.max_windows, dtype=int)
                chosen = [chosen[int(i)] for i in indices]

            for idx, (win_audio, start_s, end_s) in enumerate(chosen):
                res = detector.predict_window(win_audio, sample_rate=sr, telephony=payload.telephony, return_features=True)
                prepared_win = res.pop("_window")
                stacked_feat = res.pop("_stacked")
                if not res["is_silence"]:
                    agg_state = aggregator.update(res["llr"])
                    last_l2 = clip_prosody.update(prepared_win, sample_rate=TARGET_SAMPLE_RATE)
                    fp_vec, fp_traits = extract_acoustic_fingerprint(
                        prepared_win,
                        stacked_features=stacked_feat,
                        prosody_metrics=last_l2.get("metrics"),
                        model_risk=float(res["risk_score"]),
                        llr=float(res["llr"]),
                        sample_rate=TARGET_SAMPLE_RATE,
                        telephony=payload.telephony,
                    )
                    fp_vectors.append(np.asarray(fp_vec, dtype=np.float64))
                    last_traits = fp_traits
                window_results.append(
                    {
                        "window_index": idx,
                        "window_sec": [start_s, end_s],
                        "risk_score": round(res["risk_score"], 4),
                        "llr": res["llr"],
                        "is_silence": res["is_silence"],
                        "rms": res["rms"],
                        "label": res["label"],
                        "inference_ms": round(res["inference_ms"], 2),
                    }
                )

        if agg_state is None:
            silence_fp = [round(float(1.0 / math.sqrt(32)), 5)] + [0.0] * 31
            analysis_id = memory_store.cache_analysis(
                fingerprint=silence_fp,
                traits=["low energy / silence"],
                predicted_label="real",
                model_risk=0.0,
                adjusted_risk=0.0,
                llr=0.0,
                source_type="file",
                telephony=payload.telephony,
                persist=True,
            )
            del audio, windows, fp_vectors
            gc.collect()
            return {
                "analysis_id": analysis_id,
                "status": "silence",
                "verdict": "SILENCE",
                "calibrated_label": "silence",
                "is_silence": True,
                "risk_score": 0.0,
                "trimmed_mean_llr": 0.0,
                "calibrated_threshold": calibrated_threshold,
                "temperature": detector.temperature,
                "backend": detector.backend,
                "model_artifact": detector.int8_model_path.name,
                "duration_sec": duration_sec,
                "active_windows": 0,
                "silence_windows": silence_count or len(window_results),
                "windows_evaluated": len(window_results),
                "windows": window_results,
                "analysis_summary": {
                    "predicted_label": "real",
                    "model_score": 0.0,
                    "llr": 0.0,
                    "dominant_traits": ["low energy / silence"],
                    "source_type": "file",
                    "telephony": payload.telephony,
                },
            }

        raw_clip_risk = float(agg_state["trimmed_p_spoof"])
        if payload.include_details and agg_state.get("tandem_triggered"):
            raw_clip_risk = max(
                raw_clip_risk,
                float(agg_state.get("ema_p_spoof", 0.0)),
                float(agg_state.get("tandem_peak_p", 0.0)),
            )
        if fp_vectors:
            mean_fp = np.mean(np.vstack(fp_vectors), axis=0)
            norm = float(np.linalg.norm(mean_fp))
            clip_fp = [round(float(x / norm), 5) for x in mean_fp] if norm > 1e-9 else [0.0] * len(fp_vectors[0])
        else:
            clip_fp = []

        pattern_match = memory_store.match_patterns(clip_fp, base_risk_score=raw_clip_risk)
        if payload.include_details and agg_state.get("tandem_triggered"):
            clip_risk = raw_clip_risk
            tandem_rejected = True
        else:
            clip_risk = float(pattern_match["adjusted_risk_score"]) if pattern_match["matched"] else raw_clip_risk
            tandem_rejected = False

        verdict = "SYNTHETIC_SPOOF" if (tandem_rejected or clip_risk >= calibrated_threshold) else "GENUINE"
        cal_label = "synthetic_spoof" if verdict == "SYNTHETIC_SPOOF" else "genuine"
        status = "high_risk" if verdict == "SYNTHETIC_SPOOF" else ("elevated_risk" if clip_risk >= calibrated_genuine_max else "trusted")

        predicted_for_cache = "spoof" if verdict == "SYNTHETIC_SPOOF" else ("suspicious" if status == "elevated_risk" else "real")
        analysis_id = memory_store.cache_analysis(
            fingerprint=clip_fp,
            traits=last_traits,
            predicted_label=predicted_for_cache,
            model_risk=raw_clip_risk,
            adjusted_risk=clip_risk,
            llr=float(agg_state["trimmed_mean_llr"]),
            source_type="file",
            telephony=payload.telephony,
            persist=True,
        )

        explainability = (
            explainer.explain_window(
                window_audio=rep_win_audio,
                stacked_features=rep_stacked_feat,
                sample_rate=TARGET_SAMPLE_RATE,
                telephony=payload.telephony,
            )
            if payload.include_details and rep_win_audio is not None and rep_stacked_feat is not None
            else None
        )

        del audio, windows, fp_vectors, rep_win_audio, rep_stacked_feat
        gc.collect()

        resp: dict[str, Any] = {
            "analysis_id": analysis_id,
            "status": status,
            "verdict": verdict,
            "calibrated_label": cal_label,
            "is_silence": False,
            "raw_risk_score": round(raw_clip_risk, 4),
            "risk_score": round(clip_risk, 4),
            "trimmed_mean_llr": agg_state["trimmed_mean_llr"],
            "ema_llr": agg_state.get("ema_llr", agg_state["trimmed_mean_llr"]),
            "ema_p_spoof": agg_state.get("ema_p_spoof", round(clip_risk, 4)),
            "tandem_rejected": tandem_rejected,
            "calibrated_threshold": calibrated_threshold,
            "temperature": detector.temperature,
            "backend": detector.backend,
            "model_artifact": detector.int8_model_path.name,
            "duration_sec": duration_sec,
            "active_windows": len(agg_state.get("active_llrs") or [w for w in window_results if not w.get("is_silence")]),
            "silence_windows": silence_count,
            "windows_evaluated": len(window_results),
            "windows": window_results,
            "dominant_traits": last_traits,
            "pattern_match": pattern_match,
            "analysis_summary": {
                "predicted_label": predicted_for_cache,
                "model_score": round(raw_clip_risk, 4),
                "llr": float(agg_state["trimmed_mean_llr"]),
                "dominant_traits": last_traits,
                "fingerprint": clip_fp,
                "source_type": "file",
                "telephony": payload.telephony,
            },
        }
        if payload.include_details:
            resp["layer2_prosody"] = last_l2
            resp["explainability"] = explainability
        return resp

    @app.post("/api/score")
    async def score_audio_clip(request: Request, payload: ClipScoreRequest) -> dict[str, Any]:
        """Score an uploaded audio clip using evaluation-aligned windowing, temperature LLR, and calibration."""
        _enforce_rate_limit(request, "inference", sec_cfg.inference_rpm)
        return await asyncio.to_thread(_score_clip_sync, payload)

    @app.post("/api/feedback")
    def submit_verdict_feedback(
        request: Request,
        payload: VerdictFeedbackRequest,
        x_reviewer_token: str | None = Header(default=None),
    ) -> dict[str, Any]:
        """Store consented user/reviewer verdict feedback into bounded pattern memory."""
        _enforce_rate_limit(request, "inference", sec_cfg.inference_rpm)
        token = payload.reviewer_token or x_reviewer_token
        try:
            return memory_store.record_feedback(
                analysis_id=payload.analysis_id,
                accurate=payload.accurate,
                actual_label=payload.actual_label,
                tag=payload.tag,
                notes=payload.notes,
                consent=payload.consent,
                reviewer_token=token,
                client_key=_client_key(request),
                acoustic_summary=payload.acoustic_summary,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/patterns/stats")
    def get_pattern_memory_stats() -> dict[str, Any]:
        """Return bounded pattern memory counts and recent sanitized failure-pattern notes."""
        return memory_store.stats()

    @app.post("/api/export-report-pdf")
    async def export_report_pdf(request: Request, report: dict[str, Any]) -> Response:
        """Render a structured forensic verification PDF report."""
        _enforce_rate_limit(request, "export", sec_cfg.export_rpm)
        meta = dict(report.get("session_metadata") or {})
        meta["input_source"] = sanitize_filename(meta.get("input_source"), fallback="live_stream")
        meta["model_artifact"] = sanitize_filename(meta.get("model_artifact"), fallback="veritas_model_int8.onnx")
        meta["backend"] = sanitize_display_text(meta.get("backend"), fallback="onnx_int8", max_len=64)
        sanitized_report = {**report, "session_metadata": meta}
        try:
            pdf_bytes = await asyncio.to_thread(build_forensic_pdf_bytes, sanitized_report)
        except Exception as exc:
            raise HTTPException(status_code=500, detail="Failed to generate PDF report.") from exc
        return Response(
            content=pdf_bytes,
            media_type="application/pdf",
            headers={"Content-Disposition": 'attachment; filename="veritas_forensic_report.pdf"'},
        )

    def _score_window(
        window_audio: np.ndarray,
        sample_rate: int,
        telephony: bool,
        prosody: ProsodyTracker,
        aggregator: SessionLLRAggregator,
        chunk_index: int,
        source: str | None = None,
        session_analysis_id: str | None = None,
        session_fp_acc: list[np.ndarray] | None = None,
    ) -> dict[str, Any]:
        layer1 = detector.predict_window(
            window_audio,
            sample_rate=sample_rate,
            telephony=telephony,
            return_features=True,
        )
        prepared_win = layer1.pop("_window")
        stacked_features = layer1.pop("_stacked")

        # Silence / low-energy gate: exclude from session LLR aggregation
        if layer1.get("is_silence"):
            trimmed_mean_now = (
                float(sum(aggregator.active_llrs) / len(aggregator.active_llrs))
                if aggregator.active_llrs
                else 0.0
            )
            msg_agg = {
                "active_windows": len(aggregator.active_llrs),
                "trimmed_mean_llr": round(trimmed_mean_now, 4),
                "ema_llr": round(aggregator.ema_llr, 4) if aggregator.ema_llr is not None else 0.0,
                "trimmed_p_spoof": round(_sigmoid_neg_llr(trimmed_mean_now), 4)
                if aggregator.active_llrs
                else 0.0,
                "ema_p_spoof": round(_sigmoid_neg_llr(aggregator.ema_llr or 0.0), 4)
                if aggregator.ema_llr is not None
                else 0.0,
            }
            msg: dict[str, Any] = {
                "type": "analysis_result",
                "chunk_index": chunk_index,
                "is_silence": True,
                "rms": layer1["rms"],
                "risk_score": 0.0,
                "status": "silence",
                "verdict": "SILENCE",
                "calibrated_verdict": "SILENCE",
                "calibrated_threshold": calibrated_threshold,
                "tandem_rejected": False,
                "telephony": telephony,
                "layer1_acoustic": {
                    "risk_score": 0.0,
                    "llr": 0.0,
                    "temperature": layer1["temperature"],
                    "rms": layer1["rms"],
                    "is_silence": True,
                    "label": "silence",
                    "inference_ms": round(layer1["inference_ms"], 2),
                    "feature_ms": 0.0,
                    "model_ms": 0.0,
                    "backend": layer1["backend"],
                },
                "layer2_prosody": {
                    "prosody_risk": 0.0,
                    "notes": ["silence_inactive"],
                    "summary": "SILENCE / INACTIVE (RMS < 0.008)",
                    "metrics": {"windows_observed": prosody.window_count},
                },
                "aggregation": msg_agg,
            }
            if source is not None:
                msg["source"] = source
            return msg

        agg = aggregator.update(
            layer1["llr"],
            raw_p_spoof=layer1["risk_score"],
            single_threshold=tandem_threshold,
            consecutive_threshold=tandem_consecutive_threshold,
            consecutive_required=TANDEM_CONSECUTIVE_WINDOWS,
            genuine_max=calibrated_genuine_max,
            spoof_threshold=calibrated_threshold,
        )
        layer2 = prosody.update(prepared_win, sample_rate=TARGET_SAMPLE_RATE)
        explainability = explainer.explain_window(
            window_audio=prepared_win,
            stacked_features=stacked_features,
            sample_rate=TARGET_SAMPLE_RATE,
            telephony=telephony,
        )

        # Primary streaming verdict driven directly by trimmed_p_spoof + corroborated tandem gate
        trimmed_risk = float(agg["trimmed_p_spoof"])
        tandem_rejected = bool(agg["tandem_triggered"])

        win_fp, win_traits = extract_acoustic_fingerprint(
            prepared_win,
            stacked_features=stacked_features,
            prosody_metrics=layer2.get("metrics"),
            model_risk=trimmed_risk,
            llr=float(agg["trimmed_mean_llr"]),
            sample_rate=TARGET_SAMPLE_RATE,
            telephony=telephony,
        )
        if session_fp_acc is not None:
            session_fp_acc.append(np.asarray(win_fp, dtype=np.float64))
            mean_fp = np.mean(np.vstack(session_fp_acc[-32:]), axis=0)
            norm = float(np.linalg.norm(mean_fp))
            eval_fp = [round(float(x / norm), 5) for x in mean_fp] if norm > 1e-9 else win_fp
        else:
            eval_fp = win_fp

        pattern_match = memory_store.match_patterns(eval_fp, base_risk_score=trimmed_risk)

        if tandem_rejected:
            raw_score = max(
                trimmed_risk,
                float(agg.get("ema_p_spoof", 0.0)),
                float(layer1["risk_score"]),
                float(agg.get("tandem_peak_p", 0.0)),
            )
            risk_score = round(raw_score, 4)
            status, verdict = "high_risk", "SYNTHETIC_SPOOF"
        else:
            raw_score = trimmed_risk
            risk_score = float(pattern_match["adjusted_risk_score"]) if pattern_match["matched"] else round(trimmed_risk, 4)
            status, verdict = classify_verdict_band(
                risk_score,
                genuine_max=calibrated_genuine_max,
                suspicious_max=calibrated_threshold,
            )
        calibrated_verdict = "SYNTHETIC_SPOOF" if (tandem_rejected or risk_score >= calibrated_threshold) else "GENUINE"
        predicted_for_cache = "spoof" if verdict == "SYNTHETIC_SPOOF" else ("suspicious" if status == "elevated_risk" else "real")
        active_analysis_id = memory_store.cache_analysis(
            analysis_id=session_analysis_id,
            fingerprint=eval_fp,
            traits=win_traits,
            predicted_label=predicted_for_cache,
            model_risk=raw_score,
            adjusted_risk=risk_score,
            llr=float(agg["trimmed_mean_llr"]),
            source_type="stream",
            telephony=telephony,
            persist=True,
        )
        msg = {
            "type": "analysis_result",
            "analysis_id": active_analysis_id,
            "chunk_index": chunk_index,
            "is_silence": False,
            "rms": layer1["rms"],
            "raw_risk_score": round(raw_score, 4),
            "risk_score": risk_score,
            "status": status,
            "verdict": verdict,
            "calibrated_verdict": calibrated_verdict,
            "calibrated_threshold": calibrated_threshold,
            "tandem_rejected": tandem_rejected,
            "telephony": telephony,
            "dominant_traits": win_traits,
            "pattern_match": pattern_match,
            "analysis_summary": {
                "predicted_label": predicted_for_cache,
                "model_score": round(raw_score, 4),
                "llr": float(agg["trimmed_mean_llr"]),
                "dominant_traits": win_traits,
                "fingerprint": eval_fp,
                "source_type": "stream",
                "telephony": telephony,
            },
            "layer1_acoustic": {
                "risk_score": round(layer1["risk_score"], 4),
                "llr": layer1["llr"],
                "temperature": layer1["temperature"],
                "rms": layer1["rms"],
                "is_silence": False,
                "label": layer1["label"],
                "inference_ms": round(layer1["inference_ms"], 2),
                "feature_ms": round(layer1["feature_ms"], 2),
                "model_ms": round(layer1["model_ms"], 2),
                "backend": layer1["backend"],
            },
            "layer2_prosody": layer2,
            "aggregation": agg,
            "explainability": explainability,
        }
        if source is not None:
            msg["source"] = source
        return msg

    @app.websocket("/ws/stream")
    async def ws_stream(websocket: WebSocket) -> None:
        await websocket.accept()
        ws_client = websocket.client.host if websocket.client and websocket.client.host else "unknown"
        prosody = ProsodyTracker(sample_rate=TARGET_SAMPLE_RATE)
        aggregator = SessionLLRAggregator()
        rolling_pcm = np.zeros(0, dtype=np.float32)
        window_samples = int(round(DEFAULT_WINDOW_SEC * TARGET_SAMPLE_RATE))
        chunk_counter = 0
        total_streamed_samples = 0
        session_analysis_id = uuid.uuid4().hex[:16]
        session_fp_acc: list[np.ndarray] = []

        try:
            while True:
                try:
                    payload = await websocket.receive_json()
                except (WebSocketDisconnect, RuntimeError):
                    return
                except Exception:
                    await websocket.send_json({"type": "error", "detail": "Invalid WebSocket JSON payload."})
                    continue

                if sec_cfg.rate_limit_enabled:
                    allowed, retry_after = rate_limiter.check(ws_client, "ws_message", sec_cfg.ws_messages_rpm)
                    if not allowed:
                        await websocket.send_json(
                            {"type": "error", "detail": f"Rate limit exceeded. Retry in {retry_after}s."}
                        )
                        continue
                if not isinstance(payload, dict):
                    await websocket.send_json({"type": "error", "detail": "Expected JSON object payload"})
                    continue

                if payload.get("type") == "ping":
                    await websocket.send_json({"type": "pong"})
                    continue

                if payload.get("reset_session") or payload.get("type") == "reset_session":
                    prosody.reset()
                    aggregator.reset()
                    rolling_pcm = np.zeros(0, dtype=np.float32)
                    chunk_counter = 0
                    total_streamed_samples = 0
                    session_analysis_id = uuid.uuid4().hex[:16]
                    session_fp_acc.clear()
                    await websocket.send_json({"type": "session_reset", "status": "ok"})
                    continue

                telephony = bool(payload.get("telephony", False))

                if payload.get("mode") == "demo_replay" or payload.get("type") == "demo_replay":
                    prosody.reset()
                    aggregator.reset()
                    rolling_pcm = np.zeros(0, dtype=np.float32)
                    sample_sel = str(payload.get("sample", "both")).lower()
                    if sample_sel == "human":
                        replay_files = [SAMPLES_DIR / "sample_human_like.wav"]
                    elif sample_sel == "synthetic":
                        replay_files = [SAMPLES_DIR / "sample_synthetic_like.wav"]
                    else:
                        replay_files = [
                            SAMPLES_DIR / "sample_human_like.wav",
                            SAMPLES_DIR / "sample_synthetic_like.wav",
                        ]

                    replayed_windows = 0
                    for sample_path in replay_files:
                        if not sample_path.is_file():
                            continue
                        prosody.reset()
                        aggregator.reset()
                        sample_analysis_id = uuid.uuid4().hex[:16]
                        sample_fp_acc: list[np.ndarray] = []
                        audio, sr = await asyncio.to_thread(load_audio, sample_path, target_sr=TARGET_SAMPLE_RATE)
                        windows = await asyncio.to_thread(
                            slice_sliding_windows,
                            audio,
                            sample_rate=sr,
                            window_sec=DEFAULT_WINDOW_SEC,
                            hop_sec=STREAM_HOP_SEC,
                        )
                        for win_audio, start_s, end_s in windows:
                            result = await asyncio.to_thread(
                                _score_window,
                                win_audio,
                                sample_rate=sr,
                                telephony=telephony,
                                prosody=prosody,
                                aggregator=aggregator,
                                chunk_index=chunk_counter,
                                source=sample_path.name,
                                session_analysis_id=sample_analysis_id,
                                session_fp_acc=sample_fp_acc,
                            )
                            result["window_sec"] = [start_s, end_s]
                            await websocket.send_json(result)
                            chunk_counter += 1
                            replayed_windows += 1
                            await asyncio.sleep(0.04)
                        del audio, windows
                        gc.collect()

                    await websocket.send_json(
                        {
                            "type": "demo_replay_complete",
                            "windows_streamed": replayed_windows,
                            "telephony": telephony,
                            "sample": sample_sel,
                        }
                    )
                    continue

                audio_b64 = payload.get("audio_b64") or payload.get("data")
                if not audio_b64:
                    await websocket.send_json({"type": "error", "detail": "Missing 'audio_b64' or 'mode'"})
                    continue

                try:
                    raw_ws_bytes = await asyncio.to_thread(
                        decode_base64_audio_bytes, str(audio_b64), max_bytes=sec_cfg.max_upload_bytes
                    )
                except UploadValidationError as exc:
                    await websocket.send_json({"type": "error", "detail": mask_error_detail(str(exc))})
                    continue

                try:
                    sr = int(payload.get("sample_rate", TARGET_SAMPLE_RATE))
                    decoded, decoded_sr = await asyncio.to_thread(decode_audio_payload, audio_b64=audio_b64, sample_rate=sr)
                except Exception:
                    await websocket.send_json({"type": "error", "detail": "Invalid audio chunk payload."})
                    continue
                finally:
                    del raw_ws_bytes
                if decoded.size == 0:
                    await websocket.send_json({"type": "error", "detail": "Empty audio chunk"})
                    continue

                if decoded.size >= int(1.5 * TARGET_SAMPLE_RATE):
                    window_to_score = decoded[-window_samples:] if decoded.size > window_samples else decoded
                    rolling_pcm = window_to_score.copy()
                else:
                    rolling_pcm = np.concatenate([rolling_pcm, decoded])
                    if rolling_pcm.size > window_samples:
                        rolling_pcm = rolling_pcm[-window_samples:]
                    if rolling_pcm.size < int(1.0 * TARGET_SAMPLE_RATE):
                        total_streamed_samples += int(decoded.size)
                        await websocket.send_json(
                            {
                                "type": "buffering",
                                "buffered_seconds": round(rolling_pcm.size / TARGET_SAMPLE_RATE, 2),
                                "min_seconds": 1.0,
                            }
                        )
                        continue
                    window_to_score = rolling_pcm

                total_streamed_samples += int(decoded.size)
                req_win = payload.get("window_sec")
                if isinstance(req_win, list) and len(req_win) == 2:
                    win_range = [round(float(req_win[0]), 2), round(float(req_win[1]), 2)]
                else:
                    end_sec = total_streamed_samples / TARGET_SAMPLE_RATE
                    start_sec = max(0.0, end_sec - (window_to_score.size / TARGET_SAMPLE_RATE))
                    win_range = [round(start_sec, 2), round(end_sec, 2)]

                result = await asyncio.to_thread(
                    _score_window,
                    window_to_score,
                    sample_rate=decoded_sr,
                    telephony=telephony,
                    prosody=prosody,
                    aggregator=aggregator,
                    chunk_index=chunk_counter,
                    session_analysis_id=session_analysis_id,
                    session_fp_acc=session_fp_acc,
                )
                result["window_sec"] = win_range
                chunk_counter += 1
                await websocket.send_json(result)
        except WebSocketDisconnect:
            return

    if FRONTEND_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")

    return app


app = create_app()
