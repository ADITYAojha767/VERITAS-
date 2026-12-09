"""Acoustic fingerprint extraction and human-in-the-loop failure-pattern memory for VERITAS."""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import os
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from collections import OrderedDict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from backend.security import sanitize_display_text
from ml.extract_features import TARGET_SAMPLE_RATE

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PATTERN_STORE_PATH = PROJECT_ROOT / "data" / "hard_case_patterns.json"
DEFAULT_DOTENV_PATH = PROJECT_ROOT / ".env"
SUPABASE_PATTERNS_TABLE = "hard_case_patterns"
FINGERPRINT_DIM = 32
logger = logging.getLogger(__name__)


def _load_dotenv_defaults(dotenv_path: Path = DEFAULT_DOTENV_PATH) -> None:
    """Load key=value pairs from local .env without overriding already-set environment variables."""
    if not dotenv_path.is_file():
        return
    try:
        for raw_line in dotenv_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip()
            if len(val) >= 2 and ((val[0] == '"' and val[-1] == '"') or (val[0] == "'" and val[-1] == "'")):
                val = val[1:-1]
            if key:
                os.environ.setdefault(key, val)
    except Exception:
        pass


@dataclass(frozen=True)
class PatternMemoryConfig:
    """Configuration for bounded acoustic failure-pattern memory and optional Supabase sync."""

    store_path: Path = DEFAULT_PATTERN_STORE_PATH
    max_patterns: int = 2000
    cache_max_entries: int = 512
    cache_ttl_seconds: float = 3600.0
    similarity_threshold: float = 0.95
    max_confidence_adjustment: float = 0.14
    consensus_threshold: int = 3
    reviewer_token: str | None = None
    supabase_url: str | None = None
    supabase_key: str | None = None

    @classmethod
    def from_env(
        cls,
        store_path: str | Path | None = None,
        reviewer_token: str | None = None,
        max_patterns: int | None = None,
        similarity_threshold: float | None = None,
        max_confidence_adjustment: float | None = None,
        consensus_threshold: int | None = None,
    ) -> "PatternMemoryConfig":
        _load_dotenv_defaults()
        raw_path = store_path or os.getenv("VERITAS_PATTERN_STORE_PATH") or DEFAULT_PATTERN_STORE_PATH
        tok = reviewer_token if reviewer_token is not None else os.getenv("VERITAS_REVIEWER_TOKEN")
        tok_clean = tok.strip() if tok and tok.strip() else None

        sb_url = os.getenv("SUPABASE_URL", "").strip().rstrip("/") or None
        sb_key = (
            os.getenv("SUPABASE_SERVICE_ROLE_KEY", "").strip()
            or os.getenv("SUPABASE_ANON_KEY", "").strip()
            or None
        )

        def _env_int(name: str, default: int, lo: int = 1) -> int:
            try:
                return max(lo, int(os.getenv(name, str(default))))
            except ValueError:
                return default

        def _env_float(name: str, default: float, lo: float = 0.0, hi: float = 1.0) -> float:
            try:
                return min(hi, max(lo, float(os.getenv(name, str(default)))))
            except ValueError:
                return default

        return cls(
            store_path=Path(raw_path).resolve(),
            max_patterns=max_patterns if max_patterns is not None else _env_int("VERITAS_MAX_PATTERNS", 2000),
            cache_max_entries=_env_int("VERITAS_ANALYSIS_CACHE_MAX", 512, lo=16),
            cache_ttl_seconds=float(_env_int("VERITAS_ANALYSIS_CACHE_TTL_SECONDS", 3600, lo=1)),
            similarity_threshold=(
                float(similarity_threshold)
                if similarity_threshold is not None
                else _env_float("VERITAS_PATTERN_MATCH_THRESHOLD", 0.95, lo=0.5, hi=0.99)
            ),
            max_confidence_adjustment=(
                float(max_confidence_adjustment)
                if max_confidence_adjustment is not None
                else _env_float("VERITAS_PATTERN_MAX_ADJUSTMENT", 0.14, lo=0.0, hi=0.35)
            ),
            consensus_threshold=(
                int(consensus_threshold)
                if consensus_threshold is not None
                else _env_int("VERITAS_PATTERN_CONSENSUS_THRESHOLD", 3, lo=2)
            ),
            reviewer_token=tok_clean,
            supabase_url=sb_url,
            supabase_key=sb_key,
        )


def _safe_norm_vector(vec: np.ndarray) -> list[float]:
    arr = np.nan_to_num(vec.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    norm = float(np.linalg.norm(arr))
    if norm > 1e-9:
        arr = arr / norm
    return [round(float(x), 5) for x in arr]


def _compute_spectral_stats(audio_window: np.ndarray, sample_rate: int = TARGET_SAMPLE_RATE) -> dict[str, float]:
    """Compute compact FFT spectral entropy, flatness, high-band roll-off, and ZCR."""
    arr = np.asarray(audio_window, dtype=np.float32)
    if arr.size < 256:
        return {
            "e_sub_ratio": 0.0,
            "e_low_ratio": 0.0,
            "e_mid_ratio": 0.0,
            "e_high_ratio": 0.0,
            "rolloff_ratio": 0.0,
            "spectral_flatness_mean": 0.0,
            "spectral_flatness_std": 0.0,
            "spectral_entropy": 0.5,
            "zcr_mean": 0.0,
            "flux_std": 0.0,
            "rms": 0.0,
        }

    rms = float(np.sqrt(np.mean(arr ** 2)))
    zcr = float(np.mean(np.abs(np.diff(np.signbit(arr)))))

    n_fft = 512
    hop = 256
    frames_count = max(1, (arr.size - n_fft) // hop + 1)
    if arr.size < n_fft:
        arr = np.pad(arr, (0, n_fft - arr.size))
        frames_count = 1
    step_limit = min(frames_count, 64)
    stride = max(1, frames_count // step_limit)
    win = np.hanning(n_fft).astype(np.float32)

    specs: list[np.ndarray] = []
    for idx in range(0, frames_count, stride):
        start = idx * hop
        frame = arr[start : start + n_fft]
        if frame.size < n_fft:
            frame = np.pad(frame, (0, n_fft - frame.size))
        mag = np.abs(np.fft.rfft(frame * win)) + 1e-8
        specs.append(mag ** 2)
    power = np.vstack(specs)  # (F, 257)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / max(sample_rate, 1))

    total_power = np.sum(power, axis=1) + 1e-10
    sub_mask = freqs < 300.0
    low_mask = (freqs >= 300.0) & (freqs < 1000.0)
    mid_mask = (freqs >= 1000.0) & (freqs < 3400.0)
    high_mask = freqs >= 3400.0

    e_sub = float(np.mean(np.sum(power[:, sub_mask], axis=1) / total_power))
    e_low = float(np.mean(np.sum(power[:, low_mask], axis=1) / total_power))
    e_mid = float(np.mean(np.sum(power[:, mid_mask], axis=1) / total_power))
    e_high = float(np.mean(np.sum(power[:, high_mask], axis=1) / total_power))

    # Spectral flatness (geometric mean / arithmetic mean per frame)
    log_p = np.log(power + 1e-12)
    geom = np.exp(np.mean(log_p, axis=1))
    arith = np.mean(power, axis=1) + 1e-12
    flatness = np.clip(geom / arith, 0.0, 1.0)

    # Normalized spectral entropy over mean spectrum
    mean_spec = np.mean(power, axis=0)
    probs = mean_spec / (float(np.sum(mean_spec)) + 1e-12)
    entropy = float(-np.sum(probs * np.log(probs + 1e-12)) / max(np.log(probs.size), 1.0))

    # Flux std across frames
    if power.shape[0] > 1:
        norm_p = power / total_power[:, np.newaxis]
        flux = np.sqrt(np.sum(np.diff(norm_p, axis=0) ** 2, axis=1))
        flux_std = float(np.std(flux))
    else:
        flux_std = 0.0

    # Roll-off frequency ratio (85% cumulative energy frequency / Nyquist)
    cum = np.cumsum(mean_spec) / (float(np.sum(mean_spec)) + 1e-12)
    ro_idx = int(np.searchsorted(cum, 0.85))
    ro_hz = float(freqs[min(ro_idx, len(freqs) - 1)])
    nyq = max(sample_rate * 0.5, 1.0)

    return {
        "e_sub_ratio": e_sub,
        "e_low_ratio": e_low,
        "e_mid_ratio": e_mid,
        "e_high_ratio": e_high,
        "rolloff_ratio": min(1.0, ro_hz / nyq),
        "spectral_flatness_mean": float(np.mean(flatness)),
        "spectral_flatness_std": float(np.std(flatness)),
        "spectral_entropy": min(1.0, max(0.0, entropy)),
        "zcr_mean": zcr,
        "flux_std": flux_std,
        "rms": rms,
    }


def extract_dominant_traits(
    stats: dict[str, float],
    prosody_metrics: dict[str, Any] | None = None,
    telephony: bool = False,
) -> list[str]:
    """Derive human-readable acoustic failure-mode traits without storing raw audio."""
    pm = prosody_metrics or {}
    traits: list[str] = []

    high_ratio = float(stats.get("e_high_ratio", 0.0))
    flatness = float(stats.get("spectral_flatness_mean", 0.0))
    entropy = float(stats.get("spectral_entropy", 0.5))
    zcr = float(stats.get("zcr_mean", 0.0))
    rms = float(stats.get("rms", 0.0))
    f0_std = float(pm.get("f0_std_hz", 0.0) or 0.0)
    pause_reg = float(pm.get("pause_regularity", 0.0) or 0.0)

    if telephony or high_ratio < 0.05:
        traits.append("vocoder high-band roll-off")
    elif high_ratio > 0.34:
        traits.append("elevated high-band harmonics")

    if 0.0 < f0_std < 9.5:
        traits.append("low pitch jitter")
    if flatness > 0.28:
        traits.append("high spectral flatness")
    if entropy < 0.48:
        traits.append("low vocal entropy")
    if pause_reg > 0.55:
        traits.append("uniform pause cadence")
    if zcr > 0.20 or rms > 0.28:
        traits.append("broadband noise or high drive")

    if not traits:
        traits.append("mid-band formant & phase signature")
    return traits[:3]


def extract_acoustic_fingerprint(
    audio_window: np.ndarray,
    stacked_features: np.ndarray | None = None,
    prosody_metrics: dict[str, Any] | None = None,
    model_risk: float = 0.5,
    llr: float = 0.0,
    sample_rate: int = TARGET_SAMPLE_RATE,
    telephony: bool = False,
) -> tuple[list[float], list[str]]:
    """Build a compact 32-dim L2-normalized acoustic fingerprint and dominant traits."""
    stats = _compute_spectral_stats(audio_window, sample_rate=sample_rate)
    pm = prosody_metrics or {}

    if stacked_features is not None and isinstance(stacked_features, np.ndarray) and stacked_features.ndim == 2 and stacked_features.shape[1] >= 60:
        lfcc = stacked_features[:, :20]
        cqcc = stacked_features[:, 20:40]
        mgd = stacked_features[:, 40:60]
        lfcc_stats = [
            float(np.mean(lfcc[:, :10])) * 0.1,
            float(np.mean(lfcc[:, 10:])) * 0.1,
            float(np.std(lfcc[:, :10])) * 0.2,
            float(np.std(lfcc[:, 10:])) * 0.2,
        ]
        cqcc_stats = [
            float(np.mean(cqcc[:, :10])) * 0.1,
            float(np.mean(cqcc[:, 10:])) * 0.1,
            float(np.std(cqcc[:, :10])) * 0.2,
            float(np.std(cqcc[:, 10:])) * 0.2,
        ]
        mgd_delta = float(np.mean(np.abs(np.diff(mgd, axis=0)))) if mgd.shape[0] > 1 else 0.0
        mgd_stats = [
            float(np.mean(mgd)) * 0.2,
            float(np.mean(np.std(mgd, axis=0))) * 0.3,
            mgd_delta * 0.3,
            float(np.std(np.mean(mgd, axis=0))) * 0.3,
        ]
    else:
        lfcc_stats = [0.0, 0.0, 0.0, 0.0]
        cqcc_stats = [0.0, 0.0, 0.0, 0.0]
        mgd_stats = [0.0, 0.0, 0.0, 0.0]

    spec_vec = [
        stats["e_sub_ratio"] * 2.0,
        stats["e_low_ratio"] * 2.0,
        stats["e_mid_ratio"] * 2.0,
        stats["e_high_ratio"] * 2.0,
        stats["rolloff_ratio"],
        stats["spectral_flatness_mean"] * 2.0,
        stats["spectral_flatness_std"] * 3.0,
        stats["spectral_entropy"],
        stats["zcr_mean"] * 3.0,
        stats["flux_std"] * 4.0,
    ]
    prosody_vec = [
        float(pm.get("f0_mean_hz", 0.0) or 0.0) / 300.0,
        float(pm.get("f0_std_hz", 0.0) or 0.0) / 50.0,
        float(pm.get("rolling_f0_std_hz", 0.0) or 0.0) / 40.0,
        float(pm.get("syllable_rate_hz", 0.0) or 0.0) / 8.0,
        float(pm.get("energy_cv", 0.0) or 0.0),
        float(pm.get("pause_regularity", 0.0) or 0.0),
        float(pm.get("voiced_ratio", 0.0) or 0.0),
        min(2.0, stats["rms"] * 10.0),
    ]
    score_vec = [
        float(np.clip(model_risk, 0.0, 1.0)),
        float(np.tanh(float(llr) / 4.0)),
    ]

    raw_vec = np.asarray(lfcc_stats + cqcc_stats + mgd_stats + spec_vec + prosody_vec + score_vec, dtype=np.float64)
    assert raw_vec.size == FINGERPRINT_DIM
    traits = extract_dominant_traits(stats, prosody_metrics=pm, telephony=telephony)
    return _safe_norm_vector(raw_vec), traits


@dataclass
class AnalysisCacheEntry:
    analysis_id: str
    created_at: float
    source_type: str
    fingerprint: list[float]
    traits: list[str]
    predicted_label: str
    model_risk: float
    adjusted_risk: float
    llr: float
    telephony: bool


class PatternMemoryStore:
    """Thread-safe bounded memory store for acoustic failure patterns and verdict feedback."""

    def __init__(self, config: PatternMemoryConfig | None = None):
        self.config = config or PatternMemoryConfig.from_env()
        self._lock = threading.RLock()
        self._analysis_cache: OrderedDict[str, AnalysisCacheEntry] = OrderedDict()
        self._last_cache_persist_ts: float = 0.0
        self._patterns: list[dict[str, Any]] = []
        self._accurate_confirmations: int = 0
        self._load()

    @classmethod
    def from_env(cls, **kwargs: Any) -> "PatternMemoryStore":
        return cls(PatternMemoryConfig.from_env(**kwargs))

    def _hash_client(self, client_key: str) -> str:
        return hashlib.sha256(f"veritas-client:{client_key}".encode("utf-8")).hexdigest()[:16]

    def _is_valid_reviewer(self, provided_token: str | None) -> bool:
        expected = self.config.reviewer_token
        if not expected or not provided_token:
            return False
        return hmac.compare_digest(expected.encode("utf-8"), provided_token.strip().encode("utf-8"))

    def _prune_cache_locked(self, now: float | None = None) -> None:
        ts = now if now is not None else time.time()
        cutoff = ts - self.config.cache_ttl_seconds
        expired_keys = [k for k, entry in self._analysis_cache.items() if entry.created_at < cutoff]
        for k in expired_keys:
            self._analysis_cache.pop(k, None)
        while len(self._analysis_cache) > self.config.cache_max_entries:
            self._analysis_cache.popitem(last=False)

    def _prune_patterns_locked(self) -> None:
        if len(self._patterns) <= self.config.max_patterns:
            return
        # Prefer retaining active patterns over pending submissions; oldest pruned first
        self._patterns.sort(
            key=lambda p: (1 if p.get("status") == "active" else 0, int(p.get("report_count", 1)), str(p.get("created_at", "")))
        )
        excess = len(self._patterns) - self.config.max_patterns
        if excess > 0:
            self._patterns = self._patterns[excess:]

    def _supabase_headers(self, prefer: str = "return=minimal") -> dict[str, str]:
        assert self.config.supabase_key
        return {
            "apikey": self.config.supabase_key,
            "Authorization": f"Bearer {self.config.supabase_key}",
            "Content-Type": "application/json",
            "Prefer": prefer,
        }

    def _normalize_pattern_row(self, row: dict[str, Any]) -> dict[str, Any] | None:
        if not isinstance(row, dict):
            return None
        fp = row.get("fingerprint")
        if isinstance(fp, str):
            try:
                fp = json.loads(fp)
            except Exception:
                fp = None
        if not isinstance(fp, list) or len(fp) != FINGERPRINT_DIM:
            return None

        traits = row.get("dominant_traits")
        if isinstance(traits, str):
            try:
                traits = json.loads(traits)
            except Exception:
                traits = [traits] if traits else []
        if not isinstance(traits, list):
            traits = []

        raw_score = row.get("model_score")
        if raw_score is None:
            raw_score = row.get("model_risk", 0.0)

        analysis_id = str(row.get("analysis_id") or row.get("pattern_id") or row.get("id") or uuid.uuid4().hex[:16])
        pattern_id = str(row.get("pattern_id") or analysis_id or row.get("id") or uuid.uuid4().hex[:12])
        status = str(row.get("status") or "pending").lower()
        if status not in {"active", "pending"}:
            status = "pending"

        return {
            "pattern_id": pattern_id,
            "analysis_id": analysis_id,
            "created_at": str(row.get("created_at") or datetime.now(timezone.utc).isoformat()),
            "status": status,
            "predicted_label": str(row.get("predicted_label") or "unknown"),
            "actual_label": str(row.get("actual_label") or "unknown"),
            "model_score": round(float(raw_score or 0.0), 4),
            "fingerprint": [float(x) for x in fp],
            "dominant_traits": [str(t) for t in traits],
            "tag": str(row.get("tag") or "hard_case"),
            "notes": str(row.get("notes") or ""),
            "consent": bool(row.get("consent", True)),
            "trusted": bool(row.get("trusted", status == "active")),
            "report_count": int(row.get("report_count") or 1),
            "submitter_hashes": list(row.get("submitter_hashes") or []),
        }

    def _pull_supabase_locked(self) -> list[dict[str, Any]] | None:
        if not self.config.supabase_url or not self.config.supabase_key:
            return None
        url = (
            f"{self.config.supabase_url}/rest/v1/{SUPABASE_PATTERNS_TABLE}"
            f"?select=analysis_id,status,predicted_label,actual_label,model_score,"
            f"fingerprint,dominant_traits,tag,notes,consent,created_at"
            f"&order=created_at.desc&limit={self.config.max_patterns}"
        )
        req = urllib.request.Request(url, headers=self._supabase_headers(), method="GET")
        try:
            with urllib.request.urlopen(req, timeout=4.0) as resp:
                rows = json.loads(resp.read().decode("utf-8"))
                return rows if isinstance(rows, list) else None
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")[:240]
            logger.warning("Supabase GET %s failed (%s): %s", SUPABASE_PATTERNS_TABLE, exc.code, err_body)
            return None
        except Exception as exc:
            logger.warning("Supabase GET %s unavailable: %s", SUPABASE_PATTERNS_TABLE, exc)
            return None

    def _push_supabase_async(self, entry: dict[str, Any], is_update: bool = False) -> None:
        if not self.config.supabase_url or not self.config.supabase_key:
            return

        row_payload = {
            "analysis_id": entry["analysis_id"],
            "status": entry["status"],
            "predicted_label": entry["predicted_label"],
            "actual_label": entry["actual_label"],
            "model_score": entry["model_score"],
            "fingerprint": entry["fingerprint"],
            "dominant_traits": entry["dominant_traits"],
            "tag": entry["tag"],
            "notes": entry["notes"],
            "consent": entry["consent"],
        }

        def _worker() -> None:
            data_bytes = json.dumps(row_payload).encode("utf-8")
            base = f"{self.config.supabase_url}/rest/v1/{SUPABASE_PATTERNS_TABLE}"
            if is_update:
                aid_q = urllib.parse.quote(str(entry["analysis_id"]), safe="")
                url = f"{base}?analysis_id=eq.{aid_q}"
                method = "PATCH"
            else:
                url = base
                method = "POST"
            req = urllib.request.Request(url, data=data_bytes, headers=self._supabase_headers(), method=method)
            try:
                with urllib.request.urlopen(req, timeout=4.0):
                    pass
            except urllib.error.HTTPError as exc:
                err_body = exc.read().decode("utf-8", errors="replace")[:240]
                logger.warning("Supabase %s %s failed (%s): %s", method, SUPABASE_PATTERNS_TABLE, exc.code, err_body)
            except Exception as exc:
                logger.warning("Supabase %s %s failed: %s", method, SUPABASE_PATTERNS_TABLE, exc)

        threading.Thread(target=_worker, daemon=True).start()

    def _load(self) -> None:
        with self._lock:
            local_patterns: list[dict[str, Any]] = []
            if self.config.store_path.is_file():
                try:
                    data = json.loads(self.config.store_path.read_text(encoding="utf-8"))
                    if isinstance(data, dict):
                        self._accurate_confirmations = int(data.get("accurate_confirmations", 0))
                        raw_p = data.get("patterns", [])
                        if isinstance(raw_p, list):
                            for item in raw_p:
                                norm = self._normalize_pattern_row(item)
                                if norm is not None:
                                    local_patterns.append(norm)
                except Exception:
                    local_patterns = []

            remote = self._pull_supabase_locked()
            if remote is not None:
                merged: dict[str, dict[str, Any]] = {
                    p["analysis_id"]: p for p in local_patterns
                }
                for row in remote:
                    norm = self._normalize_pattern_row(row)
                    if norm is not None:
                        merged[norm["analysis_id"]] = norm
                self._patterns = list(merged.values())
            else:
                self._patterns = local_patterns

            self._prune_patterns_locked()
            self._load_analysis_cache_locked()

    @property
    def _cache_path(self) -> Path:
        return self.config.store_path.with_name(f"{self.config.store_path.stem}_cache.json")

    def _load_analysis_cache_locked(self) -> None:
        if not self._cache_path.is_file():
            return
        now = time.time()
        cutoff = now - self.config.cache_ttl_seconds
        try:
            raw = json.loads(self._cache_path.read_text(encoding="utf-8"))
            entries = raw.get("analyses", []) if isinstance(raw, dict) else []
            if not isinstance(entries, list):
                return
            for item in entries:
                if not isinstance(item, dict):
                    continue
                aid = str(item.get("analysis_id") or "").strip()
                created_at = float(item.get("created_at") or 0.0)
                if not aid or created_at < cutoff:
                    continue
                fp_raw = item.get("fingerprint") or []
                fp = [round(float(x), 5) for x in fp_raw] if isinstance(fp_raw, list) and len(fp_raw) == FINGERPRINT_DIM else []
                traits_raw = item.get("traits") or []
                traits = [sanitize_display_text(t, max_len=64) for t in traits_raw if t][:6] if isinstance(traits_raw, list) else []
                self._analysis_cache[aid] = AnalysisCacheEntry(
                    analysis_id=aid,
                    created_at=created_at,
                    source_type=sanitize_display_text(item.get("source_type"), fallback="stream", max_len=32),
                    fingerprint=fp,
                    traits=traits,
                    predicted_label=str(item.get("predicted_label") or "real"),
                    model_risk=float(item.get("model_risk") or 0.0),
                    adjusted_risk=float(item.get("adjusted_risk") or 0.0),
                    llr=float(item.get("llr") or 0.0),
                    telephony=bool(item.get("telephony", False)),
                )
            self._prune_cache_locked(now)
        except Exception:
            pass

    def _save_analysis_cache_locked(self) -> None:
        self._prune_cache_locked()
        self.config.store_path.parent.mkdir(parents=True, exist_ok=True)
        items = [
            {
                "analysis_id": entry.analysis_id,
                "created_at": entry.created_at,
                "source_type": entry.source_type,
                "fingerprint": list(entry.fingerprint),
                "traits": list(entry.traits),
                "predicted_label": entry.predicted_label,
                "model_risk": round(entry.model_risk, 4),
                "adjusted_risk": round(entry.adjusted_risk, 4),
                "llr": round(entry.llr, 4),
                "telephony": entry.telephony,
            }
            for entry in self._analysis_cache.values()
        ]
        payload = {"version": 1, "updated_at": datetime.now(timezone.utc).isoformat(), "analyses": items}
        tmp_path = self._cache_path.with_suffix(".json.tmp")
        tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        tmp_path.replace(self._cache_path)
        self._last_cache_persist_ts = time.monotonic()

    def _save_locked(self) -> None:
        self.config.store_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "accurate_confirmations": self._accurate_confirmations,
            "patterns": self._patterns,
        }
        tmp_path = self.config.store_path.with_suffix(".json.tmp")
        tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        tmp_path.replace(self.config.store_path)

    def cache_analysis(
        self,
        *,
        fingerprint: list[float],
        traits: list[str],
        predicted_label: str,
        model_risk: float,
        adjusted_risk: float,
        llr: float,
        source_type: str = "stream",
        telephony: bool = False,
        analysis_id: str | None = None,
        persist: bool = True,
    ) -> str:
        """Store an acoustic fingerprint temporarily so feedback can reference analysis_id without raw audio."""
        aid = analysis_id or uuid.uuid4().hex[:16]
        with self._lock:
            now = time.time()
            is_new = aid not in self._analysis_cache
            self._prune_cache_locked(now)
            self._analysis_cache[aid] = AnalysisCacheEntry(
                analysis_id=aid,
                created_at=now,
                source_type=source_type,
                fingerprint=list(fingerprint),
                traits=list(traits),
                predicted_label=predicted_label,
                model_risk=float(model_risk),
                adjusted_risk=float(adjusted_risk),
                llr=float(llr),
                telephony=bool(telephony),
            )
            self._analysis_cache.move_to_end(aid)
            self._prune_cache_locked(now)
            if persist and (is_new or (time.monotonic() - self._last_cache_persist_ts) >= 5.0):
                self._save_analysis_cache_locked()
        return aid

    def get_analysis(self, analysis_id: str) -> AnalysisCacheEntry | None:
        """Look up a non-expired cached analysis entry by ID."""
        if not analysis_id:
            return None
        with self._lock:
            self._prune_cache_locked()
            return self._analysis_cache.get(analysis_id.strip())

    def match_patterns(
        self,
        fingerprint: list[float],
        base_risk_score: float,
    ) -> dict[str, Any]:
        """Match query fingerprint against active patterns via cosine similarity and apply bounded adjustment."""
        base_risk = float(np.clip(base_risk_score, 0.0, 1.0))
        q = np.asarray(fingerprint, dtype=np.float64)
        q_norm = float(np.linalg.norm(q))
        if q.size != FINGERPRINT_DIM or q_norm <= 1e-9:
            return {
                "matched": False,
                "matched_pattern_count": 0,
                "similarity": 0.0,
                "matched_actual_label": None,
                "confidence_adjustment": 0.0,
                "adjusted_risk_score": round(base_risk, 4),
                "pattern_note": None,
                "dominant_traits": [],
                "tag": None,
            }
        q = q / q_norm

        with self._lock:
            active = [p for p in self._patterns if p.get("status") == "active"]

        if not active:
            return {
                "matched": False,
                "matched_pattern_count": 0,
                "similarity": 0.0,
                "matched_actual_label": None,
                "confidence_adjustment": 0.0,
                "adjusted_risk_score": round(base_risk, 4),
                "pattern_note": None,
                "dominant_traits": [],
                "tag": None,
            }

        thr = self.config.similarity_threshold
        matches: list[tuple[float, dict[str, Any]]] = []
        for pat in active:
            v = np.asarray(pat["fingerprint"], dtype=np.float64)
            v_norm = float(np.linalg.norm(v))
            if v.size != FINGERPRINT_DIM or v_norm <= 1e-9:
                continue
            sim = float(np.dot(q, v / v_norm))
            if sim >= thr:
                matches.append((sim, pat))

        if not matches:
            return {
                "matched": False,
                "matched_pattern_count": 0,
                "similarity": 0.0,
                "matched_actual_label": None,
                "confidence_adjustment": 0.0,
                "adjusted_risk_score": round(base_risk, 4),
                "pattern_note": None,
                "dominant_traits": [],
                "tag": None,
            }

        matches.sort(key=lambda pair: pair[0], reverse=True)
        top_sim, top_pat = matches[0]

        # Weighted directional vote across matched active patterns (+1 spoof, -1 real)
        weighted_dir = 0.0
        total_w = 0.0
        for sim, pat in matches[:5]:
            w = max(0.05, (sim - thr) / max(1e-6, 1.0 - thr))
            sign = 1.0 if pat.get("actual_label") == "spoof" else -1.0
            weighted_dir += w * sign
            total_w += w
        consensus_dir = weighted_dir / max(total_w, 1e-8)

        strength = min(1.0, max(0.25, (top_sim - thr) / max(1e-6, 1.0 - thr)))
        raw_delta = consensus_dir * strength * self.config.max_confidence_adjustment
        delta = float(np.clip(raw_delta, -self.config.max_confidence_adjustment, self.config.max_confidence_adjustment))
        adjusted_risk = float(np.clip(base_risk + delta, 0.0, 1.0))

        matched_label = "spoof" if consensus_dir >= 0 else "real"
        traits = list(top_pat.get("dominant_traits") or [])
        traits_str = ", ".join(traits) if traits else "acoustic/spectral signature"
        count = len(matches)
        noun = "pattern" if count == 1 else "patterns"
        note = (
            f"Matched {count} verified {matched_label} failure {noun} "
            f"({top_sim * 100:.1f}% similarity): {traits_str}."
        )
        return {
            "matched": True,
            "matched_pattern_count": count,
            "similarity": round(top_sim, 4),
            "matched_actual_label": matched_label,
            "confidence_adjustment": round(delta, 4),
            "adjusted_risk_score": round(adjusted_risk, 4),
            "pattern_note": note,
            "dominant_traits": traits,
            "tag": top_pat.get("tag"),
        }

    def record_feedback(
        self,
        *,
        analysis_id: str,
        accurate: bool,
        actual_label: str | None = None,
        tag: str | None = None,
        notes: str | None = None,
        consent: bool = False,
        reviewer_token: str | None = None,
        client_key: str = "unknown",
        acoustic_summary: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Record verdict feedback for a cached analysis_id with anti-poisoning activation rules."""
        is_trusted = self._is_valid_reviewer(reviewer_token)
        entry = self.get_analysis(analysis_id)
        if entry is None:
            # Allow authenticated reviewer feedback with client acoustic summary even after worker restarts
            if is_trusted and (accurate or isinstance(acoustic_summary, dict)):
                summary = acoustic_summary if isinstance(acoustic_summary, dict) else {}
                fp_raw = summary.get("fingerprint")
                if isinstance(fp_raw, list) and len(fp_raw) == FINGERPRINT_DIM:
                    fp_arr = np.asarray(fp_raw, dtype=np.float64)
                    fp_norm = float(np.linalg.norm(fp_arr))
                    fp_list = [round(float(x / fp_norm), 5) for x in fp_arr] if fp_norm > 1e-9 else []
                else:
                    fp_list = []
                if not fp_list:
                    # Synthesize normalized unit vector from summary risk/score when raw fingerprint was omitted
                    raw_fallback = np.zeros(FINGERPRINT_DIM, dtype=np.float64)
                    risk_val = float(np.clip(float(summary.get("model_score") or 0.5), 0.0, 1.0))
                    raw_fallback[-2] = max(0.05, risk_val)
                    raw_fallback[-1] = float(summary.get("llr") or 0.0) * 0.25
                    fp_list = _safe_norm_vector(raw_fallback)
                traits_raw = summary.get("dominant_traits") or []
                clean_traits = (
                    [sanitize_display_text(t, max_len=64) for t in traits_raw if t][:6]
                    if isinstance(traits_raw, list)
                    else []
                )
                pred = str(summary.get("predicted_label") or "real")
                if pred not in {"real", "spoof", "suspicious"}:
                    pred = "real"
                model_risk_val = float(np.clip(float(summary.get("model_score") or 0.0), 0.0, 1.0))
                entry = AnalysisCacheEntry(
                    analysis_id=sanitize_display_text(analysis_id, fallback=uuid.uuid4().hex[:16], max_len=64),
                    created_at=time.time(),
                    source_type=sanitize_display_text(summary.get("source_type"), fallback="recovered", max_len=32),
                    fingerprint=fp_list,
                    traits=clean_traits or ["reviewer-submitted summary"],
                    predicted_label=pred,
                    model_risk=model_risk_val,
                    adjusted_risk=model_risk_val,
                    llr=float(summary.get("llr") or 0.0),
                    telephony=bool(summary.get("telephony", False)),
                )
            else:
                raise KeyError("Analysis ID not found or expired.")

        if accurate:
            with self._lock:
                self._accurate_confirmations += 1
                self._save_locked()
            return {
                "saved": True,
                "status": "confirmed_accurate",
                "analysis_id": analysis_id,
                "stats": self.stats(),
            }

        if actual_label not in {"real", "spoof"}:
            raise ValueError("actual_label must be 'real' or 'spoof' when accurate is false.")

        if not consent:
            return {
                "saved": False,
                "status": "not_stored",
                "analysis_id": analysis_id,
                "detail": "Feedback acknowledged without storing pattern (consent not granted).",
                "stats": self.stats(),
            }

        clean_tag = sanitize_display_text(tag, fallback="hard_case", max_len=48)
        clean_notes = sanitize_display_text(notes, fallback="", max_len=160)
        client_hash = self._hash_client(client_key)
        fp_for_store = list(entry.fingerprint)
        if len(fp_for_store) != FINGERPRINT_DIM:
            raw_fb = np.zeros(FINGERPRINT_DIM, dtype=np.float64)
            raw_fb[-2] = max(0.05, float(entry.model_risk))
            raw_fb[-1] = float(entry.llr) * 0.25
            fp_for_store = _safe_norm_vector(raw_fb)
        q = np.asarray(fp_for_store, dtype=np.float64)

        with self._lock:
            # Deduplicate / accumulate consensus on near-identical pending/active patterns (>= 0.94 sim, same label)
            matched_existing: dict[str, Any] | None = None
            for pat in self._patterns:
                if pat.get("actual_label") != actual_label:
                    continue
                v = np.asarray(pat["fingerprint"], dtype=np.float64)
                if q.size == FINGERPRINT_DIM and v.size == FINGERPRINT_DIM and float(np.dot(q, v)) >= 0.94:
                    matched_existing = pat
                    break

            if matched_existing is not None:
                submitters = list(matched_existing.get("submitter_hashes") or [])
                if client_hash not in submitters:
                    submitters.append(client_hash)
                    matched_existing["submitter_hashes"] = submitters[-20:]
                    matched_existing["report_count"] = int(matched_existing.get("report_count", 1)) + 1
                if is_trusted:
                    matched_existing["status"] = "active"
                    matched_existing["trusted"] = True
                elif (
                    matched_existing.get("status") != "active"
                    and int(matched_existing.get("report_count", 1)) >= self.config.consensus_threshold
                ):
                    matched_existing["status"] = "active"
                if clean_notes:
                    matched_existing["notes"] = clean_notes
                matched_existing["consent"] = True
                saved_entry = matched_existing
                is_update = True
            else:
                saved_entry = {
                    "pattern_id": uuid.uuid4().hex[:12],
                    "analysis_id": entry.analysis_id,
                    "created_at": datetime.now(timezone.utc).isoformat(),
                    "fingerprint": fp_for_store,
                    "actual_label": actual_label,
                    "predicted_label": entry.predicted_label,
                    "model_score": round(entry.model_risk, 4),
                    "tag": clean_tag,
                    "notes": clean_notes,
                    "dominant_traits": list(entry.traits),
                    "status": "active" if is_trusted else "pending",
                    "consent": True,
                    "trusted": bool(is_trusted),
                    "report_count": 1,
                    "submitter_hashes": [client_hash],
                }
                self._patterns.append(saved_entry)
                self._prune_patterns_locked()
                is_update = False

            self._save_locked()
            self._push_supabase_async(saved_entry, is_update=is_update)

        return {
            "saved": True,
            "pattern_id": saved_entry["pattern_id"],
            "analysis_id": saved_entry["analysis_id"],
            "status": saved_entry["status"],
            "trusted": bool(saved_entry["trusted"]),
            "report_count": int(saved_entry["report_count"]),
            "dominant_traits": list(saved_entry["dominant_traits"]),
            "tag": saved_entry["tag"],
            "stats": self.stats(),
        }

    def stats(self, recent_limit: int = 8) -> dict[str, Any]:
        """Return counts and sanitized recent failure-pattern summaries."""
        with self._lock:
            active_count = sum(1 for p in self._patterns if p.get("status") == "active")
            pending_count = sum(1 for p in self._patterns if p.get("status") == "pending")
            ordered = sorted(
                self._patterns,
                key=lambda p: str(p.get("created_at", "")),
                reverse=True,
            )[: max(0, int(recent_limit))]
            recent = [
                {
                    "pattern_id": p.get("pattern_id"),
                    "created_at": p.get("created_at"),
                    "actual_label": p.get("actual_label"),
                    "predicted_label": p.get("predicted_label"),
                    "tag": p.get("tag"),
                    "notes": p.get("notes") or "",
                    "dominant_traits": list(p.get("dominant_traits") or []),
                    "status": p.get("status"),
                    "report_count": int(p.get("report_count", 1)),
                }
                for p in ordered
            ]
            return {
                "total_patterns": len(self._patterns),
                "active_patterns": active_count,
                "pending_patterns": pending_count,
                "accurate_confirmations": self._accurate_confirmations,
                "cached_analyses": len(self._analysis_cache),
                "max_patterns": self.config.max_patterns,
                "recent_patterns": recent,
            }
