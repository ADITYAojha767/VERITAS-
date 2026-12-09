"""Runtime security unit and integration tests for VERITAS."""

from __future__ import annotations

import base64
import contextlib
import io
import os
import socket
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from typing import Iterator

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import requests
import soundfile as sf
import uvicorn

from backend.app import create_app
from backend.report_pdf import build_forensic_pdf_bytes
from backend.security import (
    EphemeralSandboxManager,
    PathSecurityError,
    SecurityConfig,
    mask_error_detail,
    resolve_sandboxed_path,
    sanitize_display_text,
    sanitize_filename,
)
from ml.extract_features import TARGET_SAMPLE_RATE


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@contextlib.contextmanager
def _running_server(app) -> Iterator[str]:
    port = _find_free_port()
    base_url = f"http://127.0.0.1:{port}"
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    try:
        ready = False
        for _ in range(60):
            try:
                r = requests.get(f"{base_url}/health", timeout=2.0)
                if r.status_code == 200:
                    ready = True
                    break
            except Exception:
                time.sleep(0.1)
        if not ready:
            raise RuntimeError("Test server failed to become healthy")
        yield base_url
    finally:
        server.should_exit = True
        thread.join(timeout=5.0)


def _make_wav_bytes(duration_sec: float, sample_rate: int = TARGET_SAMPLE_RATE) -> bytes:
    n = int(round(duration_sec * sample_rate))
    t = np.arange(n, dtype=np.float32) / float(sample_rate)
    wave = (0.15 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
    buf = io.BytesIO()
    sf.write(buf, wave, sample_rate, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def _minimal_report(input_source: str = "sample.wav") -> dict:
    return {
        "session_metadata": {
            "generated_at_iso": "2026-12-08T12:00:00Z",
            "input_source": input_source,
            "duration_sec": 2.0,
            "sample_rate": 16000,
            "native_sample_rate": 16000,
            "hop_sec": 0.5,
            "telephony_filter_enabled": False,
            "model_artifact": "veritas_model_int8.onnx",
            "backend": "onnx_int8",
            "calibration": {
                "temperature": 0.9399,
                "silence_rms_threshold": 0.008,
                "spoof_alert_threshold": 0.511558,
                "ema_smoothing_window": 3,
                "tandem_l1_reject_threshold": 0.88,
                "tandem_consecutive_threshold": 0.78,
                "tandem_consecutive_windows": 2,
            },
        },
        "verdict": {
            "final_verdict": "GENUINE",
            "overall_risk_score": 0.12,
            "tandem_rejected": False,
            "trimmed_mean_llr": 1.9,
            "trimmed_p_spoof": 0.12,
            "active_voiced_windows": 1,
            "silence_windows_gated": 0,
        },
        "layer1_acoustic": {
            "avg_inference_ms": 20.0,
            "windows": [
                {
                    "window_index": 0,
                    "start_sec": 0.0,
                    "end_sec": 2.0,
                    "rms": 0.1,
                    "llr": 1.9,
                    "acoustic_p_spoof": 0.12,
                    "ema_p_spoof": 0.12,
                    "fused_risk": 0.12,
                    "label": "genuine",
                    "inference_ms": 20.0,
                }
            ],
        },
        "layer2_prosody": {
            "prosody_risk": 0.05,
            "summary": "normal_variation",
            "metrics": {
                "f0_mean_hz": 120.0,
                "f0_std_hz": 15.0,
                "rolling_f0_std_hz": 10.0,
                "syllable_rate_hz": 3.5,
                "energy_cv": 0.4,
                "pause_regularity": 0.2,
            },
        },
        "layer3_challenge_response": {"executed": False},
    }


class TestSecurityUnit(unittest.TestCase):
    def test_sandbox_path_guard_blocks_traversal_and_forbidden_dirs(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            sandbox = root / "sandbox"
            sandbox.mkdir()
            valid = sandbox / "ok.wav"
            valid.write_bytes(b"RIFFdemo")

            resolved = resolve_sandboxed_path(sandbox, "ok.wav", single_segment=True, allowed_extensions={".wav"})
            self.assertEqual(resolved, valid.resolve())

            bad_inputs = [
                "",
                "..",
                "../outside.wav",
                "..\\outside.wav",
                "%2e%2e%2foutside.wav",
                "nested/ok.wav",
                "C:\\Windows\\System32\\cmd.exe",
                "/etc/passwd",
                "ok.wav\x00.txt",
                "prepared_dataset/clip.wav",
                "feature_cache/feat.npy",
                "wrong_ext.txt",
            ]
            for bad in bad_inputs:
                with self.subTest(bad=bad):
                    with self.assertRaises(PathSecurityError):
                        resolve_sandboxed_path(sandbox, bad, single_segment=True, allowed_extensions={".wav"})

            outside = root / "secret.wav"
            outside.write_bytes(b"secret")
            link_path = sandbox / "escape.wav"
            try:
                link_path.symlink_to(outside)
            except (OSError, NotImplementedError):
                pass
            else:
                with self.assertRaises(PathSecurityError):
                    resolve_sandboxed_path(sandbox, "escape.wav", single_segment=True, allowed_extensions={".wav"})

    def test_ephemeral_sandbox_ttl_sweep(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            mgr = EphemeralSandboxManager(tmpdir, ttl_seconds=1.0)
            stale = mgr.allocate_temp_upload(".wav")
            stale.write_bytes(b"stale")
            old_ts = time.time() - 10.0
            os.utime(stale, (old_ts, old_ts))

            fresh = mgr.allocate_temp_upload(".wav")
            fresh.write_bytes(b"fresh")

            removed = mgr.sweep_expired()
            self.assertEqual(removed, 1)
            self.assertFalse(stale.exists())
            self.assertTrue(fresh.exists())

    def test_sanitization_and_error_masking(self) -> None:
        sanitized = sanitize_filename("../../<script>alert(1)</script>call.wav")
        self.assertEqual(sanitized, "script_call.wav")
        self.assertNotIn("<", sanitized)
        self.assertNotIn("..", sanitized)
        self.assertEqual(sanitize_filename(".."), "audio_upload.wav")
        self.assertEqual(sanitize_display_text("<img onerror=x>hello\x00world"), "helloworld")

        leaked = r"Failed in C:\Users\example\project\secret.py: Traceback (most recent call last)"
        self.assertEqual(mask_error_detail(leaked), "Request could not be processed.")


class TestSecurityIntegration(unittest.TestCase):
    def test_headers_cors_and_sample_traversal_rejection(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = SecurityConfig.from_env(runtime_dir=tmpdir, rate_limit_enabled=False)
            app = create_app(security_config=cfg)
            with _running_server(app) as base_url:
                resp = requests.get(f"{base_url}/api/status", headers={"Origin": "http://localhost:8000"}, timeout=5.0)
                self.assertEqual(resp.status_code, 200)
                self.assertEqual(resp.headers.get("cache-control"), "no-store")
                self.assertEqual(resp.headers.get("x-content-type-options"), "nosniff")
                self.assertEqual(resp.headers.get("x-frame-options"), "DENY")
                self.assertEqual(resp.headers.get("referrer-policy"), "no-referrer")
                csp = resp.headers.get("content-security-policy", "")
                self.assertIn("default-src 'self'", csp)
                self.assertIn("connect-src 'self' blob: ws: wss:", csp)
                self.assertIn("media-src 'self' blob:", csp)
                self.assertEqual(resp.headers.get("access-control-allow-origin"), "http://localhost:8000")

                old_render_url = os.environ.get("RENDER_EXTERNAL_URL")
                try:
                    os.environ["RENDER_EXTERNAL_URL"] = "https://veritas-ho2w.onrender.com"
                    render_cfg = SecurityConfig.from_env(runtime_dir=tmpdir)
                    self.assertIn("https://veritas-ho2w.onrender.com", render_cfg.allowed_origins)
                finally:
                    if old_render_url is None:
                        os.environ.pop("RENDER_EXTERNAL_URL", None)
                    else:
                        os.environ["RENDER_EXTERNAL_URL"] = old_render_url

                evil_cors = requests.options(
                    f"{base_url}/health",
                    headers={"Origin": "https://evil.example", "Access-Control-Request-Method": "GET"},
                    timeout=5.0,
                )
                self.assertIsNone(evil_cors.headers.get("access-control-allow-origin"))

                for bad_path in (
                    "/samples/..%2F..%2Fml%2Fartifacts%2Fcalibration.json",
                    "/samples/edge_tts_demos/..%2F..%2Fsecret.mp3",
                    "/samples/prepared_dataset",
                    "/samples/nonexistent_file.wav",
                ):
                    bad_resp = requests.get(f"{base_url}{bad_path}", timeout=5.0)
                    self.assertIn(bad_resp.status_code, {400, 404})
                    self.assertNotIn("Users\\", bad_resp.text)
                    self.assertNotIn("Traceback", bad_resp.text)

    def test_upload_gatekeeper_validation_and_temp_cleanup(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg_size = SecurityConfig.from_env(
                runtime_dir=tmpdir,
                max_upload_bytes=2048,
                max_audio_seconds=10.0,
                rate_limit_enabled=False,
            )
            app_size = create_app(security_config=cfg_size)
            with _running_server(app_size) as base_url:
                oversized_b64 = base64.b64encode(b"A" * 4096).decode("ascii")
                res_big = requests.post(
                    f"{base_url}/api/analyze-file",
                    json={"filename": "big.wav", "audio_b64": oversized_b64},
                    timeout=5.0,
                )
                self.assertEqual(res_big.status_code, 413)

            cfg_dur = SecurityConfig.from_env(
                runtime_dir=tmpdir,
                max_upload_bytes=512_000,
                max_audio_seconds=2.5,
                rate_limit_enabled=False,
            )
            app_dur = create_app(security_config=cfg_dur)
            with _running_server(app_dur) as base_url:
                fake_wav = base64.b64encode(b"<html>not audio<script>alert(1)</script></html>").decode("ascii")
                res_fake = requests.post(
                    f"{base_url}/api/analyze-file",
                    json={"filename": "fake.wav", "audio_b64": fake_wav},
                    timeout=5.0,
                )
                self.assertEqual(res_fake.status_code, 400)

                res_fake_score = requests.post(
                    f"{base_url}/api/score",
                    json={"filename": "fake.wav", "audio_b64": fake_wav, "sample_rate": TARGET_SAMPLE_RATE},
                    timeout=5.0,
                )
                self.assertEqual(res_fake_score.status_code, 400)

                long_wav_b64 = base64.b64encode(_make_wav_bytes(3.5)).decode("ascii")
                res_long = requests.post(
                    f"{base_url}/api/analyze-file",
                    json={"filename": "too_long.wav", "audio_b64": long_wav_b64},
                    timeout=5.0,
                )
                self.assertEqual(res_long.status_code, 400)

                ok_wav_b64 = base64.b64encode(_make_wav_bytes(1.5)).decode("ascii")
                res_ok = requests.post(
                    f"{base_url}/api/analyze-file",
                    json={"filename": "../../<script>alert(1)</script>_clip.wav", "audio_b64": ok_wav_b64},
                    timeout=5.0,
                )
                self.assertEqual(res_ok.status_code, 200)
                body = res_ok.json()
                self.assertNotIn("<", body["filename"])
                self.assertNotIn("..", body["filename"])
                self.assertTrue(body["filename"].endswith("_clip.wav"))
                self.assertEqual(list(app_dur.state.sandbox.uploads_dir.iterdir()), [])

    def test_60s_limit_and_full_duration_scoring(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = SecurityConfig.from_env(runtime_dir=tmpdir, rate_limit_enabled=False)
            self.assertEqual(cfg.max_audio_seconds, 60.0)
            self.assertEqual(cfg.max_upload_bytes, 10 * 1024 * 1024)
            app = create_app(security_config=cfg)
            with _running_server(app) as base_url:
                # 61.5s clip must be rejected immediately with HTTP 400 before spectrogram/ONNX inference
                over_b64 = base64.b64encode(_make_wav_bytes(61.5)).decode("ascii")
                res_over = requests.post(
                    f"{base_url}/api/score",
                    json={"filename": "over_60s.wav", "audio_b64": over_b64, "sample_rate": TARGET_SAMPLE_RATE},
                    timeout=10.0,
                )
                self.assertEqual(res_over.status_code, 400)
                self.assertIn("60-second", res_over.json().get("detail", ""))

                # Full 60.0s clip scores across its full duration (59 windows at 1.0s hop, not capped at 2s)
                full_60s_b64 = base64.b64encode(_make_wav_bytes(60.0)).decode("ascii")
                res_full = requests.post(
                    f"{base_url}/api/score",
                    json={
                        "filename": "full_60s.wav",
                        "audio_b64": full_60s_b64,
                        "sample_rate": TARGET_SAMPLE_RATE,
                        "include_details": True,
                    },
                    timeout=20.0,
                )
                self.assertEqual(res_full.status_code, 200)
                data = res_full.json()
                self.assertGreaterEqual(data["windows_evaluated"], 55)
                self.assertGreaterEqual(data["duration_sec"], 59.5)
                self.assertIn("analysis_id", data)
                self.assertIn("analysis_summary", data)
                self.assertIn("explainability", data)
                self.assertIn("layer2_prosody", data)
                self.assertEqual(list(app.state.sandbox.uploads_dir.iterdir()), [])

    def test_rate_limiting_and_pdf_sanitization(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = SecurityConfig.from_env(
                runtime_dir=tmpdir,
                rate_limit_enabled=True,
                inference_rpm=3,
                export_rpm=2,
            )
            app = create_app(security_config=cfg)
            with _running_server(app) as base_url:
                wav_b64 = base64.b64encode(_make_wav_bytes(2.0)).decode("ascii")
                for _ in range(3):
                    ok = requests.post(
                        f"{base_url}/api/score",
                        json={"filename": "ok.wav", "audio_b64": wav_b64, "sample_rate": TARGET_SAMPLE_RATE},
                        timeout=5.0,
                    )
                    self.assertEqual(ok.status_code, 200)
                blocked = requests.post(
                    f"{base_url}/api/score",
                    json={"filename": "ok.wav", "audio_b64": wav_b64, "sample_rate": TARGET_SAMPLE_RATE},
                    timeout=5.0,
                )
                self.assertEqual(blocked.status_code, 429)
                self.assertTrue(int(blocked.headers.get("retry-after", "0")) >= 1)

                crafted_report = _minimal_report(input_source="../../<script>alert(1)</script>evil.wav")
                for _ in range(2):
                    pdf_res = requests.post(f"{base_url}/api/export-report-pdf", json=crafted_report, timeout=5.0)
                    self.assertEqual(pdf_res.status_code, 200)
                    self.assertTrue(pdf_res.content.startswith(b"%PDF-"))
                pdf_blocked = requests.post(f"{base_url}/api/export-report-pdf", json=crafted_report, timeout=5.0)
                self.assertEqual(pdf_blocked.status_code, 429)

                direct_pdf = build_forensic_pdf_bytes(crafted_report)
                self.assertTrue(direct_pdf.startswith(b"%PDF-"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
