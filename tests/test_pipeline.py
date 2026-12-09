"""Automated test suite for VERITAS pipeline, backend API, and WebSocket stream."""

from __future__ import annotations

import asyncio
import base64
import io
import json
import socket
import sys
import threading
import time
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import requests
import soundfile as sf
import uvicorn
import websockets

from backend.app import SessionLLRAggregator, app, classify_verdict_band
from ml.challenge import ChallengeManager
from ml.explain import ExplainabilityEngine
from ml.extract_features import (
    TARGET_SAMPLE_RATE,
    apply_telephony_bandpass,
    extract_features_from_array,
    extract_features_from_file,
)
from ml.generate_test_sample import generate_human_like_clip, generate_synthetic_like_clip
from ml.inference import DEFAULT_TEMPERATURE, SILENCE_RMS_THRESHOLD, VeritasDetector
from ml.prosody import ProsodyTracker


def _encode_wav_b64(audio: np.ndarray, sr: int = TARGET_SAMPLE_RATE) -> str:
    buf = io.BytesIO()
    sf.write(buf, audio, sr, format="WAV", subtype="PCM_16")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class TestFeatureExtraction(unittest.TestCase):
    def test_extract_features_human_and_synthetic_shapes(self) -> None:
        human = generate_human_like_clip(duration_sec=4.0, sample_rate=TARGET_SAMPLE_RATE)
        synth = generate_synthetic_like_clip(duration_sec=4.0, sample_rate=TARGET_SAMPLE_RATE)

        for clip, telephony in ((human, False), (synth, False), (human, True)):
            res = extract_features_from_array(clip, sample_rate=TARGET_SAMPLE_RATE, telephony=telephony)
            self.assertEqual(res["sample_rate"], 16000)
            self.assertEqual(res["telephony"], telephony)
            self.assertEqual(res["num_windows"], 3)
            self.assertGreater(res["avg_latency_ms"], 0.0)
            for win in res["windows"]:
                self.assertEqual(win["lfcc"].shape, (198, 20))
                self.assertEqual(win["cqcc"].shape, (198, 20))
                self.assertEqual(win["phase_mgd"].shape, (198, 20))
                self.assertEqual(win["stacked"].shape, (198, 60))
                self.assertTrue(np.all(np.isfinite(win["stacked"])))

    def test_short_clip_padding_and_file_loading(self) -> None:
        short_clip = generate_human_like_clip(duration_sec=0.8, sample_rate=TARGET_SAMPLE_RATE)
        res = extract_features_from_array(short_clip, sample_rate=TARGET_SAMPLE_RATE)
        self.assertEqual(res["num_windows"], 1)
        self.assertEqual(res["windows"][0]["stacked"].shape, (198, 60))

        sample_file = PROJECT_ROOT / "samples" / "sample_human_like.wav"
        if sample_file.is_file():
            file_res = extract_features_from_file(sample_file, telephony=True)
            self.assertEqual(file_res["num_windows"], 3)

    def test_telephony_bandpass_attenuation(self) -> None:
        t = np.linspace(0.0, 2.0, 2 * TARGET_SAMPLE_RATE, endpoint=False)
        out_of_band = np.sin(2.0 * np.pi * 6000.0 * t).astype(np.float32)
        in_band = np.sin(2.0 * np.pi * 1000.0 * t).astype(np.float32)

        filt_out = apply_telephony_bandpass(out_of_band, sample_rate=TARGET_SAMPLE_RATE)
        filt_in = apply_telephony_bandpass(in_band, sample_rate=TARGET_SAMPLE_RATE)

        self.assertLess(float(np.sqrt(np.mean(filt_out ** 2))), 0.05)
        self.assertGreater(float(np.sqrt(np.mean(filt_in ** 2))), 0.5)


class TestInferenceAndExplainability(unittest.TestCase):
    def test_veritas_detector_scores_and_fallback(self) -> None:
        detector = VeritasDetector()
        human = generate_human_like_clip(duration_sec=2.0, sample_rate=TARGET_SAMPLE_RATE)
        synth = generate_synthetic_like_clip(duration_sec=2.0, sample_rate=TARGET_SAMPLE_RATE)

        res_h = detector.predict_window(human, sample_rate=TARGET_SAMPLE_RATE, telephony=False)
        res_s = detector.predict_window(synth, sample_rate=TARGET_SAMPLE_RATE, telephony=True)

        for res in (res_h, res_s):
            self.assertGreaterEqual(res["risk_score"], 0.0)
            self.assertLessEqual(res["risk_score"], 1.0)
            self.assertIn(res["label"], {"genuine", "synthetic"})
            self.assertGreater(res["inference_ms"], 0.0)

        if detector.backend.startswith("onnx"):
            self.assertLess(res_h["risk_score"], res_s["risk_score"])

        # Heuristic fallback when ONNX files do not exist
        fallback = VeritasDetector(
            int8_model_path=PROJECT_ROOT / "ml" / "artifacts" / "missing_int8.onnx",
            fp32_model_path=PROJECT_ROOT / "ml" / "artifacts" / "missing_fp32.onnx",
        )
        self.assertEqual(fallback.backend, "heuristic")
        fb_res = fallback.predict_window(synth, sample_rate=TARGET_SAMPLE_RATE)
        self.assertGreaterEqual(fb_res["risk_score"], 0.0)
        self.assertLessEqual(fb_res["risk_score"], 1.0)

    def test_explainability_telephony_masking(self) -> None:
        detector = VeritasDetector()
        explainer = ExplainabilityEngine()
        clip = generate_synthetic_like_clip(duration_sec=2.0, sample_rate=TARGET_SAMPLE_RATE)
        pred = detector.predict_window(clip, telephony=True, return_features=True)
        exp = explainer.explain_window(pred["_window"], pred["_stacked"], telephony=True)

        self.assertEqual(len(exp["heatmap"]), 6)
        self.assertEqual(len(exp["heatmap"][0]), 24)
        self.assertEqual(exp["band_importance"]["0–300 Hz (Sub-bass / F0)"], 0.0)
        self.assertEqual(exp["band_importance"]["5500–8000 Hz (High Harmonics)"], 0.0)

    def test_silence_gate_and_temperature_llr(self) -> None:
        detector = VeritasDetector(calibration_path=None, temperature=DEFAULT_TEMPERATURE)
        self.assertEqual(detector.temperature, DEFAULT_TEMPERATURE)
        self.assertEqual(detector.silence_rms_threshold, SILENCE_RMS_THRESHOLD)

        prod_detector = VeritasDetector(require_int8=True, require_calibration=True)
        self.assertEqual(prod_detector.backend, "onnx_int8")
        self.assertTrue(prod_detector.calibration_loaded)
        self.assertGreater(prod_detector.temperature, 0.0)
        self.assertGreater(prod_detector.threshold, 0.0)

        near_silence = np.full(TARGET_SAMPLE_RATE * 2, 0.002, dtype=np.float32)
        sil_res = detector.predict_window(near_silence, sample_rate=TARGET_SAMPLE_RATE)
        self.assertTrue(sil_res["is_silence"])
        self.assertEqual(sil_res["label"], "silence")
        self.assertLess(sil_res["rms"], 0.008)

        synth = generate_synthetic_like_clip(duration_sec=2.0, sample_rate=TARGET_SAMPLE_RATE)
        act_res = detector.predict_window(synth, sample_rate=TARGET_SAMPLE_RATE)
        self.assertFalse(act_res["is_silence"])
        self.assertGreaterEqual(act_res["rms"], 0.008)
        expected_p = 1.0 / (1.0 + np.exp(act_res["llr"]))
        self.assertAlmostEqual(act_res["risk_score"], expected_p, places=3)

    def test_trimmed_mean_llr_and_three_tier_bands(self) -> None:
        agg = SessionLLRAggregator()
        # 10 active windows where 1 extreme high and 1 extreme low outlier should be trimmed
        for val in (-10.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 10.0):
            out = agg.update(val)
        self.assertEqual(out["active_windows"], 10)
        self.assertAlmostEqual(out["trimmed_mean_llr"], 2.0, places=3)

        self.assertEqual(classify_verdict_band(0.20), ("trusted", "GENUINE"))
        self.assertEqual(classify_verdict_band(0.45), ("elevated_risk", "SUSPICIOUS"))
        self.assertEqual(classify_verdict_band(0.75), ("high_risk", "SYNTHETIC_SPOOF"))

        # Tightened tandem gate: isolated 0.80 must NOT trigger; 2 consecutive >=0.78 OR single >=0.88 MUST trigger in short sessions
        t_agg = SessionLLRAggregator()
        self.assertFalse(t_agg.update(-1.386, raw_p_spoof=0.80)["tandem_triggered"])
        self.assertFalse(t_agg.update(1.0, raw_p_spoof=0.27)["tandem_triggered"])
        self.assertFalse(t_agg.update(-1.386, raw_p_spoof=0.80)["tandem_triggered"])
        self.assertTrue(t_agg.update(-1.386, raw_p_spoof=0.80)["tandem_triggered"])
        t_agg2 = SessionLLRAggregator()
        self.assertTrue(t_agg2.update(-2.197, raw_p_spoof=0.90)["tandem_triggered"])

        # Long genuine session (~41 windows, ~5.3% trimmed spoof) with an isolated spike must NOT stay latched as tandem spoof
        long_gen = SessionLLRAggregator()
        for _ in range(10):
            long_gen.update(2.88, raw_p_spoof=0.053)
        long_gen.update(-2.4, raw_p_spoof=0.917)
        for _ in range(30):
            out_long = long_gen.update(2.88, raw_p_spoof=0.053)
        self.assertEqual(out_long["active_windows"], 41)
        self.assertLess(out_long["trimmed_p_spoof"], 0.10)
        self.assertFalse(out_long["tandem_triggered"])


class TestProsodyAndChallenge(unittest.TestCase):
    def test_prosody_tracker_stateful_updates(self) -> None:
        tracker = ProsodyTracker(sample_rate=TARGET_SAMPLE_RATE)
        human = generate_human_like_clip(duration_sec=2.0, sample_rate=TARGET_SAMPLE_RATE)
        synth = generate_synthetic_like_clip(duration_sec=2.0, sample_rate=TARGET_SAMPLE_RATE)

        h_out = tracker.update(human, sample_rate=TARGET_SAMPLE_RATE)
        self.assertGreaterEqual(h_out["prosody_risk"], 0.0)
        self.assertLessEqual(h_out["prosody_risk"], 1.0)
        self.assertEqual(h_out["metrics"]["windows_observed"], 1)

        tracker.reset()
        self.assertEqual(tracker.window_count, 0)

        s_out = tracker.update(synth, sample_rate=TARGET_SAMPLE_RATE)
        self.assertIn("flat_pitch_contour", s_out["notes"])
        self.assertGreater(s_out["prosody_risk"], h_out["prosody_risk"])

    def test_challenge_manager_issue_verify_expiry(self) -> None:
        mgr = ChallengeManager(default_ttl_seconds=60)
        human = generate_human_like_clip(duration_sec=2.5, sample_rate=TARGET_SAMPLE_RATE)
        wav_b64 = _encode_wav_b64(human)

        # Issue and verify with matching transcript_hint
        ch = mgr.issue_challenge()
        res_ok = mgr.verify_challenge(ch["challenge_id"], audio_b64=wav_b64, transcript_hint=ch["phrase"])
        self.assertTrue(res_ok["verified"])
        self.assertGreaterEqual(res_ok["confidence"], 0.65)

        # Replay of used challenge must fail
        res_replay = mgr.verify_challenge(ch["challenge_id"], audio_b64=wav_b64, transcript_hint=ch["phrase"])
        self.assertFalse(res_replay["verified"])
        self.assertEqual(res_replay["notes"], "challenge_already_used")

        # Unknown challenge ID
        res_unknown = mgr.verify_challenge("does-not-exist", audio_b64=wav_b64)
        self.assertFalse(res_unknown["verified"])
        self.assertEqual(res_unknown["notes"], "challenge_not_found")

        # Expired challenge
        ch_exp = mgr.issue_challenge(ttl_seconds=1)
        mgr._challenges[ch_exp["challenge_id"]].expires_at = time.time() - 5.0
        res_exp = mgr.verify_challenge(ch_exp["challenge_id"], audio_b64=wav_b64)
        self.assertFalse(res_exp["verified"])
        self.assertEqual(res_exp["notes"], "challenge_expired")

        # Fallback path without transcript_hint must never crash
        ch_fb = mgr.issue_challenge()
        res_fb = mgr.verify_challenge(ch_fb["challenge_id"], audio_b64=wav_b64)
        self.assertIn("verified", res_fb)
        self.assertIn("confidence", res_fb)


class TestFastAPIBackend(unittest.TestCase):
    def test_http_and_ws_roundtrip(self) -> None:
        port = _find_free_port()
        base_url = f"http://127.0.0.1:{port}"
        ws_url = f"ws://127.0.0.1:{port}/ws/stream"
        server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
        thread = threading.Thread(target=server.run, daemon=True)
        thread.start()

        try:
            health = None
            for _ in range(50):
                try:
                    r = requests.get(f"{base_url}/health", timeout=2.0)
                    if r.status_code == 200:
                        health = r.json()
                        break
                except Exception:
                    time.sleep(0.1)
            self.assertIsNotNone(health)
            self.assertEqual(health["status"], "ok")

            # Frontend client status route (/api/status) and platform/Render probes (/ and /health)
            status_get = requests.get(f"{base_url}/api/status", timeout=2.0)
            self.assertEqual(status_get.status_code, 200)
            self.assertEqual(status_get.json()["status"], "ok")
            self.assertEqual(status_get.headers.get("cache-control"), "no-store")

            status_head = requests.head(f"{base_url}/api/status", timeout=2.0)
            self.assertEqual(status_head.status_code, 200)
            self.assertEqual(status_head.content, b"")

            # Platform/Render health probes send HEAD as well as GET on / and /health
            head_health = requests.head(f"{base_url}/health", timeout=2.0)
            self.assertEqual(head_health.status_code, 200)
            self.assertEqual(head_health.content, b"")
            self.assertEqual(head_health.headers.get("cache-control"), "no-store")

            get_root = requests.get(f"{base_url}/", timeout=2.0)
            self.assertEqual(get_root.status_code, 200)
            self.assertIn("VERITAS", get_root.text)

            head_root = requests.head(f"{base_url}/", timeout=2.0)
            self.assertEqual(head_root.status_code, 200)
            self.assertEqual(head_root.content, b"")

            ch = requests.post(f"{base_url}/challenge/issue", json={"ttl_seconds": 60}, timeout=3.0).json()
            human = generate_human_like_clip(duration_sec=2.0, sample_rate=TARGET_SAMPLE_RATE)
            wav_b64 = _encode_wav_b64(human)

            ver = requests.post(
                f"{base_url}/challenge/verify",
                json={"challenge_id": ch["challenge_id"], "audio_b64": wav_b64, "transcript_hint": ch["phrase"]},
                timeout=5.0,
            ).json()
            self.assertTrue(ver["verified"])
            self.assertFalse(ver["tandem_rejected"])

            # Tandem gating: synthetic spoof with Layer 1 P_spoof >= 0.88 must be rejected even if transcript matches
            ch_spoof = requests.post(f"{base_url}/challenge/issue", json={"ttl_seconds": 60}, timeout=3.0).json()
            synth = generate_synthetic_like_clip(duration_sec=2.0, sample_rate=TARGET_SAMPLE_RATE)
            synth_b64 = _encode_wav_b64(synth)
            ver_spoof = requests.post(
                f"{base_url}/challenge/verify",
                json={
                    "challenge_id": ch_spoof["challenge_id"],
                    "audio_b64": synth_b64,
                    "transcript_hint": ch_spoof["phrase"],
                },
                timeout=5.0,
            ).json()
            if ver_spoof.get("acoustic_risk", 0.0) >= 0.88:
                self.assertFalse(ver_spoof["verified"])
                self.assertTrue(ver_spoof["tandem_rejected"])

            dec = requests.post(
                f"{base_url}/api/analyze-file",
                json={"filename": "upload_test.wav", "audio_b64": wav_b64},
                timeout=5.0,
            ).json()
            self.assertEqual(dec["sample_rate"], TARGET_SAMPLE_RATE)
            self.assertAlmostEqual(dec["duration_sec"], 2.0, delta=0.1)
            self.assertTrue(len(dec["pcm16_b64"]) > 0)

            pdf_resp = requests.post(
                f"{base_url}/api/export-report-pdf",
                json={
                    "session_metadata": {
                        "generated_at_iso": "2026-12-07T21:15:00Z",
                        "input_source": "very_long_test_clip_03_urgent_transfer_us_male_impersonation_audit.mp3",
                        "duration_sec": 4.0,
                        "sample_rate": 16000,
                        "native_sample_rate": 24000,
                        "hop_sec": 0.5,
                        "telephony_filter_enabled": False,
                        "model_artifact": "veritas_model_int8.onnx",
                        "backend": "onnx_int8",
                        "calibration": {
                            "temperature": 0.9399,
                            "silence_rms_threshold": 0.008,
                            "spoof_alert_threshold": 0.511558,
                            "ema_smoothing_window": 3,
                        },
                    },
                    "verdict": {
                        "final_verdict": "GENUINE",
                        "overall_risk_score": 0.082,
                        "tandem_rejected": False,
                        "trimmed_mean_llr": 2.41,
                        "trimmed_p_spoof": 0.082,
                        "active_voiced_windows": 5,
                        "silence_windows_gated": 1,
                    },
                    "layer1_acoustic": {
                        "avg_inference_ms": 74.2,
                        "windows": [
                            {
                                "window_index": 0,
                                "start_sec": 0.0,
                                "end_sec": 2.0,
                                "rms": 0.12,
                                "llr": 2.41,
                                "acoustic_p_spoof": 0.082,
                                "ema_p_spoof": 0.082,
                                "fused_risk": 0.082,
                                "label": "genuine",
                                "inference_ms": 74.2,
                            }
                        ],
                    },
                    "layer2_prosody": {
                        "prosody_risk": 0.05,
                        "summary": "normal_variation",
                        "metrics": {"f0_mean_hz": 130.0, "f0_std_hz": 12.0, "rolling_f0_std_hz": 9.5, "syllable_rate_hz": 3.2, "energy_cv": 0.41, "pause_regularity": 0.18},
                    },
                    "layer3_challenge_response": {"executed": False},
                },
                timeout=5.0,
            )
            self.assertEqual(pdf_resp.status_code, 200)
            self.assertEqual(pdf_resp.headers.get("content-type"), "application/pdf")
            self.assertTrue(pdf_resp.content.startswith(b"%PDF-"))

            report_html = requests.get(f"{base_url}/report", timeout=5.0)
            self.assertEqual(report_html.status_code, 200)
            self.assertIn("Forensic Voice Authentication Report", report_html.text)

            async def _ws_roundtrip() -> None:
                async with websockets.connect(ws_url, max_size=4 * 1024 * 1024) as ws:
                    await ws.send(json.dumps({"audio_b64": wav_b64, "sample_rate": TARGET_SAMPLE_RATE, "telephony": False}))
                    msg = json.loads(await ws.recv())
                    self.assertEqual(msg["type"], "analysis_result")
                    self.assertIn(msg["status"], {"trusted", "elevated_risk", "high_risk"})
                    self.assertIn("window_sec", msg)
                    self.assertIn("layer1_acoustic", msg)
                    self.assertIn("layer2_prosody", msg)
                    self.assertIn("explainability", msg)

                    await ws.send(json.dumps({"type": "ping"}))
                    pong = json.loads(await ws.recv())
                    self.assertEqual(pong["type"], "pong")

                    await ws.send("not-valid-json")
                    err_msg = json.loads(await ws.recv())
                    self.assertEqual(err_msg["type"], "error")

                    await ws.send(json.dumps({"type": "reset_session"}))
                    ack = json.loads(await ws.recv())
                    self.assertEqual(ack["type"], "session_reset")

            asyncio.run(_ws_roundtrip())
        finally:
            server.should_exit = True
            thread.join(timeout=5.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
