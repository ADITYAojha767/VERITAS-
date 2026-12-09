"""Backend integration tests verifying INT8 ONNX + calibration startup and real dataset scoring."""

from __future__ import annotations

import asyncio
import base64
import csv
import json
import shutil
import socket
import sys
import tempfile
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

from backend.app import EVAL_HOP_SEC, TRIM_FRACTION, SessionLLRAggregator, compute_calibrated_genuine_max, create_app
from backend.pattern_memory import PatternMemoryConfig, PatternMemoryStore
from ml.extract_features import DEFAULT_WINDOW_SEC, TARGET_SAMPLE_RATE, load_audio, slice_sliding_windows
from ml.generate_test_sample import generate_human_like_clip, generate_synthetic_like_clip
from ml.inference import DEFAULT_ARTIFACTS_DIR, VeritasDetector, load_calibration_config


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _audio_file_to_wav_b64(path: Path) -> str:
    audio, sr = load_audio(path, target_sr=TARGET_SAMPLE_RATE)
    import io

    buf = io.BytesIO()
    sf.write(buf, audio, sr, format="WAV", subtype="PCM_16")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _pcm_to_wav_b64(audio: np.ndarray, sr: int = TARGET_SAMPLE_RATE) -> str:
    import io

    buf = io.BytesIO()
    sf.write(buf, audio, sr, format="WAV", subtype="PCM_16")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _select_prepared_test_clip(label: str) -> Path | None:
    """Return the first available local test clip for a label when prepared_dataset exists locally."""
    for manifest_name in ("manifest_balanced.csv", "manifest.csv"):
        manifest_path = PROJECT_ROOT / "prepared_dataset" / manifest_name
        if not manifest_path.is_file():
            continue
        base_dir = manifest_path.parent
        with manifest_path.open("r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                if row["split"] != "test" or row["label"] != label:
                    continue
                raw_p = Path(row["audio_path"])
                full_p = raw_p if raw_p.is_absolute() else (base_dir / raw_p)
                if full_p.is_file():
                    return full_p
    return None


class TestBackendProductionIntegration(unittest.TestCase):
    def test_startup_fails_loudly_when_artifacts_or_calibration_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            # Missing both INT8 ONNX model and calibration.json
            with self.assertRaises(FileNotFoundError):
                create_app(artifacts_dir=tmp_dir)

            # Copy calibration only, missing INT8 ONNX model
            shutil.copy2(DEFAULT_ARTIFACTS_DIR / "calibration.json", tmp_dir / "calibration.json")
            with self.assertRaises(FileNotFoundError):
                create_app(artifacts_dir=tmp_dir)

        with tempfile.TemporaryDirectory() as tmp2:
            tmp_dir2 = Path(tmp2)
            shutil.copy2(DEFAULT_ARTIFACTS_DIR / "veritas_model_int8.onnx", tmp_dir2 / "veritas_model_int8.onnx")
            # Missing calibration.json with valid INT8 ONNX
            with self.assertRaises(FileNotFoundError):
                create_app(artifacts_dir=tmp_dir2)

            # Malformed calibration values must fail instead of falling back silently
            (tmp_dir2 / "calibration.json").write_text(
                json.dumps({"temperature": -1.0, "calibrated_threshold": 0.5}),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                create_app(artifacts_dir=tmp_dir2)

    def test_live_api_real_clips_calibration_alignment_http_and_ws(self) -> None:
        cal = load_calibration_config(DEFAULT_ARTIFACTS_DIR / "calibration.json")
        pm_tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(pm_tmpdir.cleanup)
        isolated_store = PatternMemoryStore(
            PatternMemoryConfig(store_path=Path(pm_tmpdir.name) / "patterns.json", supabase_url=None, supabase_key=None)
        )
        prod_app = create_app(artifacts_dir=DEFAULT_ARTIFACTS_DIR, pattern_store=isolated_store)

        genuine_path = _select_prepared_test_clip("genuine")
        spoof_path = _select_prepared_test_clip("synthetic_spoof")
        has_local_dataset = genuine_path is not None and spoof_path is not None

        port = _find_free_port()
        base_url = f"http://127.0.0.1:{port}"
        ws_url = f"ws://127.0.0.1:{port}/ws/stream"
        server = uvicorn.Server(uvicorn.Config(prod_app, host="127.0.0.1", port=port, log_level="warning"))
        thread = threading.Thread(target=server.run, daemon=True)
        thread.start()

        try:
            health = None
            for _ in range(50):
                try:
                    resp = requests.get(f"{base_url}/health", timeout=2.0)
                    if resp.status_code == 200:
                        health = resp.json()
                        break
                except Exception:
                    time.sleep(0.1)

            self.assertIsNotNone(health)
            assert health is not None
            self.assertEqual(health["status"], "ok")
            self.assertTrue(health["model_loaded"])
            self.assertEqual(health["backend"], "onnx_int8")
            self.assertTrue(health["calibration_loaded"])
            self.assertEqual(health["model_artifact"], "veritas_model_int8.onnx")
            self.assertAlmostEqual(health["temperature"], cal["temperature"], places=4)
            self.assertAlmostEqual(health["calibrated_threshold"], cal["calibrated_threshold"], places=6)
            self.assertAlmostEqual(
                health["calibrated_genuine_max"],
                compute_calibrated_genuine_max(cal["calibrated_threshold"]),
                places=3,
            )
            self.assertGreaterEqual(health["tandem_l1_reject_threshold"], 0.88)
            self.assertEqual(health["tandem_consecutive_windows"], 2)

            # Offline reference detector using identical artifacts for mathematical alignment check
            ref_detector = VeritasDetector(require_int8=True, require_calibration=True)

            # 1. Score genuine audio clip via POST /api/score and WS /ws/stream
            if genuine_path is not None:
                gen_audio, gen_sr = load_audio(genuine_path, target_sr=TARGET_SAMPLE_RATE)
                gen_name = genuine_path.name
            else:
                gen_sr = TARGET_SAMPLE_RATE
                gen_audio = generate_human_like_clip(duration_sec=4.0, sample_rate=gen_sr)
                gen_name = "synthetic_human_like_test.wav"

            genuine_b64 = _pcm_to_wav_b64(gen_audio, gen_sr)
            gen_resp = requests.post(
                f"{base_url}/api/score",
                json={"audio_b64": genuine_b64, "filename": gen_name, "max_windows": 5},
                timeout=10.0,
            )
            self.assertEqual(gen_resp.status_code, 200)
            gen_json = gen_resp.json()
            self.assertEqual(gen_json["backend"], "onnx_int8")
            self.assertAlmostEqual(gen_json["temperature"], cal["temperature"], places=4)
            self.assertAlmostEqual(gen_json["calibrated_threshold"], cal["calibrated_threshold"], places=6)
            if has_local_dataset:
                self.assertEqual(gen_json["verdict"], "GENUINE")
                self.assertEqual(gen_json["calibrated_label"], "genuine")
                self.assertLess(gen_json["risk_score"], cal["calibrated_threshold"])

            # Verify exact window-by-window / trimmed-mean match against offline reference
            gen_wins = [
                w
                for w in slice_sliding_windows(gen_audio, gen_sr, DEFAULT_WINDOW_SEC, EVAL_HOP_SEC)
                if float(np.sqrt(np.mean(w[0] ** 2))) >= ref_detector.silence_rms_threshold
            ]
            idx_sel = np.linspace(0, len(gen_wins) - 1, num=min(5, len(gen_wins)), dtype=int)
            ref_agg = SessionLLRAggregator(trim_fraction=TRIM_FRACTION)
            ref_state = None
            for idx in idx_sel:
                r_win = ref_detector.predict_window(gen_wins[int(idx)][0], sample_rate=gen_sr)
                if not r_win["is_silence"]:
                    ref_state = ref_agg.update(r_win["llr"])
            assert ref_state is not None
            self.assertAlmostEqual(gen_json["trimmed_mean_llr"], ref_state["trimmed_mean_llr"], places=4)
            self.assertAlmostEqual(gen_json["risk_score"], ref_state["trimmed_p_spoof"], places=4)

            # 2. Score synthetic_spoof clip via POST /api/score
            if spoof_path is not None:
                spoof_audio, spoof_sr = load_audio(spoof_path, target_sr=TARGET_SAMPLE_RATE)
                spoof_name = spoof_path.name
            else:
                spoof_sr = TARGET_SAMPLE_RATE
                spoof_audio = generate_synthetic_like_clip(duration_sec=4.0, sample_rate=spoof_sr)
                spoof_name = "synthetic_spoof_test.wav"

            spoof_b64 = _pcm_to_wav_b64(spoof_audio, spoof_sr)
            spoof_resp = requests.post(
                f"{base_url}/api/score",
                json={"audio_b64": spoof_b64, "filename": spoof_name, "max_windows": 5},
                timeout=10.0,
            )
            self.assertEqual(spoof_resp.status_code, 200)
            spoof_json = spoof_resp.json()
            self.assertEqual(spoof_json["backend"], "onnx_int8")
            if has_local_dataset:
                self.assertEqual(spoof_json["verdict"], "SYNTHETIC_SPOOF")
                self.assertEqual(spoof_json["calibrated_label"], "synthetic_spoof")
                self.assertGreaterEqual(spoof_json["risk_score"], cal["calibrated_threshold"])

            # 3. Verify WS /ws/stream uses identical windowing/aggregation to POST /api/score
            spoof_wins = [
                w
                for w in slice_sliding_windows(spoof_audio, spoof_sr, DEFAULT_WINDOW_SEC, EVAL_HOP_SEC)
                if float(np.sqrt(np.mean(w[0] ** 2))) >= ref_detector.silence_rms_threshold
            ]
            sp_idx = np.linspace(0, len(spoof_wins) - 1, num=min(5, len(spoof_wins)), dtype=int)

            async def _ws_verify() -> None:
                async with websockets.connect(ws_url, max_size=4 * 1024 * 1024) as ws:
                    ws_last = None
                    for idx in sp_idx:
                        win_pcm, s_sec, e_sec = spoof_wins[int(idx)]
                        import io

                        buf = io.BytesIO()
                        sf.write(buf, win_pcm, spoof_sr, format="WAV", subtype="PCM_16")
                        win_b64 = base64.b64encode(buf.getvalue()).decode("ascii")
                        await ws.send(
                            json.dumps(
                                {
                                    "audio_b64": win_b64,
                                    "sample_rate": spoof_sr,
                                    "telephony": False,
                                    "window_sec": [s_sec, e_sec],
                                }
                            )
                        )
                        ws_last = json.loads(await ws.recv())
                    assert ws_last is not None
                    self.assertEqual(ws_last["type"], "analysis_result")
                    self.assertEqual(ws_last["layer1_acoustic"]["backend"], "onnx_int8")
                    self.assertAlmostEqual(ws_last["layer1_acoustic"]["temperature"], cal["temperature"], places=4)
                    self.assertAlmostEqual(ws_last["calibrated_threshold"], cal["calibrated_threshold"], places=6)
                    self.assertAlmostEqual(ws_last["aggregation"]["trimmed_p_spoof"], spoof_json["risk_score"], places=4)
                    self.assertGreaterEqual(ws_last["risk_score"], ws_last["aggregation"]["trimmed_p_spoof"])
                    if has_local_dataset:
                        self.assertEqual(ws_last["verdict"], "SYNTHETIC_SPOOF")
                        self.assertEqual(ws_last["calibrated_verdict"], "SYNTHETIC_SPOOF")
                    else:
                        self.assertIn(ws_last["verdict"], {"GENUINE", "SUSPICIOUS", "SYNTHETIC_SPOOF"})

            asyncio.run(_ws_verify())
        finally:
            server.should_exit = True
            thread.join(timeout=5.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
