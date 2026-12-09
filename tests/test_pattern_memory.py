"""Unit and integration tests for VERITAS acoustic failure-pattern memory and verdict feedback."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import io
import json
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
import websockets

from backend.app import create_app
from backend.pattern_memory import (
    FINGERPRINT_DIM,
    PatternMemoryConfig,
    PatternMemoryStore,
    extract_acoustic_fingerprint,
)
from backend.security import SecurityConfig
from ml.extract_features import TARGET_SAMPLE_RATE
from ml.generate_test_sample import generate_human_like_clip, generate_synthetic_like_clip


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


def _audio_to_wav_b64(audio: np.ndarray, sample_rate: int = TARGET_SAMPLE_RATE) -> str:
    buf = io.BytesIO()
    sf.write(buf, audio, sample_rate, format="WAV", subtype="PCM_16")
    return base64.b64encode(buf.getvalue()).decode("ascii")


class TestPatternMemoryUnit(unittest.TestCase):
    def test_fingerprint_extraction_and_traits(self) -> None:
        audio = generate_synthetic_like_clip(duration_sec=2.0, sample_rate=TARGET_SAMPLE_RATE)
        stacked = np.random.default_rng(7).normal(0.0, 0.5, size=(198, 60)).astype(np.float32)
        fp, traits = extract_acoustic_fingerprint(
            audio,
            stacked_features=stacked,
            prosody_metrics={"f0_mean_hz": 125.0, "f0_std_hz": 3.5, "pause_regularity": 0.72},
            model_risk=0.45,
            llr=0.2,
            telephony=True,
        )
        self.assertEqual(len(fp), FINGERPRINT_DIM)
        norm = float(np.linalg.norm(np.asarray(fp)))
        self.assertAlmostEqual(norm, 1.0, places=3)
        self.assertIn("vocoder high-band roll-off", traits)
        self.assertIn("low pitch jitter", traits)

    def test_anti_poisoning_consensus_bounded_adjustment_and_cap(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            store_path = Path(tmpdir) / "patterns.json"
            cfg = PatternMemoryConfig(
                store_path=store_path,
                max_patterns=3,
                similarity_threshold=0.95,
                max_confidence_adjustment=0.14,
                consensus_threshold=2,
                reviewer_token="secret-reviewer-key",
            )
            store = PatternMemoryStore(cfg)

            audio_spoof = generate_synthetic_like_clip(duration_sec=2.0, sample_rate=TARGET_SAMPLE_RATE)
            fp_spoof, traits_spoof = extract_acoustic_fingerprint(
                audio_spoof,
                prosody_metrics={"f0_std_hz": 2.5},
                model_risk=0.48,
                llr=0.08,
            )

            aid_1 = store.cache_analysis(
                fingerprint=fp_spoof,
                traits=traits_spoof,
                predicted_label="real",
                model_risk=0.48,
                adjusted_risk=0.48,
                llr=0.08,
            )

            # Public unauthenticated submission stays pending and does NOT affect live inference
            pub_res = store.record_feedback(
                analysis_id=aid_1,
                accurate=False,
                actual_label="spoof",
                tag="tts_clone",
                notes="Public report",
                consent=True,
                reviewer_token="wrong-token",
                client_key="client-A",
            )
            self.assertTrue(pub_res["saved"])
            self.assertEqual(pub_res["status"], "pending")
            self.assertFalse(pub_res["trusted"])

            no_match = store.match_patterns(fp_spoof, base_risk_score=0.48)
            self.assertFalse(no_match["matched"])
            self.assertEqual(no_match["confidence_adjustment"], 0.0)

            # Same client cannot inflate consensus
            dup_res = store.record_feedback(
                analysis_id=aid_1,
                accurate=False,
                actual_label="spoof",
                consent=True,
                client_key="client-A",
            )
            self.assertEqual(dup_res["status"], "pending")
            self.assertEqual(dup_res["report_count"], 1)

            # Reviewer token activates immediately and enables bounded positive calibration
            rev_res = store.record_feedback(
                analysis_id=aid_1,
                accurate=False,
                actual_label="spoof",
                tag="tts_clone",
                consent=True,
                reviewer_token="secret-reviewer-key",
                client_key="reviewer",
            )
            self.assertEqual(rev_res["status"], "active")
            self.assertTrue(rev_res["trusted"])

            match = store.match_patterns(fp_spoof, base_risk_score=0.48)
            self.assertTrue(match["matched"])
            self.assertEqual(match["matched_pattern_count"], 1)
            self.assertGreaterEqual(match["similarity"], 0.99)
            self.assertGreater(match["confidence_adjustment"], 0.0)
            self.assertLessEqual(match["confidence_adjustment"], 0.14)
            self.assertGreater(match["adjusted_risk_score"], 0.48)
            self.assertIn("similarity", match["pattern_note"])

            # Distinct real sample with low similarity does not falsely match
            audio_human = generate_human_like_clip(duration_sec=2.0, sample_rate=TARGET_SAMPLE_RATE)
            fp_human, _ = extract_acoustic_fingerprint(
                audio_human,
                prosody_metrics={"f0_std_hz": 28.0, "energy_cv": 0.65},
                model_risk=0.10,
                llr=2.2,
            )
            orthogonal_fp = [-x if i % 2 == 0 else x for i, x in enumerate(fp_spoof)]
            unrelated_match = store.match_patterns(orthogonal_fp, base_risk_score=0.20)
            self.assertFalse(unrelated_match["matched"])

            # Verify max_patterns cap (3) trims excess entries cleanly
            for i in range(4):
                synth_vec = [0.0] * FINGERPRINT_DIM
                synth_vec[i % FINGERPRINT_DIM] = 1.0
                aid_i = store.cache_analysis(
                    fingerprint=synth_vec,
                    traits=["low vocal entropy"],
                    predicted_label="spoof",
                    model_risk=0.7,
                    adjusted_risk=0.7,
                    llr=-0.8,
                )
                store.record_feedback(
                    analysis_id=aid_i,
                    accurate=False,
                    actual_label="real",
                    consent=True,
                    client_key=f"anon-{i}",
                )
            self.assertLessEqual(store.stats()["total_patterns"], 3)

    def test_supabase_hard_case_patterns_schema_and_sync(self) -> None:
        from unittest import mock

        captured_reqs: list[tuple[str, str, dict | None]] = []

        class _FakeResp:
            def __init__(self, body: bytes):
                self._body = body

            def read(self) -> bytes:
                return self._body

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

        def _fake_urlopen(req, timeout=4.0):
            body = json.loads(req.data.decode("utf-8")) if req.data else None
            captured_reqs.append((req.get_method(), req.full_url, body))
            if req.get_method() == "GET":
                return _FakeResp(
                    json.dumps(
                        [
                            {
                                "analysis_id": "remote_aid_001",
                                "status": "active",
                                "predicted_label": "real",
                                "actual_label": "spoof",
                                "model_score": 0.42,
                                "fingerprint": [round(1.0 / np.sqrt(FINGERPRINT_DIM), 5)] * FINGERPRINT_DIM,
                                "dominant_traits": ["vocoder high-band roll-off"],
                                "tag": "tts_clone",
                                "notes": "Synced from Supabase",
                                "consent": True,
                            }
                        ]
                    ).encode("utf-8")
                )
            return _FakeResp(b"")

        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = PatternMemoryConfig(
                store_path=Path(tmpdir) / "patterns.json",
                reviewer_token="rev-tok",
                supabase_url="https://example.supabase.co",
                supabase_key="service-role-key",
            )
            with mock.patch("backend.pattern_memory.urllib.request.urlopen", side_effect=_fake_urlopen):
                store = PatternMemoryStore(cfg)
                self.assertEqual(store.stats()["active_patterns"], 1)
                self.assertTrue(captured_reqs[0][1].startswith("https://example.supabase.co/rest/v1/hard_case_patterns"))

                fp = [0.0] * FINGERPRINT_DIM
                fp[0] = 1.0
                aid = store.cache_analysis(
                    fingerprint=fp,
                    traits=["low pitch jitter"],
                    predicted_label="real",
                    model_risk=0.31,
                    adjusted_risk=0.31,
                    llr=0.8,
                )
                store.record_feedback(
                    analysis_id=aid,
                    accurate=False,
                    actual_label="spoof",
                    tag="tts_clone",
                    notes="Schema check",
                    consent=True,
                    reviewer_token="rev-tok",
                )
                # Allow daemon sync thread a moment to call mocked urlopen
                for _ in range(20):
                    if any(m == "POST" for m, _u, _b in captured_reqs):
                        break
                    time.sleep(0.05)

                posts = [(u, b) for m, u, b in captured_reqs if m == "POST"]
                self.assertEqual(len(posts), 1)
                post_url, post_body = posts[0]
                self.assertEqual(post_url, "https://example.supabase.co/rest/v1/hard_case_patterns")
                self.assertEqual(
                    set(post_body.keys()),
                    {
                        "analysis_id",
                        "status",
                        "predicted_label",
                        "actual_label",
                        "model_score",
                        "fingerprint",
                        "dominant_traits",
                        "tag",
                        "notes",
                        "consent",
                    },
                )
                self.assertEqual(post_body["analysis_id"], aid)
                self.assertEqual(post_body["status"], "active")
                self.assertEqual(post_body["model_score"], 0.31)
                self.assertTrue(post_body["consent"])


class TestPatternMemoryIntegration(unittest.TestCase):
    def test_feedback_stats_score_and_ws_flow(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            sec_cfg = SecurityConfig.from_env(runtime_dir=tmpdir, rate_limit_enabled=False)
            mem_cfg = PatternMemoryConfig(
                store_path=Path(tmpdir) / "hard_case_patterns.json",
                reviewer_token="veritas-test-reviewer",
                similarity_threshold=0.95,
                max_confidence_adjustment=0.14,
            )
            store = PatternMemoryStore(mem_cfg)
            app = create_app(security_config=sec_cfg, pattern_store=store)

            with _running_server(app) as base_url:
                ws_url = base_url.replace("http://", "ws://") + "/ws/stream"
                human = generate_human_like_clip(duration_sec=2.0, sample_rate=TARGET_SAMPLE_RATE)
                wav_b64 = _audio_to_wav_b64(human)

                # Initial stats endpoint
                stats0 = requests.get(f"{base_url}/api/patterns/stats", timeout=5.0)
                self.assertEqual(stats0.status_code, 200)
                self.assertEqual(stats0.json()["total_patterns"], 0)

                # Score returns analysis_id and clean empty pattern_match
                score1 = requests.post(
                    f"{base_url}/api/score",
                    json={"filename": "human.wav", "audio_b64": wav_b64, "sample_rate": TARGET_SAMPLE_RATE},
                    timeout=5.0,
                )
                self.assertEqual(score1.status_code, 200)
                body1 = score1.json()
                self.assertIn("analysis_id", body1)
                self.assertFalse(body1["pattern_match"]["matched"])
                aid = body1["analysis_id"]

                # Invalid/missing analysis_id returns 404
                bad_fb = requests.post(
                    f"{base_url}/api/feedback",
                    json={"analysis_id": "nonexistent_id", "accurate": True},
                    timeout=5.0,
                )
                self.assertEqual(bad_fb.status_code, 404)

                # Feedback without consent acknowledges without storing
                no_consent = requests.post(
                    f"{base_url}/api/feedback",
                    json={
                        "analysis_id": aid,
                        "accurate": False,
                        "actual_label": "spoof",
                        "consent": False,
                    },
                    timeout=5.0,
                )
                self.assertEqual(no_consent.status_code, 200)
                self.assertFalse(no_consent.json()["saved"])

                # Trusted reviewer feedback saves as active pattern
                fb_ok = requests.post(
                    f"{base_url}/api/feedback",
                    headers={"X-Reviewer-Token": "veritas-test-reviewer"},
                    json={
                        "analysis_id": aid,
                        "accurate": False,
                        "actual_label": "spoof",
                        "tag": "tts_clone",
                        "notes": "Verified test failure pattern",
                        "consent": True,
                    },
                    timeout=5.0,
                )
                self.assertEqual(fb_ok.status_code, 200)
                fb_body = fb_ok.json()
                self.assertTrue(fb_body["saved"])
                self.assertEqual(fb_body["status"], "active")
                self.assertTrue(fb_body["trusted"])

                stats1 = requests.get(f"{base_url}/api/patterns/stats", timeout=5.0).json()
                self.assertEqual(stats1["active_patterns"], 1)
                self.assertEqual(stats1["recent_patterns"][0]["tag"], "tts_clone")

                # Re-scoring same audio triggers pattern match & bounded confidence adjustment
                score2 = requests.post(
                    f"{base_url}/api/score",
                    json={"filename": "human.wav", "audio_b64": wav_b64, "sample_rate": TARGET_SAMPLE_RATE},
                    timeout=5.0,
                ).json()
                self.assertTrue(score2["pattern_match"]["matched"])
                self.assertEqual(score2["pattern_match"]["matched_pattern_count"], 1)
                self.assertGreaterEqual(score2["pattern_match"]["similarity"], 0.95)
                self.assertGreater(score2["pattern_match"]["confidence_adjustment"], 0.0)

                # WebSocket /ws/stream also returns analysis_id and pattern_match metadata
                async def _check_ws() -> None:
                    async with websockets.connect(ws_url, max_size=4 * 1024 * 1024) as ws:
                        await ws.send(json.dumps({"audio_b64": wav_b64, "sample_rate": TARGET_SAMPLE_RATE}))
                        msg = json.loads(await ws.recv())
                        self.assertEqual(msg["type"], "analysis_result")
                        self.assertIn("analysis_id", msg)
                        self.assertIn("analysis_summary", msg)
                        self.assertIn("pattern_match", msg)
                        self.assertTrue(msg["pattern_match"]["matched"])

                asyncio.run(_check_ws())

                # Reviewer token with acoustic_summary succeeds even if analysis_id is absent after worker restart
                recovered_fb = requests.post(
                    f"{base_url}/api/feedback",
                    headers={"X-Reviewer-Token": "veritas-test-reviewer"},
                    json={
                        "analysis_id": "post_restart_aid_99",
                        "accurate": False,
                        "actual_label": "real",
                        "tag": "phone_call",
                        "notes": "Recovered after container restart",
                        "consent": True,
                        "acoustic_summary": body1.get("analysis_summary"),
                    },
                    timeout=5.0,
                )
                self.assertEqual(recovered_fb.status_code, 200)
                self.assertTrue(recovered_fb.json()["saved"])
                self.assertEqual(recovered_fb.json()["status"], "active")

    def test_analysis_id_persistence_and_60min_ttl(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = PatternMemoryConfig(
                store_path=Path(tmpdir) / "patterns.json",
                reviewer_token="rev-tok-persist",
            )
            self.assertGreaterEqual(cfg.cache_ttl_seconds, 3600.0)
            store1 = PatternMemoryStore(cfg)
            fp = [0.0] * FINGERPRINT_DIM
            fp[0] = 1.0
            aid = store1.cache_analysis(
                fingerprint=fp,
                traits=["low vocal entropy"],
                predicted_label="real",
                model_risk=0.28,
                adjusted_risk=0.28,
                llr=1.2,
                persist=True,
            )

            # Simulate fresh worker loading from the same persistent store path
            store2 = PatternMemoryStore(cfg)
            self.assertIsNotNone(store2.get_analysis(aid))
            res = store2.record_feedback(
                analysis_id=aid,
                accurate=False,
                actual_label="spoof",
                consent=True,
                reviewer_token="rev-tok-persist",
            )
            self.assertTrue(res["saved"])
            self.assertEqual(res["status"], "active")


if __name__ == "__main__":
    unittest.main(verbosity=2)
