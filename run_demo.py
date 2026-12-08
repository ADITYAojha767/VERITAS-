"""One-command launcher and self-check suite for the VERITAS prototype."""

from __future__ import annotations

import argparse
import asyncio
import importlib
import json
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

REQUIRED_MODULES = [
    "numpy",
    "scipy",
    "soundfile",
    "librosa",
    "torch",
    "torchaudio",
    "spafe",
    "fastapi",
    "uvicorn",
    "websockets",
    "onnx",
    "onnxruntime",
    "requests",
]


def check_dependencies() -> None:
    missing: list[str] = []
    for mod in REQUIRED_MODULES:
        try:
            importlib.import_module(mod)
        except ImportError:
            missing.append(mod)
    if missing:
        raise RuntimeError(
            f"Missing required packages: {', '.join(missing)}. "
            "Run: pip install -r requirements.txt"
        )
    print(f"[OK] All {len(REQUIRED_MODULES)} Python dependencies imported cleanly.")


def ensure_samples() -> None:
    samples_dir = PROJECT_ROOT / "samples"
    human = samples_dir / "sample_human_like.wav"
    synth = samples_dir / "sample_synthetic_like.wav"
    if not human.is_file() or not synth.is_file():
        print("[INFO] Generating synthetic baseline samples in samples/...")
        from ml.generate_test_sample import main as generate_samples_main

        generate_samples_main()
    print("[OK] Baseline sample WAV files verified in samples/.")


def ensure_artifacts() -> None:
    artifacts_dir = PROJECT_ROOT / "ml" / "artifacts"
    int8_path = artifacts_dir / "veritas_model_int8.onnx"
    cal_path = artifacts_dir / "calibration.json"
    if not int8_path.is_file() or not cal_path.is_file():
        print("[INFO] Training smoke-test LCNN-ResNet and exporting INT8 ONNX...")
        subprocess.run(
            [sys.executable, str(PROJECT_ROOT / "ml" / "train_and_export.py"), "--synthetic-smoke-test"],
            cwd=str(PROJECT_ROOT),
            check=True,
        )
    print("[OK] Model artifacts verified in ml/artifacts/ (INT8 ONNX + calibration.json).")


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def run_self_check() -> None:
    """Verify static frontend routes, REST endpoints, and WebSocket scoring end-to-end."""
    import requests
    import uvicorn
    import websockets

    from backend.app import app

    port = _find_free_port()
    base_url = f"http://127.0.0.1:{port}"
    ws_url = f"ws://127.0.0.1:{port}/ws/stream"

    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    try:
        # Wait for /health
        health: dict[str, Any] | None = None
        for _ in range(60):
            try:
                r = requests.get(f"{base_url}/health", timeout=2.0)
                if r.status_code == 200:
                    health = r.json()
                    break
            except Exception:
                time.sleep(0.15)
        if not health or health.get("status") != "ok":
            raise RuntimeError("Health check failed")
        print(f"[OK] GET /health -> {health}")

        # Verify static frontend & sample routes
        for route in (
            "/",
            "/static/styles.css",
            "/static/app.js",
            "/samples/sample_human_like.wav",
            "/samples/sample_synthetic_like.wav",
        ):
            resp = requests.get(f"{base_url}{route}", timeout=3.0)
            if resp.status_code != 200:
                raise RuntimeError(f"Route {route} returned HTTP {resp.status_code}")
        print("[OK] Frontend static routes and sample WAV endpoints returned HTTP 200.")

        # Verify Challenge REST endpoints
        issue = requests.post(f"{base_url}/challenge/issue", json={"ttl_seconds": 60}, timeout=3.0)
        issue.raise_for_status()
        challenge = issue.json()
        verify = requests.post(
            f"{base_url}/challenge/verify",
            json={
                "challenge_id": challenge["challenge_id"],
                "transcript_hint": challenge["phrase"],
            },
            timeout=3.0,
        )
        # Note: empty audio payload returns verified=False; verify with sample audio
        import base64

        wav_b64 = base64.b64encode((PROJECT_ROOT / "samples" / "sample_human_like.wav").read_bytes()).decode("ascii")
        # Issue a fresh challenge for audio + transcript verification
        challenge2 = requests.post(f"{base_url}/challenge/issue", json={"ttl_seconds": 60}, timeout=3.0).json()
        verify2 = requests.post(
            f"{base_url}/challenge/verify",
            json={
                "challenge_id": challenge2["challenge_id"],
                "audio_b64": wav_b64,
                "transcript_hint": challenge2["phrase"],
            },
            timeout=5.0,
        )
        verify2.raise_for_status()
        vdata = verify2.json()
        if not vdata.get("verified"):
            raise RuntimeError(f"Challenge verify failed unexpectedly: {vdata}")
        print(f"[OK] POST /challenge/issue & /challenge/verify -> verified={vdata['verified']}")

        # Verify WebSocket /ws/stream with explainability payload
        async def _ws_probe() -> None:
            async with websockets.connect(ws_url, max_size=4 * 1024 * 1024) as ws:
                await ws.send(json.dumps({"mode": "demo_replay", "sample": "both", "telephony": True}))
                seen_results = 0
                while True:
                    msg = json.loads(await ws.recv())
                    if msg.get("type") == "demo_replay_complete":
                        break
                    if msg.get("type") == "analysis_result":
                        seen_results += 1
                        exp = msg.get("explainability", {})
                        if not exp.get("heatmap") or not exp.get("freq_bands_hz"):
                            raise RuntimeError("Missing explainability heatmap in WS response")
                if seen_results < 2:
                    raise RuntimeError(f"Expected >= 2 WS results, got {seen_results}")
                print(
                    f"[OK] WS /ws/stream -> streamed {seen_results} windows with Layer 1, Layer 2 & saliency heatmaps."
                )

        asyncio.run(_ws_probe())
        print("\nALL VERITAS SELF-CHECKS PASSED.")
    finally:
        server.should_exit = True
        thread.join(timeout=5.0)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="VERITAS Voice Authentication Launcher")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--reload", action="store_true")
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Verify dependencies, artifacts, frontend routes, REST endpoints, and WebSocket stream then exit",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    check_dependencies()
    ensure_samples()
    ensure_artifacts()

    if args.check_only:
        run_self_check()
        return

    import uvicorn

    print(f"\nStarting VERITAS Dashboard at http://{args.host}:{args.port}")
    uvicorn.run("backend.app:app", host=args.host, port=args.port, reload=args.reload)


if __name__ == "__main__":
    main()
