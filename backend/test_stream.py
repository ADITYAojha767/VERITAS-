"""End-to-end streaming and challenge-response test client for VERITAS backend."""

from __future__ import annotations

import argparse
import asyncio
import base64
import io
import json
import socket
import sys
import threading
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import requests
import soundfile as sf
import uvicorn
import websockets

from backend.app import app
from ml.extract_features import (
    DEFAULT_HOP_SEC,
    DEFAULT_WINDOW_SEC,
    TARGET_SAMPLE_RATE,
    load_audio,
    slice_sliding_windows,
)


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _encode_wav_b64(audio: np.ndarray, sample_rate: int = TARGET_SAMPLE_RATE) -> str:
    buf = io.BytesIO()
    sf.write(buf, audio, sample_rate, format="WAV", subtype="PCM_16")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _encode_pcm16_b64(audio: np.ndarray) -> str:
    clipped = np.clip(audio, -1.0, 1.0)
    pcm16 = (clipped * 32767.0).astype(np.int16)
    return base64.b64encode(pcm16.tobytes()).decode("ascii")


def _wait_for_health(base_url: str, timeout_sec: float = 15.0) -> dict[str, Any]:
    deadline = time.time() + timeout_sec
    last_err: Exception | None = None
    while time.time() < deadline:
        try:
            resp = requests.get(f"{base_url}/health", timeout=2.0)
            if resp.status_code == 200:
                return resp.json()
        except Exception as exc:
            last_err = exc
        time.sleep(0.15)
    raise RuntimeError(f"Backend did not become healthy at {base_url}: {last_err}")


async def _run_ws_tests(ws_url: str, samples_dir: Path) -> None:
    human_path = samples_dir / "sample_human_like.wav"
    synth_path = samples_dir / "sample_synthetic_like.wav"

    async with websockets.connect(ws_url, max_size=4 * 1024 * 1024) as ws:
        # 1. Stream WAV chunks from sample_human_like.wav
        print("\n=== WebSocket Stream: sample_human_like.wav (WAV b64, wideband) ===")
        human_audio, sr = load_audio(human_path, target_sr=TARGET_SAMPLE_RATE)
        for idx, (win_audio, s0, s1) in enumerate(
            slice_sliding_windows(human_audio, sr, DEFAULT_WINDOW_SEC, DEFAULT_HOP_SEC)
        ):
            await ws.send(
                json.dumps(
                    {
                        "audio_b64": _encode_wav_b64(win_audio, sr),
                        "sample_rate": sr,
                        "telephony": False,
                    }
                )
            )
            reply = json.loads(await ws.recv())
            print(
                f"  chunk {idx} [{s0:.1f}-{s1:.1f}s] -> status={reply['status']} "
                f"risk={reply['risk_score']:.4f} "
                f"(L1={reply['layer1_acoustic']['risk_score']:.4f} [{reply['layer1_acoustic']['inference_ms']:.1f}ms], "
                f"L2={reply['layer2_prosody']['prosody_risk']:.4f} [{reply['layer2_prosody']['summary']}])"
            )

        # 2. Reset session before streaming synthetic sample
        await ws.send(json.dumps({"type": "reset_session"}))
        reset_ack = json.loads(await ws.recv())
        print(f"\n=== Session Reset ===\n  {reset_ack}")

        # 3. Stream raw PCM16 chunks from sample_synthetic_like.wav with telephony=True
        print("\n=== WebSocket Stream: sample_synthetic_like.wav (PCM16 b64, telephony=True) ===")
        synth_audio, sr = load_audio(synth_path, target_sr=TARGET_SAMPLE_RATE)
        for idx, (win_audio, s0, s1) in enumerate(
            slice_sliding_windows(synth_audio, sr, DEFAULT_WINDOW_SEC, DEFAULT_HOP_SEC)
        ):
            await ws.send(
                json.dumps(
                    {
                        "audio_b64": _encode_pcm16_b64(win_audio),
                        "sample_rate": sr,
                        "telephony": True,
                    }
                )
            )
            reply = json.loads(await ws.recv())
            print(
                f"  chunk {idx} [{s0:.1f}-{s1:.1f}s] -> status={reply['status']} "
                f"risk={reply['risk_score']:.4f} "
                f"(L1={reply['layer1_acoustic']['risk_score']:.4f} [{reply['layer1_acoustic']['inference_ms']:.1f}ms], "
                f"L2={reply['layer2_prosody']['prosody_risk']:.4f} [{reply['layer2_prosody']['summary']}])"
            )

        # 4. Demo replay mode
        print("\n=== WebSocket Demo Replay Mode ===")
        await ws.send(json.dumps({"mode": "demo_replay", "telephony": False}))
        while True:
            msg = json.loads(await ws.recv())
            if msg.get("type") == "demo_replay_complete":
                print(f"  demo_replay_complete -> {msg}")
                break
            print(
                f"  [{msg.get('source')}] win={msg.get('window_sec')} -> "
                f"status={msg['status']} risk={msg['risk_score']:.4f} "
                f"(L1={msg['layer1_acoustic']['risk_score']:.4f}, L2={msg['layer2_prosody']['prosody_risk']:.4f})"
            )


def run_e2e_test(base_url: str | None = None) -> None:
    server: uvicorn.Server | None = None
    thread: threading.Thread | None = None

    if base_url is None:
        port = _find_free_port()
        base_url = f"http://127.0.0.1:{port}"
        config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
        server = uvicorn.Server(config)
        thread = threading.Thread(target=server.run, daemon=True)
        thread.start()

    try:
        health = _wait_for_health(base_url)
        print("=== GET /health ===")
        print(f"  {health}")

        # Challenge issue + verify
        issue_resp = requests.post(f"{base_url}/challenge/issue", json={"ttl_seconds": 120}, timeout=5.0)
        issue_resp.raise_for_status()
        challenge = issue_resp.json()
        print("\n=== POST /challenge/issue ===")
        print(f"  {challenge}")

        samples_dir = PROJECT_ROOT / "samples"
        human_audio, sr = load_audio(samples_dir / "sample_human_like.wav", target_sr=TARGET_SAMPLE_RATE)
        verify_payload = {
            "challenge_id": challenge["challenge_id"],
            "audio_b64": _encode_wav_b64(human_audio, sr),
            "sample_rate": sr,
            "telephony": False,
        }
        verify_resp = requests.post(f"{base_url}/challenge/verify", json=verify_payload, timeout=10.0)
        verify_resp.raise_for_status()
        print("\n=== POST /challenge/verify ===")
        print(f"  {verify_resp.json()}")

        ws_url = base_url.replace("http://", "ws://").replace("https://", "wss://") + "/ws/stream"
        asyncio.run(_run_ws_tests(ws_url, samples_dir))
    finally:
        if server is not None:
            server.should_exit = True
        if thread is not None:
            thread.join(timeout=5.0)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="End-to-end test client for VERITAS streaming backend")
    parser.add_argument(
        "--base-url",
        type=str,
        default=None,
        help="Optional base URL of an already running backend (starts local uvicorn if omitted)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_e2e_test(base_url=args.base_url)
