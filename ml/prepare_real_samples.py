"""Prepare local genuine (mic) and synthetic/cloned-style test clips in samples/."""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import soundfile as sf
from scipy import signal

from ml.extract_features import TARGET_SAMPLE_RATE, load_audio


def validate_audio_file(file_path: str | Path) -> dict[str, Any]:
    """Validate sample rate, duration, clipping, and silence on an audio file."""
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"Audio file not found: {path}")

    info = sf.info(str(path))
    audio, sr = load_audio(path, target_sr=TARGET_SAMPLE_RATE)
    duration_sec = float(audio.size / max(sr, 1))
    peak = float(np.max(np.abs(audio))) if audio.size > 0 else 0.0
    rms = float(np.sqrt(np.mean(audio ** 2))) if audio.size > 0 else 0.0

    is_silent = rms < 1e-4 or peak < 1e-3
    is_clipped = peak >= 0.99
    warnings: list[str] = []
    if info.samplerate != TARGET_SAMPLE_RATE:
        warnings.append(f"native_sr={info.samplerate}Hz (resampled to {TARGET_SAMPLE_RATE}Hz)")
    if info.channels > 1:
        warnings.append(f"channels={info.channels} (downmixed to mono)")
    if duration_sec < 2.0:
        warnings.append(f"short_duration={duration_sec:.2f}s (<2.0s)")
    if is_silent:
        warnings.append("near_silence_detected")
    if is_clipped:
        warnings.append("clipping_detected")

    return {
        "file": path.name,
        "native_sr": int(info.samplerate),
        "channels": int(info.channels),
        "duration_sec": round(duration_sec, 2),
        "peak": round(peak, 4),
        "rms": round(rms, 4),
        "ok": not is_silent and not is_clipped and duration_sec >= 1.0,
        "warnings": warnings,
    }


def validate_samples_dir(samples_dir: str | Path) -> list[dict[str, Any]]:
    """Validate all .wav and .flac files in samples_dir."""
    root = Path(samples_dir)
    files = sorted(p for p in root.iterdir() if p.is_file() and p.suffix.lower() in {".wav", ".flac"})
    results = [validate_audio_file(p) for p in files]
    print("\n--- Sample Validation Report ---")
    if not results:
        print(f"No .wav/.flac files found in {root}")
        return results
    for r in results:
        status = "OK" if r["ok"] else "WARN"
        warn_str = ", ".join(r["warnings"]) if r["warnings"] else "none"
        print(
            f"[{status}] {r['file']:<28} | {r['duration_sec']:>4.2f}s | "
            f"{r['native_sr']} Hz | ch={r['channels']} | peak={r['peak']:.3f} | "
            f"rms={r['rms']:.3f} | notes={warn_str}"
        )
    return results


def record_genuine_mic(
    output_path: str | Path | None = None,
    duration_sec: float = 5.0,
    sample_rate: int = TARGET_SAMPLE_RATE,
) -> Path | None:
    """Record a short genuine voice clip from the local mic via sounddevice."""
    out_path = Path(output_path or (PROJECT_ROOT / "samples" / "real_mic_test.wav"))
    out_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        import sounddevice as sd  # type: ignore
    except ImportError:
        print(
            "[SKIP] 'sounddevice' is not installed; cannot record from microphone. "
            "Install it with 'pip install sounddevice' or place a WAV clip at samples/real_mic_test.wav."
        )
        return None

    try:
        devices = sd.query_devices()
        default_in = sd.default.device[0] if isinstance(sd.default.device, (list, tuple)) else sd.default.device
        if not devices or default_in is None or default_in < 0:
            print("[SKIP] No active microphone input device detected.")
            return None

        print(f"Recording {duration_sec:.1f}s of genuine microphone audio at {sample_rate} Hz...")
        frames = int(round(duration_sec * sample_rate))
        recording = sd.rec(frames, samplerate=sample_rate, channels=1, dtype="float32")
        sd.wait()
        mono = np.squeeze(recording).astype(np.float32)
        sf.write(str(out_path), mono, sample_rate, subtype="PCM_16")
        print(f"[OK] Saved microphone recording to {out_path}")
        validate_audio_file(out_path)
        return out_path
    except Exception as exc:
        print(f"[SKIP] Microphone capture unavailable ({exc}).")
        return None


def _try_local_tts(text: str, out_path: Path) -> str | None:
    """Attempt offline TTS synthesis using pyttsx3 if installed."""
    try:
        import pyttsx3  # type: ignore

        engine = pyttsx3.init()
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp_wav = Path(tmp.name)
        try:
            engine.save_to_file(text, str(tmp_wav))
            engine.runAndWait()
            if tmp_wav.is_file() and tmp_wav.stat().st_size > 44:
                audio, _ = load_audio(tmp_wav, target_sr=TARGET_SAMPLE_RATE)
                sf.write(str(out_path), audio, TARGET_SAMPLE_RATE, subtype="PCM_16")
                return "pyttsx3"
        finally:
            if tmp_wav.exists():
                os.remove(tmp_wav)
    except Exception:
        pass
    return None


def _dsp_vocoder_fallback(duration_sec: float = 4.5, sample_rate: int = TARGET_SAMPLE_RATE) -> np.ndarray:
    """Synthesize a clean offline vocoder-like test clip (stepped F0 + static formants)."""
    n_samples = int(round(duration_sec * sample_rate))
    t = np.linspace(0.0, duration_sec, n_samples, endpoint=False)

    # Piecewise-constant stepped pitch (robotic prosody quantization) + rigid phase-locked harmonics
    f0_steps = np.where((t % 1.5) < 0.75, 132.0, 148.0)
    phase = 2.0 * np.pi * np.cumsum(f0_steps) / sample_rate

    excitation = np.zeros(n_samples, dtype=np.float64)
    for k in range(1, 22):
        excitation += (1.0 / (k ** 0.95)) * np.sin(k * phase)

    # Concatenate resonant formant peaks with mild metallic buzz
    formants = [(680.0, 65.0), (1320.0, 85.0), (2580.0, 110.0)]
    shaped = np.zeros_like(excitation)
    for center_hz, bw_hz in formants:
        b, a = signal.iirpeak(center_hz, Q=center_hz / bw_hz, fs=sample_rate)
        shaped += signal.lfilter(b, a, excitation)

    # Mechanical syllable gating
    gate = np.where((t % 0.9) < 0.72, 1.0, 0.14)
    shaped *= gate
    peak = np.max(np.abs(shaped)) + 1e-9
    return (0.68 * shaped / peak).astype(np.float32)


def generate_local_synthetic_clip(
    output_path: str | Path | None = None,
    duration_sec: float = 4.5,
) -> tuple[Path, str]:
    """Generate a local synthetic comparison clip via offline TTS or DSP vocoder fallback."""
    out_path = Path(output_path or (PROJECT_ROOT / "samples" / "synthetic_test.wav"))
    out_path.parent.mkdir(parents=True, exist_ok=True)

    tts_backend = _try_local_tts(
        "Veritas voice verification check. Confirm access code silver cedar seven.",
        out_path,
    )
    if tts_backend:
        return out_path, tts_backend

    audio = _dsp_vocoder_fallback(duration_sec=duration_sec, sample_rate=TARGET_SAMPLE_RATE)
    sf.write(str(out_path), audio, TARGET_SAMPLE_RATE, subtype="PCM_16")
    return out_path, "dsp_vocoder_fallback"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare and validate local VERITAS test samples")
    parser.add_argument("--record-genuine", action="store_true", help="Record 5s genuine mic audio to samples/real_mic_test.wav")
    parser.add_argument("--make-synthetic", action="store_true", help="Generate offline synthetic clip at samples/synthetic_test.wav")
    parser.add_argument("--validate", action="store_true", help="Validate all audio files in samples/")
    parser.add_argument("--duration", type=float, default=5.0, help="Recording duration in seconds")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    did_action = False

    if args.record_genuine:
        did_action = True
        record_genuine_mic(duration_sec=args.duration)

    if args.make_synthetic:
        did_action = True
        out_path, backend = generate_local_synthetic_clip()
        print(f"[OK] Generated synthetic comparison clip: {out_path} (backend={backend})")

    if args.validate or not did_action:
        validate_samples_dir(PROJECT_ROOT / "samples")
    else:
        validate_samples_dir(PROJECT_ROOT / "samples")


if __name__ == "__main__":
    main()
