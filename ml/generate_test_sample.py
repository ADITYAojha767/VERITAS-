"""Generate synthetic vs. human-like 4-second WAV test clips for VERITAS."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal

SAMPLE_RATE = 16000
DURATION_SEC = 4.0


def _apply_formant_filter(
    excitation: np.ndarray,
    sample_rate: int,
    formants_hz: list[tuple[float, float]],
) -> np.ndarray:
    """Shape an excitation signal with parallel second-order resonant formant filters."""
    output = np.zeros_like(excitation, dtype=np.float64)
    for center_hz, bandwidth_hz in formants_hz:
        q_factor = max(1.0, center_hz / bandwidth_hz)
        b, a = signal.iirpeak(center_hz, Q=q_factor, fs=sample_rate)
        output += signal.lfilter(b, a, excitation)
    return output


def generate_human_like_clip(
    duration_sec: float = DURATION_SEC,
    sample_rate: int = SAMPLE_RATE,
    seed: int = 42,
) -> np.ndarray:
    """Synthesize formant-modulated speech-like audio with natural pitch jitter, shimmer, and breathiness."""
    rng = np.random.default_rng(seed)
    n_samples = int(round(duration_sec * sample_rate))
    t = np.linspace(0.0, duration_sec, n_samples, endpoint=False)

    # Intonation contour (~125 Hz base) + 5.2 Hz vibrato + cycle-to-cycle micro-jitter
    base_f0 = 125.0 + 14.0 * np.sin(2.0 * np.pi * 0.45 * t) - 6.0 * (t / duration_sec)
    vibrato = 2.2 * np.sin(2.0 * np.pi * 5.2 * t)
    jitter_noise = signal.lfilter([0.05], [1.0, -0.95], rng.standard_normal(n_samples)) * 1.8
    inst_f0 = np.clip(base_f0 + vibrato + jitter_noise, 80.0, 260.0)

    # Instantaneous phase via frequency integration + subtle phase wander
    phase = 2.0 * np.pi * np.cumsum(inst_f0) / sample_rate

    # Natural glottal pulse train approximation (harmonics with spectral tilt)
    excitation = np.zeros(n_samples, dtype=np.float64)
    for k in range(1, 18):
        amp = 1.0 / (k ** 1.15)
        phase_drift = 0.08 * np.sin(2.0 * np.pi * (0.3 * k) * t + rng.uniform(0.0, 2.0 * np.pi))
        excitation += amp * np.sin(k * phase + phase_drift)

    # Shimmer (slow organic amplitude perturbation) + aspiration breath noise
    shimmer = 1.0 + 0.06 * signal.lfilter([0.04], [1.0, -0.96], rng.standard_normal(n_samples))
    breath = 0.035 * rng.standard_normal(n_samples)
    excitation = excitation * shimmer + breath

    # Blend vowel formants over time (/a/ -> /i/ -> /u/) for realistic spectral transitions
    vowel_a = _apply_formant_filter(excitation, sample_rate, [(730.0, 90.0), (1090.0, 110.0), (2440.0, 140.0)])
    vowel_i = _apply_formant_filter(excitation, sample_rate, [(270.0, 60.0), (2290.0, 110.0), (3010.0, 140.0)])
    vowel_u = _apply_formant_filter(excitation, sample_rate, [(300.0, 65.0), (870.0, 95.0), (2240.0, 130.0)])

    w_a = np.clip(1.0 - np.abs(t - 0.8) / 1.2, 0.0, 1.0)
    w_i = np.clip(1.0 - np.abs(t - 2.0) / 1.2, 0.0, 1.0)
    w_u = np.clip(1.0 - np.abs(t - 3.2) / 1.2, 0.0, 1.0)
    weight_sum = np.maximum(w_a + w_i + w_u, 1e-6)
    signal_out = (w_a * vowel_a + w_i * vowel_i + w_u * vowel_u) / weight_sum

    # Natural syllable-like amplitude envelope
    syllable_env = 0.55 + 0.45 * np.sin(2.0 * np.pi * 1.4 * t) ** 2
    signal_out *= syllable_env

    # Normalize cleanly to -3 dBFS peak
    peak = np.max(np.abs(signal_out)) + 1e-9
    return (0.7 * signal_out / peak).astype(np.float32)


def generate_synthetic_like_clip(
    duration_sec: float = DURATION_SEC,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Synthesize rigid, phase-locked harmonic tones typical of naive neural/parametric vocoders."""
    n_samples = int(round(duration_sec * sample_rate))
    t = np.linspace(0.0, duration_sec, n_samples, endpoint=False)

    # Strictly constant, phase-locked fundamental frequency (zero jitter, zero phase wander)
    fixed_f0 = 125.0
    excitation = np.zeros(n_samples, dtype=np.float64)
    for k in range(1, 20):
        amp = 1.0 / (k ** 1.0)
        excitation += amp * np.sin(2.0 * np.pi * (k * fixed_f0) * t)

    # Static formant envelope without natural coarticulation or aspiration noise
    signal_out = _apply_formant_filter(
        excitation,
        sample_rate,
        [(700.0, 75.0), (1200.0, 95.0), (2500.0, 120.0)],
    )

    # Step-gated mechanical amplitude envelope
    gate = np.where((t % 1.0) < 0.85, 1.0, 0.15)
    signal_out *= gate

    peak = np.max(np.abs(signal_out)) + 1e-9
    return (0.7 * signal_out / peak).astype(np.float32)


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    samples_dir = project_root / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)

    human_path = samples_dir / "sample_human_like.wav"
    synthetic_path = samples_dir / "sample_synthetic_like.wav"

    human_audio = generate_human_like_clip()
    synthetic_audio = generate_synthetic_like_clip()

    sf.write(str(human_path), human_audio, SAMPLE_RATE, subtype="PCM_16")
    sf.write(str(synthetic_path), synthetic_audio, SAMPLE_RATE, subtype="PCM_16")

    print(f"Generated {human_path} ({len(human_audio) / SAMPLE_RATE:.2f}s @ {SAMPLE_RATE} Hz)")
    print(f"Generated {synthetic_path} ({len(synthetic_audio) / SAMPLE_RATE:.2f}s @ {SAMPLE_RATE} Hz)")


if __name__ == "__main__":
    main()
