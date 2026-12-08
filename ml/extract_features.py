"""Sliding-window acoustic and phase feature extraction for VERITAS.

Designed for both direct import by the FastAPI backend and standalone CLI execution.
"""

from __future__ import annotations

import argparse
import inspect
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import soundfile as sf
from scipy import signal
from scipy.fft import dct, idct

TARGET_SAMPLE_RATE = 16000
DEFAULT_WINDOW_SEC = 2.0
DEFAULT_HOP_SEC = 1.0
TELEPHONY_LOW_HZ = 300.0
TELEPHONY_HIGH_HZ = 3400.0

DEFAULT_NUM_CEPS = 20
FRAME_LEN_SEC = 0.025
FRAME_HOP_SEC = 0.010
DEFAULT_NFFT = 512


_FFMPEG_CACHE: str | None | bool = False


def _find_ffmpeg_binary() -> str | None:
    """Locate ffmpeg on PATH or in standard Windows WinGet install locations."""
    global _FFMPEG_CACHE
    if _FFMPEG_CACHE is not False:
        return _FFMPEG_CACHE if isinstance(_FFMPEG_CACHE, str) else None

    found = shutil.which("ffmpeg")
    if not found and os.name == "nt":
        local_app = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
        winget_link = local_app / "Microsoft" / "WinGet" / "Links" / "ffmpeg.exe"
        if winget_link.is_file():
            found = str(winget_link)
        else:
            packages_dir = local_app / "Microsoft" / "WinGet" / "Packages"
            if packages_dir.is_dir():
                for candidate in packages_dir.glob("Gyan.FFmpeg*/*/bin/ffmpeg.exe"):
                    if candidate.is_file():
                        found = str(candidate)
                        break
    _FFMPEG_CACHE = found
    return found


def load_audio(file_path: str | Path, target_sr: int = TARGET_SAMPLE_RATE) -> tuple[np.ndarray, int]:
    """Load an audio file, convert stereo/multi-channel to mono, and resample to target_sr."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Audio file not found: {path}")

    try:
        audio, orig_sr = sf.read(str(path), dtype="float32", always_2d=False)
    except Exception:
        try:
            audio, orig_sr = librosa.load(str(path), sr=None, mono=False)
            if audio.ndim == 2:
                # librosa returns (channels, samples); transpose to (samples, channels)
                audio = audio.T
        except Exception:
            ffmpeg_bin = _find_ffmpeg_binary()
            if not ffmpeg_bin:
                raise
            cmd = [
                ffmpeg_bin,
                "-nostdin",
                "-hide_banner",
                "-loglevel",
                "error",
                "-threads",
                "1",
                "-i",
                str(path),
                "-vn",
                "-ac",
                "1",
                "-ar",
                str(target_sr),
                "-f",
                "f32le",
                "pipe:1",
            ]
            res = subprocess.run(cmd, capture_output=True, check=False)
            if res.returncode != 0:
                err = res.stderr.decode("utf-8", errors="replace").strip()
                raise RuntimeError(f"ffmpeg decode failed ({err or res.returncode})")
            arr = np.frombuffer(res.stdout, dtype="<f4").copy()
            return np.ascontiguousarray(arr, dtype=np.float32), target_sr

    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1, dtype=np.float32)

    if orig_sr != target_sr:
        audio = resample_audio(audio, orig_sr=int(orig_sr), target_sr=target_sr)

    return np.ascontiguousarray(audio, dtype=np.float32), target_sr


def resample_audio(audio: np.ndarray, orig_sr: int, target_sr: int = TARGET_SAMPLE_RATE) -> np.ndarray:
    """Resample a 1D float32 audio signal to target_sr."""
    if orig_sr == target_sr or audio.size == 0:
        return np.asarray(audio, dtype=np.float32)

    try:
        resampled = librosa.resample(y=audio, orig_sr=orig_sr, target_sr=target_sr)
    except Exception:
        gcd = int(np.gcd(orig_sr, target_sr))
        resampled = signal.resample_poly(audio, up=target_sr // gcd, down=orig_sr // gcd)

    return np.asarray(resampled, dtype=np.float32)


def apply_telephony_bandpass(
    audio: np.ndarray,
    sample_rate: int = TARGET_SAMPLE_RATE,
    low_hz: float = TELEPHONY_LOW_HZ,
    high_hz: float = TELEPHONY_HIGH_HZ,
    order: int = 4,
) -> np.ndarray:
    """Apply a Butterworth bandpass filter (~300-3400 Hz) to simulate GSM/VoIP audio."""
    if audio.size == 0:
        return np.asarray(audio, dtype=np.float32)

    nyquist = sample_rate * 0.5
    low = max(1.0, min(low_hz, nyquist - 2.0))
    high = min(high_hz, nyquist - 1.0)
    if low >= high:
        raise ValueError(f"Invalid bandpass range [{low_hz}, {high_hz}] for sr={sample_rate}")

    sos = signal.butter(order, [low, high], btype="bandpass", fs=sample_rate, output="sos")
    if audio.size > 3 * (2 * order + 1):
        filtered = signal.sosfiltfilt(sos, audio)
    else:
        filtered = signal.sosfilt(sos, audio)
    return np.asarray(filtered, dtype=np.float32)


def slice_sliding_windows(
    audio: np.ndarray,
    sample_rate: int = TARGET_SAMPLE_RATE,
    window_sec: float = DEFAULT_WINDOW_SEC,
    hop_sec: float = DEFAULT_HOP_SEC,
) -> list[tuple[np.ndarray, float, float]]:
    """Split 1D audio into fixed-length sliding windows with clean zero-padding."""
    win_samples = int(round(window_sec * sample_rate))
    hop_samples = int(round(hop_sec * sample_rate))
    if win_samples <= 0 or hop_samples <= 0:
        raise ValueError("window_sec and hop_sec must be positive")

    total_samples = int(audio.shape[0])
    if total_samples <= win_samples:
        padded = np.pad(audio, (0, win_samples - total_samples), mode="constant")
        return [(np.ascontiguousarray(padded, dtype=np.float32), 0.0, float(window_sec))]

    windows: list[tuple[np.ndarray, float, float]] = []
    last_end = 0
    last_start = 0
    for start in range(0, total_samples - win_samples + 1, hop_samples):
        end = start + win_samples
        segment = audio[start:end]
        windows.append((np.ascontiguousarray(segment, dtype=np.float32), start / sample_rate, end / sample_rate))
        last_start = start
        last_end = end

    # Include a final zero-padded window if trailing audio remains beyond the last full window.
    if last_end < total_samples:
        tail_start = last_start + hop_samples
        if tail_start < total_samples:
            tail = audio[tail_start:]
            padded_tail = np.pad(tail, (0, win_samples - tail.shape[0]), mode="constant")
            windows.append(
                (
                    np.ascontiguousarray(padded_tail, dtype=np.float32),
                    tail_start / sample_rate,
                    (tail_start + win_samples) / sample_rate,
                )
            )

    return windows


def _call_with_supported_kwargs(func: Any, sig_arg: np.ndarray, fs_arg: int, candidate_kwargs: dict[str, Any]) -> Any:
    """Invoke a spafe feature function while filtering kwargs against its runtime signature."""
    sig = inspect.signature(func)
    params = sig.parameters
    accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())

    filtered_kwargs = (
        dict(candidate_kwargs)
        if accepts_var_kw
        else {k: v for k, v in candidate_kwargs.items() if k in params}
    )

    if "sig" in params and "fs" in params:
        return func(sig=sig_arg, fs=fs_arg, **filtered_kwargs)
    return func(sig_arg, fs_arg, **filtered_kwargs)


def _normalize_cepstral_shape(features: np.ndarray, num_ceps: int) -> np.ndarray:
    """Ensure cepstral feature matrix is finite float32 with shape (n_frames, num_ceps)."""
    arr = np.asarray(features, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[np.newaxis, :]
    elif arr.ndim > 2:
        arr = arr.reshape(arr.shape[0], -1)

    # Some implementations return (num_ceps, n_frames); transpose if needed.
    if arr.shape[0] == num_ceps and arr.shape[1] != num_ceps and arr.shape[1] > num_ceps:
        arr = arr.T

    if arr.shape[1] < num_ceps:
        arr = np.pad(arr, ((0, 0), (0, num_ceps - arr.shape[1])), mode="constant")
    elif arr.shape[1] > num_ceps:
        arr = arr[:, :num_ceps]

    return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32, copy=False)


def extract_lfcc(
    window: np.ndarray,
    sample_rate: int = TARGET_SAMPLE_RATE,
    num_ceps: int = DEFAULT_NUM_CEPS,
) -> np.ndarray:
    """Extract Linear Frequency Cepstral Coefficients (LFCC) using spafe with fallbacks."""
    # Guard against exact-zero windows so log-energies stay finite.
    signal_in = window.astype(np.float64, copy=False)
    if np.max(np.abs(signal_in)) < 1e-9:
        signal_in = signal_in + 1e-9 * np.random.default_rng(0).standard_normal(signal_in.shape)

    try:
        from spafe.features.lfcc import lfcc as spafe_lfcc

        candidate_kwargs = {
            "num_ceps": num_ceps,
            "pre_emph": 1,
            "pre_emph_coeff": 0.97,
            "win_len": FRAME_LEN_SEC,
            "win_hop": FRAME_HOP_SEC,
            "win_type": "hamming",
            "nfilts": 40,
            "nfft": DEFAULT_NFFT,
            "low_freq": 0,
            "high_freq": sample_rate // 2,
            "normalize": "mvn",
        }
        try:
            feats = _call_with_supported_kwargs(spafe_lfcc, signal_in, sample_rate, candidate_kwargs)
        except Exception:
            # Minimal signature fallback for older/newer spafe releases
            feats = spafe_lfcc(signal_in, fs=sample_rate, num_ceps=num_ceps)
        return _normalize_cepstral_shape(feats, num_ceps=num_ceps)
    except Exception:
        # Pure librosa/scipy linear-filterbank cepstral fallback
        win_len = int(round(FRAME_LEN_SEC * sample_rate))
        hop_len = int(round(FRAME_HOP_SEC * sample_rate))
        stft_mag = np.abs(
            librosa.stft(window, n_fft=DEFAULT_NFFT, hop_length=hop_len, win_length=win_len, center=False)
        )
        power_spec = (stft_mag ** 2) + 1e-10
        linear_fb = np.linspace(0.0, 1.0, 40)
        # Triangular linear filterbank via interpolation across FFT bins
        n_bins = power_spec.shape[0]
        bin_edges = np.linspace(0, n_bins - 1, 42)
        fb = np.zeros((40, n_bins), dtype=np.float32)
        freqs = np.arange(n_bins, dtype=np.float32)
        for idx in range(40):
            left, center, right = bin_edges[idx], bin_edges[idx + 1], bin_edges[idx + 2]
            up = (freqs - left) / max(center - left, 1e-6)
            down = (right - freqs) / max(right - center, 1e-6)
            fb[idx] = np.maximum(0.0, np.minimum(up, down))
        _ = linear_fb
        log_energies = np.log(np.maximum(fb @ power_spec, 1e-10))
        ceps = dct(log_energies, type=2, axis=0, norm="ortho")[:num_ceps, :].T
        return _normalize_cepstral_shape(ceps, num_ceps=num_ceps)


def extract_cqcc(
    window: np.ndarray,
    sample_rate: int = TARGET_SAMPLE_RATE,
    num_ceps: int = DEFAULT_NUM_CEPS,
) -> np.ndarray:
    """Extract Constant-Q Cepstral Coefficients (CQCC) via spafe with librosa CQT fallback."""
    signal_in = window.astype(np.float64, copy=False)
    if np.max(np.abs(signal_in)) < 1e-9:
        signal_in = signal_in + 1e-9 * np.random.default_rng(1).standard_normal(signal_in.shape)

    try:
        from spafe.features.cqcc import cqcc as spafe_cqcc

        candidate_kwargs = {
            "num_ceps": num_ceps,
            "pre_emph": 1,
            "pre_emph_coeff": 0.97,
            "win_len": FRAME_LEN_SEC,
            "win_hop": FRAME_HOP_SEC,
            "win_type": "hamming",
            "nfft": DEFAULT_NFFT,
            "low_freq": 20,
            "high_freq": sample_rate // 2,
            "number_of_octaves": 7,
            "number_of_bins_per_octave": 12,
            "resampling_ratio": 1.0,
            "normalize": "mvn",
        }
        try:
            feats = _call_with_supported_kwargs(spafe_cqcc, signal_in, sample_rate, candidate_kwargs)
        except Exception:
            feats = spafe_cqcc(signal_in, fs=sample_rate, num_ceps=num_ceps)

        arr = _normalize_cepstral_shape(feats, num_ceps=num_ceps)
        if arr.shape[0] > 0:
            return arr
    except Exception:
        pass

    # Fallback: librosa CQT log-magnitude spectrum -> DCT cepstral coefficients
    hop_len = int(round(FRAME_HOP_SEC * sample_rate))
    cqt_mag = np.abs(
        librosa.cqt(
            y=window.astype(np.float32, copy=False),
            sr=sample_rate,
            hop_length=hop_len,
            fmin=32.7,
            n_bins=84,
            bins_per_octave=12,
        )
    )
    log_cqt = np.log(np.maximum(cqt_mag, 1e-10))
    ceps = dct(log_cqt, type=2, axis=0, norm="ortho")[:num_ceps, :].T
    return _normalize_cepstral_shape(ceps, num_ceps=num_ceps)


def _frame_signal(window: np.ndarray, frame_len: int, frame_hop: int) -> np.ndarray:
    """Slice 1D signal into overlapping frames of shape (n_frames, frame_len)."""
    if window.shape[0] < frame_len:
        window = np.pad(window, (0, frame_len - window.shape[0]), mode="constant")
    n_frames = 1 + (window.shape[0] - frame_len) // frame_hop
    strides = (window.strides[0] * frame_hop, window.strides[0])
    return np.lib.stride_tricks.as_strided(window, shape=(n_frames, frame_len), strides=strides).copy()


def extract_phase_mgd(
    window: np.ndarray,
    sample_rate: int = TARGET_SAMPLE_RATE,
    num_ceps: int = DEFAULT_NUM_CEPS,
    win_len_sec: float = FRAME_LEN_SEC,
    win_hop_sec: float = FRAME_HOP_SEC,
    nfft: int = DEFAULT_NFFT,
    gamma: float = 0.9,
    alpha: float = 0.4,
    lifter_order: int = 12,
) -> np.ndarray:
    """Extract Modified Group Delay Cepstral Coefficients (MGDCC) from STFT phase derivatives."""
    frame_len = int(round(win_len_sec * sample_rate))
    frame_hop = int(round(win_hop_sec * sample_rate))

    frames = _frame_signal(window.astype(np.float64, copy=False), frame_len, frame_hop)
    hamming = np.hamming(frame_len)
    n_indices = np.arange(frame_len, dtype=np.float64)

    x_win = frames * hamming
    y_win = x_win * n_indices

    # STFT of x[n] and time-weighted n * x[n] for exact spectral phase derivative
    spec_x = np.fft.rfft(x_win, n=nfft, axis=1)
    spec_y = np.fft.rfft(y_win, n=nfft, axis=1)

    # Cepstrally smoothed magnitude spectrum S(omega) prevents division-by-zero spikes
    log_mag = np.log(np.abs(spec_x) + 1e-8)
    cep_mag = dct(log_mag, type=2, axis=1, norm="ortho")
    cep_mag[:, lifter_order:] = 0.0
    smooth_log_mag = idct(cep_mag, type=2, axis=1, norm="ortho")
    smooth_mag = np.exp(np.clip(smooth_log_mag, -20.0, 20.0))

    numerator = (spec_x.real * spec_y.real) + (spec_x.imag * spec_y.imag)
    denominator = (smooth_mag ** (2.0 * gamma)) + 1e-8
    tau = numerator / denominator

    # Sign-preserving dynamic range compression (Modified Group Delay Function)
    mgd = np.sign(tau) * (np.abs(tau) ** alpha)
    mgdcc = dct(mgd, type=2, axis=1, norm="ortho")[:, :num_ceps]
    return _normalize_cepstral_shape(mgdcc, num_ceps=num_ceps)


def _align_frames(feature_matrix: np.ndarray, target_frames: int) -> np.ndarray:
    """Align a (n_frames, n_dims) matrix to target_frames along the time axis."""
    src_frames = feature_matrix.shape[0]
    if src_frames == target_frames:
        return feature_matrix
    if src_frames == 0:
        return np.zeros((target_frames, feature_matrix.shape[1]), dtype=np.float32)
    if src_frames == 1:
        return np.repeat(feature_matrix, target_frames, axis=0)

    src_x = np.linspace(0.0, 1.0, src_frames)
    dst_x = np.linspace(0.0, 1.0, target_frames)
    aligned = np.empty((target_frames, feature_matrix.shape[1]), dtype=np.float32)
    for col in range(feature_matrix.shape[1]):
        aligned[:, col] = np.interp(dst_x, src_x, feature_matrix[:, col])
    return aligned


def stack_window_features(lfcc_feat: np.ndarray, cqcc_feat: np.ndarray, phase_feat: np.ndarray) -> np.ndarray:
    """Align frame axes and horizontally stack LFCC, CQCC, and MGD phase features."""
    target_frames = phase_feat.shape[0] if phase_feat.shape[0] > 0 else lfcc_feat.shape[0]
    lfcc_aligned = _align_frames(lfcc_feat, target_frames)
    cqcc_aligned = _align_frames(cqcc_feat, target_frames)
    phase_aligned = _align_frames(phase_feat, target_frames)
    return np.concatenate([lfcc_aligned, cqcc_aligned, phase_aligned], axis=1).astype(np.float32, copy=False)


def extract_features_from_array(
    audio: np.ndarray,
    sample_rate: int = TARGET_SAMPLE_RATE,
    telephony: bool = False,
    window_sec: float = DEFAULT_WINDOW_SEC,
    hop_sec: float = DEFAULT_HOP_SEC,
    num_ceps: int = DEFAULT_NUM_CEPS,
) -> dict[str, Any]:
    """Run preprocessing, sliding-window slicing, and multi-domain feature extraction on 1D audio."""
    mono = np.asarray(audio, dtype=np.float32)
    if mono.ndim > 1:
        mono = np.mean(mono, axis=1, dtype=np.float32)
    if sample_rate != TARGET_SAMPLE_RATE:
        mono = resample_audio(mono, orig_sr=sample_rate, target_sr=TARGET_SAMPLE_RATE)

    if telephony:
        mono = apply_telephony_bandpass(mono, sample_rate=TARGET_SAMPLE_RATE)

    windows = slice_sliding_windows(
        mono,
        sample_rate=TARGET_SAMPLE_RATE,
        window_sec=window_sec,
        hop_sec=hop_sec,
    )

    window_results: list[dict[str, Any]] = []
    timestamps: list[tuple[float, float]] = []
    latencies_ms: list[float] = []

    for idx, (win_audio, start_sec, end_sec) in enumerate(windows):
        t0 = time.perf_counter()
        lfcc_feat = extract_lfcc(win_audio, sample_rate=TARGET_SAMPLE_RATE, num_ceps=num_ceps)
        cqcc_feat = extract_cqcc(win_audio, sample_rate=TARGET_SAMPLE_RATE, num_ceps=num_ceps)
        phase_feat = extract_phase_mgd(win_audio, sample_rate=TARGET_SAMPLE_RATE, num_ceps=num_ceps)
        stacked_feat = stack_window_features(lfcc_feat, cqcc_feat, phase_feat)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        timestamps.append((start_sec, end_sec))
        latencies_ms.append(latency_ms)
        window_results.append(
            {
                "window_index": idx,
                "start_sec": start_sec,
                "end_sec": end_sec,
                "latency_ms": latency_ms,
                "lfcc": lfcc_feat,
                "cqcc": cqcc_feat,
                "phase_mgd": phase_feat,
                "stacked": stacked_feat,
            }
        )

    avg_latency_ms = float(np.mean(latencies_ms)) if latencies_ms else 0.0
    return {
        "sample_rate": TARGET_SAMPLE_RATE,
        "telephony": telephony,
        "num_windows": len(window_results),
        "window_sec": window_sec,
        "hop_sec": hop_sec,
        "window_timestamps": timestamps,
        "latencies_ms": latencies_ms,
        "avg_latency_ms": avg_latency_ms,
        "windows": window_results,
    }


def extract_features_from_file(
    input_path: str | Path,
    telephony: bool = False,
    window_sec: float = DEFAULT_WINDOW_SEC,
    hop_sec: float = DEFAULT_HOP_SEC,
    num_ceps: int = DEFAULT_NUM_CEPS,
) -> dict[str, Any]:
    """Load an audio file and run the sliding-window feature extraction pipeline."""
    audio, sr = load_audio(input_path, target_sr=TARGET_SAMPLE_RATE)
    result = extract_features_from_array(
        audio=audio,
        sample_rate=sr,
        telephony=telephony,
        window_sec=window_sec,
        hop_sec=hop_sec,
        num_ceps=num_ceps,
    )
    result["input_path"] = str(input_path)
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="VERITAS acoustic & phase sliding-window feature extractor"
    )
    parser.add_argument(
        "--input",
        required=True,
        type=Path,
        help="Path to input .wav audio file",
    )
    parser.add_argument(
        "--telephony",
        action="store_true",
        help="Apply 300-3400 Hz Butterworth bandpass filter to simulate narrowband GSM/VoIP audio",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = extract_features_from_file(args.input, telephony=args.telephony)

    print(f"Input file:            {args.input}")
    print(f"Sample rate:           {result['sample_rate']} Hz")
    print(f"Telephony mode:        {result['telephony']}")
    print(f"Total windows:         {result['num_windows']}")
    print(f"Avg extraction time:   {result['avg_latency_ms']:.2f} ms / window")

    for win in result["windows"]:
        print(
            f"  Window {win['window_index']:02d} [{win['start_sec']:.2f}s - {win['end_sec']:.2f}s] | "
            f"LFCC={win['lfcc'].shape} | "
            f"CQCC={win['cqcc'].shape} | "
            f"PhaseMGD={win['phase_mgd'].shape} | "
            f"Stacked={win['stacked'].shape} | "
            f"{win['latency_ms']:.2f} ms"
        )


if __name__ == "__main__":
    main()
