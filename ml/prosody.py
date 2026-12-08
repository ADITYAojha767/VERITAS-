"""Layer 2 prosody analysis: rolling F0 contour, energy modulation, and pause regularity."""

from __future__ import annotations

from collections import deque
from typing import Any

import librosa
import numpy as np


class ProsodyTracker:
    """Stateful rolling tracker for pitch contour variation and speaking-rate/pause stability."""

    def __init__(self, max_windows: int = 8, sample_rate: int = 16000):
        self.max_windows = max(2, int(max_windows))
        self.sample_rate = int(sample_rate)
        self.f0_means: deque[float] = deque(maxlen=self.max_windows)
        self.f0_stds: deque[float] = deque(maxlen=self.max_windows)
        self.energy_cvs: deque[float] = deque(maxlen=self.max_windows)
        self.pause_regs: deque[float] = deque(maxlen=self.max_windows)
        self.window_count: int = 0

    def reset(self) -> None:
        """Clear rolling prosody history for a new streaming session."""
        self.f0_means.clear()
        self.f0_stds.clear()
        self.energy_cvs.clear()
        self.pause_regs.clear()
        self.window_count = 0

    def _extract_pitch_stats(self, audio: np.ndarray, sr: int) -> tuple[float, float, float]:
        """Estimate F0 mean, F0 std, and voiced ratio using YIN pitch tracking."""
        if audio.size < 1024 or float(np.max(np.abs(audio))) < 1e-5:
            return 0.0, 0.0, 0.0

        hop_length = max(160, int(round(0.020 * sr)))  # 20 ms hop
        frame_length = max(512, int(round(0.064 * sr)))  # ~64 ms frame
        rms = librosa.feature.rms(y=audio, frame_length=frame_length, hop_length=hop_length)[0]
        rms_thresh = max(1e-4, float(np.max(rms)) * 0.15)

        f0 = librosa.yin(
            y=audio.astype(np.float32, copy=False),
            fmin=65.0,
            fmax=360.0,
            sr=sr,
            frame_length=frame_length,
            hop_length=hop_length,
        )
        n = min(len(f0), len(rms))
        f0 = f0[:n]
        rms = rms[:n]

        voiced_mask = (rms >= rms_thresh) & (f0 >= 70.0) & (f0 <= 350.0)
        voiced_ratio = float(np.mean(voiced_mask)) if n > 0 else 0.0
        voiced_f0 = f0[voiced_mask]
        if voiced_f0.size < 3:
            return 0.0, 0.0, voiced_ratio

        # Robustly trim octave-jump outliers (5th-95th percentile) before measuring std.
        low_p, high_p = np.percentile(voiced_f0, [5.0, 95.0])
        trimmed = voiced_f0[(voiced_f0 >= low_p) & (voiced_f0 <= high_p)]
        if trimmed.size < 2:
            trimmed = voiced_f0

        return float(np.mean(trimmed)), float(np.std(trimmed)), voiced_ratio

    def _extract_rhythm_stats(self, audio: np.ndarray, sr: int) -> tuple[float, float, float]:
        """Compute energy CV, estimated syllable peak rate (Hz), and pause regularity."""
        if audio.size < 512 or float(np.max(np.abs(audio))) < 1e-5:
            return 0.0, 0.0, 0.0

        hop_length = max(80, int(round(0.010 * sr)))  # 10 ms
        frame_length = max(200, int(round(0.025 * sr)))  # 25 ms
        rms = librosa.feature.rms(y=audio, frame_length=frame_length, hop_length=hop_length)[0]
        mean_rms = float(np.mean(rms))
        if mean_rms < 1e-6:
            return 0.0, 0.0, 0.0

        energy_cv = float(np.std(rms) / (mean_rms + 1e-8))

        # Smooth RMS envelope and count modulation peaks (syllable proxy)
        kernel = np.hanning(7)
        kernel /= np.sum(kernel)
        smooth_rms = np.convolve(rms, kernel, mode="same")
        peak_thresh = float(np.mean(smooth_rms)) * 0.9
        peaks = (
            (smooth_rms[1:-1] > smooth_rms[:-2])
            & (smooth_rms[1:-1] >= smooth_rms[2:])
            & (smooth_rms[1:-1] > peak_thresh)
        )
        duration_sec = max(audio.size / sr, 1e-3)
        syllable_rate_hz = float(np.sum(peaks) / duration_sec)

        # Pause regularity: inspect low-energy segment lengths & sharp gate transitions
        pause_mask = smooth_rms < (float(np.max(smooth_rms)) * 0.28)
        pause_lengths: list[int] = []
        run_len = 0
        for is_pause in pause_mask:
            if is_pause:
                run_len += 1
            elif run_len > 0:
                pause_lengths.append(run_len)
                run_len = 0
        if run_len > 0:
            pause_lengths.append(run_len)

        if len(pause_lengths) >= 2:
            pause_cv = float(np.std(pause_lengths) / (np.mean(pause_lengths) + 1e-6))
            # Lower pause_cv means suspiciously uniform mechanical pauses -> higher regularity
            pause_regularity = float(np.clip(1.0 - pause_cv, 0.0, 1.0))
        else:
            # Measure how binary/step-gated the RMS distribution is (bimodal step vs smooth speech)
            rms_norm = smooth_rms / (float(np.max(smooth_rms)) + 1e-8)
            near_plateaus = float(np.mean((rms_norm < 0.25) | (rms_norm > 0.85)))
            pause_regularity = float(np.clip((near_plateaus - 0.55) / 0.45, 0.0, 1.0))

        return energy_cv, syllable_rate_hz, pause_regularity

    def update(self, audio_chunk: np.ndarray, sample_rate: int | None = None) -> dict[str, Any]:
        """Update rolling prosody statistics with a new window and compute prosody_risk."""
        sr = int(sample_rate or self.sample_rate)
        audio = np.asarray(audio_chunk, dtype=np.float32)
        if audio.ndim > 1:
            audio = np.mean(audio, axis=1, dtype=np.float32)

        f0_mean, f0_std, voiced_ratio = self._extract_pitch_stats(audio, sr)
        energy_cv, syllable_rate_hz, pause_regularity = self._extract_rhythm_stats(audio, sr)

        self.window_count += 1
        if voiced_ratio > 0.05 and f0_mean > 0.0:
            self.f0_means.append(f0_mean)
            self.f0_stds.append(f0_std)
        self.energy_cvs.append(energy_cv)
        self.pause_regs.append(pause_regularity)

        rolling_f0_std = float(np.std(self.f0_means)) if len(self.f0_means) >= 2 else f0_std
        avg_within_f0_std = float(np.mean(self.f0_stds)) if self.f0_stds else f0_std
        effective_f0_var = 0.65 * avg_within_f0_std + 0.35 * rolling_f0_std

        notes: list[str] = []

        if voiced_ratio < 0.05:
            notes.append("low_voiced_content")
            prosody_risk = 0.35
        else:
            # Flat pitch contour: natural speech typically exhibits >= 6-15 Hz F0 std over 2s
            pitch_flat_risk = float(np.clip((5.5 - effective_f0_var) / 4.5, 0.0, 1.0))
            if pitch_flat_risk >= 0.55:
                notes.append("flat_pitch_contour")

            # Mechanical pause / step-gate regularity
            rhythm_risk = float(np.clip(pause_regularity, 0.0, 1.0))
            if rhythm_risk >= 0.6:
                notes.append("mechanical_pause_regularity")

            # Unnaturally static energy envelope (lack of syllable dynamics)
            static_energy_risk = float(np.clip((0.22 - energy_cv) / 0.18, 0.0, 1.0))
            if static_energy_risk >= 0.55:
                notes.append("flat_energy_modulation")

            prosody_risk = float(
                np.clip(0.60 * pitch_flat_risk + 0.25 * rhythm_risk + 0.15 * static_energy_risk, 0.0, 1.0)
            )
            if not notes:
                notes.append("normal_variation")

        return {
            "prosody_risk": prosody_risk,
            "notes": notes,
            "summary": ", ".join(notes),
            "metrics": {
                "f0_mean_hz": round(f0_mean, 2),
                "f0_std_hz": round(f0_std, 2),
                "rolling_f0_std_hz": round(rolling_f0_std, 2),
                "voiced_ratio": round(voiced_ratio, 3),
                "energy_cv": round(energy_cv, 3),
                "syllable_rate_hz": round(syllable_rate_hz, 2),
                "pause_regularity": round(pause_regularity, 3),
                "windows_observed": self.window_count,
            },
        }
