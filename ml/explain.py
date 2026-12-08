"""Time-frequency saliency and band-attribution explainability for VERITAS."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ml.extract_features import (
    DEFAULT_NFFT,
    FRAME_HOP_SEC,
    FRAME_LEN_SEC,
    TARGET_SAMPLE_RATE,
    TELEPHONY_HIGH_HZ,
    TELEPHONY_LOW_HZ,
)
from ml.model import LCNNResNet

DEFAULT_CHECKPOINT_PATH = Path(__file__).resolve().parent / "artifacts" / "veritas_lcnn_resnet.pt"

# Six human-interpretable frequency bands up to 8 kHz Nyquist (16 kHz sample rate)
FREQ_BANDS: list[tuple[str, float, float]] = [
    ("0–300 Hz (Sub-bass / F0)", 0.0, 300.0),
    ("300–1000 Hz (Lower Formants)", 300.0, 1000.0),
    ("1000–2000 Hz (Mid Formants)", 1000.0, 2000.0),
    ("2000–3400 Hz (Upper Telephony)", 2000.0, 3400.0),
    ("3400–5500 Hz (Wideband Fricatives)", 3400.0, 5500.0),
    ("5500–8000 Hz (High Harmonics)", 5500.0, 8000.0),
]


def _downsample_1d(arr: np.ndarray, target_len: int) -> np.ndarray:
    if arr.size == target_len:
        return arr
    if arr.size == 0:
        return np.zeros(target_len, dtype=np.float32)
    src_x = np.linspace(0.0, 1.0, arr.size)
    dst_x = np.linspace(0.0, 1.0, target_len)
    return np.interp(dst_x, src_x, arr).astype(np.float32)


class ExplainabilityEngine:
    """Computes compact 2D time-frequency saliency maps and band-level attribution."""

    def __init__(self, checkpoint_path: str | Path = DEFAULT_CHECKPOINT_PATH):
        self.checkpoint_path = Path(checkpoint_path)
        self.torch_model: LCNNResNet | None = None
        self._load_torch_model()

    def _load_torch_model(self) -> None:
        if not self.checkpoint_path.is_file():
            return
        try:
            ckpt = torch.load(str(self.checkpoint_path), map_location="cpu", weights_only=False)
            feature_dim = int(ckpt.get("feature_dim", 60))
            model = LCNNResNet(feature_dim=feature_dim, num_classes=2)
            model.load_state_dict(ckpt["model_state_dict"])
            model.eval()
            self.torch_model = model
        except Exception:
            self.torch_model = None

    def _compute_grad_cam(self, stacked_features: np.ndarray) -> tuple[np.ndarray, dict[str, float], str]:
        """Compute Grad-CAM temporal/domain saliency over LCNNResNet.block3."""
        assert self.torch_model is not None
        activations: list[torch.Tensor] = []
        gradients: list[torch.Tensor] = []

        def fwd_hook(_mod: Any, _inp: Any, out: torch.Tensor) -> None:
            activations.append(out)
            out.retain_grad()

        handle = self.torch_model.block3.register_forward_hook(fwd_hook)
        try:
            x = torch.from_numpy(stacked_features).float().unsqueeze(0).unsqueeze(0)
            x.requires_grad_(True)
            self.torch_model.zero_grad(set_to_none=True)
            logits = self.torch_model(x)
            # Explain synthetic/spoof class (index 1) relative to genuine (index 0)
            target_score = logits[0, 1] - logits[0, 0]
            target_score.backward()

            act = activations[0].detach()[0]  # (C, T', F')
            grad = activations[0].grad.detach()[0] if activations[0].grad is not None else torch.zeros_like(act)
            weights = grad.mean(dim=(1, 2), keepdim=True)  # (C, 1, 1)
            cam = torch.relu((weights * act).sum(dim=0)).numpy()  # (T', F')

            # Fallback to input gradient magnitude if ReLU CAM is flat
            if float(np.max(cam)) < 1e-7 and x.grad is not None:
                cam = np.abs(x.grad.detach()[0, 0].numpy())

            # Domain importance across LFCC (0:20), CQCC (20:40), PhaseMGD (40:60) via input grads
            if x.grad is not None:
                in_grad = np.abs(x.grad.detach()[0, 0].numpy())
                lfcc_imp = float(np.mean(in_grad[:, :20]))
                cqcc_imp = float(np.mean(in_grad[:, 20:40]))
                mgd_imp = float(np.mean(in_grad[:, 40:60]))
            else:
                lfcc_imp = cqcc_imp = mgd_imp = 1.0 / 3.0

            total_dom = max(lfcc_imp + cqcc_imp + mgd_imp, 1e-8)
            domain_importance = {
                "lfcc": round(lfcc_imp / total_dom, 3),
                "cqcc": round(cqcc_imp / total_dom, 3),
                "phase_mgd": round(mgd_imp / total_dom, 3),
            }
            return cam, domain_importance, "grad_cam"
        finally:
            handle.remove()

    def _compute_spectral_phase_fallback(self, stacked_features: np.ndarray) -> tuple[np.ndarray, dict[str, float], str]:
        """Fast spectral-energy/phase-deviation fallback when PyTorch weights are unavailable."""
        # Temporal deviation from frame mean captures anomalous rigidity or transients
        centered = np.abs(stacked_features - np.mean(stacked_features, axis=0, keepdims=True))
        lfcc_imp = float(np.mean(centered[:, :20]))
        cqcc_imp = float(np.mean(centered[:, 20:40]))
        mgd_imp = float(np.mean(centered[:, 40:60]))
        total_dom = max(lfcc_imp + cqcc_imp + mgd_imp, 1e-8)
        domain_importance = {
            "lfcc": round(lfcc_imp / total_dom, 3),
            "cqcc": round(cqcc_imp / total_dom, 3),
            "phase_mgd": round(mgd_imp / total_dom, 3),
        }
        return centered, domain_importance, "spectral_phase_fallback"

    def _compute_band_energy_map(
        self,
        window_audio: np.ndarray,
        sample_rate: int,
        telephony: bool,
        time_bins: int = 24,
    ) -> tuple[np.ndarray, list[str], dict[str, float]]:
        """Compute normalized time x frequency-band energy + spectral-flux deviation matrix."""
        frame_len = int(round(FRAME_LEN_SEC * sample_rate))
        hop_len = int(round(FRAME_HOP_SEC * sample_rate))
        if window_audio.size < frame_len:
            window_audio = np.pad(window_audio, (0, frame_len - window_audio.size), mode="constant")

        n_frames = 1 + (window_audio.size - frame_len) // hop_len
        strides = (window_audio.strides[0] * hop_len, window_audio.strides[0])
        frames = np.lib.stride_tricks.as_strided(window_audio, shape=(n_frames, frame_len), strides=strides)
        hamming = np.hamming(frame_len)
        spec = np.fft.rfft(frames * hamming, n=DEFAULT_NFFT, axis=1)
        mag = np.abs(spec)
        phase_diff = np.abs(np.diff(np.unwrap(np.angle(spec), axis=0), axis=0, prepend=0.0))
        freqs = np.fft.rfftfreq(DEFAULT_NFFT, d=1.0 / sample_rate)

        # Combine log-magnitude presence with frame-to-frame phase irregularity
        anomaly_spec = np.log1p(mag) * (0.4 + 0.6 * np.tanh(phase_diff / np.pi))

        band_rows: list[np.ndarray] = []
        band_labels: list[str] = []
        band_scores: dict[str, float] = {}

        for label, lo_hz, hi_hz in FREQ_BANDS:
            band_labels.append(label)
            if telephony and (hi_hz <= TELEPHONY_LOW_HZ or lo_hz >= TELEPHONY_HIGH_HZ):
                row = np.zeros(time_bins, dtype=np.float32)
                band_rows.append(row)
                band_scores[label] = 0.0
                continue

            eff_lo = max(lo_hz, TELEPHONY_LOW_HZ) if telephony else lo_hz
            eff_hi = min(hi_hz, TELEPHONY_HIGH_HZ) if telephony else hi_hz
            mask = (freqs >= eff_lo) & (freqs < eff_hi)
            if not np.any(mask):
                row = np.zeros(time_bins, dtype=np.float32)
            else:
                band_series = np.mean(anomaly_spec[:, mask], axis=1)
                row = _downsample_1d(band_series, time_bins)
            band_rows.append(row)
            band_scores[label] = float(np.mean(row))

        band_matrix = np.stack(band_rows, axis=0)  # (n_bands, time_bins)
        return band_matrix, band_labels, band_scores

    def explain_window(
        self,
        window_audio: np.ndarray,
        stacked_features: np.ndarray,
        sample_rate: int = TARGET_SAMPLE_RATE,
        telephony: bool = False,
        time_bins: int = 24,
    ) -> dict[str, Any]:
        """Generate a normalized 2D saliency heatmap and top contributing frequency band notes."""
        t0 = time.perf_counter()

        if self.torch_model is not None:
            try:
                cam_raw, domain_importance, method = self._compute_grad_cam(stacked_features)
            except Exception:
                cam_raw, domain_importance, method = self._compute_spectral_phase_fallback(stacked_features)
        else:
            cam_raw, domain_importance, method = self._compute_spectral_phase_fallback(stacked_features)

        # Temporal saliency weights from Grad-CAM / feature deviation (length = time_bins)
        temporal_cam = _downsample_1d(np.mean(cam_raw, axis=1), time_bins)
        if float(np.max(temporal_cam)) > 1e-8:
            temporal_cam = temporal_cam / float(np.max(temporal_cam))
        else:
            temporal_cam = np.ones(time_bins, dtype=np.float32)

        band_matrix, band_labels, band_scores = self._compute_band_energy_map(
            window_audio=window_audio,
            sample_rate=sample_rate,
            telephony=telephony,
            time_bins=time_bins,
        )

        # Modulate band spectrogram map by Grad-CAM temporal attention
        saliency = band_matrix * (0.45 + 0.55 * temporal_cam[np.newaxis, :])
        max_val = float(np.max(saliency))
        if max_val > 1e-8:
            saliency = saliency / max_val
        saliency = np.clip(saliency, 0.0, 1.0)

        # Recompute band importance after Grad-CAM modulation, zeroing masked telephony bands
        band_importance: dict[str, float] = {}
        for idx, label in enumerate(band_labels):
            score = float(np.mean(saliency[idx])) if band_scores[label] > 0.0 else 0.0
            band_importance[label] = score

        total_band = sum(band_importance.values())
        if total_band > 1e-8:
            band_importance = {k: round(v / total_band, 3) for k, v in band_importance.items()}

        sorted_bands = sorted(
            ((k, v) for k, v in band_importance.items() if v > 0.0),
            key=lambda kv: kv[1],
            reverse=True,
        )
        top_bands = [k for k, _ in sorted_bands[:2]]
        top_domain = max(domain_importance.items(), key=lambda kv: kv[1])[0]

        if telephony:
            summary = (
                f"Telephony mode (300–3400 Hz): peak attribution in {', '.join(top_bands) if top_bands else 'passband'}; "
                f"dominant cue={top_domain.upper()}"
            )
        else:
            summary = (
                f"Wideband mode (0–8000 Hz): peak attribution in {', '.join(top_bands) if top_bands else 'full spectrum'}; "
                f"dominant cue={top_domain.upper()}"
            )

        explain_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "method": method,
            "telephony": telephony,
            "freq_bands_hz": band_labels,
            "band_importance": band_importance,
            "top_bands": top_bands,
            "domain_importance": domain_importance,
            "heatmap": [[round(float(val), 3) for val in row] for row in saliency],
            "summary": summary,
            "explain_ms": round(explain_ms, 2),
        }
