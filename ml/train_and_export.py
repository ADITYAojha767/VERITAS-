"""Training, validation (Accuracy + EER), and ONNX export pipeline for VERITAS."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch
import torch.nn as nn
from scipy import signal
from torch.utils.data import DataLoader, TensorDataset

from ml.export_onnx import (
    DEFAULT_ARTIFACTS_DIR,
    DEFAULT_CHECKPOINT_PATH,
    DEFAULT_ONNX_FP32_PATH,
    DEFAULT_ONNX_INT8_PATH,
    export_and_benchmark,
)
from ml.extract_features import (
    TARGET_SAMPLE_RATE,
    extract_features_from_array,
    load_audio,
)
from ml.generate_test_sample import (
    generate_human_like_clip,
    generate_synthetic_like_clip,
)
from ml.model import LCNNResNet


def compute_eer(y_true: np.ndarray, spoof_scores: np.ndarray) -> float:
    """Compute Equal Error Rate (EER) where False Positive Rate equals False Negative Rate."""
    y_true = np.asarray(y_true, dtype=np.int64)
    scores = np.asarray(spoof_scores, dtype=np.float64)
    positives = np.sum(y_true == 1)
    negatives = np.sum(y_true == 0)
    if positives == 0 or negatives == 0:
        return 0.0

    thresholds = np.unique(scores)
    thresholds = np.concatenate(([scores.min() - 1e-6], thresholds, [scores.max() + 1e-6]))

    fpr = np.empty_like(thresholds)
    fnr = np.empty_like(thresholds)
    for i, thr in enumerate(thresholds):
        preds = scores >= thr
        fp = np.sum((preds == 1) & (y_true == 0))
        fn = np.sum((preds == 0) & (y_true == 1))
        fpr[i] = fp / negatives
        fnr[i] = fn / positives

    idx = int(np.argmin(np.abs(fpr - fnr)))
    return float(0.5 * (fpr[idx] + fnr[idx]))


def _generate_varied_synthetic_dataset(
    clips_per_class: int = 10,
    seed: int = 7,
) -> tuple[list[tuple[np.ndarray, int]], list[tuple[np.ndarray, int]]]:
    """Generate varied bonafide-like and spoof-like 4s clips in memory for smoke testing."""
    rng = np.random.default_rng(seed)
    bonafide_clips: list[tuple[np.ndarray, int]] = []
    spoof_clips: list[tuple[np.ndarray, int]] = []

    for i in range(clips_per_class):
        # Bonafide-like: natural pitch jitter, shimmer, breath noise, shifting formants
        human_clip = generate_human_like_clip(duration_sec=4.0, sample_rate=TARGET_SAMPLE_RATE, seed=seed + i)
        gain = float(rng.uniform(0.65, 1.0))
        bonafide_clips.append(((human_clip * gain).astype(np.float32), 0))

        # Spoof-like: phase-locked rigid harmonics with varied pitch and static vocoder formants
        n_samples = int(round(4.0 * TARGET_SAMPLE_RATE))
        t = np.linspace(0.0, 4.0, n_samples, endpoint=False)
        f0 = float(rng.uniform(105.0, 185.0))
        exc = np.zeros(n_samples, dtype=np.float64)
        for k in range(1, 20):
            exc += (1.0 / k) * np.sin(2.0 * np.pi * (k * f0) * t)
        b, a = signal.iirpeak(float(rng.uniform(620.0, 850.0)), Q=8.0, fs=TARGET_SAMPLE_RATE)
        b2, a2 = signal.iirpeak(float(rng.uniform(1150.0, 1850.0)), Q=10.0, fs=TARGET_SAMPLE_RATE)
        spoof_sig = signal.lfilter(b, a, exc) + 0.7 * signal.lfilter(b2, a2, exc)
        if i % 2 == 0:
            spoof_sig = generate_synthetic_like_clip(duration_sec=4.0, sample_rate=TARGET_SAMPLE_RATE)
        else:
            gate = np.where((t % 0.8) < 0.65, 1.0, 0.12)
            spoof_sig = spoof_sig * gate
            spoof_sig = 0.7 * spoof_sig / (np.max(np.abs(spoof_sig)) + 1e-9)
        spoof_clips.append((spoof_sig.astype(np.float32), 1))

    split_idx = max(1, int(round(0.75 * clips_per_class)))
    train_clips = bonafide_clips[:split_idx] + spoof_clips[:split_idx]
    val_clips = bonafide_clips[split_idx:] + spoof_clips[split_idx:]
    rng.shuffle(train_clips)
    rng.shuffle(val_clips)
    return train_clips, val_clips


def _load_dataset_dir(
    dataset_dir: Path,
    val_ratio: float = 0.2,
    seed: int = 42,
) -> tuple[list[tuple[np.ndarray, int]], list[tuple[np.ndarray, int]]]:
    """Load bonafide/ (label=0) and spoof/ (label=1) .wav/.flac files into train/val splits."""
    bonafide_dir = dataset_dir / "bonafide"
    spoof_dir = dataset_dir / "spoof"
    if not bonafide_dir.is_dir() or not spoof_dir.is_dir():
        raise FileNotFoundError(
            f"Expected 'bonafide/' and 'spoof/' directories inside {dataset_dir}"
        )

    exts = {".wav", ".flac"}
    bonafide_files = sorted(p for p in bonafide_dir.rglob("*") if p.suffix.lower() in exts)
    spoof_files = sorted(p for p in spoof_dir.rglob("*") if p.suffix.lower() in exts)
    if not bonafide_files or not spoof_files:
        raise ValueError(
            f"Need at least one .wav/.flac file in both {bonafide_dir} and {spoof_dir}"
        )

    rng = np.random.default_rng(seed)

    def _split_files(files: list[Path], label: int) -> tuple[list[tuple[np.ndarray, int]], list[tuple[np.ndarray, int]]]:
        perm = list(files)
        rng.shuffle(perm)
        n_val = max(1, int(round(len(perm) * val_ratio))) if len(perm) > 1 else 0
        val_paths = perm[:n_val]
        train_paths = perm[n_val:] if n_val < len(perm) else perm

        train_items = [(load_audio(p, target_sr=TARGET_SAMPLE_RATE)[0], label) for p in train_paths]
        val_items = [(load_audio(p, target_sr=TARGET_SAMPLE_RATE)[0], label) for p in val_paths]
        return train_items, val_items

    tr_b, va_b = _split_files(bonafide_files, 0)
    tr_s, va_s = _split_files(spoof_files, 1)
    train_clips = tr_b + tr_s
    val_clips = va_b + va_s
    rng.shuffle(train_clips)
    rng.shuffle(val_clips)
    return train_clips, val_clips


def _extract_window_tensors(
    clips: list[tuple[np.ndarray, int]],
    augment_telephony: bool = False,
    telephony_prob: float = 0.4,
    seed: int = 42,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert audio clips into (N, 1, T, F) feature tensors and integer class labels."""
    rng = np.random.default_rng(seed)
    feature_maps: list[np.ndarray] = []
    labels: list[int] = []

    for audio, label in clips:
        use_telephony = bool(augment_telephony and rng.random() < telephony_prob)
        res = extract_features_from_array(
            audio=audio,
            sample_rate=TARGET_SAMPLE_RATE,
            telephony=use_telephony,
        )
        for win in res["windows"]:
            feature_maps.append(win["stacked"])
            labels.append(label)

        # For training with augmentation, also keep clean copy if telephony was applied
        if use_telephony:
            clean_res = extract_features_from_array(
                audio=audio,
                sample_rate=TARGET_SAMPLE_RATE,
                telephony=False,
            )
            for win in clean_res["windows"]:
                feature_maps.append(win["stacked"])
                labels.append(label)

    x_arr = np.stack(feature_maps, axis=0).astype(np.float32)  # (N, T, F)
    x_tensor = torch.from_numpy(x_arr).unsqueeze(1)  # (N, 1, T, F)
    y_tensor = torch.tensor(labels, dtype=torch.long)
    return x_tensor, y_tensor


def train_model(
    train_x: torch.Tensor,
    train_y: torch.Tensor,
    val_x: torch.Tensor,
    val_y: torch.Tensor,
    epochs: int = 12,
    batch_size: int = 16,
    lr: float = 1e-3,
    checkpoint_path: str | Path = DEFAULT_CHECKPOINT_PATH,
    seed: int = 42,
) -> dict[str, Any]:
    """Train LCNNResNet with AdamW and CrossEntropyLoss, saving the best checkpoint."""
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    feature_dim = int(train_x.shape[-1])
    time_frames = int(train_x.shape[2])

    model = LCNNResNet(feature_dim=feature_dim, num_classes=2).to(device)
    mean = train_x.mean(dim=(0, 1, 2))
    std = train_x.std(dim=(0, 1, 2), unbiased=False).clamp(min=1e-5)
    model.set_normalization(mean.to(device), std.to(device))

    train_loader = DataLoader(
        TensorDataset(train_x, train_y),
        batch_size=min(batch_size, len(train_x)),
        shuffle=True,
    )
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    ckpt_path = Path(checkpoint_path)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    best_score = -1.0
    best_metrics: dict[str, Any] = {}

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item()) * bx.size(0)

        train_loss = running_loss / max(1, len(train_x))

        model.eval()
        with torch.no_grad():
            val_logits = model(val_x.to(device))
            val_probs = torch.softmax(val_logits, dim=-1)[:, 1].cpu().numpy()
            val_preds = torch.argmax(val_logits, dim=-1).cpu().numpy()
            val_targets = val_y.numpy()

        val_acc = float(np.mean(val_preds == val_targets))
        val_eer = compute_eer(val_targets, val_probs)
        selection_score = val_acc - val_eer

        print(
            f"Epoch {epoch:02d}/{epochs:02d} | "
            f"train_loss={train_loss:.4f} | "
            f"val_acc={val_acc * 100:.2f}% | "
            f"val_eer={val_eer * 100:.2f}%"
        )

        if selection_score >= best_score:
            best_score = selection_score
            best_metrics = {
                "epoch": epoch,
                "val_acc": val_acc,
                "val_eer": val_eer,
                "train_loss": train_loss,
            }
            torch.save(
                {
                    "model_state_dict": model.cpu().state_dict(),
                    "feature_dim": feature_dim,
                    "time_frames": time_frames,
                    "best_val_acc": val_acc,
                    "best_val_eer": val_eer,
                },
                str(ckpt_path),
            )
            model.to(device)

    print(
        f"\nSaved best checkpoint to {ckpt_path} "
        f"(epoch={best_metrics['epoch']}, val_acc={best_metrics['val_acc'] * 100:.2f}%, "
        f"val_eer={best_metrics['val_eer'] * 100:.2f}%)"
    )
    return {
        "checkpoint_path": str(ckpt_path),
        "feature_dim": feature_dim,
        "time_frames": time_frames,
        **best_metrics,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train VERITAS LCNN-ResNet and export INT8 ONNX")
    mode_group = parser.add_mutually_exclusive_group(required=True)
    mode_group.add_argument(
        "--dataset-dir",
        type=Path,
        help="Dataset root containing bonafide/ and spoof/ folders of .wav or .flac clips",
    )
    mode_group.add_argument(
        "--synthetic-smoke-test",
        action="store_true",
        help="Run end-to-end training & ONNX export on an in-memory synthetic dataset",
    )
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--artifacts-dir", type=Path, default=DEFAULT_ARTIFACTS_DIR)
    parser.add_argument("--clips-per-class", type=int, default=10, help="Smoke-test clips per class")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    artifacts_dir = args.artifacts_dir
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = artifacts_dir / DEFAULT_CHECKPOINT_PATH.name
    fp32_path = artifacts_dir / DEFAULT_ONNX_FP32_PATH.name
    int8_path = artifacts_dir / DEFAULT_ONNX_INT8_PATH.name

    if args.synthetic_smoke_test:
        print(f"Generating in-memory synthetic dataset ({args.clips_per_class} clips/class)...")
        train_clips, val_clips = _generate_varied_synthetic_dataset(clips_per_class=args.clips_per_class)
    else:
        print(f"Loading dataset from {args.dataset_dir}...")
        train_clips, val_clips = _load_dataset_dir(args.dataset_dir)

    print("Extracting sliding-window LFCC + CQCC + MGD features (with random telephony augmentation)...")
    train_x, train_y = _extract_window_tensors(train_clips, augment_telephony=True, telephony_prob=0.4)
    val_x, val_y = _extract_window_tensors(val_clips, augment_telephony=False)
    print(f"Train tensor shape: {tuple(train_x.shape)} | Val tensor shape: {tuple(val_x.shape)}")

    train_model(
        train_x=train_x,
        train_y=train_y,
        val_x=val_x,
        val_y=val_y,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        checkpoint_path=ckpt_path,
    )

    export_and_benchmark(
        checkpoint_path=ckpt_path,
        onnx_fp32_path=fp32_path,
        onnx_int8_path=int8_path,
        num_runs=50,
    )


if __name__ == "__main__":
    main()
