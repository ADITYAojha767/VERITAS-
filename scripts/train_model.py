"""VERITAS LCNN-ResNet training, calibration, evaluation, and FP32/INT8 ONNX export.

Reads leak-free grouped train/val/test splits from prepared_dataset/manifest.csv,
handles variable-length audio via active 2.0s windowing/padding, addresses class
imbalance, calibrates temperature + threshold on val, evaluates EER/FPR/FNR/Accuracy/
ROC-AUC on val and test, and exports + verifies FP32 and INT8 ONNX models.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
from scipy import optimize
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

from ml.export_onnx import benchmark_onnx_models, export_checkpoint_to_onnx
from ml.extract_features import (
    DEFAULT_NUM_CEPS,
    DEFAULT_WINDOW_SEC,
    TARGET_SAMPLE_RATE,
    apply_telephony_bandpass,
    extract_cqcc,
    extract_lfcc,
    extract_phase_mgd,
    load_audio,
    stack_window_features,
)
from ml.inference import SILENCE_RMS_THRESHOLD, VeritasDetector
from ml.model import LCNNResNet
from ml.train_and_export import compute_eer

LABEL_TO_INDEX = {
    "genuine": 0,
    "bonafide": 0,
    "synthetic_spoof": 1,
    "spoof": 1,
}
INDEX_TO_LABEL = {0: "genuine", 1: "synthetic_spoof"}
WINDOW_SAMPLES = int(round(DEFAULT_WINDOW_SEC * TARGET_SAMPLE_RATE))  # 32000


def _trimmed_mean_llr(llrs: list[float], trim_fraction: float = 0.20) -> float:
    """Compute VERITAS Section 5 trimmed-mean LLR across a clip's windows."""
    if not llrs:
        return 0.0
    if len(llrs) < 3:
        return float(np.mean(llrs))
    arr = np.sort(np.asarray(llrs, dtype=np.float64))
    trim = int(len(arr) * trim_fraction)
    if trim > 0 and 2 * trim < len(arr):
        arr = arr[trim:-trim]
    return float(np.mean(arr))


def _sigmoid_neg_llr(llr: float) -> float:
    clipped = float(np.clip(llr, -50.0, 50.0))
    return float(1.0 / (1.0 + np.exp(clipped)))


def compute_eer_with_threshold(y_true: np.ndarray, spoof_scores: np.ndarray) -> tuple[float, float]:
    """Return (eer, eer_threshold) where FPR ~= FNR."""
    y_arr = np.asarray(y_true, dtype=np.int64)
    scores = np.asarray(spoof_scores, dtype=np.float64)
    positives = int(np.sum(y_arr == 1))
    negatives = int(np.sum(y_arr == 0))
    if positives == 0 or negatives == 0:
        return 0.0, 0.5

    thresholds = np.unique(scores)
    thresholds = np.concatenate(([scores.min() - 1e-6], thresholds, [scores.max() + 1e-6]))

    best_idx = 0
    best_diff = float("inf")
    best_eer = 0.0
    for i, thr in enumerate(thresholds):
        preds = scores >= thr
        fpr = float(np.sum((preds == 1) & (y_arr == 0))) / negatives
        fnr = float(np.sum((preds == 0) & (y_arr == 1))) / positives
        diff = abs(fpr - fnr)
        if diff < best_diff:
            best_diff = diff
            best_idx = i
            best_eer = 0.5 * (fpr + fnr)
    return float(best_eer), float(np.clip(thresholds[best_idx], 0.01, 0.99))


def compute_binary_metrics(
    y_true: np.ndarray,
    spoof_probs: np.ndarray,
    threshold: float = 0.50,
) -> dict[str, Any]:
    """Compute EER, ROC-AUC, accuracy, FPR, FNR, and confusion matrix counts."""
    y_arr = np.asarray(y_true, dtype=np.int64)
    probs = np.asarray(spoof_probs, dtype=np.float64)
    n_total = int(len(y_arr))
    positives = int(np.sum(y_arr == 1))
    negatives = int(np.sum(y_arr == 0))

    preds = (probs >= float(threshold)).astype(np.int64)
    tp = int(np.sum((preds == 1) & (y_arr == 1)))
    fp = int(np.sum((preds == 1) & (y_arr == 0)))
    tn = int(np.sum((preds == 0) & (y_arr == 0)))
    fn = int(np.sum((preds == 0) & (y_arr == 1)))

    accuracy = float((tp + tn) / n_total) if n_total > 0 else 0.0
    fpr = float(fp / negatives) if negatives > 0 else 0.0
    fnr = float(fn / positives) if positives > 0 else 0.0

    roc_auc: float | None = None
    if positives > 0 and negatives > 0:
        roc_auc = float(roc_auc_score(y_arr, probs))
    eer, eer_threshold = compute_eer_with_threshold(y_arr, probs)

    return {
        "n_samples": n_total,
        "n_genuine": negatives,
        "n_synthetic_spoof": positives,
        "threshold": float(threshold),
        "accuracy": round(accuracy, 6),
        "fpr": round(fpr, 6),
        "fnr": round(fnr, 6),
        "eer": round(eer, 6),
        "eer_threshold": round(eer_threshold, 6),
        "roc_auc": round(roc_auc, 6) if roc_auc is not None else None,
        "confusion_matrix": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
    }


def load_manifest_splits(manifest_path: str | Path) -> dict[str, list[dict[str, Any]]]:
    """Load prepared_dataset/manifest.csv and enforce zero group overlap across splits."""
    m_path = Path(manifest_path).resolve()
    if not m_path.is_file():
        raise FileNotFoundError(f"Manifest file not found: {m_path}")

    base_dir = m_path.parent
    splits: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    split_groups: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}

    with m_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            split = str(row["split"]).strip().lower()
            if split not in splits:
                raise ValueError(f"Unsupported split '{split}' in {m_path}")

            raw_label = str(row["label"]).strip().lower()
            if raw_label not in LABEL_TO_INDEX:
                raise ValueError(
                    f"Unsupported label '{row['label']}' in {m_path}; expected genuine/bonafide or synthetic_spoof/spoof"
                )

            raw_audio = Path(str(row["audio_path"]).strip())
            audio_path = raw_audio if raw_audio.is_absolute() else (base_dir / raw_audio).resolve()

            group_id = str(row["group_id"]).strip()
            split_groups[split].add(group_id)
            splits[split].append(
                {
                    "clip_id": str(row["clip_id"]).strip(),
                    "audio_path": str(audio_path),
                    "label": LABEL_TO_INDEX[raw_label],
                    "label_name": INDEX_TO_LABEL[LABEL_TO_INDEX[raw_label]],
                    "split": split,
                    "group_id": group_id,
                    "source_dataset": str(row.get("source_dataset") or "unknown").strip(),
                    "duration_sec": float(row.get("duration_sec") or 0.0),
                }
            )

    overlap_pairs = [
        ("train", "val", split_groups["train"] & split_groups["val"]),
        ("train", "test", split_groups["train"] & split_groups["test"]),
        ("val", "test", split_groups["val"] & split_groups["test"]),
    ]
    leaks = {f"{a}&{b}": len(g) for a, b, g in overlap_pairs if g}
    if leaks:
        raise RuntimeError(f"Split leakage detected across group_id sets: {leaks}")

    return splits


def stratified_subsample(
    rows: list[dict[str, Any]],
    max_samples: int | None,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Deterministically subsample up to max_samples while preserving class & minority-source diversity."""
    if max_samples is None or max_samples <= 0 or len(rows) <= max_samples:
        return list(rows)

    rng = np.random.default_rng(seed)

    def _pick_balanced_sources(class_rows: list[dict[str, Any]], target_n: int) -> list[dict[str, Any]]:
        if len(class_rows) <= target_n:
            return list(class_rows)
        by_source: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in class_rows:
            by_source[str(r.get("source_dataset") or "unknown")].append(r)
        for src in by_source:
            perm = rng.permutation(len(by_source[src]))
            by_source[src] = [by_source[src][int(i)] for i in perm]

        # Prioritize rarer diverse sources (e.g. local_calls, modern_tts_edge) before majority corpus
        sources_ordered = sorted(by_source.keys(), key=lambda s: len(by_source[s]))
        picked: list[dict[str, Any]] = []
        remaining_budget = target_n
        for idx, src in enumerate(sources_ordered):
            rem_sources = len(sources_ordered) - idx
            fair_cap = max(1, remaining_budget // rem_sources)
            pool = by_source[src]
            # Keep all minority source clips up to fair_cap (or up to 50% of budget when multiple sources exist)
            take = pool[: min(len(pool), fair_cap)] if idx < len(sources_ordered) - 1 else pool[:remaining_budget]
            picked.extend(take)
            remaining_budget = max(0, target_n - len(picked))
        if len(picked) < target_n:
            already = {id(r) for r in picked}
            leftovers = [r for r in class_rows if id(r) not in already]
            perm = rng.permutation(len(leftovers))
            picked.extend(leftovers[int(i)] for i in perm[: target_n - len(picked)])
        return picked[:target_n]

    by_class: dict[int, list[dict[str, Any]]] = {0: [], 1: []}
    for r in rows:
        by_class[int(r["label"])].append(r)

    target_per_class = max(1, max_samples // 2)
    picked_0 = _pick_balanced_sources(by_class[0], target_per_class)
    picked_1 = _pick_balanced_sources(by_class[1], max_samples - len(picked_0))
    if len(picked_0) + len(picked_1) < max_samples:
        extra_0 = _pick_balanced_sources(by_class[0], max_samples - len(picked_1))
        picked_0 = extra_0

    combined = picked_0 + picked_1
    rng.shuffle(combined)
    return combined


def _select_active_windows(
    audio: np.ndarray,
    max_windows: int,
    window_samples: int = WINDOW_SAMPLES,
) -> list[np.ndarray]:
    """Slice variable-length audio cleanly into up to max_windows 2.0s windows.

    Short clips (< 2.0s) are right-padded to 2.0s; multi-minute clips are sampled
    at evenly spaced active speech segments without letting a single call dominate.
    """
    n = int(audio.shape[0])
    if n <= window_samples:
        padded = np.pad(audio, (0, window_samples - n), mode="constant") if n < window_samples else audio
        return [np.ascontiguousarray(padded, dtype=np.float32)]

    hop = window_samples // 2  # 1.0s stride
    candidate_starts = list(range(0, n - window_samples + 1, hop))
    tail_start = n - window_samples
    if candidate_starts[-1] != tail_start:
        candidate_starts.append(tail_start)

    # Prefer active non-silent windows when evaluating/training long calls
    active_starts = [
        s
        for s in candidate_starts
        if float(np.sqrt(np.mean(audio[s : s + window_samples] ** 2))) >= SILENCE_RMS_THRESHOLD
    ]
    chosen_pool = active_starts if active_starts else candidate_starts

    if len(chosen_pool) > max_windows:
        indices = np.linspace(0, len(chosen_pool) - 1, num=max_windows, dtype=int)
        chosen_pool = [chosen_pool[int(i)] for i in indices]

    return [np.ascontiguousarray(audio[s : s + window_samples], dtype=np.float32) for s in chosen_pool]


def _extract_clip_windows_worker(
    task: tuple[int, dict[str, Any], int, float, int],
) -> tuple[int, int, list[np.ndarray]]:
    """Top-level picklable worker extracting (198, 60) stacked maps for one clip."""
    clip_idx, row, max_windows, telephony_aug_prob, base_seed = task
    audio, _ = load_audio(row["audio_path"], target_sr=TARGET_SAMPLE_RATE)
    windows = _select_active_windows(audio, max_windows=max_windows, window_samples=WINDOW_SAMPLES)

    rng = np.random.default_rng(base_seed + clip_idx)
    feats: list[np.ndarray] = []
    for win in windows:
        win_in = win
        if telephony_aug_prob > 0.0 and rng.random() < telephony_aug_prob:
            win_in = apply_telephony_bandpass(win_in, sample_rate=TARGET_SAMPLE_RATE)
        lfcc = extract_lfcc(win_in, sample_rate=TARGET_SAMPLE_RATE, num_ceps=DEFAULT_NUM_CEPS)
        cqcc = extract_cqcc(win_in, sample_rate=TARGET_SAMPLE_RATE, num_ceps=DEFAULT_NUM_CEPS)
        phase = extract_phase_mgd(win_in, sample_rate=TARGET_SAMPLE_RATE, num_ceps=DEFAULT_NUM_CEPS)
        stacked = stack_window_features(lfcc, cqcc, phase)
        feats.append(stacked.astype(np.float32, copy=False))

    return clip_idx, int(row["label"]), feats


def _build_split_cache_filename(
    split_name: str,
    rows: list[dict[str, Any]],
    max_windows_per_clip: int,
    call_max_windows: int,
    telephony_aug_prob: float,
    seed: int,
) -> str:
    """Content-hashed .npz cache name preventing stale-cache collisions across manifests."""
    h = hashlib.sha256()
    for r in rows:
        h.update(f"{r['clip_id']}:{r['label']}:{r.get('source_dataset','')};".encode("utf-8"))
    sig = h.hexdigest()[:10]
    aug_tag = int(round(telephony_aug_prob * 100))
    return f"{split_name}_w{max_windows_per_clip}_cw{call_max_windows}_a{aug_tag}_s{seed}_n{len(rows)}_{sig}.npz"


def extract_split_features(
    rows: list[dict[str, Any]],
    split_name: str,
    max_windows_per_clip: int = 3,
    call_max_windows: int | None = None,
    telephony_aug_prob: float = 0.0,
    workers: int = 1,
    seed: int = 42,
    cache_path: Path | None = None,
) -> tuple[torch.Tensor, torch.Tensor, np.ndarray, np.ndarray]:
    """Extract or load cached window tensors (N, 1, T, 60), window labels, clip_ids, clip_labels."""
    if cache_path is not None and cache_path.is_file():
        data = np.load(str(cache_path), allow_pickle=False)
        x_np = data["x"].astype(np.float16, copy=False)
        y_np = data["y"].astype(np.int64)
        win_clip_idx = data["win_clip_idx"].astype(np.int64)
        clip_labels = data["clip_labels"].astype(np.int64)
        if len(clip_labels) == len(rows):
            print(f"[{split_name}] Loaded cached features from {cache_path}: shape={x_np.shape} (float16)", flush=True)
            return torch.from_numpy(x_np).unsqueeze(1), torch.from_numpy(y_np), win_clip_idx, clip_labels

    total = len(rows)
    if total == 0:
        raise ValueError(f"Split '{split_name}' has 0 samples.")

    resolved_call_windows = int(call_max_windows) if call_max_windows is not None else max_windows_per_clip
    tasks = [
        (
            idx,
            row,
            resolved_call_windows if row.get("source_dataset") == "local_calls" else max_windows_per_clip,
            telephony_aug_prob,
            seed + (0 if split_name == "train" else 100000),
        )
        for idx, row in enumerate(rows)
    ]

    all_feats: list[np.ndarray] = []
    all_win_labels: list[int] = []
    all_win_clip_idx: list[int] = []
    clip_labels = np.array([int(r["label"]) for r in rows], dtype=np.int64)

    use_pool = workers > 1 and total >= 12
    t0 = time.perf_counter()
    if use_pool:
        chunksize = max(1, min(32, total // (workers * 4) or 1))
        with ProcessPoolExecutor(max_workers=workers) as executor:
            for done, (c_idx, lbl, clip_feats) in enumerate(
                executor.map(_extract_clip_windows_worker, tasks, chunksize=chunksize),
                start=1,
            ):
                for feat in clip_feats:
                    all_feats.append(feat)
                    all_win_labels.append(lbl)
                    all_win_clip_idx.append(c_idx)
                if done % 1000 == 0 or done == total:
                    print(
                        f"[{split_name}] Extracted {done}/{total} clips ({len(all_feats)} windows, {time.perf_counter() - t0:.1f}s)",
                        flush=True,
                    )
    else:
        for done, task in enumerate(tasks, start=1):
            c_idx, lbl, clip_feats = _extract_clip_windows_worker(task)
            for feat in clip_feats:
                all_feats.append(feat)
                all_win_labels.append(lbl)
                all_win_clip_idx.append(c_idx)
            if total >= 200 and (done % 500 == 0 or done == total):
                print(
                    f"[{split_name}] Extracted {done}/{total} clips ({len(all_feats)} windows, {time.perf_counter() - t0:.1f}s)",
                    flush=True,
                )

    x_np = np.stack(all_feats, axis=0).astype(np.float16)  # (N_win, T, 60) memory-safe float16
    del all_feats
    y_np = np.asarray(all_win_labels, dtype=np.int64)
    win_clip_idx = np.asarray(all_win_clip_idx, dtype=np.int64)

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            str(cache_path),
            x=x_np,
            y=y_np,
            win_clip_idx=win_clip_idx,
            clip_labels=clip_labels,
        )

    return torch.from_numpy(x_np).unsqueeze(1), torch.from_numpy(y_np), win_clip_idx, clip_labels


def _compute_streaming_mean_std(x_tensor: torch.Tensor, chunk_size: int = 512) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute per-feature mean and std over (N, 1, T, F) in float32 chunks without duplicating the full tensor."""
    feature_dim = int(x_tensor.shape[-1])
    sum_acc = torch.zeros(feature_dim, dtype=torch.float64)
    sq_acc = torch.zeros(feature_dim, dtype=torch.float64)
    count = 0
    for start in range(0, len(x_tensor), chunk_size):
        chunk = x_tensor[start : start + chunk_size].to(dtype=torch.float64)
        sum_acc += chunk.sum(dim=(0, 1, 2))
        sq_acc += (chunk * chunk).sum(dim=(0, 1, 2))
        count += int(chunk.shape[0] * chunk.shape[2])
    mean = (sum_acc / max(1, count)).to(dtype=torch.float32)
    var = torch.clamp((sq_acc / max(1, count)) - (sum_acc / max(1, count)) ** 2, min=1e-10)
    std = torch.sqrt(var).clamp(min=1e-5).to(dtype=torch.float32)
    return mean, std


def _predict_logits_batched(
    model: nn.Module,
    x_tensor: torch.Tensor,
    device: torch.device,
    batch_size: int = 128,
) -> np.ndarray:
    model.eval()
    chunks: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(x_tensor), batch_size):
            bx = x_tensor[start : start + batch_size].to(device=device, dtype=torch.float32)
            logits = model(bx).detach().cpu().numpy()
            chunks.append(logits)
    return np.concatenate(chunks, axis=0)


def _aggregate_clip_llrs(
    logits: np.ndarray,
    win_clip_idx: np.ndarray,
    num_clips: int,
) -> np.ndarray:
    """Aggregate window-level raw logit diffs (z_real - z_spoof) into clip-level raw LLRs."""
    clip_windows: list[list[float]] = [[] for _ in range(num_clips)]
    raw_diffs = logits[:, 0].astype(np.float64) - logits[:, 1].astype(np.float64)
    for w_idx, c_idx in enumerate(win_clip_idx):
        clip_windows[int(c_idx)].append(float(raw_diffs[w_idx]))
    return np.asarray([_trimmed_mean_llr(ws) for ws in clip_windows], dtype=np.float64)


def fit_temperature(raw_llrs: np.ndarray, y_true: np.ndarray) -> float:
    """Fit positive scalar temperature T on val raw_llrs = z_real - z_spoof minimizing balanced NLL."""
    y_arr = np.asarray(y_true, dtype=np.float64)
    if len(np.unique(y_arr)) < 2:
        return 1.25

    n_pos = max(1.0, float(np.sum(y_arr == 1)))
    n_neg = max(1.0, float(np.sum(y_arr == 0)))
    sample_weights = np.where(y_arr == 1, 0.5 / n_pos, 0.5 / n_neg)
    sample_weights = sample_weights / np.sum(sample_weights)

    def _nll(temp: float) -> float:
        scaled = np.clip(raw_llrs / temp, -40.0, 40.0)
        p_spoof = 1.0 / (1.0 + np.exp(scaled))
        p_spoof = np.clip(p_spoof, 1e-7, 1.0 - 1e-7)
        bce = -(y_arr * np.log(p_spoof) + (1.0 - y_arr) * np.log(1.0 - p_spoof))
        return float(np.sum(sample_weights * bce))

    res = optimize.minimize_scalar(_nll, bounds=(0.5, 5.0), method="bounded")
    return round(float(res.x), 4) if res.success else 1.25


def verify_onnx_fp32_int8_parity(
    pt_model: LCNNResNet,
    fp32_path: Path,
    int8_path: Path,
    val_x: torch.Tensor,
    val_win_clip_idx: np.ndarray,
    val_clip_labels: np.ndarray,
    temperature: float,
    calibrated_threshold: float,
    max_verify_windows: int = 128,
) -> dict[str, Any]:
    """Verify FP32 and INT8 ONNX models against PyTorch outputs and INT8 evaluation metrics."""
    sess_opts = ort.SessionOptions()
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    fp32_sess = ort.InferenceSession(str(fp32_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])
    int8_sess = ort.InferenceSession(str(int8_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])

    fp32_in = fp32_sess.get_inputs()[0].name
    int8_in = int8_sess.get_inputs()[0].name

    n_check = min(len(val_x), max_verify_windows)
    x_sub = val_x[:n_check].to(dtype=torch.float32)
    x_np = x_sub.numpy().astype(np.float32, copy=False)

    pt_model_cpu = pt_model.cpu().eval()
    with torch.no_grad():
        pt_logits = pt_model_cpu(x_sub).numpy()

    fp32_logits = fp32_sess.run(None, {fp32_in: x_np})[0]
    int8_logits = int8_sess.run(None, {int8_in: x_np})[0]

    pt_vs_fp32_diff = float(np.max(np.abs(pt_logits - fp32_logits)))
    fp32_vs_int8_diff = float(np.max(np.abs(fp32_logits - int8_logits)))
    pt_vs_int8_diff = float(np.max(np.abs(pt_logits - int8_logits)))

    fp32_preds = np.argmax(fp32_logits, axis=-1)
    int8_preds = np.argmax(int8_logits, axis=-1)
    pt_preds = np.argmax(pt_logits, axis=-1)

    fp32_int8_agreement = float(np.mean(fp32_preds == int8_preds)) * 100.0
    pt_int8_agreement = float(np.mean(pt_preds == int8_preds)) * 100.0

    # Also score full validation clips cleanly in batches with INT8 ONNX session
    int8_chunks: list[np.ndarray] = []
    for start in range(0, len(val_x), 128):
        bx_np = val_x[start : start + 128].to(dtype=torch.float32).numpy()
        int8_chunks.append(int8_sess.run(None, {int8_in: bx_np})[0])
    int8_all_logits = np.concatenate(int8_chunks, axis=0)
    int8_raw_llrs = _aggregate_clip_llrs(int8_all_logits, val_win_clip_idx, len(val_clip_labels))
    int8_val_probs = np.asarray([_sigmoid_neg_llr(llr / temperature) for llr in int8_raw_llrs], dtype=np.float64)
    int8_val_metrics = compute_binary_metrics(val_clip_labels, int8_val_probs, threshold=calibrated_threshold)

    # Smoke-check VeritasDetector wrapper directly with exported INT8 model
    detector = VeritasDetector(
        int8_model_path=int8_path,
        fp32_model_path=fp32_path,
        threshold=calibrated_threshold,
        temperature=temperature,
    )
    if detector.backend != "onnx_int8":
        raise RuntimeError(f"Expected VeritasDetector to load onnx_int8 backend, got {detector.backend}")

    dummy_wave = (0.15 * np.sin(2.0 * np.pi * 220.0 * np.linspace(0.0, 2.0, 32000, endpoint=False))).astype(np.float32)
    det_out = detector.predict_window(dummy_wave, sample_rate=TARGET_SAMPLE_RATE, telephony=False)
    if not np.isfinite(det_out["risk_score"]):
        raise RuntimeError("VeritasDetector INT8 inference returned non-finite risk_score")

    bench = benchmark_onnx_models(
        onnx_fp32_path=fp32_path,
        onnx_int8_path=int8_path,
        time_frames=int(val_x.shape[2]),
        feature_dim=int(val_x.shape[3]),
        num_runs=25,
    )

    return {
        "verified_windows": n_check,
        "pt_vs_fp32_max_logit_diff": round(pt_vs_fp32_diff, 6),
        "fp32_vs_int8_max_logit_diff": round(fp32_vs_int8_diff, 6),
        "pt_vs_int8_max_logit_diff": round(pt_vs_int8_diff, 6),
        "fp32_int8_label_agreement_pct": round(fp32_int8_agreement, 2),
        "pt_int8_label_agreement_pct": round(pt_int8_agreement, 2),
        "detector_backend_verified": detector.backend,
        "int8_val_metrics_at_calibrated_thr": int8_val_metrics,
        "cpu_benchmark": bench,
    }


def _build_train_loader_and_criterion(
    train_x: torch.Tensor,
    train_y: torch.Tensor,
    batch_size: int,
    imbalance_mode: str,
    label_smoothing: float,
    seed: int,
) -> tuple[DataLoader, nn.Module, dict[str, Any]]:
    counts = Counter(int(v) for v in train_y.tolist())
    n0 = max(1, counts.get(0, 0))
    n1 = max(1, counts.get(1, 0))
    total = n0 + n1

    w0_inv = total / (2.0 * n0)
    w1_inv = total / (2.0 * n1)

    sampler = None
    shuffle = True
    class_weights: torch.Tensor | None = None

    if imbalance_mode == "weighted_sampler" and counts.get(0, 0) > 0 and counts.get(1, 0) > 0:
        sample_weights = np.where(train_y.numpy() == 0, 1.0 / n0, 1.0 / n1)
        gen = torch.Generator().manual_seed(seed)
        sampler = WeightedRandomSampler(
            weights=torch.from_numpy(sample_weights).double(),
            num_samples=len(train_y),
            replacement=True,
            generator=gen,
        )
        shuffle = False
    elif imbalance_mode == "class_weights" and counts.get(0, 0) > 0 and counts.get(1, 0) > 0:
        class_weights = torch.tensor([w0_inv, w1_inv], dtype=torch.float32)
    elif imbalance_mode == "sqrt_both" and counts.get(0, 0) > 0 and counts.get(1, 0) > 0:
        sample_weights = np.where(train_y.numpy() == 0, (1.0 / n0) ** 0.5, (1.0 / n1) ** 0.5)
        gen = torch.Generator().manual_seed(seed)
        sampler = WeightedRandomSampler(
            weights=torch.from_numpy(sample_weights).double(),
            num_samples=len(train_y),
            replacement=True,
            generator=gen,
        )
        shuffle = False
        class_weights = torch.tensor([w0_inv ** 0.5, w1_inv ** 0.5], dtype=torch.float32)

    loader = DataLoader(
        TensorDataset(train_x, train_y),
        batch_size=min(batch_size, len(train_x)),
        shuffle=shuffle,
        sampler=sampler,
    )
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=label_smoothing)
    info = {
        "imbalance_mode": imbalance_mode,
        "train_window_counts": {"genuine": counts.get(0, 0), "synthetic_spoof": counts.get(1, 0)},
        "loss_class_weights": [round(float(x), 4) for x in class_weights.tolist()] if class_weights is not None else None,
        "uses_weighted_sampler": sampler is not None,
    }
    return loader, criterion, info


def _portable_path(path: str | Path) -> str:
    """Serialize paths relative to PROJECT_ROOT when inside the workspace to avoid exposing local user paths."""
    resolved = Path(path).resolve()
    try:
        return resolved.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return resolved.name


def train_and_evaluate(
    manifest_path: str | Path,
    output_dir: str | Path,
    epochs: int = 10,
    batch_size: int = 64,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    imbalance_mode: str = "weighted_sampler",
    label_smoothing: float = 0.02,
    train_max_windows: int = 3,
    call_max_windows: int | None = None,
    eval_max_windows: int = 5,
    telephony_aug_prob: float = 0.25,
    max_train_samples: int | None = None,
    max_val_samples: int | None = None,
    max_test_samples: int | None = None,
    workers: int | None = None,
    cache_dir: str | Path | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Train LCNNResNet on grouped manifest splits, calibrate on val, evaluate val/test, export FP32+INT8 ONNX."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    out_root = Path(output_dir).resolve()
    ckpt_dir = out_root / "checkpoints"
    onnx_dir = out_root / "onnx"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    onnx_dir.mkdir(parents=True, exist_ok=True)

    best_ckpt_path = ckpt_dir / "veritas_lcnn_resnet.pt"
    last_ckpt_path = ckpt_dir / "last_checkpoint.pt"
    fp32_onnx_path = onnx_dir / "veritas_model.onnx"
    int8_onnx_path = onnx_dir / "veritas_model_int8.onnx"

    splits = load_manifest_splits(manifest_path)
    train_rows = stratified_subsample(splits["train"], max_train_samples, seed=seed)
    val_rows = stratified_subsample(splits["val"], max_val_samples, seed=seed + 1)
    test_rows = stratified_subsample(splits["test"], max_test_samples, seed=seed + 2)

    if not train_rows or not val_rows:
        raise ValueError("Both train and val splits must contain at least one sample.")

    resolved_workers = max(1, int(workers)) if workers is not None else min(8, max(1, int(os.cpu_count() or 1)))
    cache_root = Path(cache_dir).resolve() if cache_dir else None

    eff_train_call_w = int(call_max_windows) if call_max_windows is not None else train_max_windows
    eff_eval_call_w = max(eval_max_windows, eff_train_call_w) if call_max_windows is not None else eval_max_windows

    train_x, train_y, train_clip_idx, train_clip_labels = extract_split_features(
        train_rows,
        split_name="train",
        max_windows_per_clip=train_max_windows,
        call_max_windows=eff_train_call_w,
        telephony_aug_prob=telephony_aug_prob,
        workers=resolved_workers,
        seed=seed,
        cache_path=(
            cache_root
            / _build_split_cache_filename("train", train_rows, train_max_windows, eff_train_call_w, telephony_aug_prob, seed)
        )
        if cache_root
        else None,
    )
    val_x, val_y, val_clip_idx, val_clip_labels = extract_split_features(
        val_rows,
        split_name="val",
        max_windows_per_clip=eval_max_windows,
        call_max_windows=eff_eval_call_w,
        telephony_aug_prob=0.0,
        workers=resolved_workers,
        seed=seed,
        cache_path=(
            cache_root
            / _build_split_cache_filename("val", val_rows, eval_max_windows, eff_eval_call_w, 0.0, seed)
        )
        if cache_root
        else None,
    )
    has_test = len(test_rows) > 0
    if has_test:
        test_x, test_y, test_clip_idx, test_clip_labels = extract_split_features(
            test_rows,
            split_name="test",
            max_windows_per_clip=eval_max_windows,
            call_max_windows=eff_eval_call_w,
            telephony_aug_prob=0.0,
            workers=resolved_workers,
            seed=seed,
            cache_path=(
                cache_root
                / _build_split_cache_filename("test", test_rows, eval_max_windows, eff_eval_call_w, 0.0, seed)
            )
            if cache_root
            else None,
        )
    else:
        test_x = torch.empty((0, 1, train_x.shape[2], train_x.shape[3]), dtype=torch.float32)
        test_clip_idx = np.empty((0,), dtype=np.int64)
        test_clip_labels = np.empty((0,), dtype=np.int64)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    feature_dim = int(train_x.shape[-1])
    time_frames = int(train_x.shape[2])

    model = LCNNResNet(feature_dim=feature_dim, num_classes=2).to(device)
    mean, std = _compute_streaming_mean_std(train_x)
    model.set_normalization(mean.to(device), std.to(device))

    train_loader, criterion, imbalance_info = _build_train_loader_and_criterion(
        train_x=train_x,
        train_y=train_y,
        batch_size=batch_size,
        imbalance_mode=imbalance_mode,
        label_smoothing=label_smoothing,
        seed=seed,
    )
    criterion = criterion.to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

    best_score = -float("inf")
    best_epoch = 1
    history: list[dict[str, Any]] = []

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for bx, by in train_loader:
            bx, by = bx.to(device=device, dtype=torch.float32), by.to(device)
            optimizer.zero_grad()
            logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()
            running_loss += float(loss.item()) * bx.size(0)
        scheduler.step()

        train_loss = running_loss / max(1, len(train_x))
        val_logits = _predict_logits_batched(model, val_x, device=device)
        val_raw_llrs = _aggregate_clip_llrs(val_logits, val_clip_idx, len(val_clip_labels))
        val_probs_raw = np.asarray([_sigmoid_neg_llr(llr / 1.25) for llr in val_raw_llrs], dtype=np.float64)
        val_metrics = compute_binary_metrics(val_clip_labels, val_probs_raw, threshold=0.50)

        auc_val = val_metrics["roc_auc"] if val_metrics["roc_auc"] is not None else val_metrics["accuracy"]
        selection_score = float(auc_val) - float(val_metrics["eer"])

        ep_rec = {
            "epoch": epoch,
            "train_loss": round(train_loss, 5),
            "val_eer": val_metrics["eer"],
            "val_roc_auc": val_metrics["roc_auc"],
            "val_acc_050": val_metrics["accuracy"],
            "val_fpr_050": val_metrics["fpr"],
            "val_fnr_050": val_metrics["fnr"],
        }
        history.append(ep_rec)
        print(
            f"Epoch {epoch:02d}/{epochs:02d} | loss={train_loss:.4f} | "
            f"val_eer={val_metrics['eer']*100:.2f}% | val_auc={val_metrics['roc_auc']} | "
            f"val_acc@0.50={val_metrics['accuracy']*100:.2f}%",
            flush=True,
        )

        state_payload = {
            "epoch": epoch,
            "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "feature_dim": feature_dim,
            "time_frames": time_frames,
            "val_metrics": val_metrics,
        }
        torch.save(state_payload, str(last_ckpt_path))
        if selection_score >= best_score:
            best_score = selection_score
            best_epoch = epoch
            torch.save(state_payload, str(best_ckpt_path))

    # Load best checkpoint for validation calibration & final val/test evaluation
    best_ckpt = torch.load(str(best_ckpt_path), map_location="cpu", weights_only=False)
    model.load_state_dict(best_ckpt["model_state_dict"])
    model.to(device).eval()

    val_logits = _predict_logits_batched(model, val_x, device=device)
    val_raw_llrs = _aggregate_clip_llrs(val_logits, val_clip_idx, len(val_clip_labels))
    calibrated_temp = fit_temperature(val_raw_llrs, val_clip_labels)
    val_probs_cal = np.asarray([_sigmoid_neg_llr(llr / calibrated_temp) for llr in val_raw_llrs], dtype=np.float64)
    _, calibrated_threshold = compute_eer_with_threshold(val_clip_labels, val_probs_cal)

    val_default_eval = compute_binary_metrics(val_clip_labels, val_probs_cal, threshold=0.50)
    val_calibrated_eval = compute_binary_metrics(val_clip_labels, val_probs_cal, threshold=calibrated_threshold)

    # Persist calibration metadata back into best checkpoint
    best_ckpt["temperature"] = calibrated_temp
    best_ckpt["calibrated_threshold"] = round(calibrated_threshold, 6)
    best_ckpt["best_epoch"] = best_epoch
    torch.save(best_ckpt, str(best_ckpt_path))

    test_eval: dict[str, Any] = {}
    if has_test:
        test_logits = _predict_logits_batched(model, test_x, device=device)
        test_raw_llrs = _aggregate_clip_llrs(test_logits, test_clip_idx, len(test_clip_labels))
        test_probs_cal = np.asarray([_sigmoid_neg_llr(llr / calibrated_temp) for llr in test_raw_llrs], dtype=np.float64)
        test_eval = {
            "at_default_0_50": compute_binary_metrics(test_clip_labels, test_probs_cal, threshold=0.50),
            "at_val_calibrated_threshold": compute_binary_metrics(
                test_clip_labels, test_probs_cal, threshold=calibrated_threshold
            ),
        }

    # Export FP32 & INT8 ONNX and verify INT8 parity
    export_checkpoint_to_onnx(
        checkpoint_path=best_ckpt_path,
        onnx_fp32_path=fp32_onnx_path,
        onnx_int8_path=int8_onnx_path,
        time_frames=time_frames,
        feature_dim=feature_dim,
    )
    onnx_verification = verify_onnx_fp32_int8_parity(
        pt_model=model,
        fp32_path=fp32_onnx_path,
        int8_path=int8_onnx_path,
        val_x=val_x,
        val_win_clip_idx=val_clip_idx,
        val_clip_labels=val_clip_labels,
        temperature=calibrated_temp,
        calibrated_threshold=calibrated_threshold,
    )

    calibration_payload = {
        "temperature": calibrated_temp,
        "calibrated_threshold": round(calibrated_threshold, 6),
        "default_threshold": 0.50,
        "best_epoch": best_epoch,
        "feature_dim": feature_dim,
        "time_frames": time_frames,
    }
    (out_root / "calibration.json").write_text(json.dumps(calibration_payload, indent=2), encoding="utf-8")

    report = {
        "manifest_path": _portable_path(manifest_path),
        "output_dir": _portable_path(out_root),
        "device": str(device),
        "seed": seed,
        "dataset_clips": {
            "train": len(train_rows),
            "val": len(val_rows),
            "test": len(test_rows),
        },
        "window_counts": {
            "train": int(len(train_x)),
            "val": int(len(val_x)),
            "test": int(len(test_x)),
        },
        "imbalance": imbalance_info,
        "calibration": calibration_payload,
        "best_epoch": best_epoch,
        "history": history,
        "val_evaluation": {
            "at_default_0_50": val_default_eval,
            "at_val_calibrated_threshold": val_calibrated_eval,
        },
        "test_evaluation": test_eval,
        "artifacts": {
            "best_checkpoint": _portable_path(best_ckpt_path),
            "last_checkpoint": _portable_path(last_ckpt_path),
            "onnx_fp32": _portable_path(fp32_onnx_path),
            "onnx_int8": _portable_path(int8_onnx_path),
        },
        "onnx_verification": onnx_verification,
    }
    (out_root / "evaluation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    # When writing into ml/artifacts, also mirror deployed root filenames so VeritasDetector picks them up.
    if out_root.name == "artifacts":
        shutil.copy2(best_ckpt_path, out_root / "veritas_lcnn_resnet.pt")
        shutil.copy2(fp32_onnx_path, out_root / "veritas_model.onnx")
        shutil.copy2(int8_onnx_path, out_root / "veritas_model_int8.onnx")

    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train VERITAS LCNN-ResNet on prepared_dataset/manifest.csv and export FP32 + INT8 ONNX."
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=PROJECT_ROOT / "prepared_dataset" / "manifest.csv",
        help="Path to prepared_dataset/manifest.csv",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "training_output",
        help="Output directory for checkpoints, calibration.json, evaluation_report.json, and ONNX models",
    )
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument(
        "--imbalance-mode",
        type=str,
        default="weighted_sampler",
        choices=["weighted_sampler", "class_weights", "sqrt_both", "none"],
    )
    parser.add_argument("--label-smoothing", type=float, default=0.02)
    parser.add_argument("--train-max-windows", type=int, default=3)
    parser.add_argument(
        "--call-max-windows",
        type=int,
        default=None,
        help="Optional window cap for multi-minute local_calls recordings (defaults to --train-max-windows)",
    )
    parser.add_argument("--eval-max-windows", type=int, default=5)
    parser.add_argument("--telephony-aug-prob", type=float, default=0.25)
    parser.add_argument("--max-train-samples", type=int, default=None, help="Optional stratified cap for train clips")
    parser.add_argument("--max-val-samples", type=int, default=None, help="Optional stratified cap for val clips")
    parser.add_argument("--max-test-samples", type=int, default=None, help="Optional stratified cap for test clips")
    parser.add_argument("--workers", type=int, default=None, help="Parallel worker processes for feature extraction")
    parser.add_argument("--cache-dir", type=Path, default=None, help="Optional .npz feature cache directory")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report = train_and_evaluate(
        manifest_path=args.manifest,
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        imbalance_mode=args.imbalance_mode,
        label_smoothing=args.label_smoothing,
        train_max_windows=args.train_max_windows,
        call_max_windows=args.call_max_windows,
        eval_max_windows=args.eval_max_windows,
        telephony_aug_prob=args.telephony_aug_prob,
        max_train_samples=args.max_train_samples,
        max_val_samples=args.max_val_samples,
        max_test_samples=args.max_test_samples,
        workers=args.workers,
        cache_dir=args.cache_dir,
        seed=args.seed,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
