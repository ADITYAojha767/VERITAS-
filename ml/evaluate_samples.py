"""Batch evaluation CLI for running VERITAS over a folder of WAV/FLAC clips."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np

from ml.extract_features import (
    DEFAULT_HOP_SEC,
    DEFAULT_WINDOW_SEC,
    TARGET_SAMPLE_RATE,
    load_audio,
    slice_sliding_windows,
)
from ml.inference import VeritasDetector
from ml.prosody import ProsodyTracker


def evaluate_directory(
    input_dir: str | Path,
    telephony: bool = False,
    threshold: float = 0.5,
) -> list[dict[str, Any]]:
    """Evaluate all .wav and .flac files inside input_dir and return per-file summaries."""
    root = Path(input_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Input directory not found: {root}")

    exts = {".wav", ".flac"}
    files = sorted(p for p in root.rglob("*") if p.suffix.lower() in exts)
    if not files:
        raise ValueError(f"No .wav or .flac files found in {root}")

    detector = VeritasDetector(threshold=threshold)
    mode_label = "Telephony (300-3400Hz)" if telephony else "Wideband (16kHz)"
    rows: list[dict[str, Any]] = []

    for path in files:
        audio, sr = load_audio(path, target_sr=TARGET_SAMPLE_RATE)
        windows = slice_sliding_windows(
            audio,
            sample_rate=sr,
            window_sec=DEFAULT_WINDOW_SEC,
            hop_sec=DEFAULT_HOP_SEC,
        )
        prosody = ProsodyTracker(sample_rate=sr)
        risk_scores: list[float] = []
        latencies_ms: list[float] = []

        for win_audio, _s0, _s1 in windows:
            l1 = detector.predict_window(win_audio, sample_rate=sr, telephony=telephony)
            l2 = prosody.update(win_audio, sample_rate=sr)
            combined_risk = float(np.clip(0.75 * l1["risk_score"] + 0.25 * l2["prosody_risk"], 0.0, 1.0))
            risk_scores.append(combined_risk)
            latencies_ms.append(float(l1["inference_ms"]))

        avg_risk = float(np.mean(risk_scores))
        pred_label = "synthetic" if avg_risk >= threshold else "genuine"
        avg_latency = float(np.mean(latencies_ms))
        rows.append(
            {
                "filename": str(path.relative_to(root)),
                "mode": mode_label,
                "windows": len(windows),
                "avg_risk": avg_risk,
                "predicted_label": pred_label,
                "avg_latency_ms": avg_latency,
            }
        )

    return rows


def print_summary_table(rows: list[dict[str, Any]]) -> None:
    headers = ("Filename", "Mode", "Win", "Avg Risk", "Predicted Label", "Avg Latency (ms)")
    col_widths = [
        max(len(headers[0]), max(len(r["filename"]) for r in rows)),
        max(len(headers[1]), max(len(r["mode"]) for r in rows)),
        max(len(headers[2]), 3),
        max(len(headers[3]), 8),
        max(len(headers[4]), 15),
        max(len(headers[5]), 16),
    ]

    fmt = (
        f"{{:<{col_widths[0]}}}  "
        f"{{:<{col_widths[1]}}}  "
        f"{{:>{col_widths[2]}}}  "
        f"{{:>{col_widths[3]}}}  "
        f"{{:<{col_widths[4]}}}  "
        f"{{:>{col_widths[5]}}}"
    )
    sep = "-" * (sum(col_widths) + 10)

    print(fmt.format(*headers))
    print(sep)
    for r in rows:
        print(
            fmt.format(
                r["filename"],
                r["mode"],
                str(r["windows"]),
                f"{r['avg_risk']:.4f}",
                r["predicted_label"],
                f"{r['avg_latency_ms']:.2f}",
            )
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate VERITAS detector on a directory of WAV/FLAC files")
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=PROJECT_ROOT / "samples",
        help="Directory containing .wav or .flac test clips (default: samples/)",
    )
    parser.add_argument(
        "--telephony",
        action="store_true",
        help="Apply 300-3400 Hz narrowband telephony filtering during evaluation",
    )
    parser.add_argument("--threshold", type=float, default=0.5)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = evaluate_directory(args.input_dir, telephony=args.telephony, threshold=args.threshold)
    print_summary_table(rows)


if __name__ == "__main__":
    main()
