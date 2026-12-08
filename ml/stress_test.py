"""Cross-condition telephony and noise stress-test runner for VERITAS."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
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

DEFAULT_REPORT_PATH = PROJECT_ROOT / "ml" / "artifacts" / "stress_report.json"


def _add_awgn(audio: np.ndarray, snr_db: float, seed: int = 101) -> np.ndarray:
    """Add calibrated white Gaussian noise at the target SNR (dB)."""
    sig_power = float(np.mean(audio ** 2))
    if sig_power < 1e-10:
        return audio.copy()
    noise_power = sig_power / (10.0 ** (snr_db / 10.0))
    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, np.sqrt(noise_power), size=audio.shape).astype(np.float32)
    return np.clip(audio + noise, -1.0, 1.0).astype(np.float32)


def run_stress_suite(
    input_dir: str | Path,
    report_path: str | Path = DEFAULT_REPORT_PATH,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Evaluate all clips across clean, telephony, noisy (15 dB SNR), and telephony+noisy conditions."""
    root = Path(input_dir)
    exts = {".wav", ".flac"}
    files = sorted(p for p in root.rglob("*") if p.suffix.lower() in exts)
    if not files:
        raise ValueError(f"No .wav or .flac files found in {root}")

    detector = VeritasDetector(threshold=threshold)
    conditions = [
        {"name": "clean", "telephony": False, "snr_db": None},
        {"name": "telephony", "telephony": True, "snr_db": None},
        {"name": "noisy_15db", "telephony": False, "snr_db": 15.0},
        {"name": "telephony_noisy_15db", "telephony": True, "snr_db": 15.0},
    ]

    entries: list[dict[str, Any]] = []
    for path in files:
        base_audio, sr = load_audio(path, target_sr=TARGET_SAMPLE_RATE)
        rel_name = str(path.relative_to(root))
        clean_risk: float | None = None

        for cond in conditions:
            audio = _add_awgn(base_audio, snr_db=cond["snr_db"]) if cond["snr_db"] is not None else base_audio
            windows = slice_sliding_windows(
                audio,
                sample_rate=sr,
                window_sec=DEFAULT_WINDOW_SEC,
                hop_sec=DEFAULT_HOP_SEC,
            )
            prosody = ProsodyTracker(sample_rate=sr)
            l1_scores: list[float] = []
            l2_scores: list[float] = []
            combined_scores: list[float] = []
            latencies_ms: list[float] = []

            for win_audio, _s0, _s1 in windows:
                l1 = detector.predict_window(win_audio, sample_rate=sr, telephony=bool(cond["telephony"]))
                l2 = prosody.update(win_audio, sample_rate=sr)
                fused = float(np.clip(0.75 * l1["risk_score"] + 0.25 * l2["prosody_risk"], 0.0, 1.0))
                l1_scores.append(float(l1["risk_score"]))
                l2_scores.append(float(l2["prosody_risk"]))
                combined_scores.append(fused)
                latencies_ms.append(float(l1["inference_ms"]))

            avg_combined = float(np.mean(combined_scores))
            if clean_risk is None:
                clean_risk = avg_combined
            delta = avg_combined - clean_risk

            entries.append(
                {
                    "filename": rel_name,
                    "condition": cond["name"],
                    "telephony": bool(cond["telephony"]),
                    "snr_db": cond["snr_db"],
                    "windows": len(windows),
                    "avg_acoustic_risk": round(float(np.mean(l1_scores)), 4),
                    "avg_prosody_risk": round(float(np.mean(l2_scores)), 4),
                    "avg_combined_risk": round(avg_combined, 4),
                    "delta_from_clean": round(delta, 4),
                    "predicted_label": "synthetic" if avg_combined >= threshold else "genuine",
                    "avg_latency_ms": round(float(np.mean(latencies_ms)), 2),
                }
            )

    try:
        portable_input = root.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        portable_input = root.name

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "backend": detector.backend,
        "input_dir": portable_input,
        "threshold": threshold,
        "results": entries,
    }
    out_path = Path(report_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def print_stress_table(report: dict[str, Any]) -> None:
    rows = report["results"]
    print(f"\n=== VERITAS Cross-Condition Stress Report (backend={report['backend']}) ===")
    fmt = "{:<26}  {:<21}  {:>8}  {:>8}  {:>9}  {:>10}  {:<10}"
    print(fmt.format("Filename", "Condition", "Risk", "Delta", "Label", "Lat (ms)", "Acoustic/Prosody"))
    print("-" * 105)
    for r in rows:
        print(
            fmt.format(
                r["filename"],
                r["condition"],
                f"{r['avg_combined_risk']:.4f}",
                f"{r['delta_from_clean']:+.4f}",
                r["predicted_label"],
                f"{r['avg_latency_ms']:.2f}",
                f"{r['avg_acoustic_risk']:.3f} / {r['avg_prosody_risk']:.3f}",
            )
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run telephony & noise stress tests on VERITAS")
    parser.add_argument("--input-dir", type=Path, default=PROJECT_ROOT / "samples")
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT_PATH)
    parser.add_argument("--threshold", type=float, default=0.5)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report = run_stress_suite(args.input_dir, report_path=args.report, threshold=args.threshold)
    print_stress_table(report)
    print(f"\nSaved JSON report to {args.report}")


if __name__ == "__main__":
    main()
