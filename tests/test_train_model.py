"""Tests for scripts/train_model.py training, split verification, metrics, and ONNX INT8 export."""

from __future__ import annotations

import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import soundfile as sf

from ml.generate_test_sample import generate_human_like_clip, generate_synthetic_like_clip
from scripts.train_model import compute_binary_metrics, load_manifest_splits, train_and_evaluate


class TestTrainModel(unittest.TestCase):
    def test_load_manifest_rejects_split_group_leakage(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            wav_a = tmp_path / "a.wav"
            wav_b = tmp_path / "b.wav"
            sf.write(str(wav_a), np.zeros(16000, dtype=np.float32), 16000)
            sf.write(str(wav_b), np.zeros(16000, dtype=np.float32), 16000)

            manifest = tmp_path / "manifest.csv"
            with manifest.open("w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(
                    f,
                    fieldnames=["clip_id", "audio_path", "label", "split", "group_id", "source_dataset", "duration_sec"],
                )
                w.writeheader()
                w.writerow(
                    {
                        "clip_id": "c1",
                        "audio_path": "a.wav",
                        "label": "genuine",
                        "split": "train",
                        "group_id": "shared_spk",
                        "source_dataset": "test",
                        "duration_sec": 1.0,
                    }
                )
                w.writerow(
                    {
                        "clip_id": "c2",
                        "audio_path": "b.wav",
                        "label": "synthetic_spoof",
                        "split": "val",
                        "group_id": "shared_spk",
                        "source_dataset": "test",
                        "duration_sec": 1.0,
                    }
                )

            with self.assertRaises(RuntimeError):
                load_manifest_splits(manifest)

    def test_compute_binary_metrics_bounds(self) -> None:
        y = np.array([0, 0, 1, 1], dtype=np.int64)
        p = np.array([0.1, 0.2, 0.8, 0.9], dtype=np.float64)
        m = compute_binary_metrics(y, p, threshold=0.50)
        self.assertEqual(m["accuracy"], 1.0)
        self.assertEqual(m["fpr"], 0.0)
        self.assertEqual(m["fnr"], 0.0)
        self.assertEqual(m["eer"], 0.0)
        self.assertEqual(m["roc_auc"], 1.0)

    def test_train_and_export_end_to_end_imbalanced_variable_length(self) -> None:
        help_res = subprocess.run(
            [sys.executable, str(PROJECT_ROOT / "scripts" / "train_model.py"), "--help"],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("--max-train-samples", help_res.stdout)
        self.assertIn("--imbalance-mode", help_res.stdout)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            audio_dir = tmp_path / "audio"
            audio_dir.mkdir(parents=True, exist_ok=True)
            manifest = tmp_path / "manifest.csv"

            rows: list[dict[str, object]] = []
            # Build imbalanced variable-length dataset (short 1.2s + longer 4.5s clips) across disjoint splits
            plan = [
                ("train", 3, 9),
                ("val", 2, 4),
                ("test", 2, 4),
            ]
            for split, n_real, n_spoof in plan:
                for i in range(n_real):
                    dur = 1.2 if i % 2 == 0 else 4.5
                    wav = audio_dir / f"{split}_real_{i}.wav"
                    sig = generate_human_like_clip(duration_sec=dur, sample_rate=16000, seed=100 + i)
                    sf.write(str(wav), sig, 16000, subtype="PCM_16")
                    rows.append(
                        {
                            "clip_id": f"{split}_r_{i}",
                            "audio_path": f"audio/{wav.name}",
                            "label": "genuine",
                            "split": split,
                            "group_id": f"{split}_real_grp_{i}",
                            "source_dataset": "local_calls",
                            "duration_sec": dur,
                        }
                    )
                for i in range(n_spoof):
                    dur = 1.1 if i % 2 == 0 else 3.5
                    wav = audio_dir / f"{split}_spoof_{i}.wav"
                    sig = generate_synthetic_like_clip(duration_sec=dur, sample_rate=16000)
                    sf.write(str(wav), sig, 16000, subtype="PCM_16")
                    rows.append(
                        {
                            "clip_id": f"{split}_s_{i}",
                            "audio_path": f"audio/{wav.name}",
                            "label": "synthetic_spoof",
                            "split": split,
                            "group_id": f"{split}_spoof_grp_{i}",
                            "source_dataset": "asvspoof2021_LA",
                            "duration_sec": dur,
                        }
                    )

            with manifest.open("w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(
                    f,
                    fieldnames=["clip_id", "audio_path", "label", "split", "group_id", "source_dataset", "duration_sec"],
                )
                w.writeheader()
                w.writerows(rows)

            out_dir = tmp_path / "out"
            report = train_and_evaluate(
                manifest_path=manifest,
                output_dir=out_dir,
                epochs=2,
                batch_size=8,
                train_max_windows=2,
                eval_max_windows=2,
                workers=1,
                seed=7,
            )

            self.assertTrue((out_dir / "checkpoints" / "veritas_lcnn_resnet.pt").is_file())
            self.assertTrue((out_dir / "checkpoints" / "last_checkpoint.pt").is_file())
            self.assertTrue((out_dir / "onnx" / "veritas_model.onnx").is_file())
            self.assertTrue((out_dir / "onnx" / "veritas_model_int8.onnx").is_file())
            self.assertTrue((out_dir / "calibration.json").is_file())
            self.assertTrue((out_dir / "evaluation_report.json").is_file())

            # Validate metrics & INT8 parity
            val_m = report["val_evaluation"]["at_val_calibrated_threshold"]
            test_m = report["test_evaluation"]["at_val_calibrated_threshold"]
            for m in (val_m, test_m):
                self.assertIn("eer", m)
                self.assertIn("fpr", m)
                self.assertIn("fnr", m)
                self.assertIn("accuracy", m)
                self.assertIsNotNone(m["roc_auc"])

            ver = report["onnx_verification"]
            self.assertEqual(ver["detector_backend_verified"], "onnx_int8")
            self.assertGreaterEqual(ver["fp32_int8_label_agreement_pct"], 80.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
