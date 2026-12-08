"""Tests for scripts/prepare_dataset.py synthetic label mapping, leakage guardrails, and grouped splitting."""

from __future__ import annotations

import csv
import hashlib
import json
import subprocess
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import soundfile as sf

from scripts.prepare_dataset import parse_asvspoof_key_file, prepare_dataset


def _write_tone_wav(path: Path, freq_hz: float, duration_sec: float = 2.0, sr: int = 16000, amp: float = 0.2, stereo: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    t = np.linspace(0.0, duration_sec, int(round(duration_sec * sr)), endpoint=False)
    mono = (amp * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)
    data = np.column_stack([mono, mono * 0.8]) if stereo else mono
    sf.write(str(path), data, sr, subtype="PCM_16")


def _build_fixture_dataset(raw_dir: Path) -> dict[Path, str]:
    """Create a multi-speaker, multi-class fixture dataset plus invalid clips."""
    hashes: dict[Path, str] = {}
    # 6 distinct groups across two distinctively named classes to verify zero label leakage
    for spk_idx in range(1, 5):
        for clip_idx in range(2):
            p = raw_dir / "secret_human" / f"spk{spk_idx}" / f"utt_{clip_idx}.wav"
            _write_tone_wav(p, freq_hz=140.0 + spk_idx * 10, duration_sec=1.5, sr=22050 if clip_idx == 1 else 16000, stereo=(clip_idx == 1))
            hashes[p] = hashlib.sha256(p.read_bytes()).hexdigest()

    for spk_idx in range(1, 5):
        for clip_idx in range(2):
            p = raw_dir / "secret_spoof" / f"bot{spk_idx}" / f"syn_{clip_idx}.wav"
            _write_tone_wav(p, freq_hz=240.0 + spk_idx * 10, duration_sec=1.5, sr=16000)
            hashes[p] = hashlib.sha256(p.read_bytes()).hexdigest()

    # Invalid clips that should go to rejected.csv
    silent = raw_dir / "secret_human" / "spk_silent" / "quiet.wav"
    _write_tone_wav(silent, freq_hz=150.0, duration_sec=1.5, amp=0.0001)
    hashes[silent] = hashlib.sha256(silent.read_bytes()).hexdigest()

    too_short = raw_dir / "secret_spoof" / "bot_short" / "tiny.wav"
    _write_tone_wav(too_short, freq_hz=200.0, duration_sec=0.2, amp=0.2)
    hashes[too_short] = hashlib.sha256(too_short.read_bytes()).hexdigest()

    return hashes


class TestPrepareDataset(unittest.TestCase):
    def test_synthetic_labels_reproducible_traceable_and_leak_free(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            raw_dir = tmp_path / "raw"
            out1 = tmp_path / "out1"
            out2 = tmp_path / "out2"
            out_diff_salt = tmp_path / "out_salt"

            orig_hashes = _build_fixture_dataset(raw_dir)

            summary1 = prepare_dataset(
                input_dir=raw_dir,
                output_dir=out1,
                synthetic_labels=True,
                seed=42,
                salt="alpha-salt",
                clean_audio=True,
            )
            summary2 = prepare_dataset(
                input_dir=raw_dir,
                output_dir=out2,
                synthetic_labels=True,
                seed=42,
                salt="alpha-salt",
                clean_audio=True,
            )
            prepare_dataset(
                input_dir=raw_dir,
                output_dir=out_diff_salt,
                synthetic_labels=True,
                seed=42,
                salt="beta-salt-999",
                clean_audio=False,
            )

            # 1. Raw source files remain completely untouched
            for p, expected_hash in orig_hashes.items():
                self.assertEqual(hashlib.sha256(p.read_bytes()).hexdigest(), expected_hash)

            # 2. Exact deterministic reproducibility with same seed + salt
            self.assertEqual((out1 / "manifest.csv").read_text(encoding="utf-8"), (out2 / "manifest.csv").read_text(encoding="utf-8"))
            self.assertEqual((out1 / "manifest.jsonl").read_text(encoding="utf-8"), (out2 / "manifest.jsonl").read_text(encoding="utf-8"))
            self.assertEqual((out1 / "audit_label_map.jsonl").read_text(encoding="utf-8"), (out2 / "audit_label_map.jsonl").read_text(encoding="utf-8"))

            # 3. Leakage guardrails: no original_label column/key or original class text in manifests or summary
            manifest_csv_text = (out1 / "manifest.csv").read_text(encoding="utf-8")
            manifest_jsonl_text = (out1 / "manifest.jsonl").read_text(encoding="utf-8")
            summary_text = (out1 / "dataset_summary.json").read_text(encoding="utf-8")

            for text in (manifest_csv_text, manifest_jsonl_text, summary_text):
                self.assertNotIn("secret_human", text)
                self.assertNotIn("secret_spoof", text)
                self.assertNotIn("original_label", text)

            # 4. Row alignment between manifest.csv, manifest.jsonl, and audit_label_map.jsonl
            with (out1 / "manifest.csv").open("r", encoding="utf-8", newline="") as f:
                csv_rows = list(csv.DictReader(f))
            jsonl_rows = [json.loads(line) for line in manifest_jsonl_text.strip().splitlines()]
            audit_rows = [json.loads(line) for line in (out1 / "audit_label_map.jsonl").read_text(encoding="utf-8").strip().splitlines()]

            self.assertEqual(len(csv_rows), 16)
            self.assertEqual(len(jsonl_rows), 16)
            self.assertEqual(len(audit_rows), 16)

            for c_row, j_row, a_row in zip(csv_rows, jsonl_rows, audit_rows):
                self.assertEqual(c_row["clip_id"], j_row["clip_id"])
                self.assertEqual(c_row["clip_id"], a_row["clip_id"])
                self.assertEqual(c_row["group_id"], a_row["group_id"])
                self.assertEqual(c_row["split"], a_row["split"])
                self.assertEqual(c_row["label"], a_row["synthetic_label"])
                self.assertIn(a_row["original_label"], {"secret_human", "secret_spoof"})
                self.assertEqual(c_row["sample_rate"], "16000")
                # Cleaned 16 kHz mono WAV exists
                cleaned_file = out1 / c_row["audio_path"]
                self.assertTrue(cleaned_file.is_file())
                info = sf.info(str(cleaned_file))
                self.assertEqual(info.samplerate, 16000)
                self.assertEqual(info.channels, 1)

            # 5. Rejected clips logged cleanly
            with (out1 / "rejected.csv").open("r", encoding="utf-8", newline="") as f:
                rej_rows = list(csv.DictReader(f))
            self.assertEqual(len(rej_rows), 2)
            reasons = {r["reason"] for r in rej_rows}
            self.assertEqual(reasons, {"silence", "too_short"})

            # 6. Zero group leakage across train/val/test
            self.assertEqual(summary1["overlap_groups"], 0)
            self.assertEqual(set(summary1["split_counts"].keys()), {"train", "val", "test"})

            # 7. Different salt produces different keyed audit hashes
            audit_other = [json.loads(line) for line in (out_diff_salt / "audit_label_map.jsonl").read_text(encoding="utf-8").strip().splitlines()]
            self.assertNotEqual(audit_rows[0]["label_hash"], audit_other[0]["label_hash"])

    def test_cli_help_and_explicit_synthetic_names(self) -> None:
        help_res = subprocess.run(
            [sys.executable, str(PROJECT_ROOT / "scripts" / "prepare_dataset.py"), "--help"],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("--synthetic-labels", help_res.stdout)
        self.assertIn("--audit-log", help_res.stdout)
        self.assertIn("--salt", help_res.stdout)
        self.assertIn("--workers", help_res.stdout)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            raw_dir = tmp_path / "raw"
            out_dir = tmp_path / "out"
            _build_fixture_dataset(raw_dir)
            custom_audit = tmp_path / "ledger" / "custom_audit.jsonl"

            subprocess.run(
                [
                    sys.executable,
                    str(PROJECT_ROOT / "scripts" / "prepare_dataset.py"),
                    "--input-dir",
                    str(raw_dir),
                    "--output-dir",
                    str(out_dir),
                    "--synthetic-labels",
                    "--synthetic-names",
                    "SYN_A,SYN_B",
                    "--salt",
                    "cli-salt",
                    "--audit-log",
                    str(custom_audit),
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertTrue(custom_audit.is_file())
            with (out_dir / "manifest.csv").open("r", encoding="utf-8", newline="") as f:
                labels = {r["label"] for r in csv.DictReader(f)}
            self.assertEqual(labels, {"SYN_A", "SYN_B"})

    def test_asvspoof_key_parser_formats_and_trial_list_rejection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            # ASVspoof 2021 LA trial_metadata format + 2019 CM protocol format
            key_2021 = tmp_path / "LA_trial_metadata.txt"
            key_2021.write_text(
                "\n".join(
                    [
                        "LA_0009 LA_E_1000001 alaw eval bonafide bonafide - trim",
                        "LA_0010 LA_E_1000002 pstn eval A17 spoof - notrim",
                        "DF_0001 DF_E_2000001 mp3m4a progress A09 spoof - -",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            parsed = parse_asvspoof_key_file(key_2021, track="LA")
            self.assertEqual(len(parsed), 3)
            self.assertEqual(parsed[0]["utt_id"], "LA_E_1000001")
            self.assertEqual(parsed[0]["speaker_id"], "LA_0009")
            self.assertEqual(parsed[0]["group_id"], "asvspoof_LA_0009")
            self.assertEqual(parsed[0]["original_label"], "genuine")
            self.assertEqual(parsed[0]["attack_type"], "bonafide")
            self.assertEqual(parsed[0]["subset"], "eval")

            self.assertEqual(parsed[1]["original_label"], "synthetic_spoof")
            self.assertEqual(parsed[1]["attack_type"], "A17")
            self.assertEqual(parsed[1]["codec"], "pstn")

            key_2019 = tmp_path / "ASVspoof2019.LA.cm.dev.trl.txt"
            key_2019.write_text(
                "LA_0069 LA_D_1047731 - - bonafide\n"
                "LA_0070 LA_D_2047732 - A11 spoof\n",
                encoding="utf-8",
            )
            parsed_2019 = parse_asvspoof_key_file(key_2019, track="LA")
            self.assertEqual(parsed_2019[0]["original_label"], "genuine")
            self.assertEqual(parsed_2019[1]["original_label"], "synthetic_spoof")
            self.assertEqual(parsed_2019[1]["attack_type"], "A11")

            # Unlabeled .trl.txt must fail loudly with actionable guidance
            unlabeled_trl = tmp_path / "ASVspoof2021.LA.cm.eval.trl.txt"
            unlabeled_trl.write_text("LA_E_9332881\nLA_E_6866159\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                parse_asvspoof_key_file(unlabeled_trl, track="LA")

    def test_asvspoof_and_call_speech_unified_grouped_split(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            asv_dir = tmp_path / "asvspoof_dir" / "flac"
            asv_dir.mkdir(parents=True, exist_ok=True)
            tar_staging = tmp_path / "tar_staging"
            tar_staging.mkdir(parents=True, exist_ok=True)
            tar_path = tmp_path / "ASVspoof2021_LA_eval_part.tar.gz"
            call_dir = tmp_path / "training_data"
            out_dir = tmp_path / "prepared"

            # Build ASVspoof key with 6 speakers (2 bonafide, 4 spoof; mixed dir + tar + bad audio)
            key_path = tmp_path / "trial_metadata.txt"
            key_lines = [
                "LA_0001 LA_E_0001001 alaw eval bonafide bonafide - trim",
                "LA_0001 LA_E_0001002 alaw eval bonafide bonafide - trim",
                "LA_0002 LA_E_0002001 pstn eval A17 spoof - trim",
                "LA_0002 LA_E_0002002 pstn eval A17 spoof - trim",
                "LA_0003 LA_E_0003001 none eval bonafide bonafide - trim",
                "LA_0004 LA_E_0004001 g722 eval A18 spoof - trim",
                "LA_0005 LA_E_0005001 pstn eval A19 spoof - trim",
                "LA_0006 LA_E_0006001 g722 eval A17 spoof - trim",
            ]
            key_path.write_text("\n".join(key_lines) + "\n", encoding="utf-8")

            # Write FLACs on disk for LA_0001..LA_0003 + corrupt file for LA_0006
            for utt, freq in [
                ("LA_E_0001001", 220.0),
                ("LA_E_0001002", 240.0),
                ("LA_E_0002001", 310.0),
                ("LA_E_0002002", 330.0),
                ("LA_E_0003001", 260.0),
            ]:
                p = asv_dir / f"{utt}.flac"
                t = np.linspace(0.0, 1.5, 24000, endpoint=False)
                sf.write(str(p), (0.2 * np.sin(2.0 * np.pi * freq * t)).astype(np.float32), 16000, format="FLAC")
            (asv_dir / "LA_E_0006001.flac").write_bytes(b"corrupt-not-flac")

            # Put LA_0004 and LA_0005 inside .tar.gz
            for utt, freq in [("LA_E_0004001", 410.0), ("LA_E_0005001", 430.0)]:
                p = tar_staging / f"{utt}.wav"
                _write_tone_wav(p, freq_hz=freq, duration_sec=1.5, sr=22050, stereo=True)
            with tarfile.open(tar_path, "w:gz") as tf:
                for item in tar_staging.iterdir():
                    tf.add(item, arcname=f"ASVspoof2021_LA_eval/flac/{item.name}")

            # Local call speech clips across 4 distinct callers (grouped by caller prefix)
            call_files = [
                ("Call recording Alice_260101_100000.wav", 180.0),
                ("Call recording Alice_260101_101500.wav", 190.0),
                ("Call recording Bob_260102_110000.wav", 210.0),
                ("Call recording Charlie_260103_120000.wav", 230.0),
                ("Call recording Dana_260104_130000.wav", 250.0),
            ]
            call_hashes_before: dict[str, str] = {}
            for name, freq in call_files:
                cp = call_dir / name
                _write_tone_wav(cp, freq_hz=freq, duration_sec=2.0, sr=44100, stereo=True)
                call_hashes_before[name] = hashlib.sha256(cp.read_bytes()).hexdigest()

            summary = prepare_dataset(
                output_dir=out_dir,
                asvspoof_key=key_path,
                asvspoof_dir=asv_dir.parent,
                asvspoof_tar=tar_path,
                asvspoof_track="LA",
                call_dir=call_dir,
                call_label="genuine",
                clean_audio=True,
                seed=7,
                workers=2,
            )

            # Raw source files remain completely untouched
            for name, digest in call_hashes_before.items():
                self.assertEqual(hashlib.sha256((call_dir / name).read_bytes()).hexdigest(), digest)

            # Accepted = 7 valid ASVspoof + 5 local call = 12; rejected = 1 corrupt FLAC
            self.assertEqual(summary["accepted"], 12)
            self.assertEqual(summary["rejected"], 1)
            self.assertEqual(summary["overlap_groups"], 0)
            self.assertGreater(summary["total_hours"], 0.0)
            self.assertEqual(set(summary["split_counts"].keys()), {"train", "val", "test"})
            self.assertIn("genuine", summary["label_counts"])
            self.assertIn("synthetic_spoof", summary["label_counts"])

            with (out_dir / "manifest.csv").open("r", encoding="utf-8", newline="") as f:
                manifest_rows = list(csv.DictReader(f))
            self.assertEqual(len(manifest_rows), 12)

            # Cleaned 16 kHz mono WAVs live under --output-dir/cleaned/
            group_splits: dict[str, set[str]] = {}
            for row in manifest_rows:
                self.assertTrue(row["audio_path"].startswith("cleaned/"))
                cleaned_wav = out_dir / row["audio_path"]
                self.assertTrue(cleaned_wav.is_file())
                info = sf.info(str(cleaned_wav))
                self.assertEqual(info.samplerate, 16000)
                self.assertEqual(info.channels, 1)
                group_splits.setdefault(row["group_id"], set()).add(row["split"])

            # Every speaker/caller group stays strictly in a single split
            for gid, splits in group_splits.items():
                self.assertEqual(len(splits), 1, f"Group {gid} leaked across splits: {splits}")

            # Audit log preserves attack_type and subset
            audit_rows = [
                json.loads(line)
                for line in (out_dir / "audit_label_map.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            attacks = {r["attack_type"] for r in audit_rows}
            self.assertIn("A17", attacks)
            self.assertIn("bonafide", attacks)

    def test_peak_normalized_accepted_and_sustained_clipping_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            raw_dir = tmp_path / "raw"
            out_dir = tmp_path / "out"
            # Peak-normalized audio touches +-1.0 on isolated samples -> MUST be accepted
            peak_norm_dir = raw_dir / "genuine"
            t = np.linspace(0.0, 1.5, 24000, endpoint=False)
            sig_peak = (0.4 * np.sin(2.0 * np.pi * 210.0 * t)).astype(np.float32)
            sig_peak[100] = 1.0
            sig_peak[200] = -1.0
            (peak_norm_dir).mkdir(parents=True, exist_ok=True)
            sf.write(str(peak_norm_dir / "spk1_norm.wav"), sig_peak, 16000, subtype="PCM_16")
            _write_tone_wav(peak_norm_dir / "spk2_norm.wav", freq_hz=230.0, duration_sec=1.5, amp=0.8)
            _write_tone_wav(raw_dir / "spoof" / "spk3_clean.wav", freq_hz=310.0, duration_sec=1.5, amp=0.5)
            # Hard-clipped square wave has 100% samples at >= 0.999 -> MUST be rejected as clipped
            clip_path = raw_dir / "spoof" / "spk4_hard_clipped.wav"
            clip_path.parent.mkdir(parents=True, exist_ok=True)
            hard = np.ones(24000, dtype=np.float32)
            sf.write(str(clip_path), hard, 16000, subtype="PCM_16")

            summary = prepare_dataset(output_dir=out_dir, input_dir=raw_dir, seed=11)
            self.assertEqual(summary["accepted"], 3)
            self.assertEqual(summary["rejected"], 1)
            self.assertEqual(summary["rejection_reasons"], {"clipped": 1})


if __name__ == "__main__":
    unittest.main(verbosity=2)
