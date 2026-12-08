"""Prepare, clean, group-split, and optionally anonymize audio datasets for VERITAS.

Supports:
- ASVspoof 2021 (LA / PA / DF) evaluation/protocol key parsing (bonafide -> genuine,
  spoof -> synthetic_spoof) from an extracted directory or .tar.gz archive
- Local call speech directories / manifests combined with ASVspoof clips
- Deterministic synthetic label replacement (--synthetic-labels) paired with
  a separate traceability ledger (--audit-log) without leaking original labels
- Audio validation, 16000 Hz mono WAV standardization (--output-dir/cleaned/),
  rejection logging (rejected.csv), and leak-free grouped train/val/test splits.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import hmac
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import soundfile as sf

from ml.extract_features import TARGET_SAMPLE_RATE, load_audio, resample_audio

AUDIO_EXTENSIONS = {".wav", ".flac", ".ogg", ".mp3", ".m4a", ".aac", ".opus"}
ASVSPOOF_LABEL_MAP = {
    "bonafide": "genuine",
    "spoof": "synthetic_spoof",
}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _keyed_hash(salt: str, value: str) -> str:
    return hmac.new(salt.encode("utf-8"), value.encode("utf-8"), hashlib.sha256).hexdigest()


def _derive_call_group_id(rel_path: Path, original_label: str, group_regex: str | None) -> str:
    """Infer deterministic speaker/call group_id from path, regex, or call-recording filename."""
    rel_posix = rel_path.as_posix()
    if group_regex:
        m = re.search(group_regex, rel_posix)
        if m:
            if "group" in m.groupdict():
                return m.group("group")
            if m.groups():
                return m.group(1)
            return m.group(0)

    parts = rel_path.parts
    if len(parts) >= 3:
        return f"{original_label}__{parts[-2]}"

    stem = rel_path.stem
    # Group Samsung/Android call recordings by caller identity (stripping _YYMMDD_HHMMSS suffix)
    call_match = re.match(r"^(.+?)_\d{6}_\d{6}$", stem)
    if call_match:
        return call_match.group(1).strip()

    if "_" in stem:
        prefix = stem.split("_", 1)[0]
        if prefix:
            return prefix
    return stem


def parse_asvspoof_key_file(key_path: str | Path, track: str = "LA") -> list[dict[str, str]]:
    """Parse ASVspoof 2019/2021 protocol or trial_metadata key files.

    Maps 'bonafide' -> 'genuine' and 'spoof' -> 'synthetic_spoof', while preserving
    attack_type, codec, and subset metadata for audit logging.
    """
    path = Path(key_path)
    if not path.is_file():
        raise FileNotFoundError(f"ASVspoof key/metadata file not found: {path}")

    parsed: list[dict[str, str]] = []
    unlabeled_count = 0

    with path.open("r", encoding="utf-8", errors="replace") as f:
        for line_no, raw_line in enumerate(f, start=1):
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            tokens = line.split()
            if len(tokens) == 1:
                unlabeled_count += 1
                continue

            # Detect label token ('bonafide' or 'spoof') across LA/PA/DF/2019 formats.
            # Prefer the rightmost match in cols 0..5 so ASVspoof 2021 lines where both
            # col 4 (system) and col 5 (key) are 'bonafide' resolve col 5 as the label.
            label_candidates = [idx for idx, tok in enumerate(tokens[:6]) if tok.lower() in ASVSPOOF_LABEL_MAP]
            label_idx: int | None = label_candidates[-1] if label_candidates else None

            if label_idx is None:
                # Skip header row if present (e.g., speaker_id utt_id ... key)
                if line_no == 1 and any(h in line.lower() for h in ("utt", "speaker", "label", "key")):
                    continue
                unlabeled_count += 1
                continue

            raw_label = tokens[label_idx].lower()
            mapped_label = ASVSPOOF_LABEL_MAP[raw_label]
            speaker_id = tokens[0] if label_idx >= 1 else f"spk_{line_no}"
            utt_id = tokens[1] if label_idx >= 2 else tokens[0]

            # Attack ID immediately precedes the key in 2019 (col 3) & 2021 (col 4) formats
            attack_type = tokens[label_idx - 1] if label_idx >= 3 else "-"
            if attack_type == "-":
                attack_type = "bonafide" if raw_label == "bonafide" else "unknown"

            codec = tokens[2] if len(tokens) >= 6 else "-"
            known_subsets = {"train", "dev", "eval", "progress", "hidden_track", "hidden"}
            if len(tokens) >= 8 and tokens[7].lower() in known_subsets:
                subset = tokens[7].lower()
            elif len(tokens) >= 4 and tokens[3].lower() in known_subsets:
                subset = tokens[3].lower()
            elif tokens[-1].lower() in known_subsets:
                subset = tokens[-1].lower()
            else:
                subset = "eval"

            parsed.append(
                {
                    "utt_id": utt_id,
                    "speaker_id": speaker_id,
                    "group_id": f"asvspoof_{speaker_id}",
                    "original_label": mapped_label,
                    "raw_asvspoof_label": raw_label,
                    "attack_type": attack_type,
                    "codec": codec,
                    "subset": subset,
                    "source_dataset": f"asvspoof2021_{track.upper()}",
                }
            )

    if not parsed and unlabeled_count > 0:
        raise ValueError(
            f"{path} appears to be an unlabeled trial list ({unlabeled_count} utterance IDs without "
            "'bonafide'/'spoof' labels). Provide the ASVspoof 2021 key/trial_metadata.txt file."
        )
    return parsed


def _discover_asvspoof_records(
    asvspoof_key: Path,
    asvspoof_dir: Path | None = None,
    asvspoof_tar: Path | None = None,
    track: str = "LA",
    max_samples: int | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    """Match parsed ASVspoof key entries against audio files in a directory or .tar.gz archive."""
    entries = parse_asvspoof_key_file(asvspoof_key, track=track)
    if max_samples is not None and max_samples > 0:
        entries = entries[:max_samples]

    if asvspoof_dir is None and asvspoof_tar is None:
        raise ValueError("Provide --asvspoof-dir or --asvspoof-tar alongside --asvspoof-key")

    records: list[dict[str, Any]] = []
    remaining_entries = list(entries)

    if asvspoof_dir is not None:
        audio_index: dict[str, str] = {}
        root_dir = str(asvspoof_dir.resolve())
        stack = [root_dir]
        while stack:
            cur_dir = stack.pop()
            with os.scandir(cur_dir) as it:
                for entry in it:
                    if entry.is_dir(follow_symlinks=False):
                        stack.append(entry.path)
                    elif entry.is_file(follow_symlinks=False):
                        name = entry.name
                        dot_idx = name.rfind(".")
                        if dot_idx > 0 and name[dot_idx:].lower() in {".flac", ".wav"}:
                            audio_index[name[:dot_idx]] = entry.path

        unresolved: list[dict[str, str]] = []
        for ent in remaining_entries:
            utt_id = ent["utt_id"]
            audio_path = audio_index.get(utt_id)
            if audio_path is None:
                unresolved.append(ent)
                continue
            records.append(
                {
                    "clip_id": f"asv_{utt_id}",
                    "source_path": audio_path,
                    "original_label": ent["original_label"],
                    "group_id": ent["group_id"],
                    "source_dataset": ent["source_dataset"],
                    "attack_type": ent["attack_type"],
                    "subset": ent["subset"],
                    "codec": ent["codec"],
                }
            )
        remaining_entries = unresolved

    if asvspoof_tar is not None and remaining_entries:
        wanted = {ent["utt_id"]: ent for ent in remaining_entries}
        found_ids: set[str] = set()
        with tarfile.open(str(asvspoof_tar), "r:*") as tf:
            for member in tf:
                if not member.isfile():
                    continue
                m_path = Path(member.name)
                if m_path.suffix.lower() not in {".flac", ".wav"}:
                    continue
                utt_id = m_path.stem
                ent = wanted.get(utt_id)
                if ent is None or utt_id in found_ids:
                    continue
                fobj = tf.extractfile(member)
                if fobj is None:
                    continue
                raw_bytes = fobj.read()
                found_ids.add(utt_id)
                records.append(
                    {
                        "clip_id": f"asv_{utt_id}",
                        "source_path": f"{asvspoof_tar}::{member.name}",
                        "_raw_bytes": raw_bytes,
                        "original_label": ent["original_label"],
                        "group_id": ent["group_id"],
                        "source_dataset": ent["source_dataset"],
                        "attack_type": ent["attack_type"],
                        "subset": ent["subset"],
                        "codec": ent["codec"],
                    }
                )
                if len(found_ids) == len(wanted):
                    break
        remaining_entries = [ent for ent in remaining_entries if ent["utt_id"] not in found_ids]

    missing: list[dict[str, str]] = [
        {
            "clip_id": ent["utt_id"],
            "source_path": str((asvspoof_dir / ent["utt_id"]) if asvspoof_dir else f"{asvspoof_tar}::{ent['utt_id']}"),
            "reason": "missing_audio",
        }
        for ent in remaining_entries
    ]
    return records, missing


def _discover_local_records(
    input_dir: Path,
    metadata_csv: Path | None = None,
    group_regex: str | None = None,
    default_label: str | None = None,
    source_dataset: str = "local_calls",
) -> list[dict[str, Any]]:
    """Collect candidate audio records from metadata CSV or directory layout."""
    records: list[dict[str, Any]] = []

    if metadata_csv is not None:
        with metadata_csv.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for idx, row in enumerate(reader):
                raw_path = row.get("audio_path") or row.get("filepath") or row.get("path") or ""
                src = Path(raw_path)
                if not src.is_absolute():
                    src = (input_dir / src).resolve()
                raw_label = str(row.get("label") or row.get("original_label") or default_label or "unknown").strip()
                label = ASVSPOOF_LABEL_MAP.get(raw_label.lower(), raw_label)
                clip_id = str(row.get("clip_id") or f"{src.stem}_{idx:05d}").strip()
                rel = src.relative_to(input_dir) if src.is_relative_to(input_dir) else Path(src.name)
                group_id = str(
                    row.get("group_id")
                    or row.get("speaker_id")
                    or _derive_call_group_id(rel, label, group_regex)
                ).strip()
                records.append(
                    {
                        "clip_id": clip_id,
                        "source_path": str(src),
                        "original_label": label,
                        "group_id": group_id,
                        "source_dataset": str(row.get("source_dataset") or source_dataset),
                        "attack_type": str(row.get("attack_type") or ("bonafide" if label == "genuine" else "-")),
                        "subset": str(row.get("subset") or "local"),
                        "codec": str(row.get("codec") or "-"),
                    }
                )
        return records

    files = sorted(p for p in input_dir.rglob("*") if p.is_file() and p.suffix.lower() in AUDIO_EXTENSIONS)
    seen_ids: set[str] = set()
    for p in files:
        rel = p.relative_to(input_dir)
        raw_label = rel.parts[0] if len(rel.parts) >= 2 else (default_label or "unlabeled")
        original_label = ASVSPOOF_LABEL_MAP.get(raw_label.lower(), raw_label)
        base_id = rel.with_suffix("").as_posix().replace("/", "__")
        clip_id = base_id
        if clip_id in seen_ids:
            clip_id = f"{base_id}_{_keyed_hash('id', str(rel))[:6]}"
        seen_ids.add(clip_id)
        group_id = _derive_call_group_id(rel, original_label, group_regex)
        records.append(
            {
                "clip_id": clip_id,
                "source_path": str(p.resolve()),
                "original_label": original_label,
                "group_id": group_id,
                "source_dataset": source_dataset,
                "attack_type": "bonafide" if original_label == "genuine" else "-",
                "subset": "local",
                "codec": p.suffix.lstrip(".").lower(),
            }
        )
    return records


def build_synthetic_label_map(
    original_labels: list[str],
    seed: int,
    salt: str,
    synthetic_prefix: str = "syn_class",
    synthetic_names: list[str] | None = None,
) -> dict[str, str]:
    """Deterministically map each unique original label 1-to-1 to a clean synthetic label."""
    unique = sorted(set(original_labels))
    ordered = sorted(unique, key=lambda lbl: (_keyed_hash(salt, f"{seed}:{lbl}"), lbl))

    mapping: dict[str, str] = {}
    for idx, orig in enumerate(ordered):
        if synthetic_names and idx < len(synthetic_names):
            mapping[orig] = synthetic_names[idx]
        else:
            mapping[orig] = f"{synthetic_prefix}_{idx}"
    return mapping


def assign_grouped_splits(
    records: list[dict[str, Any]],
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    seed: int,
    salt: str,
) -> dict[str, str]:
    """Assign each group_id deterministically to train, val, or test with zero group leakage."""
    total_ratio = train_ratio + val_ratio + test_ratio
    if total_ratio <= 0:
        raise ValueError("Sum of split ratios must be positive")
    tr_r = train_ratio / total_ratio
    va_r = val_ratio / total_ratio

    groups = sorted({r["group_id"] for r in records})
    shuffled = sorted(groups, key=lambda g: (_keyed_hash(salt, f"split:{seed}:{g}"), g))
    n = len(shuffled)
    if n == 0:
        return {}

    n_train = int(round(n * tr_r))
    n_val = int(round(n * va_r))
    if n >= 3:
        if train_ratio > 0 and n_train == 0:
            n_train = 1
        if val_ratio > 0 and n_val == 0:
            n_val = 1
        if test_ratio > 0 and (n - n_train - n_val) == 0:
            if n_train > 1:
                n_train -= 1
            elif n_val > 1:
                n_val -= 1
    n_train = max(0, min(n, n_train))
    n_val = max(0, min(n - n_train, n_val))

    group_to_split: dict[str, str] = {}
    for i, grp in enumerate(shuffled):
        if i < n_train:
            group_to_split[grp] = "train"
        elif i < n_train + n_val:
            group_to_split[grp] = "val"
        else:
            group_to_split[grp] = "test"
    return group_to_split


_FFMPEG_BIN_CACHE: str | None | bool = False


def _find_ffmpeg() -> str | None:
    """Locate ffmpeg on PATH or in standard Windows WinGet install locations."""
    global _FFMPEG_BIN_CACHE
    if _FFMPEG_BIN_CACHE is not False:
        return _FFMPEG_BIN_CACHE if isinstance(_FFMPEG_BIN_CACHE, str) else None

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
    _FFMPEG_BIN_CACHE = found
    return found


def _decode_with_ffmpeg(src_path: Path, target_sr: int = TARGET_SAMPLE_RATE) -> tuple[np.ndarray, int]:
    """Decode compressed audio formats (.m4a, .aac, .mp3, .opus) to float32 mono PCM via ffmpeg."""
    ffmpeg_bin = _find_ffmpeg()
    if not ffmpeg_bin:
        raise RuntimeError(
            f"ffmpeg executable not found to decode {src_path.name}; install ffmpeg or ensure it is on PATH"
        )
    cmd = [
        ffmpeg_bin,
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-threads",
        "1",
        "-i",
        str(src_path),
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
    return arr, target_sr


def _load_audio_candidate(rec: dict[str, Any]) -> tuple[np.ndarray, int, bool, bytes | None]:
    """Load audio from disk path or raw archive bytes without altering source files.

    Returns:
        (audio_float32, sample_rate, needs_cleaned_wav, raw_bytes_if_from_archive)
    """
    raw_bytes: bytes | None = rec.pop("_raw_bytes", None)
    if raw_bytes is not None:
        audio, orig_sr = sf.read(io.BytesIO(raw_bytes), dtype="float32", always_2d=False)
        arr = np.asarray(audio, dtype=np.float32)
        if arr.ndim > 1:
            arr = np.mean(arr, axis=1, dtype=np.float32)
        if int(orig_sr) != TARGET_SAMPLE_RATE:
            arr = resample_audio(arr, orig_sr=int(orig_sr), target_sr=TARGET_SAMPLE_RATE)
        return np.ascontiguousarray(arr, dtype=np.float32), TARGET_SAMPLE_RATE, True, raw_bytes

    src_path = Path(rec["source_path"])
    ext = src_path.suffix.lower()
    if ext in {".m4a", ".aac"}:
        audio, sr = _decode_with_ffmpeg(src_path, target_sr=TARGET_SAMPLE_RATE)
        return audio, sr, True, None

    try:
        raw_audio, orig_sr = sf.read(str(src_path), dtype="float32", always_2d=False)
        arr = np.asarray(raw_audio, dtype=np.float32)
        native_ok = (arr.ndim == 1) and (int(orig_sr) == TARGET_SAMPLE_RATE)
        if arr.ndim > 1:
            arr = np.mean(arr, axis=1, dtype=np.float32)
        if int(orig_sr) != TARGET_SAMPLE_RATE:
            arr = resample_audio(arr, orig_sr=int(orig_sr), target_sr=TARGET_SAMPLE_RATE)
        return np.ascontiguousarray(arr, dtype=np.float32), TARGET_SAMPLE_RATE, (not native_ok), None
    except Exception:
        audio, sr = _decode_with_ffmpeg(src_path, target_sr=TARGET_SAMPLE_RATE)
        # Keep 16 kHz .flac paths intact under --clean-convert-only (load_audio also uses ffmpeg fallback)
        needs_cleaned = ext not in {".wav", ".flac"}
        return audio, sr, needs_cleaned, None


def _validate_and_stage_worker(
    task: tuple[int, dict[str, Any], float, float, float, float, float, bool, bool, bool, str],
) -> tuple[str, dict[str, Any]]:
    """Top-level picklable worker that validates, hashes, and optionally stages one clip."""
    (
        idx,
        rec_in,
        min_duration_sec,
        max_duration_sec,
        min_rms,
        clip_threshold,
        max_clip_ratio,
        write_any_cleaned,
        clean_audio,
        clean_convert_only,
        staging_root_str,
    ) = task
    rec = dict(rec_in)
    src_desc = rec["source_path"]
    try:
        audio, sr, needs_cleaned_wav, raw_bytes = _load_audio_candidate(rec)
    except Exception as exc:
        return "rejected", {"clip_id": rec["clip_id"], "source_path": src_desc, "reason": f"unreadable:{exc}"}

    if audio.size == 0:
        return "rejected", {"clip_id": rec["clip_id"], "source_path": src_desc, "reason": "empty"}

    duration = float(audio.size / sr)
    rms = float(np.sqrt(np.mean(audio ** 2)))
    clip_ratio = float(np.mean(np.abs(audio) >= clip_threshold))

    if duration < min_duration_sec:
        return "rejected", {"clip_id": rec["clip_id"], "source_path": src_desc, "reason": "too_short"}
    if duration > max_duration_sec:
        return "rejected", {"clip_id": rec["clip_id"], "source_path": src_desc, "reason": "too_long"}
    if rms < min_rms:
        return "rejected", {"clip_id": rec["clip_id"], "source_path": src_desc, "reason": "silence"}
    if clip_ratio > max_clip_ratio:
        return "rejected", {"clip_id": rec["clip_id"], "source_path": src_desc, "reason": "clipped"}

    sha256_hex = _sha256_bytes(raw_bytes) if raw_bytes is not None else _sha256_file(Path(src_desc))

    should_write_wav = clean_audio if not clean_convert_only else needs_cleaned_wav
    staged_path_str: str | None = None
    if write_any_cleaned and should_write_wav:
        staged_path = Path(staging_root_str) / f"stage_{idx:07d}.wav"
        sf.write(str(staged_path), audio, TARGET_SAMPLE_RATE, subtype="PCM_16")
        staged_path_str = str(staged_path)

    del audio
    return "accepted", {
        **rec,
        "_staged_wav": staged_path_str,
        "sample_rate": sr,
        "duration_sec": round(duration, 4),
        "rms": round(rms, 6),
        "sha256": sha256_hex,
    }


def prepare_dataset(
    output_dir: str | Path,
    input_dir: str | Path | None = None,
    asvspoof_key: str | Path | None = None,
    asvspoof_dir: str | Path | None = None,
    asvspoof_tar: str | Path | None = None,
    asvspoof_track: str = "LA",
    max_asvspoof: int | None = None,
    call_dir: str | Path | None = None,
    call_manifest: str | Path | None = None,
    call_label: str = "genuine",
    synthetic_labels: bool = False,
    seed: int = 42,
    salt: str = "veritas-default-salt",
    audit_log: str | Path = "audit_label_map.jsonl",
    synthetic_prefix: str = "syn_class",
    synthetic_names: list[str] | None = None,
    clean_audio: bool = False,
    clean_convert_only: bool = False,
    min_duration_sec: float = 0.5,
    max_duration_sec: float = 30.0,
    min_rms: float = 0.002,
    clip_threshold: float = 0.999,
    max_clip_ratio: float = 0.01,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    metadata_csv: str | Path | None = None,
    group_regex: str | None = None,
    workers: int | None = None,
) -> dict[str, Any]:
    """Validate, optionally clean to 16kHz mono, group-split, and emit manifests + audit ledger."""
    out_root = Path(output_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    candidates: list[dict[str, Any]] = []
    rejected: list[dict[str, str]] = []

    if input_dir is not None:
        in_root = Path(input_dir).resolve()
        if not in_root.is_dir():
            raise FileNotFoundError(f"Input directory not found: {in_root}")
        meta_path = Path(metadata_csv).resolve() if metadata_csv else None
        candidates.extend(
            _discover_local_records(
                in_root,
                metadata_csv=meta_path,
                group_regex=group_regex,
                source_dataset="local_input",
            )
        )

    if call_dir is not None:
        call_root = Path(call_dir).resolve()
        if not call_root.is_dir():
            raise FileNotFoundError(f"Call speech directory not found: {call_root}")
        call_meta = Path(call_manifest).resolve() if call_manifest else None
        candidates.extend(
            _discover_local_records(
                call_root,
                metadata_csv=call_meta,
                group_regex=group_regex,
                default_label=call_label,
                source_dataset="local_calls",
            )
        )

    if asvspoof_key is not None:
        asv_records, asv_missing = _discover_asvspoof_records(
            asvspoof_key=Path(asvspoof_key).resolve(),
            asvspoof_dir=Path(asvspoof_dir).resolve() if asvspoof_dir else None,
            asvspoof_tar=Path(asvspoof_tar).resolve() if asvspoof_tar else None,
            track=asvspoof_track,
            max_samples=max_asvspoof,
        )
        candidates.extend(asv_records)
        rejected.extend(asv_missing)

    if not candidates and not rejected:
        raise ValueError("Provide --input-dir, --call-dir, or --asvspoof-key with --asvspoof-dir/--asvspoof-tar")

    cleaned_root = out_root / "cleaned"
    staging_root = cleaned_root / "_staging"
    write_any_cleaned = bool(clean_audio or clean_convert_only)
    if write_any_cleaned:
        staging_root.mkdir(parents=True, exist_ok=True)

    resolved_workers = max(1, int(workers)) if workers is not None else max(1, int(os.cpu_count() or 1))
    use_pool = resolved_workers > 1 and not (workers is None and len(candidates) < 16)

    accepted: list[dict[str, Any]] = []
    total_candidates = len(candidates)
    staging_root_str = str(staging_root)

    def _iter_tasks():
        for idx, rec in enumerate(candidates):
            yield (
                idx,
                rec,
                min_duration_sec,
                max_duration_sec,
                min_rms,
                clip_threshold,
                max_clip_ratio,
                write_any_cleaned,
                clean_audio,
                clean_convert_only,
                staging_root_str,
            )

    if use_pool and total_candidates > 0:
        chunksize = max(1, min(64, total_candidates // (resolved_workers * 8) or 1))
        if total_candidates >= 5000:
            print(
                f"[prepare_dataset] Validating {total_candidates} clips with {resolved_workers} workers (chunksize={chunksize})...",
                flush=True,
            )
        with ProcessPoolExecutor(max_workers=resolved_workers) as executor:
            for processed, (status, payload) in enumerate(
                executor.map(_validate_and_stage_worker, _iter_tasks(), chunksize=chunksize),
                start=1,
            ):
                if status == "accepted":
                    accepted.append(payload)
                else:
                    rejected.append(payload)
                if total_candidates >= 5000 and (processed % 5000 == 0 or processed == total_candidates):
                    print(
                        f"[prepare_dataset] Processed {processed}/{total_candidates} clips (accepted={len(accepted)}, rejected={len(rejected)})",
                        flush=True,
                    )
    else:
        for processed, task in enumerate(_iter_tasks(), start=1):
            status, payload = _validate_and_stage_worker(task)
            if status == "accepted":
                accepted.append(payload)
            else:
                rejected.append(payload)
            if total_candidates >= 5000 and (processed % 5000 == 0 or processed == total_candidates):
                print(
                    f"[prepare_dataset] Processed {processed}/{total_candidates} clips (accepted={len(accepted)}, rejected={len(rejected)})",
                    flush=True,
                )

    group_to_split = assign_grouped_splits(
        accepted,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        seed=seed,
        salt=salt,
    )

    label_map: dict[str, str] = {}
    if synthetic_labels:
        label_map = build_synthetic_label_map(
            [r["original_label"] for r in accepted],
            seed=seed,
            salt=salt,
            synthetic_prefix=synthetic_prefix,
            synthetic_names=synthetic_names,
        )

    manifest_rows: list[dict[str, Any]] = []
    audit_rows: list[dict[str, Any]] = []

    for rec in accepted:
        staged_wav_str = rec.pop("_staged_wav", None)
        split = group_to_split[rec["group_id"]]
        orig_label = rec["original_label"]
        orig_group = rec["group_id"]
        orig_clip_id = rec["clip_id"]

        if synthetic_labels:
            out_label = label_map[orig_label]
            out_clip_id = f"clip_{_keyed_hash(salt, f'{seed}:clip:{orig_clip_id}')[:12]}"
            out_group_id = f"grp_{_keyed_hash(salt, f'{seed}:group:{orig_group}')[:10]}"
        else:
            out_label = orig_label
            out_clip_id = orig_clip_id
            out_group_id = orig_group

        if staged_wav_str is not None:
            dest_wav = cleaned_root / split / f"{out_clip_id}.wav"
            dest_wav.parent.mkdir(parents=True, exist_ok=True)
            os.replace(staged_wav_str, dest_wav)
            audio_path_str = str(dest_wav.relative_to(out_root).as_posix())
        else:
            audio_path_str = rec["source_path"]

        # Manifest intentionally omits original_label and attack_type to prevent training leakage
        manifest_rows.append(
            {
                "clip_id": out_clip_id,
                "audio_path": audio_path_str,
                "label": out_label,
                "split": split,
                "group_id": out_group_id,
                "source_dataset": rec["source_dataset"],
                "duration_sec": rec["duration_sec"],
                "sample_rate": rec["sample_rate"],
                "rms": rec["rms"],
                "sha256": rec["sha256"],
            }
        )

        audit_rows.append(
            {
                "clip_id": out_clip_id,
                "group_id": out_group_id,
                "synthetic_label": out_label,
                "original_label": orig_label,
                "original_group_id": orig_group,
                "original_clip_id": orig_clip_id,
                "source_dataset": rec["source_dataset"],
                "attack_type": rec.get("attack_type", "-"),
                "subset": rec.get("subset", "-"),
                "codec": rec.get("codec", "-"),
                "split": split,
                "source_path": rec["source_path"],
                "label_hash": _keyed_hash(salt, f"{seed}:{out_clip_id}:{orig_label}")[:16],
            }
        )

    if staging_root.is_dir():
        try:
            staging_root.rmdir()
        except OSError:
            pass

    # Write manifest.csv
    manifest_csv_path = out_root / "manifest.csv"
    fieldnames = [
        "clip_id",
        "audio_path",
        "label",
        "split",
        "group_id",
        "source_dataset",
        "duration_sec",
        "sample_rate",
        "rms",
        "sha256",
    ]
    with manifest_csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(manifest_rows)

    # Write manifest.jsonl
    manifest_jsonl_path = out_root / "manifest.jsonl"
    with manifest_jsonl_path.open("w", encoding="utf-8") as f:
        for row in manifest_rows:
            f.write(json.dumps(row) + "\n")

    # Write rejected.csv
    rejected_csv_path = out_root / "rejected.csv"
    with rejected_csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["clip_id", "source_path", "reason"])
        writer.writeheader()
        writer.writerows(rejected)

    # Write separate traceability audit ledger
    audit_path = Path(audit_log)
    if not audit_path.is_absolute():
        audit_path = out_root / audit_path
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    with audit_path.open("w", encoding="utf-8") as f:
        for row in audit_rows:
            f.write(json.dumps(row) + "\n")

    # Verify zero group leakage across splits & compute duration/hours summary
    split_groups: dict[str, set[str]] = defaultdict(set)
    split_label_counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    total_duration_sec = 0.0
    for row in manifest_rows:
        split_groups[row["split"]].add(row["group_id"])
        split_label_counts[row["split"]][row["label"]] += 1
        total_duration_sec += float(row["duration_sec"])

    overlap_count = (
        len(split_groups["train"] & split_groups["val"])
        + len(split_groups["train"] & split_groups["test"])
        + len(split_groups["val"] & split_groups["test"])
    )

    summary = {
        "total_scanned": len(candidates) + sum(1 for r in rejected if r["reason"] == "missing_audio"),
        "accepted": len(manifest_rows),
        "rejected": len(rejected),
        "rejection_reasons": dict(Counter(r["reason"] for r in rejected)),
        "total_duration_sec": round(total_duration_sec, 2),
        "total_hours": round(total_duration_sec / 3600.0, 4),
        "synthetic_labels_enabled": synthetic_labels,
        "seed": seed,
        "clean_audio": clean_audio,
        "split_counts": dict(Counter(r["split"] for r in manifest_rows)),
        "label_counts": dict(Counter(r["label"] for r in manifest_rows)),
        "split_label_counts": {s: dict(c) for s, c in split_label_counts.items()},
        "source_counts": dict(Counter(r["source_dataset"] for r in manifest_rows)),
        "group_counts_per_split": {s: len(g) for s, g in split_groups.items()},
        "overlap_groups": overlap_count,
        "manifest_csv": str(manifest_csv_path),
        "manifest_jsonl": str(manifest_jsonl_path),
        "rejected_csv": str(rejected_csv_path),
        "audit_log": str(audit_path),
    }
    summary_path = out_root / "dataset_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare, clean, group-split, and combine ASVspoof 2021 + local call datasets for VERITAS."
    )
    parser.add_argument("--input-dir", type=Path, default=None, help="Generic labeled dataset root directory")
    parser.add_argument("--output-dir", required=True, type=Path, help="Output directory for manifests and logs")
    parser.add_argument("--metadata-csv", type=Path, default=None, help="Optional input metadata CSV for --input-dir")
    parser.add_argument("--asvspoof-key", type=Path, default=None, help="ASVspoof 2019/2021 protocol or trial_metadata.txt")
    parser.add_argument("--asvspoof-dir", type=Path, default=None, help="Extracted ASVspoof audio directory")
    parser.add_argument("--asvspoof-tar", type=Path, default=None, help="ASVspoof .tar.gz archive path")
    parser.add_argument("--asvspoof-track", type=str, default="LA", choices=["LA", "PA", "DF"], help="ASVspoof track")
    parser.add_argument("--max-asvspoof", type=int, default=None, help="Optional max ASVspoof rows to ingest")
    parser.add_argument("--call-dir", type=Path, default=None, help="Local call speech directory")
    parser.add_argument("--call-manifest", type=Path, default=None, help="Optional CSV manifest for --call-dir")
    parser.add_argument("--call-label", type=str, default="genuine", help="Default label for flat --call-dir clips")
    parser.add_argument("--group-regex", type=str, default=None, help="Optional regex with capture group for group_id")
    parser.add_argument(
        "--synthetic-labels",
        action="store_true",
        help="Replace original labels with deterministic synthetic labels in manifests (logged separately in audit log)",
    )
    parser.add_argument("--seed", type=int, default=42, help="Deterministic seed for splits and synthetic labels")
    parser.add_argument("--salt", type=str, default="veritas-default-salt", help="Keyed hash salt for label mapping")
    parser.add_argument(
        "--synthetic-prefix",
        type=str,
        default="syn_class",
        help="Prefix for generated synthetic labels (e.g. syn_class_0, syn_class_1)",
    )
    parser.add_argument(
        "--synthetic-names",
        type=str,
        default=None,
        help="Optional comma-separated explicit synthetic label names (e.g. SYN_A,SYN_B)",
    )
    parser.add_argument(
        "--audit-log",
        type=Path,
        default=Path("audit_label_map.jsonl"),
        help="Path for traceability ledger JSONL (default: <output-dir>/audit_label_map.jsonl)",
    )
    parser.add_argument(
        "--clean-audio",
        action="store_true",
        help="Write cleaned 16000 Hz mono PCM_16 WAV copies into <output-dir>/cleaned/",
    )
    parser.add_argument(
        "--clean-convert-only",
        action="store_true",
        help="Only write cleaned 16 kHz mono WAV copies for files that are not already 16 kHz mono WAV/FLAC (saves disk space)",
    )
    parser.add_argument("--min-duration", type=float, default=0.5)
    parser.add_argument("--max-duration", type=float, default=30.0)
    parser.add_argument("--min-rms", type=float, default=0.002)
    parser.add_argument("--clip-threshold", type=float, default=0.999)
    parser.add_argument(
        "--max-clip-ratio",
        type=float,
        default=0.01,
        help="Reject only if more than this fraction of samples reach --clip-threshold (default: 0.01 = 1%%)",
    )
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help=f"Number of parallel worker processes for audio validation/hashing (default: {os.cpu_count() or 1})",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    names = [s.strip() for s in args.synthetic_names.split(",") if s.strip()] if args.synthetic_names else None
    summary = prepare_dataset(
        output_dir=args.output_dir,
        input_dir=args.input_dir,
        asvspoof_key=args.asvspoof_key,
        asvspoof_dir=args.asvspoof_dir,
        asvspoof_tar=args.asvspoof_tar,
        asvspoof_track=args.asvspoof_track,
        max_asvspoof=args.max_asvspoof,
        call_dir=args.call_dir,
        call_manifest=args.call_manifest,
        call_label=args.call_label,
        synthetic_labels=args.synthetic_labels,
        seed=args.seed,
        salt=args.salt,
        audit_log=args.audit_log,
        synthetic_prefix=args.synthetic_prefix,
        synthetic_names=names,
        clean_audio=args.clean_audio,
        clean_convert_only=args.clean_convert_only,
        min_duration_sec=args.min_duration,
        max_duration_sec=args.max_duration,
        min_rms=args.min_rms,
        clip_threshold=args.clip_threshold,
        max_clip_ratio=args.max_clip_ratio,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        metadata_csv=args.metadata_csv,
        group_regex=args.group_regex,
        workers=args.workers,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
