"""Runtime security utilities for VERITAS: sandboxed path guards, upload validation, rate limiting, and error masking."""

from __future__ import annotations

import base64
import gc
import math
import os
import re
import subprocess
import tempfile
import threading
import time
import uuid
from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable
from urllib.parse import unquote

import numpy as np
import soundfile as sf

from ml.extract_features import TARGET_SAMPLE_RATE, _find_ffmpeg_binary, load_audio

ALLOWED_AUDIO_EXTENSIONS = {".wav", ".mp3", ".ogg", ".m4a", ".webm", ".flac"}
FORBIDDEN_DIR_NAMES = frozenset(
    {
        "prepared_dataset",
        "feature_cache",
        "training_balanced_16k",
        "training_smoke_test",
        ".venv",
        ".git",
    }
)

_WINDOWS_PATH_RE = re.compile(r"[A-Za-z]:\\[^\s\"']*")
_UNIX_PATH_RE = re.compile(r"/(?:Users|home|var|tmp|opt|etc|app|srv|workspace)/[^\s\"']*")
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]")
_HTML_TAG_RE = re.compile(r"<[^>]{0,120}>")
_UNSAFE_NAME_CHARS_RE = re.compile(r"[<>\"'`\\/:*?|\x00-\x1f\x7f]")


class PathSecurityError(ValueError):
    """Raised when an untrusted path violates sandbox or traversal boundaries."""


class UploadValidationError(ValueError):
    """Raised when an uploaded audio payload fails size, duration, or magic-byte checks."""

    def __init__(self, message: str, status_code: int = 400):
        super().__init__(message)
        self.status_code = status_code


@dataclass(frozen=True)
class SecurityConfig:
    """Configurable runtime security limits with safe defaults for local and deployed runs."""

    runtime_dir: Path
    allowed_origins: tuple[str, ...]
    max_upload_bytes: int
    max_audio_seconds: float
    temp_ttl_seconds: float
    rate_limit_enabled: bool
    inference_rpm: int
    export_rpm: int
    ws_messages_rpm: int

    @classmethod
    def from_env(
        cls,
        runtime_dir: str | Path | None = None,
        rate_limit_enabled: bool | None = None,
        inference_rpm: int | None = None,
        export_rpm: int | None = None,
        max_upload_bytes: int | None = None,
        max_audio_seconds: float | None = None,
    ) -> "SecurityConfig":
        raw_runtime = runtime_dir or os.getenv("VERITAS_RUNTIME_DIR") or (Path(tempfile.gettempdir()) / "veritas_runtime")
        resolved_runtime = Path(raw_runtime).resolve()

        raw_origins = os.getenv(
            "VERITAS_ALLOWED_ORIGINS",
            "http://127.0.0.1:8000,http://localhost:8000",
        )
        origins_list = [o.strip().rstrip("/") for o in raw_origins.split(",") if o.strip()]
        for env_key, prefix in (("RENDER_EXTERNAL_URL", ""), ("RENDER_EXTERNAL_HOSTNAME", "https://")):
            val = os.getenv(env_key, "").strip().rstrip("/")
            if val:
                candidate = val if val.startswith(("http://", "https://")) else f"{prefix}{val}"
                if candidate not in origins_list:
                    origins_list.append(candidate)
        origins = tuple(origins_list)

        def _env_int(name: str, default: int) -> int:
            try:
                return max(1, int(os.getenv(name, str(default))))
            except ValueError:
                return default

        def _env_float(name: str, default: float) -> float:
            try:
                return max(1.0, float(os.getenv(name, str(default))))
            except ValueError:
                return default

        if rate_limit_enabled is None:
            rl_env = os.getenv("VERITAS_RATE_LIMIT_ENABLED", "true").strip().lower()
            rate_limit_enabled = rl_env not in {"0", "false", "no", "off"}

        return cls(
            runtime_dir=resolved_runtime,
            allowed_origins=origins,
            max_upload_bytes=max_upload_bytes or _env_int("VERITAS_MAX_UPLOAD_BYTES", 10 * 1024 * 1024),
            max_audio_seconds=max_audio_seconds or _env_float("VERITAS_MAX_AUDIO_SECONDS", 60.0),
            temp_ttl_seconds=_env_float("VERITAS_TEMP_TTL_SECONDS", 300.0),
            rate_limit_enabled=bool(rate_limit_enabled),
            inference_rpm=inference_rpm or _env_int("VERITAS_RATE_LIMIT_INFERENCE", 60),
            export_rpm=export_rpm or _env_int("VERITAS_RATE_LIMIT_EXPORT", 15),
            ws_messages_rpm=_env_int("VERITAS_WS_MAX_MESSAGES_PER_MIN", 600),
        )


def sanitize_display_text(value: str | None, fallback: str = "", max_len: int = 120) -> str:
    """Strip control characters and inline HTML tags for safe text display/reporting."""
    if value is None:
        return fallback
    cleaned = _CONTROL_CHARS_RE.sub("", str(value))
    cleaned = _HTML_TAG_RE.sub("", cleaned).strip()
    if not cleaned:
        return fallback
    return cleaned[:max_len]


def sanitize_filename(filename: str | None, fallback: str = "audio_upload.wav", max_len: int = 96) -> str:
    """Extract a single safe basename stripped of paths, traversal tokens, and HTML characters."""
    if not filename:
        return fallback
    decoded = unquote(str(filename))
    base = decoded.replace("\\", "/").rsplit("/", 1)[-1]
    base = _UNSAFE_NAME_CHARS_RE.sub("_", base).strip(". ")
    if not base or base in {".", ".."}:
        return fallback
    return base[:max_len]


def resolve_sandboxed_path(
    base_dir: str | Path,
    untrusted_rel: str | Path,
    *,
    single_segment: bool = True,
    allowed_extensions: Iterable[str] | None = None,
) -> Path:
    """Resolve an untrusted filename or relative path strictly within base_dir.

    Rejects traversal (`..`, URL-encoded `%2e`), drive prefixes, backslashes, forbidden
    training/dataset paths, and symlinks resolving outside `base_dir`.
    """
    base_resolved = Path(base_dir).resolve()
    raw_str = str(untrusted_rel)
    if not raw_str or "\x00" in raw_str:
        raise PathSecurityError("Invalid empty or null-byte path.")

    decoded = unquote(raw_str)
    if "\x00" in decoded or ".." in decoded.split("/") or ".." in decoded.split("\\"):
        raise PathSecurityError("Path traversal sequence rejected.")
    if re.match(r"^[A-Za-z]:", decoded) or decoded.startswith(("/", "\\")):
        raise PathSecurityError("Absolute or drive-qualified paths are not allowed.")
    if single_segment and ("/" in decoded or "\\" in decoded):
        raise PathSecurityError("Nested path segments are not allowed.")

    rel_path = Path(decoded)
    for part in rel_path.parts:
        if part in {"", ".", ".."} or part.lower() in FORBIDDEN_DIR_NAMES or part.lower().startswith("training_"):
            raise PathSecurityError("Access to restricted path segment denied.")

    candidate = base_resolved / rel_path

    # Reject symlinks anywhere along the target chain within base_dir
    probe = base_resolved
    for part in rel_path.parts:
        probe = probe / part
        if probe.is_symlink():
            raise PathSecurityError("Symbolic links outside sandbox are not permitted.")

    resolved_target = candidate.resolve(strict=False)
    if not resolved_target.is_relative_to(base_resolved):
        raise PathSecurityError("Resolved target escapes sandbox directory.")

    if allowed_extensions is not None:
        ext_set = {e.lower() for e in allowed_extensions}
        if resolved_target.suffix.lower() not in ext_set:
            raise PathSecurityError("File extension is not permitted.")

    return resolved_target


def sniff_audio_format(raw_bytes: bytes) -> str | None:
    """Detect supported audio container formats using file magic bytes rather than extension."""
    if len(raw_bytes) < 12:
        return None
    if raw_bytes[:4] == b"RIFF" and raw_bytes[8:12] == b"WAVE":
        return ".wav"
    if raw_bytes[:4] == b"fLaC":
        return ".flac"
    if raw_bytes[:4] == b"OggS":
        return ".ogg"
    if raw_bytes[:3] == b"ID3" or (raw_bytes[0] == 0xFF and (raw_bytes[1] & 0xE0) == 0xE0):
        return ".mp3"
    if raw_bytes[4:8] == b"ftyp":
        return ".m4a"
    if raw_bytes[:4] == b"\x1a\x45\xdf\xa3":
        return ".webm"
    return None


class EphemeralSandboxManager:
    """Manages isolated temporary upload/report files with deterministic cleanup and TTL sweeps."""

    def __init__(self, runtime_dir: str | Path, ttl_seconds: float = 300.0):
        self.root = Path(runtime_dir).resolve()
        self.uploads_dir = self.root / "uploads"
        self.reports_dir = self.root / "reports"
        self.ttl_seconds = float(ttl_seconds)
        self.uploads_dir.mkdir(parents=True, exist_ok=True)
        self.reports_dir.mkdir(parents=True, exist_ok=True)

    def sweep_expired(self, now: float | None = None) -> int:
        """Remove temporary files older than ttl_seconds from the runtime sandbox."""
        cutoff = (now if now is not None else time.time()) - self.ttl_seconds
        removed = 0
        for sub in (self.uploads_dir, self.reports_dir):
            if not sub.is_dir():
                continue
            for item in sub.iterdir():
                if not item.is_file() or item.is_symlink():
                    continue
                try:
                    if item.stat().st_mtime <= cutoff:
                        item.unlink(missing_ok=True)
                        removed += 1
                except OSError:
                    continue
        return removed

    def allocate_temp_upload(self, suffix: str) -> Path:
        """Create a collision-free UUID file path strictly inside uploads_dir."""
        safe_ext = suffix.lower() if suffix.lower() in ALLOWED_AUDIO_EXTENSIONS else ".wav"
        name = f"upload_{uuid.uuid4().hex}{safe_ext}"
        return resolve_sandboxed_path(
            self.uploads_dir,
            name,
            single_segment=True,
            allowed_extensions=ALLOWED_AUDIO_EXTENSIONS,
        )


def decode_base64_audio_bytes(audio_b64: str, max_bytes: int) -> bytes:
    """Validate and decode base64 audio payload within strict size boundaries."""
    raw_b64 = audio_b64.split(",", 1)[-1].strip()
    if not raw_b64:
        raise UploadValidationError("Empty audio payload.", status_code=400)

    max_b64_len = math.ceil(max_bytes * 4 / 3) + 64
    if len(raw_b64) > max_b64_len:
        raise UploadValidationError(
            f"Uploaded audio exceeds maximum size limit ({max_bytes // (1024 * 1024)} MB).",
            status_code=413,
        )

    try:
        raw_bytes = base64.b64decode(raw_b64, validate=True)
    except Exception:
        try:
            raw_bytes = base64.b64decode(raw_b64)
        except Exception as exc:
            raise UploadValidationError("Invalid base64 audio payload.", status_code=400) from exc

    if not raw_bytes:
        raise UploadValidationError("Empty uploaded audio file.", status_code=400)
    if len(raw_bytes) > max_bytes:
        raise UploadValidationError(
            f"Uploaded audio exceeds maximum size limit ({max_bytes // (1024 * 1024)} MB).",
            status_code=413,
        )
    return raw_bytes


def _duration_limit_error(max_duration_sec: float) -> UploadValidationError:
    if abs(max_duration_sec - 60.0) < 0.01:
        msg = "Audio duration exceeds the 60-second maximum limit."
    else:
        msg = f"Audio duration exceeds the {max_duration_sec:.0f}-second maximum limit."
    return UploadValidationError(msg, status_code=400)


def check_pcm_duration_bytes(byte_count: int, sample_rate: int, max_duration_sec: float) -> None:
    """Reject oversized raw PCM16 payloads before decoding into float buffers."""
    if sample_rate <= 0 or byte_count <= 0:
        return
    est_seconds = float((byte_count // 2) / sample_rate)
    if est_seconds > max_duration_sec:
        raise _duration_limit_error(max_duration_sec)


def inspect_container_duration_seconds(file_path: Path) -> float | None:
    """Read container duration from headers (soundfile/ffprobe) without decoding PCM into RAM."""
    try:
        info = sf.info(str(file_path))
        if info.samplerate > 0 and info.frames > 0:
            return float(info.duration)
    except Exception:
        pass

    ffmpeg_bin = _find_ffmpeg_binary()
    if ffmpeg_bin:
        ffprobe_bin = str(Path(ffmpeg_bin).with_name("ffprobe.exe" if os.name == "nt" else "ffprobe"))
        if Path(ffprobe_bin).is_file():
            try:
                res = subprocess.run(
                    [
                        ffprobe_bin,
                        "-v",
                        "error",
                        "-show_entries",
                        "format=duration",
                        "-of",
                        "default=noprint_wrappers=1:nokey=1",
                        str(file_path),
                    ],
                    capture_output=True,
                    text=True,
                    timeout=5.0,
                    check=False,
                )
                if res.returncode == 0 and res.stdout.strip():
                    val = float(res.stdout.strip().splitlines()[0])
                    if math.isfinite(val) and val > 0:
                        return val
            except Exception:
                pass
    return None


def validate_and_decode_container(
    raw_bytes: bytes,
    claimed_filename: str | None,
    sandbox: EphemeralSandboxManager,
    max_duration_sec: float,
    target_sr: int = TARGET_SAMPLE_RATE,
) -> tuple[np.ndarray, int, str]:
    """Validate container magic bytes, inspect header duration, decode inside sandbox, and clean up."""
    detected_ext = sniff_audio_format(raw_bytes)
    if detected_ext is None:
        raise UploadValidationError(
            "Unsupported or corrupted audio format (expected WAV, MP3, FLAC, OGG, M4A, or WebM).",
            status_code=400,
        )

    sandbox.sweep_expired()
    safe_name = sanitize_filename(claimed_filename, fallback=f"upload{detected_ext}")
    temp_path = sandbox.allocate_temp_upload(detected_ext)
    try:
        temp_path.write_bytes(raw_bytes)
        header_duration = inspect_container_duration_seconds(temp_path)
        if header_duration is not None and header_duration > max_duration_sec:
            gc.collect()
            raise _duration_limit_error(max_duration_sec)
        try:
            audio, sr = load_audio(temp_path, target_sr=target_sr)
        except Exception as exc:
            raise UploadValidationError("Could not decode uploaded audio stream.", status_code=400) from exc
    finally:
        temp_path.unlink(missing_ok=True)

    if audio.size == 0 or not np.all(np.isfinite(audio)):
        del audio
        gc.collect()
        raise UploadValidationError("Uploaded audio contains no valid samples.", status_code=400)

    duration_sec = float(audio.size / sr)
    if duration_sec > max_duration_sec:
        del audio
        gc.collect()
        raise _duration_limit_error(max_duration_sec)

    return audio, sr, safe_name


class SlidingWindowRateLimiter:
    """Lightweight thread-safe per-client sliding-window rate limiter."""

    def __init__(self, window_seconds: float = 60.0, max_tracked_clients: int = 2048):
        self.window_seconds = float(window_seconds)
        self.max_tracked_clients = int(max_tracked_clients)
        self._lock = threading.Lock()
        self._hits: dict[tuple[str, str], deque[float]] = defaultdict(deque)

    def check(self, client_key: str, bucket: str, limit: int, now: float | None = None) -> tuple[bool, int]:
        """Record a request if below limit; returns (allowed, retry_after_seconds)."""
        ts = now if now is not None else time.monotonic()
        cutoff = ts - self.window_seconds
        key = (client_key or "unknown", bucket)

        with self._lock:
            if len(self._hits) > self.max_tracked_clients and key not in self._hits:
                self._prune_locked(cutoff)
            dq = self._hits[key]
            while dq and dq[0] <= cutoff:
                dq.popleft()
            if len(dq) >= limit:
                retry_after = max(1, math.ceil(self.window_seconds - (ts - dq[0])))
                return False, retry_after
            dq.append(ts)
            return True, 0

    def _prune_locked(self, cutoff: float) -> None:
        stale = [k for k, dq in self._hits.items() if not dq or dq[-1] <= cutoff]
        for k in stale:
            del self._hits[k]
        if len(self._hits) > self.max_tracked_clients:
            # Drop oldest keys if still bounded
            for k in list(self._hits.keys())[: len(self._hits) // 2]:
                del self._hits[k]


def mask_error_detail(message: str | None, fallback: str = "Request could not be processed.") -> str:
    """Strip local filesystem paths and stack trace fragments from client-visible error messages."""
    if not message:
        return fallback
    text = str(message).strip()
    if "Traceback" in text:
        return fallback
    text = _WINDOWS_PATH_RE.sub("[redacted-path]", text)
    text = _UNIX_PATH_RE.sub("[redacted-path]", text)
    text = _CONTROL_CHARS_RE.sub(" ", text).strip()
    return text[:240] if text else fallback
