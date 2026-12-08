"""Layer 3 active challenge-response verification for VERITAS."""

from __future__ import annotations

import base64
import difflib
import io
import os
import secrets
import tempfile
import time
import uuid
from dataclasses import dataclass
from typing import Any

import numpy as np
import soundfile as sf

from ml.extract_features import TARGET_SAMPLE_RATE, resample_audio

_ADJECTIVES = ("amber", "silver", "crimson", "cobalt", "emerald", "velvet", "copper", "nordic")
_NOUNS = ("falcon", "harbor", "cedar", "beacon", "canyon", "horizon", "glacier", "lantern")
_NUMBERS = ("two", "four", "five", "seven", "nine", "eleven", "thirteen")


@dataclass
class ChallengeRecord:
    challenge_id: str
    phrase: str
    issued_at: float
    expires_at: float
    used: bool = False


def decode_audio_payload(
    audio_bytes: bytes | None = None,
    audio_b64: str | None = None,
    sample_rate: int = TARGET_SAMPLE_RATE,
) -> tuple[np.ndarray, int]:
    """Decode WAV or raw PCM16 bytes/base64 into mono 16kHz float32 audio."""
    raw = audio_bytes
    if raw is None and audio_b64:
        payload = audio_b64.split(",", 1)[-1].strip()
        raw = base64.b64decode(payload)
    if not raw:
        return np.zeros(0, dtype=np.float32), TARGET_SAMPLE_RATE

    # Check for WAV/RIFF or FLAC/OGG container header first
    if raw[:4] in (b"RIFF", b"fLaC", b"OggS"):
        audio, orig_sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=False)
        arr = np.asarray(audio, dtype=np.float32)
        if arr.ndim > 1:
            arr = np.mean(arr, axis=1, dtype=np.float32)
        if int(orig_sr) != TARGET_SAMPLE_RATE:
            arr = resample_audio(arr, orig_sr=int(orig_sr), target_sr=TARGET_SAMPLE_RATE)
        return np.ascontiguousarray(arr, dtype=np.float32), TARGET_SAMPLE_RATE

    # Fallback: treat raw bytes as 16-bit signed little-endian PCM
    usable_len = len(raw) - (len(raw) % 2)
    pcm = np.frombuffer(raw[:usable_len], dtype=np.int16).astype(np.float32) / 32768.0
    if int(sample_rate) != TARGET_SAMPLE_RATE:
        pcm = resample_audio(pcm, orig_sr=int(sample_rate), target_sr=TARGET_SAMPLE_RATE)
    return np.ascontiguousarray(pcm, dtype=np.float32), TARGET_SAMPLE_RATE


class ChallengeManager:
    """Issues time-bounded spoken challenges and verifies submitted audio responses."""

    def __init__(self, default_ttl_seconds: int = 120):
        self.default_ttl_seconds = int(default_ttl_seconds)
        self._challenges: dict[str, ChallengeRecord] = {}

    @property
    def active_count(self) -> int:
        now = time.time()
        return sum(1 for rec in self._challenges.values() if not rec.used and rec.expires_at > now)

    def issue_challenge(self, ttl_seconds: int | None = None) -> dict[str, Any]:
        """Create and store a random spoken challenge phrase with expiration."""
        ttl = int(ttl_seconds or self.default_ttl_seconds)
        now = time.time()
        challenge_id = uuid.uuid4().hex[:12]
        phrase = " ".join(
            [
                secrets.choice(_ADJECTIVES),
                secrets.choice(_NOUNS),
                secrets.choice(_NUMBERS),
                secrets.choice(_NUMBERS),
            ]
        )
        record = ChallengeRecord(
            challenge_id=challenge_id,
            phrase=phrase,
            issued_at=now,
            expires_at=now + ttl,
        )
        self._challenges[challenge_id] = record
        return {
            "challenge_id": record.challenge_id,
            "phrase": record.phrase,
            "issued_at": record.issued_at,
            "expires_at": record.expires_at,
            "ttl_seconds": ttl,
        }

    def _try_local_asr(self, audio: np.ndarray, sample_rate: int) -> tuple[str | None, str]:
        """Attempt local speech-to-text if an optional ASR backend is installed."""
        if audio.size < int(0.4 * sample_rate):
            return None, "audio_too_short"

        # 1. Try faster-whisper if installed and locally cached
        try:
            from faster_whisper import WhisperModel  # type: ignore

            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                tmp_path = tmp.name
            try:
                sf.write(tmp_path, audio, sample_rate, subtype="PCM_16")
                model = WhisperModel("tiny.en", device="cpu", compute_type="int8", local_files_only=True)
                segments, _ = model.transcribe(tmp_path, beam_size=1)
                text = " ".join(seg.text.strip() for seg in segments).strip()
                if text:
                    return text, "faster_whisper"
            finally:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
        except Exception:
            pass

        # 2. Try openai-whisper if installed
        try:
            import whisper  # type: ignore

            model = whisper.load_model("tiny.en", device="cpu")
            res = model.transcribe(audio.astype(np.float32), fp16=False)
            text = str(res.get("text", "")).strip()
            if text:
                return text, "openai_whisper"
        except Exception:
            pass

        return None, "acoustic_cadence_fallback"

    def _evaluate_acoustic_cadence(self, audio: np.ndarray, sample_rate: int, expected_phrase: str) -> tuple[bool, float, str]:
        """Deterministic non-ASR fallback validating speech duration, energy, and syllable bursts."""
        duration_sec = audio.size / max(sample_rate, 1)
        rms = float(np.sqrt(np.mean(audio ** 2))) if audio.size > 0 else 0.0
        peak = float(np.max(np.abs(audio))) if audio.size > 0 else 0.0

        if duration_sec < 0.5 or rms < 0.005 or peak < 0.02:
            return False, 0.1, "insufficient_speech_energy"

        # Estimate active speech bursts (25 ms frames, 10 ms hop)
        frame_len = int(round(0.025 * sample_rate))
        hop_len = int(round(0.010 * sample_rate))
        if audio.size < frame_len:
            return False, 0.15, "audio_too_short"

        n_frames = 1 + (audio.size - frame_len) // hop_len
        strides = (audio.strides[0] * hop_len, audio.strides[0])
        frames = np.lib.stride_tricks.as_strided(audio, shape=(n_frames, frame_len), strides=strides)
        frame_rms = np.sqrt(np.mean(frames ** 2, axis=1))
        active_thresh = max(0.008, float(np.max(frame_rms)) * 0.22)
        active_ratio = float(np.mean(frame_rms >= active_thresh))

        # Count energy modulation peaks as spoken syllable/word proxy
        kernel = np.hanning(9)
        kernel /= np.sum(kernel)
        env = np.convolve(frame_rms, kernel, mode="same")
        peak_thresh = float(np.mean(env)) * 0.85
        bursts = int(
            np.sum((env[1:-1] > env[:-2]) & (env[1:-1] >= env[2:]) & (env[1:-1] > peak_thresh))
        )
        expected_words = max(1, len(expected_phrase.split()))
        cadence_match = 1.0 - min(1.0, abs(bursts - expected_words) / max(expected_words + 2, 4))

        confidence = float(np.clip(0.45 * min(1.0, active_ratio / 0.35) + 0.55 * cadence_match, 0.0, 0.92))
        verified = bool(active_ratio >= 0.20 and bursts >= max(2, expected_words // 2) and confidence >= 0.55)
        note = "asr_unavailable_acoustic_cadence_verified" if verified else "asr_unavailable_cadence_mismatch"
        return verified, confidence, note

    def verify_challenge(
        self,
        challenge_id: str,
        audio_bytes: bytes | None = None,
        audio_b64: str | None = None,
        sample_rate: int = TARGET_SAMPLE_RATE,
        transcript_hint: str | None = None,
    ) -> dict[str, Any]:
        """Validate submitted response against an issued challenge."""
        record = self._challenges.get(challenge_id)
        if record is None:
            return {
                "challenge_id": challenge_id,
                "verified": False,
                "confidence": 0.0,
                "notes": "challenge_not_found",
                "phrase": None,
                "backend": "none",
            }

        now = time.time()
        if record.used:
            return {
                "challenge_id": challenge_id,
                "verified": False,
                "confidence": 0.0,
                "notes": "challenge_already_used",
                "phrase": record.phrase,
                "backend": "none",
            }
        if now > record.expires_at:
            return {
                "challenge_id": challenge_id,
                "verified": False,
                "confidence": 0.0,
                "notes": "challenge_expired",
                "phrase": record.phrase,
                "backend": "none",
            }

        audio, sr = decode_audio_payload(audio_bytes=audio_bytes, audio_b64=audio_b64, sample_rate=sample_rate)
        if audio.size == 0:
            return {
                "challenge_id": challenge_id,
                "verified": False,
                "confidence": 0.0,
                "notes": "empty_audio_payload",
                "phrase": record.phrase,
                "backend": "none",
            }

        transcript = transcript_hint.strip() if transcript_hint else None
        backend = "transcript_hint" if transcript else "acoustic_cadence_fallback"
        if transcript is None:
            transcript, backend = self._try_local_asr(audio, sr)

        if transcript:
            expected_norm = " ".join(record.phrase.lower().split())
            got_norm = " ".join(transcript.lower().split())
            seq_ratio = difflib.SequenceMatcher(None, expected_norm, got_norm).ratio()
            expected_words = set(expected_norm.split())
            got_words = set(got_norm.split())
            word_overlap = len(expected_words & got_words) / max(len(expected_words), 1)
            confidence = float(np.clip(0.5 * seq_ratio + 0.5 * word_overlap, 0.0, 1.0))
            verified = confidence >= 0.65
            notes = "phrase_matched" if verified else "phrase_mismatch"
        else:
            verified, confidence, notes = self._evaluate_acoustic_cadence(audio, sr, record.phrase)

        record.used = True
        return {
            "challenge_id": challenge_id,
            "phrase": record.phrase,
            "verified": verified,
            "confidence": round(confidence, 4),
            "transcript": transcript,
            "notes": notes,
            "backend": backend,
        }
