"""Local CPU inference wrapper for VERITAS voice authenticity detection."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import onnxruntime as ort

from ml.extract_features import (
    DEFAULT_NUM_CEPS,
    DEFAULT_WINDOW_SEC,
    TARGET_SAMPLE_RATE,
    apply_telephony_bandpass,
    extract_cqcc,
    extract_lfcc,
    extract_phase_mgd,
    resample_audio,
    stack_window_features,
)

DEFAULT_ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"
DEFAULT_INT8_MODEL = DEFAULT_ARTIFACTS_DIR / "veritas_model_int8.onnx"
DEFAULT_FP32_MODEL = DEFAULT_ARTIFACTS_DIR / "veritas_model.onnx"
DEFAULT_CALIBRATION_PATH = DEFAULT_ARTIFACTS_DIR / "calibration.json"

SILENCE_RMS_THRESHOLD = 0.008  # -42 dBFS active speech gate (Section 5)
DEFAULT_TEMPERATURE = 1.25     # Fallback temperature when calibration.json is not used
DEFAULT_THRESHOLD = 0.50


def load_calibration_config(calibration_path: str | Path = DEFAULT_CALIBRATION_PATH) -> dict[str, Any]:
    """Load and validate calibration.json (temperature and calibrated_threshold)."""
    cal_path = Path(calibration_path)
    if not cal_path.is_file():
        raise FileNotFoundError(f"Required calibration artifact not found: {cal_path}")

    try:
        payload = json.loads(cal_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(f"Failed to parse calibration artifact {cal_path}: {exc}") from exc

    if not isinstance(payload, dict):
        raise ValueError(f"Invalid calibration artifact format in {cal_path}: expected JSON object")

    try:
        temperature = float(payload["temperature"])
        calibrated_threshold = float(payload["calibrated_threshold"])
    except KeyError as exc:
        raise ValueError(f"Missing required key {exc} in calibration artifact {cal_path}") from exc
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid numeric calibration values in {cal_path}: {exc}") from exc

    if not np.isfinite(temperature) or temperature <= 0.0:
        raise ValueError(f"Invalid calibration temperature {temperature} in {cal_path}")
    if not np.isfinite(calibrated_threshold) or not (0.0 < calibrated_threshold < 1.0):
        raise ValueError(f"Invalid calibrated_threshold {calibrated_threshold} in {cal_path}")

    return {
        **payload,
        "temperature": temperature,
        "calibrated_threshold": calibrated_threshold,
        "calibration_path": str(cal_path),
    }


def _sigmoid_neg_llr(llr: float) -> float:
    """Convert LLR = (z_real - z_spoof) / T to P_spoof = 1 / (1 + exp(LLR))."""
    clipped = float(np.clip(llr, -50.0, 50.0))
    return float(1.0 / (1.0 + np.exp(clipped)))


class VeritasDetector:
    """Real-time single-window voice spoofing detector using INT8 ONNX Runtime."""

    def __init__(
        self,
        int8_model_path: str | Path = DEFAULT_INT8_MODEL,
        fp32_model_path: str | Path = DEFAULT_FP32_MODEL,
        calibration_path: str | Path | None = DEFAULT_CALIBRATION_PATH,
        threshold: float | None = None,
        temperature: float | None = None,
        silence_rms_threshold: float = SILENCE_RMS_THRESHOLD,
        num_threads: int = 0,
        require_int8: bool = False,
        require_calibration: bool = False,
    ):
        self.calibration_info: dict[str, Any] = {}
        self.calibration_loaded = False
        self.calibration_path = Path(calibration_path) if calibration_path is not None else None

        loaded_cal: dict[str, Any] | None = None
        if self.calibration_path is not None:
            if require_calibration:
                loaded_cal = load_calibration_config(self.calibration_path)
            elif self.calibration_path.is_file():
                try:
                    loaded_cal = load_calibration_config(self.calibration_path)
                except Exception:
                    loaded_cal = None

        if loaded_cal is not None:
            self.calibration_info = loaded_cal
            self.calibration_loaded = True

        resolved_threshold = (
            float(threshold)
            if threshold is not None
            else (loaded_cal["calibrated_threshold"] if loaded_cal is not None else DEFAULT_THRESHOLD)
        )
        resolved_temperature = (
            float(temperature)
            if temperature is not None
            else (loaded_cal["temperature"] if loaded_cal is not None else DEFAULT_TEMPERATURE)
        )

        self.threshold = float(resolved_threshold)
        self.temperature = max(1e-3, float(resolved_temperature))
        self.silence_rms_threshold = float(silence_rms_threshold)
        self.int8_model_path = Path(int8_model_path)
        self.fp32_model_path = Path(fp32_model_path)
        self.session: ort.InferenceSession | None = None
        self.input_name: str | None = None
        self.backend: str = "heuristic"

        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if num_threads > 0:
            sess_opts.intra_op_num_threads = num_threads

        if require_int8:
            if not self.int8_model_path.is_file():
                raise FileNotFoundError(
                    f"Required production INT8 ONNX model not found: {self.int8_model_path}"
                )
            try:
                self.session = ort.InferenceSession(
                    str(self.int8_model_path),
                    sess_options=sess_opts,
                    providers=["CPUExecutionProvider"],
                )
                self.input_name = self.session.get_inputs()[0].name
                self.backend = "onnx_int8"
            except Exception as exc:
                raise RuntimeError(
                    f"Failed to load production INT8 ONNX model {self.int8_model_path}: {exc}"
                ) from exc
        else:
            for backend_name, path in (("onnx_int8", self.int8_model_path), ("onnx_fp32", self.fp32_model_path)):
                if path.is_file():
                    try:
                        self.session = ort.InferenceSession(
                            str(path),
                            sess_options=sess_opts,
                            providers=["CPUExecutionProvider"],
                        )
                        self.input_name = self.session.get_inputs()[0].name
                        self.backend = backend_name
                        break
                    except Exception:
                        self.session = None

    def _prepare_window(
        self,
        audio_chunk: np.ndarray | list[float],
        sample_rate: int,
        telephony: bool,
    ) -> np.ndarray:
        """Convert audio chunk to mono 16kHz float32, optionally bandpass-filtered, padded/cropped to 2.0s."""
        arr = np.asarray(audio_chunk, dtype=np.float32)
        if arr.ndim > 1:
            arr = np.mean(arr, axis=1, dtype=np.float32)
        if sample_rate != TARGET_SAMPLE_RATE:
            arr = resample_audio(arr, orig_sr=sample_rate, target_sr=TARGET_SAMPLE_RATE)
        if telephony:
            arr = apply_telephony_bandpass(arr, sample_rate=TARGET_SAMPLE_RATE)

        target_len = int(round(DEFAULT_WINDOW_SEC * TARGET_SAMPLE_RATE))
        if arr.shape[0] < target_len:
            arr = np.pad(arr, (0, target_len - arr.shape[0]), mode="constant")
        elif arr.shape[0] > target_len:
            arr = arr[:target_len]
        return np.ascontiguousarray(arr, dtype=np.float32)

    def _heuristic_llr(self, lfcc_feat: np.ndarray, phase_feat: np.ndarray) -> float:
        """Fallback acoustic/phase LLR estimate when ONNX weights are unavailable."""
        mgd_temporal_std = float(np.mean(np.std(phase_feat, axis=0)))
        lfcc_delta_std = float(np.mean(np.std(np.diff(lfcc_feat, axis=0), axis=0))) if lfcc_feat.shape[0] > 1 else 0.0
        mobility = mgd_temporal_std + 0.5 * lfcc_delta_std
        # Positive LLR favors bonafide; negative LLR favors synthetic
        return float(((mobility - 1.5) * 1.8) / self.temperature)

    def predict_window(
        self,
        audio_chunk: np.ndarray | list[float],
        sample_rate: int = TARGET_SAMPLE_RATE,
        telephony: bool = False,
        return_features: bool = False,
    ) -> dict[str, Any]:
        """Score a single audio window with RMS silence gate and temperature-scaled LLR."""
        t_start = time.perf_counter()
        window = self._prepare_window(audio_chunk, sample_rate=sample_rate, telephony=telephony)
        rms = float(np.sqrt(np.mean(window ** 2))) if window.size > 0 else 0.0

        # Silence / low-energy frame gate (Section 5: RMS >= 0.008 / -42 dBFS)
        if rms < self.silence_rms_threshold:
            total_ms = (time.perf_counter() - t_start) * 1000.0
            silence_res: dict[str, Any] = {
                "risk_score": 0.0,
                "llr": 0.0,
                "temperature": self.temperature,
                "rms": round(rms, 6),
                "is_silence": True,
                "label": "silence",
                "inference_ms": total_ms,
                "feature_ms": 0.0,
                "model_ms": 0.0,
                "backend": self.backend,
            }
            if return_features:
                silence_res["_window"] = window
                silence_res["_stacked"] = None
            return silence_res

        t_feat0 = time.perf_counter()
        lfcc_feat = extract_lfcc(window, sample_rate=TARGET_SAMPLE_RATE, num_ceps=DEFAULT_NUM_CEPS)
        cqcc_feat = extract_cqcc(window, sample_rate=TARGET_SAMPLE_RATE, num_ceps=DEFAULT_NUM_CEPS)
        phase_feat = extract_phase_mgd(window, sample_rate=TARGET_SAMPLE_RATE, num_ceps=DEFAULT_NUM_CEPS)
        stacked = stack_window_features(lfcc_feat, cqcc_feat, phase_feat)
        feature_ms = (time.perf_counter() - t_feat0) * 1000.0

        t_model0 = time.perf_counter()
        if self.session is not None and self.input_name is not None:
            model_input = stacked[np.newaxis, np.newaxis, :, :].astype(np.float32, copy=False)
            logits = self.session.run(None, {self.input_name: model_input})[0]
            z_real = float(logits[0, 0])
            z_spoof = float(logits[0, 1])
            llr = (z_real - z_spoof) / self.temperature
        else:
            llr = self._heuristic_llr(lfcc_feat, phase_feat)

        risk_score = _sigmoid_neg_llr(llr)
        model_ms = (time.perf_counter() - t_model0) * 1000.0
        total_ms = (time.perf_counter() - t_start) * 1000.0

        label = "synthetic" if risk_score >= self.threshold else "genuine"
        result: dict[str, Any] = {
            "risk_score": risk_score,
            "llr": round(llr, 4),
            "temperature": self.temperature,
            "rms": round(rms, 6),
            "is_silence": False,
            "label": label,
            "inference_ms": total_ms,
            "feature_ms": feature_ms,
            "model_ms": model_ms,
            "backend": self.backend,
        }
        if return_features:
            result["_window"] = window
            result["_stacked"] = stacked
        return result


def run_latency_benchmark(num_runs: int = 50) -> None:
    """Benchmark VeritasDetector.predict_window on CPU and check sample clips."""
    from ml.extract_features import load_audio

    detector = VeritasDetector()
    print(f"VeritasDetector backend: {detector.backend} (T={detector.temperature})")

    project_root = Path(__file__).resolve().parent.parent
    samples = [
        ("human_like", project_root / "samples" / "sample_human_like.wav"),
        ("synthetic_like", project_root / "samples" / "sample_synthetic_like.wav"),
    ]
    for name, path in samples:
        if path.is_file():
            audio, sr = load_audio(path, target_sr=TARGET_SAMPLE_RATE)
            res = detector.predict_window(audio[: TARGET_SAMPLE_RATE * 2], sample_rate=sr)
            print(
                f"Sample [{name}]: label={res['label']} | P_spoof={res['risk_score']:.4f} | "
                f"LLR={res['llr']:+.4f} | total={res['inference_ms']:.2f} ms "
                f"(feat={res['feature_ms']:.2f} ms, model={res['model_ms']:.2f} ms)"
            )

    rng = np.random.default_rng(99)
    dummy_window = rng.standard_normal(TARGET_SAMPLE_RATE * 2).astype(np.float32) * 0.1
    detector.predict_window(dummy_window)

    total_times: list[float] = []
    model_times: list[float] = []
    for _ in range(num_runs):
        res = detector.predict_window(dummy_window)
        total_times.append(res["inference_ms"])
        model_times.append(res["model_ms"])

    print(
        f"CPU Benchmark ({num_runs} windows): "
        f"avg_total={np.mean(total_times):.2f} ms | "
        f"avg_model={np.mean(model_times):.2f} ms | "
        f"p95_total={np.percentile(total_times, 95):.2f} ms"
    )


if __name__ == "__main__":
    run_latency_benchmark()
