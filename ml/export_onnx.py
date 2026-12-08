"""ONNX FP32 export, INT8 dynamic quantization, and CPU latency/parity benchmarking."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quant_pre_process, quantize_dynamic

from ml.model import LCNNResNet

DEFAULT_ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"
DEFAULT_CHECKPOINT_PATH = DEFAULT_ARTIFACTS_DIR / "veritas_lcnn_resnet.pt"
DEFAULT_ONNX_FP32_PATH = DEFAULT_ARTIFACTS_DIR / "veritas_model.onnx"
DEFAULT_ONNX_INT8_PATH = DEFAULT_ARTIFACTS_DIR / "veritas_model_int8.onnx"


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=-1, keepdims=True)


def export_checkpoint_to_onnx(
    checkpoint_path: str | Path = DEFAULT_CHECKPOINT_PATH,
    onnx_fp32_path: str | Path = DEFAULT_ONNX_FP32_PATH,
    onnx_int8_path: str | Path = DEFAULT_ONNX_INT8_PATH,
    time_frames: int = 198,
    feature_dim: int = 60,
) -> dict[str, Any]:
    """Export a saved PyTorch LCNNResNet checkpoint to FP32 ONNX and INT8 quantized ONNX."""
    ckpt_path = Path(checkpoint_path)
    fp32_path = Path(onnx_fp32_path)
    int8_path = Path(onnx_int8_path)
    fp32_path.parent.mkdir(parents=True, exist_ok=True)
    int8_path.parent.mkdir(parents=True, exist_ok=True)

    checkpoint = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    ckpt_feature_dim = int(checkpoint.get("feature_dim", feature_dim))
    ckpt_time_frames = int(checkpoint.get("time_frames", time_frames))

    model = LCNNResNet(feature_dim=ckpt_feature_dim, num_classes=2)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    dummy_input = torch.randn(1, 1, ckpt_time_frames, ckpt_feature_dim, dtype=torch.float32)

    export_kwargs: dict[str, Any] = {
        "export_params": True,
        "opset_version": 17,
        "do_constant_folding": True,
        "input_names": ["features"],
        "output_names": ["logits"],
        "dynamic_axes": {
            "features": {0: "batch_size", 2: "time_frames"},
            "logits": {0: "batch_size"},
        },
    }
    try:
        torch.onnx.export(model, dummy_input, str(fp32_path), dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(model, dummy_input, str(fp32_path), **export_kwargs)

    # Pre-process graph (shape inference + symbolic simplification) before INT8 quantization.
    preprocessed_path = int8_path.with_suffix(".pre.onnx")
    quant_input_path = fp32_path
    try:
        quant_pre_process(str(fp32_path), str(preprocessed_path))
        quant_input_path = preprocessed_path
    except Exception:
        quant_input_path = fp32_path

    # Quantize MatMul/Gemm linear weights to INT8 (avoids slow ConvInteger CPU kernels).
    try:
        quantize_dynamic(
            model_input=str(quant_input_path),
            model_output=str(int8_path),
            weight_type=QuantType.QInt8,
            op_types_to_quantize=["MatMul", "Gemm"],
        )
    finally:
        if preprocessed_path.exists():
            preprocessed_path.unlink()

    return {
        "checkpoint_path": str(ckpt_path),
        "onnx_fp32_path": str(fp32_path),
        "onnx_int8_path": str(int8_path),
        "time_frames": ckpt_time_frames,
        "feature_dim": ckpt_feature_dim,
    }


def benchmark_onnx_models(
    onnx_fp32_path: str | Path = DEFAULT_ONNX_FP32_PATH,
    onnx_int8_path: str | Path = DEFAULT_ONNX_INT8_PATH,
    time_frames: int = 198,
    feature_dim: int = 60,
    num_runs: int = 50,
) -> dict[str, Any]:
    """Benchmark FP32 vs INT8 ONNX models on CPU over num_runs single-window inputs."""
    sess_opts = ort.SessionOptions()
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    fp32_sess = ort.InferenceSession(str(onnx_fp32_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])
    int8_sess = ort.InferenceSession(str(onnx_int8_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])

    fp32_input_name = fp32_sess.get_inputs()[0].name
    int8_input_name = int8_sess.get_inputs()[0].name

    rng = np.random.default_rng(123)
    samples = [rng.standard_normal((1, 1, time_frames, feature_dim)).astype(np.float32) for _ in range(num_runs)]

    # Warmup
    for _ in range(3):
        fp32_sess.run(None, {fp32_input_name: samples[0]})
        int8_sess.run(None, {int8_input_name: samples[0]})

    fp32_latencies: list[float] = []
    int8_latencies: list[float] = []
    max_logit_diffs: list[float] = []
    max_prob_diffs: list[float] = []
    label_matches = 0

    for x in samples:
        t0 = time.perf_counter()
        out_fp32 = fp32_sess.run(None, {fp32_input_name: x})[0]
        fp32_latencies.append((time.perf_counter() - t0) * 1000.0)

        t1 = time.perf_counter()
        out_int8 = int8_sess.run(None, {int8_input_name: x})[0]
        int8_latencies.append((time.perf_counter() - t1) * 1000.0)

        prob_fp32 = _softmax(out_fp32)
        prob_int8 = _softmax(out_int8)
        max_logit_diffs.append(float(np.max(np.abs(out_fp32 - out_int8))))
        max_prob_diffs.append(float(np.max(np.abs(prob_fp32 - prob_int8))))
        if int(np.argmax(prob_fp32, axis=-1)[0]) == int(np.argmax(prob_int8, axis=-1)[0]):
            label_matches += 1

    fp32_avg_ms = float(np.mean(fp32_latencies))
    int8_avg_ms = float(np.mean(int8_latencies))
    fp32_size_kb = Path(onnx_fp32_path).stat().st_size / 1024.0
    int8_size_kb = Path(onnx_int8_path).stat().st_size / 1024.0
    max_logit_diff = float(np.max(max_logit_diffs))
    max_prob_diff = float(np.max(max_prob_diffs))
    agreement_pct = 100.0 * label_matches / num_runs

    return {
        "num_runs": num_runs,
        "fp32_avg_ms": fp32_avg_ms,
        "int8_avg_ms": int8_avg_ms,
        "fp32_size_kb": fp32_size_kb,
        "int8_size_kb": int8_size_kb,
        "max_logit_diff": max_logit_diff,
        "max_prob_diff": max_prob_diff,
        "agreement_pct": agreement_pct,
    }


def export_and_benchmark(
    checkpoint_path: str | Path = DEFAULT_CHECKPOINT_PATH,
    onnx_fp32_path: str | Path = DEFAULT_ONNX_FP32_PATH,
    onnx_int8_path: str | Path = DEFAULT_ONNX_INT8_PATH,
    num_runs: int = 50,
) -> dict[str, Any]:
    """Export checkpoint to FP32 + INT8 ONNX and print CPU benchmark + parity report."""
    export_info = export_checkpoint_to_onnx(
        checkpoint_path=checkpoint_path,
        onnx_fp32_path=onnx_fp32_path,
        onnx_int8_path=onnx_int8_path,
    )
    bench = benchmark_onnx_models(
        onnx_fp32_path=export_info["onnx_fp32_path"],
        onnx_int8_path=export_info["onnx_int8_path"],
        time_frames=export_info["time_frames"],
        feature_dim=export_info["feature_dim"],
        num_runs=num_runs,
    )
    report = {**export_info, **bench}

    print("\n--- ONNX Export & CPU Benchmark ---")
    print(f"FP32 ONNX:         {report['onnx_fp32_path']} ({report['fp32_size_kb']:.1f} KB)")
    print(f"INT8 ONNX:         {report['onnx_int8_path']} ({report['int8_size_kb']:.1f} KB)")
    print(f"FP32 Avg Latency:  {report['fp32_avg_ms']:.3f} ms ({report['num_runs']} runs)")
    print(f"INT8 Avg Latency:  {report['int8_avg_ms']:.3f} ms ({report['num_runs']} runs)")
    print(f"Max Logit Diff:    {report['max_logit_diff']:.5f}")
    print(f"Max Prob Diff:     {report['max_prob_diff']:.5f}")
    print(f"Label Agreement:   {report['agreement_pct']:.1f}%")
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export LCNN-ResNet checkpoint to FP32 & INT8 ONNX")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT_PATH)
    parser.add_argument("--onnx-fp32", type=Path, default=DEFAULT_ONNX_FP32_PATH)
    parser.add_argument("--onnx-int8", type=Path, default=DEFAULT_ONNX_INT8_PATH)
    parser.add_argument("--runs", type=int, default=50)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    export_and_benchmark(
        checkpoint_path=args.checkpoint,
        onnx_fp32_path=args.onnx_fp32,
        onnx_int8_path=args.onnx_int8,
        num_runs=args.runs,
    )
