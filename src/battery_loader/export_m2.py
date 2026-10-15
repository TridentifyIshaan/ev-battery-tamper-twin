"""Model M2 edge export: ONNX FP32 and INT8 (Tier 2, vehicle edge gateway).

Exports a trained M2 sequence model (TCN or Mamba SSM) to ONNX with a fixed
window shape, quantizes it to INT8 with ONNX Runtime static QDQ quantization
calibrated on clean telemetry windows, and benchmarks FP32 vs INT8 accuracy
and latency.

The Mamba selective scan is a Python loop, so the exported graph unrolls it over
the fixed window length (512 steps x num_layers). That is valid ONNX and runs on
any ONNX runtime, but the graph is large; edge compilers that support the ONNX
`Scan` op or a native SSM kernel would produce a smaller graph.

Requires the optional packages `onnx` and `onnxruntime`.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import numpy as np

try:
    import torch
    import torch.nn as nn

    TORCH_AVAILABLE = True
except ImportError:  # pragma: no cover
    TORCH_AVAILABLE = False

INPUT_NAME = "telemetry"
OUTPUT_NAMES = ["soh", "residual", "sigma"]


def _require_onnx():
    try:
        import onnx  # noqa: F401
        import onnxruntime  # noqa: F401
    except ImportError as exc:  # pragma: no cover
        raise ImportError("ONNX export needs `pip install onnx onnxruntime`") from exc


if TORCH_AVAILABLE:

    class _ExportWrapper(nn.Module):
        """Flattens the (soh, residual, sigma) head output to three (B,) tensors."""

        def __init__(self, model: nn.Module):
            super().__init__()
            self.model = model

        def forward(self, x: torch.Tensor):
            soh, res, sig = self.model(x)[:3]
            return soh.reshape(-1), res.reshape(-1), sig.reshape(-1)


def export_onnx(model, path: str | Path, seq_len: int = 512, in_channels: int = 4,
                opset: int = 17) -> Path:
    """Export an M2 model to ONNX FP32 with a dynamic batch axis and fixed window length."""
    _require_onnx()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    model = model.to("cpu").eval()
    dummy = torch.zeros(1, seq_len, in_channels, dtype=torch.float32)
    with torch.no_grad():
        torch.onnx.export(
            _ExportWrapper(model), (dummy,), str(path),
            input_names=[INPUT_NAME], output_names=OUTPUT_NAMES,
            dynamic_axes={INPUT_NAME: {0: "batch"}, **{n: {0: "batch"} for n in OUTPUT_NAMES}},
            opset_version=opset, do_constant_folding=True, dynamo=False,
        )
    return path


class _WindowReader:
    """ONNX Runtime calibration reader over normalized windows (one window per call)."""

    def __init__(self, windows: np.ndarray):
        self._it = iter(np.asarray(windows, dtype=np.float32))

    def get_next(self):
        w = next(self._it, None)
        return None if w is None else {INPUT_NAME: w[None, ...]}

    def rewind(self):  # pragma: no cover - not used by quantize_static
        pass


def quantize_int8(fp32_path: str | Path, int8_path: str | Path,
                  calibration_windows: np.ndarray, per_channel: bool = True,
                  op_types: tuple = ("MatMul", "Gemm", "Conv")) -> Path:
    """Static INT8 QDQ quantization (int8 weights and activations) calibrated on clean windows.

    Only the weight-bearing ops are quantized. Quantizing element-wise Mul/Add as
    well would wrap every step of the unrolled Mamba scan in Q/DQ pairs, which is
    slow to calibrate, slower to run, and compounds rounding error through the
    recurrence; the scan therefore stays in FP32.
    """
    _require_onnx()
    from onnxruntime.quantization import (
        CalibrationMethod, QuantFormat, QuantType, quantize_static,
    )
    from onnxruntime.quantization.shape_inference import quant_pre_process

    fp32_path, int8_path = Path(fp32_path), Path(int8_path)
    prep = int8_path.with_suffix(".prep.onnx")
    quant_pre_process(str(fp32_path), str(prep), skip_symbolic_shape=True)
    quantize_static(
        str(prep), str(int8_path), _WindowReader(calibration_windows),
        quant_format=QuantFormat.QDQ, activation_type=QuantType.QInt8,
        weight_type=QuantType.QInt8, per_channel=per_channel,
        calibrate_method=CalibrationMethod.MinMax,
        op_types_to_quantize=list(op_types),
    )
    prep.unlink(missing_ok=True)
    return int8_path


def _session(path: str | Path, threads: int = 1):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


def run_onnx(path: str | Path, windows: np.ndarray, threads: int = 1) -> np.ndarray:
    """SOH predictions for each window (batch 1, as on the gateway)."""
    sess = _session(path, threads)
    return np.array([float(sess.run(["soh"], {INPUT_NAME: w[None].astype(np.float32)})[0][0])
                     for w in windows])


def benchmark_latency(path: str | Path, seq_len: int = 512, in_channels: int = 4,
                      n_runs: int = 200, n_warmup: int = 20, threads: int = 1) -> Dict[str, float]:
    """Single-window latency on this machine's CPU (milliseconds)."""
    sess = _session(path, threads)
    x = np.random.default_rng(0).standard_normal((1, seq_len, in_channels)).astype(np.float32)
    for _ in range(n_warmup):
        sess.run(None, {INPUT_NAME: x})
    times = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        sess.run(None, {INPUT_NAME: x})
        times.append((time.perf_counter() - t0) * 1000.0)
    t = np.array(times)
    return {"p50_ms": float(np.median(t)), "p95_ms": float(np.percentile(t, 95)),
            "mean_ms": float(t.mean())}


@dataclass
class ExportReport:
    name: str
    fp32_mb: float
    int8_mb: float
    fp32_vs_torch_max_abs: float      # export fidelity, SOH %
    int8_vs_fp32_mae: float           # quantization error, SOH %
    int8_vs_fp32_max_abs: float
    fp32_vs_truth_mae: float
    int8_vs_truth_mae: float
    fp32_latency: Dict[str, float]
    int8_latency: Dict[str, float]
    n_nodes_fp32: int


def export_and_evaluate(name: str, model, out_dir: str | Path, calibration_windows: np.ndarray,
                        eval_windows: np.ndarray, eval_soh: Optional[np.ndarray] = None,
                        seq_len: int = 512, threads: int = 1, n_runs: int = 200) -> ExportReport:
    """Export FP32 + INT8, then compare both against PyTorch and ground truth."""
    import onnx

    out_dir = Path(out_dir)
    fp32 = export_onnx(model, out_dir / f"{name}_fp32.onnx", seq_len=seq_len)
    int8 = quantize_int8(fp32, out_dir / f"{name}_int8.onnx", calibration_windows)

    model = model.to("cpu").eval()
    with torch.no_grad():
        torch_soh = model(torch.from_numpy(np.asarray(eval_windows, dtype=np.float32)))[0].reshape(-1).numpy()
    fp32_soh = run_onnx(fp32, eval_windows, threads)
    int8_soh = run_onnx(int8, eval_windows, threads)

    truth = np.asarray(eval_soh) if eval_soh is not None else None
    return ExportReport(
        name=name,
        fp32_mb=fp32.stat().st_size / 1e6,
        int8_mb=int8.stat().st_size / 1e6,
        fp32_vs_torch_max_abs=float(np.max(np.abs(fp32_soh - torch_soh))),
        int8_vs_fp32_mae=float(np.mean(np.abs(int8_soh - fp32_soh))),
        int8_vs_fp32_max_abs=float(np.max(np.abs(int8_soh - fp32_soh))),
        fp32_vs_truth_mae=float(np.mean(np.abs(fp32_soh - truth))) if truth is not None else float("nan"),
        int8_vs_truth_mae=float(np.mean(np.abs(int8_soh - truth))) if truth is not None else float("nan"),
        fp32_latency=benchmark_latency(fp32, seq_len, n_runs=n_runs, threads=threads),
        int8_latency=benchmark_latency(int8, seq_len, n_runs=n_runs, threads=threads),
        n_nodes_fp32=len(onnx.load(str(fp32)).graph.node),
    )


__all__ = [
    "export_onnx", "quantize_int8", "run_onnx", "benchmark_latency",
    "ExportReport", "export_and_evaluate",
]
