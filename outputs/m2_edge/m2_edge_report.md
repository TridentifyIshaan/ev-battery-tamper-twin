# Model M2 Edge Export (ONNX FP32 / INT8)

Host: arm64 / macOS-27.0.1-arm64-arm-64bit-Mach-O / 1 thread(s). Batch 1, window 512 x 4. INT8 = ONNX Runtime static QDQ, per-channel weights, MinMax calibration on 60 clean windows; evaluation on 100 held-out windows.

| Model | Weights | FP32 MB | INT8 MB | ONNX vs PyTorch max abs (%SOH) | INT8 vs FP32 MAE (%SOH) | INT8 vs FP32 max (%SOH) | FP32 MAE vs truth | INT8 MAE vs truth | FP32 p50 ms | INT8 p50 ms | INT8 p95 ms |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| tcn | synthetic calibration (Notebook 07 recipe) | 1.01 | 0.35 | 0.0000 | 0.0885 | 0.2025 | 0.21 | 0.24 | 5.62 | 2.92 | 3.00 |
| mamba | synthetic calibration (Notebook 07 recipe) | 4.24 | 4.78 | 0.0000 | 0.8182 | 2.4004 | 0.42 | 0.59 | 25.69 | 44.11 | 47.17 |

Latency is for this host CPU, not an automotive gateway. Run `tools/benchmark_onnx.py` on the target (e.g. Cortex-A53) for the <15 ms check.
