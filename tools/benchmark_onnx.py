"""Standalone ONNX latency benchmark for the edge gateway (needs only numpy + onnxruntime).

Copy outputs/m2_edge/*.onnx and this file to the target, then:
    python3 benchmark_onnx.py tcn_int8.onnx mamba_int8.onnx --threads 1
"""
import argparse
import platform
import time

import numpy as np
import onnxruntime as ort


def bench(path, threads, runs, warmup):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(path, opts, providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0]
    shape = [1 if not isinstance(d, int) else d for d in inp.shape]
    x = np.random.default_rng(0).standard_normal(shape).astype(np.float32)
    for _ in range(warmup):
        sess.run(None, {inp.name: x})
    t = []
    for _ in range(runs):
        t0 = time.perf_counter()
        sess.run(None, {inp.name: x})
        t.append((time.perf_counter() - t0) * 1000.0)
    t = np.array(t)
    return np.median(t), np.percentile(t, 95), np.percentile(t, 99), t.max()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--runs", type=int, default=500)
    ap.add_argument("--warmup", type=int, default=50)
    a = ap.parse_args()
    print(f"host: {platform.machine()} {platform.platform()} | onnxruntime {ort.__version__} | threads {a.threads}")
    for m in a.models:
        p50, p95, p99, worst = bench(m, a.threads, a.runs, a.warmup)
        verdict = "PASS" if p99 < 15.0 else "FAIL"
        print(f"{m}: p50 {p50:.2f} ms | p95 {p95:.2f} ms | p99 {p99:.2f} ms | max {worst:.2f} ms | <15 ms target (p99): {verdict}")
