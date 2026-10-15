"""P2: export Model M2 (TCN + Mamba SSM) to ONNX FP32 / INT8 and benchmark both.

    .venv/bin/python tools/export_m2_int8.py                       # calibrate on synthetic windows
    .venv/bin/python tools/export_m2_int8.py --mamba-ckpt outputs/m2_phase2/mambassm/best_model.pt \
                                             --tcn-ckpt   outputs/m2_phase2/tcn/best_model.pt

Without checkpoints the models are calibrated exactly as in Notebook 07 (80 Adam
steps on 60 clean synthetic windows, seeded) so the FP32-vs-INT8 comparison is made
on a model that produces meaningful SOH values. Real deployment numbers need the
trained Notebook 05 checkpoints and real held-out windows.

Writes outputs/m2_edge/{tcn,mamba}_{fp32,int8}.onnx and m2_edge_report.{md,json}.
"""
import argparse
import json
import platform
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from battery_loader import ChannelNormalizer, MambaSSM, TemporalConvNet  # noqa: E402
from battery_loader.export_m2 import export_and_evaluate  # noqa: E402

SEED = 42
WIN_LEN = 512


def generate_window(rng, soh):
    """Notebook 07 NMC clean-window generator."""
    t = np.linspace(0, WIN_LEN, WIN_LEN)
    dt = np.full(WIN_LEN, 1.0)
    i = np.where(np.sin(0.02 * t) > 0, -2.5, 0.0) + rng.normal(0, 0.05, WIN_LEN)
    coulomb_ah = np.cumsum(i * dt) / 3600.0
    r_aged = 0.0125 * (1.0 + (1.0 - soh / 100.0))
    v = 3.9 - 0.4 * (1.0 - soh / 100.0) + 0.4 * coulomb_ah - r_aged * np.abs(i) + 0.005 * np.sin(0.01 * t)
    temp = rng.uniform(22, 28) + np.cumsum(i ** 2 * r_aged * dt) / 48.2
    return np.column_stack([v, i, temp, dt]).astype(np.float32)


def calibrate(model, x, y, steps=80, lr=0.005):
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    xt, yt = torch.from_numpy(x), torch.from_numpy(y)
    for _ in range(steps):
        opt.zero_grad()
        p = model(xt)[0].squeeze()
        torch.nn.functional.mse_loss(p, yt).backward()
        opt.step()
    return model.eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mamba-ckpt", type=Path)
    ap.add_argument("--tcn-ckpt", type=Path)
    ap.add_argument("--out", type=Path, default=ROOT / "outputs" / "m2_edge")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--runs", type=int, default=200)
    args = ap.parse_args()

    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    soh = rng.uniform(72, 98, 220).astype(np.float32)
    raw = np.stack([generate_window(rng, s) for s in soh])
    norm = ChannelNormalizer().fit_from_matrix(np.vstack(raw[:120]))
    x = np.stack([norm.transform(w) for w in raw]).astype(np.float32)
    x_train, y_train = x[:60], soh[:60]
    x_calib = x[60:120]            # INT8 calibration windows (clean, unseen in training)
    x_eval, y_eval = x[120:], soh[120:]

    models = {
        "tcn": (TemporalConvNet(in_channels=4, num_channels=(32, 64, 64, 128, 128), kernel_size=3,
                                dropout=0.1, head_hidden=64), args.tcn_ckpt),
        "mamba": (MambaSSM(in_channels=4, d_model=64, d_state=16, num_layers=3, dropout=0.1,
                           head_hidden=64), args.mamba_ckpt),
    }
    reports = []
    for name, (model, ckpt) in models.items():
        if ckpt is not None:
            model.load_state_dict(torch.load(ckpt, map_location="cpu"))
            source = f"checkpoint {ckpt}"
        else:
            calibrate(model, x_train, y_train)
            source = "synthetic calibration (Notebook 07 recipe)"
        print(f"[{name}] weights: {source}")
        rep = export_and_evaluate(name, model.eval(), args.out, x_calib, x_eval, y_eval,
                                  threads=args.threads, n_runs=args.runs)
        reports.append((rep, source))
        print(f"[{name}] FP32 {rep.fp32_mb:.2f} MB -> INT8 {rep.int8_mb:.2f} MB | "
              f"INT8-vs-FP32 MAE {rep.int8_vs_fp32_mae:.3f} % SOH | "
              f"p50 {rep.fp32_latency['p50_ms']:.2f} -> {rep.int8_latency['p50_ms']:.2f} ms")

    host = f"{platform.machine()} / {platform.platform()} / {args.threads} thread(s)"
    (args.out / "m2_edge_report.json").write_text(json.dumps(
        {"host": host, "models": [{**asdict(r), "weights": s} for r, s in reports]}, indent=2))
    lines = [
        "# Model M2 Edge Export (ONNX FP32 / INT8)", "",
        f"Host: {host}. Batch 1, window 512 x 4. INT8 = ONNX Runtime static QDQ, per-channel weights, "
        f"MinMax calibration on 60 clean windows; evaluation on {len(x_eval)} held-out windows.", "",
        "| Model | Weights | FP32 MB | INT8 MB | ONNX vs PyTorch max abs (%SOH) | INT8 vs FP32 MAE (%SOH) | INT8 vs FP32 max (%SOH) | FP32 MAE vs truth | INT8 MAE vs truth | FP32 p50 ms | INT8 p50 ms | INT8 p95 ms |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r, s in reports:
        lines.append(
            f"| {r.name} | {s} | {r.fp32_mb:.2f} | {r.int8_mb:.2f} | {r.fp32_vs_torch_max_abs:.4f} | "
            f"{r.int8_vs_fp32_mae:.4f} | {r.int8_vs_fp32_max_abs:.4f} | {r.fp32_vs_truth_mae:.2f} | "
            f"{r.int8_vs_truth_mae:.2f} | {r.fp32_latency['p50_ms']:.2f} | {r.int8_latency['p50_ms']:.2f} | "
            f"{r.int8_latency['p95_ms']:.2f} |")
    lines += ["", "Latency is for this host CPU, not an automotive gateway. Run "
              "`tools/benchmark_onnx.py` on the target (e.g. Cortex-A53) for the <15 ms check."]
    (args.out / "m2_edge_report.md").write_text("\n".join(lines) + "\n")
    print("report:", args.out / "m2_edge_report.md")


if __name__ == "__main__":
    main()
