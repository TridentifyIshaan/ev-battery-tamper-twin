"""Noisy replays: a noise-floor check and a low-pass repeat check.

Adding 2 mV of white noise to a replayed cycle defeats the archive repeat check (Section VI-E).
Two candidate checks, each calibrated at 1 % false alarms on clean validation cycles of the
same dataset (consecutive cycles, HUST and XJTU) and evaluated on the test cells:

* noise floor: log ratio of the received cycle's sample-to-sample voltage noise
  (1.4826 MAD of the first differences) to the median of its two history cycles;
* low-pass repeat: the archive repeat distance after a moving median over 9 samples of the
  received and of every earlier cycle, so added white noise is removed before matching;
* whiteness: the drop of the lag-1 autocorrelation of the first voltage differences against the
  median of the two history cycles. Recorded voltage changes smoothly, so successive differences
  are positively correlated (about +0.2 to +0.5); added white noise pulls the correlation towards
  -0.5. Unlike the noise floor it tests the shape of the noise, not its level;
* noise floor or whiteness: both under one 1 % budget (a common per-check quantile level).

Cases: every clean cycle, and replays of the cycle received 1, 4, 10 or 24 cycles earlier,
mapped onto the received timestamps, with 0, 0.25, 0.5, 1, 2 or 5 mV of white noise.

    .venv/bin/python tools/noisy_replay_checks.py    # writes outputs/m3_noisy_replay/
"""
import os
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.ndimage import median_filter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from battery_loader.adaptive import RepeatArchive, replay_onto  # noqa: E402
from battery_loader.bundle import load_bundle  # noqa: E402
from battery_loader.detect import roc_auc, threshold_at_fpr  # noqa: E402
from battery_loader.fused import _received_sequence  # noqa: E402

OUT = ROOT / "outputs" / "m3_noisy_replay"
OUT.mkdir(parents=True, exist_ok=True)
GAPS, NOISE_MV, W = (1, 4, 10, 24), (0.0, 0.25, 0.5, 1.0, 2.0, 5.0), 9
N_JOBS = int(os.environ.get("N_JOBS", max(1, (os.cpu_count() or 2) - 1)))


def floor(v):
    d = np.diff(v)
    return 1.4826 * float(np.median(np.abs(d - np.median(d)))) + 1e-6


def lag1(v):
    d = np.diff(v)
    d = d - d.mean()
    den = float(np.dot(d, d))
    return float(np.dot(d[:-1], d[1:]) / den) if den > 0 else 0.0


def score_cell(stream, cell, split):
    seq = _received_sequence(stream, cell)
    raw, low = RepeatArchive(), RepeatArchive()
    for _, _, (t, v, _) in seq:
        raw.add(t, v)
        low.add(t, median_filter(v, W, mode="nearest"))
    nf = [floor(v) for _, _, (_, v, _) in seq]
    wh = [lag1(v) for _, _, (_, v, _) in seq]
    rows = []
    for p in range(2, len(seq)):
        t, v, _ = seq[p][2]
        ref = np.median(nf[p - 2:p])
        ref_w = float(np.median(wh[p - 2:p]))
        rng = np.random.default_rng([p, zlib.crc32(cell.encode())])
        cases = [("clean", 0, 0.0, v)]
        for g in GAPS:
            if p - g >= 0:
                rv, _ = replay_onto(seq[p - g][2], t)
                for s in NOISE_MV:
                    cases.append(("replay", g, s, rv + rng.normal(0.0, s / 1000.0, len(rv)) if s else rv))
        for kind, g, s, vv in cases:
            rows.append({"cell": cell, "dataset": cell.split("/")[0], "split": split, "position": p, "case": kind,
                         "gap": g, "noise_mV": s,
                         "noise_floor": float(np.log10(floor(vv) / ref)),
                         "whiteness": ref_w - lag1(vv),
                         "repeat": raw.scores(t, vv, upto=p)["distance"],
                         "repeat_lowpass": low.scores(t, median_filter(vv, W, mode="nearest"), upto=p)["distance"]})
    return rows


def main():
    b = load_bundle(ROOT / "outputs" / "real_bundle_runs")
    audit = pd.DataFrame(b.manifest["audit"]).set_index("cell")
    cons = set(audit.index[audit.time_source.isin(["recorded", "recorded_stitched"])
                           & (audit.runs_strictly_consecutive == True)])  # noqa: E712
    jobs = [(c, s) for s in ("val", "test") for c in b.manifest["splits"][s]
            if c in cons and c.startswith(("HUST/", "XJTU/")) and not c.startswith("XJTU/RW_")]
    groups = {c: g for c, g in b.streams[b.streams.cell.isin([c for c, _ in jobs])].groupby("cell")}
    parts = Parallel(n_jobs=N_JOBS)(delayed(score_cell)(groups[c], c, s) for c, s in jobs)
    df = pd.DataFrame([r for p in parts for r in p])
    df.to_parquet(OUT / "noisy_replay_scores.parquet", index=False)

    checks = ("repeat", "noise_floor", "repeat_lowpass", "whiteness")
    rows = []
    for ds, g in df.groupby("dataset"):
        val, te = g[(g.split == "val") & (g.case == "clean")], g[g.split == "test"]
        thr = {c: threshold_at_fpr(val[c].dropna(), 0.01) for c in checks}
        # both new checks together under one 1 % budget: a common per-check quantile
        alphas = np.linspace(0.0005, 0.01, 40)
        both = max(a for a in alphas if ((val.noise_floor > threshold_at_fpr(val.noise_floor, a))
                                         | (val.repeat_lowpass > threshold_at_fpr(val.repeat_lowpass, a))).mean() <= 0.01)
        tb = {c: threshold_at_fpr(val[c].dropna(), both) for c in ("noise_floor", "repeat_lowpass")}
        both_w = max(a for a in alphas if ((val.noise_floor > threshold_at_fpr(val.noise_floor, a))
                                           | (val.whiteness > threshold_at_fpr(val.whiteness, a))).mean() <= 0.01)
        tw = {c: threshold_at_fpr(val[c].dropna(), both_w) for c in ("noise_floor", "whiteness")}
        cl = te[te.case == "clean"]
        for (kind, s), h in [(("clean", 0.0), cl)] + list(te[te.case == "replay"].groupby(["case", "noise_mV"])):
            r = {"dataset": ds, "case": kind, "noise_mV": s, "n": len(h)}
            for c in checks:
                r[f"rate_{c}"] = float((h[c] > thr[c]).mean())
                if kind == "replay":
                    r[f"auc_{c}"] = roc_auc(cl[c].dropna(), h[c].dropna())
            r["rate_both_new"] = float(((h.noise_floor > tb["noise_floor"]) | (h.repeat_lowpass > tb["repeat_lowpass"])).mean())
            r["rate_floor_or_whiteness"] = float(((h.noise_floor > tw["noise_floor"]) | (h.whiteness > tw["whiteness"])).mean())
            rows.append(r)
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "noisy_replay_summary.csv", index=False)
    pd.set_option("display.width", 250)
    print(res.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
