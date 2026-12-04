"""White-box attacker against the string-sum check on simulated six-cell HUST strings.

The white-box attacker of tools/whitebox_attacker.py fits each cell's own twin and rewrites
the voltage so that the twin residual does not move. In a series string the same attacker
must falsify the shared current sensor and every cell's voltage channel. An independent
pack-voltage sensor still reads the true sum, so the string sum sees the rewrite unless the
attacker also rewrites the pack frame. Both cases are scored on the held-out strings of
Notebook 27 (same members, runs, history and 1 % validation thresholds), at gains of 1, 2,
5, 10 and 25 % from the first sample.

    .venv/bin/python tools/whitebox_string.py     # writes outputs/m3_whitebox/whitebox_string*.csv
"""
import collections
import json
import os
import sys
from pathlib import Path

import pandas as pd
from joblib import Parallel, delayed

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from battery_loader import string_check as sc  # noqa: E402
from battery_loader.bundle import load_bundle  # noqa: E402
from battery_loader.detect import roc_auc, threshold_at_fpr  # noqa: E402
from battery_loader.fused import calibrate  # noqa: E402

OUT = ROOT / "outputs" / "m3_whitebox"
OUT.mkdir(parents=True, exist_ok=True)
TWIN_KW = json.loads((ROOT / "outputs" / "m3_v2" / "twin_config.json").read_text())["twin_kw"]
GAINS = (1.0, 2.0, 5.0, 10.0, 25.0)
ATTACKS = [(name, "whitebox_pct", g, "pack", rewritten) for g in GAINS for name, rewritten in
            (("whitebox, pack sensor independent", False), ("whitebox, pack frame rewritten", True))]
N_CELLS = 6
N_JOBS = int(os.environ.get("N_JOBS", max(1, (os.cpu_count() or 2) - 1)))
DET = ("twin", "soc_check", "neighbour", "string_sum")


def setup():
    b = load_bundle(ROOT / "outputs" / "real_bundle_runs")
    audit = pd.DataFrame(b.manifest["audit"]).set_index("cell")
    ok = audit[(audit.dataset == "HUST") & (audit.runs_strictly_consecutive == True)]  # noqa: E712
    life = ok["cycles"].to_dict()
    groups = collections.defaultdict(list)
    for s in ("train", "val", "test"):
        for c in b.manifest["splits"].get(s, []):
            if c in ok.index:
                groups[c.split("/")[1].split("-")[0]].append(c)
    test = [c for c in b.manifest["splits"]["test"] if c in ok.index]
    return b, life, groups, test, sorted(b.streams["run"].unique())


def run_units(b, units, **kw):
    cache = {sid: b.streams[b.streams.cell.isin(m)] for sid, m, _, _ in units}
    parts = Parallel(n_jobs=N_JOBS)(delayed(sc.evaluate_string)(cache[sid], m, t, string_id=sid, run=r,
                                                                  twin_kw=TWIN_KW, **kw)
                                    for sid, m, t, r in units)
    return pd.DataFrame([row for p in parts for row in p])


def main():
    b, life, groups, test, runs = setup()
    test_strings = sc.pick_members(groups, life, test, N_CELLS)
    val_groups = sorted(g for g in groups if not any(c in test for c in groups[g]))
    val_strings = [(f"v{g}.{k}", m) for g in val_groups
                   for k, m in enumerate(sc.sliding_members(groups[g], life, N_CELLS))]
    val = run_units(b, [(sid, m, [], r) for sid, m in val_strings for r in runs], attacks=[], modes=(),
                    max_eval_cycles=None)
    thr = {d: threshold_at_fpr(val[d], 0.01) for d in DET}
    fuse = {"fused": calibrate(val, DET, 0.01), "fused, per-cell only": calibrate(val, ("twin", "soc_check"), 0.01)}
    df = run_units(b, [(f"t{g}", m, t, r) for g, m, t in test_strings for r in runs], attacks=ATTACKS,
                   modes=("start",), max_eval_cycles=None)
    df.to_parquet(OUT / "whitebox_string_scores.parquet", index=False)
    cl = df[df["mode"] == "clean"]
    rows = [{"attack": "clean", "gain_pct": 0.0, "cycles": len(cl),
             **{f"rate_{d}": float((cl[d] > thr[d]).mean()) for d in DET},
             **{f"rate_{k}": float(f.alarm(cl).mean()) for k, f in fuse.items()}}]
    for (name, g), a in df[df["mode"] != "clean"].groupby(["attack", "magnitude"]):
        rows.append({"attack": name, "gain_pct": g, "cycles": len(a),
                     **{f"auc_{d}": roc_auc(cl[d].dropna(), a[d].dropna()) for d in DET},
                     **{f"rate_{d}": float((a[d] > thr[d]).mean()) for d in DET},
                     **{f"rate_{k}": float(f.alarm(a).mean()) for k, f in fuse.items()}})
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "whitebox_string.csv", index=False)
    (OUT / "whitebox_string_config.json").write_text(json.dumps(
        {"thresholds": thr, "fused_union_fpr_val": {k: f.union_fpr for k, f in fuse.items()},
         "n_val_cycles": len(val), "test_strings": [g for g, _, _ in test_strings], "pack_noise_mV": 10.0,
         "gains_pct": list(GAINS)}, indent=1, default=float))
    pd.set_option("display.width", 250)
    print(res.round(3).to_string(index=False))
    print("clean test cycles:", len(cl), "| validation cycles:", len(val), "| union FPR val:",
          {k: round(f.union_fpr, 4) for k, f in fuse.items()})


if __name__ == "__main__":
    main()
