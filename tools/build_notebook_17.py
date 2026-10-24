"""Generate notebooks/17_robustness_and_runtime.ipynb (runs locally on the real-data bundle)."""
from pathlib import Path

import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
md("""# Robustness and Runtime (real data)

Analyses added after the fixed-split results of Notebooks 13–15. **Nothing here changes a model, a design choice or a
fixed-split number**; every method and setting is reused exactly as chosen on training and validation cells.

1. **Rescoring and reproduction check.** Every timed Tier V cell (HUST 77, XJTU 47) is scored with the Notebook 14 and
   Notebook 15 settings; the test-cell subset must reproduce the saved fixed-split results.
2. **Confidence intervals (fixed split).** 95 % intervals for detection AUC, detection and false-alarm rates,
   multi-cycle detection and M4/M5, by resampling whole test cells; a paired interval for the twin-minus-EKF AUC difference.
3. **Cross-validation over all cells.** Five-fold cell-grouped cross-validation, repeated with three seeds, for SOH (M2)
   and for detection thresholds (M3). The folds include the former test cells, so this is a robustness analysis
   reported *next to* the fixed split, not a replacement for it.
4. **Leave-one-group-out.** HUST (10 groups) and XJTU (5 groups) cells fall into protocol groups by name; each group is
   held out in turn, which tests protocols the model has not seen.
5. **Runtime.** Time per cycle for each stage on a laptop CPU, and the detection delay implied by scoring at the end of a cycle."""),
code("""import sys, os, time, json, platform, subprocess, warnings
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
warnings.filterwarnings("ignore")
from scipy.stats import rankdata
from sklearn.model_selection import GroupKFold

repo_root = Path.cwd().resolve()
repo_root = next(p for p in [repo_root, *repo_root.parents] if (p / "src" / "battery_loader").is_dir())
sys.path.insert(0, str(repo_root / "src"))
from battery_loader.bundle import Bundle, load_bundle
from battery_loader.detect import (ATTACKS, ORIGIN, evaluate_cell, multicycle_scores, threshold_at_fpr, twin_score,
                                   ekf_chi2_score, ARX, limits_score, ONSET)
from battery_loader.soh_curves import (label_cycles, choose_band, curve_features, regression_metrics, make_models,
                                       drop_constant, curve_tensor, train_cnn)
from battery_loader.twin import fit_twin, cell_cycles
BUNDLE = Path(os.environ.get("REAL_BUNDLE", repo_root / "outputs" / "real_bundle"))   # override only for dry runs
OUT_ROOT = Path(os.environ.get("REAL_OUT", repo_root / "outputs"))
OUT_DIR = OUT_ROOT / "robustness"
OUT_DIR.mkdir(parents=True, exist_ok=True)
N_BOOT = int(os.environ.get("N_BOOT", 2000))
b = load_bundle(BUNDLE)
TWIN_KW = json.loads((OUT_ROOT / "m3_v2" / "twin_config.json").read_text())["twin_kw"]   # chosen on validation in Notebook 14
audit = pd.DataFrame(b.manifest["audit"])
timed = set(audit.loc[audit.time_source.isin(["recorded", "recorded_stitched"]), "cell"]) & set(b.streams.cell)
split_of = {c: s for s, cs in b.manifest["splits"].items() for c in cs}
DET_DS = ["HUST", "XJTU"]
det_cells = sorted(c for c in timed if c.split("/")[0] in DET_DS and split_of.get(c) in ("train", "val", "test"))

def group_of(cell):
    ds, name = cell.split("/")
    if ds == "HUST":
        return "HUST-" + name.split("-")[0]
    if ds == "XJTU":
        import re
        return "XJTU-" + re.sub(r"[_-]battery-\\d+$", "", name)
    return ds
print(f"✓ Twin settings {TWIN_KW}; {len(det_cells)} timed Tier V cells "
      f"({', '.join(f'{d}: {sum(c.startswith(d) for c in det_cells)}' for d in DET_DS)})")"""),
md("## 1. Rescore every timed cell, and reproduce the fixed-split results"),
code("""def score_all(max_eval, **kw):
    rows = []
    for c in det_cells:
        rows += evaluate_cell(b.streams, c, twin_kw=TWIN_KW, max_eval_cycles=max_eval, **kw)
    df = pd.DataFrame(rows)
    df["split"] = df.cell.map(split_of)
    df["group"] = df.cell.map(group_of)
    return df

t0 = time.time()
f15, f8 = OUT_DIR / "scores_nb14_settings.parquet", OUT_DIR / "scores_nb15_settings.parquet"
if os.environ.get("REUSE_SCORES") == "1" and f15.is_file() and f8.is_file():   # development shortcut only
    S15, S8 = pd.read_parquet(f15), pd.read_parquet(f8)
    print("Reusing saved scores (REUSE_SCORES=1); the reproduction checks below still apply")
else:
    S15 = score_all(15, ekf=True)        # Notebook 14 settings
    S8 = score_all(8, features=True)     # Notebook 15 settings
    S15.to_parquet(f15, index=False)
    S8.to_parquet(f8, index=False)
print(f"✓ {len(S15):,} + {len(S8):,} scored cycles ({time.time() - t0:.0f} s)")

def auc(clean, att):
    clean, att = np.asarray(clean, float), np.asarray(att, float)
    if not len(clean) or not len(att):
        return np.nan
    r = rankdata(np.concatenate([clean, att]))
    return float((r[len(clean):].sum() - len(att) * (len(att) + 1) / 2) / (len(clean) * len(att)))

BASE = ["twin", "ekf", "arx", "limits"]
val, test = S15[S15.split == "val"], S15[S15.split == "test"]
thr = {(ds, d): threshold_at_fpr(g[g.attack == "clean"][d], 0.01) for ds, g in val.groupby("dataset") for d in BASE}
comp = {(ds, d): threshold_at_fpr(g[g.attack == "clean"][d], 0.005) for ds, g in val.groupby("dataset") for d in ("twin", "limits")}
for df in (S15,):
    df["m3"] = np.maximum(df.twin / df.dataset.map(lambda ds: comp[(ds, "twin")]).clip(lower=1e-9),
                          df.limits / df.dataset.map(lambda ds: comp[(ds, "limits")]).clip(lower=1e-9))
for ds in val.dataset.unique():
    thr[(ds, "m3")] = 1.0
val, test = S15[S15.split == "val"], S15[S15.split == "test"]

saved = pd.read_csv(OUT_ROOT / "m3_v2" / "m3_v2_test_detection.csv")
diffs = []
for _, r in saved.iterrows():
    if r.attack == "clean (false alarms)":
        continue
    g = test[test.dataset == r.dataset]
    for d in BASE:
        diffs.append(abs(auc(g[g.attack == "clean"][d], g[(g.attack == r.attack) & (g.magnitude == r.magnitude)][d]) - r[f"{d}_auc"]))
print(f"Reproduction of saved fixed-split AUCs (Notebook 14): max |difference| = {max(diffs):.2e} over {len(diffs)} values")
assert max(diffs) < 1e-9, "rescoring does not reproduce the saved fixed-split results"

# Notebook 15 models, refitted exactly as there (train + val cells, balanced classes)
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, accuracy_score
FEATS = ["twin", "arx", "limits", "res_shift_mV", "res_shift_z", "res_slope_mV_per_min", "res_std_ratio",
         "res_corr_current", "res_corr_charge", "v_std_ratio", "twin_fit_rmse_mV"]
S8["origin"] = S8.attack.map(ORIGIN)
S8["tampered"] = (S8.attack != "clean").astype(int)
clf = lambda: HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0, class_weight="balanced")
def in_manifest_order(df, split):   # Notebook 15 concatenates cells in manifest order; its classifier's
    order = [c for c in b.manifest["splits"][split] if c in set(df.cell)]   # early-stopping split depends on row order
    return pd.concat([df[df.cell == c] for c in order], ignore_index=True)
tr8 = pd.concat([in_manifest_order(S8, "train"), in_manifest_order(S8, "val")], ignore_index=True)
gkf = GroupKFold(n_splits=5)
cv_p = np.empty(len(tr8))
for a_, b_ in gkf.split(tr8[FEATS], tr8.tampered, tr8.cell):
    cv_p[b_] = clf().fit(tr8[FEATS].iloc[a_], tr8.tampered.iloc[a_]).predict_proba(tr8[FEATS].iloc[b_])[:, 1]
M4_THR = float(np.quantile(cv_p[tr8.tampered.to_numpy() == 0], 0.95))
te8 = in_manifest_order(S8, "test")
te8["p"] = clf().fit(tr8[FEATS], tr8.tampered).predict_proba(te8[FEATS])[:, 1]
te8["m4"] = (te8.p >= M4_THR).astype(int)
te8["fam_pred"] = clf().fit(tr8[FEATS], tr8.attack).predict(te8[FEATS])
te8["org_pred"] = clf().fit(tr8[FEATS], tr8.origin).predict(te8[FEATS])
thr8 = {ds: threshold_at_fpr(g[g.attack == "clean"].twin, 0.01) for ds, g in S8[S8.split == "val"].groupby("dataset")}
te8["alarm"] = te8.twin > te8.dataset.map(thr8)
m4_auc = roc_auc_score(te8.tampered, te8.p)
print(f"Reproduction of Notebook 15: M4 test AUC {m4_auc:.4f} (saved 0.9220), "
      f"false alarms {te8.m4[te8.tampered == 0].mean():.4f} (saved 0.0227)")
assert abs(m4_auc - 0.9220483719773493) < 1e-6"""),
md("""## 2. Gap 1: confidence intervals on the fixed split

Whole test cells are resampled with replacement (cycles of one cell are correlated, so the cell is the unit). The
paired interval uses the same resample for the twin and the EKF; *p* is the share of resamples in which the twin is
not better (a one-sided bootstrap p-value)."""),
code("""rng = np.random.default_rng(0)
SHOW = [("voltage_bias_mV", 15), ("voltage_bias_mV", 25), ("voltage_bias_mV", 50), ("voltage_drift_mV", 25),
        ("voltage_drift_mV", 50), ("current_gain_pct", 2), ("current_gain_pct", 5), ("current_gain_pct", 10),
        ("current_offset_pct", 1), ("current_offset_pct", 2), ("coordinated_pct", 5), ("coordinated_pct", 10),
        ("voltage_freeze", 1)]

def by_cell(df, attack, mag, det):
    g = df[(df.attack == attack) & ((df.magnitude == mag) | (attack == "clean"))]
    return {c: gg[det].to_numpy(float) for c, gg in g.groupby("cell")}

def boot_auc(df, attack, mag, dets=("twin", "ekf")):
    cells_ = sorted(df.cell.unique())
    cl = {d: by_cell(df, "clean", 0, d) for d in dets}
    at = {d: by_cell(df, attack, mag, d) for d in dets}
    point = {d: auc(np.concatenate(list(cl[d].values())), np.concatenate(list(at[d].values()))) for d in dets}
    draws = {d: [] for d in dets}
    for _ in range(N_BOOT):
        pick = rng.choice(cells_, len(cells_), replace=True)
        for d in dets:
            draws[d].append(auc(np.concatenate([cl[d][c] for c in pick if c in cl[d]]),
                                np.concatenate([at[d][c] for c in pick if c in at[d]])))
    return point, {d: np.array(v) for d, v in draws.items()}

ci_rows = []
for ds in DET_DS:
    g = test[test.dataset == ds]
    for attack, mag in SHOW:
        point, draws = boot_auc(g, attack, mag, dets=("twin", "ekf", "limits"))
        diff = draws["twin"] - draws["ekf"]
        ci_rows.append({"dataset": ds, "attack": attack, "magnitude": mag, "test_cells": g.cell.nunique(),
                        **{f"{d}_auc": point[d] for d in point},
                        **{f"{d}_lo": np.nanpercentile(draws[d], 2.5) for d in draws},
                        **{f"{d}_hi": np.nanpercentile(draws[d], 97.5) for d in draws},
                        "diff_twin_ekf": point["twin"] - point["ekf"],
                        "diff_lo": np.nanpercentile(diff, 2.5), "diff_hi": np.nanpercentile(diff, 97.5),
                        "p_twin_not_better": float(np.mean(diff <= 0))})
auc_ci = pd.DataFrame(ci_rows)
auc_ci.to_csv(OUT_DIR / "gap1_auc_ci.csv", index=False)
fmt = lambda r, d: f"{r[d + '_auc']:.2f} ({r[d + '_lo']:.2f}–{r[d + '_hi']:.2f})"
show = auc_ci.assign(twin=lambda x: x.apply(lambda r: fmt(r, "twin"), axis=1),
                     ekf=lambda x: x.apply(lambda r: fmt(r, "ekf"), axis=1),
                     twin_minus_ekf=lambda x: x.apply(lambda r: f"{r.diff_twin_ekf:+.2f} ({r.diff_lo:+.2f} to {r.diff_hi:+.2f})", axis=1))
print(show[["dataset", "attack", "magnitude", "twin", "ekf", "twin_minus_ekf", "p_twin_not_better"]].to_string(index=False))

# rates at the working thresholds (twin alone and combined detector m3), with cell-bootstrap intervals
def boot_rate(df, mask_fn, det, ds):
    per = df.groupby("cell").apply(lambda g: pd.Series({"k": float((mask_fn(g)[det] > thr[(ds, det)]).sum()), "n": float(len(mask_fn(g)))}))
    per = per[per.n > 0]
    cells_ = per.index.to_numpy()
    point = per.k.sum() / per.n.sum()
    bs = []
    for _ in range(N_BOOT):
        pick = rng.choice(cells_, len(cells_), replace=True)
        bs.append(per.loc[pick, "k"].sum() / per.loc[pick, "n"].sum())
    return point, np.percentile(bs, 2.5), np.percentile(bs, 97.5)

rate_rows = []
for ds in DET_DS:
    g = test[test.dataset == ds]
    for det in ("twin", "m3"):
        p, lo, hi = boot_rate(g, lambda x: x[x.attack == "clean"], det, ds)
        rate_rows.append({"dataset": ds, "detector": det, "attack": "clean (false alarms)", "magnitude": 0, "rate": p, "lo": lo, "hi": hi})
        for attack, mag in [("voltage_bias_mV", 25), ("voltage_bias_mV", 50), ("current_gain_pct", 5), ("current_gain_pct", 10)]:
            p, lo, hi = boot_rate(g, lambda x: x[(x.attack == attack) & (x.magnitude == mag)], det, ds)
            rate_rows.append({"dataset": ds, "detector": det, "attack": attack, "magnitude": mag, "rate": p, "lo": lo, "hi": hi})
rates_ci = pd.DataFrame(rate_rows)
rates_ci.to_csv(OUT_DIR / "gap1_rate_ci.csv", index=False)
print("\\nSingle-cycle rates at the working threshold (95 % CI):")
print(rates_ci.round(3).to_string(index=False))

# multi-cycle detection over 5 cycles (HUST), thresholds from validation runs as in Notebook 14
ref = val[val.attack == "clean"]
mv, mt = multicycle_scores(val, ref, n_cycles=5), multicycle_scores(test, ref, n_cycles=5)
thr5 = {ds: threshold_at_fpr(g[g.attack == "clean"].score, 0.01) for ds, g in mv.groupby("dataset")}
mc_rows = []
for (ds, attack, mag), g in mt.groupby(["dataset", "attack", "magnitude"]):
    per = g.groupby("cell").apply(lambda x: pd.Series({"k": float((x.score > thr5[ds]).sum()), "n": float(len(x))}))
    cells_ = per.index.to_numpy(); bs = []
    for _ in range(N_BOOT):
        pick = rng.choice(cells_, len(cells_), replace=True)
        bs.append(per.loc[pick, "k"].sum() / per.loc[pick, "n"].sum())
    mc_rows.append({"dataset": ds, "attack": attack, "magnitude": mag, "rate_5_cycles": per.k.sum() / per.n.sum(),
                    "lo": np.percentile(bs, 2.5), "hi": np.percentile(bs, 97.5)})
mc_ci = pd.DataFrame(mc_rows)
mc_ci.to_csv(OUT_DIR / "gap1_multicycle_ci.csv", index=False)
keep = [("clean", 0), ("voltage_bias_mV", 25), ("voltage_drift_mV", 50), ("current_gain_pct", 5), ("current_offset_pct", 2), ("coordinated_pct", 5)]
print("\\nMulti-cycle (5 cycles) on HUST test cells (95 % CI):")
print(mc_ci[(mc_ci.dataset == "HUST") & mc_ci.apply(lambda r: (r.attack, r.magnitude) in keep, axis=1)].round(3).to_string(index=False))

# M4 / M5 with cell-bootstrap intervals
def m45(d):
    att = d[d.tampered == 1]; fl = att[att.alarm]
    return {"M4 AUC": roc_auc_score(d.tampered, d.p) if d.tampered.nunique() == 2 else np.nan,
            "M4 false alarms": d.m4[d.tampered == 0].mean(), "M4 detection": d.m4[d.tampered == 1].mean(),
            "M5 family on alarms": accuracy_score(fl.attack, fl.fam_pred) if len(fl) else np.nan,
            "M5 subsystem on alarms": accuracy_score(fl.origin, fl.org_pred) if len(fl) else np.nan}
point = m45(te8)
cells_ = te8.cell.unique(); parts = {c: g for c, g in te8.groupby("cell")}
draws = pd.DataFrame([m45(pd.concat([parts[c] for c in rng.choice(cells_, len(cells_), replace=True)])) for _ in range(N_BOOT)])
m45_ci = pd.DataFrame({"value": point, "lo": draws.quantile(0.025), "hi": draws.quantile(0.975)})
m45_ci.to_csv(OUT_DIR / "gap1_m4_m5_ci.csv")
print("\\nM4 / M5 on test cells (95 % CI):")
print(m45_ci.round(3).to_string())"""),
md("""## 3. Option 1: five-fold cross-validation over all cells, three repeats

**SOH (M2).** For every fold the full Notebook 13 pipeline is rerun on the training folds only: the full-discharge
label limit, the voltage window, and the model selected for that dataset on validation in Notebook 13 (gradient
boosting; the 1D CNN for Farasis, with 15 % of the training cells held out for early stopping).

**Detection (M3).** AUC involves no training (each cell's twin is fitted on its own history), so it is computed on all
cells with a cell-bootstrap interval. The alarm threshold (1 % false alarms on clean cycles) is set on the training
folds and applied to the held-out fold."""),
code("""SELECTED = {"Stanford": "Gradient boosting", "HUST": "Gradient boosting", "XJTU": "Gradient boosting", "Farasis": "1D CNN (deep)"}
tierv = b.cycles[b.cycles.split.isin(["train", "val", "test"])]

def m2_fit_predict(ds, train_cells, test_cells, model, seed=0):
    cyc = b.cycles.copy()
    trs, tes = set(train_cells), set(test_cells)
    cyc["split"] = np.where(cyc.cell.isin(trs), "train", np.where(cyc.cell.isin(tes), "test", "other"))
    bb = Bundle(cyc, b.chg, b.dis, b.streams, b.manifest)
    lab = label_cycles(bb)
    lab = lab[lab.dataset == ds]
    tr, te = lab[lab.split == "train"], lab[lab.split == "test"]
    if len(te) == 0:    # e.g. XJTU Sim_satellite: no full discharges, so no SOH labels (as in Notebook 13)
        return te.assign(soh_pred=np.nan)[["cell", "dataset", "cycle", "soh", "soh_pred"]]
    band = choose_band(bb, tr.row.to_numpy())
    if model == "1D CNN (deep)":
        r = np.random.default_rng(seed)
        inner = set(r.choice(sorted(trs), max(1, int(round(0.15 * len(trs)))), replace=False))
        fit_, es_ = tr[~tr.cell.isin(inner)], tr[tr.cell.isin(inner)]
        pred, _ = train_cnn(curve_tensor(bb, fit_, band), fit_.soh.to_numpy(np.float32),
                            curve_tensor(bb, es_, band), es_.soh.to_numpy(), seed=seed)
        p = pred(curve_tensor(bb, te, band))
    else:
        Xtr, Xte = drop_constant(curve_features(bb, tr, band), curve_features(bb, te, band))
        p = make_models(seed)[model].fit(Xtr, tr.soh).predict(Xte)
    return te.assign(soh_pred=p)[["cell", "dataset", "cycle", "soh", "soh_pred"]]

# reproduction check: the fixed split through this function gives the Notebook 13 HUST result
fixed = m2_fit_predict("HUST", b.manifest["splits"]["train"], b.manifest["splits"]["test"], "Gradient boosting")
r_fixed = regression_metrics(fixed.soh.to_numpy(), fixed.soh_pred.to_numpy())["rmse"]
print(f"Fixed-split HUST through the CV code: RMSE {r_fixed:.4f} % (Notebook 13: 1.2028 %)")
assert abs(r_fixed - 1.2028076476511462) < 1e-6

t0 = time.time()
cv_rows, cv_preds = [], []
for ds, model in SELECTED.items():
    cells_ds = np.array(sorted(tierv[tierv.dataset == ds].cell.unique()))
    for rep in range(3):
        gk = GroupKFold(n_splits=5, shuffle=True, random_state=rep)
        preds = []
        for a_, b_ in gk.split(cells_ds, groups=cells_ds):
            preds.append(m2_fit_predict(ds, cells_ds[a_], cells_ds[b_], model, seed=rep))
        pr = pd.concat(preds, ignore_index=True).assign(repeat=rep)
        m = regression_metrics(pr.soh.to_numpy(), pr.soh_pred.to_numpy())
        cv_rows.append({"dataset": ds, "model": model, "repeat": rep, "cells": pr.cell.nunique(), "cycles": len(pr), **m})
        cv_preds.append(pr)
    print(f"  {ds}: done ({time.time() - t0:.0f} s)")
cv_m2 = pd.DataFrame(cv_rows)
cv_m2.to_csv(OUT_DIR / "option1_cv_soh.csv", index=False)
pd.concat(cv_preds).to_parquet(OUT_DIR / "option1_cv_soh_predictions.parquet", index=False)
fixed_m2 = pd.read_csv(OUT_ROOT / "m2_v2" / "m2_v2_test_metrics.csv").set_index("dataset")
summ = cv_m2.groupby("dataset").agg(cells=("cells", "first"), rmse_mean=("rmse", "mean"), rmse_sd=("rmse", "std"),
                                     mae_mean=("mae", "mean"), r2_mean=("r2", "mean"))
summ["fixed_split_rmse"] = fixed_m2.rmse
summ["fixed_split_test_cells"] = fixed_m2.test_cells
print(summ.round(3).to_string())

# detection: AUC on all cells, with a cell-bootstrap interval
all_rows = []
for ds in DET_DS:
    g = S15[S15.dataset == ds]
    for attack, mag in SHOW:
        point, draws = boot_auc(g, attack, mag)
        all_rows.append({"dataset": ds, "attack": attack, "magnitude": mag, "cells": g.cell.nunique(),
                         **{f"{d}_auc": point[d] for d in point},
                         **{f"{d}_lo": np.nanpercentile(draws[d], 2.5) for d in draws},
                         **{f"{d}_hi": np.nanpercentile(draws[d], 97.5) for d in draws}})
auc_all = pd.DataFrame(all_rows)
auc_all.to_csv(OUT_DIR / "option1_auc_all_cells.csv", index=False)
print("\\nDetection AUC on all timed cells (95 % CI):")
print(auc_all.assign(twin=lambda x: x.apply(lambda r: fmt(r, "twin"), axis=1),
                     ekf=lambda x: x.apply(lambda r: fmt(r, "ekf"), axis=1))[["dataset", "attack", "magnitude", "cells", "twin", "ekf"]].to_string(index=False))

# detection: threshold from training folds, rates on the held-out fold
cvd = []
for ds in DET_DS:
    g = S15[S15.dataset == ds]
    cells_ds = np.array(sorted(g.cell.unique()))
    for rep in range(3):
        for a_, b_ in GroupKFold(n_splits=5, shuffle=True, random_state=rep).split(cells_ds, groups=cells_ds):
            trg, teg = g[g.cell.isin(cells_ds[a_])], g[g.cell.isin(cells_ds[b_])]
            th = threshold_at_fpr(trg[trg.attack == "clean"].twin, 0.01)
            for (attack, mag), gg in teg.groupby(["attack", "magnitude"]):
                cvd.append({"dataset": ds, "repeat": rep, "attack": attack, "magnitude": mag,
                            "k": int((gg.twin > th).sum()), "n": len(gg)})
cvd = pd.DataFrame(cvd)
cv_rates = cvd.groupby(["dataset", "attack", "magnitude", "repeat"])[["k", "n"]].sum()
cv_rates = (cv_rates.k / cv_rates.n).groupby(["dataset", "attack", "magnitude"]).agg(["mean", "std"]).reset_index()
cv_rates.to_csv(OUT_DIR / "option1_cv_detection_rates.csv", index=False)
print("\\nTwin single-cycle rates, thresholds from training folds (mean ± sd over 3 repeats):")
print(cv_rates[cv_rates.apply(lambda r: (r.attack, r.magnitude) in [("clean", 0), ("voltage_bias_mV", 25), ("voltage_bias_mV", 50),
                                                                     ("current_gain_pct", 5), ("current_gain_pct", 10)], axis=1)].round(3).to_string(index=False))"""),
md("""## 4. Option 2: leave one protocol group out

HUST cell names `g-n` and XJTU names `<protocol>_battery-n` mark protocol groups (median discharge current differs by
group). Each group is held out in turn: M2 is trained on the other groups, and the twin's alarm threshold is set on the
other groups' clean cycles."""),
code("""t0 = time.time()
logo_m2, logo_det = [], []
for ds in DET_DS:
    cells_ds = np.array(sorted(tierv[tierv.dataset == ds].cell.unique()))
    groups = np.array([group_of(c) for c in cells_ds])
    g15 = S15[S15.dataset == ds]
    for grp in sorted(set(groups)):
        te_c, tr_c = cells_ds[groups == grp], cells_ds[groups != grp]
        pr = m2_fit_predict(ds, tr_c, te_c, SELECTED[ds])
        m = regression_metrics(pr.soh.to_numpy(), pr.soh_pred.to_numpy()) if len(pr) else {"rmse": np.nan, "r2": np.nan}
        logo_m2.append({"dataset": ds, "group": grp, "cells": len(te_c), "labelled_cycles": len(pr),
                        "rmse": m["rmse"], "r2": m["r2"]})
        held, rest = g15[g15.group == grp], g15[g15.group != grp]
        th = threshold_at_fpr(rest[rest.attack == "clean"].twin, 0.01)
        cl = held[held.attack == "clean"]
        row = {"dataset": ds, "group": grp, "cells": held.cell.nunique(), "false_alarms": float((cl.twin > th).mean())}
        for attack, mag in [("voltage_bias_mV", 25), ("current_gain_pct", 5), ("coordinated_pct", 5)]:
            at = held[(held.attack == attack) & (held.magnitude == mag)]
            row[f"auc_{attack}_{mag:g}"] = auc(cl.twin, at.twin)
            row[f"ekf_auc_{attack}_{mag:g}"] = auc(cl.ekf, at.ekf)
        logo_det.append(row)
    print(f"  {ds}: done ({time.time() - t0:.0f} s)")
logo_m2, logo_det = pd.DataFrame(logo_m2), pd.DataFrame(logo_det)
logo_m2.to_csv(OUT_DIR / "option2_logo_soh.csv", index=False)
logo_det.to_csv(OUT_DIR / "option2_logo_detection.csv", index=False)
print(logo_m2.round(3).to_string(index=False))
print()
print(logo_det.round(3).to_string(index=False))"""),
md("""## 5. Gap 4: runtime per cycle

Each stage is timed on the HUST and XJTU test cells' evaluation cycles (single process, laptop CPU). M2 is timed for
one cycle at a time (features plus one prediction), as a BMS would call it."""),
code("""def cpu_name():
    try:
        return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip() or platform.processor()
    except Exception:
        return platform.processor()

lab = label_cycles(b)
m2_models = {}
for ds in DET_DS:
    tr = lab[(lab.dataset == ds) & (lab.split == "train")]
    band = choose_band(b, tr.row.to_numpy())
    Xtr = curve_features(b, tr, band)
    keep_cols = np.isfinite(Xtr).any(0) & (np.nanstd(Xtr, axis=0) > 1e-12)
    m2_models[ds] = (make_models(0)["Gradient boosting"].fit(Xtr[:, keep_cols], tr.soh), band, keep_cols)

def timeit(fn, reps=3):
    best = np.inf
    for _ in range(reps):
        t = time.perf_counter(); fn(); best = min(best, time.perf_counter() - t)
    return best * 1000.0

rt = []
for cell in [c for c in det_cells if split_of[c] == "test"]:
    ds = cell.split("/")[0]
    cyc = cell_cycles(b.streams, cell); ks = sorted(cyc)
    for j in range(2, len(ks), 4):
        hist = [cyc[k][:3] for k in ks[j - 2:j]]
        t, v, i, _ = cyc[ks[j]]
        if len(t) < 40:
            continue
        onset = int(ONSET * len(t))
        tw = fit_twin(hist, **TWIN_KW)
        arx = ARX.fit(hist)
        hv = np.concatenate([h[1] for h in hist])
        model, band, kc = m2_models[ds]
        row1 = lab[(lab.cell == cell) & (lab.cycle == ks[j])]
        g0 = int(0.4 * len(t)); g1 = int(np.searchsorted(t, t[g0] + 900))
        def repair():
            pred = v - tw.residual_mV(t, v, i, align_rows=slice(0, g0)) / 1000.0
            w = (t[g0:g1] - t[g0 - 1]) / max(t[g1] - t[g0 - 1], 1e-9)
            return pred[g0:g1] + (1 - w) * (v[g0 - 1] - pred[g0 - 1]) + w * (v[min(g1, len(v) - 1)] - pred[min(g1, len(v) - 1)])
        rt.append({"dataset": ds, "samples": len(t), "cycle_min": (t[-1] - t[0]) / 60.0,
                   "M1 twin fit (2 history cycles)": timeit(lambda: fit_twin(hist, **TWIN_KW)),
                   "M3 twin score": timeit(lambda: twin_score(tw, t, v, i, onset)),
                   "M3 voltage limits": timeit(lambda: limits_score(hv, v, onset)),
                   "Baseline ARX score": timeit(lambda: arx.score(v, i, onset)),
                   "Baseline EKF chi-square score": timeit(lambda: ekf_chi2_score(tw, t, v, i, onset), reps=1),
                   "M2 SOH (features + prediction)": timeit(lambda: model.predict(curve_features(b, row1, band)[:, kc])) if len(row1) else np.nan,
                   "M6 bridged repair (15-min gap)": timeit(repair) if g1 < len(t) - 2 else np.nan})
rt = pd.DataFrame(rt)
rt.to_csv(OUT_DIR / "gap4_runtime_per_cycle.csv", index=False)
stages = [c for c in rt.columns if c not in ("dataset", "samples", "cycle_min")]
runtime = rt.groupby("dataset")[stages].median().T.round(2)
runtime.columns = [f"{c} median ms" for c in runtime.columns]
p95 = rt.groupby("dataset")[stages].quantile(0.95).T.round(2)
for c in p95.columns:
    runtime[f"{c} p95 ms"] = p95[c]
cyc_info = rt.groupby("dataset").agg(samples=("samples", "median"), cycle_min=("cycle_min", "median"))
HW = f"{cpu_name()}, {os.cpu_count()} cores, Python {platform.python_version()}, single process"
print(HW)
print(f"Cycles timed: {len(rt)}")
print(cyc_info.round(1).to_string())
print(runtime.to_string())

# detection delay implied by end-of-cycle scoring (attack starts at 30 % of the cycle)
delay = cyc_info.assign(single_cycle_delay_min=lambda x: 0.7 * x.cycle_min,
                        five_cycle_delay_h=lambda x: (4 + 0.7) * x.cycle_min / 60.0)
print(delay.round(1).to_string())"""),
md("## 6. Figures and report"),
code("""fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
h = auc_ci[auc_ci.dataset == "HUST"].reset_index(drop=True)
labels = [f"{a.split('_')[0]} {a.split('_')[1]} {m:g}" for a, m in zip(h.attack, h.magnitude)]
x = np.arange(len(h))
for off, d, col in ((-0.17, "twin", "#1f77b4"), (0.17, "ekf", "#d62728")):
    axes[0].errorbar(x + off, h[f"{d}_auc"], yerr=[h[f"{d}_auc"] - h[f"{d}_lo"], h[f"{d}_hi"] - h[f"{d}_auc"]],
                     fmt="o", color=col, capsize=3, label="twin (this work)" if d == "twin" else "EKF χ²")
axes[0].axhline(0.5, color="gray", lw=0.8); axes[0].set_xticks(x, labels, rotation=55, ha="right", fontsize=8)
axes[0].set_ylabel("AUC (95 % CI over test cells)"); axes[0].set_title("HUST test cells: twin vs EKF"); axes[0].legend()
axes[0].grid(alpha=0.3)
lm = logo_m2.dropna(subset=["rmse"]).sort_values(["dataset", "group"])
axes[1].bar(range(len(lm)), lm.rmse, color=["#1f77b4" if d == "HUST" else "#ff7f0e" for d in lm.dataset])
for ds, col in (("HUST", "#1f77b4"), ("XJTU", "#ff7f0e")):
    axes[1].axhline(summ.loc[ds, "rmse_mean"], color=col, ls="--", lw=1, label=f"{ds}: 5-fold CV mean")
axes[1].set_xticks(range(len(lm)), lm.group, rotation=55, ha="right", fontsize=8)
axes[1].set_ylabel("SOH RMSE (%)"); axes[1].set_title("Leave one protocol group out (SOH)"); axes[1].legend(); axes[1].grid(alpha=0.3)
plt.tight_layout(); plt.savefig(OUT_DIR / "robustness.png", dpi=150); plt.close()

report = ["# Robustness and runtime (Notebook 17)", "",
          "Added after the fixed-split results; no model, design choice or fixed-split number is changed. "
          f"Bootstrap resamples: {N_BOOT}, by whole cell.", "",
          "## Reproduction check", f"Rescored test cells reproduce the saved Notebook 14 AUCs (max difference {max(diffs):.1e}) "
          f"and the Notebook 15 M4 AUC ({m4_auc:.4f}); the CV code reproduces the Notebook 13 HUST RMSE ({r_fixed:.4f} %).", "",
          "## Gap 1: detection AUC with 95 % CI (fixed split, test cells)", "```",
          show[["dataset", "attack", "magnitude", "twin", "ekf", "twin_minus_ekf", "p_twin_not_better"]].to_string(index=False), "```", "",
          "## Gap 1: single-cycle rates (95 % CI)", "```", rates_ci.round(3).to_string(index=False), "```", "",
          "## Gap 1: multi-cycle detection over 5 cycles (95 % CI)", "```", mc_ci.round(3).to_string(index=False), "```", "",
          "## Gap 1: M4 / M5 (95 % CI)", "```", m45_ci.round(3).to_string(), "```", "",
          "## Option 1: five-fold cell-grouped CV over all Tier V cells (3 repeats), SOH", "```", summ.round(3).to_string(), "```", "",
          "## Option 1: detection AUC on all timed cells (95 % CI)", "```", auc_all.round(3).to_string(index=False), "```", "",
          "## Option 1: twin rates with thresholds from training folds", "```", cv_rates.round(3).to_string(index=False), "```", "",
          "## Option 2: leave one protocol group out, SOH", "```", logo_m2.round(3).to_string(index=False), "```", "",
          "## Option 2: leave one protocol group out, detection", "```", logo_det.round(3).to_string(index=False), "```", "",
          "## Gap 4: runtime per cycle", HW, "", "```", cyc_info.round(1).to_string(), "", runtime.to_string(), "```", "",
          "Detection delay implied by end-of-cycle scoring (attack at 30 % of the cycle):", "```", delay.round(1).to_string(), "```"]
(OUT_DIR / "robustness_report.md").write_text("\\n".join(report))
print("✓ Report:", OUT_DIR / "robustness_report.md")"""),
]

nb = nbf.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"}})
out = Path(__file__).resolve().parents[1] / "notebooks" / "17_robustness_and_runtime.ipynb"
nbf.write(nb, out)
print("wrote", out)
