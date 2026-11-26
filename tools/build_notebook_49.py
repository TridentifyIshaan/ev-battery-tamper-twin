"""Generate notebooks/49_onset_free_diagnosis_repair_adaptive.ipynb (runs locally on the consecutive-cycle bundle)."""
from pathlib import Path
import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
md("""# Onset-Free Diagnosis, Repair and the Adaptive Attacker under the Fused Detector

Faculty review of Draft 11, comments 1, 2 and 4: the diagnosis (M5), the repair (M6) and the adaptive attackers were evaluated with a known attack onset or on stored cycles. Here all three are rerun under the primary protocol of Notebook 46: **consecutive cycles, no known onset, alarms from the fused open-loop detector at its single 1 % budget** (per dataset, from Notebook 45).

1. **Adaptive attacker.** The OCV-consistent attacker of Notebook 28 (the current scaled by 1 + eps from the first sample and the voltage moved consistently with a *typical* OCV curve and resistance from training cells of the same dataset; eps = 1, 2, 5, 10, 25 %), scored by the fused detector and its components on the test cells. Replays and the stealth drift are covered by Notebooks 44, 46 and 48.
2. **Diagnosis without a known onset (M5).** The residual signature is computed over the whole received cycle against the residual of its two history cycles (`onset_free.blind_features`: shift, half-to-half change, slope, spread, correlation with current and charge, voltage and current variability, flat-line share, largest excursion) together with the fused detector's component scores. Gradient boosting with balanced classes is trained on the attacked cycles of the training and validation cells (every onset mode; the three replay variants as one class, *replay*) and tested on the **test cycles the fused detector alarms on**.
3. **Repair without a known onset (M6).** For alarmed voltage attacks (bias, drift, freeze, voltage replay), `onset_free.localize_onset` estimates where the residual left its history level, and the repair **chosen by the diagnosis** is applied from there: a bias is removed from the measured samples (*debias*), a drift is removed as a straight line in time (*detrend*), and a freeze or replay, whose samples carry nothing about the cell, is replaced by the twin's prediction from the received current (*predict*). Reported: the onset error and the RMSE against the true clean voltage over the truly attacked span, for the received signal, each repair, the diagnosis-chosen repair and holding the last trusted value."""),
code("""import sys, os, time, json, warnings
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from joblib import Parallel, delayed
from IPython.display import Image, display
warnings.filterwarnings("ignore")
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score

repo_root = Path.cwd().resolve()
repo_root = repo_root if (repo_root / "src").is_dir() else repo_root.parent
sys.path.insert(0, str(repo_root / "src"))
from battery_loader.bundle import load_bundle
from battery_loader import adaptive as ad
from battery_loader.detect import ONSET_MODES, roc_auc
from battery_loader.fused import calibrate, evaluate_cell_fused
from battery_loader.onset_free import case_hook, VOLTAGE_FAMILIES
OUTPUTS = Path(os.environ.get("REAL_OUT", repo_root / "outputs"))
OUT_DIR = OUTPUTS / "m5_m6_onset_free"
OUT_DIR.mkdir(parents=True, exist_ok=True)
N_JOBS = int(os.environ.get("N_JOBS", max(1, (os.cpu_count() or 2) - 1)))
CFG = json.loads((OUTPUTS / "m3_fused" / "fused_config.json").read_text())
TWIN_KW, REPEAT, BUDGET = CFG["twin_kw"], CFG["repeat_score"], CFG["budget"]
ATT = {"voltage_bias_mV": (15, 25, 50), "voltage_drift_mV": (50,), "current_gain_pct": (2, 5, 10),
       "current_offset_pct": (1, 2), "voltage_freeze": (1,), "coordinated_pct": (5, 10)}
EPS = (0.01, 0.02, 0.05, 0.10, 0.25)
b = load_bundle(os.environ.get("RUNS_BUNDLE", repo_root / "outputs" / "real_bundle_runs"))
audit = pd.DataFrame(b.manifest["audit"]).set_index("cell")
cons = set(audit.index[audit.time_source.isin(["recorded", "recorded_stitched"]) & (audit.runs_strictly_consecutive == True)])
def cells(split, ds=None):
    return [c for c in b.manifest["splits"].get(split, []) if c in cons and c.startswith(("HUST/", "XJTU/"))
            and not c.startswith("XJTU/RW_") and (ds is None or c.startswith(ds + "/"))]
print({s: len(cells(s)) for s in ("train", "val", "test")})"""),
md("## 1. Typical cells (training cells) and one scoring pass over every split"),
code("""typ = {}
for ds in ("HUST", "XJTU"):
    tr = cells("train", ds)
    typ[ds] = ad.build_typical_cell(b.streams[b.streams.cell.isin(tr)], tr, TWIN_KW)
    print(ds, f"{len(tr)} training cells; typical R0 {typ[ds].r0 * 1000:.1f} mOhm")
def ocv_cases(ds):
    def make(tw, t, v, i):
        out = []
        for eps in EPS:
            vf, i_f = ad.ocv_consistent_attack(t, v, i, tw.dis_sign, eps, typ[ds])
            out.append(("start", "ocv_consistent_pct", 100.0 * eps, 0.0, vf, i_f))
        return out
    return make
groups = {c: g for c, g in b.streams.groupby("cell")}
def score(split, adaptive):
    cl = cells(split)
    parts = Parallel(n_jobs=N_JOBS)(delayed(evaluate_cell_fused)(
        groups[c], c, ATT, ONSET_MODES, TWIN_KW, (1, 4, 10, 24),
        extra_cases=ocv_cases(c.split("/")[0]) if adaptive else None, case_hook=case_hook) for c in cl)
    return pd.DataFrame([r for p in parts for r in p])
SAVED = {s: OUT_DIR / f"of_{s}_scores.parquet" for s in ("train", "val", "test")}
t0 = time.time()
data = {}
for s in ("train", "val", "test"):
    if SAVED[s].is_file() and not os.environ.get("RESCORE"):
        data[s] = pd.read_parquet(SAVED[s])
    else:
        data[s] = score(s, adaptive=(s == "test")); data[s].to_parquet(SAVED[s], index=False)
    print(f"{s}: {data[s].cell.nunique()} cells, {len(data[s]):,} rows ({time.time() - t0:.0f} s)")"""),
md("## 2. The fused detector of Notebook 45, per dataset"),
code("""fval = pd.read_parquet(OUTPUTS / "m3_fused" / "fused_val_scores.parquet")
DET = {ds: calibrate(g[g["mode"] == "clean"].assign(repeat=lambda d: d[REPEAT[ds]]), ("twin", "soc_check", "repeat"), BUDGET)
       for ds, g in fval.groupby("dataset")}
for ds, d in DET.items():
    assert abs(d.union_fpr - CFG["detectors"][ds]["union_fpr"]) < 1e-9, ds
def with_alarm(df):
    out = []
    for ds, g in df.groupby("dataset"):
        g = g.assign(repeat=g[REPEAT[ds]])
        w = DET[ds].which(g)
        out.append(g.assign(fused=DET[ds].score(g), alarm=w.any(axis=1).to_numpy(),
                            **{f"alarm_{c}": w[c].to_numpy() for c in w.columns}))
    return pd.concat(out)
data = {s: with_alarm(d) for s, d in data.items()}
te = data["test"]
print("clean test false alarms:", te[te["mode"] == "clean"].groupby("dataset").alarm.mean().round(4).to_dict())"""),
md("## 3. The OCV-consistent attacker against the fused detector (test cells)"),
code("""rows = []
for ds, g in te.groupby("dataset"):
    cl = g[g["mode"] == "clean"]
    for m, gg in g[g.attack == "ocv_consistent_pct"].groupby("magnitude"):
        rows.append({"dataset": ds, "gain_pct": m, "n": len(gg),
                     **{f"auc_{d}": roc_auc(cl[d].dropna(), gg[d].dropna()) for d in ("fused", "twin", "soc_check", "repeat")},
                     "rate_fused": float(gg.alarm.mean()),
                     **{f"rate_{c}": float(gg[f"alarm_{c}"].mean()) for c in ("twin", "soc_check", "repeat")}})
ocv = pd.DataFrame(rows); ocv.to_csv(OUT_DIR / "ocv_consistent_fused.csv", index=False)
pd.set_option("display.width", 250); print(ocv.round(3).to_string(index=False))"""),
md("## 4. Diagnosis (M5) without a known onset, on the fused detector's alarms"),
code("""BF = [c for c in te.columns if c.startswith("bf_")]
FEATS = BF + ["twin", "soc_check", "repeat_distance", "repeat_norm"]
def fam(a):
    return "replay" if str(a).startswith("replay") else a
tr = pd.concat([data["train"], data["val"]])
tr = tr[(tr["mode"] != "clean") & (tr.attack != "ocv_consistent_pct")].assign(family=lambda d: d.attack.map(fam))
clf = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05, random_state=0, class_weight="balanced").fit(tr[FEATS], tr.family)
tst = te[(te["mode"] != "clean") & (te.attack != "ocv_consistent_pct")].assign(family=lambda d: d.attack.map(fam))
tst = tst.assign(pred=clf.predict(tst[FEATS]))
al = tst[tst.alarm]
summ = {"train_cycles": len(tr), "test_attacked": len(tst), "test_alarmed": len(al),
        "acc_on_alarms": accuracy_score(al.family, al.pred), "balanced_acc_on_alarms": balanced_accuracy_score(al.family, al.pred),
        "macro_f1_on_alarms": f1_score(al.family, al.pred, average="macro"),
        "acc_all_attacked": accuracy_score(tst.family, tst.pred), "balanced_acc_all_attacked": balanced_accuracy_score(tst.family, tst.pred)}
print({k: round(v, 3) if isinstance(v, float) else v for k, v in summ.items()})
by = al.assign(true_family=al.family).groupby(["dataset", "true_family"]).apply(lambda g: pd.Series({"n": len(g), "accuracy": float((g.pred == g.family).mean()),
                                                                   "most_common_wrong": g.pred[g.pred != g.family].mode().iloc[0] if (g.pred != g.family).any() else ""}))
by_mode = al.groupby("mode").apply(lambda g: float((g.pred == g.family).mean())).rename("accuracy")
labels = sorted(al.family.unique())
cm = pd.DataFrame(confusion_matrix(al.family, al.pred, labels=labels, normalize="true"), index=labels, columns=labels)
by.to_csv(OUT_DIR / "m5_onset_free_by_family.csv"); cm.to_csv(OUT_DIR / "m5_onset_free_confusion.csv")
print(by.round(3).to_string()); print(); print(by_mode.round(3).to_string()); print(); print(cm.round(2).to_string())"""),
md("## 5. Repair (M6) without a known onset, on alarmed voltage attacks"),
code("""KIND_OF = {"voltage_bias_mV": "debias", "voltage_drift_mV": "detrend", "voltage_freeze": "predict", "replay": "predict"}
v_al = tst[tst.attack.isin(VOLTAGE_FAMILIES) & tst.alarm & tst.rmse_predict_mV.notna()].copy()
kinds = v_al.pred.map(KIND_OF).fillna("none")             # a voltage attack diagnosed as a current family is left as received
v_al["rmse_chosen_mV"] = [r[f"rmse_{k}_mV"] if k != "none" else r["rmse_received_mV"] for k, (_, r) in zip(kinds, v_al.iterrows())]
COLS = {"rmse_received_mV": "received", "rmse_hold_mV": "hold", "rmse_predict_mV": "predict", "rmse_debias_mV": "debias",
        "rmse_detrend_mV": "detrend", "rmse_chosen_mV": "chosen_by_M5"}
agg = {"n": ("cell", "size"), "onset_err_median": ("onset_err_frac", "median"), **{v: (k, "median") for k, v in COLS.items()},
       "chosen_better_than_received": ("rmse_chosen_mV", lambda x: float((x < v_al.loc[x.index, "rmse_received_mV"]).mean()))}
overall = v_al.groupby("attack").agg(**agg)
rep = v_al.groupby(["attack", "magnitude"]).agg(**agg)
rep.to_csv(OUT_DIR / "m6_onset_free_repair.csv"); overall.to_csv(OUT_DIR / "m6_onset_free_overall.csv")
print(overall.round(2).to_string()); print(); print(rep.round(2).to_string())"""),
code("""fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
for ds, c in (("HUST", "C0"), ("XJTU", "C1")):
    g = ocv[ocv.dataset == ds].sort_values("gain_pct")
    axes[0].plot(g.gain_pct, g.auc_fused, "-o", color=c, label=f"{ds} fused AUC")
    axes[0].plot(g.gain_pct, g.rate_fused, "--s", color=c, label=f"{ds} fused alarm rate")
axes[0].set_xscale("log"); axes[0].set_xlabel("OCV-consistent current gain (%)"); axes[0].set_ylim(0, 1.02); axes[0].grid(alpha=0.3)
axes[0].legend(fontsize=8); axes[0].set_title("Adaptive attacker vs fused detector (test cells)")
x = np.arange(len(overall)); w = 0.27
for k, (col, lab) in enumerate((("received", "received"), ("predict", "twin prediction"), ("chosen_by_M5", "repair chosen by the diagnosis"))):
    axes[1].bar(x + (k - 1) * w, overall[col], w, label=lab)
axes[1].set_xticks(x, overall.index, rotation=20, ha="right"); axes[1].set_yscale("log"); axes[1].set_ylabel("median RMSE over the attacked span (mV)")
axes[1].legend(fontsize=8); axes[1].grid(alpha=0.3, axis="y"); axes[1].set_title("Onset-free repair of alarmed voltage attacks")
plt.tight_layout(); plt.savefig(OUT_DIR / "onset_free_m5_m6.png", dpi=150); plt.close(); display(Image(OUT_DIR / "onset_free_m5_m6.png"))
(OUT_DIR / "onset_free_report.md").write_text("\\n".join([
    "# Onset-free diagnosis, repair and the adaptive attacker under the fused detector (Notebook 49)", "",
    "## OCV-consistent attacker (test cells)", "```", ocv.round(3).to_string(index=False), "```", "",
    "## M5 without a known onset", "```", json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in summ.items()}, indent=1), "```",
    "```", by.round(3).to_string(), "```", "", "By onset mode:", "```", by_mode.round(3).to_string(), "```", "",
    "Confusion (rows: true, normalised):", "```", cm.round(2).to_string(), "```", "",
    "## M6 without a known onset (alarmed voltage attacks; median RMSE over the truly attacked span, mV; by attack, then by magnitude)", "```", overall.round(2).to_string(), "```",
    "```", rep.round(2).to_string(), "```"]))
print("✓ report:", OUT_DIR / "onset_free_report.md")"""),
]
nb = nbf.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"}})
nbf.write(nb, Path(__file__).resolve().parents[1] / "notebooks" / "49_onset_free_diagnosis_repair_adaptive.ipynb")
print("wrote notebooks/49_onset_free_diagnosis_repair_adaptive.ipynb")
