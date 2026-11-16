"""Generate notebooks/32_unknown_attack_family.ipynb (runs locally on the real-data bundle)."""
from pathlib import Path
import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
md("""# An "Unknown" Output for the Attack-Family Classifier

The M5 classifier must name one of the six attack families it was trained on, so a new kind of attack is forced into one of them. This notebook adds an *unknown* output: the classifier's highest class probability must reach a confidence threshold, otherwise the cycle is reported as unknown and referred to an operator.

**Test by leaving one family out.** For each of the six families in turn:

1. train M5 on the attacked cycles of the **other five** families of the training and validation cells (the same twin-residual features as Notebook 15, gradient boosting with balanced classes);
2. set the confidence threshold with cell-grouped cross-validation on those training cells, so that 5 % of the correctly alarmed known-family cycles are rejected (other rejection levels are reported as a sensitivity);
3. on the held-out test cells, take the cycles the twin detector flags (alarm threshold: 1 % false alarms on clean validation cycles, per dataset, as in Notebook 15), and count for the **left-out family** how often it is rejected as unknown against how often it is given a wrong known name, and for the **known families** how often they are wrongly rejected and how accurate the accepted names are.

Without the unknown output every cycle of the left-out family is necessarily misnamed."""),
code("""import sys, os, time, warnings
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from joblib import Parallel, delayed
from IPython.display import Image, display
warnings.filterwarnings("ignore")
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold

repo_root = Path.cwd().resolve()
repo_root = repo_root if (repo_root / "src").is_dir() else repo_root.parent
sys.path.insert(0, str(repo_root / "src"))
import json
from battery_loader.bundle import load_bundle
from battery_loader.detect import evaluate_cell, threshold_at_fpr, ATTACKS
OUTPUTS = Path(os.environ.get("REAL_OUT", repo_root / "outputs"))
OUT_DIR = OUTPUTS / "m5_unknown"
OUT_DIR.mkdir(parents=True, exist_ok=True)
N_JOBS = int(os.environ.get("N_JOBS", max(1, (os.cpu_count() or 2) - 1)))
MAX_EVAL = int(os.environ.get("MAX_EVAL_CYCLES", 8))
TWIN_KW = json.loads((OUTPUTS / "m3_v2" / "twin_config.json").read_text())["twin_kw"]
b = load_bundle(os.environ.get("REAL_BUNDLE", repo_root / "outputs" / "real_bundle"))
audit = pd.DataFrame(b.manifest["audit"])
timed = set(audit.loc[audit.time_source.isin(["recorded", "recorded_stitched"]), "cell"])
STREAM_CELLS = set(b.streams.cell.unique())
def cells(split):
    return [c for c in b.manifest["splits"].get(split, []) if c in timed and c in STREAM_CELLS and c.split("/")[0] in ("HUST", "XJTU")]
t0 = time.time()
data = {}
for s in ("train", "val", "test"):
    cl = cells(s); groups = {c: g for c, g in b.streams[b.streams.cell.isin(cl)].groupby("cell")}
    parts = Parallel(n_jobs=N_JOBS)(delayed(evaluate_cell)(groups[c], c, twin_kw=TWIN_KW, max_eval_cycles=MAX_EVAL, features=True) for c in cl)
    data[s] = pd.DataFrame([r for p in parts for r in p])
FEATS = ["twin", "arx", "limits", "res_shift_mV", "res_shift_z", "res_slope_mV_per_min", "res_std_ratio",
         "res_corr_current", "res_corr_charge", "v_std_ratio", "twin_fit_rmse_mV"]
FAMS = list(ATTACKS)
print({s: f"{d.cell.nunique()} cells, {len(d):,} cycles" for s, d in data.items()}, f"({time.time() - t0:.0f} s)")"""),
code("""tr = pd.concat([data["train"], data["val"]], ignore_index=True)
tr = tr[tr.attack != "clean"].reset_index(drop=True)
thr = {ds: threshold_at_fpr(g[g.attack == "clean"].twin, 0.01) for ds, g in data["val"].groupby("dataset")}
te = data["test"]; te = te[te.attack != "clean"].copy()
te["alarm"] = te.apply(lambda r: r.twin > thr.get(r.dataset, np.inf), axis=1)
tr["alarm"] = tr.apply(lambda r: r.twin > thr.get(r.dataset, np.inf), axis=1)
al = te[te.alarm]
print(f"training attacked cycles {len(tr):,} ({int(tr.alarm.sum()):,} alarmed); alarmed test attacked cycles {len(al):,}")
print(al.attack.value_counts().to_string())
clf = lambda: HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0, class_weight="balanced")
LEVELS = (0.02, 0.05, 0.10, 0.20)
def run(held):
    known = [f for f in FAMS if f != held]
    t = tr[tr.attack.isin(known)].reset_index(drop=True)
    oof = np.zeros((len(t), len(known)))
    for a, bb in GroupKFold(n_splits=5).split(t[FEATS], t.attack, t.cell):
        m = clf().fit(t[FEATS].iloc[a], t.attack.iloc[a]); oof[bb] = m.predict_proba(t[FEATS].iloc[bb])
    cls = list(clf().fit(t[FEATS], t.attack).classes_)
    oofmax = oof.max(1); ok = (np.array(cls)[oof.argmax(1)] == t.attack.to_numpy()) & t.alarm.to_numpy()
    model = clf().fit(t[FEATS], t.attack)
    p = model.predict_proba(al[FEATS]); mx = p.max(1); pred = np.array(model.classes_)[p.argmax(1)]
    rows = []
    for lev in LEVELS:
        tau = float(np.quantile(oofmax[ok], lev))
        rej = mx < tau
        is_h = (al.attack == held).to_numpy()
        kn = ~is_h
        wrong = pred[is_h]
        rows.append({"held_out": held, "reject_level": lev, "tau": tau, "n_held": int(is_h.sum()),
                     "held_rejected": float(rej[is_h].mean()) if is_h.any() else np.nan,
                     "held_misnamed": float((~rej[is_h]).mean()) if is_h.any() else np.nan,
                     "held_most_common_wrong_name": pd.Series(wrong[~rej[is_h]]).mode().iloc[0] if (~rej[is_h]).any() else "",
                     "n_known": int(kn.sum()), "known_wrongly_rejected": float(rej[kn].mean()),
                     "known_acc_accepted": float((pred[kn & ~rej] == al.attack.to_numpy()[kn & ~rej]).mean()),
                     "known_acc_forced": float((pred[kn] == al.attack.to_numpy()[kn]).mean())})
    return rows
res = pd.DataFrame([r for held in FAMS for r in run(held)])
res.to_csv(OUT_DIR / "unknown_by_family.csv", index=False)
main = res[res.reject_level == 0.05].set_index("held_out")
print(main.drop(columns="reject_level").round(3).to_string())
tot = res.groupby("reject_level").apply(lambda g: pd.Series({
    "held_rejected_mean": g.held_rejected.mean(), "held_rejected_pooled": (g.held_rejected * g.n_held).sum() / g.n_held.sum(),
    "known_wrongly_rejected_mean": g.known_wrongly_rejected.mean(), "known_acc_accepted_mean": g.known_acc_accepted.mean(),
    "known_acc_forced_mean": g.known_acc_forced.mean()}))
tot.to_csv(OUT_DIR / "unknown_by_level.csv"); print(); print(tot.round(3).to_string())"""),
code("""fig, ax = plt.subplots(figsize=(9, 4))
x = np.arange(len(FAMS)); w = 0.38
ax.bar(x - w / 2, main.loc[FAMS, "held_rejected"], w, label="left-out family rejected as unknown")
ax.bar(x + w / 2, main.loc[FAMS, "known_wrongly_rejected"], w, label="known families wrongly rejected")
ax.set_xticks(x, [f.replace("_", " ") for f in FAMS], rotation=25, ha="right"); ax.set_ylabel("share of alarmed test cycles"); ax.set_ylim(0, 1.05)
ax.legend(fontsize=8); ax.grid(axis="y", alpha=0.3); ax.set_title("Leave-one-family-out, 5 % rejection of known families in CV")
plt.tight_layout(); plt.savefig(OUT_DIR / "unknown.png", dpi=150); plt.close(); display(Image(OUT_DIR / "unknown.png"))
(OUT_DIR / "unknown_report.md").write_text("\\n".join([
    "# Unknown output for the M5 family classifier (Notebook 32)", "",
    f"Alarmed attacked test cycles: {len(al)}. Confidence threshold from cell-grouped CV (rejects 5 % of correctly alarmed known cycles).", "",
    "## Leave-one-family-out at 5 % rejection", "```", main.drop(columns="reject_level").round(3).to_string(), "```", "",
    "## Mean over left-out families by rejection level", "```", tot.round(3).to_string(), "```"]))
print("✓ report:", OUT_DIR / "unknown_report.md")"""),
]
nb = nbf.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"}})
nbf.write(nb, Path(__file__).resolve().parents[1] / "notebooks" / "32_unknown_attack_family.ipynb")
print("wrote notebooks/32_unknown_attack_family.ipynb")
