"""Generate notebooks/15_m4_m5_real_diagnosis.ipynb (runs locally on the real-data bundle)."""
from pathlib import Path
import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
md("""# M4 v2 + M5 v2: Explaining and Diagnosing Alarms on Real Data

Inputs are the per-cycle outputs of the physics twin (Notebook 14) on real recordings: detector scores (`twin`, `arx`, `limits`) and the physical signature of the twin residual after the attack onset (signed shift in mV and in standard deviations, slope, correlation with current and with accumulated charge, change in voltage variability, twin fit error).

* **M4** — is the cycle tampered (any attack) or clean?
* **M5** — which attack family, and which subsystem (voltage sensor, current sensor, CAN bus freeze, coordinated)?
* **Two views** — the statistical view (M5 classifier) and a physical view (rules on the twin residual signature, thresholds learned from clean training cycles) must agree; disagreement is escalated to a human.

**Class balance.** The study creates many attacked versions of each clean cycle, so classes are weighted to balance them, and M4's decision threshold is set from cell-grouped cross-validated probabilities on training cells (5 % false alarms). An earlier run without balancing flagged most clean test cycles while reporting high accuracy; that run is superseded by this one.

**Protocol.** Training cells only for fitting, with **cross-validation grouped by cell** (no cell in both folds); test cells scored once. M5 is reported on the test cycles the twin detector actually flagged (a BMS only diagnoses alarms) and on all attacked cycles."""),
code("""import sys, os, time, warnings
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
warnings.filterwarnings("ignore")
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, confusion_matrix
from sklearn.inspection import permutation_importance

repo_root = Path.cwd().resolve()
repo_root = repo_root if (repo_root / "src").is_dir() else repo_root.parent
sys.path.insert(0, str(repo_root / "src"))
from battery_loader.bundle import load_bundle
from battery_loader.detect import evaluate_cell, ORIGIN, threshold_at_fpr
BUNDLE = Path(os.environ.get("REAL_BUNDLE", repo_root / "outputs" / "real_bundle"))   # override only for dry runs
OUT_DIR = Path(os.environ.get("REAL_OUT", repo_root / "outputs")) / "m4_m5_v2"
OUT_DIR.mkdir(parents=True, exist_ok=True)
MAX_EVAL = int(os.environ.get("MAX_EVAL_CYCLES", 8))
b = load_bundle(BUNDLE)
audit = pd.DataFrame(b.manifest["audit"])
timed = set(audit.loc[audit.time_source.isin(["recorded", "recorded_stitched"]), "cell"])
stream_cells = set(b.streams.cell)
def cells(split):
    return [c for c in b.manifest["splits"].get(split, []) if c in timed and c in stream_cells
            and c.split("/")[0] in ("HUST", "XJTU", "Farasis")]
import json
_cfg = Path(os.environ.get("REAL_OUT", repo_root / "outputs")) / "m3_v2" / "twin_config.json"
twin_kw = json.loads(_cfg.read_text())["twin_kw"] if _cfg.is_file() else dict(hysteresis=False)   # chosen on validation in Notebook 14
t0 = time.time()
data = {s: pd.DataFrame([r for c in cells(s) for r in evaluate_cell(b.streams, c, twin_kw=twin_kw,
                                                                    max_eval_cycles=MAX_EVAL, features=True)])
        for s in ("train", "val", "test")}
for s, d in data.items():
    d["origin"] = d.attack.map(ORIGIN)
    d["tampered"] = (d.attack != "clean").astype(int)
FEATS = ["twin", "arx", "limits", "res_shift_mV", "res_shift_z", "res_slope_mV_per_min", "res_std_ratio",
         "res_corr_current", "res_corr_charge", "v_std_ratio", "twin_fit_rmse_mV"]
print(f"✓ Features for {', '.join(f'{s}: {d.cell.nunique()} cells / {len(d):,} cycles' for s, d in data.items())} "
      f"({time.time() - t0:.0f} s)")"""),
md("## 1. Cell-grouped cross-validation on training cells"),
code("""tr = pd.concat([data["train"], data["val"]], ignore_index=True)   # validation cells join training for the final fit
def cv(target, model_fn, frame=tr, k=5, proba=False):
    gkf = GroupKFold(n_splits=min(k, frame.cell.nunique()))
    pred = np.empty(len(frame), dtype=float if proba else object)
    for a, bb in gkf.split(frame[FEATS], frame[target], frame.cell):
        m = model_fn().fit(frame[FEATS].iloc[a], frame[target].iloc[a])
        pred[bb] = m.predict_proba(frame[FEATS].iloc[bb])[:, 1] if proba else m.predict(frame[FEATS].iloc[bb])
    return pred
clf = lambda: HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0, class_weight="balanced")
cv_p4 = cv("tampered", clf, proba=True)
M4_THRESHOLD = float(np.quantile(cv_p4[tr.tampered.to_numpy() == 0], 0.95))   # 5 % false alarms in training CV
cv_m4 = (cv_p4 >= M4_THRESHOLD).astype(int)
cv_fam = cv("attack", clf)
cv_org = cv("origin", clf)
from sklearn.metrics import balanced_accuracy_score
print(f"M4 tampered-vs-clean, grouped CV: AUC {roc_auc_score(tr.tampered, cv_p4):.3f}, threshold {M4_THRESHOLD:.3f}, "
      f"false alarms {cv_m4[tr.tampered.to_numpy() == 0].mean():.3f}, detection {cv_m4[tr.tampered.to_numpy() == 1].mean():.3f}")
print(f"M5 family accuracy {accuracy_score(tr.attack, cv_fam):.3f} (macro-F1 {f1_score(tr.attack, cv_fam, average='macro'):.3f}); "
      f"origin accuracy {accuracy_score(tr.origin, cv_org):.3f} (macro-F1 {f1_score(tr.origin, cv_org, average='macro'):.3f})")"""),
md("## 2. Held-out test cells (scored once)"),
code("""te = data["test"].copy()
m4 = clf().fit(tr[FEATS], tr.tampered)
m5f = clf().fit(tr[FEATS], tr.attack)
m5o = clf().fit(tr[FEATS], tr.origin)
te["p_tampered"] = m4.predict_proba(te[FEATS])[:, 1]
te["m4_pred"] = (te.p_tampered >= M4_THRESHOLD).astype(int)
te["fam_pred"] = m5f.predict(te[FEATS])
te["org_pred"] = m5o.predict(te[FEATS])

# alarms: twin detector at 1 % false alarms on clean validation cycles (per dataset)
thr = {ds: threshold_at_fpr(g[g.attack == "clean"].twin, 0.01) for ds, g in data["val"].groupby("dataset")}
te["alarm"] = te.apply(lambda r: r.twin > thr.get(r.dataset, np.inf), axis=1)

clean = te.tampered == 0
m4_res = {"balanced_accuracy": balanced_accuracy_score(te.tampered, te.m4_pred), "auc": roc_auc_score(te.tampered, te.p_tampered),
          "false_alarm_rate": float(te.m4_pred[clean].mean()), "detection_rate": float(te.m4_pred[~clean].mean())}
att = te[~clean]
fl = att[att.alarm]
m5_res = {"family_balanced_acc_all_attacks": balanced_accuracy_score(att.attack, att.fam_pred),
          "family_acc_all_attacks": accuracy_score(att.attack, att.fam_pred),
          "origin_acc_all_attacks": accuracy_score(att.origin, att.org_pred),
          "family_acc_on_alarms": accuracy_score(fl.attack, fl.fam_pred) if len(fl) else np.nan,
          "origin_acc_on_alarms": accuracy_score(fl.origin, fl.org_pred) if len(fl) else np.nan,
          "alarmed_attacked_cycles": int(len(fl)), "attacked_cycles": int(len(att))}
print("M4 (test):", {k: round(v, 3) for k, v in m4_res.items()})
print("M5 (test):", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in m5_res.items()})
by_mag = att.groupby(["attack", "magnitude"]).apply(lambda g: pd.Series({
    "M4 detected": g.m4_pred.mean(), "origin correct": (g.org_pred == g.origin).mean()})).round(3)
print(by_mag.to_string())"""),
md("""## 3. Two views: statistical (M5) vs physical (twin residual signature)

* **Statistical view:** the M5 origin classifier (gradient boosting on all signals, including detector scores).
* **Physical view:** a depth-3 decision tree on the twin's physical residual signature only (shift in mV and in standard deviations, slope, correlation with current and with charge, voltage-variability change), trained on training cells. Being shallow, it reads as a handful of physical rules (printed below).

Agreement is measured on clean test cycles and on attacked test cycles the detector flagged. COORDINATED attacks count as current-sensor faults for this comparison."""),
code("""from sklearn.tree import DecisionTreeClassifier, export_text
PHYS = ["res_shift_mV", "res_shift_z", "res_slope_mV_per_min", "res_corr_current", "res_corr_charge", "v_std_ratio"]
phys_target = tr.origin.replace({"COORDINATED": "SENSOR_CURRENT"})
phys_tree = DecisionTreeClassifier(max_depth=3, class_weight="balanced", random_state=0).fit(tr[PHYS], phys_target)
print(export_text(phys_tree, feature_names=PHYS, decimals=2))
te["org_physical"] = phys_tree.predict(te[PHYS])
stat = te.org_pred.replace({"COORDINATED": "SENSOR_CURRENT"})
te["two_views_agree"] = stat == te.org_physical
agree_alarm = te[te.alarm | (te.tampered == 0)]
agreement = agree_alarm.groupby(agree_alarm.origin.replace({"COORDINATED": "SENSOR_CURRENT"})).two_views_agree.mean().round(3)
print(f"Two-view agreement on clean cycles and alarmed attacks: {agree_alarm.two_views_agree.mean():.3f}")
print(agreement.to_string())
both_right = (agree_alarm.two_views_agree & (stat.loc[agree_alarm.index] == agree_alarm.origin.replace({"COORDINATED": "SENSOR_CURRENT"}))).mean()
print(f"Both views agree and are correct: {both_right:.3f}")"""),
md("## 4. Which signals drive the decisions (permutation importance on test)"),
code("""imp = permutation_importance(m4, te[FEATS], te.tampered, n_repeats=5, random_state=0, scoring="roc_auc")
imp_df = pd.DataFrame({"feature": FEATS, "importance": imp.importances_mean}).sort_values("importance", ascending=False)
print(imp_df.round(4).to_string(index=False))
fig, axes = plt.subplots(1, 2, figsize=(15, 5))
axes[0].barh(imp_df.feature[::-1], imp_df.importance[::-1]); axes[0].set_title("M4: permutation importance (drop in test AUC)")
labs = sorted(te.origin.unique())
cm = confusion_matrix(fl.origin, fl.org_pred, labels=labs) if len(fl) else np.zeros((len(labs), len(labs)))
axes[1].imshow(cm, cmap="Blues"); axes[1].set_xticks(range(len(labs)), labs, rotation=35, ha="right"); axes[1].set_yticks(range(len(labs)), labs)
for (r_, c_), v in np.ndenumerate(cm):
    axes[1].text(c_, r_, int(v), ha="center", va="center", fontsize=8)
axes[1].set_title("M5 origin on alarmed test cycles (rows true, columns predicted)")
plt.tight_layout(); plt.savefig(OUT_DIR / "m4_m5_v2_results.png", dpi=150); plt.close()
report = ["# M4 v2 / M5 v2 on real data", "",
          f"Cell-grouped CV (train+val cells): M4 AUC {roc_auc_score(tr.tampered, cv_p4):.3f}, false alarms {cv_m4[tr.tampered.to_numpy() == 0].mean():.3f}, "
          f"detection {cv_m4[tr.tampered.to_numpy() == 1].mean():.3f}; "
          f"M5 family {accuracy_score(tr.attack, cv_fam):.3f}, origin {accuracy_score(tr.origin, cv_org):.3f}.", "",
          "## Test", f"M4: {m4_res}", f"M5: {m5_res}", "", "```", by_mag.to_string(), "```", "",
          f"Two-view agreement (clean + alarmed): {agree_alarm.two_views_agree.mean():.3f}", "```", agreement.to_string(), "```", "",
          "## Permutation importance (M4, test AUC)", "```", imp_df.round(4).to_string(index=False), "```"]
(OUT_DIR / "m4_m5_v2_report.md").write_text("\\n".join(report))
te.to_parquet(OUT_DIR / "m4_m5_v2_test.parquet", index=False)
print("✓ Report:", OUT_DIR / "m4_m5_v2_report.md")"""),
]
nb = nbf.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"}})
nbf.write(nb, Path(__file__).resolve().parents[1] / "notebooks" / "15_m4_m5_real_diagnosis.ipynb")
print("wrote notebooks/15_m4_m5_real_diagnosis.ipynb")
