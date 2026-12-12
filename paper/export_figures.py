"""Write the figure files used by paper/main.tex.

    python3 paper/export_figures.py

Diagrams are drawn by the SVG functions in paper/diagrams.py and
converted to vector PDF with rsvg-convert (brew install librsvg); plots are copied
from the saved pipeline outputs. Each figure file holds only that figure.
"""
import csv
import importlib.util
import re
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper" / "figures"

spec = importlib.util.spec_from_file_location("builder", ROOT / "paper" / "diagrams.py")
builder = importlib.util.module_from_spec(spec)
spec.loader.exec_module(builder)

CITES = {"murlidharan,naseri": "[2, 3]"}
DIAGRAMS = {"threat_model": builder.svg_threat, "framework": builder.svg_framework}
PLOTS = {"qv_curves.png": "outputs/paper_figures/qv_curves.png",
         "soh_results.png": "outputs/paper_figures/soh_results.png",
         "residual_example.png": "outputs/paper_figures/residual_example.png",
         "robustness.png": "outputs/paper_figures/robustness.png",
         "diagnosis.png": "outputs/paper_figures/diagnosis.png",
         "ekf_vs_twin.png": "outputs/paper_figures/ekf_vs_twin.png",
         "soh_gate.png": "outputs/paper_figures/soh_gate.png",
         "tier_c_drift.png": "outputs/paper_figures/tier_c_drift.png",
         "ekf_tradeoff.png": "outputs/paper_figures/ekf_tradeoff.png",
         "long_drift.png": "outputs/paper_figures/long_drift.png",
         "onset_free.png": "outputs/paper_figures/onset_free.png"}


def auc_table():
    """Table of detection AUC, written from outputs/m3_v2/m3_v2_test_detection.csv."""
    rows = {(r["dataset"], r["attack"], float(r["magnitude"])): r
            for r in csv.DictReader(open(ROOT / "outputs/m3_v2/m3_v2_test_detection.csv")) if r["twin_auc"]}
    fams = [("voltage_bias_mV", "V bias (mV)"), ("voltage_drift_mV", "V drift (mV)"),
            ("current_gain_pct", "I gain (\\%)"), ("current_offset_pct", "I offset (\\%)"),
            ("coordinated_pct", "Coordinated (\\%)"), ("voltage_freeze", "V freeze")]
    cols = ("twin_auc", "ekf_auc", "arx_auc", "limits_auc")
    lines = ["\\begin{tabular}{llrrrrrrrr}", "\\hline",
             "Attack & Mag. & \\multicolumn{4}{c}{HUST} & \\multicolumn{4}{c}{XJTU}\\\\",
             " & & Twin & EKF & ARX & Limits & Twin & EKF & ARX & Limits\\\\", "\\hline"]
    for fam, label in fams:
        mags = sorted({m for (_, a, m) in rows if a == fam})
        for m in mags:
            cells = []
            for ds in ("HUST", "XJTU"):
                r = rows[(ds, fam, m)]
                best = max(float(r[c]) for c in cols)
                cells += [f"\\textbf{{{float(r[c]):.2f}}}" if float(r[c]) == best else f"{float(r[c]):.2f}"
                          for c in cols]
            mag = "-" if fam == "voltage_freeze" else f"{m:g}"
            lines.append(" & ".join([label if m == mags[0] else "", mag] + cells) + "\\\\")
    lines += ["\\hline", "\\end{tabular}"]
    (ROOT / "paper" / "auc_table.tex").write_text("\n".join(lines) + "\n")


def onset_table():
    """HUST detection AUC with and without a known onset, from outputs/m3_onset/onset_vs_known_onset.csv."""
    names = {"voltage_bias_mV": "V bias", "voltage_drift_mV": "V drift", "current_gain_pct": "I gain",
             "current_offset_pct": "I offset", "coordinated_pct": "Coordinated", "voltage_freeze": "V freeze"}
    units = {"voltage_bias_mV": " mV", "voltage_drift_mV": " mV", "current_gain_pct": "\\%",
             "current_offset_pct": "\\%", "coordinated_pct": "\\%", "voltage_freeze": ""}
    src = ROOT / "outputs/m3_onset/onset_vs_known_onset.csv"
    rows = [r for r in csv.DictReader(open(src)) if r["dataset"] == "HUST"]
    cols = ["twin known onset", "twin fixed30", "twin start", "twin random", "twin earlier", "EKF known onset",
            "EKF start"]
    lines = ["\\begin{tabular}{lrrrrrrr}", "\\hline",
             " & \\multicolumn{5}{c}{Twin} & \\multicolumn{2}{c}{EKF}\\\\",
             "Attack & Known & 30\\% & Start & Random & Earlier & Known & Start\\\\", "\\hline"]
    for r in rows:
        mag = "" if r["attack"] == "voltage_freeze" else f" {float(r['magnitude']):g}{units[r['attack']]}"
        lines.append(" & ".join([names[r["attack"]] + mag] + [f"{float(r[c]):.2f}" for c in cols]) + "\\\\")
    lines += ["\\hline", "\\end{tabular}"]
    (ROOT / "paper" / "onset_table.tex").write_text("\n".join(lines) + "\n")


def baseline_table():
    """Mean onset-free AUC and clean false alarms of every detector, from outputs/m3_baselines."""
    auc = list(csv.DictReader(open(ROOT / "outputs/m3_baselines/baseline_mean_auc.csv")))
    fa = {}
    for r in csv.DictReader(open(ROOT / "outputs/m3_baselines/baseline_test_detection.csv")):
        if r["mode"] == "clean":
            fa[(r["dataset"], r["detector"])] = float(r["rate"])
    order = ["Twin (proposed)", "SoC check", "EKF (original)", "EKF (tuned)", "bias EKF (tuned)", "isolation forest"]
    label = {"Twin (proposed)": "Twin", "SoC check": "SoC check", "EKF (original)": "EKF, default",
             "EKF (tuned)": "EKF, tuned", "bias EKF (tuned)": "Bias EKF, tuned", "isolation forest": "Isolation forest"}
    get = {(r["dataset"], r["detector"]): r for r in auc}
    lines = ["\\begin{tabular}{lrrrrrrr}", "\\hline",
             " & \\multicolumn{5}{c}{HUST} & \\multicolumn{2}{c}{XJTU}\\\\",
             "Detector & 30\\% & Start & Random & Earlier & FA & Start & FA\\\\", "\\hline"]
    for d in order:
        h, x = get[("HUST", d)], get[("XJTU", d)]
        vals = [h["fixed30"], h["start"], h["random"], h["earlier"]]
        cells = [f"{float(v):.2f}" for v in vals] + [f"{100 * fa[('HUST', d)]:.1f}\\%", f"{float(x['start']):.2f}",
                                                   f"{100 * fa[('XJTU', d)]:.1f}\\%"]
        lines.append(" & ".join([label[d]] + cells) + "\\\\")
    lines += ["\\hline", "\\end{tabular}"]
    (ROOT / "paper" / "baseline_table.tex").write_text("\n".join(lines) + "\n")


def string_table():
    """Mean AUC (over three onsets) of the string detectors on held-out simulated strings, from outputs/m3_string."""
    import json
    rows = list(csv.DictReader(open(ROOT / "outputs/m3_string/string_mean_auc.csv")))
    fa = json.load(open(ROOT / "outputs/m3_string/string_config.json"))["clean_false_alarms_main"]
    names = {"voltage_bias_mV": "V bias", "voltage_drift_mV": "V drift", "voltage_freeze": "V freeze",
             "current_gain_pct": "I gain", "current_offset_pct": "I offset",
             "coordinated_pct, pack sensor independent": "Coord., pack sensor indep.",
             "coordinated_pct, pack frame rewritten": "Coord., pack frame rewritten"}
    units = {"voltage_bias_mV": " mV", "voltage_drift_mV": " mV", "current_gain_pct": "\\%",
             "current_offset_pct": "\\%"}
    order = list(names)
    rows.sort(key=lambda r: (order.index(r["attack"]), float(r["magnitude"])))
    cols = ["twin", "soc_check", "neighbour", "string_sum"]
    lines = ["\\begin{tabular}{lrrrr}", "\\hline",
             "Attack & Twin & SoC check & Neighbour & String sum\\\\", "\\hline"]
    for r in rows:
        a = r["attack"]
        if a == "voltage_freeze":
            mag = ""
        elif a.startswith("coord"):
            mag = f" {float(r['magnitude']):g}\\%"
        else:
            mag = f" {float(r['magnitude']):g}{units[a]}"
        lines.append(" & ".join([names[a] + mag] + [f"{float(r[c]):.2f}" for c in cols]) + "\\\\")
    flagged = " & ".join(f"{100 * fa[c]:.1f}\\%" for c in cols)
    lines += ["\\hline", "Clean cycles flagged & " + flagged + "\\\\", "\\hline", "\\end{tabular}"]
    (ROOT / "paper" / "string_table.tex").write_text("\n".join(lines) + "\n")


def adaptive_table():
    """Detection rates of the OCV-consistent and replay attackers (stored cycles), from outputs/m3_adaptive."""
    rows = list(csv.DictReader(open(ROOT / "outputs/m3_adaptive/adaptive_test_detection.csv")))
    get = {(r["dataset"], r["attack"], float(r["magnitude"])): r for r in rows}
    names = {"ocv_consistent_pct": "OCV-consistent gain", "replay_v": "Replay V", "replay_vi": "Replay V+I"}
    spec = [("ocv_consistent_pct", m) for m in (0.5, 1, 2, 5, 10, 25)] + [("replay_v", 1), ("replay_v", 4),
                                                                          ("replay_vi", 1), ("replay_vi", 4)]
    lines = ["\\begin{tabular}{lrrrrrr}", "\\hline", " & \\multicolumn{3}{c}{HUST} & \\multicolumn{3}{c}{XJTU}\\\\",
             "Attack & Twin & SoC & Either & Twin & SoC & Either\\\\", "\\hline"]
    cl = {ds: get[(ds, "clean", 0.0)] for ds in ("HUST", "XJTU")}
    for a, m in spec:
        label = names[a] + (f" {m:g}\\%" if a.startswith("ocv") else f" (gap {m:g})")
        cells = []
        for ds in ("HUST", "XJTU"):
            r = get[(ds, a, float(m))]
            cells += [f"{100 * float(r[k]):.0f}\\%" for k in ("twin_rate", "soc_check_rate", "either_rate")]
        lines.append(" & ".join([label] + cells) + "\\\\")
    cells = []
    for ds in ("HUST", "XJTU"):
        cells += [f"{100 * float(cl[ds][k]):.1f}\\%" for k in ("twin_rate", "soc_check_rate", "either_rate")]
    lines += ["\\hline", " & ".join(["Clean cycles flagged"] + cells) + "\\\\", "\\hline", "\\end{tabular}"]
    (ROOT / "paper" / "adaptive_table.tex").write_text("\n".join(lines) + "\n")


def stealth_table():
    """Share of HUST runs alarmed within five attacked cycles by a stealth drift, from outputs/m3_adaptive."""
    rows = list(csv.DictReader(open(ROOT / "outputs/m3_adaptive/stealth_summary.csv")))
    get = {(float(r["rate_mV_per_cycle"]), r["strategy"]): r for r in rows}
    head = "Drift (mV per cycle) & Bias at 5th cycle (mV) & Oracle & Naive & Gated\\\\"
    lines = ["\\begin{tabular}{rrrrr}", "\\hline", head, "\\hline"]
    for rate in (0.0, 1.0, 2.0, 5.0, 10.0, 25.0):
        label = "0 (clean)" if rate == 0 else f"{rate:g}"
        bias = "-" if rate == 0 else f"{5 * rate:g}"
        share = [float(get[(rate, s)]["share_runs_alarmed_in_5"]) for s in ("oracle", "naive", "gated")]
        vals = [f"{100 * x:.0f}\\%" for x in share]
        lines.append(" & ".join([label, bias] + vals) + "\\\\")
    lines += ["\\hline", "\\end{tabular}"]
    (ROOT / "paper" / "stealth_table.tex").write_text("\n".join(lines) + "\n")


def more_cycles_table():
    """Mean onset-free AUC over the key settings by onset, on consecutive cycles and on random-walk cells."""
    base = ROOT / "outputs/m3_more_cycles"
    auc = {(r["dataset"], r["detector"]): r for r in csv.DictReader(open(base / "more_cycles_mean_auc.csv"))}
    det = list(csv.DictReader(open(base / "more_cycles_detection.csv")))
    fa = {(r["dataset"], r["detector"]): float(r["rate"]) for r in det if r["mode"] == "clean"}
    rw = {r["detector"]: r for r in csv.DictReader(open(base / "randomwalk_mean_auc.csv"))}
    rwfa = {r["detector"]: float(r["rate"]) for r in csv.DictReader(open(base / "randomwalk_false_alarms.csv"))}
    label = {"twin": "Twin", "ekf": "EKF, default", "arx": "ARX", "limits": "Range check"}
    lines = ["\\begin{tabular}{llrrrrr}", "\\hline", "Cells & Detector & 30\\% & Start & Random & Earlier & FA\\\\", "\\hline"]  # noqa: E501
    for name, ds in (("HUST", "HUST"), ("XJTU", "XJTU")):
        for d in ("twin", "ekf", "arx", "limits"):
            r = auc[(ds, d)]
            vals = [f"{float(r[k]):.2f}" for k in ("fixed30", "start", "random", "earlier")]
            lines.append(" & ".join([name if d == "twin" else "", label[d]] + vals + [f"{100 * fa[(ds, d)]:.1f}\\%"]) + "\\\\")  # noqa: E501
        lines.append("\\hline")
    for d in ("twin", "ekf", "arx", "limits"):
        r = rw[d]
        vals = [f"{float(r[k]):.2f}" for k in ("fixed30", "start", "random", "earlier")]
        lines.append(" & ".join(["XJTU random walk" if d == "twin" else "", label[d]] + vals + [f"{100 * rwfa[d]:.1f}\\%"]) + "\\\\")  # noqa: E501
    lines += ["\\hline", "\\end{tabular}"]
    (ROOT / "paper" / "more_cycles_table.tex").write_text("\n".join(lines) + "\n")


def tier_c_table():
    """Clean false alarms of the refitted and the frozen twin by SoH range, from outputs/m3_tier_c."""
    rows = {r["soh_range"]: r for r in csv.DictReader(open(ROOT / "outputs/m3_tier_c/tier_c_by_soh.csv"))}
    lines = ["\\begin{tabular}{lrrrrr}", "\\hline", "SoH range & Cycles & Cells & Twin & Combined & Frozen twin\\\\", "\\hline"]  # noqa: E501
    for k in (">95 %", "90 to 95 %", "85 to 90 %", "<85 %"):
        r = rows[k]
        pc = [f"{100 * float(r[c]):.1f}\\%" for c in ("twin", "combined", "frozen twin")]
        lines.append(" & ".join([k.replace(" %", "\\%"), f"{float(r['cycles']):.0f}", f"{float(r['cells']):.0f}"] + pc) + "\\\\")  # noqa: E501
    lines += ["\\hline", "\\end{tabular}"]
    (ROOT / "paper" / "tier_c_table.tex").write_text("\n".join(lines) + "\n")


def few_shot_table():
    """Cross-laboratory transfer RMSE against the number k of target training cells, from outputs/m2_few_shot."""
    rows = list(csv.DictReader(open(ROOT / "outputs/m2_few_shot/few_shot_summary.csv")))
    pairs = ["Stanford to HUST", "HUST to Stanford", "XJTU to Farasis", "Farasis to XJTU"]
    ks = ["0", "1", "2", "4", "8", "16"]
    head = "Transfer & " + " & ".join(f"$k={k}$" for k in ks) + " & Own\\\\"
    lines = ["\\begin{tabular}{lrrrrrrr}", "\\hline", head, "\\hline"]
    for pr in pairs:
        got = {r["k_cells"]: r for r in rows if r["pair"] == pr and r["mode"] == "pooled"}
        own = [r for r in rows if r["pair"] == pr][0]["in_dataset_rmse"]
        lines.append(" & ".join([pr.replace(" to ", " $\\to$ ")] + [f"{float(got[k]['mean']):.1f}" for k in ks]
                                + [f"{float(own):.1f}"]) + "\\\\")
    lines += ["\\hline", "\\end{tabular}"]
    (ROOT / "paper" / "few_shot_table.tex").write_text("\n".join(lines) + "\n")


def delay_table():
    """Detection share and median delay at 1 % target false alarms (twin alone, stored cycles), from outputs/m3_delay."""
    get = {(r["dataset"], r["detector"]): r for r in csv.DictReader(open(ROOT / "outputs/m3_delay/delay_summary.csv"))
           if abs(float(r["target_fa"]) - 0.01) < 1e-9}
    names = [("cycle_end", "End of cycle"), ("cusum", "Running CUSUM"), ("w5", "5 min window"),
             ("w10", "10 min window"), ("w20", "20 min window")]
    lines = ["\\begin{tabular}{lrrrrrr}", "\\hline", " & \\multicolumn{3}{c}{HUST} & \\multicolumn{3}{c}{XJTU}\\\\",
             "Detector & Detected & Delay (min) & Clean FA & Detected & Delay (min) & Clean FA\\\\", "\\hline"]
    for k, label in names:
        cells = [label]
        for ds in ("HUST", "XJTU"):
            r = get.get((ds, k))
            cells += ["-"] * 3 if r is None else [f"{100 * float(r['detected']):.0f}\\%", f"{float(r['median_delay_min']):.0f}",
                                                  f"{100 * float(r['clean_fa_test']):.1f}\\%"]
        lines.append(" & ".join(cells) + "\\\\")
    lines += ["\\hline", "\\end{tabular}"]
    (ROOT / "paper" / "delay_table.tex").write_text("\n".join(lines) + "\n")


def poison_table():
    """Gap-reconstruction error of the GRU imputer and the twin under poisoning, from outputs/m6_poison."""
    rows = list(csv.DictReader(open(ROOT / "outputs/m6_poison/poison_summary.csv")))
    get = {(float(r["poison_mV"]), float(r["fraction"]), int(r["gap_s"])): r for r in rows}
    head = "Poison & GRU 15 & GRU 30 & Twin 15 & Twin 30 & Twin, both 15 & Twin, both 30\\\\"
    lines = ["\\begin{tabular}{lrrrrrr}", "\\hline", head, "\\hline"]
    c15, c30 = get[(0.0, 0.0, 900)], get[(0.0, 0.0, 1800)]
    lines.append(" & ".join(["None", f"{float(c15['imputer_mean']):.1f}", f"{float(c30['imputer_mean']):.1f}",
                             f"{float(c15['twin_clean_history_mean']):.1f}", f"{float(c30['twin_clean_history_mean']):.1f}",  # noqa: E501
                             "-", "-"]) + "\\\\")
    for mv in (100.0, 250.0):
        for fr in (0.01, 0.05, 0.10):
            a, b = get[(mv, fr, 900)], get[(mv, fr, 1800)]
            lines.append(" & ".join([f"{mv:g} mV, {100 * fr:g}\\%", f"{float(a['imputer_mean']):.1f}", f"{float(b['imputer_mean']):.1f}",  # noqa: E501
                                     f"{float(a['twin_expected_mean']):.1f}", f"{float(b['twin_expected_mean']):.1f}",
                                     f"{float(a['twin_both_poisoned_mean']):.1f}", f"{float(b['twin_both_poisoned_mean']):.1f}"]) + "\\\\")  # noqa: E501
    lines += ["\\hline", "\\end{tabular}"]
    (ROOT / "paper" / "poison_table.tex").write_text("\n".join(lines) + "\n")


def more_labs_table():  # noqa: E501
    """Twin and range-check AUC and clean false alarms on four more laboratories, from outputs/m3_more_labs."""
    base = ROOT / "outputs/m3_more_labs"
    auc = {(r["dataset"], r["detector"]): r for r in csv.DictReader(open(base / "more_labs_mean_auc.csv"))}
    fa = {(r["dataset"], r["detector"]): float(r["rate"]) for r in csv.DictReader(open(base / "more_labs_detection.csv")) if r["mode"] == "clean"}  # noqa: E501
    names = [("RWTH", "RWTH (NMC)"), ("SDU", "SDU (NMC)"), ("SNL_LFP", "SNL (LFP)"), ("UL_Purdue", "UL-Purdue (NCA)")]
    head = "Dataset & Detector & 30\\% & Start & Random & Earlier & FA\\\\"
    lines = ["\\begin{tabular}{llrrrrr}", "\\hline", head, "\\hline"]
    for ds, label in names:
        for d, dl in (("twin", "Twin"), ("limits", "Range check")):
            r = auc[(ds, d)]
            vals = [f"{float(r[k]):.2f}" for k in ("fixed30", "start", "random", "earlier")]
            lines.append(" & ".join([label if d == "twin" else "", dl] + vals + [f"{100 * fa[(ds, d)]:.1f}\\%"]) + "\\\\")  # noqa: E501
        lines.append("\\hline")
    lines += ["\\end{tabular}"]
    (ROOT / "paper" / "more_labs_table.tex").write_text("\n".join(lines) + "\n")


def persistent_table(src="outputs/m3_persistent", out="persistent_table.tex", cusum=("oracle", "naive")):
    """HUST persistent-attack detection by refit strategy, from <src>/persistent_summary.csv."""
    names = {"clean": "Clean (false alarms)", "voltage_bias_mV": "V bias", "voltage_drift_mV": "V drift",
             "current_gain_pct": "I gain", "current_offset_pct": "I offset", "coordinated_pct": "Coordinated",
             "voltage_freeze": "V freeze"}
    units = {"voltage_bias_mV": " mV", "voltage_drift_mV": " mV", "current_gain_pct": "\\%",
             "current_offset_pct": "\\%", "coordinated_pct": "\\%"}
    cols = ["oracle any-of-5", "naive any-of-5", "gated any-of-5", "anchor any-of-5"] + [f"{c} CUSUM-5" for c in cusum]
    rows = [r for r in csv.DictReader(open(ROOT / src / "persistent_summary.csv"))
            if r["dataset"] == "HUST"]
    lines = ["\\begin{tabular}{lrrrrrr}", "\\hline",
             " & \\multicolumn{4}{c}{Any alarm in 5 cycles} & \\multicolumn{2}{c}{5-cycle CUSUM}\\\\",
             "Attack & Oracle & Naive & Gated & Anchor & " + " & ".join(c.capitalize() for c in cusum) + "\\\\",
             "\\hline"]
    for r in rows:
        a = r["attack"]
        label = names[a] + ("" if a in ("clean", "voltage_freeze") else f" {float(r['magnitude']):g}{units[a]}")
        lines.append(" & ".join([label] + [f"{100 * float(r[c]):.0f}\\%" for c in cols]) + "\\\\")
    lines += ["\\hline", "\\end{tabular}"]
    (ROOT / "paper" / out).write_text("\n".join(lines) + "\n")


# ---- Primary tables (primary protocol: onset-free, consecutive cycles, fused detector) ----

FAM = {"voltage_bias_mV": "V bias", "voltage_drift_mV": "V drift", "current_gain_pct": "I gain",
       "current_offset_pct": "I offset", "coordinated_pct": "Coordinated", "voltage_freeze": "V freeze",
       "replay_v": "Replay V", "replay_vi": "Replay V+I", "replay_vi_noise2mV": "Replay V+I, 2 mV noise",
       "replay": "Replay"}


def _pc(x, d=0):
    return f"{100 * float(x):.{d}f}\\%"


def _write(name, lines):
    (ROOT / "paper" / name).write_text("\n".join(lines) + "\n")


def ekf_table():
    """EKF settings picked on validation against the open-loop checks (test cells), from outputs/m3_ekf_sweep."""
    import json
    cfg = json.load(open(ROOT / "outputs/m3_ekf_sweep/ekf_sweep_config.json"))["picked_on_validation"]
    rows = {(r["dataset"], r["setting"]): r for r in csv.DictReader(open(ROOT / "outputs/m3_ekf_sweep/ekf_sweep_test_summary.csv"))}  # noqa: E501
    picks = [("default (Draft 11)", "EKF, default"), ("tuned (Draft 11)", "EKF, tuned"),
             ("best SoC (val)", "EKF, best SoC"), ("best SoC under sensor error (val)", "EKF, best SoC with sensor error"),  # noqa: E501
             ("best detection (val)", "EKF, best detection")]
    lines = ["\\begin{tabular}{lrrrrrrrr}", "\\hline",
             " & \\multicolumn{6}{c}{HUST} & \\multicolumn{2}{c}{XJTU}\\\\",
             "Detector & $Q$ & $R$ & SoC & SoC, sensor & I attacks & V attacks & I attacks & V attacks\\\\", "\\hline"]
    for key, label in picks:
        s = cfg[key]
        h, x = rows[("HUST", s)], rows[("XJTU", s)]
        lines.append(" & ".join([label, f"$10^{{{int(round(__import__('math').log10(float(h['q']))))}}}$", f"{float(h['r']):g}",  # noqa: E501
                                 f"{float(h['soc_rmse']):.1f}\\%", f"{float(h['soc_rmse_sensor']):.2f}\\%", f"{float(h['auc_current']):.2f}", f"{float(h['auc_voltage']):.2f}",  # noqa: E501
                                 f"{float(x['auc_current']):.2f}", f"{float(x['auc_voltage']):.2f}"]) + "\\\\")
    lines.append("\\hline")
    for s, label in (("twin", "Open-loop twin"), ("soc_check", "SoC check (open loop)")):
        h, x = rows[("HUST", s)], rows[("XJTU", s)]
        lines.append(" & ".join([label, "-", "-", "-", "-", f"{float(h['auc_current']):.2f}", f"{float(h['auc_voltage']):.2f}",  # noqa: E501
                                 f"{float(x['auc_current']):.2f}", f"{float(x['auc_voltage']):.2f}"]) + "\\\\")
    lines += ["\\hline", "\\end{tabular}"]
    _write("ekf_table.tex", lines)


def _ci():
    """Cell-bootstrap 95% intervals (tools/bootstrap_detection_ci.py)."""
    rows = csv.DictReader(open(ROOT / "outputs/m3_primary/bootstrap_ci.csv"))
    return {(r["group"], r["metric"], r["detector"], r["mode"]): (float(r["lo"]), float(r["hi"])) for r in rows}


def primary_table():
    """Mean onset-free AUC by onset mode on every dataset with a clock, from outputs/m3_primary and outputs/m3_drive."""
    prim = {(r["group"], r["mode"]): r for r in csv.DictReader(open(ROOT / "outputs/m3_primary/primary_by_mode.csv"))}
    drv = {r["mode"]: r for r in csv.DictReader(open(ROOT / "outputs/m3_drive/drive_by_mode.csv"))
           if r["rule"] == "in-domain, holds apart"}
    groups = [("HUST", "HUST (13 test cells)", prim), ("XJTU", "XJTU (4)", prim), ("ONORI", "Onori UDDS (7)", None),
              ("XJTU-RW", "XJTU random walk (8)", prim), ("NASA_RANDOM", "NASA random usage (28)", prim)]
    ci = _ci()
    cols = [("auc_fused", "Fused"), ("auc_twin", "Twin"), ("auc_soc_check", "SoC"), ("auc_ekf_default", "EKF def."),
            ("auc_ekf_best_soc", "EKF best SoC")]
    lines = ["\\begin{tabular}{llrrrrr}", "\\hline", "Cells & Onset & " + " & ".join(c for _, c in cols) + "\\\\", "\\hline"]  # noqa: E501
    for g, label, src in groups:
        for i, (m, ml) in enumerate((("start", "Start"), ("random", "Random"), ("earlier", "Earlier"), ("replay", "Replay"))):  # noqa: E501
            r = drv[m] if g == "ONORI" else src.get((g, m))
            if r is None:
                continue
            vals = [float(r[c]) for c, _ in cols]
            best = max(vals)
            cells = [f"\\textbf{{{v:.2f}}}" if v == best else f"{v:.2f}" for v in vals]
            lo, hi = ci[(g, "auc", "fused", m)]
            cells[0] += f" [{lo:.2f}, {hi:.2f}]"
            lines.append(" & ".join([label if i == 0 else "", ml] + cells) + "\\\\")
        lines.append("\\hline")
    lines += ["\\end{tabular}"]
    _write("primary_table.tex", lines)


def drive_table():
    """Onori UDDS test cells: mean AUC by attack family, from outputs/m3_drive (holds-apart rule)."""
    rows = [r for r in csv.DictReader(open(ROOT / "outputs/m3_drive/drive_by_family.csv")) if r["rule"] == "in-domain, holds apart"]  # noqa: E501
    order = ["voltage_bias_mV", "voltage_drift_mV", "current_gain_pct", "current_offset_pct", "coordinated_pct",
             "voltage_freeze", "replay_vi", "replay_vi_noise2mV"]
    get = {r["attack"]: r for r in rows}
    cols = ["auc_fused", "auc_twin", "auc_soc_check", "auc_repeat", "auc_ekf_default", "auc_ekf_best_soc"]
    lines = ["\\begin{tabular}{lrrrrrr}", "\\hline", "Attack & Fused & Twin & SoC & Repeat & EKF def. & EKF best SoC\\\\", "\\hline"]  # noqa: E501
    for a in order:
        r = get[a]
        lines.append(" & ".join([FAM[a]] + [f"{float(r[c]):.2f}" for c in cols]) + "\\\\")
    fa = {r["rule"]: r for r in csv.DictReader(open(ROOT / "outputs/m3_drive/drive_false_alarms.csv"))}
    lines.append("\\hline")
    for rule, label in (("in-domain", "Clean FA, all cycles"), ("in-domain, holds apart", "Clean FA, holds apart"),
                        ("transfer", "Clean FA, transfer")):
        r = fa[rule]
        lines.append(" & ".join([label] + [_pc(r[c[4:]], 1) for c in cols]) + "\\\\")
    lines += ["\\hline", "\\end{tabular}"]
    _write("drive_table.tex", lines)


def negative_control_table():
    """Clean false-alarm rates of every detector under the primary protocol, from outputs/m3_primary and m3_drive."""
    ci = _ci()
    rows = list(csv.DictReader(open(ROOT / "outputs/m3_primary/negative_control.csv")))
    names = {"HUST": "HUST test", "XJTU": "XJTU test", "RWTH": "RWTH", "SDU": "SDU", "SNL_LFP": "SNL LFP",
             "UL_Purdue": "UL-Purdue", "NASA_RANDOM": "NASA random usage", "XJTU-RW": "XJTU random walk",
             "CALCE_DYNAMIC": "CALCE drive profiles"}
    cols = ["fused", "twin", "soc_check", "repeat", "ekf_default", "ekf_best_soc"]
    lines = ["\\begin{tabular}{llrrrrrrr}", "\\hline",
             "Cells & Threshold & Cycles & Fused & Twin & SoC & Repeat & EKF def. & EKF best SoC\\\\", "\\hline"]
    prev = None
    for r in [r for r in rows if r["group"] != "CALCE_DYNAMIC"]:
        if prev is not None and r["cells"] != prev:
            lines.append("\\hline")
        prev = r["cells"]
        thr = "own val." if r["reference"].startswith("HUST/XJTU validation of") else "pooled"
        vals = [_pc(r[c], 1) for c in cols]
        lo, hi = ci[(r["group"], "false_alarm", "fused", "clean")]
        vals[0] += f" [{100 * lo:.1f}, {100 * hi:.1f}]"
        lines.append(" & ".join([names[r["group"]], thr, r["cycles"]] + vals) + "\\\\")
    d = {r["rule"]: r for r in csv.DictReader(open(ROOT / "outputs/m3_drive/drive_false_alarms.csv"))}["in-domain, holds apart"]  # noqa: E501
    od = [_pc(d[c], 1) for c in cols]
    lo, hi = ci[("ONORI", "false_alarm", "fused", "clean")]
    od[0] += f" [{100 * lo:.1f}, {100 * hi:.1f}]"
    lines += ["\\hline", " & ".join(["Onori UDDS test", "own val.", d["cycles"]] + od) + "\\\\",  # noqa: E501
              "\\hline", "\\end{tabular}"]
    _write("negative_control_table.tex", lines)


def long_drift_table():
    """Slow drift over 25 cycles on long consecutive runs, by refit strategy, from outputs/m3_long."""
    rows = {(r["dataset"], float(r["rate_mV_per_cycle"]), r["strategy"]): r
            for r in csv.DictReader(open(ROOT / "outputs/m3_long/long_drift.csv"))}
    strat = [("naive", "Naive refit"), ("gated", "Gated refit"), ("recover", "Gated + recovery"), ("anchor", "Anchor twin")]  # noqa: E501
    rates = (0.0, 1.0, 2.0, 3.0, 5.0)
    lines = ["\\begin{tabular}{llrrrrr}", "\\hline", "Cells & Reference & Clean & 1 & 2 & 3 & 5 mV/cycle\\\\", "\\hline"]  # noqa: E501
    for ds in ("HUST", "XJTU"):
        n = rows[(ds, 0.0, "naive")]["runs"]
        for i, (s, label) in enumerate(strat):
            vals = [_pc(rows[(ds, rt, s)]["runs_detected"]) for rt in rates]
            lines.append(" & ".join([f"{ds} ({n} runs)" if i == 0 else "", label] + vals) + "\\\\")
        lines.append("\\hline")
    lines += ["\\end{tabular}"]
    _write("long_drift_table.tex", lines)


def tierc_life_table():
    """Gated refit with and without the recovery rule over the full life of the Tier C cells, from outputs/m3_long."""
    rows = {(r["gate"], r["dataset"], r["strategy"]): r for r in csv.DictReader(open(ROOT / "outputs/m3_long/tierc_life.csv"))}  # noqa: E501
    names = [("RWTH", "RWTH"), ("SDU", "SDU"), ("SNL_LFP", "SNL LFP"), ("UL_Purdue", "UL-Purdue")]
    lines = ["\\begin{tabular}{lrrrrrrr}", "\\hline",
             " & & \\multicolumn{3}{c}{Gated refit} & \\multicolumn{3}{c}{Gated + recovery ($K=5$)}\\\\",
             "Dataset & Cycles & FA & Locked out & Pooled-gate FA & FA & Locked out & Re-baselines\\\\", "\\hline"]
    for ds, label in names:
        g = rows[("strict (HUST) gate", ds, "gated")]
        k = rows[("strict (HUST) gate", ds, "recover K=5")]
        p = rows[("pooled gate", ds, "gated")]
        lines.append(" & ".join([label, g["cycles"], _pc(g["false_alarm"], 1), _pc(g["locked_out_share"]),
                                 _pc(p["false_alarm"], 1), _pc(k["false_alarm"], 1), _pc(k["locked_out_share"]),
                                 f"{float(k['rebaselines_per_100_cycles']):.1f}"]) + "\\\\")
    lines += ["\\hline", "\\end{tabular}"]
    _write("tierc_life_table.tex", lines)


def diag_repair_table():
    """Onset-free diagnosis by family and repair of alarmed voltage attacks, from outputs/m5_m6_onset_free."""
    fam = list(csv.DictReader(open(ROOT / "outputs/m5_m6_onset_free/m5_onset_free_by_family.csv")))
    order = ["voltage_bias_mV", "voltage_drift_mV", "voltage_freeze", "current_gain_pct", "current_offset_pct",
             "coordinated_pct", "replay"]
    lines = ["\\begin{tabular}{lrrrr}", "\\hline", "Family (alarmed) & HUST $n$ & HUST acc. & XJTU $n$ & XJTU acc.\\\\", "\\hline"]  # noqa: E501
    get = {(r["dataset"], r["true_family"]): r for r in fam}
    for a in order:
        h, x = get[("HUST", a)], get[("XJTU", a)]
        lines.append(" & ".join([FAM[a], h["n"], _pc(h["accuracy"], 1), x["n"], _pc(x["accuracy"], 1)]) + "\\\\")
    lines += ["\\hline", "\\end{tabular}"]
    _write("diagnosis_table.tex", lines)
    rep = {r["attack"]: r for r in csv.DictReader(open(ROOT / "outputs/m5_m6_onset_free/m6_onset_free_overall.csv"))}
    lines = ["\\begin{tabular}{lrrrrr}", "\\hline",
             "Alarmed attack & Cycles & Received & Twin prediction & Chosen repair & Improved\\\\", "\\hline"]
    for a in ("voltage_bias_mV", "voltage_drift_mV", "voltage_freeze", "replay_v"):
        r = rep[a]
        lines.append(" & ".join([FAM[a], r["n"], f"{float(r['received']):.1f}", f"{float(r['predict']):.1f}",
                                 f"{float(r['chosen_by_M5']):.1f}", _pc(r["chosen_better_than_received"])]) + "\\\\")
    lines += ["\\hline", "\\end{tabular}"]
    _write("repair_table.tex", lines)


def adaptive_fused_table():
    """OCV-consistent attacker against the fused detector (test cells), from outputs/m5_m6_onset_free."""
    rows = {(r["dataset"], float(r["gain_pct"])): r for r in csv.DictReader(open(ROOT / "outputs/m5_m6_onset_free/ocv_consistent_fused.csv"))}  # noqa: E501
    clean = {r["dataset"]: r for r in csv.DictReader(open(ROOT / "outputs/m5_m6_onset_free/ocv_consistent_clean.csv"))}
    lines = ["\\begin{tabular}{lrrrrrrrr}", "\\hline", " & \\multicolumn{4}{c}{HUST} & \\multicolumn{4}{c}{XJTU}\\\\",
             "Gain & AUC & Fused & Twin & SoC & AUC & Fused & Twin & SoC\\\\", "\\hline"]
    for g in (1.0, 2.0, 5.0, 10.0, 25.0):
        h, x = rows[("HUST", g)], rows[("XJTU", g)]
        lines.append(" & ".join([f"{g:g}\\%"] + [v for r in (h, x) for v in (f"{float(r['auc_fused']):.2f}", _pc(r["rate_fused"]),
                                                                        _pc(r["rate_twin"]), _pc(r["rate_soc_check"]))]) + "\\\\")
    lines.append("\\hline")
    lines.append(" & ".join(["Clean (FA)"] + [v for ds in ("HUST", "XJTU") for v in ("-", _pc(clean[ds]["rate_fused"], 1),
                                                                                   _pc(clean[ds]["rate_twin"], 1), _pc(clean[ds]["rate_soc_check"], 1))]) + "\\\\")
    lines += ["\\hline", "\\end{tabular}"]
    _write("adaptive_fused_table.tex", lines)


def string_fused_table():
    """Detection rates on the simulated string, including the fused detector, from outputs/m3_string."""
    import json
    rows = list(csv.DictReader(open(ROOT / "outputs/m3_string/string_mean_detection_rate.csv")))
    cfg = json.load(open(ROOT / "outputs/m3_string/string_config.json"))
    names = {"voltage_bias_mV": ("V bias", " mV"), "voltage_drift_mV": ("V drift", " mV"), "voltage_freeze": ("V freeze", ""),  # noqa: E501
             "current_gain_pct": ("I gain", "\\%"), "current_offset_pct": ("I offset", "\\%"),
             "coordinated_pct, pack sensor independent": ("Coord., pack sensor indep.", "\\%"),
             "coordinated_pct, pack frame rewritten": ("Coord., pack frame rewritten", "\\%")}
    order = list(names)
    rows.sort(key=lambda r: (order.index(r["attack"]), float(r["magnitude"])))
    cols = ["twin", "soc_check", "neighbour", "string_sum", "fused", "fused, per-cell only"]
    lines = ["\\begin{tabular}{lrrrrrr}", "\\hline",
             "Attack & Twin & SoC & Neighbour & String sum & Fused & Fused, per cell\\\\", "\\hline"]
    for r in rows:
        lab, u = names[r["attack"]]
        mag = "" if r["attack"] == "voltage_freeze" else f" {float(r['magnitude']):g}{u}"
        lines.append(" & ".join([lab + mag] + [_pc(r[c]) for c in cols]) + "\\\\")
    base = cfg["clean_false_alarms_main"]
    vals = [base.get(c) for c in cols]
    lines += ["\\hline", " & ".join(["Clean cycles flagged"] + ["-" if v is None else _pc(v, 1) for v in vals]) + "\\\\",  # noqa: E501
              "\\hline", "\\end{tabular}"]
    _write("string_fused_table.tex", lines)


def unknown_table():
    """Rejection of a left-out attack family by four novelty scores at 5 % known rejection, from outputs/m5_unknown."""
    rows = {(r["method"], float(r["reject_level"])): r for r in csv.DictReader(open(ROOT / "outputs/m5_unknown/unknown_by_level.csv"))}  # noqa: E501
    lines = ["\\begin{tabular}{lrrrr}", "\\hline",
             "Method & Unseen rejected (mean) & (pooled) & Known rejected & Known acc. accepted\\\\", "\\hline"]
    for m, label in (("confidence", "Classifier confidence"), ("mahalanobis", "Mahalanobis distance"),
                     ("isolation_forest", "Isolation forest")):
        r = rows[(m, 0.05)]
        lines.append(" & ".join([label, _pc(r["held_rejected_mean"]), _pc(r["held_rejected_pooled"]),
                                 _pc(r["known_wrongly_rejected_mean"], 1), _pc(r["known_acc_accepted_mean"], 1)]) + "\\\\")  # noqa: E501
    lines += ["\\hline", "\\end{tabular}"]
    _write("unknown_table.tex", lines)


def few_shot_table_v12():
    """Transfer RMSE, mean +- s.d. (min to max) over 10 draws, pooled / target only, from outputs/m2_few_shot."""
    rows = list(csv.DictReader(open(ROOT / "outputs/m2_few_shot/few_shot_summary.csv")))
    pairs = ["Stanford to HUST", "HUST to Stanford", "Farasis to XJTU", "XJTU to Farasis"]
    ks = ["0", "1", "4", "8", "16"]

    def cell(r):
        if r is None:
            return "-"
        if not r["std"]:
            return f"{float(r['mean']):.1f}"
        return f"{float(r['mean']):.1f} $\\pm$ {float(r['std']):.1f}"
    lines = ["\\begin{tabular}{llrrrrrr}", "\\hline", "Transfer & Training & " + " & ".join(f"$k={k}$" for k in ks) + " & Own\\\\", "\\hline"]  # noqa: E501
    for pr in pairs:
        own = [r for r in rows if r["pair"] == pr][0]["in_dataset_rmse"]
        for i, mode in enumerate(("pooled", "target only")):
            got = {r["k_cells"]: r for r in rows if r["pair"] == pr and r["mode"] == mode}
            lines.append(" & ".join([pr.replace(" to ", " $\\to$ ") if i == 0 else "", "Source + target" if i == 0 else "Target only"]  # noqa: E501
                                    + [cell(got.get(k)) for k in ks] + [f"{float(own):.1f}" if i == 0 else ""]) + "\\\\")  # noqa: E501
        lines.append("\\hline")
    lines += ["\\end{tabular}"]
    _write("few_shot_table.tex", lines)


# ---- Additional analyses (white-box, noisy replay, load-matched, validity, gate, anchor) ----

DSN = {"RWTH": "RWTH", "SDU": "SDU", "SNL_LFP": "SNL LFP", "UL_Purdue": "UL-Purdue", "HUST": "HUST", "XJTU": "XJTU",
       "NASA_RANDOM": "NASA random usage", "XJTU_RW": "XJTU random walk"}


def _rows(path):
    return list(csv.DictReader(open(ROOT / path)))


def whitebox_table():
    """White-box attacker (the defender's own twin) against the fused detector, from outputs/m3_whitebox."""
    get = {(r["dataset"], float(r["gain_pct"])): r for r in _rows("outputs/m3_whitebox/whitebox_fused.csv")}
    lines = ["\\begin{tabular}{lrrrrrrr}", "\\hline", " & \\multicolumn{5}{c}{HUST} & \\multicolumn{2}{c}{XJTU}\\\\",
             "Gain & AUC fused & AUC twin & AUC SoC & Fused & SoC & AUC fused & Fused\\\\", "\\hline"]
    for g in (1.0, 2.0, 5.0, 10.0, 25.0):
        h, x = get[("HUST", g)], get[("XJTU", g)]
        lines.append(" & ".join([f"{g:g}\\%", f"{float(h['auc_fused']):.2f}", f"{float(h['auc_twin']):.2f}",
                                 f"{float(h['auc_soc_check']):.2f}", _pc(h["rate_fused"]), _pc(h["rate_soc_check"]),
                                 f"{float(x['auc_fused']):.2f}", _pc(x["rate_fused"])]) + "\\\\")
    h, x = get[("HUST", 0.0)], get[("XJTU", 0.0)]
    lines += ["\\hline", " & ".join(["Clean (FA)", "-", "-", "-", _pc(h["rate_fused"], 1), _pc(h["rate_soc_check"], 1), "-",
                                     _pc(x["rate_fused"], 1)]) + "\\\\", "\\hline", "\\end{tabular}"]
    _write("whitebox_table.tex", lines)


def noisy_replay_table():
    """Noisy replays against the repeat, noise-floor and low-pass repeat checks, from outputs/m3_noisy_replay."""
    get = {(r["dataset"], r["case"], float(r["noise_mV"])): r for r in _rows("outputs/m3_noisy_replay/noisy_replay_summary.csv")}
    lines = ["\\begin{tabular}{lrrrrrr}", "\\hline", " & \\multicolumn{3}{c}{HUST} & \\multicolumn{3}{c}{XJTU}\\\\",
             "Added noise & Repeat & Noise floor & Low-pass rep. & Repeat & Noise floor & Low-pass rep.\\\\", "\\hline"]
    cols = ("rate_repeat", "rate_noise_floor", "rate_repeat_lowpass")
    for n in (0.0, 0.25, 0.5, 1.0, 2.0, 5.0):
        lines.append(" & ".join([f"Replay, {n:g} mV"] + [_pc(get[(ds, "replay", n)][c]) for ds in ("HUST", "XJTU") for c in cols]) + "\\\\")
    lines += ["\\hline", " & ".join(["Clean (FA)"] + [_pc(get[(ds, "clean", 0.0)][c], 1) for ds in ("HUST", "XJTU") for c in cols]) + "\\\\",
              "\\hline", "\\end{tabular}"]
    _write("noisy_replay_table.tex", lines)


def load_matched_table():
    """Two previous cycles against load-matched history under randomized usage, from outputs/m3_load_matched."""
    import statistics
    rows = _rows("outputs/m3_load_matched/load_matched_summary.csv")
    lines = ["\\begin{tabular}{llrrrr}", "\\hline", "Cells & History & Load distance & Fit error (mV) & AUC twin & AUC SoC\\\\", "\\hline"]
    for ds in ("NASA_RANDOM", "XJTU_RW"):
        for h, lab in (("previous", "two previous"), ("load_matched", "load-matched")):
            g = [r for r in rows if r["dataset"] == ds and r["history"] == h and r["onset"] in ("start", "random", "earlier")]
            lines.append(" & ".join([DSN[ds] if h == "previous" else "", lab, f"{float(g[0]['median_load_distance']):.1f}",
                                     f"{float(g[0]['median_fit_rmse_mV']):.0f}",
                                     f"{statistics.mean(float(r['auc_twin']) for r in g):.2f}",
                                     f"{statistics.mean(float(r['auc_soc_check']) for r in g):.2f}"]) + "\\\\")
    lines += ["\\hline", "\\end{tabular}"]
    _write("load_matched_table.tex", lines)


def twin_validity_table():
    """Twin-validity check with fallback to the SoC and repeat checks, from outputs/m3_twin_validity."""
    lines = ["\\begin{tabular}{llrrrrr}", "\\hline",
             "Cells & Dataset & Twin invalid & FA fused & FA with check & Detected fused & Detected with check\\\\", "\\hline"]
    for r in _rows("outputs/m3_twin_validity/twin_validity.csv"):
        det = lambda k: "-" if r[k] in ("", "nan") else _pc(r[k], 1)  # noqa: E731
        lines.append(" & ".join([{"test": "Test", "tier_c": "Tier C", "field": "Field"}[r["cells"]], DSN[r["dataset"]],
                                 _pc(r["twin_invalid_share"]), _pc(r["fa_fused"], 1), _pc(r["fa_with_validity"], 1),
                                 det("detect_fused"), det("detect_with_validity")]) + "\\\\")
    lines += ["\\hline", "\\end{tabular}"]
    _write("twin_validity_table.tex", lines)


def soh_gate_fused_table():
    """SoH shift and the fused gate on consecutive test cycles, from outputs/m2_gate_fused."""
    units = {"voltage_bias_mV": " mV", "voltage_drift_mV": " mV", "current_gain_pct": "\\%", "current_offset_pct": "\\%",
             "coordinated_pct": "\\%"}
    rows = [r for r in _rows("outputs/m2_gate_fused/soh_gate_fused_summary.csv") if r["attack"] != "clean"]
    get = {(r["dataset"], r["attack"], float(r["magnitude"])): r for r in rows}
    keys = sorted({(r["attack"], float(r["magnitude"])) for r in rows})
    lines = ["\\begin{tabular}{lrrrrrr}", "\\hline", " & \\multicolumn{3}{c}{HUST} & \\multicolumn{3}{c}{XJTU}\\\\",
             "Attack & Harmful & Harmful released & P95 released & Harmful & Harmful released & P95 released\\\\", "\\hline"]
    for a, m in keys:
        lab = FAM[a] + ("" if a == "voltage_freeze" else f" {m:g}{units[a]}")
        cells = [lab]
        for ds in ("HUST", "XJTU"):
            r = get[(ds, a, m)]
            p95 = r["p95_abs_shift_released_pp"]
            cells += [_pc(r["harmful"]), _pc(r["harmful_released"]), "-" if p95 in ("", "nan") else f"{float(p95):.1f}"]
        lines.append(" & ".join(cells) + "\\\\")
    lines += ["\\hline", "\\end{tabular}"]
    _write("soh_gate_fused_table.tex", lines)


def anchor_life_table():
    """Anchor twin fitted once: false alarms by cycles since anchoring on the Tier C cells, from outputs/m3_long."""
    rows = _rows("outputs/m3_long/anchor_life.csv")
    bins = ["0-24", "25-49", "50-99", "100-199", "200-399", "400+"]
    lines = ["\\begin{tabular}{ll" + "r" * len(bins) + "}", "\\hline",
             "Threshold & Dataset & " + " & ".join(b.replace("-", " to ") for b in bins) + "\\\\", "\\hline"]
    for gate, lab in (("pooled gate", "pooled"), ("strict (HUST) gate", "strict (HUST)")):
        for k, ds in enumerate(("RWTH", "SDU", "SNL_LFP", "UL_Purdue")):
            get = {r["cycles_since_anchor"]: r for r in rows if r["gate"] == gate and r["dataset"] == ds}
            lines.append(" & ".join([lab if k == 0 else "", DSN[ds]] +
                                    [_pc(get[b]["anchor_false_alarm"], 1) if b in get else "-" for b in bins]) + "\\\\")
        lines.append("\\hline")
    lines += ["\\end{tabular}"]
    _write("anchor_life_table.tex", lines)


def rebaseline_table():
    """Re-baselines of the recovery rule and those the anchor check refuses, from outputs/m3_long."""
    lines = ["\\begin{tabular}{llrrrr}", "\\hline", "Case & Dataset & Drift (mV/cycle) & Cycles & Re-baselines & Refused\\\\", "\\hline"]
    for r in _rows("outputs/m3_long/rebaseline_check.csv"):
        if r["case"].startswith("Tier C, pooled") or r["dataset"] == "XJTU":
            continue
        case = "Tier C, strict gate" if r["case"].startswith("Tier C") else "HUST 30-cycle runs"
        lines.append(" & ".join([case, DSN[r["dataset"]], f"{float(r['rate_mV_per_cycle']):g}", r["cycles"], r["rebaselines"],
                                 r["refused"]]) + "\\\\")
    lines += ["\\hline", "\\end{tabular}"]
    _write("rebaseline_table.tex", lines)


def whitebox_string_table():
    """White-box attacker on simulated six-cell HUST strings, from outputs/m3_whitebox/whitebox_string.csv."""
    rows = _rows("outputs/m3_whitebox/whitebox_string.csv")
    get = {(r["attack"], float(r["gain_pct"])): r for r in rows}
    ind, rew = "whitebox, pack sensor independent", "whitebox, pack frame rewritten"
    lines = ["\\begin{tabular}{lrrrrrr}", "\\hline",
             " & \\multicolumn{2}{c}{Both attacks} & \\multicolumn{2}{c}{Pack sensor independent}"
             " & \\multicolumn{2}{c}{Pack frame rewritten}\\\\",
             "Gain & Twin & SoC & String sum & Fused & String sum & Fused\\\\", "\\hline"]
    for g in sorted({float(r["gain_pct"]) for r in rows if r["attack"] == ind}):
        a, b = get[(ind, g)], get[(rew, g)]
        lines.append(" & ".join([f"{g:g}\\%", _pc(a["rate_twin"]), _pc(a["rate_soc_check"]), _pc(a["rate_string_sum"]),
                                 _pc(a["rate_fused"]), _pc(b["rate_string_sum"]), _pc(b["rate_fused"])]) + "\\\\")
    c = get[("clean", 0.0)]
    lines += ["\\hline", " & ".join(["Clean (FA)", _pc(c["rate_twin"], 1), _pc(c["rate_soc_check"], 1),
                                     _pc(c["rate_string_sum"], 1), _pc(c["rate_fused"], 1), "-", "-"]) + "\\\\",
              "\\hline", "\\end{tabular}"]
    _write("whitebox_string_table.tex", lines)


def sdu_table():
    """SDU false alarms by SoH range and by test protocol, and SoH-aware thresholds, from outputs/m3_soh_aware."""
    br = _rows("outputs/m3_soh_aware/sdu_false_alarm_breakdown.csv")
    lines = ["\\begin{tabular}{llrrrrr}", "\\hline", "Grouping & Group & Cells & Cycles & FA fused & FA twin & FA SoC\\\\",
             "\\hline"]
    for by, name in (("soh_range", "SoH (\\%)"), ("charge_A", "Charge current (A)")):
        first = True
        for r in (r for r in br if r["by"] == by):
            lines.append(" & ".join([name if first else "", r["group"].replace("-", " to "), r["cells"], r["cycles"],
                                     _pc(r["fa"], 1), _pc(r["fa_twin"], 1), _pc(r["fa_soc"], 1)]) + "\\\\")
            first = False
        lines.append("\\hline")
    sm = {(r["cells"], r["dataset"]): r for r in _rows("outputs/m3_soh_aware/soh_aware_summary.csv")}
    lines += ["\\multicolumn{7}{l}{SoH-aware thresholds: FA fixed $\\rightarrow$ SoH-aware}\\\\"]
    for (cells, ds) in (("tier_c", "SDU"), ("tier_c", "SNL_LFP"), ("tier_c", "UL_Purdue"), ("test", "HUST"), ("test", "XJTU")):
        r = sm[(cells, ds)]
        tag = "Tier C" if cells == "tier_c" else "Test"
        lines.append(f"\\multicolumn{{7}}{{l}}{{{tag} {DSN[ds]}: {_pc(r['fa_fixed'], 1)} $\\rightarrow$ {_pc(r['fa_soh_aware'], 1)}"
                     + ("" if r["detect_fixed"] in ("", "nan") else
                        f"; detected {_pc(r['detect_fixed'], 1)} $\\rightarrow$ {_pc(r['detect_soh_aware'], 1)}") + "}\\\\")
    lines += ["\\hline", "\\end{tabular}"]
    _write("sdu_table.tex", lines)


def review_tables():
    whitebox_table()
    whitebox_string_table()
    sdu_table()
    noisy_replay_table()
    load_matched_table()
    twin_validity_table()
    soh_gate_fused_table()
    anchor_life_table()
    rebaseline_table()



def draft12_tables():
    ekf_table()
    primary_table()
    drive_table()
    negative_control_table()
    long_drift_table()
    tierc_life_table()
    diag_repair_table()
    adaptive_fused_table()
    string_fused_table()
    unknown_table()
    few_shot_table_v12()
    review_tables()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for name, draw in DIAGRAMS.items():
        svg = re.sub(r"\{\{svgcite:([a-z0-9_,]+)\}\}", lambda m: CITES[m.group(1)], draw())
        svg = svg.replace("<svg ", '<svg width="720pt" ', 1) if 'width="' not in svg.split(">")[0] else svg
        src = OUT / f"{name}.svg"
        src.write_text(svg, encoding="utf-8")
        subprocess.run(["rsvg-convert", "-f", "pdf", "-o", str(OUT / f"{name}.pdf"), str(src)], check=True)
        src.unlink()
    for name, path in PLOTS.items():
        shutil.copyfile(ROOT / path, OUT / name)
    auc_table()
    onset_table()
    baseline_table()
    string_table()
    adaptive_table()
    stealth_table()
    more_cycles_table()
    tier_c_table()
    few_shot_table()
    delay_table()
    poison_table()
    more_labs_table()
    persistent_table(cusum=("naive", "gated"))
    persistent_table("outputs/m3_persistent_runs", "persistent_runs_table.tex", cusum=("naive", "gated"))
    draft12_tables()
    print("figures and auc_table.tex written")


if __name__ == "__main__":
    main()
