"""Write the figure files used by paper/main.tex.

    python3 paper/export_figures.py

Diagrams are drawn by the SVG functions in scratch/build_research_paper.py and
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

spec = importlib.util.spec_from_file_location("builder", ROOT / "scratch" / "build_research_paper.py")
builder = importlib.util.module_from_spec(spec)
spec.loader.exec_module(builder)

CITES = {"murlidharan,naseri": "[2, 3]"}
DIAGRAMS = {"threat_model": builder.svg_threat, "framework": builder.svg_framework}
PLOTS = {"qv_curves.png": "outputs/paper_figures/qv_curves.png",
         "soh_results.png": "outputs/m2_v2/m2_v2_test_results.png",
         "residual_example.png": "outputs/m3_v2/m3_v2_residual_example.png",
         "robustness.png": "outputs/robustness/robustness.png",
         "diagnosis.png": "outputs/m4_m5_v2/m4_m5_v2_results.png",
         "ekf_vs_twin.png": "outputs/m3_theory/ekf_vs_twin.png",
         "soh_gate.png": "outputs/m2_gate/soh_gate.png",
         "tier_c_drift.png": "outputs/m3_tier_c/tier_c_drift.png"}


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
    label = {"Twin (proposed)": "Twin (proposed)", "SoC check": "SoC check", "EKF (original)": "EKF, default",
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
    """Detection share and median delay at 1 % target false alarms on HUST, from outputs/m3_delay."""
    rows = [r for r in csv.DictReader(open(ROOT / "outputs/m3_delay/delay_summary.csv"))
            if r["dataset"] == "HUST" and abs(float(r["target_fa"]) - 0.01) < 1e-9]
    get = {r["detector"]: r for r in rows}
    names = [("cycle_end", "End of cycle"), ("cusum", "Running CUSUM"), ("w5", "5 min window"),
             ("w10", "10 min window"), ("w20", "20 min window")]
    lines = ["\\begin{tabular}{lrrr}", "\\hline", "Detector & Attacks detected & Median delay (min) & Clean FA\\\\", "\\hline"]  # noqa: E501
    for k, label in names:
        r = get[k]
        lines.append(" & ".join([label, f"{100 * float(r['detected']):.0f}\\%", f"{float(r['median_delay_min']):.0f}",
                                 f"{100 * float(r['clean_fa_test']):.1f}\\%"]) + "\\\\")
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
    names = [("RWTH", "RWTH (NMC)"), ("SDU", "SDU (LFP)"), ("SNL_LFP", "SNL (LFP)"), ("UL_Purdue", "UL-Purdue (LFP)")]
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
    persistent_table()
    persistent_table("outputs/m3_persistent_runs", "persistent_runs_table.tex", cusum=("naive", "gated"))
    print("figures and auc_table.tex written")


if __name__ == "__main__":
    main()
