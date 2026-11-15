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
         "soh_gate.png": "outputs/m2_gate/soh_gate.png"}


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
    persistent_table()
    persistent_table("outputs/m3_persistent_runs", "persistent_runs_table.tex", cusum=("naive", "gated"))
    print("figures and auc_table.tex written")


if __name__ == "__main__":
    main()
