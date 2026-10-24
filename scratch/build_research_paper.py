"""Build Research Paper Draft 2 in the layout of Review Paper 1 (Elsevier-style,
A4, two columns, highlights / graphical abstract / article info front matter).

    .venv/bin/python scratch/paper_figures.py       # figures from outputs/ and the bundle
    python3 scratch/build_research_paper.py         # writes "Research Paper Draft 2.pdf"

Needs Google Chrome (headless print-to-PDF) and `pypdf`. Citations are written as
[[key]] (or [[a,b,c]]) and numbered in order of first appearance; every number in
the text comes from the saved outputs under outputs/*_v2 or the real-data bundle.
"""
import csv
import re
import subprocess
from pathlib import Path

import pypdf

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "scratch" / "paper_assets"
PDF = ROOT / "Research Paper Draft 2.pdf"
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
PAGE_LIMIT = 20

REFS = {
    "rahmani": "P. Rahmani, S. Chakraborty, I. Mele, T. Katra&scaron;nik, S. Bernhard, S. Pruefling, S. Wilkins, O. Hegazy, Driving the future: a comprehensive review of automotive battery management system technologies, and future trends, J. Power Sources 629 (2025) 235827, https://doi.org/10.1016/j.jpowsour.2024.235827.",
    "murlidharan": "S. Murlidharan, et al., Battery management system: threat modeling, vulnerability analysis, and cybersecurity strategy, IEEE Access 13 (2025).",
    "naseri": "F. Naseri, et al., Cyber-physical cloud battery management systems: review of security aspects, Batteries 9 (2023).",
    "kim": "T. Kim, et al., An overview of cyber-physical security of battery management systems and adoption of blockchain technology, IEEE J. Emerg. Sel. Top. Power Electron. (2020).",
    "oscarsson": "J. Oscarsson, et al., From balance to breach: cyber threats to battery energy storage systems, Energy Inform. 8 (2025).",
    "srinath": "S. Srinath, et al., A machine learning approach towards cyber-physical security of battery systems, J. Dyn. Syst. Meas. Control (2024).",
    "padisala": "S.K. Padisala, et al., Exploring adversarial threat models in cyber&ndash;physical battery systems, IEEE J. Emerg. Sel. Top. Ind. Electron. (2024).",
    "basic": "F. Basic, et al., Secure data acquisition for battery management systems, in: 26th Euromicro Conference on Digital System Design (DSD), 2023.",
    "zhang2023": "J. Zhang, et al., Realistic fault detection of Li-ion battery via dynamical deep learning, Nat. Commun. 14 (2023).",
    "wangxai": "Y. Wang, et al., An explainable artificial intelligence-based feature engineering strategy for lightweight battery health estimation, J. Energy Storage (2026).",
    "hossen": "M.S. Hossen, et al., Physics-informed and explainable machine learning for state-of-health estimation of second-life lithium-ion batteries under sparse cycling, Batteries (2026).",
    "livae": "W. Li, et al., Lithium-ion battery anomaly detection with variational autoencoder based on feature representation learning, J. Energy Storage (2026).",
    "zitouni": "M. Zitouni, et al., Toward early battery anomaly detection: a multimodal dataset and deep learning framework for lithium-ion batteries, Energy AI (2026).",
    "plett2015": "G.L. Plett, Battery Management Systems, Volume I: Battery Modeling, Artech House, Boston, 2015.",
    "he2011": "H. He, R. Xiong, J. Fan, Evaluation of lithium-ion battery equivalent circuit models for state of charge estimation by an experimental approach, Energies 4 (2011) 582&ndash;598.",
    "doyle1993": "M. Doyle, T.F. Fuller, J. Newman, Modeling of galvanostatic charge and discharge of the lithium/polymer/insertion cell, J. Electrochem. Soc. 140 (1993) 1526&ndash;1533.",
    "plett2004": "G.L. Plett, Extended Kalman filtering for battery management systems of LiPB-based HEV battery packs: Part 3. State and parameter estimation, J. Power Sources 134 (2004) 277&ndash;292.",
    "xiong2012": "R. Xiong, et al., Evaluation on state of charge estimation of batteries with adaptive extended Kalman filter by experiment approach, IEEE Trans. Veh. Technol. 62 (2013) 108&ndash;117.",
    "huang2018": "C. Huang, et al., Robustness evaluation of extended and unscented Kalman filter for battery state of charge estimation, IEEE Access 6 (2018) 27617&ndash;27628.",
    "chen2021": "Z. Chen, et al., State-of-charge estimation of lithium-ion batteries based on improved H infinity filter algorithm and its novel equalization method, J. Clean. Prod. 290 (2021) 125180.",
    "deng2020": "Z. Deng, et al., Data-driven state of charge estimation for lithium-ion battery packs based on Gaussian process regression, Energy 205 (2020) 118000.",
    "yang2019": "F. Yang, et al., State-of-charge estimation of lithium-ion batteries via long short-term memory network, IEEE Access 7 (2019) 53792&ndash;53799.",
    "lipu2022": "M.S.H. Lipu, et al., Real-time state of charge estimation of lithium-ion batteries using optimized random forest regression algorithm, IEEE Trans. Intell. Veh. 8 (2023) 639&ndash;648.",
    "severson": "K.A. Severson, et al., Data-driven prediction of battery cycle life before capacity degradation, Nat. Energy 4 (2019) 383&ndash;391.",
    "wang2023": "J. Wang, et al., A novel aging characteristics-based feature engineering for battery state of health estimation, Energy (2023).",
    "li2024": "X.-J. Li, et al., Accuracy comparison and improvement for state of health estimation of lithium-ion battery based on random partial recharges and feature engineering, J. Energy Chem. (2024).",
    "dubarry2012": "M. Dubarry, C. Truchot, B.Y. Liaw, Synthesize battery degradation modes via a diagnostic and prognostic model, J. Power Sources 219 (2012) 204&ndash;216.",
    "lij2023": "J. Li, et al., SOC estimation and fault diagnosis framework of battery based on multi-model fusion modeling, J. Energy Storage 65 (2023) 107296.",
    "xiong2019": "R. Xiong, et al., A sensor fault diagnosis method for a lithium-ion battery pack in electric vehicles, IEEE Trans. Power Electron. 34 (2019) 9709&ndash;9718.",
    "xu2022": "Y. Xu, et al., A soft short-circuit diagnosis method for lithium-ion battery packs in electric vehicles, IEEE Trans. Power Electron. 37 (2022) 8572&ndash;8581.",
    "qiao2024": "D. Qiao, et al., Data-driven fault diagnosis of internal short circuit for series-connected battery packs using partial voltage curves, IEEE Trans. Ind. Inform. 20 (2024) 6751&ndash;6761.",
    "gan2021": "N. Gan, et al., Data-driven fault diagnosis of lithium-ion battery overdischarge in electric vehicles, IEEE Trans. Power Electron. 37 (2022) 4575&ndash;4588.",
    "shang2020": "Y. Shang, et al., A multi-fault diagnosis method based on modified sample entropy for lithium-ion battery strings, J. Power Sources 446 (2020) 227275.",
    "iso26262": "ISO 26262:2018, Road vehicles &ndash; Functional safety, International Organization for Standardization, Geneva, 2018.",
    "iso21434": "ISO/SAE 21434:2021, Road vehicles &ndash; Cybersecurity engineering, International Organization for Standardization, Geneva, 2021.",
    "botin": "D.M. Bot&iacute;n-Sanabria, et al., Digital twin technology challenges and applications: a comprehensive review, Remote Sens. 14 (2022) 1335.",
    "lundberg2017": "S.M. Lundberg, S.-I. Lee, A unified approach to interpreting model predictions, in: Advances in Neural Information Processing Systems 30, 2017.",
    "page1954": "E.S. Page, Continuous inspection schemes, Biometrika 41 (1954) 100&ndash;115.",
    "friedman2001": "J.H. Friedman, Greedy function approximation: a gradient boosting machine, Ann. Stat. 29 (2001) 1189&ndash;1232.",
    "eureg": "Regulation (EU) 2023/1542 of the European Parliament and of the Council concerning batteries and waste batteries, Off. J. Eur. Union, 2023. https://eur-lex.europa.eu/eli/reg/2023/1542/oj.",
    "batterylife": "R. Tan, et al., BatteryLife: a comprehensive dataset and benchmark for battery life prediction, 2025. https://github.com/Ruifeng-Tan/BatteryLife.",
    "hustdata": "Y. Yuan, G. Ma, S. Xu, Dataset for: Real-time personalized health status prediction of lithium-ion batteries using deep transfer learning, Mendeley Data, 2022, https://doi.org/10.17632/nsc7hnsg4s.2.",
    "xjtudata": "F. Wang, Z. Zhai, Z. Zhao, Y. Di, X. Chen, Physics-informed neural network for lithium-ion battery degradation stable modeling and prognosis, Nat. Commun. 15 (2024); data: https://doi.org/10.5281/zenodo.10963339.",
    "rwth": "D.U. Sauer, Time-series cyclic aging data on 48 commercial NMC/graphite Sanyo/Panasonic UR18650E cylindrical cells, RWTH Publications, 2021, https://doi.org/10.18154/RWTH-2021-04545.",
    "archive": "Battery Archive, https://www.batteryarchive.org.",
    "calce": "M. Pecht, CALCE battery research data, University of Maryland, https://calce.umd.edu/data.",
    "oxford": "C. Birkl, D. Howey, Oxford battery degradation dataset 1, University of Oxford, 2017, https://doi.org/10.5287/bodleian:KO2kdmYGg.",
    "nasa": "B. Saha, K. Goebel, Battery data set, NASA Ames Prognostics Data Repository, 2007.",
    "isu": "A. Thelen, T. Li, J. Liu, C. Tischer, C. Hu, ISU-ILCC battery aging dataset, Iowa State University DataShare, 2023, https://doi.org/10.25380/IASTATE.22582234.V2.",
}

TITLE = "A secure and explainable AI framework for intelligent battery diagnostics and predictive analytics in electric vehicles"
SHORT = "Secure and explainable battery diagnostics"

SVG_STYLE = 'font-family="Charter, Georgia, serif"'
ARROW = ('<defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto">'
         '<path d="M0,0 L10,5 L0,10 z" fill="#3a3a3a"/></marker><marker id="ar" viewBox="0 0 10 10" refX="9" refY="5" '
         'markerWidth="6" markerHeight="6" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#b23a3a"/></marker></defs>')


def box(x, y, w, h, fill, lines, size=10.5, dash=False, stroke="#3a3a3a", text_fill="#111"):
    d = ' stroke-dasharray="4 3"' if dash else ""
    out = [f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="5" fill="{fill}" stroke="{stroke}" stroke-width="1"{d}/>']
    y0 = y + h / 2 - (len(lines) - 1) * size * 0.62
    for k, ln in enumerate(lines):
        wt = ' font-weight="bold"' if k == 0 else ""
        out.append(f'<text x="{x + w / 2}" y="{y0 + k * size * 1.24 + size * 0.35:.1f}" font-size="{size}" '
                   f'text-anchor="middle" fill="{text_fill}"{wt}>{ln}</text>')
    return "".join(out)


def arrow(d, red=False, dash=False):
    da = ' stroke-dasharray="3 3"' if dash else ""
    return (f'<path d="{d}" fill="none" stroke="{"#b23a3a" if red else "#3a3a3a"}" stroke-width="1.1"{da} '
            f'marker-end="url(#{"ar" if red else "ah"})"/>')


def svg_evolution():
    fills = ["#f1f1f1", "#e9eef6", "#dfe8f5", "#d3e1f3", "#1f4e9c"]
    stages = [["1st generation", "No management", "terminal voltage only"],
              ["2nd generation", "Simple management", "per-cell V, I, T,", "limits and cut-off"],
              ["3rd generation", "Advanced BMS", "SoX estimation,", "balancing, diagnosis"],
              ["Connected BMS", "cloud, digital twin,", "V2X, battery passport"],
              ["Secure and explainable", "verified telemetry,", "attributed alarms,", "repaired signals"]]
    p = [f'<svg viewBox="0 0 720 118" xmlns="http://www.w3.org/2000/svg" {SVG_STYLE}>{ARROW}']
    for k, st in enumerate(stages):
        x = 6 + k * 143
        p.append(box(x, 10, 126, 78, fills[k], st, size=10, text_fill="#fff" if k == 4 else "#111"))
        if k < 4:
            p.append(arrow(f"M{x + 127},49 H{x + 141}"))
    p.append('<path d="M6,98 H570" stroke="#999" stroke-width="0.8"/><path d="M578,98 H704" stroke="#1f4e9c" stroke-width="2"/>')
    p.append('<text x="288" y="112" font-size="9.5" text-anchor="middle" fill="#555">BMS generations and requirements described in {{svgcite:rahmani}}</text>')
    p.append('<text x="641" y="112" font-size="9.5" text-anchor="middle" fill="#1f4e9c" font-weight="bold">this work</text></svg>')
    return "".join(p)


def svg_threat():
    p = [f'<svg viewBox="0 0 720 200" xmlns="http://www.w3.org/2000/svg" {SVG_STYLE}>{ARROW}']
    nodes = [(6, ["Cells", "Li-ion string"]), (122, ["Sensors", "shunt / Hall (I),", "front end (V), NTC (T)"]),
             (238, ["BMS controller", "SoX, protection,", "balancing"]), (354, ["In-vehicle bus", "CAN / isoSPI,", "gateway"]),
             (470, ["Telematics unit", "cellular / Wi-Fi"]), (586, ["Cloud BMS", "fleet analytics,", "battery passport"])]
    for x, lines in nodes:
        p.append(box(x, 42, 110, 66, "#eef2f8" if x != 586 else "#f3f3f3", lines, size=9.8))
    for x, _ in nodes[:-1]:
        p.append(arrow(f"M{x + 111},75 H{x + 120}"))
    attacks = [(177, ["Bias, drift, gain or", "offset at the sensor"]), (409, ["Freeze or replay of bus", "messages; coordinated V&#8211;I"]),
               (641, ["Record manipulation,", "data poisoning"])]
    for x, lines in attacks:
        p.append(f'<path d="M{x - 7},4 l9,0 l-4,8 l7,0 l-12,14 l3,-10 l-6,0 z" fill="#b23a3a"/>')
        p.append(arrow(f"M{x},26 V40", red=True))
        tx, anc = (x - 12, "end") if x > 600 else (x + 10, "start")
        p.append(f'<text x="{tx}" y="12" font-size="9" fill="#b23a3a" text-anchor="{anc}">{lines[0]}</text>'
                 f'<text x="{tx}" y="24" font-size="9" fill="#b23a3a" text-anchor="{anc}">{lines[1]}</text>')
    p.append(box(238, 142, 466, 48, "#e8f3ea", ["Defence studied here: residual of an open-loop per-cell twin,",
                                               "run in the BMS controller or in the cloud, independent of the voltage channel under test"],
                 size=9.8, stroke="#3d9a5b"))
    p.append(arrow("M293,140 V110", dash=True))
    p.append(arrow("M641,140 V110", dash=True))
    p.append('<text x="10" y="160" font-size="9.5" fill="#555">Attack points (red) follow</text>'
             '<text x="10" y="173" font-size="9.5" fill="#555">the surfaces in {{svgcite:murlidharan,naseri}}</text></svg>')
    return "".join(p)


def svg_framework():
    p = [f'<svg viewBox="0 0 720 300" xmlns="http://www.w3.org/2000/svg" {SVG_STYLE}>{ARROW}']
    p.append(box(4, 112, 98, 76, "#eef2f8", ["Telemetry", "V, I, T, time", "353 cells", "524,504 cycles"], size=10))
    p.append(box(122, 104, 118, 92, "#eef2f8", ["Ingestion and", "preprocessing", "trust tiers, SI units,", "clock repair,", "Q(V) alignment"], size=10))
    p.append(box(122, 228, 118, 56, "#f9e9e9", ["Attack injector", "evaluation copies", "of permitted tiers"], size=10, dash=True))
    p.append(box(264, 20, 154, 74, "#e8f3ea", ["Data-driven judge (M2)", "SoH from partial", "voltage-aligned curves"], size=10))
    p.append(box(264, 186, 154, 74, "#fbefe3", ["Physics judge (M1)", "per-cell open-loop twin,", "residual r = V &#8722; V&#770;"], size=10))
    p.append(box(442, 186, 114, 74, "#fbefe3", ["Detection (M3)", "robust shift, CUSUM", "over cycles"], size=10))
    p.append(box(442, 20, 114, 74, "#f3f3f3", ["SoH gate", "estimate withheld", "if input quarantined"], size=10))
    p.append(box(580, 132, 136, 52, "#fbefe3", ["Provenance and", "diagnosis (M4, M5)"], size=10))
    p.append(box(580, 192, 136, 48, "#fbefe3", ["Rule view", "depth-3 physical tree"], size=10))
    p.append(box(580, 248, 136, 46, "#fbefe3", ["Reconstruction (M6)", "bridged twin"], size=10))
    p.append(box(580, 20, 136, 84, "#1f4e9c", ["Outputs", "SoH, tamper flag,", "family, subsystem,", "explanation, repaired V"], size=10, text_fill="#fff"))
    p += [arrow("M103,150 H120"), arrow("M241,135 C252,135 252,57 262,57"), arrow("M241,165 C252,165 252,223 262,223"),
          arrow("M181,226 V198", dash=True), arrow("M419,223 H440"), arrow("M419,57 H440"), arrow("M557,57 H578"),
          arrow("M557,210 C568,210 568,158 578,158"), arrow("M557,224 C568,224 568,216 578,216"),
          arrow("M557,240 C568,240 568,271 578,271"), arrow("M499,184 V96", dash=True), arrow("M648,130 V106")]
    p.append('<text x="505" y="146" font-size="9" fill="#555">quarantine</text></svg>')
    return "".join(p)


def svg_data():
    p = [f'<svg viewBox="0 0 720 152" xmlns="http://www.w3.org/2000/svg" {SVG_STYLE}>{ARROW}']
    p.append(box(4, 40, 122, 72, "#f3f3f3", ["17 public", "dataset views", "131 GB raw", "&#8594; 44 GB Parquet"], size=10))
    tiers = [("Tier T: physics calibration", "never attacked", "#e8f3ea"), ("Tier V: development and test", "test copies only", "#eef2f8"),
             ("Tier C: genuine-ageing control", "never attacked", "#fbefe3"), ("Tier F: attack substrate", "may be attacked", "#f9e9e9")]
    for k, (a, c, f) in enumerate(tiers):
        p.append(box(160, 4 + k * 37, 182, 33, f, [a, c], size=9.5))
        p.append(arrow(f"M127,76 C142,76 142,{20 + k * 37} 158,{20 + k * 37}"))
    p.append(box(376, 14, 162, 66, "#eef2f8", ["Tier V: 293 cells", "train 206 / val 44 / test 43", "split by physical cell"], size=10))
    p.append(box(376, 92, 162, 52, "#fbefe3", ["Tier C: 60 cells", "RWTH, SDU, SNL, UL-Purdue"], size=10))
    p.append(box(564, 14, 152, 130, "#f3f3f3", ["Real-data bundle", "cycle table", "aligned Q(V) curves", "on a 64-point grid,", "full-resolution streams", "of 25 cycles per cell"], size=9.6))
    p += [arrow("M343,58 H374"), arrow("M343,95 C358,95 358,118 374,118"), arrow("M539,47 H562"), arrow("M539,118 H562")]
    p.append("</svg>")
    return "".join(p)


def fig(src, caption, wide=True):
    img = f'<img src="{(ASSETS / src).as_uri()}">' if src.endswith(".png") else src
    return f'<div class="fig{" wide" if wide else ""}">{img}<div class="figcap">{caption}</div></div>'


def table(num, title, head, rows, wide=False, cls="", ours_last=False, split=False):
    h = "".join(f"<th>{c}</th>" for c in head)
    body = []
    for k, r in enumerate(rows):
        tr = ' class="ours"' if (ours_last and k == len(rows) - 1) else ""
        body.append(f"<tr{tr}>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>")
    return (f'<div class="tbl{" wide" if wide else ""}{" split" if split else ""}"><div class="cap"><b>Table {num}</b><br>{title}</div>'
            f'<table class="{cls}"><thead><tr>{h}</tr></thead><tbody>{"".join(body)}</tbody></table></div>')


def sec(num, title):
    return f"<h2>{num}. {title}</h2>"


def sub(num, title):
    return f"<h3>{num}. {title}</h3>"


def eq(body, n):
    return f'<div class="eq"><span>{body}</span><span>({n})</span></div>'


FRONT = f"""
<div class="front">
<div class="atype">Research article</div>
<h1>{TITLE[0].upper() + TITLE[1:]}</h1>
<div class="authors">Vaishnavi Dwivedi<sup>a</sup>, Vibha Nehra<sup>a</sup>, Ishaan Rastogi<sup>a</sup></div>
<div class="affil"><sup>a</sup> Department of Computer Science and Engineering, Amity School of Engineering and Technology, Amity University Uttar Pradesh, Noida, India</div>
<div class="frontgrid">
  <div><div class="fhead">Highlights</div>
  <ul class="hl">
  <li>A per-cell open-loop twin checks a data-driven SoH estimator against tampered telemetry.</li>
  <li>SoH from partial voltage-aligned curves reaches 1.60% RMSE on 43 held-out cells.</li>
  <li>The twin detects current and coordinated attacks that an EKF on the same model misses.</li>
  <li>False alarms stay at 0&ndash;1.4% on genuinely aged cells from four laboratories.</li>
  <li>Attacks are attributed with 97% accuracy; long voltage gaps are rebuilt with 4&ndash;5&times; less error.</li>
  </ul></div>
  <div><div class="fhead">Graphical abstract</div><div class="ga">{svg_framework()}</div></div>
</div>
<div class="frontgrid frontgrid2">
  <div><div class="fhead">Article info</div><div class="kw"><i>Keywords:</i><br>Battery management system<br>State of health<br>False data injection<br>Digital twin<br>Explainable artificial intelligence<br>Change detection<br>Electric vehicles</div></div>
  <div><div class="fhead">Abstract</div><p class="abs">Battery management systems (BMSs) in electric vehicles infer state of health (SoH) and take protective decisions from voltage, current and temperature measurements that are usually transmitted without sender authentication, yet SoH estimators and fault detectors are normally validated separately, on laboratory data or on simulated faults. This paper proposes a framework that pairs a data-driven SoH estimator with a per-cell equivalent-circuit digital twin. The twin is identified from the cell&rsquo;s own earlier trusted cycles and run open loop from the measured current, so its voltage residual cannot be corrected by the signal under test. The residual drives a change detector, an attack-family and subsystem classifier that is cross-checked against an interpretable rule model, and a physics-based reconstruction of lost or quarantined voltage. The framework is evaluated on 353 cells (524,504 cycles) from public laboratory datasets, with cell-level splits and genuinely aged cells as a negative control. SoH estimated from partial voltage-aligned curves reached a root-mean-square error of 1.60% (R&sup2; = 0.958) on 43 held-out cells, 35&ndash;67% below incremental-capacity analysis. On HUST cells the twin detected 25 mV voltage biases, 5% current gain errors and 5% coordinated voltage&ndash;current attacks with an area under the ROC curve above 0.95, whereas an extended Kalman filter built on the same model stayed near chance (0.52&ndash;0.54) for the current and coordinated attacks; false alarms on aged cells were 0&ndash;1.4%. Accumulating evidence over five cycles raised detection of small persistent attacks from 31&ndash;44% to 76&ndash;86%. Flagged attacks were assigned to the correct family with 97.1% accuracy, and twin-based reconstruction reduced the error over 15&ndash;30 min gaps by a factor of four to five relative to interpolation.</p></div>
</div>
</div>
"""

BODY = []
A = BODY.append

# 1. Introduction
A(sec(1, "Introduction"))
A("""<p>Lithium-ion batteries have become the dominant energy store of electric vehicles (EVs), and the battery management system (BMS) that supervises them is the component that keeps each cell inside its safe operating window. Rahmani <i>et al.</i> trace the BMS through three generations, from systems that only watched the terminal voltage, through simple management of per-cell voltage, current and temperature, to advanced systems with state-of-X (SoX) estimation, balancing and fault diagnosis, and they describe the next step as a connected BMS that exchanges data with cloud services and digital twins and reports to the battery passport [[rahmani]]. Fig. 1 summarises this progression and the step that the present paper addresses.</p>""")
A(fig(svg_evolution(), "<b>Fig. 1.</b> Evolution of the BMS. The first four stages follow the generations and future-proof requirements described by Rahmani <i>et al.</i> [[rahmani]]; the last stage, in which the telemetry behind every estimate is verified, attributed and repaired, is the subject of this paper."))
A("""<p>Every BMS function rests on a small set of measured signals: cell voltage, pack current and temperature. State of health (SoH), the ratio of present to initial capacity, cannot be read from a sensor and must be inferred from these signals, and protective actions such as power limiting or contactor opening are decided from the same measurements. As the BMS becomes connected, these measurements become an attack surface. Threat-modelling studies of wired and wireless BMSs [[murlidharan]], security reviews of cloud BMSs [[naseri,kim]] and simulations of attacks on battery energy storage systems [[oscarsson]] show that the sensing chain, in-vehicle buses such as the Controller Area Network (CAN) and cloud links can all be used to falsify data. A persistent voltage bias, a current gain error, a frozen signal or a coordinated change of voltage and current can distort SoH, conceal degradation from a warranty assessment or delay a protective shutdown. Rahmani <i>et al.</i> list cyber-secured BMS and secure data acquisition among the emerging needs on which little research has been published [[rahmani,basic]].</p>
<p>Detecting such manipulation is difficult because a genuine change in the battery moves the signals in the same directions as an attack. Sensors drift, converters drop samples, and an ageing cell loses capacity and gains resistance. A detector that treats every deviation as an attack is unusable on a healthy fleet, while one that attributes every deviation to ageing lets attacks through. Model-based observers such as the extended Kalman filter (EKF) are attractive because they already run in most BMSs [[plett2004]], but they correct their state with every new voltage sample, so a slowly growing error is partly absorbed into the estimate rather than exposed by it. Purely data-driven SoH models, in turn, answer confidently for a biased input because they have no knowledge of what a physical cell can do.</p>
<p>This paper addresses the problem of estimating battery health while detecting, attributing, explaining and repairing tampered telemetry, on real recordings and with genuine ageing as a control. Its contributions are:</p>
<ol>
<li>A two-judge architecture in which a data-driven SoH estimator is checked by a per-cell equivalent-circuit twin that is fitted on earlier trusted cycles and run open loop from current, so that the evidence for tampering cannot be steered through the voltage channel under attack.</li>
<li>An SoH estimator operating on partial, voltage-aligned charge&ndash;discharge curves that reaches 1.60% root-mean-square error (RMSE) on held-out cells from four laboratories, together with an ablation and a cross-laboratory test that bound what it reads.</li>
<li>A residual-based detector with multi-cycle accumulation, evaluated against an EKF, an autoregressive predictor and range checks on six attack families, with false alarms measured on genuinely aged cells.</li>
<li>A two-view diagnosis that names the attack family and the affected subsystem and reports its agreement with a shallow rule model built only from physical residual features, together with a twin-based reconstruction of quarantined voltage.</li>
</ol>
<p>Table 1 positions the work against recent reviews and studies in the format used by Rahmani <i>et al.</i> [[rahmani]]. Section 2 describes the BMS attack surface and the threat model; Section 3 reviews battery modelling, state estimation, fault diagnosis and BMS security; Section 4 presents the framework; Section 5 the experimental setup; Section 6 the results and their discussion; and Section 7 concludes.</p>""")
A(table(1, "Summary of recent reviews and studies related to secure battery diagnostics (&#10003; achievement; &#10148; limitation).",
        ["Ref.", "Achievements and limitations"],
        [["[[rahmani]]", "&#10003; Comprehensive review of BMS topology, modelling, SoX estimation, charging, balancing, fault diagnosis, digital twins, cyber-secured BMS and the battery passport.<br>&#10148; Cybersecurity is discussed qualitatively; detection of manipulated telemetry is not evaluated on battery data."],
         ["[[murlidharan]]", "&#10003; Threat modelling of traditional and wireless BMSs, with a trust mechanism between sensors and BMS.<br>&#10148; Countermeasures are not evaluated on recorded cell data."],
         ["[[naseri]]", "&#10003; Scoping review of cloud BMS security: attack surfaces, scenarios, countermeasures and standards.<br>&#10148; No quantitative detection results and no link to health estimation."],
         ["[[kim]]", "&#10003; Cyber-physical vulnerabilities of the BMS and blockchain-based integrity of transmitted data.<br>&#10148; Protects the channel, not the plausibility of a value already falsified at the sensor."],
         ["[[srinath]]", "&#10003; Boosting-based detector and LSTM estimator for false-data-injection attacks, with corrective control.<br>&#10148; Trained and tested on data from an electrochemical simulator."],
         ["[[padisala]]", "&#10003; Optimal-control formulation of adversarial attack policies, supported by data from a commercial cell.<br>&#10148; Concentrates on attack generation; diagnosis and repair are outside its scope."],
         ["[[zhang2023]]", "&#10003; Dynamical autoencoder for EV battery anomaly detection on charging snippets from 347 vehicles.<br>&#10148; Targets natural faults; anomalies are not attributed to a subsystem or explained physically."],
         ["[[wangxai,hossen]]", "&#10003; Explainable, feature-based SoH estimation with SHAP attributions.<br>&#10148; Explanations come from the deciding model; robustness to manipulated inputs is not considered."],
         ["This work", "&#10003; SoH estimation, open-loop twin detection of six attack families, family and subsystem diagnosis with an independent rule view, and voltage reconstruction, on held-out cells from four laboratories with a genuine-ageing control.<br>&#10148; Attacks are injected in software; detection is evaluated on the two datasets that record a clock."]],
        wide=True, cls="sum", ours_last=True, split=True))

# 2. Attack surface
A(sec(2, "BMS architecture, attack surface and threat model"))
A(sub("2.1", "Topologies and communication"))
A("""<p>BMS architectures are classified as centralised, modular, distributed and decentralised, and as wired or wireless according to how the cell-level electronics communicate with the controller [[rahmani]]. Wired BMSs mostly use CAN together with I&sup2;C or SPI links between slave and master boards; wireless BMSs replace that harness with short-range radio and enable cloud-connected processing. Each choice trades cost and complexity against scalability and reliability, and each also determines where the measured signals travel and can be altered. Table 2 extends the qualitative comparison of [[rahmani]] with the data paths that an attacker could use in each topology.</p>""")
A(table(2, "BMS topologies: qualitative comparison from [[rahmani]] extended with the data paths exposed to manipulation.",
        ["Topology", "Cost", "Complexity", "Scalability", "Reliability", "Data paths exposed to manipulation"],
        [["Centralised", "Low", "Low", "Low", "Low", "Sense wiring into a single controller; one compromised input reaches every function"],
         ["Modular", "High", "High", "Excellent", "Good", "Slave-to-master links (CAN, isoSPI) carry all cell voltages and temperatures"],
         ["Distributed", "Moderate", "Moderate", "Excellent", "High", "Per-cell boards report over a shared bus to a controller"],
         ["Decentralised", "Moderate", "Moderate", "Excellent", "Excellent", "Peer messages between autonomous nodes; no single trusted reference"],
         ["Wireless (any)", "Less wiring", "Higher", "High", "Link-dependent", "Radio link open to jamming and spoofing [[murlidharan]]; cloud link open to record manipulation [[naseri]]"]],
        wide=True))
A(sub("2.2", "Sensors and their manipulation"))
A("""<p>Current is measured by shunt resistors, Hall-effect sensors or magnetic fluxgate sensors, cell voltages by integrated front-end circuits, and temperature by thermistors, thermocouples or, in research systems, fibre Bragg gratings [[rahmani]]. Their natural failure modes, namely bias, drift, gain error and frozen readings, are the same signatures that a deliberate manipulation produces, which is why a detector of tampering must also be robust to ordinary sensor imperfection. Table 3 summarises the sensor characteristics reported in [[rahmani]] and relates them to the manipulations studied here.</p>""")
A(table(3, "Sensors in a BMS (characteristics from [[rahmani]]) and the manipulations studied in this work.",
        ["Sensor", "Characteristics", "Failure or manipulation", "Studied"],
        [["Shunt resistor (I)", "High accuracy, usually &lt; 20 A, cheap, no isolation, self-heating", "Gain error, offset", "Yes"],
         ["Hall-effect sensor (I)", "Up to 1000 A, isolated, large deviation at low current", "Offset, gain error", "Yes"],
         ["Fluxgate sensor (I)", "High accuracy, medium to high current, expensive", "Gain error", "Yes"],
         ["Cell-voltage front end (V)", "Multiplexed per-cell measurement reported over a bus", "Bias, drift, frozen value", "Yes"],
         ["Thermistor, thermocouple (T)", "Low cost, average to high accuracy", "Bias, frozen value", "No"],
         ["Fibre Bragg grating (T)", "High accuracy and fast response, high cost", "&mdash;", "No"]]))
A(sub("2.3", "Threat model"))
A("""<p>The adversary can modify voltage and current values between the cell and the BMS controller, on the in-vehicle bus, or between the vehicle and a cloud service (Fig. 2), for example through a compromised sensing front end, a spoofed bus message or a manipulated telematics record [[murlidharan,naseri]]. The adversary is assumed not to know the parameters of the twin and not to have manipulated the two cycles used to fit it; the influence of both assumptions is discussed in Section 6.8. Six attack families are studied (Table 4). The coordinated attack is the hardest case for residual checks, because it scales the current and shifts the voltage by the matching ohmic drop, so that the apparent resistance is unchanged. Functional-safety analysis of such hazards falls under ISO 26262 [[iso26262]] and the corresponding threat analysis under ISO/SAE 21434 [[iso21434]]; this paper addresses the detection component that such analyses require.</p>""")
A(fig(svg_threat(), "<b>Fig. 2.</b> Threat model. Manipulation can occur at the sensor, on the in-vehicle bus or on the telematics and cloud path. The defence studied here is the residual of a per-cell open-loop twin, which can run in the BMS controller or in the cloud."))
A(table(4, "Attack families and magnitudes. Attacks start at 30% of a cycle and persist to its end.",
        ["Family", "Channel", "Magnitudes", "Effect from onset"],
        [["Voltage bias", "V", "5&ndash;250 mV", "Constant offset"],
         ["Voltage drift", "V", "10&ndash;100 mV", "Linear ramp to final value"],
         ["Current gain", "I", "1&ndash;25%", "Multiplicative error"],
         ["Current offset", "I", "0.5&ndash;5% of peak", "Constant offset"],
         ["Voltage freeze", "V", "&mdash;", "Held at the value at onset"],
         ["Coordinated", "V and I", "2&ndash;10%", "Current gain with matching ohmic voltage shift"]]))

# 3. Related work
A(sec(3, "Related work"))
A(sub("3.1", "Battery modelling"))
A("""<p>Battery models are grouped into model-based and data-driven approaches [[rahmani]]. Empirical models such as the Shepherd, Nernst and Unnewehr formulations, zero-state hysteresis models and the enhanced self-correcting model relate voltage, current and SoC algebraically and respond quickly, but with limited accuracy [[plett2015]]. Equivalent-circuit models (ECMs) such as the Rint, Thevenin and PNGV models add an ohmic resistance and resistor&ndash;capacitor (RC) branches that reproduce the transient response and can be identified from pulse tests [[he2011]]; physico-chemically consistent ECMs and pseudo-two-dimensional electrochemical models [[doyle1993]] describe intra-cell transport at much higher computational cost. Data-driven models (neural networks, support vector machines, ensembles and hybrids) learn the mapping from measurements to states, at the cost of large training sets and limited extrapolation [[rahmani]]. Table 5 summarises these classes and indicates which elements the present framework uses.</p>""")
A(table(5, "Battery model classes (after [[rahmani,plett2015]]) and their role in this work.",
        ["Model class", "Strengths", "Limitations", "Role in this work"],
        [["Empirical (Shepherd, Nernst, hysteresis, self-correcting)", "Simple, fast", "Low accuracy, little dynamics", "&mdash;"],
         ["Rint ECM", "Simplest ECM, ohmic drop", "Steady state only", "Charge-dependent ohmic term <i>R</i><sub>0</sub>(<i>q</i>)"],
         ["Thevenin ECM (1&ndash;3 RC)", "Transient response, identifiable from data", "Parameters change with ageing and temperature", "RC branches with fixed time constants, refitted per cell"],
         ["PNGV ECM", "Captures change of electromotive force", "More parameters", "&mdash;"],
         ["Physico-chemically consistent ECM, P2D model", "Internal states and degradation", "Too costly for on-board use", "Future work"],
         ["Data-driven (NN, SVM, ensembles)", "High accuracy with sufficient data", "Data hungry; weak extrapolation", "SoH estimator (gradient boosting, 1D CNN)"]],
        wide=True))
A(sub("3.2", "State-of-X estimation"))
A("""<p>SoX estimation methods are classed as direct (Coulomb counting, open-circuit-voltage and impedance look-up), model-based and data-driven [[rahmani]]. Model-based estimators correct a state-space ECM with a filter or observer, such as the EKF and its adaptive, unscented and sigma-point variants, H&infin; filters, or sliding-mode and proportional-integral observers; their accuracy depends on the model, and their closed-loop correction is what makes them robust to noise. Data-driven estimators use Gaussian process regression, support vector machines, random forests, gradient boosting or recurrent and convolutional networks. For SoH, feature-based learning on charge&ndash;discharge curves has been effective: early-cycle features predict cycle life [[severson]], aging-feature libraries and voltage-aligned capacity differences track SoH across chemistries [[wang2023]], and features from partial recharges suit vehicles that rarely complete a full cycle [[li2024]]. Incremental capacity analysis (ICA), which reads degradation modes from the d<i>Q</i>/d<i>V</i> curve [[dubarry2012]], is the usual physically motivated baseline. Table 6 extends the quantitative comparison of [[rahmani]] with representative estimators and with the present result. The values come from different cells, protocols and states, so they indicate typical accuracy rather than a ranking.</p>""")
A(table(6, "Comparative analysis of model-based and data-driven estimators (rows 1&ndash;6 as compiled in [[rahmani]] from the sources cited).",
        ["Ref.", "Method", "Category", "Cells / profile", "State", "Reported accuracy"],
        [["[[xiong2012]]", "Adaptive EKF, Thevenin ECM", "Model-based, filter", "LiMn<sub>2</sub>O<sub>4</sub>; UDDS", "SoC", "RMSE and MAE &lt; 2%"],
         ["[[huang2018]]", "EKF / UKF, first-order ECM", "Model-based, filter", "NMC; DST, FUDS", "SoC", "RMSE 0.72% / 0.40%"],
         ["[[chen2021]]", "Improved H&infin; filter, RLS identification", "Model-based, filter", "NMC; DST, FUDS", "SoC", "Error within 3%"],
         ["[[deng2020]]", "GPR / autoregressive GPR", "Data-driven", "NMC four-cell pack; FUDS", "SoC", "RMSE 0.67% / 0.12% (fresh cells)"],
         ["[[yang2019]]", "Stacked LSTM", "Data-driven", "LFP 18650; DST, FUDS, US06", "SoC", "RMSE &asymp; 2%, MAE &asymp; 1%"],
         ["[[lipu2022]]", "Optimised random forest regression", "Data-driven", "NMC, NCA; HPPC, DST, FUDS", "SoC", "RMSE 0.38&ndash;0.82%"],
         ["[[wang2023]]", "Aging-feature library with selection", "Data-driven", "Several chemistries and protocols", "SoH", "RMSE &lt; 0.29% in transfer tests"],
         ["This work", "Gradient boosting on partial voltage-aligned curves", "Data-driven, checked by physics twin", "LFP, NMC; 43 held-out cells, 4 laboratories", "SoH", "RMSE 0.71&ndash;1.44% on three datasets, 3.42% on the fourth; 1.60% overall"]],
        wide=True, ours_last=True))
A(sub("3.3", "Fault diagnosis"))
A("""<p>Rahmani <i>et al.</i> organise BMS fault diagnosis around a common terminology (cause, mechanism, feature, mode, detection, isolation) and divide faults into battery, sensor and actuator faults [[rahmani]]. Table 7 maps that terminology onto tampered telemetry; it makes explicit that tamper detection can reuse the diagnosis pipeline of data acquisition, feature extraction, detection and isolation.</p>""")
A(table(7, "Fault-diagnosis terminology of [[rahmani]] applied to tampered telemetry.",
        ["Term", "Meaning in this work"],
        [["Fault", "A telemetry channel that no longer reports the physical quantity it measures"],
         ["Fault cause", "Injection at the sensor, the in-vehicle bus or the cloud link; or a failing sensor"],
         ["Fault mechanism", "Offset, multiplicative gain, slow drift, freezing, coordinated scaling of V and I"],
         ["Fault feature", "Signed residual shift, residual slope, correlation of the residual with current and with charge, change in signal variability"],
         ["Fault mode", "Six attack families (Table 4)"],
         ["Detection", "Robust shift and CUSUM test on the twin residual"],
         ["Isolation", "Attack family and subsystem (voltage sensor, current sensor, coordinated, bus freeze)"],
         ["Estimation and response", "Residual magnitude; quarantine and reconstruction of the affected stretch"]]))
A("""<p>Diagnosis methods are either model-based, thresholding the residual between a model output and the measurement, or non-model-based, relying on signal processing or learned classifiers [[rahmani]]. Table 8, adapted from the survey in [[rahmani]], lists representative methods. Two observations motivate the present design. First, several model-based sensor-fault detectors define their residual between two state estimates that are both driven by the same measurements, so a coordinated manipulation can move both. Second, the learned detectors reach high accuracy on natural faults [[qiao2024,gan2021,livae,zitouni]] but are trained on the data they monitor, which an attacker who can write to the stream can also poison.</p>""")
A(table(8, "Model-based and non-model-based diagnosis methods (adapted from [[rahmani]]) and the approach of this work.",
        ["Approach", "Ref.", "Fault type", "Principle"],
        [["Model-based", "[[lij2023]]", "Current-sensor fault", "Multi-model fusion for joint SoC estimation and current-sensor diagnosis"],
         ["Model-based", "[[xiong2019]]", "Current and voltage sensor faults", "Residual between Coulomb-counted SoC and an RLS&ndash;UKF joint estimate"],
         ["Model-based", "[[xu2022]]", "Soft short circuit", "Residual between an H&infin;-observer SoC and Coulomb-counted SoC"],
         ["Non-model-based", "[[qiao2024]]", "Internal short circuit", "Gradient-boosting trees on partial voltage curves detect and locate the fault"],
         ["Non-model-based", "[[gan2021]]", "Over-discharge", "Cut-off voltage check followed by an XGBoost classifier"],
         ["Non-model-based", "[[shang2020]]", "Short and open circuit", "Modified sample entropy of voltage fluctuations"],
         ["Hybrid", "This work", "Falsified V and I, frozen bus signal, coordinated V&ndash;I attack", "Residual of an open-loop per-cell twin not driven by measured voltage, with CUSUM; gradient boosting for family and subsystem, checked by a depth-3 rule tree on physical residual features"]],
        wide=True, ours_last=True))
A(sub("3.4", "Digital twins, security and explainability"))
A("""<p>A digital twin is a virtual model that receives data from its physical counterpart and estimates its present and future state [[botin]]; Rahmani <i>et al.</i> expect twins combined with cloud computing to relieve the computational limits of on-board BMSs [[rahmani]]. The same connectivity enlarges the attack surface [[naseri]]. Proposed defences include cryptographic authentication and secure firmware [[murlidharan]], blockchain-based integrity [[kim]] and secure acquisition hardware [[basic]]. These protect data in transit but not a value falsified at or before the sensor. Learned detectors of false data injection have been demonstrated on simulator data [[srinath]], and adversarial attack policies have been derived for battery systems [[padisala]], but evaluations on recorded cells from several laboratories, with genuine ageing as a control, are rare. Explainable methods for battery health mostly use post-hoc attributions such as SHAP [[lundberg2017]] to identify which features drive a learned estimate [[wangxai,hossen]]. Attributions state which input moved an output, not whether the input is physically plausible, and they are produced by the model whose decision is being explained.</p>""")
A(sub("3.5", "Research gaps"))
A("""<p>Table 9 lists the gaps identified in the review and the response of this work to each.</p>""")
A(table(9, "Research gaps and the response in this work.",
        ["Gap", "Response", "Section"],
        [["G1. SoH estimation, attack detection and explanation are studied separately, on different data", "One pipeline evaluated on the same held-out cells", "4, 6"],
         ["G2. Detection relies on simulated faults and seldom measures false alarms on genuine ageing", "Real recordings from four laboratories; Tier C aged cells as a negative control", "4.2, 6.2"],
         ["G3. Adaptive observers can absorb slow or current-channel manipulation", "Open-loop per-cell twin, compared with an EKF that uses the same model", "4.4, 6.2"],
         ["G4. Explanations come from the deciding model; repair of quarantined signals is rare", "Independent rule view with an agreement measure; physics-based reconstruction", "4.6, 4.7, 6.3, 6.4"]]))

# 4. Methodology
A(sec(4, "Proposed framework"))
A(sub("4.1", "Overview"))
A("""<p>The framework (Fig. 3) takes recorded cell telemetry and produces, for each cell and cycle, an SoH estimate, a tamper decision, the attack family and affected subsystem, a rule-based explanation and, where needed, a reconstruction of voltage. Its core is a pair of independent judges. The data-driven judge (M2) estimates SoH from the shape of charge and discharge curves. The physics judge (M1) is a small ECM fitted to each cell from its own earlier trusted cycles; it predicts voltage from measured current alone and is never corrected by measured voltage. A falsified signal therefore leaves a residual that cannot be removed without knowledge of the twin. The residual feeds the detector (M3), the provenance and diagnosis stage (M4, M5) with its rule view, and the reconstruction (M6); a cycle whose input is quarantined is not passed to the SoH estimator.</p>""")
A(fig(svg_framework(), "<b>Fig. 3.</b> Proposed framework. The data-driven judge (M2) estimates SoH; the per-cell physics twin (M1), independent of the measured voltage, supplies the residual used for detection (M3), provenance and diagnosis (M4, M5) and reconstruction (M6). Attacks are injected only into evaluation copies of cells whose trust tier permits it."))
A(sub("4.2", "Data corpus, trust tiers and preprocessing"))
A("""<p>Seventeen public dataset views, obtained from the original repositories or through the BatteryLife collection [[batterylife]], were converted from 131 GB of raw files to 44 GB of Parquet under one schema: time in seconds, voltage in volts, current in amperes, temperature in degrees Celsius, capacity in ampere-hours and a cycle index. Column names and unit scale factors were read from the files themselves; for example, some datasets store current in milliamperes and others time in minutes. Each cell is assigned once to a trust tier (Fig. 4), and the attack injector refuses to modify cells in protected tiers, so that the data used to calibrate the physics reference can never be attacked. Calibration datasets (Tier T) include CALCE [[calce]], Oxford [[oxford]] and NASA [[nasa]]; ISU [[isu]] and Tongji belong to Tier V but contribute no labelled test cells.</p>""")
A(fig(svg_data(), "<b>Fig. 4.</b> Data organisation. Every cell is assigned once to a trust tier that the code enforces; Tier V cells are split by physical cell, and Tier C cells are never attacked and serve as a negative control for false alarms."))
A("""<p>The study uses a real-data bundle of 353 cells and 524,504 cycles (Table 10). Preprocessing rebuilds a monotonic clock where a dataset resets it at every step, segments cycles from current where no index exists, and computes for every cycle the charge moved as a function of voltage, Q(V), on a fixed 64-point voltage grid per chemistry. Fig. 5 shows aligned discharge curves for an LFP and an NMC test cell: ageing shortens the curve and changes its shape well before the end of discharge, which is the information the SoH estimator uses. Full-resolution streams of 25 cycles per cell, spread over each cell&rsquo;s life, are kept for the twin.</p>""")
A(table(10, "Real-data bundle used in this study (values computed from the bundle).",
        ["Dataset", "Chemistry", "Tier", "Cells", "Cycles", "Median capacity (Ah)", "Clock", "Ref."],
        [["Stanford", "LFP", "V", "139", "114,326", "0.91", "No", "[[severson]]"],
         ["HUST", "LFP", "V", "77", "146,122", "1.11", "Yes", "[[hustdata]]"],
         ["XJTU", "NMC", "V", "47", "25,055", "1.83", "Yes", "[[xjtudata]]"],
         ["Farasis", "NMC", "V", "30", "166,669", "69.4", "No", "[[batterylife]]"],
         ["RWTH", "NMC", "C", "15", "2,415", "1.03", "Yes", "[[rwth]]"],
         ["SDU", "LFP", "C", "15", "9,745", "2.10", "Yes", "[[batterylife]]"],
         ["SNL", "LFP", "C", "15", "55,665", "0.92", "Yes", "[[archive]]"],
         ["UL-Purdue", "LFP", "C", "15", "4,507", "2.81", "Yes", "[[archive]]"],
         ["Total", "", "", "353", "524,504", "", "", ""]],
        wide=True, cls="num", ours_last=True))
A(fig("fig_qv.png", "<b>Fig. 5.</b> Voltage-aligned discharge curves Q(V) of a HUST (LFP) and an XJTU (NMC) test cell at 14 points of their lives, coloured by SoH. The SoH estimator uses a partial voltage window of such curves and never the end point."))
A(sub("4.3", "Data-driven SoH estimation"))
A("""<p>The SoH label of cycle <i>c</i> is its discharge capacity relative to the cell&rsquo;s reference capacity, the median of complete early cycles 2&ndash;11:</p>""")
A(eq("SoH<sub><i>c</i></sub> = 100 &middot; <i>Q</i><sub>dis,<i>c</i></sub> / <i>Q</i><sub>ref</sub>.", 1))
A("""<p class="noind">Only cycles whose discharge reaches the dataset&rsquo;s deep-discharge voltage are labelled, so that partial cycles do not produce spurious labels. The input is the Q(V) curve restricted to a voltage window that at least 90% of training cycles cover, with the outer 20% trimmed and charge counted from the window start:</p>""")
A(eq("<b>x</b><sub><i>c</i></sub> = [&thinsp;<i>Q</i><sub><i>c</i></sub>(<i>v<sub>j</sub></i>) &minus; <i>Q</i><sub><i>c</i></sub>(<i>v</i><sub>lo</sub>)&thinsp;],&emsp; <i>v</i><sub>lo</sub> &le; <i>v<sub>j</sub></i> &le; <i>v</i><sub>hi</sub>,", 2))
A("""<p class="noind">so that the capacity of the cycle, which defines the label, is never an input. Ridge regression, gradient boosting [[friedman2001]] and a one-dimensional convolutional network (1D CNN) are compared per dataset on validation cells, and the best is scored once on the test cells. ICA features with the same regressor form the baseline [[dubarry2012]].</p>""")
A(sub("4.4", "Per-cell open-loop twin"))
A("""<p>The twin is an ECM that is linear in its parameters:</p>""")
A(eq("<i>V&#770;</i>[<i>k</i>] = OCV(<i>q</i>[<i>k</i>]) + <i>R</i><sub>0</sub>(<i>q</i>[<i>k</i>])&thinsp;<i>I</i>[<i>k</i>] + &Sigma;<sub><i>j</i>=1</sub><sup>3</sup> <i>R<sub>j</sub></i>&thinsp;<i>I</i><sub>f,<i>j</i></sub>[<i>k</i>],", 3))
A(eq("<i>q</i>[<i>k</i>] = &Sigma;<sub><i>i</i>&le;<i>k</i></sub> <i>I</i>[<i>i</i>]&thinsp;&Delta;<i>t<sub>i</sub></i>,", 4))
A(eq("<i>I</i><sub>f,<i>j</i></sub>[<i>k</i>] = <i>I</i><sub>f,<i>j</i></sub>[<i>k</i>&minus;1] + (&Delta;<i>t<sub>k</sub></i>/&tau;<sub><i>j</i></sub>)&thinsp;(<i>I</i>[<i>k</i>] &minus; <i>I</i><sub>f,<i>j</i></sub>[<i>k</i>&minus;1]),", 5))
A(eq("<i>r</i>[<i>k</i>] = <i>V</i><sub>meas</sub>[<i>k</i>] &minus; <i>V&#770;</i>[<i>k</i>],", 6))
A("""<p class="noind">where <i>q</i> is the charge since the start of the cycle obtained by Coulomb counting the measured current; OCV(<i>q</i>) is the cell&rsquo;s own voltage-against-charge curve, represented by a piecewise-linear basis with 20 knots; <i>R</i><sub>0</sub>(<i>q</i>) is a charge-dependent ohmic term (the Rint element); and <i>I</i><sub>f,<i>j</i></sub> is the current low-pass filtered with time constants &tau;<sub><i>j</i></sub> of 10, 60 and 300 s, whose learned resistances form the RC polarisation branches of a Thevenin model [[plett2015,he2011]]. The parameter vector &theta; is identified by ridge least squares on the cell&rsquo;s two previous regular cycles,</p>""")
A(eq("&theta;&#770; = (<b>X</b><sup>T</sup><b>X</b> + &lambda;<i>n</i><b>I</b>)<sup>&minus;1</sup><b>X</b><sup>T</sup><b>v</b>,&emsp; &lambda; = 10<sup>&minus;4</sup>,", 7))
A("""<p class="noind">and the twin is then run open loop over the evaluated cycle; only the starting charge offset is aligned on the first 30% of the cycle. Because <i>q</i> is integrated from the measured current, a falsified current changes the predicted voltage and accumulates through the cycle, so the residual responds to current attacks as well as to voltage attacks (Fig. 8). Refitting on each cell&rsquo;s recent history lets the twin follow genuine ageing, which is what keeps false alarms low on aged cells; the fit costs one small linear solve per cell.</p>""")
A(sub("4.5", "Residual-based detection"))
A("""<p>The residual after onset is standardised with the median <i>m</i> and the median absolute deviation (MAD) of the residual on the trusted part of the cycle, <i>z</i>[<i>k</i>] = (<i>r</i>[<i>k</i>] &minus; <i>m</i>)/(1.4826&thinsp;MAD). To absorb residual autocorrelation, <i>z</i> is summarised by medians <i>z&#772;<sub>b</sub></i> of blocks of about 20 samples, and the cycle score is the larger of a robust shift statistic and a two-sided cumulative-sum (CUSUM) statistic [[page1954]]:</p>""")
A(eq("<i>s</i> = max(&thinsp;|median(<i>z</i>)|&thinsp;&radic;<i>B</i>,&ensp; max<sub><i>b</i></sub> <i>S</i><sub><i>b</i></sub><sup>&plusmn;</sup>&thinsp;),", 8))
A(eq("<i>S</i><sub><i>b</i></sub><sup>&plusmn;</sup> = max(&thinsp;0,&ensp;<i>S</i><sub><i>b</i>&minus;1</sub><sup>&plusmn;</sup> &plusmn; <i>z&#772;<sub>b</sub></i> &minus; &kappa;&thinsp;),&emsp; &kappa; = 0.5,", 9))
A("""<p class="noind">with <i>B</i> blocks. Rows near the voltage extremes, where a linear twin is least accurate, are masked. The alarm threshold gives 1% false alarms on clean validation cycles. For persistent attacks, per-cycle scores standardised against clean validation cycles, <i>u<sub>n</sub></i>, are accumulated by a one-sided CUSUM over runs of <i>N</i> = 3 or 5 consecutive evaluation cycles of the same cell,</p>""")
A(eq("<i>C<sub>n</sub></i> = max(&thinsp;0,&ensp;<i>C</i><sub><i>n</i>&minus;1</sub> + <i>u<sub>n</sub></i> &minus; &kappa;&thinsp;),", 10))
A("""<p class="noind">and an alarm is raised when max<sub><i>n</i>&le;<i>N</i></sub> <i>C<sub>n</sub></i> exceeds a threshold <i>h<sub>N</sub></i> set for 1% false alarms over clean validation runs of length <i>N</i>.</p>""")
A(sub("4.6", "Provenance, diagnosis and explanation"))
A("""<p>A provenance classifier (M4) decides tampered or clean from the detector scores and the physical signature of the post-onset residual: signed shift in millivolts and in standard deviations, slope, correlation with current and with accumulated charge, change in voltage variability and twin fit error. Classes are weighted for balance, and the threshold is fixed by cell-grouped cross-validation on training cells at 5% false alarms. A gradient-boosting classifier (M5) on the same features names the attack family and the subsystem: voltage sensor, current sensor, coordinated attack on both channels, or frozen bus signal. As a second view, a depth-3 decision tree is trained only on the residual signature; its rules read physically, for example &ldquo;no voltage variability after onset&rdquo; for a bus freeze, &ldquo;residual shift that grows with accumulated charge&rdquo; for a current-sensor error and &ldquo;constant shift without slope&rdquo; for a voltage-sensor bias. When the two views disagree, the case is referred to an operator.</p>""")
A(sub("4.7", "Reconstruction of quarantined voltage"))
A("""<p>For a lost or quarantined stretch [<i>k</i><sub>0</sub>, <i>k</i><sub>1</sub>) of 1 to 30 min, voltage is rebuilt from the surviving current. With <i>e</i><sub>0</sub> = <i>V</i>[<i>k</i><sub>0</sub>&minus;1] &minus; <i>V&#770;</i>[<i>k</i><sub>0</sub>&minus;1] and <i>e</i><sub>1</sub> = <i>V</i>[<i>k</i><sub>1</sub>] &minus; <i>V&#770;</i>[<i>k</i><sub>1</sub>], the causal and bridged twins are</p>""")
A(eq("<i>V&#771;</i><sub>causal</sub>[<i>k</i>] = <i>V&#770;</i>[<i>k</i>] + <i>e</i><sub>0</sub>,", 11))
A(eq("<i>V&#771;</i><sub>bridged</sub>[<i>k</i>] = <i>V&#770;</i>[<i>k</i>] + (1 &minus; <i>w<sub>k</sub></i>)&thinsp;<i>e</i><sub>0</sub> + <i>w<sub>k</sub></i>&thinsp;<i>e</i><sub>1</sub>,", 12))
A("""<p class="noind">where <i>w<sub>k</sub></i> rises linearly in time from 0 to 1 across the gap. The causal twin uses no data after the gap and can run in real time; the bridged twin meets the trusted readings at both ends. Every reconstructed sample is flagged. A physics-based reconstruction is preferred to a learned imputer because an imputer trained on live data inherits any poisoning of that data.</p>""")

# 5. Setup
A(sec(5, "Experimental setup"))
A(sub("5.1", "Splits and protocol"))
A("""<p>The 293 Tier V cells were split by physical cell into 206 training, 44 validation and 43 test cells with a fixed seed, so no cell appears in more than one set. Model type, voltage window, label rule and thresholds were chosen on training and validation cells only, and the test cells were used once for the reported results. SoH is reported on the 43 test cells from Stanford, HUST, XJTU and Farasis. Detection, diagnosis and reconstruction need a time base and are therefore reported on HUST (13 test cells, 195 evaluated cycles) and XJTU (4 test cells, 56 evaluated cycles); Stanford and Farasis record no usable clock. For each evaluated cycle the twin is refitted on the cell&rsquo;s two previous regular cycles, and the cycle is scored clean and under every attack of Table 4 with onset at 30% of the cycle. False alarms are also measured on the 60 genuinely aged Tier C cells. For reconstruction, a stretch starting at 40% of the cycle is removed: 104 gaps per length from 1 to 15 min and 26 of 30 min on HUST, and 32 per length on XJTU.</p>""")
A(sub("5.2", "Baselines"))
A("""<p>The SoH baselines are ICA features with the same regressor and a 1D CNN on the same partial curves. The detection baselines are (i) an EKF that uses the same twin as its measurement model, re-estimates the state of charge from every voltage sample as a BMS observer does [[plett2004]], and applies a &chi;&sup2; test to its normalised innovations &nu;<sup>2</sup>/<i>S</i>; (ii) a one-step autoregressive (ARX) voltage predictor with a CUSUM on its prediction errors; and (iii) a voltage range check against the limits observed in the history cycles. Reconstruction is compared with linear interpolation and with holding the last valid value.</p>""")
A(sub("5.3", "Metrics"))
A("""<p>SoH accuracy is reported as RMSE, mean absolute error (MAE) and the coefficient of determination R&sup2;,</p>""")
A(eq("RMSE = [&thinsp;(1/<i>n</i>)&thinsp;&Sigma;<sub><i>c</i></sub>(<i>y<sub>c</sub></i> &minus; <i>y&#770;<sub>c</sub></i>)<sup>2</sup>&thinsp;]<sup>1/2</sup>,", 13))
A(eq("MAE = (1/<i>n</i>)&thinsp;&Sigma;<sub><i>c</i></sub>|<i>y<sub>c</sub></i> &minus; <i>y&#770;<sub>c</sub></i>|,", 14))
A(eq("R<sup>2</sup> = 1 &minus; &Sigma;<sub><i>c</i></sub>(<i>y<sub>c</sub></i> &minus; <i>y&#770;<sub>c</sub></i>)<sup>2</sup> / &Sigma;<sub><i>c</i></sub>(<i>y<sub>c</sub></i> &minus; <i>y&#772;</i>)<sup>2</sup>,", 15))
A("""<p class="noind">in percentage points of SoH, with a 95% bootstrap interval over test cells and repetition with five seeds. Detection is reported as the area under the receiver operating characteristic curve (AUC), the probability that an attacked cycle scores higher than a clean one (0.5 is chance), and as detection and false-alarm rates at the working threshold. Diagnosis is reported as classification accuracy and as the agreement between the classifier and the rule tree; reconstruction as the median RMSE over the gap in millivolts. Table 11 lists the implementation settings.</p>""")
A(table(11, "Implementation settings (all chosen on training and validation data).",
        ["Component", "Setting"],
        [["Split", "Cell-level, seed 42; 206 / 44 / 43 Tier V cells"],
         ["SoH input", "Q(V) on a 64-point grid; window covered by &ge; 90% of training cycles; outer 20% trimmed"],
         ["SoH models", "Ridge, gradient boosting, 1D CNN; selection per dataset on validation RMSE"],
         ["Twin", "20 OCV knots; &tau; = 10, 60, 300 s; ridge &lambda; = 10<sup>&minus;4</sup>; two history cycles"],
         ["Detection", "Onset at 30% of cycle; blocks of &asymp; 20 samples; &kappa; = 0.5; 1% false alarms on validation"],
         ["Multi-cycle", "One-sided CUSUM over <i>N</i> = 3 and 5 cycles"],
         ["Provenance", "Balanced class weights; threshold at 5% false alarms by cell-grouped CV"],
         ["Diagnosis", "Gradient boosting; rule view: decision tree of depth 3 on residual features"],
         ["Reconstruction", "Gap start at 40% of cycle; gaps of 1, 5, 15 and 30 min"]]))

# 6. Results
A(sec(6, "Results and discussion"))
A(sub("6.1", "State-of-health estimation"))
A("""<p>Table 12 reports model selection on the validation cells. Gradient boosting was best on Stanford, HUST and XJTU, with validation RMSE between 0.70% and 1.06%, while on Farasis the 1D CNN was clearly better (1.87% against 3.39%). All models fitted in under a minute on a laptop CPU, and the linear ridge model was already within 0.3&ndash;0.4 points of the best model on the three cell-level datasets, which indicates that most of the information is carried by the representation rather than by model capacity.</p>""")
A(table(12, "SoH model selection on validation cells (ridge / gradient boosting / 1D CNN; RMSE and MAE in percentage points of SoH; selected model in bold).",
        ["Dataset", "Val. RMSE", "Val. MAE", "Val. R&sup2;", "Window points (charge + discharge)", "Fit time (s)"],
        [["Stanford", "1.36 / <b>1.06</b> / 1.39", "0.86 / <b>0.74</b> / 0.93", "0.965 / <b>0.979</b> / 0.964", "0 + 17", "0.5 / 8.1 / 18.8"],
         ["HUST", "1.11 / <b>0.70</b> / 0.82", "0.79 / <b>0.50</b> / 0.64", "0.977 / <b>0.991</b> / 0.987", "19 + 31", "1.6 / 23.2 / 46.3"],
         ["XJTU", "1.07 / <b>0.72</b> / 0.76", "0.82 / <b>0.56</b> / 0.56", "0.957 / <b>0.981</b> / 0.979", "14 + 31", "0.1 / 14.6 / 7.1"],
         ["Farasis", "7.06 / 3.39 / <b>1.87</b>", "5.11 / 2.01 / <b>0.94</b>", "&minus;1.83 / 0.35 / <b>0.80</b>", "0 + 25", "0.1 / 8.3 / 10.8"]],
        wide=True, cls="num"))
A("""<p>Table 13 gives the results on the test cells. The selected model reduced the ICA error by 35% on Stanford, 48% on HUST, 67% on XJTU and 54% on Farasis, and gradient boosting outperformed the 1D CNN on the same inputs wherever it was selected (Fig. 6). Across all 43 test cells and 47,057 cycles the RMSE was 1.60% with R&sup2; = 0.958. Results were stable across seeds (standard deviation &le; 0.03 points) except on Farasis (0.23). Fig. 7 shows predicted against true SoH and one trajectory per dataset: Stanford, HUST and XJTU trajectories are followed closely through the knee of the ageing curve, including the early capacity rise of the XJTU cell. The largest deviations are a group of late-life Stanford cycles and the Farasis modules, whose cycles are reconstructed from current because neither capacity nor time is recorded; the downward outliers in the Farasis labels are partial cycles that the full-discharge rule does not fully remove.</p>""")
A(table(13, "SoH estimation on held-out test cells (RMSE and MAE in percentage points of SoH).",
        ["Dataset", "Chem.", "Model", "Cells", "Cycles", "RMSE (95% CI)", "RMSE, 5 seeds", "MAE", "R&sup2;", "ICA RMSE", "1D CNN RMSE"],
        [["Stanford", "LFP", "Gradient boosting", "20", "15,280", "1.44 (0.53&ndash;2.34)", "1.42 &plusmn; 0.03", "0.71", "0.970", "2.21", "2.02"],
         ["HUST", "LFP", "Gradient boosting", "13", "25,998", "1.20 (0.74&ndash;1.54)", "1.21 &plusmn; 0.01", "0.89", "0.974", "2.31", "1.37"],
         ["XJTU", "NMC", "Gradient boosting", "4", "1,506", "0.71 (0.39&ndash;0.93)", "0.71 &plusmn; 0.00", "0.57", "0.984", "2.14", "1.32"],
         ["Farasis", "NMC", "1D CNN", "6", "4,273", "3.42 (0.83&ndash;7.78)", "3.21 &plusmn; 0.23", "2.49", "0.672", "7.51", "3.42"],
         ["All", "", "", "43", "47,057", "1.60 (1.02&ndash;2.12)", "", "0.97", "0.958", "", ""]],
        wide=True, cls="num", ours_last=True))
A(fig("fig_soh_bars.png", "<b>Fig. 6.</b> Test RMSE of the selected model against the ICA baseline and the 1D CNN on the same partial curves.", wide=False))
A(fig("fig_soh.png", "<b>Fig. 7.</b> SoH on held-out test cells: (a) estimated against true SoH for all test cycles; (b)&ndash;(e) true SoH (black) and estimates (colour) for one test cell per dataset."))
A("""<p>Two further experiments bound what the estimator learns (Table 14). A leakage ablation gave the model the full curve down to the cut-off voltage. On HUST and Stanford this changed the validation error little (0.70% to 0.68%, 1.06% to 0.94%), confirming that the partial window carries most of the information. On XJTU and Farasis the end point would help (0.72% to 0.52%, 3.39% to 0.89%), which is precisely why it is excluded: in service a full discharge to cut-off is rare, and a model that relies on it would not be usable. Transfer across laboratories failed: training on one dataset and testing on another of the same chemistry gave 10&ndash;29% RMSE, against 0.7&ndash;3.4% within a dataset. In the HUST-to-Stanford case only 34% of the voltage window is covered on the target, and in every case charge protocol and rate change the curve shape, so a deployed estimator needs data from its own protocol. The within-dataset accuracy is of the same order as feature-based SoH estimators reported on single-laboratory data in Table 6 [[wang2023,li2024]]; the cross-dataset result shows how strongly such figures can depend on the protocol.</p>""")
A(table(14, "Leakage ablation on validation cells and cross-dataset transfer on test cells (RMSE, %).",
        ["Experiment", "Setting", "RMSE", "Reference", "Window coverage on target"],
        [["Ablation", "HUST: partial window &rarr; full curve", "0.68", "0.70 (partial)", "&mdash;"],
         ["Ablation", "Stanford: partial window &rarr; full curve", "0.94", "1.06 (partial)", "&mdash;"],
         ["Ablation", "XJTU: partial window &rarr; full curve", "0.52", "0.72 (partial)", "&mdash;"],
         ["Ablation", "Farasis: partial window &rarr; full curve", "0.89", "3.39 (partial)", "&mdash;"],
         ["Transfer", "Stanford &rarr; HUST (LFP)", "9.98", "1.20 within HUST", "95%"],
         ["Transfer", "HUST &rarr; Stanford (LFP)", "14.68", "1.44 within Stanford", "34%"],
         ["Transfer", "XJTU &rarr; Farasis (NMC)", "15.56", "3.42 within Farasis", "100%"],
         ["Transfer", "Farasis &rarr; XJTU (NMC)", "28.80", "0.71 within XJTU", "100%"]],
        wide=True))

A(sub("6.2", "Attack detection"))
A("""<p>Fig. 8 illustrates the detection principle on a HUST test cell. The twin, fitted on the two previous cycles, follows the clean cycle with a residual of tens of millivolts that reflects the model error of a linear ECM (median fit error 33 mV on HUST and 49 mV on XJTU test cycles). After onset, a 25 mV voltage bias lifts the residual by a constant amount, while a 5% current gain error leaves the voltage untouched but corrupts the Coulomb-counted charge, so the residual drifts away from the clean one as charge accumulates and departs sharply near the end of discharge.</p>""")
A(fig("fig_residual.png", "<b>Fig. 8.</b> (a) A measured HUST test cycle; (b) twin residual for the clean cycle and for a 25 mV voltage bias and a 5% current gain error, both starting at 30% of the cycle (smoothed with a 15-sample median for display)."))
A("""<p>Table 15 and Fig. 9 give the detection AUC on both datasets. On HUST the open-loop twin is the best detector for every family. The contrast with the EKF, which uses the identical twin as its measurement model, isolates the effect of closed-loop correction: for a 5% current gain error the twin reaches 0.97 and the EKF 0.54, for a 2% current offset 0.96 against 0.52, and for a 5% coordinated attack 0.96 against 0.52. The filter re-estimates the state of charge from each voltage sample and therefore absorbs current-channel errors and slowly growing voltage errors into its state; it also raised more false alarms on clean HUST cycles (4.6% against 1.0%). The ARX predictor is near chance throughout because it predicts each sample from the previous measured ones and so follows any persistent change. The voltage range check is competitive only for biases of 25 mV or more, and it cannot see current attacks at all. A frozen voltage is detected by the twin on both datasets (AUC 1.00 and 0.98).</p>""")


def auc_rows():
    rows = {(r["dataset"], r["attack"], float(r["magnitude"])): r
            for r in csv.DictReader(open(ROOT / "outputs/m3_v2/m3_v2_test_detection.csv")) if r["twin_auc"]}
    fams = [("voltage_bias_mV", "V bias (mV)"), ("voltage_drift_mV", "V drift (mV)"), ("current_gain_pct", "I gain (%)"),
            ("current_offset_pct", "I offset (%)"), ("coordinated_pct", "Coordinated (%)"), ("voltage_freeze", "V freeze")]
    cols = ("twin_auc", "ekf_auc", "arx_auc", "limits_auc")
    out = []
    for fam, label in fams:
        mags = sorted({m for (_, a, m) in rows if a == fam})
        for m in mags:
            h, x = rows[("HUST", fam, m)], rows[("XJTU", fam, m)]
            cells = []
            for r in (h, x):
                best = max(float(r[c]) for c in cols)
                cells += [f"<b>{float(r[c]):.2f}</b>" if float(r[c]) == best else f"{float(r[c]):.2f}" for c in cols]
            out.append([label if m == mags[0] else "", "&mdash;" if fam == "voltage_freeze" else f"{m:g}"] + cells)
    return out


A(table(15, "Detection AUC on test cells (0.5 = chance; bold: best detector per dataset and attack).",
        ["Attack", "Mag.", "HUST twin", "HUST EKF", "HUST ARX", "HUST limits", "XJTU twin", "XJTU EKF", "XJTU ARX", "XJTU limits"],
        auc_rows(), wide=True, cls="num compact", split=True))
A(fig("fig_auc.png", "<b>Fig. 9.</b> Detection AUC against attack magnitude for the proposed open-loop twin and three baselines, on HUST (solid lines, full bars) and XJTU (dashed lines, faded bars) test cells."))
A("""<p>On XJTU the twin is near chance for small attacks: AUC 0.43&ndash;0.51 for voltage biases and drifts up to 50 mV, current gain errors up to 10% and coordinated attacks, and 0.55&ndash;0.78 for current offsets. Only the range check detects biases of 25 mV and more (AUC 0.89&ndash;0.96). These cells hold a long constant-voltage phase at 4.2 V and discharge into a sharp end-of-discharge knee (Fig. 5, right); the linear twin misses that knee by up to 600 mV, and the resulting model error masks small attacks. The XJTU result therefore marks the limit of a linear twin rather than of the residual principle, and a twin with a non-linear open-circuit term near the cut-off voltages is the natural remedy. Clean-cycle false alarms of the combined detector were 1.0% on HUST and 5.4% on XJTU.</p>
<p>Within a single cycle, at the 1% false-alarm threshold, the combined detector caught 88% of 10% current-gain attacks and 82% of 50 mV biases on HUST, but only 22&ndash;26% of 25 mV biases and 5% gain errors. Because a persistent attack affects every subsequent cycle, accumulating evidence is effective (Fig. 10, Table 16): over five cycles, detection of these small attacks rose to 76&ndash;86% while false alarms stayed at 1.4%. On XJTU accumulation did not help small attacks (at most 20% over five cycles below 100 mV), consistent with the twin error discussed above.</p>""")
A(fig("fig_multicycle.png", "<b>Fig. 10.</b> Share of HUST test runs flagged when evidence is accumulated over <i>N</i> cycles (threshold set on clean validation runs of the same length).", wide=False))
A(table(16, "Share of test runs flagged with evidence accumulated over <i>N</i> cycles.",
        ["Attack", "HUST <i>N</i>=1", "<i>N</i>=3", "<i>N</i>=5", "XJTU <i>N</i>=5"],
        [["Clean (false alarms)", "1.0%", "1.8%", "1.4%", "15.0%"],
         ["Voltage bias 25 mV", "33%", "71%", "79%", "10%"],
         ["Voltage bias 50 mV", "94%", "100%", "100%", "13%"],
         ["Voltage drift 50 mV", "34%", "72%", "80%", "10%"],
         ["Current gain 5%", "38%", "80%", "84%", "10%"],
         ["Current offset 2%", "44%", "80%", "86%", "20%"],
         ["Coordinated 5%", "31%", "70%", "76%", "10%"],
         ["Voltage freeze", "100%", "100%", "100%", "100%"]], cls="num"))
A("""<p>The most important control is the behaviour on cells that age genuinely and are never attacked. Table 17 gives the false-alarm rates on the 60 Tier C cells from four laboratories. The twin and the combined detector raised at most 2.4% and 1.4% false alarms, and none on three of the four datasets, which confirms that per-cell refitting lets the twin follow ageing instead of reporting it as tampering.</p>""")
A(table(17, "False-alarm rate on genuinely aged, never-attacked Tier C cells.",
        ["Dataset", "Twin", "EKF", "ARX", "Limits", "Combined"],
        [["RWTH (NMC)", "0.0%", "0.0%", "0.0%", "0.0%", "0.0%"],
         ["SDU (LFP)", "2.4%", "2.9%", "1.4%", "0.0%", "1.4%"],
         ["SNL (LFP)", "0.0%", "1.5%", "2.5%", "0.0%", "0.0%"],
         ["UL-Purdue (LFP)", "0.0%", "0.0%", "0.0%", "0.0%", "0.0%"]], cls="num"))

A(sub("6.3", "Provenance, diagnosis and explanation"))
A("""<p>Table 18 summarises provenance and diagnosis on the test cells. The provenance classifier separated tampered from clean cycles with AUC 0.92 at 2.3% false alarms, consistent with its cell-grouped cross-validation on training cells (AUC 0.93 at 5.0%). On the 1,053 cycles that the detector flagged, which are the ones a BMS would diagnose, the attack family was named correctly in 97.1% and the subsystem in 96.3% of cases. Over all 3,168 attacked cycles, including those too small to be detected, accuracy fell to about 77%, because an undetectable attack cannot be attributed.</p>""")
A(table(18, "Provenance and diagnosis on test cells.",
        ["Measure", "Result"],
        [["Provenance (tampered vs. clean)", "AUC 0.92; detection 71%; false alarms 2.3%; balanced accuracy 0.85"],
         ["Provenance, cell-grouped CV (training cells)", "AUC 0.93; detection 72%; false alarms 5.0%"],
         ["Diagnosis on flagged cycles (1,053)", "Family 97.1%; subsystem 96.3%"],
         ["Diagnosis on all attacked cycles (3,168)", "Family 76.4% (balanced 79.9%); subsystem 77.7%"],
         ["Classifier and rule tree", "Agree 92.9%; agree and correct 91.4%"],
         ["Agreement by subsystem", "Bus freeze 100%; current sensor 96%; voltage sensor 94%; clean 73%"]]))
A(fig("fig_diagnosis.png", "<b>Fig. 11.</b> (a) Permutation importance of the provenance features (drop in test AUC); (b) subsystem confusion matrix on the cycles flagged by the detector."))
A("""<p>Fig. 11 explains these results. The provenance decision rests mainly on the twin&rsquo;s residual shift (permutation importance 0.24, against at most 0.05 for any other feature), which is the same physical quantity that the rule view reads, so the classifier and the rules are not two unrelated opinions. The confusion matrix shows that voltage-sensor attacks and bus freezes are never confused with anything else; the remaining errors are between current-sensor and coordinated attacks (30 and 7 cycles), which is expected because a coordinated attack is a current-sensor error accompanied by the matching voltage shift. Table 19 shows how detection and attribution depend on magnitude: both are poor for the smallest attacks and reach 90&ndash;100% from moderate magnitudes. Current-gain errors of 2&ndash;5% are detected but their origin is often mislabelled (19&ndash;30% correct), because at small magnitudes their signature resembles that of a coordinated attack.</p>""")
A(table(19, "Provenance detection rate and correct origin by attack and magnitude (test cells).",
        ["Attack", "Magnitudes", "Detected", "Origin correct"],
        [["Voltage bias", "5 / 10 / 15 / 25 / 50 / 100 / 250 mV", "14 / 36 / 62 / 83 / 95 / 99 / 100%", "39 / 71 / 82 / 96 / 99 / 100 / 100%"],
         ["Voltage drift", "10 / 25 / 50 / 100 mV", "20 / 58 / 80 / 95%", "39 / 76 / 87 / 90%"],
         ["Current gain", "1 / 2 / 5 / 10 / 25%", "30 / 56 / 86 / 90 / 99%", "41 / 19 / 30 / 72 / 95%"],
         ["Current offset", "0.5 / 1 / 2 / 5%", "36 / 70 / 89 / 92%", "84 / 100 / 99 / 100%"],
         ["Coordinated", "2 / 5 / 10%", "50 / 86 / 91%", "65 / 91 / 89%"],
         ["Voltage freeze", "&mdash;", "100%", "100%"]], wide=True))

A(sub("6.4", "Reconstruction of quarantined voltage"))
A("""<p>Table 20 and Fig. 12 give the reconstruction error over the gap. For 15- and 30-min gaps on HUST the bridged twin beat interpolation on every gap, with 4.6 and 4.8 times lower median error; on XJTU it did so on 97% of 30-min gaps (5.5 times lower) but not for 15-min gaps, where the voltage changes slowly and almost linearly (Fig. 12d), so that interpolation is already accurate. For short gaps, or gaps without a change of load, interpolation was as good or better because the readings at both ends carry the information. Restricted to gaps with a change of load, the twin was better at every length (20.9 against 29.8 mV at 1 min, 19.2 against 31.0 mV at 5 min, 34.5 against 148.1 mV at 30 min). Fig. 12c shows why: across a 30-min HUST gap the current steps several times, and only the twin reproduces the corresponding voltage steps. The causal twin, which uses no data after the gap and can therefore run in real time, kept the median error at or below 39 mV for 15&ndash;30 min gaps, while holding the last value reached 277&ndash;363 mV on HUST. The practical rule is to interpolate short gaps and to use the twin for long ones or for gaps with load changes.</p>""")
A(table(20, "Median RMSE over the gap (mV) on test cells, and share of gaps on which the bridged twin beats interpolation.",
        ["Dataset", "Gap", "Interpolation", "Hold last", "Causal twin", "Bridged twin", "Twin better"],
        [["HUST", "1 min", "0.3", "5.1", "4.6", "0.6", "38%"],
         ["HUST", "5 min", "15.7", "50.7", "19.6", "8.4", "54%"],
         ["HUST", "15 min", "153.5", "276.9", "38.9", "33.3", "100%"],
         ["HUST", "30 min", "142.8", "362.5", "35.0", "29.8", "100%"],
         ["XJTU", "1 min", "0.0", "0.0", "0.6", "0.1", "28%"],
         ["XJTU", "5 min", "0.1", "0.0", "2.8", "0.9", "31%"],
         ["XJTU", "15 min", "3.0", "1.0", "15.4", "5.3", "47%"],
         ["XJTU", "30 min", "187.6", "260.4", "39.0", "34.4", "97%"]], wide=True, cls="num"))
A(fig("fig_repair.png", "<b>Fig. 12.</b> Reconstruction of quarantined voltage: (a, b) median error against gap length on HUST and XJTU test cells for four methods; (c, d) a 30-min gap on a HUST cell and a 15-min gap on an XJTU cell."))

A(sub("6.5", "Improvement over the earlier version of the framework"))
A("""<p>An earlier version of the framework used fixed-length time-series windows, deep sequence models and a physics model with globally fixed parameters, and was developed on synthetic attacks. When evaluated on real held-out cells it did not transfer, which motivated the design described here. Table 21 quantifies the improvement. The gain came mainly from the change of representation (voltage-aligned curves instead of time windows) and from the independence of the physics reference (a per-cell, open-loop twin instead of a global model), not from a larger model.</p>""")
A(table(21, "Earlier version against the proposed framework on real held-out cells.",
        ["Aspect", "Earlier version", "Proposed framework"],
        [["SoH input", "512-sample time windows", "Partial voltage-aligned Q(V) curves"],
         ["SoH accuracy", "R&sup2; 0.09&ndash;0.17 (deep models); 0.42 (random forest)", "R&sup2; 0.958; RMSE 1.60%"],
         ["Physics reference", "Global 2-RC model with fixed parameters", "Per-cell twin refitted on two trusted cycles, open loop"],
         ["Detection on real cells", "53% and 14% at 7% false alarms", "AUC 0.95&ndash;1.00 at moderate magnitudes (HUST); 1.0% false alarms"],
         ["Provenance false alarms", "77% of clean cycles flagged", "2.3%"],
         ["Classifier&ndash;rule agreement", "29.5% (hand-written rules)", "92.9% (learned depth-3 tree)"],
         ["Long-gap reconstruction", "Worse than interpolation", "4&ndash;5&times; lower error than interpolation (15&ndash;30 min)"]], wide=True))

A(sub("6.6", "Discussion and practical implications"))
A("""<p>Three findings have implications beyond the datasets studied. First, the representation mattered more than the model: windows of raw time series gave R&sup2; of 0.09&ndash;0.42, while voltage-aligned partial curves gave 0.96&ndash;0.98 with a gradient-boosting model that trains in seconds, and the deep network was better only on the dataset whose cycles had to be reconstructed. Second, independence of the reference is what makes a residual useful for security. The EKF and the open-loop twin share the same model, yet only the twin detects current and coordinated attacks, because only the twin is not corrected by the channel under attack. This argues for keeping an open-loop reference alongside the closed-loop observers that BMSs already run, rather than replacing them. Third, false alarms must be measured on genuine ageing: per-cell refitting kept false alarms at 0&ndash;1.4% on aged cells from four laboratories, a figure that synthetic studies cannot provide.</p>
<p>The computational cost is small. The twin is a linear model with a few dozen parameters identified by one regularised least-squares solve per cell, the detector is a running median and CUSUM, and the classifiers are shallow tree ensembles, so the framework can run in a BMS controller with modest resources or as a cloud service over fleet telemetry, in line with the cloud and digital-twin architectures envisaged in [[rahmani,naseri]]. Because the reference is refitted from earlier trusted cycles and never retrained on live data, it does not open the poisoning path that a learned detector or imputer would.</p>""")
A(sub("6.7", "Relevance to the battery passport"))
A("""<p>From 2027, EV batteries sold in the European Union must report performance, durability and state-of-health parameters through the battery passport [[eureg]], and Rahmani <i>et al.</i> note that no standard algorithms yet exist for generating them [[rahmani]]. A passport is only as trustworthy as the telemetry behind it. Table 22 relates the parameters listed in [[rahmani]] to the outputs of this framework, showing where it already contributes and where it does not.</p>""")
A(table(22, "Battery-passport parameters (Regulation (EU) 2023/1542, as listed in [[rahmani]]) and their coverage by this framework.",
        ["Parameter", "Coverage in this work"],
        [["Rated capacity and capacity fade", "Estimated (SoH, 1.60% RMSE on held-out cells)"],
         ["Internal resistance and its increase", "Identified per cell (<i>R</i><sub>0</sub>(<i>q</i>) at each refit); not yet validated as a reported metric"],
         ["Power and power fade; round-trip efficiency", "Not addressed"],
         ["Expected lifetime", "Not addressed (remaining-useful-life prediction is future work)"],
         ["Harmful events (deep discharge, extreme temperature)", "Not counted; temperature attacks not tested"],
         ["Integrity of the reported data", "Tamper detection, attribution and flagged reconstruction of the voltage and current streams that feed the estimates"]]))
A(sub("6.8", "Limitations"))
A("""<p>All attacks were injected in software into recorded laboratory data; no live bus traffic, vehicle or pack was tested, and the attacker was not adaptive. Detection could be evaluated only on the two datasets with a clock, and the XJTU and Farasis test sets are small, as their wide confidence intervals show. The twin assumes that its two history cycles are clean, so an attack present from the start of the history would be absorbed, and attacks start at 30% of the cycle. The linear twin fails on the XJTU end-of-discharge knee, temperature-sensor attacks were not studied, and the SoH estimator does not transfer across laboratories without data from the target protocol.</p>""")

# 7. Conclusion
A(sec(7, "Conclusion and future directions"))
A("""<p>This paper proposed and evaluated a framework that estimates battery state of health while detecting, attributing, explaining and repairing tampered voltage and current telemetry, using real recordings held out of every design decision. Its central idea is to check a data-driven estimator with a per-cell equivalent-circuit twin that is fitted on the cell&rsquo;s own trusted history and is not corrected by the measured voltage. The main conclusions are:</p>
<ol>
<li>SoH can be estimated from partial voltage-aligned curves with 1.60% RMSE (R&sup2; 0.958) on 43 held-out cells from four laboratories, 35&ndash;67% below an incremental-capacity baseline, without using the capacity end point.</li>
<li>An open-loop twin detects moderate voltage, current and coordinated attacks on HUST cells with AUC 0.95&ndash;1.00, where an EKF built on the same model stays near chance for current-channel attacks; false alarms on genuinely aged cells stay at 0&ndash;1.4%.</li>
<li>Accumulating evidence over five cycles lifts detection of small persistent attacks from 31&ndash;44% to 76&ndash;86% at about 1% false alarms.</li>
<li>Flagged attacks are attributed to the correct family with 97% accuracy, and an independent rule view built on physical residual features agrees with the classifier in 93% of cases.</li>
<li>Long gaps in the voltage record are rebuilt with four to five times less error than interpolation.</li>
</ol>
<p>The results also show where further work is needed. A twin with a non-linear open-circuit term near the cut-off voltages should close the gap on cells with a sharp end-of-discharge knee; domain adaptation or few-shot fine-tuning on a handful of target cells is needed before the SoH estimator can move between protocols; and adaptive attackers, slow poisoning of the twin history, temperature-sensor attacks and pack-level recordings remain to be tested. Extending the outputs to the resistance, power and lifetime parameters of the battery passport, and evaluating the framework on live vehicle-bus data, would bring it closer to the connected, secure BMS that Rahmani <i>et al.</i> anticipate [[rahmani]].</p>""")

END = """
<h2 class="nonum">CRediT authorship contribution statement</h2>
<p class="noind"><b>Vaishnavi Dwivedi:</b> Conceptualization, Investigation, Software, Validation, Writing &ndash; original draft. <b>Vibha Nehra:</b> Supervision, Writing &ndash; review &amp; editing. <b>Ishaan Rastogi:</b> Conceptualization, Methodology, Software, Data curation, Formal analysis, Visualization, Writing &ndash; original draft.</p>
<h2 class="nonum">Declaration of competing interest</h2>
<p class="noind">The authors declare that they have no known competing financial interests or personal relationships that could have appeared to influence the work reported in this paper.</p>
<h2 class="nonum">Acknowledgements</h2>
<p class="noind">The authors thank the Department of Computer Science and Engineering, Amity School of Engineering and Technology, Amity University Uttar Pradesh, for its support, and the research groups that published the battery datasets used in this work.</p>
<h2 class="nonum">Data availability</h2>
<p class="noind">All battery data used are publicly available from the sources cited. The processed data bundle and the code are available from the authors on reasonable request.</p>
<h2 class="nonum">References</h2>
{REFERENCES}
"""

CSS = """
@page { size: A4; margin: 17mm 15mm 17mm 15mm;
  @top-left { content: "V. Dwivedi et al."; font: italic 7.5pt Charter, Georgia, serif; color: #333; }
  @top-right { content: "SHORT"; font: italic 7.5pt Charter, Georgia, serif; color: #333; }
  @bottom-center { content: counter(page); font: 8pt Charter, Georgia, serif; } }
@page :first { @top-left { content: none } @top-right { content: none } }
html { font-family: Charter, 'Bitstream Charter', Georgia, serif; font-size: 9.2pt; color: #111; }
body { margin: 0; background: #fff; }
.cite { color: #2a6ebb; }
.front { margin-bottom: 8pt; }
.atype { font-size: 10pt; margin: 2pt 0 6pt; }
h1 { font-size: 17pt; font-weight: normal; line-height: 1.22; margin: 0 0 9pt; }
.authors { font-size: 11pt; margin-bottom: 5pt; }
.authors sup, .affil sup { color: #2a6ebb; font-size: 7pt; }
.affil { font-size: 7.6pt; font-style: italic; padding-bottom: 8pt; border-bottom: 0.6pt solid #888; }
.fhead { text-transform: uppercase; letter-spacing: 2.6pt; font-size: 8pt; padding: 10pt 0 4pt; border-bottom: 0.6pt solid #888; margin-bottom: 6pt; }
.frontgrid { display: grid; grid-template-columns: 30% 1fr; column-gap: 5%; }
.frontgrid2 { border-top: 0.6pt solid #888; margin-top: 10pt; }
.hl { padding-left: 1em; margin: 0; font-size: 8.5pt; line-height: 1.34; text-align: justify; }
.hl li { margin-bottom: 3pt; }
.ga svg { width: 100%; height: auto; }
.kw { font-size: 8.2pt; line-height: 1.45; }
p.abs { font-size: 8.7pt; text-indent: 0; line-height: 1.38; margin: 0; text-align: justify; }
.cols { column-count: 2; column-gap: 6.5mm; text-align: justify; hyphens: auto; }
p { margin: 0; text-indent: 1.2em; line-height: 1.36; orphans: 2; widows: 2; }
h2 + p, h3 + p, p.noind { text-indent: 0; }
h2 { font-size: 9.6pt; font-weight: bold; margin: 13pt 0 6pt; break-after: avoid; }
h3 { font-size: 9.2pt; font-weight: normal; font-style: italic; margin: 9pt 0 4pt; break-after: avoid; }
ol { margin: 3pt 0 4pt; padding-left: 1.5em; line-height: 1.36; }
li { margin-bottom: 2pt; }
.tbl { break-inside: avoid; margin: 9pt 0 10pt; }
.tbl:not(.wide), .fig:not(.wide) { display: inline-block; width: 100%; }
.tbl.split { break-inside: auto; }
.tbl.split .cap { break-after: avoid; }
thead { display: table-header-group; }
tr { break-inside: avoid; }
.wide { column-span: all; }
.cap { font-size: 8pt; margin-bottom: 3pt; line-height: 1.3; text-align: left; }
table { width: 100%; border-collapse: collapse; font-size: 7.6pt; line-height: 1.3; text-align: left; }
thead th { font-weight: normal; border-top: 0.8pt solid #111; border-bottom: 0.6pt solid #111; padding: 3pt 4pt; vertical-align: bottom; }
td { padding: 2.2pt 4pt; vertical-align: top; }
tbody tr:last-child td { border-bottom: 0.8pt solid #111; }
table.num td:not(:first-child), table.num th:not(:first-child) { text-align: center; }
table.compact td { padding: 1.2pt 4pt; }
tr.ours td { background: #eef3fa; }
table.sum td { border-bottom: 0.4pt solid #ccc; }
.fig { break-inside: avoid; margin: 9pt 0 11pt; text-align: center; }
.fig img, .fig svg { width: 100%; height: auto; }
.figcap { font-size: 8pt; text-align: left; margin-top: 4pt; line-height: 1.3; }
.eq { display: flex; justify-content: space-between; align-items: center; margin: 5pt 0 5pt 1.2em; font-size: 9pt; break-inside: avoid; }
.eq span:first-child { white-space: nowrap; }
h2.nonum { margin-top: 12pt; }
.refs { font-size: 7.4pt; line-height: 1.32; }
.refs div { display: flex; margin-bottom: 2pt; text-align: left; }
.refs b { font-weight: normal; min-width: 2.4em; color: #2a6ebb; }
"""


def compress(nums):
    nums = sorted(set(nums))
    out, i = [], 0
    while i < len(nums):
        j = i
        while j + 1 < len(nums) and nums[j + 1] == nums[j] + 1:
            j += 1
        out.append(f"{nums[i]}&ndash;{nums[j]}" if j - i >= 2 else ", ".join(str(n) for n in nums[i:j + 1]))
        i = j + 1
    return ", ".join(out)


def number_citations(html):
    order = []

    def num(key):
        if key not in REFS:
            raise KeyError(f"unknown reference {key}")
        if key not in order:
            order.append(key)
        return order.index(key) + 1

    def repl(m):
        return f'<span class="cite">[{compress([num(k) for k in m.group(1).split(",")])}]</span>'

    html = re.sub(r"\[\[([a-z0-9_,]+)\]\]", repl, html)
    html = re.sub(r"\{\{svgcite:([a-z0-9_,]+)\}\}", lambda m: f"[{compress([num(k) for k in m.group(1).split(',')])}]".replace("&ndash;", "-"), html)
    refs = "<div class='refs'>" + "".join(
        f"<div><b>[{i + 1}]</b><span>{REFS[k]}</span></div>" for i, k in enumerate(order)) + "</div>"
    unused = set(REFS) - set(order)
    if unused:
        print("unused references:", sorted(unused))
    return html, refs


def main():
    body = FRONT + '<div class="cols">' + "\n".join(BODY) + END + "</div>"
    body, refs = number_citations(body)
    body = body.replace("{REFERENCES}", refs)
    css = CSS.replace('"SHORT"', f'"{SHORT}"')
    html = (f"<!doctype html><html><head><meta charset='utf-8'><title>{TITLE}</title>"
            f"<style>{css}</style></head><body>{body}</body></html>")
    ASSETS.mkdir(parents=True, exist_ok=True)
    src = ASSETS / "paper.html"
    src.write_text(html, encoding="utf-8")
    subprocess.run([CHROME, "--headless", "--disable-gpu", "--no-pdf-header-footer",
                    "--allow-file-access-from-files", f"--print-to-pdf={PDF}", src.as_uri()],
                   check=True, capture_output=True)
    pages = len(pypdf.PdfReader(PDF).pages)
    print(f"{PDF.name}: {pages} pages (limit {PAGE_LIMIT})")
    if pages > PAGE_LIMIT:
        raise SystemExit("page limit exceeded")


if __name__ == "__main__":
    main()
