"""Build Research Paper Draft 2 (IEEE two-column, US Letter).

    .venv/bin/python scratch/paper_figures.py       # figures from outputs/
    python3 scratch/build_research_paper.py         # writes "Research Paper Draft 2.pdf"

Needs Google Chrome (headless print-to-PDF) and `pypdf`. Citations are written as
[[key]] and numbered in order of first appearance; every number in the text comes
from the saved outputs under outputs/*_v2.
"""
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
    "rahmani": "P. Rahmani, S. Chakraborty, I. Mele, T. Katra&scaron;nik, S. Bernhard, S. Pruefling, S. Wilkins, and O. Hegazy, &ldquo;Driving the future: A comprehensive review of automotive battery management system technologies, and future trends,&rdquo; <i>J. Power Sources</i>, vol. 629, Art. no. 235827, 2025, doi: 10.1016/j.jpowsour.2024.235827.",
    "murlidharan": "S. Murlidharan <i>et al.</i>, &ldquo;Battery management system: Threat modeling, vulnerability analysis, and cybersecurity strategy,&rdquo; <i>IEEE Access</i>, vol. 13, 2025.",
    "oscarsson": "J. Oscarsson <i>et al.</i>, &ldquo;From balance to breach: Cyber threats to battery energy storage systems,&rdquo; <i>Energy Informatics</i>, vol. 8, 2025.",
    "naseri": "F. Naseri <i>et al.</i>, &ldquo;Cyber-physical cloud battery management systems: Review of security aspects,&rdquo; <i>Batteries</i>, vol. 9, 2023.",
    "kim": "T. Kim <i>et al.</i>, &ldquo;An overview of cyber-physical security of battery management systems and adoption of blockchain technology,&rdquo; <i>IEEE J. Emerg. Sel. Topics Power Electron.</i>, 2020.",
    "srinath": "S. Srinath <i>et al.</i>, &ldquo;A machine learning approach towards cyber-physical security of battery systems,&rdquo; <i>J. Dyn. Syst. Meas. Control</i>, 2024.",
    "padisala": "S. K. Padisala <i>et al.</i>, &ldquo;Exploring adversarial threat models in cyber&ndash;physical battery systems,&rdquo; <i>IEEE J. Emerg. Sel. Topics Ind. Electron.</i>, 2024.",
    "basic": "F. Basic <i>et al.</i>, &ldquo;Secure data acquisition for battery management systems,&rdquo; in <i>Proc. 26th Euromicro Conf. Digital System Design (DSD)</i>, 2023.",
    "zhang2023": "J. Zhang <i>et al.</i>, &ldquo;Realistic fault detection of Li-ion battery via dynamical deep learning,&rdquo; <i>Nature Commun.</i>, vol. 14, 2023.",
    "wangxai": "Y. Wang <i>et al.</i>, &ldquo;An explainable artificial intelligence-based feature engineering strategy for lightweight battery health estimation,&rdquo; <i>J. Energy Storage</i>, 2026.",
    "hossen": "M. S. Hossen <i>et al.</i>, &ldquo;Physics-informed and explainable machine learning for state-of-health estimation of second-life lithium-ion batteries under sparse cycling,&rdquo; <i>Batteries</i>, 2026.",
    "livae": "W. Li <i>et al.</i>, &ldquo;Lithium-ion battery anomaly detection with variational autoencoder based on feature representation learning,&rdquo; <i>J. Energy Storage</i>, 2026.",
    "zitouni": "M. Zitouni <i>et al.</i>, &ldquo;Toward early battery anomaly detection: A multimodal dataset and deep learning framework for lithium-ion batteries,&rdquo; <i>Energy and AI</i>, 2026.",
    "xiong2012": "R. Xiong <i>et al.</i>, &ldquo;Evaluation on state of charge estimation of batteries with adaptive extended Kalman filter by experiment approach,&rdquo; <i>IEEE Trans. Veh. Technol.</i>, vol. 62, no. 1, pp. 108&ndash;117, 2013.",
    "huang2018": "C. Huang <i>et al.</i>, &ldquo;Robustness evaluation of extended and unscented Kalman filter for battery state of charge estimation,&rdquo; <i>IEEE Access</i>, vol. 6, pp. 27617&ndash;27628, 2018.",
    "chen2021": "Z. Chen <i>et al.</i>, &ldquo;State-of-charge estimation of lithium-ion batteries based on improved H infinity filter algorithm and its novel equalization method,&rdquo; <i>J. Clean. Prod.</i>, vol. 290, Art. no. 125180, 2021.",
    "deng2020": "Z. Deng <i>et al.</i>, &ldquo;Data-driven state of charge estimation for lithium-ion battery packs based on Gaussian process regression,&rdquo; <i>Energy</i>, vol. 205, Art. no. 118000, 2020.",
    "yang2019": "F. Yang <i>et al.</i>, &ldquo;State-of-charge estimation of lithium-ion batteries via long short-term memory network,&rdquo; <i>IEEE Access</i>, vol. 7, pp. 53792&ndash;53799, 2019.",
    "lipu2022": "M. S. H. Lipu <i>et al.</i>, &ldquo;Real-time state of charge estimation of lithium-ion batteries using optimized random forest regression algorithm,&rdquo; <i>IEEE Trans. Intell. Veh.</i>, vol. 8, no. 1, pp. 639&ndash;648, 2023.",
    "wang2023": "J. Wang <i>et al.</i>, &ldquo;A novel aging characteristics-based feature engineering for battery state of health estimation,&rdquo; <i>Energy</i>, 2023.",
    "li2024": "X.-J. Li <i>et al.</i>, &ldquo;Accuracy comparison and improvement for state of health estimation of lithium-ion battery based on random partial recharges and feature engineering,&rdquo; <i>J. Energy Chem.</i>, 2024.",
    "severson": "K. A. Severson <i>et al.</i>, &ldquo;Data-driven prediction of battery cycle life before capacity degradation,&rdquo; <i>Nature Energy</i>, vol. 4, pp. 383&ndash;391, 2019.",
    "lij2023": "J. Li <i>et al.</i>, &ldquo;SOC estimation and fault diagnosis framework of battery based on multi-model fusion modeling,&rdquo; <i>J. Energy Storage</i>, vol. 65, Art. no. 107296, 2023.",
    "xiong2019": "R. Xiong <i>et al.</i>, &ldquo;A sensor fault diagnosis method for a lithium-ion battery pack in electric vehicles,&rdquo; <i>IEEE Trans. Power Electron.</i>, vol. 34, no. 10, pp. 9709&ndash;9718, 2019.",
    "xu2022": "Y. Xu <i>et al.</i>, &ldquo;A soft short-circuit diagnosis method for lithium-ion battery packs in electric vehicles,&rdquo; <i>IEEE Trans. Power Electron.</i>, vol. 37, no. 7, pp. 8572&ndash;8581, 2022.",
    "qiao2024": "D. Qiao <i>et al.</i>, &ldquo;Data-driven fault diagnosis of internal short circuit for series-connected battery packs using partial voltage curves,&rdquo; <i>IEEE Trans. Ind. Informat.</i>, vol. 20, no. 4, pp. 6751&ndash;6761, 2024.",
    "gan2021": "N. Gan <i>et al.</i>, &ldquo;Data-driven fault diagnosis of lithium-ion battery overdischarge in electric vehicles,&rdquo; <i>IEEE Trans. Power Electron.</i>, vol. 37, no. 4, pp. 4575&ndash;4588, 2022.",
    "shang2020": "Y. Shang <i>et al.</i>, &ldquo;A multi-fault diagnosis method based on modified sample entropy for lithium-ion battery strings,&rdquo; <i>J. Power Sources</i>, vol. 446, Art. no. 227275, 2020.",
    "botin": "D. M. Bot&iacute;n-Sanabria <i>et al.</i>, &ldquo;Digital twin technology challenges and applications: A comprehensive review,&rdquo; <i>Remote Sens.</i>, vol. 14, no. 6, Art. no. 1335, 2022.",
    "eureg": "Regulation (EU) 2023/1542 of the European Parliament and of the Council concerning batteries and waste batteries, <i>Off. J. Eur. Union</i>, 2023. [Online]. Available: https://eur-lex.europa.eu/eli/reg/2023/1542/oj",
    "nasa": "B. Saha and K. Goebel, &ldquo;Battery data set,&rdquo; NASA Ames Prognostics Data Repository, 2007.",
    "calce": "M. Pecht, &ldquo;CALCE battery research data,&rdquo; CALCE, Univ. of Maryland. [Online]. Available: https://calce.umd.edu/data",
    "oxford": "C. Birkl and D. Howey, &ldquo;Oxford battery degradation dataset 1,&rdquo; Univ. of Oxford, 2017, doi: 10.5287/bodleian:KO2kdmYGg.",
    "batterylife": "R. Tan <i>et al.</i>, &ldquo;BatteryLife: A comprehensive dataset and benchmark for battery life prediction,&rdquo; 2025. [Online]. Available: https://github.com/Ruifeng-Tan/BatteryLife",
    "hustdata": "Y. Yuan, G. Ma, and S. Xu, &ldquo;Dataset for: Real-time personalized health status prediction of lithium-ion batteries using deep transfer learning,&rdquo; Mendeley Data, 2022, doi: 10.17632/nsc7hnsg4s.2.",
    "xjtudata": "F. Wang, Z. Zhai, Z. Zhao, Y. Di, and X. Chen, &ldquo;Physics-informed neural network for lithium-ion battery degradation stable modeling and prognosis,&rdquo; <i>Nature Commun.</i>, vol. 15, 2024; data: Zenodo, doi: 10.5281/zenodo.10963339.",
    "rwth": "D. U. Sauer, &ldquo;Time-series cyclic aging data on 48 commercial NMC/graphite Sanyo/Panasonic UR18650E cylindrical cells,&rdquo; RWTH Publications, 2021, doi: 10.18154/RWTH-2021-04545.",
    "isu": "A. Thelen, T. Li, J. Liu, C. Tischer, and C. Hu, &ldquo;ISU-ILCC battery aging dataset,&rdquo; Iowa State Univ. DataShare, 2023, doi: 10.25380/IASTATE.22582234.V2.",
    "archive": "Battery Archive. [Online]. Available: https://www.batteryarchive.org",
}

TITLE = "A Secure and Explainable AI Framework for Intelligent Battery Diagnostics and Predictive Analytics in Electric Vehicles"

FIG_FRAMEWORK = """
<svg viewBox="0 0 700 215" xmlns="http://www.w3.org/2000/svg" font-family="Times New Roman, serif" font-size="10.5">
<defs><marker id="a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#333"/></marker></defs>
<g stroke="#333" fill="none" stroke-width="1">
<rect x="4" y="70" width="92" height="64" rx="4" fill="#eef2f8"/>
<rect x="116" y="70" width="104" height="64" rx="4" fill="#eef2f8"/>
<rect x="246" y="14" width="130" height="50" rx="4" fill="#e8f3ea"/>
<rect x="246" y="140" width="130" height="50" rx="4" fill="#fbefe3"/>
<rect x="404" y="140" width="92" height="50" rx="4" fill="#fbefe3"/>
<rect x="520" y="104" width="86" height="40" rx="4" fill="#fbefe3"/>
<rect x="520" y="160" width="86" height="40" rx="4" fill="#fbefe3"/>
<rect x="404" y="14" width="92" height="50" rx="4" fill="#f3f3f3"/>
<rect x="622" y="14" width="74" height="186" rx="4" fill="#f7f7f7"/>
<rect x="116" y="160" width="104" height="40" rx="4" fill="#f9e9e9" stroke-dasharray="3 2"/>
<path d="M96,102 H114" marker-end="url(#a)"/>
<path d="M220,92 C232,92 232,39 244,39" marker-end="url(#a)"/>
<path d="M220,112 C232,112 232,165 244,165" marker-end="url(#a)"/>
<path d="M168,160 V136" marker-end="url(#a)" stroke-dasharray="3 2"/>
<path d="M376,165 H402" marker-end="url(#a)"/>
<path d="M496,158 C508,158 508,124 518,124" marker-end="url(#a)"/>
<path d="M496,174 C508,174 508,180 518,180" marker-end="url(#a)"/>
<path d="M376,39 H402" marker-end="url(#a)"/>
<path d="M496,39 H620" marker-end="url(#a)"/>
<path d="M606,124 H620" marker-end="url(#a)"/>
<path d="M606,180 H620" marker-end="url(#a)"/>
<path d="M311,64 V138" stroke-dasharray="2 2" marker-end="url(#a)"/>
</g>
<g text-anchor="middle" fill="#111">
<text x="50" y="92" font-weight="bold">Telemetry</text><text x="50" y="106">V, I, T, time</text><text x="50" y="120">(17 dataset views)</text>
<text x="168" y="88" font-weight="bold">Ingestion and</text><text x="168" y="101" font-weight="bold">preprocessing</text><text x="168" y="115">trust tiers, SI units,</text><text x="168" y="127">clock repair, Q(V) grid</text>
<text x="311" y="33" font-weight="bold">Data-driven judge</text><text x="311" y="48">SoH from partial</text><text x="311" y="59">voltage-aligned curves</text>
<text x="311" y="158" font-weight="bold">Physics judge</text><text x="311" y="172">per-cell open-loop twin</text><text x="311" y="184">residual r = V &#8722; V&#770;</text>
<text x="450" y="158" font-weight="bold">Detection</text><text x="450" y="172">robust shift +</text><text x="450" y="184">CUSUM over cycles</text>
<text x="563" y="120" font-weight="bold">Diagnosis</text><text x="563" y="134">family, subsystem</text>
<text x="563" y="176" font-weight="bold">Reconstruction</text><text x="563" y="190">bridged twin</text>
<text x="450" y="35" font-weight="bold">Consistency</text><text x="450" y="49">flag if SoH input</text><text x="450" y="60">is quarantined</text>
<text x="168" y="178" font-weight="bold">Attack injector</text><text x="168" y="191">evaluation copies only</text>
<text x="659" y="70" font-weight="bold">Outputs</text><text x="659" y="90">SoH</text><text x="659" y="108">tamper flag</text><text x="659" y="126">attack family</text><text x="659" y="140">and subsystem</text><text x="659" y="158">rule-based</text><text x="659" y="170">explanation</text><text x="659" y="188">repaired V</text>
</g>
</svg>"""

BODY = r"""
<header>
<h1>{TITLE}</h1>
<div class="authors">
<div><b>Vaishnavi Dwivedi</b><br>Dept. of Computer Science and Engineering<br>Amity School of Engineering and Technology<br>Amity University Uttar Pradesh, Noida, India</div>
<div><b>Ishaan Rastogi</b><br>Dept. of Computer Science and Engineering<br>Amity School of Engineering and Technology<br>Amity University Uttar Pradesh, Noida, India</div>
<div><b>Dr. Vibha Nehra</b><br>Dept. of Computer Science and Engineering<br>Amity School of Engineering and Technology<br>Amity University Uttar Pradesh, Noida, India</div>
</div>
</header>

<div class="cols">
<p class="abstract"><b><i>Abstract</i>&mdash;Battery management systems (BMSs) in electric vehicles infer state of health (SoH) and take protective decisions from voltage, current and temperature measurements that are usually transmitted without sender authentication, yet SoH estimators and fault detectors are normally validated separately, on laboratory data or on simulated faults. This paper proposes a framework that pairs a data-driven SoH estimator with a per-cell equivalent-circuit digital twin. The twin is identified from the cell&rsquo;s own earlier trusted cycles and run open loop from the measured current, so its voltage residual cannot be corrected by the signal under test. The residual drives a change detector, an attack-family and subsystem classifier that is cross-checked against an interpretable rule model, and a physics-based reconstruction of lost or quarantined voltage. The framework is evaluated on 353 cells (524,504 cycles) from public laboratory datasets, with cell-level splits and genuinely aged cells as a negative control. SoH estimated from partial voltage-aligned curves reached a root-mean-square error of 1.60% (R&sup2; = 0.958) on 43 held-out cells, 35&ndash;67% below incremental-capacity analysis. On HUST cells the twin detected voltage biases of 25 mV, current gain errors of 5% and coordinated voltage&ndash;current attacks with AUC above 0.95, where an extended Kalman filter built on the same model stayed near chance (0.52&ndash;0.54) for the current and coordinated attacks; false alarms on aged cells were 0&ndash;1.4%. Accumulating evidence over five cycles raised detection of small persistent attacks from 31&ndash;44% to 76&ndash;86%. Flagged attacks were assigned to the correct family with 97.1% accuracy, and twin-based reconstruction reduced the error over 15&ndash;30 min gaps by a factor of four to five relative to interpolation.</b></p>

<p class="keywords"><b><i>Keywords</i>&mdash;battery management system; state of health; false data injection; digital twin; explainable AI; change detection; electric vehicles</b></p>

<h2>I. Introduction</h2>
<p>Lithium-ion batteries are the dominant energy store of electric vehicles (EVs), and the BMS that supervises them has evolved from simple terminal-voltage monitoring to advanced systems that estimate internal states (SoX), balance cells, diagnose faults and, increasingly, exchange data with cloud services and digital twins [[rahmani]]. Every one of these functions depends on a small set of measured signals: cell voltage, pack current and temperature. SoH, defined as the ratio of present to initial capacity, cannot be read from a sensor and must be inferred from these signals, and protective actions such as power limiting or contactor opening are decided from the same measurements.</p>
<p>As the BMS becomes connected, these measurements become an attack surface. Threat-modelling studies of wired and wireless BMSs [[murlidharan]], security reviews of cloud BMSs [[naseri]], [[kim]] and simulations of attacks on battery energy storage systems [[oscarsson]] show that sensing, in-vehicle buses such as the Controller Area Network (CAN) and cloud links can all be used to falsify data. A persistent voltage bias, a current gain error, a frozen signal or a coordinated change of voltage and current can distort SoH, conceal degradation from a warranty assessment or delay a protective shutdown. Rahmani <i>et al.</i> identify cyber-secured BMS and secure data acquisition as an open research need with little published work [[rahmani]], [[basic]].</p>
<p>Detecting such manipulation is difficult because a genuine change in the battery moves the signals in the same directions as an attack. Sensors drift, converters drop samples, and an ageing cell loses capacity and gains resistance. A detector that treats every deviation as an attack is unusable on a healthy fleet, while one that attributes every deviation to ageing lets attacks through. Model-based observers such as the extended Kalman filter (EKF) are attractive because they are already present in most BMSs, but they correct their state with every new voltage sample, so a slowly growing error is partly absorbed into the estimate rather than exposed by it. Purely data-driven SoH models, in turn, answer confidently for a biased input because they have no knowledge of what a physical cell can do.</p>
<p>This paper addresses the problem of estimating battery health while detecting, attributing, explaining and repairing tampered telemetry, and of doing so on real recordings with genuine ageing as a control. Its contributions are:</p>
<ol>
<li>A two-judge architecture in which a data-driven SoH estimator is checked by a per-cell equivalent-circuit twin that is fitted on earlier trusted cycles and run open loop from current, so that the evidence for tampering cannot be steered through the voltage channel under attack.</li>
<li>An SoH estimator operating on partial, voltage-aligned charge&ndash;discharge curves that reaches 1.60% RMSE on held-out cells from four laboratories, with an ablation showing that it reads curve shape rather than the capacity endpoint.</li>
<li>A residual-based detector with multi-cycle accumulation, evaluated against an EKF, an autoregressive predictor and range checks on six attack families, with false alarms measured on genuinely aged cells.</li>
<li>A two-view diagnosis that names the attack family and the affected subsystem and reports its agreement with a shallow rule model built only from physical residual features, together with a twin-based reconstruction of quarantined voltage.</li>
</ol>
<p>Table 1 positions the work against recent reviews and studies, in the format used by Rahmani <i>et al.</i> [[rahmani]]. Section II reviews state estimation, fault diagnosis and BMS security; Section III describes the framework; Section IV the experimental protocol; Section V the results; and Section VI concludes.</p>

<div class="tbl wide">
<div class="cap">Table 1<br><span>Summary of recent reviews and studies related to secure battery diagnostics (&#10003; achievement, &#10148; limitation)</span></div>
<table class="sum">
<tr><th style="width:9%">Ref.</th><th>Achievements and limitations</th></tr>
<tr><td>[[rahmani]]</td><td>&#10003; Comprehensive review of BMS topology, modelling, SoX estimation, charging, balancing, fault diagnosis, digital twins, cyber-secured BMS and the battery passport.<br>&#10148; Cybersecurity is discussed qualitatively; detection of manipulated telemetry is not evaluated on battery data.</td></tr>
<tr><td>[[murlidharan]]</td><td>&#10003; Threat modelling of traditional and wireless BMSs; a trust mechanism between sensors and BMS is proposed.<br>&#10148; Countermeasures are not evaluated on recorded cell data.</td></tr>
<tr><td>[[naseri]]</td><td>&#10003; Scoping review of cloud BMS security: attack surfaces, attack scenarios, countermeasures and standards.<br>&#10148; No quantitative detection results and no link to health estimation.</td></tr>
<tr><td>[[kim]]</td><td>&#10003; Cyber-physical vulnerabilities of the BMS and blockchain-based integrity of transmitted data.<br>&#10148; Protects the channel, not the plausibility of a value already falsified at the sensor.</td></tr>
<tr><td>[[srinath]]</td><td>&#10003; Boosting-based detector and LSTM estimator for false-data-injection attacks, with corrective control.<br>&#10148; Trained and tested on data from an electrochemical simulator.</td></tr>
<tr><td>[[padisala]]</td><td>&#10003; Optimal-control formulation of adversarial attack policies, supported by data from a commercial cell.<br>&#10148; Concentrates on attack generation; diagnosis and signal repair are outside its scope.</td></tr>
<tr><td>[[zhang2023]]</td><td>&#10003; Dynamical autoencoder for EV battery anomaly detection on charging snippets from 347 vehicles.<br>&#10148; Targets natural faults; no attribution of the anomaly to a subsystem or physical explanation.</td></tr>
<tr><td>[[wangxai]], [[hossen]]</td><td>&#10003; Explainable, feature-based SoH estimation using SHAP attributions.<br>&#10148; Explanations come from the model that makes the decision; robustness to manipulated inputs is not considered.</td></tr>
<tr><td>This work</td><td>&#10003; SoH estimation, open-loop twin detection of six attack families, family and subsystem diagnosis with an independent rule view, and voltage reconstruction, on held-out cells from four laboratories with a genuine-ageing control.<br>&#10148; Attacks are injected in software; detection is evaluated on the two datasets that record a clock.</td></tr>
</table></div>

<h2>II. Background and Related Work</h2>
<h3>A. State-of-X Estimation</h3>
<p>SoX estimation methods are commonly grouped into direct methods (Coulomb counting, open-circuit-voltage and impedance look-up), model-based methods and data-driven methods [[rahmani]]. Model-based estimators represent the cell as a state-space model, usually an equivalent-circuit model (ECM), and correct the state with a filter or observer: the EKF and its adaptive, unscented and sigma-point variants, H&infin; filters, and sliding-mode or proportional-integral observers. Their accuracy depends on the model, and their closed-loop correction is what makes them robust to noise. Data-driven estimators learn the mapping from measured features to the state with Gaussian process regression, support vector machines, random forests, gradient boosting or recurrent and convolutional networks; they avoid a detailed model but depend on the quantity and coverage of their training data and do not extrapolate well to conditions they have not seen [[rahmani]].</p>
<p>For SoH, feature-based learning on charge&ndash;discharge curves has been effective: early-cycle features predict cycle life [[severson]], features from voltage-aligned capacity differences &Delta;Q(V) and engineered aging characteristics track SoH across chemistries [[wang2023]], and features from partial recharges suit vehicles that rarely complete a full cycle [[li2024]]. Table 2 extends the quantitative comparison of Rahmani <i>et al.</i> [[rahmani]] with representative estimators and with the present results. The reported values come from different cells, protocols and states, so they indicate typical accuracy rather than a ranking; most were obtained on cells from the authors&rsquo; own laboratory.</p>


<h3>B. Fault Diagnosis in Battery Systems</h3>
<p>Rahmani <i>et al.</i> organise BMS fault diagnosis around a common terminology (cause, mechanism, feature, mode, detection, isolation) and divide faults into battery, sensor and actuator faults [[rahmani]]. Sensor faults (bias, drift, freezing) are particularly relevant here because the BMS acts on sensor feedback, and because a deliberate manipulation produces the same signatures. Table 3 maps that terminology onto the security problem studied in this paper, which makes explicit that tamper detection can reuse the fault-diagnosis pipeline of data acquisition, feature extraction, detection and isolation.</p>

<div class="tbl wide">
<div class="cap">Table 2<br><span>Comparative analysis of model-based and data-driven estimators (rows 1&ndash;6 summarised from the sources cited, as compiled in [[rahmani]])</span></div>
<table>
<tr><th>Ref.</th><th>Method</th><th>Category</th><th>Cells / profile</th><th>State</th><th>Reported accuracy</th></tr>
<tr><td>[[xiong2012]]</td><td>Adaptive EKF, Thevenin ECM</td><td>Model-based, filter</td><td>LiMn<sub>2</sub>O<sub>4</sub>; UDDS</td><td>SoC</td><td>RMSE and MAE &lt; 2%</td></tr>
<tr><td>[[huang2018]]</td><td>EKF / UKF, first-order ECM</td><td>Model-based, filter</td><td>NMC; DST, FUDS</td><td>SoC</td><td>RMSE 0.72% / 0.40%</td></tr>
<tr><td>[[chen2021]]</td><td>Improved H&infin; filter, RLS identification</td><td>Model-based, filter</td><td>NMC; DST, FUDS</td><td>SoC</td><td>Error within 3%</td></tr>
<tr><td>[[deng2020]]</td><td>GPR / autoregressive GPR</td><td>Data-driven</td><td>NMC four-cell pack; FUDS</td><td>SoC</td><td>RMSE 0.67% / 0.12% (fresh cells)</td></tr>
<tr><td>[[yang2019]]</td><td>Stacked LSTM</td><td>Data-driven</td><td>LFP 18650; DST, FUDS, US06</td><td>SoC</td><td>RMSE &asymp; 2%, MAE &asymp; 1%</td></tr>
<tr><td>[[lipu2022]]</td><td>Optimised random forest regression</td><td>Data-driven</td><td>NMC, NCA; HPPC, DST, FUDS</td><td>SoC</td><td>RMSE 0.38&ndash;0.82%</td></tr>
<tr><td>[[wang2023]]</td><td>Aging-feature library with automatic selection</td><td>Data-driven</td><td>Several chemistries and protocols</td><td>SoH</td><td>RMSE &lt; 0.29% in transfer tests</td></tr>
<tr class="ours"><td>This work</td><td>Gradient boosting on partial voltage-aligned curves</td><td>Data-driven, checked by physics twin</td><td>LFP, NMC; 43 held-out cells, 4 laboratories</td><td>SoH</td><td>RMSE 0.71&ndash;1.44% on three datasets, 3.42% on the fourth; 1.60% overall</td></tr>
</table></div>

<div class="tbl">
<div class="cap">Table 3<br><span>Fault-diagnosis terminology of [[rahmani]] applied to tampered telemetry</span></div>
<table>
<tr><th>Term</th><th>Meaning in this work</th></tr>
<tr><td>Fault</td><td>A telemetry channel that no longer reports the physical quantity it measures</td></tr>
<tr><td>Fault cause</td><td>Injection at the sensor, the in-vehicle bus or the cloud link; or a failing sensor</td></tr>
<tr><td>Fault mechanism</td><td>Offset, multiplicative gain, slow drift, freezing, coordinated scaling of V and I</td></tr>
<tr><td>Fault feature</td><td>Signed residual shift, residual slope, correlation of residual with current and with charge, change in signal variability</td></tr>
<tr><td>Fault mode</td><td>Six attack families (Table 5)</td></tr>
<tr><td>Detection</td><td>Robust shift and CUSUM test on the twin residual</td></tr>
<tr><td>Isolation</td><td>Attack family and subsystem (voltage sensor, current sensor, bus freeze)</td></tr>
<tr><td>Estimation and response</td><td>Residual magnitude; quarantine and reconstruction of the affected stretch</td></tr>
</table></div>

<p>Diagnosis methods are either model-based, comparing a model output with the measurement and thresholding the residual, or non-model-based, relying on signal processing or learned classifiers [[rahmani]]. Table 4, adapted from the survey in [[rahmani]], lists representative methods. Two observations motivate the present design. First, several model-based sensor-fault detectors define their residual between two state estimates that are both driven by the same measurements, so a coordinated manipulation can move both. Second, the learned detectors achieve high accuracy on natural faults [[qiao2024]], [[gan2021]], [[livae]], [[zitouni]] but are trained on the data they monitor, which an attacker who can write to the stream can also poison.</p>

<div class="tbl wide">
<div class="cap">Table 4<br><span>Model-based and non-model-based diagnosis methods (adapted from [[rahmani]]) and the approach of this work</span></div>
<table>
<tr><th>Approach</th><th>Ref.</th><th>Fault type</th><th>Principle</th></tr>
<tr><td rowspan="3">Model-based</td><td>[[lij2023]]</td><td>Current-sensor fault</td><td>Multi-model fusion for joint SoC estimation and current-sensor diagnosis</td></tr>
<tr><td>[[xiong2019]]</td><td>Current and voltage sensor faults</td><td>Residual between Coulomb-counted SoC and an RLS&ndash;UKF joint estimate</td></tr>
<tr><td>[[xu2022]]</td><td>Soft short circuit</td><td>Residual between an H&infin;-observer SoC and Coulomb-counted SoC</td></tr>
<tr><td rowspan="3">Non-model-based</td><td>[[qiao2024]]</td><td>Internal short circuit</td><td>Gradient-boosting trees on partial voltage curves detect and locate the fault</td></tr>
<tr><td>[[gan2021]]</td><td>Over-discharge</td><td>Cut-off voltage check followed by an XGBoost classifier</td></tr>
<tr><td>[[shang2020]]</td><td>Short and open circuit</td><td>Modified sample entropy of voltage fluctuations</td></tr>
<tr class="ours"><td>Hybrid</td><td>This work</td><td>Falsified voltage and current, frozen bus signal, coordinated V&ndash;I attack</td><td>Residual of an open-loop per-cell twin not driven by measured voltage, with CUSUM; gradient boosting for family and subsystem, checked by a depth-3 rule tree on physical residual features</td></tr>
</table></div>

<h3>C. Security, Digital Twins and Explainability</h3>
<p>A digital twin is a virtual model that receives data from its physical counterpart and estimates its present and future state [[botin]]; Rahmani <i>et al.</i> expect twins combined with cloud computing to relieve the computational limits of on-board BMSs [[rahmani]]. The same connectivity enlarges the attack surface [[naseri]]. Proposed defences include cryptographic authentication and secure firmware [[murlidharan]], blockchain-based integrity [[kim]] and secure acquisition hardware [[basic]]. These protect data in transit, but not a value falsified at or before the sensor. Learned detectors of false data injection have been demonstrated on simulator data [[srinath]], and adversarial attack policies have been derived for battery systems [[padisala]], but evaluations on recorded cells from several laboratories, with genuine ageing as a control, are rare.</p>
<p>Explainable methods for battery health mostly use post-hoc attributions such as SHAP to identify which features drive a learned estimate [[wangxai]], [[hossen]]. Attributions state which input moved an output, not whether the input is physically plausible, and they are produced by the model whose decision is being explained. For tamper detection an operator needs an explanation that names the affected subsystem in physical terms and that is produced independently of the classifier.</p>

<h3>D. Research Gaps</h3>
<p>The review identifies four gaps. (G1) SoH estimation, anomaly or attack detection and explanation are studied separately, on different data. (G2) Detection studies rely on simulated faults or simulator data and seldom measure false alarms on genuinely aged cells. (G3) Adaptive observers, the natural model-based detector in a BMS, can absorb slow or current-channel manipulation. (G4) Explanations come from the deciding model, and repair of a quarantined signal is rarely addressed. The framework of Section III responds to each gap, and Section V reports per-dataset results, including the cases in which it does not succeed.</p>

<h2>III. Proposed Framework</h2>
<h3>A. Overview</h3>
<p>The framework (Fig. 1) takes recorded cell telemetry and produces, for each cell and cycle, an SoH estimate, a tamper decision, the attack family and affected subsystem, a rule-based explanation and, where needed, a reconstruction of voltage. Its core is a pair of independent judges. The data-driven judge estimates SoH from the shape of charge and discharge curves. The physics judge is a small ECM fitted to each cell from its own earlier trusted cycles; it predicts voltage from measured current alone and is never corrected by measured voltage. A falsified signal therefore leaves a residual that cannot be removed without knowledge of the twin, and a cycle whose input is quarantined is not passed to the SoH estimator.</p>

<div class="fig wide">{FIG_FRAMEWORK}
<div class="figcap">Fig. 1. Proposed framework. The data-driven judge estimates SoH; the per-cell physics twin, independent of the measured voltage, supplies the residual used for detection, diagnosis and reconstruction. Attacks are injected only into evaluation copies of cells whose tier permits it.</div></div>

<h3>B. Threat Model and Attack Families</h3>
<p>The adversary can modify voltage and current values between the cell and the BMS or between the BMS and a cloud service, for example through a compromised sensing front end, a spoofed bus message or a manipulated telematics record. Following the attack classes reported in [[murlidharan]], [[naseri]] and the sensor-fault mechanisms of [[rahmani]], six families are studied (Table 5). The coordinated attack is the hardest case for residual checks: it scales the current and shifts the voltage by the matching ohmic drop, so the apparent resistance is unchanged. The adversary is assumed not to know the twin parameters and not to have manipulated the two cycles used to fit it.</p>

<div class="tbl">
<div class="cap">Table 5<br><span>Attack families and magnitudes</span></div>
<table>
<tr><th>Family</th><th>Channel</th><th>Magnitudes</th><th>Effect from onset</th></tr>
<tr><td>Voltage bias</td><td>V</td><td>5&ndash;250 mV</td><td>Constant offset</td></tr>
<tr><td>Voltage drift</td><td>V</td><td>10&ndash;100 mV</td><td>Linear ramp to final value</td></tr>
<tr><td>Current gain</td><td>I</td><td>1&ndash;25%</td><td>Multiplicative error</td></tr>
<tr><td>Current offset</td><td>I</td><td>0.5&ndash;5% of peak</td><td>Constant offset</td></tr>
<tr><td>Voltage freeze</td><td>V</td><td>&mdash;</td><td>Held at value at onset</td></tr>
<tr><td>Coordinated</td><td>V and I</td><td>2&ndash;10%</td><td>Current gain with matching ohmic voltage shift</td></tr>
</table></div>

<h3>C. Data, Trust Tiers and Voltage-Aligned Curves</h3>
<p>Seventeen public dataset views, obtained from the original repositories or through the BatteryLife collection [[batterylife]] (Table 6), were converted to one schema (time in s, voltage in V, current in A, temperature in &deg;C, capacity in Ah, cycle index), with unit scale factors read from the files; for example, current is stored in milliamperes in some sets and time in minutes in others. Each cell is assigned once to a trust tier (Table 6), and the attack injector refuses to modify cells in protected tiers, so the data that calibrate the physics reference can never be attacked. Preprocessing rebuilds a monotonic clock where a dataset resets it at every step, segments cycles from current where no index exists, and computes for every cycle the charge moved as a function of voltage, Q(V), on a fixed voltage grid per chemistry. The resulting corpus used here holds 353 cells and 524,504 cycles.</p>

<div class="tbl">
<div class="cap">Table 6<br><span>Trust tiers and their permitted use</span></div>
<table>
<tr><th>Tier</th><th>Role</th><th>Datasets</th><th>Attacks</th></tr>
<tr><td>T</td><td>Physics calibration</td><td>CALCE [[calce]], Oxford [[oxford]], NASA [[nasa]]</td><td>Never</td></tr>
<tr><td>V</td><td>Development and held-out test (294 cells)</td><td>Stanford [[severson]], HUST [[hustdata]], XJTU [[xjtudata]], ISU [[isu]], Tongji, Farasis</td><td>Test copies only</td></tr>
<tr><td>C</td><td>Genuine-ageing control</td><td>RWTH [[rwth]], SDU, SNL, UL-Purdue [[archive]]</td><td>Never</td></tr>
<tr><td>F</td><td>Attack substrate</td><td>CALCE dynamic, NASA random walk</td><td>Yes</td></tr>
</table></div>

<h3>D. Data-Driven SoH Estimation</h3>
<p>The SoH label of cycle <i>c</i> is its discharge capacity relative to the cell&rsquo;s reference capacity, the median of complete early cycles 2&ndash;11:</p>
<div class="eq"><span>SoH<sub><i>c</i></sub> = <i>Q</i><sub>dis,<i>c</i></sub> / <i>Q</i><sub>ref</sub>.</span><span>(1)</span></div>
<p>Only cycles whose discharge reaches the dataset&rsquo;s deep-discharge voltage are labelled. The input is the Q(V) curve restricted to a voltage window that at least 90% of training cycles cover, with the outer 20% trimmed and charge counted from the window start, so that the capacity of the cycle is never an input. Ridge regression, gradient boosting and a one-dimensional convolutional network (1D CNN) are compared per dataset on validation cells, and the best is scored once on the test cells. Incremental-capacity analysis (ICA) features with the same regressor form the baseline.</p>

<h3>E. Per-Cell Open-Loop Twin</h3>
<p>The twin is linear in its parameters:</p>
<div class="eq"><span><i>V&#770;</i>[<i>k</i>] = OCV(<i>q</i>[<i>k</i>]) + <i>R</i><sub>0</sub>(<i>q</i>[<i>k</i>])&thinsp;<i>I</i>[<i>k</i>] + &Sigma;<sub><i>j</i></sub> <i>R<sub>j</sub></i>&thinsp;<i>I</i><sub>f,<i>j</i></sub>[<i>k</i>],</span><span>(2)</span></div>
<div class="eq"><span><i>q</i>[<i>k</i>] = &Sigma;<sub><i>i</i>&le;<i>k</i></sub> <i>I</i>[<i>i</i>]&thinsp;&Delta;<i>t<sub>i</sub></i>,&nbsp;&nbsp;&nbsp; <i>r</i>[<i>k</i>] = <i>V</i><sub>meas</sub>[<i>k</i>] &minus; <i>V&#770;</i>[<i>k</i>],</span><span>(3)</span></div>
<p>where <i>q</i> is the charge since the start of the cycle obtained by Coulomb counting the measured current, OCV(<i>q</i>) is the cell&rsquo;s own voltage-against-charge curve represented by a piecewise-linear basis with 20 knots, <i>R</i><sub>0</sub>(<i>q</i>) is a charge-dependent ohmic term, and <i>I</i><sub>f,<i>j</i></sub> is the current low-pass filtered with time constants of 10, 60 and 300 s, whose learned resistances represent the polarisation branches. Parameters are identified by ridge least squares on the cell&rsquo;s two previous cycles and the twin is run open loop over the evaluated cycle; only the starting charge offset is aligned on the first 30% of the cycle. Because <i>q</i> is integrated from the measured current, a falsified current changes the predicted voltage, so the residual responds to current attacks as well as voltage attacks. Refitting on each cell&rsquo;s recent history lets the twin follow genuine ageing, which is what keeps false alarms low on aged cells.</p>

<h3>F. Residual-Based Detection</h3>
<p>The residual after the onset point is standardised with the median <i>m</i> and the median absolute deviation (MAD) of the residual on the trusted part of the cycle, <i>z</i>[<i>k</i>] = (<i>r</i>[<i>k</i>] &minus; <i>m</i>)/(1.4826&thinsp;MAD). To absorb residual autocorrelation, <i>z</i> is summarised by medians <i>z&#772;<sub>b</sub></i> of blocks of about 20 samples, and the cycle score is the larger of a robust shift statistic and a two-sided CUSUM:</p>
<div class="eq"><span><i>s</i> = max(|median(<i>z</i>)|&thinsp;&radic;<i>B</i>,&thinsp; max<sub><i>b</i></sub> <i>S</i><sub><i>b</i></sub><sup>&plusmn;</sup>),</span><span>(4)</span></div>
<div class="eq"><span><i>S</i><sub><i>b</i></sub><sup>&plusmn;</sup> = max(0, <i>S</i><sub><i>b</i>&minus;1</sub><sup>&plusmn;</sup> &plusmn; <i>z&#772;<sub>b</sub></i> &minus; &kappa;),</span><span>(5)</span></div>
<p>with &kappa; = 0.5 and <i>B</i> blocks. Rows near the voltage extremes, where a linear twin is least accurate, are masked. The alarm threshold gives 1% false alarms on clean validation cycles. For persistent attacks, per-cycle scores standardised against clean validation cycles are accumulated by a one-sided CUSUM over runs of <i>N</i> = 3 or 5 consecutive evaluation cycles of the same cell. The baselines are an EKF that uses the same twin as its measurement model with a &chi;&sup2; test on its innovations, a one-step autoregressive (ARX) voltage predictor with a CUSUM on its errors, and a voltage range check.</p>

<h3>G. Provenance, Diagnosis and Explanation</h3>
<p>A provenance classifier decides tampered or clean from the three detector scores and the physical signature of the post-onset residual: signed shift in millivolts and in standard deviations, slope, correlation with current and with accumulated charge, change in voltage variability and twin fit error. Classes are weighted for balance, and the threshold is fixed by cell-grouped cross-validation on training cells at 5% false alarms. A gradient-boosting classifier on the same features names the attack family and the subsystem (voltage sensor, current sensor or frozen bus signal; coordinated attacks are counted with the current sensor). As a second view, a depth-3 decision tree is trained only on the residual signature; its rules read physically, for example &ldquo;no voltage variability after onset&rdquo; for a bus freeze, &ldquo;residual shift that grows with accumulated charge&rdquo; for a current-sensor error and &ldquo;constant shift without slope&rdquo; for a voltage-sensor bias. When the two views disagree, the case is referred to an operator.</p>

<h3>H. Reconstruction of Quarantined Voltage</h3>
<p>For a lost or quarantined stretch of 1 to 30 min, voltage is rebuilt from the surviving current by the causal twin (no data after the gap, usable in real time) and by a bridged twin, whose prediction is corrected by a linear term so that it meets the trusted readings at both ends of the gap. Every reconstructed sample is flagged. A physics-based reconstruction is preferred to a learned imputer because an imputer trained on live data inherits any poisoning of that data.</p>

<h2>IV. Experimental Protocol</h2>
<p>Tier V cells were split by physical cell into 206 training, 44 validation and 44 test cells with a fixed seed, so no cell appears in more than one set. Model type, voltage window, label rule and thresholds were chosen on training and validation cells only. SoH is reported on 43 test cells from Stanford, HUST, XJTU and Farasis that have labelled full-discharge cycles. Detection, diagnosis and reconstruction need a time base and are therefore reported on HUST (13 test cells) and XJTU (4 test cells); Stanford and Farasis record no usable clock. For each evaluated cycle the twin is refitted on the cell&rsquo;s two previous cycles, the cycle is scored clean and under every attack of Table 5 with onset at 30% of the cycle, and the detection rate, false-alarm rate and area under the ROC curve (AUC) are computed; AUC = 0.5 corresponds to chance. False alarms are also measured on genuinely aged Tier C cells from four laboratories. Uncertainty for SoH is given by a 95% bootstrap interval over test cells and by repetition with five seeds. A cross-dataset test and a leakage ablation complete the protocol. All experiments use public data and open-source software; the cycle tables, aligned curves and evaluation scripts are available from the authors.</p>

<h2>V. Results and Discussion</h2>
<h3>A. State-of-Health Estimation</h3>
<p>Table 7 gives the SoH results on the test cells. On Stanford, HUST and XJTU, gradient boosting on partial curves was selected on validation and reduced the ICA error by 35%, 48% and 67%, respectively; it also outperformed the 1D CNN on the same inputs. On Farasis the CNN was best on validation and was retained, giving 3.42% RMSE against 7.51% for ICA; Farasis records neither capacity nor time, its cycles are reconstructed from current, and its interval is wide. Results are stable across seeds (standard deviation &le; 0.03 points except Farasis). Fig. 2 shows predicted against true SoH for all test cycles and one trajectory per dataset; the largest deviations are on Farasis and on a group of late-life Stanford cycles.</p>

<div class="tbl wide">
<div class="cap">Table 7<br><span>SoH estimation on held-out test cells (RMSE and MAE in percentage points of SoH)</span></div>
<table>
<tr><th>Dataset</th><th>Chemistry</th><th>Model</th><th>Cells</th><th>Cycles</th><th>RMSE (95% CI)</th><th>RMSE, 5 seeds</th><th>MAE</th><th>R&sup2;</th><th>ICA RMSE</th><th>1D CNN RMSE</th></tr>
<tr><td>Stanford</td><td>LFP</td><td>Gradient boosting</td><td>20</td><td>15,280</td><td>1.44 (0.53&ndash;2.34)</td><td>1.42 &plusmn; 0.03</td><td>0.71</td><td>0.970</td><td>2.21</td><td>2.02</td></tr>
<tr><td>HUST</td><td>LFP</td><td>Gradient boosting</td><td>13</td><td>25,998</td><td>1.20 (0.74&ndash;1.54)</td><td>1.21 &plusmn; 0.01</td><td>0.89</td><td>0.974</td><td>2.31</td><td>1.37</td></tr>
<tr><td>XJTU</td><td>NMC</td><td>Gradient boosting</td><td>4</td><td>1,506</td><td>0.71 (0.39&ndash;0.93)</td><td>0.71 &plusmn; 0.00</td><td>0.57</td><td>0.984</td><td>2.14</td><td>1.32</td></tr>
<tr><td>Farasis</td><td>NMC</td><td>1D CNN</td><td>6</td><td>4,273</td><td>3.42 (0.83&ndash;7.78)</td><td>3.21 &plusmn; 0.23</td><td>2.49</td><td>0.672</td><td>7.51</td><td>3.42</td></tr>
<tr class="ours"><td>All</td><td></td><td></td><td>43</td><td>47,057</td><td>1.60 (1.02&ndash;2.12)</td><td></td><td>0.97</td><td>0.958</td><td></td><td></td></tr>
</table></div>

<div class="fig wide"><img src="{SOH_FIG}" style="width:88%">
<div class="figcap">Fig. 2. SoH on held-out test cells: predicted against true SoH for all test cycles (left) and the true trajectory (line) with predictions (dots) for one test cell per dataset (right).</div></div>

<p>Two further checks qualify the result. A leakage ablation that gave the model the full curve down to the cut-off voltage changed the validation error little on HUST (0.68% against 0.70%), indicating that the estimator reads the shape of the curve rather than the capacity endpoint. Transfer across laboratories, however, failed (Table 8): training on one dataset and testing on another of the same chemistry gave 10&ndash;29% RMSE, against 0.7&ndash;3.4% within a dataset. Charge protocols and rates differ between laboratories and change the curve shape, so a deployed estimator needs data from its own protocol. Compared with Table 2, the within-dataset accuracy is of the same order as feature-based SoH estimators reported on single-laboratory data [[wang2023]], [[li2024]]; the cross-dataset result shows how much such figures can depend on the protocol.</p>

<div class="tbl">
<div class="cap">Table 8<br><span>Cross-dataset transfer of the SoH estimator</span></div>
<table>
<tr><th>Trained on &rarr; tested on</th><th>Chemistry</th><th>RMSE (%)</th></tr>
<tr><td>Stanford &rarr; HUST</td><td>LFP</td><td>9.98</td></tr>
<tr><td>HUST &rarr; Stanford</td><td>LFP</td><td>14.68</td></tr>
<tr><td>XJTU &rarr; Farasis</td><td>NMC</td><td>15.56</td></tr>
<tr><td>Farasis &rarr; XJTU</td><td>NMC</td><td>28.80</td></tr>
<tr><td>Within a dataset</td><td>&mdash;</td><td>0.71&ndash;3.42</td></tr>
</table></div>

<h3>B. Attack Detection</h3>
<p>Table 9 gives the detection AUC on HUST test cells and Fig. 3 the AUC against magnitude for both datasets. The open-loop twin is the best detector for every family. The contrast with the EKF, which uses the identical twin as its measurement model, isolates the effect of closed-loop correction: for a 5% current gain error the twin reaches 0.97 and the EKF 0.54, and for a 5% coordinated attack 0.96 against 0.52. The filter re-estimates the state of charge from each voltage sample and so absorbs current-channel errors and slowly growing voltage errors into its state, which is the mechanism anticipated in Section II-C. It also raised more false alarms on clean HUST cycles (4.6% against 1.0%). The voltage range check is competitive only for biases of 25 mV or more, and it cannot see current attacks at all.</p>

<div class="tbl wide">
<div class="cap">Table 9<br><span>Detection AUC on HUST test cells (0.5 = chance)</span></div>
<table class="num">
<tr><th>Attack (magnitude)</th><th>Twin</th><th>EKF &chi;&sup2;</th><th>ARX</th><th>Limits</th></tr>
<tr><td>V bias 15 / 25 / 50 mV</td><td>0.84 / 0.96 / 1.00</td><td>0.57 / 0.68 / 0.86</td><td>0.52 / 0.52 / 0.55</td><td>0.45 / 0.94 / 0.99</td></tr>
<tr><td>V drift 25 / 50 mV</td><td>0.77 / 0.95</td><td>0.54 / 0.69</td><td>0.52 / 0.54</td><td>0.45 / 0.71</td></tr>
<tr><td>I gain 2 / 5 / 10%</td><td>0.69 / 0.97 / 1.00</td><td>0.51 / 0.54 / 0.62</td><td>0.49 / 0.49 / 0.48</td><td>0.50 / 0.50 / 0.50</td></tr>
<tr><td>I offset 1 / 2%</td><td>0.87 / 0.96</td><td>0.50 / 0.52</td><td>0.51 / 0.51</td><td>0.50 / 0.50</td></tr>
<tr><td>Coordinated 5 / 10%</td><td>0.96 / 1.00</td><td>0.52 / 0.56</td><td>0.48 / 0.47</td><td>0.52 / 0.57</td></tr>
<tr><td>V freeze</td><td>1.00</td><td>0.99</td><td>0.00</td><td>0.45</td></tr>
</table></div>

<div class="fig wide"><img src="{AUC_FIG}" style="width:100%">
<div class="figcap">Fig. 3. Detection AUC against attack magnitude on held-out test cells for the proposed open-loop twin and three baselines; HUST solid, XJTU faded. The frozen-voltage family (single setting) is reported in Table 9.</div></div>

<p>On XJTU the twin is near chance for small attacks (AUC 0.43&ndash;0.51 for biases up to 50 mV, current gain errors up to 10% and coordinated attacks; 0.55&ndash;0.78 for current offsets), and only the range check detects biases of 25 mV and more (AUC 0.89&ndash;0.96). These cells hold a long constant-voltage phase at 4.2 V and discharge to a sharp end-of-discharge knee; the linear twin misses that knee by up to 600 mV, and the resulting model error masks small attacks. The XJTU result therefore marks the limit of a linear twin rather than of the residual principle, and a twin with a non-linear open-circuit term near the cut-off voltages is the natural remedy. Clean-cycle false alarms were 1.0% on HUST and 5.4% on XJTU.</p>
<p>Within a single cycle, at the 1% false-alarm threshold, the combined detector caught 88% of 10% current-gain attacks and 82% of 50 mV biases on HUST, but only 22&ndash;26% of 25 mV biases and 5% gain errors. Because a persistent attack affects every subsequent cycle, accumulating evidence over cycles is effective (Table 10): over five cycles detection of these small attacks rose to 76&ndash;86% while false alarms stayed at 1.4%. On genuinely aged Tier C cells from four laboratories, the combined detector raised 0&ndash;1.4% false alarms (RWTH 0%, SNL 0%, UL-Purdue 0%, SDU 1.4%), which confirms that per-cell refitting lets the twin follow ageing instead of reporting it as tampering.</p>

<div class="tbl">
<div class="cap">Table 10<br><span>Share of HUST test runs flagged when evidence is accumulated over <i>N</i> cycles (threshold set on clean validation runs of the same length)</span></div>
<table class="num">
<tr><th>Attack</th><th><i>N</i> = 1</th><th><i>N</i> = 3</th><th><i>N</i> = 5</th></tr>
<tr><td>Clean (false alarms)</td><td>1.0%</td><td>1.8%</td><td>1.4%</td></tr>
<tr><td>Voltage bias 25 mV</td><td>33%</td><td>71%</td><td>79%</td></tr>
<tr><td>Voltage drift 50 mV</td><td>34%</td><td>72%</td><td>80%</td></tr>
<tr><td>Current gain 5%</td><td>38%</td><td>80%</td><td>84%</td></tr>
<tr><td>Current offset 2%</td><td>44%</td><td>80%</td><td>86%</td></tr>
<tr><td>Coordinated 5%</td><td>31%</td><td>70%</td><td>76%</td></tr>
</table></div>

<h3>C. Diagnosis and Explanation</h3>
<p>Table 11 summarises provenance and diagnosis on the test cells. The provenance classifier separated tampered from clean cycles with AUC 0.92 at 2.3% false alarms. On the cycles that the detector flagged, which are the ones a BMS would diagnose, the attack family was named correctly in 97.1% and the subsystem in 96.3% of cases. Over all attacked cycles, including those too small to be detected, accuracy fell to about 77%, because an undetectable attack cannot be attributed. The two views agreed on 92.9% of cycles, and both agreed and were correct on 91.4%; agreement was 100% for bus freezes, 96% for current-sensor and 94% for voltage-sensor attacks, and lowest on clean cycles (73%), which is where an operator review is most useful. Permutation importance ranked the twin&rsquo;s residual shift highest (0.24, against at most 0.05 for any other feature), so the decision rests mainly on the physical quantity the rule view reads.</p>

<div class="tbl">
<div class="cap">Table 11<br><span>Provenance and diagnosis on test cells</span></div>
<table>
<tr><th>Measure</th><th>Result</th></tr>
<tr><td>Provenance (tampered vs. clean)</td><td>AUC 0.92; detection 71%; false alarms 2.3%; balanced accuracy 0.85</td></tr>
<tr><td>Diagnosis on flagged cycles (1,053)</td><td>Family 97.1%; subsystem 96.3%</td></tr>
<tr><td>Diagnosis on all attacked cycles (3,168)</td><td>Family 76.4%; subsystem 77.7%</td></tr>
<tr><td>Classifier and rule tree</td><td>Agree 92.9%; agree and correct 91.4%</td></tr>
</table></div>

<h3>D. Reconstruction</h3>
<p>Table 12 gives the reconstruction error over the gap. For gaps of 15 and 30 min on HUST the bridged twin beat interpolation on every gap, with 4.6 and 4.8 times lower error; on XJTU it did so on 97% of 30-min gaps (5.5 times lower median error) but not for 15-min gaps, where the voltage changes slowly and almost linearly, so interpolation is already accurate. For short gaps, or gaps without a change of load, interpolation was as good or better because the readings at both ends already carry the information. Restricting the evaluation to gaps with changing load, the twin was better at every length (20.9 against 29.8 mV at 1 min; 34.5 against 148.1 mV at 30 min). The causal twin, which uses no data after the gap and can therefore run in real time, kept the median error at or below 39 mV for 15&ndash;30 min gaps. The practical rule is to interpolate short gaps and to use the twin for long ones or for gaps with load changes. Fig. 4 shows the error against gap length and an example.</p>

<div class="tbl">
<div class="cap">Table 12<br><span>Median RMSE over the gap (mV) on test cells</span></div>
<table class="num">
<tr><th>Gap</th><th>HUST interp.</th><th>HUST twin</th><th>XJTU interp.</th><th>XJTU twin</th></tr>
<tr><td>1 min</td><td>0.3</td><td>0.6</td><td>0.0</td><td>0.1</td></tr>
<tr><td>5 min</td><td>15.7</td><td>8.4</td><td>0.1</td><td>0.9</td></tr>
<tr><td>15 min</td><td>153.5</td><td>33.3</td><td>3.0</td><td>5.3</td></tr>
<tr><td>30 min</td><td>142.8</td><td>29.8</td><td>187.6</td><td>34.4</td></tr>
</table></div>

<div class="fig wide"><img src="{M6_FIG}" style="width:88%">
<div class="figcap">Fig. 4. Reconstruction of quarantined voltage: median error against gap length (left) and a 15-min gap on an XJTU test cell (right).</div></div>

<h3>E. Improvement over the Earlier Version of the Framework</h3>
<p>An earlier version of the framework used fixed-length time-series windows, deep sequence models and a physics model with globally fixed parameters, and was developed on synthetic attacks. When evaluated on real held-out cells it did not transfer, which motivated the design described here. Table 13 quantifies the improvement. The gain came mainly from the change of representation (voltage-aligned curves instead of time windows) and from the independence of the physics reference (a per-cell, open-loop twin instead of a global model), not from a larger model.</p>

<div class="tbl">
<div class="cap">Table 13<br><span>Earlier version against the proposed framework on real held-out cells</span></div>
<table>
<tr><th>Aspect</th><th>Earlier version</th><th>Proposed framework</th></tr>
<tr><td>SoH input</td><td>512-sample time windows</td><td>Partial voltage-aligned Q(V) curves</td></tr>
<tr><td>SoH accuracy</td><td>R&sup2; 0.09&ndash;0.17 (deep models); 0.42 (random forest)</td><td>R&sup2; 0.958; RMSE 1.60%</td></tr>
<tr><td>Physics reference</td><td>Global 2-RC model, fixed parameters</td><td>Per-cell twin refitted on two trusted cycles, open loop</td></tr>
<tr><td>Detection on real cells</td><td>53% and 14% at 7% false alarms</td><td>AUC 0.95&ndash;1.00 at moderate magnitudes (HUST); 1.0% false alarms</td></tr>
<tr><td>Provenance false alarms</td><td>77% of clean cycles flagged</td><td>2.3%</td></tr>
<tr><td>Two-view agreement</td><td>29.5% (hand-written rules)</td><td>92.9% (learned depth-3 rule tree)</td></tr>
<tr><td>Long-gap repair</td><td>Worse than interpolation</td><td>4&ndash;5&times; lower error than interpolation (15&ndash;30 min)</td></tr>
</table></div>

<h3>F. Relevance to the Battery Passport</h3>
<p>From 2027, EV batteries sold in the European Union must report performance, durability and state-of-health parameters through the battery passport [[eureg]], and Rahmani <i>et al.</i> note that no standard algorithms yet exist for generating them [[rahmani]]. A passport is only as trustworthy as the telemetry behind it. Table 14 relates the parameters listed in [[rahmani]] to the outputs of this framework, showing where it already contributes and where it does not.</p>

<div class="tbl">
<div class="cap">Table 14<br><span>Battery-passport parameters (Regulation (EU) 2023/1542, as listed in [[rahmani]]) and coverage by this framework</span></div>
<table>
<tr><th>Parameter</th><th>Coverage in this work</th></tr>
<tr><td>Capacity and capacity fade</td><td>Estimated (SoH, 1.60% RMSE on held-out cells)</td></tr>
<tr><td>Internal resistance and its increase</td><td>Identified per cell (<i>R</i><sub>0</sub>(<i>q</i>) at each refit); not yet validated as a reported metric</td></tr>
<tr><td>Power, power fade, round-trip efficiency</td><td>Not addressed</td></tr>
<tr><td>Expected lifetime</td><td>Not addressed (remaining-useful-life prediction is future work)</td></tr>
<tr><td>Harmful events (deep discharge, extreme temperature)</td><td>Not counted; temperature attacks not tested</td></tr>
<tr><td>Integrity of the reported data</td><td>Tamper detection, attribution and flagged reconstruction of the voltage and current streams feeding the estimates</td></tr>
</table></div>

<h3>G. Limitations</h3>
<p>All attacks were injected in software into recorded laboratory data; no live bus traffic, vehicle or pack was tested, and the attacker was not adaptive. Detection could be evaluated only on the two datasets with a clock, and the XJTU and Farasis test sets are small, as their wide intervals show. The twin assumes that its two history cycles are clean, so an attack present from the start of the history would be absorbed, and attacks start at 30% of the cycle. The linear twin fails on the XJTU end-of-discharge knee, and the SoH estimator does not transfer across laboratories.</p>

<h2>VI. Conclusion and Future Work</h2>
<p>This paper proposed and evaluated a framework that estimates battery state of health while detecting, attributing, explaining and repairing tampered voltage and current telemetry, using real recordings held out of every design decision. Its central idea is to check a data-driven estimator with a per-cell equivalent-circuit twin that is fitted on the cell&rsquo;s own trusted history and is not corrected by the measured voltage. On held-out cells, SoH was estimated with 1.60% RMSE (R&sup2; 0.958), 35&ndash;67% below an incremental-capacity baseline. On HUST cells the twin detected moderate voltage, current and coordinated attacks with AUC 0.95&ndash;1.00, where an EKF built on the same model was near chance for current-channel attacks, while false alarms on genuinely aged cells stayed at 0&ndash;1.4%. Accumulation over five cycles lifted detection of small persistent attacks to 76&ndash;86%, flagged attacks were attributed with 97% accuracy and checked by an independent rule view in 93% of cases, and long gaps were reconstructed with four to five times less error than interpolation.</p>
<p>The results also show where further work is needed. A twin with a non-linear open-circuit term near the cut-off voltages should close the gap on cells with a sharp end-of-discharge knee; domain adaptation or few-shot fine-tuning on a handful of target cells is needed before the SoH estimator can move between protocols; and adaptive attackers, slow poisoning of the twin history, temperature-sensor attacks and pack-level recordings remain to be tested. Extending the outputs to the resistance, power and lifetime parameters of the battery passport, and evaluating the framework on live vehicle-bus data, would bring it closer to deployment.</p>

<h2 class="nonum">Acknowledgment</h2>
<p>The authors thank the Department of Computer Science and Engineering, Amity School of Engineering and Technology, Amity University Uttar Pradesh, for its support, and the groups that published the battery datasets used in this work.</p>

<h2 class="nonum">References</h2>
{REFERENCES}
</div>
"""

CSS = """
@page { size: Letter; margin: 0.75in 0.62in 0.8in 0.62in;
        @bottom-center { content: counter(page); font: 8pt 'Times New Roman', serif; } }
html { font-family: 'Times New Roman', Times, serif; font-size: 10pt; color: #000; }
body { margin: 0; background: #fff; }
header { text-align: center; margin-bottom: 14pt; }
h1 { font-size: 22pt; font-weight: normal; line-height: 1.15; margin: 0 0 12pt; }
.authors { display: flex; justify-content: space-between; font-size: 9pt; line-height: 1.25; }
.authors div { width: 33%; }
.cols { column-count: 2; column-gap: 0.25in; text-align: justify; hyphens: auto; }
p { margin: 0 0 0; text-indent: 1em; line-height: 1.17; }
p.abstract, p.keywords { text-indent: 0; font-size: 9pt; margin-bottom: 6pt; }
h2 { font-size: 10pt; font-weight: normal; font-variant: small-caps; text-align: center; margin: 9pt 0 4pt; break-after: avoid; }
h3 { font-size: 10pt; font-weight: normal; font-style: italic; margin: 6pt 0 2pt; break-after: avoid; }
ol { margin: 2pt 0 2pt 0; padding-left: 1.6em; line-height: 1.17; }
li { margin-bottom: 1pt; }
.tbl { break-inside: avoid; margin: 7pt 0 7pt; }
.wide { column-span: all; }
.cap { text-align: center; font-size: 8pt; font-variant: small-caps; margin-bottom: 3pt; line-height: 1.2; }
.cap span { font-variant: normal; }
table { width: 100%; border-collapse: collapse; font-size: 7.6pt; line-height: 1.18; text-align: left; }
th { font-weight: bold; border-top: 1px solid #000; border-bottom: 0.6px solid #000; padding: 2pt 3pt; vertical-align: bottom; }
td { padding: 1.6pt 3pt; vertical-align: top; }
table tr:last-child td { border-bottom: 1px solid #000; }
table.num td:not(:first-child), table.num th:not(:first-child) { text-align: center; }
tr.ours td { background: #eef2f8; font-weight: bold; }
table.sum td { border-bottom: 0.4px solid #bbb; }
.fig { break-inside: avoid; margin: 8pt 0; text-align: center; }
.fig svg { width: 100%; height: auto; }
.figcap { font-size: 8pt; text-align: justify; margin-top: 3pt; line-height: 1.2; }
.eq { display: flex; justify-content: space-between; align-items: center; margin: 4pt 0 4pt 1em; }
h2.nonum { margin-top: 10pt; }
.refs { font-size: 8pt; line-height: 1.2; }
.refs div { display: flex; margin-bottom: 2pt; text-align: left; }
.refs b { font-weight: normal; min-width: 2.2em; }
"""


def number_citations(body):
    order = []

    def num(key):
        if key not in REFS:
            raise KeyError(f"unknown reference {key}")
        if key not in order:
            order.append(key)
        return order.index(key) + 1

    body = re.sub(r"\[\[([a-z0-9_]+)\]\]", lambda m: f"[{num(m.group(1))}]", body)
    refs = "<div class='refs'>" + "".join(
        f"<div><b>[{i + 1}]</b><span>{REFS[k]}</span></div>" for i, k in enumerate(order)) + "</div>"
    unused = set(REFS) - set(order)
    if unused:
        print("unused references:", sorted(unused))
    return body, refs


def main():
    body = (BODY.replace("{TITLE}", TITLE).replace("{FIG_FRAMEWORK}", FIG_FRAMEWORK)
            .replace("{SOH_FIG}", (ROOT / "outputs/m2_v2/m2_v2_test_results.png").as_uri())
            .replace("{AUC_FIG}", (ASSETS / "fig_auc.png").as_uri())
            .replace("{M6_FIG}", (ROOT / "outputs/m6_v2/m6_v2_repair.png").as_uri()))
    body, refs = number_citations(body)
    body = body.replace("{REFERENCES}", refs)
    html = f"<!doctype html><html><head><meta charset='utf-8'><title>{TITLE}</title><style>{CSS}</style></head><body>{body}</body></html>"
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
