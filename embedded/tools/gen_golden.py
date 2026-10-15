"""Write golden vectors from the Python reference for the C Tier 1 tests.

Run from the repo root:  python embedded/tools/gen_golden.py
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from battery_loader import CUSUMDetector, ECMParams, M1Model  # noqa: E402

OUT = ROOT / "embedded" / "test" / "golden"
OUT.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(7)

# 1. 2RC observer: NMC (notebook 07 parameters) and LFP, drive-like current with a data gap
N = 600
t = np.cumsum(np.full(N, 1.0))
t[300:] += 250.0                                    # 250 s gap -> dt > 100 s -> fallback 1 s
current = np.where(np.sin(2 * np.pi * t / 60.0) > 0, -3.0, 0.0) + np.where(np.sin(2 * np.pi * t / 37.0) > 0.85, 1.5, 0.0)
current += rng.normal(0, 0.02, N)
for chem, ecm in {
    "nmc": ECMParams(chemistry="NMC", r0=0.0125, r1=0.0084, c1=184.0, r2=0.0152, c2=942.0),
    "lfp": ECMParams(chemistry="LFP", r0=0.0180, r1=0.0110, c1=240.0, r2=0.0210, c2=1200.0),
}.items():
    soc = np.clip(0.7 + np.cumsum(current) / 3600.0 / 2.0, 0, 1)
    v = M1Model(ecm=ecm).predict_voltage(soc, current, t)
    dt = np.diff(t, prepend=t[0])                   # first sample 0 -> fallback, as in Python
    header = f"r0={ecm.r0},r1={ecm.r1},c1={ecm.c1},r2={ecm.r2},c2={ecm.c2},chem={chem}"
    np.savetxt(OUT / f"ecm_{chem}.csv", np.c_[soc, current, dt, v], delimiter=",",
               header=header, fmt="%.9g")

# 2. CUSUM: clean noise, then a persistent drift, then a state-transition reset
det = CUSUMDetector(target_mean=0.0, slack_k=1.2, threshold_h=4.5, alpha_current_var=0.15)
samples = np.r_[np.abs(rng.normal(0.6, 0.4, 40)), np.abs(rng.normal(3.5, 0.5, 20)), np.abs(rng.normal(0.6, 0.4, 20))]
sigmas = np.abs(rng.normal(1.2, 0.3, len(samples)))
rows = []
for k, (x, s) in enumerate(zip(samples, sigmas)):
    if k == 60:
        det.handle_state_transition("Park")
        reset = 1
    else:
        reset = 0
    det.update(x, current_sigma=s)
    stat = max(det.s_pos, det.s_neg)
    rows.append((x, s, reset, stat, float(stat >= det.threshold_h)))
np.savetxt(OUT / "cusum.csv", np.array(rows), delimiter=",",
           header="sample,current_sigma,reset_before,statistic,alarm (K0=1.2 H=4.5 alpha=0.15)", fmt="%.9g")

# 3. Pack string sum: 96 cells, one tampered channel, busbar resistance
cells = 3.6 + rng.normal(0, 0.01, 96)
i_pack, r_bus = -120.0, 0.002
v_pack = cells.sum() + i_pack * r_bus
cells_meas = cells.copy()
cells_meas[17] += 0.15
np.savetxt(OUT / "pack.csv", np.r_[v_pack, i_pack, r_bus, cells_meas][None, :], delimiter=",",
           header="v_pack,i_pack,r_bus,cell_0..cell_95 (cell 17 +150 mV)", fmt="%.9g")
print("golden vectors written to", OUT)
