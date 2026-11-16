"""Generate notebooks/30_poisoned_imputer.ipynb (runs locally on the real-data bundle)."""
from pathlib import Path
import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
md("""# Poisoned Learned Imputer Against Twin-Based Reconstruction

The paper reconstructs quarantined voltage with the per-cell twin and argues that a learned imputer "would inherit any poisoning of live data". This notebook tests that claim.

* **Learned imputer.** A bidirectional two-layer GRU (64 units) that sees the cycle with the gap masked (voltage, current, cumulative charge, mask) and predicts the voltage at every step; it is trained on the stored cycles of HUST **training** cells on a 30 s grid, with a random gap (15 or 30 min) at a random place (20 to 70 % of the cycle) in every epoch. It sees both sides of the gap, like interpolation and the bridged twin.
* **Poisoning.** A fraction p (1, 5, 10 %) of the training cycles is replaced by a cycle with a constant voltage bias of 100 or 250 mV over the whole cycle (input and target), as an attacker who controls part of the collected data would do. Two seeds per setting; the clean model is trained with the same two seeds.
* **Twin and interpolation.** The twin is fitted on the two previous cycles (as in Notebook 16). For a fair comparison the twin's history is also poisoned: each of its two history cycles carries the same bias with probability p (independently), and the table also reports the worst case in which both history cycles are poisoned. Interpolation uses no history.
* **Test.** HUST test cells, clean cycles, a 15 or 30 min gap starting at 40 % of the cycle (as in Notebook 16), up to eight cycles per cell; median and mean RMSE over the gap in mV."""),
code("""import sys, os, time, json, warnings
from pathlib import Path
import numpy as np, pandas as pd
import torch, torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from IPython.display import Image, display
warnings.filterwarnings("ignore")
torch.set_num_threads(int(os.environ.get("TORCH_THREADS", 6)))

repo_root = Path.cwd().resolve()
repo_root = repo_root if (repo_root / "src").is_dir() else repo_root.parent
sys.path.insert(0, str(repo_root / "src"))
from battery_loader.bundle import load_bundle
from battery_loader.twin import fit_twin, cell_cycles
OUTPUTS = Path(os.environ.get("REAL_OUT", repo_root / "outputs"))
OUT_DIR = OUTPUTS / "m6_poison"
OUT_DIR.mkdir(parents=True, exist_ok=True)
TWIN_KW = json.loads((OUTPUTS / "m3_v2" / "twin_config.json").read_text())["twin_kw"]
b = load_bundle(os.environ.get("REAL_BUNDLE", repo_root / "outputs" / "real_bundle"))
STREAM_CELLS = set(b.streams.cell.unique())
def cells(split):
    return [c for c in b.manifest["splits"].get(split, []) if c.startswith("HUST/") and c in STREAM_CELLS]
DT, L = 30.0, 160                      # grid step (s) and padded length
GAPS_S = (900, 1800)
POISON_MV = (100.0, 250.0)
FRACS = (0.01, 0.05, 0.10)
SEEDS = (0, 1)
EPOCHS = int(os.environ.get("IMPUTER_EPOCHS", 20))
def regular(cyc):
    ks = sorted(cyc); dur = np.array([cyc[k][0][-1] - cyc[k][0][0] for k in ks]); typ = np.median(dur)
    return [k for k, d in zip(ks, dur) if 0.5 * typ <= d <= 1.5 * typ]
def to_grid(t, v, i):
    g = np.arange(t[0], t[-1], DT)[:L]
    return np.interp(g, t, v), np.interp(g, t, i), len(g)
def load_cycles(cell_list):
    out = []
    for c in cell_list:
        cyc = cell_cycles(b.streams[b.streams.cell == c], c)
        for k in regular(cyc):
            t, v, i, _ = cyc[k]
            out.append(to_grid(t, v, i))
    return out
train_cycles = load_cycles(cells("train"))
print(f"{len(train_cycles)} training cycles from {len(cells('train'))} HUST training cells; test cells {len(cells('test'))}")"""),
md("## 1. The imputer"),
code("""allv = np.concatenate([v[:n] for v, i, n in train_cycles]); V0, VS = float(allv.mean()), float(allv.std())
def pack(cycs, bias_mv=None, rng=None):
    \"\"\"Padded arrays (N, L): voltage, current, valid; optional per-cycle bias (mV) array.\"\"\"
    n = len(cycs); V = np.zeros((n, L), np.float32); I = np.zeros((n, L), np.float32); M = np.zeros((n, L), np.float32)
    for j, (v, i, m) in enumerate(cycs):
        V[j, :m] = v; V[j, m:] = v[m - 1]; I[j, :m] = i; I[j, m:] = i[m - 1]; M[j, :m] = 1.0
        if bias_mv is not None:
            V[j] += bias_mv[j] / 1000.0
    return V, I, M
class Imputer(nn.Module):
    def __init__(self, hidden=64):
        super().__init__()
        self.gru = nn.GRU(5, hidden, num_layers=2, batch_first=True, bidirectional=True)
        self.out = nn.Linear(2 * hidden, 1)
    def forward(self, v, i, gap, valid):
        q = torch.cumsum(i, dim=1) * DT / 3600.0 / 1.2
        x = torch.stack([((v - V0) / VS) * (1 - gap), i / 6.0, gap, q, valid], dim=-1)
        return v[:, :1] * 0 + self.out(self.gru(x)[0]).squeeze(-1) * VS + V0
def make_gap(n, valid_len, rng):
    gap = np.zeros((n, L), np.float32)
    for j in range(n):
        g = int(rng.choice(GAPS_S) / DT); s = int(rng.uniform(0.2, 0.7) * valid_len[j])
        gap[j, s:s + g] = 1.0
    return gap
def train_imputer(V, I, M, seed):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    net = Imputer(); opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    Vt, It, Mt = map(torch.from_numpy, (V, I, M)); valid_len = M.sum(1).astype(int)
    for ep in range(EPOCHS):
        perm = rng.permutation(len(V)); gap = torch.from_numpy(make_gap(len(V), valid_len, rng))
        for s in range(0, len(V), 64):
            ix = perm[s:s + 64]
            pred = net(Vt[ix], It[ix], gap[ix], Mt[ix])
            loss = (((pred - Vt[ix]) / VS) ** 2 * gap[ix]).sum() / gap[ix].sum()
            opt.zero_grad(); loss.backward(); opt.step()
    return net.eval()
print("imputer parameters:", sum(p.numel() for p in Imputer().parameters()))"""),
md("## 2. Test cases and the twin / interpolation references"),
code("""test_cases = []     # (cell, cycle, t, v, i, g0, g1, gap_s, history cycles)
for cell in cells("test"):
    cyc = cell_cycles(b.streams[b.streams.cell == cell], cell); reg = regular(cyc)
    ev = reg[2:]
    ev = [ev[j] for j in np.unique(np.linspace(0, len(ev) - 1, min(8, len(ev))).round().astype(int))] if ev else []
    for k in ev:
        prev = [p for p in reg if p < k][-2:]
        if len(prev) < 2:
            continue
        t, v, i, _ = cyc[k]; g0 = int(0.4 * len(t))
        for gap in GAPS_S:
            g1 = int(np.searchsorted(t, t[g0] + gap))
            if g1 >= len(t) - 2 or g1 - g0 < 3:
                continue
            test_cases.append((cell, k, t, v, i, g0, g1, gap, [cyc[p][:3] for p in prev]))
print(len(test_cases), "test gaps")
def twin_rmse(case, bias_mv=(0.0, 0.0)):
    cell, k, t, v, i, g0, g1, gap, hist = case
    h = [(ht, hv + bias_mv[j] / 1000.0, hi) for j, (ht, hv, hi) in enumerate(hist)]
    tw = fit_twin(h, **TWIN_KW)
    m = np.zeros(len(t), bool); m[g0:g1] = True
    pred = v - tw.residual_mV(t, v, i, align_rows=slice(0, g0)) / 1000.0
    e0, e1 = v[g0 - 1] - pred[g0 - 1], v[g1] - pred[g1]
    w = (t[m] - t[g0 - 1]) / (t[g1] - t[g0 - 1])
    est = pred[m] + (1 - w) * e0 + w * e1
    return float(np.sqrt(np.mean((est - v[m]) ** 2)) * 1000.0)
def interp_rmse(case):
    cell, k, t, v, i, g0, g1, gap, hist = case
    m = np.zeros(len(t), bool); m[g0:g1] = True
    return float(np.sqrt(np.mean((np.interp(t[m], t[~m], v[~m]) - v[m]) ** 2)) * 1000.0)
def imputer_rmse(net, cases):
    out = []
    for cell, k, t, v, i, g0, g1, gap, hist in cases:
        gv, gi, n = to_grid(t, v, i); V, I, M = pack([(gv, gi, n)])
        gp = np.zeros((1, L), np.float32)
        a, z = int(np.searchsorted(t[0] + DT * np.arange(n), t[g0])), int(np.searchsorted(t[0] + DT * np.arange(n), t[g1]))
        gp[0, a:z] = 1.0
        with torch.no_grad():
            pred = net(torch.from_numpy(V), torch.from_numpy(I), torch.from_numpy(gp), torch.from_numpy(M))[0].numpy()[:n]
        m = np.zeros(len(t), bool); m[g0:g1] = True
        est = np.interp(t[m], t[0] + DT * np.arange(n), pred)
        out.append(float(np.sqrt(np.mean((est - v[m]) ** 2)) * 1000.0))
    return np.array(out)
base = pd.DataFrame({"gap_s": [c[7] for c in test_cases], "cell": [c[0] for c in test_cases],
                     "interpolation": [interp_rmse(c) for c in test_cases], "twin_clean_history": [twin_rmse(c) for c in test_cases]})
print(base.groupby("gap_s")[["interpolation", "twin_clean_history"]].median().round(1).to_string())"""),
md("## 3. Train the imputers (clean and poisoned) and score the clean test gaps"),
code("""rows, t0 = [], time.time()
rng_p = np.random.default_rng(123)
for bias in (0.0,) + POISON_MV:
    for frac in ((0.0,) if bias == 0.0 else FRACS):
        for seed in SEEDS:
            rng = np.random.default_rng([seed, int(bias), int(frac * 1000)])
            nb = np.zeros(len(train_cycles)); hit = rng.choice(len(train_cycles), int(round(frac * len(train_cycles))), replace=False) if frac else []
            nb[hit] = bias
            V, I, M = pack(train_cycles, nb)
            net = train_imputer(V, I, M, seed)
            err = imputer_rmse(net, test_cases)
            for gap in GAPS_S:
                s = np.array([c[7] for c in test_cases]) == gap
                rows.append({"poison_mV": bias, "fraction": frac, "seed": seed, "gap_s": gap, "n_poisoned_cycles": int(len(hit)),
                             "imputer_median": float(np.median(err[s])), "imputer_mean": float(err[s].mean())})
            print(f"bias {bias:>5g} mV, fraction {frac:.2f}, seed {seed}: median RMSE {[round(r['imputer_median'], 1) for r in rows[-2:]]} mV ({time.time() - t0:.0f} s)")
imp = pd.DataFrame(rows); imp.to_csv(OUT_DIR / "imputer_runs.csv", index=False)"""),
md("## 4. Twin under the same poisoning of its history"),
code("""rows = []
for bias in POISON_MV:
    both = np.array([twin_rmse(c, (bias, bias)) for c in test_cases])
    one = [np.array([twin_rmse(c, (bias, 0.0)) for c in test_cases]), np.array([twin_rmse(c, (0.0, bias)) for c in test_cases])]
    clean = base.twin_clean_history.to_numpy()
    for gap in GAPS_S:
        s = np.array([c[7] for c in test_cases]) == gap
        for frac in FRACS:
            # expected error when each history cycle is poisoned independently with probability frac
            w0, w1 = (1 - frac) ** 2, frac * (1 - frac)
            exp_cases = w0 * clean + w1 * (one[0] + one[1]) + frac ** 2 * both
            rows.append({"poison_mV": bias, "fraction": frac, "gap_s": gap, "twin_expected_mean": float(exp_cases[s].mean()),
                         "twin_both_poisoned_median": float(np.median(both[s])), "twin_both_poisoned_mean": float(both[s].mean()),
                         "twin_clean_median": float(np.median(clean[s])), "twin_clean_mean": float(clean[s].mean())})
tw = pd.DataFrame(rows); tw.to_csv(OUT_DIR / "twin_poisoned_history.csv", index=False)
print(tw.round(1).to_string(index=False))"""),
md("## 5. Summary"),
code("""g_imp = imp.groupby(["poison_mV", "fraction", "gap_s"])[["imputer_median", "imputer_mean"]].mean().reset_index()
summ = g_imp.merge(tw[["poison_mV", "fraction", "gap_s", "twin_expected_mean", "twin_both_poisoned_mean"]], on=["poison_mV", "fraction", "gap_s"], how="left")
b0 = base.groupby("gap_s")[["interpolation", "twin_clean_history"]].agg(["median", "mean"]); b0.columns = ["_".join(c) for c in b0.columns]
summ = summ.merge(b0.reset_index(), on="gap_s")
summ.to_csv(OUT_DIR / "poison_summary.csv", index=False)
print(summ.round(1).to_string(index=False))
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
for ax, gap in zip(axes, GAPS_S):
    s = summ[summ.gap_s == gap]
    clean = s[s.poison_mV == 0].imputer_mean.iloc[0]
    for bias, c in zip(POISON_MV, ("C1", "C3")):
        ss = s[s.poison_mV == bias]
        ax.plot([0] + list(ss.fraction * 100), [clean] + list(ss.imputer_mean), c + "-o", label=f"GRU imputer, {bias:g} mV poison")
        ax.plot([0] + list(ss.fraction * 100), [s.twin_clean_history_mean.iloc[0]] + list(ss.twin_expected_mean), c + "--s", label=f"twin (poisoned history), {bias:g} mV")
    ax.axhline(s.interpolation_mean.iloc[0], color="0.5", ls=":", label="interpolation")
    ax.set_xlabel("poisoned share of cycles (%)"); ax.set_title(f"{gap // 60}-min gap, clean HUST test cycles"); ax.grid(alpha=0.3)
axes[0].set_ylabel("mean RMSE over the gap (mV)"); axes[0].legend(fontsize=7)
plt.tight_layout(); plt.savefig(OUT_DIR / "poison.png", dpi=150); plt.close(); display(Image(OUT_DIR / "poison.png"))
(OUT_DIR / "poison_report.md").write_text("\\n".join([
    "# Poisoned learned imputer vs twin reconstruction (Notebook 30)", "",
    f"{len(train_cycles)} HUST training cycles; {len(test_cases)} test gaps; GRU 2x64 bidirectional, {EPOCHS} epochs, seeds {list(SEEDS)}.", "",
    "```", summ.round(1).to_string(index=False), "```", "",
    "Per-run imputer results: `imputer_runs.csv`; twin with poisoned history: `twin_poisoned_history.csv`."]))
print("✓ report:", OUT_DIR / "poison_report.md")"""),
]
nb = nbf.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"}})
nbf.write(nb, Path(__file__).resolve().parents[1] / "notebooks" / "30_poisoned_imputer.ipynb")
print("wrote notebooks/30_poisoned_imputer.ipynb")
