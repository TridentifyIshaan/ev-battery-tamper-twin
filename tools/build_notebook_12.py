"""Generate notebooks/12_real_data_bundle_export.ipynb (Kaggle: run once, download the output)."""
from pathlib import Path
import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
md("""# Real-Data Bundle Export (run once on Kaggle)

Reads the Tier V cells used by Notebook 05 (**same discovery code and the same leak-free split, seed 42**) plus Tier C genuine-ageing cells, and writes a compact bundle that the real-data pipeline (Notebooks 13–16) uses locally:

* `cycles.parquet` — one row per cycle (capacity, completeness, temperature, currents, split);
* `curves.npz` — voltage-aligned charge/discharge capacity curves Q(V) for every cycle (M2's input);
* `streams.parquet` — full-resolution samples of selected complete cycles per cell (physics twin, detection, repair);
* `manifest.json` — the split, settings and a per-cell audit.

Settings: **GPU off is fine** (no training here). Keep the `github_token` secret attached and the `ev-battery` dataset added. Download the `real_bundle` folder from the Output tab when it finishes."""),
code("""import os, sys, subprocess
from pathlib import Path

KAGGLE_ENV = Path('/kaggle').is_dir()
if KAGGLE_ENV:
    clone = Path('/kaggle/working/EV-Battery-Framework')
    if not (clone / 'src' / 'battery_loader' / 'bundle.py').is_file():
        try:
            from kaggle_secrets import UserSecretsClient
            token = UserSecretsClient().get_secret('github_token')
            repo_url = f'https://{token}@github.com/TridentifyIshaan/EV-Battery-Framework.git'
        except Exception:
            repo_url = 'https://github.com/TridentifyIshaan/EV-Battery-Framework.git'
        print("Cloning EV-Battery-Framework...", flush=True)
        subprocess.run(['git', 'clone', '--depth', '1', repo_url, str(clone)], check=True, timeout=600,
                       env=dict(os.environ, GIT_TERMINAL_PROMPT='0'))
    sys.path.insert(0, str(clone / 'src'))
    OUT_DIR = Path('/kaggle/working/real_bundle')
    CORPUS = '/kaggle/input/datasets/ishaanfinity/ev-battery/Datasets'
else:
    repo_root = Path.cwd().resolve()
    repo_root = repo_root if (repo_root / 'src').is_dir() else repo_root.parent
    sys.path.insert(0, str(repo_root / 'src'))
    OUT_DIR = repo_root / 'outputs' / 'real_bundle'
    CORPUS = None

from battery_loader import DataSource, list_cells, TrustTier, make_cell_splits
from battery_loader.bundle import export_bundle
print("✓ Ready. Output:", OUT_DIR, flush=True)"""),
md("## 1. Cells and split (identical to Notebook 05)"),
code("""if CORPUS is not None and not Path(CORPUS).exists():
    # the dataset is mounted elsewhere (Kaggle has used several layouts): search /kaggle/input
    print(f"{CORPUS} not found; searching /kaggle/input. Mounted:", flush=True)
    for d in sorted(Path('/kaggle/input').glob('*/*/*'))[:20] or sorted(Path('/kaggle/input').glob('*')):
        print('  ', d, flush=True)
    CORPUS = None
SRC = DataSource.auto(CORPUS)
print('✓ Corpus:', repr(SRC), flush=True)

TIER_V_DATASETS = ['Stanford', 'HUST', 'XJTU', 'Farasis']
tier_v_cells = []
for ds in TIER_V_DATASETS:
    for c in list_cells(SRC, ds):
        if c.meta.get('trust_tier') is TrustTier.VALIDATION:
            tier_v_cells.append(c)
splits = make_cell_splits(tier_v_cells, train_frac=0.7, val_frac=0.15, test_frac=0.15, seed=42)
print(f"✓ Tier V: {len(tier_v_cells)} cells -> {len(splits.train)} train, {len(splits.val)} val, {len(splits.test)} test", flush=True)

# Tier C genuine ageing (false-alarm control); capped per dataset to bound runtime
TIER_C_DATASETS = ['SDU', 'SNL_LFP', 'UL_Purdue', 'RWTH']
MAX_CONTROL_PER_DATASET = 15
control = []
for ds in TIER_C_DATASETS:
    try:
        cs = [c for c in list_cells(SRC, ds) if c.meta.get('trust_tier') is TrustTier.CONTROL]
        control += cs[:MAX_CONTROL_PER_DATASET]
        print(f"  Tier C {ds}: {len(cs)} cells ({min(len(cs), MAX_CONTROL_PER_DATASET)} used)", flush=True)
    except Exception as e:
        print(f"  Tier C {ds}: not available ({e})", flush=True)"""),
md("## 2. Export (one log line per cell)"),
code("""manifest = export_bundle(
    SRC,
    {"train": splits.train, "val": splits.val, "test": splits.test, "control": control},
    OUT_DIR,
    n_workers=4,
    n_first=5, n_spread=20, max_rows_per_cycle=1000,
)"""),
md("## 3. Audit summary"),
code("""import pandas as pd
audit = pd.DataFrame(manifest['audit'])
audit['skipped'] = audit.get('skipped', pd.Series(index=audit.index, dtype=object))
summary = audit.groupby('dataset').agg(
    cells=('cell', 'size'),
    skipped=('skipped', lambda s: int(s.notna().sum())),
    complete_cycles=('complete_cycles', 'sum'),
    time_source=('time_source', lambda s: s.dropna().value_counts().index[0] if s.notna().any() else ''),
    current_p01=('current_p01', 'median'), current_p99=('current_p99', 'median'),
    median_dt_s=('median_dt_s', 'median'),
)
print(summary.to_string())
print()
reasons = audit.loc[audit['skipped'].notna(), ['cell', 'skipped']]
print(f"Skipped cells: {len(reasons)}")
print(reasons.head(30).to_string(index=False))
for f in sorted(OUT_DIR.iterdir()):
    print(f"{f.name}: {f.stat().st_size / 1e6:.1f} MB")"""),
]
nb = nbf.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"}})
nbf.write(nb, Path(__file__).resolve().parents[1] / "notebooks" / "12_real_data_bundle_export.ipynb")
print("wrote notebooks/12_real_data_bundle_export.ipynb")
