"""Generate notebooks/21_consecutive_cycle_bundle_export.ipynb (Kaggle: run once, download the output)."""
from pathlib import Path
import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
md("""# Consecutive-Cycle Bundle Export (run once on Kaggle)

Notebook 12's bundle keeps 25 full-resolution cycles per cell spread over the cell's life, so the twin's "previous cycles" can be hundreds of cycles apart. Persistent-attack and refit experiments (Notebook 20) need **consecutive** cycles, and the detection results need more cycles per cell and more datasets with a time base.

This notebook writes a second bundle, `real_bundle_runs`, with the same cells, split (seed 42) and Tier C control as Notebook 12, plus:

* `streams.parquet` — **6 blocks of 10 consecutive complete cycles** per cell, spread over its life (60 cycles per cell); a `run` column numbers the blocks;
* the Tier F attack-substrate datasets **CALCE_DYNAMIC** (DST, FUDS and US06 drive-cycle profiles) and **NASA_RANDOM** (random-walk loading), and XJTU's Tier F batch, in a `field` split. These may be attacked; cells whose profile cannot be segmented into cycles are listed in the audit as skipped.

`cycles.parquet` and `curves.npz` cover the same cycles as Notebook 12's bundle (plus the field cells). The existing `real_bundle` is not touched.

Settings: **GPU off** (no training). Keep the `github_token` secret attached and the `ev-battery` dataset added. When it finishes, download the `real_bundle_runs` folder from the Output tab into `outputs/real_bundle_runs/`."""),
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
    OUT_DIR = Path('/kaggle/working/real_bundle_runs')
    CORPUS = '/kaggle/input/datasets/ishaanfinity/ev-battery/Datasets'
else:
    repo_root = Path.cwd().resolve()
    repo_root = repo_root if (repo_root / 'src').is_dir() else repo_root.parent
    sys.path.insert(0, str(repo_root / 'src'))
    OUT_DIR = repo_root / 'outputs' / 'real_bundle_runs'
    CORPUS = None

from battery_loader import DataSource, list_cells, TrustTier, make_cell_splits
from battery_loader.bundle import export_bundle
print("✓ Ready. Output:", OUT_DIR, flush=True)"""),
md("## 1. Cells and split (identical to Notebooks 05 and 12)"),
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
        print(f"  Tier C {ds}: not available ({e})", flush=True)

# Tier F attack substrate (comments 11 and 15: more timed datasets, drive-cycle profiles)
TIER_F_DATASETS = ['CALCE_DYNAMIC', 'NASA_RANDOM', 'XJTU']
field = []
for ds in TIER_F_DATASETS:
    try:
        cs = [c for c in list_cells(SRC, ds) if c.meta.get('trust_tier') is TrustTier.FIELD]
        field += cs
        print(f"  Tier F {ds}: {len(cs)} cells", flush=True)
    except Exception as e:
        print(f"  Tier F {ds}: not available ({e})", flush=True)"""),
md("## 2. Export (one log line per cell)"),
code("""manifest = export_bundle(
    SRC,
    {"train": splits.train, "val": splits.val, "test": splits.test, "control": control, "field": field},
    OUT_DIR,
    n_workers=4,
    n_runs=6, run_len=10, max_rows_per_cycle=1000,
)"""),
md("## 3. Audit summary"),
code("""import pandas as pd
audit = pd.DataFrame(manifest['audit'])
for col in ('runs', 'runs_strictly_consecutive'):
    if col not in audit:
        audit[col] = None
audit['skipped'] = audit.get('skipped', pd.Series(index=audit.index, dtype=object))
summary = audit.groupby('dataset').agg(
    cells=('cell', 'size'),
    skipped=('skipped', lambda s: int(s.notna().sum())),
    complete_cycles=('complete_cycles', 'sum'),
    runs=('runs', lambda s: pd.to_numeric(s, errors='coerce').median()),
    strictly_consecutive=('runs_strictly_consecutive', lambda s: pd.to_numeric(s, errors='coerce').mean()),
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
nbf.write(nb, Path(__file__).resolve().parents[1] / "notebooks" / "21_consecutive_cycle_bundle_export.ipynb")
print("wrote notebooks/21_consecutive_cycle_bundle_export.ipynb")
