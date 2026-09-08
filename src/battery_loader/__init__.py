"""Unified loader for the EV battery corpus.

    from battery_loader import DataSource, list_cells, load_cell

    src = DataSource.auto()              # Kaggle, local folder, or Datasets.zip
    cells = list_cells(src, "HUST")
    df = load_cell(src, cells[0])        # canonical columns, SI units

Every adapter returns the same columns in the same units, so downstream code
never needs to know which lab a cell came from. See DATASETS.md for what each
dataset contains and ARCHITECTURE.md for how the trust tiers are used.
"""
from .attacks import (
    ATTACKABLE_CHANNELS, TIER_F_DATASETS, AttackFamily, AttackSpec, Injection,
    Verdict, Window, build_corpus, default_plan, inject, iter_injections,
    sample_windows, tier_f_cells,
)
from .loader import (
    CANONICAL_COLUMNS, DATASETS, CellRef, DataSource, TrustTier,
    assert_attackable, iter_cells, list_cells, load_cell, spec,
)

__version__ = "0.1.0"
__all__ = [
    "CANONICAL_COLUMNS", "DATASETS", "CellRef", "DataSource", "TrustTier",
    "assert_attackable", "iter_cells", "list_cells", "load_cell", "spec",
    # attack simulator - the M4 labelling harness, Tier F only
    "ATTACKABLE_CHANNELS", "TIER_F_DATASETS", "AttackFamily", "AttackSpec",
    "Injection", "Verdict", "Window", "build_corpus", "default_plan",
    "inject", "iter_injections", "sample_windows", "tier_f_cells",
]
