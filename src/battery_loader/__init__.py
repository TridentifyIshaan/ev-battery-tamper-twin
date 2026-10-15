"""Unified loader for the EV battery corpus.

    from battery_loader import DataSource, list_cells, load_cell

    src = DataSource.auto()              # Kaggle, local folder, or Datasets.zip
    cells = list_cells(src, "HUST")
    df = load_cell(src, cells[0])        # canonical columns, SI units

Every adapter returns the same columns in the same units, so downstream code
never needs to know which lab a cell came from. See README.md Section 5 for what each
dataset contains and Section 3 for how the trust tiers are used.
"""
from .attacks import (
    ATTACKABLE_CHANNELS, TIER_F_DATASETS, AttackFamily, AttackSpec, Injection,
    Verdict, Window, build_corpus, default_plan, inject, iter_injections,
    sample_windows, tier_f_cells,
)
from .features import (
    compute_dq_dv, compute_energy_throughput, compute_gradients,
    compute_internal_resistance, compute_soc, compute_soh_and_fade,
    extract_features,
)
from .loader import (
    CANONICAL_COLUMNS, DATASETS, CellRef, DataSource, TrustTier,
    assert_attackable, iter_cells, list_cells, load_cell, spec,
)
from .models_m2 import (
    BiLSTMAttention,
    CANONICAL_CHANNELS,
    ChannelNormalizer,
    DatasetSplits,
    DenseRegressionHead,
    GaussianNLLLoss,
    M2Trainer,
    MambaSSM,
    NormalizerStats,
    StreamingTelemetryDataset,
    TelemetryWindowDataset,
    TemporalConvNet,
    TrainingHistory,
    auto_device,
    build_m2_window_cache,
    evaluate_regression_metrics,
    evaluate_sequence_model,
    extract_cell_windows,
    extract_raw_channel_matrix,
    extract_window_tabular_features,
    get_current_rss_mb,
    make_cell_splits,
)
from .physics_m1 import (
    ConsistencyVector, ECMParams, KineticsParams, M1Model, ThermalParams,
    evaluate_m1_consistency, lfp_ocv, pulse_impedance, thermal_current_ratio,
)
from .fusion_m3 import (
    ArbitrationResult, CUSUMDetector, M3HybridFusion, PINNLoss,
)
from .diagnosis_m5 import (
    DiagnosticReport, FaultOrigin, M5DiagnosticClassifier,
)
from .pack_m1 import (
    PackConsistencyReport, PackTopology, SimulatedPack,
    calibrate_pulse_impedance, evaluate_pack_consistency, simulate_pack,
)
from .repair_m6 import (
    M6PhysicsRepairEngine, RepairedTelemetry,
)

__version__ = "0.4.0"
__all__ = [
    "CANONICAL_COLUMNS", "DATASETS", "CellRef", "DataSource", "TrustTier",
    "assert_attackable", "iter_cells", "list_cells", "load_cell", "spec",
    # attack simulator - the M4 labelling harness, Tier F only
    "ATTACKABLE_CHANNELS", "TIER_F_DATASETS", "AttackFamily", "AttackSpec",
    "Injection", "Verdict", "Window", "build_corpus", "default_plan",
    "inject", "iter_injections", "sample_windows", "tier_f_cells",
    # feature engineering
    "compute_soc", "compute_soh_and_fade", "compute_internal_resistance",
    "compute_gradients", "compute_energy_throughput", "compute_dq_dv",
    "extract_features",
    # M1 physics and consistency
    "ECMParams", "ThermalParams", "KineticsParams", "M1Model",
    "ConsistencyVector", "evaluate_m1_consistency",
    "lfp_ocv", "pulse_impedance", "thermal_current_ratio",
    # M1 pack-level invariants (series string)
    "PackTopology", "PackConsistencyReport", "evaluate_pack_consistency",
    "calibrate_pulse_impedance",
    "SimulatedPack", "simulate_pack",
    # M2 data-driven models and splitting (Phase I + Phase II)
    "DatasetSplits", "make_cell_splits", "extract_window_tabular_features",
    "evaluate_regression_metrics",
    "CANONICAL_CHANNELS", "ChannelNormalizer", "NormalizerStats",
    "extract_raw_channel_matrix", "TelemetryWindowDataset", "StreamingTelemetryDataset",
    "extract_cell_windows", "build_m2_window_cache",
    "DenseRegressionHead", "GaussianNLLLoss", "TemporalConvNet",
    "BiLSTMAttention", "MambaSSM", "M2Trainer", "TrainingHistory",
    "auto_device", "evaluate_sequence_model", "get_current_rss_mb",
    # M3 hybrid physics-AI fusion and arbitration
    "ArbitrationResult", "CUSUMDetector", "M3HybridFusion", "PINNLoss",
    # M5 diagnosis & root-cause classification
    "DiagnosticReport", "FaultOrigin", "M5DiagnosticClassifier",
    # M6 physics-constrained state reconstruction & repair
    "M6PhysicsRepairEngine", "RepairedTelemetry",
]

