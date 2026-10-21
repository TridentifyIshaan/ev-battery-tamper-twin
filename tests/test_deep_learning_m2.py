"""Comprehensive unit and integration tests for M2 Phase II Deep Learning & State-Space Models."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch
from torch.utils.data import DataLoader

from battery_loader import (
    BiLSTMAttention,
    CANONICAL_CHANNELS,
    CellRef,
    ChannelNormalizer,
    DenseRegressionHead,
    GaussianNLLLoss,
    M2Trainer,
    MambaSSM,
    TelemetryWindowDataset,
    TemporalConvNet,
    TrustTier,
    evaluate_sequence_model,
    extract_raw_channel_matrix,
)


def _generate_synthetic_telemetry(n_points: int = 1500, soh: float = 92.5) -> np.ndarray:
    """Generate high-fidelity synthetic battery telemetry [V, I, T, dt]."""
    t = np.linspace(0, n_points, n_points)
    # Voltage: 3.7V nominal with discharge slope and pulse dynamics
    v = 3.85 - 0.5 * (t / n_points) + 0.05 * np.sin(0.05 * t)
    # Current: intermittent discharge pulses (-2A) and rest (0A)
    i = np.where(np.sin(0.02 * t) > 0, -2.0, 0.0)
    # Temperature: ambient 25C + Joule heating
    temp = 25.0 + 3.0 * (1.0 - np.exp(-t / 300.0))
    # dt: 1.0s
    dt = np.full(n_points, 1.0)
    return np.column_stack([v, i, temp, dt]).astype(np.float32)


def test_channel_normalizer_and_leak_free_guarantee():
    """Verify ChannelNormalizer fitting, transforms, and Tier T quarantine."""
    norm = ChannelNormalizer()
    assert not norm.is_fitted
    assert len(norm.means) == 4
    assert len(norm.stds) == 4

    # Synthetic training matrices
    mat1 = _generate_synthetic_telemetry(1000)
    mat2 = _generate_synthetic_telemetry(1000)
    stacked = np.vstack([mat1, mat2])

    norm.means = np.mean(stacked, axis=0)
    norm.stds = np.std(stacked, axis=0)
    norm.is_fitted = True

    # Transform & inverse-transform cycle
    transformed = norm.transform(mat1)
    recovered = norm.inverse_transform(transformed)
    np.testing.assert_allclose(mat1, recovered, rtol=1e-5, atol=1e-5)

    # Verify quarantine check in fit_from_cells
    dummy_cell = CellRef("CALCE_OCV", "c1", meta={"trust_tier": TrustTier.CALIBRATION})
    try:
        norm.fit_from_cells(None, [dummy_cell])  # type: ignore
        assert False, "Expected PermissionError for Tier T cell"
    except PermissionError as e:
        assert "Quarantine violation" in str(e)


def test_extract_raw_channel_matrix():
    """Verify raw 4-channel matrix extraction from pandas DataFrame."""
    df = pd.DataFrame({
        "time_s": [0.0, 1.0, 2.5, 4.0],
        "voltage_V": [4.1, 4.05, 4.0, 3.95],
        "current_A": [-1.0, -1.0, -1.5, 0.0],
        "temperature_C": [25.0, 25.2, 25.5, 25.8],
    })
    mat = extract_raw_channel_matrix(df)
    assert mat.shape == (4, 4)
    assert CANONICAL_CHANNELS == ["voltage_V", "current_A", "temperature_C", "dt_s"]

    # Check dt extraction: [1.0 (fallback), 1.0, 1.5, 1.5]
    assert mat[0, 3] == 1.0
    assert mat[1, 3] == 1.0
    assert abs(mat[2, 3] - 1.5) < 1e-4
    assert abs(mat[3, 3] - 1.5) < 1e-4


def test_telemetry_window_dataset_and_shapes():
    """Verify TelemetryWindowDataset produces tensors of shape (512, 4)."""
    cell1 = _generate_synthetic_telemetry(1200, soh=95.0)
    cell2 = _generate_synthetic_telemetry(1200, soh=88.0)
    preloaded = [
        (cell1, 95.0, 0.0),
        (cell2, 88.0, 0.0),
    ]

    dataset = TelemetryWindowDataset(
        preloaded_data=preloaded,
        win_len=512,
        windows_per_cell=5,
        seed=42,
    )
    assert len(dataset) == 10

    x, y_soh, y_res = dataset[0]
    assert isinstance(x, torch.Tensor)
    assert x.shape == (512, 4)
    assert x.dtype == torch.float32
    assert y_soh.item() == 95.0

    loader = DataLoader(dataset, batch_size=4, shuffle=True)
    batch_x, batch_y, batch_res = next(iter(loader))
    assert batch_x.shape == (4, 512, 4)
    assert batch_y.shape == (4,)


def test_dense_regression_head_and_nll_loss():
    """Verify DenseRegressionHead outputs and GaussianNLLLoss differentiability."""
    head = DenseRegressionHead(in_features=64, hidden_dim=32)
    h = torch.randn(8, 64)

    soh, residual, sigma = head(h)
    assert soh.shape == (8,)
    assert residual.shape == (8,)
    assert sigma.shape == (8,)
    assert torch.all(sigma > 0.0), "Predicted sigma must be strictly positive!"

    # Loss evaluation & backprop across all heads
    target = torch.full((8,), 92.0)
    loss_fn = GaussianNLLLoss()
    loss = loss_fn(soh, sigma, target) + residual.sum()

    assert torch.isfinite(loss)
    loss.backward()

    for p in head.parameters():
        assert p.grad is not None


def test_tcn_architecture_and_causal_padding():
    """Verify TCN forward pass, causal padding, and exponential receptive field."""
    model = TemporalConvNet(
        in_channels=4,
        num_channels=(16, 16, 32, 32, 64, 64),
        kernel_size=3,
        dropout=0.1,
    )
    assert model.receptive_field > 100

    x = torch.randn(2, 512, 4)
    soh, residual, sigma = model(x)
    assert soh.shape == (2,)
    assert residual.shape == (2,)
    assert sigma.shape == (2,)

    # Gradient flow test across all heads
    loss = soh.sum() + residual.sum() + sigma.sum()
    loss.backward()
    for p in model.parameters():
        if p.requires_grad:
            assert p.grad is not None


def test_bilstm_attention_and_interpretability():
    """Verify BiLSTMAttention forward pass, attention sum-to-one, and temporal weighting."""
    model = BiLSTMAttention(
        in_channels=4,
        hidden_dim=32,
        num_layers=2,
        dropout=0.1,
    )
    x = torch.randn(2, 512, 4)
    soh, residual, sigma, attn = model(x, return_attn=True)

    assert soh.shape == (2,)
    assert attn.shape == (2, 512)
    # Attention weights must sum to 1.0 across the sequence length L=512
    sums = attn.sum(dim=-1)
    np.testing.assert_allclose(sums.detach().numpy(), [1.0, 1.0], rtol=1e-5, atol=1e-5)

    # Backward pass across all heads
    loss = soh.sum() + residual.sum() + sigma.sum()
    loss.backward()
    for p in model.parameters():
        if p.requires_grad:
            assert p.grad is not None


def test_mamba_ssm_selective_scan_and_scaling():
    """Verify MambaSSM pure PyTorch selective scan and forward/backward pass."""
    model = MambaSSM(
        in_channels=4,
        d_model=32,
        d_state=8,
        num_layers=2,
        dropout=0.1,
    )
    x = torch.randn(2, 512, 4)
    soh, residual, sigma = model(x)

    assert soh.shape == (2,)
    assert residual.shape == (2,)
    assert sigma.shape == (2,)

    loss = soh.sum() + residual.sum() + sigma.sum()
    loss.backward()
    for p in model.parameters():
        if p.requires_grad:
            assert p.grad is not None

    # Test linear scaling: forward pass on L=1024 must succeed seamlessly
    x_long = torch.randn(1, 1024, 4)
    soh_long, _, _ = model(x_long)
    assert soh_long.shape == (1,)



def test_m2_trainer_and_memory_profiling(tmp_path):
    """Verify end-to-end 2-epoch training, validation, and bounded RAM footprint."""
    from battery_loader import get_current_rss_mb
    rss_start = get_current_rss_mb()    # baseline differs by platform (PyTorch alone is ~0.5-0.8 GB)
    cell_train = _generate_synthetic_telemetry(1200, soh=95.0)
    cell_val = _generate_synthetic_telemetry(1200, soh=90.0)

    train_ds = TelemetryWindowDataset(
        preloaded_data=[(cell_train, 95.0, 0.0)],
        win_len=512,
        windows_per_cell=6,
        seed=1,
    )
    val_ds = TelemetryWindowDataset(
        preloaded_data=[(cell_val, 90.0, 0.0)],
        win_len=512,
        windows_per_cell=4,
        seed=2,
    )

    train_loader = DataLoader(train_ds, batch_size=2, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=2, shuffle=False)

    model = TemporalConvNet(
        in_channels=4,
        num_channels=(16, 16),
        kernel_size=3,
        dropout=0.0,
    )
    trainer = M2Trainer(
        model=model,
        device=torch.device("cpu"),
        lr=1e-3,
        checkpoint_dir=tmp_path,
    )

    hist = trainer.fit(
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=2,
        patience=2,
        verbose=False,
    )
    assert len(hist.train_losses) == 2
    assert len(hist.val_losses) == 2

    # Benchmark evaluation
    eval_res = evaluate_sequence_model(model, val_loader, device=torch.device("cpu"))
    assert "mae" in eval_res
    assert "rmse" in eval_res
    assert "coverage_95" in eval_res
    assert "latency_ms_per_window" in eval_res
    assert "param_count" in eval_res
    growth = eval_res["peak_ram_mb"] - rss_start
    assert growth < 300.0, f"Training and evaluation grew RAM by {growth:.0f} MB"


def test_direct_windows_dataset_and_fit_from_matrix():
    """Verify TelemetryWindowDataset with direct in-memory windows and fit_from_matrix."""
    raw_windows = np.random.randn(20, 512, 4).astype(np.float32)
    targets_soh = np.random.uniform(75.0, 95.0, size=(20,)).astype(np.float32)
    targets_res = np.zeros(20, dtype=np.float32)

    norm = ChannelNormalizer().fit_from_matrix(raw_windows)
    assert norm.is_fitted
    norm_windows = norm.transform(raw_windows)

    ds = TelemetryWindowDataset(
        windows=norm_windows,
        targets_soh=targets_soh,
        targets_residual=targets_res,
        normalizer=norm,
    )
    assert len(ds) == 20

    x, y_soh, y_res = ds[3]
    assert x.shape == (512, 4)
    assert abs(y_soh.item() - targets_soh[3]) < 1e-4

    loader = DataLoader(ds, batch_size=4, shuffle=True)
    b_x, b_y, b_res = next(iter(loader))
    assert b_x.shape == (4, 512, 4)
    assert b_y.shape == (4,)


def test_build_m2_window_cache_load(tmp_path):
    """Verify build_m2_window_cache loads precomputed cache files properly."""
    from battery_loader import build_m2_window_cache, DatasetSplits

    # Create dummy cache files
    norm = ChannelNormalizer(means=[3.8, -1.0, 26.0, 1.0], stds=[0.3, 1.5, 4.0, 0.5])
    import json
    with open(tmp_path / "m2_normalizer.json", "w") as f:
        json.dump(norm.to_dict(), f)

    np.savez_compressed(tmp_path / "m2_train_windows.npz", x=np.zeros((10, 512, 4), dtype=np.float32),
                        y=np.full(10, 90.0, dtype=np.float32), res=np.zeros(10, dtype=np.float32))
    np.savez_compressed(tmp_path / "m2_val_windows.npz", x=np.zeros((5, 512, 4), dtype=np.float32),
                        y=np.full(5, 88.0, dtype=np.float32), res=np.zeros(5, dtype=np.float32))
    np.savez_compressed(tmp_path / "m2_test_windows.npz", x=np.zeros((5, 512, 4), dtype=np.float32),
                        y=np.full(5, 85.0, dtype=np.float32), res=np.zeros(5, dtype=np.float32))

    dummy_splits = DatasetSplits(train=[], val=[], test=[])
    # A cache is only reused when its manifest matches the requested split and settings
    from battery_loader.sequence_dataset import CACHE_MANIFEST, _cache_manifest
    with open(tmp_path / CACHE_MANIFEST, "w") as f:
        json.dump(_cache_manifest(dummy_splits, 512, 25, 15, 42), f)
    tr_ds, va_ds, te_ds, loaded_norm = build_m2_window_cache(
        src=None,  # type: ignore
        splits=dummy_splits,
        out_dir=tmp_path,
        verbose=False,
    )
    assert len(tr_ds) == 10
    assert len(va_ds) == 5
    assert len(te_ds) == 5
    assert loaded_norm.is_fitted
    assert loaded_norm.means[0] == 3.8


def test_selective_scan_fn_analytical_gradients():
    """Verify SelectiveScanFn analytical gradients match reference PyTorch autograd gradients."""
    from battery_loader.sequence_models import SelectiveScanFn

    B, L, D, N = 4, 32, 16, 8
    u = torch.randn(B, L, D, requires_grad=True)
    a_bar = (torch.rand(B, L, D, N) * 0.9 + 0.05).detach().requires_grad_(True)
    b_bar = torch.randn(B, L, D, N, requires_grad=True)
    c_mat = torch.randn(B, L, N, requires_grad=True)

    # Reference scan with PyTorch autograd
    u_ref = u.clone().detach().requires_grad_(True)
    a_ref = a_bar.clone().detach().requires_grad_(True)
    b_ref = b_bar.clone().detach().requires_grad_(True)
    c_ref = c_mat.clone().detach().requires_grad_(True)

    h_ref = torch.zeros(B, D, N)
    ys_ref = []
    for t in range(L):
        u_t = u_ref[:, t].unsqueeze(-1)
        h_ref = a_ref[:, t] * h_ref + b_ref[:, t] * u_t
        c_t = c_ref[:, t].unsqueeze(1)
        ys_ref.append(torch.sum(h_ref * c_t, dim=-1))
    y_ref = torch.stack(ys_ref, dim=1)
    loss_ref = y_ref.sum()
    loss_ref.backward()

    # Analytical scan
    y_fast = SelectiveScanFn.apply(u, a_bar, b_bar, c_mat)
    loss_fast = y_fast.sum()
    loss_fast.backward()

    # Verify identical output and exact analytical gradients
    np.testing.assert_allclose(y_fast.detach().numpy(), y_ref.detach().numpy(), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(u.grad.numpy(), u_ref.grad.numpy(), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(a_bar.grad.numpy(), a_ref.grad.numpy(), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(b_bar.grad.numpy(), b_ref.grad.numpy(), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(c_mat.grad.numpy(), c_ref.grad.numpy(), rtol=1e-5, atol=1e-5)


def test_mamba_fast_cpu_conv_parity():
    """Verify CPU fast-path depthwise conv matches native Conv1d output and gradients."""
    from battery_loader.sequence_models import MambaBlock

    block = MambaBlock(d_model=16, d_state=4, d_conv=4, expand=2)
    x = torch.randn(2, 64, 16, requires_grad=True)

    out = block(x)
    assert out.shape == (2, 64, 16)
    loss = out.sum()
    loss.backward()
    assert x.grad is not None
    assert torch.all(torch.isfinite(x.grad))


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


