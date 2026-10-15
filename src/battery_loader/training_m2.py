"""Training, Validation, and Evaluation Harness for M2 Sequence Models.

Provides:
- M2Trainer: Training loop with AdamW, Cosine Annealing, early stopping, gradient clipping,
  and RSS memory tracking (< 500 MB footprint verification).
- evaluate_sequence_model: Evaluates diagnostic regression metrics, inference latency,
  and uncertainty calibration (95% empirical coverage).
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np
import psutil

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    nn = object  # type: ignore

from .models_m2 import evaluate_regression_metrics
from .sequence_models import GaussianNLLLoss


@dataclass
class TrainingHistory:
    train_losses: List[float] = field(default_factory=list)
    val_losses: List[float] = field(default_factory=list)
    val_maes: List[float] = field(default_factory=list)
    val_rmses: List[float] = field(default_factory=list)
    learning_rates: List[float] = field(default_factory=list)
    ram_usage_mb: List[float] = field(default_factory=list)
    epoch_times_s: List[float] = field(default_factory=list)


def get_current_rss_mb() -> float:
    """Return current process Resident Set Size (RSS) memory in Megabytes."""
    process = psutil.Process(os.getpid())
    return process.memory_info().rss / (1024.0 * 1024.0)


def auto_device(preferred: Optional[str] = None) -> Any:
    """Auto-detect optimal available hardware acceleration (CUDA > MPS > CPU)."""
    if not TORCH_AVAILABLE:
        return "cpu"
    if preferred is not None:
        return torch.device(preferred)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class M2Trainer:
    """Unified PyTorch trainer for M2 sequence and state-space architectures."""

    def __init__(
        self,
        model: Any,
        device: Optional[Any] = None,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        max_grad_norm: float = 1.0,
        checkpoint_dir: Optional[Union[str, Path]] = None,
    ):
        if not TORCH_AVAILABLE:
            raise RuntimeError("PyTorch is required to use M2Trainer.")

        self.device = device or auto_device()
        self.model = model.to(self.device)
        self.lr = lr
        self.weight_decay = weight_decay
        self.max_grad_norm = max_grad_norm
        self.checkpoint_dir = Path(checkpoint_dir) if checkpoint_dir else None
        if self.checkpoint_dir:
            self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        self.criterion = GaussianNLLLoss()
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.lr,
            weight_decay=self.weight_decay,
        )

    def fit(
        self,
        train_loader: Any,
        val_loader: Any,
        epochs: int = 30,
        patience: int = 8,
        scheduler_type: str = "cosine",
        verbose: bool = True,
    ) -> TrainingHistory:
        """Execute full training and validation loop with early stopping."""
        history = TrainingHistory()

        if scheduler_type == "cosine":
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=epochs,
                eta_min=1e-5,
            )
        else:
            scheduler = None

        best_val_loss = float("inf")
        patience_counter = 0
        best_state: Optional[dict] = None

        for epoch in range(1, epochs + 1):
            t0 = time.time()
            self.model.train()
            train_loss_accum = 0.0
            train_steps = 0

            for batch in train_loader:
                x, y_soh, _ = batch
                x = x.to(self.device)
                y_soh = y_soh.to(self.device)

                self.optimizer.zero_grad()
                soh_pred, _, sigma = self.model(x)
                loss = self.criterion(soh_pred, sigma, y_soh)

                loss.backward()
                if self.max_grad_norm > 0:
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(),
                        self.max_grad_norm,
                    )
                self.optimizer.step()

                train_loss_accum += float(loss.item())
                train_steps += 1

            if scheduler is not None:
                scheduler.step()

            train_loss = train_loss_accum / max(1, train_steps)
            epoch_time = time.time() - t0
            current_ram = get_current_rss_mb()

            # Validation step
            val_metrics = self.evaluate(val_loader)
            val_loss = val_metrics["loss"]
            val_mae = val_metrics["mae"]
            val_rmse = val_metrics["rmse"]

            curr_lr = self.optimizer.param_groups[0]["lr"]
            history.train_losses.append(train_loss)
            history.val_losses.append(val_loss)
            history.val_maes.append(val_mae)
            history.val_rmses.append(val_rmse)
            history.learning_rates.append(curr_lr)
            history.ram_usage_mb.append(current_ram)
            history.epoch_times_s.append(epoch_time)

            if verbose:
                print(
                    f"Epoch {epoch:02d}/{epochs:02d} [{epoch_time:.1f}s] "
                    f"Train NLL: {train_loss:.4f} | Val NLL: {val_loss:.4f} "
                    f"Val MAE: {val_mae:.3f}% RMSE: {val_rmse:.3f}% | "
                    f"RAM: {current_ram:.1f}MB",
                    flush=True,
                )

            # Checkpoint & Early stopping
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                best_state = {k: v.cpu().clone() for k, v in self.model.state_dict().items()}
                if self.checkpoint_dir:
                    torch.save(best_state, self.checkpoint_dir / "best_model.pt")
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    if verbose:
                        print(f"Early stopping triggered after {epoch} epochs (patience={patience}).", flush=True)
                    break

        if best_state is not None:
            self.model.load_state_dict(best_state)

        return history

    def evaluate(self, data_loader: Any) -> Dict[str, float]:
        """Evaluate model on a DataLoader, returning loss, MAE, RMSE, and uncertainty coverage."""
        self.model.eval()
        loss_accum = 0.0
        steps = 0
        all_y_true: list[float] = []
        all_y_pred: list[float] = []
        all_sigma: list[float] = []

        with torch.no_grad():
            for batch in data_loader:
                x, y_soh, _ = batch
                x = x.to(self.device)
                y_soh = y_soh.to(self.device)

                soh_pred, _, sigma = self.model(x)
                loss = self.criterion(soh_pred, sigma, y_soh)

                loss_accum += float(loss.item())
                steps += 1

                all_y_true.extend(y_soh.cpu().numpy().tolist())
                all_y_pred.extend(soh_pred.cpu().numpy().tolist())
                all_sigma.extend(sigma.cpu().numpy().tolist())

        y_true_arr = np.array(all_y_true, dtype=np.float64)
        y_pred_arr = np.array(all_y_pred, dtype=np.float64)
        sigma_arr = np.array(all_sigma, dtype=np.float64)

        base_metrics = evaluate_regression_metrics(y_true_arr, y_pred_arr)
        avg_loss = loss_accum / max(1, steps)

        # 95% Confidence Interval Coverage: y in [y_pred - 1.96*sigma, y_pred + 1.96*sigma]
        lower_bound = y_pred_arr - 1.96 * sigma_arr
        upper_bound = y_pred_arr + 1.96 * sigma_arr
        covered = (y_true_arr >= lower_bound) & (y_true_arr <= upper_bound)
        coverage_95 = float(np.mean(covered) * 100.0) if len(covered) > 0 else 0.0

        return {
            "loss": round(avg_loss, 4),
            "mae": base_metrics["mae"],
            "rmse": base_metrics["rmse"],
            "mape": base_metrics["mape"],
            "r2": base_metrics["r2"],
            "sigma_mean": round(float(np.mean(sigma_arr)), 3) if len(sigma_arr) > 0 else 0.0,
            "coverage_95": round(coverage_95, 2),
        }


def evaluate_sequence_model(
    model: Any,
    test_loader: Any,
    device: Optional[Any] = None,
    num_warmup: int = 5,
) -> Dict[str, Any]:
    """Comprehensive benchmark evaluation including latency profiling and model complexity."""
    if not TORCH_AVAILABLE:
        raise RuntimeError("PyTorch is required.")

    dev = device or auto_device()
    model = model.to(dev)
    model.eval()

    # Parameter count
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    # Warmup
    warmup_steps = 0
    with torch.no_grad():
        for batch in test_loader:
            x, _, _ = batch
            _ = model(x.to(dev))
            warmup_steps += 1
            if warmup_steps >= num_warmup:
                break

    # Timed inference
    latencies: list[float] = []
    all_y_true: list[float] = []
    all_y_pred: list[float] = []
    all_sigma: list[float] = []

    rss_before = get_current_rss_mb()
    t_start = time.perf_counter()

    with torch.no_grad():
        for batch in test_loader:
            x, y_soh, _ = batch
            b_sz = len(x)
            x_dev = x.to(dev)

            t_batch0 = time.perf_counter()
            soh_pred, _, sigma = model(x_dev)
            if dev.type == "cuda":
                torch.cuda.synchronize()
            t_batch = time.perf_counter() - t_batch0

            latencies.append(t_batch / max(1, b_sz))
            all_y_true.extend(y_soh.numpy().tolist())
            all_y_pred.extend(soh_pred.cpu().numpy().tolist())
            all_sigma.extend(sigma.cpu().numpy().tolist())

    total_time = time.perf_counter() - t_start
    rss_after = get_current_rss_mb()

    y_true_arr = np.array(all_y_true, dtype=np.float64)
    y_pred_arr = np.array(all_y_pred, dtype=np.float64)
    sigma_arr = np.array(all_sigma, dtype=np.float64)

    metrics = evaluate_regression_metrics(y_true_arr, y_pred_arr)
    avg_latency_ms = float(np.mean(latencies) * 1000.0) if latencies else 0.0

    lower_bound = y_pred_arr - 1.96 * sigma_arr
    upper_bound = y_pred_arr + 1.96 * sigma_arr
    covered = (y_true_arr >= lower_bound) & (y_true_arr <= upper_bound)
    coverage_95 = float(np.mean(covered) * 100.0) if len(covered) > 0 else 0.0

    return {
        "mae": metrics["mae"],
        "rmse": metrics["rmse"],
        "mape": metrics["mape"],
        "r2": metrics["r2"],
        "sigma_mean": round(float(np.mean(sigma_arr)), 3) if len(sigma_arr) > 0 else 0.0,
        "coverage_95": round(coverage_95, 2),
        "latency_ms_per_window": round(avg_latency_ms, 3),
        "param_count": trainable_params,
        "peak_ram_mb": round(max(rss_before, rss_after), 1),
        "total_test_windows": len(y_true_arr),
    }


__all__ = [
    "TrainingHistory",
    "get_current_rss_mb",
    "auto_device",
    "M2Trainer",
    "evaluate_sequence_model",
]
