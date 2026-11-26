"""Diagnosis features and voltage repair without a known attack onset.

The known-onset versions (``detect.twin_features`` and Notebook 16) compare the residual
after the true onset with the residual before it. A deployed BMS knows neither the onset
nor which samples are clean, so here:

* :func:`blind_features` describes the whole received cycle's twin residual against the
  residual of the history cycles the twin was fitted on (inputs to the M5 classifier);
* :func:`localize_onset` estimates where in the cycle the residual left its history level
  (a one-change-point fit on 20-sample blocks of the standardised residual);
* :func:`repair_voltage` replaces the voltage from the estimated onset on by the twin's
  prediction from the received current, at the residual level of the stretch before it.

:func:`case_hook` packs all three for ``fused.evaluate_cell_fused(case_hook=...)``.
"""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np

VOLTAGE_FAMILIES = ("voltage_bias_mV", "voltage_drift_mV", "voltage_freeze", "replay_v")


def _corr(x: np.ndarray, y: np.ndarray) -> float:
    return float(np.corrcoef(x, y)[0, 1]) if len(x) > 2 and np.std(x) > 0 and np.std(y) > 0 else 0.0


def _slope_per_min(t: np.ndarray, r: np.ndarray) -> float:
    tm = (t - t[0]) / 60.0
    return float(np.polyfit(tm, r, 1)[0]) if len(r) > 3 and np.ptp(tm) > 0 else 0.0


def _flat_share(v: np.ndarray) -> float:
    d = np.abs(np.diff(v))
    return float(np.mean(d < 1e-6)) if len(d) else 0.0


def blind_features(tw, hist, t, vv, ii) -> Dict[str, float]:
    """Signature of the received cycle's twin residual relative to its history cycles."""
    r = tw.residual_mV(t, vv, ii)
    rh = [tw.residual_mV(th, vh, ih) for th, vh, ih in hist]
    rh_all = np.concatenate(rh)
    mu, sd = float(np.mean(rh_all)), max(float(np.std(rh_all)), 1e-3)
    h = len(r) // 2
    dt = np.clip(np.diff(t, prepend=t[0]), 0, None)
    q = np.cumsum(np.abs(ii) * dt) / 3600.0
    v_sd_hist = np.mean([np.std(vh) for _, vh, _ in hist])
    hist_slope = float(np.mean([_slope_per_min(th, x) for (th, _, _), x in zip(hist, rh)]))
    i_sd_hist = np.mean([np.std(ih) for _, _, ih in hist])
    return {
        "bf_shift_mV": float(np.mean(r) - mu),
        "bf_shift_z": float((np.mean(r) - mu) / sd),
        "bf_half_change_mV": float(np.mean(r[h:]) - np.mean(r[:h])),
        "bf_slope_mV_per_min": _slope_per_min(t, r) - hist_slope,
        "bf_std_ratio": float(np.std(r) / sd),
        "bf_corr_current": _corr(r, ii),
        "bf_corr_charge": _corr(r, q),
        "bf_v_std_ratio": float(np.std(vv) / max(v_sd_hist, 1e-6)),
        "bf_i_std_ratio": float(np.std(ii) / max(i_sd_hist, 1e-6)),
        "bf_flat_delta": _flat_share(vv) - float(np.mean([_flat_share(vh) for _, vh, _ in hist])),
        "bf_abs_max_z": float(np.max(np.abs(r - mu)) / sd),
        "bf_fit_rmse_mV": float(tw.fit_rmse_mV),
    }


def localize_onset(z: np.ndarray, block: int = 20) -> int:
    """Index where the standardised residual ``z`` leaves its reference level (0 = from the start).

    On block medians, the change point s maximises |mean after s| * sqrt(n - s) minus
    |mean before s| * sqrt(s): the stretch before s should look like the history, the stretch
    after it should not."""
    nb = max(1, len(z) // block)
    edges = np.linspace(0, len(z), nb + 1).round().astype(int)
    zb = np.array([np.median(z[a:b_]) for a, b_ in zip(edges[:-1], edges[1:]) if b_ > a])
    if len(zb) < 2:
        return 0
    cs = np.concatenate([[0.0], np.cumsum(zb)])
    n = len(zb)
    s = np.arange(n)
    after = np.abs((cs[n] - cs[s]) / (n - s)) * np.sqrt(n - s)
    before = np.where(s > 0, np.abs(cs[s] / np.maximum(s, 1)) * np.sqrt(s), 0.0)
    return int(edges[int(np.argmax(after - before))])


REPAIR_KINDS = ("predict", "debias", "detrend")


def repair_voltage(tw, ref, t, vv, ii, kind: str = "predict") -> Tuple[np.ndarray, int]:
    """Repair the voltage from the estimated onset on.

    * ``predict``: replace it by the twin prediction (for a freeze or a replay, whose
      samples carry no information about the cell);
    * ``debias``: keep the measured samples and remove the residual's shift from its clean
      level (for a constant bias; keeps the measured dynamics, so the twin's open-loop
      error does not enter);
    * ``detrend``: remove a straight line in time fitted to that shift (for a drift)."""
    r = tw.residual_mV(t, vv, ii)
    z = (r - ref.twin_med) / ref.twin_mad
    s = localize_onset(z)
    pred = vv - r / 1000.0                                   # twin prediction from the received current
    out = vv.astype(float).copy()
    # level of the residual over the stretch judged clean (a median, so a late onset estimate that lets a
    # few attacked samples in does not carry the attack into the repair); the history level if there is none
    offset = float(np.median(r[:s])) / 1000.0 if s >= 20 else ref.twin_med / 1000.0
    if kind == "predict":
        out[s:] = pred[s:] + offset
    elif kind == "debias":
        out[s:] = vv[s:] - (float(np.median(r[s:])) / 1000.0 - offset)
    elif kind == "detrend":
        dev = r[s:] / 1000.0 - offset
        tt = t[s:] - t[s]
        fit = len(tt) > 3 and np.ptp(tt) > 0
        line = np.polyval(np.polyfit(tt, dev, 1), tt) if fit else np.full(len(tt), np.median(dev))
        out[s:] = vv[s:] - line
    else:
        raise ValueError(kind)
    return out, s


def case_hook(ctx: dict) -> dict:
    """Blind diagnosis features for every case; onset localisation and repair for voltage attacks."""
    t, v, vv, ii = ctx["t"], ctx["v"], ctx["vv"], ctx["ii"]
    out = blind_features(ctx["tw"], ctx["hist"], t, vv, ii)
    fam = ctx["family"]
    if fam in VOLTAGE_FAMILIES and ctx["mode"] != "clean":
        reps = {k: repair_voltage(ctx["tw"], ctx["ref"], t, vv, ii, k) for k in REPAIR_KINDS}
        rep, s = reps["predict"]
        n = len(t)
        true_on = 0 if ctx["onset_frac"] is None or fam == "replay_v" else int(round(ctx["onset_frac"] * n))
        span = slice(true_on, n)
        def err(x):
            return float(np.sqrt(np.mean((x[span] - v[span]) ** 2)) * 1000.0)
        hold = vv.astype(float).copy()
        hold[s:] = vv[s - 1] if s > 0 else vv[0]
        out.update({"onset_est_frac": s / n, "onset_err_frac": abs(s - true_on) / n,
                    "rmse_received_mV": err(vv), "rmse_repaired_mV": err(rep), "rmse_hold_mV": err(hold),
                    **{f"rmse_{k}_mV": err(reps[k][0]) for k in REPAIR_KINDS}})
    return out


__all__ = ["VOLTAGE_FAMILIES", "REPAIR_KINDS", "blind_features", "localize_onset", "repair_voltage", "case_hook"]
