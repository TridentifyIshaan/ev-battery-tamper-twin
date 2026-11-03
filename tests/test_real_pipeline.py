"""Physics twin (M1), detection (M3) and SOH-from-curves (M2) on stand-in cells (no corpus needed)."""
import numpy as np
import pandas as pd
import pytest

from battery_loader.bundle import extract_frame, load_bundle, write_bundle
from battery_loader.detect import (
    ARX, ATTACKS, ONSET, ONSET_MODES, apply_attack, evaluate_cell, evaluate_cell_blind, history_reference,
    multicycle_scores, onset_for, roc_auc, sequence_scores, threshold_at_fpr, twin_score_blind,
)
from battery_loader.soh_curves import (
    bootstrap_ci, choose_band, curve_features, drop_constant, label_cycles, regression_metrics,
)
from battery_loader.standin import standin_corpus
from battery_loader.twin import cell_cycles, fit_twin


@pytest.fixture(scope="module")
def bundle(tmp_path_factory):
    frames, splits = standin_corpus(cells_per_dataset=3, n_cycles=24)
    results = [extract_frame(df, name, name.split("/")[0], next(s for s, cs in splits.items() if name in cs))
               for name, df in frames.items()]
    out = tmp_path_factory.mktemp("bundle")
    write_bundle(results, splits, out)
    return load_bundle(out)


@pytest.fixture(scope="module")
def hust_cycles(bundle):
    cell = sorted(c for c in bundle.streams["cell"].unique() if c.startswith("HUST/"))[0]
    return cell, cell_cycles(bundle.streams, cell)


# ---------------------------------------------------------------- twin (M1)
def test_twin_tracks_a_clean_cycle(hust_cycles):
    _, cyc = hust_cycles
    ks = sorted(cyc)
    tw = fit_twin([cyc[ks[0]][:3], cyc[ks[1]][:3]])
    t, v, i, _ = cyc[ks[2]]
    r = tw.residual_mV(t, v, i, align_rows=slice(0, int(ONSET * len(t))))
    assert tw.fit_rmse_mV < 50
    assert np.median(np.abs(r)) < 50                       # open-loop prediction from current alone


def test_twin_residual_shifts_under_voltage_bias(hust_cycles):
    _, cyc = hust_cycles
    ks = sorted(cyc)
    tw = fit_twin([cyc[ks[0]][:3], cyc[ks[1]][:3]])
    t, v, i, _ = cyc[ks[2]]
    onset = int(ONSET * len(t))
    va, ia = apply_attack(v, i, "voltage_bias_mV", 50, onset, r0=0.02)
    r_clean = tw.residual_mV(t, v, i, align_rows=slice(0, onset))
    r_att = tw.residual_mV(t, va, ia, align_rows=slice(0, onset))
    np.testing.assert_allclose(r_att[:onset], r_clean[:onset])          # nothing changes before onset
    assert np.median(r_att[onset:] - r_clean[onset:]) == pytest.approx(50, abs=1)


# ---------------------------------------------------------------- attacks and scoring helpers (M3)
@pytest.mark.parametrize("family", list(ATTACKS))
def test_attacks_start_at_onset(family):
    v, i = np.linspace(4.1, 3.3, 200), np.full(200, -2.0)
    va, ia = apply_attack(v, i, family, ATTACKS[family][-1], 60, r0=0.02)
    np.testing.assert_array_equal(va[:60], v[:60])
    np.testing.assert_array_equal(ia[:60], i[:60])
    assert not (np.array_equal(va, v) and np.array_equal(ia, i))


def test_unknown_attack_is_rejected():
    with pytest.raises(ValueError):
        apply_attack(np.ones(10), np.ones(10), "temperature_bias", 1.0, 2, 0.02)


def test_roc_auc_and_threshold():
    assert roc_auc([0, 1, 2], [3, 4, 5]) == 1.0
    assert roc_auc([1, 1], [1, 1]) == 0.5                  # ties count half
    assert np.isnan(roc_auc([], [1.0]))
    clean = np.arange(100.0)
    thr = threshold_at_fpr(clean, 0.05)
    assert np.mean(clean > thr) == pytest.approx(0.05, abs=0.011)


def test_detector_separates_attacked_cycles(bundle, hust_cycles):
    cell, _ = hust_cycles
    rows = pd.DataFrame(evaluate_cell(bundle.streams, cell,
                                      attacks={"voltage_bias_mV": (50,), "current_gain_pct": (25,)},
                                      max_eval_cycles=6, ekf=True))
    assert {"twin", "arx", "ekf", "limits"} <= set(rows.columns)
    clean = rows.loc[rows.attack == "clean", "twin"]
    for att in ("voltage_bias_mV", "current_gain_pct"):
        assert roc_auc(clean, rows.loc[rows.attack == att, "twin"]) >= 0.9, att


def test_multicycle_scores_shape(bundle, hust_cycles):
    cell, _ = hust_cycles
    rows = pd.DataFrame(evaluate_cell(bundle.streams, cell, attacks={"voltage_bias_mV": (50,)},
                                      max_eval_cycles=6))
    mc = multicycle_scores(rows, rows[rows.attack == "clean"], n_cycles=3)
    assert list(mc.columns) == ["cell", "dataset", "attack", "magnitude", "start", "score"]
    n_eval = rows.loc[rows.attack == "clean", "cycle"].nunique()
    assert len(mc) == 2 * (n_eval - 3 + 1)
    assert mc.groupby("attack")["score"].mean()["voltage_bias_mV"] > mc.groupby("attack")["score"].mean()["clean"]
    empty = multicycle_scores(rows.iloc[:0], rows[rows.attack == "clean"])
    assert list(empty.columns) == list(mc.columns)


# ---------------------------------------------------------------- onset-free scoring (M3)
def test_onset_modes():
    rng = np.random.default_rng(0)
    assert onset_for("fixed30", 100, rng) == (30, False)
    assert onset_for("start", 100, rng) == (0, False)
    assert onset_for("earlier", 100, rng) == (0, True)
    starts = [onset_for("random", 100, rng)[0] for _ in range(200)]
    assert 0 <= min(starts) and max(starts) < 90 and len(set(starts)) > 20
    with pytest.raises(ValueError):
        onset_for("late", 100, rng)


def test_developed_drift_is_constant():
    v, i = np.linspace(4.1, 3.3, 200), np.full(200, -2.0)
    ramp, _ = apply_attack(v, i, "voltage_drift_mV", 100, 0, r0=0.02)
    done, _ = apply_attack(v, i, "voltage_drift_mV", 100, 0, r0=0.02, developed=True)
    assert (ramp - v)[0] == pytest.approx(0.0) and (ramp - v)[-1] == pytest.approx(0.1)
    np.testing.assert_allclose(done - v, 0.1)


def test_blind_twin_score_needs_no_clean_stretch(hust_cycles):
    _, cyc = hust_cycles
    ks = sorted(cyc)
    hist = [cyc[ks[0]][:3], cyc[ks[1]][:3]]
    tw, arx = fit_twin(hist), ARX.fit(hist)
    ref = history_reference(tw, arx, hist, ekf=False)
    t, v, i, _ = cyc[ks[2]]
    va, ia = apply_attack(v, i, "voltage_bias_mV", 50, 0, r0=0.02)    # attacked from the first sample
    assert twin_score_blind(tw, ref, t, va, ia) > twin_score_blind(tw, ref, t, v, i)


def test_blind_evaluation_rows(bundle, hust_cycles):
    cell, _ = hust_cycles
    rows = pd.DataFrame(evaluate_cell_blind(bundle.streams, cell,
                                            attacks={"voltage_bias_mV": (50,), "current_gain_pct": (25,)},
                                            max_eval_cycles=6, aligns=("none", "cycle")))
    assert {"twin_none", "twin_cycle", "ekf", "arx", "limits", "mode", "onset_frac"} <= set(rows.columns)
    n_eval = rows.loc[rows["mode"] == "clean", "cycle"].nunique()
    assert len(rows) == n_eval * (1 + len(ONSET_MODES) * 2)
    assert rows.loc[rows["mode"] == "start", "onset_frac"].eq(0).all()
    clean = rows.loc[rows["mode"] == "clean", "twin_none"]
    for mode in ONSET_MODES:
        att = rows.loc[(rows["mode"] == mode) & (rows.attack == "voltage_bias_mV"), "twin_none"]
        assert roc_auc(clean, att) >= 0.9, mode


def test_edge_knots_bend_near_the_ends(hust_cycles):
    _, cyc = hust_cycles
    ks = sorted(cyc)
    hist = [cyc[ks[0]][:3], cyc[ks[1]][:3]]
    plain, edged = fit_twin(hist), fit_twin(hist, edge_knots=4)
    assert len(edged.knots) == len(plain.knots) + 8
    steps = np.diff(edged.knots)
    assert steps[0] < steps[len(steps) // 2] and steps[-1] < steps[len(steps) // 2]   # denser at both ends
    t, v, i, _ = cyc[ks[2]]
    assert np.median(np.abs(edged.residual_mV(t, v, i))) < 50


def test_uneven_basis_matches_even_basis_on_even_knots():
    from battery_loader.twin import _assemble
    q = np.linspace(-0.1, 1.1, 50)
    even = np.linspace(0.0, 1.0, 6)
    a = _assemble(q, None, [], np.zeros(50), even, False)
    b = _assemble(q, None, [], np.zeros(50), np.r_[even[:-1], 1.0 + 1e-12], False)   # forces the uneven path
    np.testing.assert_allclose(a[:, :6], b[:, :6], atol=1e-9)
    np.testing.assert_allclose(a[:, :6].sum(axis=1), 1.0)


def test_edge_mask_drops_rows_near_voltage_extremes(bundle, hust_cycles):
    cell, _ = hust_cycles
    rows = pd.DataFrame(evaluate_cell_blind(bundle.streams, cell, attacks={"voltage_bias_mV": (50,)},
                                            modes=("start",), max_eval_cycles=4, ekf=False, edge_frac=0.1))
    clean = rows.loc[rows["mode"] == "clean", "twin_none"]
    assert roc_auc(clean, rows.loc[rows["mode"] == "start", "twin_none"]) >= 0.9


# ---------------------------------------------------------------- persistent attacks and the refit (M3)
def test_sequence_scores_strategies(hust_cycles):
    cell, cyc = hust_cycles
    clean = pd.DataFrame(sequence_scores(cyc, cell, start=4, gate_threshold=1e9))
    assert {"oracle", "naive", "gated", "anchor", "accepted"} <= set(clean.columns)
    assert not clean.attacked.any() and clean.accepted.all()
    np.testing.assert_allclose(clean.oracle, clean.naive)            # clean history: same twin
    np.testing.assert_allclose(clean.gated, clean.naive)             # everything accepted: same history


def test_naive_refit_learns_a_persistent_bias(hust_cycles):
    cell, cyc = hust_cycles
    rows = pd.DataFrame(sequence_scores(cyc, cell, "voltage_bias_mV", 50, start=4))
    late = rows[rows.since_start >= 2]                                 # history fully attacked
    assert (late.oracle > late.naive).mean() > 0.8                    # the naive refit absorbs the bias
    assert rows.loc[rows.position < 4, "attacked"].eq(False).all()


def test_gate_keeps_flagged_cycles_out_of_history(hust_cycles):
    cell, cyc = hust_cycles
    rows = pd.DataFrame(sequence_scores(cyc, cell, "voltage_bias_mV", 250, start=4, gate_threshold=0.0))
    assert not rows.loc[rows.attacked, "accepted"].any()


# ---------------------------------------------------------------- SOH from curves (M2)
def test_labels_drop_partial_discharges(bundle):
    full = label_cycles(bundle)
    every = label_cycles(bundle, full_discharge=False)
    assert len(full) <= len(every) and full["soh"].between(50, 110).all()
    # a cycle whose discharge curve stops early must not be labelled
    b2 = type(bundle)(bundle.cycles, bundle.chg, bundle.dis.copy(), bundle.streams, bundle.manifest)
    row = int(full["row"].iloc[0])
    depth = int(np.argmax(np.isfinite(b2.dis[row])))       # lowest grid voltage this discharge reached
    b2.dis[row, :depth + 5] = np.nan                       # now it stops 5 grid steps early
    assert row not in set(label_cycles(b2)["row"])


def test_partial_window_excludes_the_capacity(bundle):
    lab = label_cycles(bundle)
    tr = lab[(lab.split == "train") & (lab.dataset == "HUST")]
    band = choose_band(bundle, tr["row"].to_numpy())
    covered = np.isfinite(bundle.dis[tr["row"].to_numpy()]).mean(0) >= 0.9
    assert 0 < band.dis.sum() < covered.sum()             # trimmed inside the covered range
    X = curve_features(bundle, tr, band)
    assert X.shape[0] == len(tr) and np.isfinite(X).all()


def test_soh_model_learns_fade(bundle):
    from sklearn.linear_model import RidgeCV
    lab = label_cycles(bundle)
    lab = lab[lab.dataset == "HUST"]
    tr, te = lab[lab.split != "test"], lab[lab.split == "test"]
    band = choose_band(bundle, tr["row"].to_numpy())
    Xtr, Xte = drop_constant(curve_features(bundle, tr, band), curve_features(bundle, te, band))
    pred = RidgeCV(alphas=np.logspace(-3, 3, 7)).fit(Xtr, tr["soh"]).predict(Xte)
    m = regression_metrics(te["soh"].to_numpy(), pred)
    assert m["rmse"] < 3.0 and m["r2"] > 0.8


def test_regression_metrics_and_bootstrap():
    y = np.array([90.0, 80.0, 70.0, 60.0])
    m = regression_metrics(y, y + 1.0)
    assert m["rmse"] == pytest.approx(1.0) and m["mae"] == pytest.approx(1.0) and m["n"] == 4
    lo, hi = bootstrap_ci(y, y + np.array([1, 1, 3, 3.0]), np.array(["a", "a", "b", "b"]), n_boot=200)
    assert 1.0 <= lo <= hi <= 3.0


def test_ica_baseline_features(bundle):
    from battery_loader.soh_curves import ica_features
    lab = label_cycles(bundle)
    tr = lab[(lab.split == "train") & (lab.dataset == "HUST")]
    X = ica_features(bundle, tr, choose_band(bundle, tr["row"].to_numpy()))
    # peak height, peak position and charge moved per window, plus temperature
    assert X.shape[0] == len(tr) and X.shape[1] in (4, 7)
    assert np.isfinite(X).all()


def test_cnn_input_and_training(bundle):
    pytest.importorskip("torch")
    from battery_loader.soh_curves import curve_tensor, train_cnn
    lab = label_cycles(bundle)
    lab = lab[lab.dataset == "HUST"]
    tr, va = lab[lab.split == "train"], lab[lab.split == "val"]
    band = choose_band(bundle, tr["row"].to_numpy())
    Xtr, Xva = curve_tensor(bundle, tr, band, length=16), curve_tensor(bundle, va, band, length=16)
    n_windows = int(band.chg.sum() >= 3) + int(band.dis.sum() >= 3)
    assert Xtr.shape == (len(tr), 3 * n_windows, 16) and Xtr.dtype == np.float32
    predict, best_rmse = train_cnn(Xtr, tr["soh"].to_numpy(np.float32), Xva, va["soh"].to_numpy(np.float32),
                                   epochs=3, device="cpu")
    assert predict(Xva).shape == (len(va),) and np.isfinite(best_rmse)


# ---------------------------------------------------------------- additional baselines (comment 12)
def test_baselines_share_cases_with_the_twin(bundle, hust_cycles):
    from battery_loader.baselines import FEATURES, evaluate_cell_baselines
    cell, _ = hust_cycles
    kw = dict(attacks={"voltage_bias_mV": (50,), "current_offset_pct": (5,)}, modes=("start", "random"),
              max_eval_cycles=4)
    twin = pd.DataFrame(evaluate_cell_blind(bundle.streams, cell, ekf=True, **kw))
    base = pd.DataFrame(evaluate_cell_baselines(bundle.streams, cell, ekf_grid={"d": (1e-3, 1.0)},
                                                bias_grid={"d": (1e-3, 1.0)}, **kw))
    keys = ["cycle", "mode", "attack", "magnitude", "onset_frac"]
    m = twin.merge(base, on=keys, how="outer", indicator=True)
    assert (m["_merge"] == "both").all()                               # same cycles, attacks and onsets
    np.testing.assert_allclose(m["ekf"], m["ekf_d"])                   # default grid point = original EKF
    assert set(FEATURES) <= set(base.columns)
    assert np.isfinite(base[["ekf_bias_d", "soc_check"]]).all().all()


def test_soc_check_flags_a_current_offset(hust_cycles):
    from battery_loader.baselines import ChargeLookup, soc_reference
    _, cyc = hust_cycles
    ks = sorted(cyc)
    hist = [cyc[ks[0]][:3], cyc[ks[1]][:3]]
    sign = fit_twin(hist).dis_sign
    look, (med, mad) = ChargeLookup(hist, sign), soc_reference(hist, sign)
    t, v, i, _ = cyc[ks[2]]
    _, ia = apply_attack(v, i, "current_offset_pct", 5, 0, r0=0.02)
    clean = np.median(np.abs(look.disagreement(t, v, i) - med)) / mad
    attacked = np.median(np.abs(look.disagreement(t, v, ia) - med)) / mad
    assert attacked > clean


def test_isolation_forest_scores_by_dataset():
    from battery_loader.baselines import FEATURES, fit_isolation_forest, isolation_scores
    rng = np.random.default_rng(0)
    clean = pd.DataFrame(rng.normal(size=(200, len(FEATURES))), columns=FEATURES).assign(dataset="HUST")
    models = fit_isolation_forest(clean)
    odd = clean.iloc[:5].copy()
    odd[FEATURES] = 8.0
    s_clean, s_odd = isolation_scores(models, clean), isolation_scores(models, odd)
    assert s_odd.min() > np.median(s_clean)
    assert np.isnan(isolation_scores(models, odd.assign(dataset="XJTU"))).all()


def test_stream_curves_follow_the_current(hust_cycles):
    from battery_loader.bundle import V_GRID
    from battery_loader.soh_curves import CurveBand, features_from_curves, stream_curves
    _, cyc = hust_cycles
    ks = sorted(cyc)
    t, v, i, _ = cyc[ks[2]]
    sign = fit_twin([cyc[ks[0]][:3], cyc[ks[1]][:3]]).dis_sign
    grid = V_GRID["LFP"]
    chg, dis, i_chg, i_dis = stream_curves(t, v, i, sign, grid)
    assert np.isfinite(chg).sum() > 3 and np.isfinite(dis).sum() > 3 and i_chg > 0 and i_dis > 0
    chg2, dis2, i_chg2, _ = stream_curves(t, v, 1.1 * i, sign, grid)     # 10 % current gain
    both = np.isfinite(chg) & np.isfinite(chg2)
    np.testing.assert_allclose(chg2[both], 1.1 * chg[both], rtol=1e-4, atol=1e-6)
    assert i_chg2 == pytest.approx(1.1 * i_chg)
    band = CurveBand(np.isfinite(chg), np.isfinite(dis))
    X = features_from_curves(chg[None], dis[None], np.array([[25.0, i_chg, i_dis]]), band)
    assert X.shape == (1, 2 * (band.chg.sum() - 1) + 2 * (band.dis.sum() - 1) + 3)
