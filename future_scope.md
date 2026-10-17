# Future Scope

**EV-Battery-Framework** · 17 October 2026

This document lists what remains open after the real-data framework (Notebooks 12–16). The completed method and every measured result are in [README Section 0](README.md#0-real-data-framework-final-results). Each item below states the measured gap, why it is open, and how it could be closed.

---

## 1. Physics twin on XJTU

**Measured gap.** On XJTU test cells the per-cell twin is near chance for small attacks (AUC 0.44–0.64 for voltage biases up to 25 mV and current errors up to 10 %). Only the voltage-limit check detects biases of 25 mV and more (AUC 0.89–0.96). On HUST the same twin reaches AUC 0.84–1.00.

**Why.** XJTU cycles charge to 4.2 V, hold at constant voltage, then discharge to a sharp end-of-discharge collapse. The linear twin (voltage-vs-charge curve plus ohmic and RC terms) misses the collapse and the constant-voltage phase by up to 600 mV, which masks small attacks. Excluding the voltage extremes from the test was tried on validation and raised mean AUC only from 0.58 to 0.61, so it was not adopted.

**How.** A non-linear OCV term near the cut-off voltages, a separate model for the constant-voltage phase, or a twin that switches between charge, hold and discharge regimes.

## 2. Cross-dataset generalisation

**Measured gap.** SOH models trained on one dataset and tested on another of the same chemistry give RMSE 10–29 % (Stanford → HUST 10.0 %, HUST → Stanford 14.7 %, XJTU → Farasis 15.6 %, Farasis → XJTU 28.8 %), against 0.7–1.4 % within a dataset.

**Why.** Different laboratories use different charge protocols and rates, which change the shape of the charge/discharge curves the model reads.

**How.** Protocol-normalised features (for example curves at matched C-rate or relaxed-voltage segments), domain adaptation, or a small amount of labelled data from the target protocol for fine-tuning.

## 3. Farasis

**Measured gap.** Test RMSE 3.42 % (95 % CI 0.83–7.78 %), R² 0.67, against 0.7–1.4 % for the other datasets. Farasis is also excluded from detection and repair (see item 4).

**Why.** Farasis records neither capacity nor time. Cycles are segmented from current alone and capacity is integrated assuming one sample per second, so some labels come from partial cycles.

**How.** The original cycle annotations from the data provider, or a per-cell completeness test (a full voltage swing between the charge and discharge cut-offs), designed and validated on training cells only.

## 4. Datasets without a clock

**Measured gap.** Detection (M3), diagnosis (M4/M5) and repair (M6) are evaluated on HUST and XJTU only (plus Tier C for false alarms).

**Why.** Stanford's files are resampled onto a voltage grid and carry no timestamps; Farasis has no time column or sampling rate. A time-domain twin cannot be fitted without a real clock.

**How.** Use the raw (non-interpolated) Stanford recordings if they can be obtained; for Farasis, the acquisition sampling rate from the data provider.

## 5. Detection protocol assumptions

* **Trusted start of each cycle.** Attacks are injected from 30 % of a cycle onward, and the first 30 % aligns the twin's starting state of charge. Attacks already present at the start of a cycle were not tested; anchoring the twin to a trusted earlier cycle (or to full charge) would remove this assumption.
* **Multi-cycle runs.** The bundle stores 25 cycles spread across each cell's life, so multi-cycle detection accumulates evidence over cycles that are not back-to-back. Re-exporting consecutive cycles would test the realistic case of an attack persisting over the next few charges.
* **Attack set.** Six attack families (voltage bias and drift, current gain and offset, frozen voltage, a coordinated current-plus-voltage attack) at fixed magnitudes. Adaptive attackers who know the twin, and temperature-sensor attacks, are not covered.

## 6. Single-cycle detection of small attacks

**Measured gap.** On HUST, 25 mV biases and 5 % current-gain errors have AUC ≥ 0.96 but are caught in only 22–38 % of single cycles at 1 % false alarms. Over five cycles this rises to 76–86 %.

**How.** Tighter twin residuals (more training cycles per cell, temperature-dependent resistance) would lower the single-cycle threshold; the multi-cycle detector already closes most of the gap for persistent attacks.

## 7. Wider literature comparison

**Current baselines.** SOH: incremental-capacity (ICA) peak features with ridge regression, and a 1D CNN on the same curves. Detection: an EKF χ² detector with the same twin as its measurement model, ARX innovations, and voltage limits.

**How.** Re-implement specific published SOH architectures (for example LSTM- or transformer-based estimators on partial charging curves) and published model-based detectors on the same cell split, so results can be compared line by line.

## 8. Test-set size

XJTU has 4 test cells and Farasis 6, so their confidence intervals are wide (reported in README Section 0). More cells from the same protocols, or repeated cell-level cross-validation, would tighten them.

## 9. Pack-level validation

Every dataset in the corpus records single cells. The pack-level checks (cell voltages summing to the pack voltage, one shared current sensor) exist only as a simulation (`notebooks/redundant/11_p1_pack_invariants_and_lfp.ipynb`). Real pack recordings with per-cell voltages would be needed to validate them.

## 10. Test-set use (for the record)

The test cells were scored once with the first version of Notebooks 13–15, then re-scored after a strengthening pass whose changes were all decided on training and validation cells: the full-discharge label rule, SOH and detection baselines, repeated seeds, multi-cycle detection, class balancing for M4/M5, and learned physical rules for the two-view check. Earlier test numbers are reported alongside the final ones in README Section 0.
