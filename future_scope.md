# Future Scope

**EV-Battery-Framework** · 17 October 2026

This document lists the open items that can be carried out with the data already available (the Kaggle corpus and the Notebook 12 bundle), without new hardware or new data from providers. The completed method and every measured result are in [README Section 0](README.md#0-real-data-framework-final-results). Each item states the measured gap, why it is open, how it can be closed, and a rough effort estimate.

---

## 1. Physics twin on XJTU

**Measured gap.** On XJTU test cells the per-cell twin is near or below chance for small attacks (AUC 0.43–0.64; several 95 % intervals lie below 0.5, README Section 0.6). Over all 47 XJTU cells, small-attack AUCs are 0.43–0.73. Only the voltage-limit check detects biases of 25 mV and more (AUC 0.89–0.96). On HUST the same twin reaches AUC 0.84–1.00.

**Why.** XJTU cycles charge to 4.2 V, hold at constant voltage, then discharge to a sharp end-of-discharge collapse. The linear twin (voltage-vs-charge curve plus ohmic and RC terms) misses the collapse and the constant-voltage phase by up to 600 mV, which masks small attacks. Excluding the voltage extremes from the test was tried on validation and raised mean AUC only from 0.58 to 0.61, so it was not adopted.

**How.** A non-linear OCV term near the cut-off voltages, a separate model for the constant-voltage phase, or a twin that switches between charge, hold and discharge regimes. All needed data is in the bundle.

**Effort.** 2–4 days, laptop only.

## 2. Cross-dataset generalisation

**Measured gap.** SOH models trained on one dataset and tested on another of the same chemistry give RMSE 10–29 % (Stanford → HUST 10.0 %, HUST → Stanford 14.7 %, XJTU → Farasis 15.6 %, Farasis → XJTU 28.8 %), against 0.7–1.4 % within a dataset.

**Why.** Different laboratories use different charge protocols and rates, which change the shape of the charge/discharge curves the model reads. The same happens inside XJTU: holding out one protocol group raises SOH RMSE from 1.07 % (cross-validation) to 3.6–8.4 % (README Section 0.6), whereas HUST protocol groups transfer (0.61–0.89 %).

**How.** First, few-shot fine-tuning: retrain with a small number of labelled cells from the target dataset's training split and report the error against the number of target cells used. Then, as a harder extension, protocol-normalised features (curves at matched C-rate or relaxed-voltage segments) or unsupervised domain adaptation.

**Effort.** Few-shot: 1–2 days, laptop only. Domain adaptation: several weeks, with an uncertain outcome.

## 3. Farasis

**Measured gap.** Test RMSE 3.42 % (95 % CI 0.83–7.78 %), R² 0.67, against 0.7–1.4 % for the other datasets.

**Why.** Farasis records neither capacity nor time. Cycles are segmented from current alone and capacity is integrated assuming one sample per second, so some labels come from partial cycles.

**How.** A per-cell completeness test (for example a full voltage swing between the charge and discharge cut-offs), designed and validated on training cells only, used to drop partial cycles from labelling.

**Effort.** 1–2 days, laptop only.

## 4. Detection protocol assumptions

* **Trusted start of each cycle.** Attacks are injected from 30 % of a cycle onward, and the first 30 % aligns the twin's starting state of charge. Anchoring the twin to a trusted earlier cycle (or to full charge) would remove this assumption and allow attacks present from the start of a cycle to be tested. *Laptop only.*
* **Slow poisoning of the twin.** The twin is refitted on the cell's two previous cycles, which are assumed clean, so an attack already present in those cycles would be absorbed. Fit the twin on an earlier verified window (or freeze it after a trusted period) and test attacks that persist across the history cycles. *Laptop only.*
* **Adaptive and temperature attacks.** Add an attacker who knows the twin and keeps the residual just under the threshold, and temperature-sensor attacks (the bundle records temperature). *Laptop only.*
* **Consecutive cycles.** The bundle stores 25 cycles spread across each cell's life, so multi-cycle detection accumulates evidence over cycles that are not back-to-back. Re-exporting runs of consecutive cycles would test an attack that persists over the next few charges. *Needs a modified Notebook 12 and one Kaggle run (about 20 minutes).*

**Effort.** 3–5 days in total.

## 5. Single-cycle detection of small attacks

**Measured gap.** On HUST, 25 mV biases and 5 % current-gain errors have AUC ≥ 0.96 but are caught in only 22–38 % of single cycles at 1 % false alarms. Over five cycles this rises to 76–86 %.

**How.** Tighter twin residuals: fit on more training cycles per cell (needs the same Kaggle re-export as item 4) and add a temperature-dependent resistance term (laptop only).

**Effort.** 2–3 days after the re-export.

## 6. Wider literature comparison

**Current baselines.** SOH: incremental-capacity (ICA) peak features with ridge regression, and a 1D CNN on the same curves. Detection: an EKF χ² detector with the same twin as its measurement model, ARX innovations, and voltage limits.

**How.** Re-implement specific published SOH architectures (for example LSTM- or transformer-based estimators on partial charging curves) and published model-based detectors on the same cell split, so results can be compared line by line.

**Effort.** 3–5 days, laptop only.

## 7. Test-set size (done for SOH and detection, 24 October 2026)

Five-fold cell-grouped cross-validation over all Tier V cells, and leave-one-protocol-group-out for HUST and XJTU, are reported in README Section 0.6 next to the fixed split (`notebooks/17_robustness_and_runtime.ipynb`). M4/M5 still have only the fixed split with cell-bootstrap intervals; a grouped cross-validation over all cells for them is about half a day, laptop only.
