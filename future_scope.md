# Future Scope

**EV-Battery-Framework** · 17 October 2026, updated 4 November 2026

This document lists the open items that can be carried out with the data already available (the Kaggle corpus, the Notebook 12 bundle and the Notebook 21 consecutive-cycle bundle), without new hardware or new data from providers. The completed method and every measured result are in [README Section 0](README.md#0-real-data-framework-final-results). Each item states the measured gap, why it is open, how it can be closed, and a rough effort estimate. The faculty comments on the research paper that are still open are tracked in more detail, with steps, in [`Ref Docs/Faculty_Comments_Work_Plan.md`](Ref%20Docs/Faculty_Comments_Work_Plan.md).

---

## 1. Physics twin on XJTU

**Measured gap.** On XJTU test cells the per-cell twin is near or below chance for small attacks (AUC 0.43–0.64; several 95 % intervals lie below 0.5, README Section 0.6). Over all 47 XJTU cells, small-attack AUCs are 0.43–0.73. Only the voltage-limit check detects biases of 25 mV and more (AUC 0.89–0.96). On HUST the same twin reaches AUC 0.84–1.00.

**Why.** XJTU cycles charge to 4.2 V, hold at constant voltage, then discharge to a sharp end-of-discharge collapse. The linear twin (voltage-vs-charge curve plus ohmic and RC terms) misses the collapse and the constant-voltage phase by up to 600 mV, which masks small attacks. Excluding the voltage extremes from the test was tried on validation and raised mean AUC only from 0.58 to 0.61, so it was not adopted.

**Tried (Notebook 22, November 2026).** Extra knots in the outer 20 % of the charge range plus a 10 % voltage-edge mask raised onset-free XJTU AUC only from 0.56–0.67 to 0.61–0.69, while clean false alarms rose to about 5 % (Tier C up to 8.6 %). XJTU stays near chance (README Section 0.7).

**How.** A separate model for the constant-voltage phase, or a twin that switches between charge, hold and discharge regimes. All needed data is in the bundle.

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

* **Trusted start of each cycle (done, Notebook 19).** The onset-free score takes its reference only from the history cycles. Mean HUST AUC falls from 0.93 to 0.86 when the attack starts at an unknown point, and current gain errors present from the first sample become hard to detect (AUC 0.32–0.70).
* **Slow poisoning of the twin (done, Notebooks 20 and 26).** A naive refit learns a persistent attack after one cycle. A refit only on cycles that passed detection works over runs of ten consecutive cycles (HUST: 91–100 % of attacked cycles flagged, no clean false alarms), but locked out on stored cycles far apart in a cell's life. **Open:** test the gated refit over hundreds of cycles of ageing, for example with periodic re-anchoring.
* **Consecutive cycles (done, Notebook 21).** The Kaggle re-export holds six runs of ten consecutive cycles per cell.
* **Adaptive attackers (open).** An attacker who falsifies voltage consistently with a typical OCV curve, a slow drift kept under the CUSUM threshold, and a replay of a clean cycle; report the smallest attack of each kind that escapes. *Laptop only.*
* **Temperature (open).** The twin has no temperature input and temperature-sensor attacks were not studied. Add a temperature-dependent resistance and test on a dataset with varying temperature (SNL_LFP, SDU or XJTU record temperature). *Laptop only.*

**Effort.** About 1 day for what is open.

## 5. Single-cycle detection of small attacks and detection delay

**Measured gap.** On HUST, 25 mV biases and 5 % current-gain errors have AUC ≥ 0.96 but are caught in only 22–38 % of single cycles at 1 % false alarms. Over five cycles this rises to 76–86 %. On consecutive cycles the 1 % thresholds are much lower (HUST naive refit 14.5 against 39 on stored cycles), and the gated refit flagged 91–100 % of attacked cycles. Detection happens only at the end of a cycle, 39–75 min after an onset at 30 %.

**How.** Re-run single-cycle detection on the consecutive-cycle bundle (60 cycles per cell), and score sliding windows (5–20 min) to report detection delay against false-alarm rate.

**Effort.** 1–2 days, laptop only.

## 6. Wider literature comparison

**Current baselines.** SOH: incremental-capacity (ICA) peak features with ridge regression, and a 1D CNN on the same curves. Detection: an EKF χ² detector with the same twin as its measurement model (default and tuned on validation), a bias-state EKF, a SoC disagreement check, an isolation forest, ARX innovations, and voltage limits (Notebook 23). The SoC check beats the twin when an attack covers the whole cycle (README Section 0.7).

**Still missing.** A cross-cell consistency baseline (each cell against its neighbours and the pack sum, on a simulated series string built from real cells; `pack_m1.py` already has the simulator), and a comparison table with 2023–2026 work on false data injection in BMSs.

**How.** Re-implement specific published SOH architectures (for example LSTM- or transformer-based estimators on partial charging curves) and published model-based detectors on the same cell split, so results can be compared line by line.

**Effort.** 3–5 days, laptop only.

## 7. Test-set size (done for SOH and detection, 24 October 2026)

Five-fold cell-grouped cross-validation over all Tier V cells, and leave-one-protocol-group-out for HUST and XJTU, are reported in README Section 0.6 next to the fixed split (`notebooks/17_robustness_and_runtime.ipynb`). M4/M5 still have only the fixed split with cell-bootstrap intervals; a grouped cross-validation over all cells for them is about half a day, laptop only.
