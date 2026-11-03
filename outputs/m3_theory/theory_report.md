# EKF innovation against open-loop twin residual (Notebook 24)

HUST test cycles, 5 % current gain error from the first sample. Peaks are 95th percentiles of the
absolute departure (attacked minus clean) over the cycle; absorbed_share is the EKF's extra charge offset
divided by the Coulomb-count drift -eps*q, where that drift exceeds 1 mAh. Quartiles over cycles.

```
     twin_peak_mV  ekf_peak_mV  peak_ratio  absorbed_share
25%        88.449       15.361       5.457           0.996
50%       102.328       16.505       6.022           1.000
75%       122.213       17.693       6.860           1.003
```

Example figure: HUST/10-4, cycle 2.