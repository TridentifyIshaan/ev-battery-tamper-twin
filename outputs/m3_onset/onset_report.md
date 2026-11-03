# Detection without a known attack onset (Notebook 19)

Twin alignment chosen on validation: `none` (mean validation twin AUC {"none": 0.777, "cycle": 0.724}).
References come from the history cycles only; the whole evaluated cycle is scored.

## Test false alarms on clean cycles
```
dataset  twin_rate  ekf_rate  arx_rate  limits_rate  m3_rate
   HUST      0.015     0.062     0.021        0.005    0.010
   XJTU      0.000     0.036     0.036        0.018    0.018
```

## Test AUC, key settings (known onset = Notebook 14)
```
dataset             attack  magnitude  twin known onset  twin fixed30  twin start  twin random  twin earlier  EKF known onset  EKF fixed30  EKF start  EKF random  EKF earlier
   HUST    voltage_bias_mV         15              0.84          0.85        0.89         0.76          0.89             0.57         0.56       0.63        0.55         0.63
   HUST    voltage_bias_mV         25              0.96          0.95        0.97         0.87          0.97             0.68         0.66       0.78        0.64         0.78
   HUST    voltage_bias_mV         50              1.00          1.00        1.00         0.96          1.00             0.86         0.86       0.92        0.81         0.92
   HUST   voltage_drift_mV         50              0.95          0.97        0.99         0.90          1.00             0.69         0.68       0.77        0.65         0.92
   HUST   current_gain_pct          2              0.69          0.79        0.32         0.68          0.32             0.51         0.51       0.51        0.51         0.51
   HUST   current_gain_pct          5              0.97          0.99        0.70         0.86          0.70             0.54         0.54       0.55        0.53         0.55
   HUST   current_gain_pct         10              1.00          1.00        0.98         0.97          0.98             0.62         0.62       0.64        0.60         0.64
   HUST current_offset_pct          1              0.87          0.77        0.88         0.66          0.88             0.50         0.50       0.50        0.50         0.50
   HUST current_offset_pct          2              0.96          0.93        0.98         0.83          0.98             0.52         0.52       0.52        0.52         0.52
   HUST    coordinated_pct          5              0.96          0.98        0.68         0.86          0.68             0.52         0.52       0.52        0.52         0.52
   HUST    coordinated_pct         10              1.00          1.00        0.97         0.98          0.97             0.56         0.56       0.59        0.55         0.59
   HUST     voltage_freeze          1              1.00          1.00        1.00         1.00          1.00             0.99         0.97       0.98        0.89         0.98
   XJTU    voltage_bias_mV         15              0.46          0.47        0.49         0.47          0.49             0.47         0.47       0.46        0.48         0.46
   XJTU    voltage_bias_mV         25              0.46          0.51        0.57         0.48          0.57             0.47         0.47       0.46        0.47         0.46
   XJTU    voltage_bias_mV         50              0.51          0.62        0.74         0.61          0.74             0.45         0.45       0.45        0.47         0.45
   XJTU   voltage_drift_mV         50              0.45          0.51        0.55         0.49          0.74             0.46         0.46       0.44        0.46         0.45
   XJTU   current_gain_pct          2              0.45          0.46        0.53         0.48          0.53             0.49         0.50       0.50        0.50         0.50
   XJTU   current_gain_pct          5              0.44          0.49        0.59         0.51          0.59             0.49         0.50       0.50        0.50         0.50
   XJTU   current_gain_pct         10              0.49          0.58        0.70         0.56          0.70             0.50         0.50       0.50        0.50         0.50
   XJTU current_offset_pct          1              0.59          0.59        0.64         0.57          0.64             0.51         0.51       0.51        0.51         0.51
   XJTU current_offset_pct          2              0.64          0.67        0.76         0.60          0.76             0.53         0.52       0.53        0.51         0.53
   XJTU    coordinated_pct          5              0.43          0.47        0.58         0.47          0.58             0.49         0.50       0.50        0.50         0.50
   XJTU    coordinated_pct         10              0.48          0.55        0.69         0.53          0.69             0.49         0.49       0.49        0.49         0.49
   XJTU     voltage_freeze          1              0.98          1.00        1.00         0.93          1.00             0.38         0.38       0.47        0.36         0.47
```

## Mean over key settings
```
         twin known onset  EKF known onset  twin fixed30  EKF fixed30  twin start  EKF start  twin random  EKF random  twin earlier  EKF earlier
dataset                                                                                                                                         
HUST                0.932            0.631         0.935        0.626       0.864      0.658        0.861       0.606         0.865        0.671
XJTU                0.531            0.478         0.577        0.477       0.652      0.484        0.559       0.478         0.669        0.484
```

## Tier C false alarms
```
            twin    ekf   arx  limits     m3  cycles
dataset                                             
RWTH       0.000  0.000  0.00     0.0  0.000     225
SDU        0.024  0.024  0.00     0.0  0.019     210
SNL_LFP    0.010  0.000  0.05     0.0  0.010     201
UL_Purdue  0.000  0.000  0.00     0.0  0.000     221
```