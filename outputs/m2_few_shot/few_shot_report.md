# Few-shot transfer across laboratories (Notebook 34)

Gradient boosting; the target dataset's voltage window; mean ± std (min, max) over ten random draws of the k target training cells.

```
            pair                 mode  k_cells  n_cycles  mean  std   min   max  count  in_dataset_rmse
 Farasis to XJTU               pooled        0         0 23.63  NaN 23.63 23.63      1             0.71
 Farasis to XJTU               pooled        1         0  9.77 4.81  2.78 15.42     10             0.71
 Farasis to XJTU               pooled        2         0  8.50 5.39  1.70 15.78     10             0.71
 Farasis to XJTU               pooled        4         0 10.47 6.93  1.62 19.00     10             0.71
 Farasis to XJTU               pooled        8         0  2.59 2.02  1.06  7.50     10             0.71
 Farasis to XJTU               pooled       16         0  1.71 1.49  1.06  5.92     10             0.71
 Farasis to XJTU pooled, early cycles       28         5  6.39  NaN  6.39  6.39      1             0.71
 Farasis to XJTU pooled, early cycles       28        10  8.43  NaN  8.43  8.43      1             0.71
 Farasis to XJTU pooled, early cycles       28        25  8.06  NaN  8.06  8.06      1             0.71
 Farasis to XJTU pooled, early cycles       28        50  7.12  NaN  7.12  7.12      1             0.71
 Farasis to XJTU          target only        1         0  3.75 0.78  2.67  4.71     10             0.71
 Farasis to XJTU          target only        2         0  4.26 1.97  1.50  7.45     10             0.71
 Farasis to XJTU          target only        4         0  4.84 2.32  1.32  7.79     10             0.71
 Farasis to XJTU          target only        8         0  2.24 1.99  0.92  6.96     10             0.71
 Farasis to XJTU          target only       16         0  1.34 1.14  0.85  4.55     10             0.71
HUST to Stanford               pooled        0         0 12.39  NaN 12.39 12.39      1             1.44
HUST to Stanford               pooled        1         0  4.53 1.50  2.89  6.96     10             1.44
HUST to Stanford               pooled        2         0  2.95 0.48  2.40  3.66     10             1.44
HUST to Stanford               pooled        4         0  2.67 0.32  2.30  3.23     10             1.44
HUST to Stanford               pooled        8         0  2.24 0.18  2.04  2.60     10             1.44
HUST to Stanford               pooled       16         0  2.06 0.19  1.72  2.40     10             1.44
HUST to Stanford pooled, early cycles       97         5 11.47  NaN 11.47 11.47      1             1.44
HUST to Stanford pooled, early cycles       97        10  9.41  NaN  9.41  9.41      1             1.44
HUST to Stanford pooled, early cycles       97        25 11.28  NaN 11.28 11.28      1             1.44
HUST to Stanford pooled, early cycles       97        50 10.07  NaN 10.07 10.07      1             1.44
HUST to Stanford          target only        1         0  3.81 2.21  2.26  8.02     10             1.44
HUST to Stanford          target only        2         0  2.53 0.24  2.19  2.93     10             1.44
HUST to Stanford          target only        4         0  2.46 0.20  2.09  2.78     10             1.44
HUST to Stanford          target only        8         0  2.19 0.21  1.96  2.58     10             1.44
HUST to Stanford          target only       16         0  2.07 0.19  1.67  2.39     10             1.44
Stanford to HUST               pooled        0         0  7.75  NaN  7.75  7.75      1             1.20
Stanford to HUST               pooled        1         0  5.51 0.94  3.99  6.77     10             1.20
Stanford to HUST               pooled        2         0  3.79 1.07  2.59  6.29     10             1.20
Stanford to HUST               pooled        4         0  2.74 0.53  1.96  3.33     10             1.20
Stanford to HUST               pooled        8         0  2.07 0.16  1.84  2.30     10             1.20
Stanford to HUST               pooled       16         0  1.83 0.35  1.15  2.42     10             1.20
Stanford to HUST pooled, early cycles       53         5 11.95  NaN 11.95 11.95      1             1.20
Stanford to HUST pooled, early cycles       53        10 11.99  NaN 11.99 11.99      1             1.20
Stanford to HUST pooled, early cycles       53        25 12.25  NaN 12.25 12.25      1             1.20
Stanford to HUST pooled, early cycles       53        50 12.33  NaN 12.33 12.33      1             1.20
Stanford to HUST          target only        1         0  4.24 0.90  2.84  5.58     10             1.20
Stanford to HUST          target only        2         0  3.83 1.32  2.67  7.05     10             1.20
Stanford to HUST          target only        4         0  2.98 0.56  2.19  3.82     10             1.20
Stanford to HUST          target only        8         0  2.04 0.12  1.91  2.33     10             1.20
Stanford to HUST          target only       16         0  1.72 0.36  1.29  2.31     10             1.20
 XJTU to Farasis               pooled        0         0 15.20  NaN 15.20 15.20      1             3.42
 XJTU to Farasis               pooled        1         0 11.26 4.10  6.04 17.78     10             3.42
 XJTU to Farasis               pooled        2         0  7.15 3.47  3.26 15.13     10             3.42
 XJTU to Farasis               pooled        4         0  6.39 3.10  2.24 10.79     10             3.42
 XJTU to Farasis               pooled        8         0  3.77 0.87  3.01  5.76     10             3.42
 XJTU to Farasis               pooled       16         0  3.46 0.47  2.87  4.11     10             3.42
 XJTU to Farasis pooled, early cycles       20         5  9.95  NaN  9.95  9.95      1             3.42
 XJTU to Farasis pooled, early cycles       20        10  9.06  NaN  9.06  9.06      1             3.42
 XJTU to Farasis pooled, early cycles       20        25  5.37  NaN  5.37  5.37      1             3.42
 XJTU to Farasis pooled, early cycles       20        50  5.82  NaN  5.82  5.82      1             3.42
 XJTU to Farasis          target only        1         0  9.34 2.33  6.05 11.92     10             3.42
 XJTU to Farasis          target only        2         0  7.56 3.18  3.33 11.73     10             3.42
 XJTU to Farasis          target only        4         0  6.89 2.58  2.45 10.33     10             3.42
 XJTU to Farasis          target only        8         0  4.02 0.92  2.91  5.85     10             3.42
 XJTU to Farasis          target only       16         0  3.30 0.59  2.64  4.76     10             3.42
```

## Smallest k (or n early cycles) below 2 pp, and the best result
```
            pair                 mode  smallest_k_below_2pp  best_mean_rmse  k_at_best
 Farasis to XJTU               pooled                  16.0            1.71       16.0
 Farasis to XJTU          target only                  16.0            1.34       16.0
 Farasis to XJTU pooled, early cycles                   NaN            6.39        5.0
HUST to Stanford               pooled                   NaN            2.06       16.0
HUST to Stanford          target only                   NaN            2.07       16.0
HUST to Stanford pooled, early cycles                   NaN            9.41       10.0
Stanford to HUST               pooled                  16.0            1.83       16.0
Stanford to HUST          target only                  16.0            1.72       16.0
Stanford to HUST pooled, early cycles                   NaN           11.95        5.0
 XJTU to Farasis               pooled                   NaN            3.46       16.0
 XJTU to Farasis          target only                   NaN            3.30       16.0
 XJTU to Farasis pooled, early cycles                   NaN            5.37       25.0
```