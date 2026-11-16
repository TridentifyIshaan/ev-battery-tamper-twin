# Few-shot transfer across laboratories (Notebook 34)

Gradient boosting; the target dataset's voltage window; mean over three random draws of the k target training cells.

```
            pair                 mode  k_cells  n_cycles  mean  std  count  in_dataset_rmse
 Farasis to XJTU               pooled        0         0 27.16  NaN      1             0.71
 Farasis to XJTU               pooled        1         0  7.68 3.88      3             0.71
 Farasis to XJTU               pooled        2         0  4.73 2.22      3             0.71
 Farasis to XJTU               pooled        4         0  3.97 3.97      3             0.71
 Farasis to XJTU               pooled        8         0  2.69 2.01      3             0.71
 Farasis to XJTU               pooled       16         0  1.30 0.23      3             0.71
 Farasis to XJTU pooled, early cycles       28         5  6.10  NaN      1             0.71
 Farasis to XJTU pooled, early cycles       28        10  7.86  NaN      1             0.71
 Farasis to XJTU pooled, early cycles       28        25  7.80  NaN      1             0.71
 Farasis to XJTU pooled, early cycles       28        50  8.64  NaN      1             0.71
 Farasis to XJTU          target only        1         0  4.01 0.62      3             0.71
 Farasis to XJTU          target only        2         0  3.82 1.78      3             0.71
 Farasis to XJTU          target only        4         0  3.07 2.56      3             0.71
 Farasis to XJTU          target only        8         0  2.31 2.02      3             0.71
 Farasis to XJTU          target only       16         0  1.00 0.22      3             0.71
HUST to Stanford               pooled        0         0 12.40  NaN      1             1.44
HUST to Stanford               pooled        1         0  3.05 0.34      3             1.44
HUST to Stanford               pooled        2         0  2.84 0.57      3             1.44
HUST to Stanford               pooled        4         0  2.44 0.01      3             1.44
HUST to Stanford               pooled        8         0  2.28 0.05      3             1.44
HUST to Stanford               pooled       16         0  1.97 0.11      3             1.44
HUST to Stanford pooled, early cycles       97         5 11.34  NaN      1             1.44
HUST to Stanford pooled, early cycles       97        10  9.28  NaN      1             1.44
HUST to Stanford pooled, early cycles       97        25 11.09  NaN      1             1.44
HUST to Stanford pooled, early cycles       97        50  9.98  NaN      1             1.44
HUST to Stanford          target only        1         0  2.41 0.16      3             1.44
HUST to Stanford          target only        2         0  2.35 0.16      3             1.44
HUST to Stanford          target only        4         0  2.40 0.05      3             1.44
HUST to Stanford          target only        8         0  2.21 0.06      3             1.44
HUST to Stanford          target only       16         0  2.07 0.09      3             1.44
Stanford to HUST               pooled        0         0  8.19  NaN      1             1.20
Stanford to HUST               pooled        1         0  4.99 0.46      3             1.20
Stanford to HUST               pooled        2         0  3.72 0.31      3             1.20
Stanford to HUST               pooled        4         0  2.94 0.73      3             1.20
Stanford to HUST               pooled        8         0  1.87 0.08      3             1.20
Stanford to HUST               pooled       16         0  1.79 0.55      3             1.20
Stanford to HUST pooled, early cycles       53         5 11.92  NaN      1             1.20
Stanford to HUST pooled, early cycles       53        10 11.99  NaN      1             1.20
Stanford to HUST pooled, early cycles       53        25 12.21  NaN      1             1.20
Stanford to HUST pooled, early cycles       53        50 12.37  NaN      1             1.20
Stanford to HUST          target only        1         0  4.55 1.09      3             1.20
Stanford to HUST          target only        2         0  4.11 0.61      3             1.20
Stanford to HUST          target only        4         0  2.95 0.36      3             1.20
Stanford to HUST          target only        8         0  1.97 0.09      3             1.20
Stanford to HUST          target only       16         0  1.65 0.33      3             1.20
 XJTU to Farasis               pooled        0         0 15.20  NaN      1             3.42
 XJTU to Farasis               pooled        1         0 11.14 6.32      3             3.42
 XJTU to Farasis               pooled        2         0  3.74 0.42      3             3.42
 XJTU to Farasis               pooled        4         0  8.05 1.66      3             3.42
 XJTU to Farasis               pooled        8         0  3.90 1.39      3             3.42
 XJTU to Farasis               pooled       16         0  3.52 0.54      3             3.42
 XJTU to Farasis pooled, early cycles       20         5  9.95  NaN      1             3.42
 XJTU to Farasis pooled, early cycles       20        10  9.06  NaN      1             3.42
 XJTU to Farasis pooled, early cycles       20        25  5.37  NaN      1             3.42
 XJTU to Farasis pooled, early cycles       20        50  5.82  NaN      1             3.42
 XJTU to Farasis          target only        1         0 11.38 1.38      3             3.42
 XJTU to Farasis          target only        2         0  3.94 0.93      3             3.42
 XJTU to Farasis          target only        4         0  8.51 1.69      3             3.42
 XJTU to Farasis          target only        8         0  4.31 1.33      3             3.42
 XJTU to Farasis          target only       16         0  3.05 0.13      3             3.42
```

## Smallest k (or n early cycles) below 2 pp, and the best result
```
            pair                 mode  smallest_k_below_2pp  best_mean_rmse  k_at_best
 Farasis to XJTU               pooled                  16.0            1.30       16.0
 Farasis to XJTU          target only                  16.0            1.00       16.0
 Farasis to XJTU pooled, early cycles                   NaN            6.10        5.0
HUST to Stanford               pooled                  16.0            1.97       16.0
HUST to Stanford          target only                   NaN            2.07       16.0
HUST to Stanford pooled, early cycles                   NaN            9.28       10.0
Stanford to HUST               pooled                   8.0            1.79       16.0
Stanford to HUST          target only                   8.0            1.65       16.0
Stanford to HUST pooled, early cycles                   NaN           11.92        5.0
 XJTU to Farasis               pooled                   NaN            3.52       16.0
 XJTU to Farasis          target only                   NaN            3.05       16.0
 XJTU to Farasis pooled, early cycles                   NaN            5.37       25.0
```