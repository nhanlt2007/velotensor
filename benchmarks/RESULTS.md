# VeloTensor measurements

Darwin arm64, Python 3.14.7, numpy 2.6.0, pandas 3.1.2, polars 2.2.0, velotensor 0.1.0

Each row reports the median and 95th percentile of 100 timed calls per engine. Ratios divide the comparison median by VeloTensor’s median. Values above 1× favor VeloTensor.

[All 6,400 timings](trials.json) · [Runner](compare_all.py)

## Tensor expressions · 20 million elements

| Task | Engine | p50 ms | p95 ms | Peak RSS MB | Engine / VT |
|---|---|---:|---:|---:|---:|
| scaled | numpy | 14.156125 | 15.225480 | 835.52 | 3.20× |
| scaled | velotensor | 4.424313 | 6.972319 | 677.63 | 1.00× |
| combined | numpy | 30.989271 | 34.600631 | 995.56 | 6.64× |
| combined | velotensor | 4.664938 | 5.082161 | 677.63 | 1.00× |

## Frames · 10 million rows in NumPy

| Task | Engine | p50 ms | p95 ms | Peak RSS MB | Engine / VT |
|---|---|---:|---:|---:|---:|
| build | pandas | 0.019895 | 0.023718 | 342.18 | 0.00636× |
| build | polars | 0.010541 | 0.012929 | 311.30 | 0.00337× |
| build | velotensor | 3.128833 | 3.556736 | 318.34 | 1.00× |
| build_sum | pandas | 1.070063 | 1.231806 | 342.65 | 0.35× |
| build_sum | polars | 0.973208 | 1.101123 | 311.51 | 0.32× |
| build_sum | velotensor | 3.089417 | 3.370696 | 314.82 | 1.00× |
| sum | pandas | 0.980875 | 1.105107 | 342.67 | lookup |
| sum | polars | 1.019208 | 1.271919 | 311.71 | lookup |
| sum | velotensor | 0.000167 | 0.000338 | 311.98 | lookup |
| mean | pandas | 3.517062 | 3.590647 | 342.88 | lookup |
| mean | polars | 1.053500 | 1.230600 | 311.75 | lookup |
| mean | velotensor | 0.000167 | 0.000375 | 311.97 | lookup |
| filter | pandas | 11.554458 | 12.830469 | 460.75 | 19.58× |
| filter | polars | 2.398166 | 2.807790 | 519.34 | 4.06× |
| filter | velotensor | 0.590229 | 0.781981 | 313.88 | 1.00× |
| group | pandas | 35.428917 | 36.811565 | 537.51 | 2.86× |
| group | polars | 22.961292 | 27.304633 | 444.86 | 1.85× |
| group | velotensor | 12.380667 | 13.718381 | 340.31 | 1.00× |
| roll_mean | pandas | 44.552000 | 50.497727 | 673.40 | 5.30× |
| roll_mean | polars | 89.228251 | 91.247898 | 483.52 | 10.61× |
| roll_mean | velotensor | 8.413729 | 12.363808 | 312.00 | 1.00× |
| roll_std | pandas | 101.839125 | 109.989254 | 752.94 | 6.48× |
| roll_std | polars | 144.749896 | 157.811121 | 483.64 | 9.21× |
| roll_std | velotensor | 15.720104 | 18.289750 | 312.21 | 1.00× |
| inner | pandas | 91.049312 | 97.411919 | 768.66 | 12.34× |
| inner | polars | 23.145812 | 24.980540 | 799.21 | 3.14× |
| inner | velotensor | 7.378833 | 8.164908 | 360.51 | 1.00× |
| left | pandas | 49.454605 | 52.147269 | 604.68 | 12.47× |
| left | polars | 47.956980 | 50.663932 | 692.60 | 12.09× |
| left | velotensor | 3.965501 | 4.442198 | 352.26 | 1.00× |

## Frames · 10 million rows from files

| Task | Engine | p50 ms | p95 ms | Peak RSS MB | Engine / VT |
|---|---|---:|---:|---:|---:|
| build | pandas | 19.829083 | 20.778811 | 350.62 | 0.40× |
| build | polars | 19.219083 | 20.476246 | 317.10 | 0.39× |
| build | velotensor | 49.463875 | 54.899136 | 93.22 | 1.00× |
| build_sum | pandas | 23.624250 | 24.979609 | 351.29 | 0.40× |
| build_sum | polars | 24.574896 | 27.634782 | 320.32 | 0.42× |
| build_sum | velotensor | 58.655250 | 73.866050 | 87.10 | 1.00× |
| sum | pandas | 1.177979 | 1.343076 | 350.31 | lookup |
| sum | polars | 1.143479 | 1.336135 | 315.56 | lookup |
| sum | velotensor | 0.000250 | 0.000458 | 78.50 | lookup |
| mean | pandas | 5.467271 | 6.350329 | 351.45 | lookup |
| mean | polars | 1.167521 | 1.277522 | 317.29 | lookup |
| mean | velotensor | 0.000250 | 0.000416 | 80.72 | lookup |
| filter | pandas | 15.023250 | 15.774925 | 469.43 | 11.27× |
| filter | polars | 3.330334 | 3.978365 | 600.15 | 2.50× |
| filter | velotensor | 1.332958 | 1.748017 | 79.30 | 1.00× |
| group | pandas | 62.571895 | 69.452093 | 541.00 | 2.88× |
| group | polars | 38.668917 | 46.669065 | 444.38 | 1.78× |
| group | velotensor | 21.703479 | 25.274037 | 94.11 | 1.00× |
| roll_mean | pandas | 50.477521 | 54.676724 | 679.35 | 4.17× |
| roll_mean | polars | 116.660667 | 167.644085 | 487.77 | 9.63× |
| roll_mean | velotensor | 12.113125 | 17.757785 | 159.37 | 1.00× |
| roll_std | pandas | 113.819646 | 123.752425 | 758.48 | 5.85× |
| roll_std | polars | 149.138229 | 151.838252 | 488.14 | 7.66× |
| roll_std | velotensor | 19.464500 | 22.612704 | 160.55 | 1.00× |
| inner | pandas | 108.459917 | 121.599206 | 774.57 | 13.73× |
| inner | polars | 24.464104 | 26.940811 | 816.15 | 3.10× |
| inner | velotensor | 7.896708 | 9.030202 | 114.08 | 1.00× |
| left | pandas | 57.265625 | 64.676844 | 613.43 | 12.13× |
| left | polars | 57.377562 | 60.329922 | 690.83 | 12.15× |
| left | velotensor | 4.721459 | 5.602679 | 111.30 | 1.00× |

## Memory and construction

VeloTensor computes an exact int128 total while packing each input column. Sum and mean on original columns measure metadata access, including Python call overhead. Compare build_sum for the cost of constructing a frame and obtaining its first sum. Filtered and joined columns without stored totals use a parallel scan.

- Resident build peaked at 318.34 MB for VeloTensor and 342.18 MB for pandas. The compressed column payload was 32.50 MB versus 240.00 MB for pandas.
- Batched build peaked at 93.22 MB for VeloTensor and 350.62 MB for pandas. The compressed column payload was 32.50 MB versus 240.00 MB for pandas.

The peak covers repeated construction and allocator retention. It is not the size of one table. Batch ingestion avoids keeping all input arrays resident, but the build task still incurs compression time and additional memory.

## Method

- Seed 2026. One fresh worker per task and engine on macOS or Linux. Three untimed tensor warmups and one frame warmup precede the timed calls.
- Tensor inputs are three uniform float64 arrays in [0.1, 2). Scaled computes `(a*2.5+b)/sqrt(c)`. Combined computes `sqrt(abs(a*b-c)+0.25)/(1+a+b*c)`. All elements are compared with NumPy at relative and absolute tolerance 1e-12.
- Frames use three int64 columns, sequential timestamps, 4,096 possible keys and values from −500 through 499. Filter keeps values ≥250. Group sums values by key. Rolling windows span 64 rows with sample standard deviation. Ordered joins use 3,072 unique right keys.
- Resident build reuses existing NumPy buffers where supported. VeloTensor compresses them. Batched build reads the same fixture from disk in 65,536-row batches. All engines know the row count. VeloTensor uses rows_hint. Only build and build_sum include construction. Filter returns a compressed view. Optional NumPy conversion is excluded.
- Peak RSS is the process high-water mark in decimal MB across setup, warmups and timed calls. Verification runs afterward. The parent generating input files is excluded.
- Checks cover row counts, scalar outputs, summaries and samples. Filter and join checks additionally compare ordered full-output hashes with normalized missing values. These workloads do not predict performance for all inputs or platforms.
