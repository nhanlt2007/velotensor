# VeloTensor measurements

Darwin arm64, Python 3.14.7, numpy 2.6.0, pandas 3.1.2, polars 2.2.0, velotensor 0.1.0

Each row reports the median and 95th percentile of 100 timed calls per engine. Ratios divide the comparison median by VeloTensor’s median. Values above 1× favor VeloTensor.

[All 5,800 timings](trials.json) · [Runner](compare_all.py)

## Tensor expressions · 20 million elements

| Task | Engine | p50 ms | p95 ms | Peak RSS MB | Engine / VT |
|---|---|---:|---:|---:|---:|
| scaled | numpy | 15.7932 | 16.4977 | 835.73 | 3.02× |
| scaled | velotensor | 5.2346 | 7.7053 | 677.56 | 1.00× |
| combined | numpy | 31.3793 | 37.9496 | 995.30 | 6.96× |
| combined | velotensor | 4.5057 | 4.8458 | 677.46 | 1.00× |

## Frames · 10 million rows in NumPy

| Task | Engine | p50 ms | p95 ms | Peak RSS MB | Engine / VT |
|---|---|---:|---:|---:|---:|
| build | pandas | 0.0201 | 0.0351 | 342.18 | 0.00055× |
| build | polars | 0.0102 | 0.0114 | 311.31 | 0.00028× |
| build | velotensor | 36.3385 | 37.9009 | 1198.10 | 1.00× |
| sum | pandas | 0.9829 | 1.0943 | 342.70 | 0.58× |
| sum | polars | 0.9931 | 1.1271 | 311.59 | 0.58× |
| sum | velotensor | 1.7074 | 2.0245 | 313.41 | 1.00× |
| mean | pandas | 3.5778 | 3.6831 | 342.54 | 2.13× |
| mean | polars | 0.9949 | 1.1331 | 311.41 | 0.59× |
| mean | velotensor | 1.6761 | 1.8815 | 313.84 | 1.00× |
| filter | pandas | 11.3463 | 12.5173 | 461.01 | 19.73× |
| filter | polars | 2.3177 | 2.5392 | 499.27 | 4.03× |
| filter | velotensor | 0.5750 | 1.0499 | 317.54 | 1.00× |
| group | pandas | 33.7161 | 38.3809 | 537.87 | 3.02× |
| group | polars | 19.2040 | 24.5146 | 437.81 | 1.72× |
| group | velotensor | 11.1510 | 12.8693 | 342.15 | 1.00× |
| roll_mean | pandas | 44.5158 | 46.7200 | 672.76 | 4.28× |
| roll_mean | polars | 89.2027 | 94.5340 | 483.66 | 8.57× |
| roll_mean | velotensor | 10.4098 | 18.2975 | 315.77 | 1.00× |
| roll_std | pandas | 110.1175 | 115.5052 | 753.16 | 10.57× |
| roll_std | polars | 127.0443 | 136.6688 | 483.57 | 12.19× |
| roll_std | velotensor | 10.4225 | 11.9762 | 313.43 | 1.00× |
| inner | pandas | 73.0016 | 73.8958 | 767.90 | 15.62× |
| inner | polars | 13.8579 | 14.4014 | 746.60 | 2.97× |
| inner | velotensor | 4.6736 | 4.9045 | 348.24 | 1.00× |
| left | pandas | 41.7201 | 42.0456 | 604.57 | 14.31× |
| left | polars | 37.0364 | 39.5021 | 657.38 | 12.71× |
| left | velotensor | 2.9150 | 3.0981 | 351.96 | 1.00× |

## Frames · 10 million rows from files

| Task | Engine | p50 ms | p95 ms | Peak RSS MB | Engine / VT |
|---|---|---:|---:|---:|---:|
| build | pandas | 14.9010 | 15.6974 | 345.16 | 0.30× |
| build | polars | 15.6413 | 18.3597 | 320.65 | 0.31× |
| build | velotensor | 50.0461 | 51.4480 | 222.53 | 1.00× |
| sum | pandas | 0.9489 | 1.0348 | 344.28 | 0.59× |
| sum | polars | 0.8996 | 0.9864 | 312.03 | 0.56× |
| sum | velotensor | 1.6014 | 1.8032 | 63.44 | 1.00× |
| mean | pandas | 3.5056 | 3.5614 | 344.33 | 2.14× |
| mean | polars | 1.0079 | 1.0956 | 312.02 | 0.62× |
| mean | velotensor | 1.6361 | 1.8756 | 63.47 | 1.00× |
| filter | pandas | 11.1149 | 11.7487 | 462.52 | 19.94× |
| filter | polars | 2.2978 | 2.5742 | 515.51 | 4.12× |
| filter | velotensor | 0.5574 | 0.6682 | 63.47 | 1.00× |
| group | pandas | 32.9709 | 34.4556 | 539.05 | 2.58× |
| group | polars | 21.7025 | 28.5137 | 441.14 | 1.70× |
| group | velotensor | 12.7780 | 14.5188 | 96.78 | 1.00× |
| roll_mean | pandas | 44.3451 | 45.6501 | 674.53 | 5.97× |
| roll_mean | polars | 87.7625 | 89.3471 | 484.16 | 11.81× |
| roll_mean | velotensor | 7.4306 | 8.0634 | 143.52 | 1.00× |
| roll_std | pandas | 97.7115 | 100.0218 | 754.86 | 9.55× |
| roll_std | polars | 130.7625 | 135.6351 | 484.08 | 12.78× |
| roll_std | velotensor | 10.2346 | 10.5255 | 143.44 | 1.00× |
| inner | pandas | 79.8197 | 82.1891 | 770.24 | 12.30× |
| inner | polars | 20.2088 | 22.3399 | 798.51 | 3.12× |
| inner | velotensor | 6.4869 | 7.4261 | 100.55 | 1.00× |
| left | pandas | 47.0964 | 49.8010 | 608.71 | 12.85× |
| left | polars | 44.1602 | 46.9200 | 681.08 | 12.05× |
| left | velotensor | 3.6652 | 4.1314 | 104.87 | 1.00× |

## Memory and construction

- Resident build peaked at 1198.10 MB for VeloTensor and 342.18 MB for pandas. The compressed column payload was 32.50 MB versus 240.00 MB for pandas.
- Batched build peaked at 222.53 MB for VeloTensor and 345.16 MB for pandas. The compressed column payload was 32.50 MB versus 240.00 MB for pandas.

The peak covers repeated construction and allocator retention. It is not the size of one table. Batch ingestion avoids keeping all input arrays resident, but the build task still incurs compression time and additional memory.

## Method

- Seed 2026. One fresh worker per task and engine on macOS or Linux. Three untimed tensor warmups and one frame warmup precede the timed calls.
- Tensor inputs are three uniform float64 arrays in [0.1, 2). Scaled computes `(a*2.5+b)/sqrt(c)`. Combined computes `sqrt(abs(a*b-c)+0.25)/(1+a+b*c)`. All elements are compared with NumPy at relative and absolute tolerance 1e-12.
- Frames use three int64 columns, sequential timestamps, 4,096 possible keys and values from −500 through 499. Filter keeps values ≥250. Group sums values by key. Rolling windows span 64 rows with sample standard deviation. Ordered joins use 3,072 unique right keys.
- Resident build reuses existing NumPy buffers where supported. VeloTensor compresses them. Batched build reads the same fixture from disk into final columns in 65,536-row batches. Other tasks exclude build time. Filter returns a compressed view. Optional NumPy conversion is excluded.
- Peak RSS is the process high-water mark in decimal MB across setup, warmups and timed calls. Verification runs afterward. The parent generating input files is excluded.
- Checks cover row counts, scalar outputs, summaries and samples. Filter and join checks additionally compare ordered full-output hashes with normalized missing values. These workloads do not predict performance for all inputs or platforms.
