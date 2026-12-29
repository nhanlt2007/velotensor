# VeloTensor performance audit

Darwin arm64 · Python 3.14.7 · numpy 2.6.0 · pandas 3.1.2 · polars 2.2.0 · velotensor 0.1.0 · Rayon threads 12

Host load average (one minute) at start and finish was 1.83 and 7.80 on 15 logical CPUs. Concurrent work can affect these sequential measurements.

6,400 timed trials, 100 per case. Tables show median wall time for 10,000,000 rows or 20,000,000 elements for fused math. File ingestion uses the native reader without a row hint unless labeled otherwise.

An additional 200 trials measured the Python batch iterator. Without a hint it took 32.096812 ms at 84.16 MB peak RSS. With a hint it took 31.365938 ms at 83.28 MB. Build and memory gates require both unhinted paths to pass. The iterator uses the same NumPy file reads as pandas and Polars.

| Acceptance check | Measured | Required | Status |
|---|---|---|---|
| Batch build | iterator 32.0968 ms · native 4.3804 ms · slower path 0.51× Polars | ≤12 ms and ≥1.6× | ❌ Miss |
| NumPy float64 view | 0.000677 ms · shared storage | ≤1.5 ms | ✅ Pass |
| Build peak RSS | 84.16 MB · 75.72% / 73.78% saved | ≤95 MB and ≥70% vs each | ✅ Pass |
| Scaled expression | 2.6896 ms · 4.99× NumPy | ≤8 ms and ≥5.5× with no temporary tensor | ❌ Miss |
| Filter + group sum | 2.1422 ms · 5.31× Polars | ≤18 ms and faster than Polars | ✅ Pass |
| Slowest metadata lookup | 0.000157 ms | ≤0.001 ms | ✅ Pass |

RSS savings compare against pandas and Polars, in that order. The NumPy view check borrows an existing vector. Building a compressed frame is separate.

[Raw measurements](trials.json) · [Runner](compare_all.py) · [Project](../README.md)

## Fused expressions

| Task | Engine | p50 ms | p95 ms | Peak RSS MB | Reference / VT | RSS saved by VT |
|---|---|---:|---:|---:|---:|---:|
| scaled | numpy | 13.423541 | 14.373919 | 835.32 | 4.991× | 18.91% |
| scaled | velotensor | 2.689646 | 2.862048 | 677.35 | — | — |
| combined | numpy | 29.702438 | 31.839657 | 995.66 | 7.664× | 31.95% |
| combined | velotensor | 3.875458 | 4.056329 | 677.49 | — | — |

## NumPy view

| Task | Engine | p50 ms | p95 ms | Peak RSS MB | Reference / VT | RSS saved by VT |
|---|---|---:|---:|---:|---:|---:|
| zero_copy | numpy | 0.000010 | 0.000011 | 114.72 | 0.014× | -1.50% |
| zero_copy | velotensor | 0.000677 | 0.000718 | 116.44 | — | — |

## Resident NumPy inputs

| Task | Engine | p50 ms | p95 ms | Peak RSS MB | Reference / VT | RSS saved by VT |
|---|---|---:|---:|---:|---:|---:|
| build | pandas | 0.018584 | 0.024750 | 342.43 | 0.007× | 8.84% |
| build | polars | 0.009583 | 0.011925 | 311.66 | 0.004× | -0.16% |
| build | velotensor | 2.725855 | 2.975893 | 312.15 | — | — |
| build_sum | pandas | 1.025271 | 1.184873 | 342.93 | 0.351× | 7.86% |
| build_sum | polars | 1.001896 | 1.283094 | 311.77 | 0.343× | -1.35% |
| build_sum | velotensor | 2.917937 | 3.296902 | 315.97 | — | — |
| sum | pandas | 0.978313 | 1.093930 | 343.15 | — | 9.05% |
| sum | polars | 0.932312 | 1.089862 | 311.87 | — | -0.07% |
| sum | velotensor | 0.000141 | 0.000165 | 312.08 | — | — |
| filter_group | pandas | 20.904354 | 22.821376 | 498.86 | 9.742× | 35.20% |
| filter_group | polars | 11.916083 | 13.143187 | 603.80 | 5.553× | 46.47% |
| filter_group | velotensor | 2.145875 | 2.278744 | 323.24 | — | — |
| group | pandas | 33.092438 | 34.166819 | 537.87 | 2.672× | 36.77% |
| group | polars | 19.716333 | 24.648026 | 439.80 | 1.592× | 22.67% |
| group | velotensor | 12.383520 | 13.227160 | 340.12 | — | — |
| filter | pandas | 11.052542 | 13.869188 | 461.31 | 20.616× | 32.01% |
| filter | polars | 2.197938 | 2.569485 | 494.29 | 4.100× | 36.54% |
| filter | velotensor | 0.536104 | 0.610265 | 313.66 | — | — |

## File batches

| Task | Engine | p50 ms | p95 ms | Peak RSS MB | Reference / VT | RSS saved by VT |
|---|---|---:|---:|---:|---:|---:|
| build | pandas | 16.585709 | 18.423017 | 346.67 | 3.786× | 77.21% |
| build | polars | 16.525854 | 18.166332 | 320.98 | 3.773× | 75.38% |
| build | velotensor | 4.380396 | 5.687813 | 79.02 | — | — |
| build | vt-hint | 4.239563 | 5.197785 | 76.01 | — | — |
| build_sum | pandas | 17.434104 | 22.597826 | 353.96 | 4.156× | 78.68% |
| build_sum | polars | 17.397583 | 19.330287 | 316.83 | 4.148× | 76.18% |
| build_sum | velotensor | 4.194605 | 5.081025 | 75.48 | — | — |
| build_sum | vt-hint | 4.185625 | 4.861967 | 76.30 | — | — |
| sum | pandas | 0.912313 | 0.971671 | 344.59 | — | 79.28% |
| sum | polars | 0.913896 | 0.995948 | 312.18 | — | 77.13% |
| sum | velotensor | 0.000135 | 0.000139 | 71.40 | — | — |
| sum | vt-hint | 0.000142 | 0.000150 | 72.17 | — | — |
| mean | pandas | 3.526917 | 3.739656 | 344.80 | — | 79.06% |
| mean | polars | 1.131146 | 1.286420 | 312.74 | — | 76.92% |
| mean | velotensor | 0.000137 | 0.000140 | 72.19 | — | — |
| mean | vt-hint | 0.000138 | 0.000143 | 72.74 | — | — |
| min | pandas | 1.133792 | 1.321829 | 345.16 | — | 79.06% |
| min | polars | 1.229396 | 1.420417 | 312.71 | — | 76.88% |
| min | velotensor | 0.000142 | 0.000146 | 72.29 | — | — |
| min | vt-hint | 0.000143 | 0.000184 | 72.32 | — | — |
| max | pandas | 1.036542 | 1.384008 | 344.34 | — | 78.87% |
| max | polars | 1.284521 | 1.434473 | 313.98 | — | 76.83% |
| max | velotensor | 0.000157 | 0.000177 | 72.76 | — | — |
| max | vt-hint | 0.000160 | 0.000182 | 72.40 | — | — |
| filter_group | pandas | 20.224104 | 22.633909 | 500.78 | 9.441× | 83.98% |
| filter_group | polars | 11.373729 | 12.915681 | 620.49 | 5.309× | 87.07% |
| filter_group | velotensor | 2.142250 | 2.280459 | 80.20 | — | — |
| filter_group | vt-hint | 2.228312 | 2.495846 | 82.05 | — | — |
| group | pandas | 33.248354 | 37.062587 | 539.30 | 2.432× | 82.31% |
| group | polars | 21.254646 | 25.270392 | 442.07 | 1.554× | 78.42% |
| group | velotensor | 13.673959 | 14.693743 | 95.40 | — | — |
| group | vt-hint | 13.936979 | 14.435597 | 95.19 | — | — |
| inner | pandas | 86.011625 | 93.538345 | 770.72 | 8.529× | 84.37% |
| inner | polars | 27.799771 | 34.467088 | 976.78 | 2.757× | 87.67% |
| inner | velotensor | 10.084312 | 19.744436 | 120.44 | — | — |
| inner | vt-hint | 8.092313 | 13.588525 | 117.01 | — | — |
| left | pandas | 54.938229 | 58.134606 | 613.43 | 14.870× | 81.98% |
| left | polars | 50.562792 | 60.189290 | 696.93 | 13.686× | 84.14% |
| left | velotensor | 3.694479 | 4.204554 | 110.54 | — | — |
| left | vt-hint | 3.659271 | 4.086548 | 110.28 | — | — |

## Audit scope

- Each combination runs in a fresh process. Frame measurements have one warmup and tensor expressions have three. Borrowing and VeloTensor metadata calls average 256 invocations per timed interval for clock resolution. Comparisons use unrounded medians.
- The NumPy view case uses an existing contiguous float64 vector and verifies shared memory. The resident frame case compresses three integer columns. pandas and Polars can reuse these input buffers.
- File tasks include the same native int64 files generated once outside the workers. VeloTensor uses parallel bounded reads via `from_files`. The vt-hint variant supplies the row count. File size is available to both. pandas and Polars use NumPy file batches and preallocated final columns. Reader and encoding costs are included together in build and build_sum. Other tasks start with ready frames.
- The fixture uses seed 2026, sequential timestamps, keys from 0 through 4095 and values from −500 through 499. Filter keeps values ≥250. Groups are sorted by key with integer sums. The right table has 3072 unique keys. Ordered integer outputs are checked by full normalized hashes. Scalar results are checked against pandas. A view retains its source and export is outside timing.
- Scaled computes `(a * 2.5 + b) / sqrt(c)` and combined computes `sqrt(abs(a*b-c)+0.25)/(1+a+b*c)`. All elements are compared with NumPy after timing. Scaled maximum absolute error was 0.
- A separate warm scaled evaluation reused the output and recorded 0 bytes in Rust allocations of at least 160,000,000 bytes. This tests full-size intermediate arrays only. DAG metadata, scheduler overhead and smaller allocations are outside that counter. Peak RSS includes imports, setup, warmups and timed outputs in decimal MB.
- The [Python iterator comparison](check_hint.py) ([raw trials](hint-trials.json)) uses `from_batches`. Do not extrapolate native file latency to Python producers or network streams.
