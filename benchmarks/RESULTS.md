# VeloTensor performance audit

Darwin arm64 · Python 3.14.7 · numpy 2.6.0 · pandas 3.1.2 · polars 2.2.0 · velotensor 0.1.0 · Rayon threads 12

6,400 timed trials, 100 per case. Tables show median wall time for 10,000,000 rows or 20,000,000 elements for fused math. File ingestion uses the native reader without a row hint unless labeled otherwise.

An additional 200 trials measured the Python batch iterator. Without a hint it took 27.690230 ms at 86.88 MB peak RSS. With a hint it took 27.488375 ms at 112.02 MB. Build and memory gates require both unhinted paths to pass. The iterator uses the same NumPy file reads as pandas and Polars.

| Acceptance check | Measured | Required | Status |
|---|---|---|---|
| Batch build | iterator 27.6902 ms · native 4.7444 ms · slower path 0.59× Polars | ≤12 ms and ≥1.6× | ❌ Miss |
| NumPy float64 view | 0.000700 ms · shared storage | ≤1.5 ms | ✅ Pass |
| Build peak RSS | 89.96 MB · 73.85% / 71.17% saved | ≤95 MB and ≥70% vs each | ✅ Pass |
| Scaled expression | 2.6895 ms · 5.27× NumPy | ≤8 ms and ≥5.5× with no temporary tensor | ❌ Miss |
| Filter + group sum | 7.1612 ms · 1.45× Polars | ≤18 ms and faster than Polars | ✅ Pass |
| Slowest metadata lookup | 0.000150 ms | ≤0.001 ms | ✅ Pass |

RSS savings compare against pandas and Polars, in that order. The NumPy view check borrows an existing vector. Building a compressed frame is separate.

[Raw measurements](trials.json) · [Runner](compare_all.py) · [Project](../README.md)

## Fused expressions

| Task | Engine | p50 ms | p95 ms | Peak RSS MB | Reference / VT | RSS saved by VT |
|---|---|---:|---:|---:|---:|---:|
| scaled | numpy | 14.169333 | 15.323290 | 835.32 | 5.268× | 18.92% |
| scaled | velotensor | 2.689500 | 2.997313 | 677.28 | — | — |
| combined | numpy | 30.249938 | 32.510640 | 995.38 | 7.521× | 31.94% |
| combined | velotensor | 4.021833 | 4.418010 | 677.46 | — | — |

## NumPy view

| Task | Engine | p50 ms | p95 ms | Peak RSS MB | Reference / VT | RSS saved by VT |
|---|---|---:|---:|---:|---:|---:|
| zero_copy | numpy | 0.000010 | 0.000010 | 114.64 | 0.014× | -1.92% |
| zero_copy | velotensor | 0.000700 | 0.000734 | 116.83 | — | — |

## Resident NumPy inputs

| Task | Engine | p50 ms | p95 ms | Peak RSS MB | Reference / VT | RSS saved by VT |
|---|---|---:|---:|---:|---:|---:|
| build | pandas | 0.019563 | 0.023792 | 342.38 | 0.005× | 8.47% |
| build | polars | 0.010125 | 0.010800 | 311.57 | 0.003× | -0.58% |
| build | velotensor | 3.835187 | 4.075406 | 313.39 | — | — |
| build_sum | pandas | 1.024167 | 1.153357 | 342.87 | 0.260× | 8.22% |
| build_sum | polars | 0.929417 | 1.075035 | 311.74 | 0.236× | -0.95% |
| build_sum | velotensor | 3.932375 | 4.150102 | 314.69 | — | — |
| sum | pandas | 0.953083 | 1.112498 | 342.77 | — | 8.98% |
| sum | polars | 0.893125 | 1.010443 | 311.66 | — | -0.11% |
| sum | velotensor | 0.000145 | 0.000152 | 312.00 | — | — |
| filter_group | pandas | 19.463583 | 19.819123 | 498.61 | 2.834× | 33.59% |
| filter_group | polars | 10.168624 | 11.882535 | 621.61 | 1.481× | 46.73% |
| filter_group | velotensor | 6.868187 | 9.519535 | 331.12 | — | — |
| group | pandas | 32.865958 | 33.823856 | 537.62 | 2.415× | 36.83% |
| group | polars | 19.429125 | 22.054832 | 434.78 | 1.428× | 21.89% |
| group | velotensor | 13.607000 | 14.365433 | 339.61 | — | — |
| filter | pandas | 10.957938 | 11.317795 | 461.03 | 21.740× | 31.86% |
| filter | polars | 2.190771 | 2.526484 | 478.90 | 4.346× | 34.41% |
| filter | velotensor | 0.504042 | 0.575532 | 314.13 | — | — |

## File batches

| Task | Engine | p50 ms | p95 ms | Peak RSS MB | Reference / VT | RSS saved by VT |
|---|---|---:|---:|---:|---:|---:|
| build | pandas | 16.433854 | 16.926571 | 344.05 | 3.464× | 73.85% |
| build | polars | 16.358187 | 16.744454 | 312.08 | 3.448× | 71.17% |
| build | velotensor | 4.744354 | 4.975707 | 89.96 | — | — |
| build | vt-hint | 4.737083 | 4.955046 | 102.42 | — | — |
| build_sum | pandas | 17.920437 | 18.357646 | 344.69 | 3.728× | 73.97% |
| build_sum | polars | 17.573459 | 18.195102 | 317.54 | 3.656× | 71.74% |
| build_sum | velotensor | 4.806667 | 5.029154 | 89.74 | — | — |
| build_sum | vt-hint | 4.803145 | 5.179002 | 90.29 | — | — |
| sum | pandas | 0.938979 | 1.011385 | 344.88 | — | 79.11% |
| sum | polars | 0.904459 | 1.017158 | 312.15 | — | 76.92% |
| sum | velotensor | 0.000136 | 0.000140 | 72.04 | — | — |
| sum | vt-hint | 0.000138 | 0.000143 | 71.35 | — | — |
| mean | pandas | 3.479375 | 3.513237 | 344.51 | — | 79.52% |
| mean | polars | 0.956500 | 1.060740 | 312.10 | — | 77.40% |
| mean | velotensor | 0.000133 | 0.000136 | 70.55 | — | — |
| mean | vt-hint | 0.000134 | 0.000139 | 71.27 | — | — |
| min | pandas | 0.994229 | 1.133507 | 344.56 | — | 79.28% |
| min | polars | 1.191750 | 1.481027 | 312.43 | — | 77.15% |
| min | velotensor | 0.000141 | 0.000148 | 71.40 | — | — |
| min | vt-hint | 0.000138 | 0.000149 | 71.39 | — | — |
| max | pandas | 0.992729 | 1.122810 | 344.62 | — | 79.32% |
| max | polars | 1.176979 | 1.211693 | 312.43 | — | 77.19% |
| max | velotensor | 0.000150 | 0.000161 | 71.25 | — | — |
| max | vt-hint | 0.000147 | 0.000159 | 71.35 | — | — |
| filter_group | pandas | 19.498625 | 19.954213 | 500.38 | 2.723× | 82.48% |
| filter_group | polars | 10.354875 | 11.461792 | 622.69 | 1.446× | 85.92% |
| filter_group | velotensor | 7.161188 | 7.429752 | 87.65 | — | — |
| filter_group | vt-hint | 7.140167 | 7.378721 | 84.46 | — | — |
| group | pandas | 32.844125 | 34.872562 | 539.34 | 2.380× | 81.96% |
| group | polars | 19.663417 | 22.187392 | 436.76 | 1.425× | 77.73% |
| group | velotensor | 13.802146 | 20.688880 | 97.29 | — | — |
| group | vt-hint | 15.510583 | 22.205197 | 97.58 | — | — |
| inner | pandas | 73.496604 | 81.966432 | 773.83 | 13.692× | 86.29% |
| inner | polars | 14.365855 | 15.735613 | 720.68 | 2.676× | 85.28% |
| inner | velotensor | 5.367771 | 5.618104 | 106.12 | — | — |
| inner | vt-hint | 5.444063 | 5.717332 | 107.07 | — | — |
| left | pandas | 41.479000 | 47.318221 | 606.47 | 13.291× | 81.76% |
| left | polars | 37.451333 | 39.616938 | 627.83 | 12.000× | 82.38% |
| left | velotensor | 3.120917 | 3.527767 | 110.61 | — | — |
| left | vt-hint | 3.110583 | 3.274675 | 105.41 | — | — |

## Audit scope

- Each combination runs in a fresh process. Frame measurements have one warmup and tensor expressions have three. Borrowing and VeloTensor metadata calls average 256 invocations per timed interval for clock resolution. Comparisons use unrounded medians.
- The NumPy view case uses an existing contiguous float64 vector and verifies shared memory. The resident frame case compresses three integer columns. pandas and Polars can reuse these input buffers.
- File tasks include the same native int64 files generated once outside the workers. VeloTensor uses parallel bounded reads via `from_files`. The vt-hint variant supplies the row count. File size is available to both. pandas and Polars use NumPy file batches and preallocated final columns. Reader and encoding costs are included together in build and build_sum. Other tasks start with ready frames.
- The fixture uses seed 2026, sequential timestamps, keys from 0 through 4095 and values from −500 through 499. Filter keeps values ≥250. Groups are sorted by key with integer sums. The right table has 3072 unique keys. Ordered integer outputs are checked by full normalized hashes. Scalar results are checked against pandas. A view retains its source and export is outside timing.
- Scaled computes `(a * 2.5 + b) / sqrt(c)` and combined computes `sqrt(abs(a*b-c)+0.25)/(1+a+b*c)`. All elements are compared with NumPy after timing. Scaled maximum absolute error was 0.
- A separate warm scaled evaluation reused the output and recorded 0 bytes in Rust allocations of at least 160,000,000 bytes. This tests full-size intermediate arrays only. DAG metadata, scheduler overhead and smaller allocations are outside that counter. Peak RSS includes imports, setup, warmups and timed outputs in decimal MB.
- The [Python iterator comparison](check_hint.py) ([raw trials](hint-trials.json)) uses `from_batches`. Do not extrapolate native file latency to Python producers or network streams.
