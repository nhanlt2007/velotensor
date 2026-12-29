# VeloTensor performance audit

Darwin arm64 · Python 3.14.7 · numpy 2.6.0 · pandas 3.1.2 · polars 2.2.0 · velotensor 0.1.0 · Rayon threads 12

Host load average (one minute) at start and finish was 13.88 and 12.94 on 15 logical CPUs. Concurrent work can affect these sequential measurements.

6,400 timed trials, 100 per case. Tables show median wall time for 10,000,000 rows or 20,000,000 elements for fused math. File ingestion uses the native reader without a row hint unless labeled otherwise.

An additional 200 trials measured the Python batch iterator. Without a hint it took 27.808459 ms at 83.43 MB peak RSS. With a hint it took 27.548917 ms at 82.31 MB. Build and memory gates require both unhinted paths to pass. The iterator uses the same NumPy file reads as pandas and Polars.

| Acceptance check | Measured | Required | Status |
|---|---|---|---|
| Batch build | iterator 27.8085 ms · native 5.3360 ms · slower path 0.77× Polars | ≤12 ms and ≥1.6× | ❌ Miss |
| NumPy float64 view | 0.001244 ms · shared storage | ≤1.5 ms | ✅ Pass |
| Build peak RSS | 83.43 MB · 76.26% / 73.94% saved | ≤95 MB and ≥70% vs each | ✅ Pass |
| Scaled expression | 4.5093 ms · 4.66× NumPy | ≤8 ms and ≥5.5× with no temporary tensor | ❌ Miss |
| Filter + group sum | 4.9614 ms · 4.51× Polars | ≤18 ms and faster than Polars | ✅ Pass |
| Slowest metadata lookup | 0.000247 ms | ≤0.001 ms | ✅ Pass |

RSS savings compare against pandas and Polars, in that order. The NumPy view check borrows an existing vector. Building a compressed frame is separate.

[Raw measurements](trials.json) · [Runner](compare_all.py) · [Project](../README.md)

## Fused expressions

| Task | Engine | p50 ms | p95 ms | Peak RSS MB | Reference / VT | RSS saved by VT |
|---|---|---:|---:|---:|---:|---:|
| scaled | numpy | 21.011688 | 23.200641 | 835.86 | 4.660× | 18.90% |
| scaled | velotensor | 4.509292 | 6.539332 | 677.90 | — | — |
| combined | numpy | 48.067312 | 51.203877 | 996.07 | 5.038× | 31.91% |
| combined | velotensor | 9.541125 | 12.337371 | 678.22 | — | — |

## NumPy view

| Task | Engine | p50 ms | p95 ms | Peak RSS MB | Reference / VT | RSS saved by VT |
|---|---|---:|---:|---:|---:|---:|
| zero_copy | numpy | 0.000016 | 0.000017 | 115.08 | 0.013× | -1.42% |
| zero_copy | velotensor | 0.001244 | 0.001391 | 116.72 | — | — |

## Resident NumPy inputs

| Task | Engine | p50 ms | p95 ms | Peak RSS MB | Reference / VT | RSS saved by VT |
|---|---|---:|---:|---:|---:|---:|
| build | pandas | 0.032605 | 0.040833 | 342.92 | 0.007× | 5.98% |
| build | polars | 0.015208 | 0.018610 | 312.56 | 0.003× | -3.15% |
| build | velotensor | 4.786563 | 7.168111 | 322.40 | — | — |
| build_sum | pandas | 1.439938 | 1.596945 | 343.62 | 0.278× | 5.07% |
| build_sum | polars | 1.258021 | 1.501049 | 313.21 | 0.243× | -4.15% |
| build_sum | velotensor | 5.186084 | 7.647152 | 326.21 | — | — |
| sum | pandas | 1.321480 | 1.461965 | 342.88 | — | 8.91% |
| sum | polars | 1.261417 | 1.371649 | 313.66 | — | 0.42% |
| sum | velotensor | 0.000195 | 0.000217 | 312.34 | — | — |
| filter_group | pandas | 31.706833 | 34.046419 | 499.68 | 8.267× | 34.51% |
| filter_group | polars | 17.541666 | 21.606712 | 664.96 | 4.573× | 50.79% |
| filter_group | velotensor | 3.835541 | 5.834433 | 327.25 | — | — |
| group | pandas | 50.661167 | 56.416418 | 537.20 | 2.298× | 37.64% |
| group | polars | 35.962291 | 40.718255 | 447.38 | 1.631× | 25.12% |
| group | velotensor | 22.049917 | 24.966323 | 335.02 | — | — |
| filter | pandas | 14.491041 | 15.289579 | 461.28 | 15.748× | 31.37% |
| filter | polars | 3.016063 | 3.608217 | 553.58 | 3.278× | 42.82% |
| filter | velotensor | 0.920188 | 1.129129 | 316.56 | — | — |

## File batches

| Task | Engine | p50 ms | p95 ms | Peak RSS MB | Reference / VT | RSS saved by VT |
|---|---|---:|---:|---:|---:|---:|
| build | pandas | 21.510292 | 27.528841 | 351.40 | 4.031× | 78.16% |
| build | polars | 21.387291 | 25.901394 | 320.18 | 4.008× | 76.03% |
| build | velotensor | 5.335959 | 6.832451 | 76.74 | — | — |
| build | vt-hint | 5.847333 | 8.308094 | 76.22 | — | — |
| build_sum | pandas | 24.195625 | 28.572002 | 352.06 | 3.654× | 77.50% |
| build_sum | polars | 29.073604 | 34.461984 | 320.13 | 4.390× | 75.25% |
| build_sum | velotensor | 6.622563 | 9.556420 | 79.22 | — | — |
| build_sum | vt-hint | 6.303688 | 8.875610 | 78.17 | — | — |
| sum | pandas | 1.329688 | 1.423306 | 351.14 | — | 79.57% |
| sum | polars | 1.213938 | 1.319268 | 316.56 | — | 77.34% |
| sum | velotensor | 0.000235 | 0.000244 | 71.75 | — | — |
| sum | vt-hint | 0.000223 | 0.000229 | 73.43 | — | — |
| mean | pandas | 5.209708 | 5.499169 | 347.47 | — | 79.63% |
| mean | polars | 1.193958 | 1.294084 | 315.57 | — | 77.57% |
| mean | velotensor | 0.000199 | 0.000298 | 70.80 | — | — |
| mean | vt-hint | 0.000195 | 0.000200 | 71.45 | — | — |
| min | pandas | 1.280729 | 1.423575 | 347.82 | — | 79.12% |
| min | polars | 1.738542 | 1.771583 | 319.28 | — | 77.26% |
| min | velotensor | 0.000208 | 0.000214 | 72.61 | — | — |
| min | vt-hint | 0.000203 | 0.000228 | 71.17 | — | — |
| max | pandas | 1.276563 | 1.396269 | 348.80 | — | 79.69% |
| max | polars | 1.782104 | 1.976976 | 318.54 | — | 77.76% |
| max | velotensor | 0.000247 | 0.000268 | 70.83 | — | — |
| max | vt-hint | 0.000242 | 0.000254 | 71.65 | — | — |
| filter_group | pandas | 33.290521 | 36.336492 | 507.02 | 6.710× | 83.71% |
| filter_group | polars | 22.394084 | 27.420759 | 692.55 | 4.514× | 88.07% |
| filter_group | velotensor | 4.961374 | 6.696779 | 82.61 | — | — |
| filter_group | vt-hint | 5.031000 | 6.186118 | 83.67 | — | — |
| group | pandas | 56.806208 | 61.485430 | 546.03 | 2.030× | 82.88% |
| group | polars | 44.419397 | 52.536837 | 452.25 | 1.587× | 79.32% |
| group | velotensor | 27.982333 | 34.270579 | 93.50 | — | — |
| group | vt-hint | 22.999459 | 27.480448 | 97.44 | — | — |
| inner | pandas | 107.827021 | 116.035885 | 776.68 | 14.533× | 85.19% |
| inner | polars | 23.899375 | 29.614326 | 856.05 | 3.221× | 86.56% |
| inner | velotensor | 7.419396 | 7.770977 | 115.05 | — | — |
| inner | vt-hint | 7.862521 | 8.602440 | 112.79 | — | — |
| left | pandas | 48.144125 | 51.019913 | 606.21 | 10.911× | 81.01% |
| left | polars | 48.347916 | 52.490702 | 691.11 | 10.957× | 83.34% |
| left | velotensor | 4.412520 | 7.530610 | 115.15 | — | — |
| left | vt-hint | 4.279124 | 4.709876 | 108.10 | — | — |

## Audit scope

- Each combination runs in a fresh process. Frame measurements have one warmup and tensor expressions have three. Borrowing and VeloTensor metadata calls average 256 invocations per timed interval for clock resolution. Comparisons use unrounded medians.
- The NumPy view case uses an existing contiguous float64 vector and verifies shared memory. The resident frame case compresses three integer columns. pandas and Polars can reuse these input buffers.
- File tasks include the same native int64 files generated once outside the workers. VeloTensor uses parallel bounded reads via `from_files`. The vt-hint variant supplies the row count. File size is available to both. pandas and Polars use NumPy file batches and preallocated final columns. Reader and encoding costs are included together in build and build_sum. Other tasks start with ready frames.
- The fixture uses seed 2026, sequential timestamps, keys from 0 through 4095 and values from −500 through 499. Filter keeps values ≥250. Groups are sorted by key with integer sums. The right table has 3072 unique keys. Ordered integer outputs are checked by full normalized hashes. Scalar results are checked against pandas. A view retains its source and export is outside timing.
- Scaled computes `(a * 2.5 + b) / sqrt(c)` and combined computes `sqrt(abs(a*b-c)+0.25)/(1+a+b*c)`. All elements are compared with NumPy after timing. Scaled maximum absolute error was 0.
- A separate warm scaled evaluation reused the output and recorded 0 bytes in Rust allocations of at least 160,000,000 bytes. This tests full-size intermediate arrays only. DAG metadata, scheduler overhead and smaller allocations are outside that counter. Peak RSS includes imports, setup, warmups and timed outputs in decimal MB.
- The [Python iterator comparison](check_hint.py) ([raw trials](hint-trials.json)) uses `from_batches`. Do not extrapolate native file latency to Python producers or network streams.
