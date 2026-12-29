# VeloTensor performance audit

Darwin arm64 · Python 3.14.7 · numpy 2.6.0 · pandas 3.1.2 · polars 2.2.0 · velotensor 0.1.0 · Rayon threads 8

Host load average (one minute) at start and finish was 5.76 and 49.84 on 15 logical CPUs. Concurrent work can affect these sequential measurements.

6,400 timed trials, 100 per case. Tables show median wall time for 10,000,000 rows or 20,000,000 elements for fused math. All file comparisons use the same parallel `vt.file_batches` iterator. Build includes file opening, reads and frame construction. The gates also check VeloTensor’s direct file reader without a hint. Both paths must pass.

An additional 600 trials cover sequential `np.fromfile` and direct reads. The sequential controls use the original Python producer.

| Build control | Median ms | Peak RSS MB |
|---|---:|---:|
| Sequential pandas | 38.213479 | 349.54 |
| Sequential Polars | 38.758104 | 319.90 |
| Sequential VeloTensor | 61.394166 | 83.10 |
| Sequential VeloTensor with hint | 71.485937 | 81.84 |
| Direct from_files | 10.923209 | 78.27 |
| Direct from_files with hint | 10.664500 | 79.23 |

| Acceptance check | Measured | Required | Status |
|---|---|---|---|
| Batch build | iterator 3.8430 ms · native 10.9232 ms · slower path 0.70× Polars | ≤12 ms and ≥1.6× | ❌ Miss |
| NumPy float64 view | 0.000702 ms · shared storage | ≤1.5 ms | ✅ Pass |
| Build peak RSS | 78.27 MB · 78.96% / 77.16% saved | ≤95 MB and ≥70% vs each | ✅ Pass |
| Scaled expression | 2.9032 ms · 5.33× NumPy | ≤8 ms and ≥5.5× with no temporary tensor | ❌ Miss |
| Filter + group sum | 5.7986 ms · 2.36× Polars | ≤18 ms and faster than Polars | ✅ Pass |
| Slowest metadata lookup | 0.000148 ms | ≤0.001 ms | ✅ Pass |

RSS savings compare against pandas and Polars, in that order. The NumPy view check borrows an existing vector. Building a compressed frame is separate.

[Raw measurements](trials.json) · [Runner](compare_all.py) · [Project](../README.md)

## Fused expressions

| Task | Engine | p50 ms | p95 ms | Peak RSS MB | Reference / VT | RSS saved by VT |
|---|---|---:|---:|---:|---:|---:|
| scaled | numpy | 15.486626 | 16.938274 | 835.44 | 5.334× | 18.93% |
| scaled | velotensor | 2.903208 | 3.152563 | 677.27 | — | — |
| combined | numpy | 32.727646 | 40.584089 | 995.46 | 5.833× | 31.96% |
| combined | velotensor | 5.610959 | 5.850877 | 677.28 | — | — |

## NumPy view

| Task | Engine | p50 ms | p95 ms | Peak RSS MB | Reference / VT | RSS saved by VT |
|---|---|---:|---:|---:|---:|---:|
| zero_copy | numpy | 0.000010 | 0.000029 | 114.39 | 0.014× | -2.18% |
| zero_copy | velotensor | 0.000702 | 0.000853 | 116.88 | — | — |

## Resident NumPy inputs

| Task | Engine | p50 ms | p95 ms | Peak RSS MB | Reference / VT | RSS saved by VT |
|---|---|---:|---:|---:|---:|---:|
| build | pandas | 0.020417 | 0.043501 | 342.41 | 0.007× | 8.41% |
| build | polars | 0.010459 | 0.011600 | 311.56 | 0.004× | -0.66% |
| build | velotensor | 2.792437 | 2.930770 | 313.62 | — | — |
| build_sum | pandas | 1.171708 | 1.446250 | 343.16 | 0.431× | 8.68% |
| build_sum | polars | 1.016917 | 1.179100 | 311.97 | 0.374× | -0.46% |
| build_sum | velotensor | 2.719708 | 2.959748 | 313.39 | — | — |
| sum | pandas | 0.891458 | 0.933812 | 342.92 | — | 9.00% |
| sum | polars | 0.888980 | 0.916060 | 311.64 | — | -0.14% |
| sum | velotensor | 0.000135 | 0.000141 | 312.07 | — | — |
| filter_group | pandas | 19.173792 | 19.560483 | 498.79 | 8.311× | 35.61% |
| filter_group | polars | 10.586104 | 11.124677 | 624.97 | 4.589× | 48.61% |
| filter_group | velotensor | 2.306979 | 2.410546 | 321.16 | — | — |
| group | pandas | 32.336166 | 32.530871 | 537.43 | 2.066× | 37.87% |
| group | polars | 18.655833 | 19.930474 | 429.62 | 1.192× | 22.28% |
| group | velotensor | 15.655333 | 16.226402 | 333.92 | — | — |
| filter | pandas | 10.813437 | 11.110844 | 461.06 | 19.193× | 31.93% |
| filter | polars | 2.215229 | 2.511269 | 511.49 | 3.932× | 38.64% |
| filter | velotensor | 0.563396 | 0.620954 | 313.85 | — | — |

## File batches

| Task | Engine | p50 ms | p95 ms | Peak RSS MB | Reference / VT | RSS saved by VT |
|---|---|---:|---:|---:|---:|---:|
| build | pandas | 7.984459 | 8.168990 | 372.00 | 2.078× | 79.19% |
| build | polars | 7.690833 | 8.191362 | 342.69 | 2.001× | 77.40% |
| build | velotensor | 3.843000 | 4.189349 | 77.43 | — | — |
| build | vt-hint | 3.887270 | 4.348140 | 76.69 | — | — |
| build_sum | pandas | 9.047688 | 9.393954 | 374.41 | 2.492× | 79.62% |
| build_sum | polars | 8.447249 | 8.672063 | 346.57 | 2.327× | 77.98% |
| build_sum | velotensor | 3.630625 | 3.948179 | 76.32 | — | — |
| build_sum | vt-hint | 3.575646 | 3.846465 | 77.71 | — | — |
| sum | pandas | 0.943583 | 0.986603 | 367.20 | — | 79.86% |
| sum | polars | 0.883792 | 0.925254 | 335.13 | — | 77.94% |
| sum | velotensor | 0.000139 | 0.000149 | 73.94 | — | — |
| sum | vt-hint | 0.000142 | 0.000146 | 73.78 | — | — |
| mean | pandas | 3.464125 | 3.494410 | 367.38 | — | 79.86% |
| mean | polars | 0.910083 | 0.956752 | 335.23 | — | 77.93% |
| mean | velotensor | 0.000134 | 0.000140 | 73.97 | — | — |
| mean | vt-hint | 0.000136 | 0.000142 | 73.81 | — | — |
| min | pandas | 0.930604 | 0.969067 | 367.18 | — | 79.86% |
| min | polars | 1.169750 | 1.192510 | 335.76 | — | 77.98% |
| min | velotensor | 0.000142 | 0.000145 | 73.94 | — | — |
| min | vt-hint | 0.000139 | 0.000150 | 73.78 | — | — |
| max | pandas | 0.939563 | 0.972030 | 367.38 | — | 79.80% |
| max | polars | 1.172333 | 1.214800 | 335.15 | — | 77.85% |
| max | velotensor | 0.000148 | 0.000157 | 74.22 | — | — |
| max | vt-hint | 0.000146 | 0.000159 | 73.86 | — | — |
| filter_group | pandas | 19.082687 | 19.599237 | 523.03 | 3.291× | 82.99% |
| filter_group | polars | 13.664292 | 54.121745 | 678.18 | 2.356× | 86.88% |
| filter_group | velotensor | 5.798604 | 38.204115 | 88.98 | — | — |
| filter_group | vt-hint | 6.198875 | 16.022716 | 88.42 | — | — |
| group | pandas | 53.607709 | 98.504304 | 562.72 | 1.149× | 82.62% |
| group | polars | 51.545437 | 111.518013 | 474.46 | 1.105× | 79.38% |
| group | velotensor | 46.660979 | 78.077612 | 97.81 | — | — |
| group | vt-hint | 52.145687 | 78.444173 | 95.60 | — | — |
| inner | pandas | 189.046771 | 284.759082 | 784.99 | 9.828× | 83.75% |
| inner | polars | 51.901687 | 99.888837 | 931.91 | 2.698× | 86.31% |
| inner | velotensor | 19.235979 | 49.253482 | 127.53 | — | — |
| inner | vt-hint | 25.837875 | 78.739065 | 128.63 | — | — |
| left | pandas | 92.570500 | 137.751504 | 630.72 | 6.593× | 80.40% |
| left | polars | 87.412250 | 134.579138 | 691.42 | 6.226× | 82.12% |
| left | velotensor | 14.040396 | 56.502665 | 123.62 | — | — |
| left | vt-hint | 12.638917 | 54.654160 | 128.30 | — | — |

## Audit scope

- Each combination runs in a fresh process. Frame measurements have one warmup and tensor expressions have three. Borrowing and VeloTensor metadata calls average 256 invocations per timed interval for clock resolution. Comparisons use unrounded medians.
- The NumPy view case uses an existing contiguous float64 vector and verifies shared memory. The resident frame case compresses three integer columns. pandas and Polars can reuse these input buffers.
- File tasks include the same native int64 files generated once outside the workers. All three engines call `vt.file_batches` with the same files and ordered batches. The vt-hint variant supplies the row count to `from_batches`. File size is available to all. pandas and Polars copy NumPy views into preallocated final columns. The Python iterator queues ordered NumPy batches. VeloTensor uses the iterator’s indexed Rust consumer to schedule batches dynamically, compressing each column before reusing its scratch buffer. Reader and encoding costs are included together in build and build_sum. Other tasks start with ready frames.
- The fixture uses seed 2026, sequential timestamps, keys from 0 through 4095 and values from −500 through 499. Filter keeps values ≥250. Groups are sorted by key with integer sums. The right table has 3072 unique keys. Ordered integer outputs are checked by full normalized hashes. Scalar results are checked against pandas. A view retains its source and export is outside timing.
- Scaled computes `(a * 2.5 + b) / sqrt(c)` and combined computes `sqrt(abs(a*b-c)+0.25)/(1+a+b*c)`. All elements are compared with NumPy after timing. Scaled maximum absolute error was 0.
- A separate warm scaled evaluation reused the output and recorded 0 bytes in Rust allocations of at least 160,000,000 bytes. This tests full-size intermediate arrays only. DAG metadata, scheduler overhead and smaller allocations are outside that counter. Peak RSS includes imports, setup, warmups and timed outputs in decimal MB.
- The [Python iterator comparison](check_hint.py) ([raw trials](hint-trials.json)) includes sequential `from_batches` and direct `from_files`. Do not extrapolate native file latency to Python producers or network streams.
