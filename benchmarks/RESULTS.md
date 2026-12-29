# VeloTensor performance audit

Darwin arm64 · Python 3.14.7 · numpy 2.6.0 · pandas 3.1.2 · polars 2.2.0 · velotensor 0.1.0 · Rayon threads 8

Host load average (one minute) at start and finish was 9.19 and 8.29 on 15 logical CPUs. Concurrent work can affect these sequential measurements.

6,400 timed trials, 100 per case. Tables show median wall time for 10,000,000 rows or 20,000,000 elements for fused math. All file comparisons use the same parallel `vt.file_batches` iterator. Build includes file opening, reads and frame construction. The gates also check VeloTensor’s direct file reader without a hint. Both paths must pass.

An additional 600 trials cover sequential `np.fromfile` and direct reads. Direct reads run immediately after parallel builds on the same files. The sequential controls use the original Python producer.

| Build control | Median ms | Peak RSS MB |
|---|---:|---:|
| Sequential pandas | 22.007250 | 351.78 |
| Sequential Polars | 21.498251 | 321.21 |
| Sequential VeloTensor | 20.607125 | 83.26 |
| Sequential VeloTensor with hint | 21.397188 | 81.99 |
| Direct from_files | 4.627562 | 77.45 |
| Direct from_files with hint | 4.629688 | 76.63 |

| Acceptance check | Measured | Required | Status |
|---|---|---|---|
| Batch build | iterator 4.8385 ms · native 4.6276 ms · slower path 1.76× Polars | ≤12 ms and ≥1.6× | ✅ Pass |
| NumPy float64 view | 0.000766 ms · shared storage | ≤1.5 ms | ✅ Pass |
| Build peak RSS | 77.45 MB · 79.57% / 77.66% saved | ≤95 MB and ≥70% vs each | ✅ Pass |
| Scaled expression | 3.3079 ms · 5.55× NumPy | ≤8 ms and ≥5.5× with no temporary tensor | ✅ Pass |
| Filter + group sum | 2.6777 ms · 3.63× Polars | ≤18 ms and faster than Polars | ✅ Pass |
| Slowest metadata lookup | 0.000162 ms | ≤0.001 ms | ✅ Pass |

RSS savings compare against pandas and Polars, in that order. The NumPy view check borrows an existing vector. Building a compressed frame is separate.

[Raw measurements](trials.json) · [Runner](compare_all.py) · [Project](../README.md)

## Fused expressions

| Task | Engine | p50 ms | p95 ms | Peak RSS MB | Reference / VT | RSS saved by VT |
|---|---|---:|---:|---:|---:|---:|
| scaled | numpy | 18.350687 | 19.847058 | 835.85 | 5.548× | 18.89% |
| scaled | velotensor | 3.307855 | 3.822643 | 677.99 | — | — |
| combined | numpy | 40.902604 | 43.176479 | 995.43 | 6.651× | 31.93% |
| combined | velotensor | 6.149562 | 6.799214 | 677.59 | — | — |

## NumPy view

| Task | Engine | p50 ms | p95 ms | Peak RSS MB | Reference / VT | RSS saved by VT |
|---|---|---:|---:|---:|---:|---:|
| zero_copy | numpy | 0.000011 | 0.000012 | 114.59 | 0.014× | -2.16% |
| zero_copy | velotensor | 0.000766 | 0.001180 | 117.06 | — | — |

## Resident NumPy inputs

| Task | Engine | p50 ms | p95 ms | Peak RSS MB | Reference / VT | RSS saved by VT |
|---|---|---:|---:|---:|---:|---:|
| build | pandas | 0.021312 | 0.032483 | 342.36 | 0.006× | 5.47% |
| build | polars | 0.011645 | 0.015558 | 312.00 | 0.004× | -3.72% |
| build | velotensor | 3.309709 | 4.282046 | 323.62 | — | — |
| build_sum | pandas | 1.376625 | 1.786050 | 343.65 | 0.431× | 5.86% |
| build_sum | polars | 1.224770 | 1.631987 | 312.07 | 0.384× | -3.67% |
| build_sum | velotensor | 3.191479 | 4.089325 | 323.52 | — | — |
| sum | pandas | 1.263104 | 1.621907 | 343.13 | — | 8.95% |
| sum | polars | 1.199896 | 1.557805 | 312.12 | — | -0.10% |
| sum | velotensor | 0.000154 | 0.000165 | 312.43 | — | — |
| filter_group | pandas | 24.863021 | 27.477400 | 499.53 | 8.839× | 35.39% |
| filter_group | polars | 15.183312 | 18.346775 | 641.99 | 5.398× | 49.73% |
| filter_group | velotensor | 2.812812 | 3.039919 | 322.75 | — | — |
| group | pandas | 39.913729 | 44.002988 | 538.17 | 2.038× | 37.28% |
| group | polars | 27.833833 | 32.125242 | 454.25 | 1.421× | 25.69% |
| group | velotensor | 19.588229 | 20.436145 | 337.56 | — | — |
| filter | pandas | 13.957354 | 15.508909 | 461.24 | 19.250× | 31.44% |
| filter | polars | 2.723834 | 3.179225 | 515.80 | 3.757× | 38.69% |
| filter | velotensor | 0.725042 | 0.848940 | 316.23 | — | — |

## File batches

| Task | Engine | p50 ms | p95 ms | Peak RSS MB | Reference / VT | RSS saved by VT |
|---|---|---:|---:|---:|---:|---:|
| build | pandas | 8.629167 | 9.711196 | 379.14 | 1.783× | 79.71% |
| build | polars | 8.529730 | 9.689298 | 346.70 | 1.763× | 77.81% |
| build | velotensor | 4.838480 | 5.565898 | 76.92 | — | — |
| build | vt-hint | 4.663958 | 5.183304 | 76.38 | — | — |
| build_sum | pandas | 10.507437 | 11.714173 | 379.91 | 2.411× | 79.24% |
| build_sum | polars | 9.985854 | 11.516649 | 353.06 | 2.291× | 77.66% |
| build_sum | velotensor | 4.357959 | 4.990165 | 78.86 | — | — |
| build_sum | vt-hint | 4.369646 | 4.760408 | 78.95 | — | — |
| sum | pandas | 1.151417 | 1.456488 | 367.30 | — | 79.88% |
| sum | polars | 1.093063 | 1.312061 | 335.68 | — | 77.98% |
| sum | velotensor | 0.000145 | 0.000247 | 73.91 | — | — |
| sum | vt-hint | 0.000145 | 0.000282 | 73.56 | — | — |
| mean | pandas | 3.951354 | 4.150108 | 366.54 | — | 79.93% |
| mean | polars | 1.191646 | 1.338627 | 335.66 | — | 78.08% |
| mean | velotensor | 0.000146 | 0.000180 | 73.58 | — | — |
| mean | vt-hint | 0.000142 | 0.000175 | 73.43 | — | — |
| min | pandas | 1.122291 | 1.486367 | 367.38 | — | 79.97% |
| min | polars | 1.407333 | 1.947567 | 335.86 | — | 78.09% |
| min | velotensor | 0.000161 | 0.000211 | 73.60 | — | — |
| min | vt-hint | 0.000157 | 0.000295 | 73.76 | — | — |
| max | pandas | 1.221875 | 1.509831 | 366.74 | — | 79.77% |
| max | polars | 1.356042 | 1.658440 | 335.72 | — | 77.90% |
| max | velotensor | 0.000162 | 0.000187 | 74.19 | — | — |
| max | vt-hint | 0.000157 | 0.000171 | 74.01 | — | — |
| filter_group | pandas | 24.249896 | 30.316292 | 523.09 | 9.056× | 84.09% |
| filter_group | polars | 9.706979 | 13.105071 | 639.01 | 3.625× | 86.97% |
| filter_group | velotensor | 2.677709 | 2.848666 | 83.25 | — | — |
| filter_group | vt-hint | 2.640354 | 2.833069 | 84.02 | — | — |
| group | pandas | 36.021687 | 37.805344 | 561.59 | 2.019× | 83.09% |
| group | polars | 23.876666 | 26.196790 | 475.79 | 1.338× | 80.04% |
| group | velotensor | 17.844812 | 18.434921 | 94.95 | — | — |
| group | vt-hint | 17.892938 | 18.665289 | 96.35 | — | — |
| inner | pandas | 76.028188 | 79.004992 | 792.08 | 10.020× | 85.71% |
| inner | polars | 17.795083 | 23.362421 | 856.88 | 2.345× | 86.79% |
| inner | velotensor | 7.587896 | 7.834615 | 113.20 | — | — |
| inner | vt-hint | 7.523167 | 8.013371 | 116.08 | — | — |
| left | pandas | 43.429896 | 46.669508 | 628.60 | 9.867× | 82.14% |
| left | polars | 40.573729 | 42.827890 | 691.36 | 9.218× | 83.76% |
| left | velotensor | 4.401437 | 4.572694 | 112.28 | — | — |
| left | vt-hint | 4.474042 | 4.650422 | 110.64 | — | — |

## Audit scope

- Each combination runs in a fresh process. Frame measurements have one warmup and tensor expressions have three. Borrowing and VeloTensor metadata calls average 256 invocations per timed interval for clock resolution. Comparisons use unrounded medians.
- The NumPy view case uses an existing contiguous float64 vector and verifies shared memory. The resident frame case compresses three integer columns. pandas and Polars can reuse these input buffers.
- File tasks include the same native int64 files generated once outside the workers. All three engines call `vt.file_batches` with the same files and ordered batches. The vt-hint variant supplies the row count to `from_batches`. File size is available to all. pandas and Polars copy NumPy views into preallocated final columns. The Python iterator queues ordered NumPy batches. VeloTensor uses the iterator’s indexed Rust consumer to schedule batches dynamically, compressing each column before reusing its scratch buffer. Reader and encoding costs are included together in build and build_sum. Other tasks start with ready frames.
- The fixture uses seed 2026, sequential timestamps, keys from 0 through 4095 and values from −500 through 499. Filter keeps values ≥250. Groups are sorted by key with integer sums. The right table has 3072 unique keys. Ordered integer outputs are checked by full normalized hashes. Scalar results are checked against pandas. A view retains its source and export is outside timing.
- Scaled computes `(a * 2.5 + b) / sqrt(c)` and combined computes `sqrt(abs(a*b-c)+0.25)/(1+a+b*c)`. All elements are compared with NumPy after timing. Scaled maximum absolute error was 0.
- A separate warm scaled evaluation reused the output and recorded 0 bytes in Rust allocations of at least 160,000,000 bytes. This tests full-size intermediate arrays only. DAG metadata, scheduler overhead and smaller allocations are outside that counter. Peak RSS includes imports, setup, warmups and timed outputs in decimal MB.
- The [Python iterator comparison](check_hint.py) ([raw trials](hint-trials.json)) includes sequential `from_batches` and direct `from_files`. Do not extrapolate native file latency to Python producers or network streams.

## Replacement audit

These are separate runs from the reference suite above. Times are milliseconds. RSS is decimal MB. Delta is the process high-water mark after timing minus its pre-warmup high-water mark. Ratios divide the reference median by VeloTensor's.

### File I/O parity

Apple M5 Pro · arm64 · 15 logical CPUs · macOS-27.3.1-arm64-arm-64bit-Mach-O · Python 3.14.7 · Rayon 6 · 100 trials/case

`end_to_end_ms` includes open, read, parsing and frame construction. `compute_only_ms` measures construction from the same preloaded int64 arrays for every format. It is a separate baseline, never a subtraction. NumPy wraps a column mapping. pandas and Polars can borrow inputs. VeloTensor compresses them.

Parallel uses `vt.file_batches` for all engines. Raw reads whole columns with `np.fromfile`. CSV and Parquet use pandas readers, Polars read_csv and scan_parquet().collect(), or **PyArrow fallback** for NumPy and VeloTensor. The files can be in OS cache. Checksums cover every row of the final result.

| Case | Engine | p50 | p95 | Mean | Peak | Delta | Reference / VT |
|---|---|---:|---:|---:|---:|---:|---:|
| end_to_end_ms / parallel | numpy | 7.225501 | 7.438802 | 7.239322 | 307.036 | 271.122 | 1.797× |
| end_to_end_ms / parallel | pandas | 7.372020 | 7.630515 | 7.418723 | 373.113 | 270.598 | 1.834× |
| end_to_end_ms / parallel | polars | 7.252021 | 7.663785 | 7.293600 | 340.460 | 272.892 | 1.804× |
| end_to_end_ms / parallel | velotensor | 4.020604 | 4.374059 | 4.056630 | 75.383 | 39.862 | — |
| end_to_end_ms / raw | numpy | 11.576688 | 12.362015 | 11.717200 | 274.760 | 239.731 | 0.788× |
| end_to_end_ms / raw | pandas | 12.243125 | 12.943439 | 12.266746 | 342.295 | 240.124 | 0.833× |
| end_to_end_ms / raw | polars | 12.088958 | 12.639634 | 12.099263 | 308.511 | 241.467 | 0.823× |
| end_to_end_ms / raw | velotensor | 14.694896 | 15.061803 | 14.737504 | 311.165 | 275.235 | — |
| end_to_end_ms / csv | numpy | 50.413500 | 55.061069 | 51.065703 | 1417.888 | 1361.101 | 0.928× |
| end_to_end_ms / csv | pandas | 64.315334 | 67.367460 | 64.581804 | 1145.635 | 1043.546 | 1.184× |
| end_to_end_ms / csv | polars | 31.232854 | 35.504492 | 31.477187 | 664.355 | 597.606 | 0.575× |
| end_to_end_ms / csv | velotensor | 54.324062 | 58.775239 | 55.600776 | 1435.288 | 1377.960 | — |
| end_to_end_ms / parquet | numpy | 30.692729 | 33.110249 | 30.962918 | 782.860 | 725.778 | 0.905× |
| end_to_end_ms / parquet | pandas | 29.458125 | 30.512262 | 29.606876 | 754.729 | 652.902 | 0.869× |
| end_to_end_ms / parquet | polars | 7.831208 | 10.562702 | 8.320245 | 617.529 | 550.748 | 0.231× |
| end_to_end_ms / parquet | velotensor | 33.917230 | 36.166968 | 34.225659 | 862.896 | 805.601 | — |
| compute_only_ms | numpy | 0.000125 | 0.000167 | 0.000123 | 275.055 | 0.000 | 0.000× |
| compute_only_ms | pandas | 0.019875 | 0.029204 | 0.021858 | 341.950 | 0.066 | 0.007× |
| compute_only_ms | polars | 0.010229 | 0.011243 | 0.010547 | 308.265 | 1.458 | 0.004× |
| compute_only_ms | velotensor | 2.842875 | 2.958331 | 2.854945 | 311.067 | 35.095 | — |

### Compute matrix

Apple M5 Pro · arm64 · 15 logical CPUs · macOS-27.3.1-arm64-arm-64bit-Mach-O · Python 3.14.7 · Rayon 6 · 100 trials/case

Integer full scans decode compressed values into exact i128 accumulators. The float scan uses Neumaier compensation. Metadata lookup is measured per call over repeated calls to an immutable integer column. No scan speedup is attributed to cached lookup. A dash indicates no comparable reference.

| Case | Engine | p50 | p95 | Mean | Peak | Delta | Reference / VT |
|---|---|---:|---:|---:|---:|---:|---:|
| scaled | numpy | 13.655126 | 14.147853 | 13.727375 | 837.911 | 319.832 | 5.632× |
| scaled | velotensor | 2.424562 | 2.516924 | 2.439014 | 679.477 | 161.546 | — |
| zero_copy | numpy | 0.000009 | 0.000010 | 0.000009 | 115.687 | 0.000 | 0.014× |
| zero_copy | velotensor | 0.000657 | 0.000675 | 0.000662 | 117.375 | 1.163 | — |
| float_sum | numpy | 1.138333 | 1.205539 | 1.154077 | 114.983 | 0.000 | 0.835× |
| float_sum | velotensor | 1.363229 | 1.579423 | 1.398568 | 117.375 | 0.328 | — |
| direct | velotensor | 3.860917 | 4.158896 | 3.902752 | 76.038 | 39.780 | — |
| filter_group | pandas | 19.190854 | 20.792998 | 19.451545 | 522.912 | 155.238 | 6.599× |
| filter_group | polars | 9.516750 | 10.992946 | 9.701637 | 630.325 | 294.879 | 3.273× |
| filter_group | velotensor | 2.908021 | 3.195477 | 2.923907 | 81.183 | 7.356 | — |
| uncached | pandas | 0.939312 | 1.027117 | 0.949861 | 367.919 | 0.000 | 0.271× |
| uncached | polars | 0.887729 | 1.016570 | 0.906628 | 335.413 | 0.000 | 0.256× |
| uncached | velotensor | 3.464583 | 3.748477 | 3.462495 | 73.974 | 0.000 | — |
| sum | velotensor | 0.000188 | 0.000201 | 0.000191 | 73.695 | 0.000 | — |
| mean | velotensor | 0.000184 | 0.000194 | 0.000185 | 73.564 | 0.000 | — |
| min | velotensor | 0.000179 | 0.000192 | 0.000180 | 73.908 | 0.000 | — |
| max | velotensor | 0.000186 | 0.000197 | 0.000188 | 74.203 | 0.000 | — |

- Batch <=12 ms and >=1.6x Polars — pass
- Zero copy <=1.5 ms — pass
- Peak <=95 MB and >=70% savings — pass
- Fused <=8 ms, >=5.5x, no full tensor — pass
- Filter <=18 ms and faster than Polars — pass
- Metadata <=0.001 ms — pass
- Shared iterator <=6 ms and >=1.6x Polars — pass
- Peak <=80 MB — pass
- Fused >=5.8x — miss
- Filter <=5 ms — pass
