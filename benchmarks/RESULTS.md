# VeloTensor performance audit

VeloTensor is an **Audit-First SIMD Compute Kernel** for selected workloads alongside NumPy, pandas and Polars. See [What Is Core vs. Delegated](../README.md#what-is-core-vs-delegated) and the [dispatch audit](#replacement_readiness).

These tables describe the snapshot in [trials.json](trials.json). See [Fused Math stability](../README.md#fused-math-stability) for subsequent runs, including missed VIP checks and the rejected kernel experiment.

VeloTensor medians for 10 million rows. Rayon used **6 threads** for compute and **6 threads** for I/O. The audit at `c3be140` used **7 threads**. The reference suite below records its own settings.

| Measurement | p50 (ms) | Timed work |
|---|---:|---|
| Cached Sum | 0.000183 | O(1) metadata lookup on a clean integer column |
| Uncached Sum | 3.489562 | Full scan of compressed values with i128 accumulation |
| I/O end-to-end | 4.042167 | Open files, read via vt.file_batches and build compressed columns |
| Compute-only | 2.827708 | Build compressed columns from preloaded arrays, excluding file reads |

Each row is timed independently. Cached lookup measures metadata access. Use the uncached row for scan comparisons.

Source revisions for the reference suite and compute matrix were `a5b0630c7687` and `a5b0630c7687` respectively. See the raw JSON for extension digests and compiler versions.

## Reference suite

Darwin arm64 · Python 3.14.7 · numpy 2.6.0 · pandas 3.1.2 · polars 2.2.0 · velotensor 0.1.0 · Rayon threads 6

Host load average (one minute) at start and finish was 4.66 and 5.76 on 15 logical CPUs. Concurrent work can affect these sequential measurements.

6,400 timed trials, 100 per case. Tables show median wall time for 10,000,000 rows or 20,000,000 elements for fused math. All file comparisons use the same parallel `vt.file_batches` iterator. Build includes file opening, reads and frame construction. The gates also check VeloTensor’s direct file reader without a hint. Both paths must pass.

An additional 600 trials cover sequential `np.fromfile` and direct reads. Direct reads run immediately after parallel builds on the same files. The sequential controls use the original Python producer.

| Build control | Median ms | Peak RSS MB |
|---|---:|---:|
| Sequential pandas | 16.088333 | 344.59 |
| Sequential Polars | 16.151167 | 314.03 |
| Sequential VeloTensor | 15.093958 | 76.82 |
| Sequential VeloTensor with hint | 15.149812 | 77.35 |
| Direct from_files | 4.130333 | 76.17 |
| Direct from_files with hint | 4.119167 | 74.94 |

| Acceptance check | Measured | Required | Status |
|---|---|---|---|
| Batch build | iterator 4.1751 ms · native 4.1303 ms · slower path 1.82× Polars | ≤12 ms and ≥1.6× | ✅ Pass |
| NumPy float64 view | 0.000703 ms · shared storage | ≤1.5 ms | ✅ Pass |
| Build peak RSS | 76.17 MB · 79.62% / 77.88% saved | ≤95 MB and ≥70% vs each | ✅ Pass |
| Scaled expression | 2.3880 ms · 5.64× NumPy | ≤8 ms and ≥5.5× with no temporary tensor | ✅ Pass |
| Filter + group sum | 2.6066 ms · 3.72× Polars | ≤18 ms and faster than Polars | ✅ Pass |
| Slowest metadata lookup | 0.000191 ms | ≤0.001 ms | ✅ Pass |

RSS savings compare against pandas and Polars, in that order. The NumPy view check borrows an existing vector. Building a compressed frame is separate.

[Raw measurements](trials.json) · [Runner](compare_all.py) · [Project](../README.md)

## Fused expressions

| Task | Engine | p50 ms | p95 ms | Peak RSS MB | Reference / VT | RSS saved by VT |
|---|---|---:|---:|---:|---:|---:|
| scaled | numpy | 13.468667 | 13.814696 | 837.89 | 5.640× | 18.90% |
| scaled | velotensor | 2.388041 | 2.444038 | 679.56 | — | — |
| combined | numpy | 29.466750 | 30.095674 | 997.85 | 4.313× | 31.88% |
| combined | velotensor | 6.832167 | 7.064045 | 679.76 | — | — |

## NumPy view

| Task | Engine | p50 ms | p95 ms | Peak RSS MB | Reference / VT | RSS saved by VT |
|---|---|---:|---:|---:|---:|---:|
| zero_copy | numpy | 0.000009 | 0.000010 | 115.75 | 0.013× | -1.50% |
| zero_copy | velotensor | 0.000703 | 0.000752 | 117.49 | — | — |

## Resident NumPy inputs

| Task | Engine | p50 ms | p95 ms | Peak RSS MB | Reference / VT | RSS saved by VT |
|---|---|---:|---:|---:|---:|---:|
| build | pandas | 0.019083 | 0.022227 | 342.92 | 0.007× | 8.39% |
| build | polars | 0.009645 | 0.010881 | 311.66 | 0.003× | -0.79% |
| build | velotensor | 2.832021 | 2.942065 | 314.13 | — | — |
| build_sum | pandas | 0.982708 | 1.038496 | 343.52 | 0.345× | 8.92% |
| build_sum | polars | 0.882271 | 0.917185 | 311.74 | 0.310× | -0.37% |
| build_sum | velotensor | 2.845020 | 2.949446 | 312.89 | — | — |
| sum | pandas | 0.890667 | 0.925585 | 344.08 | — | 8.86% |
| sum | polars | 0.839854 | 0.884639 | 312.00 | — | -0.51% |
| sum | velotensor | 0.000175 | 0.000185 | 313.61 | — | — |
| filter_group | pandas | 18.894313 | 20.189652 | 499.04 | 7.266× | 35.87% |
| filter_group | polars | 9.402021 | 10.376654 | 609.37 | 3.616× | 47.48% |
| filter_group | velotensor | 2.600334 | 2.886119 | 320.01 | — | — |
| group | pandas | 32.820270 | 35.891690 | 538.28 | 1.661× | 38.13% |
| group | polars | 21.175396 | 28.185704 | 438.50 | 1.072× | 24.05% |
| group | velotensor | 19.762146 | 23.548004 | 333.05 | — | — |
| filter | pandas | 11.085292 | 11.759346 | 461.80 | 17.275× | 31.86% |
| filter | polars | 2.145625 | 2.435818 | 487.82 | 3.344× | 35.50% |
| filter | velotensor | 0.641708 | 0.718795 | 314.65 | — | — |

## File batches

| Task | Engine | p50 ms | p95 ms | Peak RSS MB | Reference / VT | RSS saved by VT |
|---|---|---:|---:|---:|---:|---:|
| build | pandas | 7.824854 | 8.046562 | 373.65 | 1.874× | 79.77% |
| build | polars | 7.581125 | 8.101947 | 344.33 | 1.816× | 78.05% |
| build | velotensor | 4.175083 | 4.668549 | 75.58 | — | — |
| build | vt-hint | 4.102333 | 4.458243 | 75.83 | — | — |
| build_sum | pandas | 8.938375 | 9.297075 | 372.98 | 2.155× | 80.06% |
| build_sum | polars | 8.717271 | 8.953396 | 342.47 | 2.102× | 78.29% |
| build_sum | velotensor | 4.148042 | 4.579579 | 74.37 | — | — |
| build_sum | vt-hint | 4.143875 | 4.581971 | 75.48 | — | — |
| sum | pandas | 0.930750 | 1.026104 | 368.05 | — | 79.98% |
| sum | polars | 0.889833 | 0.983878 | 335.79 | — | 78.06% |
| sum | velotensor | 0.000172 | 0.000181 | 73.68 | — | — |
| sum | vt-hint | 0.000176 | 0.000187 | 74.10 | — | — |
| mean | pandas | 3.481583 | 3.524783 | 368.33 | — | 79.84% |
| mean | polars | 0.935458 | 0.993931 | 335.97 | — | 77.89% |
| mean | velotensor | 0.000173 | 0.000183 | 74.27 | — | — |
| mean | vt-hint | 0.000178 | 0.000192 | 74.35 | — | — |
| min | pandas | 0.948500 | 1.035784 | 368.35 | — | 79.99% |
| min | polars | 1.174500 | 1.211343 | 335.56 | — | 78.04% |
| min | velotensor | 0.000184 | 0.000195 | 73.70 | — | — |
| min | vt-hint | 0.000182 | 0.000186 | 74.06 | — | — |
| max | pandas | 0.952063 | 1.021499 | 367.87 | — | 79.83% |
| max | polars | 1.174542 | 1.212677 | 336.07 | — | 77.92% |
| max | velotensor | 0.000191 | 0.000198 | 74.20 | — | — |
| max | vt-hint | 0.000185 | 0.000195 | 74.30 | — | — |
| filter_group | pandas | 19.370041 | 19.894509 | 523.49 | 7.431× | 84.57% |
| filter_group | polars | 9.706291 | 11.046284 | 639.66 | 3.724× | 87.37% |
| filter_group | velotensor | 2.606604 | 2.690454 | 80.77 | — | — |
| filter_group | vt-hint | 2.626375 | 2.718298 | 79.99 | — | — |
| group | pandas | 32.515980 | 33.050560 | 561.99 | 1.771× | 83.95% |
| group | polars | 19.021250 | 20.627152 | 453.54 | 1.036× | 80.11% |
| group | velotensor | 18.360188 | 18.679282 | 90.21 | — | — |
| group | vt-hint | 18.554459 | 19.765729 | 90.01 | — | — |
| inner | pandas | 73.523833 | 81.777145 | 793.25 | 8.108× | 86.25% |
| inner | polars | 14.819541 | 21.946150 | 789.27 | 1.634× | 86.18% |
| inner | velotensor | 9.067729 | 9.576323 | 109.08 | — | — |
| inner | vt-hint | 8.930749 | 9.203518 | 105.66 | — | — |
| left | pandas | 41.637020 | 43.748852 | 629.34 | 8.244× | 82.78% |
| left | polars | 37.104521 | 43.843979 | 666.99 | 7.346× | 83.76% |
| left | velotensor | 5.050729 | 5.286425 | 108.35 | — | — |
| left | vt-hint | 5.099334 | 5.731552 | 117.37 | — | — |

## Audit scope

- Each combination runs in a fresh process. Frame measurements have one warmup and tensor expressions have three. Borrowing and VeloTensor metadata calls average 256 invocations per timed interval for clock resolution. Comparisons use unrounded medians.
- The NumPy view case uses an existing contiguous float64 vector and verifies shared memory. The resident frame case compresses three integer columns. pandas and Polars can reuse these input buffers.
- File tasks include the same native int64 files generated once outside the workers. All three engines call `vt.file_batches` with the same files and ordered batches. The vt-hint variant supplies the row count to `from_batches`. File size is available to all. pandas and Polars copy NumPy views into preallocated final columns. The Python iterator queues ordered NumPy batches. VeloTensor uses the iterator’s indexed Rust consumer to schedule batches dynamically, compressing each column before reusing its scratch buffer. Reader and encoding costs are included together in build and build_sum. Other tasks start with ready frames.
- The fixture uses seed 2026, sequential timestamps, keys from 0 through 4095 and values from −500 through 499. Filter keeps values ≥250. Groups are sorted by key with integer sums. The right table has 3072 unique keys. Ordered integer outputs are checked by full normalized hashes. Scalar results are checked against pandas. A view retains its source and export is outside timing.
- Scaled computes `(a * 2.5 + b) / sqrt(c)` and combined computes `sqrt(abs(a*b-c)+0.25)/(1+a+b*c)`. All elements are compared with NumPy after timing. Scaled maximum absolute error was 0.
- A separate warm scaled evaluation reused the output and recorded 0 bytes in Rust allocations of at least 160,000,000 bytes. This tests full-size intermediate arrays only. DAG metadata, scheduler overhead and smaller allocations are outside that counter. Peak RSS includes imports, setup, warmups and timed outputs in decimal MB.
- The [Python iterator comparison](check_hint.py) (`controls` in [raw trials](trials.json)) includes sequential `from_batches` and direct `from_files`. Do not extrapolate native file latency to Python producers or network streams.

## Replacement audit

These are separate runs from the reference suite above. Times are milliseconds. RSS is decimal MB. Delta is the process high-water mark after timing minus its pre-warmup high-water mark. Ratios divide the reference median by VeloTensor's.

Historical Rayon settings were **7 threads** at `c3be140` and **6 threads** at `438824f`. The trial metadata below records the actual setting for each run. Changes between those commits include a different worker count.

### replacement_readiness

`REPLACEMENT_VERDICT: READY_FOR_CORE` · core `fallback_count=0`

| Observed path | Count | Audited workloads or API families |
|---|---:|---|
| NATIVE | 8 | `array`, `dot`, `norm`, `matmul / @`, `fused_math`, `filter_groupby`, `file_batches`, `recompute_exact` |
| CACHED_O1 | 1 | `cached_sum` |
| SHIM_MUTABLE | 2 | `set_item`, `append` |
| DELEGATED_FALLBACK | 7 | `compat.ufunc`, `compat.numpy.*`, `compat.linalg.*`, `compat.fft.*`, `compat.random.*`, `compat.pandas`, `compat.polars` |

The [dispatch audit](../tests/test_replacement_audit.py) checks outputs and PyO3 calls or native object types. It counts explicit delegation at the Python compatibility boundary even with warnings disabled. The core comprises the native and cached rows above. The matrix product and `@` form one workload. A clean integer column with a metadata request qualifies for cached lookup. The mutable shims replace snapshots through Rust edits.

Delegated families are positive controls, excluded from the core count. `vt.compat.ufunc` calls a NumPy ufunc. `vt.compat.numpy.*` forwards arbitrary callable paths, including the `linalg`, `fft` and `random` aliases. `vt.compat.pandas` and `vt.compat.polars` accept callbacks and dotted callable paths for operations such as MultiIndex, string or categorical transforms. The counts cover families, not individual backend functions.

Explicit conversions (`as_numpy`, `as_pandas`, `as_polars` and their `compat` aliases), NumPy array coercion, Torch, Arrow and DLPack bridges use external libraries for interchange. They are outside the computational fallback count. CSV and Parquet reader fallbacks are listed separately below.

### File I/O parity

Apple M5 Pro · arm64 · 15 logical CPUs · macOS-27.3.1-arm64-arm-64bit-Mach-O · Python 3.14.7 · Rayon 6 · 100 trials/case

`end_to_end_ms` includes open, read, parsing and frame construction. `compute_only_ms` measures construction from the same preloaded int64 arrays for every format. It is a separate baseline, never a subtraction. NumPy wraps a column mapping. pandas and Polars can borrow inputs. VeloTensor compresses them.

Parallel uses `vt.file_batches` for all engines. Raw reads whole columns with `np.fromfile`. CSV and Parquet use pandas readers, Polars read_csv and scan_parquet().collect(), or **PyArrow fallback** for NumPy and VeloTensor. The files can be in OS cache. Checksums cover every row of the final result.

| Case | Engine | p50 | p95 | Mean | Peak | Delta | Reference / VT |
|---|---|---:|---:|---:|---:|---:|---:|
| end_to_end_ms / parallel | numpy | 7.474813 | 7.733807 | 7.450226 | 311.755 | 275.890 | 1.849× |
| end_to_end_ms / parallel | pandas | 7.643667 | 8.103411 | 7.715693 | 374.309 | 271.679 | 1.891× |
| end_to_end_ms / parallel | polars | 7.394146 | 8.512445 | 7.508982 | 344.998 | 277.545 | 1.829× |
| end_to_end_ms / parallel | velotensor | 4.042167 | 4.506154 | 4.110000 | 74.433 | 38.830 | — |
| end_to_end_ms / raw | numpy | 11.956667 | 12.535346 | 12.039818 | 274.760 | 239.731 | 0.778× |
| end_to_end_ms / raw | pandas | 12.047271 | 12.527787 | 12.131617 | 342.114 | 240.124 | 0.784× |
| end_to_end_ms / raw | polars | 12.607396 | 14.184244 | 12.808746 | 308.314 | 241.517 | 0.820× |
| end_to_end_ms / raw | velotensor | 15.375625 | 15.746173 | 15.417365 | 310.968 | 275.497 | — |
| end_to_end_ms / csv | numpy | 50.379708 | 60.837444 | 52.148399 | 1320.223 | 1263.485 | 0.897× |
| end_to_end_ms / csv | pandas | 65.930749 | 70.626861 | 66.296327 | 1251.361 | 1149.370 | 1.174× |
| end_to_end_ms / csv | polars | 33.302104 | 39.828623 | 34.387189 | 663.175 | 596.509 | 0.593× |
| end_to_end_ms / csv | velotensor | 56.143937 | 61.803723 | 57.011774 | 1433.256 | 1375.617 | — |
| end_to_end_ms / parquet | numpy | 32.576167 | 34.928725 | 32.605955 | 813.302 | 756.548 | 0.951× |
| end_to_end_ms / parquet | pandas | 30.282354 | 34.338377 | 31.172255 | 814.170 | 712.229 | 0.884× |
| end_to_end_ms / parquet | polars | 8.046833 | 9.578596 | 8.166385 | 603.783 | 537.018 | 0.235× |
| end_to_end_ms / parquet | velotensor | 34.239417 | 35.037981 | 34.254879 | 819.118 | 761.758 | — |
| compute_only_ms | numpy | 0.000125 | 0.000127 | 0.000123 | 275.431 | 0.000 | 0.000× |
| compute_only_ms | pandas | 0.019813 | 0.028335 | 0.022006 | 342.213 | 0.098 | 0.007× |
| compute_only_ms | polars | 0.010250 | 0.011717 | 0.010595 | 308.249 | 1.442 | 0.004× |
| compute_only_ms | velotensor | 2.827708 | 2.945035 | 2.832314 | 309.510 | 33.915 | — |

### Compute matrix

Apple M5 Pro · arm64 · 15 logical CPUs · macOS-27.3.1-arm64-arm-64bit-Mach-O · Python 3.14.7 · Rayon 6 · 100 trials/case

Integer full scans decode compressed values into exact i128 accumulators. The float scan uses Neumaier compensation. Metadata lookup is measured per call over repeated calls to an immutable integer column. No scan speedup is attributed to cached lookup. A dash indicates no comparable reference.

| Case | Engine | p50 | p95 | Mean | Peak | Delta | Reference / VT |
|---|---|---:|---:|---:|---:|---:|---:|
| scaled | numpy | 13.732437 | 15.193137 | 13.955401 | 837.796 | 319.848 | 5.632× |
| scaled | velotensor | 2.438292 | 2.565254 | 2.450217 | 679.543 | 161.530 | — |
| zero_copy | numpy | 0.000010 | 0.000010 | 0.000010 | 115.704 | 0.000 | 0.013× |
| zero_copy | velotensor | 0.000722 | 0.000784 | 0.000730 | 117.473 | 1.196 | — |
| float_sum | numpy | 1.186354 | 1.228831 | 1.180864 | 115.114 | 0.000 | 0.860× |
| float_sum | velotensor | 1.380229 | 1.588973 | 1.406230 | 117.391 | 0.344 | — |
| direct | velotensor | 3.926979 | 4.114719 | 3.940628 | 74.957 | 38.683 | — |
| filter_group | pandas | 18.876875 | 19.202771 | 18.966701 | 523.616 | 155.206 | 6.801× |
| filter_group | polars | 9.172062 | 10.346445 | 9.282101 | 637.436 | 301.400 | 3.305× |
| filter_group | velotensor | 2.775437 | 2.907598 | 2.785326 | 80.364 | 5.997 | — |
| uncached | pandas | 0.890709 | 0.938307 | 0.898998 | 368.378 | 0.000 | 0.255× |
| uncached | polars | 0.854562 | 0.882919 | 0.858660 | 335.970 | 0.000 | 0.245× |
| uncached | velotensor | 3.489562 | 3.630592 | 3.480074 | 73.892 | 0.000 | — |
| sum | velotensor | 0.000183 | 0.000193 | 0.000184 | 74.138 | 0.000 | — |
| mean | velotensor | 0.000172 | 0.000182 | 0.000173 | 73.908 | 0.000 | — |
| min | velotensor | 0.000178 | 0.000188 | 0.000179 | 74.383 | 0.000 | — |
| max | velotensor | 0.000190 | 0.000202 | 0.000191 | 73.875 | 0.000 | — |

Fused Math on 20M float64 elements reached 5.631991× NumPy. The 5.8× cutoff is 2.367661552 ms. The signed gap (VT minus cutoff) is +70.629948 µs. Maximum absolute error was 0. The separate warm allocation check detected 0 bytes of full-size Rust allocations with recycled output storage.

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
