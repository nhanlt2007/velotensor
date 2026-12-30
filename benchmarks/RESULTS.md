# VeloTensor performance audit

VeloTensor is an **Audit-First SIMD Compute Kernel** for selected workloads alongside NumPy, pandas and Polars. See [What Is Core vs. Delegated](../README.md#what-is-core-vs-delegated) and the [dispatch audit](#replacement_readiness).

VeloTensor medians for 10 million rows. Rayon used **6 threads** for compute and **6 threads** for I/O. The audit at `c3be140` used **7 threads**. The reference suite below records its own settings.

| Measurement | p50 (ms) | Timed work |
|---|---:|---|
| Cached Sum | 0.000188 | O(1) metadata lookup on a clean integer column |
| Uncached Sum | 3.346854 | Full scan of compressed values with i128 accumulation |
| I/O end-to-end | 4.079146 | Open files, read via vt.file_batches and build compressed columns |
| Compute-only | 2.895688 | Build compressed columns from preloaded arrays, excluding file reads |

Each row is timed independently. Cached lookup measures metadata access. Use the uncached row for scan comparisons.

Source revisions for the reference suite and compute matrix were `1fb66e035312` and `1fb66e035312` respectively. See the raw JSON for extension digests and compiler versions.

## Reference suite

Darwin arm64 · Python 3.14.7 · numpy 2.6.0 · pandas 3.1.2 · polars 2.2.0 · velotensor 0.1.0 · Rayon threads 6

Host load average (one minute) at start and finish was 3.00 and 2.79 on 15 logical CPUs. Concurrent work can affect these sequential measurements.

6,400 timed trials, 100 per case. Tables show median wall time for 10,000,000 rows or 20,000,000 elements for fused math. All file comparisons use the same parallel `vt.file_batches` iterator. Build includes file opening, reads and frame construction. The gates also check VeloTensor’s direct file reader without a hint. Both paths must pass.

An additional 600 trials cover sequential `np.fromfile` and direct reads. Direct reads run immediately after parallel builds on the same files. The sequential controls use the original Python producer.

| Build control | Median ms | Peak RSS MB |
|---|---:|---:|
| Sequential pandas | 16.040021 | 344.69 |
| Sequential Polars | 16.806792 | 312.26 |
| Sequential VeloTensor | 15.735313 | 78.48 |
| Sequential VeloTensor with hint | 15.587521 | 76.37 |
| Direct from_files | 4.151480 | 75.25 |
| Direct from_files with hint | 4.139520 | 77.68 |

| Acceptance check | Measured | Required | Status |
|---|---|---|---|
| Batch build | iterator 4.1557 ms · native 4.1515 ms · slower path 1.85× Polars | ≤12 ms and ≥1.6× | ✅ Pass |
| NumPy float64 view | 0.000729 ms · shared storage | ≤1.5 ms | ✅ Pass |
| Build peak RSS | 76.51 MB · 79.48% / 77.53% saved | ≤95 MB and ≥70% vs each | ✅ Pass |
| Scaled expression | 2.5215 ms · 5.55× NumPy | ≤8 ms and ≥5.5× with no temporary tensor | ✅ Pass |
| Filter + group sum | 2.6638 ms · 3.65× Polars | ≤18 ms and faster than Polars | ✅ Pass |
| Slowest metadata lookup | 0.000190 ms | ≤0.001 ms | ✅ Pass |

RSS savings compare against pandas and Polars, in that order. The NumPy view check borrows an existing vector. Building a compressed frame is separate.

[Raw measurements](trials.json) · [Runner](compare_all.py) · [Project](../README.md)

## Fused expressions

| Task | Engine | p50 ms | p95 ms | Peak RSS MB | Reference / VT | RSS saved by VT |
|---|---|---:|---:|---:|---:|---:|
| scaled | numpy | 14.006396 | 16.522774 | 837.84 | 5.555× | 18.88% |
| scaled | velotensor | 2.521500 | 2.760325 | 679.66 | — | — |
| combined | numpy | 29.174250 | 30.408225 | 997.82 | 4.284× | 31.88% |
| combined | velotensor | 6.810270 | 7.141301 | 679.71 | — | — |

## NumPy view

| Task | Engine | p50 ms | p95 ms | Peak RSS MB | Reference / VT | RSS saved by VT |
|---|---|---:|---:|---:|---:|---:|
| zero_copy | numpy | 0.000010 | 0.000013 | 115.69 | 0.014× | -1.54% |
| zero_copy | velotensor | 0.000729 | 0.000761 | 117.47 | — | — |

## Resident NumPy inputs

| Task | Engine | p50 ms | p95 ms | Peak RSS MB | Reference / VT | RSS saved by VT |
|---|---|---:|---:|---:|---:|---:|
| build | pandas | 0.020500 | 0.025236 | 343.05 | 0.007× | 6.90% |
| build | polars | 0.010666 | 0.011719 | 311.61 | 0.004× | -2.49% |
| build | velotensor | 2.740771 | 3.318494 | 319.37 | — | — |
| build_sum | pandas | 1.113605 | 1.229797 | 343.64 | 0.428× | 8.94% |
| build_sum | polars | 0.964708 | 1.041773 | 311.75 | 0.371× | -0.37% |
| build_sum | velotensor | 2.600354 | 2.742776 | 312.92 | — | — |
| sum | pandas | 0.904521 | 0.965278 | 344.05 | — | 8.94% |
| sum | polars | 0.867042 | 0.934495 | 312.03 | — | -0.40% |
| sum | velotensor | 0.000173 | 0.000200 | 313.29 | — | — |
| filter_group | pandas | 19.439729 | 20.043077 | 499.29 | 7.297× | 35.61% |
| filter_group | polars | 10.137708 | 11.233021 | 621.71 | 3.805× | 48.29% |
| filter_group | velotensor | 2.663979 | 2.918873 | 321.50 | — | — |
| group | pandas | 32.629688 | 34.209667 | 538.18 | 1.630× | 38.04% |
| group | polars | 24.814125 | 26.154356 | 480.94 | 1.240× | 30.67% |
| group | velotensor | 20.015729 | 21.759108 | 333.45 | — | — |
| filter | pandas | 10.898104 | 11.227388 | 461.42 | 16.845× | 31.87% |
| filter | polars | 2.198188 | 2.446117 | 511.54 | 3.398× | 38.54% |
| filter | velotensor | 0.646979 | 0.686133 | 314.38 | — | — |

## File batches

| Task | Engine | p50 ms | p95 ms | Peak RSS MB | Reference / VT | RSS saved by VT |
|---|---|---:|---:|---:|---:|---:|
| build | pandas | 7.175771 | 7.675704 | 372.87 | 1.727× | 79.48% |
| build | polars | 7.700500 | 7.914002 | 340.53 | 1.853× | 77.53% |
| build | velotensor | 4.155729 | 4.574525 | 76.51 | — | — |
| build | vt-hint | 4.148791 | 4.523710 | 75.07 | — | — |
| build_sum | pandas | 8.969250 | 9.233506 | 370.38 | 2.149× | 79.63% |
| build_sum | polars | 8.799146 | 8.965192 | 340.79 | 2.108× | 77.86% |
| build_sum | velotensor | 4.174083 | 4.613186 | 75.45 | — | — |
| build_sum | vt-hint | 4.163187 | 4.433090 | 75.35 | — | — |
| sum | pandas | 0.883625 | 0.946963 | 368.54 | — | 79.95% |
| sum | polars | 0.857834 | 0.903571 | 335.48 | — | 77.97% |
| sum | velotensor | 0.000174 | 0.000177 | 73.91 | — | — |
| sum | vt-hint | 0.000175 | 0.000178 | 73.92 | — | — |
| mean | pandas | 3.459001 | 3.491886 | 368.26 | — | 80.01% |
| mean | polars | 0.898562 | 0.950448 | 335.97 | — | 78.08% |
| mean | velotensor | 0.000173 | 0.000175 | 73.63 | — | — |
| mean | vt-hint | 0.000172 | 0.000185 | 73.65 | — | — |
| min | pandas | 0.936646 | 0.999381 | 368.18 | — | 79.93% |
| min | polars | 1.167042 | 1.204958 | 335.68 | — | 77.99% |
| min | velotensor | 0.000180 | 0.000184 | 73.89 | — | — |
| min | vt-hint | 0.000180 | 0.000198 | 73.89 | — | — |
| max | pandas | 0.939979 | 1.003088 | 368.25 | — | 79.93% |
| max | polars | 1.179396 | 1.208381 | 336.04 | — | 78.01% |
| max | velotensor | 0.000190 | 0.000203 | 73.91 | — | — |
| max | vt-hint | 0.000189 | 0.000192 | 74.09 | — | — |
| filter_group | pandas | 19.005501 | 19.723579 | 523.40 | 7.135× | 84.69% |
| filter_group | polars | 9.733167 | 11.351592 | 652.18 | 3.654× | 87.72% |
| filter_group | velotensor | 2.663771 | 2.796229 | 80.12 | — | — |
| filter_group | vt-hint | 2.704271 | 2.866285 | 80.08 | — | — |
| group | pandas | 32.335021 | 33.042044 | 561.84 | 1.686× | 84.21% |
| group | polars | 18.662167 | 22.733823 | 457.11 | 0.973× | 80.59% |
| group | velotensor | 19.175188 | 19.670256 | 88.74 | — | — |
| group | vt-hint | 19.262937 | 19.652052 | 90.78 | — | — |
| inner | pandas | 73.036875 | 73.548838 | 793.40 | 8.308× | 86.60% |
| inner | polars | 15.028396 | 16.178240 | 781.35 | 1.709× | 86.39% |
| inner | velotensor | 8.791334 | 9.116193 | 106.35 | — | — |
| inner | vt-hint | 8.803062 | 9.083776 | 105.27 | — | — |
| left | pandas | 41.633708 | 42.188936 | 628.97 | 8.236× | 83.30% |
| left | polars | 36.334125 | 37.709077 | 621.79 | 7.187× | 83.11% |
| left | velotensor | 5.055271 | 5.320860 | 105.02 | — | — |
| left | vt-hint | 5.006813 | 5.314258 | 103.28 | — | — |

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
| end_to_end_ms / parallel | numpy | 7.114604 | 7.807731 | 7.220135 | 308.593 | 272.695 | 1.744× |
| end_to_end_ms / parallel | pandas | 7.685417 | 7.922764 | 7.702117 | 369.099 | 266.453 | 1.884× |
| end_to_end_ms / parallel | polars | 7.600480 | 7.889927 | 7.611206 | 339.182 | 271.778 | 1.863× |
| end_to_end_ms / parallel | velotensor | 4.079146 | 4.429471 | 4.108480 | 76.382 | 40.780 | — |
| end_to_end_ms / raw | numpy | 12.427375 | 12.941021 | 12.481488 | 274.776 | 239.731 | 0.801× |
| end_to_end_ms / raw | pandas | 12.578458 | 13.066733 | 12.669312 | 342.032 | 240.124 | 0.811× |
| end_to_end_ms / raw | polars | 12.480563 | 12.991167 | 12.560207 | 308.216 | 241.484 | 0.805× |
| end_to_end_ms / raw | velotensor | 15.507313 | 16.036399 | 15.570418 | 310.854 | 275.268 | — |
| end_to_end_ms / csv | numpy | 51.371209 | 56.193830 | 51.933418 | 1400.029 | 1343.275 | 0.922× |
| end_to_end_ms / csv | pandas | 66.273958 | 69.763343 | 66.623753 | 1174.667 | 1072.644 | 1.189× |
| end_to_end_ms / csv | polars | 32.705208 | 36.349759 | 32.759134 | 669.598 | 602.882 | 0.587× |
| end_to_end_ms / csv | velotensor | 55.745875 | 61.148458 | 56.276332 | 1349.222 | 1291.813 | — |
| end_to_end_ms / parquet | numpy | 30.359730 | 33.414777 | 30.937928 | 829.833 | 772.833 | 0.889× |
| end_to_end_ms / parquet | pandas | 29.693751 | 30.871613 | 29.852362 | 753.238 | 651.231 | 0.870× |
| end_to_end_ms / parquet | polars | 8.204438 | 10.664807 | 8.624608 | 609.124 | 542.458 | 0.240× |
| end_to_end_ms / parquet | velotensor | 34.141188 | 36.190210 | 34.288406 | 819.446 | 762.102 | — |
| compute_only_ms | numpy | 0.000125 | 0.000166 | 0.000123 | 275.169 | 0.000 | 0.000× |
| compute_only_ms | pandas | 0.019520 | 0.024548 | 0.020691 | 342.000 | 0.033 | 0.007× |
| compute_only_ms | polars | 0.010208 | 0.011102 | 0.010493 | 308.298 | 1.442 | 0.004× |
| compute_only_ms | velotensor | 2.895688 | 3.028676 | 2.907260 | 309.821 | 33.817 | — |

### Compute matrix

Apple M5 Pro · arm64 · 15 logical CPUs · macOS-27.3.1-arm64-arm-64bit-Mach-O · Python 3.14.7 · Rayon 6 · 100 trials/case

Integer full scans decode compressed values into exact i128 accumulators. The float scan uses Neumaier compensation. Metadata lookup is measured per call over repeated calls to an immutable integer column. No scan speedup is attributed to cached lookup. A dash indicates no comparable reference.

| Case | Engine | p50 | p95 | Mean | Peak | Delta | Reference / VT |
|---|---|---:|---:|---:|---:|---:|---:|
| scaled | numpy | 13.720354 | 14.101232 | 13.790962 | 837.829 | 319.848 | 5.632× |
| scaled | velotensor | 2.436271 | 2.547559 | 2.449058 | 679.576 | 161.579 | — |
| zero_copy | numpy | 0.000010 | 0.000010 | 0.000010 | 115.720 | 0.000 | 0.014× |
| zero_copy | velotensor | 0.000700 | 0.000734 | 0.000704 | 117.457 | 1.196 | — |
| float_sum | numpy | 1.188312 | 1.213783 | 1.174421 | 115.065 | 0.000 | 0.857× |
| float_sum | velotensor | 1.385959 | 1.536937 | 1.398259 | 117.342 | 0.311 | — |
| direct | velotensor | 4.035291 | 4.282098 | 4.055830 | 75.678 | 39.420 | — |
| filter_group | pandas | 19.058896 | 19.646127 | 19.135512 | 523.043 | 155.173 | 6.414× |
| filter_group | polars | 10.460812 | 11.409800 | 10.340788 | 629.490 | 294.191 | 3.521× |
| filter_group | velotensor | 2.971312 | 3.336200 | 3.014380 | 82.608 | 8.651 | — |
| uncached | pandas | 0.942666 | 1.029173 | 0.952926 | 368.312 | 0.000 | 0.282× |
| uncached | polars | 0.899250 | 0.973811 | 0.907033 | 335.430 | 0.000 | 0.269× |
| uncached | velotensor | 3.346854 | 3.624758 | 3.335599 | 74.269 | 0.000 | — |
| sum | velotensor | 0.000188 | 0.000218 | 0.000193 | 73.581 | 0.000 | — |
| mean | velotensor | 0.000191 | 0.000197 | 0.000193 | 73.990 | 0.000 | — |
| min | velotensor | 0.000191 | 0.000203 | 0.000194 | 73.646 | 0.000 | — |
| max | velotensor | 0.000192 | 0.000214 | 0.000198 | 73.974 | 0.000 | — |

Fused Math on 20M float64 elements reached 5.631703× NumPy. The 5.8× cutoff is 2.365578276 ms. The signed gap (VT minus cutoff) is +70.692724 µs. Maximum absolute error was 0. The separate warm allocation check detected 0 bytes of full-size Rust allocations with recycled output storage.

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
