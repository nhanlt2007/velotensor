# VeloTensor performance audit

VeloTensor is an **Audit-First SIMD Compute Kernel** for selected workloads alongside NumPy, pandas and Polars. See [What Is Core vs. Delegated](../README.md#what-is-core-vs-delegated) and the [dispatch audit](#replacement_readiness).

VeloTensor medians for 10 million rows. Rayon used **7 threads** for compute and **7 threads** for I/O. The audit at `c3be140` used **7 threads**. The reference suite below records its own settings.

| Measurement | p50 (ms) | Timed work |
|---|---:|---|
| Cached Sum | 0.000194 | O(1) metadata lookup on a clean integer column |
| Uncached Sum | 2.971833 | Full scan of compressed values with i128 accumulation |
| I/O end-to-end | 3.722376 | Open files, read via vt.file_batches and build compressed columns |
| Compute-only | 2.593646 | Build compressed columns from preloaded arrays, excluding file reads |

Each row is timed independently. Cached lookup measures metadata access. Use the uncached row for scan comparisons.

Source revisions for the reference suite and compute matrix were `b9d6c6bd0e9e` and `b9d6c6bd0e9e` respectively. See the raw JSON for extension digests and compiler versions.

## Reference suite

Darwin arm64 · Python 3.14.7 · numpy 2.6.0 · pandas 3.1.2 · polars 2.2.0 · velotensor 0.1.0 · Rayon threads 6

Host load average (one minute) at start and finish was 5.88 and 5.04 on 15 logical CPUs. Concurrent work can affect these sequential measurements.

6,400 timed trials, 100 per case. Tables show median wall time for 10,000,000 rows or 20,000,000 elements for fused math. All file comparisons use the same parallel `vt.file_batches` iterator. Build includes file opening, reads and frame construction. The gates also check VeloTensor’s direct file reader without a hint. Both paths must pass.

An additional 600 trials cover sequential `np.fromfile` and direct reads. Direct reads run immediately after parallel builds on the same files. The sequential controls use the original Python producer.

| Build control | Median ms | Peak RSS MB |
|---|---:|---:|
| Sequential pandas | 15.358166 | 344.57 |
| Sequential Polars | 15.371208 | 312.49 |
| Sequential VeloTensor | 14.545271 | 78.14 |
| Sequential VeloTensor with hint | 14.804334 | 82.71 |
| Direct from_files | 3.983812 | 75.86 |
| Direct from_files with hint | 3.986313 | 75.50 |

| Acceptance check | Measured | Required | Status |
|---|---|---|---|
| Batch build | iterator 4.0086 ms · native 3.9838 ms · slower path 1.85× Polars | ≤12 ms and ≥1.6× | ✅ Pass |
| NumPy float64 view | 0.000707 ms · shared storage | ≤1.5 ms | ✅ Pass |
| Build peak RSS | 76.89 MB · 79.44% / 77.49% saved | ≤95 MB and ≥70% vs each | ✅ Pass |
| Scaled expression | 2.4502 ms · 5.60× NumPy | ≤8 ms and ≥5.5× with no temporary tensor | ✅ Pass |
| Filter + group sum | 2.7532 ms · 3.80× Polars | ≤18 ms and faster than Polars | ✅ Pass |
| Slowest metadata lookup | 0.000186 ms | ≤0.001 ms | ✅ Pass |

RSS savings compare against pandas and Polars, in that order. The NumPy view check borrows an existing vector. Building a compressed frame is separate.

[Raw measurements](trials.json) · [Runner](compare_all.py) · [Project](../README.md)

## Fused expressions

| Task | Engine | p50 ms | p95 ms | Peak RSS MB | Reference / VT | RSS saved by VT |
|---|---|---:|---:|---:|---:|---:|
| scaled | numpy | 13.725521 | 14.166002 | 838.14 | 5.602× | 18.90% |
| scaled | velotensor | 2.450208 | 2.731408 | 679.77 | — | — |
| combined | numpy | 29.749063 | 30.380546 | 997.88 | 4.280× | 31.88% |
| combined | velotensor | 6.950000 | 7.235737 | 679.72 | — | — |

## NumPy view

| Task | Engine | p50 ms | p95 ms | Peak RSS MB | Reference / VT | RSS saved by VT |
|---|---|---:|---:|---:|---:|---:|
| zero_copy | numpy | 0.000009 | 0.000010 | 115.69 | 0.013× | -1.86% |
| zero_copy | velotensor | 0.000707 | 0.000732 | 117.83 | — | — |

## Resident NumPy inputs

| Task | Engine | p50 ms | p95 ms | Peak RSS MB | Reference / VT | RSS saved by VT |
|---|---|---:|---:|---:|---:|---:|
| build | pandas | 0.020250 | 0.024932 | 343.02 | 0.007× | 8.70% |
| build | polars | 0.010354 | 0.011835 | 311.59 | 0.004× | -0.51% |
| build | velotensor | 2.834584 | 2.936700 | 313.18 | — | — |
| build_sum | pandas | 0.989208 | 1.094977 | 343.36 | 0.349× | 8.89% |
| build_sum | polars | 0.880291 | 0.952577 | 311.79 | 0.310× | -0.34% |
| build_sum | velotensor | 2.835521 | 2.947290 | 312.84 | — | — |
| sum | pandas | 0.880667 | 0.921037 | 344.08 | — | 8.95% |
| sum | polars | 0.853230 | 0.887702 | 312.02 | — | -0.40% |
| sum | velotensor | 0.000177 | 0.000181 | 313.28 | — | — |
| filter_group | pandas | 18.977895 | 19.789637 | 499.17 | 6.909× | 35.92% |
| filter_group | polars | 9.142750 | 10.299133 | 619.45 | 3.328× | 48.37% |
| filter_group | velotensor | 2.746812 | 3.005502 | 319.85 | — | — |
| group | pandas | 32.517770 | 34.862775 | 538.48 | 1.667× | 38.61% |
| group | polars | 18.169854 | 20.388206 | 431.93 | 0.932× | 23.47% |
| group | velotensor | 19.501062 | 20.483702 | 330.56 | — | — |
| filter | pandas | 10.664021 | 11.374816 | 461.57 | 16.695× | 31.89% |
| filter | polars | 2.088646 | 2.418092 | 482.92 | 3.270× | 34.90% |
| filter | velotensor | 0.638771 | 0.717993 | 314.39 | — | — |

## File batches

| Task | Engine | p50 ms | p95 ms | Peak RSS MB | Reference / VT | RSS saved by VT |
|---|---|---:|---:|---:|---:|---:|
| build | pandas | 7.836792 | 8.103827 | 373.92 | 1.955× | 79.44% |
| build | polars | 7.410687 | 7.625262 | 341.62 | 1.849× | 77.49% |
| build | velotensor | 4.008646 | 4.394981 | 76.89 | — | — |
| build | vt-hint | 3.976771 | 4.123834 | 75.97 | — | — |
| build_sum | pandas | 9.174188 | 9.694296 | 378.13 | 2.136× | 79.69% |
| build_sum | polars | 8.739646 | 9.048977 | 342.43 | 2.034× | 77.57% |
| build_sum | velotensor | 4.296021 | 5.628917 | 76.79 | — | — |
| build_sum | vt-hint | 4.241000 | 4.745927 | 78.77 | — | — |
| sum | pandas | 0.920125 | 0.988830 | 367.92 | — | 79.83% |
| sum | polars | 0.887375 | 0.948308 | 335.97 | — | 77.91% |
| sum | velotensor | 0.000176 | 0.000186 | 74.20 | — | — |
| sum | vt-hint | 0.000182 | 0.000184 | 73.99 | — | — |
| mean | pandas | 3.468562 | 3.516896 | 367.72 | — | 79.99% |
| mean | polars | 0.942771 | 0.979540 | 335.95 | — | 78.10% |
| mean | velotensor | 0.000172 | 0.000198 | 73.58 | — | — |
| mean | vt-hint | 0.000174 | 0.000194 | 73.97 | — | — |
| min | pandas | 0.984354 | 1.047327 | 368.44 | — | 79.91% |
| min | polars | 1.183480 | 1.225017 | 335.90 | — | 77.97% |
| min | velotensor | 0.000186 | 0.000211 | 74.01 | — | — |
| min | vt-hint | 0.000179 | 0.000190 | 73.89 | — | — |
| max | pandas | 0.969271 | 1.021100 | 368.48 | — | 79.93% |
| max | polars | 1.199750 | 1.575506 | 335.89 | — | 77.98% |
| max | velotensor | 0.000186 | 0.000192 | 73.96 | — | — |
| max | vt-hint | 0.000189 | 0.000195 | 73.96 | — | — |
| filter_group | pandas | 19.031416 | 19.853837 | 522.90 | 6.913× | 84.49% |
| filter_group | polars | 10.473229 | 14.728646 | 645.45 | 3.804× | 87.43% |
| filter_group | velotensor | 2.753166 | 3.013592 | 81.10 | — | — |
| filter_group | vt-hint | 2.800854 | 3.066090 | 82.51 | — | — |
| group | pandas | 32.231104 | 35.586100 | 561.99 | 1.668× | 84.20% |
| group | polars | 18.788750 | 21.223308 | 451.85 | 0.973× | 80.35% |
| group | velotensor | 19.317479 | 19.819789 | 88.77 | — | — |
| group | vt-hint | 19.333604 | 19.775847 | 90.26 | — | — |
| inner | pandas | 72.926792 | 74.787367 | 793.03 | 8.339× | 86.31% |
| inner | polars | 14.383688 | 15.649952 | 776.55 | 1.645× | 86.02% |
| inner | velotensor | 8.745416 | 9.015250 | 108.56 | — | — |
| inner | vt-hint | 8.767563 | 9.155357 | 105.92 | — | — |
| left | pandas | 41.947750 | 44.893193 | 629.28 | 7.965× | 81.53% |
| left | polars | 37.528542 | 40.535510 | 646.12 | 7.126× | 82.01% |
| left | velotensor | 5.266563 | 5.988761 | 116.21 | — | — |
| left | vt-hint | 5.420646 | 5.859673 | 110.56 | — | — |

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

Apple M5 Pro · arm64 · 15 logical CPUs · macOS-27.3.1-arm64-arm-64bit-Mach-O · Python 3.14.7 · Rayon 7 · 100 trials/case

`end_to_end_ms` includes open, read, parsing and frame construction. `compute_only_ms` measures construction from the same preloaded int64 arrays for every format. It is a separate baseline, never a subtraction. NumPy wraps a column mapping. pandas and Polars can borrow inputs. VeloTensor compresses them.

Parallel uses `vt.file_batches` for all engines. Raw reads whole columns with `np.fromfile`. CSV and Parquet use pandas readers, Polars read_csv and scan_parquet().collect(), or **PyArrow fallback** for NumPy and VeloTensor. The files can be in OS cache. Checksums cover every row of the final result.

| Case | Engine | p50 | p95 | Mean | Peak | Delta | Reference / VT |
|---|---|---:|---:|---:|---:|---:|---:|
| end_to_end_ms / parallel | numpy | 7.287458 | 7.791138 | 7.345903 | 307.724 | 272.122 | 1.958× |
| end_to_end_ms / parallel | pandas | 7.773771 | 8.120367 | 7.774888 | 378.683 | 275.907 | 2.088× |
| end_to_end_ms / parallel | polars | 7.500395 | 7.870110 | 7.516097 | 346.210 | 278.577 | 2.015× |
| end_to_end_ms / parallel | velotensor | 3.722376 | 4.166775 | 3.805957 | 75.547 | 39.944 | — |
| end_to_end_ms / raw | numpy | 12.375501 | 13.797435 | 12.521365 | 274.743 | 239.780 | 0.795× |
| end_to_end_ms / raw | pandas | 11.977563 | 12.442665 | 12.068293 | 342.639 | 240.157 | 0.770× |
| end_to_end_ms / raw | polars | 12.539542 | 15.792644 | 12.876700 | 308.707 | 241.484 | 0.806× |
| end_to_end_ms / raw | velotensor | 15.563667 | 17.065402 | 15.793893 | 313.442 | 277.725 | — |
| end_to_end_ms / csv | numpy | 51.789687 | 60.163208 | 52.798494 | 1398.358 | 1341.325 | 0.957× |
| end_to_end_ms / csv | pandas | 63.794604 | 68.827383 | 64.710560 | 1251.049 | 1148.781 | 1.179× |
| end_to_end_ms / csv | polars | 31.995999 | 36.362094 | 31.939712 | 662.290 | 595.247 | 0.591× |
| end_to_end_ms / csv | velotensor | 54.129084 | 58.286876 | 54.659149 | 1351.942 | 1294.631 | — |
| end_to_end_ms / parquet | numpy | 30.773271 | 32.990112 | 31.273653 | 868.352 | 811.680 | 0.897× |
| end_to_end_ms / parquet | pandas | 29.473896 | 30.901157 | 29.657327 | 782.483 | 680.575 | 0.859× |
| end_to_end_ms / parquet | polars | 8.281916 | 11.272601 | 8.735282 | 639.549 | 572.555 | 0.241× |
| end_to_end_ms / parquet | velotensor | 34.307104 | 38.432901 | 34.901282 | 822.526 | 765.133 | — |
| compute_only_ms | numpy | 0.000125 | 0.000166 | 0.000130 | 275.169 | 0.000 | 0.000× |
| compute_only_ms | pandas | 0.019563 | 0.028128 | 0.021200 | 342.032 | 0.082 | 0.008× |
| compute_only_ms | polars | 0.010375 | 0.013000 | 0.010880 | 308.511 | 1.425 | 0.004× |
| compute_only_ms | velotensor | 2.593646 | 2.867768 | 2.627498 | 312.230 | 36.553 | — |

### Compute matrix

Apple M5 Pro · arm64 · 15 logical CPUs · macOS-27.3.1-arm64-arm-64bit-Mach-O · Python 3.14.7 · Rayon 7 · 100 trials/case

Integer full scans decode compressed values into exact i128 accumulators. The float scan uses Neumaier compensation. Metadata lookup is measured per call over repeated calls to an immutable integer column. No scan speedup is attributed to cached lookup. A dash indicates no comparable reference.

| Case | Engine | p50 | p95 | Mean | Peak | Delta | Reference / VT |
|---|---|---:|---:|---:|---:|---:|---:|
| scaled | numpy | 14.136375 | 14.851271 | 14.255265 | 838.140 | 319.848 | 5.530× |
| scaled | velotensor | 2.556229 | 2.830651 | 2.590713 | 679.739 | 161.448 | — |
| zero_copy | numpy | 0.000010 | 0.000010 | 0.000010 | 115.671 | 0.000 | 0.014× |
| zero_copy | velotensor | 0.000701 | 0.000761 | 0.000711 | 117.785 | 1.098 | — |
| float_sum | numpy | 1.205000 | 1.262843 | 1.207752 | 115.098 | 0.000 | 0.956× |
| float_sum | velotensor | 1.260500 | 1.432987 | 1.278474 | 117.539 | 0.360 | — |
| direct | velotensor | 3.832021 | 4.069502 | 3.841747 | 77.709 | 41.337 | — |
| filter_group | pandas | 19.364312 | 20.014246 | 19.465457 | 523.518 | 155.140 | 7.551× |
| filter_group | polars | 9.539750 | 10.739964 | 9.729685 | 634.651 | 299.205 | 3.720× |
| filter_group | velotensor | 2.564480 | 2.764943 | 2.592974 | 82.805 | 8.012 | — |
| uncached | pandas | 0.909042 | 1.010456 | 0.921531 | 368.558 | 0.000 | 0.306× |
| uncached | polars | 0.905833 | 1.005986 | 0.922243 | 335.905 | 0.000 | 0.305× |
| uncached | velotensor | 2.971833 | 3.265563 | 2.989480 | 74.170 | 0.000 | — |
| sum | velotensor | 0.000194 | 0.000213 | 0.000197 | 74.809 | 0.000 | — |
| mean | velotensor | 0.000186 | 0.000190 | 0.000188 | 74.809 | 0.000 | — |
| min | velotensor | 0.000191 | 0.000200 | 0.000192 | 74.465 | 0.000 | — |
| max | velotensor | 0.000188 | 0.000197 | 0.000190 | 74.629 | 0.000 | — |

Fused Math on 20M float64 elements reached 5.530167× NumPy. The 5.8× cutoff is 2.437306034 ms. The signed gap (VT minus cutoff) is +118.923466 µs. Maximum absolute error was 0. The separate warm allocation check detected 0 bytes of full-size Rust allocations with recycled output storage.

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
