# VeloTensor performance audit

VeloTensor is an **Audit-First SIMD Compute Kernel** for selected workloads alongside NumPy, pandas and Polars. See [What Is Core vs. Delegated](../README.md#what-is-core-vs-delegated) and the [dispatch audit](#replacement_readiness).

VeloTensor medians for 10 million rows. Rayon used **6 threads** for compute and **6 threads** for I/O. The audit at `c3be140` used **7 threads**. The reference suite below records its own settings.

| Measurement | p50 (ms) | Timed work |
|---|---:|---|
| Cached Sum | 0.000174 | O(1) metadata lookup on a clean integer column |
| Uncached Sum | 2.957271 | Full scan of compressed values with i128 accumulation |
| I/O end-to-end | 4.215896 | Open files, read via vt.file_batches and build compressed columns |
| Compute-only | 2.859833 | Build compressed columns from preloaded arrays, excluding file reads |

Each row is timed independently. Cached lookup measures metadata access. Use the uncached row for scan comparisons.

Source revisions for the reference suite and compute matrix were `06619f5de745` and `06619f5de745` respectively. See the raw JSON for extension digests and compiler versions.

## Reference suite

Darwin arm64 · Python 3.14.7 · numpy 2.6.0 · pandas 3.1.2 · polars 2.2.0 · velotensor 0.1.0 · Rayon threads 6

Host load average (one minute) at start and finish was 3.91 and 4.10 on 15 logical CPUs. Concurrent work can affect these sequential measurements.

6,400 timed trials, 100 per case. Tables show median wall time for 10,000,000 rows or 20,000,000 elements for fused math. All file comparisons use the same parallel `vt.file_batches` iterator. Build includes file opening, reads and frame construction. The gates also check VeloTensor’s direct file reader without a hint. Both paths must pass.

An additional 600 trials cover sequential `np.fromfile` and direct reads. Direct reads run immediately after parallel builds on the same files. The sequential controls use the original Python producer.

| Build control | Median ms | Peak RSS MB |
|---|---:|---:|
| Sequential pandas | 16.153917 | 345.21 |
| Sequential Polars | 16.388188 | 312.43 |
| Sequential VeloTensor | 15.194395 | 76.19 |
| Sequential VeloTensor with hint | 15.551229 | 84.84 |
| Direct from_files | 4.165229 | 75.38 |
| Direct from_files with hint | 4.187833 | 75.40 |

| Acceptance check | Measured | Required | Status |
|---|---|---|---|
| Batch build | iterator 4.0679 ms · native 4.1652 ms · slower path 1.82× Polars | ≤12 ms and ≥1.6× | ✅ Pass |
| NumPy float64 view | 0.000709 ms · shared storage | ≤1.5 ms | ✅ Pass |
| Build peak RSS | 75.48 MB · 79.84% / 77.93% saved | ≤95 MB and ≥70% vs each | ✅ Pass |
| Scaled expression | 2.4708 ms · 5.64× NumPy | ≤8 ms and ≥5.5× with no temporary tensor | ✅ Pass |
| Filter + group sum | 2.6973 ms · 3.57× Polars | ≤18 ms and faster than Polars | ✅ Pass |
| Slowest metadata lookup | 0.000188 ms | ≤0.001 ms | ✅ Pass |

RSS savings compare against pandas and Polars, in that order. The NumPy view check borrows an existing vector. Building a compressed frame is separate.

[Raw measurements](trials.json) · [Runner](compare_all.py) · [Project](../README.md)

## Fused expressions

| Task | Engine | p50 ms | p95 ms | Peak RSS MB | Reference / VT | RSS saved by VT |
|---|---|---:|---:|---:|---:|---:|
| scaled | numpy | 13.945937 | 14.494920 | 838.16 | 5.644× | 18.92% |
| scaled | velotensor | 2.470813 | 2.645969 | 679.59 | — | — |
| combined | numpy | 30.564729 | 31.330713 | 997.90 | 4.522× | 31.88% |
| combined | velotensor | 6.759208 | 7.062245 | 679.79 | — | — |

## NumPy view

| Task | Engine | p50 ms | p95 ms | Peak RSS MB | Reference / VT | RSS saved by VT |
|---|---|---:|---:|---:|---:|---:|
| zero_copy | numpy | 0.000010 | 0.000010 | 115.69 | 0.014× | -1.53% |
| zero_copy | velotensor | 0.000709 | 0.000730 | 117.46 | — | — |

## Resident NumPy inputs

| Task | Engine | p50 ms | p95 ms | Peak RSS MB | Reference / VT | RSS saved by VT |
|---|---|---:|---:|---:|---:|---:|
| build | pandas | 0.019750 | 0.027932 | 342.90 | 0.007× | 8.74% |
| build | polars | 0.010125 | 0.011254 | 311.62 | 0.004× | -0.42% |
| build | velotensor | 2.862417 | 3.015838 | 312.93 | — | — |
| build_sum | pandas | 1.019250 | 1.189923 | 343.39 | 0.350× | 8.91% |
| build_sum | polars | 0.901541 | 1.030219 | 311.84 | 0.310× | -0.31% |
| build_sum | velotensor | 2.911875 | 3.136204 | 312.80 | — | — |
| sum | pandas | 0.938751 | 1.072977 | 344.13 | — | 8.96% |
| sum | polars | 0.930292 | 1.054395 | 312.08 | — | -0.38% |
| sum | velotensor | 0.000178 | 0.000198 | 313.28 | — | — |
| filter_group | pandas | 19.564647 | 20.618711 | 499.17 | 7.494× | 35.69% |
| filter_group | polars | 9.908417 | 11.424823 | 620.27 | 3.795× | 48.24% |
| filter_group | velotensor | 2.610708 | 2.772114 | 321.03 | — | — |
| group | pandas | 32.775375 | 33.324779 | 537.84 | 1.700× | 38.46% |
| group | polars | 18.912854 | 23.496797 | 436.86 | 0.981× | 24.24% |
| group | velotensor | 19.281542 | 20.672069 | 330.97 | — | — |
| filter | pandas | 10.901646 | 11.313053 | 461.34 | 17.738× | 31.87% |
| filter | polars | 2.129000 | 2.379785 | 482.54 | 3.464× | 34.86% |
| filter | velotensor | 0.614583 | 0.667208 | 314.33 | — | — |

## File batches

| Task | Engine | p50 ms | p95 ms | Peak RSS MB | Reference / VT | RSS saved by VT |
|---|---|---:|---:|---:|---:|---:|
| build | pandas | 7.920438 | 8.431996 | 374.34 | 1.947× | 79.84% |
| build | polars | 7.584313 | 8.140433 | 341.95 | 1.864× | 77.93% |
| build | velotensor | 4.067875 | 4.262971 | 75.48 | — | — |
| build | vt-hint | 4.027853 | 4.229192 | 76.58 | — | — |
| build_sum | pandas | 9.186895 | 9.590892 | 373.41 | 2.161× | 79.50% |
| build_sum | polars | 8.843542 | 9.251875 | 347.57 | 2.080× | 77.98% |
| build_sum | velotensor | 4.250876 | 4.571267 | 76.55 | — | — |
| build_sum | vt-hint | 4.086271 | 4.355600 | 75.66 | — | — |
| sum | pandas | 0.892292 | 1.019867 | 368.56 | — | 79.93% |
| sum | polars | 0.875125 | 1.000206 | 336.33 | — | 78.01% |
| sum | velotensor | 0.000181 | 0.000186 | 73.96 | — | — |
| sum | vt-hint | 0.000171 | 0.000182 | 74.17 | — | — |
| mean | pandas | 3.468542 | 3.553478 | 368.57 | — | 79.92% |
| mean | polars | 0.919687 | 1.032454 | 336.05 | — | 77.98% |
| mean | velotensor | 0.000176 | 0.000181 | 74.01 | — | — |
| mean | vt-hint | 0.000180 | 0.000192 | 73.91 | — | — |
| min | pandas | 0.992812 | 1.109923 | 368.53 | — | 79.86% |
| min | polars | 1.188104 | 1.246665 | 335.95 | — | 77.91% |
| min | velotensor | 0.000183 | 0.000204 | 74.22 | — | — |
| min | vt-hint | 0.000186 | 0.000210 | 73.73 | — | — |
| max | pandas | 0.985458 | 1.089654 | 367.74 | — | 79.73% |
| max | polars | 1.187270 | 1.229834 | 335.58 | — | 77.79% |
| max | velotensor | 0.000188 | 0.000213 | 74.53 | — | — |
| max | vt-hint | 0.000190 | 0.000215 | 73.88 | — | — |
| filter_group | pandas | 19.431230 | 19.974173 | 522.96 | 7.204× | 84.59% |
| filter_group | polars | 9.632187 | 11.178254 | 614.94 | 3.571× | 86.89% |
| filter_group | velotensor | 2.697334 | 2.874008 | 80.61 | — | — |
| filter_group | vt-hint | 2.716105 | 3.073640 | 81.72 | — | — |
| group | pandas | 32.587063 | 33.024746 | 562.40 | 1.669× | 84.12% |
| group | polars | 18.843958 | 23.673890 | 464.47 | 0.965× | 80.77% |
| group | velotensor | 19.529875 | 20.524407 | 89.33 | — | — |
| group | vt-hint | 19.420355 | 20.423062 | 92.26 | — | — |
| inner | pandas | 73.835937 | 74.961777 | 792.41 | 8.237× | 86.03% |
| inner | polars | 14.756688 | 16.772881 | 768.38 | 1.646× | 85.59% |
| inner | velotensor | 8.964291 | 9.414675 | 110.74 | — | — |
| inner | vt-hint | 8.916500 | 9.298013 | 107.86 | — | — |
| left | pandas | 41.568625 | 42.582538 | 629.41 | 8.051× | 82.46% |
| left | polars | 36.978000 | 39.638110 | 638.39 | 7.161× | 82.71% |
| left | velotensor | 5.163479 | 5.471158 | 110.40 | — | — |
| left | vt-hint | 5.274229 | 5.443529 | 109.23 | — | — |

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
| end_to_end_ms / parallel | numpy | 7.638667 | 8.065362 | 7.608225 | 308.019 | 272.155 | 1.812× |
| end_to_end_ms / parallel | pandas | 7.790083 | 8.238152 | 7.786780 | 371.573 | 269.074 | 1.848× |
| end_to_end_ms / parallel | polars | 7.622750 | 8.129308 | 7.645184 | 340.984 | 273.400 | 1.808× |
| end_to_end_ms / parallel | velotensor | 4.215896 | 4.359671 | 4.184451 | 74.973 | 39.436 | — |
| end_to_end_ms / raw | numpy | 12.319708 | 12.714479 | 12.325106 | 274.776 | 239.731 | 0.782× |
| end_to_end_ms / raw | pandas | 12.738895 | 13.139321 | 12.707113 | 342.016 | 240.140 | 0.809× |
| end_to_end_ms / raw | polars | 12.306500 | 12.776581 | 12.340677 | 308.281 | 241.500 | 0.781× |
| end_to_end_ms / raw | velotensor | 15.747958 | 16.139779 | 15.702250 | 310.837 | 275.235 | — |
| end_to_end_ms / csv | numpy | 51.393271 | 58.456456 | 52.301561 | 1320.239 | 1263.190 | 0.917× |
| end_to_end_ms / csv | pandas | 65.140354 | 68.172929 | 65.797617 | 1104.183 | 1002.242 | 1.163× |
| end_to_end_ms / csv | polars | 32.171146 | 36.200787 | 32.469989 | 677.708 | 610.927 | 0.574× |
| end_to_end_ms / csv | velotensor | 56.025688 | 60.886193 | 56.608176 | 1450.017 | 1392.574 | — |
| end_to_end_ms / parquet | numpy | 31.880208 | 34.164449 | 32.122412 | 790.004 | 733.151 | 0.918× |
| end_to_end_ms / parquet | pandas | 30.090542 | 31.396013 | 30.320498 | 704.987 | 603.030 | 0.866× |
| end_to_end_ms / parquet | polars | 7.972480 | 9.237688 | 7.925448 | 599.261 | 532.267 | 0.229× |
| end_to_end_ms / parquet | velotensor | 34.740916 | 36.795410 | 34.955122 | 821.903 | 764.592 | — |
| compute_only_ms | numpy | 0.000125 | 0.000127 | 0.000126 | 275.087 | 0.000 | 0.000× |
| compute_only_ms | pandas | 0.019563 | 0.025420 | 0.020960 | 342.098 | 0.066 | 0.007× |
| compute_only_ms | polars | 0.010334 | 0.013125 | 0.010848 | 308.281 | 1.442 | 0.004× |
| compute_only_ms | velotensor | 2.859833 | 3.010837 | 2.875585 | 309.576 | 33.931 | — |

### Compute matrix

Apple M5 Pro · arm64 · 15 logical CPUs · macOS-27.3.1-arm64-arm-64bit-Mach-O · Python 3.14.7 · Rayon 6 · 100 trials/case

Integer full scans decode compressed values into exact i128 accumulators. The float scan uses Neumaier compensation. Metadata lookup is measured per call over repeated calls to an immutable integer column. No scan speedup is attributed to cached lookup. A dash indicates no comparable reference.

| Case | Engine | p50 | p95 | Mean | Peak | Delta | Reference / VT |
|---|---|---:|---:|---:|---:|---:|---:|
| scaled | numpy | 14.024272 | 14.399407 | 14.071416 | 838.091 | 319.848 | 5.657× |
| scaled | velotensor | 2.479291 | 2.700546 | 2.504117 | 679.707 | 161.628 | — |
| zero_copy | numpy | 0.000010 | 0.000010 | 0.000010 | 115.671 | 0.000 | 0.013× |
| zero_copy | velotensor | 0.000720 | 0.000746 | 0.000724 | 117.391 | 1.147 | — |
| float_sum | numpy | 1.148333 | 1.214450 | 1.158947 | 115.081 | 0.000 | 0.896× |
| float_sum | velotensor | 1.281437 | 1.400157 | 1.291973 | 117.539 | 0.360 | — |
| direct | velotensor | 4.225041 | 4.672431 | 4.269402 | 76.808 | 40.501 | — |
| filter_group | pandas | 19.214250 | 20.154571 | 19.328374 | 523.715 | 155.189 | 7.187× |
| filter_group | polars | 9.601271 | 11.017412 | 9.848872 | 640.385 | 304.644 | 3.591× |
| filter_group | velotensor | 2.673521 | 2.865556 | 2.691872 | 80.708 | 7.143 | — |
| uncached | pandas | 0.898188 | 1.028730 | 0.912497 | 367.854 | 0.000 | 0.304× |
| uncached | polars | 0.851875 | 0.988396 | 0.867658 | 335.561 | 0.000 | 0.288× |
| uncached | velotensor | 2.957271 | 3.161531 | 2.971272 | 73.761 | 0.000 | — |
| sum | velotensor | 0.000174 | 0.000181 | 0.000176 | 74.220 | 0.000 | — |
| mean | velotensor | 0.000176 | 0.000180 | 0.000177 | 74.351 | 0.000 | — |
| min | velotensor | 0.000233 | 0.000360 | 0.000280 | 74.023 | 0.000 | — |
| max | velotensor | 0.000191 | 0.000215 | 0.000194 | 73.941 | 0.000 | — |

Fused Math on 20M float64 elements reached 5.656564× NumPy. The 5.8× cutoff is 2.417977845 ms. The signed gap (VT minus cutoff) is +61.313655 µs. Maximum absolute error was 0. The separate warm allocation check detected 0 bytes of full-size Rust allocations with recycled output storage.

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
