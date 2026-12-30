# VeloTensor performance audit

VeloTensor is an **Audit-First SIMD Compute Kernel** for selected workloads alongside NumPy, pandas and Polars. See [What Is Core vs. Delegated](../README.md#what-is-core-vs-delegated) and the [dispatch audit](#replacement_readiness).

VeloTensor medians for 10 million rows. Rayon used **6 threads** for compute and **6 threads** for I/O. The audit at `c3be140` used **7 threads**. The reference suite below records its own settings.

| Measurement | p50 (ms) | Timed work |
|---|---:|---|
| Cached Sum | 0.000187 | O(1) metadata lookup on a clean integer column |
| Uncached Sum | 3.448605 | Full scan of compressed values with i128 accumulation |
| I/O end-to-end | 4.381375 | Open files, read via vt.file_batches and build compressed columns |
| Compute-only | 2.912917 | Build compressed columns from preloaded arrays, excluding file reads |

Each row is timed independently. Cached lookup measures metadata access. Use the uncached row for scan comparisons.

Source revisions for the reference suite and compute matrix were `ce75cef8295d` and `ce75cef8295d` respectively. See the raw JSON for extension digests and compiler versions.

## Reference suite

Darwin arm64 · Python 3.14.7 · numpy 2.6.0 · pandas 3.1.2 · polars 2.2.0 · velotensor 0.1.0 · Rayon threads 6

Host load average (one minute) at start and finish was 3.54 and 4.81 on 15 logical CPUs. Concurrent work can affect these sequential measurements.

6,400 timed trials, 100 per case. Tables show median wall time for 10,000,000 rows or 20,000,000 elements for fused math. All file comparisons use the same parallel `vt.file_batches` iterator. Build includes file opening, reads and frame construction. The gates also check VeloTensor’s direct file reader without a hint. Both paths must pass.

An additional 600 trials cover sequential `np.fromfile` and direct reads. Direct reads run immediately after parallel builds on the same files. The sequential controls use the original Python producer.

| Build control | Median ms | Peak RSS MB |
|---|---:|---:|
| Sequential pandas | 15.241104 | 344.49 |
| Sequential Polars | 15.064292 | 312.07 |
| Sequential VeloTensor | 14.934625 | 76.56 |
| Sequential VeloTensor with hint | 15.167646 | 77.43 |
| Direct from_files | 3.943146 | 76.17 |
| Direct from_files with hint | 3.941584 | 77.28 |

| Acceptance check | Measured | Required | Status |
|---|---|---|---|
| Batch build | iterator 3.9070 ms · native 3.9431 ms · slower path 1.82× Polars | ≤12 ms and ≥1.6× | ✅ Pass |
| NumPy float64 view | 0.000714 ms · shared storage | ≤1.5 ms | ✅ Pass |
| Build peak RSS | 77.46 MB · 79.23% / 77.21% saved | ≤95 MB and ≥70% vs each | ✅ Pass |
| Scaled expression | 2.3807 ms · 5.75× NumPy | ≤8 ms and ≥5.5× with no temporary tensor | ✅ Pass |
| Filter + group sum | 2.7573 ms · 4.02× Polars | ≤18 ms and faster than Polars | ✅ Pass |
| Slowest metadata lookup | 0.000192 ms | ≤0.001 ms | ✅ Pass |

RSS savings compare against pandas and Polars, in that order. The NumPy view check borrows an existing vector. Building a compressed frame is separate.

[Raw measurements](trials.json) · [Runner](compare_all.py) · [Project](../README.md)

## Fused expressions

| Task | Engine | p50 ms | p95 ms | Peak RSS MB | Reference / VT | RSS saved by VT |
|---|---|---:|---:|---:|---:|---:|
| scaled | numpy | 13.688437 | 14.199381 | 837.81 | 5.750× | 18.89% |
| scaled | velotensor | 2.380750 | 2.456004 | 679.56 | — | — |
| combined | numpy | 29.893604 | 32.207154 | 998.10 | 4.452× | 31.91% |
| combined | velotensor | 6.715375 | 7.160836 | 679.62 | — | — |

## NumPy view

| Task | Engine | p50 ms | p95 ms | Peak RSS MB | Reference / VT | RSS saved by VT |
|---|---|---:|---:|---:|---:|---:|
| zero_copy | numpy | 0.000010 | 0.000011 | 115.72 | 0.013× | -1.53% |
| zero_copy | velotensor | 0.000714 | 0.000730 | 117.49 | — | — |

## Resident NumPy inputs

| Task | Engine | p50 ms | p95 ms | Peak RSS MB | Reference / VT | RSS saved by VT |
|---|---|---:|---:|---:|---:|---:|
| build | pandas | 0.020167 | 0.024459 | 343.02 | 0.007× | 8.76% |
| build | polars | 0.010042 | 0.010585 | 311.61 | 0.004× | -0.44% |
| build | velotensor | 2.804479 | 2.924562 | 312.98 | — | — |
| build_sum | pandas | 0.974958 | 1.071831 | 343.43 | 0.352× | 8.45% |
| build_sum | polars | 0.890021 | 0.935287 | 311.77 | 0.321× | -0.85% |
| build_sum | velotensor | 2.773104 | 2.872396 | 314.41 | — | — |
| sum | pandas | 0.895687 | 0.955806 | 344.10 | — | 8.96% |
| sum | polars | 0.855771 | 0.906234 | 311.98 | — | -0.41% |
| sum | velotensor | 0.000170 | 0.000182 | 313.28 | — | — |
| filter_group | pandas | 19.031188 | 19.305556 | 499.09 | 7.031× | 35.89% |
| filter_group | polars | 10.590229 | 11.109411 | 622.13 | 3.912× | 48.57% |
| filter_group | velotensor | 2.706813 | 2.842064 | 319.98 | — | — |
| group | pandas | 32.723958 | 33.331387 | 538.02 | 1.770× | 38.79% |
| group | polars | 18.245896 | 23.500890 | 441.71 | 0.987× | 25.45% |
| group | velotensor | 18.484979 | 18.841496 | 329.30 | — | — |
| filter | pandas | 10.602875 | 10.687827 | 461.46 | 16.900× | 31.87% |
| filter | polars | 2.213604 | 2.510192 | 527.75 | 3.528× | 40.42% |
| filter | velotensor | 0.627396 | 0.658057 | 314.41 | — | — |

## File batches

| Task | Engine | p50 ms | p95 ms | Peak RSS MB | Reference / VT | RSS saved by VT |
|---|---|---:|---:|---:|---:|---:|
| build | pandas | 7.274500 | 7.445372 | 372.88 | 1.862× | 79.23% |
| build | polars | 7.177958 | 7.389903 | 339.87 | 1.837× | 77.21% |
| build | velotensor | 3.907021 | 4.094951 | 77.46 | — | — |
| build | vt-hint | 3.990875 | 4.153575 | 76.28 | — | — |
| build_sum | pandas | 8.673458 | 9.028002 | 371.93 | 2.126× | 79.47% |
| build_sum | polars | 8.292437 | 8.720521 | 341.43 | 2.033× | 77.64% |
| build_sum | velotensor | 4.079333 | 4.229792 | 76.35 | — | — |
| build_sum | vt-hint | 4.064813 | 4.211667 | 76.91 | — | — |
| sum | pandas | 0.963771 | 1.504865 | 368.43 | — | 80.05% |
| sum | polars | 0.914000 | 0.958956 | 335.95 | — | 78.12% |
| sum | velotensor | 0.000177 | 0.000181 | 73.52 | — | — |
| sum | vt-hint | 0.000177 | 0.000181 | 73.96 | — | — |
| mean | pandas | 3.526604 | 3.578648 | 368.07 | — | 79.83% |
| mean | polars | 0.946354 | 0.994094 | 335.50 | — | 77.87% |
| mean | velotensor | 0.000178 | 0.000181 | 74.24 | — | — |
| mean | vt-hint | 0.000177 | 0.000181 | 74.10 | — | — |
| min | pandas | 0.966312 | 1.020612 | 367.85 | — | 79.90% |
| min | polars | 1.197958 | 1.290590 | 336.04 | — | 78.00% |
| min | velotensor | 0.000186 | 0.000189 | 73.92 | — | — |
| min | vt-hint | 0.000189 | 0.000192 | 73.97 | — | — |
| max | pandas | 0.980063 | 1.050352 | 368.44 | — | 79.95% |
| max | polars | 1.192542 | 1.219254 | 336.28 | — | 78.04% |
| max | velotensor | 0.000192 | 0.000196 | 73.86 | — | — |
| max | vt-hint | 0.000193 | 0.000197 | 73.79 | — | — |
| filter_group | pandas | 19.441125 | 19.884617 | 522.99 | 7.051× | 84.44% |
| filter_group | polars | 11.086396 | 12.622996 | 648.99 | 4.021× | 87.46% |
| filter_group | velotensor | 2.757292 | 2.918471 | 81.36 | — | — |
| filter_group | vt-hint | 2.755042 | 3.035771 | 81.92 | — | — |
| group | pandas | 32.825646 | 34.647250 | 562.69 | 1.718× | 83.95% |
| group | polars | 23.851729 | 26.486376 | 497.75 | 1.248× | 81.85% |
| group | velotensor | 19.112042 | 20.275831 | 90.32 | — | — |
| group | vt-hint | 19.505792 | 20.896923 | 91.11 | — | — |
| inner | pandas | 74.258291 | 76.730231 | 792.64 | 8.247× | 86.20% |
| inner | polars | 16.193979 | 18.240106 | 795.64 | 1.799× | 86.25% |
| inner | velotensor | 9.004041 | 9.303410 | 109.40 | — | — |
| inner | vt-hint | 8.992188 | 9.276765 | 105.41 | — | — |
| left | pandas | 42.573791 | 46.519027 | 629.54 | 8.163× | 82.34% |
| left | polars | 38.754542 | 41.253579 | 692.13 | 7.431× | 83.93% |
| left | velotensor | 5.215333 | 5.646854 | 111.20 | — | — |
| left | vt-hint | 5.244104 | 5.695129 | 109.54 | — | — |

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
| end_to_end_ms / parallel | numpy | 7.488563 | 10.978900 | 7.843833 | 310.444 | 274.891 | 1.709× |
| end_to_end_ms / parallel | pandas | 7.443250 | 11.484854 | 8.028787 | 372.212 | 269.713 | 1.699× |
| end_to_end_ms / parallel | polars | 7.318480 | 11.110540 | 7.785690 | 342.934 | 275.579 | 1.670× |
| end_to_end_ms / parallel | velotensor | 4.381375 | 5.961387 | 4.573927 | 75.465 | 39.911 | — |
| end_to_end_ms / raw | numpy | 12.588021 | 17.040350 | 13.185042 | 274.776 | 239.747 | 0.809× |
| end_to_end_ms / raw | pandas | 12.939813 | 18.372021 | 13.680815 | 342.000 | 240.091 | 0.831× |
| end_to_end_ms / raw | polars | 12.689146 | 17.766453 | 13.508717 | 308.281 | 241.500 | 0.815× |
| end_to_end_ms / raw | velotensor | 15.568167 | 21.893000 | 16.578017 | 310.886 | 275.333 | — |
| end_to_end_ms / csv | numpy | 54.497084 | 60.722025 | 55.638787 | 1317.798 | 1260.929 | 0.858× |
| end_to_end_ms / csv | pandas | 71.796958 | 73.957315 | 71.952349 | 1013.498 | 911.671 | 1.131× |
| end_to_end_ms / csv | polars | 37.627729 | 58.056156 | 40.756275 | 665.928 | 598.983 | 0.593× |
| end_to_end_ms / csv | velotensor | 63.505771 | 73.417219 | 64.341043 | 1435.025 | 1377.337 | — |
| end_to_end_ms / parquet | numpy | 32.227834 | 37.003296 | 32.575217 | 876.347 | 819.544 | 0.928× |
| end_to_end_ms / parquet | pandas | 29.946520 | 32.687067 | 30.599438 | 741.671 | 639.844 | 0.862× |
| end_to_end_ms / parquet | polars | 8.112500 | 10.015723 | 8.401313 | 620.134 | 553.337 | 0.234× |
| end_to_end_ms / parquet | velotensor | 34.736792 | 39.390716 | 35.432331 | 820.609 | 763.298 | — |
| compute_only_ms | numpy | 0.000125 | 0.000125 | 0.000126 | 275.448 | 0.000 | 0.000× |
| compute_only_ms | pandas | 0.020000 | 0.024433 | 0.021162 | 342.114 | 0.066 | 0.007× |
| compute_only_ms | polars | 0.010333 | 0.012752 | 0.011119 | 308.806 | 1.491 | 0.004× |
| compute_only_ms | velotensor | 2.912917 | 3.827125 | 3.023528 | 309.510 | 33.898 | — |

### Compute matrix

Apple M5 Pro · arm64 · 15 logical CPUs · macOS-27.3.1-arm64-arm-64bit-Mach-O · Python 3.14.7 · Rayon 6 · 100 trials/case

Integer full scans decode compressed values into exact i128 accumulators. The float scan uses Neumaier compensation. Metadata lookup is measured per call over repeated calls to an immutable integer column. No scan speedup is attributed to cached lookup. A dash indicates no comparable reference.

| Case | Engine | p50 | p95 | Mean | Peak | Delta | Reference / VT |
|---|---|---:|---:|---:|---:|---:|---:|
| scaled | numpy | 14.093750 | 18.536543 | 14.662281 | 837.829 | 319.848 | 5.504× |
| scaled | velotensor | 2.560834 | 3.921407 | 2.749710 | 679.608 | 161.612 | — |
| zero_copy | numpy | 0.000010 | 0.000010 | 0.000010 | 115.655 | 0.000 | 0.013× |
| zero_copy | velotensor | 0.000740 | 0.000788 | 0.000747 | 117.768 | 1.081 | — |
| float_sum | numpy | 1.167396 | 1.249061 | 1.198065 | 115.098 | 0.000 | 0.814× |
| float_sum | velotensor | 1.433355 | 1.729328 | 1.467232 | 117.424 | 0.344 | — |
| direct | velotensor | 4.037771 | 4.758369 | 4.120142 | 76.415 | 40.174 | — |
| filter_group | pandas | 19.919229 | 22.964935 | 20.158447 | 523.076 | 154.894 | 6.924× |
| filter_group | polars | 11.163187 | 13.436839 | 11.465604 | 648.217 | 312.754 | 3.880× |
| filter_group | velotensor | 2.877042 | 3.040225 | 2.895125 | 80.921 | 6.357 | — |
| uncached | pandas | 1.004646 | 1.598683 | 1.111296 | 368.148 | 0.000 | 0.291× |
| uncached | polars | 0.958688 | 0.987435 | 0.955641 | 335.462 | 0.000 | 0.278× |
| uncached | velotensor | 3.448605 | 3.757662 | 3.463718 | 73.482 | 0.000 | — |
| sum | velotensor | 0.000187 | 0.000205 | 0.000191 | 73.892 | 0.000 | — |
| mean | velotensor | 0.000181 | 0.000191 | 0.000183 | 73.875 | 0.000 | — |
| min | velotensor | 0.000193 | 0.000209 | 0.000195 | 73.908 | 0.000 | — |
| max | velotensor | 0.000186 | 0.000193 | 0.000187 | 73.941 | 0.000 | — |

Fused Math on 20M float64 elements reached 5.503579× NumPy. The 5.8× cutoff is 2.429956897 ms. The signed gap (VT minus cutoff) is +130.876603 µs. Maximum absolute error was 0. The separate warm allocation check detected 0 bytes of full-size Rust allocations with recycled output storage.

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
