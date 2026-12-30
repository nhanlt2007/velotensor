# VeloTensor performance audit

VeloTensor is an **Audit-First SIMD Compute Kernel** for selected workloads alongside NumPy, pandas and Polars. See [What Is Core vs. Delegated](../README.md#what-is-core-vs-delegated) and the [dispatch audit](#replacement_readiness).

VeloTensor medians for 10 million rows. Rayon used **6 threads** for compute and **6 threads** for I/O. The audit at `c3be140` used **7 threads**. The earlier reference suite below has its own settings.

| Measurement | p50 (ms) | Timed work |
|---|---:|---|
| Cached Sum | 0.000192 | O(1) metadata lookup on a clean integer column |
| Uncached Sum | 3.230187 | Full scan of compressed values with i128 accumulation |
| I/O end-to-end | 4.140417 | Open files, read via vt.file_batches and build compressed columns |
| Compute-only | 2.861958 | Build compressed columns from preloaded arrays, excluding file reads |

Each row is timed independently. Cached lookup measures metadata access. Use the uncached row for scan comparisons.

## Earlier reference suite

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
| end_to_end_ms / parallel | numpy | 7.616937 | 7.981709 | 7.756210 | 304.529 | 268.976 | 1.840× |
| end_to_end_ms / parallel | pandas | 7.660250 | 8.040283 | 7.701560 | 372.081 | 269.648 | 1.850× |
| end_to_end_ms / parallel | polars | 7.524000 | 7.952600 | 7.581214 | 343.867 | 276.546 | 1.817× |
| end_to_end_ms / parallel | velotensor | 4.140417 | 4.351808 | 4.149619 | 74.727 | 38.814 | — |
| end_to_end_ms / raw | numpy | 12.656292 | 13.077094 | 12.619470 | 274.694 | 239.731 | 0.806× |
| end_to_end_ms / raw | pandas | 13.516063 | 14.521196 | 13.353210 | 342.147 | 240.140 | 0.861× |
| end_to_end_ms / raw | polars | 12.696542 | 13.375498 | 12.723943 | 308.232 | 241.500 | 0.808× |
| end_to_end_ms / raw | velotensor | 15.705292 | 16.429456 | 15.787067 | 309.674 | 274.006 | — |
| end_to_end_ms / csv | numpy | 49.864250 | 55.088575 | 50.612094 | 1315.045 | 1258.078 | 0.931× |
| end_to_end_ms / csv | pandas | 60.206937 | 64.072550 | 60.473208 | 1076.806 | 974.750 | 1.124× |
| end_to_end_ms / csv | polars | 30.659416 | 34.668027 | 30.643988 | 668.811 | 602.030 | 0.572× |
| end_to_end_ms / csv | velotensor | 53.554583 | 57.638842 | 54.102158 | 1427.259 | 1369.981 | — |
| end_to_end_ms / parquet | numpy | 31.875604 | 34.116861 | 31.980802 | 848.593 | 791.921 | 0.926× |
| end_to_end_ms / parquet | pandas | 29.865042 | 31.090877 | 30.232649 | 757.875 | 655.917 | 0.867× |
| end_to_end_ms / parquet | polars | 8.159959 | 9.581964 | 8.302354 | 589.005 | 522.240 | 0.237× |
| end_to_end_ms / parquet | velotensor | 34.427750 | 38.310575 | 34.856869 | 850.625 | 793.215 | — |
| compute_only_ms | numpy | 0.000125 | 0.000169 | 0.000132 | 275.087 | 0.000 | 0.000× |
| compute_only_ms | pandas | 0.019667 | 0.024092 | 0.021205 | 342.000 | 0.066 | 0.007× |
| compute_only_ms | polars | 0.010000 | 0.012791 | 0.010450 | 308.265 | 1.442 | 0.003× |
| compute_only_ms | velotensor | 2.861958 | 3.034988 | 2.871412 | 310.919 | 35.226 | — |

### Compute matrix

Apple M5 Pro · arm64 · 15 logical CPUs · macOS-27.3.1-arm64-arm-64bit-Mach-O · Python 3.14.7 · Rayon 6 · 100 trials/case

Integer full scans decode compressed values into exact i128 accumulators. The float scan uses Neumaier compensation. Metadata lookup is measured per call over repeated calls to an immutable integer column. No scan speedup is attributed to cached lookup. A dash indicates no comparable reference.

| Case | Engine | p50 | p95 | Mean | Peak | Delta | Reference / VT |
|---|---|---:|---:|---:|---:|---:|---:|
| scaled | numpy | 13.912437 | 14.197652 | 14.005130 | 837.730 | 319.832 | 5.698× |
| scaled | velotensor | 2.441688 | 2.651750 | 2.471535 | 679.494 | 161.612 | — |
| zero_copy | numpy | 0.000010 | 0.000010 | 0.000010 | 115.638 | 0.000 | 0.014× |
| zero_copy | velotensor | 0.000685 | 0.000744 | 0.000693 | 117.408 | 1.163 | — |
| float_sum | numpy | 1.183855 | 1.255250 | 1.181192 | 115.458 | 0.000 | 0.867× |
| float_sum | velotensor | 1.364937 | 1.541021 | 1.378583 | 117.752 | 0.360 | — |
| direct | velotensor | 3.987688 | 4.232917 | 3.996114 | 74.416 | 38.142 | — |
| filter_group | pandas | 19.296667 | 19.829948 | 19.369016 | 523.108 | 155.206 | 6.983× |
| filter_group | polars | 9.367125 | 10.478660 | 9.525035 | 631.620 | 296.223 | 3.390× |
| filter_group | velotensor | 2.763187 | 2.950816 | 2.775223 | 81.166 | 7.127 | — |
| uncached | pandas | 0.886834 | 1.027031 | 0.903797 | 368.361 | 0.000 | 0.275× |
| uncached | polars | 0.865042 | 1.003171 | 0.877914 | 335.675 | 0.000 | 0.268× |
| uncached | velotensor | 3.230187 | 3.454452 | 3.244669 | 73.941 | 0.000 | — |
| sum | velotensor | 0.000192 | 0.000212 | 0.000196 | 73.761 | 0.000 | — |
| mean | velotensor | 0.000176 | 0.000197 | 0.000183 | 73.925 | 0.000 | — |
| min | velotensor | 0.000178 | 0.000187 | 0.000179 | 73.826 | 0.000 | — |
| max | velotensor | 0.000188 | 0.000229 | 0.000194 | 74.039 | 0.000 | — |

Fused Math on 20M float64 elements reached 5.697878× NumPy. The 5.8× cutoff is 2.398696121 ms. The signed gap (VT minus cutoff) is +42.991379 µs. Maximum absolute error was 0. The separate warm allocation check detected 0 bytes of full-size Rust allocations with recycled output storage.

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
