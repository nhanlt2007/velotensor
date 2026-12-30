<p align="center"><img src="assets/logo.svg" width="112" alt="VeloTensor"></p>

# VeloTensor

[![CI on published main](assets/ci.svg)](.github/workflows/ci.yml)
[![Rust](assets/rust.svg)](Cargo.toml)
[![PyO3](assets/pyo3.svg)](src/lib.rs)
[![MIT](assets/mit.svg)](LICENSE)

VeloTensor is an **Audit-First SIMD Compute Kernel** for fused float64
expressions and compressed integer analytics. Use it alongside NumPy, pandas
and Polars for the core workloads listed below. Keep those libraries for
general array and dataframe operations. VeloTensor does not replace them.

Borrow three NumPy arrays and evaluate a fused expression in Rust.

```python
import velotensor as vt
a, b, c = map(vt.from_numpy, (a, b, c))
y = ((a * 2.5 + b) / vt.sqrt(c)).eval()
```

Use `.sum()` in place of `.eval()` to reduce directly.
Inputs must be aligned native float64 arrays of matching shape.

## What Is Core vs. Delegated

The [dispatch audit](benchmarks/RESULTS.md#replacement_readiness) observed
`CORE_FALLBACK_COUNT=0` across nine core workloads. It also exercised seven
external API groups separately as positive controls.

| Path | Count | Audited operations |
|---|---:|---|
| NATIVE | 8 | `array`, `dot`, `norm`, `matmul` / `@`, fused math, filter + groupby, `file_batches`, `recompute_exact` |
| CACHED_O1 | 1 | `sum(cached=True)` on a clean compressed integer column |
| SHIM_MUTABLE | 2 | `set_item`, `append` replace snapshots through Rust edits |
| DELEGATED_FALLBACK | 7 | Under `vt.compat` — `ufunc`, `numpy.*`, `linalg.*`, `fft.*`, `random.*`, `pandas`, `polars` |

## What the timings include

<!-- results:start -->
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

| Workload | NumPy ms | pandas ms | Polars ms | VeloTensor ms | VT peak MB |
|---|---:|---:|---:|---:|---:|
| Scaled expression | 18.350687 | — | — | 3.307855 | 677.99 |
| Combined expression | 40.902604 | — | — | 6.149562 | 677.59 |
| NumPy view | 0.000011 | — | — | 0.000766 | 117.06 |
| Resident frame | — | 0.021312 | 0.011645 | 3.309709 | 323.62 |
| File batches | — | 8.629167 | 8.529730 | 4.838480 | 76.92 |
| File build + sum | — | 10.507437 | 9.985854 | 4.357959 | 78.86 |
| Filter + group sum | — | 24.249896 | 9.706979 | 2.677709 | 83.25 |
| Sum | — | 1.151417 | 1.093063 | 0.000145 | 73.91 |
| Mean | — | 3.951354 | 1.191646 | 0.000146 | 73.58 |
| Minimum | — | 1.122291 | 1.407333 | 0.000161 | 73.60 |
| Maximum | — | 1.221875 | 1.356042 | 0.000162 | 74.19 |

Input columns store totals and extrema during compression. The individual reductions measure metadata access. Build + sum includes ingestion and the first lookup. The parallel iterator yields NumPy views to pandas and Polars. VeloTensor compresses the same column buffers directly inside reader workers.

[Detailed results and methodology](benchmarks/RESULTS.md) · [Raw trials](benchmarks/trials.json)
<!-- results:end -->

## API scope and limits

| Operation | Execution | Scope |
|---|---|---|
| `dot` | Native fused multiply and sum | Equal shapes, all elements reduced to a scalar. No axis contraction or broadcasting. |
| `norm`, `matmul`, `@` | Native Rust | Aligned C-contiguous float64. Norm reduces all entries. Matrix product accepts two 2-D arrays, allocates a dense result and uses standard float64 arithmetic. |
| `rolling`, `join` | Native compressed int64 | Trailing mean/std with full windows and dense float output. Single-key inner/left joins. Duplicates can expand output. The dense lookup optimization applies only to eligible small right tables. |
| Series `sum/mean/min/max` | Cached metadata | Constant time for clean inputs. Integer totals use i128. Dirty snapshots scan before publishing fresh metadata. |
| `uncached=True`, `recompute_exact()` | Native full scan | Integer sums stay exact. Tensor sum/mean use Neumaier compensation. Borrowed floating-point tensors always read live values and have no cached reduction. |
| Other ufuncs, decompositions, FFT, random | NumPy fallback | `vt.compat.ufunc(np.sin, x)`, `vt.compat.linalg.svd(x)`, `vt.compat.fft.rfft(x)`, `vt.compat.random.default_rng()` |
| MultiIndex, strings, categories | pandas or Polars fallback | Use `vt.compat.pandas(lambda t: t.set_index(["k", "v"]), frame)` or `vt.compat.polars(callable, obj)`. String data stays in its backend. |

Explicit delegates emit `vt.compat.FallbackWarning` and return backend objects.
`vt.as_numpy`, `vt.as_pandas` and `vt.as_polars` request conversion explicitly.
A frame exports named arrays with masks to NumPy. Decoding compressed columns
and evaluating lazy expressions can allocate. Use explicit adapters for
non-contiguous matrices, complex values, batches and unsupported operations.

### Snapshot and scan semantics

`frame.set_item("value", row, value)` and `frame.append(mapping)` update the
frame. Previously acquired series, filtered frames and grouped snapshots retain
their data. Editing a standalone series changes only that series. Blocks contain
256 rows. Inspect `series.block_version(block)`, `generation` and `cache_valid`.
A write updates the affected block version and invalidates the column summary.
A filter changes all logical block versions. A flat column or view is segmented
on its first edit. Later writes share untouched compressed segments.
Each append accepts one complete row. Use bulk ingestion for sustained writes.

Integer edits accept `None` or NaN as missing. Reductions skip missing rows.
Filtered and nullable results do not publish cached summaries. Integer input
constructors still reject floating and masked data. Tensor reductions propagate
NaN and infinity. Neumaier improves summation accuracy but does not guarantee
a correctly rounded result for every input.

### Replacement audit on `438824f`

The [dispatch audit](benchmarks/RESULTS.md#replacement_readiness) returned
`READY_FOR_CORE` with 0 compatibility delegates invoked across
8 native workloads and 1 cached lookup.
The audit also checks snapshot edits and exercises the fallback adapters
separately. Run `python tests/test_replacement_audit.py` with the benchmark
dependencies installed to check dispatch without timing any workloads.

On Apple M5 Pro with 6 Rayon threads, the median over 100 runs of
`(a * 2.5 + b) / sqrt(c)` on 20 million float64 elements was
**2.441688 ms** versus **13.912437 ms** in NumPy (5.697878×).
The [compute matrix](benchmarks/RESULTS.md#compute-matrix) recorded **6/6 VIP** and
**9/10 overall**. Reaching 5.8× with this NumPy baseline would require
lowering the median by 42.991379 µs.
Every warm call reads all inputs and recomputes the result using recycled
output storage. The separate allocation check detected 0 bytes of full-size
Rust allocations. This streaming kernel targets Apple Silicon on macOS.

### Reproduce the replacement audit

Build with the allocation counters as described below. Set the environment
variable `RAYON_NUM_THREADS=6` for both commands to reproduce this run. Run
`python benchmarks/bench_io_parity.py` followed by
`python benchmarks/bench_matrix.py`. The latter reuses the I/O samples on
matching hosts. Rerun both after changing the build. Find the timings in the
[replacement audit](benchmarks/RESULTS.md#replacement-audit) and the
`io_parity` and `matrix` objects in [trials.json](benchmarks/trials.json).
The [optional benchmark workflow](.github/workflows/benchmarks.yml) runs on
manual dispatch and uploads separate machine reports. It leaves the required
[build and test workflow](.github/workflows/ci.yml) unchanged.

## Choosing a storage path

- `vt.from_numpy` shares an existing float64 buffer. The expression sees
  changes made before evaluation. Keep inputs stable during computation.
- `vt.DataFrame(mapping)` creates immutable compressed integer columns.
  Filter returns a bitmap view. A view keeps its source alive. Use
  `to_dict()` to decode selected rows. For frequent in-place edits, keep a
  mutable table until the data is ready for analysis.
- `vt.DataFrame.from_batches(batches)` accepts a stream of equal-schema
  dictionaries. Aligned contiguous native int64 buffers and null-free Arrow
  int64 arrays can be borrowed while encoding. Partial chunks use bounded
  staging. Other integer arrays can require conversion. On CPython, large
  batches of uniquely owned arrays can overlap compression with the next
  generator call. Shared inputs are encoded before advancing the iterator.
- `vt.file_batches(paths)` yields ordered mappings of NumPy views from separate
  native int64 files. Keep the files unchanged during iteration. Pass this
  iterator to `from_batches` to compress the remaining rows on the reader
  threads. Retained Python views keep their batch buffers alive.
- `vt.DataFrame.from_files(paths)` reads separate headerless native int64 files
  of equal length in parallel. It obtains lengths from file metadata and
  packs directly into independent segments. Both streaming constructors
  accept an optional `rows_hint` for the segment directory.
- The output pool retains at most one large vector until the next compatible
  evaluation. Compressed streams also recycle released full-segment buffers
  in a bounded pool. The parallel reader reuses scratch buffers only after
  release. Call `vt.clear_output_cache()` to clear all idle buffers.
  Borrowed NumPy, PyTorch and Arrow views retain their owners.

```python
paths = {"time": "time.bin", "key": "key.bin", "value": "value.bin"}
frame = vt.DataFrame.from_batches(vt.file_batches(paths), encodings={"time": "delta"})
totals = frame.filter("value", ">=", threshold).groupby("key").agg({"value": "sum"})
```

## Build and audit

Run from the repository root in a virtual environment with stable Rust.
The optional allocation audit feature is required for fresh measurements.
Use native CPU flags only for a local build.

```sh
python -m pip install maturin numpy pytest pandas polars torch pyarrow psutil
RUSTFLAGS="-C target-cpu=native" maturin develop --release --features allocation-audit
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test
pytest -v
RAYON_NUM_THREADS=8 python benchmarks/compare_all.py
```

The benchmark needs macOS or Linux for peak RSS. Use `--check` to verify
the saved [measurements](benchmarks/trials.json) and reports. Failed
acceptance checks return a nonzero exit status. See the
[CI workflow](.github/workflows/ci.yml) and [MIT license](LICENSE).

## Numerical and sharing guarantees

The native reader expects a stable file for each column. It partitions reads
by byte length. A missing row hint does not imply an unknown file length.
For producers without a known length, use `from_batches` and see the
[iterator measurements](benchmarks/hint-trials.json). To diagnose ingestion
latency, run [profile_batches.py](benchmarks/profile_batches.py) with the same
Rayon configuration. The [diagnostic samples](benchmarks/batch-profile.json)
time the unchanged file producer alone and a stream of resident NumPy slices
separately. Neither timing replaces the end-to-end batch check.

Tensor sums use Neumaier compensation by default. Set `high_precision=False`
to select ordinary summation and Welford variance. The precision option does
not change the rounding of individual products. Integer columns retain exact
signed totals and extrema. Views without these summaries scan their selection.

Use `vt.from_torch` for compatible CPU tensors without gradients and
`vt.from_arrow` for null-free contiguous floating-point arrays.
Use `to_numpy()`, `to_torch()` or `to_arrow()` on a borrowed tensor to
share the underlying data. Exporting a lazy expression first evaluates it.
Do not concurrently write to shared inputs or resize their backing storage.
