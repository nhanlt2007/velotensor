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

| Workload | NumPy ms | pandas ms | Polars ms | VeloTensor ms | VT peak MB |
|---|---:|---:|---:|---:|---:|
| Scaled expression | 13.725521 | — | — | 2.450208 | 679.77 |
| Combined expression | 29.749063 | — | — | 6.950000 | 679.72 |
| NumPy view | 0.000009 | — | — | 0.000707 | 117.83 |
| Resident frame | — | 0.020250 | 0.010354 | 2.834584 | 313.18 |
| File batches | — | 7.836792 | 7.410687 | 4.008646 | 76.89 |
| File build + sum | — | 9.174188 | 8.739646 | 4.296021 | 76.79 |
| Filter + group sum | — | 19.031416 | 10.473229 | 2.753166 | 81.10 |
| Sum | — | 0.920125 | 0.887375 | 0.000176 | 74.20 |
| Mean | — | 3.468562 | 0.942771 | 0.000172 | 73.58 |
| Minimum | — | 0.984354 | 1.183480 | 0.000186 | 74.01 |
| Maximum | — | 0.969271 | 1.199750 | 0.000186 | 73.96 |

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
a correctly rounded result for every input. If a partial sum or sum of squares
overflows, the reduction retries with power-of-two scaling. This may require
another scan. Finite inputs can still have a sum or variance outside float64
range. Individual arithmetic operations in an expression can also overflow.
The native tensor API rejects masked values before coercion. Integer imports
validate unsigned ranges before converting either byte order to int64.

### Replacement audit

Run `python tests/test_replacement_audit.py` with benchmark dependencies installed
to exercise core dispatch, snapshot edits and the seven external controls.
See [recorded dispatch evidence](benchmarks/RESULTS.md#replacement_readiness)
and the [compute matrix](benchmarks/RESULTS.md#compute-matrix) for the measured
speedup, signed gap to 5.8×, timing distribution and allocation audit.
Every warm call reads all inputs and recomputes the result using recycled
output storage. The streaming kernel targets Apple Silicon on macOS.

### Reproducibility limits

The [hardening runs](benchmarks/hardening-scaled.json) include the earlier
Fused Math misses. On the same release wheel, the six-thread reference suite
passed at 5.60×. The separate six-thread matrix measured 4.87× and 5.11×
after a one-minute pause. The seven-thread matrix measured 5.53×.
The 5.5× threshold passed for the published configuration with little margin.
These are separate 100-trial runs on one machine. Thread count alone does
not explain the variation. The 5.8× stretch goal remains open.

### Reproduce the replacement audit

Build with the allocation counters as described below. Set the environment
variable `RAYON_NUM_THREADS=7` for the two extended audit commands. The reference suite uses 6 threads. Run
`python benchmarks/bench_io_parity.py` followed by
`python benchmarks/bench_matrix.py`. The first stages `io-run.json` locally.
The second reuses a staged run only if machine, versions, thread count,
revision and build metadata match. It validates both suites together before
merging them into `trials.json`. Rerun both after changing any code. Find the timings in the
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
python -m pip install maturin numpy pytest hypothesis pandas polars torch pyarrow psutil
export RUSTFLAGS="-C target-cpu=native"
export RAYON_NUM_THREADS=6
maturin develop --release --features allocation-audit
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test
pytest -v
python benchmarks/compare_all.py
export RAYON_NUM_THREADS=7
python benchmarks/bench_io_parity.py
python benchmarks/bench_matrix.py
python benchmarks/compare_all.py --check
```

Each suite records its own source revision and extension digest. The reference
runner updates its own cases and embeds its six controls alongside the other
suites. Run writers sequentially. Each output file is replaced atomically.
If publication stops between files, use `--render` to regenerate the Markdown
from the validated JSON. Use `--check` in CI to catch stale reports, missing
evidence, changed thresholds and failed VIP gates. The four stretch targets
are reported separately.

The reference benchmark needs macOS or Linux for peak RSS. Use `--check` to verify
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

## Release and safety

See the [release checklist](RELEASING.md), [security policy](SECURITY.md)
and [changelog](CHANGELOG.md). The [wheel workflow](.github/workflows/wheels.yml)
builds candidates for CPython 3.10–3.14. It tests each artifact before
attestation. No release is published automatically.
