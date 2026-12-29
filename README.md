<p align="center"><img src="assets/logo.svg" width="112" alt="VeloTensor"></p>

# VeloTensor

[![CI on published main](assets/ci.svg)](.github/workflows/ci.yml)
[![Rust](assets/rust.svg)](Cargo.toml)
[![PyO3](assets/pyo3.svg)](src/lib.rs)
[![MIT](assets/mit.svg)](LICENSE)

VeloTensor fuses NumPy-style expressions into parallel Rust loops and packs
integer columns for analytical queries. Borrow a NumPy vector, build an
expression and evaluate it directly into its output.

```python
import velotensor as vt
a, b, c = map(vt.from_numpy, (a, b, c))
y = ((a * 2.5 + b) / vt.sqrt(c)).eval()
```

Use `.sum()` in place of `.eval()` to reduce directly.
Inputs must be aligned native float64 arrays of matching shape.

## Why switch from NumPy / pandas / Polars?

<!-- results:start -->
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

| Workload | NumPy ms | pandas ms | Polars ms | VeloTensor ms | VT peak MB |
|---|---:|---:|---:|---:|---:|
| Scaled expression | 15.486626 | — | — | 2.903208 | 677.27 |
| Combined expression | 32.727646 | — | — | 5.610959 | 677.28 |
| NumPy view | 0.000010 | — | — | 0.000702 | 116.88 |
| Resident frame | — | 0.020417 | 0.010459 | 2.792437 | 313.62 |
| File batches | — | 7.984459 | 7.690833 | 3.843000 | 77.43 |
| File build + sum | — | 9.047688 | 8.447249 | 3.630625 | 76.32 |
| Filter + group sum | — | 19.082687 | 13.664292 | 5.798604 | 88.98 |
| Sum | — | 0.943583 | 0.883792 | 0.000139 | 73.94 |
| Mean | — | 3.464125 | 0.910083 | 0.000134 | 73.97 |
| Minimum | — | 0.930604 | 1.169750 | 0.000142 | 73.94 |
| Maximum | — | 0.939563 | 1.172333 | 0.000148 | 74.22 |

Input columns store totals and extrema during compression. The individual reductions measure metadata access. Build + sum includes ingestion and the first lookup. The parallel iterator yields NumPy views to pandas and Polars. VeloTensor compresses the same column buffers directly inside reader workers.

[Detailed results and methodology](benchmarks/RESULTS.md) · [Raw trials](benchmarks/trials.json)
<!-- results:end -->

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
python -m pip install maturin numpy pytest pandas polars torch pyarrow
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
