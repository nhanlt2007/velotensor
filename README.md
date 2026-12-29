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
Darwin arm64 · Python 3.14.7 · numpy 2.6.0 · pandas 3.1.2 · polars 2.2.0 · velotensor 0.1.0 · Rayon threads 12

Host load average (one minute) at start and finish was 1.83 and 7.80 on 15 logical CPUs. Concurrent work can affect these sequential measurements.

6,400 timed trials, 100 per case. Tables show median wall time for 10,000,000 rows or 20,000,000 elements for fused math. File ingestion uses the native reader without a row hint unless labeled otherwise.

An additional 200 trials measured the Python batch iterator. Without a hint it took 32.096812 ms at 84.16 MB peak RSS. With a hint it took 31.365938 ms at 83.28 MB. Build and memory gates require both unhinted paths to pass. The iterator uses the same NumPy file reads as pandas and Polars.

| Acceptance check | Measured | Required | Status |
|---|---|---|---|
| Batch build | iterator 32.0968 ms · native 4.3804 ms · slower path 0.51× Polars | ≤12 ms and ≥1.6× | ❌ Miss |
| NumPy float64 view | 0.000677 ms · shared storage | ≤1.5 ms | ✅ Pass |
| Build peak RSS | 84.16 MB · 75.72% / 73.78% saved | ≤95 MB and ≥70% vs each | ✅ Pass |
| Scaled expression | 2.6896 ms · 4.99× NumPy | ≤8 ms and ≥5.5× with no temporary tensor | ❌ Miss |
| Filter + group sum | 2.1422 ms · 5.31× Polars | ≤18 ms and faster than Polars | ✅ Pass |
| Slowest metadata lookup | 0.000157 ms | ≤0.001 ms | ✅ Pass |

RSS savings compare against pandas and Polars, in that order. The NumPy view check borrows an existing vector. Building a compressed frame is separate.

| Workload | NumPy ms | pandas ms | Polars ms | VeloTensor ms | VT peak MB |
|---|---:|---:|---:|---:|---:|
| Scaled expression | 13.423541 | — | — | 2.689646 | 677.35 |
| Combined expression | 29.702438 | — | — | 3.875458 | 677.49 |
| NumPy view | 0.000010 | — | — | 0.000677 | 116.44 |
| Resident frame | — | 0.018584 | 0.009583 | 2.725855 | 312.15 |
| File batches | — | 16.585709 | 16.525854 | 4.380396 | 79.02 |
| File build + sum | — | 17.434104 | 17.397583 | 4.194605 | 75.48 |
| Filter + group sum | — | 20.224104 | 11.373729 | 2.142250 | 80.20 |
| Sum | — | 0.912313 | 0.913896 | 0.000135 | 71.40 |
| Mean | — | 3.526917 | 1.131146 | 0.000137 | 72.19 |
| Minimum | — | 1.133792 | 1.229396 | 0.000142 | 72.29 |
| Maximum | — | 1.036542 | 1.284521 | 0.000157 | 72.76 |

Input columns store totals and extrema during compression. The individual reductions measure metadata access. Build + sum includes ingestion and the first lookup. The native file reader and the Python batch iterator have different costs.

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
  staging. Other integer arrays can require conversion.
- `vt.DataFrame.from_files(paths)` reads separate headerless native int64 files
  of equal length in parallel. It obtains lengths from file metadata and
  packs directly into independent segments. Both streaming constructors
  accept an optional `rows_hint` for the segment directory.
- The output pool retains at most one large vector until the next compatible
  evaluation. Compressed streams also recycle released full-segment buffers
  in a bounded pool. Call `vt.clear_output_cache()` to clear both pools.
  Borrowed NumPy, PyTorch and Arrow views retain their owners.

```python
frame = vt.DataFrame.from_files(
    {"time": "time.bin", "key": "key.bin", "value": "value.bin"},
    encodings={"time": "delta"},
)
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
RAYON_NUM_THREADS=12 python benchmarks/compare_all.py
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
