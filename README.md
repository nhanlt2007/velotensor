<p align="center"><img src="assets/logo.svg" width="112" alt="VeloTensor"></p>

# VeloTensor

[![CI](https://github.com/nhanlt2007/velotensor/actions/workflows/ci.yml/badge.svg)](https://github.com/nhanlt2007/velotensor/actions/workflows/ci.yml)
[![License MIT](https://img.shields.io/badge/license-MIT-0f766e)](LICENSE)

VeloTensor is a Rust library for Python that evaluates float64 expressions in
one pass and processes compressed integer tables. Build a lazy expression from
NumPy views, then call `.eval()` for a dense result or reduce it directly.
The execution engine uses SIMD tiles and Rayon workers.

## Install from source

With stable Rust and Python 3.10 or newer, run these commands in a virtual environment.

```sh
git clone https://github.com/nhanlt2007/velotensor.git
cd velotensor
python -m pip install .
```

Use `python -m pip install ".[bridge]"` for PyTorch and Apache Arrow.

## Lazy expressions

```python
import numpy as np
import velotensor as vt

a, b, c = map(vt.array, np.arange(1., 13.).reshape(3, 4))
expr = (a * 2.5 + b) / vt.sqrt(c)
result = expr.eval()             # NumPy ndarray
total = expr.precise_sum()       # reduces directly from the DAG
```

<!-- results:start -->
## Performance

Darwin arm64, Python 3.14.7, numpy 2.6.0, pandas 3.1.2, polars 2.2.0, velotensor 0.1.0

100 trials per engine. Times are medians. Peak RSS includes setup and output. The frame rows below use file batches of 65,536 rows.

| Workload | Reference | Reference ms | VT ms | Speedup | Peak MB, ref / VT |
|---|---|---:|---:|---:|---:|
| scaled | numpy | 14.156125 | 4.424313 | 3.20× | 835.52 / 677.63 |
| combined | numpy | 30.989271 | 4.664938 | 6.64× | 995.56 / 677.63 |
| build | pandas | 19.829083 | 49.463875 | 0.40× | 350.62 / 93.22 |
| build | polars | 19.219083 | 49.463875 | 0.39× | 317.10 / 93.22 |
| build_sum | pandas | 23.624250 | 58.655250 | 0.40× | 351.29 / 87.10 |
| build_sum | polars | 24.574896 | 58.655250 | 0.42× | 320.32 / 87.10 |
| sum | pandas | 1.177979 | 0.000250 | lookup | 350.31 / 78.50 |
| sum | polars | 1.143479 | 0.000250 | lookup | 315.56 / 78.50 |
| mean | pandas | 5.467271 | 0.000250 | lookup | 351.45 / 80.72 |
| mean | polars | 1.167521 | 0.000250 | lookup | 317.29 / 80.72 |
| filter | pandas | 15.023250 | 1.332958 | 11.27× | 469.43 / 79.30 |
| filter | polars | 3.330334 | 1.332958 | 2.50× | 600.15 / 79.30 |
| group | pandas | 62.571895 | 21.703479 | 2.88× | 541.00 / 94.11 |
| group | polars | 38.668917 | 21.703479 | 1.78× | 444.38 / 94.11 |
| roll_mean | pandas | 50.477521 | 12.113125 | 4.17× | 679.35 / 159.37 |
| roll_mean | polars | 116.660667 | 12.113125 | 9.63× | 487.77 / 159.37 |
| roll_std | pandas | 113.819646 | 19.464500 | 5.85× | 758.48 / 160.55 |
| roll_std | polars | 149.138229 | 19.464500 | 7.66× | 488.14 / 160.55 |
| inner | pandas | 108.459917 | 7.896708 | 13.73× | 774.57 / 114.08 |
| inner | polars | 24.464104 | 7.896708 | 3.10× | 816.15 / 114.08 |
| left | pandas | 57.265625 | 4.721459 | 12.13× | 613.43 / 111.30 |
| left | polars | 57.377562 | 4.721459 | 12.15× | 690.83 / 111.30 |

VeloTensor stores input totals at build time. Sum and mean measure lookup latency. Use build_sum for construction plus one reduction.

Across repeated builds from resident NumPy arrays, VeloTensor peaked at 318.34 MB versus 342.18 MB for pandas. Filter returns a view. Build includes compression. [Full results, p95 and methodology](benchmarks/RESULTS.md)
<!-- results:end -->

## Execution and limits

* Aligned native float64 arrays including strided views are borrowed at evaluation.
  Lists, other dtypes and unaligned arrays may require conversion. Keep inputs
  free of concurrent writes and resizing until evaluation finishes.
  Rust transfers ownership of the output buffer to NumPy.
* Expressions support scalar arithmetic and matching shapes. Reuse an expression
  object to share its DAG node. The evaluator traverses the data once in
  parallel chunks with 64-element tiles. Each active chunk uses 512 bytes per
  node plus metadata. No intermediate tensor scales with input length.
  Arithmetic, sqrt and abs use SIMD. Exp and log call scalar math per lane.
* Reductions consume all elements. Dot is the sum of elementwise products,
  intended for vectors. Sum, precise_sum, mean and dot use Neumaier summation.
  Population variance defaults to a corrected two-pass algorithm. Floating-point reductions
  can vary slightly with merge order.

## Compressed integer frames

```python
import velotensor as vt

df = vt.DataFrame({"time": [100, 102, 103], "key": [1, 2, 1], "value": [5, -2, 8]},
                  encodings={"time": "delta"})
filtered = df.filter("value", ">=", 0)
totals = df.groupby("key").agg({"value": "sum", "time": "max"})
means = df["value"].rolling(2).mean()
std = df["value"].rolling(2).std(ddof=1)
rates = vt.DataFrame({"key": [1], "rate": [7]})
joined = df.join(rates, on="key", how="left")
print(joined["rate"].to_numpy())  # [7 -- 7]
```

The input is a mapping of names to one-dimensional, equal-length integer
columns fitting signed int64. Each 256-row block stores bit-packed offsets
from its minimum. Delta mode first computes differences within each block.
Large inputs are sized by block before Rayon workers encode disjoint
ranges of the final buffer. Each immutable input column retains an exact
128-bit sum. Its sum and mean take constant time. Filtered views and newly
joined columns without stored totals fall back to a parallel scan.

The frame owns compressed data. Filtering and hash joins return compressed
frames. Use to_dict() or Series.to_numpy() to materialize arrays explicitly.
Unmatched right values have a separate null bitmap and export as masked arrays.
Joins preserve left order, expand duplicate keys in right order and skip null
keys during matching. Grouping skips null keys and returns sorted arrays in a
dictionary. Available aggregates are sum, count, mean, min and max. Rolling
outputs float64, requires a full valid window and defaults to sample std.
Very wide integer ranges can trigger a slower two-pass variance calculation.

### Selection and peak RSS

Filter evaluates the predicate once, keeping an immutable compressed view with
a shared selection bitmap and seek points every 256 matches. It retains source
storage for nonempty views. Repeated filters compose their bitmaps. Small unique
integer dimensions with a bounded key span use direct lookup and parallel
attribute encoding. Inner joins use the same bitmap representation. Sparse
and duplicate dimensions retain the order-preserving hash multimap path.
Native result timings exclude optional conversion to dense NumPy arrays.

Use bounded ingestion when the full source does not already live in memory.
The optional `rows_hint` reserves space using observed bit widths. Omit it
when the stream length is unknown. A low or high estimate changes allocation
behavior only. It never truncates the input or adds rows.

A separate [100-build comparison per setting](benchmarks/hint-trials.json)
on the same 10-million-row fixture recorded 266.37 MB peak RSS without
a hint and 92.50 MB with the exact count. Median build times were 52.11 ms
and 51.35 ms respectively. Memory use depends on allocator behavior and the
distribution of values across batches. Run `python benchmarks/check_hint.py`
to repeat that comparison.

```python
import numpy as np
import velotensor as vt

def batches(n):
    for start in range(0, n, 65536):
        t = np.arange(start, min(n, start+65536), dtype=np.int64)
        yield {"time": t, "key": t % 4096}

df = vt.DataFrame.from_batches(
    batches(10_000_000), encodings={"time": "delta"}, rows_hint=10_000_000
)
```

## Precision and buffer sharing

```python
import numpy as np
import velotensor as vt

x = vt.from_numpy(np.array([1e16, 1., -1e16]), high_precision=True)
assert x.sum() == 1.
assert x.sum(high_precision=False) == 0.
result = vt.from_numpy((x * 2).eval())
a = result.to_numpy()
t = result.to_torch()
b = result.to_arrow()
assert a.ctypes.data == t.data_ptr() == b.buffers()[1].address
assert vt.from_arrow(b).sum() == vt.from_torch(t).sum() == 2.
```

The reduction flag defaults to true for compatibility with compensated sums.
A reduction argument overrides the expression flag. Binary expressions preserve
high precision if either tensor requests it. Sum, mean and dot compensate
addition using Neumaier. Products remain float64. Variance recomputes the DAG
for a second pass and corrects for rounding of the mean. False selects ordinary
parallel addition and Welford variance. precise_sum always compensates.
Floating-point overflow and rounding in elementwise operations remain possible.

* from_numpy and array(copy=False) require aligned native float64 arrays.
  to_numpy() shares existing leaf storage. eval() always creates a result.
  Exporting a composite expression evaluates it once per call. To share one
  computed result across consumers, wrap the evaluated array as above.
* from_torch accepts strided float64 CPU tensors without gradient tracking.
  to_torch uses DLPack. CPU DLPack imports use from_dlpack. For legacy
  capsule compatibility, exports require writable buffers with nonnegative
  strides. No GPU transfer or autograd graph is created.
* from_arrow accepts a null-free float64 Array or one-chunk ChunkedArray.
  Arrow imports are read-only. to_arrow and pa.array(expr) require contiguous
  one-dimensional float64 data. Treat shared data as immutable while Arrow
  consumers hold it. Compressed integer DataFrames require decoding and are
  outside the zero-copy tensor interface.
* Do not resize or mutate shared buffers concurrently. Views keep their owner
  alive. Use to_numpy(copy=True) to obtain independent writable storage.

## Reproduce the tests and measurements

```sh
python -m pip install ".[test,bridge,benchmark]"
cargo test --locked
python -m pytest -q
python benchmarks/check_phase3.py
python benchmarks/compare_all.py
```

The full benchmark requires macOS or Linux for process RSS measurement.
It rewrites [the raw timings](benchmarks/trials.json), the tables above and
[the detailed report](benchmarks/RESULTS.md). Use `--check` to validate the
published tables on any CI platform or `--render` to refresh them from saved data.
The published measurements used a local release build with
`RUSTFLAGS="-C target-cpu=native"`. Apply that flag during installation only
for builds intended for your own CPU.

## License

[MIT](LICENSE)
