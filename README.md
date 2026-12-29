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
| scaled | numpy | 15.7932 | 5.2346 | 3.02× | 835.73 / 677.56 |
| combined | numpy | 31.3793 | 4.5057 | 6.96× | 995.30 / 677.46 |
| build | pandas | 14.9010 | 50.0461 | 0.30× | 345.16 / 222.53 |
| build | polars | 15.6413 | 50.0461 | 0.31× | 320.65 / 222.53 |
| sum | pandas | 0.9489 | 1.6014 | 0.59× | 344.28 / 63.44 |
| sum | polars | 0.8996 | 1.6014 | 0.56× | 312.03 / 63.44 |
| mean | pandas | 3.5056 | 1.6361 | 2.14× | 344.33 / 63.47 |
| mean | polars | 1.0079 | 1.6361 | 0.62× | 312.02 / 63.47 |
| filter | pandas | 11.1149 | 0.5574 | 19.94× | 462.52 / 63.47 |
| filter | polars | 2.2978 | 0.5574 | 4.12× | 515.51 / 63.47 |
| group | pandas | 32.9709 | 12.7780 | 2.58× | 539.05 / 96.78 |
| group | polars | 21.7025 | 12.7780 | 1.70× | 441.14 / 96.78 |
| roll_mean | pandas | 44.3451 | 7.4306 | 5.97× | 674.53 / 143.52 |
| roll_mean | polars | 87.7625 | 7.4306 | 11.81× | 484.16 / 143.52 |
| roll_std | pandas | 97.7115 | 10.2346 | 9.55× | 754.86 / 143.44 |
| roll_std | polars | 130.7625 | 10.2346 | 12.78× | 484.08 / 143.44 |
| inner | pandas | 79.8197 | 6.4869 | 12.30× | 770.24 / 100.55 |
| inner | polars | 20.2088 | 6.4869 | 3.12× | 798.51 / 100.55 |
| left | pandas | 47.0964 | 3.6652 | 12.85× | 608.71 / 104.87 |
| left | polars | 44.1602 | 3.6652 | 12.05× | 681.08 / 104.87 |

Across repeated builds from resident NumPy arrays, VeloTensor peaked at 1198.10 MB versus 342.18 MB for pandas. Filter returns a view. Build includes compression. [Full results, p95 and methodology](benchmarks/RESULTS.md)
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

```python
import numpy as np
import velotensor as vt

def batches(n):
    for start in range(0, n, 65536):
        t = np.arange(start, min(n, start+65536), dtype=np.int64)
        yield {"time": t, "key": t % 4096}

df = vt.DataFrame.from_batches(batches(10_000_000), encodings={"time": "delta"})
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
