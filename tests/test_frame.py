import operator

import numpy as np
import pytest
import velotensor as vt


@pytest.mark.parametrize("encoding", ["packed", "delta"])
@pytest.mark.parametrize("n", [0, 1, 255, 256, 257, 10003])
def test_round_trip(encoding, n):
    x = np.random.default_rng(n).integers(-(2**63), 2**63, n, dtype=np.int64)[::-1]
    frame = vt.DataFrame({"x": x}, encodings={"x": encoding})
    assert frame["x"].encoding == encoding
    assert len(frame) == n
    np.testing.assert_array_equal(frame["x"].to_numpy(), x)
    assert frame["x"].sum() == sum(map(int, x))
    if n:
        assert frame["x"].mean() == pytest.approx(sum(map(int, x))/n)
    else:
        assert np.isnan(frame["x"].mean())


def test_compression_and_ownership():
    x = np.arange(1024) + 1700000000
    df = vt.DataFrame({"x": x, "y": x % 4}, encodings={"x": "delta"})
    assert df.nbytes < x.nbytes//4
    x[:] = 0
    assert df["x"].to_numpy()[0] == 1700000000


@pytest.mark.parametrize("op,fn", [
    (">", operator.gt), (">=", operator.ge), ("<", operator.lt),
    ("<=", operator.le), ("==", operator.eq), ("!=", operator.ne),
])
def test_filter(op, fn):
    x = np.arange(999)
    df = vt.DataFrame({"x": x, "k": x % 7}, encodings={"x": "delta"})
    out = df.filter("k", op, 3)
    assert out["x"].encoding == "delta"
    np.testing.assert_array_equal(out["x"].to_numpy(), x[fn(x % 7, 3)])


@pytest.mark.parametrize("op", ["sum", "count", "min", "max", "mean"])
def test_groups(op):
    pd = pytest.importorskip("pandas")
    x = np.arange(550001)
    data = {"k": x % 23 - 10, "x": x, "y": 5 - x % 127}
    spec = {"x": op, "y": "mean"}
    expected = pd.DataFrame(data).groupby("k").agg(spec).reset_index()
    result = vt.groupby(vt.DataFrame(data, encodings={"x": "delta"}), "k").agg(spec)
    for k in expected:
        np.testing.assert_allclose(result[k], expected[k], rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("window", [1, 2, 64, 257, 1000000])
def test_windows(window):
    pd = pytest.importorskip("pandas")
    x = np.random.default_rng(20).integers(-300, 300, 263019)
    frame = vt.DataFrame({"x": x}, encodings={"x": "delta"})
    actual = vt.rolling(frame["x"], window)
    ref = pd.Series(x).rolling(window)
    np.testing.assert_allclose(actual.mean(), ref.mean(), atol=1e-12)
    for ddof in [0, 1]:
        np.testing.assert_allclose(actual.std(ddof), ref.std(ddof=ddof), atol=1e-9)
    np.testing.assert_allclose(frame.rolling(window).mean()["x"], actual.mean())


def test_integer_extremes():
    hi, lo = 2**63-1, -(2**63)
    df = vt.DataFrame({"x": [hi, hi-1, lo, lo+1], "k": [0, 0, 1, 1]})
    np.testing.assert_allclose(df["x"].rolling(2).std(0), [np.nan, .5, (hi-1-lo)/2, .5])
    assert df.groupby("k").agg({"x": "sum"})["x"].tolist() == [2*hi-1, 2*lo+1]


@pytest.mark.parametrize("how", ["left", "inner"])
@pytest.mark.parametrize("keys", [[], [0, 1], [1, 1, 2, 3, 3]])
def test_joins(keys, how):
    pd = pytest.importorskip("pandas")
    left = {"k": np.arange(777) % 6, "x": np.arange(777)}
    right = {"k": np.array(keys, dtype=np.int64), "x": np.arange(len(keys))*7}
    expected = pd.DataFrame(left).merge(pd.DataFrame(right), how=how, on="k", suffixes=("", "_right"))
    a, b = [vt.DataFrame(data, encodings={"x": "delta"}) for data in (left, right)]
    actual = a.join(b, "k", how)
    assert actual.columns == tuple(expected.columns)
    for k, col in actual.to_dict().items():
        np.testing.assert_allclose(np.ma.asarray(col, dtype=float).filled(np.nan), expected[k])
    assert actual["x_right"].sum() == expected["x_right"].sum()


def test_nulls_and_empty_groups():
    a = vt.DataFrame({"k": [0, 1, 2, 1]})
    b = vt.DataFrame({"k": [1, 2], "x": [5, 8]})
    out = a.join(b, "k", "left")
    assert out["x"].to_numpy().tolist() == [None, 5, 8, 5]
    assert out["x"].mean() == 6
    assert out.groupby("k").agg({"x": "min"})["x"].tolist() == [None, 5, 8]
    assert out.groupby("k").agg({"x": "count"})["x"].tolist() == [0, 2, 1]
    np.testing.assert_allclose(out["x"].rolling(2).mean(), [np.nan, np.nan, 6.5, 6.5])
    assert len(out.filter("x", "!=", 5)) == 1
    assert not len(out.filter("k", ">", 42).groupby("x").agg({"k": "sum"})["k"])


def test_errors():
    for data in ({"x": [1.5]}, {"x": [[1]]}, {"x": ["a"]}):
        with pytest.raises(TypeError):
            vt.DataFrame(data)
    with pytest.raises(OverflowError):
        vt.DataFrame({"x": np.array([2**63], dtype=np.uint64)})
    with pytest.raises(ValueError):
        vt.DataFrame({"x": [1], "y": []})
    a = vt.DataFrame({"k": [1], "x": [2]})
    with pytest.raises(ValueError):
        a.rolling(0)
    with pytest.raises(ValueError):
        a.filter("x", "bad", 1)
    with pytest.raises(ValueError):
        a.join(a, "k", how="outer")
    with pytest.raises(ValueError):
        a.groupby("k").agg({"x": "bad"})


@pytest.mark.parametrize("width", [*range(18), 32, 63])
def test_bitmap_widths(width):
    x = np.random.default_rng(width).integers(0, 1 << width, 8191, dtype=np.int64)
    x[::256] = 0
    x[1::256] = (1 << width) - 1
    y = np.arange(len(x)) - 4500
    df = vt.DataFrame({"x": x, "y": y}, encodings={"y": "delta"})
    bound = (1 << width)//3
    selected = df.filter("x", ">=", bound)
    np.testing.assert_array_equal(selected["y"].to_numpy(), y[x >= bound])
    subset = selected.filter("y", "<", 234).filter("x", "!=", 2)
    mask = (x >= bound) & (y < 234) & (x != 2)
    np.testing.assert_array_equal(subset["x"].to_numpy(), x[mask])
    assert subset["y"].sum() == y[mask].sum()


def test_stream_ingestion():
    x = np.arange(10003)
    parts = np.split(x, [0, 11, 255, 256, 257, 5000, 5000])
    df = vt.DataFrame.from_batches(({"t": p, "k": p % 5} for p in parts),
                                   encodings={"t": "delta"})
    np.testing.assert_array_equal(df["t"].to_numpy(), x)
    np.testing.assert_array_equal(df["k"].to_numpy(), x % 5)
    assert df.nbytes == vt.DataFrame({"t": x, "k": x % 5}, encodings={"t": "delta"}).nbytes
    assert len(vt.DataFrame.from_batches([])) == 0
    with pytest.raises(ValueError):
        vt.DataFrame.from_batches([{"x": [1]}, {"y": [1]}])
    with pytest.raises(ValueError):
        vt.DataFrame.from_batches([{"x": [1], "y": []}])


@pytest.mark.parametrize("how", ["inner", "left"])
@pytest.mark.parametrize("keys", [[-5, -3, -2, 0, 1, 2], [-5, -5, 0, 2], [-(2**63), 2**63-1, 0]])
def test_view_joins_and_aggregates(how, keys):
    pd = pytest.importorskip("pandas")
    x = np.arange(140019)
    data = {"t": x, "k": x % 11 - 5}
    dim = {"k": np.array(keys, dtype=np.int64), "rate": np.arange(len(keys))*5}
    df = vt.DataFrame(data, encodings={"t": "delta"}).filter("k", "!=", 4)
    right = vt.DataFrame(dim, encodings={"rate": "delta"})
    out = df.join(right, "k", how)
    ref = pd.DataFrame(data).query("k != 4").merge(pd.DataFrame(dim), on="k", how=how)
    for name, col in out.to_dict().items():
        np.testing.assert_allclose(np.ma.asarray(col, dtype=float).filled(np.nan), ref[name])
    sub = out.filter("rate", ">=", 5)
    expected = ref[ref.rate >= 5]
    np.testing.assert_array_equal(sub["t"].to_numpy(), expected.t)
    np.testing.assert_allclose(sub["t"].rolling(7).mean(), expected.t.rolling(7).mean())
    np.testing.assert_array_equal(sub.groupby("k").agg({"t": "sum"})["t"],
                                  expected.groupby("k").t.sum())


def test_nullable_dimension():
    dim = vt.DataFrame({"k": [-2, -1, 0]}).join(
        vt.DataFrame({"k": [0], "attr": [99]}), "k", "left")
    df = vt.DataFrame({"k": [-1, -1, 0, 1, 2]})
    assert df.join(dim, "k", "inner")["attr"].to_numpy().tolist() == [None, None, 99]
    assert df.join(dim, "k", "left")["attr"].to_numpy().tolist() == [None, None, 99, None, None]


@pytest.mark.parametrize("encoding", ["packed", "delta"])
@pytest.mark.parametrize("hint", [0, 10, 200003, 250000])
def test_input_totals_and_size_hint(encoding, hint):
    rng = np.random.default_rng(77)
    x = rng.integers(-500, 500, 200003, dtype=np.int64)
    x[:300] = np.iinfo(np.int64).max
    x[-99:] = np.iinfo(np.int64).min
    x[50000:90000] = 8
    pieces = np.split(x, [0, 2, 256, 257, 65536, 190001, 200001])
    opts = {"x": encoding}
    full = vt.DataFrame({"x": x}, encodings=opts)
    stream = vt.DataFrame.from_batches(({"x": a} for a in pieces),
                                       encodings=opts, rows_hint=hint)
    assert full.nbytes == stream.nbytes
    expected = sum(map(int, x))
    for df in (full, stream):
        np.testing.assert_array_equal(df["x"].to_numpy(), x)
        assert df["x"].sum() == expected
        assert df["x"].mean() == float(expected)/len(x)
        assert df.filter("x", "==", 8)["x"].sum() == 8 * np.count_nonzero(x == 8)


def test_sum_uses_owned_values():
    x = np.full(100001, np.iinfo(np.int64).max, dtype=np.int64)
    df = vt.DataFrame({"x": x})
    expected = int(x[0]) * len(x)
    x[:] = 0
    assert df["x"].sum() == expected
    with pytest.raises(ValueError):
        vt.DataFrame.from_batches([], rows_hint=-1)


@pytest.mark.parametrize("step", [-1, 1])
def test_unit_delta_batches(step):
    x = step * np.arange(150001)
    y = x.copy()
    y[97:] -= step
    df = vt.DataFrame.from_batches(
        ({"a": x[i:i+65536], "b": y[i:i+65536]} for i in range(0, len(x), 65536)),
        encodings={"a": "delta", "b": "delta"}, rows_hint=len(x))
    for name, ref in (("a", x), ("b", y)):
        np.testing.assert_array_equal(df[name].to_numpy(), ref)
        assert df[name].sum() == ref.sum()


@pytest.mark.parametrize("n", [0, 1, 65535, 65536, 65537, 196611])
@pytest.mark.parametrize("hint", [0, 1, 999999])
def test_segmented_inputs(tmp_path, n, hint):
    rng = np.random.default_rng(19)
    cols = dict(t=np.arange(n, dtype=np.int64), k=rng.integers(-4, 7, n, dtype=np.int64),
                value=rng.integers(-2**63, 2**63, n, dtype=np.int64))
    paths = {k: tmp_path / k for k in cols}
    for k, x in cols.items():
        x.tofile(paths[k])
    opts = dict(encodings={"t": "delta"}, rows_hint=hint)
    frames = [vt.DataFrame.from_files(paths, **opts),
              vt.DataFrame.from_batches(({k: memoryview(x[i:i+17001]) for k, x in cols.items()}
                                         for i in range(0, max(n, 1), 17001)), **opts)]
    for df in frames:
        for k, x in cols.items():
            np.testing.assert_array_equal(df[k].to_numpy(), x)
            assert df[k].sum() == sum(map(int, x))
            assert df[k].min() == (x.min() if n else None)
            assert df[k].max() == (x.max() if n else None)
        mask = cols["k"] >= 3
        sub = df.filter("k", ">=", 3)
        np.testing.assert_array_equal(sub["t"].to_numpy(), cols["t"][mask])
        assert sub["k"].min() == (cols["k"][mask].min() if mask.any() else None)
        assert sub["k"].max() == (cols["k"][mask].max() if mask.any() else None)


def test_files_errors(tmp_path):
    a = tmp_path/"a"
    b = tmp_path/"b"
    a.write_bytes(bytes(7))
    with pytest.raises(ValueError):
        vt.DataFrame.from_files({"a": a})
    a.write_bytes(bytes(8))
    b.write_bytes(bytes(16))
    with pytest.raises(ValueError):
        vt.DataFrame.from_files({"a": a, "b": b})


def test_arrow_batch_buffers():
    pa = pytest.importorskip("pyarrow")
    data = pa.array(np.arange(140000, dtype=np.int64)).slice(5)
    df = vt.DataFrame.from_batches([{"x": data}])
    np.testing.assert_array_equal(df["x"].to_numpy(), data.to_numpy())
    with pytest.raises(ValueError):
        vt.DataFrame.from_batches([{"x": pa.array([1, None])}])


def test_large_stream_relational_ops():
    n = 3*65536+151
    values = np.arange(n, dtype=np.int64)
    keys = values % 83
    df = vt.DataFrame.from_batches(
        ({"time": values[i:i+65536], "k": keys[i:i+65536]} for i in range(0, n, 65536)),
        encodings={"time": "delta"})
    dim = vt.DataFrame({"k": np.arange(55), "val": np.arange(55)*3})
    matched = df.join(dim, "k", "inner")
    np.testing.assert_array_equal(matched["time"].to_numpy(), values[keys < 55])
    grouped = matched.filter("k", ">=", 17).groupby("k").agg({"time": "sum"})
    np.testing.assert_array_equal(grouped["time"], [values[keys == i].sum() for i in range(17,55)])
    np.testing.assert_array_equal(df["time"].rolling(7).mean()[6:], values[3:-3])
    np.testing.assert_array_equal(df.join(dim, "k", "left")["val"].to_numpy().mask, keys >= 55)


@pytest.mark.parametrize("op", ["sum", "min", "max", "mean", "count"])
def test_dense_masked_groups(op):
    pd = pytest.importorskip("pandas")
    i = np.arange(262159, dtype=np.int64)
    data = {"k": (i % 79) * 3 - 200, "x": i * 17 % 523 - 300}
    frame = vt.DataFrame.from_batches(
        {k: v[start:start+65536] for k, v in data.items()}
        for start in range(0, len(i), 65536))
    actual = frame.filter("x", "<", 13).groupby("k").agg({"x": op})
    expected = pd.DataFrame(data)[data["x"] < 13].groupby("k").agg({"x": op}).reset_index()
    for k in expected:
        np.testing.assert_allclose(actual[k], expected[k], rtol=1e-12, atol=1e-12)


def test_segment_reuse_keeps_views_and_overwrites_offsets():
    rng = np.random.default_rng(911)
    n = 65536
    x = rng.integers(0, 1024, n, dtype=np.int64)
    old = vt.DataFrame.from_batches([{"x": x}]).filter("x", ">", 500)
    for offset in [0, -240, 10000, -1901]:
        y = x[::-1] + offset
        frame = vt.DataFrame.from_batches([{"x": y}])
        np.testing.assert_array_equal(frame["x"].to_numpy(), y)
        del frame
    vt.clear_output_cache()
    np.testing.assert_array_equal(old["x"].to_numpy(), x[x > 500])


@pytest.mark.parametrize("reuse", ["array", "view", "fresh", "weak"])
def test_prefetch_ownership(reuse):
    import threading
    import weakref
    tid = threading.get_ident()
    n = 65536
    buf = np.empty(n, dtype=np.int64)
    refs = []

    def batches():
        for i in range(5):
            assert threading.get_ident() == tid
            buf.fill(i)
            if reuse == "fresh":
                yield {"k": buf.copy(), "x": np.arange(n) + i}
            elif reuse == "view":
                yield {"k": buf.view(), "x": buf + 10}
            elif reuse == "weak":
                a = buf.copy()
                refs.append(weakref.ref(a))
                yield {"k": a, "x": buf + 10}
                a.fill(-1)
            else:
                yield {"k": buf, "x": buf + 10}
        buf.fill(-1)

    frame = vt.DataFrame.from_batches(batches())
    np.testing.assert_array_equal(frame["k"].to_numpy(), np.repeat(np.arange(5), n))
    assert all(ref() is None for ref in refs)


def test_prefetch_generator_exception():
    def batches():
        yield {"k": np.arange(65536), "v": np.ones(65536, dtype=np.int64)}
        raise RuntimeError("producer stopped")

    with pytest.raises(RuntimeError, match="producer stopped"):
        vt.DataFrame.from_batches(batches())


@pytest.mark.parametrize("n", [0, 1, 65536, 65537, 12*65536+11])
def test_shared_file_batches(tmp_path, n):
    x = np.arange(n, dtype=np.int64)
    columns = {"t": x, "k": x % 47}
    paths = {k: tmp_path/k for k in columns}
    for k, path in paths.items():
        columns[k].tofile(path)
    opts = {"encodings": {"t": "delta"}}
    reader = vt.file_batches(paths)
    assert iter(reader) is reader
    full = vt.DataFrame.from_batches(reader, **opts)
    assert list(reader) == []
    for k, arr in columns.items():
        np.testing.assert_array_equal(full[k].to_numpy(), arr)
    reader = vt.file_batches(paths)
    first = next(reader, None)
    tail = vt.DataFrame.from_batches(reader, **opts)
    for k, arr in columns.items():
        np.testing.assert_array_equal(tail[k].to_numpy(), arr[65536:])
        if n:
            np.testing.assert_array_equal(first[k], arr[:65536])
    batches = list(vt.file_batches(paths))
    if n:
        np.testing.assert_array_equal(np.concatenate([b["k"] for b in batches]), columns["k"])


def test_shared_reader_errors(tmp_path):
    a, b = tmp_path/"a", tmp_path/"b"
    a.write_bytes(bytes(9))
    with pytest.raises(ValueError):
        vt.file_batches({"a": a})
    a.write_bytes(bytes(16))
    b.write_bytes(bytes(8))
    with pytest.raises(ValueError):
        vt.file_batches({"a": a, "b": b})
    it = vt.file_batches({"a": a})
    a.write_bytes(bytes(8))
    with pytest.raises(OSError):
        next(it)


def test_irregular_delta_endpoints():
    x = np.arange(65536, dtype=np.int64)
    x[128::256] = -11
    col = vt.DataFrame.from_batches([{"x": x}], encodings={"x": "delta"})["x"]
    np.testing.assert_array_equal(col.to_numpy(), x)
    assert col.min() == -11
    assert col.sum() == x.sum()
