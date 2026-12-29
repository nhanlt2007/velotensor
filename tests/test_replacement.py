import math
import numpy as np
import pytest
import velotensor as vt


@pytest.mark.parametrize("shape", [(0,), (0, 3), (13,), (21, 5), (2, 4, 5)])
def test_norm(shape):
    x = np.random.default_rng(1).normal(size=shape)
    np.testing.assert_allclose(vt.norm(x), np.linalg.norm(x.ravel()), rtol=1e-12, atol=1e-12)
    assert vt.from_numpy(x).norm() == vt.norm(x)


def test_scaled_norm_and_layout():
    assert vt.norm(np.array([3e200, 4e200])) == pytest.approx(5e200)
    assert vt.norm(np.array([3e-200, 4e-200])) == pytest.approx(5e-200, abs=0)
    assert math.isnan(vt.norm(np.array([np.inf, np.nan])))
    assert math.isinf(vt.norm(np.array([-np.inf])))
    for a in (np.arange(12.)[::2], np.ones((2, 3)).T, np.arange(5), np.arange(8., dtype="f4")):
        with pytest.raises(ValueError):
            vt.norm(a)
    with pytest.raises(ValueError):
        vt.matmul(np.eye(3)[:, ::-1], np.eye(3))
    with pytest.raises(ValueError):
        vt.matmul(np.eye(2), np.eye(3))
    with pytest.raises(ValueError):
        vt.matmul(np.ones(4), np.ones(4))


@pytest.mark.parametrize("m,k,n", [(0, 4, 5), (4, 0, 2), (2, 4, 0), (1, 1, 1),
                                  (13, 17, 129), (9, 20, 256)])
def test_matmul(m, k, n):
    rng = np.random.default_rng(7)
    a, b = rng.normal(size=(m, k)), rng.normal(size=(k, n))
    expected = a @ b
    for got in (vt.matmul(a, b), vt.array(a) @ b, a @ vt.array(b)):
        np.testing.assert_allclose(got, expected, rtol=1e-12, atol=1e-12)


def test_special_values_and_live_tensor():
    a = np.array([1e16, 1., -1e16])
    x = vt.from_numpy(a, high_precision=False)
    assert x.recompute_exact() == vt.recompute_exact(x) == math.fsum(a)
    a[0] = np.nan
    assert np.isnan(x.recompute_exact())
    a[0] = np.inf
    assert np.isposinf(x.recompute_exact())
    assert vt.recompute_exact(np.empty(0)) == 0
    assert math.isnan(vt.recompute_exact(np.empty(0), "mean"))
    assert np.isnan(vt.matmul(a.reshape(1, 3), np.zeros((3, 1)))[0, 0])
    with pytest.raises(ValueError):
        x.recompute_exact("missing")


@pytest.mark.parametrize("delta", [False, True])
@pytest.mark.parametrize("n", [255, 256, 65536, 65537, 131099])
def test_versions_and_snapshots(delta, n):
    x = np.arange(n, dtype=np.int64)
    frame = vt.DataFrame.from_batches([{"k": x % 3, "x": x}],
                                      encodings={"x": "delta"} if delta else {})
    view = frame.filter("k", "==", 1)
    old = frame["x"]
    assert old.cache_valid
    assert not view["x"].cache_valid
    assert not frame.filter("k", ">=", 0)["x"].cache_valid
    frame.set_item("x", -1, -41)
    fresh = frame["x"]
    assert not fresh.cache_valid
    assert fresh.generation == 1 and old.generation == 0
    assert fresh.block_version((n-1)//256) == 1
    if n > 256:
        assert fresh.block_version(0) == 0
    np.testing.assert_array_equal(old.to_numpy(), x)
    np.testing.assert_array_equal(view["x"].to_numpy(), x[1::3])
    x[-1] = -41
    for op in ("sum", "mean", "min", "max"):
        expected = getattr(x, op)()
        fn = getattr(fresh, op)
        for result in [fn(cached=True), fn(uncached=True), fn(cached=False), fresh.recompute_exact(op)]:
            np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-12)
    assert fresh.cache_valid
    frame.append({"x": 250, "k": 1})
    assert not frame["x"].cache_valid
    assert frame["x"].block_version(n//256) == 2
    assert frame["x"].sum() == int(x.sum()) + 250
    assert len(fresh) == n
    with pytest.raises(ValueError):
        fresh.sum(cached=True, uncached=True)


def test_atomic_null_and_view_edits():
    df = vt.DataFrame({"k": np.arange(10), "v": np.arange(10)})
    with pytest.raises(OverflowError):
        df.append({"k": 1, "v": 2**80})
    assert len(df) == 10 and df["k"].generation == 0
    with pytest.raises(IndexError):
        df.set_item("v", 10, 20)
    df.set_item("v", 2, np.nan)
    df.append({"k": 10, "v": None})
    assert df["v"].sum() == 43 and not df["v"].cache_valid
    view = df.filter("k", ">=", 1)
    view.set_item("v", 0, -5)
    assert view["v"].sum() == 37 and df["v"].sum() == 43
    assert view["v"].to_numpy().mask[[1, 9]].all()
    view.set_item("v", 1, 6)
    view.set_item("v", 9, 11)
    assert view["v"].recompute_exact() == 54 and view["v"].cache_valid
    empty = vt.DataFrame({"v": []})["v"]
    empty.append(None)
    assert empty.sum() == 0 and empty.min() is None and np.isnan(empty.mean())
    empty[0] = 2**63-1
    empty.append(2**63-1)
    assert empty.sum(uncached=True) == 2**64-2
    assert empty.recompute_exact() == 2**64-2


def test_numpy_delegation():
    x = np.arange(12.)[::2]
    y = vt.array(x)
    for call, expected in ((lambda: vt.compat.numpy.sin(y), np.sin(x)),
                           (lambda: vt.compat.linalg.norm(y), np.linalg.norm(x)),
                           (lambda: vt.compat.fft.rfft(y), np.fft.rfft(x)),
                           (lambda: vt.compat.random.default_rng(8).normal(), np.random.default_rng(8).normal())):
        with pytest.warns(vt.compat.FallbackWarning, match="numpy"):
            np.testing.assert_allclose(call(), expected)
    with pytest.raises(AttributeError):
        vt.compat.linalg.unknown_op(y)
    assert np.shares_memory(vt.as_numpy(y), x)


def test_pandas_delegation():
    pd = pytest.importorskip("pandas")
    df = vt.DataFrame({"k": [1, 2], "v": [10, 11]})
    df.set_item("v", 0, None)
    assert pd.isna(vt.as_pandas(df)["v"].iloc[0])
    with pytest.warns(vt.compat.FallbackWarning):
        obj = vt.compat.pandas(lambda t: t.set_index(["k", "v"]), df)
    assert isinstance(obj.index, pd.MultiIndex)
    with pytest.warns(vt.compat.FallbackWarning):
        cats = vt.compat.pandas.Categorical(["a", "b", "a"])
    assert cats.codes.tolist() == [0, 1, 0]


def test_polars_delegation():
    pl = pytest.importorskip("polars")
    df = vt.DataFrame({"v": [10, 11]})
    df.set_item("v", 0, None)
    assert vt.as_polars(df)["v"].to_list() == [None, 11]
    with pytest.warns(vt.compat.FallbackWarning):
        out = vt.compat.polars(lambda s: s.str.to_uppercase(), pl.Series(["red"]))
    assert out.to_list() == ["RED"]


def test_explicit_live_reduction_and_ufunc():
    a = np.array([1.e16, 1., -1.e16])
    t = vt.from_numpy(a, high_precision=False)
    assert vt.sum(t, uncached=True) == 1.
    with pytest.warns(vt.compat.FallbackWarning, match="full scan"):
        assert t.sum(cached=True) == 0.
    with pytest.warns(vt.compat.FallbackWarning, match="sin"):
        np.testing.assert_allclose(vt.compat.ufunc(np.sin, t), np.sin(a))
    with pytest.raises(ValueError):
        t.mean(cached=True, uncached=True)
    assert vt.mean(vt.DataFrame({"v": [3, 5]})["v"], uncached=True) == 4
