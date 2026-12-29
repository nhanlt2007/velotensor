"""Exercise real dispatch, including positive controls for both fallback entry points."""
from collections import Counter
from importlib.util import find_spec
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import warnings

import numpy as np
import velotensor as vt


CORE = {
    "array": {"input"},
    "dot": {"binary", "reduce"},
    "norm": {"norm"},
    "matmul / @": {"matmul"},
    "fused_math": {"binary", "unary", "eval"},
    "filter_groupby": {"filter_columns", "grouped"},
    "file_batches": {"FileBatches"},
    "cached_sum": {"sum", "metadata_requested"},
    "recompute_exact": {"reduce"},
}


def observe(run):
    """Count calls even through imported aliases or suppressed warnings."""
    delegates = {vt.compat._Delegate.__call__.__code__, vt.compat.ufunc.__code__}
    calls = Counter()
    fallback_count = 0

    def profile(frame, event, fn):
        nonlocal fallback_count
        if event == "call" and frame.f_code in delegates:
            fallback_count += 1
        elif event == "return" and frame.f_code is vt.frame._scan.__code__ and fn is False:
            calls["metadata_requested"] += 1
        elif event == "c_call":
            owner = type(getattr(fn, "__self__", None))
            if (getattr(fn, "__module__", None) == vt._core.__name__
                    or owner in (vt.Expr, vt._core.Column)):
                calls[fn.__name__] += 1

    error = None
    previous = sys.getprofile()
    sys.setprofile(profile)
    try:
        run(calls)
    except Exception as exc:
        error = repr(exc)
    finally:
        sys.setprofile(previous)
    return calls, fallback_count, error


def summarize(rows):
    core = {k: rows[k] for k in CORE if k in rows}
    fallback_count = sum(row["fallback_count"] for row in core.values())
    ready = (core.keys() == CORE.keys() and fallback_count == 0
             and all(row["ok"] for row in rows.values())
             and all(row["kind"] in ("NATIVE", "CACHED_O1")
                     for row in core.values()))
    return dict(verdict="READY_FOR_CORE" if ready else "PARTIAL",
                fallback_count=fallback_count,
                counts=dict(Counter(row["kind"] for row in rows.values())), cases=rows)


def audit(directory, *, include_polars=True):
    x = np.array([3., 4.])
    a = vt.array(x)
    m = np.array([[1., 2.], [3., 4.]])
    df = vt.DataFrame({"k": [0, 1, 0, 1], "v": [1, 2, 3, 4]})
    series = df["v"]
    source = np.arange(65539, dtype=np.int64)
    path = directory / "values.bin"
    source.tofile(path)
    rows = {}

    def check(name, run, kind="NATIVE"):
        calls, n, error = observe(run)
        ok = (error is None and CORE.get(name, set()).issubset(calls)
              and n == int(kind == "DELEGATED_FALLBACK"))
        if name == "matmul / @":
            ok = ok and calls["matmul"] == 2
        observed = "DELEGATED_FALLBACK" if n else (kind if ok else "FAILED")
        rows[name] = dict(kind=observed, fallback_count=n, evidence=dict(calls), ok=ok)
        if error:
            rows[name]["error"] = error

    def array(calls):
        t = vt.array(x)
        data = t.to_numpy()
        assert isinstance(t._expr, vt.Expr) and np.shares_memory(data, x)

    def products(calls):
        for actual in (vt.matmul(m, m), vt.array(m) @ m):
            np.testing.assert_array_equal(actual, [[7, 10], [15, 22]])

    def grouped(calls):
        result = df.filter("v", ">", 1).groupby("k").agg({"v": "sum"})
        np.testing.assert_array_equal(result["k"], [0, 1])
        np.testing.assert_array_equal(result["v"], [3, 6])

    def batches(calls):
        reader = vt.file_batches({"v": path})
        assert isinstance(reader, vt._core.FileBatches)
        np.testing.assert_array_equal(np.concatenate([b["v"] for b in reader]), source)
        calls[type(reader).__name__] += 1

    def cached(calls):
        assert series.cache_valid
        value = series.sum(cached=True)
        assert value == 10
        assert series.cache_valid

    def edit(calls):
        df.set_item("v", 0, 9)
        assert not df["v"].cache_valid and df["v"].recompute_exact() == 18
        assert series.sum() == 10

    def append(calls):
        old = df["v"]
        df.append({"v": 7, "k": 2})
        assert len(df) == len(old) + 1 and not df["v"].cache_valid
        assert df["v"].recompute_exact() == old.recompute_exact() + 7

    check("array", array)
    check("dot", lambda _: np.testing.assert_equal(vt.dot(a, a), 25.))
    check("norm", lambda _: np.testing.assert_allclose(vt.norm(a), 5.))
    check("matmul / @", products)
    check("fused_math", lambda _: np.testing.assert_allclose(
        ((a * 2.5 + a) / vt.sqrt(a)).eval(), (x * 2.5 + x) / np.sqrt(x),
        rtol=1e-12, atol=1e-12))
    check("filter_groupby", grouped)
    check("file_batches", batches)
    check("cached_sum", cached, "CACHED_O1")
    check("recompute_exact", lambda _: np.testing.assert_equal(
        vt.recompute_exact(vt.array([1e16, 1., -1e16])), 1.))
    check("set_item", edit, "SHIM_MUTABLE")
    check("append", append, "SHIM_MUTABLE")

    controls = {
        "compat.ufunc": lambda: vt.compat.ufunc(np.sin, a),
        "compat.numpy.*": lambda: vt.compat.numpy.cos(a),
        "compat.linalg.*": lambda: vt.compat.linalg.svd(m),
        "compat.fft.*": lambda: vt.compat.fft.rfft(a),
        "compat.random.*": lambda: vt.compat.random.default_rng(42),
        "compat.pandas": lambda: vt.compat.pandas(lambda t: t.set_index(["k", "v"]), df),
    }
    if include_polars:
        controls["compat.polars"] = lambda: vt.compat.polars(lambda t: t.select("v"), df)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", vt.compat.FallbackWarning)
        for name, func in controls.items():
            check(name, lambda _: func(), "DELEGATED_FALLBACK")
    return summarize(rows)


def test_replacement_audit(tmp_path, capsys):
    report = audit(tmp_path, include_polars=find_spec("polars") is not None)
    with capsys.disabled():
        print(f"\nfallback_count={report['fallback_count']}")
        print("REPLACEMENT_VERDICT:", report["verdict"])
    assert all(r["ok"] for r in report["cases"].values()), report
    assert report["verdict"] == "READY_FOR_CORE"


def test_delegation_changes_verdict(tmp_path, monkeypatch):
    original = vt.norm
    def delegated(x):
        vt.compat.linalg.norm(x)
        return original(x)
    monkeypatch.setattr(vt, "norm", delegated)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", vt.compat.FallbackWarning)
        report = audit(tmp_path, include_polars=False)
    assert report["verdict"] == "PARTIAL" and report["fallback_count"] == 1


if __name__ == "__main__":
    with TemporaryDirectory() as folder:
        result = audit(Path(folder))
    if "--json" in sys.argv:
        print(json.dumps(result))
    else:
        print("fallback_count =", result["fallback_count"])
        print("replacement_readiness =", result["counts"])
        print("REPLACEMENT_VERDICT:", result["verdict"])
        if not all(row["ok"] for row in result["cases"].values()):
            raise SystemExit(1)
