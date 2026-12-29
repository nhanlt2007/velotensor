"""Run each engine/task in a fresh Unix process. RSS includes imports and input setup."""
import gc
import hashlib
from pathlib import Path
import tempfile
from contextlib import ExitStack
import json
import os
import platform
from metrics import peak as process_peak
import subprocess
import sys
from time import perf_counter_ns

import numpy as np

N = int(os.getenv("VT_ROWS", "10000000"))
REPS = int(os.getenv("VT_REPS", "3"))
TASKS = ("build", "build_sum", "sum", "mean", "filter", "group", "roll_mean", "roll_std", "inner", "left")
ENGINES = ("pandas", "polars", "velotensor")


BATCHED = "--batches" in sys.argv or "VT_DATA" in os.environ
BATCH = 65536
COLUMNS = ("time", "key", "value")


def generate():
    rng = np.random.default_rng(2026)
    source = {"time": np.arange(1700000000, 1700000000+N, dtype=np.int64),
              "key": rng.integers(0, 4096, N, dtype=np.int64),
              "value": rng.integers(-500, 500, N, dtype=np.int64)}
    dim = {"key": np.arange(3072, dtype=np.int64),
           "rate": rng.integers(0, 100, 3072, dtype=np.int64)}
    return source, dim


def batches():
    with ExitStack() as stack:
        files = {k: stack.enter_context((Path(os.environ["VT_DATA"])/k).open("rb")) for k in COLUMNS}
        for pos in range(0, N, BATCH):
            count = min(N-pos, BATCH)
            yield {k: np.fromfile(f, dtype=np.int64, count=count) for k, f in files.items()}


def peak():
    return process_peak()


def worker(engine, task):
    if task == "zero_copy":
        a = np.arange(N, dtype=np.float64)
        if engine == "numpy":
            wrap = np.asarray
        else:
            import velotensor as lib
            wrap = lib.from_numpy
        setup = peak()
        warm = wrap(a)
        times = []
        for _ in range(REPS):
            t = perf_counter_ns()
            for _call in range(256):
                wrapped = wrap(a)
            times.append((perf_counter_ns()-t)/256e6)
            if not np.shares_memory(np.asarray(wrapped), a):
                raise ValueError("copy detected")
            del wrapped
        print(json.dumps(dict(times=times, peak=peak(), setup=setup, shared=True, check=[len(np.asarray(warm))])))
        return
    if engine == "pandas":
        import pandas as lib
        def build(x):
            return lib.DataFrame(x, copy=False)
    elif engine == "polars":
        import polars as lib
        build = lib.DataFrame
    else:
        import velotensor as lib
        def build(x):
            return lib.DataFrame(x, encodings={"time": "delta"} if "time" in x else {})

    if BATCHED:
        source = None
        dim = {"key": np.arange(3072, dtype=np.int64),
               "rate": np.fromfile(Path(os.environ["VT_DATA"]) / "rate", dtype=np.int64)}
    else:
        source, dim = generate()

    if BATCHED and os.getenv("VT_READER") == "parallel":
        from velotensor import file_batches

        def stream():
            return file_batches({k: Path(os.environ["VT_DATA"])/k for k in COLUMNS})
    else:
        stream = batches

    def load():
        if not BATCHED:
            return build(source)
        if engine == "velotensor":
            opts = dict(encodings={"time": "delta"})
            if os.getenv("VT_NO_HINT") != "1":
                opts["rows_hint"] = N
            if os.getenv("VT_READER") == "native":
                paths = {k: Path(os.environ["VT_DATA"])/k for k in COLUMNS}
                return lib.DataFrame.from_files(paths, **opts)
            return lib.DataFrame.from_batches(stream(), **opts)
        # Fill final int64 columns directly, avoiding concatenation and double buffering.
        arrays = {k: np.empty(N, dtype=np.int64) for k in COLUMNS}
        for i, batch in enumerate(stream()):
            for k, x in batch.items():
                arrays[k][i*BATCH:i*BATCH+len(x)] = x
        return build(arrays)

    if task not in ("build", "build_sum"):
        df = load()
        right = build(dim)
        del source, dim
        gc.collect()

    def run():
        if task == "build":
            return load()
        if task == "build_sum":
            return load()["value"].sum()
        if task == "uncached":
            return df["value"].sum(uncached=True) if engine == "velotensor" else df["value"].sum()
        if task in ("sum", "mean", "min", "max"):
            return getattr(df["value"], task)()
        if task == "filter_group":
            if engine == "pandas":
                return df[df["value"] >= 250].groupby("key", sort=True)["value"].sum()
            if engine == "polars":
                return df.filter(lib.col("value") >= 250).group_by("key").agg(lib.col("value").sum()).sort("key")
            return df.filter("value", ">=", 250).groupby("key").agg({"value": "sum"})
        if engine == "pandas":
            if task == "filter":
                return df[df["value"] >= 250]
            if task == "group":
                return df.groupby("key", sort=True)["value"].sum()
            if task.startswith("roll"):
                return getattr(df["value"].rolling(64), task[5:])()
            return df.merge(right, on="key", how=task, sort=False)
        if engine == "polars":
            if task == "filter":
                return df.filter(lib.col("value") >= 250)
            if task == "group":
                return df.group_by("key").agg(lib.col("value").sum()).sort("key")
            if task.startswith("roll"):
                return getattr(df["value"], "rolling_"+task[5:])(64)
            return df.join(right, on="key", how=task, maintain_order="left")
        if task == "filter":
            return df.filter("value", ">=", 250)
        if task == "group":
            return df.groupby("key").agg({"value": "sum"})
        if task.startswith("roll"):
            return getattr(df["value"].rolling(64), task[5:])()
        return df.join(right, on="key", how=task)

    setup = peak()
    run()
    times = []
    for i in range(REPS):
        t = perf_counter_ns()
        calls = 256 if engine == "velotensor" and task in ("sum", "mean", "min", "max") else 1
        for _call in range(calls):
            out = run()
        times.append((perf_counter_ns()-t)/calls/1e6)
        if i+1 != REPS:
            del out
    rss = peak()
    # Consume results after capturing RSS. Compare full-column summaries and samples.
    digest = hashlib.sha256()
    def summary(x):
        a = x.to_numpy() if hasattr(x, "to_numpy") else np.asarray(x)
        if np.ma.isMaskedArray(a):
            a = a.astype(float).filled(np.nan)
        if task in ("build", "group", "filter_group", "filter", "left", "inner"):
            # Compare all rows in order including unmatched right values.
            # All integers in this fixture are exactly representable in float64.
            for j in range(0, len(a), BATCH):
                if task == "build" and os.environ.get("VT_DIGEST_INT64"):
                    digest.update(np.ascontiguousarray(a[j:j+BATCH], dtype="<i8"))
                    continue
                chunk = np.array(a[j:j+BATCH], dtype="<f8", copy=True)
                chunk[np.isnan(chunk)] = np.nan
                digest.update(chunk)
        idx = np.linspace(0, len(a)-1, min(13, len(a)), dtype=int)
        return [len(a), int(np.isnan(a).sum()), float(np.nansum(a)), *a[idx].astype(float).tolist()]

    size = 0
    if task == "build":
        if engine == "pandas":
            size = int(out.memory_usage(index=False, deep=True).sum())
        elif engine == "polars":
            size = out.estimated_size()
        else:
            size = out.nbytes
        check = [v for c in COLUMNS for v in summary(out[c])]
    elif task in ("sum", "mean", "min", "max", "build_sum", "uncached"):
        check = [float(out)]
    elif task.startswith("roll"):
        check = summary(out)
    elif task in ("group", "filter_group") and engine == "pandas":
        check = summary(out.index) + summary(out)
    else:
        cols = ["key", "value"] if task in ("group", "filter_group") else ["time", "key", "value"]
        if task in ("left", "inner"):
            cols.append("rate")
        check = [v for c in cols for v in summary(out[c])]
    print(json.dumps(dict(digest=digest.hexdigest(), times=times, setup=setup, peak=rss, size=size, check=check)))


def main():
    from importlib.metadata import version
    print("input:", "file batches of 65536 rows" if BATCHED else "resident NumPy arrays")
    print(platform.platform(), "Python", platform.python_version(), "NumPy", np.__version__)
    print(" ".join(f"{e}={version(e)}" for e in ENGINES))
    print(f"rows={N:,} warmup=1 repeats={REPS} median ms | absolute peak RSS MB")
    print("task       pandas ms/MB      polars ms/MB      velotensor ms/MB    PD/VT   PL/VT")
    results = {}
    for task in TASKS:
        data = {}
        for e in ENGINES:
            raw = subprocess.check_output([sys.executable, __file__, e, task])
            data[e] = json.loads(raw)
            if data[e]["digest"] != data["pandas"]["digest"]:
                raise ValueError(f"Full output mismatch: {task} {e}")
            np.testing.assert_allclose(data[e]["check"], data["pandas"]["check"],
                                       rtol=1e-10, atol=1e-8, equal_nan=True)
        results[task] = data
        times = [np.median(d["times"]) for d in data.values()]
        ratios = ("lookup" if task in ("sum", "mean") else
                  f" {times[0]/times[2]:6.3f}x {times[1]/times[2]:6.3f}x")
        print(f"{task:10}" + "".join(f"{t:10.6f}/{d['peak']:7.2f}  " for t,d in zip(times,data.values()))
              + ratios, flush=True)
        if task == "build":
            print("column payload MB:", [d["size"]/1e6 for d in data.values()], flush=True)
    if N == 10_000_000:
        Path(__file__).with_name("phase2-batches.json" if BATCHED else "phase2.json").write_text(
            json.dumps(results, indent=2).replace("NaN", "null")+"\n")
    print("All result summaries matched.")


if __name__ == "__main__":
    if sys.argv[1:] == ["--batches"]:
        with tempfile.TemporaryDirectory() as directory:
            os.environ["VT_DATA"] = directory
            source, dim = generate()
            for name in COLUMNS:
                source[name].tofile(Path(directory)/name)
            dim["rate"].tofile(Path(directory)/"rate")
            del source, dim
            main()
    elif len(sys.argv) == 1:
        main()
    else:
        worker(*sys.argv[1:])
