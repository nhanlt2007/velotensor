"""100 timed builds per engine and source, worker setup excluded."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from time import perf_counter_ns

import numpy as np
from metrics import REPS, digest, metadata, peak, publish, stats

ENGINES = ("numpy", "pandas", "polars", "velotensor")
MODES = ("parallel", "raw", "csv", "parquet", "resident")
COLUMNS = ("time", "key", "value")
N = 10_000_000


def worker(folder, engine, mode):
    paths = {k: folder/k for k in COLUMNS}
    if engine == "pandas":
        import pandas as pd
    elif engine == "polars":
        import polars as pl
    if engine == "velotensor" or mode == "parallel":
        import velotensor as vt
    if mode in ("csv", "parquet") and engine in ("numpy", "velotensor"):
        import pyarrow.csv as csv
        import pyarrow.parquet as pq

    def build(x):
        if engine == "pandas":
            return pd.DataFrame(x, copy=False)
        if engine == "polars":
            return pl.DataFrame(x)
        if engine == "velotensor":
            return vt.DataFrame(x, encodings={"time": "delta"})
        return dict(x)

    def raw():
        return {k: np.fromfile(p, dtype=np.int64) for k, p in paths.items()}

    if mode == "resident":
        inputs = raw()

    def run():
        if mode == "resident":
            return build(inputs)
        if mode == "raw":
            return build(raw())
        if mode == "parallel":
            reader = vt.file_batches(paths)
            if engine == "velotensor":
                return vt.DataFrame.from_batches(reader, encodings={"time": "delta"})
            result = {k: np.empty(N, dtype=np.int64) for k in paths}
            pos = 0
            for batch in reader:
                stop = pos + len(batch["key"])
                for k, x in batch.items():
                    result[k][pos:stop] = x
                pos = stop
            if pos != N:
                raise ValueError("short read")
            return build(result)
        file = folder / ("table." + mode)
        if engine == "pandas":
            return pd.read_csv(file) if mode == "csv" else pd.read_parquet(file)
        if engine == "polars":
            return pl.read_csv(file) if mode == "csv" else pl.scan_parquet(file).collect()
        table = csv.read_csv(file) if mode == "csv" else pq.read_table(file)
        return build({k: table[k].to_numpy(zero_copy_only=False) for k in paths})

    setup = peak()
    run()
    times = []
    for i in range(REPS):
        t = perf_counter_ns()
        out = run()
        times.append((perf_counter_ns()-t)/1e6)
        if i != REPS-1:
            del out
    rss = peak()
    checksum = digest(out[k] if engine == "numpy" else out[k].to_numpy() for k in paths)
    print(json.dumps(dict(times=times, setup=setup, peak=rss, digest=checksum)))


def main():
    import bench_phase2 as fixture
    import pyarrow as pa
    import pyarrow.csv as csv
    import pyarrow.parquet as pq
    env = dict(os.environ, RAYON_NUM_THREADS=os.environ.setdefault("RAYON_NUM_THREADS", "7"))
    if fixture.N != N:
        raise ValueError("requires 10M rows")
    payload = dict(meta=metadata(), rows=N, cases={})
    print(json.dumps(payload["meta"]), flush=True)
    with tempfile.TemporaryDirectory() as d:
        folder = Path(d)
        source, dim = fixture.generate()
        checksum = digest(source.values())
        for k in source:
            source[k].tofile(folder/k)
        table = pa.table(source)
        csv.write_csv(table, folder/"table.csv")
        pq.write_table(table, folder/"table.parquet")
        del table, source, dim
        for mode in MODES:
            row = payload["cases"][mode] = {}
            for engine in ENGINES:
                rec = json.loads(subprocess.check_output([sys.executable, __file__, d, engine, mode], env=env))
                if rec["digest"] != checksum:
                    raise ValueError(f"mismatch in {mode}/{engine}")
                rec.update(stats(rec))
                row[engine] = rec
                print(f"{mode:10} {engine:11} p50={rec['p50_ms']:.6f} p95={rec['p95_ms']:.6f} "
                      f"mean={rec['mean_ms']:.6f} ms peak={rec['peak']:.3f} delta={rec['delta_mb']:.3f} MB",
                      flush=True)
            for rec in row.values():
                rec["speedup_x"] = rec["p50_ms"]/row["velotensor"]["p50_ms"]
    payload["end_to_end_ms"] = {m: {e: r["p50_ms"] for e,r in row.items()}
                                for m,row in payload["cases"].items() if m != "resident"}
    payload["compute_only_ms"] = {e:r["p50_ms"] for e,r in payload["cases"]["resident"].items()}
    for engine in ENGINES:
        print(f"{engine:11} parallel end_to_end_ms={payload['end_to_end_ms']['parallel'][engine]:.6f} "
              f"compute_only_ms={payload['compute_only_ms'][engine]:.6f} "
              f"ref/VT={payload['cases']['parallel'][engine]['speedup_x']:.4f}x")
    publish("io_parity", payload)


if __name__ == "__main__":
    if len(sys.argv) == 1:
        main()
    else:
        worker(Path(sys.argv[1]), *sys.argv[2:])
