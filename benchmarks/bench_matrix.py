"""Cross-platform, isolated-process benchmark for the current build."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from time import perf_counter_ns

import numpy as np

from metrics import HERE, REPS, metadata, peak, publish, stats, io_path
from verification import matrix_targets

VT = "velotensor"


def float_sum(engine):
    n = 10_000_000
    x = np.arange(n, dtype=np.float64)
    if engine == VT:
        import velotensor as vt
        tensor = vt.from_numpy(x)
        run = tensor.recompute_exact
    else:
        run = x.sum
    setup = peak()
    run()
    times = []
    for _ in range(REPS):
        start = perf_counter_ns()
        out = run()
        times.append((perf_counter_ns()-start)/1e6)
        if out != n*(n-1)//2:
            raise ValueError("incorrect full sum")
    print(json.dumps(dict(times=times, setup=setup, peak=peak(), check=[float(out)])))


def main():
    os.environ.setdefault("RAYON_NUM_THREADS", "7")
    import bench_phase2 as fixture
    path = io_path()
    meta = metadata()
    if fixture.N != 10_000_000:
        raise ValueError("expected 10M rows")
    io = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    if not io or io["meta"] != meta:
        subprocess.run([sys.executable, HERE/"bench_io_parity.py"], check=True)
        io = json.loads(path.read_text(encoding="utf-8"))
    print(json.dumps(meta), flush=True)
    print("I/O parity from bench_io_parity.py, 100 samples per engine per mode.")
    cases = {}
    env = dict(os.environ, VT_REPS=str(REPS), VT_RAW="1", VT_DIGEST_INT64="1", VT_NO_HINT="1", VT_READER="parallel")
    env.pop("VT_DATA", None)

    def bench(task, engines):
        row = cases[task] = {}
        for engine in engines:
            if task == "scaled":
                args = [HERE/"bench_phase1.py", "scaled", engine]
            elif task == "float_sum":
                args = [__file__, engine]
            else:
                args = [HERE/"bench_phase2.py", engine, "build" if task == "direct" else task]
            rec = json.loads(subprocess.check_output([sys.executable, *args], env=env))
            if task == "scaled":
                rec["setup"] = rec["peak"] - rec["delta"]
                if not np.isfinite(rec["error"]) or rec["error"] >= 1e-12:
                    raise ValueError("expression error must be finite and below 1e-12")
            if task == "zero_copy" and not rec["shared"]:
                raise ValueError("input copied")
            if row:
                ref = next(iter(row.values()))
                if rec.get("digest") != ref.get("digest"):
                    raise ValueError("output hash mismatch")
                if "check" in rec:
                    np.testing.assert_allclose(rec["check"], ref["check"], rtol=1e-12, atol=1e-12)
            rec.update(stats(rec))
            row[engine] = rec
        if task == "direct" and row[VT]["digest"] != io["cases"]["parallel"][VT]["digest"]:
            raise ValueError("file fixture mismatch")
        for engine, rec in row.items():
            ratio = rec["p50_ms"]/row[VT]["p50_ms"] if len(row) > 1 else None
            rec["speedup_x"] = ratio
            speed = f"{ratio:.4f}x" if ratio is not None and engine != VT else "-"
            print(f"{task:12} {engine:11} p50={rec['p50_ms']:.6f} p95={rec['p95_ms']:.6f} "
                  f"mean={rec['mean_ms']:.6f} ms peak={rec['peak']:.3f} delta={rec['delta_mb']:.3f} MB "
                  f"ref/VT={speed}", flush=True)

    bench("scaled", ("numpy", VT))
    bench("zero_copy", ("numpy", VT))
    bench("float_sum", ("numpy", VT))
    with tempfile.TemporaryDirectory() as directory:
        source, dim = fixture.generate()
        for k, x in source.items():
            x.tofile(Path(directory)/k)
        dim["rate"].tofile(Path(directory)/"rate")
        del source, dim, x
        env["VT_DATA"] = directory
        env["VT_READER"] = "native"
        bench("direct", (VT,))
        env["VT_READER"] = "parallel"
        bench("filter_group", ("pandas", "polars", VT))
        bench("uncached", ("pandas", "polars", VT))
        for op in ("sum", "mean", "min", "max"):
            bench(op, (VT,))
        if cases["sum"][VT]["check"] != cases["uncached"][VT]["check"]:
            raise ValueError("cached and scanned sums disagree")
    targets = matrix_targets(io, cases)
    for label, passed in targets.items():
        print("PASS" if passed else "MISS", label)
    # A separate process keeps profiling hooks out of the timed workers.
    audit = HERE.parent / "tests" / "test_replacement_audit.py"
    report = json.loads(subprocess.check_output([sys.executable, audit, "--json"]))
    print("replacement_readiness =", report["counts"])
    print("fallback_count =", report["fallback_count"])
    print("REPLACEMENT_VERDICT:", report["verdict"])
    publish("matrix", dict(meta=meta, cases=cases, targets=targets),
            readiness=report, io=io)
    if not all(r["ok"] for r in report["cases"].values()):
        sys.exit(1)
    if not all(list(targets.values())[:6]):
        sys.exit(1)


if __name__ == "__main__":
    if len(sys.argv) == 1:
        main()
    else:
        float_sum(sys.argv[1])
