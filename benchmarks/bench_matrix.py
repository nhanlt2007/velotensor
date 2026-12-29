"""Cross-platform, isolated-process benchmark for the current build."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from time import perf_counter_ns

import numpy as np

from metrics import HERE, REPS, metadata, peak, publish, stats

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
    path = HERE / ("machine.json" if os.getenv("VT_ARTIFACT") else "trials.json")
    meta = metadata()
    if fixture.N != 10_000_000:
        raise ValueError("expected 10M rows")
    io = json.loads(path.read_text(encoding="utf-8")).get("io_parity") if path.exists() else None
    if not io or io["meta"] != meta:
        subprocess.run([sys.executable, HERE/"bench_io_parity.py"], check=True)
        io = json.loads(path.read_text(encoding="utf-8"))["io_parity"]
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
    batch = io["cases"]["parallel"]
    p = batch[VT]["p50_ms"]
    build = max(p, cases["direct"][VT]["p50_ms"])
    rss = max(batch[VT]["peak"], cases["direct"][VT]["peak"])
    speed = cases["scaled"]["numpy"]["speedup_x"]
    scale = cases["scaled"][VT]
    filt = cases["filter_group"][VT]["p50_ms"]
    targets = {
        "Batch <=12 ms and >=1.6x Polars": build <= 12 and batch["polars"]["p50_ms"] >= 1.6*build,
        "Zero copy <=1.5 ms": cases["zero_copy"][VT]["p50_ms"] <= 1.5,
        "Peak <=95 MB and >=70% savings": rss <= 95 and all(rss <= .3*batch[e]["peak"] for e in ("pandas","polars")),
        "Fused <=8 ms, >=5.5x, no full tensor": scale["p50_ms"] <= 8 and speed >= 5.5 and scale["temporary_array_bytes"] == 0,
        "Filter <=18 ms and faster than Polars": filt <= 18 and filt < cases["filter_group"]["polars"]["p50_ms"],
        "Metadata <=0.001 ms": max(cases[k][VT]["p50_ms"] for k in ("sum","mean","min","max")) <= .001,
        "Shared iterator <=6 ms and >=1.6x Polars": p <= 6 and batch["polars"]["speedup_x"] >= 1.6,
        "Peak <=80 MB": rss <= 80,
        "Fused >=5.8x": speed >= 5.8,
        "Filter <=5 ms": filt <= 5,
    }
    for label, passed in targets.items():
        print("PASS" if passed else "MISS", label)
    # A separate process keeps profiling hooks out of the timed workers.
    audit = HERE.parent / "tests" / "test_replacement_audit.py"
    report = json.loads(subprocess.check_output([sys.executable, audit, "--json"]))
    print("replacement_readiness =", report["counts"])
    print("fallback_count =", report["fallback_count"])
    print("REPLACEMENT_VERDICT:", report["verdict"])
    publish("matrix", dict(meta=meta, cases=cases, targets=targets),
            readiness=report)
    if not all(r["ok"] for r in report["cases"].values()):
        sys.exit(1)
    if not all(list(targets.values())[:6]):
        sys.exit(1)


if __name__ == "__main__":
    if len(sys.argv) == 1:
        main()
    else:
        float_sum(sys.argv[1])
