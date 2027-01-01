"""Repeat the official 20M scaled worker in fresh, order-balanced processes."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from metrics import HERE, REPS, atomic_write, metadata, stats
from verification import require, verify_build, verify_row

ENGINES = ("numpy", "velotensor")
ROUNDS = 4
SPEEDUP = 5.8
MAX_MS = 8.0


def order(i):
    return list(ENGINES if i % 2 == 0 else reversed(ENGINES))


def budget(elements, numpy_ms, vt_ms):
    """Return the signed excess in us and logical GB/s, independent of cache hits."""
    # Three f64 inputs and one f64 output. Excludes allocator and cache traffic.
    mb = elements * 4 * 8 / 1e6
    deadline = min(MAX_MS, numpy_ms / SPEEDUP)
    return (vt_ms - deadline) * 1000, mb / vt_ms, mb / deadline


def verify(report):
    verify_build(report["meta"])
    require(report["meta"]["repeats"] == REPS and report["elements"] == 20_000_000, "workload")
    require(len(report["rounds"]) == ROUNDS, "expected four consecutive paired runs")
    seen = set()
    passed = True
    for i, row in enumerate(report["rounds"]):
        require(row["order"] == order(i), "worker order")
        cases = row["cases"]
        verify_row(cases, ENGINES, "scaled")
        for engine in ENGINES:
            samples = tuple(cases[engine]["times"])
            require(samples not in seen, "duplicate timing series")
            seen.add(samples)
        vt = cases["velotensor"]
        ratio = cases["numpy"]["speedup_x"]
        gap, rate, needed = budget(report["elements"], cases["numpy"]["p50_ms"], vt["p50_ms"])
        ok = (ratio >= SPEEDUP and vt["p50_ms"] <= MAX_MS
              and vt["temporary_array_bytes"] == 0)
        print(f'{i+1} NumPy={cases["numpy"]["p50_ms"]:.6f} ms '
              f'VT={vt["p50_ms"]:.6f} ms p95={vt["p95_ms"]:.6f} ms '
              f'gap={gap:+.3f} us logical={rate:.3f} GB/s required={needed:.3f} GB/s '
              f'{ratio:.6f}x {"PASS" if ok else "MISS"}', flush=True)
        passed &= ok
    return passed


def measure():
    os.environ.setdefault("RAYON_NUM_THREADS", "6")
    from bench_phase1 import N

    report = dict(meta=metadata(), elements=N, rounds=[])
    verify_build(report["meta"])
    env = dict(os.environ, VT_REPS=str(REPS), VT_RAW="1")
    for i in range(ROUNDS):
        load = os.getloadavg()[0] if hasattr(os, "getloadavg") else None
        cases = {}
        for engine in order(i):
            worker = json.loads(subprocess.check_output(
                [sys.executable, HERE / "bench_phase1.py", "scaled", engine], env=env))
            worker["setup"] = worker["peak"] - worker["delta"]
            worker.update(stats(worker))
            cases[engine] = worker
        for worker in cases.values():
            worker["speedup_x"] = worker["p50_ms"] / cases["velotensor"]["p50_ms"]
        report["rounds"].append(dict(order=order(i), load_start=load, cases=cases))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.check:
        data = json.loads(args.path.read_text(encoding="utf-8"))
    else:
        data = measure()
        atomic_write(args.path, json.dumps(data, indent=2, allow_nan=False) + "\n")
    sys.exit(0 if verify(data) else 1)
