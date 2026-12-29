"""Fresh process per engine and expression. Run from the installed environment."""
import json
import os
import platform
import resource
import subprocess
import sys
import time

import numpy as np
import velotensor as vt

N = 20_000_000
REPEATS = int(os.getenv("VT_REPS", "21"))
CASES = {
    "scaled": lambda m,a,b,c: (a*2.5+b)/m.sqrt(c),
    "combined": lambda m,a,b,c: m.sqrt(m.abs(a*b-c)+0.25)/(1+a+b*c),
}


def peak_mb():
    unit = 1 if sys.platform == "darwin" else 1024
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * unit / 1e6


def worker(case, engine):
    rng = np.random.default_rng(2026)
    arrays = [rng.uniform(.1, 2., N) for _ in range(3)]
    formula = CASES[case]
    if engine == "numpy":
        def run():
            return formula(np, *arrays)
    else:
        def run():
            return formula(vt, *map(vt.array, arrays)).eval()

    baseline = peak_mb()
    for _ in range(3):
        run()
    timings = []
    for step in range(REPEATS):
        start = time.perf_counter_ns()
        out = run()
        timings.append((time.perf_counter_ns()-start)/1e6)
        if step+1 < REPEATS:
            del out
    peak = peak_mb()
    delta = peak-baseline
    # Verify every element after recording the high-water mark.
    assert out.shape == (N,) and out.dtype == np.float64
    max_error = 0.
    for i in range(0, N, 250000):
        s = slice(i, i+250000)
        ref = formula(np, *(x[s] for x in arrays))
        np.testing.assert_allclose(out[s], ref, rtol=1e-12, atol=1e-12)
        max_error = max(max_error, float(np.max(np.abs(out[s]-ref))))
    if os.getenv("VT_RAW") and engine == "velotensor":
        # Separate audit pass after timing. Drop the last result to prime the
        # one-slot cache. Count Rust allocations across all Rayon threads.
        from velotensor._core import count_allocations
        address = out.ctypes.data
        del out
        count_allocations(N*8)
        audited = run()
        allocated = count_allocations(sys.maxsize)
        if audited.ctypes.data != address:
            raise ValueError("audit expected a recycled output")
        print(json.dumps(dict(times=timings, peak=peak, delta=delta, error=max_error,
                              temporary_array_bytes=allocated)))
        return
    if os.getenv("VT_RAW"):
        print(json.dumps(dict(times=timings, peak=peak, delta=delta, error=max_error)))
        return
    print(json.dumps([*np.percentile(timings, [50, 95]), delta, max_error]))


def main():
    print(f"{platform.system()} {platform.machine()} | Python {platform.python_version()} | NumPy {np.__version__}")
    print(f"n={N:,} float64 | 3 warmups + {REPEATS} trials | RSS delta includes output")
    for case in CASES:
        results = {}
        for engine in ("numpy", "velotensor"):
            raw = subprocess.check_output([sys.executable, __file__, case, engine])
            p50, p95, delta, error = json.loads(raw)
            results[engine] = p50
            print(f"{case:9} {engine:10} p50={p50:.6f} ms p95={p95:.6f} ms "
                  f"peak_delta={delta:.6f} MB max_abs_error={error:.3g}", flush=True)
        print(f"p50 speedup={results['numpy']/results['velotensor']:.6f}x", flush=True)


if __name__ == "__main__":
    if len(sys.argv) == 1:
        main()
    else:
        worker(*sys.argv[1:])
