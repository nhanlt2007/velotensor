"""Isolated-process metrics. MB is decimal, peak is the process high-water mark."""
import hashlib
import json
import os
import platform
from pathlib import Path
import subprocess
import sys
from importlib.metadata import version

import numpy as np

HERE = Path(__file__).resolve().parent
REPS = 100


def peak():
    if sys.platform == "win32":
        import psutil
        return psutil.Process().memory_info().peak_wset / 1e6
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024) / 1e6


def metadata():
    cpu = platform.processor() or platform.machine()
    if sys.platform == "darwin":
        try:
            cpu = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"],
                                          text=True, stderr=subprocess.DEVNULL).strip()
        except (OSError, subprocess.CalledProcessError):
            pass
    elif sys.platform.startswith("linux") and Path("/proc/cpuinfo").exists():
        cpu = next((s.split(":", 1)[1].strip() for s in Path("/proc/cpuinfo").read_text().splitlines()
                    if s.startswith("model name")), cpu)
    return dict(os=platform.platform(), cpu=os.environ.get("VT_CPU_MODEL", cpu), arch=platform.machine(),
                logical_cpus=os.cpu_count(), python=platform.python_version(),
                rayon=int(os.environ["RAYON_NUM_THREADS"]), repeats=REPS,
                versions={k: version(k) for k in ("numpy", "pandas", "polars", "pyarrow", "velotensor")})


def digest(arrays):
    h = hashlib.sha256()
    for a in arrays:
        if a.shape != (10_000_000,) or a.dtype != np.int64:
            raise ValueError("unexpected output schema")
        h.update(np.ascontiguousarray(a, dtype="<i8"))
    return h.hexdigest()


def stats(record):
    x = np.asarray(record["times"])
    if x.shape != (REPS,) or not np.all(np.isfinite(x) & (x > 0)):
        raise ValueError("invalid timing series")
    return dict(p50_ms=float(np.median(x)), p95_ms=float(np.percentile(x, 95)),
                mean_ms=float(x.mean()), peak_mb=record["peak"],
                delta_mb=record["peak"] - record["setup"])


def publish(name, payload, *, readiness=None):
    # CI benchmark artifacts are independent of the reference measurements.
    path = HERE / ("trials.json" if not os.getenv("VT_ARTIFACT") else "machine.json")
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    data[name] = payload
    if name == "io_parity":
        data.pop("matrix", None)
        data.pop("replacement_readiness", None)
    if readiness is not None:
        data["replacement_readiness"] = readiness
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    tmp.replace(path)
    if not os.getenv("VT_ARTIFACT"):
        from compare_all import render
        from contextlib import redirect_stdout
        import io
        with redirect_stdout(io.StringIO()):
            if not render(False):
                raise ValueError("reference gates failed")
