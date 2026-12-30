"""Isolated-process metrics. MB is decimal, peak is the process high-water mark."""
import hashlib
import json
import os
import platform
from pathlib import Path
import subprocess
import sys
import tempfile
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
    return dict(build=build_info(), os=platform.platform(), cpu=os.environ.get("VT_CPU_MODEL", cpu), arch=platform.machine(),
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


def build_info():
    from velotensor import _core
    revision = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=HERE, text=True).strip()
    return dict(commit=revision, extension_sha256=hashlib.sha256(
        Path(_core.__file__).read_bytes()).hexdigest(),
        rustc=subprocess.check_output(["rustc", "--version"], text=True).strip(),
        allocation_audit=hasattr(_core, "count_allocations"),
        target_cpu="native" if "target-cpu=native" in os.getenv("RUSTFLAGS", "") else "unspecified")


def atomic_write(path, text):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        name = Path(tmp.name)
    try:
        name.write_text(text, encoding="utf-8")
        name.replace(path)
    finally:
        name.unlink(missing_ok=True)


def io_path():
    return HERE / ("machine-io.json" if os.getenv("VT_ARTIFACT") else "io-run.json")


def publish(name, payload, *, readiness=None, io=None):
    # Incomplete workloads never replace the last complete report.
    if name == "io_parity":
        from verification import verify_io
        verify_io(payload)
        atomic_write(io_path(), json.dumps(payload, indent=2, allow_nan=False) + "\n")
        print("Staged", io_path().name)
        return
    if name != "matrix":
        raise ValueError("unexpected suite")
    bundle = dict(matrix=payload, io_parity=io, replacement_readiness=readiness)
    if os.getenv("VT_ARTIFACT"):
        from verification import verify_extended
        verify_extended(bundle)
        atomic_write(HERE / "machine.json", json.dumps(bundle, indent=2, allow_nan=False)+"\n")
    else:
        from compare_all import merge_report
        merge_report(bundle)
