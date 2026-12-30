"""Bound late RSS growth after warmup and check Python array lifetimes."""
import argparse
import gc
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
import weakref

import numpy as np
import psutil
import velotensor as vt


def cycle(path, n):
    x = np.arange(n, dtype=float)
    result = (vt.array(x) * 2 + 1).eval()
    view = result[1::2]
    batch = next(iter(vt.file_batches({"v": path})))["v"]
    frame = vt.DataFrame.from_batches(vt.file_batches({"v": path}))
    if view[0] != 3 or batch[1] != 1 or frame["v"].sum() != n * (n - 1) // 2:
        raise RuntimeError("incorrect lifecycle result")
    return [weakref.ref(a) for a in (x, result, view, batch)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, default=20)
    rounds = parser.parse_args().rounds
    if rounds < 10:
        parser.error("need at least ten measurement rounds")
    process = psutil.Process()
    rss = []
    n = 131073
    with TemporaryDirectory() as folder:
        path = Path(folder) / "column.bin"
        np.arange(n, dtype=np.int64).tofile(path)
        for step in range(-5, rounds):
            refs = [ref for _ in range(20) for ref in cycle(path, n)]
            gc.collect()
            vt.clear_output_cache()
            if any(ref() is not None for ref in refs):
                raise RuntimeError("array survived cache clear")
            if step >= 0:
                rss.append(process.memory_info().rss)
    growth = median(rss[-5:]) - median(rss[:5])
    print(f"cycles={rounds*20} warmup=100 retained_arrays=0 rss_growth_bytes={growth}")
    if growth > 16 * 1024**2:
        raise SystemExit("RSS grew by more than 16 MiB")


if __name__ == "__main__":
    main()
