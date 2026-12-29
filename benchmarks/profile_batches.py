"""Isolate the cost of pulling the unchanged Python producer. No VIP substitution."""
import json
import os
from pathlib import Path
import tempfile
from time import perf_counter_ns

import numpy as np
import velotensor as vt

import bench_phase2 as frame


def main():
    if frame.N != 10_000_000:
        raise ValueError("remove VT_ROWS before profiling")
    source, _ = frame.generate()

    def resident():
        for start in range(0, frame.N, frame.BATCH):
            yield {k: v[start:start+frame.BATCH] for k, v in source.items()}

    def read_only():
        return sum(len(batch["time"]) for batch in frame.batches())

    def encode_only():
        return vt.DataFrame.from_batches(resident(), encodings={"time": "delta"})

    results = {"rows": frame.N, "batch": frame.BATCH, "threads": os.getenv("RAYON_NUM_THREADS")}
    with tempfile.TemporaryDirectory() as directory:
        for k, x in source.items():
            x.tofile(Path(directory)/k)
        os.environ["VT_DATA"] = directory
        for func in (read_only, encode_only):
            func()
            times = []
            for _ in range(100):
                start = perf_counter_ns()
                out = func()
                times.append((perf_counter_ns()-start)/1e6)
                if (out if func is read_only else len(out)) != frame.N:
                    raise ValueError("truncated input")
                del out
            results[func.__name__] = times
            print(func.__name__, np.percentile(times, [5, 50, 95]), flush=True)
        check = encode_only()
        for k, x in source.items():
            np.testing.assert_array_equal(check[k].to_numpy(), x)
    Path(__file__).with_name("batch-profile.json").write_text(
        json.dumps(results, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
