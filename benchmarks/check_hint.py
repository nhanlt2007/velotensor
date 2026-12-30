"""Sequential NumPy controls for all engines, plus direct file-reader controls."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

for key in ("VT_DATA", "VT_ROWS", "VT_READER"):
    os.environ.pop(key, None)
import bench_phase2 as frame


def main():
    with tempfile.TemporaryDirectory() as directory:
        source, dim = frame.generate()
        for k in frame.COLUMNS:
            source[k].tofile(Path(directory) / k)
        dim["rate"].tofile(Path(directory) / "rate")
        del source, dim
        from metrics import atomic_write
        trials = measure_controls(directory)
        atomic_write(Path(__file__).with_name("hint-trials.json"),
                     json.dumps(trials, indent=2, allow_nan=False) + "\n")


def measure_controls(directory):
    trials = {}
    for name, engine, reader, disabled in (
            ("native", "velotensor", "native", "1"),
            ("native_hint", "velotensor", "native", "0"),
            ("pandas", "pandas", "sequential", "1"),
            ("polars", "polars", "sequential", "1"),
            ("unknown", "velotensor", "sequential", "1"),
            ("known", "velotensor", "sequential", "0"),
            ):
        env = dict(os.environ, VT_DATA=directory, VT_REPS="100", VT_NO_HINT=disabled, VT_READER=reader)
        result = json.loads(subprocess.check_output(
            [sys.executable, frame.__file__, engine, "build"], env=env))
        assert result["check"][0] == 10_000_000 and len(result["times"]) == 100
        result["load_after"] = os.getloadavg()[0]
        trials[name] = result
        print(name, np.median(result["times"]), result["peak"], flush=True)
    assert trials["known"]["size"] == trials["unknown"]["size"]
    return trials


if __name__ == "__main__":
    main()
