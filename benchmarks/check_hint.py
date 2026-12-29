"""Compare stream allocation with and without a known row count."""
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
    trials = {}
    with tempfile.TemporaryDirectory() as directory:
        source, dim = frame.generate()
        for k in frame.COLUMNS:
            source[k].tofile(Path(directory) / k)
        dim["rate"].tofile(Path(directory) / "rate")
        del source, dim
        for name, disabled in (("unknown", "1"), ("known", "0")):
            env = dict(os.environ, VT_DATA=directory, VT_REPS="100", VT_NO_HINT=disabled)
            result = json.loads(subprocess.check_output(
                [sys.executable, frame.__file__, "velotensor", "build"], env=env))
            assert result["check"][0] == 10_000_000 and len(result["times"]) == 100
            trials[name] = result
            print(name, np.median(result["times"]), result["peak"], flush=True)
    assert trials["known"]["size"] == trials["unknown"]["size"]
    Path(__file__).with_name("hint-trials.json").write_text(
        json.dumps(trials, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
