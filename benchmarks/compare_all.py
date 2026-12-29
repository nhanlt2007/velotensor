"""Measure every engine in a fresh process and regenerate both Markdown reports."""
import argparse
import json
import os
import platform
import subprocess
import sys
import tempfile
from importlib.metadata import version
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RAW = HERE / "trials.json"
REPS = 100


def measure():
    for name in ("VT_DATA", "VT_ROWS", "VT_NO_HINT"):
        os.environ.pop(name, None)
    import bench_phase1 as tensor
    import bench_phase2 as frame

    results = {}
    meta = dict(system=platform.system(), arch=platform.machine(), python=platform.python_version(),
                versions={k: version(k) for k in ("numpy", "pandas", "polars", "velotensor")})
    env = dict(os.environ, VT_REPS=str(REPS), VT_RAW="1", VT_ROWS="10000000")

    def suite(name, script, tasks, engines):
        results[name] = {}
        for task in tasks:
            row = {}
            for engine in engines:
                raw = subprocess.check_output([sys.executable, script, task if name == "tensor" else engine,
                                               engine if name == "tensor" else task], env=env)
                record = json.loads(raw)
                if len(record["times"]) != REPS:
                    raise ValueError("incomplete run")
                if name != "tensor":
                    ref = row.get("pandas", record)
                    if ref["digest"] != record["digest"]:
                        raise ValueError(f"Output mismatch for {task} {engine}")
                    np.testing.assert_allclose(record["check"], ref["check"], rtol=1e-10, atol=1e-8,
                                               equal_nan=True)
                row[engine] = record
                print(name, task, engine, "p50 %.6f ms peak %.2f MB" %
                      (np.median(record["times"]), record["peak"]), flush=True)
            for record in row.values():
                record.pop("check", None)
            results[name][task] = row
    suite("tensor", tensor.__file__, tensor.CASES, ("numpy", "velotensor"))
    suite("resident", frame.__file__, frame.TASKS, frame.ENGINES)
    with tempfile.TemporaryDirectory() as directory:
        env["VT_DATA"] = directory
        source, dim = frame.generate()
        for k in frame.COLUMNS:
            source[k].tofile(Path(directory)/k)
        dim["rate"].tofile(Path(directory)/"rate")
        del source, dim
        suite("batches", frame.__file__, frame.TASKS, frame.ENGINES)
    RAW.write_text(json.dumps(dict(meta=meta, suites=results), allow_nan=False, indent=2)+"\n")


def display_ratio(x):
    return f"{x:.2f}×" if x >= .01 else f"{x:.5f}×"


def report(check=False):
    payload = json.loads(RAW.read_text(encoding="utf-8"))
    meta = payload["meta"]
    suites = payload["suites"]
    versions = ", ".join(f"{k} {v}" for k, v in meta["versions"].items())
    machine = f"{meta['system']} {meta['arch']}, Python {meta['python']}, {versions}"
    titles = {"tensor": "Tensor expressions · 20 million elements",
              "resident": "Frames · 10 million rows in NumPy",
              "batches": "Frames · 10 million rows from files"}
    lines = ["# VeloTensor measurements", "", machine, "",
             "Each row reports the median and 95th percentile of 100 timed calls per engine. "
             "Ratios divide the comparison median by VeloTensor’s median. Values above 1× favor VeloTensor.",
             "", "[All 6,400 timings](trials.json) · [Runner](compare_all.py)", ""]
    summary = ["## Performance", "", machine, "",
               "100 trials per engine. Times are medians. Peak RSS includes setup and output. "
               "The frame rows below use file batches of 65,536 rows.", "",
               "| Workload | Reference | Reference ms | VT ms | Speedup | Peak MB, ref / VT |",
               "|---|---|---:|---:|---:|---:|"]
    count = 0
    for suite, title in titles.items():
        lines += [f"## {title}", "",
                  "| Task | Engine | p50 ms | p95 ms | Peak RSS MB | Engine / VT |",
                  "|---|---|---:|---:|---:|---:|"]
        for task, row in suites[suite].items():
            vt = row["velotensor"]
            median = np.median(vt["times"])
            for engine, rec in row.items():
                times = np.asarray(rec["times"])
                if times.shape != (REPS,) or not np.all(np.isfinite(times) & (times > 0)):
                    raise ValueError(f"Invalid trials for {task} {engine}")
                count += len(times)
                p50, p95 = np.percentile(times, [50, 95])
                # A metadata read and a column scan perform different work.
                # Keep latency visible without implying a scan-throughput ratio.
                ratio = "lookup" if task in ("sum", "mean") else display_ratio(p50/median)
                lines.append(f"| {task} | {engine} | {p50:.6f} | {p95:.6f} | {rec['peak']:.2f} | {ratio} |")
                if suite != "resident" and engine != "velotensor":
                    summary.append(f"| {task} | {engine} | {p50:.6f} | {median:.6f} | {ratio} | "
                                   f"{rec['peak']:.2f} / {vt['peak']:.2f} |")
        lines.append("")
    if count != 6400:
        raise ValueError("Expected 6,400 trials")
    lines += ["## Memory and construction", "",
              "VeloTensor computes an exact int128 total while packing each input column. "
              "Sum and mean on original columns measure metadata access, including Python call overhead. "
              "Compare build_sum for the cost of constructing a frame and obtaining its first sum. "
              "Filtered and joined columns without stored totals use a parallel scan.", ""]
    for key, label in (("resident", "Resident"), ("batches", "Batched")):
        tasks = suites[key]
        build = tasks["build"]
        rss = build["velotensor"]["peak"]
        ref = build["pandas"]["peak"]
        lines.append(f"- {label} build peaked at {rss:.2f} MB for VeloTensor and {ref:.2f} MB for pandas. "
                     f"The compressed column payload was {build['velotensor']['size']/1e6:.2f} MB "
                     f"versus {build['pandas']['size']/1e6:.2f} MB for pandas.")
    lines += ["", "The peak covers repeated construction and allocator retention. "
              "It is not the size of one table. Batch ingestion avoids keeping all input arrays resident, "
              "but the build task still incurs compression time and additional memory.", "",
              "## Method", "",
              "- Seed 2026. One fresh worker per task and engine on macOS or Linux. "
              "Three untimed tensor warmups and one frame warmup precede the timed calls.",
              "- Tensor inputs are three uniform float64 arrays in [0.1, 2). "
              "Scaled computes `(a*2.5+b)/sqrt(c)`. Combined computes `sqrt(abs(a*b-c)+0.25)/(1+a+b*c)`. "
              "All elements are compared with NumPy at relative and absolute tolerance 1e-12.",
              "- Frames use three int64 columns, sequential timestamps, 4,096 possible keys and values "
              "from −500 through 499. Filter keeps values ≥250. Group sums values by key. Rolling windows "
              "span 64 rows with sample standard deviation. Ordered joins use 3,072 unique right keys.",
              "- Resident build reuses existing NumPy buffers where supported. VeloTensor compresses them. "
              "Batched build reads the same fixture from disk in 65,536-row batches. All engines know the row count. VeloTensor uses rows_hint. "
              "Only build and build_sum include construction. Filter returns a compressed view. Optional NumPy conversion is excluded.",
              "- Peak RSS is the process high-water mark in decimal MB across setup, warmups and timed calls. "
              "Verification runs afterward. The parent generating input files is excluded.",
              "- Checks cover row counts, scalar outputs, summaries and samples. Filter and join checks additionally "
              "compare ordered full-output hashes with normalized missing values. "
              "These workloads do not predict performance for all inputs or platforms.", ""]
    resident = suites["resident"]["build"]
    summary += ["", "VeloTensor stores input totals at build time. Sum and mean measure lookup latency. "
                "Use build_sum for construction plus one reduction.", "",
                f"Across repeated builds from resident NumPy arrays, VeloTensor peaked at "
                f"{resident['velotensor']['peak']:.2f} MB versus {resident['pandas']['peak']:.2f} MB for pandas. "
                "Filter returns a view. Build includes compression. "
                "[Full results, p95 and methodology](benchmarks/RESULTS.md)", ""]
    readme = HERE.parent / "README.md"
    start, end = "<!-- results:start -->", "<!-- results:end -->"
    before, middle = readme.read_text(encoding="utf-8").split(start)
    _, after = middle.split(end)
    outputs = {HERE / "RESULTS.md": "\n".join(lines),
               readme: before + start + "\n" + "\n".join(summary) + end + after}
    for path, text in outputs.items():
        if check:
            if path.read_text(encoding="utf-8") != text:
                raise ValueError(f"Stale report: {path.name}")
        else:
            path.write_text(text, encoding="utf-8")
    print(f"Verified {count:,} trials.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="validate existing reports without measuring")
    mode.add_argument("--render", action="store_true", help="refresh Markdown from saved trials")
    args = parser.parse_args()
    if not (args.check or args.render):
        measure()
    report(args.check)
