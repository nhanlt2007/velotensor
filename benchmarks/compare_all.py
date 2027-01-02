"""Isolated head-to-head trials. Report generation never changes measurements."""
import argparse
import json
import os
import platform
import re
import subprocess
import sys
import tempfile
from importlib.metadata import version
from pathlib import Path

import numpy as np
from metrics import atomic_write, build_info
from verification import verify_extended

HERE = Path(__file__).resolve().parent
RAW = HERE / "trials.json"
REPS = 100
VT = "velotensor"
HINT = "vt-hint"
ENGINES = ("pandas", "polars", VT)
TASKS = {
    "tensor": (("scaled", "combined"), ("numpy", VT)),
    "borrow": (("zero_copy",), ("numpy", VT)),
    "resident": (("build", "build_sum", "sum", "filter_group", "group", "filter"), ENGINES),
    "files": (("build", "build_sum", "sum", "mean", "min", "max", "filter_group", "group",
               "inner", "left"), (*ENGINES, HINT)),
}


def measure():
    for name in ("VT_DATA", "VT_ROWS", "VT_NO_HINT", "VT_READER"):
        os.environ.pop(name, None)
    import bench_phase1 as tensor
    import bench_phase2 as frame
    import check_hint

    results = {}
    controls = {}
    meta = dict(build=build_info(), system=platform.system(), arch=platform.machine(), python=platform.python_version(),
                rows=frame.N, elements=tensor.N, batch=frame.BATCH, repeats=REPS,
                threads=os.getenv("RAYON_NUM_THREADS", "default"),
                versions={k: version(k) for k in ("numpy", "pandas", "polars", VT)})
    meta.update(reader="parallel", logical_cpus=os.cpu_count(), load_start=os.getloadavg()[0])
    env = dict(os.environ, VT_REPS=str(REPS), VT_RAW="1", VT_ROWS=str(frame.N))

    def suite(name):
        results[name] = {}
        tasks, engines = TASKS[name]
        for task in tasks:
            row = {}
            for label in engines:
                engine = VT if label == HINT else label
                env.update(VT_READER="parallel", VT_NO_HINT="0" if label == HINT else "1")
                args = ([tensor.__file__, task, engine] if name == "tensor"
                        else [frame.__file__, engine, task])
                record = json.loads(subprocess.check_output([sys.executable, *args], env=env))
                if "check" in record:
                    record["check"] = [None if np.isnan(v) else v for v in record["check"]]
                record["load_after"] = os.getloadavg()[0]
                row[label] = record
                print(name, task, label, "p50 %.6f ms peak %.3f MB" %
                      (np.median(record["times"]), record["peak"]), flush=True)
            validate_row(name, task, row)
            results[name][task] = row
            if name == "files" and task == "build":
                controls.update(check_hint.measure_controls(env["VT_DATA"]))
    for name in ("tensor", "borrow", "resident"):
        suite(name)
    with tempfile.TemporaryDirectory() as directory:
        env["VT_DATA"] = directory
        source, dim = frame.generate()
        for k in frame.COLUMNS:
            source[k].tofile(Path(directory)/k)
        dim["rate"].tofile(Path(directory)/"rate")
        del source, dim
        suite("files")
    meta["load_end"] = os.getloadavg()[0]
    payload = dict(meta=meta, suites=results)
    payload["controls"] = controls
    payload["acceptance"] = gates(results, controls)
    merge_report(payload)


def merge_report(updates):
    data = json.loads(RAW.read_text(encoding="utf-8"))
    data.update(updates)
    # Validate the merged snapshot before writing any tracked file.
    text = json.dumps(data, allow_nan=False, indent=2) + "\n"
    render(False, data)
    atomic_write(RAW, text)


def validate_row(name, task, row):
    if set(row) != set(TASKS[name][1]):
        raise ValueError(f"missing engine for {task}")
    ref = row[TASKS[name][1][0]]
    for label, rec in row.items():
        t = np.asarray(rec["times"])
        if t.shape != (REPS,) or not np.all(np.isfinite(t) & (t > 0)) or not 0 < rec["peak"] < float("inf"):
            raise ValueError(f"invalid measurements for {task} {label}")
        if name == "tensor":
            if not 0 <= rec["error"] < 1e-12:
                raise ValueError("nonfinite tensor error")
        else:
            expected = {"build": 48, "filter": 48, "inner": 64, "left": 64,
                        "filter_group": 32, "group": 32}.get(task, 1)
            if len(rec["check"]) != expected:
                raise ValueError(f"incomplete result for {task}")
            np.testing.assert_allclose(np.asarray(rec["check"], dtype=float), np.asarray(ref["check"], dtype=float), rtol=1e-10, atol=1e-8, equal_nan=True)
            if name == "borrow" and not rec["shared"]:
                raise ValueError("copy detected")
            if name != "borrow" and (not re.fullmatch("[a-f0-9]{64}", rec["digest"]) or rec["digest"] != ref["digest"]):
                raise ValueError(f"ordered output mismatch for {task} {label}")


def median(row, engine=VT):
    return float(np.median(row[engine]["times"]))


def gates(s, iterator):
    files = s["files"]
    build = files["build"]
    for variant in ("known", "unknown", "native", "native_hint", "pandas", "polars"):
        trial = iterator[variant]
        t = np.asarray(trial["times"])
        if (trial["digest"] != build[VT]["digest"] or trial["check"][0] != 10**7
                or t.shape != (REPS,) or not np.all(np.isfinite(t) & (t > 0))
                or not 0 < trial["peak"] < float("inf")):
            raise ValueError("invalid iterator trial")
    stream = median(build)
    rss = max(build[VT]["peak"], iterator["native"]["peak"])
    speed = median(build, "polars")/max(stream, median(iterator, "native"))
    savings = [100*(1-rss/build[e]["peak"]) for e in ENGINES[:2]]
    expr = s["tensor"]["scaled"]
    boost = median(expr, "numpy")/median(expr)
    borrow = s["borrow"]["zero_copy"]
    group = files["filter_group"]
    latency = max(median(files[k]) for k in ("sum", "mean", "min", "max"))
    return [
        ["Batch build", f"iterator {stream:.4f} ms · native {median(iterator,'native'):.4f} ms · slower path {speed:.2f}× Polars",
         "≤12 ms and ≥1.6×", max(stream, median(iterator, "native")) <= 12 and speed >= 1.6],
        ["NumPy float64 view", f"{median(borrow):.6f} ms · shared storage",
         "≤1.5 ms", median(borrow) <= 1.5 and borrow[VT]["shared"]],
        ["Build peak RSS", f"{rss:.2f} MB · {savings[0]:.2f}% / {savings[1]:.2f}% saved",
         "≤95 MB and ≥70% vs each", rss <= 95 and min(savings) >= 70],
        ["Scaled expression", f"{median(expr):.4f} ms · {boost:.2f}× NumPy",
         "≤8 ms and ≥5.5× with no temporary tensor", median(expr) <= 8 and boost >= 5.5
         and expr[VT]["temporary_array_bytes"] == 0],
        ["Filter + group sum", f"{median(group):.4f} ms · {median(group,'polars')/median(group):.2f}× Polars",
         "≤18 ms and faster than Polars", median(group) <= 18 and median(group) < median(group,"polars")],
        ["Slowest metadata lookup", f"{latency:.6f} ms", "≤0.001 ms", latency <= .001],
    ]


def verify_snapshot(data):
    """Check a full set of recorded trials without publishing or modifying it."""
    verify_extended(data)
    iterator = data["controls"]
    if set(iterator) != {"known", "unknown", "native", "native_hint", "pandas", "polars"}:
        raise ValueError("unexpected controls")
    suites, meta = data["suites"], data["meta"]
    if set(suites) != set(TASKS) or meta["reader"] != "parallel":
        raise ValueError("unexpected file reader")
    if (meta["rows"], meta["elements"], meta["batch"], meta["repeats"]) != (10**7, 2*10**7, 65536, REPS):
        raise ValueError("unexpected fixture dimensions")
    for name, (tasks, _) in TASKS.items():
        if set(suites[name]) != set(tasks):
            raise ValueError(f"unexpected tasks in {name}")
        for task in tasks:
            validate_row(name, task, suites[name][task])
    for task in ("build", "group", "filter_group"):
        if suites["files"][task][VT]["digest"] != suites["resident"][task][VT]["digest"]:
            raise ValueError(f"inconsistent fixture or output for {task}")
    verdict = gates(suites, iterator)
    if data["acceptance"] != verdict:
        raise ValueError("recorded gates disagree with timings")
    count = sum(len(rec["times"]) for tasks in suites.values()
                for row in tasks.values() for rec in row.values())
    if count != 6400:
        raise ValueError("incomplete audit")
    return count, verdict


def render(check, data=None):
    if data is None:
        data = json.loads(RAW.read_text(encoding="utf-8"))
    count, verdict = verify_snapshot(data)
    iterator = data["controls"]
    suites, meta = data["suites"], data["meta"]
    platform_line = (f"{meta['system']} {meta['arch']} · Python {meta['python']} · "
                     + " · ".join(f"{k} {v}" for k, v in meta["versions"].items())
                     + f" · Rayon threads {meta['threads']}")
    load = (f"Host load average (one minute) at start and finish was {meta['load_start']:.2f} "
            f"and {meta['load_end']:.2f} on {meta['logical_cpus']} logical CPUs. "
            "Concurrent work can affect these sequential measurements.")
    common = [platform_line, "", load, "",
              f"{count:,} timed trials, {meta['repeats']} per case. Tables show median wall time "
              f"for {meta['rows']:,} rows or {meta['elements']:,} elements for fused math. "
              "All file comparisons use the same parallel `vt.file_batches` iterator. "
              "Build includes file opening, reads and frame construction. The gates also check "
              "VeloTensor’s direct file reader without a hint. Both paths must pass.", "",
              f"An additional {6*REPS} trials cover sequential `np.fromfile` and direct reads. "
              "Direct reads run immediately after parallel builds on the same files. The sequential controls use the original Python producer.", "",
              "| Build control | Median ms | Peak RSS MB |",
              "|---|---:|---:|"]
    for key, title in (("pandas", "Sequential pandas"), ("polars", "Sequential Polars"),
                       ("unknown", "Sequential VeloTensor"), ("known", "Sequential VeloTensor with hint"),
                       ("native", "Direct from_files"), ("native_hint", "Direct from_files with hint")):
        common.append(f"| {title} | {median(iterator,key):.6f} | {iterator[key]['peak']:.2f} |")
    common += ["",
              "| Acceptance check | Measured | Required | Status |", "|---|---|---|---|"]
    for label, value, target, passed in verdict:
        common.append(f"| {label} | {value} | {target} | {'✅ Pass' if passed else '❌ Miss'} |")
    common += ["", "RSS savings compare against pandas and Polars, in that order. "
               "The NumPy view check borrows an existing vector. Building a compressed frame is separate.", ""]
    summary = common + ["| Workload | NumPy ms | pandas ms | Polars ms | VeloTensor ms | VT peak MB |",
                        "|---|---:|---:|---:|---:|---:|"]
    for suite, task, label in (
        ("tensor", "scaled", "Scaled expression"), ("tensor", "combined", "Combined expression"),
        ("borrow", "zero_copy", "NumPy view"), ("resident", "build", "Resident frame"),
        ("files", "build", "File batches"), ("files", "build_sum", "File build + sum"),
        ("files", "filter_group", "Filter + group sum"), ("files", "sum", "Sum"),
        ("files", "mean", "Mean"), ("files", "min", "Minimum"), ("files", "max", "Maximum")):
        row = suites[suite][task]
        values = " | ".join(f"{median(row,e):.6f}" if e in row else "—" for e in ("numpy", *ENGINES))
        summary.append(f"| {label} | {values} | {row[VT]['peak']:.2f} |")
    summary += ["", "Input columns store totals and extrema during compression. The individual "
                "reductions measure metadata access. Build + sum includes ingestion and the first lookup. "
                "The parallel iterator yields NumPy views to pandas and Polars. VeloTensor compresses the same column buffers directly inside reader workers.", "",
                "[Detailed results and methodology](benchmarks/RESULTS.md) · "
                "[Raw trials](benchmarks/trials.json)", ""]
    from sprint_report import measurement_scope, section
    scope = measurement_scope(data)
    scope += [f"Source revisions for the reference suite and compute matrix were "
              f"`{meta['build']['commit'][:12]}` and `{data['matrix']['meta']['build']['commit'][:12]}` "
              "respectively. See the raw JSON for extension digests and compiler versions.", ""]
    lines = ["# VeloTensor performance audit", "",
             "VeloTensor is an **Audit-First SIMD Compute Kernel** for selected workloads "
             "alongside NumPy, pandas and Polars. See [What Is Core vs. Delegated]"
             "(../README.md#what-is-core-vs-delegated) and the [dispatch audit](#replacement_readiness).",
             "", "These tables describe the snapshot in [trials.json](trials.json). "
             "See [Fused Math stability](../README.md#fused-math-stability) for subsequent "
             "runs, including missed VIP checks and the rejected kernel experiment.",
             "", *scope, "## Reference suite", "", *common, "[Raw measurements](trials.json) · "
             "[Runner](compare_all.py) · [Project](../README.md)", ""]
    for suite, title in (("tensor", "Fused expressions"), ("borrow", "NumPy view"),
                         ("resident", "Resident NumPy inputs"), ("files", "File batches")):
        lines += [f"## {title}", "",
                  "| Task | Engine | p50 ms | p95 ms | Peak RSS MB | Reference / VT | RSS saved by VT |",
                  "|---|---|---:|---:|---:|---:|---:|"]
        for task,row in suites[suite].items():
            for e, rec in row.items():
                p50,p95 = np.percentile(rec["times"], [50,95])
                ref = e not in (VT, HINT)
                speed = f"{p50/median(row):.3f}×" if ref and task not in ("sum","mean","min","max") else "—"
                saved = f"{100*(1-row[VT]['peak']/rec['peak']):.2f}%" if ref else "—"
                lines.append(f"| {task} | {e} | {p50:.6f} | {p95:.6f} | {rec['peak']:.2f} | {speed} | {saved} |")
        lines.append("")
    scaled = suites["tensor"]["scaled"][VT]
    lines += ["## Audit scope", "",
              "- Each combination runs in a fresh process. Frame measurements have one warmup and tensor "
              "expressions have three. Borrowing and VeloTensor metadata calls average 256 invocations per "
              "timed interval for clock resolution. Comparisons use unrounded medians.",
              "- The NumPy view case uses an existing contiguous float64 vector and verifies shared memory. "
              "The resident frame case compresses three integer columns. pandas and Polars can reuse these input buffers.",
              "- File tasks include the same native int64 files generated once outside the workers. "
              "All three engines call `vt.file_batches` with the same files and ordered batches. The vt-hint variant supplies the row count to `from_batches`. "
              "File size is available to all. pandas and Polars copy NumPy views into preallocated final columns. The Python iterator queues ordered NumPy batches. VeloTensor uses the iterator’s indexed Rust consumer to schedule batches dynamically, compressing each column before reusing its scratch buffer. "
              "Reader and encoding costs are included together in build and build_sum. Other tasks start with ready frames.",
              "- The fixture uses seed 2026, sequential timestamps, keys from 0 through 4095 and values from −500 "
              "through 499. Filter keeps values ≥250. Groups are sorted by key with integer sums. "
              "The right table has 3072 unique keys. Ordered integer outputs are checked by full normalized hashes. "
              "Scalar results are checked against pandas. A view retains its source and export is outside timing.",
              "- Scaled computes `(a * 2.5 + b) / sqrt(c)` and combined computes "
              "`sqrt(abs(a*b-c)+0.25)/(1+a+b*c)`. All elements are compared with NumPy after timing. "
              f"Scaled maximum absolute error was {scaled['error']:.4g}.",
              f"- A separate warm scaled evaluation reused the output and recorded {scaled['temporary_array_bytes']} "
              f"bytes in Rust allocations of at least {meta['elements']*8:,} bytes. "
              "This tests full-size intermediate arrays only. DAG metadata, scheduler overhead and smaller allocations "
              "are outside that counter. Peak RSS includes imports, setup, warmups and timed outputs in decimal MB.",
              "- The [Python iterator comparison](check_hint.py) (`controls` in [raw trials](trials.json)) includes sequential `from_batches` and direct `from_files`. "
              "Do not extrapolate native file latency to Python producers or network streams.", ""]
    lines.extend(section(data))
    summary = scope + ["## Reference suite", ""] + summary
    readme = HERE.parent / "README.md"
    start, end = "<!-- results:start -->", "<!-- results:end -->"
    before, middle = readme.read_text(encoding="utf-8").split(start)
    _, after = middle.split(end)
    for path, text in ((HERE/"RESULTS.md", "\n".join(lines)),
                       (readme, before+start+"\n"+"\n".join(summary)+end+after)):
        if check:
            if path.read_text(encoding="utf-8") != text:
                raise ValueError(f"stale report {path.name}")
        else:
            atomic_write(path, text)
    print(f"Verified {count:,} trials.")
    for row in verdict:
        # Keep CLI logs portable when Windows redirects stdout to a legacy
        # code page. Markdown and the recorded gate values stay in UTF-8.
        text = " ".join(row[:-1])
        if sys.stdout.encoding:
            try:
                text.encode(sys.stdout.encoding)
            except UnicodeEncodeError:
                text = text.translate(str.maketrans({"≤": "<=", "≥": ">=", "×": "x", "·": "-"}))
        print("PASS" if row[-1] else "FAIL", text)
    targets = data["matrix"]["targets"]
    print("Verified 3,700 extended trials, 600 controls and dispatch evidence.")
    print("Extended gates:", sum(targets.values()), "of", len(targets))
    from verification import matrix_targets
    computed = matrix_targets(data["io_parity"], data["matrix"]["cases"])
    return all(row[-1] for row in verdict) and all(list(computed.values())[:6])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--render", action="store_true")
    args = parser.parse_args()
    if not (args.check or args.render):
        measure()
    if not render(not args.render):
        sys.exit(1)
