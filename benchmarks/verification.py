"""Validate saved samples and dispatch evidence without loading a native extension."""
from collections import Counter
import math
import re

import numpy as np

from metrics import stats

VT = "velotensor"


def matrix_targets(io, cases):
    batch = io["cases"]["parallel"]
    p = batch[VT]["p50_ms"]
    build = max(p, cases["direct"][VT]["p50_ms"])
    rss = max(batch[VT]["peak"], cases["direct"][VT]["peak"])
    speed = cases["scaled"]["numpy"]["speedup_x"]
    scale = cases["scaled"][VT]
    filt = cases["filter_group"][VT]["p50_ms"]
    targets = {
        "Batch <=12 ms and >=1.6x Polars": build <= 12 and batch["polars"]["p50_ms"] >= 1.6*build,
        "Zero copy <=1.5 ms": cases["zero_copy"][VT]["p50_ms"] <= 1.5,
        "Peak <=95 MB and >=70% savings": rss <= 95 and all(rss <= .3*batch[e]["peak"] for e in ("pandas","polars")),
        "Fused <=8 ms, >=5.5x, no full tensor": scale["p50_ms"] <= 8 and speed >= 5.5 and scale["temporary_array_bytes"] == 0,
        "Filter <=18 ms and faster than Polars": filt <= 18 and filt < cases["filter_group"]["polars"]["p50_ms"],
        "Metadata <=0.001 ms": max(cases[k][VT]["p50_ms"] for k in ("sum","mean","min","max")) <= .001,
        "Shared iterator <=6 ms and >=1.6x Polars": p <= 6 and batch["polars"]["speedup_x"] >= 1.6,
        "Peak <=80 MB": rss <= 80,
        "Fused >=5.8x": speed >= 5.8,
        "Filter <=5 ms": filt <= 5,
    }
    return targets


def require(condition, label):
    if not condition:
        raise ValueError(f"invalid audit evidence: {label}")


def verify_build(meta):
    build = meta["build"]
    require(re.fullmatch("[0-9a-f]{40}", build["commit"])
            and re.fullmatch("[0-9a-f]{64}", build["extension_sha256"])
            and build["rustc"].startswith("rustc ")
            and build["allocation_audit"] is True, "build")


def verify_dispatch(report):
    native = {
        "array": {"input"}, "dot": {"binary", "reduce"}, "norm": {"norm"},
        "matmul / @": {"matmul"}, "fused_math": {"binary", "unary", "eval"},
        "filter_groupby": {"filter_columns", "grouped"},
        "file_batches": {"FileBatches"}, "recompute_exact": {"reduce"},
    }
    cached = {"cached_sum": {"metadata_requested", "sum"}}
    mutations = {"set_item": {"edited"}, "append": {"edited"}}
    delegates = {"compat." + api: set() for api in
                 ("ufunc", "numpy.*", "fft.*", "linalg.*", "random.*", "pandas", "polars")}
    cases = report["cases"]
    require(cases.keys() == (native | cached | mutations | delegates).keys(), "case roster")
    for kind, group in (("NATIVE", native), ("CACHED_O1", cached),
                        ("SHIM_MUTABLE", mutations), ("DELEGATED_FALLBACK", delegates)):
        for name, required in group.items():
            rec = cases[name]
            evidence = rec["evidence"]
            require(rec["ok"] is True and "error" not in rec and rec["kind"] == kind
                    and type(rec["fallback_count"]) is int
                    and rec["fallback_count"] == int(name in delegates)
                    and required <= evidence.keys()
                    and all(type(n) is int and n > 0 for n in evidence.values()), name)
    require(cases["matmul / @"]["evidence"]["matmul"] == 2, "matmul coverage")
    count = sum(cases[name]["fallback_count"] for name in native | cached)
    require(report["counts"] == dict(Counter(row["kind"] for row in cases.values()))
            and report["fallback_count"] == count
            and report["verdict"] == ("PARTIAL" if count else "READY_FOR_CORE"), "dispatch")


def verify_row(row, engines, name):
    require(set(row) == set(engines), name)
    baseline = stats(row[VT])["p50_ms"]
    for engine, rec in row.items():
        label = f"{name}/{engine}"
        require(0 < rec["setup"] <= rec["peak"] < math.inf, label)
        calculated = stats(rec)
        for key, value in calculated.items():
            # NumPy reductions can differ by a few ulps between platforms.
            require(math.isclose(value, rec[key], rel_tol=1e-12, abs_tol=1e-15), label)
        require(rec["p50_ms"] == calculated["p50_ms"], label)
        ratio = calculated["p50_ms"] / baseline if len(row) > 1 else None
        require(rec["speedup_x"] == ratio, label)
        if name == "scaled":
            require(0 <= rec["error"] < 1e-12, label)
            if engine == VT:
                require(type(rec["temporary_array_bytes"]) is int
                        and rec["temporary_array_bytes"] >= 0, label)
        elif name == "zero_copy":
            require(rec["shared"] is True and rec["check"] == [10_000_000], label)
        elif name == "float_sum":
            require(rec["check"] == [49_999_995_000_000], label)
        else:
            require(re.fullmatch("[a-f0-9]{64}", rec["digest"])
                    and rec["digest"] == row[VT]["digest"], label)


def verify_io(io):
    verify_build(io["meta"])
    modes = {"parallel", "raw", "csv", "parquet", "resident"}
    require(io["rows"] == 10_000_000 and io["meta"]["repeats"] == 100
            and io["meta"]["rayon"] > 0 and set(io["cases"]) == modes, "I/O dimensions")
    expected = {}
    for mode, row in io["cases"].items():
        verify_row(row, ("numpy", "pandas", "polars", VT), mode)
        require(row[VT]["digest"] == io["cases"]["parallel"][VT]["digest"], mode)
        expected[mode] = {k: stats(r)["p50_ms"] for k, r in row.items()}
    require(io["compute_only_ms"] == expected.pop("resident")
            and io["end_to_end_ms"] == expected, "I/O timings")


def verify_extended(data):
    io, matrix = data["io_parity"], data["matrix"]
    verify_io(io)
    require(matrix["meta"] == io["meta"], "I/O and compute provenance")
    verify_dispatch(data["replacement_readiness"])
    cases = matrix["cases"]
    pairs = ("numpy", VT)
    tables = ("pandas", "polars", VT)
    spec = dict(scaled=pairs, zero_copy=pairs, float_sum=pairs, direct=(VT,),
                filter_group=tables, uncached=tables, sum=(VT,), mean=(VT,), min=(VT,), max=(VT,))
    require(cases.keys() == spec.keys(), "matrix cases")
    for name, engines in spec.items():
        row = cases[name]
        verify_row(row, engines, name)
        if name not in ("scaled", "float_sum", "zero_copy"):
            for rec in row.values():
                require(rec["check"] and rec["check"] == row[VT]["check"], name)
    require(cases["direct"][VT]["digest"] == io["cases"]["parallel"][VT]["digest"]
            and cases["direct"][VT]["check"][0] == io["rows"], "direct input")
    require(cases["sum"][VT]["check"] == cases["uncached"][VT]["check"], "uncached sum")
    if "suites" in data:
        verify_build(data["meta"])
        ref = data["suites"]["files"]
        for op in ("sum", "mean", "min", "max", "filter_group"):
            require(cases[op][VT]["check"] == ref[op][VT]["check"]
                    and cases[op][VT]["digest"] == ref[op][VT]["digest"], op)
        for label, suite, task in (
                ("Cached Sum", "matrix", "sum"), ("Uncached Sum", "matrix", "uncached"),
                ("I/O end-to-end", "io_parity", "parallel"),
                ("Compute-only", "io_parity", "resident")):
            require(data["measurement_scope"][label][:2] == [suite, task], label)
    targets = matrix_targets(io, cases)
    require(matrix["targets"].keys() == targets.keys()
            and all(matrix["targets"][k] is result for k, result in targets.items()), "targets")
