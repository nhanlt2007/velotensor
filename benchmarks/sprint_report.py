"""Rebuild the sprint appendix deterministically from stored raw samples."""
from metrics import stats


def section(data):
    if "io_parity" not in data:
        return []
    lines = ["## Replacement audit", "",
             "These are separate runs from the reference suite above. Times are milliseconds. "
             "RSS is decimal MB. Delta is the process high-water mark after timing minus its "
             "pre-warmup high-water mark. Ratios divide the reference median by VeloTensor's.", ""]
    lines += ["Historical Rayon settings were **7 threads** at `c3be140` and **6 threads** "
              "at `438824f`. The trial metadata below records the actual setting for each run. "
              "Changes between those commits include a different worker count.", ""]
    if "replacement_readiness" in data:
        lines.extend(readiness_table(data["replacement_readiness"]))
    for name in ("io_parity", "matrix"):
        if name not in data:
            continue
        suite = data[name]
        meta = suite["meta"]
        lines += ["### " + ("File I/O parity" if name == "io_parity" else "Compute matrix"), "",
                  f"{meta['cpu']} · {meta['arch']} · {meta['logical_cpus']} logical CPUs · "
                  f"{meta['os']} · Python {meta['python']} · Rayon {meta['rayon']} · "
                  f"{meta['repeats']} trials/case", ""]
        if name == "io_parity":
            lines += ["`end_to_end_ms` includes open, read, parsing and frame construction. "
                      "`compute_only_ms` measures construction from the same preloaded int64 arrays "
                      "for every format. It is a separate baseline, never a subtraction. NumPy wraps "
                      "a column mapping. pandas and Polars can borrow inputs. VeloTensor compresses them.",
                      "", "Parallel uses `vt.file_batches` for all engines. Raw reads whole columns "
                      "with `np.fromfile`. CSV and Parquet use pandas readers, Polars read_csv and "
                      "scan_parquet().collect(), or **PyArrow fallback** for NumPy and VeloTensor. "
                      "The files can be in OS cache. Checksums cover every row of the final result.", ""]
        else:
            lines += ["Integer full scans decode compressed values into exact i128 accumulators. "
                      "The float scan uses Neumaier compensation. Metadata lookup is measured per "
                      "call over repeated calls to an immutable integer column. No scan speedup "
                      "is attributed to cached lookup. A dash indicates no comparable reference.", ""]
        lines += ["| Case | Engine | p50 | p95 | Mean | Peak | Delta | Reference / VT |",
                  "|---|---|---:|---:|---:|---:|---:|---:|"]
        for task, row in suite["cases"].items():
            for engine, rec in row.items():
                for key, v in stats(rec).items():
                    if abs(rec[key]-v) > 1e-8:
                        raise ValueError(f"inconsistent summary {task}/{engine}/{key}")
                ratio = rec["speedup_x"]
                cell = "—" if ratio is None or engine == "velotensor" else f"{ratio:.3f}×"
                label = task
                if name == "io_parity":
                    label = "compute_only_ms" if task == "resident" else f"end_to_end_ms / {task}"
                lines.append(f"| {label} | {engine} | {rec['p50_ms']:.6f} | {rec['p95_ms']:.6f} | "
                             f"{rec['mean_ms']:.6f} | {rec['peak']:.3f} | {rec['delta_mb']:.3f} | {cell} |")
        lines.append("")
        if "targets" in suite:
            lines += [fused_summary(suite), ""]
            lines += [f"- {label} — {'pass' if ok else 'miss'}" for label, ok in suite["targets"].items()]
            lines.append("")
    return lines


def readiness_table(report):
    rows = report["cases"]
    lines = ["### replacement_readiness", "",
             f"`REPLACEMENT_VERDICT: {report['verdict']}` · core `fallback_count={report['fallback_count']}`",
             "", "| Observed path | Count | Audited workloads or API families |",
             "|---|---:|---|"]
    for kind, count in report["counts"].items():
        names = [f"`{k}`" for k, row in rows.items() if row["kind"] == kind]
        if count != len(names):
            raise ValueError(f"inconsistent count for {kind}")
        lines.append(f"| {kind} | {count} | {', '.join(names)} |")
    lines += ["", "The [dispatch audit](../tests/test_replacement_audit.py) checks outputs and "
              "PyO3 calls or native object types. It counts explicit delegation at the Python "
              "compatibility boundary even with warnings disabled. The core comprises the native "
              "and cached rows above. The matrix product and `@` form one workload. "
              "A clean integer column with a metadata request qualifies for cached lookup. "
              "The mutable shims replace snapshots through Rust edits.", "",
              "Delegated families are positive controls, excluded from the core count. "
              "`vt.compat.ufunc` calls a NumPy ufunc. `vt.compat.numpy.*` forwards arbitrary callable "
              "paths, including the `linalg`, `fft` and `random` aliases. "
              "`vt.compat.pandas` and `vt.compat.polars` accept callbacks and dotted callable paths "
              "for operations such as MultiIndex, string or categorical transforms. "
              "The counts cover families, not individual backend functions.", "",
              "Explicit conversions (`as_numpy`, `as_pandas`, `as_polars` and their `compat` aliases), "
              "NumPy array coercion, Torch, Arrow and DLPack bridges use external libraries for "
              "interchange. They are outside the computational fallback count. "
              "CSV and Parquet reader fallbacks are listed separately below.", ""]
    return lines


def fused_summary(suite):
    row = suite["cases"]["scaled"]
    vt = row["velotensor"]
    ref = row["numpy"]["p50_ms"]
    limit = ref / 5.8
    gap = (vt["p50_ms"] - limit) * 1000
    return (f"Fused Math on 20M float64 elements reached {ref/vt['p50_ms']:.6f}× NumPy. "
            f"The 5.8× cutoff is {limit:.9f} ms. The signed gap (VT minus cutoff) is "
            f"{gap:+.6f} µs. Maximum absolute error was {vt['error']:.6g}. "
            f"The separate warm allocation check detected {vt['temporary_array_bytes']} bytes "
            "of full-size Rust allocations with recycled output storage.")


def measurement_scope(data):
    """Use the same recorded medians and scope labels in both reports."""
    if not all(key in data for key in ("measurement_scope", "matrix", "io_parity")):
        return []
    threads = data["matrix"]["meta"]["rayon"]
    io_threads = data["io_parity"]["meta"]["rayon"]
    prior = data["historical_rayon_threads"]["c3be140"]["matrix"]
    lines = [f"VeloTensor medians for 10 million rows. Rayon used **{threads} threads** "
             f"for compute and **{io_threads} threads** for I/O. The audit at `c3be140` "
             f"used **{prior} threads**. The earlier reference suite below has its own settings.",
             "", "| Measurement | p50 (ms) | Timed work |",
             "|---|---:|---|"]
    for name, (suite, case, description) in data["measurement_scope"].items():
        value = data[suite]["cases"][case]["velotensor"]["p50_ms"]
        lines.append(f"| {name} | {value:.6f} | {description} |")
    return lines + ["", "Each row is timed independently. Cached lookup measures metadata access. "
                    "Use the uncached row for scan comparisons.", ""]
