"""Rebuild the sprint appendix deterministically from stored raw samples."""
from metrics import stats


def section(data):
    if "io_parity" not in data:
        return []
    lines = ["## Replacement audit", "",
             "These are separate runs from the reference suite above. Times are milliseconds. "
             "RSS is decimal MB. Delta is the process high-water mark after timing minus its "
             "pre-warmup high-water mark. Ratios divide the reference median by VeloTensor's.", ""]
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
            lines += [f"- {label} — {'pass' if ok else 'miss'}" for label, ok in suite["targets"].items()]
            lines.append("")
    return lines
