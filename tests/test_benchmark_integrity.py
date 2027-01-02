"""Negative tests use private copies. No benchmark workers or network required."""
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))
try:
    import bench_fused_stability as stability
    import compare_all
    import metrics
    from verification import verify_extended
finally:
    sys.path.pop(0)


def saved():
    return json.loads((ROOT / "benchmarks/trials.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("path", [
    "replacement_readiness.cases.dot.evidence",
    "replacement_readiness.cases.cached_sum.evidence.metadata_requested",
    "replacement_readiness.cases.compat.fft.*",
    "replacement_readiness.cases.append",
    "matrix.cases.filter_group.velotensor.digest",
    "matrix.cases.scaled.velotensor.error",
    "matrix.cases.uncached.polars.check",
    "io_parity.cases.csv.pandas.digest",
    "matrix.meta.build",
    "io_parity.compute_only_ms",
    "measurement_scope",
])
def test_incomplete_evidence_fails_closed(path):
    data = saved()
    if "compat." in path:
        del data["replacement_readiness"]["cases"]["compat.fft.*"]
    else:
        keys = path.split(".")
        row = data
        for key in keys[:-1]:
            row = row[key]
        del row[keys[-1]]
    with pytest.raises((KeyError, ValueError)):
        verify_extended(data)


def test_gate_tampering_rejected_even_with_all_samples():
    data = saved()
    targets = data["matrix"]["targets"]
    for key in targets:
        targets[key] = not targets[key]
        with pytest.raises(ValueError, match="targets"):
            verify_extended(data)
        targets[key] = not targets[key]


@pytest.mark.parametrize("bad", ["time", "ratio", "digest", "verdict", "control", "fallback_count"])
def test_inconsistent_values_rejected(bad):
    data = saved()
    row = data["matrix"]["cases"]["scaled"]["numpy"]
    if bad == "time":
        row["times"].pop()
    elif bad == "ratio":
        row["speedup_x"] *= 2
    elif bad == "digest":
        data["matrix"]["cases"]["filter_group"]["velotensor"]["digest"] = "0" * 64
    elif bad == "control":
        data["controls"]["native"]["times"].clear()
    elif bad == "fallback_count":
        data["replacement_readiness"]["cases"]["norm"]["fallback_count"] = 1
    else:
        data["replacement_readiness"]["verdict"] = "PARTIAL"
    with pytest.raises(ValueError):
        compare_all.render(True, data)


def test_reference_merge_preserves_other_suites_and_rejects_incomplete(tmp_path, monkeypatch):
    data = saved()
    path = tmp_path / "trials.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    monkeypatch.syspath_prepend(str(ROOT / "benchmarks"))
    monkeypatch.setattr(compare_all, "RAW", path)
    monkeypatch.setattr(compare_all, "HERE", tmp_path / "benchmarks")
    compare_all.HERE.mkdir()
    (tmp_path / "README.md").write_bytes((ROOT / "README.md").read_bytes())
    updates = {k: data[k] for k in ("meta", "suites", "acceptance", "controls")}
    compare_all.merge_report(updates)
    before = path.read_bytes()
    assert json.loads(before) == data
    updates["suites"]["files"]["build"]["polars"]["times"].pop()
    with pytest.raises(ValueError):
        compare_all.merge_report(updates)
    assert path.read_bytes() == before


def test_atomic_write_keeps_old_snapshot_on_error(tmp_path, monkeypatch):
    path = tmp_path / "trial"
    path.write_text("original", encoding="utf-8")

    def fail(*args):
        raise OSError("simulated interruption")

    monkeypatch.setattr(Path, "replace", fail)
    with pytest.raises(OSError):
        metrics.atomic_write(path, "new")
    assert path.read_text(encoding="utf-8") == "original"
    assert list(tmp_path.iterdir()) == [path]


def test_staged_io_does_not_delete_matrix(tmp_path, monkeypatch):
    data = saved()
    monkeypatch.setattr(metrics, "HERE", tmp_path)
    path = tmp_path / "trials.json"
    before = json.dumps(data).encode()
    path.write_bytes(before)
    metrics.publish("io_parity", data["io_parity"])
    assert json.loads(metrics.io_path().read_bytes()) == data["io_parity"]
    assert path.read_bytes() == before


def test_stability_requires_every_pair_and_recomputes_statistics():
    matrix = saved()["matrix"]
    rows = [{"order": stability.order(i), "cases": matrix["cases"]["scaled"]}
            for i in range(stability.ROUNDS)]
    report = dict(meta=matrix["meta"], elements=20_000_000, rounds=rows)
    with pytest.raises(ValueError, match="four consecutive"):
        stability.verify(dict(report, rounds=rows[:-1]))
    rows[1]["order"] = rows[0]["order"]
    with pytest.raises(ValueError, match="order"):
        stability.verify(report)
    rows[1]["order"] = stability.order(1)
    with pytest.raises(ValueError, match="duplicate"):
        stability.verify(report)
    rows[0]["cases"]["numpy"]["speedup_x"] *= 2
    with pytest.raises(ValueError, match="scaled/numpy"):
        stability.verify(report)


@pytest.mark.parametrize("numpy_ms,vt_ms,gap_us,actual,required", [
    (14.5, 2.5, 0, 256, 256),
    (11.6, 2.5, 500, 256, 320),
    (14.5, 2, -500, 320, 256),
    (58, 10, 2000, 64, 80),
])
def test_fused_budget_includes_speedup_and_absolute_deadline(
        numpy_ms, vt_ms, gap_us, actual, required):
    assert stability.budget(20_000_000, numpy_ms, vt_ms) == pytest.approx(
        (gap_us, actual, required))


@pytest.mark.parametrize("suite,pairs", [
    ("fused-block-experiment", "fused-block-stability"),
    ("fused-recheck", "fused-recheck-stability"),
    ("fused-confirmation", "fused-confirmation-stability"),
])
def test_archived_fused_evidence(suite, pairs):
    def read(name):
        return json.loads((ROOT / "benchmarks" / (name + ".json")).read_text(encoding="utf-8"))

    data, report = read(suite), read(pairs)
    compare_all.verify_snapshot(data)
    assert report["meta"]["build"] == data["meta"]["build"] == data["matrix"]["meta"]["build"]
    # Preserve misses as valid evidence. Malformed or duplicate timings raise.
    stability.verify(report)
