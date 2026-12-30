"""Concurrent readers, disjoint edits and cache eviction with outstanding views."""
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import numpy as np
import velotensor as vt


def test_readers_keep_views_and_snapshots(tmp_path):
    path = tmp_path / "shared.bin"
    values = np.arange(131073, dtype=np.int64)
    values.tofile(path)
    x = values.astype(float)
    x.flags.writeable = False
    start = Barrier(4, timeout=30)

    def worker(i):
        expr = vt.array(x) * 2 + i
        start.wait()
        pinned = expr.eval()[::7]
        reader = vt.file_batches({"v": path})
        first = next(iter(reader))["v"][::5]
        for j in range(8):
            df = vt.DataFrame.from_batches(vt.file_batches({"v": path}))
            old = df["v"]
            df.set_item("v", 0, i + j + 1)
            assert old.sum() == values.sum()
            assert df["v"].recompute_exact() == values.sum() + i + j + 1
            vt.clear_output_cache()
            np.testing.assert_array_equal(expr.eval(), x * 2 + i)
        return pinned, first

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(worker, range(4)))
    vt.clear_output_cache()
    for i, (out, source) in enumerate(results):
        np.testing.assert_array_equal(out, x[::7] * 2 + i)
        assert source.size
        np.testing.assert_array_equal(source, values[::5][:source.size])
