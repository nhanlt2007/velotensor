"""Differential checks of public behavior on generated, shrinkable examples."""
import math
import os

from hypothesis import given, settings, strategies as st
import numpy as np

import velotensor as vt


EXAMPLES = int(os.getenv("VT_PROPERTY_EXAMPLES", "100"))
checks = settings(max_examples=EXAMPLES, deadline=None, derandomize=True)
integers = st.one_of(st.integers(-(2**63), 2**63 - 1),
                     st.sampled_from([-(2**63), -1, 0, 1, 2**63 - 1]))


@checks
@given(st.lists(integers, min_size=1, max_size=320), st.integers(0, 319),
       st.one_of(integers, st.none()), st.sampled_from(["packed", "delta"]))
def test_edit_filter_and_snapshot(values, index, replacement, encoding):
    source = np.array(values, dtype=np.int64)
    df = vt.DataFrame.from_batches(
        ({"v": source[i:i+63]} for i in range(0, len(values), 63)),
        encodings={"v": encoding})
    old = df["v"]
    index %= len(values)
    df.set_item("v", index, replacement)
    df.append({"v": 0})
    expected = list(values) + [0]
    expected[index] = replacement
    col = df["v"]
    assert old.to_numpy().tolist() == values
    assert col.to_numpy().tolist() == expected
    assert col.sum() == col.recompute_exact() == sum(x for x in expected if x is not None)
    assert df.filter("v", ">=", 0)["v"].to_numpy().tolist() == [
        x for x in expected if x is not None and x >= 0]


keys = st.lists(st.integers(-5, 5), max_size=40)


@checks
@given(keys, keys, st.sampled_from(["inner", "left"]))
def test_join_order_and_nulls(left, right, how):
    a = vt.DataFrame({"k": left, "i": np.arange(len(left), dtype=np.int64)})
    b = vt.DataFrame({"k": right, "j": np.arange(len(right), dtype=np.int64)})
    actual = a.join(b, "k", how)
    expected = []
    for i, key in enumerate(left):
        matches = [j for j, other in enumerate(right) if key == other]
        if how == "left" and not matches:
            matches = [None]
        expected.extend((key, i, j) for j in matches)
    columns = [actual[k].to_numpy().tolist() for k in ("k", "i", "j")]
    assert list(zip(*columns, strict=True)) == expected


@checks
@given(st.lists(st.integers(-1000000, 1000000), max_size=300),
       st.sampled_from([-3, -1, 1, 2, 5]))
def test_strided_fused_and_compensated(values, step):
    x = np.array(values, dtype=np.float64)[::step]
    a = vt.array(x)
    expr = (a * 2.5 + a) / vt.sqrt(abs(a) + 1)
    ref = (x * 2.5 + x) / np.sqrt(abs(x) + 1)
    np.testing.assert_allclose(expr.eval(), ref, rtol=1e-12, atol=1e-12)
    assert a.recompute_exact() == math.fsum(values[::step])


nullable_keys = st.lists(st.one_of(st.none(), st.integers(-4, 4)), max_size=48)


@checks
@given(nullable_keys, nullable_keys, st.sampled_from(["inner", "left"]),
       st.sampled_from(["packed", "delta"]))
def test_selected_nullable_join_after_edit(left, right, how, encoding):
    """Compare duplicate expansion, missing keys and order with a nested loop."""
    def frame(values, name):
        # The input contract requires dense integers. Nulls enter via edits.
        data = {"k": [0 if v is None else v for v in values], name: list(range(len(values)))}
        df = vt.DataFrame(data, encodings={"k": encoding})
        for j, key in enumerate(values):
            if key is None:
                df.set_item("k", j, None)
        return df

    a = frame(left, "i")
    b = frame(right, "j")
    selected = a.filter("i", ">=", 1).filter("i", "<", 40)
    snapshot = selected["k"]
    rows = list(enumerate(left))[1:40]
    if rows:
        selected.set_item("k", 0, None)
        rows[0] = (rows[0][0], None)
    selected.append({"k": 0, "i": -1})
    rows.append((-1, 0))
    actual = selected.join(b, "k", how)
    expected = []
    for i, key in rows:
        matches = [j for j, k in enumerate(right) if k is not None and key == k]
        if not matches and how == "left":
            matches = [None]
        expected.extend((key, i, j) for j in matches)
    assert snapshot.to_numpy().tolist() == left[1:40]
    assert a["k"].to_numpy().tolist() == left
    columns = [actual[k].to_numpy().tolist() for k in ("k", "i", "j")]
    assert list(zip(*columns, strict=True)) == expected
