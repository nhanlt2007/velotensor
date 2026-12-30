import math
import sys

import numpy as np
import pytest
import velotensor as vt


@pytest.mark.parametrize("dtype", ["<u8", ">u8"])
@pytest.mark.parametrize("encoding", ["packed", "delta"])
@pytest.mark.parametrize("stream", [False, True])
def test_unsigned_range_before_cast(dtype, encoding, stream):
    def read(x):
        opts = {"encodings": {"v": encoding}}
        if stream:
            return vt.DataFrame.from_batches([{"v": x[:1]}, {"v": x[1:]}], **opts)
        return vt.DataFrame({"v": x}, **opts)

    limit = 2**63 - 1
    x = np.array([0, 1, limit], dtype=dtype)
    assert read(x)["v"].sum() == limit + 1
    for bad in [2**63, 2**64 - 1]:
        x[-1] = bad
        with pytest.raises(OverflowError):
            read(x)


@pytest.mark.parametrize("call", [
    vt.array, lambda x: vt.array(x, copy=True), vt.from_numpy, vt.from_dlpack,
    vt.sum, vt.mean, vt.var, vt.recompute_exact, vt.norm, vt.sqrt,
    lambda x: vt.dot(x, x), lambda x: vt.matmul(x, x),
    lambda x: vt.array([x]), lambda x: vt.DataFrame({"v": x}),
    lambda x: vt.DataFrame.from_batches([{"v": x}]),
])
def test_mask_rejected_before_coercion(call):
    with pytest.raises(ValueError, match="masked"):
        call(np.ma.array([1., 999.], mask=[False, True]))


@pytest.mark.parametrize("precise", [True, False])
@pytest.mark.parametrize("n", [2, 3, 32769])
def test_overflow_reductions(precise, n):
    for x in (1e308, -1e308, sys.float_info.max):
        t = vt.array(np.full(n, x), high_precision=precise)
        assert t.mean() == pytest.approx(x, rel=2e-15)
        assert t.var() == 0.
        assert t.sum() == math.copysign(math.inf, x)
    t = vt.array([1e308, 1e308, -1e308, -1e308], high_precision=precise)
    assert t.mean() == t.recompute_exact() == 0
    assert t.var() == math.inf


def test_variance_rescales_squares_and_preserves_special_values():
    assert vt.var([1e154, -1e154]) == pytest.approx(1e308)
    assert vt.var([2e154, 0., 0., 0.]) == pytest.approx(7.5e307)
    tiny = math.ulp(0.)
    assert vt.sum([1e308, 1e308, tiny, -1e308, -1e308]) == tiny
    assert np.isnan(vt.var([np.inf, 2.]))
    assert np.isnan(vt.mean([np.inf, -np.inf]))
    assert np.isnan(vt.sum([1e308, np.nan]))
    assert vt.mean([1e308, np.inf]) == math.inf


@pytest.mark.parametrize("seed", range(5))
def test_randomized_endian_batch_roundtrip(seed):
    rng = np.random.default_rng(seed)
    size = [63, 257, 1023, 65535, 65537][seed]
    values = rng.integers(0, 2**63, size=size, dtype=np.uint64)
    for byte_order in ("<", ">"):
        data = values.astype(byte_order + "u8")
        frame = vt.DataFrame.from_batches(
            ({"x": data[i:i+257]} for i in range(0, size, 257)))
        col = frame["x"]
        np.testing.assert_array_equal(col.to_numpy(), values.astype(np.int64))
        assert col.sum(cached=True) == col.recompute_exact() == sum(map(int, values))


def test_masked_operand_is_rejected_in_binary_expression():
    with pytest.raises(ValueError, match="masked"):
        vt.array([1., 2.]) + np.ma.array([100., 2.], mask=[True, False])
    np.testing.assert_array_equal(vt.array(np.ma.array([1., 2.], mask=False)).eval(), [1., 2.])


@pytest.mark.parametrize("stride", [1, 3, -1])
def test_plain_array_fast_path_preserves_copy_contract(stride):
    data = np.arange(25.)[::stride]
    borrowed = vt.array(data)
    copied = vt.array(data, copy=True)
    assert np.shares_memory(borrowed.to_numpy(), data)
    assert not np.shares_memory(copied.to_numpy(), data)
    np.testing.assert_array_equal(borrowed.eval(), copied.eval())
