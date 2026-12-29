import gc
import math

import numpy as np
import pytest
import velotensor as vt


def test_compensation():
    a = np.array([1e16, 1., -1e16])
    x = vt.array(a, high_precision=False)
    assert x.sum() == 0
    assert x.precise_sum() == math.fsum(a) == 1
    assert vt.sum(x, high_precision=True) == 1
    assert vt.mean(x, high_precision=True) == 1/3
    assert vt.dot(x, np.ones(3), high_precision=True) == 1
    assert (vt.array(x, high_precision=True)*2).sum() == 2
    assert not (x.abs()+3).high_precision
    assert (x+vt.array(a)).high_precision
    assert vt.sum(a) == 1


def test_compensated_chunks():
    a = np.tile([1e16, 1., -1e16], 100003)
    assert (vt.array(a, high_precision=True)*1).sum() == math.fsum(a)


def test_corrected_variance():
    a = np.array([1e16, 1e16+2.])
    assert vt.var(a, high_precision=True) == 1.
    assert vt.var(a, high_precision=False) == 2.
    assert math.isnan(vt.var([], high_precision=True))
    assert math.isnan(vt.var([np.inf], high_precision=True))


@pytest.mark.parametrize("values", [np.arange(9.), np.arange(20.)[::-3],
                                    np.arange(24.).reshape(4, 6).T, np.array(2.)])
def test_numpy(values):
    x = vt.array(values, copy=False)
    assert np.shares_memory(x.to_numpy(), values)
    assert np.shares_memory(np.asarray(x), values)
    assert not np.shares_memory(x.to_numpy(copy=True), values)
    assert not np.shares_memory(vt.array(x, copy=True).to_numpy(), values)
    values[...] = 12
    np.testing.assert_array_equal((x+1).eval(), values+1)
    with pytest.raises(ValueError):
        (x+1).__array__(copy=False)
    with pytest.raises(ValueError):
        x.__array__(dtype=np.float32, copy=False)


@pytest.mark.parametrize("bad", [np.arange(3), np.ones(4, dtype=">f8"),
                                 np.ndarray(2, dtype=float, buffer=bytearray(17), offset=1),
                                 np.ma.array([1., 2.], mask=[True, False])])
def test_strict_numpy(bad):
    with pytest.raises(ValueError):
        vt.from_numpy(bad)


def test_dlpack():
    x = np.arange(10.)[::2]
    y = vt.from_dlpack(x)
    assert np.shares_memory(x, y.to_numpy())
    shared = np.from_dlpack(vt.from_numpy(x))
    assert np.shares_memory(x, shared)
    x[2] = 50
    assert shared[2] == y.to_numpy()[2] == 50
    with pytest.raises(BufferError):
        vt.from_numpy(x[::-1]).__dlpack__()
    readonly = x.view()
    readonly.flags.writeable = False
    with pytest.raises(BufferError):
        vt.from_numpy(readonly).__dlpack__()


def test_torch_roundtrip():
    torch = pytest.importorskip("torch")
    tensor = torch.arange(48, dtype=torch.float64).reshape(6, 8).T[1::2]
    x = vt.from_torch(tensor)
    out = x.to_torch()
    assert tensor.data_ptr() == out.data_ptr() == x.to_numpy().ctypes.data
    assert tensor.stride() == out.stride()
    assert vt.from_dlpack(tensor).to_numpy().ctypes.data == tensor.data_ptr()
    out[0, 1] = 77
    assert tensor[0, 1] == 77
    del tensor, out
    gc.collect()
    assert (x*2).eval()[0, 1] == 154
    result = (x+1).to_torch()
    del x
    gc.collect()
    assert result[0, 1] == 78


def test_torch_rejections():
    torch = pytest.importorskip("torch")
    with pytest.raises(ValueError):
        vt.from_torch(torch.ones(2, dtype=torch.float32))
    with pytest.raises(ValueError):
        vt.from_torch(torch.ones(2, dtype=torch.float64, requires_grad=True))
    with pytest.raises(BufferError):
        vt.array(np.arange(8.)[::-1]).to_torch()


def test_arrow_slice_and_ownership():
    pa = pytest.importorskip("pyarrow")
    a = pa.array([0., 2., 3., 4., 5.]).slice(1, 3)
    address = a.buffers()[1].address + 8*a.offset
    x = vt.from_arrow(pa.chunked_array([a]))
    assert not x.to_numpy().flags.writeable
    assert address == x.to_numpy().ctypes.data == pa.array(x).buffers()[1].address
    del a
    gc.collect()
    assert x.sum() == 9
    out = (x*2).to_arrow()
    del x
    gc.collect()
    assert out.to_pylist() == [4., 6., 8.]


def test_arrow_contract():
    pa = pytest.importorskip("pyarrow")
    for invalid in (pa.array([1, 2]), pa.array([1., None]), pa.chunked_array([[1.], [2.]])):
        with pytest.raises(ValueError):
            vt.from_arrow(invalid)
    for invalid in (np.arange(8.)[::2], np.ones((2, 2))):
        with pytest.raises(ValueError):
            vt.from_numpy(invalid).to_arrow()
    assert vt.from_arrow(pa.array([], type=pa.float64())).to_arrow().to_pylist() == []


def test_shared_result_lifetime():
    torch = pytest.importorskip("torch")
    pa = pytest.importorskip("pyarrow")
    result = (vt.array(np.arange(100.))*2).eval()
    x = vt.from_numpy(result)
    t, a = torch.from_dlpack(x), pa.array(x)
    assert result.ctypes.data == t.data_ptr() == a.buffers()[1].address
    del x, result
    gc.collect()
    assert t[-1] == a[-1].as_py() == 198.
