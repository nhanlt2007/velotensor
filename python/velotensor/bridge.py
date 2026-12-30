"""Strict CPU bridges. Optional dependencies are imported only when used."""
import numpy as np


def reject_masked(x):
    # ndarray coercion, including np.require(..., "E"), can discard masks.
    if isinstance(x, np.ma.MaskedArray):
        if np.ma.is_masked(x):
            raise ValueError("masked input is unsupported")
    elif isinstance(x, (list, tuple)):
        for item in x:
            if isinstance(item, (list, tuple, np.ma.MaskedArray)):
                reject_masked(item)


def checked(x):
    if not isinstance(x, np.ndarray):
        raise TypeError("expected a NumPy ndarray")
    if x.dtype != np.float64 or not x.flags.aligned or any(s % 8 for s in x.strides):
        raise ValueError("zero-copy requires aligned native float64 storage")
    reject_masked(x)
    return np.asarray(x)


def from_numpy(x, *, high_precision=True):
    from . import TensorExpr, Expr
    return TensorExpr(Expr(checked(x)), high_precision)


def from_torch(x, *, high_precision=True):
    import torch
    if not isinstance(x, torch.Tensor):
        raise TypeError("expected a torch.Tensor")
    if x.device.type != "cpu" or x.layout != torch.strided or x.dtype != torch.float64:
        raise ValueError("expected a strided CPU torch.float64 tensor")
    if x.requires_grad or x.is_neg() or x.is_conj():
        raise ValueError("detach gradients and resolve lazy flags before sharing")
    return from_numpy(x.numpy(), high_precision=high_precision)


def from_dlpack(x, *, high_precision=True):
    reject_masked(x)
    if x.__dlpack_device__()[0] != 1:
        raise ValueError("only CPU DLPack buffers are supported")
    # Writeability depends on the producer and DLPack protocol version.
    kwargs = {"copy": False} if np.lib.NumpyVersion(np.__version__) >= "2.1.0" else {}
    return from_numpy(np.from_dlpack(x, **kwargs), high_precision=high_precision)


def from_arrow(x, *, high_precision=True):
    import pyarrow as pa
    if isinstance(x, pa.ChunkedArray):
        if x.num_chunks != 1:
            raise ValueError("zero-copy requires a single Arrow chunk")
        x = x.chunk(0)
    if not isinstance(x, pa.Array) or x.type != pa.float64() or x.null_count:
        raise ValueError("expected an Arrow float64 array without nulls")
    return from_numpy(x.to_numpy(zero_copy_only=True), high_precision=high_precision)


class Bridge:
    __slots__ = ()

    def to_numpy(self, *, copy=False):
        x = self._expr.input()
        if x is None:
            return self.eval()
        return x.copy() if copy else x

    def __array__(self, dtype=None, copy=None):
        if copy is False and (self._expr.input() is None or
                              (dtype is not None and np.dtype(dtype) != np.float64)):
            raise ValueError("copy=False requires an existing float64 buffer")
        x = self.to_numpy()
        if copy is True:
            return np.array(x, dtype=dtype, copy=True)
        return np.asarray(x, dtype=dtype)

    def __dlpack_device__(self):
        return (1, 0)

    def __dlpack__(self, stream=None, *, max_version=None, dl_device=None, copy=None):
        if dl_device is not None and dl_device != (1, 0):
            raise BufferError("only CPU DLPack export is supported")
        x = self.to_numpy(copy=copy is True)
        if not x.flags.writeable or any(s < 0 for s in x.strides):
            raise BufferError("DLPack export requires writable, nonnegative strides")
        # The legacy capsule works with NumPy 1.24+ and PyTorch.
        return x.__dlpack__(stream=stream)

    def to_torch(self):
        import torch
        return torch.from_dlpack(self)

    def to_arrow(self):
        import pyarrow as pa
        x = self.to_numpy()
        if x.ndim != 1 or not x.flags.c_contiguous:
            raise ValueError("zero-copy Arrow export requires a contiguous vector")
        return pa.Array.from_buffers(pa.float64(), len(x), [None, pa.py_buffer(x)])

    def __arrow_array__(self, type=None):
        import pyarrow as pa
        if type is not None and type != pa.float64():
            raise ValueError("Arrow casting would require a copy")
        return self.to_arrow()
