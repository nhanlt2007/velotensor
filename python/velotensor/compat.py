"""Explicit, opt-in delegation. Backend results keep their backend type."""
from importlib import import_module
import warnings
import numpy as np


class FallbackWarning(RuntimeWarning):
    """A requested operation executes outside VeloTensor."""


def _backend(name):
    try:
        return import_module(name)
    except ImportError as exc:
        raise ImportError(f"install {name} to use vt.compat.{name}") from exc


def as_numpy(x, *, copy=False):
    """Frames become a mapping so masks and column names survive."""
    from . import DataFrame, Series, TensorExpr
    if isinstance(x, DataFrame):
        return x.to_dict()
    if isinstance(x, Series):
        return x.to_numpy()
    if isinstance(x, TensorExpr):
        return x.to_numpy(copy=copy)
    return np.asanyarray(x).copy() if copy else np.asanyarray(x)


def _table(x, name):
    from . import DataFrame, Series, TensorExpr
    lib = _backend(name)
    if isinstance(x, (lib.DataFrame, lib.Series)):
        return x
    def column(v):
        if np.ma.isMaskedArray(v):
            if name == "pandas":
                return lib.arrays.IntegerArray(v.data, np.ma.getmaskarray(v))
            return lib.Series(v.tolist(), dtype=lib.Int64)
        return v
    if isinstance(x, DataFrame):
        return lib.DataFrame({k: column(v) for k, v in x.to_dict().items()})
    if isinstance(x, (Series, TensorExpr)):
        x = column(as_numpy(x))
    if isinstance(x, lib.Series):
        return x
    if getattr(x, "ndim", None) == 1:
        return lib.Series(x)
    if name == "polars" and isinstance(x, np.ndarray):
        return lib.DataFrame(x, orient="row")
    return lib.DataFrame(x)


def as_pandas(x):
    return _table(x, "pandas")


def as_polars(x):
    return _table(x, "polars")


def _convert(x, backend):
    from . import TensorExpr, DataFrame, Series
    if isinstance(x, (TensorExpr, Series, DataFrame)):
        return {"numpy": as_numpy, "polars": as_polars, "pandas": as_pandas}[backend](x)
    if isinstance(x, (list, tuple)):
        return type(x)(_convert(v, backend) for v in x)
    if isinstance(x, dict):
        return {k: _convert(v, backend) for k, v in x.items()}
    return x


class _Delegate:
    def __init__(self, backend, path=""):
        self.backend, self.path = backend, path

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        return _Delegate(self.backend, f"{self.path}.{name}".strip("."))

    def __call__(self, *args, **kwargs):
        if self.backend != "numpy" and not self.path:
            if not args or not callable(args[0]):
                raise TypeError("supply a callable accepting the converted table")
            func, args = args[0], args[1:]
        else:
            func = _backend(self.backend)
            for name in self.path.split("."):
                func = getattr(func, name)
        if not callable(func):
            raise TypeError(f"{self.backend}.{self.path} is not callable")
        warnings.warn(f"delegating to {self.backend}.{self.path or 'adapter'}",
                      FallbackWarning, stacklevel=2)
        return func(*_convert(args, self.backend), **_convert(kwargs, self.backend))


def ufunc(func, *args, **kwargs):
    if not isinstance(func, np.ufunc):
        raise TypeError("expected a NumPy ufunc")
    warnings.warn(f"delegating to numpy.{func.__name__}", FallbackWarning, stacklevel=2)
    return func(*_convert(args, "numpy"), **_convert(kwargs, "numpy"))


numpy = _Delegate("numpy")
linalg, fft, random = numpy.linalg, numpy.fft, numpy.random
pandas = _Delegate("pandas")
polars = _Delegate("polars")
