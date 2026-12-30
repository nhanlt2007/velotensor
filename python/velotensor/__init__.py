"""Lazy, elementwise float64 expressions. Inputs are read at evaluation time."""
import numpy as np
import warnings

from . import compat, _core
from .compat import as_numpy, as_pandas, as_polars

from ._core import Expr, clear_output_cache
from .bridge import Bridge, reject_masked as _reject_masked, from_numpy, from_torch, from_arrow, from_dlpack
from .frame import file_batches, DataFrame, Series, groupby, rolling


def _operand(value):
    if np.isscalar(value):
        return Expr.scalar(float(value))
    return array(value)._expr


class TensorExpr(Bridge):
    __slots__ = ("_expr", "high_precision")
    __array_priority__ = 1000

    def __init__(self, expr, high_precision=True):
        if not isinstance(high_precision, bool):
            raise TypeError("high_precision must be a bool")
        self.high_precision = high_precision
        self._expr = expr

    def _binary(self, op, other, reverse=False):
        a, b = self._expr, _operand(other)
        if reverse:
            a, b = b, a
        precise = self.high_precision or (isinstance(other, TensorExpr) and other.high_precision)
        return TensorExpr(a.binary(op, b), precise)

    def __add__(self, x): return self._binary("+", x)
    def __sub__(self, x): return self._binary("-", x)
    def __mul__(self, x): return self._binary("*", x)
    def __truediv__(self, x): return self._binary("/", x)
    def __radd__(self, x): return self._binary("+", x, True)
    def __rsub__(self, x): return self._binary("-", x, True)
    def __rmul__(self, x): return self._binary("*", x, True)
    def __rtruediv__(self, x): return self._binary("/", x, True)
    def __neg__(self): return self * -1
    def sqrt(self): return TensorExpr(self._expr.unary("sqrt"), self.high_precision)
    def exp(self): return TensorExpr(self._expr.unary("exp"), self.high_precision)
    def log(self): return TensorExpr(self._expr.unary("log"), self.high_precision)
    def abs(self): return TensorExpr(self._expr.unary("abs"), self.high_precision)
    __abs__ = abs

    def eval(self): return self._expr.eval()
    def _reduce(self, op, high_precision):
        flag = self.high_precision if high_precision is None else high_precision
        return self._expr.reduce(op, flag)

    def _scan(self, op, precision, cached, uncached):
        if cached is True and uncached:
            raise ValueError("cached=True conflicts with uncached=True")
        if cached:
            warnings.warn("tensor buffers are live, performing a full scan",
                          compat.FallbackWarning, stacklevel=3)
        return self._reduce(op, True if uncached or cached is False else precision)

    def sum(self, *, high_precision=None, cached=None, uncached=False):
        return self._scan("sum", high_precision, cached, uncached)

    def precise_sum(self):
        return self._expr.reduce("precise_sum", True)

    def mean(self, *, high_precision=None, cached=None, uncached=False):
        return self._scan("mean", high_precision, cached, uncached)

    def var(self, *, high_precision=None):
        return self._reduce("var", high_precision)

    def norm(self): return norm(self)
    def matmul(self, other): return matmul(self, other)
    def __matmul__(self, other): return matmul(self, other)
    def __rmatmul__(self, other): return matmul(other, self)

    def recompute_exact(self, op="sum"):
        if op not in ("sum", "mean", "var"):
            raise ValueError("tensor reduction must be sum, mean or var")
        return self._expr.reduce(op, True)

    def dot(self, x, *, high_precision=None):
        return (self * x).sum(high_precision=high_precision)


def array(x, *, high_precision=None, copy=None):
    if isinstance(x, TensorExpr):
        if copy is not True:
            return x if high_precision is None else TensorExpr(x._expr, high_precision)
        if high_precision is None:
            high_precision = x.high_precision
        x = x.to_numpy()
    if high_precision is None:
        high_precision = True
    if copy is False:
        return from_numpy(x, high_precision=high_precision)
    # Plain, aligned float64 ndarrays already meet the coercion contract.
    # Subclasses (notably MaskedArray) must pass validation before conversion.
    if type(x) is np.ndarray and x.dtype == np.float64 and x.flags.aligned:
        data = x
    else:
        _reject_masked(x)
        data = np.require(x, dtype=np.float64, requirements=["A", "E"])
    return from_numpy(data.copy() if copy is True else data, high_precision=high_precision)


def sqrt(x): return array(x).sqrt()
def exp(x): return array(x).exp()
def log(x): return array(x).log()
def abs(x): return array(x).abs()
def sum(x, *, high_precision=None, cached=None, uncached=False):
    if isinstance(x, Series):
        return x.sum(cached=cached, uncached=uncached)
    return array(x).sum(high_precision=high_precision, cached=cached, uncached=uncached)

def mean(x, *, high_precision=None, cached=None, uncached=False):
    if isinstance(x, Series):
        return x.mean(cached=cached, uncached=uncached)
    return array(x).mean(high_precision=high_precision, cached=cached, uncached=uncached)

def var(x, *, high_precision=None): return array(x).var(high_precision=high_precision)
def dot(x, y, *, high_precision=None): return array(x).dot(y, high_precision=high_precision)
def precise_sum(x): return array(x).precise_sum()



def _dense(x):
    _reject_masked(x)
    a = as_numpy(x)
    if (not isinstance(a, np.ndarray) or np.ma.isMaskedArray(a)
            or a.dtype != np.float64 or not a.flags.c_contiguous or not a.flags.aligned):
        raise ValueError("expected aligned C-contiguous float64, use vt.compat.numpy for other layouts")
    return a


def norm(x):
    """Euclidean vector or Frobenius norm, over all entries."""
    return _core.norm(_dense(x))


def matmul(a, b):
    """Dense 2-D product with a NumPy float64 result."""
    a, b = _dense(a), _dense(b)
    if a.ndim != 2 or b.ndim != 2:
        raise ValueError("expected two matrices, use vt.compat.numpy.matmul for other ranks")
    return _core.matmul(a, b)


def recompute_exact(x, op="sum"):
    if isinstance(x, (Series, TensorExpr)):
        return x.recompute_exact(op)
    return array(x).recompute_exact(op)
