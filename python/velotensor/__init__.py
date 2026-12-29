"""Lazy, elementwise float64 expressions. Inputs are read at evaluation time."""
import numpy as np

from ._core import Expr, clear_output_cache
from .bridge import Bridge, from_numpy, from_torch, from_arrow, from_dlpack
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

    def sum(self, *, high_precision=None):
        return self._reduce("sum", high_precision)

    def precise_sum(self):
        return self._expr.reduce("precise_sum", True)

    def mean(self, *, high_precision=None):
        return self._reduce("mean", high_precision)

    def var(self, *, high_precision=None):
        return self._reduce("var", high_precision)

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
    data = np.require(x, dtype=np.float64, requirements=["A", "E"])
    return from_numpy(data.copy() if copy is True else data, high_precision=high_precision)


def sqrt(x): return array(x).sqrt()
def exp(x): return array(x).exp()
def log(x): return array(x).log()
def abs(x): return array(x).abs()
def sum(x, *, high_precision=None): return array(x).sum(high_precision=high_precision)
def mean(x, *, high_precision=None): return array(x).mean(high_precision=high_precision)
def var(x, *, high_precision=None): return array(x).var(high_precision=high_precision)
def dot(x, y, *, high_precision=None): return array(x).dot(y, high_precision=high_precision)
def precise_sum(x): return array(x).precise_sum()
