import math

import numpy as np
import pytest
import velotensor as vt


def check(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12, equal_nan=True)


@pytest.mark.parametrize("formula", [
    lambda m,a,b,c: (a*2.5+b)/m.sqrt(c),
    lambda m,a,b,c: (a+b)*(c-a),
    lambda m,a,b,c: (a-b)/(c+1),
    lambda m,a,b,c: a+b*c-2,
    lambda m,a,b,c: (1-a)*(2+b),
    lambda m,a,b,c: 5/(a+b+c),
    lambda m,a,b,c: m.sqrt(a*b+c),
    lambda m,a,b,c: m.exp(a-b)*c,
    lambda m,a,b,c: m.log(a+b)-c,
    lambda m,a,b,c: m.abs(a-b)*m.sqrt(c),
    lambda m,a,b,c: m.exp(m.log(a)+b),
    lambda m,a,b,c: m.sqrt(m.abs(a-b)),
    lambda m,a,b,c: m.log(m.sqrt(b)+c),
    lambda m,a,b,c: m.exp(-a/b)+c,
    lambda m,a,b,c: (a/b)/(b/c),
    lambda m,a,b,c: (3*a-1)/(4*b+2),
    lambda m,a,b,c: m.abs(1-a*b)+c,
    lambda m,a,b,c: (a+1)*(b+2)*(c+3),
    lambda m,a,b,c: m.log(1+m.exp(a-b)),
    lambda m,a,b,c: m.sqrt(a*a+b*b+c*c),
    lambda m,a,b,c: (m.exp(a)+m.exp(b))/m.exp(c),
    lambda m,a,b,c: m.abs(m.log(a*b/c)),
    lambda m,a,b,c: m.sqrt(1+m.abs(a*b-c))/(b+0.25),
    lambda m,a,b,c: m.log(a+1)*m.exp(b-1)-m.sqrt(c),
])
def test_compound(formula):
    xs = np.random.default_rng(17).uniform(.1, 2, (3, 65539))
    check(formula(vt, *map(vt.array, xs)).eval(), formula(np, *xs))


@pytest.mark.parametrize("view", [
    np.arange(23.)[::-2], np.arange(24.).reshape(4, 6).T,
    np.arange(63.).reshape(7, 9)[::-2, 1::3], np.broadcast_to(np.arange(4.), (3,4)),
    np.array(3.), np.empty((2, 0, 4)),
])
def test_views(view):
    actual = np.asarray((vt.array(view)+1).sqrt())
    assert actual.shape == view.shape
    check(actual, np.sqrt(view+1))


def test_late_read_and_shared_node():
    x = np.arange(50.)
    y = vt.array(x[::2]) + 1
    expr = y*y-y
    x[:] = 6
    result = expr.eval()
    check(result, np.full(25, 42.))
    x[:] = 0
    check(result, np.full(25, 42.))
    check(expr.eval(), np.zeros(25))


def test_reductions():
    a, b = np.random.default_rng(3).normal(size=(2, 100003))
    x = vt.array(a)*2+b
    y = a*2+b
    for f in ("sum", "var", "mean"):
        check(getattr(x, f)(), getattr(y, f)())
    check(x.dot(b), np.dot(y, b))
    check(vt.precise_sum([1e16, 1., -1e16]), 1.)


def test_empty():
    x = vt.array([])
    assert x.sum() == x.precise_sum() == x.dot(x) == 0
    assert math.isnan(x.mean()) and math.isnan(x.var())


def test_nonfinite():
    a = np.array([np.nan, np.inf, -np.inf, -1., 0., -0., 1000.])
    with np.errstate(all="ignore"):
        for f in ("sqrt", "log", "exp", "abs"):
            check(getattr(vt,f)(a).eval(), getattr(np,f)(a))
        check((1/vt.array(a)).eval(), 1/a)
    assert math.isnan(vt.sum(a))
    assert vt.precise_sum([np.inf, 2]) == np.inf
    assert math.isnan(vt.var([np.inf]))


def test_shape_mismatch():
    with pytest.raises(ValueError, match="shape"):
        (vt.array([1,2])+vt.array([1])).eval()


@pytest.mark.filterwarnings("ignore:Setting the dtype on a NumPy array:DeprecationWarning")
def test_dtype_changed():
    values = np.ones(10)
    expr = vt.array(values) + 1
    values.dtype = np.uint8
    with pytest.raises(ValueError, match="dtype"):
        expr.eval()


def test_tile_boundaries():
    for length in (1, 63, 64, 65, 32767, 32768, 32769):
        a = np.arange(length * 2.)[::-2]
        check((vt.array(a) * 2 + 3).eval(), a * 2 + 3)


def test_output_owner_and_reuse():
    x = np.arange(140013, dtype=float) + 1
    expr = (vt.array(x)*1.25+x)/vt.sqrt(x)
    first = expr.eval()
    expected = (x*1.25+x)/np.sqrt(x)
    check(first, expected)
    view = first[::2]
    del first
    x[:] = 4
    second = expr.eval()
    check(second, np.full(len(x), 4.5))
    assert not np.shares_memory(view, second)
    check(view, expected[::2])
    del second
    check(expr.eval(), np.full(len(x), 4.5))
    vt.clear_output_cache()


@pytest.mark.parametrize("length", [0, 1, 15, 63, 64, 65, 4096, 4097])
def test_affine_root_tail(length):
    a = np.arange(length, dtype=np.float64)
    b = a[::-1].copy()
    c = 1 + a
    check(((vt.array(a)*-3.25 + b) / vt.sqrt(c)).eval(), (a*-3.25+b)/np.sqrt(c))


@pytest.mark.parametrize("n", [8191, 8192, 8193, 16383, 16384, 16385, 131073, 262175, 1048576, 1048593])
def test_affine_offset_stripes(n):
    rng = np.random.default_rng(37)
    a, b, c = [rng.uniform(.1, 2., n+i)[i:] for i in (1, 3, 5)]
    x, y, z = map(vt.from_numpy, (a, b, c))
    result = ((x * 2.5 + y) / vt.sqrt(z)).eval()
    np.testing.assert_array_equal(result, (a * 2.5 + b) / np.sqrt(c))


def test_large_streaming_affine_special_values():
    n = 2**22 + 97
    base = np.arange(n + 3, dtype=np.float64)
    a, b = base[1:n+1], base[2:n+2]
    c = np.ones(n)
    c[::8192] = -1
    c[63::8192] = np.inf
    c[64::8192] = -0.
    c[-2] = np.nan
    x, y, z = map(vt.from_numpy, (a, b, c))
    expr = (x * -2.5 + y) / vt.sqrt(z)
    with np.errstate(invalid="ignore", divide="ignore"):
        for multiplier in (1., -1.):
            a *= multiplier
            ref = (a * -2.5 + b) / np.sqrt(c)
            actual = expr.eval()
            np.testing.assert_array_equal(actual, ref)
            np.testing.assert_array_equal(np.signbit(actual[ref == 0]), np.signbit(ref[ref == 0]))
            del actual


@pytest.mark.parametrize("extra", [255, 256, 257, 16383, 16384, 16385])
def test_streaming_group_and_lookahead_edges(extra):
    n = 2**20 + extra
    # Distinct offsets prevent assuming identical alignment of the three streams.
    x = np.arange(n + 1, dtype=np.float64)[1:]
    y = np.arange(n + 3, dtype=np.float64)[3:]
    z = np.arange(n + 7, dtype=np.float64)[7:]
    expr = (vt.array(x) * -1.25 + y) / vt.sqrt(z)
    first = expr.eval()
    expected = (x * -1.25 + y) / np.sqrt(z)
    z[::1024] *= 2
    y[-257:] += 1
    second = expr.eval()
    np.testing.assert_array_equal(first, expected)
    np.testing.assert_array_equal(second, (x * -1.25 + y) / np.sqrt(z))
