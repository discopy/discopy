from pytest import mark, raises

from discopy import biproduct
from discopy.matrix import Matrix
from discopy.python import additive, multiplicative
from discopy.traced import (
    biproduct as traced, cartesian, cocartesian, comarkov, copydiscard)
from discopy.utils import AxiomError, Divergence


def test_fix():
    F = multiplicative.Function
    f = F(lambda a, x, y: (y, a), (int,) * 3, (int,) * 2)
    g = F(lambda a, x, y: (a + x, y, a), (int,) * 3, (int,) * 3)
    assert cartesian.fix(f)(4) == (4, 4)
    assert cartesian.trace_from_fix(g, cartesian.fix, 2)(4) == 8

    def trace(h, n):
        return cartesian.trace_from_fix(h, lambda k: k.fix(n), n)

    assert cartesian.fix(f, trace)(4) == f.fix(2)(4)


def test_iteration():
    F = additive.Function
    f = F(lambda x, i: (x + 1, 2) if i == 0 else (str(x), 0),
          (int, int), (str, int, int))
    g = F(lambda x, i: (x * 2, 1) if i == 0 else f(x, i - 1),
          (int, int, int), (str, int, int))
    assert cocartesian.iterate(f)(4, 0) == "5"
    assert cocartesian.trace_from_iteration(g, cocartesian.iterate, 2)(4) == "9"

    def trace(h, n):
        return cocartesian.trace_from_iteration(h, cocartesian.iterate, n)

    assert cocartesian.iterate(f, trace)(4, 1) == "4"
    assert cocartesian.iterate(f, trace)(4, 0) == "5"
    with raises(Divergence):
        cocartesian.iterate(F(lambda x: (x, 1), int, (str, int)))(1)


@mark.parametrize("operator, recover", [
    (cartesian.fix, cartesian.trace_from_fix),
    (cocartesian.iterate, cocartesian.trace_from_iteration),
    (traced.star, traced.trace_from_star)])
def test_trace_round_trip(operator, recover):
    M = Matrix[bool]
    f = M([[1, 0, 0, 1, 0], [0, 0, 0, 0, 1], [0, 1, 0, 0, 0]], 3, 5)
    assert recover(f, operator, 2) == f.trace(2) == M([1, 1, 0], 1, 3)
    assert recover(f, operator, 0) is f
    assert recover(M.id(2), operator, 2) == M.id(0)
    for n in [-1, 4]:
        with raises(ValueError):
            recover(f, operator, n)


def test_operators_from_reconstructed_trace():
    M = Matrix[bool]
    d = M([[0, 1], [0, 0]], 2, 2)
    b, c = M([1, 0], 1, 2), M([0, 1], 2, 1)

    def trace(f, n):
        return traced.trace_from_star(f, Matrix.repeat, n)

    assert traced.star(d, trace) == d.repeat() == M([1, 1, 0, 1], 2, 2)
    assert cartesian.fix(b @ d >> M.merge(2), trace) == b >> d.repeat()
    assert cocartesian.iterate(M.copy(2) >> c @ d, trace) == d.repeat() >> c


def test_partial_star():
    M = Matrix[float]
    assert traced.star(M([0.5], 1, 1)) == M([2.], 1, 1)
    with raises(ValueError, match="partial"):
        traced.star(M.id(1))


def test_hypotheses():
    for C, operator in [(copydiscard, cartesian.fix), (comarkov, cocartesian.iterate)]:
        with raises(TypeError):
            operator(C.Id(C.Ty("X")))
    with raises(TypeError):
        traced.star(multiplicative.Function.id(int))
    with raises(TypeError, match="trace"):
        traced.star(biproduct.Id(biproduct.Ty("X")))
    X, Y = map(traced.Ty, "XY")
    f = traced.Box("f", X, Y)
    for op in [cartesian.fix, cocartesian.iterate, traced.star]:
        with raises(AxiomError):
            op(f)
    g = traced.Box("g", X @ Y, X @ Y)
    assert traced.star(g) == (
        X @ Y @ g >> traced.Diagram.merge(X @ Y)
        >> traced.Diagram.copy(X @ Y)).trace(2)


def test_to_term_of_a_trace_does_not_capture_its_argument():
    from discopy.traced import symmetric
    X = copydiscard.Ty("X")
    h = copydiscard.Box("h", X, X)
    f = copydiscard.Box("f", X @ X, X @ X)
    d = h >> f.trace()
    assert d.to_term().eval() == d
    F = copydiscard.Functor(
        {X: int}, {h: lambda x: x + 10, f: lambda a, x: (a + x, min(a, 3))},
        cod=multiplicative.Function)
    assert F(d.to_term().eval())(1) == F(d)(1) == 14
    X = symmetric.Ty("X")
    f = symmetric.Box("f", X @ X, X @ X)
    d = f.trace() >> f.trace()
    assert d.to_term().eval() == d
