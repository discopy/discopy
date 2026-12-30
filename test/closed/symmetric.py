from pytest import raises

from discopy.abc import ClosedSymmetricCategory, MarkovCategory
from discopy.closed.symmetric import *
from discopy.utils import AxiomError


def test_one_exponential_on_either_side():
    X, Y = map(Ty, "XY")
    assert X << Y == X ** Y == Y >> X
    assert Eval(X << Y).dom == (X << Y) @ Y
    assert Eval(X << Y, left=False).dom == Y @ (X << Y)
    f = Box("f", Y @ X, X)
    assert (f.curry().dom, f.curry().cod) == (Y, X << X)
    assert (f.curry(left=False).dom, f.curry(left=False).cod) == (X, X << Y)


def test_closed_and_not_markov():
    assert issubclass(Diagram, ClosedSymmetricCategory)
    assert not issubclass(Diagram, MarkovCategory)
    with raises(AttributeError):
        Diagram.copy


def test_functor_keeps_swaps_and_evaluations():
    X, Y = map(Ty, "XY")
    f, g = Box("f", X @ Y, X), Box("g", Y @ X, Y)
    F = Functor({X: Y, Y: X}, {f: g})
    assert F(Swap(X, Y)) == Swap(Y, X)
    assert F(Eval(X << Y, left=False)) == Eval(Y << X, left=False)
    assert F(f.curry()) == g.curry()


def test_curry_has_no_dagger():
    curry = Box("f", Ty("X", "Y"), Ty("X")).curry()
    with raises(AxiomError):
        curry.dagger()
    h = curry.to_hypergraph()
    assert not curry.has_dagger and not h.has_dagger
    for law in ("dagger_involution", "dagger_contravariance",
                "dagger_monoidality"):
        assert not getattr(Hypergraph, law).broken


def test_types_make_no_terms():
    from discopy import closed
    X = Ty("X")
    for arg in ("a", lambda v: v):
        with raises(NotImplementedError):
            X(arg)
    assert isinstance(closed.copydiscard.Ty("X")("a"), closed.copydiscard.Constant)
