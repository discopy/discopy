from pytest import raises

from discopy import markov
from discopy.cartesian import Box, Copy, Diagram, Discard, Equation, Swap, Ty
from discopy.utils import AxiomError

X, Y = map(Ty, "XY")


def test_share_composite():
    f = Box("f", X, Y @ Y) >> Box("g", Y @ Y, Y)
    separate, shared = Copy(X) >> f @ f, f >> Copy(Y)
    assert not markov.Equation(separate, shared)
    assert separate.normal_form() == shared.normal_form() == shared
    assert Equation(separate, shared)
    assert (separate >> Diagram.discard(Y @ Y)).normal_form() == Discard(X)


def test_share_complementary_outputs():
    f = Box("f", X, Y @ Y)
    both = Copy(X) >> f @ f >> Y @ Discard(Y) @ Discard(Y) @ Y
    assert both.normal_form() == f
    assert not Equation(f, f >> Swap(Y, Y))
    assert not Equation(f @ f, Swap(X, X) >> f @ f)


def test_cartesian_boxes_are_deterministic():
    with raises(AxiomError, match="deterministic"):
        Box("sample", X, Y, is_deterministic=False)


def test_laws_have_instances():
    f, g = Box("f", X, X), Box("g", X, X)
    for law, args in [
            ("unitality", (f, )), ("associativity", (f, g, f)),
            ("interchanging", (Diagram.id(X), g, f, Diagram.id(X))),
            ("copying", (f, )), ("discarding", (f, ))]:
        equation = getattr(Diagram, law).instance(*args)
        assert isinstance(equation, Equation) and equation.name == law
        assert equation
