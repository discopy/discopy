# -*- coding: utf-8 -*-

from pytest import raises

from discopy import stream
from discopy.feedback import symmetric
from discopy.feedback.symmetric import Box
from discopy.feedback.symmetric import Ty as T
from discopy.semicompact import Diagram, Functor, Id, Ty

x, x_, y, y_, r, m = map(T, ["x", "x'", "y", "y'", "r", "m"])
f = Diagram(Ty(x, x_), Ty(y, y_), Box("f", x @ m.delay(), y @ r),
            Box("f'", r @ y_, x_ @ m), r, m)
e = Box("e", y, y_)
F0 = symmetric.Functor(
    lambda x: stream.Ty.sequence(x.generator.name), cod=stream.Stream)
F = symmetric.Functor(
    F0, lambda f: stream.Stream.sequence(f.name, F0(f.dom), F0(f.cod)),
    cod=stream.Stream)


def test_Functor_commutes_with_comb():
    run = f >> Diagram.positive(e) @ Id(Ty(T(), y_)) >> Diagram.cup(y_)
    unrolled = [steps.unroll(2).now for steps in (
        Functor(F)(run).comb(), F(run.comb()))]
    assert unrolled[0].dom == unrolled[1].dom == stream.symmetric.Ty(
        "x0", "x1", "x2")
    assert symmetric.Equation(*unrolled)


def test_Functor_repr_and_type_error():
    G = Functor(symmetric.Functor.id(symmetric.Diagram))
    assert G(f) == f and G(Ty(x, x_)) == Ty(x, x_)
    assert repr(G).startswith("semicompact.Functor(")
    with raises(TypeError):
        G(e)
