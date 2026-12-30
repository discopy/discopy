# -*- coding: utf-8 -*-

from operator import not_

from pytest import raises

from discopy import compact
from discopy.karoubi import (
    Compact, DaggerCompact, Karoubi, Retract, Typed, as_function)
from discopy.python import Function, Ty as PyTy
from discopy.tensor import Dim, Tensor
from discopy.utils import AxiomError

Rel = Tensor[bool]
x = Dim(3)
# the partial equivalence relation {0, 1} x {0, 1} on three points
per = Rel([1, 1, 0, 1, 1, 0, 0, 0, 0], x, x)
# the preorder 0 <= 1 on two points, and the point 2 on its own
order = Rel([1, 1, 0, 0, 1, 0, 0, 0, 1], x, x)


def test_relations_split():
    K = Karoubi(Rel, dagger=True)
    assert K is DaggerCompact[Rel]
    X, point = K.ob(per), K.ob(Dim(1))
    collapse = K(Rel([1, 1, 0], x, Dim(1)), X, point)
    assert collapse >> collapse.dagger() == K.id(X)
    assert collapse.dagger() >> collapse == K.id(point)
    with raises(AxiomError):
        K.ob(order)
    with raises(AxiomError):
        K(Rel([1, 0, 0], x, Dim(1)), X, point)
    assert Karoubi(Rel).ob(order) @ Karoubi(Rel).ob(per) == Karoubi(Rel).ob(
        order @ per)
    assert Karoubi(Rel).ob(order) @ Karoubi(Rel).ob(per) != Karoubi(Rel).ob(
        per @ order)


def test_trace():
    a, u = compact.Ty("a"), compact.Ty("u")
    f = compact.Box("f", a @ u, a @ u)
    traced = Compact.lift(f).trace(
        dom=Compact.ob(a), cod=Compact.ob(a), mem=Compact.ob(u))
    assert traced == Compact.lift(f.trace()) == Compact.lift(f).trace(1)
    with raises(ValueError):
        Karoubi(Rel).id(Karoubi(Rel).ob(per) @ Karoubi(Rel).ob(per)).trace(1)
    identity = Karoubi(Rel).id(Karoubi(Rel).ob(per))
    assert identity.trace(0) == identity == identity.trace(0, left=True)
    with raises(AxiomError):
        Compact.lift(f).trace(
            dom=Compact.ob(u), cod=Compact.ob(a), mem=Compact.ob(u))


def test_typed():
    boolean, string = Retract.coercion(bool), Retract.coercion(str)
    to_bool, to_str = (
        Typed(Function(f, object, object), Retract.coercion(), X)
        for f, X in ((bool, boolean), (str, string)))
    negate = Typed(Function(lambda b: not b, object, object), boolean, boolean)
    assert Typed.Equation(to_bool >> negate >> negate, to_bool)
    assert not Typed.Equation(to_bool >> negate, to_bool)
    assert to_str.inside(1.5) == "1.5" and to_str.cod == string
    pair = boolean.product(string)
    assert pair.idempotent((0, 0)) == (False, "0")
    function = string.exponential(boolean)
    assert function.idempotent(lambda b: not b)(0) == "True"
    assert as_function(not_)(0) is True and as_function(0)(not_) == 0
    bools = Typed.ob(PyTy(bool))
    retraction = Typed(Function(bool, object, bool), boolean, bools)
    section = Typed(Function(lambda b: b, bool, object), bools, boolean)
    assert Typed.Equation(retraction >> section, Typed.id(boolean))
    assert Typed.Equation(section >> retraction, Typed.id(bools))


def test_structure():
    K = Karoubi(Rel)
    X = K.ob(per)
    with raises(AxiomError):
        K.ob(Rel([1, 1, 0], x, Dim(1)))
    assert hash(X) == hash(K.ob(per)) and K.ob.unit() == K.ob()
    assert X.__rmatmul__(X) is NotImplemented
    assert X.l == X.r == K.ob(per.l)
    f = K.id(X)
    assert hash(f) == hash(K.id(K.ob(per)))
    assert f.l == K.id(X.l) and f.r == K.id(X.r)


def test_functor():
    from discopy.compact import Box, Diagram, Functor as F, Ty as T
    from discopy.karoubi import Functor
    a, b, c = T("a"), T("b"), T("c")
    G = F({a: b}, {Box("f", a, a): Box("g", b, b)}, cod=Diagram)
    H = F({b: c}, {Box("g", b, b): Box("h", c, c)}, cod=Diagram)
    assert Functor(G) >> Functor(H) == Functor(G >> H) != Functor(G)
    assert repr(Functor(G)) == f"karoubi.Functor({G!r})"
    f = Karoubi(Diagram).lift(Box("f", a, a))
    assert (Functor(G) >> Functor(H))(f) == Karoubi(Diagram).lift(
        Box("h", c, c))


def test_functor_then_a_plain_functor():
    from discopy import cat
    X = compact.Ty("x")
    H = compact.Functor({X: X}, {}, cod=compact.Diagram)
    K = Karoubi(compact.Diagram)
    assert Karoubi(H) >> cat.Functor.id(K) == Karoubi(H)
    carrier = cat.Functor(lambda x: x.carrier, lambda f: f.inside,
                          dom=K, cod=compact.Diagram)
    assert (Karoubi(H) >> carrier)(K.id(K.ob(X))) == compact.Diagram.id(X)


def test_cups_of_objects_that_are_not_dual():
    K = Karoubi(Tensor[int])
    X = K.ob(Tensor[int]([1, 1, 0, 0], Dim(2), Dim(2)))
    assert X.r != X
    with raises(AxiomError):
        K.cups(X, X)
    with raises(AxiomError):
        K.caps(X, X)
    assert X @ K.caps(X.r, X) >> K.cups(X, X.r) @ X == K.id(X)
