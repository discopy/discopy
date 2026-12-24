from __future__ import annotations
from pytest import raises

from discopy import cat, comarkov, hypergraph, monoidal
from discopy.python import additive, finset
from discopy.comarkov import *
from discopy.matrix import Matrix
from discopy.utils import AxiomError, dumps, loads


def test_spider_factory():
    X = Ty("X")
    assert Diagram.Spider(3, 1, X) == Merge(X, 3)
    for n_legs_in, n_legs_out, phase in [(2, 2, None), (1, 2, None), (2, 1, .5)]:
        with raises(ValueError, match="only spiders of comarkov.Diagram"):
            Diagram.Spider(n_legs_in, n_legs_out, X, phase)


def test_Merge_dagger():
    X = Ty("X")
    for box in (Merge(X), Merge(X, 3), Noise(X)):
        with raises(AxiomError, match="not a dagger category"):
            box.dagger()
    X = hypergraph.Ty("X")
    assert hypergraph.Diagram.merge(X).dagger() == hypergraph.Spider(1, 2, X)


def test_Merge_takes_index():
    from numpy import int64
    from discopy.abc import Nat
    X = Ty("X")
    assert Merge(X, int64(3)) == Merge(X, Nat(3)) == Merge(X, 3)
    assert Function(X, int64([0, 0, 0])) == Merge(X, 3)
    zero = type("Zero", (), {"__index__": lambda _: 0})()
    for box in (Merge(X, zero), Function(X, int64([]))):
        assert isinstance(box, Noise) and box == Noise(X)


def test_Function_takes_index():
    from numpy import int64
    X, Y = map(Ty, "XY")
    assert Function(X @ Y, int64([1, 0, 0])) == Function(X @ Y, [1, 0, 0])


def test_Noise():
    X = Ty("X")
    assert Merge(X, 0) == Noise(X) == Noise(X, 0)
    assert isinstance(Noise(X), Noise) and isinstance(Merge(X, n=0), Noise)
    assert Diagram.noise(X) == Noise(X) and Diagram.noise(Ty()) == Id()
    assert Diagram.noise(X @ X) == Noise(X) @ Noise(X)
    with raises(ValueError):
        Noise(X, 2)
    for box in (Merge, Noise):
        with raises(ValueError):
            box(X, -1)
    with raises(ValueError):
        Merge(X @ X)


def test_equations():
    X = Ty("X")
    merge, noise = Merge(X), Noise(X)
    assert Equation(noise @ X >> merge, Id(X), X @ noise >> merge)
    assert Equation(merge @ X >> merge, Merge(X, 3), X @ merge >> merge)
    assert Equation(Swap(X, X) >> merge, merge)
    assert Equation(Diagram.merge(X @ X), X @ Swap(X, X) @ X >> merge @ merge)
    assert not Equation(merge >> Box("f", X, X), Box("f", X, X) @ X >> merge)


def test_repr_and_str():
    X = Ty("X")
    assert repr(Merge(X, 3)) == "comarkov.Merge(comarkov.Ty(monoidal.Wire('X')), 3)"
    assert repr(Noise(X)) == "comarkov.Noise(comarkov.Ty(monoidal.Wire('X')), 0)"
    assert str(Merge(X)) == "Merge(X)" and str(Noise(X)) == "Merge(X, 0)"
    for box in (Merge(X), Merge(X, 3), Noise(X)):
        assert eval(repr(box), dict(
            cat=cat, monoidal=monoidal, comarkov=comarkov)) == box


def test_serialisation_and_pickle():
    from pickle import dumps as pickle_dumps, loads as pickle_loads
    X = Ty("X")
    for box in (Merge(X), Merge(X, 3), Noise(X)):
        assert loads(dumps(box)) == box and pickle_loads(pickle_dumps(box)) == box
        assert type(loads(dumps(box))) is type(pickle_loads(pickle_dumps(box)))\
            is type(box)
    diagram = Noise(X) @ X >> Merge(X)
    assert loads(dumps(diagram)) == diagram


def test_Permutation():
    X, Y, Z = map(Ty, "XYZ")
    assert Diagram.Permutation is Permutation
    perm = Permutation(X @ Y @ Z, [2, 0, 1])
    assert isinstance(perm, Box) and perm.cod == Z @ X @ Y
    assert isinstance(perm.inside[0], Layer)
    assert Permutation(X @ Y, [1, 0]) == Swap(X, Y)
    assert Equation(perm >> perm.dagger(), Id(X @ Y @ Z))


def test_Functor():
    X = Ty("X")
    f = Box("f", X, X)
    G = Functor(lambda ob: ob, lambda box: box)
    assert G(f @ f >> Merge(X)) == f @ f >> Merge(X)
    F = Functor({X: 1}, {}, cod=Matrix)
    assert F(Merge(X)) == Matrix.merge(1) and F(Noise(X)) == Matrix.noise(1)
    F = Functor({X: int}, {f: lambda n: n + 1}, cod=additive.Function)
    assert F(Noise(X) @ X >> Merge(X))(41) == 41
    assert F(f @ f >> Merge(X))(41, 1) == 42


def test_hypergraph():
    X = Ty("X")
    f, g, h = Box("f", Ty(), X), Box("g", Ty(), X), Box("h", X, X)
    diagram = f @ g >> Merge(X) >> h
    graph = diagram.to_hypergraph()
    assert graph.is_right_monogamous and graph.is_cocausal
    assert not graph.is_left_monogamous and not graph.is_causal
    assert graph.offsets == (0, 1, None)
    assert graph.to_diagram() == diagram.foliation() == Diagram(
        (Layer(f, g), Layer(Merge(X)), Layer(h)), Ty(), X)
    s = Box("s", Ty(), X)
    diagram = f @ g @ s >> Merge(X) @ X
    assert diagram.to_hypergraph().to_diagram() == Diagram(
        (Layer(f, g, s), Layer(Merge(X), X)), Ty(), X @ X)
    assert (Noise(X) >> h).to_hypergraph().to_diagram() == Noise(X) >> h
    decoded = (h @ h >> Merge(X)).to_hypergraph().to_diagram()
    assert Equation(decoded, h @ h >> Merge(X))
    assert decoded.boxes == [h, h, Merge(X)]
    assert Diagram.permutation([1, 0], X @ X).simplify() == Swap(X, X)
    with raises(AxiomError, match="each spider needs one consumer"):
        Hypergraph.spiders(1, 2, X)


def test_hypergraph_trace():
    from discopy.feedback.comarkov import (
        Box, Equation, Hypergraph, Id, Merge, Trace, Ty)
    X = Ty("X")
    f = Box("f", X @ X, X @ X)
    traced = (Merge(X) @ X >> f).trace()
    graph = traced.to_hypergraph()
    assert graph.is_right_monogamous and not graph.is_cocausal
    assert graph.make_cocausal().is_cocausal
    assert Equation(graph.to_diagram(), traced)
    assert Hypergraph.spiders(0, 0, X).to_diagram() == Trace(Id(X))


def test_make_right_monogamous():
    from discopy.hypergraph import Hypergraph as H, Spider
    X = hypergraph.Ty("X")
    graph = H.spiders(3, 2, X).make_right_monogamous()
    assert graph.is_right_monogamous
    assert graph.boxes == (Spider(1, 2, X), )
    assert graph.wires == ((0, 0, 0), (((0,), (1, 2)),), (1, 2))
    assert H.spiders(2, 0, X).make_right_monogamous().boxes == (Spider(1, 0, X), )


def test_Map():
    X = Ty("X")
    assert Map.merge(X, 3).boxes == (Merge(X, 3), )
    assert Map.noise(X).boxes == (Noise(X), )
    assert Merge(X).to_map().to_diagram() == Merge(X)


def test_Function():
    X, Y = map(Ty, "XY")
    f = Function(X @ Y, [1, 0, 0])
    assert f.dom == Y @ X @ X and f.size == 1
    assert Function(X, [0, 0, 0]) == Merge(X, 3)
    with raises(ValueError):
        Function(X, [1])
    assert isinstance(Swap(X, Y), Function)
    assert isinstance(Merge(X), Function)
    assert Diagram.merge(X @ Y, 0) == Noise(X) @ Noise(Y)
    assert Equation(f, Y @ Merge(X) >> Swap(Y, X))
    assert f.func == finset.Function([1, 0, 0], 3, 2)
    for box in (f, Merge(X), Swap(X, Y)):
        assert eval(repr(box), dict(
            comarkov=comarkov, monoidal=monoidal)) == box
        assert loads(dumps(box)) == box


def test_Function_Functor():
    X, Y = map(Ty, "XY")
    f = Function(X @ Y, [1, 0, 0])
    F = Functor({X: int, Y: str}, {}, cod=additive.Function)
    assert F(f)("a", 0) == ("a", 1)
    assert F(f)(7, 1) == F(f)(7, 2) == (7, 0)
    diagram = f >> Box("g", X @ Y, X)
    assert diagram.to_hypergraph().to_diagram() == diagram


def test_Functor_sends_a_Function_to_one_Function():
    X, Y = map(Ty, "XY")
    f = Function(X @ Y, [1, 0, 0])
    assert Functor.id(Diagram)(f) == f
    G = Functor({X: X @ Y, Y: X}, {})
    assert G(f) == Function(X @ Y @ X, [2, 0, 1, 0, 1])\
        == Diagram.function([1, 0, 0], [X @ Y, X])


def test_Layer():
    X, Y = map(Ty, "XY")
    assert Layer(Merge(X), Merge(Y)).boxes_or_types == (
        Function(X @ Y, [0, 0, 1, 1]), )
    diagram = Noise(X) @ Y @ X >> X @ Swap(Y, X) >> Merge(X) @ Y
    assert diagram.foliation() == Swap(Y, X)
