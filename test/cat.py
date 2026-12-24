# -*- coding: utf-8 -*-

import inspect
import sys
from functools import cache

import pytest
from pytest import raises

from discopy.cat import *
from discopy import utils
from discopy.utils import AxiomError


def test_main():
    X, Y, Z = map(Ob, "XYZ")
    f, g, h = Box("f", X, Y), Box("g", Y, Z), Box("h", Z, X)
    assert Id(X) >> f == f == f >> Id(Y)
    assert (f >> g).dom == f.dom and (f >> g).cod == g.cod
    assert f >> g >> h == f >> (g >> h)
    F = Functor(ob_map={X: Y, Y: Z, Z: X}, ar_map={f: g, g: h})
    assert F(Id(X)) == Id(F(X))
    assert F(f >> g) == F(f) >> F(g)


def test_Ob():
    assert Ob("X") == Ob("X") and Ob("X") != Ob("Y")


def test_Ob_init():
    assert (Ob("X"), Ob("Alice")) == (Ob("X"), Ob("Alice"))


def test_Ob_name():
    assert Ob("X").name == "X"


def test_Ob_repr():
    assert repr(Ob("X")) == "cat.Ob('X')"


def test_Ob_str():
    assert str(Ob("X")) == "X"


def test_Ob_eq():
    X, X1, Y = Ob("X"), Ob("X"), Ob("Y")
    assert X == X1 and X != Y and X != "X"
    assert "X" != Ob("X")


def test_Ob_hash():
    assert {Ob("X"): 42}[Ob("X")] == 42


def test_Ob_eq_subclass():
    """ Equal objects share a hash, rel-int/discopy-next#927. """
    from discopy.monoidal import Colour
    x, colour = Ob("x"), Colour("x")
    assert x != colour and colour != x and len({x, colour}) == 2


def test_Arrow():
    X, Y, Z, W = map(Ob, "XYZW")
    f, g, h = Box("f", X, Y), Box("g", Y, Z), Box("h", Z, W)
    assert f >> g >> h == Arrow((f, g, h), X, W)


def test_Arrow_init():
    with raises(TypeError) as err:
        Arrow((), 1, Ob("X"))
    with raises(TypeError) as err:
        Arrow((), Ob("X"), 1)
    with raises(TypeError) as err:
        Arrow((Ob("X"), ), Ob("X"), Ob("X"))
    with raises(TypeError):
        Arrow((), None, None)  # Only a type has None, i.e. no colour.


def test_Arrow_init_iterator():
    X, Y = map(Ob, "XY")
    f, g = Box("f", X, X), Box("g", Y, Y)
    assert Arrow(iter([f, f]), X, X) == f >> f
    with raises(AxiomError):
        Arrow(iter([f, g]), X, X)
    with raises(TypeError):
        Arrow(iter([X]), X, X)


def test_Arrow_len():
    assert len(Arrow((), Ob("X"), Ob("X"))) == 0


def test_Arrow_getitem():
    f, g = Box("f", Ob("X"), Ob("Y")), Box("g", Ob("Y"), Ob("Z"))
    arrow = f >> g >> g.dagger() >> f.dagger()\
        >> f >> g >> g.dagger() >> f.dagger()
    with raises(TypeError):
        arrow["Alice"]
    with raises(IndexError):
        arrow[9]
    assert arrow[:] == arrow
    assert arrow[::-1] == arrow.dagger()
    assert arrow[:0] == arrow[:-8] == arrow[-9:-9] == Id(arrow.dom)
    # Non-unit steps return the corresponding sub-path (daggered when the
    # step is negative), raising only when the result is not composable.
    h = Box("h", Ob("X"), Ob("X"))
    loop = h >> h >> h
    assert loop[::2] == h >> h
    assert loop[::-2] == (h >> h).dagger()
    with raises(AxiomError):
        arrow[::2]
    with raises(AxiomError):
        arrow[::-2]
    for depth, box in enumerate(arrow):
        assert arrow[depth] == box
        assert arrow[-depth] == arrow.inside[-depth]
        assert arrow[depth:depth] == Id(box.dom)
        assert arrow[depth:] == Id(box.dom).then(*arrow.inside[depth:])
        assert arrow[:depth] == Id(arrow.dom).then(
            *arrow.inside[:depth])
        assert arrow[depth: depth + 2] == Id(box.dom).then(
            *arrow.inside[depth: depth + 2])


def test_Arrow_repr():
    assert repr(Arrow((), Ob("X"), Ob("X"))) == "cat.Arrow.id(cat.Ob('X'))"
    inside = (Box("f", Ob("X"), Ob("Y")), Box("g", Ob("Y"), Ob("Z")))
    assert repr(Arrow(inside, Ob("X"), Ob("Z")))\
        == "cat.Arrow(inside=(cat.Box('f', cat.Ob('X'), cat.Ob('Y')), "\
           "cat.Box('g', cat.Ob('Y'), cat.Ob('Z'))), dom=cat.Ob('X'), "\
           "cod=cat.Ob('Z'))"


def test_Arrow_str():
    X, Y, Z = map(Ob, "XYZ")
    f, g = Box("f", X, Y), Box("g", Y, Z)
    assert str(Arrow((), X, X)) == "Id(X)"
    assert str(Arrow((f, ), X, Y)) == "f"
    assert str(Arrow((f, g), X, Z)) == "f >> g"


def test_Arrow_eq():
    X, Y, Z = map(Ob, "XYZ")
    f, g = Box("f", X, Y), Box("g", Y, Z)
    assert f >> g == Arrow((f, g), X, Z)


def test_Arrow_hash():
    assert {Id(Ob("X")): 42}[Id(Ob("X"))] == 42


def test_Arrow_then():
    X, Y, Z = map(Ob, "XYZ")
    f, g = Box("f", X, Y), Box("g", Y, Z)
    assert f.then(g) == f >> g == g << f
    with raises(TypeError) as err:
        f >> X


def test_Arrow_dagger():
    X, Y, Z = map(Ob, "XYZ")
    f, g = Box("f", X, Y), Box("g", Y, Z)
    h = Arrow((f, g), X, Z)
    assert h.dagger() == g.dagger() >> f.dagger()
    assert h.dagger().dagger() == h
    assert h.has_dagger and h.dagger().has_dagger

    class NoDagger(Box):
        has_dagger = False

    k = NoDagger("k", Z, X)
    assert not (h >> k).has_dagger and not k.bubble().has_dagger


def test_Id_init():
    idx = Id(Ob("X"))
    assert idx >> idx == idx
    assert idx.dagger() == idx


def test_Id_repr():
    assert repr(Id(Ob("X"))) == "cat.Arrow.id(cat.Ob('X'))"


def test_Id_str():
    X = Ob("X")
    assert str(Id(X)) == "Id(X)"


def test_AxiomError():
    X, Y, Z = map(Ob, "XYZ")
    f, g = Box("f", X, Y), Box("g", Y, Z)
    with raises(AxiomError) as err:
        Arrow((g, ), X, Y)
    with raises(AxiomError) as err:
        Arrow((f, ), X, Z)
    with raises(AxiomError) as err:
        g >> f


def test_Box():
    f = Box("f", Ob("X"), Ob("Y"), data=[42, {0: 1}, lambda x: x])
    assert f >> Id(Ob("Y")) == f == Id(Ob("X")) >> f


def test_Box_dagger():
    f = Box("f", Ob("X"), Ob("Y"), data=[42, {0: 1}])
    assert f.dom == f.dagger().cod and f.cod == f.dagger().dom
    assert f == f.dagger().dagger()


def test_Box_subclass_rebuild():
    class Gate(Box):
        def __init__(self, label, source, target, **params):
            super().__init__(label, source, target, **params)
    gate = Gate("g", Ob("X"), Ob("Y"), data=42)
    assert gate.dagger().dagger() == gate and gate.rebuild(data=1).data == 1


def test_Bubble_dagger():
    f = Box("f", Ob("X"), Ob("Y"))
    b = f.bubble(data=42)
    assert b.dagger().data == 42 and b.dagger().is_dagger
    assert b.dagger().dagger() == b


def test_Bubble_data_eq():
    f = Box("f", Ob("X"), Ob("Y"))
    one, two = f.bubble(data=1), f.bubble(data=2)
    assert one != two and len({one, two, f.bubble(data=1)}) == 2


def test_Box_repr():
    f = Box("f", Ob("X"), Ob("Y"), data=42)
    assert repr(f) == "cat.Box('f', cat.Ob('X'), cat.Ob('Y'), data=42)"
    assert repr(f.dagger())\
        == "cat.Box('f', cat.Ob('X'), cat.Ob('Y'), data=42).dagger()"


def test_Box_str():
    f = Box("f", Ob("X"), Ob("Y"), data=42)
    assert str(f) == "f"
    assert str(f.dagger()) == "f[::-1]"


def test_Box_hash():
    assert {Box("f", Ob("X"), Ob("Y")): 42}[Box("f", Ob("X"), Ob("Y"))] == 42


def test_Box_eq():
    f = Box("f", Ob("X"), Ob("Y"), data=[42, {0: 1}])
    assert f == Arrow((f, ), Ob("X"), Ob("Y")) and f != Ob("X")


def test_Box_generator_hash():
    """
    A box and the length-one arrow made of that box are equal, so they must
    also hash equally, see https://github.com/discopy/discopy/pull/387
    """
    X, Y = map(Ob, "XY")
    f = Box("f", X, Y)
    assert f.is_generator and f.generator is f
    arrow = Id(X) >> f
    assert arrow.is_generator and arrow.generator == f
    assert f == arrow and hash(f) == hash(arrow)
    assert {f: 42}[arrow] == 42 and {arrow: 42}[f] == 42
    # A genuine arrow of length two is not a generator.
    g = Box("g", Y, X)
    assert not (f >> g).is_generator and (f >> g).generator is None


def test_Sum_generator_hash():
    """
    A singleton ``Sum`` equals its unique term, so it must hash like it too,
    see https://github.com/discopy/discopy/pull/387
    """
    X, Y = map(Ob, "XY")
    f = Box("f", X, Y)
    singleton = Sum((f, ), X, Y)
    assert singleton == f and hash(singleton) == hash(f)
    assert {f: 42}[singleton] == 42


def test_Sum_generator_is_its_only_term():
    X, Y = map(Ob, "XY")
    f, g = Box("f", X, Y), Box("g", X, Y)
    singleton = Sum((f, ))
    assert singleton.is_generator and singleton.generator is f
    assert singleton.generator.setoid() == singleton.setoid()
    assert (f + g).generator is None and Sum((), X, Y).generator is None


def test_Functor():
    X, Y, Z = map(Ob, "XYZ")
    f, g = Box("f", X, Y), Box("g", Y, Z)
    F = Functor({X: Y, Y: X, Z: Z}, {f: f.dagger(), g: f >> g})
    assert F((f >> g).dagger()) == F(f >> g).dagger()
    assert F(Id(Ob("X"))) == Id(Ob("Y"))


def test_Functor_eq():
    X, Y = map(Ob, "XY")
    assert Functor({X: Y, Y: X}, {}) == Functor({Y: X, X: Y}, {})
    F, G = Functor({}, {}), Functor({}, {}, dom=Box)
    assert F != G
    assert repr(G) == "cat.Functor(ob_map={}, ar_map={}, dom=cat.Box)"


def test_Functor_repr():
    assert repr(Functor({}, {})) == "cat.Functor(ob_map={}, ar_map={})"


def test_Functor_call():
    X, Y, Z = map(Ob, "XYZ")
    f, g = Box("f", X, Y), Box("g", Y, Z)
    F = Functor({X: Y, Y: X, Z: Z}, {f: f.dagger(), g: f >> g})
    with raises(TypeError) as err:
        F(F)
    assert F(X) == Y
    assert F(f) == f.dagger()
    assert F(f.dagger()) == f
    assert F(g) == f >> g
    assert F(f >> g) == f.dagger() >> f >> g


def test_Functor_into_a_category_with_no_dagger():
    """ A daggered box is read off `ar_map` when the codomain has no dagger,
    and stays the dagger of the image when it has one. """
    from discopy.python import multiplicative
    X = Ob("X")
    f = Box("f", X, X)
    F = Functor(
        {X: int}, lambda g: (lambda n: n - 1) if g.is_dagger
        else (lambda n: n + 1), cod=multiplicative.Function)
    assert F(f)(1) == 2 and F(f.dagger())(1) == 0
    assert Functor({X: X}, {f: f})(f.dagger()) == f.dagger()



def test_Functor_dagger_is_declared():
    """ rel-int/discopy-next#373: a daggered box is the dagger of its image
    exactly when the codomain declares a dagger category. """
    from discopy import monoidal
    from discopy.abc import Category
    from discopy.drawing import string
    from discopy.python import additive
    assert string.Diagram.has_dagger is True
    assert additive.Function.has_dagger is Category.has_dagger
    X = monoidal.Ty("X")
    f = monoidal.Box("f", X, X)
    F = monoidal.Functor(
        {X: int}, lambda g: (lambda n: n - 1) if g.is_dagger
        else (lambda n: n + 1), cod=additive.Function)
    assert F(f)(1) == 2 and F(f.dagger())(1) == 0
    G = monoidal.Functor({X: X}, {f: f.to_drawing()}, cod=string.Diagram)
    assert G(f.dagger()) == f.to_drawing().dagger()


def test_Transformation():
    X, Y = map(Ob, "XY")
    f = Box("f", X, Y)
    F, G = Functor.id(), Functor({X: Y, Y: X}, {})
    alpha = Transformation({X: f, Y: f[::-1]}, F, G)
    assert alpha(X) == f and alpha(Y) == f[::-1]
    assert alpha.dom == F and alpha.cod == G


def test_Transformation_id():
    X, Y = map(Ob, "XY")
    F = Functor({X: Y, Y: X}, {})
    idF = Transformation.id(F)
    assert idF.dom == idF.cod == F
    assert idF(X) == Id(F(X)) == Id(Y)


def test_Transformation_then():
    X, Y = map(Ob, "XY")
    f = Box("f", X, Y)
    F, G = Functor.id(), Functor({X: Y, Y: X}, {})
    alpha = Transformation({X: f, Y: f[::-1]}, F, G)
    beta = Transformation.id(G)
    assert (alpha >> beta)(X) == alpha(X) >> beta(X)
    assert (alpha >> beta).dom == F and (alpha >> beta).cod == G


def test_Transformation_laws():
    """ The identity is shared and dropped on either side, and dictionaries
    compose into dictionaries, so the laws of a category hold up to ==. """
    X, Y = map(Ob, "XY")
    f = Box("f", X, Y)
    F, G = Functor.id(), Functor({X: Y, Y: X}, {})
    alpha = Transformation({X: f, Y: f[::-1]}, F, G)
    beta = Transformation({X: f[::-1], Y: f}, G, F)
    gamma = Transformation(lambda z: f if z == X else f[::-1], F, G)
    idF, idG = Transformation.id(F), Transformation.id(G)
    assert idF == Transformation.id(F)
    for delta in (alpha, gamma):
        assert idF >> delta == delta == delta >> idG
    assert alpha >> beta == alpha >> beta
    assert (alpha >> beta).components == {X: f >> f[::-1], Y: f[::-1] >> f}
    assert (alpha >> beta) >> alpha == alpha >> (beta >> alpha)
    assert gamma >> beta != gamma >> beta


def test_Transformation_eq():
    X, Y = map(Ob, "XY")
    f = Box("f", X, Y)
    F, G = Functor.id(), Functor({X: Y, Y: X}, {})
    assert Transformation({X: f, Y: f[::-1]}, F, G)\
        == Transformation({X: f, Y: f[::-1]}, F, G)
    assert Transformation({X: f, Y: f[::-1]}, F, G) != F


def test_Transformation_repr():
    F = Functor.id()
    assert "Transformation" in repr(Transformation.id(F))


def test_Transformation_errors():
    X, Y = map(Ob, "XY")
    F = Functor.id()
    H = Functor({X: Y, Y: X}, {})
    # Vertical composition requires self.cod == other.dom.
    with raises(AxiomError):
        Transformation.id(F) >> Transformation.id(H)
    # then only composes with another Transformation.
    with raises(TypeError):
        Transformation.id(F) >> F
    # A component must be an arrow from dom(x) to cod(x).
    f = Box("f", X, Y)
    with raises(AxiomError):
        Transformation({X: f, Y: f[::-1]}, F, F)(X)


def test_total_ordering():
    X, Y, Z = map(Ob, "XYZ")
    assert sorted([Z, Y, X]) == [X, Y, Z]
    f, g = Box("f", X, Y), Box("g", Y, Z)
    assert f < g


def test_Bubble():
    f = Box("f", Ob("X"), Ob("Y"))
    assert repr((f).bubble())\
        == "cat.Box('', cat.Ob('X'), cat.Ob('Y'), "\
        "args=(cat.Box('f', cat.Ob('X'), cat.Ob('Y')),))"
    assert str(f.bubble()) == "(f).bubble()"
    named = f.bubble(name="N", method="m")
    assert repr(named) == "cat.Box('N', cat.Ob('X'), cat.Ob('Y'), "\
        "args=(cat.Box('f', cat.Ob('X'), cat.Ob('Y')),), method='m')"
    assert eval(repr(named), {"cat": __import__("discopy").cat}) == named
    assert Functor.id()(f.bubble(name="N")) == f.bubble(name="N")
    image = Functor.id()(f.bubble(data=42, is_dagger=True))
    assert (image.data, image.is_dagger) == (42, True)
    empty = Bubble(dom=Ob("X"), cod=Ob("Y"))
    assert Functor.id()(empty) == empty


def test_Bubble_str():
    X, Y = map(Ob, "XY")
    f = Box("f", X, Y)
    shapes = (f.bubble(name="N"), f.bubble(method="m"),
              f.bubble(dom=Y, cod=X, name="N", method="m"),
              f.bubble(data=1), f.bubble(name="N", data=[1, 2]))
    for bubble in shapes + tuple(shape.dagger() for shape in shapes):
        assert eval(str(bubble)) == bubble


def test_Box_call():
    f = Box("f", Ob("X"), Ob("Y"))
    with raises(TypeError):
        f(42)


def test_from_tree():
    f = Box("f", Ob("X"), Ob("Y"), data=[42, {0: 1}])
    d = (f >> f[::-1].bubble()) + Id(Ob("X"))
    assert from_tree(d.to_tree()) == d


def test_sum_lambdify():
    pytest.importorskip("sympy")
    from sympy.abc import phi
    f = Box("f", Ob("X"), Ob("Y"), data=[phi])
    g = Box("g", Ob("X"), Ob("Y"), data=[phi])

    assert (f + g).free_symbols == {phi}
    assert (f + g).lambdify(phi)(1) == f.lambdify(phi)(1) + g.lambdify(phi)(1)

    empty_sum = Sum((), Ob("X"), Ob("Y"))
    assert empty_sum.lambdify(phi)(123) == empty_sum

    assert empty_sum.subs(phi, 0) == empty_sum


def test_Bubble_subs_lambdify():
    pytest.importorskip("sympy")
    from sympy.abc import phi, psi
    f = Box("f", Ob("X"), Ob("X"), data=phi)
    bubble = Bubble(f, f, name="b", method="m", data=phi)
    expected = Bubble(f.subs(phi, 1), f.subs(phi, 1),
                      name="b", method="m", data=1)
    assert bubble.subs(phi, 1) == bubble.lambdify(phi)(1) == expected
    assert bubble.subs(phi, 1).data == bubble.lambdify(phi)(1).data == 1
    assert bubble.subs(psi, 1) == bubble.lambdify(psi)(1) == bubble


def test_subs_forms_and_data():
    pytest.importorskip("sympy")
    import numpy as np
    from sympy.abc import phi, psi
    X, Y = map(Ob, "XY")
    f = Box("f", X, Y, data=phi + psi)
    expected = Box("f", X, Y, data=3)
    assert f.subs(phi, 1).data == f.subs([(phi, 1)]).data\
        == f.subs((phi, 1)).data == psi + 1
    for args in [([(phi, 1), (psi, 2)], ), ({phi: 1, psi: 2}, ),
                 ((phi, 1), (psi, 2))]:
        assert f.subs(*args) == expected
    g = Box("g", X, Y, data=["phi", {"phase": phi}])
    assert g.free_symbols == {phi}
    assert Box("h", X, Y, data="h").free_symbols == set()
    assert g.subs(phi, 1).data == g.lambdify(phi)(1).data\
        == ["phi", {"phase": 1}]
    h = Box("h", X, Y, data=np.array([[phi, 1], [psi, 2]], dtype=object))
    assert np.array_equal(h.subs(psi, 4).subs(phi, 3).data, [[3, 1], [4, 2]])
    import sympy
    for data in (h.data, sympy.Matrix(h.data), sympy.Array(h.data)):
        h = Box("h", X, Y, data=data)
        for result in (h.subs([(phi, 3), (psi, 4)]), h.lambdify(phi, psi)(3, 4)):
            assert np.array_equal(np.array(result.data), [[3, 1], [4, 2]])
    empty = Box("e", X, Y, data=np.zeros((0, 3))).subs(phi, 1).data
    assert empty.shape == (0, 3)
    lam = sympy.Symbol("lambda")
    for data in (sympy.sin(phi) + sympy.sin(psi), phi + lam):
        assert Box("p", X, Y, data=data).subs(phi, 1).data == data.subs(phi, 1)
    from discopy.utils import rsubs
    data = [sympy.sin(phi) + psi, phi, sympy.Matrix([[sympy.sin(phi)]])]
    assert rsubs(data, sympy.sin(phi), 0) == rsubs(data, {sympy.sin(phi): 0})\
        == [psi, phi, sympy.Matrix([[0]])]


def test_subs_key_not_a_symbol():
    sympy = pytest.importorskip("sympy")
    from sympy.abc import phi, psi
    x, sin = Ob("X"), sympy.sin(phi)
    f, g = Box("f", x, x, data=sin + psi), Box("g", x, x, data=phi + psi)
    assert f.subs(sin, 0).data == psi and g.subs(phi + psi, 0).data == 0
    assert f.subs({sin: 0, psi: 1}).data == 1
    assert (f >> g).subs(sin, 0) == f.subs(sin, 0) >> g
    bubble = Bubble(f, data=sin).subs(sin, 0)
    assert bubble == Bubble(f.subs(sin, 0), data=0) and bubble.data == 0


def test_free_symbols_of_numeric_array_read_from_dtype():
    import numpy as np

    class Opaque(np.ndarray):
        def __iter__(self):
            raise AssertionError("a numeric array was iterated")

    data = np.ones((2, 2)).view(Opaque)
    assert Box("f", Ob("X"), Ob("X"), data=data).free_symbols == set()


def test_free_symbols_follow_mutable_data():
    pytest.importorskip("sympy")
    from sympy.abc import psi
    f = Box("f", Ob("X"), Ob("X"), data=[0])
    assert f.free_symbols == set()
    f.data.append(psi)
    assert f.free_symbols == {psi}
    assert f.subs(psi, 1).data == f.lambdify(psi)(1).data == [0, 1]


def test_Sum():
    X, Y, Z = map(Ob, "XYZ")
    f = Box("f", X, Y)
    g = Box("g", Y, Z)
    with raises(ValueError):
        Sum(())
    with raises(AxiomError):
        Sum((), X, Y) + Sum((), Y, Z)
    with raises(AxiomError):
        Sum((f, ), Y, Z)
    with raises(AxiomError):
        Sum((f, g))
    assert hash(Sum((), X, Y)) == hash(Sum((), X, Y))
    assert repr(Sum((), X, Y))\
        == "cat.Sum(terms=(), dom=cat.Ob('X'), cod=cat.Ob('Y'))"
    lazy = Sum((f, f))
    assert "name" not in vars(lazy) and lazy.name == repr(lazy)\
        == f"cat.Sum(terms=({f!r}, {f!r}))"
    assert list(Sum((f, f), X, Y)) == [Sum((f, f), X, Y)]
    assert len(Sum((), X, Y)) == 1
    assert Sum((), X, X).then(f, g) == Sum((), X, Z)
    assert Sum((), X, Y).dagger() == Sum((), Y, X)
    h = Box("h", Z, X)
    with raises(AxiomError):
        Sum((), X, Y) >> h
    with raises(AxiomError):
        h >> Sum((), Y, Z)


def test_Sum_terms_is_a_tuple():
    X, Y = map(Ob, "XY")
    f, g = Box("f", X, Y), Box("g", X, Y)
    assert Sum([f, g]) == Sum(iter([f, g])) == Sum((f, g)) == f + g
    assert hash(Sum([], X, Y)) == hash(Sum((), X, Y))


def test_Functor_then_unit():
    """ An identity is dropped on either side of a composite (#142). """
    X, Y = map(Ob, "XY")
    F, G = Functor({X: Y, Y: X}, {}), Functor(lambda x: x, lambda f: f[::-1])
    for H in (F, G):
        assert Functor.id() >> H == H == H >> Functor.id()
    assert Functor.id() == Functor.id() >> Functor.id()
    assert G >> G != G >> G
    alpha, beta = (Transformation.id(Functor.id()) for _ in range(2))
    assert (alpha >> beta)(X) == Arrow.id(X)

    class Strict:
        """ A map whose equality assumes its own type. """
        key = 0

        def __call__(self, x):
            return x

        def __eq__(self, other):
            return self.key == other.key

    H = Functor(Strict(), Strict())
    assert (H >> F)(X) == F(X) == (F >> H)(X)


def test_Functor_then_applies_the_first_functor():
    X, Y = map(Ob, "XY")
    f = Box("f", X, Y)
    G = Functor({X: X, Y: Y}, {f: f})
    for F in (Functor({X: "Y", Y: "X"}, {f: (f[::-1], )}),
              Functor(lambda ob: ob.name, lambda box: (box, ))):
        assert (F >> G)(X) == G(F(X)) and (F >> G)(f) == G(F(f))


def test_Bubble_no_common_boundary():
    X, Y = map(Ob, "XY")
    f, g = Box("f", X, X), Box("g", Y, X)
    with raises(ValueError, match="needs a dom given"):
        Bubble(f, g)
    with raises(ValueError, match="needs a cod given"):
        Bubble(f, g[::-1], dom=X)
    assert Bubble(f, g, dom=X).cod == X
    with raises(ValueError, match=r"they have \[\]"):
        Bubble()


ABSTRACT = ("Timed", "Structural", "ControlledRotation", "BinaryTerm", "Parametrized",
            "Inference", "SpiderStep")
INAPPLICABLE = {
    "lambek.pregroup.{Feedback,Feedforward,Head,Tail,FollowedBy,Wait}":
        "a pregroup type has no delay, no head and no tail",
    "{lambek.pregroup,peirce.beta,peirce.gamma,peirce.temporal,tensor}"
    ".{Pack,Unpack} "
    "quantum.{circuit,zx}.{Pack,Unpack}":
        "its types have no products, which hypergraph gets from closed",
    "peirce.{beta,gamma,temporal}.{Head,FollowedBy}":
        "a head is a hypergraph.HeadOb, not a wire of a beta graph",
    "peirce.alpha.Layer": "an alpha graph has no type of its own",
    "peirce.temporal.Loop": "a loop is one of its subclasses, its mode",
    "peirce.{gamma,temporal}.Modality":
        "a modality is one of its subclasses, its mode",
    "{tensor,peirce.beta}.Trace":
        "its trace is made of cups and caps, see pivotal.Diagram.dual_trace",
    "quantum.{circuit,zx}.{Cup,Cap}":
        "a circuit or a zx diagram makes its cups and caps of other boxes",
}
"""
The classes of box a level builds for a structure its objects do not have,
each with the reason: the level inherits the structure from a level above,
whose generators cannot be built from its objects.
"""


@cache
def box_classes():
    """
    Every class of box that the package defines, see #169, but for those of
    :mod:`discopy.photonic`, vendored with constructors of its own.
    """
    import importlib
    import pkgutil
    import discopy
    classes = {}
    for info in pkgutil.walk_packages(discopy.__path__, "discopy."):
        if info.name.startswith("discopy.photonic"):
            continue
        try:
            module = importlib.import_module(info.name)
        except ImportError:  # it needs an extra, see test/plugin.py
            continue
        for value in vars(module).values():
            if isinstance(value, type) and issubclass(value, Box)\
                    and value.__module__ == info.name:
                classes[value] = None
    return list(classes)


EXAMPLES = {  # a box of each constructor, from a class c, types x, y, data v
    "cat.Box": 'c("f", x, y, data=v, is_dagger=True)',
    "{cat,copydiscard}.Sum": "c((box(c, x, y, v), ))",
    "monoidal.Box": 'c("f", x, y, data=v)',
    "cat.FunctorBox": 'c(sys.modules["discopy.cat"].Functor({x: y}, {}, '
    'dom=c.ar, cod=c.ar), box(c, x, x, v), name="F")',
    "peirce.alpha.{Diagram,Assertion,Denial}.Box": 'c("f", data=v)',
    "peirce.beta.{Diagram,Assertion,Denial}.Box":
    'c("f", x, y, data=v, is_deterministic=True)',
    "peirce.alpha.{Diagram,Assertion,Denial}.Cut": 'c(c.ar.other.Box("f", data=v), name="b")',
    "peirce.beta.{Diagram,Assertion,Denial}.Cut":
    'c(c.ar.other.Box("f", t := c.ar.other.ob("x"), t, data=v), name="b")',
    "peirce.gamma.{Believe,Desire,Necessary,Possible,Tell,Should,May,Request,Ask} "
    "peirce.temporal.{Next,Necessary,Possible}": 'c((A := c.ar.Assertion).Box('
    '"f", A.ob("x"), A.ob("y"), data=v), data=v)',
    "peirce.temporal.{Least,Greatest}":
    'c(lambda Z: A.Box("f", A.ob("x"), A.ob("y"), data=v), '
    '(A := c.ar.Assertion).ob("x"), A.ob("y"), data=v)',
    "peirce.temporal.Variable":
    'c("f", (A := c.ar.Assertion).ob("x"), A.ob("y"), nesting=1, data=v)',
    "peirce.temporal.Occurrence": '(A := c.ar.Assertion).Occurrence('
    '"f", A.ob("x"), A.ob("y"), data=v)',
    "monoidal.Layer":
    'c(x, sys.modules[c.__module__].Box("f", x, y, data=v), y)',
    "braided.Braid {balanced,ribbon}.DualRailBraid ribbon.DualRailC{u,a}p":
    "c(x, y, is_dagger=True)",
    "balanced.{Twist,DualRailTwist}": "c(x, is_dagger=True)",
    "symmetric.Swap": "c(x, y)",
    "symmetric.Permutation": "c(x @ y @ x, [2, 0, 1])",
    "braided.BraidWord": "c(x @ y @ x, [1, -2])",
    "pivotal.TemperleyLieb": "c(x @ x.r @ y, y, [(0, 1), (2, 3)])",
    "compact.Brauer": "c(x @ x.r @ y, y, [(0, 1), (2, 3)])",
    "ribbon.Tangle": "c(c.ar.Braid(x, y))",
    "feedback.monoidal.Box": 'c("f", x, y, data=v).delay()',
    "feedback.cat.Box": 'c("f", x, y, data=v).delay()',
    "traced{.monoidal,.spacial,.balanced,.symmetric,.copydiscard,.comarkov,"
    ".biproduct,.closed.monoidal,.closed.balanced,.closed.symmetric,"
    ".closed.copydiscard}.Box": 'c("f", x, y, data=v)',
    "feedback.monoidal.Feedback": "c(box(c, x @ y.delay(), x @ y, v))",
    "feedback.monoidal.Feedforward": "c(box(c, x @ y, x @ y.delay(), v))",
    "feedback.monoidal.Trace": "c(box(c, y @ x, y @ x, v), left=True)",
    "dataflow.{symmetric,copydiscard}.{Head,Tail}": "c(box(c, x, y, v), 1)",
    "dataflow.{symmetric,copydiscard}.FollowedBy": "c(x, True, 1)",
    "feedback.monoidal.Wait feedback.cat.Wait": "c(x)",
    "{copydiscard,markov}.Box": 'c("f", x, y, data=v, is_deterministic=False)',
    "cartesian.Box": 'c("f", x, y, data=v)',
    "interaction.Agent": 'c("f", x @ y, x, data=v)',
    "interaction.Feedback": 'c(c.ar.Box("f", y.delay(), y, data=v))',
    "interaction.Feedforward":
    'c(c.ar.Box("f", y, y.delay(), data=v))',
    "interaction.Trace": 'c(c.ar.Box("f", y, y, data=v), left=True)',
    "feedback.{copydiscard,closed}.Box":
    'c("f", x, y, data=v, is_deterministic=False).delay()',
    "{copydiscard,markov}.Copy mergenoise.Merge biproduct.{Copy,Merge}": "c(x, 3)",
    "biproduct.Matrix": "c(x @ y, y @ x @ x, [[0, 2, 1], [1, 0, 0]])",
    "{copydiscard,markov}.Discard mergenoise.Noise biproduct.{Discard,Noise} quantum.gates.{Discard,MixedState} "
    "lambek.cfg.Id": "c(x)",
    "{copydiscard,markov}.Cofunction mergenoise.Function": "c(x @ y, [1, 0, 0])",
    "rigid.Box": 'c("f", x, y, data=v).r',
    "{rigid,hypergraph}.Cup": "c(x, x.r)",
    "{rigid,hypergraph}.Cap": "c(x, x.l)",
    "pivotal.Box": 'c("f", x, y, data=v).delay().r',
    "feedback.{balanced,symmetric,comarkov}.Box": 'c("f", x, y, data=v).delay()',
    "lambek.pregroup.Box": 'c("f", x, y, data=v, is_deterministic=False).r',
    "tensor.Box": 'c("f", x, y, [v] + [0] * 5)',
    "hypergraph.Box": 'c("f", x, y, data=v, is_affine=True).r',
    "hypergraph.Spider": "c(1, 2, x, data=v)",
    "hypergraph.Cospan": "c(x @ y, [0, 0, 1], [1])",
    "linear.{cat,monoidal}.Bang": "c(box(c, x, y, v))",
    "linear.cat.{Dereliction,Digging} "
    "linear.monoidal.{Dereliction,Digging,Contraction,Weakening}": "c(x)",
    "linear.monoidal.Exchange": "c(x, y, True)",
    "linear.monoidal.Laxator": "c(x, y)",
    "closed.monoidal.Eval": "c(x << y)",
    "closed.symmetric.Eval closed.copydiscard.Eval": "c(x << y)",
    "feedback.closed.{monoidal,balanced,symmetric,copydiscard}.Eval":
    "c(x << y, time_step=1)",
    "closed.{monoidal,symmetric,copydiscard}.Curry":
    "c(box(c, x @ y, x, v), 1, False)",
    "feedback.closed.{monoidal,balanced,symmetric,copydiscard}.Curry":
    "c(box(c, x @ y, x, v), 1, False, time_step=1)",
    "closed.copydiscard.{Pack,Unpack}": "c(x * y)",
    "feedback.closed.copydiscard.{Pack,Unpack}": "c(x * y, 1)",
    "lambek.categorial.ForwardCrossedComposition": "c(x << y, x >> y)",
    "lambek.categorial.BackwardCrossedComposition": "c(y << x, y >> x)",
    "lambek.thue.Rule": 'c(x @ y, x, "r", data=v)',
    "lambek.thue.Word": 'c("w", x @ y, y, data=v)',
    "lambek.cfg.Rule": 'c(x @ y, x, "r")',
    "lambek.cfg.Word": 'c("w", x, y)',
    "lambek.pregroup.Word": 'c("w", x @ y, data=v)',
    "{tensor,quantum.circuit,quantum.zx}.Elementwise":
    'c(box(c, x, x, [v, 0, 0, 1]), func=abs, drawing_name="B")',
    "egraph.Join": "c(box(c, x, y, v), box(c, x, y, v))",
    "quantum.circuit.Box": 'c("f", x, y, data=[v, 0, 0, 1], is_mixed=False)',
    "quantum.gates.QuantumGate": 'c("g", x, x, [v, 0, 0, 1])',
    "quantum.gates.{Ket,Bra}": "c(1, 0, time_step=1)",
    "quantum.gates.Digits": "c(1, 2, dim=3, is_dagger=True, time_step=1)",
    "quantum.gates.{Measure,Encode}": "c(2, False, True, 1)",
    "quantum.gates.{Copy,Match}": "c(1)",
    "quantum.gates.Controlled": "c(gates.Rz(v), -2)",
    "quantum.gates.ControlledRotation": "c(v, -2, 1)",
    "quantum.gates.Rotation": "c(v, 1, 1)",
    "quantum.gates.Scalar": 'c(v, "s", True, 1)',
    "quantum.gates.MixedScalar": "c(v, 1)",
    "quantum.gates.Sqrt": "c(v, False, 1)",
    "quantum.zx.{Spider,ZBox}": "c(1, 2, v)",
    "quantum.zx.Scalar": "c(v)",
    "rewrite.Layer": 'c(M.Box("f", x, y))',
    "rewrite.Step":
    'c("s", M.Box("f", x, y, data=v), M.Box("g", x, y), data=v)',
    "rewrite.{Inequation,Equation} monoidal.Equation":
    'c(M.Box("f", x, y, data=v), M.Box("g", x, y), name="law")',
    "monoidal.Interchanging":
    'c(M.Box("f", x, y, data=v), M.Box("g", y, x), True)',
    "rigid.Snaking": 'c(R.Ty("x"), left=True)',
    "rigid.{CupSliding,CapSliding}":
    'c(R.Box("f", R.Ty("x"), R.Ty("y"), data=v), is_dagger=True)',
    "peirce.alpha.DoubleCutting":
    'c(sys.modules["discopy.peirce.alpha"].Box("p"), is_dagger=True)',
    "peirce.alpha.Iterating": 'c((A := sys.modules["discopy.peirce.alpha"])'
    '.Box("p"), A.Box("q"), is_dagger=True)',
    "peirce.alpha.Erasing":
    'c(sys.modules["discopy.peirce.alpha"].Box("p"))',
    "peirce.alpha.Inserting":
    'c(sys.modules["discopy.peirce.alpha"].Box("p").negative())',
    "peirce.beta.Extending": 'c((P := sys.modules["discopy.peirce.beta"])'
    '.Spider(1, 0, P.Ty("x")), P.Box("h", P.Ty("x"), P.Ty()))',
    "peirce.beta.{Copying,Discarding}":
    'c((P := sys.modules["discopy.peirce.beta"]).Box("d", P.Ty("x"), '
    'P.Ty("y")), is_dagger=True)',
    "peirce.beta.{Iterating,Projecting}":
    'c((P := sys.modules["discopy.peirce.beta"]).Box("d", P.Ty("x"), '
    'P.Ty("y")), P.Box("e", P.Ty("x"), P.Ty("y")), is_dagger=True)',
    "braided.BraidSliding":
    'c(B.Box("f", B.Ty("x"), B.Ty("y"), data=v), B.Ty("z"))',
    "braided.DoubleBraiding": 'c(B.Ty("x"), B.Ty("y"), inverse=True)',
    "compact.Twisting": 'c((K := sys.modules["discopy.compact"]).Ty("x"), '
    'K.Ty("x").r, cap=True)',
    "symmetric.SwapSliding": 'c((S := sys.modules["discopy.symmetric"]).Box('
    '"f", S.Ty("x"), S.Ty("y"), data=v), S.Swap(S.Ty("y"), S.Ty("z")), 0)',
    "hypergraph.Fusing": 'c((F := sys.modules["discopy.hypergraph"]).Spider('
    '1, 2, F.Ty("x")), F.Spider(2, 1, F.Ty("x")), 1, is_dagger=True)',
    "hypergraph.EyePopping":
    'c(sys.modules["discopy.hypergraph"].Ty("x"), True, is_dagger=True)',
    "hypergraph.LegCrossing": 'c((F := sys.modules["discopy.hypergraph"])'
    '.Spider(2, 2, F.Ty("x")), 0, True, is_dagger=True)',
    "interaction.Interaction": 'c((N := sys.modules["discopy.interaction"])'
    '.Agent("γ", (A := N.compact.Ty("A")) @ A, A), N.Agent("ε", A[:0], A), '
    'N.combinators)',
    "rewrite.Substitution": 'c((N := sys.modules["discopy.interaction"])'
    '.Agent("γ", (A := N.compact.Ty("A")) @ A, A) >> N.Agent("ε", A[:0], A)'
    '[::-1], N.Agent("ε", A[:0], A)[::-1] @ A >> N.Agent("ε", A[:0], A)'
    '[::-1], ())',
}


def example(cls, value):
    """ The box of a class that :data:`EXAMPLES` builds, with some data. """
    from discopy import braided, monoidal, rewrite, rigid, tensor
    from discopy.peirce import alpha
    from discopy.quantum import circuit, gates
    from discopy.rigid import Nat
    from discopy.utils import factory_name
    if inspect.isabstract(cls) or cls.__name__ in ABSTRACT or any(
            factory_name(cls) in globs(key) for key in INAPPLICABLE):
        return None
    templates = {name: template for key, template in EXAMPLES.items()
                 for name in globs(key)}
    owner = next(c for c in cls.__mro__ if "__init__" in vars(c))
    base = next(c for c in cls.__mro__ if factory_name(c) in templates)
    assert issubclass(base, owner), f"{owner} needs an example"
    ob = next((
        level.ob for level in vars(sys.modules[cls.__module__]).values()
        if isinstance(level, type) and vars(level).get("ar") is level
        and getattr(level, "Layer", None) is cls), monoidal.Ty)\
        if issubclass(cls, monoidal.Layer) else monoidal.Ty\
        if issubclass(cls, (rewrite.Rewrite, rewrite.Layer)) else cls.ob
    x, y = (Nat(1), Nat(1)) if ob is Nat\
        else (tensor.Dim(2), tensor.Dim(3)) if issubclass(cls, tensor.Diagram)\
        else (ob(), ob()) if ob is alpha.Ty else (ob("x"), ob("y"))
    if issubclass(cls, circuit.Circuit):
        x, y = circuit.qubit, circuit.qubit
    return eval(templates[factory_name(base)], dict(
        c=cls, x=x, y=y, v=value, sys=sys, M=monoidal, B=braided, R=rigid,
        gates=gates, box=lambda c, x, y, v: c.ar.Box(
            "f", x, y, data=v)))


def holds(law, cls):
    """ Whether a law of #169 holds of the example of a class. """
    from discopy.utils import dumps, loads
    box = example(cls, 1)
    if law == "dagger":
        return box.dagger().dagger() == box
    if law == "rotation":
        return not hasattr(box, "rotate") or box.r.l == box == box.l.r
    if law == "rebuild":
        result, expected = box.rebuild(), box
    elif law == "subs":
        from sympy import S
        from sympy.abc import phi
        symbolic, expected = example(cls, phi), example(cls, S.One)
        for result in (symbolic.subs(phi, 1), symbolic.subs([(phi, 1)]),
                       symbolic.lambdify(phi)(1)):
            assert type(result) is type(expected) and result == expected
        return True
    else:
        tree = type(box).from_tree(box.to_tree())
        assert type(tree) is type(box) and tree == box
        result, expected = loads(dumps(box)), box
    return type(result) is type(expected) and result == expected


def globs(patterns: str) -> list[str]:
    """ The globs a pattern stands for, e.g. ``*.{Cup,Cap}``. """
    import itertools
    import re
    result = []
    for pattern in patterns.split():
        parts = re.split(r"\{([^}]*)\}", pattern)
        result += map("".join, itertools.product(*(
            part.split(",") if i % 2 else [part]
            for i, part in enumerate(parts))))
    return result


BROKEN = {
    "rebuild": {
        "{monoidal,braided,ribbon,symmetric,feedback,feedback.*,traced,"
        "traced.*,linear.*,"
        "copydiscard,mergenoise,biproduct,rigid,pivotal,compact,hypergraph}.Layer":
        "a layer keeps its *inside as boxes_or_types",
    },
    "dagger": {
        "lambek.categorial.*Composition": "a crossed composition has none",
        "*.Curry": "a curry has no dagger",
        "*.Eval": "an evaluation has no dagger, a closed category no coevaluation",
        "*.{Dereliction,Digging,Contraction,Weakening,Laxator}":
        "!L* has no rule from its codomain back to its domain",
        "{closed.copydiscard,copydiscard,markov,cartesian,lambek.abstract,peirce.beta,"
        "feedback.closed.copydiscard,traced.closed.copydiscard,"
        "feedback.copydiscard,traced.copydiscard,linear.copydiscard,"
        "dataflow.copydiscard}.{Copy,Discard,Cofunction} "
        "{mergenoise,comarkov,cocartesian,feedback.comarkov,traced.comarkov}"
        ".{Function,Merge,Noise}":
        "its category has no dagger",
        "rigid.C[ua]p": "a rigid cup or cap has none, a pivotal one has",
        "interaction.Trace": "a net traces with a cap and a cup",
        "quantum.circuit.Trace":
        "its dagger is the dual trace of its argument's, a circuit of cups "
        "and caps",
    },
    "rotation": {
        "interaction.Trace": "a net traces with a cap and a cup",
        "*.{Feedback,Feedforward} "
        "{feedback.*,traced.*,dataflow.*}.Trace "
        "{feedback.monoidal,dataflow.*,feedback.closed.*,traced.monoidal,"
        "traced.spacial,"
        "traced.balanced,traced.symmetric,traced.copydiscard,traced.comarkov,"
        "traced.biproduct,traced.closed.*}.Wait "
        "{peirce.beta,peirce.gamma,peirce.temporal}.Wait "
        "{feedback.,}{balanced,symmetric,copydiscard,comarkov}.Wait "
        "feedback.{spacial,biproduct}.Wait "
        "{pivotal,ribbon,compact,hypergraph,tensor,quantum.*}.Wait":
        "it raises for a rotation, only a pivotal trace rotates",
        "hypergraph.{Pack,Unpack}":
        "the adjoint of a product is no product, for it to pack",
        "quantum.circuit.Trace":
        "its rotation is the dual trace of its argument's, a circuit of cups "
        "and caps",
        "quantum.gates.{Measure,Encode}":
        "a boundary of bits and qubits rotates reversed, by swaps that cancel "
        "in the hypergraph, not as a circuit",
    },
    "subs": {},
    "tree": {
        "interaction.Interaction":
        "its system of rules holds Python callables, which JSON cannot hold",
        "{tensor,quantum.circuit,quantum.zx}.Elementwise":
        "its tree drops its func, which == compares",
    },
}


@pytest.mark.parametrize("law", BROKEN)
def test_every_box(law):
    """
    The conformance test of #169: every class of box rebuilds from its
    fields, and so does its dagger, its rotations, its substitutions and its
    tree, but for the breakages each law lists with their reasons.
    """
    if law == "subs":
        pytest.importorskip("sympy")
    from fnmatch import fnmatch
    from discopy.utils import factory_name
    patterns = [glob for key in BROKEN[law] for glob in globs(key)]
    unexpected, fixed = {}, []
    for cls in box_classes():
        if example(cls, 1) is None:
            continue
        name = factory_name(cls)
        try:
            failure = None if holds(law, cls) else "not equal"
        except Exception as error:  # pylint: disable=broad-except
            failure = repr(error)
        if any(fnmatch(name, glob) for glob in patterns):
            fixed += [] if failure else [name]
        elif failure:
            unexpected[name] = failure
    assert not unexpected and not fixed, (unexpected, fixed)


@pytest.mark.parametrize(
    "module", ["feedback.symmetric", "feedback.monoidal", "feedback.copydiscard",
               "hypergraph"])
def test_rebuild_strict_init(module):
    """ A box whose constructor takes only some fields gets the others set,
    as main did, see #169. """
    pytest.importorskip("sympy")
    import importlib
    from sympy.abc import phi
    m = importlib.import_module(f"discopy.{module}")

    class Gate(m.Box):
        def __init__(self, name, dom, cod, data=None, is_dagger=False):
            super().__init__(name, dom, cod, data=data, is_dagger=is_dagger)

    X, Y = m.Ty("X"), m.Ty("Y")
    gate = Gate("g", X, Y, data=phi)
    gate.time_step, gate.is_deterministic = 2, False

    def fields(box):
        return (type(box), box.name, box.dom, box.cod, box.data, box.is_dagger,
                box.time_step, getattr(box, "deterministic", False))
    assert fields(gate.dagger()) == (Gate, "g", Y, X, phi, True, 2, False)
    assert fields(gate.subs(phi, 1)) == fields(gate.lambdify(phi)(1))\
        == (Gate, "g", X, Y, 1, False, 2, False)
    assert gate.dagger().dagger() == gate


def test_rebuild_other_constructor():
    """ A constructor that does not take the fields of a box raises, as on
    main, rather than rebuild from the wrong arguments. """
    from discopy import rigid

    class Digits(rigid.Box):
        def __init__(self, *digits):
            super().__init__(f"Digits{digits}", rigid.Ty(), rigid.Ty("X"))
    with raises(TypeError):
        Digits(1).r


def test_Functor_tree():
    from discopy.utils import dumps, loads
    X, Y = map(Ob, "XY")
    f = Box("f", X, Y, data=(1, 2))
    for F in (Functor(), Functor({X: Y, Y: X}, {f: f[::-1] >> f}),
              Functor({X: X}, {f: f}, dom=Arrow, cod=Arrow),
              Functor({X: Y}, {f: {"array": (1, 2)}})):
        assert loads(dumps(F)) == F
    for ob_map, ar_map, attr in [
            (lambda x: x, {}, "ob_map"), ({}, lambda f: f, "ar_map")]:
        with raises(TypeError, match=f"its {attr} is a Python callable"):
            dumps(Functor(ob_map, ar_map))
    with raises(TypeError, match="A functor has no tree"):
        dumps(Functor.id())
    with raises(TypeError, match="requires a codomain of abc.Category"):
        Functor({}, {}, cod=int)
    with raises(TypeError, match="not JSON serialisable"):
        dumps(Functor({int: X}, {}))
    tree = Functor().to_tree()
    for name in ("int", "ndarray"):
        with raises(AttributeError, match="No class of DisCoPy"):
            Functor.from_tree(tree | {"cod": name})


def test_Equation_tree():
    from discopy.utils import dumps, loads
    X = Ob("X")
    f = Box("f", X, X)
    equation = Equation(f >> f, f, Id(X), symbols=("=", "->"))
    loaded = loads(dumps(equation))
    assert type(loaded) is type(equation) and bool(loaded) is bool(equation)
    assert (loaded.terms, loaded.symbols) == (equation.terms, ("=", "->"))
    backwards = loads(dumps(equation.dagger()))
    assert backwards.is_dagger and backwards.dagger() == equation
    with raises(TypeError, match="its up_to is a Python callable"):
        dumps(Equation(f, f >> f, up_to=len))
    with raises(TypeError, match="Expected str"):
        Equation.from_tree(Equation(f, f).to_tree() | {"symbols": [[1]]})
    with raises(TypeError, match="Expected str"):
        dumps(Equation(f, f, symbols=[1]))
    assert "name" not in equation.to_tree()
    named = Equation(f >> f, f, name="idempotence")
    assert loads(dumps(named)) == named != Equation(*named.terms)
    with raises(TypeError, match="Expected str"):
        Equation(f, f, name=1)
    with raises(TypeError, match="Expected str"):
        Equation.from_tree(named.to_tree() | {"name": 1})


def test_term_sequence():
    X, Y, Z = map(Ob, "XYZ")
    f, g, h = Box("f", X, Y), Box("g", Y, Z), Box("h", Z, X)
    term = (f >> g >> h).to_term()
    assert str(term) == "X(lambda x0: h(g(f(x0))))"
    assert term.eval() == f >> g >> h and term.dom == term.cod == X
    assert term.constants == [Constant(h), Constant(g), Constant(f)]
    assert Id(X).to_term() == X(lambda x0: x0)
    assert Id(X).to_term().eval() == Id(X)
    F = Functor({X: Y, Y: X, Z: Z}, {f: Box("g", Y, X), g: Box("f", X, Z)})
    assert (f >> g).to_term().eval(F) == F(f >> g)
    a = Variable("a", X)
    assert a.dom == X and a.category is Arrow and not a.constants
    assert Constant(f).dom == X and Constant(f)(a).dom == X


def test_term_normal_form():
    X, Y, Z = map(Ob, "XYZ")
    f, g, h = (Constant(box) for box in (
        Box("f", X, Y), Box("g", Y, Z), Box("h", Z, X)))
    a = Variable("a", X)
    sequence = X(lambda a: h(g(f(a))))
    assert sequence.normal_form() == sequence
    assert sequence.eval() == f.box >> g.box >> h.box
    closed = Y(lambda b: g(b))
    assert closed.normal_form() == closed and closed.eval() == g.box
    assert closed.expand() == closed
    assert g.expand() == Y(lambda x: g(x)) and a.expand() == a
    for term in (sequence, closed, g, a, h(g(f(a)))):
        assert TermBase.normal_form_completeness(term)
        assert TermBase.eta(term) and TermBase.reading(term)
        assert loads(dumps(term)) == term
        assert eval(repr(term), TermBase.environment()) == term


def test_term_alpha_and_substitute():
    X, Y = map(Ob, "XY")
    f, a, b = Constant(Box("f", X, Y)), Variable("a", X), Variable("b", X)
    first, second = X(lambda a: f(a)), X(lambda b: f(b))
    assert first != second and first.alpha_eq(second)
    assert AlphaEquation(first, second) and not AlphaEquation(f(a), f(b))
    assert not first.alpha_eq(f) and not f(a).alpha_eq(a)
    assert not a.alpha_eq(f(a))
    assert not X(lambda c: f(c)).alpha_eq(f(a))
    assert f(a).substitute({a: b}) == f(b) and f.substitute({a: b}) == f
    assert first.substitute({a: b}) == first
    assert Variable.fresh("a", X, f(a)) == Variable("a_", X)


def test_term_errors():
    X, Y = map(Ob, "XY")
    f, a = Constant(Box("f", X, Y)), Variable("a", X)
    with raises(ValueError, match="does not apply"):
        f(f(a))
    with raises(ValueError, match="does not apply"):
        a(a)
    with raises(ValueError, match="does not apply"):
        f(f)
    with raises(ValueError, match="free variable of f.a."):
        Kappa((Variable("b", X), ), f(a))
    with raises(ValueError, match="free variable of f"):
        Kappa((), f)
    with raises(ValueError):
        Kappa((a, ), f(a), 1)
    with raises(TypeError, match="one level above the others"):
        utils.highest(Kappa, Application)
    with raises(ValueError, match="Expected 1 variables, got 2"):
        X(lambda a, b: a)
    assert Kappa((a, ), f(a), 0) == Kappa((a, ), f(a))


@pytest.mark.parametrize("level, structure", [
    ("spacial", lambda module, x, y: module.Id(x @ y)),
    ("feedback.monoidal", lambda module, x, y: module.Id(x @ y)),
    ("braided", lambda module, x, y: module.Braid(y, x)),
    ("balanced", lambda module, x, y: module.Twist(x) @ y),
    ("comarkov", lambda module, x, y: module.Merge(x) @ y),
    ("markov", lambda module, x, y: module.Id(x @ y)),
    ("feedback.balanced", lambda module, x, y: module.Twist(x) @ y),
    ("feedback.symmetric", lambda module, x, y: module.Id(x @ y)),
    ("feedback.copydiscard", lambda module, x, y: module.Id(x @ y)),
    ("feedback.comarkov", lambda module, x, y: module.Merge(x) @ y),
    ("dataflow.symmetric", lambda module, x, y: module.Id(x @ y)),
    ("dataflow.copydiscard", lambda module, x, y: module.Id(x @ y))])
def test_terms_of_a_level(level, structure):
    import importlib
    import pickle
    from discopy import monoidal
    module = importlib.import_module(f"discopy.{level}")
    X, Y = module.Ty("X"), module.Ty("Y")
    wiring = structure(module, X, Y)
    diagram = wiring >> module.Box("f", X @ Y, X)
    term = diagram.to_term()
    assert type(term) is module.Kappa and term.category is module.Diagram
    assert module.Diagram.TermBase is module.TermBase
    assert issubclass(module.Kappa, monoidal.Kappa)
    assert term.eval() == diagram
    assert len(term.constants) == len(diagram.boxes)
    assert all(type(c) is module.Constant for c in term.constants)
    for copy in (pickle.loads(pickle.dumps(term)), loads(dumps(term))):
        assert type(copy) is module.Kappa and copy == term
    assert type(X(lambda a: a)) is module.Kappa
    assert module.Ty.TermBase is module.TermBase


@pytest.mark.parametrize("level", [
    "cat", "monoidal", "spacial", "braided", "feedback.monoidal", "balanced",
    "comarkov", "symmetric", "copydiscard", "markov", "feedback.balanced",
    "feedback.symmetric", "feedback.copydiscard", "feedback.comarkov",
    "linear.monoidal", "linear.symmetric", "dataflow.symmetric",
    "dataflow.copydiscard"])
def test_term_without_a_box_reads_back(level):
    import importlib
    from typing import Self
    from discopy.testable import inhabits
    module = importlib.import_module(f"discopy.{level}")
    x = (module.Ob if level == "cat" else module.Ty)("x")
    a = module.Variable("a", x)
    law = module.TermBase.str_transparency
    for term in (module.Kappa((a, ), a), a):
        equation = law(term)
        assert equation
        assert inhabits(equation, law.output({Self: module.TermBase}))
    read = eval(str(module.Kappa((a, ), a)), {"x": x})
    assert read == module.Kappa((a, ), a)
    assert type(read) is module.Kappa


@pytest.mark.parametrize("level, below, terms, structure", [
    ("ribbon", "balanced", "feedback.balanced", "Braid"),
    ("compact", "symmetric", "symmetric", "Swap")])
def test_terms_from_biclosed_up(level, below, terms, structure):
    import importlib
    from discopy import pivotal
    module, lower, terms = map(importlib.import_module, (
        f"discopy.{level}", f"discopy.{below}", f"discopy.{terms}"))
    X, OLD = module.Ty("X"), pivotal.Ty("X")
    assert type(X) is module.Ty is module.Diagram.ob and X != OLD
    assert isinstance(X, (pivotal.Ty, lower.Ty))
    assert isinstance(module.Ty.Nat(2), (module.Ty, lower.Nat))
    assert module.Ty.TermBase is terms.TermBase
    with pytest.raises(TypeError):
        module.Box("f", OLD @ OLD, OLD)
    box = module.Box("f", X @ X, X)
    assert type(box.dom) is module.Ty
    assert type(box.to_hypergraph().dom) is type(box.to_map().dom) is module.Ty
    diagram = getattr(module, structure)(X, X) >> box
    term = diagram.to_term()
    assert type(term) is terms.Kappa and term.category is module.Diagram
    assert term.eval() == diagram
    with pytest.raises(TypeError):
        X(lambda a: a).eval()  # a biclosed term, of no type of another level


def test_term_laws():
    from hypothesis import find
    X, Y = map(Ob, "XY")
    laws = (
        TermBase.eta, TermBase.reading, TermBase.normal_form_soundness,
        TermBase.normal_form_idempotence, TermBase.normal_form_completeness,
        TermBase.repr_transparency, TermBase.str_transparency,
        TermBase.serialisation)
    shapes = [
        [0, 0, 2, 1, 1, 1, 0, 1, 0], [0, 1, 1], [1, 0, 2, 0, 2, 1],
        [0, 0, 1, 1, 2, 1], [1, 1, 2, 2, 0, 1, 1]]
    for shape in shapes:
        term = TermBase.generate(Y, shape, [X, Y], "ab")
        assert all(law(term) for law in laws)
        renamed = TermBase.generate(Y, shape, [X, Y], "c")
        assert TermBase.alpha_renaming((term, renamed))
        assert TermBase.alpha_soundness((term, renamed))
    with raises(NotImplementedError):
        AlphaEquivalence.shapes()
    with raises(NotImplementedError):
        AlphaEquivalence.generate(Y, [], [X], "a")
    first, second, _ = find(TermBase.related(), lambda terms: True)
    assert first.alpha_eq(second)
    assert Renamed[TermBase].checked_params() == ()
    assert Canonical[TermBase].checked_params() == ()


def test_legacy_Bubble_tree():
    """ A tree dumped before #560 fused bubbles into boxes still loads. """
    from discopy import monoidal, rigid
    from discopy.utils import from_tree
    ob = {"factory": "cat.Ob", "name": "X"}
    f = {"factory": "cat.Box", "name": "f", "dom": ob, "cod": ob}
    tree = {"factory": "cat.Bubble", "arg": f, "dom": ob, "cod": ob}
    assert from_tree(tree) == Box("f", Ob("X"), Ob("X")).bubble()
    X = rigid.Ty("X")
    g = rigid.Box("g", X, X).bubble(name="b").r
    tree = g.to_tree() | {"factory": "rigid.Bubble"}
    assert from_tree(tree) == g
    h = monoidal.Box("h", monoidal.Ty("X"), monoidal.Ty("Y"))
    tree = h.bubble().to_tree() | {"factory": "monoidal.Bubble"}
    del tree["name"]
    assert from_tree(tree) == h.bubble()


def test_Functor_non_free_domain():
    from discopy import linear, copydiscard, matrix, python
    M = matrix.Matrix[int]
    F = Functor(lambda n: n @ matrix.Nat(1),
                lambda m: m @ M.id(1), dom=M, cod=M)
    assert F(matrix.Nat(2)) == matrix.Nat(3)
    assert F(M.id(2)) == M.id(3)
    assert Functor.id(M)(M.id(2)) == M.id(2)
    assert Functor.id(python.Function)(python.Ty(int)) == python.Ty(int)
    x, y = map(copydiscard.Ty, "xy")
    d = copydiscard.Box("f", x, y) >> copydiscard.Box("g", y, x)
    assert Functor.id(copydiscard.Diagram)(d) == d
    a, b, c = map(linear.cat.Ob, "abc")
    u, v = linear.cat.Box("u", a, b), linear.cat.Box("v", b, c)
    seen = []
    G = Functor(
        lambda o: o, lambda box: (seen.append(box), box)[1],
        dom=linear.cat.Arrow, cod=linear.cat.Arrow)
    assert G(u >> v) == u >> v and seen == [u, v]
    assert Functor(lambda o: o, lambda box: box, dom=Box)(Id(Ob("x")))\
        == Id(Ob("x"))
    with raises(TypeError):
        F("not a matrix")
    with raises(TypeError):
        F(Id(Ob("x")))
    from discopy import monoidal
    with raises(TypeError):
        Functor(lambda o: o, lambda box: box, dom=monoidal.Diagram)(
            Id(Ob("x")))
