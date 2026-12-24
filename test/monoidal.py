# -*- coding: utf-8 -*-

import pickle

import numpy as np

from hypothesis import find
from pytest import raises

from discopy import closed, monoidal, symmetric
from discopy.cat import *
from discopy.monoidal import *
from discopy.drawing import spiral
from discopy.utils import AxiomError, dumps, from_tree, loads


def test_Ty():
    X, Y, Z = map(Ty, "XYZ")
    assert Ty.ob is Colour and Ty.ar is Ty
    assert isinstance(X, cat.FreeCategory)
    assert Diagram.id(X).has_dagger
    assert isinstance(X, cat.Ob) and not isinstance(X, Wire)
    assert X @ Y != Y @ X
    assert X.then(Y) == X @ Y  # >> is overridden by closed exponentials.
    assert X @ Ty() == X == Ty() @ X
    assert (X @ Y) @ Z == X @ Y @ Z == X @ (Y @ Z)


def test_coloured_Ty():
    red, green, blue = map(Colour, ("red", "green", "blue"))
    x = Ty(Wire("x", red, green))
    y = Ty(Wire("y", green, blue))
    path = x @ y

    assert Ty() == Ty.id() == Ty.id(None) and Ty().dom is None
    with raises(TypeError):
        Colour()
    assert path.dom == red and path.cod == blue
    assert Ty.id(red) >> path == path == path >> Ty.id(blue)
    assert path[:0] == Ty.id(red)
    assert path[1:1] == Ty.id(green)
    assert path[len(path):] == Ty.id(blue)
    assert path[::-1].dom == blue and path[::-1].cod == red
    assert path[::-1][::-1] == path

    with raises(AxiomError):
        y @ x
    with raises(AxiomError):
        Ty(Wire("x", red, green), Wire("z", blue, red))


def test_Ty_of_a_colour_is_a_type_error():
    with raises(TypeError, match="Expected monoidal.Wire, got monoidal."
                                 "Colour instead."):
        Ty(Colour("red"))


def test_Colour_label():
    plain = Colour("cornflowerblue")
    labelled = Colour("cornflowerblue", label="Function")
    # The label names the region for the legend but is ignored for identity,
    # so regions with the same fill colour still merge.
    assert labelled.legend_label == "Function" and plain.legend_label == \
        "cornflowerblue"
    assert labelled == plain and hash(labelled) == hash(plain)
    assert from_tree(labelled.to_tree()) == labelled
    assert repr(labelled) == "monoidal.Colour('cornflowerblue', label='Function')"


def test_coloured_Ty_power_and_steps():
    red, green = map(Colour, ("red", "green"))
    loop = Ty(Wire("x", red, red))
    assert loop ** 0 == Ty.id(red)
    assert loop ** 2 == loop @ loop
    assert (loop @ loop @ loop)[::2] == loop @ loop
    with raises(AxiomError):
        Ty(Wire("y", red, green)) ** 2


def test_coloured_Ty_tree_and_legacy_tree():
    red, green = map(Colour, ("red", "green"))
    typ = Ty(Wire("x", red, green))
    assert from_tree(typ.to_tree()) == typ
    assert from_tree(Ty.id(red).to_tree()) == Ty.id(red)
    legacy = {
        "factory": "monoidal.Ty",
        "inside": [{"factory": "cat.Ob", "name": "X"}]}
    assert from_tree(legacy) == Ty("X")


def test_Diagram_rejects_boxless_layer():
    """ A layer with no box is an internal transient of :meth:`Layer.tensor`,
    never a layer of a diagram: the identity is the empty sequence. """
    X = Ty("X")
    with raises(ValueError):
        Diagram(inside=(Layer(Ty(), normalise=False), ), dom=Ty(), cod=Ty())
    with raises(ValueError):
        Diagram(inside=(Layer(X, normalise=False), ), dom=X, cod=X)
    assert Diagram.id(Ty()).inside == () == Id(X).inside[:0]
    assert Layer(X, normalise=False).boxes == []
    assert (X @ Box("f", X, X)).inside[0].boxes


def test_composition_never_emits_a_boxless_layer():
    """ ``then``, ``tensor`` and ``normal_form`` build their layers with
    ``_scan=False``, so the constructor cannot catch a boxless one: these are
    the paths that have to be checked by hand. """
    X, Y, Z = map(Ty, "XYZ")
    f, g, h = Box("f", X, Y), Box("g", Y, Z), Box("h", Z, X)
    interchanger = f @ Id(Z) >> Id(Y) @ h
    diagrams = [
        f >> g, f >> g >> h, f >> f.dagger(), (f >> g).dagger(),
        f @ g, g @ f, f @ g @ h, f.tensor(), f.tensor(g, h),
        X @ f, f @ X, Ty() @ f, f @ Ty(), Id(Ty()) @ f, f @ Id(Ty()),
        Id(X) @ f, f @ Id(Y), Id(Ty()) >> Id(Ty()),
        interchanger, interchanger.normal_form(), interchanger.foliation(),
        interchanger.interchange(0, 1),
        (f @ Id(Z) >> Id(Y) @ h).normal_form().dagger(),
    ]
    for diagram in diagrams:
        assert all(layer.boxes for layer in diagram.inside), repr(diagram)


def test_Ty_init():
    assert list(Ty("X", "Y", "Z")) == [Ty("X"), Ty("Y"), Ty("Z")]


def test_init_iterator():
    X = Ty("X")
    h = Box("h", X, X)
    assert Diagram(iter(h.inside * 2), X, X) == h >> h
    assert Ty(inside=iter(["X", "Y"])) == Ty("X", "Y")
    assert Dim(inside=iter([2, 3])) == Dim(2, 3)


def test_Ty_eq():
    assert Ty("X") != "X"


def test_Ty_repr():
    assert repr(Ty("X", "Y"))\
        == "monoidal.Ty(monoidal.Wire('X'), monoidal.Wire('Y'))"


def test_Wire_repr():
    from discopy import cat, monoidal
    env = {"cat": cat, "monoidal": monoidal}
    wires = [Wire("x"), Wire("x", Colour("red"), Colour("blue"))]
    for wire in wires + [wire.dagger() for wire in wires]:
        assert eval(repr(wire), env).to_tree() == wire.to_tree()
    assert repr(Wire("x")) == "monoidal.Wire('x')"
    assert eval("monoidal.Ty(cat.Ob('X'))", env) == Ty("X")


def test_Ty_str():
    assert str(Ty("X")) == "X"
    assert str(Ty()) == "Ty()"
    assert str(Ty("")) == 'Ty("")'
    assert str(Ty()) != str(Ty(""))
    assert str(Ty("X", "")) == 'X @ Ty("")'


def test_Ty_getitem():
    assert Ty("X", "Y", "Z")[:1] == Ty("X")


def test_Ty_generator():
    X = Ty("X")
    assert X.is_generator and X.generator == Wire("X")
    assert not (X @ X).is_generator and (X @ X).generator is None
    assert not Ty().is_generator and Ty().generator is None


def test_Ty_pow():
    assert Ty("X") ** 42 == Ty("X") ** 21 @ Ty("X") ** 21
    with raises(TypeError) as err:
        Ty("X") ** Ty("Y")


def test_pow_takes_index():
    from discopy import abc
    two = abc.Nat(2)
    assert Ty("X") ** two == Ty("X", "X") and Nat(3) ** two == Nat(6)
    assert List[int](2, 3) ** two == List[int](2, 3, 2, 3)
    for power in (2.0, "2"):
        with raises(TypeError):
            Ty("X") ** power


def test_abc_Nat_hash():
    from discopy import abc
    assert {abc.Nat(2), abc.Nat(2), abc.Nat(3)} == {abc.Nat(2), abc.Nat(3)}


def test_Nat_init():
    assert list(Nat(0)) == []
    assert all(len(Nat(n)) == n for n in range(5))


def test_Nat_is_natural():
    from discopy import abc
    for natural in (abc.Nat, Nat):
        with raises(ValueError, match="natural number, got -1"):
            natural(-1)
    with raises(TypeError):
        abc.Nat(1.5)
    assert abc.Nat(np.int64(2)) == abc.Nat(2)


def test_Dim_is_natural():
    with raises(ValueError, match="non-negative dimension, got -1"):
        Dim(2, -1)
    assert Dim(2, 0).inside == (2, 0) and Dim(0) @ Dim(1) == Dim(0)


def test_Nat_tensor():
    assert Nat(2) @ Nat(3) @ Nat(7) == Nat(12) == Nat(2).tensor(Nat(3), Nat(7))
    with raises(TypeError) as err:
        Nat(2) @ Ty("X")


def test_Nat_repr():
    assert repr((Nat(0), Nat(1))) == "(monoidal.Nat(0), monoidal.Nat(1))"


def test_Nat_hash():
    assert hash(Nat(0)) == hash(Nat(0)) != hash(Nat(1))


def test_Nat_to_tree():
    assert Nat(0).to_tree() == {"factory": "monoidal.Nat", "n": 0}
    assert Nat.from_tree(Nat(0).to_tree()) == Nat(0)


def test_Dim_to_tree():
    assert Dim(2, 3).to_tree() == {
        "factory": "monoidal.Dim", "inside": [2, 3]}
    for dim in (Dim(1), Dim(2), Dim(2, 3, 5)):
        assert from_tree(dim.to_tree()) == dim


def test_Nat_str():
    assert str(Nat(2 * 3 * 7)) == "Nat(42)"


def test_Nat_getitem():
    assert Nat(42)[2: 4] == Nat(2)
    assert all(Nat(42)[i] == Nat(1) for i in range(42))


def test_Nat_sequence_protocol():
    assert len(Nat(3)) == 3
    assert list(Nat(3)) == 3 * [Nat(1)]
    assert Nat(3)[:1] == Nat(1)


def test_Nat_identity_and_dagger():
    assert Nat(0) @ Nat(3) == Nat(3) == Nat(3) @ Nat(0)
    assert Nat.id() == Nat(0) == Nat.id(Nat(0))
    assert Nat(3)[::-1] == Nat(3)
    assert Nat(3).dagger() == Nat(3)


def test_Dim_identity_and_slicing():
    # Dim(1) is the monoidal unit, dropped on tensor.
    assert Dim(1) @ Dim(2, 3) == Dim(2, 3) == Dim(2, 3) @ Dim(1)
    assert Dim(2) @ Dim(3, 4) == Dim(2, 3, 4)
    # Slicing and indexing return Dim.
    assert Dim(2, 3, 4)[:2] == Dim(2, 3)
    assert Dim(2, 3, 4)[1] == Dim(3)
    assert Dim(2, 3, 4)[1:] == Dim(3, 4)
    # Reversing reverses the factors.
    assert Dim(2, 3, 4)[::-1] == Dim(4, 3, 2)
    # The tree of a dimension reads back, the unit included.
    assert loads(dumps(Dim(2, 3))) == Dim(2, 3)
    assert loads(dumps(Dim())) == Dim() == Dim(1)


def test_Layer_init():
    with raises(TypeError):
        Layer(1, 2, 3, 4)
    X, Y, Z = map(Ty, "XYZ")
    f, g = Box("f", X, Y), Box("g", Y, Z)
    assert Layer(X, f, Y, Z, Z).boxes_or_types == (X, f, Y @ Z @ Z)
    layer = Layer(X, f, Y, g, Z)
    assert layer.dagger() == Layer(X, f[::-1], Y, g[::-1], Z)
    assert layer.free_symbols == set()
    assert Layer(Ty(), f, Ty(), g, Ty()).boxes_or_types == (f, g)


def test_Layer_getitem():
    f = Box("f", "x", "x")
    layer = Layer(Ty(), f, Ty())
    assert layer[0] == f and layer.boxes_or_types == (f, )


def test_Layer_legacy_serialisation():
    f = Box("f", "x", "y")
    factory = Layer(f).to_tree()["factory"]
    tree = dict(
        factory=factory,
        inside=[Ty().to_tree(), f.to_tree(), Ty().to_tree()])
    assert from_tree(tree).boxes_or_types == (f, )

    legacy = Layer(f)
    legacy.boxes_or_types = (Ty(), f, Ty())
    assert legacy.name == "Ty() @ f @ Ty()"
    restored = pickle.loads(pickle.dumps(legacy))
    assert restored == Layer(f)
    assert restored.boxes_or_types == (f, )
    assert restored.name == Layer(f).name == "f"


def test_Layer_coloured_units():
    red, green = map(Colour, ("red", "green"))
    x = Ty(Wire("x", red, green))
    f = Box("f", x, x)
    layer = Layer(x[:0], f, x[len(x):])

    assert layer.boxes_or_types == (f, )
    assert x[:0] @ layer == layer == layer @ x[len(x):]
    with raises(AxiomError):
        Ty.id(green) @ layer
    with raises(AxiomError):
        layer @ Ty.id(red)
    with raises(AxiomError):
        Layer(Ty.id(green), f)


def test_Layer_has_no_identity():
    X = Ty("X")
    f = Box("f", X, X)

    with raises(ValueError):
        Layer.id()
    with raises(ValueError):
        Layer.id(X)
    with raises(ValueError):
        Layer(Ty())

    assert Ty() @ Layer(f) == Layer(f) == Layer(f) @ Ty()
    assert not [t for t in (X @ Layer(f)).boxes_or_types
                if isinstance(t, Ty) and not t]


def test_Layer_does_not_compose():
    X, Y, Z = map(Ty, "XYZ")
    f, g = Box("f", X, Y), Box("g", Y, Z)

    with raises(AxiomError, match="Compose diagrams, not layers: f >> g."):
        Layer(f) >> Layer(g)
    with raises(AxiomError, match="Compose diagrams, not layers"):
        Layer(g) << Layer(f)
    with raises(AxiomError, match="Compose diagrams, not layers"):
        Layer(f) >> (cat.Arrow.id(Y) >> Layer(g))
    with raises(AxiomError, match="Compose diagrams, not layers"):
        cat.Arrow.id(X) >> Layer(f) >> Layer(g)
    with raises(AxiomError, match="Compose diagrams, not layers"):
        Layer(g) << (cat.Arrow.id(X) >> Layer(f))
    with raises(TypeError):
        Layer(f) >> 1
    with raises(TypeError):
        Layer(f) >> g
    assert cat.Box("h", X, X) >> Layer(f) == cat.Arrow(
        (cat.Box("h", X, X), Layer(f)), X, Y)
    assert Diagram((Layer(f), Layer(g)), X, Z) == f >> g
    assert (Layer(f) >> cat.Arrow.id(Y)) == cat.Arrow.id(X) >> Layer(f)
    assert Layer(f).then().inside == (Layer(f), )


def test_Layer_unit():
    X = Ty("X")
    f = Box("f", X, X)
    red, green = map(Colour, ("red", "green"))
    coloured = Ty(Wire("w", red, green))
    layer = Layer(coloured[:0], Box("c", coloured, coloured), coloured[1:])

    assert Layer.unit() == Ty() == Ty.unit()
    assert Layer.unit() @ Layer(f) == Layer(f) == Layer(f) @ Layer.unit()
    assert Layer.unit(red) @ layer == layer == layer @ Layer.unit(green)
    with raises(AxiomError):
        Layer.unit(green) @ layer
    with raises(ValueError):
        Layer()


def test_Layer_tensor():
    X, Y, Z = map(Ty, "XYZ")
    f, g = Box("f", X, Y), Box("g", Y, Z)
    left, right = Layer(f, Y), Layer(Z, g)

    assert (left @ right).boxes_or_types == (f, Y @ Z, g)
    assert left.tensor(right) == left @ right
    assert Layer(f).tensor(Y) == Layer(f) @ Y == Layer(f, Y)
    assert len((left @ right).boxes_or_types)\
        == len(left.boxes_or_types) + len(right.boxes_or_types) - 1
    assert (Layer(f) @ Layer(g)).boxes_or_types == (f, g)
    assert (Layer(X, f) @ Layer(g) @ Layer(g, Y)).boxes_or_types\
        == (X, f, g, g, Y)
    assert Layer(X, f) @ g == Layer(X, f, g)
    assert X @ Layer(f) == Layer(X, f)
    red, green = map(Colour, ("red", "green"))
    coloured = Box("c", Ty(Wire("w", red, green)), Ty(Wire("w", red, green)))
    with raises(AxiomError):
        Layer(coloured) @ Layer(coloured)
    assert Layer.normalise((Ty(), X, f, Y, Z)) == (X, f, Y @ Z)


def test_Diagram_init():
    with raises(TypeError) as err:
        Diagram((), 1, Ty("X"))
    with raises(TypeError) as err:
        Diagram((), Ty("X"), 1)
    with raises(TypeError) as err:
        Diagram((1, ), Ty("X"), Ty("X"))


def test_Diagram_eq():
    assert Diagram((), Ty("X"), Ty("X")) != Ty("X")
    assert Diagram((), Ty("X"), Ty("X")) == Id(Ty("X"))


def whiskered(layers):
    """ Each layer of one box, as the whiskered box. """
    for layer in layers:
        (box, offset), = layer.boxes_and_offsets
        yield layer.dom[:offset] @ box @ layer.dom[offset + len(box.dom):]


def test_Diagram_iter():
    X, Y = map(Ty, "XY")
    f0, f1 = Box("f0", X, Y), Box("f1", Y, Y)
    g0 = Box("g", Y @ Y, X)
    g1 = g0.dagger()
    d = (f0 >> f1) @ Id(Y @ X) >> g0 @ g1 >> f0 @ g0
    assert Id(X @ Y @ X).then(*whiskered(d)) == d


def test_Diagram_getitem():
    X, Y = map(Ty, "XY")
    f0, f1, g = Box("f0", X, Y), Box("f1", Y, Y), Box("g", Y @ Y, X)
    diagram = f0 @ Id(Y @ X)\
        >> f1 @ Id(Y @ X)\
        >> g @ Id(X)\
        >> Id(X) @ g.dagger()\
        >> f0 @ Id(Y @ Y)\
        >> Id(Y) @ g
    assert diagram[:] == diagram
    assert diagram[::-1] == diagram.dagger()
    with raises(TypeError):
        diagram["Alice"]
    layers = list(whiskered(diagram.inside))
    for depth, layer in enumerate(layers):
        assert diagram[depth] == layer
        assert diagram[-depth] == layers[-depth]
        assert diagram[depth:depth] == Id(layer.dom)
        assert diagram[depth:] == Id(layer.dom).then(*layers[depth:])
        assert diagram[:depth] == Id(diagram.dom).then(*layers[:depth])
        assert diagram[depth: depth + 2]\
            == Id(layer.dom).then(*layers[depth: depth + 2])


def test_Diagram_offsets():
    assert Diagram((), Ty("X"), Ty("X")).offsets == []
    X = Ty("X")
    f, g = Box("f", X, X @ X), Box("g", X, X)
    layer = Layer(Ty(), f, Ty(), g, Ty())
    diagram = Diagram((layer,), layer.dom, layer.cod)
    assert layer.boxes_and_offsets == [(f, 0), (g, 2)]
    assert diagram.offsets == [0, 2]


def test_Diagram_hash():
    assert {Id(Ty("X")): 42}[Id(Ty("X"))] == 42


def test_Diagram_str():
    X, Y, Z, W = map(Ty, "XYZW")
    assert str(Diagram((), X, X)) == "Id(X)"
    f0, f1 = Box("f0", X, Y), Box("f1", Z, W)
    assert str(Diagram((Layer(f0), ), X, Y)) == "f0"
    assert str(f0 @ Id(Z) >> Id(Y) @ f1) == "f0 @ Z >> Y @ f1"
    assert str(f0 @ Id(Z) >> Id(Y) @ f1) == "f0 @ Z >> Y @ f1"


def test_Diagram_matmul():
    assert Id(Ty("X")) @ Id(Ty("Y")) == Id(Ty("X", "Y"))
    assert Id(Ty("X")) @ Id(Ty("Y")) == Id(Ty("X")).tensor(Id(Ty("Y")))


def test_Diagram_interchange():
    X, Y = map(Ty, "XY")
    f = Box("f", X, Y)
    d = f @ f.dagger()
    # The preconditions come first, in order: the indices then the layers.
    folded = (d >> d.dagger()).foliation()
    with raises(IndexError):
        folded.interchange(0, 2)
    for i, j in [(0, 1), (0, 0)]:
        with raises(NotImplementedError):
            folded.interchange(i, j)
    # Interchanging needs one box per layer, not three components: a layer with
    # plumbing on one side only holds two, and still interchanges.
    assert [len(layer.boxes_or_types) for layer in d.inside] == [2, 2]
    assert [len(layer.boxes) for layer in d.inside] == [1, 1]
    assert d.interchange(0, 0) == f @ Id(Y) >> Id(Y) @ f.dagger()
    assert d.interchange(0, 1) == Id(X) @ f.dagger() >> f @ Id(X)
    assert (d >> d.dagger()).interchange(0, 2) ==\
        Id(X) @ f.dagger() >> Id(X) @ f >> f @ Id(Y) >> f.dagger() @ Id(Y)
    cup, cap = Box("cup", X @ X, Ty()), Box("cap", Ty(), X @ X)
    assert (cup >> cap).interchange(0, 1) == cap @ Id(X @ X) >> Id(X @ X) @ cup
    assert (cup >> cap).interchange(0, 1, left=True) ==\
        Id(X @ X) @ cap >> cup @ Id(X @ X)
    f0, f1 = Box("f0", X, Y), Box("f1", Y, X)
    d = f0 @ Id(Y) >> f1 @ f1 >> Id(X) @ f0
    with raises(IndexError):
        d.interchange(42, 43)
    with raises(AxiomError) as err:
        d.interchange(0, 2)
    assert str(err.value) == messages.INTERCHANGER_ERROR.format(f0, f1)
    assert d.interchange(2, 0) == Id(X) @ f1 >> f0 @ Id(X) >> f1 @ f0


def test_Diagram_size():
    x, y, z = map(Wire, "xyz")
    f, g = Box("f", x, y), Box("g", y, z)
    assert Id(x).size == 0
    assert f.size == 1
    assert (f >> g).size == 2
    assert (f >> g).bubble().size == 3

    A, B, C, D = map(Ty, "ABCD")
    diagram = (
        Box("f", A, B) @ Box("g", C, D)).foliation()
    assert len(diagram) == 1 and diagram.size == 2


def test_Diagram_width():
    X = Ty("X")
    f = Box("f", X, X @ X)
    assert Id().width == 0 and Id(X @ X).width == 2
    assert f.width == (f >> f.dagger()).width == 2


def test_Bubble_dagger():
    """
    Bubbling and daggering do not commute, see #467: a tensor bubble counts
    `is_dagger` in its array, so a bubble equal to the bubble of a dagger
    would be sent to an unequal image and a functor would not be well
    defined on bubbles.
    """
    X, Y = map(Ty, "XY")
    f = Box("f", X, Y)
    assert f.bubble().dagger() != f.dagger().bubble()
    assert f.bubble().dagger().dagger() == f.bubble()


def test_Bubble_every_level():
    from discopy import (
        spacial, feedback, braided, balanced, symmetric, copydiscard, markov,
        comarkov, closed, rigid, pivotal, ribbon, compact, hypergraph)
    from discopy.lambek import pregroup, categorial, abstract
    for module in (
            spacial, feedback.monoidal, braided, balanced, symmetric, copydiscard,
            markov, comarkov, closed.monoidal, closed.symmetric, closed.copydiscard,
            rigid, pivotal, ribbon, compact, hypergraph, pregroup, categorial,
            abstract):
        X, Y = module.Ty("X"), module.Ty("Y")
        bubble = module.Box("f", X, Y).bubble(name="N")
        assert type(bubble) is module.Box and bubble.args, module
        diagram = bubble >> module.Box("h", Y, Y)
        assert isinstance(diagram, module.Diagram) and diagram.cod == Y
        assert module.Functor.id(module.Diagram)(diagram) == diagram
        assert loads(dumps(diagram)) == diagram


def test_Bubble_data():
    f = Box("f", Ty("X"), Ty("Y"))
    bubble = f.bubble(data=42, is_dagger=True)
    for b in (bubble, from_tree(bubble.to_tree()), loads(dumps(bubble))):
        assert b == bubble and (b.data, b.is_dagger) == (42, True)
    assert (bubble.dagger().data, bubble.dagger().is_dagger) == (42, False)
    named = f.bubble(name="b", method="frame")
    for b in (from_tree(named.to_tree()), loads(dumps(named))):
        assert b == named and (b.name, b.method) == ("b", "frame")
    assert "method" not in bubble.to_tree() and not bubble.to_tree()["name"]
    from discopy import monoidal
    assert (eval(repr(bubble)).data, eval(repr(bubble)).is_dagger) == (42, True)


def test_Bubble_identity_Functor():
    f = Box("f", Ty("X"), Ty("Y"))
    bubble = f.bubble(name="N", drawing_name="L", draw_as_frame=True,
                      data=42, is_dagger=True)
    image = Functor.id(Diagram)(bubble)
    assert image == bubble and (image.drawing_name, image.draw_as_frame)\
        == ("L", True) and (image.data, image.is_dagger) == (42, True)


def test_Box_globularity():
    red, green, blue = map(Colour, ("red", "green", "blue"))
    x, y = Ty(Wire("x", red, green)), Ty(Wire("y", red, green))
    assert Box("f", x, y)[::-1][::-1] == Box("f", x, y)
    with raises(AxiomError):
        Box("f", x, Ty(Wire("z", red, blue)))


def test_Diagram_substitute():
    X = Ty("X")
    f, g, h = Box("f", X @ X @ X, X @ X), Box("g", X, X), Box("h", X @ X, X)
    inside, outside = f >> g @ g, f @ X >> X @ h
    index_of_the_box = 0
    result = outside.substitute(index_of_the_box, inside)
    assert result == inside @ X >> X @ h
    assert (f @ h).foliation().substitute(0, inside)\
        == inside @ X @ X >> X @ X @ h


def test_Diagram_normalize():
    X, Y = map(Ty, "XY")
    f0, f1 = Box("f0", X, Y), Box("f1", Y, X)
    assert list((f0 >> f1).normalize()) == []


def test_Diagram_normal_form():
    assert Id(Ty()).normal_form() == Id(Ty())
    assert Id(Ty("X", "Y")).normal_form() == Id(Ty("X", "Y"))
    s0, s1 = Box("s0", Ty(), Ty()), Box("s1", Ty(), Ty())
    with raises(NotImplementedError) as err:
        (s0 >> s1).normal_form()
    assert str(err.value) == messages.NOT_CONNECTED.format(s0 >> s1)
    X, Y = map(Ty, "XY")
    f0, f1 = Box("f0", X, Y), Box("f1", Y, X)
    assert f0.normal_form() == f0
    assert (f0 >> f1).normal_form() == f0 >> f1
    assert (Id(X) @ f1 >> f0 @ Id(X)).normal_form() == f0 @ f1
    assert (f0 @ f1).normal_form(left=True) == Id(X) @ f1 >> f0 @ Id(X)


def test_locations():
    X = Ty("X")
    io, mem = (Box(n, X, X, locations={n}) for n in ("io", "mem"))
    both, pure = Box("both", X, X, locations={"io", "mem"}), Box("a", X, X)
    assert pure.is_central and not (pure @ io).is_central
    assert InterchangeEquation(io @ X >> X @ mem, X @ mem >> io @ X)
    assert not InterchangeEquation(io @ X >> X @ both, X @ both >> io @ X)
    with raises(AxiomError):
        (io @ X >> X @ both).interchange(0, 1)
    assert (X @ both >> io @ X).foliation() == X @ both >> io @ X
    assert (io @ X >> X @ both).foliation() == io @ X >> X @ both
    assert len((io @ X >> X @ mem).foliation()) == 1
    diagram = (X @ X @ io >> both @ X @ X >> X @ pure @ X
               >> X @ mem @ X >> io @ X @ X)
    orbit = InterchangeEquation.orbit(diagram)
    assert len(orbit) > 4
    for left in (False, True):
        forms = {other.normal_form(left=left) for other in orbit}
        assert len(forms) == 1 and forms.pop() in orbit
    assert from_tree(both.to_tree()) == both != Box("both", X, X)
    from_generator = Box("f", X, X, locations=iter(["io"]))
    assert from_tree(from_generator.to_tree()) == io.rebuild(name="f")
    assert both.dagger().locations == both.locations
    with raises(TypeError):
        from_tree(io.to_tree() | {"locations": "io"})
    assert hash(both) == hash(Box("both", X, X, locations=["mem", "io"]))
    assert eval(repr(both), vars(monoidal) | {"monoidal": monoidal}) == both
    assert loads(dumps(diagram)) == diagram
    assert pickle.loads(pickle.dumps(diagram)) == diagram
    first, then = io @ X >> X @ both, X @ both >> io @ X
    assert first.to_hypergraph() != then.to_hypergraph()
    assert first.to_map() != then.to_map()
    assert (io @ X >> X @ pure).to_hypergraph()\
        == (X @ pure >> io @ X).to_hypergraph()
    assert diagram.to_hypergraph().to_diagram().to_hypergraph()\
        == diagram.to_hypergraph()
    assert Diagram.disjoint_interchange(pure, io)
    assert Diagram.disjoint_interchange(io, mem)
    assert Diagram.disjoint_interchange(io, both)
    scalar = Box("s", Ty(), Ty(), locations={"io"})
    assert Diagram.disjoint_interchange(scalar, scalar)
    from discopy import symmetric
    with raises(NotImplementedError):
        symmetric.Diagram.strategy(locations=True)


def test_bubble_locations():
    X = Ty("X")
    io, mem, pure = Box("io", X, X, locations={"io"}),\
        Box("mem", X, X, locations={"mem"}), Box("pure", X, X)
    with raises(AxiomError):
        (io.bubble() @ io.bubble()).interchange(0, 1)
    assert (io.bubble() @ mem.bubble()).interchange(0, 1)
    bubble = io.bubble(locations={"mem"})
    assert bubble.locations == {"io", "mem"} and not io.bubble().is_central
    assert from_tree(bubble.to_tree()) == bubble != io.bubble()
    assert bubble.to_tree()["locations"] == ["mem"]
    assert eval(repr(bubble), {"monoidal": monoidal}) == bubble
    assert bubble.rebuild(args=(pure, )).locations == {"mem"}
    F = Functor(lambda x: x, {io: pure})
    assert F(io.bubble()).is_central and F(bubble).locations == {"mem"}
    assert (io + pure).locations == {"io"} and (pure + pure).is_central


def test_Diagram_normal_form_foliated():
    X, Y = map(Ty, "XY")
    f, g = Box("f", X, Y), Box("g", Y, X)
    diagram = f @ g >> g @ f
    assert diagram.foliation().normal_form() == diagram.normal_form()
    assert diagram.foliation().normal_form(left=True)\
        == diagram.normal_form(left=True)


def test_normalize_reads_each_layer_once_per_sweep(monkeypatch):
    X = Ty("X")
    diagram = Id(X).then(*(10 * [Box("f", X, X)]))
    reads, boxes_and_offsets = [], Layer.boxes_and_offsets.fget
    monkeypatch.setattr(Layer, "boxes_and_offsets", property(
        lambda layer: reads.append(layer) or boxes_and_offsets(layer)))
    assert diagram.normal_form() == diagram and len(reads) == len(diagram)


def test_merge_layers_tries_each_pair_of_layers_once(monkeypatch):
    X, n = Ty("X"), 4
    fs = Id(X).then(*(Box(f"f{i}", X, X) for i in range(n)))
    gs = Id(Ty()).tensor(*(Box(f"g{i}", X, X) for i in range(n)))
    diagram = fs @ X ** n >> X @ gs
    pairs, merge = [], Layer.merge
    monkeypatch.setattr(
        Layer, "merge", lambda layer, other, *args: pairs.append(
            (layer, other)) or merge(layer, other, *args))
    assert len(diagram.merge_layers()) == n
    assert len(set(pairs)) == len(pairs)


def test_sum_foliates():
    X = Ty("X")
    f, g = Box("f", X, X), Box("g", X, X)
    assert (f + g).foliation() == (f + g).merge_layers() == f + g


def test_AxiomError():
    inside = (Layer(Box("f", Ty("X"), Ty("Y"))), )
    with raises(AxiomError) as err:
        Diagram(inside, Ty("X"), Ty("X"))
    with raises(AxiomError) as err:
        Diagram(inside, Ty("Y"), Ty("Y"))


def test_InterchangerError():
    X, Y, Z = map(Ty, "XYZ")
    f, g = Box("f", X, Y), Box("g", Y, Z)
    with raises(AxiomError) as err:
        (f >> g).interchange(0, 1)
    assert str(err.value) == messages.INTERCHANGER_ERROR.format(f, g)


def test_spiral(n_cups=2):
    diagram = spiral(n_cups)
    unit, counit = diagram.boxes[0], diagram.boxes[n_cups + 1]
    spiral_nf = diagram.normal_form()
    assert spiral_nf.boxes[-1] == counit and spiral_nf.boxes[n_cups] == unit


def test_Interchanging_keeps_the_order_of_a_location():
    X = Ty("X")
    f, g = (Box(name, X, X, locations={"io"}) for name in "fg")
    h = Box("h", X, X, locations={"mem"})
    for top, bottom, left in [(f, g, True), (f, g, False), (f, X @ g, True)]:
        with raises(AxiomError):
            Interchanging(top, bottom, left)
    for diagram, blocks in [(f @ X >> X @ g, (1, 1)),
                            (h @ X >> f @ X >> X @ g, (2, 1))]:
        with raises(AxiomError):
            Interchanging.at(diagram, 0, blocks=blocks)
    assert Interchanging.at(f @ X >> X @ h, 0).cod == X @ h >> f @ X


def test_interchanges_to_planar_match():
    """ Every planar match of two caps in a spiral is reached from the spiral
    by interchangers alone, with no diagram passed twice. """
    diagram = spiral(3)
    cap = diagram.boxes[1]
    for match in diagram.to_map().match((cap @ cap).to_map()):
        target = match.substitute(cap @ cap)
        rewrite = diagram.interchanges_to(target)
        assert (rewrite.dom, rewrite.cod) == (diagram, target)
        passed = [diagram] + [layer.cod for layer in rewrite.inside]
        assert len(set(passed)) == len(passed)
        assert all(isinstance(step, Interchanging)
                   for layer in rewrite.inside for step in layer.steps)


def test_rewrite_to_and_normalization_edge_cases():
    """ Two empty diagrams of different types are not one move apart, and a
    normaliser without a name still names its steps. """
    X, Y = map(Ty, "XY")
    with raises(AxiomError):
        Id(X).rewrite_to(Id(Y))
    f, g = Box("f", X, X), Box("g", X, X)

    class Replace:
        def __call__(self, diagram, **params):
            yield g

    assert f.normalization(normalize=Replace()).inside[0].name == "Replace"


def test_Id_init():
    assert Id(Ty("X")) == Diagram.id(Ty("X"))


def test_Id_repr():
    assert repr(Id(Ty("X")))\
        == "monoidal.Diagram.id(monoidal.Ty(monoidal.Wire('X')))"


def test_Id_str():
    assert str(Id(Ty("X"))) == "Id(X)"


def test_Box_init():
    f = Box("f", Ty("X", "Y"), Ty("Z"), data=42)
    assert (f.name, f.dom, f.cod, f.data) == ("f", Ty("X", "Y"), Ty("Z"), 42)


def test_Box_hash():
    f = Box("f", Ty("X", "Y"), Ty("Z"), data=42)
    assert {f: 42}[f] == 42


def test_Box_eq():
    f = Box("f", Ty("X", "Y"), Ty("Z"), data=42)
    assert f == Diagram((Layer(f), ), Ty("X", "Y"), Ty("Z")) and f != "f"


def test_Functor_init():
    F = Functor({Ty("X"): Ty("Y")}, {})
    assert F(Id(Ty("X"))) == Id(Ty("Y"))


def test_Functor_repr():
    assert repr(Functor({Ty("X"): Ty("Y")}, {})) ==\
        "monoidal.Functor("\
        "ob_map={monoidal.Ty(monoidal.Wire('X')): "\
        "monoidal.Ty(monoidal.Wire('Y'))}, ar_map={})"


def test_Functor_call():
    X, Y = map(Ty, "XY")
    f = Box("f", X, Y)
    F = Functor({X: Y, Y: X}, {f: f.dagger()})
    assert F(X) == Y
    assert F(f) == f.dagger()
    assert F(F(f)) == f
    assert F(f >> f.dagger()) == f.dagger() >> f
    assert F(f @ f.dagger()) == f.dagger() @ Id(X) >> Id(X) @ f
    with raises(TypeError) as err:
        F(F)


def test_Nat_Functor():
    class NatDiagram(Diagram):
        ob = Nat

    G = Functor(lambda x: x @ x, lambda f: f, cod=NatDiagram)
    assert G(Nat(2)) == Nat(4)
    assert Functor(lambda x: x, lambda f: f, cod=NatDiagram)(Nat(2)) == Nat(2)


def test_Nat_Functor_list_ob():
    class ListDiagram(Diagram):
        ob = List[bool]

    F = Functor(lambda _: bool, lambda f: f, cod=ListDiagram)
    assert F(Nat(3)) == List[bool](bool, bool, bool)


def test_Functor_sum():
    X, Y = map(Ty, "XY")
    f, g = Box("f", X, Y), Box("g", X, Y)
    F = Functor(ob_map={X: Y, Y: X}, ar_map={f: g[::-1], g: f[::-1]})
    assert F(f + g) == F(f) + F(g)


def test_Functor_maps_a_layer_with_one_tensor(monkeypatch):
    X = Ty("X")
    boxes = [Box(f"f{i}", X, X) for i in range(9)]
    fold = X
    for box in boxes:
        fold = fold @ box
    calls, tensor = [], Diagram.tensor

    def counted(self, *others):
        calls.append(len(others))
        return tensor(self, *others)

    monkeypatch.setattr(Diagram, "tensor", counted)
    assert Functor.id(Diagram)(Layer(X, *boxes)) == fold
    assert calls == [1, 8]


def test_Functor_maps_a_layer_of_permutations_as_the_fold():
    from discopy import symmetric

    x, y, z = map(symmetric.Ty, "xyz")
    f, g = symmetric.Box("f", x, x), symmetric.Box("g", z, z)
    F = symmetric.Functor(
        {x: y @ y, z: z @ z},
        {f: symmetric.Swap(y, y), g: symmetric.Swap(z, z)})
    assert all(F(box).dom == F(box.dom) and F(box).cod == F(box.cod)
               for box in (f, g))
    swaps = symmetric.Permutation(y @ y @ y @ y @ z @ z, [0, 1, 3, 2, 5, 4])
    assert F(symmetric.Layer(x, f, g)) == swaps
    assert F((x @ f @ g).foliation()) == swaps


def test_coloured_Functor():
    red, green, blue = map(Colour, ("red", "green", "blue"))
    pink, lime, cyan = map(Colour, ("pink", "lime", "cyan"))
    x = Ty(Wire("x", red, green))
    y = Ty(Wire("y", green, blue))
    X = Ty(Wire("X", pink, lime))
    Y = Ty(Wire("Y", lime, cyan))
    F = Functor(
        {x: X, y: Y}, {},
        colour_map={red: pink, green: lime, blue: cyan})

    assert F(red) == pink
    assert F(x @ y) == X @ Y
    assert F(Ty.id(green)) == Ty.id(lime)
    assert Functor.id()(x @ y) == x @ y
    # Composing the identity with a coloured functor keeps its colours.
    assert (Functor.id() >> F)(red) == pink == (F >> Functor.id())(red)
    assert Functor.id() >> F == F == F >> Functor.id()

    red2, purple, blue2 = map(
        Colour, ("salmon", "purple", "navy"))
    U = Ty(Wire("U", red2, purple))
    V = Ty(Wire("V", purple, blue2))
    G = Functor(
        {X: U, Y: V}, {},
        colour_map={pink: red2, lime: purple, cyan: blue2})
    assert (F >> G)(x @ y) == U @ V
    assert (F >> G)(red) == red2

    bad = Functor({x: Y}, {}, colour_map={red: pink, green: lime})
    with raises(AxiomError):
        bad(x)


def test_Functor_then_unit():
    """ The identity of a subclass is a unit too (#142). """
    class Subclass(Functor):
        """ A subclass of monoidal functors. """
    F = Functor(lambda x: x, lambda f: f[::-1])
    unit = Subclass.id(Diagram)
    assert unit >> F == F == F >> unit


def test_Functor_then_applies_the_first_functor():
    X, Y = map(Ty, "XY")
    f = Box("f", X, Y)
    F = Functor({X: "Y", Y: "X"}, {f: f[::-1]})
    G = Functor({X: X, Y: Y}, {f: f})
    assert (F >> G)(f @ X) == G(F(f @ X))


def test_coloured_Functor_repr():
    red, green = Colour("red"), Colour("green")
    x = Ty(Wire("x", red, green))
    F = Functor({x: x}, {}, colour_map={red: green, green: red})
    assert "colour_map=" in repr(F)


def test_coloured_Functor_unit():
    red, green = Colour("red"), Colour("green")
    X, s = Ty("X"), Box("s", Ty(), Ty())
    F = Functor({X: X}, {s: s}, colour_map={red: green})
    assert F(Ty()) == Ty() and F(Id(Ty())) == Id(Ty()) and F(s) == s
    assert F(Ty.id(red)) == Ty.id(green)


def test_coloured_Functor_empty_identity():
    green, lime = Colour("green"), Colour("lime")
    # Colour maps preserve the (mapped) colour of an empty identity.
    F = Functor({}, {}, colour_map={green: lime})
    assert F(Ty.id(green)) == Ty.id(lime) != Ty.id(green)


def test_coloured_Ob_dagger():
    red, green = Colour("red"), Colour("green")
    x = Wire("x", red, green)
    # Dagger swaps the boundary colours and toggles is_dagger.
    assert x.dagger() == Wire("x", green, red, is_dagger=True)
    assert x.is_dagger is False and x.dagger().is_dagger is True
    assert x.dagger().dagger() == x and x.dagger().dagger().is_dagger is False
    # Equality and hashing count is_dagger.
    assert x.dagger() != Wire("x", green, red)
    assert hash(x.dagger()) == hash(Wire("x", green, red, is_dagger=True))


def test_Functor_sends_equal_wires_to_equal_images():
    """ A daggered wire is a generator of its own, not a fresh wire with its
    colours swapped, so that a functor sends equal wires to equal images,
    however each was built: from a name or a wire, daggered or built with
    ``is_dagger=True`` (next#445). """
    red, green, pink, lime = map(Colour, ("red", "green", "pink", "lime"))
    X, Y, Z = map(Ty, "XYZ")
    X1, X2 = Ty(Wire("X", red, green)), Ty(Wire("X", green, red))
    P, Q = Ty(Wire("P", pink, lime)), Ty(Wire("Q", lime, pink))
    F = Functor({X: Y @ Z, X1: P, X2: Q}, {},
                colour_map={red: pink, green: lime})
    types = [X, X[::-1], X1, X1[::-1], X2, X2[::-1]]
    twins = [Ty(Wire("X")), Ty(Wire("X", is_dagger=True)),
             Ty(Wire("X", red, green)),
             Ty(Wire("X", green, red, is_dagger=True)),
             Ty(Wire("X", red, green, is_dagger=True))[::-1],
             Ty(Wire("X", green, red))[::-1]]
    assert all(a == b for a, b in zip(types, twins))
    for a, b in [(a, b) for a in types for b in twins if a == b]:
        assert F(a) == F(b), (a, b)
    assert len(set(types)) == len(types)
    assert F(X[::-1]) == F(X)[::-1] and F(X1[::-1]) == F(X1)[::-1]


def test_daggered_wire_str_reads_back():
    """ The string of a daggered wire ends in ``[::-1]``, as that of a
    daggered box does, so that it reads back to the wire and not to the
    one it daggers (next#445). """
    X, Y = map(Ty, "XY")
    assert str(X[::-1]) == "X[::-1]" and str(X @ Y[::-1]) == "X @ Y[::-1]"
    for term in (X[::-1], X @ Y[::-1], (X @ Y)[::-1]):
        assert Ty.str_transparency(term)
        assert Diagram.str_transparency(Diagram.id(term))


def test_daggered_Wire_str_reads_back():
    """ A wire on its own reads its string back too: ``x[::-1]`` is its
    dagger, and it is not sliced otherwise (next#445). """
    red, green = Colour("red"), Colour("green")
    for x in (Wire("x"), Wire("x", red, green)):
        assert eval(str(x.dagger()), {"x": x}) == x.dagger() == x[::-1]
        assert x[::-1][::-1] == x
    with raises(TypeError):
        Wire("x")[0]


def test_order_of_types_is_total():
    """ Of two unequal types exactly one is less than the other, even when
    their wires share a name, so that sorting does not depend on the input
    order (next#445). """
    red, green = Colour("red"), Colour("green")
    X, c = Ty("X"), Ty(Wire("x", red, green))
    types = [X, X[::-1], c, c[::-1], Ty(Wire("x", green, red)), Ty(),
             Ty.id(red), Ty.id(green), X @ X[::-1], X[::-1] @ X]
    for a, b in [(a, b) for a in types for b in types]:
        assert [a < b, a == b, b < a].count(True) == 1, (a, b)
        assert (a > b, a <= b, a >= b) == (b < a, not b < a, not a < b)
    assert sorted(types) == sorted(types[::-1])


def test_coloured_Functor_dagger():
    red, green, blue = map(Colour, ("red", "green", "blue"))
    pink, lime, cyan = map(Colour, ("pink", "lime", "cyan"))
    x = Ty(Wire("x", red, green))
    y = Ty(Wire("y", green, blue))
    X = Ty(Wire("X", pink, lime))
    Y = Ty(Wire("Y", lime, cyan))
    F = Functor(
        {x: X, y: Y}, {}, colour_map={red: pink, green: lime, blue: cyan})
    # Functors send daggered (reversed) coloured types to daggered images.
    assert F(x[::-1]) == F(x)[::-1]
    assert F((x @ y)[::-1]) == F(x @ y)[::-1]
    assert F(x[::-1][::-1]) == F(x)


def test_coloured_serialization():
    red, green, blue = map(Colour, ("red", "green", "blue"))
    x = Ty(Wire("x", red, green))
    y = Ty(Wire("y", green, blue))
    for typ in [x, x[::-1], x @ y, Ty.id(green), Ty()]:
        assert from_tree(typ.to_tree()) == typ
    # Daggered generators round-trip, keeping is_dagger.
    obj = Wire("x", red, green).dagger()
    restored = from_tree(obj.to_tree())
    assert restored == obj and restored.is_dagger is True


def test_Sum():
    X = Ty("X")
    f = Box("f", X, X)
    with raises(ValueError):
        Sum(())
    with raises(AxiomError):
        Sum((f, ), dom=Ty())
    with raises(AxiomError):
        f + Box("g", Ty(), X)
    assert Sum([f]) == f
    assert {Sum([f]): 42}[Sum([f])] == 42
    assert Id(X).then(*(3 * (f + f, ))) == sum(8 * [f >> f >> f])
    assert Id(Ty()).tensor(*(3 * (f + f, ))) == sum(8 * [f @ f @ f])
    assert len(f + f) == (f + f).depth() == 1
    assert (f + f).normal_form() == f + f


def test_bubble_layout_reads_back():
    from discopy.utils import from_tree
    x = Ty("x")
    f = Box("f", x, x)
    for layout in ({"draw_as_frame": True}, {"draw_as_square": True},
                   {"draw_as_frame": True, "draw_vertically": True}):
        bubble = Box.from_args(f, name="b", **layout)
        for back in (eval(repr(bubble), Box.environment()),
                     from_tree(bubble.to_tree())):
            assert back == bubble
            for attr in ("draw_as_frame", "draw_as_square", "draw_vertically"):
                assert getattr(back, attr) == getattr(bubble, attr)


def test_Layer_merge_cup_cap():
    unit, counit = Box("unit", Ty(), "x"), Box("counit", "x", Ty())
    layer0, layer1 = Layer(unit), Layer(counit)
    with raises(AxiomError):
        layer0.merge(layer1)
    assert layer1.merge(layer0) == Layer(Ty(), unit, Ty(), counit, Ty())


def test_Layer_scalars():
    a, b = Box("a", Ty(), Ty()), Box("b", Ty(), Ty())
    assert Layer(a).merge(Layer(b)) == Layer(Ty(), a, Ty(), b, Ty())


def test_Diagram_from_callable():
    X, Y = map(Ty, "XY")
    f = Box("f", X, Y)
    with raises(AxiomError):
        @Diagram.from_callable(Y, X)
        def diagram(wire):
            return f(wire)
    with raises(AxiomError):
        @Diagram.from_callable(X, X)
        def diagram(wire):
            return f(wire)
    with raises(AxiomError):
        @Diagram.from_callable(X @ X, X)
        def diagram(left, right):
            return f(left, right)
    with raises(AxiomError):
        @Diagram.from_callable(X, X @ Y)
        def diagram(wire):
            return wire, f(offset=0)
    with raises(TypeError):
        @Diagram.from_callable(X, Y)
        def diagram(wire):
            return f(X)
    with raises(RuntimeError):
        @Diagram.from_callable(X, Y)
        def diagram(wire):
            raise RuntimeError
    assert "__call__" not in vars(Diagram)


def test_List():
    from discopy import abc, monoidal

    # List[X] is a NamedGeneric on the generator type, cached like Hypergraph.
    assert List[int].Atom is int and List[int] is List[int]
    a, b = List[int](2, 3), List[int](4)
    assert a @ b == List[int](2, 3, 4)
    with raises(TypeError):
        a + b
    assert List[int].cast(2) == List[int].cast((2, )) == List[int](2)
    assert a ** 2 == a @ a == List[int](2, 3, 2, 3) and a ** 0 == List[int]()
    assert hash(a) == hash(List[int](2, 3)) != hash(b) and eval(repr(a)) == a

    # A list is a sequence of its sublists, the atoms are its inside.
    assert len(a) == 2 and a.inside == (2, 3)
    assert list(a) == [a[0], a[1]] == [List[int](2), List[int](3)]
    assert a[1:] == a[-1] == List[int](3) and not a[:0]
    assert a[::-1] == List[int](3, 2)
    assert List[int]() == List[int]() != List[str]("x") != List[int](2)
    with raises(IndexError):
        a[2]

    assert issubclass(List, abc.Monoid) and a.dom is a.cod is None
    assert not issubclass(Ty, List) and Ty.Atom is Wire
    assert all(issubclass(Ty, base)
               for base in (cat.Ob, cat.FreeCategory, abc.ColouredMonoid))
    assert Dim(2, 3)[::-1] == Dim(3, 2) and Dim(2, 3)[0] == Dim(2)
    red = monoidal.Colour("red")
    assert Ty.cast(("X", "Y")) == Ty("X", "Y") == Ty.cast(Ty("X", "Y"))
    assert eval(repr(Ty.id(red))) == Ty.id(red)
    with raises(AxiomError):
        Ty(Wire("x", red, red), Wire("y"))


def test_coloured_diagram_has_no_hypergraph():
    red = Colour("red")
    x = Ty(Wire("x", red, red))
    for convert in (Diagram.to_hypergraph, Diagram.to_map):
        with raises(AxiomError):
            convert(Box("f", x, x))


def test_coloured_diagram_foliates():
    red = Colour("red")
    x = Ty(Wire("x", red, red))
    f, g = Box("f", x, x), Box("g", x, x)
    assert (f @ g).foliation().inside == (Layer(f, g), )
    assert (f @ g).depth() == 1 and Diagram.id(x).depth() == 0


def test_foliation_up_to_interchangers():
    from discopy import rigid, tensor
    interchangers = lambda d: d.to_staircases().normal_form(
        normalize=Diagram.normalize)
    X, Y = map(Ty, "XY")
    f, g, h = Box("f", X, Y), Box("g", Y, X), Box("h", X, X)
    A = rigid.Ty("A")
    k = rigid.Box("k", A, A)
    snake = A @ rigid.Cap(A.r, A) >> rigid.Cup(A, A.r) @ A
    for diagram in [f @ g >> g @ f, f.bubble(name="N") @ h, snake, k @ snake]:
        foliated = diagram.foliation()
        assert foliated.boxes == diagram.boxes
        assert interchangers(foliated) == interchangers(diagram)
    assert snake.foliation() == snake and len((k @ snake).foliation()) == 2
    F = tensor.Functor({A: 2}, {k: [1, 2, 3, 4]}, dom=rigid.Diagram)
    assert F((k @ snake).foliation()) == F(k @ snake)



def test_foliations_up_to_interchangers():
    from discopy import rigid
    interchangers = lambda d: d.to_staircases().normal_form(
        normalize=Diagram.normalize)
    X = Ty("X")
    f, g, h = Box("f", X, X), Box("g", X, X), Box("h", X @ X, X)
    A = rigid.Ty("A")
    snake = A @ rigid.Cap(A.r, A) >> rigid.Cup(A, A.r) @ A
    for diagram in [
            f @ g @ f >> h @ X >> f @ X >> h, f @ f @ f >> f @ f @ f,
            f.bubble(name="N") @ h, snake]:
        foliations = diagram.foliations()
        assert diagram.foliation() in foliations
        assert len(set(foliations)) == len(foliations)
        for foliation in foliations:
            assert interchangers(foliation) == interchangers(diagram)
            for upper, lower in zip(foliation.inside, foliation.inside[1:]):
                with raises(AxiomError):
                    upper.merge(lower)
    assert len((f @ f @ f >> f @ f @ f).foliations()) == 19
    assert len((f @ f @ f >> f @ f @ f).foliations(limit=5)) == 5


def test_foliations_of_states_and_effects():
    X = Ty("X")
    f, cup = Box("f", X, X), Box("cup", Ty(), X @ X)
    s, e = Box("s", Ty(), X), Box("e", X, Ty())
    assert (cup >> X @ s @ X).dependencies() == ((), (0, ))
    assert [str(d) for d in (cup >> X @ s @ X >> f @ X @ X).foliations()]\
        == ["cup >> f @ s @ X"]
    diagram = s @ s >> f @ X >> e @ e
    foliations = diagram.foliations()
    assert foliations
    for foliation in foliations:
        assert sorted(map(str, foliation.boxes)) == ["e", "e", "f", "s", "s"]
        assert (foliation.dom, foliation.cod) == (diagram.dom, diagram.cod)
        for upper, lower in zip(foliation.inside, foliation.inside[1:]):
            with raises(AxiomError):
                upper.merge(lower)


def test_foliations_of_a_state_enclosed_by_a_box():
    X = Ty("X")
    f, g = Box("f", X, X), Box("g", X, X)
    cup, s = Box("cup", Ty(), X @ X), Box("s", Ty(), X)
    diagram = cup >> f @ X >> X @ s @ X >> X @ g @ X
    assert diagram.dependencies() == ((), (0, ), (0, ), (2, ))
    assert "cup >> X @ s @ X >> f @ g @ X"\
        in [str(foliation) for foliation in diagram.foliations()]


def test_foliations_of_a_state_enclosed_after_an_effect():
    X = Ty("X")
    a, b = Box("a", Ty(), X @ X), Box("b", X, X @ X)
    e, s, g = Box("e", X, Ty()), Box("s", Ty(), X), Box("g", X, X)
    diagram = a >> b @ X >> X @ e @ X >> X @ s @ X >> X @ g @ X
    assert diagram.dependencies()[3] == (0, )
    assert "a >> X @ s @ X >> b @ g @ X >> X @ e @ X @ X"\
        in [str(foliation) for foliation in diagram.foliations()]


def test_foliations_of_a_deep_diagram():
    X = Ty("X")
    f, diagram = Box("f", X, X), Diagram.id(X)
    for _ in range(1000):
        diagram = diagram >> f
    assert diagram.foliations(limit=1) == [diagram]
    assert Diagram.id(X).foliations() == [Diagram.id(X)]
    assert list(Diagram.layerings(16 * ((), ))) == [(tuple(range(16)), )]


def test_foliations_below_an_effect_between_inputs():
    X = Ty("X")
    e, h = Box("e", X, Ty()), Box("h", X @ X, X)
    diagram = X @ e @ X >> h
    assert diagram.dependencies() == ((), (0, ))
    assert diagram.foliations() == [diagram]
    s = Box("s", Ty(), X)
    assert "X @ s @ X >> h @ e"\
        in [str(d) for d in (X @ e >> X @ s >> h).foliations()]
    f, g, k = Box("f", X, X), Box("g", X, X), Box("k", X, X)
    assert [str(d) for d in ((f >> g) @ k).foliations()]\
        == ["f @ k >> g @ X", "f @ X >> g @ k"]


def test_foliations_limit():
    f = Box("f", Ty("X"), Ty("X"))
    assert (f @ f).foliations(limit=0) == []
    assert len((f @ f).foliations(limit=1)) == 1


def test_foliations_merge_by_the_level():
    from discopy import symmetric
    p = symmetric.Permutation(symmetric.Ty("X") ** 3, [1, 2, 0])
    assert (p >> p).foliations() == [(p >> p).foliation()]

def test_box_factory():
    """ Every level with boxes of its own binds them, which a stream of boxes
    reads: the diagrams of the hierarchy, the tensors, the grammars and the
    circuits. """
    from discopy import (
        cat, monoidal, braided, balanced, symmetric, traced, copydiscard,
        markov, rigid, pivotal, ribbon, closed, compact, hypergraph, feedback,
        tensor)
    from discopy.lambek import categorial, abstract, pregroup
    from discopy.quantum import circuit, zx
    assert cat.Arrow.Box is cat.Box
    assert circuit.Circuit.Box is circuit.Box
    for module in (
            monoidal, braided, balanced, symmetric, traced.monoidal, copydiscard,
            markov, rigid, pivotal, ribbon, closed.monoidal, closed.symmetric,
            closed.copydiscard, compact, hypergraph, feedback.monoidal, tensor,
            categorial, abstract, pregroup, zx):
        assert module.Diagram.Box is module.Box, module


def test_decode_without_boxes_and_offsets():
    with raises(ValueError):
        Diagram.decode(Ty("X"))


def test_encode_layers():
    X, Y = map(Ty, "XY")
    f, g = Box("f", X, Y), Box("g", X, Y)
    left = f @ X >> Y @ g
    right = X @ g >> f @ Y
    middle = Diagram((Layer(f, g), ), X @ X, Y @ Y)
    assert left != right and left != middle and right != middle
    assert (f @ g).foliation() == middle
    assert middle.encode() == (X @ X, [[(f, 0), (g, 1)]])
    for diagram in (left, right, middle):
        assert Diagram.decode(*diagram.encode()) == diagram
    assert middle.to_staircases() == left
    h = Box("h", Y @ Y, X)
    for diagram in (f @ g >> h, X @ f @ g @ X >> X @ h @ X, h.dagger()):
        for foliated in (diagram, diagram.foliation()):
            assert Diagram.decode(*foliated.encode()) == foliated
    with raises(ValueError):
        Diagram.decode(X @ X, [[(f, 1), (g, 0)]])
    with raises(ValueError):
        Diagram.decode(X, [[]])

def test_List_repr():
    from discopy import cat, monoidal
    from discopy.python.function import Ty as PyTy

    assert repr(List[int](2, 3)) == "monoidal.List[int](2, 3)"
    assert repr(List[type](int, str)) == "monoidal.List[type](int, str)"
    assert repr(List[type](cat.Ob)) == "monoidal.List[type](cat.Ob)"

    assert PyTy is monoidal.List[type]
    for x in (List[int](2, 3), List[type](int, str), PyTy(int), PyTy()):
        assert eval(repr(x)) == x and eval(str(x)) == x

def test_tensor_of_sum_with_diagram():
    X = Ty("X")
    f, g = Box("f", X, X), Box("g", X, X)
    assert f.tensor(g + g, f) == (f @ g @ f) + (f @ g @ f)
    assert (f + f).tensor(g, f) == (f @ g @ f) + (f @ g @ f)


def test_Functor_and_Equation_tree():
    X, Y = map(Ty, "XY")
    f = Box("f", X, Y)
    red, blue = Colour("red"), Colour("blue")
    F = Functor({X: Y, Y: X @ X}, {f: f[::-1] @ X}, colour_map={red: blue})
    assert loads(dumps(F)) == F and loads(dumps(F))(red) == blue
    assert loads(dumps(Functor({X: Y}, {}))) == Functor({X: Y}, {})
    with raises(TypeError, match="its colour_map is a Python callable"):
        dumps(Functor({}, {}, colour_map=lambda colour: colour))
    equation = Equation(f, f >> Id(Y), space=3)
    loaded = loads(dumps(equation))
    assert type(loaded) is type(equation) and loaded.terms == equation.terms
    assert loaded.space == 3 and loads(dumps(Equation(f))).space == 1
    with raises(TypeError, match=r"Expected int \| float"):
        Equation.from_tree(equation.to_tree() | {"space": "x"})
    with raises(TypeError, match=r"Expected int \| float"):
        dumps(Equation(f, f, space="x"))


def test_Equation_modulo_keeps_space():
    f = Box("f", Ty("X"), Ty("X"))
    equation = Equation(f, f, symbol="->", space=3).modulo(len)
    assert equation.space == 3 and equation.symbols == ("->", )
    assert loads(dumps(equation.modulo(None))).space == 3


def test_Equation_eq_and_repr_keep_space():
    f = Box("f", Ty("X"), Ty("X"))
    equation = Equation(f, f, symbol="->", space=2, name="e")
    assert repr(equation).endswith(", symbols=('->',), name='e', space=2)")
    assert eval(repr(equation), Diagram.environment()) == equation
    assert loads(dumps(equation)) == equation
    assert equation != Equation(f, f, symbol="->", name="e")
    assert equation != Equation(f, f, symbol="->", space=2)
    assert hash(Equation(f, f, symbol="->", space=2, name="e"))\
        == hash(equation)
    assert Equation(f, f, name="e").modulo(len).name == "e"


X, Y, Z = map(Ty, "XYZ")
f, g, h = Box("f", X, Y), Box("g", X, Z), Box("h", Y @ Z, X)
a, b, c, d = (Variable(name, X) for name in "abcd")


def test_one_output():
    effect, state = Box("e", X, Ty()), Box("s", Ty(), X)
    for diagram in (f @ g, effect, Diagram.id(Ty()), Diagram.id(X @ Y)):
        with raises(ValueError):
            diagram.to_term()
    with raises(ValueError):
        Variable("a", Ty())
    assert Diagram.id(X).to_term() == X(lambda x0: x0)
    assert f.to_term() == X(lambda x0: Constant(f)(x0))
    assert state.to_term() == Constant(state)


def test_pack():
    X, Y, Z = map(closed.copydiscard.Ty, "XYZ")
    left, right = closed.copydiscard.Box("f", X, Y), closed.copydiscard.Box("g", X, Z)
    with raises(ValueError):
        TermBase.from_diagram(left @ right)
    diagram = left @ right >> closed.copydiscard.Pack(Y * Z)
    term = TermBase.from_diagram(diagram)
    assert InterchangeEquation(term.eval(), diagram)
    assert term.category is closed.copydiscard.Diagram
    assert str(term.normal_form())\
        == "(X @ X)(lambda x0, x1: Pack((Y * Z))(f(x0), g(x1)))"


def test_eval():
    k, e = Constant(Box("k", X @ Y @ X, Z)), Constant(Box("e", Y, Ty()))
    v = Variable("v", Y)
    assert Kappa((b, ), k(a, Constant(f)(b), c)).eval()\
        == X @ f @ X >> k.box
    term = let(e(v), lambda: k(a, Constant(f)(b), c), offset=2)
    assert term.freevars == [a, b, v, c]
    assert term.eval() == X @ X @ e.box @ X >> X @ f @ X >> k.box
    assert term.dom == X @ X @ Y @ X and term.cod == Z


def test_eval_partial_application():
    k = Constant(Box("k", X @ Y @ Z @ X, X))
    v, w = Variable("v", Y), Variable("w", Z)
    kappa = Kappa((v, w), k(a, v, w, c))
    assert kappa.stack == Y @ Z and kappa.eval() == k.box
    with raises(ValueError, match="outermost or bound by a let"):
        kappa(Constant(f)(b))
    with raises(ValueError, match="outermost or bound by a let"):
        Kappa((a, ), kappa)


def test_functor():
    doubling = Functor(
        {X: X @ X, Y: Y, Z: Ty()},
        lambda box: Box(
            box.name.upper(), doubling(box.dom), doubling(box.cod)))
    k, e = Box("k", X @ Y, Y), Box("e", X, Ty())
    diagram = X @ f @ X >> X @ Y @ e >> k
    term = diagram.to_term()
    assert InterchangeEquation(term.eval(doubling), doubling(diagram))
    assert term.normal_form().eval(doubling).dom == X ** 6


def test_symmetric():
    X = symmetric.Ty("X")
    merge = symmetric.Box("m", X @ X, X)
    diagram = symmetric.Diagram.swap(X, X) >> merge
    term = diagram.to_term()
    assert term.eval() == diagram
    assert isinstance(term.eval(), symmetric.Diagram)


def test_normal_form_interchange():
    state, k = Box("s", Ty(), X), Box("k", X @ X, Y)
    diagram = f @ g @ state >> h @ X >> k
    normal_form = diagram.to_term().normal_form()
    assert str(normal_form)\
        == "(X @ X)(lambda x0, x1: k(h(f(x0), g(x1)), s))"
    steps = [step for left in (False, True)
             for step in diagram.normalize(left=left)]
    assert len({str(step) for step in steps}) > 2
    for step in steps:
        assert step.to_term() == diagram.to_term() == normal_form


def test_normal_form_keeps_several_outputs():
    copy, k = Box("copy", X, X @ X), Box("k", X @ X @ X @ X, X)
    first = copy @ X >> X @ X @ copy >> k
    second = X @ copy >> copy @ X @ X >> k
    assert first.to_hypergraph() == second.to_hypergraph()
    for diagram in (first, second):
        term = diagram.to_term()
        assert term.normal_form() == term
    assert first.to_term() != second.to_term()


def test_substitute_shifts_offset():
    k, e, m = (Constant(Box(name, dom, cod)) for name, dom, cod in [
        ("k", X @ X, X), ("e", Y, Ty()), ("m", X @ X, X)])
    v, s = Variable("v", Y), Constant(Box("s", Ty(), X))
    body = lambda bound: let(e(v), lambda: m(bound, d), offset=1)
    longer = let(k(a, c), body).normal_form()
    assert longer == let(e(v), lambda: m(k(a, c), d), offset=2)
    assert longer.freevars == [a, c, v, d]
    shorter = let(s, body).normal_form()
    assert shorter == let(e(v), lambda: m(s, d), offset=0)
    assert shorter.freevars == [v, d]


def test_substitute_keeps_the_side_of_a_scalar():
    k, m = Constant(Box("k", X @ X, X)), Constant(Box("m", X @ X, X))
    s = Constant(Box("s", Ty(), Ty()))
    term = let(k(a, c), lambda bound: let(s, lambda: m(bound, d), offset=1))
    normal_form = term.normal_form()
    assert normal_form == let(s, lambda: m(k(a, c), d), offset=2)
    assert InterchangeEquation(term.eval(), normal_form.eval())
    crossed = let(s, lambda: m(k(a, c), d), offset=1)
    assert crossed.eval().to_hypergraph() == term.eval().to_hypergraph()
    assert not InterchangeEquation(term.eval(), crossed.eval())
    assert TermBase.normal_form_soundness(term)


def test_interchange_equation():
    s, e = Box("s", Ty(), Ty()), Box("e", X @ X, Ty())
    cap, k = Box("cap", Ty(), X), Box("k", X @ X, Y)
    assert InterchangeEquation(f @ g, f @ X >> Y @ g, X @ g >> f @ Z)
    assert not InterchangeEquation(f >> Box("u", Y, Y), f)
    assert not InterchangeEquation(s @ X, X @ s)
    assert not InterchangeEquation(X @ s @ X >> k, s @ X @ X >> k)
    assert InterchangeEquation(s @ X @ X >> k, k >> s @ Y)
    assert not InterchangeEquation(s @ X @ X >> k, k >> Y @ s)
    assert not InterchangeEquation(X @ s @ X >> k, k >> s @ Y)
    assert InterchangeEquation(s @ X @ X >> e, e >> s, X @ X @ s >> e)
    assert not InterchangeEquation(X @ s @ X >> e, e >> s)
    assert InterchangeEquation(
        X @ s >> X @ cap >> e, X @ cap >> s @ X @ X >> e,
        X @ cap >> X @ s @ X >> e, X @ cap >> e >> s)
    assert InterchangeEquation(s @ cap >> f, cap >> f >> Y @ s, cap >> s @ f)
    assert not InterchangeEquation(s @ f, f @ s)
    assert InterchangeEquation(s @ s @ X, s @ X >> s @ X)
    orbit = InterchangeEquation.orbit(f @ g @ f)
    assert len(orbit) == len(set(orbit)) == 6 and orbit[0] == f @ g @ f
    assert InterchangeEquation.orbit(f @ g @ f, X @ g @ X >> f @ Z @ f)\
        == orbit[:3]
    assert len(InterchangeEquation.swaps(e >> cap, 1)) == 2
    assert not InterchangeEquation.swaps(cap >> f, 1)


def test_substitute_avoids_capture():
    m, n = Constant(Box("m", X @ X, X)), Constant(Box("n", X, X))
    term = X(lambda b: m(a, b))
    substituted = term.substitute({a: n(b)})
    assert substituted.freevars == [b]
    assert str(substituted) == "X(lambda b_: m(n(b), b_))"
    assert substituted.eval() == n.box @ X >> m.box
    assert X(lambda b: m(a, b)).substitute({c: d})\
        == X(lambda b: m(a, b))


def test_alpha():
    m = Constant(Box("m", X @ X, X))
    first = (X @ X)(lambda a, b: m(a, b))
    second = (X @ X)(lambda b, a: m(b, a))
    assert first != second and first.alpha_eq(second)
    assert not m(a, b).alpha_eq(m(b, a)) and not m(a, b).alpha_eq(a)
    assert not first.alpha_eq(m)
    assert not let(m(a, b), lambda c: c).alpha_eq(m(a, b))
    assert not Kappa((), m(a, b), 0).alpha_eq(Kappa((), m(a, b), 2))
    assert hash(first) != hash(second) and first != "first"


def test_application_errors():
    m = Constant(Box("m", X @ Y, X))
    with raises(ValueError):
        m(Variable("v", Y))
    with raises(ValueError):
        m(m)
    with raises(ValueError):
        m(a, Variable("v", Y))(b)
    with raises(ValueError):
        Constant(Box("n", X @ X, X))(a, a)


def test_kappa_errors():
    m = Constant(Box("m", X @ X @ X, X))
    for variables, body, offset in [
            ((a, c), m(a, b, c), None), ((b, a), m(a, b), None),
            ((a, ), m(a, b, c), 1), ((d, ), m(a, b, c), None),
            ((), m(a, b, c), None), ((), m(a, b, c), 4),
            ((a, ), m(a, b), None), ((), m(a, b), 1)]:
        with raises(ValueError):
            Kappa(variables, body, offset)
    with raises(ValueError, match="Expected an offset"):
        Kappa((), m(a, b, c))
    with raises(ValueError, match="offset from 0 to 3 .* no variable .* 4"):
        Kappa((), m(a, b, c), 4)
    with raises(ValueError, match="offset 0 for the abstraction of a .* 1"):
        Kappa((a, ), m(a, b, c), 1)
    with raises(ValueError, match="nothing to join"):
        Kappa((), m(a, b), 1)
    with raises(ValueError, match="block of variables .*, got d"):
        Kappa((d, ), m(a, b, c))
    assert Kappa((b, ), m(a, b)).stack == X @ X
    with raises(ValueError, match="nothing to join"):
        Kappa((), m(a, b), 2)
    assert Kappa((a, ), m(a, b, c), 0) == Kappa((a, ), m(a, b, c))
    with raises(ValueError):
        (X @ X)(lambda a: a)


def test_laws():
    laws = (
        TermBase.eta, TermBase.reading, TermBase.normal_form_soundness,
        TermBase.normal_form_idempotence, TermBase.repr_transparency,
        TermBase.str_transparency, TermBase.serialisation)
    shapes = [
        [1, 0, 0, 2, 2, 1, 2], [1, 2, 1, 2, 2, 0, 2], [2, 2, 2, 0, 2, 1, 1],
        [0, 1, 1, 2, 1, 2, 0], [1, 1, 2, 0, 1, 1, 0, 2, 0], [2, 1, 1, 1, 0]]
    for shape in shapes:
        term = TermBase.generate(Y, shape, [X, Z], "ab")
        assert all(law(term) for law in laws)
        renamed = TermBase.generate(Y, shape, [X, Z], "c")
        assert term.alpha_eq(renamed) and term.eval() == renamed.eval()
        assert loads(dumps(term)) == term
    term = find(TermBase.strategy(), lambda term: term.stack and "let" in str(
        term))
    assert all(law(term) for law in laws)


def test_types_of_two_levels():
    """ Types of two levels never mix: each meeting raises with both levels,
    and a functor moves a type from one level to the other. """
    from discopy import braided, comarkov, feedback, hypergraph, copydiscard
    X, Y, U = Ty("X"), braided.Ty("Y"), symmetric.Ty("U")
    assert braided.Ty.cast("X") == braided.Ty("X") and braided.Ty.cast(Y) is Y
    assert braided.Ty.cast(braided.Nat(2)) == braided.Nat(2)
    assert type(Nat(1) @ Nat(2)) is Nat and X @ X == Ty("X", "X")
    assert isinstance(hypergraph.Nat(2), copydiscard.Nat)
    delayed = feedback.monoidal.Ty("X")
    for mixed in (
            lambda: X @ Y, lambda: braided.Ty.cast(X),
            lambda: Ty() @ U, lambda: U @ Ty(),
            lambda: braided.Box("f", U, U), lambda: copydiscard.Copy(U),
            lambda: Nat(1) @ braided.Nat(2),
            lambda: copydiscard.Nat(1) @ comarkov.Nat(1),
            lambda: copydiscard.Nat.cast(hypergraph.Nat(2)),
            lambda: copydiscard.Ty("X") @ comarkov.Ty("Y"),
            lambda: copydiscard.Diagram.id(comarkov.Ty("X")),
            lambda: comarkov.Merge(copydiscard.Ty("X")),
            lambda: feedback.balanced.Ty("X") @ delayed,
            lambda: feedback.monoidal.Box("f", X, X)):
        with raises(TypeError, match="Expected a type of .*, got one of"):
            mixed()
    for mixed in (lambda: X @ Nat(1), lambda: Nat(1) @ X):
        with raises(TypeError):
            mixed()
    F = Functor({X: braided.Ty("X")}, {}, cod=braided.Diagram)
    assert F(X @ X) == braided.Ty("X", "X")


def test_Functor_reads_no_type_of_another_level():
    """ A functor of a lower level than the types of a box raises on them,
    rather than reading each of them as itself (next#703). """
    from discopy import rigid, symmetric
    for x in (rigid.Ty("X"), symmetric.Ty("X")):
        with raises(TypeError, match="Expected a type of monoidal.Ty"):
            Functor.id(Diagram)(x)
    G = rigid.Functor({rigid.Ty("Y"): rigid.Ty("Z")}, {})
    F = Functor(lambda _: G(rigid.Wire("Y")), {}, cod=rigid.Diagram)
    assert F(Ty("X")) == rigid.Ty("Z")


def test_box_with_args_keeps_its_drawing_name():
    f = Box("f", Ty("X"), Ty("X"))
    bubble = f.bubble(drawing_name="g")
    assert bubble[::-1].drawing_name == "g"
    assert bubble[::-1][::-1].drawing_name == "g"
    assert bubble.rebuild(drawing_name="").drawing_name == ""


def test_rebuild_keeps_a_name_derived_from_new_data():
    from pytest import importorskip
    phi = importorskip("sympy.abc").phi
    from discopy.quantum.zx import Scalar
    assert Scalar(phi).lambdify(phi)(2).drawing_name == Scalar(2).drawing_name


def test_to_drawing_reads_the_legacy_functor_factory():
    from pytest import warns
    X = Ty("X")
    diagram = Box("f", X, X) >> Box("g", X, X)
    with warns(DeprecationWarning, match="functor_factory"):
        drawing = diagram.to_drawing(functor_factory=Functor)
    assert drawing == diagram.to_drawing()


def test_locations_layer_disjoint():
    X = Ty("X")
    io = Box("io", X, X, locations={"io"})
    mem = Box("mem", X, X, locations={"mem"})
    both = Box("both", X, X, locations={"io", "mem"})
    pure = Box("a", X, X)
    for bad in (
        lambda: Layer(io, both),
        lambda: Layer(io, X, both),
        lambda: Layer(io) @ Layer(both),
        lambda: Layer(io, X) @ Layer(both),
        lambda: Layer(io, X).merge(Layer(X, both)),
        lambda: Diagram.decode_layer(X @ X, [(io, 0), (both, 1)]),
    ):
        with raises(AxiomError):
            bad()
    assert Layer(io, mem).locations == {"io", "mem"}
    assert (io @ both) == io @ X >> X @ both
    d = io @ X >> X @ both
    assert d.foliation() == d
    assert InterchangeEquation(d.foliation().dagger(), d.dagger())
    d3 = io @ X @ X >> X @ pure @ X >> X @ X @ both
    assert len(d3.foliation()) == 2
    assert InterchangeEquation(d3.foliation().dagger(), d3.dagger())


def test_locations_compound_boxes():
    from discopy import biproduct, closed, feedback, linear
    X = Ty("X")
    io = Box("io", X, X, locations={"io"})
    both = Box("both", X, X, locations={"io", "mem"})
    pure = Box("g", X, X)
    bub = io.bubble()
    assert bub.locations == {"io"} and not bub.is_central
    assert from_tree(bub.to_tree()) == bub
    assert eval(repr(bub), vars(monoidal) | {"monoidal": monoidal}) == bub
    assert bub.dagger().dagger() == bub
    assert Functor({X: X}, {io: pure})(bub).locations == frozenset()
    bub_mem = io.bubble(locations={"mem"})
    assert bub_mem.locations == {"io", "mem"}
    assert from_tree(bub_mem.to_tree()) == bub_mem
    assert eval(repr(bub_mem), vars(monoidal) | {"monoidal": monoidal})\
        == bub_mem
    with raises(AxiomError):
        Layer(bub, both)
    assert not InterchangeEquation(bub @ X >> X @ both, X @ both >> bub @ X)
    assert (io + pure).locations == {"io"} and not (io + pure).is_central
    assert ((io + pure) @ both).locations == {"io", "mem"}
    bx = biproduct.Ty("X")
    bio = biproduct.Box("io", bx, bx, locations={"io"})
    bg = biproduct.Box("g", bx, bx)
    assert (bio + bg).locations == {"io"} and not (bio + bg).is_central
    fx = feedback.monoidal.Ty("X")
    fh = feedback.monoidal.Box("h", fx @ fx, fx @ fx, locations={"io"})
    assert fh.trace().locations == {"io"} and not fh.trace().is_central
    ffb = feedback.monoidal.Box("fb", fx @ fx.delay(), fx @ fx, locations={"io"})
    assert ffb.feedback().locations == {"io"} and not ffb.feedback().is_central
    cx = closed.monoidal.Ty("X")
    ch = closed.monoidal.Box("h", cx @ cx, cx, locations={"io"})
    assert ch.curry().locations == {"io"} and not ch.curry().is_central
    lx = linear.monoidal.Ty("X")
    lb = linear.monoidal.Box("io", lx, lx, locations={"io"})
    assert lb.bang().locations == {"io"} and not lb.bang().is_central


def test_locations_place_confluent():
    X = Ty("X")
    g_io = Box("g_io", Ty(), X, locations={"io"})
    g_mem = Box("g_mem", Ty(), X, locations={"mem"})
    join = Box("join", X @ X, X)
    d_a = g_io >> X @ g_mem >> join
    d_b = d_a.interchange(0, 1)
    assert d_a != d_b
    for left in (False, True):
        assert d_a.normal_form(left=left) == d_b.normal_form(left=left)
    s = Box("s", Ty(), X)
    f_io = Box("f", X, X, locations={"io"})
    s1 = s >> X @ s >> f_io @ X >> join
    s2 = s1.interchange(0, 1)
    for left in (False, True):
        assert s1.normal_form(left=left) == s2.normal_form(left=left)
    c_io = Box("c_io", Ty(), Ty(), locations={"io"})
    c_mem = Box("c_mem", Ty(), Ty(), locations={"mem"})
    for left in (False, True):
        assert (c_io >> c_mem).normal_form(left=left)\
            == (c_mem >> c_io).normal_form(left=left)
        assert (c_io >> s).normal_form(left=left)\
            == (s >> c_io @ X).normal_form(left=left)\
            == (s >> X @ c_io).normal_form(left=left)


def test_locations_terms():
    X = Ty("X")
    io = Box("io", X, X, locations={"io"})
    mem = Box("mem", X, X, locations={"mem"})
    both = Box("both", X, X, locations={"io", "mem"})
    h = Box("h", X @ X, X)
    d1 = io @ X >> X @ both >> h
    d2 = X @ both >> io @ X >> h
    t1, t2 = d1.to_term(), d2.to_term()
    assert t1 != t2
    assert InterchangeEquation(t1.eval(), d1)
    assert t1.eval().to_hypergraph() == d1.to_hypergraph()
    assert InterchangeEquation(t2.eval(), d2)
    assert t2.eval().to_hypergraph() == d2.to_hypergraph()
    assert InterchangeEquation(t1.normal_form().eval(), d1)
    assert t1.normal_form().eval().to_hypergraph() == d1.to_hypergraph()
    assert TermBase.normal_form_soundness(t1)
    assert TermBase.normal_form_soundness(t2)
    d3 = io @ X >> X @ mem >> h
    t3 = d3.to_term()
    assert InterchangeEquation(t3.eval(), d3)
    assert "let(" not in str(t3)
    a, b = Variable("a", X), Variable("b", X)
    split_io = Box("k", X, X @ X, locations={"io"})
    split_mem = Box("k", X, X @ X, locations={"mem"})
    merge = Box("m", X @ X, X)
    blocked = Constant(h)(
        let(Constant(split_io)(a), lambda u, v: Constant(merge)(u, v)),
        Constant(both)(b))
    assert blocked.canonical_form() == blocked
    assert InterchangeEquation(blocked.canonical_form().eval(), blocked.eval())
    lifted = Constant(h)(
        let(Constant(split_mem)(a), lambda u, v: Constant(merge)(u, v)),
        Constant(io)(b))
    assert isinstance(lifted.canonical_form(), Let)
    assert InterchangeEquation(lifted.canonical_form().eval(), lifted.eval())
    inline_blocked = let(
        Constant(io)(a), lambda u: Constant(h)(u, Constant(both)(b)))
    assert inline_blocked.normal_form() == inline_blocked
    assert inline_blocked.canonical_form() == inline_blocked


def test_gather_splits_a_permutation_neither_box_slides_through():
    """ A box g that reaches h but not f, under a permutation that keeps
    neither the outputs of f nor its inputs together: g moves above f
    through a double swap, so that f and h are gathered without it, the
    hypergraph unchanged. A layer of two boxes cannot be gathered. """
    X = symmetric.Ty("X")
    f = symmetric.Box("f", symmetric.Ty(), X @ X)
    g, h = symmetric.Box("g", X @ X, X), symmetric.Box("h", X, X)
    diagram = f @ X ** 4 >> symmetric.Permutation(X ** 6, [0, 2, 4, 1, 3, 5])\
        >> X @ g @ X ** 3 >> X @ h @ X ** 3
    rewrite, start, stop = diagram.gather([0, 3])
    steps = [type(step).__name__.split("[")[0]
             for layer in rewrite.inside for step in layer.steps]
    assert steps == ["Substitution", "SwapSliding", "SwapSliding", "Interchanging"]
    assert g not in rewrite.cod.boxes[start:stop]
    assert {f, h} <= set(rewrite.cod.boxes[start:stop])
    assert rewrite.cod.to_hypergraph() == diagram.to_hypergraph()
    with raises(AxiomError):
        (g @ h).foliation().gather([0])


def test_gather_passes_a_block_in_one_move():
    """
    The boxes that move together pass another in one interchanger, and the
    block keeps its shape all the way: its boxes move by the same amount.
    """
    x = Ty("x")
    f, g, h = Box("f", x, x), Box("g", x, x), Box("h", x, x)
    diagram = x @ g >> f @ x >> f @ x >> f @ x >> x @ h
    result, start, stop = diagram.gather([0, 4])
    assert (start, stop) == (3, 5)
    assert str(result) == "Interchanging(g, f >> f >> f) >> x @ h"
    layer, = result.inside
    for t in (.25, .5, .75):
        drawing = layer.frame(t)
        ys = [drawing.positions[node].y for node in drawing.box_nodes[1:4]]
        assert abs(ys[0] - ys[1] - 1) < 1e-9 and abs(ys[1] - ys[2] - 1) < 1e-9


def test_foliation_keeps_order_on_a_location():
    from discopy.tensor import Diagram, Dim, Box
    x = Dim(2)
    f, g = (Box(name, x, x, [1, 2, 3, 4], locations={"io"}) for name in "fg")
    snake = x @ Diagram.caps(x, x) >> x @ x @ g >> f @ x @ x\
        >> Diagram.cups(x, x) @ x
    graph = snake.to_hypergraph()
    assert snake.foliation().to_hypergraph() == graph
    assert graph.topological_order() == graph
