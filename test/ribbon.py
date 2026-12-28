from copy import copy
import pickle

import pytest

from discopy import config, monoidal
from discopy.ribbon import *


def test_transparent_ribbon_round_trip():
    twist = Diagram.twist(Ty("X"))
    ribbons = twist.to_ribbons(width=0.375, colour=config.TRANSPARENT)
    for original in (ribbons.dom.inside[0], ribbons.dom):
        assert pickle.loads(pickle.dumps(original)) == original
        assert copy(original) == original
    assert ribbons.dom.inside[0].cod.width == 0.375

    legacy = monoidal.Wire("X", cod=monoidal.Colour(config.TRANSPARENT))
    assert pickle.loads(pickle.dumps(legacy)).cod is None


def test_to_ribbons_width():
    X = Ty("X")

    # By default the two wires of each ribbon are four times closer.
    drawing = Diagram.twist(X).to_ribbons().to_drawing()
    dom = sorted(drawing.positions[n].x for n in drawing.dom_nodes)
    assert round(dom[1] - dom[0], 3) == 0.25

    # width=1 leaves the wires at the usual minimal width.
    drawing = Diagram.twist(X).to_ribbons(width=1).to_drawing()
    dom = sorted(drawing.positions[n].x for n in drawing.dom_nodes)
    assert round(dom[1] - dom[0], 3) == 1.0


def test_to_ribbons_default_and_zero_width():
    X = Ty("X")
    twist = Diagram.twist(X)

    # width=None pulls the default width from discopy.config.
    assert twist.to_ribbons() == twist.to_ribbons(
        config.DRAWING_DEFAULT["ribbon_width"])

    # width=0 returns the diagram as is, i.e. without dual rails.
    assert twist.to_ribbons(width=0) == twist


def test_to_ribbons_trace_width():
    X = Ty("X")

    # The looped ribbon of a trace stays compressed all the way around, even
    # though its wires are rotated (the adjoint keeps the region between).
    drawing = Braid(X, X).trace(left=True).to_ribbons().to_drawing()
    rows = {}
    for node, point in drawing.positions.items():
        if node.kind in ("box_dom", "box_cod"):
            rows.setdefault(round(point.y, 3), []).append(round(point.x, 3))
    for xs in rows.values():
        xs = sorted(xs)
        gaps = [round(xs[i + 1] - xs[i], 3) for i in range(len(xs) - 1)]
        assert gaps == [0.25, 1.0, 0.25]


def test_to_ribbons_gadgets():
    X = Ty("X")
    trace = Braid(X, X).trace(left=True)

    # Cups, caps, braids and twists each become a single dual rail box.
    boxes = trace.to_ribbons(width=None).boxes
    assert any(isinstance(b, DualRailCap) for b in boxes)
    assert any(isinstance(b, DualRailCup) for b in boxes)
    assert any(isinstance(b, DualRailBraid) for b in boxes)

    cup, = (b for b in boxes if isinstance(b, DualRailCup))
    assert len(cup.dom) == 4 and len(cup.cod) == 0
    assert isinstance(cup.dagger(), DualRailCap)


def test_to_ribbons_gadgets_eval_repr():
    X = Ty("X")
    boxes = Braid(X, X).trace(left=True).to_ribbons().boxes
    for box in boxes + [box.dagger() for box in boxes]:
        assert eval(repr(box), Diagram.environment()) == box


def test_to_ribbons_box():
    from discopy.balanced import double_rail
    X, Y = map(Ty, "XY")
    # A generator is doubled into a box on the rails of its ribbons.
    f, g = Box("f", X, X @ Y), Box("g", X @ Y, X)
    doubled, = f.to_ribbons(width=None).boxes
    assert doubled.dom == double_rail(X)
    assert doubled.cod == double_rail(X @ Y)
    # It still composes with the doubled wires (and gadgets) around it.
    assert (f >> X @ Twist(Y) >> g).to_ribbons(width=None)


def test_Kauffman(monkeypatch):
    monkeypatch.setattr(Ty, "l", property(lambda self: self))
    monkeypatch.setattr(Ty, "r", property(lambda self: self))
    X, A = Ty("X"), Box("A", Ty(), Ty())

    class Polynomial(Diagram):
        def braid(x, y):
            return (A @ x @ y) + (Cup(x, y) >> A.dagger() >> Cap(x, y))

    Kauffman = Functor(ob_map={X: X}, ar_map={}, cod=Polynomial)

    assert Kauffman(Braid(X, X))\
        == (A @ X @ X) + (Cup(X, X) >> A.dagger() >> Cap(X, X))


def test_rotate():
    X, Y = map(Ty, "XY")
    assert Twist(X).r == Twist(X.r)
    assert Braid(X, Y).dagger().r == Braid(X.r, Y.r).dagger()
    rotated = (Box("f", Ty(), Y @ X) >> Braid(X, Y).dagger()).r
    assert Diagram(rotated.inside, rotated.dom, rotated.cod) == rotated


def test_rotation_is_well_typed():
    X, Y = map(Ty, "XY")
    f = Box("f", X @ Y, X @ Y)
    snake = Cap(X, X.r) @ X >> X @ Cup(X.r, X)
    for diagram in (f >> Braid(X, Y), snake, f >> Twist(X) @ Y,
                    f >> Twist(X)[::-1] @ Y):
        for rotated in (diagram.r, diagram.l,
                        diagram.to_ribbons().r, diagram.to_ribbons().l):
            assert Diagram(rotated.inside, rotated.dom, rotated.cod)\
                == rotated
    assert DualRailCup(X @ X, Y @ Y, is_dagger=True).r\
        == DualRailCap(Y.r @ Y.r, X.r @ X.r, is_dagger=True)


def test_cup_joins_two_distinct_wires():
    from pytest import raises
    n = Ty("n")
    for i in range(2):
        with raises(ValueError, match="distinct"):
            Id(n @ n.r).cup(i, i)


def test_to_hypergraph():
    # A twist is not the identity: it stays a box of the hypergraph.
    X = Ty("X")
    assert Diagram.twist(X).to_hypergraph().boxes == (Diagram.twist(X), )


def test_functor_factory():
    X, Y = map(Ty, "XY")
    assert Diagram.Functor is Functor
    assert Diagram.Functor({X: Y}, {})(Twist(X)) == Twist(Y)
    assert Diagram.Functor({X: Y}, {})(Braid(X, X)) == Braid(Y, Y)


def test_sum_factory():
    X = Ty("X")
    f = Box("f", X, X)
    assert Diagram.Sum is Sum and type(f + f) is Sum


def test_dual_rail_to_tree():
    """#168: DualRailCup and DualRailCap wrote no left or right, so a dual
    rail cup or cap could not be read back."""
    from discopy.utils import dumps, loads
    X = Ty("X")
    diagram = Diagram.DualRail()(Cap(X, X.r) >> Cup(X, X.r))
    assert loads(dumps(diagram)) == diagram
    for box in (DualRailCup(X @ X, X.r @ X.r), DualRailCap(X @ X, X.r @ X.r)):
        for term in (box, box.dagger(), box.rotate()):
            assert loads(dumps(term)) == term
            assert loads(dumps(term)).is_dagger == term.is_dagger


def test_dual_rail_delay():
    X = Ty("X")
    for diagram in [Cup(X, X.r), Cap(X, X.l), Twist(X), Braid(X, X)]:
        assert diagram.delay().to_ribbons() == diagram.to_ribbons().delay()


def test_Bubble_to_ribbons():
    X = Ty("X")
    f = Box("f", X, X)
    assert f.bubble(name="N").to_ribbons() == f.to_ribbons().bubble(name="N")


def test_feedback_to_ribbons_is_built_from_its_argument():
    X = Ty("X")
    g = Box("g", X @ X, X @ X)
    rails = g.to_ribbons()
    assert Trace(g).to_ribbons(width=0) == Trace(g)
    assert (Trace(g) + Trace(g)).to_ribbons()\
        == Trace(g).to_ribbons() + Trace(g).to_ribbons()
    assert Trace(g).to_ribbons()\
        == (X @ Cap(X, X.r) >> g @ X.r >> X @ Cup(X, X.r)).to_ribbons()
    assert g.delay().to_ribbons() == rails.delay()


@pytest.mark.slow
def test_Tangle_against_the_toric_code():
    import random
    import numpy as np
    from discopy.group import Cyclic
    from discopy.hopf import (
        Double, GroupAlgebra, Representation, Functor as Rep, Intertwiner)
    D = Double(GroupAlgebra(Cyclic[2]))
    V = Representation[D].direct_sum([
        Representation[D].anyon(0, -1), Representation[D].anyon(1, -1)])
    X = Ty("X")
    F = Rep(ob_map={X: V}, ar_map={}, cod=Intertwiner[D])

    def ev(diagram):
        return F(diagram).eval(dtype=complex).array
    assert not np.allclose(ev(Twist(X)), ev(Id(X)))
    assert not np.allclose(ev(Braid(X, X)), ev(Braid(X, X)[::-1]))
    rng = random.Random(1)
    def build(n):
        d = Id(X @ X)
        for _ in range(n):
            cod = d.cod; k = rng.randrange(4)
            if k == 0 and len(cod) >= 2:
                i = rng.randrange(len(cod) - 1); b = Braid(cod[i:i+1], cod[i+1:i+2], is_dagger=rng.random() < .5)
                d >>= cod[:i] @ b @ cod[i+2:]
            elif k == 1 and len(cod):
                i = rng.randrange(len(cod)); t = Twist(cod[i:i+1]); t = t[::-1] if rng.random() < .5 else t
                d >>= cod[:i] @ t @ cod[i+1:]
            elif k == 2 and len(cod) < 4:
                i = rng.randrange(len(cod) + 1); w = X if rng.random() < .5 else X.r
                d >>= cod[:i] @ Cap(w, w.r) @ cod[i:]
            elif k == 3:
                ok = [i for i in range(len(cod) - 1) if cod[i].r == cod[i+1]]
                if ok:
                    i = rng.choice(ok); d >>= cod[:i] @ Cup(cod[i:i+1], cod[i+1:i+2]) @ cod[i+2:]
        return d

    shrunk = 0
    for _ in range(40):
        diagram = build(rng.randint(2, 7))
        tangle = Tangle(diagram)
        shrunk += len(tangle.generators) < len(diagram)
        assert np.allclose(ev(diagram), ev(tangle.generators))
        assert np.allclose(ev(diagram), ev(diagram.foliation()))
    assert shrunk


def test_ribbon_layer_reads_braid_words_as_plumbing():
    X, Y = map(Ty, "XY")
    word = BraidWord(X @ Y, [1])
    assert Layer.is_plumbing_box(word)
    assert (word >> Twist(Y) @ X).foliation()\
        == Tangle(Braid(X, Y) >> Twist(Y) @ X)


def test_ribbon_cups_and_caps_are_not_matchings():
    X = Ty("X")
    diagram = Cup(X, X.r) >> Cap(X, X.r)
    tangle, = diagram.foliation().boxes
    assert isinstance(tangle, Tangle)
    assert Diagram.DualRail()(tangle)\
        == Diagram.DualRail()(tangle.to_generators())
    word = BraidWord(X @ X, [1, 1])
    assert Diagram.DualRail()(word) == Diagram.DualRail()(word.to_generators())


def test_Tangle_of_stacked_loops_is_a_fixed_point():
    from discopy.utils import dumps, loads
    X = Ty("X")
    loop = lambda w: Cap(w, w.r) >> Cup(w, w.r)
    tangle = Tangle(loop(X.r) >> loop(X))
    assert Tangle(tangle.generators).generators == tangle.generators
    assert loads(dumps(tangle)) == tangle


def test_Tangle_cancels_crossings_between_stacks_of_loops():
    X = Ty("X")
    loop = Cap(X, X.r) >> Cup(X, X.r)
    stack = (loop >> loop) @ X @ X
    braid = Braid(X, X)
    assert Tangle(stack >> braid >> braid.dagger() >> stack) \
        == Tangle(stack >> stack)


def test_Tangle_dagger_involutes_even_with_twisted_loops():
    X = Ty("X")
    caps = Cap(X, X.r) >> X @ X.r @ Cap(X.r, X)
    twisted = X @ Cap(X.r, X) >> X @ Twist(X.r) @ X \
        >> Cap(X, X.r) @ X @ X.r @ X >> X @ X.r @ Cup(X, X.r) @ X \
        >> X @ Cap(X, X.r) @ X.r @ X
    for diagram in (caps, twisted):
        tangle = Tangle(diagram)
        assert tangle.dagger().dagger() == tangle
        f, g = map(Tangle, (diagram[:2], diagram[2:]))
        assert f.compose(g).dagger() == g.dagger().compose(f.dagger())


def test_Tangle_absorbs_a_braid_word_beside_it():
    X = Ty("X")
    tangle, word = Tangle(Twist(X)), BraidWord(X @ X, [1])
    for diagram in (tangle @ word, word @ tangle, tangle @ X @ word):
        assert len(diagram.inside) == 1
        assert isinstance(diagram.inside[0].boxes[0], Tangle)
