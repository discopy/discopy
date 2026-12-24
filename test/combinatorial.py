import shutil

import pytest
from pytest import raises

from discopy import closed, comarkov, compact, symmetric
from discopy.python.finset import Permutation
from discopy.utils import AxiomError


def test_port_sides():
    from discopy.compact import Ty, Map as M
    X = Ty("X")
    ports = M.id(X).ports
    assert ports[0].side == "up"
    assert ports[1].side == "down"
    adjoint_ports = M.id(X.r).ports
    assert adjoint_ports[0].side == "up"
    assert adjoint_ports[1].side == "down"


def test_ports_is_cached():
    from discopy.compact import Ty, Box, Map as M
    X, Y = map(Ty, "XY")
    cm = M.from_box(Box("f", X, Y))
    assert cm.ports is cm.ports


def test_default_compact_setting():
    from discopy.compact import Ty, Box, Map as M
    X, Y = map(Ty, "XY")
    f = Box("f", X, Y)
    cm = M.from_box(f)
    assert isinstance(f, M.category)
    assert cm.has_dagger
    assert cm.to_hypergraph().category == M.category


def test_M_init():
    from discopy.compact import Ty, Map as M
    X, Y = map(Ty, "XY")
    with raises(ValueError):
        M(X, X, (), ())
    with raises(ValueError, match="involution"):
        M(X, X, (), (0, 1))
    with raises(ValueError):
        M(X, X, (), (0,))
    with raises(AxiomError):
        M(X @ Y, X @ Y, (), (1, 0, 3, 2))
    with raises(AxiomError):
        M(X, Y, (), (1, 0))


def test_repr_eq_and_hash():
    from discopy import combinatorial
    from discopy.compact import Ty, Box, Map as M
    from discopy.utils import factory_name

    X, Y = map(Ty, "XY")
    cm = M.from_box(Box("f", X, Y))
    with_metadata = M(cm.dom, cm.cod, cm.boxes, cm.edges, loops=(X, ))
    namespace = {}
    exec("from discopy import *", namespace)
    back = eval(repr(with_metadata), namespace)
    assert back == with_metadata
    assert back.loops == with_metadata.loops
    assert repr(cm).endswith("edges=(1, 0, 3, 2), loops=())")
    assert cm == M.from_box(Box("f", X, Y))
    assert cm != object()
    assert hash(cm) == hash(M.from_box(Box("f", X, Y)))

    class Map(combinatorial.Map):
        category = compact.Diagram

    assert repr(Map.id(X) @ Map.id(Y)).startswith(factory_name(Map) + "(")

    g = M.from_box(Box("g", Y, X))
    interchanged = (cm @ g).interchange(0, 1)
    assert interchanged.boxes != (cm @ g).boxes
    assert (cm @ g).to_hypergraph() == interchanged.to_hypergraph()


def test_id_and_tensor():
    from discopy.compact import Ty, Map as M, Hypergraph as H
    X, Y = map(Ty, "XY")
    assert M.id(X).edges == (1, 0)
    assert M.id(X).orientation == (1, 0)
    assert M.id(X).faces == (0, 1)
    assert M.id().tensor() == M.id()
    assert M.id(X).tensor(M.id(Y)) == M.id(X) @ M.id(Y)
    assert (M.id(X) @ M.id(Y)).to_hypergraph() == H.id(X @ Y)


def test_from_box_and_to_hypergraph():
    from discopy.compact import Ty, Box, Map as M
    X, Y, Z = map(Ty, "XYZ")
    f = Box("f", X, Y)
    cm = M.from_box(f)
    assert cm.edges == (1, 0, 3, 2)
    assert cm.orientation == (3, 2, 1, 0)
    assert cm.faces == (2, 3, 0, 1)
    assert cm.to_hypergraph() == f.to_hypergraph()

    multi_input = M.from_box(Box("g", X @ Y, Z))
    assert multi_input.orientation == Permutation.from_cycles(
        [(1, 0, 5), (2, 3, 4)], 6)


def test_eliminate_swaps():
    from discopy.compact import Ty, Id, Box

    X, Y, W, Z = map(Ty, "XYZW")

    diagram = Id(X @ Y).permute(1, 0).permute(1, 0)
    assert diagram != Id(X @ Y)  # there are swaps to eliminate
    assert diagram.to_map().to_diagram().normal_form() == Id(X @ Y)

    diagram = Id(X @ Y @ W @ Z).permute(2, 3, 0, 1).permute(2, 3, 0, 1)
    assert diagram != Id(X @ Y @ W @ Z)
    assert diagram.to_map().to_diagram().normal_form() == Id(X @ Y @ W @ Z)

    f, g = Box("f", X, Z), Box("g", Y, W)

    diagram = Id(X @ Y).permute(1, 0) >> g @ X\
        >> Id(W @ X).permute(1, 0) >> f @ W
    assert diagram.to_map().to_diagram() == X @ g >> f @ W
    assert diagram.to_map() == diagram.to_map().to_diagram().to_map()
    assert diagram.to_map() == diagram.to_hypergraph().to_diagram().to_map()


def test_states_decode_where_they_were():
    from discopy.symmetric import Ty, Box

    X, Y = map(Ty, "XY")
    state = Box("s", Ty(), Y)
    diagram = X @ state
    assert diagram.to_map().to_diagram() == diagram


def test_diagram_to_map():
    from discopy.monoidal import Ty, Box

    X, Y, Z = map(Ty, "XYZ")
    f, g = Box("f", X, Y), Box("g", Y, Z)
    assert (f >> g).to_map() == f.to_map() >> g.to_map()
    assert (f @ g).to_map() == f.to_map() @ g.to_map()


def test_symmetric_diagram_to_map_encodes_swap_as_wiring():
    from discopy import monoidal, symmetric

    x, y = map(symmetric.Ty, "xy")
    cm = symmetric.Id(x @ y).permute(1, 0).to_map()
    assert cm.dom == x @ y
    assert cm.cod == y @ x
    assert cm.boxes == ()
    assert cm.edges == (3, 2, 1, 0)

    with raises(AxiomError):
        X = monoidal.Ty("X")
        monoidal.Map(X @ X, X @ X, (), (3, 2, 1, 0)).to_diagram()
    X = symmetric.Ty("X")
    assert symmetric.Map(X @ X, X @ X, (), (3, 2, 1, 0))\
        == symmetric.Map.swap(X, X)

    x, y, z = map(monoidal.Ty, "xyz")
    f = monoidal.Box("f", x @ y, z)
    with raises(AxiomError):
        monoidal.Map(y @ x, z, (f, ), (3, 2, 1, 0, 5, 4)).to_diagram()


def test_diagram_to_map_structure_and_errors():
    from discopy import (
        balanced,
        braided,
        closed,
        compact,
        feedback,
        hypergraph,
        copydiscard,
        monoidal,
        pivotal,
        symmetric,
    )
    from discopy.combinatorial import Port, PortKind

    mx, my = map(monoidal.Ty, "xy")
    f = monoidal.Box("f", mx, my)
    assert f.to_map() == monoidal.Map.from_box(f)

    bx, by = map(braided.Ty, "xy")
    braid = braided.Braid(bx, by)
    assert monoidal.Map.from_diagram(braid).boxes == (braid, )

    sx, sy = map(symmetric.Ty, "xy")
    assert symmetric.Swap(sx, sy).to_map() == symmetric.Map.swap(sx, sy)
    for perm in (symmetric.Swap(sx, sy), symmetric.Permutation(
            sx @ sy @ sx, [2, 0, 1])):
        assert monoidal.Map.from_diagram(perm).boxes == (perm, )

    cx = compact.Ty("X")
    cup = compact.Cup(cx, cx.r)
    cap = compact.Cap(cx.r, cx)
    assert symmetric.Map.from_diagram(cup).boxes == (cup, )
    assert cup.to_map() == compact.Map.cups(cx, cx.r)
    assert cap.to_map() == compact.Map.caps(cx.r, cx)

    tx = feedback.monoidal.Ty("X")
    traced_box = feedback.monoidal.Box("f", tx, tx)
    # A planar trace is a box of the map, which a decoded map's trace is too.
    assert feedback.monoidal.Trace(traced_box).to_map().boxes == (
        feedback.monoidal.Trace(traced_box), )
    assert traced_box.to_map().trace().to_diagram()\
        == feedback.monoidal.Trace(traced_box)

    px, py = map(pivotal.Ty, "xy")
    pbox = pivotal.Box("f", px, py)
    boxes = pbox.transpose(left=True).transpose(left=False).to_map().boxes
    assert pbox in boxes  # the cups and caps of a planar category are boxes
    assert {pivotal.Cup, pivotal.Cap} <= set(map(type, boxes))
    assert pbox.to_map() == pivotal.Map.from_box(pbox)

    bx, by = map(balanced.Ty, "xy")
    bbox = balanced.Box("f", bx, by)
    assert bbox.to_map() == balanced.Map.from_box(bbox)

    cx, cy = map(closed.copydiscard.Ty, "xy")
    ev = closed.copydiscard.Eval(cy << cx)
    assert ev.to_map() == closed.copydiscard.Map.ev(cy, cx)
    assert ev.to_map().boxes == (ev, )
    loop = closed.copydiscard.Box("f", cx, cx)
    assert loop.to_map().trace() == closed.copydiscard.Map(
        closed.copydiscard.Ty(), closed.copydiscard.Ty(), (loop, ), (1, 0))

    mx = copydiscard.Ty("X")
    copy = copydiscard.Copy(mx, 2)
    assert copy.to_map() == copydiscard.Map.copy(mx, 2)

    fx = hypergraph.Ty("X")
    spider = hypergraph.Spider(1, 2, fx)
    assert copydiscard.Map.from_diagram(spider).boxes == (spider, )
    assert spider.to_map() == hypergraph.Map.spiders(1, 2, fx)

    x, y = map(compact.Ty, "xy")
    assert compact.Map.swap(x, y).to_hypergraph()\
        == compact.Map.category.swap(x, y).to_hypergraph()
    assert compact.Map.cups(x, x.r).dom == x @ x.r
    assert compact.Map.caps(x.r, x).cod == x.r @ x
    with raises(AxiomError):
        compact.Map.cups(x, y)
    with raises(AxiomError):
        compact.Map.caps(x, y)
    with raises(AxiomError):
        compact.Map(x, x.r, (), (1, 0))
    with raises(AxiomError):
        compact.Map.validate_wire(
            Port(PortKind.INPUT, 0, x, 0, "up"),
            Port(PortKind.COD, 0, x, 0, "down"))
    f = compact.Map.from_box(compact.Box("f", x, y))
    assert f.trace(0) is f
    with raises(ValueError, match="split"):
        f.trace(-1)
    with raises(ValueError):
        f.trace(2)

    X = monoidal.Ty("X")
    with raises(TypeError, match="Pregroup"):
        monoidal.Map.cups(X, X)
    with raises(TypeError, match="Pregroup"):
        monoidal.Map.caps(X, X)
    with raises(TypeError):
        compact.Map.cups(X, X)
    with raises(AxiomError):
        monoidal.Map(X @ X, monoidal.Ty(), (), (1, 0))
    with raises(AxiomError):
        monoidal.Map(monoidal.Ty(), X @ X, (), (1, 0))
    assert monoidal.Map.id(X).edges == (1, 0)
    f = monoidal.Box("f", X, X)
    g = monoidal.Box("g", X, X)
    with raises(AxiomError, match="has no traces"):
        monoidal.Map(
            monoidal.Ty(), monoidal.Ty(), (f, g), (3, 2, 1, 0)).to_diagram()
    s = monoidal.Box("s", monoidal.Ty(), monoidal.Ty())
    t = monoidal.Box("t", monoidal.Ty(), monoidal.Ty())
    assert monoidal.Map(
        monoidal.Ty(), monoidal.Ty(), (s, t), ()).to_diagram() == s >> t
    for module in [closed.copydiscard, feedback.monoidal, symmetric]:
        X = module.Ty("X")
        f = module.Box("f", X, X)
        g = module.Box("g", X, X)
        cycle = module.Map(
            module.Ty(), module.Ty(), (f, g), (3, 2, 1, 0))
        assert not cycle.is_acyclic

    X = feedback.monoidal.Ty("X")
    with raises(TypeError, match="Pregroup"):
        feedback.monoidal.Map.cups(X, X)
    with raises(TypeError, match="Pregroup"):
        feedback.monoidal.Map.caps(X, X)
    x, y = map(closed.copydiscard.Ty, "xy")
    assert closed.copydiscard.Map.ev(y, x).boxes == (
        closed.copydiscard.Map.category.ev(y, x), )

    X = copydiscard.Ty("X")
    assert copydiscard.Map.copy(X, 2).boxes == (
        copydiscard.Map.category.copy(X, 2), )
    assert copydiscard.Map.discard(X).boxes == (copydiscard.Map.category.copy(X, 0), )
    X = comarkov.Ty("X")
    assert comarkov.Map.merge(X, 2).boxes == (
        comarkov.Map.category.merge(X, 2), )
    assert comarkov.Map.noise(X).boxes == (
        comarkov.Map.category.merge(X, 0), )

    X = hypergraph.Ty("X")
    assert hypergraph.Map.spiders(1, 2, X).boxes == (
        hypergraph.Diagram.spiders(1, 2, X), )


def test_copy_is_the_map_of_the_copy_of_its_category():
    from discopy import copydiscard, tensor
    M, D = copydiscard.Map, copydiscard.Diagram
    x, y = map(copydiscard.Ty, "xy")
    assert M.copy(x, 1) == M.id(x)
    assert M.copy(x @ y) == D.copy(x @ y).to_map()
    assert M.discard(x @ y).boxes == (D.discard(x), D.discard(y))
    diagram = copydiscard.Box("f", x, x) @ y >> D.copy(x @ y)
    assert len(diagram.to_map().to_diagram().to_map().boxes) == 3
    x, y = map(comarkov.Ty, "xy")
    assert comarkov.Map.merge(x @ y)\
        == comarkov.Diagram.merge(x @ y).to_map()
    spiders = tensor.Map.spiders(1, 2, tensor.Dim(2, 3))
    assert {type(box) for box in spiders.boxes} == {tensor.Spider}


def test_rigid_handedness():
    from discopy import combinatorial, rigid

    M = combinatorial.Map[rigid.Diagram]
    x, y = map(rigid.Ty, "xy")

    assert M.cups(x, x.r).to_diagram() == rigid.Cup(x, x.r)
    assert M.caps(x.r, x).to_diagram() == rigid.Cap(x.r, x)
    with raises(AxiomError, match="pivotal"):
        M.cups(x.r, x)
    with raises(AxiomError, match="pivotal"):
        M.caps(x, x.r)
    with raises(AxiomError, match="has no swaps"):
        M.swap(x, y).to_diagram()

    cx = compact.Ty("X")
    assert compact.Map.cups(cx.r, cx).to_diagram()\
        == compact.Cup(cx.r, cx)
    assert compact.Map.caps(cx, cx.r).to_diagram()\
        == compact.Cap(cx, cx.r)


def test_cup_on_outputs_reads_them_left_to_right():
    """ A cup wired onto two outputs of a box reads them left to right, as
    a hypergraph does, though the map stores a box's outputs clockwise. """
    from discopy import combinatorial, pivotal, rigid
    from discopy.cospan.hypergraph import Hypergraph

    M, H = combinatorial.Map[rigid.Diagram], Hypergraph[rigid.Diagram]
    X, unit = rigid.Ty("X"), rigid.Ty()
    f, g = rigid.Box("f", unit, X @ X.r), rigid.Box("g", unit, X.r @ X)
    cup = f >> rigid.Cup(X, X.r)
    assert M(unit, unit, (f, ), (1, 0)).to_diagram() == cup
    assert (H.from_box(f) >> H.cups(X, X.r)).to_map().to_diagram() == cup
    with raises(AxiomError, match="pivotal"):
        M(unit, unit, (g, ), (1, 0))

    M = combinatorial.Map[pivotal.Diagram]
    X, unit = pivotal.Ty("X"), pivotal.Ty()
    f, g = pivotal.Box("f", unit, X @ X.r), pivotal.Box("g", unit, X.r @ X)
    assert M(unit, unit, (f, ), (1, 0)).to_diagram()\
        == f >> pivotal.Cup(X, X.r)
    assert M(unit, unit, (g, ), (1, 0)).to_diagram()\
        == g >> pivotal.Cup(X.r, X)


def test_only_to_diagram_needs_the_structure():
    from discopy import combinatorial, feedback, monoidal, pivotal

    X = monoidal.Ty("X")
    f = monoidal.Box("f", X, X)
    cycle = monoidal.Map(X, X, (f, ), (3, 2, 1, 0))
    assert not cycle.is_acyclic
    with raises(AxiomError, match="has no traces"):
        cycle.to_diagram()

    tx = feedback.monoidal.Ty("X")
    loop = feedback.monoidal.Map(
        tx, tx, (feedback.monoidal.Box("f", tx, tx), ), (3, 2, 1, 0))
    assert not loop.is_acyclic

    class Planar(symmetric.Diagram):
        """ A category with adjoint types but no cups or caps. """
        ob = pivotal.Ty

    P = pivotal.Ty("P")
    cup = combinatorial.Map[Planar](P @ P.r, pivotal.Ty(), (), (1, 0))
    assert not cup.is_monogamous
    with raises(AxiomError, match="has no cups or caps"):
        cup.to_diagram()


def test_explicit_trace_on_a_subclass():
    from discopy import combinatorial
    from discopy.feedback import symmetric as sym
    from discopy.utils import category

    @category
    class Recipe(sym.Diagram):
        """ A user subclass of a symmetric category, on its types. """
        ob = sym.Ty

    class Step(sym.Box, Recipe):
        """ A box in a recipe. """

    class Reduce(sym.Trace, Step):
        """ A recipe knows how to feed one of its outputs back. """

    Recipe.Trace = Reduce
    X = sym.Ty("X")
    f = Step("f", X, X)

    traced = combinatorial.Map[Recipe].from_box(f).trace()
    assert traced.to_diagram() == Reduce(f, False)
    assert f.to_hypergraph().trace().to_diagram() == Reduce(f, False)

    Recipe.Trace = sym.Trace
    with raises(TypeError, match="Expected .*Recipe, got feedback.symmetric.Trace"):
        combinatorial.Map[Recipe].from_box(f).trace().to_diagram()


def test_composed_snakes_are_reordered_on_downgrade():
    X = compact.Ty("X")
    f, g = compact.Box("f", X, X), compact.Box("g", X, X)
    snakes = f.transpose(left=True) >> g.transpose(left=True)

    cm = snakes.to_map()
    assert not cm.is_monogamous and cm.is_acyclic
    assert not cm.is_topologically_ordered and not cm.is_causal
    assert cm.topological_order().boxes == (g, f)
    once = cm.to_diagram().to_map()
    assert once.to_diagram().to_map() == once
    assert snakes.to_hypergraph().to_diagram().to_map().to_hypergraph()\
        == once.to_hypergraph()


def test_unordered_boxes_are_reordered_on_downgrade():
    from discopy import symmetric as sym

    X = sym.Ty("X")
    f, g = sym.Box("f", X, X), sym.Box("g", X, X)
    unordered = sym.Map(X, X, (f, g), [3, 4, 5, 0, 1, 2])
    assert unordered.is_acyclic and not unordered.is_topologically_ordered
    assert unordered.to_diagram() == g >> f


@pytest.mark.parametrize(
    "module",
    [
        compact,
        closed.copydiscard,
        closed.symmetric,
        closed.monoidal,
    ]
)
def test_curry_uncurry_roundtrip(module):
    x, y, z = map(module.Ty, "xyz")
    f = module.Box("f", x @ y, z)
    cmap = f.to_map()

    assert cmap.curry(n=0).uncurry(n=0) == cmap
    with raises(ValueError):
        cmap.curry(n=3)
    with raises(ValueError):
        cmap.uncurry(n=2)

    if module is compact:
        assert cmap.curry().uncurry() == cmap
        assert cmap.curry(left=True).uncurry(left=True) == cmap
        assert cmap.curry(n=2, left=True).uncurry(n=2, left=True) == cmap
        return

    right = cmap.curry(left=False)
    assert right.dom == y
    assert right.cod == x >> z
    assert right.boxes == (module.Diagram.Curry(f, 1, False), )
    assert f.curry(left=False).to_map() == right

    left = cmap.curry(left=True)
    assert left.dom == x
    assert left.cod == z << y
    assert left.boxes == (module.Diagram.Curry(f, 1, True), )
    assert f.curry(left=True).to_map() == left
    assert cmap.curry() == left, "curry defaults to the left, see #560"

    h = module.Box("h", y, x >> z)
    uncurried = h.to_map().uncurry(left=False)
    assert uncurried.dom == x @ y
    assert uncurried.cod == z
    assert uncurried.boxes == (
        h, module.Diagram.Eval(x >> z, left=False))
    assert h.uncurry(left=False).to_map() == uncurried

    W = module.Ty("W")
    k = module.Box("k", x @ y @ z, W)
    right_two = k.to_map().curry(n=2, left=False).uncurry(n=2, left=False)
    assert right_two.dom == x @ y @ z
    assert right_two.cod == W
    assert right_two.boxes == (
        module.Diagram.Curry(k, 2, False),
        module.Diagram.Eval(x @ y >> W, left=False))

    left_two = k.to_map().curry(n=2, left=True).uncurry(
        n=2, left=True)
    assert left_two.dom == x @ y @ z
    assert left_two.cod == W
    assert left_two.boxes == (
        module.Diagram.Curry(k, 2, True),
        module.Diagram.Eval(W << y @ z, left=True))

    right_nested = k.to_map().curry(left=False).curry(
        left=False).uncurry(n=2, left=False)
    assert right_nested.dom == x @ y @ z
    assert right_nested.cod == W

    left_nested = k.to_map().curry(left=True).curry(
        left=True).uncurry(n=2, left=True)
    assert left_nested.dom == x @ y @ z
    assert left_nested.cod == W

    with raises(ValueError):
        k.to_map().curry(n=2, left=False).uncurry(left=False)


def test_trace():
    from discopy.compact import Ty, Box, Map as M

    X, Y = map(Ty, "XY")
    assert M.id(X).trace().loops == (X, )
    assert M.id(X).trace(left=True).loops == (X, )
    assert M.swap(X, X).trace() == M.id(X)

    f = M.from_box(Box("f", X @ Y, X @ Y))
    right_trace = f.trace()
    assert right_trace.dom == X
    assert right_trace.cod == X
    assert right_trace.boxes == f.boxes

    left_trace = f.trace(left=True)
    assert left_trace.dom == Y
    assert left_trace.cod == Y
    assert left_trace.boxes == f.boxes

    with raises(AxiomError):
        M.from_box(Box("g", X, Y)).trace()

    closed_component = M.from_box(Box("h", X, X)).trace()
    assert closed_component.dom == Ty()
    assert closed_component.cod == Ty()
    assert len(closed_component.boxes) == 1
    assert closed_component.edges == (1, 0)
    assert closed_component.loops == ()
    assert closed_component.boundary_cycle == ()
    assert closed_component.n_vertices == 1
    assert closed_component.euler_characteristic == 2
    assert closed_component.is_planar


def test_make_causal_cuts_every_backward_wire_at_once():
    from discopy.feedback import symmetric
    X = symmetric.Ty("X")
    f, g = symmetric.Box("f", X @ X, X @ X), symmetric.Box("g", X, X)
    cmap = (f.to_map() >> g.to_map() @ X).trace(2)
    assert not cmap.is_acyclic
    assert cmap.make_causal().boxes == (
        symmetric.Trace(symmetric.Trace(f >> g @ X)), )
    assert cmap.to_diagram().to_map() == cmap


def test_make_causal_cuts_only_the_wires_on_a_cycle():
    """ Beside a scalar loop, boxes merely out of order are reordered rather
    than traced, see B71 of #31. """
    from discopy.feedback import symmetric
    X = symmetric.Ty("X")
    f, g = symmetric.Box("f", X, X), symmetric.Box("g", X, X)
    unordered = symmetric.Map(X, X, (f, g), [3, 4, 5, 0, 1, 2])
    loop = symmetric.Map(symmetric.Ty(), symmetric.Ty(), (), (), loops=(X, ))
    assert (unordered @ loop).make_causal().boxes\
        == (symmetric.Trace(g @ X >> f @ X), )
    h = symmetric.Box("h", X @ X, X @ X)
    cycles = (h.to_map() >> g.to_map() @ X).trace(2) @ unordered
    decoded = cycles.to_diagram()
    assert str(decoded)\
        == "Trace(Trace(X @ h >> g @ X @ X >> X @ g @ X >> f @ X @ X))"
    assert decoded.to_hypergraph() == cycles.to_hypergraph()


def test_scalar_box():
    from discopy.compact import Ty, Box, Map as M

    s = Box("s", Ty(), Ty())
    cm = M.from_box(s)
    assert cm.edges == ()
    assert cm.orientation == ()
    assert cm.faces == ()
    assert cm.euler_characteristic == 2
    assert cm.is_scalar
    assert cm.is_planar
    assert cm.to_hypergraph() == s.to_hypergraph()


def test_zipping_cups_and_caps():
    """
    │ ╭─╮ ╭─╮ ╭─╮ ╭─╮    │
    │ │ │ │ │ │ │ │ │  = │
    ╰─╯ ╰─╯ ╰─╯ ╰─╯ │    │
    """

    from discopy.compact import Ty, Diagram as D, Map as M

    X, Y = map(Ty, "XY")

    def zipping_expr(c, z):
        id, cup, cap = c.id(z), c.cups(z, z.r), c.caps(z.r, z)
        return id @ cap @ cap @ cap @ cap >> cup @ cup @ cup @ cup @ id

    assert zipping_expr(D, X).to_map() == zipping_expr(M, X) == M.id(X)
    assert zipping_expr(D, X @ Y).to_map()\
        == zipping_expr(M, X @ Y) == M.id(X @ Y)


def test_scalar_is_not_eliminated():
    from discopy.compact import Ty, Diagram as D, Map as M

    X = Ty("X")
    scalar_map = M.caps(X.r, X) >> M.cups(X.r, X)
    scalar_dgm = D.caps(X.r, X) >> D.cups(X.r, X)

    assert scalar_map != M.id()
    assert scalar_map.loops == (X,)
    assert scalar_map.euler_characteristic == 0
    assert scalar_map.is_scalar
    assert scalar_map.is_planar
    assert (D.caps(X.r, X) >> D.cups(X.r, X)).to_map() == scalar_map
    assert scalar_map.to_hypergraph() == scalar_dgm.to_hypergraph()


def test_connected_components_of_loops():
    from discopy.compact import Ty, Map as M

    X, Y = map(Ty, "XY")
    loops = (M.caps(X.r, X) >> M.cups(X.r, X))\
        @ (M.caps(Y.r, Y) >> M.cups(Y.r, Y))
    assert loops.loops == (X, Y)
    components = loops.connected_components
    assert len(components) == 2
    assert tuple(c.loops for c in components) == ((X,), (Y,))


def test_hypergraph_to_map():
    from discopy import compact, hypergraph

    x, y = map(compact.Ty, "xy")
    f = compact.Box("f", x, y).to_hypergraph()
    assert f.to_map().to_hypergraph() == f

    fx = hypergraph.Ty("X")
    assert hypergraph.Hypergraph.spiders(1, 2, fx).to_map()\
        == hypergraph.Map.spiders(1, 2, fx)


def test_then():
    from discopy.compact import Ty, Box, Map as M

    X, Y, Z, W = map(Ty, "XYZW")
    f, g, h = [
        M.from_box(box) for box in [
            Box("f", X, Y), Box("g", Y, Z), Box("h", Z, W)]
    ]
    assert ((f >> g) >> h) == (f >> (g >> h))
    assert (f >> M.id(Y)) == f
    assert (M.id(X) >> f) == f
    assert (f >> g).to_hypergraph() == f.to_hypergraph() >> g.to_hypergraph()
    with raises(AxiomError):
        f >> f


def test_tensor():
    from discopy.compact import Ty, Box, Map as M

    X, Y, Z = map(Ty, "XYZ")
    f = M.from_box(Box("f", X, Y))
    g = M.from_box(Box("g", Y, Z))
    assert (f @ g).to_hypergraph() == f.to_hypergraph() @ g.to_hypergraph()
    assert (f @ M.id()) == f
    assert (M.id() @ f) == f


@pytest.mark.parametrize(
    "module",
    [
        symmetric,
        compact,
        closed.copydiscard,
    ]
)
def test_interchange(module):
    Ty, Box, M = module.Ty, module.Box, module.Map

    # interchange of independent boxes
    X, Y, Z, W, A, B = map(Ty, "XYZWAB")
    f, g, h = Box("f", X, Y), Box("g", Z, W), Box("h", A, B)
    cm = M.from_box(f) @ M.from_box(g) @ M.from_box(h)
    swapped = cm.interchange(0, 2)
    assert swapped.boxes == (h, g, f)
    assert swapped.dom == cm.dom
    assert swapped.cod == cm.cod
    assert swapped.edges == Permutation.from_transpositions(
        [(0, 7), (1, 5), (2, 3), (4, 11), (6, 10), (8, 9)],
        12,
    )
    assert swapped != cm
    assert swapped.interchange(2, 0) == cm
    with raises(IndexError):
        cm.interchange(0, 3)

    f, g = Box("f", X, Y), Box("t", Y, Z)
    cm = M.from_box(f) >> M.from_box(g)
    assert cm.is_causal
    unordered = cm.interchange(0, 1)
    assert unordered.boxes == (g, f)
    assert not unordered.is_topologically_ordered
    assert unordered.topological_order() == cm


def test_plug_input():
    from discopy.compact import Ty, Box, Map as M

    X, Y, Z = map(Ty, "XYZ")
    direct = M.id(X).plug_input(0, Box("lambda", X, Y @ X), Y)
    assert direct.dom == Ty()
    assert direct.cod == Y
    assert direct.orientation == Permutation.from_cycles(
        [(0, 1, 2), (3,)], 4)

    f = M.from_box(Box("f", Z, X))
    indirect = f.plug_input(0, Box("lambda", X, Y @ Z), Y)
    assert indirect.dom == Ty()
    assert indirect.cod == Y
    assert len(indirect.boxes) == 2

    right_root = M.id(X).plug_input(
        0, Box("lambda", X, X @ Y), Y, root_index=1)
    assert right_root.dom == Ty()
    assert right_root.cod == Y
    with raises(ValueError, match="range"):
        f.plug_input(-1, Box("lambda", X, Y @ Z), Y)
    with raises(ValueError, match="range"):
        f.plug_input(0, Box("lambda", X, Y @ Z), Y, root_index=2)
    with raises(ValueError, match="expected a box"):
        f.plug_input(0, Box("bad", Ty(), Y @ Z), Y)


def test_tensor_then():
    from discopy.compact import Ty, Box, Map as M

    X, Y, Z, A, B = map(Ty, "XYZAB")
    f1 = M.from_box(Box("f1", X, Y))
    f2 = M.from_box(Box("f2", Y, Z))
    g = M.from_box(Box("g", A, B))
    assert ((f1 >> f2) @ g).to_hypergraph() == (
        f1.to_hypergraph() >> f2.to_hypergraph()
    ) @ g.to_hypergraph()


def test_then_tensor():
    from discopy.compact import Ty, Box, Map as M
    x1, x2, y1, y2, z = map(Ty, ["x1", "x2", "y1", "y2", "z"])
    f1 = M.from_box(Box("f1", x1, y1))
    f2 = M.from_box(Box("f2", x2, y2))
    g = M.from_box(Box("g", y1 @ y2, z))
    assert ((f1 @ f2) >> g).to_hypergraph() == (
        f1.to_hypergraph() @ f2.to_hypergraph()
    ) >> g.to_hypergraph()


def test_euler_characteristic():
    from discopy import closed, compact

    x, y = map(closed.copydiscard.Ty, "xy")
    assert closed.copydiscard.Map.id().is_planar
    wire = closed.copydiscard.Map.id(x)
    box = closed.copydiscard.Map.from_box(closed.copydiscard.Box("f", x, y))
    assert wire.faces == Permutation.from_cycles([(0,), (1,)], 2)
    assert wire.n_vertices == 1
    assert wire.n_edges == 1
    assert wire.n_faces == 2
    assert wire.euler_characteristic == 2
    assert wire.is_planar
    assert box.faces == Permutation.from_cycles([(0, 2), (1, 3)], 4)
    assert box.n_vertices == 2
    assert box.n_edges == 2
    assert box.n_faces == 2
    assert box.euler_characteristic == 2
    assert not box.is_scalar
    assert box.is_planar

    cx, cy = map(compact.Ty, "xy")
    cbox = compact.Box("f", cx, cy).to_map()
    scalar = compact.Map.caps(cx.r, cx) >> compact.Map.cups(cx.r, cx)
    assert scalar.euler_characteristic == 0
    assert scalar.is_scalar
    assert scalar.is_planar
    assert (cbox @ scalar).is_planar
    assert not (cbox @ scalar).is_scalar
    with raises(ValueError):
        (cbox @ scalar).euler_characteristic
    components = (cbox @ scalar).connected_components
    assert components == [cbox, scalar]

    s = compact.Box("s", compact.Ty(), compact.Ty()).to_map()
    t = compact.Box("t", compact.Ty(), compact.Ty()).to_map()
    assert (s @ t).connected_components == [s, t]
    assert compact.Map.id().connected_components == [compact.Map.id()]


def test_scalars_are_closed_under_tensor():
    """A scalar is an endomorphism of the unit, so a tensor of them is one."""
    from discopy.compact import Ty, Box, Map

    X = Ty("X")
    loop = Map.caps(X.r, X) >> Map.cups(X.r, X)
    box = Box("s", Ty(), Ty()).to_map()
    assert loop.is_scalar and box.is_scalar
    assert (loop @ box).is_scalar
    assert (box @ box).is_scalar
    assert not Map.id(X).is_scalar
    assert not Box("f", X, X).to_map().is_scalar


def test_genus():
    from discopy import compact, symmetric

    x, y = map(symmetric.Ty, "xy")
    f = symmetric.Box("f", x @ y, x @ y).to_map()
    assert f.genus == 0
    assert f.is_planar

    crossed = (symmetric.Swap(y, x) >> symmetric.Box("f", x @ y, x)).to_map()
    assert crossed.euler_characteristic == 0
    assert crossed.genus == 1
    assert not crossed.is_planar

    cx, cy = map(compact.Ty, "xy")
    scalar = compact.Map.caps(cx.r, cx) >> compact.Map.cups(cx.r, cx)
    assert scalar.euler_characteristic == 0
    assert scalar.genus == 0
    assert scalar.is_planar

    torus = (compact.Swap(cy, cx) >> compact.Box("f", cx @ cy, cx)).to_map()
    assert torus.genus == 1
    assert not (torus @ scalar).is_planar
    with raises(ValueError):
        (torus @ scalar).genus

    # A disconnected map has no genus even with nothing to subdivide.
    loops = compact.Map(compact.Ty(), compact.Ty(), (), [], loops=(cx, cy))
    assert loops.n_vertices == 0
    with raises(ValueError):
        loops.genus


def test_draw_plain_path(tmp_path):
    if shutil.which("dot") is None:
        pytest.skip("needs the graphviz dot binary")
    f = compact.Box("f", compact.Ty("X"), compact.Ty("Y")).to_map()
    for fmt in ("dot", "svg"):
        path = tmp_path / f"f.{fmt}"
        for _ in range(2):  # A plain path saves, overwriting silently.
            f.draw(path=path, show=False)
        assert path.exists()


def test_boxes_with_no_domain_decode_in_their_face():
    """ A state or a cap decodes in the gap of the scan that is its face,
    rather than on the right, see B71 of #31. """
    from discopy import monoidal, pivotal, rigid
    from fixtures.diagrams import random_diagram

    for module in (monoidal, rigid, pivotal, symmetric, compact):
        x, y = map(module.Ty, "xy")
        s, e = module.Box("s", module.Ty(), y), module.Box("e", y @ x, x)
        for diagram in (s @ x, x @ s, s @ x >> e, x @ s @ x >> x @ e):
            assert diagram.to_map().to_diagram() == diagram
    x, y = map(rigid.Ty, "xy")
    transpose = rigid.Box("f", x, y).transpose()
    assert transpose.to_map().to_diagram() == transpose
    X = pivotal.Ty("X")
    for diagram in (pivotal.Cap(X, X.r) @ X, X @ pivotal.Cap(X, X.r)):
        assert diagram.to_map().to_diagram() == diagram
    snake = compact.Box("f", compact.Ty("X"), compact.Ty("Y")).transpose(
        left=True)
    assert snake.to_map().to_diagram() == snake
    for module in (monoidal, rigid, pivotal):
        for seed in range(20):
            diagram, functor = random_diagram(module, seed, n_layers=6)
            assert functor(diagram.to_map().to_diagram()) == functor(diagram)


def test_curry_is_wiring_only_when_the_category_is_compact():
    from discopy import pivotal, rigid

    for module in (closed.monoidal, closed.symmetric, closed.copydiscard):
        x, y, z = map(module.Ty, "xyz")
        f = module.Box("f", x @ y, z)
        curried = f.to_map().curry(left=False)
        assert curried.boxes == (module.Diagram.Curry(f, 1, False), )
        assert curried.uncurry(left=False) != f.to_map()

    x, y, z = map(compact.Ty, "xyz")
    f = compact.Box("f", x @ y, z)
    curried = f.to_map().curry(left=True)
    assert curried.boxes == (f, ) and not curried.is_monogamous
    assert curried.uncurry(left=True) == f.to_map()

    for module in (rigid, pivotal):  # planar, so the caps are boxes
        x, y, z = map(module.Ty, "xyz")
        f = module.Box("f", x @ y, z)
        assert f.to_map().curry(left=True).boxes == (module.Cap(y, y.l), f)
        assert f.to_map().curry(left=False).boxes == (module.Cap(x.r, x), f)
        assert f.to_map().curry().uncurry() != f.to_map()


def test_from_glued_agrees_with_folding():
    from discopy.compact import Ty, Box, Cup, Cap, Swap, Diagram, Map as M
    X, Y = map(Ty, "XY")
    f, g, h = Box("f", X, Y), Box("g", Y @ Y, X), Box("h", X, Y @ Y)
    diagrams = [
        Diagram.id(X),
        f,
        f >> f.dagger(),
        h >> g,
        f @ Diagram.id(X),
        Diagram.id(X) @ f,
        h >> Swap(Y, Y) >> g,
        Diagram.id(X) @ Cap(X.r, X) >> Cup(X, X.r) @ Diagram.id(X),
        Cap(X.r, X) >> Cup(X.r, X),
        Box("k", X, Y @ Y.r) >> Cup(Y, Y.r),
    ]
    for diagram in diagrams:
        folded = M.functor(
            ob_map=lambda typ: typ, ar_map=M.from_box,
            dom=Diagram, cod=M)(diagram)
        assert diagram.to_map() == folded


def test_from_glued_multi_box_layer():
    from discopy.symmetric import Ty, Box, Layer, Diagram, Map as M
    X, Y = map(Ty, "XY")
    f, g = Box("f", X, Y @ Y), Box("g", Y, X)
    layered = Diagram(
        inside=(Layer(Ty(), f, Ty(), g, Ty()), ), dom=X @ Y, cod=Y @ Y @ X)
    assert layered.to_map() == (f @ Y >> Y @ Y @ g).to_map()


def test_from_glued_loops():
    from discopy.compact import Ty, Map as M
    X, Y = map(Ty, "XY")
    scalar = M.from_glued(Ty(), Ty(), [
        (M.caps(X.r, X), 0), (M.cups(X.r, X), 0)])
    assert scalar.loops == (X, ) and scalar.boxes == ()
    two = M.from_glued(Ty(), Ty(), [
        (M.caps(X.r, X), 0), (M.caps(Y.r, Y), 2),
        (M.cups(Y.r, Y), 2), (M.cups(X.r, X), 0)])
    assert two.loops == (X, Y)


def test_loops_are_a_multiset():
    from discopy.compact import Ty, Box, Cup, Cap, Diagram, Map as M
    X, Y = map(Ty, "XY")
    assert M(Ty(), Ty(), (), (), loops=(Y, X, Y)).loops == (X, Y, Y)
    a, b = (M.caps(t.r, t) >> M.cups(t.r, t) for t in (X, Y))
    assert a @ b == b @ a and hash(a @ b) == hash(b @ a)
    f, g = Box("f", X, X).to_map() @ a, Box("g", X, X).to_map() @ b
    assert (f >> g).dagger() == g.dagger() >> f.dagger()
    nested = Cap(X.r, X) >> X.r @ Cap(Y.r, Y) @ X\
        >> X.r @ Cup(Y.r, Y) @ X >> Cup(X.r, X)
    assert nested.to_map() == M.functor(
        ob_map=lambda typ: typ, ar_map=M.from_box,
        dom=Diagram, cod=M)(nested)
    loop = Cap(X.r, X) >> Cup(X.r, X)
    h = Box("h", X, X)
    two = h >> loop @ X >> h >> Cap(Y.r, Y) @ X >> Cup(Y.r, Y) @ X
    assert two.dagger().to_map() == two.to_map().dagger()


def test_logical_order():
    from discopy.compact import Map as M
    assert M.logical_order(2, 3) == (0, 1, 4, 3, 2)
    assert M.logical_order(0, 0) == () and M.logical_order(1, 0) == (0, )


def test_from_wiring():
    from discopy.symmetric import Ty, Box, Map as M
    X = Ty("X")
    f = Box("f", X, X)
    with raises(TypeError):
        M.from_wiring(("f", ), [])
    with raises(ValueError, match="has no port"):
        M.from_wiring((f, ), [((0, 0), (0, 2))])
    for box_index in (-1, 1):
        with raises(ValueError, match="no box"):
            M.from_wiring((f, ), [((0, 0), (box_index, 1))])
    with raises(ValueError, match="wired to itself"):
        M.from_wiring((f, ), [((0, 0), (0, 0))])
    with raises(ValueError, match="wired twice"):
        M.from_wiring((f, f), [((0, 0), (0, 1)), ((0, 0), (1, 1))])
    with raises(ValueError, match="left unwired"):
        M.from_wiring((f, f), [((0, 0), (0, 1))])
    with raises(ValueError, match="has no port"):
        M.from_wiring((f, ), [((0, 0.5), (0, 1))])
    with raises(ValueError, match="no box"):
        M.from_wiring((f, ), [((0.0, 0), (0, 1))])
    closed = M.from_wiring((f, f), [((0, 0), (1, 1)), ((0, 1), (1, 0))])
    assert closed.n_ports == 4 and closed.is_monogamous
    assert closed.dom == closed.cod == Ty() and closed.boxes == (f, f)
    assert closed == (M.from_box(f) >> M.from_box(f)).trace()


def test_from_wiring_reads_numpy_integers_as_indices():
    import numpy as np
    from discopy.symmetric import Ty, Box, Map as M
    f = Box("f", Ty("X"), Ty("X"))
    wires = [((0, 0), (1, 1)), ((0, 1), (1, 0))]
    assert M.from_wiring((f, f), np.array(wires)) \
        == M.from_wiring((f, f), wires)


def test_cups_and_caps_decode_with_their_legs_in_scan_order():
    """ A cup's or cap's legs go in the order their readers sit in the scan,
    so decoding adds no swap the diagram did not have, see #139. """
    from fixtures.diagrams import bent_wires
    for diagram in bent_wires():
        assert diagram.to_map().to_diagram() == diagram


def test_to_diagram_routes_with_one_permutation():
    """ Each routing step of the decoder is one :class:`Permutation` layer
    rather than a staircase of swaps, so a permutation round-trips to itself
    and the plumbing of a decoded diagram never spans two consecutive layers,
    see discopy/discopy#539. """
    from fixtures.diagrams import random_diagram

    x, y, z, w = map(symmetric.Ty, "xyzw")
    perm = symmetric.Permutation(x @ y @ z, [2, 0, 1])
    g = symmetric.Box("g", z @ x @ y, w)
    assert perm.to_swaps().to_map().to_diagram() == perm
    assert (perm.to_swaps() >> g).to_map().to_diagram() == perm >> g

    for module in (symmetric, compact):
        for seed in range(10):
            diagram, functor = random_diagram(module, seed)
            decoded = diagram.to_map().to_diagram()
            assert functor(decoded) == functor(diagram)
            plumbing = [layer.is_plumbing for layer in decoded.inside]
            assert not any(a and b for a, b in zip(plumbing, plumbing[1:]))


def test_to_diagram_of_a_concrete_category_uses_its_permutation():
    """ A category without a native permutation box routes its wires with
    its own ``permutation``, through the default
    :meth:`discopy.abc.SymmetricCategory.from_permutation`. """
    from discopy import combinatorial
    from discopy.abc import Nat
    from discopy.matrix import Matrix
    from discopy.tensor import Dim, Tensor

    for category, dom in ((Tensor, Dim(2, 3, 4)), (Matrix[int], Nat(3))):
        for perm in ([1, 0, 2], [2, 0, 1]):
            assert combinatorial.Map[category].permutation(perm, dom).to_diagram()\
                == category.permutation(perm, dom)


def test_permutation_is_one_involution():
    from discopy.abc import SymmetricCategory
    from discopy.symmetric import Ty, Diagram, Equation, Map as M
    from discopy.tensor import Dim, Diagram as T, Map as TM
    X, Y, Z = map(Ty, "XYZ")
    cases = [
        ([], []),
        ([0], [X]),
        ([1, 0], [X, Y @ Z]),
        ([2, 0, 1], [X, Y, Z]),
        ([3, 1, 0, 2], [X @ Y, Z, X, Y @ Y @ Z])]
    for xs, doms in cases:
        direct, swaps = M.permutation(xs, doms), Diagram.permutation(xs, doms)
        assert direct.boxes == () and direct.n_ports == 2 * len(direct.dom)
        assert direct == swaps.to_map()
        assert direct == SymmetricCategory.permutation.__func__(M, xs, doms)
        assert Equation(direct.to_diagram(), swaps)
        inverse = M.permutation(
            [xs.index(j) for j in range(len(xs))], [doms[X] for X in xs])
        assert direct >> inverse == M.id(direct.dom)
    assert M.permutation(range(3), X @ Y @ Z) == M.id(X @ Y @ Z)
    dims = [Dim(2), Dim(3), Dim(4)]
    assert TM.permutation([2, 0, 1], dims).eval(dtype=float)\
        == T.permutation([2, 0, 1], dims).eval(dtype=float)
    with raises(ValueError):
        M.permutation([0, 0], [X, Y])


def test_from_diagram_reads_the_perm_of_a_permutation(monkeypatch):
    """ The image of a permutation box is read from its ``perm`` rather than
    by mapping it wire by wire with :meth:`Map.swap` or
    :meth:`Map.permutation`, and is still the image of the functor. """
    from discopy.compact import Ty, Box, Diagram, Permutation, Swap, Map as M
    X, Y, Z = map(Ty, "XYZ")
    functor = M.functor(
        ob_map=lambda typ: typ, ar_map=M.from_box, dom=Diagram, cod=M)
    perm = Permutation(X.r @ Y @ Z, [2, 0, 1])
    diagrams = [
        perm, X @ perm @ Y, perm >> Box("f", Z @ X.r, Y) @ Y,
        perm.to_swaps(), Swap(X, Y.r), perm >> perm.dagger()]
    images = list(map(functor, diagrams))

    def wire_by_wire(*_):
        raise AssertionError
    monkeypatch.setattr(M, "swap", wire_by_wire)
    monkeypatch.setattr(M, "permutation", wire_by_wire)
    assert [diagram.to_map() for diagram in diagrams] == images
    nat = symmetric.Diagram.from_permutation([2, 0, 1])
    assert nat.to_map() == symmetric.Map.functor(
        ob_map=lambda typ: typ, ar_map=symmetric.Map.from_box,
        dom=symmetric.Diagram, cod=symmetric.Map)(nat)


def test_Map_to_tree():
    from discopy.utils import dumps, loads
    X = compact.Ty("X")
    f = compact.Box("f", X, X @ X)
    cmaps = [
        compact.Map.caps(X, X.r) >> f.to_map() @ X.r,
        compact.Map.id(X).trace(), f.to_map().trace(),
        symmetric.Swap(*map(symmetric.Ty, "xy")).to_map(),
        closed.copydiscard.Box("f", closed.copydiscard.Ty("X"), closed.copydiscard.Ty("Y")).to_map().curry()]
    for cmap in cmaps:
        loaded = loads(dumps(cmap))
        assert loaded == cmap and type(loaded) is type(cmap)
        assert loaded.category is cmap.category
        assert loaded.loops == cmap.loops


def test_Map_to_tree_over_a_parameterised_category():
    from discopy import tensor, combinatorial
    from discopy.tensor import Dim
    from discopy.utils import dumps, loads
    swap = combinatorial.Map[tensor.Diagram[complex]].swap(Dim(2), Dim(3))
    loaded = loads(dumps(swap))
    assert loaded == swap and loaded.category is tensor.Diagram[complex]


def test_trace_takes_the_keyword_form():
    from discopy.compact import Ty, Box, Map as M
    X, Y = map(Ty, "XY")
    f = M.from_box(Box("f", X @ Y, X @ Y))
    assert f.trace() == f.trace(mem=Y) == f.trace(cod=X)
    assert f.trace(left=True) == f.trace(dom=Y, cod=Y, mem=X, left=True)
    with raises(TypeError):
        f.trace(1, mem=Y)
    with raises(AxiomError):
        f.trace(mem=X)


def random_planar(rng, size):
    from discopy.monoidal import Ty, Box, Diagram
    X = Ty("X")
    diagram = Diagram.id(X ** rng.randint(0, 2))
    for i in range(size):
        width, arity = len(diagram.cod), rng.randint(0, 2)
        arity = min(arity, width)
        coarity = rng.randint(0 if arity else 1, 2)
        offset = rng.randint(0, width - arity)
        box = Box(f"b{i}", X ** arity, X ** coarity)
        diagram >>= X ** offset @ box @ X ** (width - arity - offset)
    return diagram


def test_sweep_decodes_planar_maps():
    import random
    rng = random.Random(0)
    for _ in range(300):
        diagram = random_planar(rng, rng.randint(0, 6))
        cmap = diagram.to_map()
        order = list(range(len(cmap.boxes)))
        rng.shuffle(order)
        decoded = cmap.reorder(order).to_diagram().to_map()
        assert decoded.reorder(
            decoded.boxes.index(box) for box in diagram.boxes) == cmap
        if len(cmap.connected_components) <= 1:
            assert decoded.to_diagram().normal_form()\
                == diagram.normal_form()


def every_layering(dom, vertices, cod, cut=None, placed=frozenset()):
    cut = list(dom) if cut is None else cut
    if len(placed) == len(vertices):
        return cut == list(cod)
    for vertex, (inputs, outputs) in enumerate(vertices):
        if vertex in placed:
            continue
        offsets = [i for i in range(len(cut) + 1 - len(inputs))
                   if tuple(cut[i:i + len(inputs)]) == inputs]
        for i in offsets if inputs else range(len(cut) + 1):
            if every_layering(
                    dom, vertices, cod, cut[:i] + list(outputs)
                    + cut[i + len(inputs):], placed | {vertex}):
                return True
    return False


def test_sweep_meets_a_map_iff_some_layering_does():
    import random
    from discopy.monoidal import Map
    rng = random.Random(1)
    for _ in range(1000):
        shapes = [(rng.randint(0, 2), rng.randint(0, 2)) for _ in range(4)]
        starts = [("dom", i) for i in range(rng.randint(0, 2))] + [
            (v, j) for v, (_, b) in enumerate(shapes) for j in range(b)]
        n_cod = len(starts) - sum(a for a, _ in shapes)
        if n_cod < 0:
            continue
        ends = [(v, i) for v, (a, _) in enumerate(shapes)
                for i in range(a)] + [("cod", j) for j in range(n_cod)]
        rng.shuffle(ends)
        wire = dict(zip(ends, starts))
        vertices = [(tuple(wire[v, i] for i in range(a)),
                     tuple((v, j) for j in range(b)))
                    for v, (a, b) in enumerate(shapes)]
        dom = tuple(start for start in starts if start[0] == "dom")
        cod = tuple(wire["cod", j] for j in range(n_cod))
        try:
            Map.sweep(dom, vertices, cod)
            swept = True
        except AxiomError:
            swept = False
        assert swept == every_layering(dom, vertices, cod)


def test_states_go_in_the_right_gap():
    from discopy.monoidal import Ty, Box
    X, Y = map(Ty, "XY")
    cap, u = Box("cap", Ty(), X @ X), Box("u", Ty(), Y)
    g = Box("g", X @ Y @ X, Ty())
    for diagram in [u @ X, X @ u, cap >> X @ u @ X >> g,
                    u @ cap >> Y @ X @ u @ X >> Y @ g]:
        assert diagram.to_map().to_diagram() == diagram


def spiral_rules(reverse=False):
    from discopy.drawing import spiral
    from discopy.monoidal import Ty, Id
    X = Ty("x")
    unit, cap, counit, cup = spiral(1).boxes
    rules = [((cap >> X @ counit).to_map(), unit.to_map()),
             ((unit @ X >> cup).to_map(), counit.to_map()),
             ((unit >> counit).to_map(), Id().to_map())]
    return rules[::-1] if reverse else rules


def test_spiral_unwinds():
    from discopy.drawing import spiral
    from discopy.monoidal import Id
    for n in range(1, 5):
        for diagram in [spiral(n), spiral(n).normal_form()]:
            for reverse in [False, True]:
                steps = list(diagram.to_map().normalize(
                    *spiral_rules(reverse)))
                assert len(steps) == 2 * n + 1
                assert steps[-1] == Id().to_map()
                assert all(len(step.connected_components) <= 1
                           for step in steps)
    assert spiral(3).to_map().normal_form(*spiral_rules()) == Id().to_map()


def test_a_match_does_not_cross_wires():
    from discopy.monoidal import Ty, Box
    X, Y = map(Ty, "XY")
    f, g, h = Box("f", X, X), Box("g", Y, Y), Box("h", X, X)
    for host, pattern, n_matches in [
            (f @ g, f @ g, 1), (g @ f, f @ g, 0),
            (f >> h >> f, f @ f, 0), (f >> h >> f, f >> h, 1),
            (f @ Y, f @ Y, 1), (Y @ f, f @ Y, 0), (X @ f, f @ X, 0)]:
        host, pattern = host.to_map(), pattern.to_map()
        assert list(host.homomorphisms(pattern))
        matches = list(host.match(pattern))
        assert len(matches) == n_matches
        assert all(match.substitute(pattern.to_diagram()).normal_form()
                   == host.to_diagram().normal_form() for match in matches)


def test_match_sends_straight_wires_beside_the_image(monkeypatch):
    from discopy import combinatorial
    from discopy.monoidal import Ty, Box
    X = Ty("X")
    f, g, h, k = (Box(name, X, X) for name in "fghk")
    calls, complement = [], combinatorial.Map.complement

    def recorded(self, pattern, homomorphism):
        calls.append(homomorphism)
        return complement(self, pattern, homomorphism)
    monkeypatch.setattr(combinatorial.Map, "complement", recorded)
    column = X ** 3 @ f >> X ** 3 @ g
    host, pattern = (column >> column).to_map(), (X ** 3 @ f).to_map()
    assert len(list(host.match(pattern))) == 2
    assert len(calls) <= 2 * 3 ** 3
    for host, n_matches in [(h @ X >> X @ f, 2), (k @ X >> h @ X >> X @ f, 3)]:
        assert len(list(host.to_map().match((X @ f).to_map()))) == n_matches

    host = (h @ X >> X @ f).to_map()
    assert host.beside(iter([0])) == host.beside([0])


def test_match_needs_a_connected_map():
    from discopy.monoidal import Ty, Box
    X = Ty("X")
    f, s = Box("f", X, X), Box("s", Ty(), Ty())
    with raises(AxiomError):
        next((f @ s).to_map().match(f.to_map()))
    with raises(AxiomError):
        next(f.to_map().rewrite((f.to_map(), s.to_map())))
    with raises(AxiomError):
        compact.Map.cups(compact.Ty("X"), compact.Ty("X").r).wiring()


def test_Map_explicit_trace_of_n_wires_is_the_n_nested_ones():
    """
    The ``n``-wire trace is the nest of ``n`` one-wire traces, on both kinds
    of ``Trace``: a class, where the whole nest is one trace box on
    the diagram, and a class method, where the cups and caps of a pivotal
    category are atomic and the nest is the onion of ``n`` pairs. So taking
    them in one pass is the same map, not just the same morphism.
    """
    from discopy import feedback
    for module in (feedback.monoidal, compact):
        X, A = module.Ty("X"), module.Ty("A")
        for n in (1, 2, 3):
            for left in (False, True):
                typ = X ** n @ A if left else A @ X ** n
                cmap = module.Box("f", typ, typ).to_map()
                nested = cmap
                for _ in range(n):
                    nested = nested.explicit_trace(1, left)
                assert cmap.explicit_trace(n, left) == nested, (
                    module.__name__, n, left)


def test_Map_explicit_trace_checks_the_count():
    """
    Tracing no wire is the identity, and any other count is checked against
    the wires there are: before it took one, a negative count fell through
    an empty ``range`` and returned the map untraced.
    """
    X = compact.Ty("X")
    cmap = compact.Box("f", X @ X, X @ X).to_map()
    assert cmap.explicit_trace(0) == cmap
    with raises(ValueError, match="Cannot split -1 atoms"):
        cmap.explicit_trace(-1)
    with raises(ValueError, match="Cannot split 3 atoms"):
        cmap.explicit_trace(3)


def test_Map_explicit_trace_converts_once(monkeypatch):
    """
    Over a planar traced category the whole nest is one trace box on the
    diagram, so the map is converted once however many wires it traces:
    looping ``explicit_trace`` converted it once per wire, which is what made
    ``trace`` and ``make_causal`` quadratic in them (#537).
    """
    from discopy import feedback
    X = feedback.monoidal.Ty("X")
    cmap = feedback.monoidal.Box("f", X ** 8, X ** 8).to_map()
    to_diagram, calls = feedback.monoidal.Map.to_diagram, []

    def counted(self, *args, **kwargs):
        calls.append(None)
        return to_diagram(self, *args, **kwargs)

    monkeypatch.setattr(feedback.monoidal.Map, "to_diagram", counted)
    result = cmap.trace(4)
    monkeypatch.undo()
    assert len(calls) == 1
    nested = cmap
    for _ in range(4):
        nested = nested.explicit_trace()
    assert result == nested


def test_Map_explicit_trace_builds_the_onion_in_one_call(monkeypatch):
    """
    Over a pivotal category the ``n``-wire trace is an onion of ``n`` cup and
    cap pairs around the map, and the whole onion goes to one constructor
    call. Composing it pair by pair built ``2 * n`` intermediate maps, each
    rebuilding a permutation over a port set that grows with ``n``, which is
    what made ``make_causal`` quadratic in the wires it cuts (#541).
    """
    from discopy import hypergraph
    for module in (compact, hypergraph):
        cmap = module.Box(
            "f", module.Ty("X") ** 8, module.Ty("X") ** 8).to_map()
        for left in (False, True):
            calls, init = [], module.Map.__init__

            def counted(self, *args, _init=init, _calls=calls, **kwargs):
                _calls.append(None)
                return _init(self, *args, **kwargs)

            monkeypatch.setattr(module.Map, "__init__", counted)
            result = cmap.explicit_trace(4, left)
            monkeypatch.undo()
            assert len(calls) == 1, (module.__name__, left, len(calls))
            nested = cmap
            for _ in range(4):
                nested = nested.explicit_trace(1, left)
            assert result == nested, (module.__name__, left)


def test_Map_explicit_trace_keeps_an_overridden_factory(monkeypatch):
    """
    The onion in one call *is* the pivotal trace, so it is built only when
    ``Trace`` is pivotal's own ``Trace`` box: a category overriding it
    with a class method gets the nest its own factory builds, one wire at a
    time, rather than the cups and caps it never asked for.
    """
    from discopy import hypergraph, pivotal
    pivotal_trace = pivotal.Diagram.dual_trace.__func__
    for module in (compact, hypergraph):
        X = module.Ty("X")
        cmap = module.Box("f", X ** 8, X ** 8).to_map()
        for left in (False, True):
            calls = []

            def overridden(cls, diagram, left=False, _calls=calls):
                _calls.append(left)
                return pivotal_trace(cls, diagram, left)

            onion = cmap.explicit_trace(4, left)
            monkeypatch.setattr(
                module.Diagram, "Trace", classmethod(overridden))
            assert cmap.explicit_trace(4, left) == onion
            monkeypatch.undo()
            assert calls == 4 * [left], (module.__name__, left, calls)


def test_Map_match_locations():
    from discopy.monoidal import Ty, Box, InterchangeEquation
    X = Ty("X")
    io = Box("io", X, X, locations={"io"})
    mem = Box("mem", X, X, locations={"mem"})
    both = Box("both", X, X, locations={"io", "mem"})
    assert list((X @ both >> io @ X).to_map().match(
        (io @ X >> X @ both).to_map())) == []
    assert len(list((io @ X >> X @ both).to_map().match(
        (io @ X >> X @ both).to_map()))) == 1
    assert len(list((X @ mem >> io @ X).to_map().match(
        (io @ X >> X @ mem).to_map()))) == 1
    io1, io2, io3 = (
        Box(f"io{i}", X, X, locations={"io"}) for i in (1, 2, 3))
    host = io1 @ X @ X >> X @ io2 @ X >> X @ X @ io3
    pattern = io1 @ X >> X @ io3
    assert list(host.to_map().match(pattern.to_map())) == []
    host2 = X @ both >> io @ X
    matches = list(host2.to_map().match((io @ X).to_map()))
    assert len(matches) == 1
    assert InterchangeEquation(matches[0].substitute(io @ X), host2)
