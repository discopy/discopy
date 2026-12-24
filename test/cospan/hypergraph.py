import random

from pytest import importorskip, raises

from discopy.cospan.hypergraph import *
from discopy.hypergraph import (
    Ty, Box, Cap, Cup, Diagram, Nat, Spider, Hypergraph as H)

def test_pushout():
    with raises(ValueError):
        pushout(1, 1, [0], [0, 1])


def test_Hypergraph_init():
    X, Y = map(Ty, "XY")
    with raises(ValueError):
        H(X, X, (), ())
    with raises(AxiomError):
        H(X, Y, (), ((0,), (), (0,)))


def test_Hypergraph_without_merges():
    from discopy import copydiscard, symmetric
    for category in (symmetric.Diagram, copydiscard.Diagram):
        for name in ("noise", "function", "from_function"):
            assert not hasattr(Hypergraph[category], name)


def test_Hypergraph_scalar_spiders_take_labels_of_any_type():
    X, Y = map(Ty, "XY")
    graph = H(Ty(), Ty(), (), ((), (), ()), {"a": X, 0: Y})
    assert graph.spider_types == (X, Y)
    assert graph == H.spiders(0, 0, X @ Y)
    assert H(Ty(), Ty(), (), ((), (), ()), {object(): X, object(): Y})


def test_Hypergraph_str():
    X, Y = map(Ty, "XY")
    assert str(H.swap(X, Y)) == "Swap(X, Y)"
    assert str(H.spiders(1, 0, X @ Y)) == "Cospan(X @ Y, [0, 1], [])"


def test_Hypergraph_repr():
    X, Y = map(Ty, "XY")
    from discopy import cospan, hypergraph  # noqa: F401  (used by eval)
    graph = H.spiders(1, 0, X @ Y)
    assert repr(graph)\
        == "cospan.hypergraph.Hypergraph[hypergraph.Diagram]("\
           "dom=hypergraph.Ty(hypergraph.Wire('X'), hypergraph.Wire('Y')), "\
           "cod=hypergraph.Ty(), boxes=(), wires=((0, 1), (), ()))"
    assert eval(repr(graph)) == graph


def test_Hypergraph_repr_keeps_the_offsets():
    from discopy import cospan, monoidal
    X, Y = monoidal.Ty("X"), monoidal.Ty("Y")
    s = monoidal.Box("s", monoidal.Ty(), Y)
    graph = (X @ s).to_hypergraph()
    loaded = eval(repr(graph), dict(cospan=cospan, monoidal=monoidal))
    assert loaded.offsets == graph.offsets == (1, )
    assert loaded.to_diagram() == X @ s


def test_Hypergraph_hash():
    X, Y = map(Ty, "XY")
    assert hash(H.id(X @ Y)) == hash(H.id(X) @ H.id(Y))


def test_Hypergraph_hash_agrees_with_the_equality_of_boxes():
    X = Ty("X")
    left = Box("f", X, X, data=1).to_hypergraph()
    right = Box("f", X, X, data=1.0).to_hypergraph()
    assert left.is_fast_eligible and left == right
    assert hash(left) == hash(right)


def test_Hypergraph_eq_sees_the_type_of_a_scalar_spider():
    from discopy.hypergraph import Equation
    X, Y = map(Ty, "XY")
    assert H.spiders(0, 0, X) != H.spiders(0, 0, Y)
    assert hash(H.spiders(0, 0, X)) != hash(H.spiders(0, 0, Y))
    assert H.spiders(0, 0, X @ Y) == H.spiders(0, 0, Y @ X)
    assert hash(H.spiders(0, 0, X @ Y)) == hash(H.spiders(0, 0, Y @ X))
    f = Box("f", X, X)
    assert not Equation(Spider(0, 0, X) @ f, Spider(0, 0, Y) @ f)


def test_Hypergraph_to_graph_attaches_an_adjoint_boundary_to_its_spider():
    from discopy import compact
    X = compact.Ty("X")
    f, g = compact.Box("f", X.r, X.r), compact.Box("g", X.r, X.r)
    cap = compact.Cap(X, X.r)
    assert (f @ g @ cap).to_hypergraph() != (g @ f @ cap).to_hypergraph()
    cup = compact.Cup(X.r, X).to_hypergraph()
    assert hash(cup) == hash(compact.Cup(X.r, X).to_hypergraph())
    assert type(cup).from_graph(cup.to_graph()) == cup


def test_Hypergraph_then():
    X, Y = map(Ty, "XY")
    with raises(AxiomError, match="Expected Y, got X"):
        H.id(X) >> H.id(Y)


def test_Hypergraph_tensor():
    Id = H.id
    assert Id().tensor(Id(), Id()) == Id().tensor() == Id()


def test_Hypergraph_tensor_shifts_the_offsets():
    from discopy import monoidal
    X, Y = monoidal.Ty("X"), monoidal.Ty("Y")
    f, s = monoidal.Box("f", X, Y), monoidal.Box("s", monoidal.Ty(), Y)
    graph = f.to_hypergraph() @ (X @ s).to_hypergraph()
    assert graph.offsets == (f @ X @ s).to_hypergraph().offsets == (None, 2)
    assert graph.to_diagram() == (f @ X @ s).foliation()
    assert (X @ s.to_hypergraph()).to_diagram() == X @ s


def test_Hypergraph_permutation_moves_each_type_as_a_block():
    X, Y, Z = map(Ty, "XYZ")
    for xs, doms in [([1, 0], [X @ Y, Z]), ([1, 0], [X @ X, Ty()]),
                     ([0, 2, 1], [X @ X, X, Ty()])]:
        assert H.permutation(xs, doms)\
            == Diagram.permutation(xs, doms).to_hypergraph()


def test_Hypergraph_getitem():
    with raises(NotImplementedError):
        H.spiders(1, 2, Ty("X"))[0]


def test_Hypergraph_bijection():
    with raises(ValueError, match="not bijective"):
        H.spiders(1, 2, Ty("X")).bijection


def test_Hypergraph_make_causal_does_not_assume_topological_order():
    X, Y, Z = map(Ty, "XYZ")
    f, g = Box("f", X, Y), Box("g", Y, Z)
    h = H(
        X, Z, (g, f),
        ((0,), (((1,), (2,)), ((0,), (1,))), (2,)))

    assert h.is_left_monogamous
    assert h.is_acyclic
    assert not h.is_topologically_ordered
    assert not h.is_causal
    assert h.make_causal().is_causal
    assert h.topological_order().is_causal


def test_Hypergraph_depth_counts_states_and_effects():
    from discopy.feedback import symmetric
    X = Ty("X")
    state, effect = Box("f", Ty(), X), Box("g", X, Ty())
    scalar, f = Box("s", Ty(), Ty()), Box("f", X, X)
    for diagram, depth in [
            (state, 1), (effect, 1), (scalar, 1), (state >> effect, 2),
            (f @ (state >> effect), 2), (f >> f, 2), (f.trace().open_traces(), 3)]:
        assert diagram.depth() == len(diagram.foliation()) == depth
    sx = symmetric.Ty("X")
    assert symmetric.Box("f", symmetric.Ty(), sx).depth() == 1
    assert symmetric.Box("f", sx, sx).trace().depth() == 1


def test_Hypergraph_draw_is_reproducible(tmp_path):
    X = Ty("X")
    diagram = Box("f", X, X).to_hypergraph()
    first, second = tmp_path / "first.svg", tmp_path / "second.svg"
    state = random.getstate()

    diagram.draw(seed=42, path=first)
    diagram.draw(seed=42, path=second)

    assert first.read_bytes() == second.read_bytes()
    assert random.getstate() == state


def test_Hypergraph_simplify_bubble_size():
    X = Ty("X")
    f = Box("f", Ty(), X)
    g, h = Box("g", X, X), Box("h", X, Ty())
    diagram = f >> (g >> h).bubble()
    hypergraph = diagram.to_hypergraph()
    interchanged = hypergraph.interchange(0, 1)

    assert len(diagram) == 2 and diagram.size == 4
    assert interchanged.to_diagram().size > diagram.size
    assert interchanged.simplify() == hypergraph


def test_Hypergraph_rotate():
    from discopy import compact

    assert H.id() == \
           H.id().rotate(left=False).rotate(left=True)

    x, y = map(compact.Ty, "xy")
    for box in (compact.Box("f", compact.Ty(), x),
                compact.Box("g", x, y),
                compact.Box("h", x @ y, x)):
        graph = box.to_hypergraph()
        assert (graph.r.dom, graph.r.cod) == (graph.cod.r, graph.dom.r)
        assert (graph.l.dom, graph.l.cod) == (graph.cod.l, graph.dom.l)
        assert graph.l.r == graph == graph.r.l
        assert graph.rotate() == box.rotate().to_hypergraph()


def test_Hypergraph_from_box_rotates_under_a_symmetric_functor():
    # next#989: photonic keeps its spiders as boxes, so its functor is symmetric
    for module in ("cotengra", "pyzx", "sympy"):  # what discopy.photonic imports
        importorskip(module)
    diagram = importorskip("discopy.photonic.core.diagram")

    x = diagram.Ty("bit")
    f, g = diagram.Box("f", x, x @ x), diagram.Box("g", x @ x, x)
    assert diagram.Diagram.Equation((f >> g).r, g.r >> f.r)
    assert diagram.Diagram.Equation((f >> g).l, g.l >> f.l)
    with raises(AxiomError):
        diagram.Diagram.Equation((f >> g).r, f.r >> g.r)


def test_Box():
    box = Box("box", Ty("X"), Ty("Y")).to_hypergraph()
    assert box == box and box == box @ H.id() and box != 1


def test_AxiomError():
    X, Y = map(Ty, "XY")
    with raises(AxiomError):
        H.cups(X @ Y, X @ Y)
    with raises(AxiomError):
        H.caps(X @ Y, X @ Y)


def test_non_self_dual():
    from discopy import compact
    X = compact.Ty("X")
    # A non-self-dual cap round-trips through its hypergraph, see issue #390.
    assert compact.Equation(
        compact.Cap(X.r, X).to_hypergraph().to_diagram(), compact.Cap(X.r, X))


def test_non_adjoint_wire():
    from discopy import compact
    X = compact.Ty("X")
    K = compact.Hypergraph
    # A cap with non-adjoint legs (x, x) is rejected at construction.
    with raises(AxiomError):
        K(compact.Ty(), X @ X, (), ((), (), (0, 0)))
    # Adjoint cups and caps, and self-dual hypergraph caps, are fine.
    assert K.cups(X, X.r).wires == ((0, 0), (), ())
    assert K.caps(X.r, X).wires == ((), (), (0, 0))
    assert Cap(Ty("X"), Ty("X")).to_hypergraph() == H.spiders(0, 2, Ty("X"))


def test_cups_and_caps_are_checked_in_port_order():
    """ The legs of a cup-shaped or cap-shaped spider are checked in port
    order, the order :meth:`Hypergraph.make_monogamous` reads them in, so a
    rigid cap on ``x.l @ x`` is refused when it is built. """
    from discopy import rigid
    from discopy.cospan.hypergraph import Hypergraph
    X, K = rigid.Ty("X"), Hypergraph[rigid.Diagram]
    assert K(rigid.Ty(), X @ X.l, (), ((), (), (0, 0))).to_diagram()\
        == rigid.Cap(X, X.l)
    assert K(X.l @ X, rigid.Ty(), (), ((0, 0), (), ())).to_diagram()\
        == rigid.Cup(X.l, X)
    for dom, cod in [(rigid.Ty(), X.l @ X), (X @ X.l, rigid.Ty())]:
        with raises(AxiomError, match="X is not the left adjoint of X.l"):
            K(dom, cod, (), ((0, 0) if dom else (), (), (0, 0) if cod else ()))


def test_str_transparency():
    """ A hypergraph prints as the diagram it decodes to, which reads back in
    the environment of its category, and to the hypergraph. """
    from discopy import symmetric
    from discopy.cospan.hypergraph import Hypergraph
    X = symmetric.Ty("X")
    graph = (symmetric.Box("f", X, X) @ X >> symmetric.Swap(X, X)
             ).to_hypergraph()
    assert str(graph) == "f @ X >> Swap(X, X)"
    assert Hypergraph[symmetric.Diagram].str_transparency(term=graph)


def test_rotation_is_the_transpose():
    """ Decision 7 of #56: a rotated box has the hypergraph of its
    transpose, as it has the map of its transpose, at every level from
    rigid up. """
    from discopy import rigid, pivotal, ribbon, compact, hypergraph
    from discopy.cospan.hypergraph import Hypergraph
    for module in (rigid, pivotal, ribbon, compact, hypergraph):
        X, Y = module.Ty("X"), module.Ty("Y")
        g = module.Box("g", X, Y @ X)
        assert g.r.to_hypergraph() == g.transpose().to_hypergraph()\
            == Hypergraph[module.Diagram].from_box(g.r)\
            == g.to_hypergraph().r
        for rotated in (g.r, g.l, g.r.r, g.l.l, g.r.l):
            assert rotated.to_map().to_hypergraph() == rotated.to_hypergraph()
    for module in (rigid, compact, hypergraph):
        X, Y = module.Ty("X"), module.Ty("Y")
        g = module.Box("g", X, Y @ X)
        assert g.l.to_hypergraph()\
            == g.transpose(left=True).to_hypergraph()
        assert g.r.r.to_hypergraph()\
            == g.transpose().transpose().to_hypergraph()


def test_spider_producers_and_consumers():
    from discopy import compact
    K = compact.Hypergraph
    X, E = compact.Ty("X"), compact.Ty()
    f, g, h = (
        compact.Box("f", E, X), compact.Box("g", E, X), compact.Box("h", X, E))
    # A spider with two producers (f, g) and a consumer (h) is a genuine
    # merge, not a cup, which a compact category does not have: it is
    # refused as such, not by the adjointness of x, see issue #390.
    with raises(AxiomError, match="a spider with two ports"):
        K(E, E, (f, g, h), ((), (((), (0,)), ((), (0,)), ((0,), ())), ()))

    # Symmetrically, a spider with a producer and two consumers is a
    # genuine copy, not a cap.
    g, h = compact.Box("g", X, E), compact.Box("h", X, E)
    with raises(AxiomError, match="a spider with two ports"):
        K(E, E, (f, g, h), ((), (((), (0,)), ((0,), ()), ((0,), ())), ()))


def test_cups():
    X = Ty("X")
    assert H.cups(X, X).has_dagger and H.caps(X, X).has_dagger
    assert H.cups(X, X).make_monogamous().dagger()\
        == H.caps(X, X).make_monogamous()
    assert H.caps(X, X).make_monogamous().dagger()\
        == H.cups(X, X).make_monogamous()
    assert H.caps(X, X).to_diagram() == Cap(X, X)


def test_Hypergraph_is_boundary_connected():
    X, Y, Z = map(Ty, "XYZ")
    f = Box("f", X, X).to_hypergraph()
    assert f.is_boundary_connected

    g = Box("g", X @ Z, Y @ Z).to_hypergraph()
    assert g.trace().is_boundary_connected

    assert not f.trace().is_boundary_connected

    scalar = Box("s", Ty(), Ty()).to_hypergraph()
    assert not (scalar @ scalar).is_boundary_connected
    assert not H.spiders(0, 0, X).is_boundary_connected

    assert H.id(Ty()).is_boundary_connected
    assert H.id(X).is_boundary_connected


def test_Hypergraph_eq_fast_path_trace():
    """ Traces are cyclic but boundary-connected, so they should use the
    fast canonical-form path rather than falling back to VF2. """
    X, Y, Z = map(Ty, "XYZ")
    g = Box("g", X @ Z, Y @ Z).to_hypergraph()
    h = Box("h", Y @ Z, X @ Z).to_hypergraph()
    trace = (g >> h).trace()

    assert trace.is_acyclic is False
    assert trace.is_fast_eligible

    shuffled = trace.interchange(0, 1)
    assert shuffled.boxes != trace.boxes
    assert trace == shuffled
    assert hash(trace) == hash(shuffled)


def test_Hypergraph_eq_fallback_scalars_and_empty_boundary():
    """ Hypergraphs that are not boundary-connected (scalars, closed
    diagrams) must still compare correctly via the VF2 fallback. """
    s, t, u = (Box(name, Ty(), Ty()).to_hypergraph() for name in "stu")
    assert not (s @ t).is_fast_eligible
    assert s @ t == t @ s and s @ t != s @ u

    X = Ty("X")
    f, g = (Box(name, X, X).to_hypergraph() for name in "fg")
    assert f.trace() == f.trace() and f.trace() != g.trace()


def test_Hypergraph_simplify_two_wires():
    X, Y = map(Ty, "XY")
    f = Box("f", Ty(), X @ Y).to_hypergraph()
    g = Box("g", X @ Y, Ty()).to_hypergraph()
    interchanged = (f >> g).interchange(0, 1)

    assert interchanged.to_diagram().size > (f >> g).to_diagram().size
    assert interchanged.simplify().to_diagram() == (f >> g).to_diagram()


def test_Hypergraph_simplify_tries_each_pair_of_boxes_once(monkeypatch):
    from itertools import combinations
    X = Ty("X")
    chain = H.id(X).then(*(
        Box(f"f{i}", X, X).to_hypergraph() for i in range(4)))
    pairs, interchange = [], H.interchange

    def recorded(self, i, j):
        pairs.append((i, j))
        return interchange(self, i, j)
    monkeypatch.setattr(H, "interchange", recorded)
    assert chain.simplify() == chain
    assert pairs == list(combinations(range(4), 2))


def test_simplify():
    from discopy.feedback.copydiscard import Box, Ty, Copy, Swap, Trace, Equation
    C, T, P = map(Ty, "CTP")
    linear, param_linear, add, placeholder = (
        Box("linear", T @ P, T),
        Box("param_linear", C, P),
        Box("add", T @ T, T),
        Box("placeholder", C, T),
    )
    residual_block = Trace(Trace(Copy(C) @ T @ P >> C @ C @ linear >> param_linear @ C @ T >> P @ placeholder @ T >> P @ Copy(T) @ T >> P @ T @ Swap(T, T) >> P @ add @ T >> Swap(P, T) @ T >> T @ Swap(P, T)))
    ref = Copy(C) >> param_linear @ C >> P @ placeholder >> P @ Copy(T) >> Swap(P, T) @ T >> linear @ T >> Swap(T, T) >> add
    simpl = residual_block.to_hypergraph().simplify().to_diagram()

    assert Equation(residual_block, ref) and Equation(ref, simpl)

    # to_diagram foliates, so simpl is the (tighter) foliation of ref rather
    # than its point-free, one-box-per-layer presentation.
    assert simpl == ref.foliation()


def test_parameterisation():
    from discopy import hypergraph
    assert H == Hypergraph[hypergraph.Diagram]
    assert H.category == hypergraph.Diagram
    assert H.functor == hypergraph.Functor == H.category.Functor
    assert H.ob == hypergraph.Ty


def _naive_from_diagram(old):
    """ The pre-#623 implementation of :meth:`Hypergraph.from_diagram`,
    folding the image of each box with :meth:`Hypergraph.then` one at a
    time instead of gluing them in a single pass, kept here as an oracle
    against which the linear-time :meth:`Hypergraph.from_glued` is
    checked for regressions. """
    factory = H[type(old).ar]
    return factory.functor(
        ob_map=lambda typ: typ, ar_map=factory.from_box,
        dom=type(old), cod=factory)(old)


def test_Hypergraph_Nat():
    diagram = Box("f", Nat(1), Nat(2)) >> Spider(2, 1, Nat(1))
    assert diagram.to_hypergraph().to_diagram() == diagram
    assert H.spiders(1, 2, Nat(1)).to_diagram() == Spider(1, 2, Nat(1))
    assert H.cups(Nat(1), Nat(1)).to_diagram() == Cup(Nat(1), Nat(1))


def test_Hypergraph_to_diagram_offset():
    X = Ty("X")
    g = Box("g", Ty(), X)
    graph = H(Ty(), X, (g, ), ((), (((), (0, )), ), (0, )), (X, ), (3, ))
    assert graph.to_diagram() == g


def test_Hypergraph_cap_after_states():
    """ A cap goes beside the wire its first reader reads next to it, see
    #108 and #187. """
    X, Y = map(Ty, "XY")
    f, g = Box("f", Ty(), X), Box("g", Y @ X, X)
    for diagram in [
            X @ f >> Cap(X, X) @ X @ X,
            X @ f >> X @ Cap(X, X) @ X, Y @ Cap(X, X) >> g @ X]:
        decoded = diagram.to_hypergraph().to_diagram()
        assert decoded in (diagram, diagram.foliation())
    # f @ Cap(x, x) whiskers the cap into a cospan after f, as h @ Swap(x, x)
    # gives a permutation after h, and decodes to them side by side.
    side_by_side = Diagram((Diagram.Layer(Ty(), f, Cap(X, X)), ),
                           Ty(), X @ X @ X)
    assert (f @ Cap(X, X)).to_hypergraph().to_diagram() == side_by_side


def test_Hypergraph_make_causal_without_spiders():
    """ A category with cups and caps but no merges bends its wires instead,
    e.g. to compute the depth of a transpose. """
    from discopy import compact
    X = compact.Ty("X")
    cup = compact.Cup(X, X.r)
    assert cup.to_hypergraph().make_causal().boxes == (cup, )
    transpose = compact.Box("f", X, X).transpose().to_hypergraph()
    assert transpose.make_causal().is_causal


def test_Hypergraph_from_glued():
    X = Ty("X")
    f, g = Box("f", X, X).to_hypergraph(), Box("g", X, X).to_hypergraph()
    assert H.from_glued(X, X, [(f, 0), (g, 0)]) == f >> g


def test_Hypergraph_from_callable_restores_the_call_of_its_category():
    from discopy.python import Function, Ty as T
    add = Function(lambda x, y: x + y, (int, int), int)
    graph = Hypergraph[Function].from_callable(T(int, int), T(int))(add)
    assert add(2, 3) == graph(2, 3) == 5
    X = Ty("X")
    f = Box("f", X, X)

    def outer(wire):
        H.from_callable(X, X)(f)
        return f(wire)
    assert H.from_callable(X, X)(outer) == f.to_hypergraph()


def test_Hypergraph_from_diagram_closed_loop():
    """ A cap glued directly onto a cup leaves a closed loop: it must
    survive gluing as a scalar spider rather than vanish because it is
    never referenced by :attr:`Hypergraph.dom_wires`, ``box_wires`` or
    ``cod_wires``, see issue #623. """
    X = Ty("X")
    diagram = Cap(X, X) >> Cup(X, X)
    hypergraph = diagram.to_hypergraph()
    assert hypergraph.n_spiders == 1 and hypergraph.scalar_spiders == [0]
    assert not hypergraph.is_acyclic
    assert hypergraph == _naive_from_diagram(diagram)


def test_Hypergraph_from_diagram_matches_naive_composition():
    """ Gluing every box in one pass agrees with folding their images with
    :meth:`Hypergraph.then` one layer at a time, on diagrams that exercise
    a chain of swaps, states and effects, and boxes of different arity and
    coarity sharing a layer, see issue #623. """
    X = Ty("X")
    f = Box("f", X, X)
    state, effect = Box("s", Ty(), X), Box("e", X, Ty())
    split, merge = Box("p", X, X @ X), Box("m", X @ X, X)

    chain = Diagram.id(X @ X)
    for _ in range(6):
        chain = chain >> (f @ X) >> Diagram.swap(X, X)

    diagrams = [
        chain,
        state >> split >> merge >> effect,
        Diagram.id(X) @ split >> f @ merge,
        Cap(X, X) @ X >> X @ Cup(X, X),
    ]
    for diagram in diagrams:
        assert diagram.to_hypergraph() == _naive_from_diagram(diagram)


def test_Hypergraph_from_diagram_reads_the_perm_of_a_permutation(
        monkeypatch):
    """ The image of a permutation box is read from its ``perm`` rather than
    by mapping it wire by wire with :meth:`Hypergraph.swap` or
    :meth:`Hypergraph.permutation`, and is still the image of the functor.
    """
    from discopy.hypergraph import Permutation, Swap
    X, Y, Z = map(Ty, "XYZ")
    perm = Permutation(X @ Y @ Z, [2, 0, 1])
    diagrams = [
        perm, X @ perm @ Y, perm >> Box("f", Z @ X, Y) @ Y, perm.to_swaps(),
        Swap(X, Y), Spider(1, 2, X) @ Y >> Permutation(X @ X @ Y, [2, 0, 1])]
    images = list(map(_naive_from_diagram, diagrams))

    def wire_by_wire(*_):
        raise AssertionError
    monkeypatch.setattr(H, "swap", wire_by_wire)
    monkeypatch.setattr(H, "permutation", wire_by_wire)
    assert [diagram.to_hypergraph() for diagram in diagrams] == images


def test_Hypergraph_from_diagram_pinned_category():
    """ Calling :meth:`from_diagram` on a :class:`Hypergraph` pinned to a
    category other than the diagram's own must still pick the functor of
    the diagram's own category, i.e. ``factory.functor`` rather than
    ``cls.functor``: a :class:`symmetric.Hypergraph` has no ``Functor``
    that expands a :class:`Spider`, so using its functor would flatten the
    spider into an opaque box instead of pure wiring, per the cubic-dev-ai
    review of #644. """
    from discopy import symmetric
    X = Ty("X")
    spider = Spider(1, 2, X)
    result = symmetric.Hypergraph.from_diagram(spider)
    assert result.boxes == () and result == _naive_from_diagram(spider)
    assert result == spider.to_hypergraph()


def test_subclass_to_hypergraph():
    from discopy import hypergraph
    from discopy.cat import category

    @category
    class Circuit(hypergraph.Diagram):
        """ A hypergraph diagram with hypergraphs of its own category. """
        ob = hypergraph.Ty

    class Gate(hypergraph.Box, Circuit):
        """ A gate is a box in a circuit. """

    X = Ty("X")
    f, g = Gate("f", X, X), Gate("g", X, X)
    assert (f >> g).to_hypergraph().category == Circuit
    assert isinstance((f >> g).to_hypergraph().to_diagram(), Circuit)


def test_Hypergraph_cups_and_caps_adjoints():
    from discopy import rigid
    X, Y = rigid.Ty("X"), rigid.Ty("Y")
    R = Hypergraph[rigid.Diagram]
    for left, right in [(X.r, X), (X, X.l)]:
        assert rigid.Cap(left, right).to_hypergraph() == R.caps(left, right)
    for left, right in [(X, X.r), (X.l, X)]:
        assert rigid.Cup(left, right).to_hypergraph() == R.cups(left, right)
    for cups_or_caps, left, right in [
            (R.cups, X.r, X), (R.caps, X, X.r), (R.cups, X, X)]:
        with raises(AxiomError):
            cups_or_caps(left, right)
    with raises(AxiomError, match="X and Y are not adjoints"):
        H.cups(Ty("X"), Ty("Y"))


def test_cups_and_caps_decode_with_their_legs_in_scan_order():
    """ A cup's or cap's legs go in the order their readers sit in the scan,
    so decoding adds no swap the diagram did not have, see #139. """
    from fixtures.diagrams import bent_wires
    for diagram in bent_wires():
        assert diagram.to_hypergraph().to_diagram() == diagram


def test_to_diagram_routes_with_one_permutation():
    """ Each routing step of the decoder is one :class:`Permutation` layer
    rather than a staircase of swaps, so a permutation round-trips to itself
    and the plumbing of a decoded diagram never spans two consecutive layers,
    see discopy/discopy#539. """
    from discopy import symmetric, compact
    from fixtures.diagrams import random_diagram

    x, y, z, w = map(symmetric.Ty, "xyzw")
    perm = symmetric.Permutation(x @ y @ z, [2, 0, 1])
    g = symmetric.Box("g", z @ x @ y, w)
    assert perm.to_swaps().simplify() == perm
    assert (perm.to_swaps() >> g).simplify() == perm >> g

    for module in (symmetric, compact):
        for seed in range(10):
            diagram, functor = random_diagram(module, seed)
            decoded = diagram.to_hypergraph().to_diagram()
            assert functor(decoded) == functor(diagram)
            plumbing = [layer.is_plumbing for layer in decoded.inside]
            assert not any(a and b for a, b in zip(plumbing, plumbing[1:]))


def test_make_causal_traces_the_type_of_the_producer():
    from discopy import compact
    X = compact.Ty("X")
    graph = compact.Box("f", X @ X.r, X @ X.r).to_hypergraph().trace()
    assert graph.to_diagram().to_hypergraph() == graph


def test_trace_needs_traced_pivotal():
    from discopy import rigid, pivotal, compact
    X = rigid.Ty("X")
    graph = rigid.Box("f", X @ X, X @ X).to_hypergraph()
    for left in (True, False):
        with raises(AxiomError):
            graph.trace(left=left)
    for module in (pivotal, compact):
        X = module.Ty("X")
        graph = module.Box("f", X @ X, X @ X).to_hypergraph()
        assert graph.trace().cod == graph.trace(left=True).cod == X


def test_planar_comparison():
    """ Below symmetric categories, a hypergraph is not faithful, so the
    laws of a planar level are compared on the nose: each pair here was
    identified when they were compared by hypergraph. """
    from discopy import balanced, braided, monoidal, rigid
    X, Y = braided.Ty("X"), braided.Ty("Y")
    braid, inverse = braided.Braid(X, Y), braided.Braid(Y, X)[::-1]
    assert braid.to_hypergraph() != inverse.to_hypergraph()
    assert not braided.Diagram.Equation(braid, inverse)
    X = balanced.Ty("X")
    twist, identity = balanced.Twist(X), balanced.Diagram.id(X)
    assert twist.to_hypergraph() != identity.to_hypergraph()
    assert not balanced.Diagram.Equation(twist, identity)
    X = rigid.Ty("X")
    left = rigid.Cap(X, X.l) @ X >> X @ rigid.Cup(X.l, X)
    right = X @ rigid.Cap(X.r, X) >> rigid.Cup(X, X.r) @ X
    assert left.to_hypergraph() != right.to_hypergraph()  # cups are boxes
    assert not rigid.Diagram.Equation(left, right)
    X, scalar = monoidal.Ty("X"), monoidal.Box("s", monoidal.Ty(), monoidal.Ty())
    assert (scalar @ X).to_hypergraph() == (X @ scalar).to_hypergraph()
    assert not monoidal.Diagram.Equation(scalar @ X, X @ scalar)


def test_cups_and_caps_read_the_host_category():
    from discopy import symmetric, rigid, pivotal, ribbon, compact
    X = symmetric.Ty("X")
    for method in (symmetric.Hypergraph.cups, symmetric.Hypergraph.caps):
        with raises(AxiomError, match="not rigid"):
            method(X, X)
    for module in (rigid, pivotal, ribbon):  # planar, so the cups are boxes
        X, Y = module.Ty("X"), module.Ty("Y")
        cup, cap = module.Cup(X, X.r), module.Cap(X.r, X)
        assert cup.to_hypergraph().boxes == (cup, )
        assert cap.to_hypergraph().boxes == (cap, )
        cups = module.Diagram.cups(X @ Y, (X @ Y).r)
        assert cups.to_hypergraph().boxes == tuple(cups.boxes)
        assert cups.to_hypergraph().to_diagram() == cups
    X = compact.Ty("X")
    assert compact.Cup(X, X.r).to_hypergraph().boxes == ()
    assert compact.Cap(X.r, X).to_hypergraph().boxes == ()


def test_a_spider_needs_a_category_with_spiders():
    from discopy import symmetric, compact
    from discopy.utils import AxiomError
    for module in (symmetric, compact):
        with raises(AxiomError, match="is no morphism of"):
            module.Hypergraph.spiders(1, 2, module.Ty("X"))
    from discopy import copydiscard
    with raises(AxiomError, match="each spider needs one producer"):
        copydiscard.Hypergraph.merge(copydiscard.Ty("X"))


def test_a_scalar_below_symmetric_is_planar():
    from discopy import monoidal
    from discopy.utils import AxiomError
    X, Y, E = monoidal.Ty("X"), monoidal.Ty("Y"), monoidal.Ty()
    s = monoidal.Box("s", E, X @ Y)
    for e, wires, planar in [(monoidal.Box("e", X @ Y, E), (0, 1), True),
                             (monoidal.Box("e", Y @ X, E), (1, 0), False)]:
        boxes, wiring = (s, e), ((), (((), (0, 1)), (wires, ())), ())
        if planar:
            assert monoidal.Hypergraph(E, E, boxes, wiring).to_diagram()\
                == s >> e
            continue
        with raises(AxiomError, match="it is not planar"):
            monoidal.Hypergraph(E, E, boxes, wiring)


def test_a_trace_below_symmetric_is_a_box():
    from discopy import feedback
    from discopy.utils import AxiomError
    X, F = feedback.monoidal.Ty("X"), Hypergraph[feedback.monoidal.Diagram]
    loop = feedback.monoidal.Diagram.id(X).trace()
    assert F.id(X).trace() == F.from_diagram(loop)
    assert F.from_diagram(loop).to_diagram() == loop
    with raises(AxiomError, match="it has a cycle and its traces are boxes"):
        F.spiders(0, 0, X)


def test_crossing_caps_below_symmetric_are_refused():
    from discopy import rigid
    from discopy.utils import AxiomError
    X, Y, E = rigid.Ty("X"), rigid.Ty("Y"), rigid.Ty()
    R = Hypergraph[rigid.Diagram]
    nested = R(E, X @ Y @ Y.l @ X.l, (), ((), (), (0, 1, 1, 0)))
    assert nested.to_diagram() == rigid.Cap(X, X.l) >> X @ rigid.Cap(
        Y, Y.l) @ X.l
    with raises(AxiomError, match="it is not planar"):
        R(E, X @ Y @ X.l @ Y.l, (), ((), (), (0, 1, 0, 1)))


def test_coloured_diagram_has_no_hypergraph():
    from discopy.monoidal import Box, Colour, Diagram, Ty, Wire
    red = Colour("red")
    x, a, b = Ty(Wire("x", red, red)), Wire("a", cod=red), Wire("b", dom=red)
    scalar = Box("g", Ty(), Ty(a, b)) >> Box("h", Ty(a, b), Ty())
    for convert in (Diagram.to_hypergraph, Diagram.to_map):
        for diagram in (Box("f", x, x), scalar):
            with raises(AxiomError, match="coloured"):
                convert(diagram)


def test_sum_has_no_hypergraph():
    from discopy.symmetric import Box, Diagram, Ty
    X = Ty("X")
    f, g = Box("f", X, X), Box("g", X, X)
    for convert in (Diagram.to_hypergraph, Diagram.to_map):
        for diagram in (f + g, (f + g) @ X, Diagram.Sum((), X, X)):
            with raises(AxiomError, match="has no sums"):
                convert(diagram)


def test_Hypergraph_to_tree():
    from discopy.utils import dumps, loads
    from discopy import copydiscard, symmetric
    X, Y = map(Ty, "XY")
    f, g = Box("f", X, Y @ X), Box("g", Ty(), Y)
    graphs = [
        H.spiders(1, 2, X) >> H.cups(X, X), H.spiders(0, 0, X) @ H.id(X),
        (f @ g >> Y @ Diagram.swap(X, Y)).to_hypergraph(),
        copydiscard.Box("f", copydiscard.Ty("X"), copydiscard.Ty("Y")).to_hypergraph(),
        symmetric.Diagram.id(symmetric.Ty("X")).to_hypergraph()]
    for graph in graphs:
        loaded = loads(dumps(graph))
        assert loaded == graph and type(loaded) is type(graph)
        assert loaded.category is graph.category
        assert loaded.offsets == graph.offsets
        assert loaded.spider_types == graph.spider_types


def test_trace_keeps_the_offsets():
    from discopy.feedback import symmetric
    X, Y = symmetric.Ty("X"), symmetric.Ty("Y")
    f = symmetric.Box("f", X, X)
    s, t = symmetric.Box("s", symmetric.Ty(), X), symmetric.Box("t", symmetric.Ty(), Y)
    diagram = f @ t @ s
    graph = diagram.to_hypergraph()
    assert graph.trace().offsets == graph.offsets == (None, 1, 2)
    assert graph.trace().to_diagram() == symmetric.Trace(diagram.foliation())


def test_explicit_trace_keeps_the_phases():
    from discopy.quantum.zx import Z
    traced = Z(2, 2, .25).to_hypergraph().explicit_trace()
    assert traced.to_diagram().to_hypergraph() == Z(1, 1, .25).to_hypergraph()


def test_trace_takes_the_keyword_form():
    from discopy.feedback import symmetric
    from discopy.utils import AxiomError
    X, Y = symmetric.Ty("X"), symmetric.Ty("Y")
    f = symmetric.Box("f", X @ Y, X @ Y).to_hypergraph()
    assert f.trace() == f.trace(mem=Y) == f.trace(dom=X, cod=X, mem=Y)
    assert f.trace(left=True) == f.trace(mem=X, left=True) != f.trace()
    with raises(TypeError):
        f.trace(1, mem=Y)
    with raises(AxiomError):
        f.trace(mem=X)


def interaction_combinators():
    X = Ty("X")
    gamma, delta = (Box(name, X, X @ X).to_hypergraph() for name in "γδ")
    epsilon = Box("ε", X, Ty()).to_hypergraph()
    rules = [
        (gamma.transpose() >> gamma, H.id(X @ X)),
        (delta.transpose() >> delta, H.swap(X, X)),
        (gamma.transpose() >> delta, delta @ delta >> X @ H.swap(X, X) @ X
         >> gamma.transpose() @ gamma.transpose()),
        (gamma.transpose() >> epsilon, epsilon @ epsilon),
        (delta.transpose() >> epsilon, epsilon @ epsilon),
        (epsilon.transpose() >> epsilon, H.id())]
    return X, gamma, delta, epsilon, rules


def test_interaction_combinators_rules():
    *_, rules = interaction_combinators()
    for left, right in rules:
        rewrites = list(left.rewrite(*rules))
        assert rewrites and all(rewrite == right for rewrite in rewrites)
        assert list(right.rewrite(*rules)) == []
    automorphic = [len(list(left.rewrite(*rules))) for left, _ in rules]
    assert automorphic == [2, 2, 1, 1, 1, 2]


def test_interaction_combinators_net_reducing_to_a_wiring():
    x, gamma, delta, _, rules = interaction_combinators()
    net = H.caps(x, x) >> delta @ delta >> x @ H.cups(x, x) @ x\
        >> gamma.transpose() >> delta >> gamma @ gamma
    for order in (rules, rules[::-1]):
        steps = list(net.normalize(*order))
        assert len(steps) == 5 and all(step.is_bijective for step in steps)
        assert steps[-1] == H.caps(x, x) @ H.caps(x, x)
    assert [len(step.boxes) for step in net.normalize(*rules)]\
        == [4, 6, 4, 2, 0]


def test_interaction_combinators_vicious_circle():
    x, gamma, _, _, rules = interaction_combinators()
    circle = (gamma.transpose() >> gamma).trace(2)
    loops = circle.normal_form(*rules)
    assert loops == H.spiders(0, 0, x @ x)


def test_rewrite_needs_an_interface():
    X = Ty("X")
    f, g = (Box(name, X, X).to_hypergraph() for name in "fg")
    rule = (f >> g, g >> f)
    assert list((f >> g >> f).rewrite(rule)) == [g >> f >> f]
    graph = f >> H.copy(X) >> (g >> f) @ X
    assert list(graph.rewrite(rule)) == []


def test_rewrite_modulo_frobenius_has_many_contexts():
    X = Ty("X")
    f, g = (Box(name, X, X).to_hypergraph() for name in "fg")
    graph = H.copy(X) >> (f >> g) @ (f >> g)
    rule = (H.id(X), f >> g)
    match = ((3, ), ())
    contexts = list(graph.complements(H.id(X), match))
    assert len(contexts) == 5
    assert all(context.plug(H.id(X)) == graph for context in contexts)
    rewrites = [context.plug(f >> g) for context in contexts]
    assert H.copy(X) >> (f >> g) @ (f >> f >> g >> g) in rewrites
    assert len(list(graph.rewrite(rule))) == 9 + 4 * 5


def test_rewrite_symmetric_boundary_complement():
    from discopy import symmetric
    X = symmetric.Ty("X")
    a1, a2, a3 = (symmetric.Box(name, dom, cod) for name, dom, cod in [
        ("a1", symmetric.Ty(), X), ("a2", X, symmetric.Ty()), ("a3", X, X)])
    graph, rule = (a1 >> a2).to_hypergraph(), (
        symmetric.Hypergraph.id(X), a3.to_hypergraph())
    assert list(graph.rewrite(rule)) == [(a1 >> a3 >> a2).to_hypergraph()]
    X = Ty("X")
    a1, a2, a3 = (Box(name, dom, cod).to_hypergraph() for name, dom, cod in [
        ("a1", Ty(), X), ("a2", X, Ty()), ("a3", X, X)])
    assert len(list((a1 >> a2).rewrite((H.id(X), a3)))) == 5


def test_rewrite_symmetric_is_convex():
    # Bonchi et al. II, Example 4.2: the rewrite needs a trace, so convex
    # rewriting misses it, even though DisCoPy's symmetric diagrams are traced.
    from discopy import hypergraph, symmetric
    results = []
    for module in (hypergraph, symmetric):
        X = module.Ty("X")
        e1, e2 = module.Box("e1", X, X @ X), module.Box("e2", X @ X, X)
        e3, e4 = module.Box("e3", X, X), module.Box("e4", X, X)
        left = X @ e1 >> module.Diagram.swap(X, X) @ X >> X @ e2
        right = module.Diagram.swap(X, X) >> e4 @ e4
        graph = e1 >> e3 @ X >> e2
        rule = (left.to_hypergraph(), right.to_hypergraph())
        results.append(list(graph.to_hypergraph().rewrite(rule)))
    frobenius_rewrites, symmetric_rewrites = results
    X = hypergraph.Ty("X")
    e3, e4 = (hypergraph.Box(name, X, X) for name in ("e3", "e4"))
    assert frobenius_rewrites == [(e4 >> e3 >> e4).to_hypergraph()]
    assert symmetric_rewrites == []


def test_rewrite_is_not_rewritable():
    from discopy import monoidal, copydiscard
    X = monoidal.Ty("X")
    f = monoidal.Box("f", X, X).to_hypergraph()
    with raises(AxiomError):
        list(f.rewrite((f, f)))
    copy = copydiscard.Hypergraph.copy(copydiscard.Ty("X"))
    with raises(AxiomError):
        list(copy.match(copy))


def test_homomorphisms_check_the_partial_maps():
    X, Y = map(Ty, "XY")
    f, g = (Box(name, X, X).to_hypergraph() for name in "fg")
    assert list((f >> g).homomorphisms(f, boxes={0: 0})) == [((0, 1), (0, ))]
    assert list((f >> g).homomorphisms(f, boxes={0: 1})) == []
    assert list(H.id(X @ Y).homomorphisms(H.id(X), spiders={0: 1})) == []
    assert list((f >> f).homomorphisms(f >> f, injective=True)) == [
        ((0, 1, 2), (0, 1))]


def test_is_convex_walks_every_consumer():
    X = Ty("X")
    f, g, k = (Box(name, X, X).to_hypergraph() for name in "fgk")
    host = f >> H.spiders(1, 2, X) >> g @ X >> H.spiders(2, 1, X) >> k
    reordered = type(host)(
        host.dom, host.cod, (host.boxes[0], host.boxes[2], host.boxes[1]), (
            host.dom_wires, (host.box_wires[0], host.box_wires[2],
                             host.box_wires[1]), host.cod_wires))
    for graph in (host, reordered):
        assert [graph.is_convex(match)
                for match in graph.homomorphisms(f >> k)] == [False]


class Counted(list):
    """A list of the box wires that counts what reads it."""
    def __init__(self, wires):
        super().__init__(wires)
        self.reads = 0

    def __getitem__(self, box):
        self.reads += 1
        return super().__getitem__(box)


def test_is_convex_stops_at_the_last_writer():
    # next#286: the walk used to visit every box downstream of the match, so
    # it cost the size of the host and matching over it cost its square.
    from discopy import symmetric

    class Host:
        """A host that borrows the method, as a Rewriter does."""
        is_convex = H.is_convex

        def __init__(self, graph):
            self.boxes, self.incidence = graph.boxes, graph.incidence
            self.box_wires = Counted(graph.box_wires)
            self.ranks = graph.ranks

    X = symmetric.Ty("X")
    f = symmetric.Box("f", X, X).to_hypergraph()
    reads = []
    for n in (8, 64):
        chain = symmetric.Hypergraph.id(X).then(*n * [f])
        assert chain.is_topologically_ordered
        host = Host(chain)
        assert host.is_convex(((0, 1), (0, )))
        reads.append(host.box_wires.reads)
    assert reads[0] == reads[1]  # it was n - 1 of them


def test_is_convex_walks_a_long_way_back():
    # The bound is the last box that writes into the image, so a path that
    # leaves the image and comes back several boxes later is still found.
    X = Ty("X")
    f, g, h, k = (Box(name, X, X).to_hypergraph() for name in "fghk")
    host = f >> g >> h >> k
    assert not host.is_convex(((0, 1, 2, 3, 4), (0, 3)))
    assert host.is_convex(((0, 1), (0, )))
    assert host.is_convex(((2, 3, 4), (2, 3)))


def test_rewrite_symmetric_reads_back_without_trace():
    from discopy import symmetric
    X = symmetric.Ty("X")
    f, g, h = (symmetric.Box(name, X, X) for name in "fgh")
    rewrite, = (f >> g).to_hypergraph().rewrite(
        (f.to_hypergraph(), h.to_hypergraph()))
    assert str(rewrite) == "h >> g"


def test_boundary_complement_is_linear_in_identity_wires():
    from discopy import symmetric
    X = symmetric.Ty("X")
    f = symmetric.Box("f", X, X).to_hypergraph()
    host = symmetric.Hypergraph.id(X).tensor(*8 * [f])
    pattern = symmetric.Hypergraph.id(X ** 8)
    match = next(host.match(pattern))
    assert len(list(host.complements(pattern, match))) == 1


def test_rewrite_errors():
    X, Y = map(Ty, "XY")
    f = Box("f", X, Y).to_hypergraph()
    with raises(AxiomError):
        list(f.rewrite((f, H.id(X))))
    with raises(AxiomError, match="not the hole"):
        f.plug(f)


def test_Rewriter_interaction_combinators():
    x, gamma, delta, _, rules = interaction_combinators()
    net = H.caps(x, x) >> delta @ delta >> x @ H.cups(x, x) @ x\
        >> gamma.transpose() >> delta >> gamma @ gamma
    rewriter = Rewriter(net)
    assert rewriter.normalize(*rules) == 5
    assert rewriter.to_hypergraph() == net.normal_form(*rules)


def test_Rewriter_substitute_is_the_pushout():
    from discopy import symmetric
    for module in (symmetric, None):
        X = Ty("X") if module is None else module.Ty("X")
        box = Box if module is None else module.Box
        f, g, m = box("f", X, X), box("g", X, X), box("m", X @ X, X)
        host = (f @ g >> m >> f >> g).to_hypergraph()
        left, right = (f >> g).to_hypergraph(), (g >> f).to_hypergraph()
        for match in host.match(left):
            context, = host.complements(left, match)
            rewriter = Rewriter(host)
            rewriter.substitute(left, right, match)
            assert rewriter.to_hypergraph() == context.plug(right)


def test_Rewriter_keeps_offsets():
    from discopy import symmetric
    X = symmetric.Ty("X")
    f, g = symmetric.Box("f", X, X), symmetric.Box("g", X, X)
    state = symmetric.Box("s", symmetric.Ty(), X)
    host = (X @ state >> f @ X >> X @ g >> f @ X).to_hypergraph()
    left, right = g.to_hypergraph(), (g >> g).to_hypergraph()
    match, = host.match(left)
    context, = host.complements(left, match)
    rewriter = Rewriter(host)
    rewriter.substitute(left, right, match)
    result = rewriter.to_hypergraph()
    assert result.offsets == context.plug(right).offsets
    assert not any(isinstance(box, symmetric.Permutation)
                   for box in result.to_diagram().boxes)


def test_Rewriter_merges_spiders():
    X = Ty("X")
    f, g = (Box(name, X, X).to_hypergraph() for name in "fg")
    rewriter = Rewriter(H.copy(X) >> (f >> g) @ (f >> g))
    assert rewriter.normalize((f >> g, H.id(X))) == 2
    assert rewriter.to_hypergraph() == H.copy(X)


def test_Rewriter_errors():
    X = Ty("X")
    f = Box("f", X, X).to_hypergraph()
    with raises(AxiomError):
        Rewriter(f).normalize((H.id(X), f))
    with raises(AxiomError):
        Rewriter(f).normalize((f, H.id(Ty())))
    left = H.copy(X) >> f @ X
    with raises(AxiomError):
        Rewriter(left).substitute(left, left, ((0, 1), (0, )))


def test_Rewriter_rules_are_rewritable():
    from discopy import copydiscard
    X = copydiscard.Ty("X")
    f = copydiscard.Box("f", X, X)
    host = (f >> f).to_hypergraph()
    for cod, wires in [(X @ X, (1, 1)), (copydiscard.Ty(), ())]:
        rule = copydiscard.Hypergraph(
            X, cod, (f, ), ((0, ), (((0, ), (1, )), ), wires))
        with raises(AxiomError, match="not rewritable"):
            Rewriter(host).normalize((rule, rule))


def test_Rewriter_is_convex_stops_at_the_last_writer():
    # next#402: the ids of a rewriter are no topological order, so its walk
    # read the whole cone below each match, half the host on a chain.
    from discopy import symmetric
    X = symmetric.Ty("X")
    f, g, h = (symmetric.Box(name, X, X).to_hypergraph() for name in "fgh")
    reads = []
    for n in (8, 64):
        rewriter = Rewriter(symmetric.Hypergraph.id(X).then(*n * [f, g]))
        rewriter.normalize((f >> g, h))
        rewriter.box_wires = Counted(rewriter.box_wires)
        match, = rewriter.homomorphisms(h >> h, boxes={0: 2 * n})
        assert rewriter.is_convex(match)
        reads.append(rewriter.box_wires.reads)
    assert reads[0] == reads[1]


def test_Rewriter_ranks_agree_with_the_whole_cone():
    # The fast is_convex of a Rewriter against its slow walk, and its ranks
    # against the wiring, along random rewrites of random hosts.
    from discopy import symmetric
    X = symmetric.Ty("X")
    f, g, h = (symmetric.Box(name, X, X) for name in "fgh")
    m, d = symmetric.Box("m", X @ X, X), symmetric.Box("d", X, X @ X)
    rules = [(left.to_hypergraph(), right.to_hypergraph()) for left, right in [
        (f >> g, h), (d >> m, f), (m >> f, symmetric.Swap(X, X) >> m >> g),
        (d >> g @ X, d >> X @ g), (h, d >> m), (f @ g, h @ h),
        (g @ f, symmetric.Swap(X, X))]]
    rng = random.Random(0)
    for _ in range(40):
        diagram = symmetric.Diagram.id(X @ X)
        for _ in range(rng.randrange(12)):
            box = rng.choice([f, g, h, m, d, symmetric.Swap(X, X)])
            if len(box.dom) <= len(diagram.cod):
                i = rng.randrange(len(diagram.cod) - len(box.dom) + 1)
                diagram >>= diagram.cod[:i] @ box\
                    @ diagram.cod[i + len(box.dom):]
        rewriter = Rewriter(diagram.to_hypergraph())
        for _ in range(20):
            assert all(rewriter.ranks[j] < rewriter.ranks[k]
                       for j, wires in enumerate(rewriter.box_wires)
                       if wires is not None for spider in wires[1]
                       for k, side, _ in rewriter.incidence[spider]
                       if side == 0)
            matches = [(left, right, match) for left, right in rules
                       for match in rewriter.homomorphisms(
                           left, injective=True)
                       if rewriter.glues(left, match)]
            assert all(rewriter.is_convex(match)
                       == rewriter.is_convex(match, bounded=False)
                       for _, _, match in matches)
            convex = [step for step in matches if rewriter.is_convex(step[2])]
            if not convex:
                break
            rewriter.substitute(*rng.choice(convex))


def test_rewriting_edge_cases():
    X = Ty("X")
    f, g, h, k = (Box(name, X, X).to_hypergraph() for name in "fghk")
    m = Box("m", X @ X, X).to_hypergraph()
    assert list((f >> f).homomorphisms(f @ f, injective=True)) == []
    assert list((f >> f).homomorphisms(f @ f))
    assert list(m.homomorphisms(H.copy(X) >> m)) == []
    assert not (f >> f).is_convex(((0, 0), (0, )))
    diamond = f >> H.copy(X) >> g @ h >> H.merge(X) >> k
    match, = diamond.homomorphisms(f)
    assert diamond.is_convex(match)
    glued = f >> H.copy(X) >> g @ X
    match, = glued.homomorphisms(f >> g)
    assert list(glued.complements(f >> g, match)) == []


def test_rewrite_keeps_the_offsets():
    from discopy import symmetric
    X = symmetric.Ty("X")
    f, g = symmetric.Box("f", X, X), symmetric.Box("g", X, X)
    a, k = symmetric.Box("a", symmetric.Ty(), X), symmetric.Box("k", X @ X, X)
    rewrite, = (f @ a >> k).to_hypergraph().rewrite(
        (f.to_hypergraph(), g.to_hypergraph()))
    assert str(rewrite) == "g @ a >> k"


def test_complements_are_lazy():
    X = Ty("X")
    f, g = (Box(name, X, X).to_hypergraph() for name in "fg")
    host = H.spiders(1, 40, X) >> f.tensor(*39 * [f])
    assert next(host.rewrite((H.id(X), f >> g))) is not None


def test_decoder():
    """ The one decoder of hypergraphs and maps (decision 8b of #56): boxes
    side by side share a layer when it foliates, plumbing fuses when it fuses,
    a state goes at the end of the scan by default, a layer with a diagram in
    it is whiskered box by box, a box of a subcategory or a sum stays one box
    of the category and a map over a concrete category, with no layers,
    decodes too. """
    from discopy import copydiscard, symmetric
    from discopy.combinatorial import Map
    from discopy.cospan.hypergraph import Decoder
    from discopy.tensor import Dim, Tensor
    X = copydiscard.Ty("X")
    f, g = copydiscard.Box("f", X, X), copydiscard.Box("g", X, X)
    side_by_side = copydiscard.Diagram((copydiscard.Layer(f, g), ), X @ X, X @ X)
    for foliate, expected in ((False, f @ g), (True, side_by_side)):
        decoder = Decoder(copydiscard.Diagram, X @ X, (0, 1), foliate=foliate)
        decoder.place(f, (0, ), (2, ))
        decoder.place(g, (1, ), (3, ))
        assert decoder.close((2, 3)) == expected
    for fuse in (False, True):
        decoder = Decoder(copydiscard.Diagram, X, (0, ), fuse=fuse)
        decoder.place(copydiscard.Copy(X), (0, ), (1, 2))
        assert len(decoder.close((2, 1)).inside) == (1 if fuse else 2)
    state, drop = copydiscard.Box("s", copydiscard.Ty(), X), copydiscard.Cofunction(X @ X, [0])
    decoder = Decoder(copydiscard.Diagram, X, (0, ))
    decoder.place(state, (), (1, ))
    assert decoder.close((0, 1)) == X @ state
    assert drop.to_map().to_hypergraph().to_diagram() == drop
    decoder = Decoder(copydiscard.Diagram, X, (0, ))
    assert decoder.beside((1, 2), (0, 1), ()) == 1
    assert decoder.beside((1, 2), (), (2, 0)) == 0
    assert decoder.beside((1, 2), (1, 0), (2, )) is None
    sx = symmetric.Ty("X")
    for box in (symmetric.Box("f", sx, sx),
                symmetric.Box("h", sx, sx) + symmetric.Box("k", sx, sx)):
        decoded = Hypergraph[symmetric.Diagram].from_box(box).to_diagram()
        assert type(decoded) is symmetric.Diagram and decoded.boxes == [box]
    t = Tensor([1, 2, 3, 4, 5, 6], Dim(2), Dim(3))
    assert (Map[Tensor].id(Dim(3)) @ Map[Tensor].from_box(t)
            >> Map[Tensor].swap(Dim(3), Dim(3))).to_diagram()\
        == Dim(3) @ t >> Tensor.swap(Dim(3), Dim(3))


def test_atoms():
    X, Y = map(Ty, "XY")
    f = Box("f", X, Y)
    graph = f.to_hypergraph()
    assert graph.atoms() == graph.to_diagram().atoms()
    assert f in graph.atoms()
    assert eval(str(graph), Diagram.str_environment(f)).to_hypergraph()\
        == graph


def test_Hypergraph_make_methods_insert_in_one_pass(monkeypatch):
    """
    However many boxes they insert, the ``make_*`` methods scan the wires and
    the types of the result once, i.e. they build one hypergraph rather than
    one per box, which also keeps them off the recursion limit.
    """
    for method, legs in [("make_bijective", (1, 2)),
                         ("make_left_monogamous", (2, 3)),
                         ("make_right_monogamous", (3, 2))]:
        X = Ty("X")
        graph = H.spiders(*legs, X)
        for _ in range(9):
            graph = graph @ H.spiders(*legs, X)
        scans = []
        monkeypatch.setattr(
            H, "scan_types", lambda self, spiders=None: scans.append(self))
        result = getattr(graph, method)()
        monkeypatch.undo()
        assert len(scans) == 1 and len(result.boxes) == 10


def test_Hypergraph_make_left_monogamous_merges_in_port_order():
    """
    The legs of a merge read their ports in order, where they used to read
    them in the iteration order of a ``set`` of port indices: the ports of
    the first spider below are ``{6, 7, 8}``, which iterates ``8, 6, 7``.
    """
    X = Ty("X")
    effect = H.spiders(3, 0, X)
    graph = (effect @ effect @ effect).make_left_monogamous()
    assert [dom for dom, _ in graph.wires[1]]\
        == [(6, 7, 8), (3, 4, 5), (0, 1, 2)]
    assert graph.boxes == 3 * (Spider(3, 1, X), )


def test_Hypergraph_make_monogamous_inserts_in_one_pass(monkeypatch):
    """
    However many cups and caps it inserts, ``make_monogamous`` scans the
    wires and the types of the result once, i.e. it builds one hypergraph
    rather than one per box, which also keeps it off the recursion limit.
    """
    X = Ty("X")
    transpose = Box("f", X, X).transpose().to_hypergraph()
    graph = transpose
    for _ in range(9):
        graph = graph @ transpose
    scans = []
    monkeypatch.setattr(
        H, "scan_types", lambda self, spiders=None: scans.append(self))
    result = graph.make_monogamous()
    monkeypatch.undo()
    assert len(scans) == 1 and len(result.boxes) == 30
    assert result.is_monogamous


def test_Hypergraph_make_monogamous_carries_leg_order():
    """
    The legs of each cup and cap read :meth:`Hypergraph.leg_order` on the
    graph the pass starts from, which is the answer the recursion read on the
    graph as it stood: both caps below reorder their legs, the second one
    after the first has already been inserted.
    """
    from discopy import compact
    a, b, c, d = map(compact.Ty, "abcd")
    f, g = compact.Box("f", d, d), compact.Box("g", c @ b, a)
    graph = Hypergraph[compact.Diagram](
        d.r @ a, b.r @ c.r @ d.r @ a @ a, (f, g),
        ((0, 1), (((2, ), (2, )), ((3, 4), (5, ))), (4, 3, 0, 1, 5)))
    assert graph.make_monogamous().boxes == (
        f, compact.Cap(c.r, c), compact.Cap(b.r, b), g)


def test_Hypergraph_explicit_trace_of_n_wires_is_the_n_nested_ones():
    """
    The ``n``-wire trace is the nest of ``n`` one-wire traces, on both kinds
    of ``Trace``: a class, where the whole nest is one trace box on
    the diagram, and a class method, where the cups and caps of a pivotal
    category are atomic and the nest is the onion of ``n`` pairs. So taking
    them in one pass is the same term, not just the same morphism.
    """
    from discopy import compact, hypergraph
    from discopy.feedback import comarkov, copydiscard, symmetric
    for module in (symmetric, copydiscard, comarkov, compact, hypergraph):
        X, A = module.Ty("X"), module.Ty("A")
        for n in (1, 2, 3):
            for left in (False, True):
                typ = X ** n @ A if left else A @ X ** n
                graph = module.Box("f", typ, typ).to_hypergraph()
                nested = graph
                for _ in range(n):
                    nested = nested.explicit_trace(1, left)
                assert graph.explicit_trace(n, left) == nested, (
                    module.__name__, n, left)


def test_Hypergraph_explicit_trace_builds_the_onion_in_one_call(monkeypatch):
    """
    Over a pivotal category the ``n``-wire trace is an onion of ``n`` cup and
    cap pairs around the graph, and the whole onion goes to one constructor
    call. Composing it pair by pair built ``2 * n`` intermediate graphs, each
    scanning a boundary that grows with ``n``, which is what made
    ``make_causal`` quadratic in the wires it traces (#536).
    """
    from discopy import compact, hypergraph
    for module in (compact, hypergraph):
        graph = module.Box(
            "f", module.Ty("X") ** 8, module.Ty("X") ** 8).to_hypergraph()
        for left in (False, True):
            calls, init = [], module.Hypergraph.__init__

            def counted(self, *args, _init=init, _calls=calls, **kwargs):
                _calls.append(None)
                return _init(self, *args, **kwargs)

            monkeypatch.setattr(module.Hypergraph, "__init__", counted)
            result = graph.explicit_trace(4, left)
            monkeypatch.undo()
            assert len(calls) == 1, (module.__name__, left, len(calls))
            nested = graph
            for _ in range(4):
                nested = nested.explicit_trace(1, left)
            assert result.boxes == nested.boxes, (module.__name__, left)
            assert result.wires == nested.wires, (module.__name__, left)
            assert result.spider_types == nested.spider_types


def test_Hypergraph_explicit_trace_keeps_an_overridden_factory(monkeypatch):
    """
    The onion in one call *is* the pivotal trace, so it is built only when
    ``Trace`` is pivotal's own ``Trace`` box: a category overriding it
    with a class method gets the nest its own factory builds, one wire at a
    time, rather than the cups and caps it never asked for.
    """
    from discopy import hypergraph, pivotal
    pivotal_trace, calls = pivotal.Diagram.dual_trace.__func__, []

    def overridden(cls, diagram, left=False):
        calls.append(left)
        return pivotal_trace(cls, diagram, left)

    X = hypergraph.Ty("X")
    graph = hypergraph.Box("f", X ** 8, X ** 8).to_hypergraph()
    onion = graph.explicit_trace(4)
    monkeypatch.setattr(
        hypergraph.Diagram, "Trace", classmethod(overridden))
    assert graph.explicit_trace(4) == onion
    monkeypatch.undo()
    assert calls == 4 * [False]


def test_Hypergraph_trace_backward_wires_loops(monkeypatch):
    """
    ``trace_backward_wires`` cuts one wire at a time in a loop, so a graph
    with many wires to cut does not nest one frame per cut as it used to,
    which raised ``RecursionError`` at a thousand of them; and the traces it
    counts are taken in one call rather than one per cut, from the one frame
    of the loop.
    """
    import inspect
    X = Ty("X")
    scalar = H.spiders(0, 0, X)
    graph = scalar.tensor(*19 * [scalar])
    explicit_trace, calls = H.explicit_trace, []

    def counted(self, n=1, left=False):
        calls.append((n, sum(frame.function == "trace_backward_wires"
                             for frame in inspect.stack())))
        return explicit_trace(self, n, left)

    monkeypatch.setattr(H, "explicit_trace", counted)
    result = graph.trace_backward_wires()
    monkeypatch.undo()
    assert calls == [(20, 1)]
    assert len(result.boxes) == 40 and result.is_causal


def test_Hypergraph_then_and_tensor_scan_what_they_fuse(monkeypatch):
    # next#536: every composition and tensor checked the type of every
    # spider again, so building a hypergraph step by step was quadratic.
    from discopy import cospan
    scanned = []
    assert_isatomic = cospan.hypergraph.assert_isatomic
    monkeypatch.setattr(cospan.hypergraph, "assert_isatomic", lambda *args: (
        scanned.append(args), assert_isatomic(*args))[1])
    X = Ty("X")
    f = Box("f", X, X).to_hypergraph()
    counts = []
    for n in (8, 64):
        scanned.clear()
        H.id(X).then(*n * [f]).tensor(*n * [f])
        counts.append(len(scanned))
    assert counts[1] <= 8 * counts[0]
    with raises(AxiomError):
        H(X, X, (), ((0, ), (), (0, )), {0: Ty("Y")})


def test_Hypergraph_compares_the_diagram_of_a_box_as_a_hypergraph():
    from discopy.closed.copydiscard import (
        Ty, Box, Cofunction, Copy, Curry, Diagram)
    from discopy.copydiscard import Layer
    A = Ty("A")
    b = A >> A
    layer = Layer(Cofunction(A @ A, []), Box("f", Ty(), b))
    term = Curry(Diagram(inside=(layer, ), dom=A @ A, cod=b), n=1, left=True)
    for diagram in (term, term >> Copy(term.cod)):
        graph = diagram.to_hypergraph()
        assert type(graph).str_transparency(graph)
        environment = Diagram.str_environment(diagram)
        back = eval(str(graph), environment).to_hypergraph()
        assert back.boxes != graph.boxes
        assert back == graph and hash(back) == hash(graph)


def test_Hypergraph_to_diagram_locations_disjoint_layers():
    from discopy import symmetric
    sx = symmetric.Ty("X")
    s_io = symmetric.Box("io", sx, sx, locations={"io"})
    s_both = symmetric.Box("both", sx, sx, locations={"io", "mem"})
    s_pure = symmetric.Box("a", sx, sx)
    sd = s_io @ sx >> sx @ s_both
    decoded = sd.to_hypergraph().to_diagram()
    assert len(decoded) == 2
    assert decoded.dagger().to_hypergraph() == sd.dagger().to_hypergraph()
    assert sd.foliation().dagger().to_hypergraph() == sd.dagger().to_hypergraph()
    sd3 = s_io @ sx @ sx >> sx @ s_pure @ sx >> sx @ sx @ s_both
    decoded3 = sd3.to_hypergraph().to_diagram()
    assert decoded3.to_hypergraph() == sd3.to_hypergraph()
    assert decoded3.dagger().to_hypergraph() == sd3.dagger().to_hypergraph()


def test_Hypergraph_box_setoid_functoriality_and_data():
    """
    ``box_setoid`` builds on ``box.setoid()``, so drawing-only attributes such
    as ``drawing_name`` do not break functoriality and ``Elementwise`` bubbles
    holding ``np.ndarray`` or ``list`` data compare and hash cleanly.
    """
    import numpy as np
    from discopy import tensor
    from discopy.quantum import gates

    t = tensor.Box("t", tensor.Dim(2), tensor.Dim(2), [1, 0, 0, 1])
    e1 = tensor.Elementwise(t @ t, drawing_name="foo")
    e2 = tensor.Elementwise(t @ t, drawing_name="bar")
    assert e1 == e2
    for wrap in (lambda b: b, lambda b: b >> tensor.Diagram.spiders(
            1, 2, b.cod)):
        h1, h2 = wrap(e1).to_hypergraph(), wrap(e2).to_hypergraph()
        assert h1 == h2 and hash(h1) == hash(h2)

    b_arr = t.bubble(data=np.array([1, 2]))
    b_list = t.bubble(data=[1, 2])
    assert b_arr == b_list
    for wrap in (lambda b: b, lambda b: b >> tensor.Diagram.spiders(
            1, 2, b.cod)):
        h1, h2 = wrap(b_arr).to_hypergraph(), wrap(b_list).to_hypergraph()
        assert h1 == h2 and hash(h1) == hash(h2)

    assert (t.bubble(func=abs).to_hypergraph()
            != t.bubble(func=round).to_hypergraph())

    crz, ctrl = gates.CRz(.5), gates.Controlled(gates.Rz(.5))
    assert crz == ctrl
    assert crz.to_hypergraph() == ctrl.to_hypergraph()
    assert hash(crz.to_hypergraph()) == hash(ctrl.to_hypergraph())


def test_Hypergraph_homomorphisms_and_rewriter_use_box_setoid():
    """
    ``homomorphisms`` (via ``extend_box``) and ``Rewriter.matches`` compare
    boxes with ``box_setoid`` so hypergraph-equal curries match and rewrite.
    """
    from discopy.closed.copydiscard import Box, Curry, Ty
    from discopy.cospan.hypergraph import Rewriter

    a, b = Ty("a"), Ty("b")
    f, g = Box("f", a, a), Box("g", b, b)
    c1 = Curry(f @ g, 1).to_hypergraph()
    c2 = Curry(a @ g >> f @ b, 1).to_hypergraph()
    assert c1 == c2 and hash(c1) == hash(c2)
    assert list(c1.homomorphisms(c2)) == [((0, 1), (0, ))]

    h = Box("h", c1.dom, c1.cod).to_hypergraph()
    rewriter = Rewriter(c1)
    assert rewriter.normalize((c2, h)) == 1
    assert rewriter.to_hypergraph() == h

    assert (Curry(f, 0, True).to_hypergraph()
            != Curry(f, 0, False).to_hypergraph())


def test_Hypergraph_box_setoid_other_diagram_fields():
    """
    Diagram-valued attributes outside ``args`` (such as ``state`` and
    ``effect`` on feedback loops or a custom box's sub-diagram) are compared
    as hypergraphs without breaking ``box.setoid()``.
    """
    from discopy import symmetric

    x, y = symmetric.Ty("x"), symmetric.Ty("y")
    f, g = symmetric.Box("f", x, x), symmetric.Box("g", y, y)
    d1, d2 = f @ g, x @ g >> f @ y
    d3 = f @ f

    class LoopLike(symmetric.Box):
        serialised_attrs = ("*args", "dom", "cod", "state", "effect")

        def __init__(self, arg, state, effect):
            self.state, self.effect = state, effect
            super().__init__(
                f"LoopLike({arg}, {state}, {effect})",
                arg.dom, arg.cod, args=(arg, ))

    l1 = LoopLike(d1, state=d1, effect=d2).to_hypergraph()
    l2 = LoopLike(d2, state=d2, effect=d1).to_hypergraph()
    l3 = LoopLike(d1, state=d3, effect=d2).to_hypergraph()
    assert l1 == l2 and hash(l1) == hash(l2)
    assert l1 != l3

    class NamedSub(symmetric.Box):
        serialised_attrs = ("name", "dom", "cod", "sub")

        def __init__(self, name, dom, cod, sub):
            self.sub = sub
            super().__init__(name, dom, cod)

        def setoid(self):
            return super().setoid() + (self.sub, )

    n1 = NamedSub("w", x, x, d1).to_hypergraph()
    n2 = NamedSub("w", x, x, d2).to_hypergraph()
    n3 = NamedSub("w", x, x, d3).to_hypergraph()
    n4 = NamedSub("other", x, x, d1).to_hypergraph()
    assert n1 == n2 and hash(n1) == hash(n2)
    assert n1 != n3 and n1 != n4


def test_Hypergraph_hash_keeps_an_ordinary_box_with_unhashable_data():
    """
    The slow path of ``__hash__`` hashes only the boxes whose
    ``box_setoid`` is not the box itself, so an ordinary box with ``list``
    data hashes off the fast path, as it did before ``box_setoid``.
    """
    from discopy import hypergraph as fr

    x = fr.Ty("x")
    h1, h2 = (
        (fr.Spider(1, 2, x) >> fr.Box("f", x, x, data=[1, 2]) @ fr.Id(x))
        .to_hypergraph() for _ in range(2))
    assert not h1.is_fast_eligible
    assert h1 == h2 and hash(h1) == hash(h2)


def test_Hypergraph_hash_of_a_name_out_of_ascii():
    from discopy import compact
    from discopy.interaction import Agent, Net
    A = compact.Ty("A")
    gamma, gamma_r = Agent("γ", A @ A, A), Agent("γ", A.r @ A.r, A.r)
    h1, h2 = ((gamma @ gamma_r >> Net.cups(A, A.r)).to_hypergraph()
              for _ in range(2))
    assert not h1.is_fast_eligible
    assert h1 == h2 and hash(h1) == hash(h2)


def test_Hypergraph_eq_of_boxes_away_from_the_first_input():
    """The first input is a bare wire here, so distances from it tell no two
    boxes apart, and comparing the boxes listed backwards took for ever."""
    from discopy.hypergraph import Box, Hypergraph, Ty

    x = Ty("x")
    f = Box("f", x, x)
    # One copy, from the two inputs 0 and 1 to the spiders 2, ..., 11.
    copy = [(0, 2), (1, 2), (2, 3), (2, 3), (2, 3), (2, 4), (2, 5), (3, 6),
            (3, 6), (4, 7), (5, 7), (7, 8), (7, 8), (7, 8), (7, 9), (7, 10),
            (8, 11)]
    # Six disjoint copies, after the spider of the bare wire.
    wires = [(12 * i + a + 1, 12 * i + b + 1)
             for i in range(6) for a, b in copy]
    dom = (0, ) + tuple(12 * i + s for i in range(6) for s in (1, 2))

    def diagram(wires):
        return Hypergraph(x ** len(dom), Ty(), (f, ) * len(wires), (
            dom, tuple(((a, ), (b, )) for a, b in wires), ()), (x, ) * 73)

    assert diagram(wires) == diagram(wires[::-1])


def test_Hypergraph_simplify_keeps_the_order_on_a_location():
    from discopy.tensor import Box, Diagram, Dim
    x = Dim(2)
    f, g = (Box(n, x, x, [1, 2, 3, 4], locations={'io'}) for n in 'fg')
    d = (x @ Diagram.caps(x, x) >> x @ x @ g >> f @ x @ x
         >> Diagram.cups(x, x) @ x)
    a = d.to_hypergraph()
    assert a.simplify().boxes == (g, f)
    assert a.simplify() == a
