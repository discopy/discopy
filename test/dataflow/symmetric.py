import pickle

from pytest import raises

from discopy import feedback, python, stream
from discopy.dataflow.symmetric import *
from discopy.utils import AxiomError, dumps, loads


def test_invalid_inputs():
    with raises(ValueError):
        HeadOb(Wire("X").delay())
    with raises(ValueError):
        TailOb(Wire("X").delay())
    with raises(ValueError):
        TailOb(Wire("X"))


def test_Head_Tail_FollowedBy_to_tree():
    from discopy import dataflow
    X, Y = Ty(Wire("X", is_constant=False)), Ty("Y")
    f = Box("f", X, Y)
    for term in (X.head, X.tail, X.head.delay(), f.head, f.tail, f.tail.delay(2),
                 FollowedBy(X), FollowedBy(X, is_dagger=True).delay()):
        assert loads(dumps(term)) == term
        assert pickle.loads(pickle.dumps(term)) == term
        assert eval(repr(term)) == term


def test_Head_Tail_dagger():
    from itertools import product
    x, y = (Ty(Wire(name, is_constant=False)) for name in "xy")
    f, g = Box("f", x, y), Box("g", y, x)
    for arg, part, steps in product((f, f >> g), ("head", "tail"), (0, 2)):
        term = getattr(arg, part).delay(steps)
        dagger = getattr(arg.dagger(), part).delay(steps)
        assert term.dagger() == term[::-1] == dagger
        assert type(term.dagger()) is type(term)
        assert term.dagger().dagger() == term
    assert (f.head >> g.head).dagger() == g.dagger().head >> f.dagger().head


def test_FollowedBy_delay():
    X = Ty("X")
    for is_dagger in (False, True):
        fby = FollowedBy(X, is_dagger)
        assert fby.delay().delay() == fby.delay(2)\
            == FollowedBy(X, is_dagger, time_step=2)
        assert fby.delay(2).dom == fby.dom.delay(2)
        assert fby.delay(2).cod == fby.cod.delay(2)


def test_Functor_sends_equal_heads_to_equal_images():
    """ The head and tail of a daggered wire are named after its string,
    which shows the dagger, so that they are not those of the wire it
    daggers, which a functor sends elsewhere (next#445). """
    X, Y, Z = map(Ty, "XYZ")
    W = Ty(Wire("W", is_constant=False))
    F = Functor({X: Y @ Z, W: Ty(Wire("V", is_constant=False))}, {})
    types = [X.head, X[::-1].head, W.tail, W[::-1].tail, W.head]
    assert len(set(types)) == len(types)
    assert F(X.head) == (Y @ Z).head != (Z[::-1] @ Y[::-1]).head\
        == F(X[::-1]).head == F(X[::-1].head)
    assert F(W[::-1].tail) == F(W[::-1]).tail
    for term in types:
        assert eval(str(term), {"X": X, "W": W}) == term


def test_functor_preserves_the_boundary_of_FollowedBy():
    x, y = (Ty(Wire(name, is_constant=False)) for name in "xy")
    F, identity = Functor({x: y}, {}), Functor(lambda t: t, lambda f: f)
    for fby in (FollowedBy(x), FollowedBy(x, is_dagger=True),
                FollowedBy(x, is_dagger=True).delay()):
        assert identity(fby) == fby
        assert (F(fby).dom, F(fby).cod) == (F(fby.dom), F(fby.cod))
    iso = FollowedBy(x) >> FollowedBy(x).dagger()
    assert F(iso) == FollowedBy(y) >> FollowedBy(y).dagger()


def test_stream_boxes_raise_into_a_codomain_without_streams():
    X = Ty("X")
    f = Box("f", X, X)
    F = Functor({X: int}, {f: lambda n: n + 1}, cod=python.Function)
    assert F(f.delay())(1) == F(f)(1) == 2
    for term in (X.head, f.head, f.tail, FollowedBy(X), f.head.delay()):
        with raises(AxiomError):
            F(term)


def test_HeadOb_TailOb_dagger():
    X = Ty(Wire("X", is_constant=False))
    for term in (X.head, X.tail, X.head.delay(2), X.tail.delay()):
        assert term.dagger().dagger() == term
        assert type(term.dagger().inside[0]) is type(term.inside[0])
    with raises(TypeError):
        Wire("X", is_constant=1)


def test_terms_evaluate_back_to_dataflow():
    from discopy.dataflow import copydiscard
    for diagram in (Diagram, copydiscard.Diagram):
        d = diagram.id(diagram.ob("x"))
        assert d.to_term().eval() == d
        assert type(d.to_term().eval()) is diagram


def test_mapping_or_callable_raises_into_a_codomain_without_streams():
    from discopy import symmetric
    X, Y = Ty("X"), symmetric.Ty("Y")
    f, g, fby = Box("f", X, X), symmetric.Box("g", Y, Y), FollowedBy(X)
    terms = (X.head, X.head.delay(), f.head, f.tail.delay(), fby, fby[::-1])
    for F in (Functor({X: Y, X.head: Y, X.head.delay(): Y},
                      {f: g, f.head: g, f.tail.delay(): g, fby: g},
                      cod=symmetric.Diagram),
              Functor(lambda _: Y, lambda _: g, cod=symmetric.Diagram)):
        for term in terms:
            with raises(AxiomError, match="symmetric.Diagram is no abc.DataflowCategory"):
                F(term)


def test_hypergraph_has_the_primitives():
    X = Ty(Wire("X", is_constant=False))
    f = Box("f", X, X)
    for term in (f.head.delay(2), f.tail.delay(), FollowedBy(X)[::-1].delay()):
        graph = term.to_hypergraph()
        assert graph.boxes == (term, ) and graph.to_diagram() == term
    assert f.delay(2).to_hypergraph() == f.to_hypergraph().delay(2)
    assert Equation((f >> f).head, Head(f >> f >> Id(X)))


def test_up_to_streams_tells_apart_what_the_laws_identify():
    x, y = (Ty(Wire(name, is_constant=False)) for name in "xy")
    f, g = Box("f", x, y), Box("g", x, y)
    fby = Diagram.followed_by
    assert up_to_streams(f.head @ f.tail.delay() >> fby(y))\
        == up_to_streams(fby(x) >> f)\
        != up_to_streams(f.head @ g.tail.delay() >> fby(y))
    assert up_to_streams(f.head) != up_to_streams(f.tail)
    assert up_to_streams((f >> Box("h", y, x)).tail)\
        != up_to_streams(f.tail >> Box("k", y, x).tail)


def test_to_stream_keeps_the_data_of_a_box():
    X = Ty(Wire("X", is_constant=False))
    f, g = Box("f", X, X, data=1), Box("f", X, X, data=2)
    assert f.to_stream().later.now.data == 1
    assert up_to_streams(f) != up_to_streams(g)


def test_to_stream_of_head_and_tail():
    X = Ty(Wire("X", is_constant=False))
    f = Box("f", X, X)
    stream = f.to_stream()
    assert f.head.to_stream().now == stream.now
    assert f.tail.to_stream().now == stream.later.now
    assert f.tail.to_stream().later.now == stream.later.later.now
