from pytest import importorskip, raises

from discopy.utils import AxiomError
from discopy.pivotal import *


def test_trace():
    with raises(AxiomError):
        Box("f", "x", "y").trace()


def test_Sum():
    f = Box("f", "x", "x")
    assert Sum([f]) == f
    assert isinstance(f + f, Sum) and (f + f).terms == (f, f)
    image = Functor(lambda x: x, {f: f + f})(f)
    assert isinstance(image, Sum) and image.terms == (f, f)


def test_Box_is_traced():
    from discopy import feedback
    X = Ty("X")
    assert isinstance(Box("f", X, X), feedback.monoidal.Box)


def test_subs_keeps_winding_number_and_time_step():
    phi = importorskip("sympy").Symbol("phi")
    from discopy.lambek.pregroup import Ty as P, Word
    X = Ty("X")
    f = Box("f", X, X @ X, data=phi)
    assert f.delay().r.subs(phi, 1) == f.subs(phi, 1).delay().r
    assert f.lambdify(phi)(1).r[::-1] == f.r[::-1].lambdify(phi)(1)
    n, s = P("n"), P("s")
    word = Word("w", n @ s, dom=n.r, data=phi)
    assert word.l.subs(phi, 1) == Word("w", n @ s, dom=n.r, data=1).l


def test_Bubble_rotate():
    X, Y = map(Ty, "XY")
    bubble = Box("f", X, Y).bubble()
    assert bubble.r.z == bubble.l.z == 1 and bubble.r.r == bubble



def test_TemperleyLieb_against_compact_hypergraphs():
    import random
    from discopy import compact

    def build(steps):
        X, Y = map(Ty, "XY")
        result = Id(X @ Y)
        for kind, i, atom in steps:
            cod = result.cod
            if kind == "cup" and i + 1 < len(cod) and cod[i].r == cod[i + 1]:
                cup = Cup(cod[i:i + 1], cod[i + 1:i + 2])
                result >>= cod[:i] @ cup @ cod[i + 2:]
            elif kind == "cap" and i <= len(cod):
                wire = (X, Y)[atom]
                result >>= cod[:i] @ Cap(wire, wire.r) @ cod[i:]
        return result

    def to_compact(diagram):
        unfolded = Id(diagram.dom)
        for layer in diagram.inside:
            unfolded >>= layer[0].to_generators()\
                if isinstance(layer[0], TemperleyLieb)\
                else Diagram((layer, ), layer.dom, layer.cod)
        return eval(repr(unfolded).replace("pivotal.", "compact."),
                    {"compact": compact})

    rng, fused = random.Random(0), 0
    for _ in range(300):
        diagram = build([(rng.choice(["cup", "cap"]), rng.randint(0, 4),
                          rng.randint(0, 1)) for _ in range(rng.randint(2, 7))])
        result = diagram.foliation()
        fused += any(isinstance(layer[0], TemperleyLieb)
                     for layer in result.inside)
        assert compact.Equation(to_compact(diagram), to_compact(result))
    assert fused > 50
    X = Ty("X")
    assert not compact.Equation(
        to_compact(Cap(X, X.r) >> Cup(X, X.r)), to_compact(Id(Ty())))


def test_TemperleyLieb_loops():
    X, Y = map(Ty, "XY")
    loop = lambda w: Cap(w, w.r) >> Cup(w, w.r)
    nested = Cap(X, X.r) >> X @ loop(Y) @ X.r >> Cup(X, X.r)
    assert nested.foliation() == TemperleyLieb(
        Ty(), Ty(), [], [(0, [(X, [(Y, [])])])])
    assert nested.foliation() != (loop(X) @ loop(Y)).foliation()
    assert (loop(X) @ loop(Y)).foliation() == (loop(Y) @ loop(X)).foliation()
    assert (X @ loop(Y)).foliation() != (loop(Y) @ X).foliation()
    assert loop(X).foliation() != loop(X.r).foliation()
    above = Cup(X, X.r) @ loop(Y) >> Cap(X, X.r)
    below = loop(Y) @ Cup(X, X.r) >> Cap(X, X.r)
    assert above.foliation() == below.foliation()
    for diagram in (nested, above, X @ loop(Y) @ X.r >> Cup(X, X.r)):
        value, = diagram.foliation().boxes
        assert value.to_generators().foliation() == value
        assert value[::-1] == value.to_generators()[::-1].foliation()
        assert value.r == value.to_generators().r.foliation()

