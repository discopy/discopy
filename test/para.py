# -*- coding: utf-8 -*-

from pytest import raises

from discopy import closed, comarkov, compact, hypergraph, copydiscard
from discopy import feedback
from discopy.para import (
    Closed, Comarkov, Compact, Feedback, Functor, Hypergraph, Markov, Para,
    Symmetric, Traced, levels)
from discopy import python
from discopy.python import Function
from discopy.symmetric import Box, Diagram, Ty
from discopy.utils import AxiomError

x, y, z, p, q = map(Ty, "xyzpq")
f = Symmetric(x, y, Box("f", x @ p, y), p)
g = Symmetric(y, z, Box("g", y @ q, z), q)


def test_zero_twists_need_no_dagger():
    X = compact.Ty("X")
    assert Compact.twists(X, 0) == Compact.id(X)


def test_errors():
    with raises(AxiomError):
        Symmetric(x, y, Box("f", x @ p, y), q)
    with raises(AxiomError):
        Symmetric(x, z, Box("f", x @ p, y), p)
    with raises(AxiomError):
        g >> f
    with raises(AxiomError):
        f.reparam(Box("r", q, q))


def test_symmetric_axioms():
    assert f >> Symmetric.id(y) == f == Symmetric.id(x) >> f
    assert (f @ g.dom >> f.cod @ g).is_parallel(f @ g)
    swap = Symmetric.swap(x, y)
    assert (swap >> Symmetric.swap(y, x)).inside.simplify()\
        == Diagram.id(x @ y)
    assert Symmetric.permutation((1, 0), (x, y)).inside.simplify()\
        == swap.inside
    assert Symmetric.braid(x, y) == swap


def test_permutation():
    perm = Symmetric.permutation([1, 2, 0], (x, y, z))
    assert perm.inside == Diagram.permutation([1, 2, 0], x @ y @ z)
    assert perm.param == perm.copar == Ty()
    i, s, fl = python.Ty(int), python.Ty(str), python.Ty(float)
    perm = Symmetric[Function].permutation([1, 2, 0], (i, s, fl))
    assert perm.dom == i @ s @ fl and perm.cod == s @ fl @ i
    assert perm.inside(1, "a", 2.5) == ("a", 2.5, 1)


def test_trace():
    x, y, z, p = map(feedback.symmetric.Ty, "xyzp")
    Box, Diagram = feedback.symmetric.Box, feedback.symmetric.Diagram
    t = Traced(x @ y, z @ y, Box("t", x @ y @ p, z @ y), p)
    assert t.trace(0) == t
    inside = x @ Diagram.swap(p, y) >> t.inside
    assert t.trace() == Traced(x, z, inside.trace(), p)
    u = Traced(y @ x, y @ z, Box("u", y @ x @ p, y @ z), p)
    assert u.trace(left=True) == Traced(x, z, u.inside.trace(left=True), p)


def test_reparam():
    r, s = Box("r", q, p), Box("s", p, q)
    assert f.reparam(r).param == q
    assert f.reparam(r).reparam(s) == f.reparam(s >> r)
    assert (f @ g).reparam(r @ s).param == q @ p


def test_markov():
    X = copydiscard.Ty("x")
    assert Markov.copy(X, 3) == Markov.lift(copydiscard.Diagram.copy(X, 3))
    assert Markov.copy(X).param == copydiscard.Ty()


def test_comarkov():
    X = comarkov.Ty("x")
    assert Comarkov.merge(X, 3) == Comarkov.lift(comarkov.Diagram.merge(X, 3))
    assert Comarkov.noise(X) == Comarkov.lift(comarkov.Noise(X))
    assert Comarkov.merge(X).param == comarkov.Ty()
    X = hypergraph.Ty("x")
    assert Hypergraph.merge(X) == Hypergraph.lift(hypergraph.Spider(2, 1, X))


def test_closed():
    a, b, c, P = map(closed.copydiscard.Ty, "abcP")
    k = Closed(a @ b, c, closed.copydiscard.Box("k", a @ b @ P, c), P)
    assert Closed.ev(c, b).param == closed.copydiscard.Ty()
    left, right = k.curry(left=True), k.curry(left=False)
    assert k.curry() == left
    assert k.curry(0) == k == k.curry(0, left=False)
    assert (left.dom, left.cod, left.param) == (a, c << b, P)
    assert (right.dom, right.cod, right.param) == (b, a >> c, P)
    assert left.inside\
        == (a @ closed.copydiscard.Diagram.swap(P, b) >> k.inside).curry(left=True)
    with raises(ValueError):
        Closed(a @ b, c, closed.copydiscard.Box("k", a @ b, c @ P), copar=P).curry()


def test_closed_curry_stays_in_the_domain():
    a, b, c, P = map(closed.copydiscard.Ty, "abcP")
    k = Closed(a @ b, c, closed.copydiscard.Box("k", a @ b @ P, c), P)
    for n, left in [(3, True), (3, False), (-1, True), (-1, False)]:
        with raises(ValueError, match="off a @ b"):
            k.curry(n, left=left)


def test_feedback():
    x, y, z, P = map(feedback.copydiscard.Ty, "xyzP")
    f = Feedback(x @ y.delay(), z @ y,
                 feedback.copydiscard.Box("f", x @ y.delay() @ P, z @ y), P)
    fb = f.feedback()
    assert (fb.dom, fb.cod, fb.param) == (x, z, P)
    assert fb == f.feedback(1) == f.feedback(mem=y) == f.feedback(cod=z)
    assert f.delay().param == P.delay()
    with raises(NotImplementedError):
        f.feedback(left=True)


def test_compact():
    x, y = map(compact.Ty, "xy")
    assert Compact.cups(x, x.r) == Compact.lift(compact.Diagram.cups(x, x.r))
    assert Compact.caps(x, x.l).param == compact.Ty()
    k = Compact(x @ y, x,
                compact.Box("k", x @ y @ compact.Ty("P"), x),
                compact.Ty("P"))
    assert k.curry(left=True).cod == x << y
    P = compact.Ty("P")
    h = Compact(x @ y, x, compact.Box("h", x @ y, x @ P), copar=P)
    assert (h.curry().cod, h.curry().copar) == (x << y, P)


def test_hypergraph():
    X = hypergraph.Ty("x")
    assert Hypergraph.spiders(1, 2, X)\
        == Hypergraph.lift(hypergraph.Diagram.spiders(1, 2, X))


def test_python():
    f, ff = python.Ty(float), python.Ty(float, float)
    inside = Function(lambda a, w, b: w * a + b, f ** 3, f)
    layer = Symmetric[Function](f, f, inside, ff)
    with raises(TypeError):
        Symmetric[Function]((float, ), (float, ), inside, (float, float))
    pair = layer @ layer
    assert pair.inside(1., 2., 10., 0., 3., 5.) == (10., 11.)


def test_copar():
    m, n = Ty("m"), Ty("n")
    t = Symmetric(x, y, Box("t", x @ p, y @ m), p, m)
    with raises(AxiomError):
        Symmetric(x, y, Box("t", x @ p, y @ m), p, n)
    with raises(AxiomError):
        Symmetric(x, y, Box("t", x @ p, y @ m), p)
    with raises(AxiomError):
        t.recopar(Box("c", n, n))
    assert t >> Symmetric.id(y) == t == Symmetric.id(x) >> t
    assert t.reparam(Box("r", q, p)).copar == m
    assert t.recopar(Box("c", m, n)).param == p
    assert (t @ t).param == p @ p and (t @ t).copar == m @ m


def test_copar_trace():
    x, y, z, p, m = map(feedback.symmetric.Ty, "xyzpm")
    Box = feedback.symmetric.Box
    t = Traced(x @ y, z @ y, Box("t", x @ y @ p, z @ y @ m), p, m)
    trace = t.trace()
    assert (trace.dom, trace.cod, trace.param, trace.copar) == (x, z, p, m)
    u = Traced(y @ x, y @ z, Box("u", y @ x @ p, y @ z @ m), p, m)
    assert u.trace(left=True).copar == m


def test_copar_feedback():
    x, y, z, m, P = map(feedback.copydiscard.Ty, "xyzmP")
    f = Feedback(x @ y.delay(), z @ y,
                 feedback.copydiscard.Box("f", x @ y.delay() @ P, z @ y @ m), P, m)
    fb = f.feedback()
    assert (fb.dom, fb.cod, fb.param, fb.copar) == (x, z, P, m)
    assert f.delay().copar == m.delay()


def test_copar_python():
    f = python.Ty(float)
    add = Function(lambda a, s: (a + s, a), f ** 2, f ** 2)
    cell = Symmetric[Function](f, f, add, f, f)
    network = cell >> cell
    assert network.param == network.copar == f ** 2
    assert network.inside(2., 1., 10.) == (13., 2., 3.)


def terms():
    m, X = Ty("m"), hypergraph.Ty("x")
    a, b, c, P = map(closed.copydiscard.Ty, "abcP")
    return (f, f >> g, f @ g, Symmetric.id(x),
            Symmetric(x, y, Box("t", x @ p, y @ m), p, m),
            Hypergraph.spiders(1, 2, X),
            Closed(a @ b, c, closed.copydiscard.Box("k", a @ b @ P, c), P))


def test_tree():
    from discopy.utils import dumps, loads
    for term in terms():
        loaded = loads(dumps(term))
        assert type(loaded) is type(term) and loaded == term


def test_hash():
    for term in terms():
        assert hash(term) == hash(type(term)(*vars(term).values()))
    assert len({f, Symmetric(x, y, Box("f", x @ p, y), p), g}) == 2


def test_Para_declares_exactly_the_levels_of_its_category():
    from discopy import abc, monoidal
    from discopy.testable import Testable
    categories = [
        category for category in Testable.enrolled()
        if issubclass(category, abc.SymmetricCategory)]
    assert any(len(levels(category)) > 1 for category in categories)
    for category in categories:
        construction = Para(category)
        assert construction.category is category
        for level in (Hypergraph, Compact, Closed, Feedback, Markov,
                      Comarkov, Traced):
            assert issubclass(construction, level) == all(
                issubclass(category, base) for base in level.__mro__
                if base.__module__ == "discopy.abc")
    assert Para(Diagram) is Symmetric and Para(copydiscard.Diagram) is Markov
    assert not issubclass(Para(compact.Diagram), Markov)
    f = Para(compact.Diagram).id(compact.Ty("x"))
    assert loads_dumps(f) == f and type(loads_dumps(f)) is type(f)
    for category in (monoidal.Diagram, compact.Ty, 42):
        with raises(TypeError, match="not a symmetric category"):
            Para(category)


def loads_dumps(term):
    from discopy.utils import dumps, loads
    return loads(dumps(term))


def test_Para_acts_on_functors():
    from discopy.copydiscard import Ty as T, Box as B, Diagram as D, Functor as F
    from discopy.python import Function
    a, b, r = map(T, "abr")
    f, g = B("f", a @ r, b), B("g", b @ r, a @ r)
    G = F({a: b, b: a @ a, r: r @ r}, {
        f: D.copy(b) @ r @ r >> B("h", b @ b @ r @ r, a @ a),
        g: D.swap(a @ a, r @ r) >> B("k", r @ r @ a @ a, b @ r @ r)}, cod=D)
    flip = F({a: b, b: a, r: r}, {}, cod=D)
    H = F(flip.ob_map, lambda box: B(
        box.name + "'", flip(box.dom), flip(box.cod)), cod=D)
    f_, g_ = Markov(a, b, f, r), Markov(b, a, g, r, r)
    up_to = lambda para: (
        para.dom, para.cod, para.param, para.copar,
        para.inside.to_hypergraph())
    assert up_to(Para(G)(f_ >> g_)) == up_to(Para(G)(f_) >> Para(G)(g_))
    assert up_to(Para(G)(f_ @ g_)) == up_to(Para(G)(f_) @ Para(G)(g_))
    assert Para(G)(f_).param == r @ r and Para(G)(g_).copar == r @ r
    assert Para(G) >> Para(H) == Para(G >> H) == Para(G).then(other=Para(H))
    assert Para(G).ar_map[f_] == Para(G)(f_)
    assert (Para(G) >> Para(H))(f_) == Para(H)(Para(G)(f_))
    assert Functor.id(Markov)(f_) == f_
    K = F({a: int, b: int, r: int},
          {f: Function(lambda x, w: w * x, (int, int), int)}, cod=Function)
    assert Para(K)(f_).inside(2, 3) == 6 and Para(G)(a @ r) == b @ r @ r
    with raises(TypeError):
        Para(G)(f)
    assert isinstance(Para(K)(f_), Para(Function))
    with raises(TypeError, match="not a symmetric category"):
        from discopy import monoidal
        Para(monoidal.Functor({}, {}, cod=monoidal.Diagram))
