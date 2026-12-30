# -*- coding: utf-8 -*-

import random

from pytest import raises

from discopy import (
    cat, comarkov, feedback, lens, copydiscard, monoidal, para, python, symmetric)
from discopy.abc import Nat
from discopy.interaction import Compact, Ty as IntTy
from discopy.lens import Comarkov, Markov, Prism, Symmetric, Traced, Ty
from discopy.python import Function, additive
from discopy.symmetric import Box, Diagram
from discopy.symmetric import Ty as T
from discopy.utils import AxiomError

x, x_, y, y_, z, z_, w, w_ = map(
    T, ["x", "x'", "y", "y'", "z", "z'", "w", "w'"])
m, n, k = map(T, "mnk")
X, Y, Z, W = Ty(x, x_), Ty(y, y_), Ty(z, z_), Ty(w, w_)
f = Symmetric(X, Y, Box("f", x, y @ m), Box("f'", m @ y_, x_), m)
g = Symmetric(Y, Z, Box("g", y, z @ n), Box("g'", n @ z_, y_), n)
h = Symmetric(Z, W, Box("h", z, w @ k), Box("h'", k @ w_, z_), k)
MARKOV = tuple(map(copydiscard.Ty, ["x", "x'", "y", "y'", "z", "z'", "w", "w'"]))
MARKOV += tuple(Markov.ob(*MARKOV[i:i + 2]) for i in range(0, 8, 2))


def equal(left, right):
    """ Equality of lenses up to sliding, decided by the hypergraph. """
    return (left.dom, left.cod) == (right.dom, right.cod)\
        and left.comb().to_hypergraph() == right.comb().to_hypergraph()


def traced():
    from discopy.feedback.symmetric import Box, Ty as T
    x, x_, y, y_, m = map(T, ["x", "x'", "y", "y'", "m"])
    return Traced(lens.Ty[T](x, x_), lens.Ty[T](y, y_), Box("f", x, y @ m),
                  Box("f'", m @ y_, x_), m)


def test_sliding():
    change = Box("h", m, n @ k)
    back = Box("g", n @ k @ y_, x_)
    data = lens.Sliding[Symmetric]((X, Y, f.forward, change, back))
    equation = Symmetric.sliding(data)
    left, right = equation.terms
    assert left != right and equation
    assert left.residual == n @ k and right.residual == m
    forward = para.Symmetric(x, y, f.forward, copar=m)
    backward = para.Symmetric(y_, x_, Diagram.swap(y_, n @ k) >> back,
                              param=n @ k)
    assert left.forward == forward.recopar(change).inside
    assert Diagram.Equation(right.backward, Diagram.swap(m, y_)
                            >> backward.reparam(change).inside)


def test_ty():
    assert Ty[Nat](Nat(1), Nat(2)) @ Ty[Nat](Nat(3), Nat(4)) == Ty[Nat](
        Nat(4), Nat(6))
    assert -(X @ Y) == -X @ -Y == Ty(x_ @ y_, x @ y)
    scope = {"cat": cat, "monoidal": monoidal, "lens": lens,
             "symmetric": symmetric, "copydiscard": copydiscard, "feedback": feedback}
    assert eval(repr(X), scope) == X and str(X) == "x @ -x'"
    assert eval(repr(f), scope) == f
    assert eval(repr(markov_lens()), scope) == markov_lens()
    assert eval(repr(traced()), scope) == traced() != f
    assert repr(square).startswith(
        "lens.Markov[python.multiplicative.Function](")
    assert repr(Symmetric[Function].id(R)).startswith(
        "lens.Symmetric[python.multiplicative.Function](")
    assert Ty[Nat]() == Ty[Nat](Nat(0), Nat(0)) and Ty.unit() == Ty()
    assert Ty[Nat].unit() == Ty[Nat]() \
        and Ty[python.Ty].unit() == Ty[python.Ty]()
    assert Ty.negatives is tuple and IntTy.negatives is reversed


def test_errors():
    with raises(TypeError):
        Symmetric(x, y, Box("f", x, y), Box("f'", y_, x_))
    with raises(TypeError):
        Symmetric(IntTy[T](x, x_), Y, f.forward, f.backward, m)
    with raises(TypeError):
        Symmetric(X, Y, f.forward, f.backward, "m")
    with raises(AxiomError):
        f >> Markov.id(MARKOV[9])
    with raises(TypeError):
        f @ Markov.id(MARKOV[9])
    with raises(TypeError):
        markov_lens() >> Symmetric.id(Y)
    with raises(TypeError):
        Markov(X, Y, copydiscard.Box("get", x, y), copydiscard.Box("put", x @ y_, x_))
    with raises(AxiomError):
        Symmetric(X, Y, Box("f", x, y @ m), Box("f'", m @ y_, x_), n)
    with raises(AxiomError):
        Symmetric(X, Z, Box("f", x, y @ m), Box("f'", m @ y_, x_), m)
    with raises(AxiomError):
        g >> f
    mx, mx_, my, my_ = MARKOV[:4]
    with raises(AxiomError):
        Markov(*MARKOV[8:10], copydiscard.Box("get", mx, my),
               copydiscard.Box("put", mx @ my_, mx))


def test_category_axioms():
    assert f >> Symmetric.id(Y) == f == Symmetric.id(X) >> f
    assert equal((f >> g) >> h, f >> (g >> h))
    assert f >> g >> h == Symmetric.then(f, g, h)
    assert (f @ h).dom == X @ Z and (f @ h).cod == Y @ W
    assert (f @ h).residual == m @ k
    assert equal(f @ h.dom >> f.cod @ h, f @ h)
    assert equal((f @ g) >> (g @ h), (f >> g) @ (g >> h))
    assert equal((f @ h) @ g, f @ (h @ g))
    assert ((f @ h) @ g).residual == (f @ (h @ g)).residual
    assert f @ Symmetric.id() == f == Symmetric.id() @ f
    assert Symmetric.id() == Symmetric.lift(Diagram.id(T()))


def test_lift():
    forward, backward = Box("p", x, y), Box("q", y_, x_)
    assert Symmetric.lift(forward, backward)\
        == Symmetric(X, Y, forward, backward)
    assert Symmetric.lift(forward) == Symmetric(
        Ty(x, T()), Ty(y, T()), forward, Diagram.id(T()))
    mx, mx_, my, my_ = MARKOV[:4]
    get, put = copydiscard.Box("p", mx, my), copydiscard.Box("q", my_, mx_)
    assert Markov.lift(get, put).put == copydiscard.Diagram.discard(mx) @ put


def test_symmetric_axioms():
    swap = Symmetric.swap(X, Y)
    assert swap.dom == X @ Y and swap.cod == Y @ X
    assert (swap >> Symmetric.swap(Y, X)).forward.simplify()\
        == Diagram.id(x @ y)
    assert (swap >> Symmetric.swap(Y, X)).backward.simplify()\
        == Diagram.id(x_ @ y_)
    assert Symmetric.permutation((1, 0), (X, Y)).forward.simplify()\
        == swap.forward
    assert Symmetric.braid(X, Y) == swap
    assert equal(f @ h >> Symmetric.swap(Y, W), Symmetric.swap(X, Z) >> h @ f)


def test_to_int():
    with raises(TypeError, match="not a balanced traced category"):
        f.to_int()
    from discopy.feedback.symmetric import Box as FBox, Ty as FT
    a, a_, b, b_, c, c_, r, q = map(
        FT, ["a", "a'", "b", "b'", "c", "c'", "r", "q"])
    A, B, C = (lens.Ty[FT](*pair) for pair in ((a, a_), (b, b_), (c, c_)))
    first = Traced(A, B, FBox("f", a, b @ r), FBox("f'", r @ b_, a_), r)
    second = Traced(B, C, FBox("g", b, c @ q), FBox("g'", q @ c_, b_), q)
    assert first.to_int().dom == IntTy[FT](a, a_)
    assert first.to_int().cod == IntTy[FT](b, b_)
    assert first.to_int().inside == first.forward @ b_ >> b @ first.backward
    assert (first >> second).to_int().inside.to_hypergraph()\
        == (first.to_int() >> second.to_int()).inside.to_hypergraph()
    assert Traced.id(A).to_int().inside.to_hypergraph()\
        == first.to_int().id(IntTy[FT](a, a_)).inside.to_hypergraph()


def random_traced(seed):
    """
    Random lenses over a traced category: types of length up to two, the
    residual on either side of each leg and square pairs to trace over.
    """
    from discopy.feedback.symmetric import Box, Diagram, Ty as T
    Ty = lens.Ty[T]
    rng, names = random.Random(seed), iter(range(100))

    def ty(k=None):
        k = rng.randint(0, 2) if k is None else k
        return T(*rng.choices("abc", k=k))

    def pair(square=False):
        k = rng.randint(1, 2) if square else None
        return Ty(ty(k), ty(k))

    def lens_(dom, cod):
        (x, x_), (y, y_), m, name = dom, cod, ty(), f"f{next(names)}"
        forward = Box(name, x, m @ y) >> Diagram.swap(m, y)\
            if rng.random() < .5 else Box(name, x, y @ m)
        backward = Diagram.swap(m, y_) >> Box(name + "'", y_ @ m, x_)\
            if rng.random() < .5 else Box(name + "'", m @ y_, x_)
        return Traced(dom, cod, forward, backward, m)

    return pair, lens_


def swap_negatives(X, U):
    """
    The swap of negative halves from `to_int(X @ U)` to `to_int(X) @ to_int(U)`
    that `to_int` is monoidal up to, since an integer type reverses them.
    """
    from discopy.feedback.symmetric import Diagram, Ty as T
    (x, x_), (u, u_), Int = X, U, IntTy[T]
    return Compact[Diagram](
        x @ u @ Diagram.swap(u_, x_), Int(*(X @ U)), Int(*X) @ Int(*U))


def int_trace(lens_, U):
    """ The trace of the integer diagram of a lens over `U`. """
    dom, cod = (
        type(U)(positive[:len(positive) - len(U.positive)],
                negative[:len(negative) - len(U.negative)])
        for positive, negative in (lens_.dom, lens_.cod))
    integer = swap_negatives(dom, U).dagger() >> lens_.to_int()\
        >> swap_negatives(cod, U)
    return integer.trace(len(U.positive)).inside


def test_traced():
    assert traced().trace(0) == traced()
    for left in (False, True):
        with raises(AxiomError):
            traced().trace(left=left)
    with raises(TypeError):
        traced() >> g


def test_trace_axioms():
    for seed in range(3):
        pair, lens_ = random_traced(seed)
        X, Y, X2, Y2, W = (pair() for _ in range(5))
        U, V = pair(square=True), pair(square=True)
        n, k = len(U.positive), len(V.positive)
        fu, gx, gy = lens_(X @ U, Y @ U), lens_(X2, X), lens_(Y, Y2)
        assert equal((gx @ Traced.id(U) >> fu).trace(n), gx >> fu.trace(n))
        assert equal((fu >> gy @ Traced.id(U)).trace(n), fu.trace(n) >> gy)
        assert equal(
            (Traced.id(W) @ fu).trace(n), Traced.id(W) @ fu.trace(n))
        assert equal(Traced.swap(U, U).trace(n), Traced.id(U))
        mirrored = Traced.swap(U, X) >> fu >> Traced.swap(Y, U)
        assert equal(mirrored.trace(n, left=True), fu.trace(n))
        fuv = lens_(X @ U @ V, Y @ U @ V)
        assert equal(fuv.trace(k).trace(n), fuv.trace(n + k))
        fv, guv = lens_(X @ V, Y @ U), lens_(U, V)
        assert equal((fv >> Traced.id(Y) @ guv).trace(k),
                     (Traced.id(X) @ guv >> fv).trace(n))
        assert fu.trace(n).to_int().inside.to_hypergraph()\
            == int_trace(fu, U).to_hypergraph()


def markov_lens():
    x, x_, y, y_, _, _, _, _, X, Y, _, _ = MARKOV
    get = copydiscard.Box("get", x, y)
    put = copydiscard.Box("put", x @ y_, x_)
    return Markov(X, Y, get, put)


def test_markov_axioms():
    """
    The right unit law for `put` holds up to the naturality of discard,
    which the hypergraph does not decide, so it is checked on `get` only.
    """
    x, x_, y, y_, z, z_, _, _, X, Y, Z, _ = MARKOV
    l = markov_lens()
    l_ = Markov(Y, Z, copydiscard.Box("get_", y, z), copydiscard.Box("put_", y @ z_, y_))
    assert (Markov.id(X) >> l).get == l.get
    assert (Markov.id(X) >> l).put.to_hypergraph() == l.put.to_hypergraph()
    assert (l >> Markov.id(Y)).get == l.get
    assert (l >> l_).get == l.get >> l_.get
    assert (l >> l_).put == copydiscard.Diagram.copy(x) @ z_ >> x @ l.get @ z_\
        >> x @ l_.put >> l.put
    assert Markov.swap(X, Y).get == copydiscard.Diagram.swap(x, y)
    assert Markov.swap(X, Y).put == copydiscard.Diagram.discard(x @ y)\
        @ copydiscard.Diagram.swap(y_, x_)
    assert Markov.braid(X, Y) == Markov.swap(X, Y)
    assert (l @ l_).dom == X @ Y and (l @ l_).cod == Y @ Z


def test_markov_associativity():
    """
    Composition is associative up to the naturality of copy for `get`,
    i.e. when `get` is deterministic as in a cartesian category: the left
    bracketing reads `x` twice with `get`, the right one reads it once and
    copies `y`. The hypergraph decides coassociativity but not naturality,
    so the right bracketing is compared with its copy pushed through `get`.
    """
    x, _, y, y_, z, z_, w, w_, _, Y, Z, W = MARKOV
    l, copy = markov_lens(), copydiscard.Diagram.copy
    l_ = Markov(Y, Z, copydiscard.Box("get_", y, z), copydiscard.Box("put_", y @ z_, y_))
    l__ = Markov(
        Z, W, copydiscard.Box("get__", z, w), copydiscard.Box("put__", z @ w_, z_))
    left, right = (l >> l_) >> l__, l >> (l_ >> l__)
    assert left.get == right.get
    assert left.put.to_hypergraph() != right.put.to_hypergraph()
    natural = copy(x) @ w_ >> x @ copy(x) @ w_ >> x @ l.get @ l.get @ w_\
        >> x @ y @ l_.get @ w_ >> x @ y @ l__.put >> x @ l_.put >> l.put
    assert left.put.to_hypergraph() == natural.to_hypergraph()
    assert ((square >> square) >> square).put(2., 1.) == 1024.\
        == (square >> (square >> square)).put(2., 1.)


def test_markov_without_copy():
    get, put = Box("get", x, y), Box("put", x @ y_, x_)
    for method in (lambda: Markov[Diagram](X, Y, get, put),
                   lambda: Markov[Diagram].lift(get), f.to_markov):
        with raises(AxiomError, match="no copy or discard"):
            method()


def test_markov_is_symmetric():
    x, _, y, y_, _, _, _, _, _, Y, _, _ = MARKOV
    l = markov_lens()
    assert isinstance(l, Symmetric)
    assert l.residual == x and l.backward == l.put
    assert l.forward == copydiscard.Diagram.copy(x) >> l.get @ x
    assert l.comb().to_hypergraph() == (
        copydiscard.Diagram.copy(x) @ y_ >> l.get @ x @ y_ >> y @ l.put
    ).to_hypergraph()
    assert l.to_markov().get.to_hypergraph() == l.get.to_hypergraph()
    assert (l >> Markov.id(Y)).residual == x


def test_comarkov_without_merge():
    for category in (copydiscard.Diagram, Function):
        with raises(AxiomError, match="no merge or noise"):
            Comarkov[category].copy(Ty[category.ob]())
    with raises(AxiomError, match="no copy or discard"):
        Comarkov[Diagram].copy(X)
    assert not hasattr(Markov[copydiscard.Diagram], "copy")


R = Ty[python.Ty]((float, ), (float, ))
square = Markov[Function](
    R, R, Function(lambda a: a * a, (float, ), (float, )),
    Function(lambda a, da: 2 * a * da, (float, float), (float, )))


def test_chain_rule():
    assert (square >> square).get(3.) == 81.
    assert (square @ square).get(3., 3.) == (9., 9.)
    assert (square >> square).put(3., 1.) == 108.
    assert (square @ square).put(2., 3., 1., 1.) == (4., 6.)
    assert (square >> Markov[Function].id(R)).put(3., 1.) == 6.
    swapped = Markov[Function].swap(R, R) >> square @ square
    assert swapped.put(2., 3., 1., 1.) == (4., 6.)
    assert square.forward(3.) == (9., 3.)
    assert square.to_markov().put(3., 1.) == 6.


def test_learner():
    inside = Markov[Function](
        R @ R, R, Function(lambda a, w: w * a, (float, float), (float, )),
        Function(lambda a, w, da: (w * da, a * da),
                 (float, float, float), (float, float)))
    layer = para.Symmetric[Markov[Function]](R, R, inside, param=R)
    network = layer >> layer
    assert network.param == R @ R
    assert network.inside.get(2., 3., 5.) == 30.
    assert network.inside.put(2., 3., 5., 1.) == (15., 10., 6.)
    assert (layer @ layer).inside.get(1., 2., 3., 4.) == (3., 8.)


def test_trace_takes_the_keyword_form():
    from discopy.feedback.symmetric import Box, Ty as T
    Ty = lens.Ty[T]
    x, x_, u, u_, m = map(T, ["x", "x'", "u", "u'", "m"])
    X, U = Ty(x, x_), Ty(u, u_)
    f = Traced(X @ U, X @ U, Box("f", x @ u, x @ u @ m),
               Box("f'", m @ x_ @ u_, x_ @ u_), m)
    assert f.trace() == f.trace(mem=U) == f.trace(cod=X) == f.feedback()\
        == f.feedback(mem=U) == f.trace((1, 1))
    assert f.trace(mem=Ty(u, T())) == f.trace((1, 0))
    assert f.trace((1, 0)).backward == f.backward
    with raises(TypeError):
        f.trace(1, mem=U)
    with raises(AxiomError):
        f.trace(mem=X)


def prisms():
    a, a_, b, b_, c, c_, d, d_ = map(
        comarkov.Ty, ["a", "a'", "b", "b'", "c", "c'", "d", "d'"])
    A, B, C, D = map(Prism.ob, (a, b, c, d), (a_, b_, c_, d_))
    return (Prism(A, B, comarkov.Box("f", a, a_ @ b),
                  comarkov.Box("f'", b_, a_)),
            Prism(B, C, comarkov.Box("g", b, b_ @ c),
                  comarkov.Box("g'", c_, b_)),
            Prism(C, D, comarkov.Box("h", c, c_ @ d),
                  comarkov.Box("h'", d_, c_)))


def test_prism_axioms():
    f, g, h = prisms()
    (a, a_), (b, b_), (c, _) = f.dom, f.cod, g.cod
    merge, swap = comarkov.Diagram.merge, comarkov.Diagram.swap
    assert isinstance(f, Symmetric) and f.residual == a_
    assert f.forward == f.match >> swap(a_, b)
    assert f.backward == a_ @ f.build >> merge(a_)
    assert (Prism.id(f.dom) >> f).build == f.build\
        == (f >> Prism.id(f.cod)).build
    assert (Prism.id(f.dom) >> f).match.to_hypergraph()\
        == f.match.to_hypergraph()
    assert (f >> g).build == g.build >> f.build
    assert (f >> g).match == f.match >> a_ @ g.match\
        >> a_ @ f.build @ c >> merge(a_) @ c
    left, right = (f >> g) >> h, f >> (g >> h)
    assert left.build == right.build
    assert (f @ h).dom == f.dom @ h.dom and (f @ h).cod == f.cod @ h.cod
    assert (f @ h).build == f.build @ h.build
    assert Prism.swap(f.dom, f.cod).build == swap(b_, a_)
    assert Prism.swap(f.dom, f.cod).match\
        == comarkov.Diagram.noise(a_ @ b_) @ swap(a, b)
    assert Prism.braid(f.dom, f.cod) == Prism.swap(f.dom, f.cod)
    assert Prism.from_lens(f.to_lens()) == f
    assert f.to_lens().dom == -f.dom and f.to_lens().get.inside == f.build
    scope = {"lens": lens, "comarkov": comarkov, "cat": cat,
             "monoidal": monoidal, "feedback": feedback}
    assert eval(repr(f), scope) == f
    with raises(AxiomError):
        g >> f


def test_prism_without_merge():
    for category in (copydiscard.Diagram, Function):
        with raises(AxiomError, match="no merge or noise"):
            Prism[category].id(Ty[category.ob]())


def test_prism_of_sum_types():
    S, A = (Ty[additive.Ty](types, types) for types in ((int, str), (int, )))
    left = Prism[additive.Function](
        S, A,
        additive.Function(lambda obj, tag: (obj, 2 if tag == 0 else 1),
                          (int, str), (int, str, int)),
        additive.Function(lambda obj: (obj, 0), (int, ), (int, str)))
    nested = Ty[additive.Ty]((int, str, str), (int, str, str))
    outer = Prism[additive.Function](
        nested, S,
        additive.Function(lambda obj, tag: (obj, 2 if tag == 2 else tag + 3),
                          (int, str, str), (int, str, str, int, str)),
        additive.Function(lambda obj, tag: (obj, tag), (int, str),
                          (int, str, str)))
    both = outer >> left
    assert both.match(1, 0) == (1, 3)
    assert both.match("b", 1) == ("b", 1)
    assert both.match("c", 2) == ("c", 2)
    assert both.build(2) == (2, 0)
