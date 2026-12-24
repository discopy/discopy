# -*- coding: utf-8 -*-

from hypothesis import find, given, settings
from hypothesis import strategies as st
from pytest import raises

from discopy import (
    biproduct, cat, copydiscard, lens, op, python, symmetric)
from discopy.grothendieck import (
    Category, Contravariant, Grothendieck, Ob, Simple, indexing_name,
    paths, simple)
from discopy.matrix import Matrix, Nat
from discopy.python import Function, Ty as PyTy, additive
from discopy.testable import Testable
from discopy.utils import AxiomError, category


def test_enrolled_and_isolation():
    """ The matrix enrols the default Grothendieck categories and ignores
    ad-hoc ones built for other indexings. """
    enrolled = set(Testable.enrolled())
    M = Matrix[int]
    I = simple(M)
    assert Simple[M, Nat(1)] in enrolled
    assert Simple[copydiscard.Diagram, copydiscard.Ty("x")] in enrolled
    assert Grothendieck(I, op=True) in enrolled
    assert Grothendieck(Contravariant.checked_params()[2], op=True) in enrolled
    assert set(Testable.enrolled()) == enrolled
    x = cat.Ob("x")
    ad_hoc = Grothendieck(cat.Functor({x: M}, {}, cod=cat.Functor))
    assert ad_hoc not in Testable.enrolled()


def test_covariant_free_base():
    """ Covariant composition is (f >> g, F(g)(phi) >> psi) with distinct
    fibres and non-trivial object and morphism actions. """
    M = Matrix[int]
    M_op = op.Category[M]
    x, y, z = map(cat.Ob, "xyz")
    f, g = cat.Box("f", x, y), cat.Box("g", y, z)
    Ff = cat.Functor(
        lambda n: n @ Nat(1),
        lambda m: M_op((m @ M.id(1)).dagger()),
        dom=M, cod=M_op)
    Fg = cat.Functor(
        lambda n: n @ Nat(1),
        lambda m: (m.inside @ M.id(1)).dagger(),
        dom=M_op, cod=M)
    F = cat.Functor({x: M, y: M_op, z: M}, {f: Ff, g: Fg}, cod=cat.Functor)
    G = Grothendieck(F)
    assert G is Category[F] and Category[F][F] is G
    X, Y, Z = G.ob(x, Nat(1)), G.ob(y, Nat(2)), G.ob(z, Nat(2))
    phi = M_op(M([2, 3, 5, 7], 2, 2))
    psi = M([1, 0, 0, 1, 2, 3], 3, 2)
    a = G(X, Y, f, phi)
    b = G(Y, Z, g, psi)
    ab = a >> b
    assert ab.dom == X and ab.cod == Z and ab.base == f >> g
    assert ab.fibre == Fg(phi) >> psi
    assert (G.id(X) >> a) == a == (a >> G.id(Y))
    assert (G.id(X) >> ab) == ab == (ab >> G.id(Z))
    pi = G.projection()
    assert pi(X) == x and pi(ab) == f >> g
    assert pi(a >> b) == pi(a) >> pi(b)
    assert pi(G.id(X)) == cat.Arrow.id(x)


def test_contravariant_free_base_and_op_composition():
    """ Contravariant composition folds free-category boxes in reverse order
    and composes with op.Op cleanly. """
    M = Matrix[int]
    x, y, z = map(cat.Ob, "xyz")
    f, g = cat.Box("f", x, y), cat.Box("g", y, z)
    pad = cat.Functor(
        lambda n: n @ Nat(1),
        lambda m: m @ M.id(1),
        dom=M, cod=M)
    double = cat.Functor(
        lambda n: n @ n,
        lambda m: m @ m,
        dom=M, cod=M)
    F = cat.Functor(
        {x: M, y: M, z: M}, {f: pad, g: double}, cod=cat.Functor)
    G = Grothendieck(F, op=True)
    assert G is Contravariant[F]
    # Reverse order: F(f >> g)(n) = pad(double(n)) = 2n + 1 != 2(n + 1)
    assert G.reindex(f >> g)(Nat(1)) == Nat(3)
    assert G.reindex(f >> g)(M([5], 1, 1)) == pad(double(M([5], 1, 1)))
    X, Y, Z = G.ob(x, Nat(1)), G.ob(y, Nat(1)), G.ob(z, Nat(1))
    phi = M([1, 4], 1, 2)
    psi = M([2, 5], 1, 2)
    a = G(X, Y, f, phi)
    b = G(Y, Z, g, psi)
    ab = a >> b
    assert ab.base == f >> g and ab.fibre == phi >> pad(psi)
    assert (G.id(X) >> a) == a == (a >> G.id(Y))
    G_op = Grothendieck(F >> op.Op, op=True)
    M_op = op.Op(M)
    X_op, Y_op, Z_op = (
        G_op.ob(x, Nat(1)), G_op.ob(y, Nat(1)), G_op.ob(z, Nat(1)))
    a_op = G_op(X_op, Y_op, f, M_op(M([1, 4], 2, 1)))
    b_op = G_op(Y_op, Z_op, g, M_op(M([2, 5], 2, 1)))
    ab_op = a_op >> b_op
    assert ab_op.base == f >> g
    assert ab_op.fibre.inside == pad(b_op.fibre.inside) >> a_op.fibre.inside


def test_contravariant_matches_covariant_on_op():
    """ Reading F contravariantly on C matches reading F covariantly on
    op.Category[C] with base arrows reversed. """
    M = Matrix[int]
    x, y = cat.Ob("x"), cat.Ob("y")
    f = cat.Box("f", x, y)
    pad = cat.Functor(
        lambda n: n @ Nat(1), lambda m: m @ M.id(1), dom=M, cod=M)
    F = cat.Functor({x: M, y: M}, {f: pad}, cod=cat.Functor)
    G_contra = Grothendieck(F, op=True)
    F_on_op = cat.Functor(
        {x: M, y: M},
        lambda arr: G_contra.reindex(arr.inside),
        dom=op.Category[cat.Arrow], cod=cat.Functor)
    G_cov = Grothendieck(F_on_op)
    f_op = op.Category[cat.Arrow](f)
    phi = M([1, 2], 1, 2)
    a_contra = G_contra(G_contra.ob(x, Nat(1)), G_contra.ob(y, Nat(1)), f, phi)
    a_cov = G_cov(
        G_cov.ob(y, Nat(1)), G_cov.ob(x, Nat(1)), f_op, M([1, 2], 2, 1))
    assert a_contra.base == a_cov.base.inside
    assert (G_cov.id(a_cov.dom) >> a_cov) == a_cov


def to_grothendieck_lens(Lenses, markov_lens):
    """ Convert a discopy.lens.Markov arrow into Grothendieck(simple >> Op).
    """
    C = markov_lens.category
    c, x_ = markov_lens.dom
    d, y_ = markov_lens.cod
    fibre = op.Category[Simple[C, c]](Simple[C, c](y_, x_, markov_lens.put))
    return Lenses(Lenses.ob(c, x_), Lenses.ob(d, y_), markov_lens.get, fibre)


def test_contravariant_reindex_subclass_of_arrow():
    M = Matrix[int]
    swap = M([0, 1, 1, 0], 2, 2)
    A = cat.Functor(lambda n: n @ Nat(1), lambda m: m @ M.id(1), dom=M, cod=M)
    B = cat.Functor(lambda n: n @ Nat(2), lambda m: m @ swap, dom=M, cod=M)

    @category
    class Path(cat.Arrow):
        pass

    @Path.extend
    class Box(cat.Box, Path):
        pass

    x = cat.Ob("x")
    a, b = Box("a", x, x), Box("b", x, x)
    G = Grothendieck(cat.Functor(
        {x: M}, {a: A, b: B}, dom=Path, cod=cat.Functor), op=True)
    m = M([5], 1, 1)
    assert G.reindex(a >> b)(m) == G.reindex(a)(G.reindex(b)(m))
    X = G.ob(x, Nat(1))
    p = G(X, X, a, M([[2, 3]], 1, 2))
    q = G(X, X, b, M([[1, 2, 3]], 1, 3))
    r = G(X, X, a, M([[7, 1]], 1, 2))
    assert (p >> q) >> r == p >> (q >> r)


def test_lenses_matrix_exact_match():
    """ Over Matrix[int] (cartesian), Grothendieck(simple(M) >> op.Op, op=True)
    recovers lens.Markov[Matrix[int]] on the nose for id and composition. """
    M = Matrix[int]
    Lenses = Grothendieck(simple(M) >> op.Op, op=True)
    L = lens.Markov[M]
    c, d, e, k = Nat(1), Nat(2), Nat(3), Nat(1)
    x_, y_, z_, w_ = Nat(2), Nat(1), Nat(2), Nat(1)
    l1 = L(L.ob(c, x_), L.ob(d, y_), M([1, 2], c, d), M([1, 0, 2, 1], c @ y_, x_))
    l2 = L(L.ob(d, y_), L.ob(e, z_), M([3, 1, 0, 2, 1, 4], d, e),
           M([1, 2, 3, 4], d @ z_, y_))
    l3 = L(L.ob(e, z_), L.ob(k, w_), M([2, 1, 3], e, k),
           M([1, 0, 0, 1, 2, 1, 3, 2], e @ w_, z_))
    g1, g2, g3 = (to_grothendieck_lens(Lenses, m) for m in (l1, l2, l3))
    gid = Lenses.id(g1.dom)
    lid = L.id(l1.dom)
    assert gid.base == lid.get and gid.fibre.inside.inside == lid.put
    assert (g1 >> g2).base == (l1 >> l2).get
    assert (g1 >> g2).fibre.inside.inside == (l1 >> l2).put
    assert ((g1 >> g2) >> g3) == (g1 >> (g2 >> g3))
    assert (g1 >> g2 >> g3).fibre.inside.inside == (l1 >> l2 >> l3).put


def test_lenses_python_function():
    """ Over python.Function (cartesian), Grothendieck(simple >> op.Op, op=True)
    matches lens.Markov[Function] on well-behaved lenses and reverse-mode AD.
    """
    Lenses = Grothendieck(simple(Function) >> op.Op, op=True)
    L = lens.Markov[Function]
    P, A = PyTy(int, str), PyTy(int)
    first_lens = L(
        L.ob(P, P), L.ob(A, A),
        Function(lambda a, b: a, P, A),
        Function(lambda a, b, a_: (a_, b), P @ A, P))
    first_g = to_grothendieck_lens(Lenses, first_lens)
    assert first_g.base(1, "b") == first_lens.get(1, "b") == 1
    assert first_g.fibre.inside.inside(1, "b", 2)\
        == first_lens.put(1, "b", 2) == (2, "b")

    R = PyTy(float)
    inc_lens = L(L.ob(R, R), L.ob(R, R),
                 Function(lambda x: x + 1., R, R),
                 Function(lambda x, dy: dy, R @ R, R))
    sq_lens = L(L.ob(R, R), L.ob(R, R),
                Function(lambda x: x * x, R, R),
                Function(lambda x, dy: 2. * x * dy, R @ R, R))
    inc_g = to_grothendieck_lens(Lenses, inc_lens)
    sq_g = to_grothendieck_lens(Lenses, sq_lens)
    for (g_comp, l_comp) in (
            (inc_g >> sq_g, inc_lens >> sq_lens),
            (sq_g >> inc_g, sq_lens >> inc_lens),
            (sq_g >> sq_g, sq_lens >> sq_lens),
            (Lenses.id(inc_g.dom) >> sq_g, L.id(inc_lens.dom) >> sq_lens),
            (sq_g >> Lenses.id(sq_g.cod), sq_lens >> L.id(sq_lens.cod))):
        for x in (-2., 0., 3.):
            assert g_comp.base(x) == l_comp.get(x)
            for dy in (-1., 1., 2.5):
                assert g_comp.fibre.inside.inside(x, dy) == l_comp.put(x, dy)
    assert (inc_g >> sq_g).fibre.inside.inside(3., 1.) == 8.
    assert (sq_g >> inc_g).fibre.inside.inside(3., 1.) == 6.

    @settings(max_examples=20)
    @given(data=st.data())
    def check_laws(data):
        for law in (Lenses.unitality, Lenses.associativity):
            _, args = data.draw(law.sequents())
            assert law(**args)

    check_laws()


def test_lenses_biproduct_and_markov_boundary():
    """ Over biproduct.Diagram (cartesian up to path matrices), composition
    matches lens.Markov on the nose and the category axioms hold up to
    Equation. Over free copydiscard.Diagram (non-cartesian), composition still
    matches lens.Markov on the nose, and right unitality and associativity
    fail for the same reason: copy and discard are not natural. """
    B = biproduct.Diagram
    B_Lenses = Grothendieck(simple(B) >> op.Op, op=True)
    BL = lens.Markov[B]
    bx, bx_, by, by_, bz, bz_, bw, bw_ = map(
        biproduct.Ty, ["x", "x'", "y", "y'", "z", "z'", "w", "w'"])
    bl1 = BL(BL.ob(bx, bx_), BL.ob(by, by_),
             biproduct.Box("f", bx, by), biproduct.Box("p1", bx @ by_, bx_))
    bl2 = BL(BL.ob(by, by_), BL.ob(bz, bz_),
             biproduct.Box("g", by, bz), biproduct.Box("p2", by @ bz_, by_))
    bl3 = BL(BL.ob(bz, bz_), BL.ob(bw, bw_),
             biproduct.Box("h", bz, bw), biproduct.Box("p3", bz @ bw_, bz_))
    bg1, bg2, bg3 = (to_grothendieck_lens(B_Lenses, m)
                     for m in (bl1, bl2, bl3))
    assert (bg1 >> bg2).base == (bl1 >> bl2).get
    assert (bg1 >> bg2).fibre.inside.inside == (bl1 >> bl2).put
    assert B_Lenses.Equation(B_Lenses.id(bg1.dom) >> bg1, bg1,
                             bg1 >> B_Lenses.id(bg1.cod))
    assert B_Lenses.Equation((bg1 >> bg2) >> bg3, bg1 >> (bg2 >> bg3))

    D = copydiscard.Diagram
    M_Lenses = Grothendieck(simple(D) >> op.Op, op=True)
    ML = lens.Markov[D]
    mx, mx_, my, my_, mz, mz_, mw, mw_ = map(
        copydiscard.Ty, ["x", "x'", "y", "y'", "z", "z'", "w", "w'"])
    ml1 = ML(ML.ob(mx, mx_), ML.ob(my, my_),
             copydiscard.Box("f", mx, my),
             copydiscard.Box("p1", mx @ my_, mx_))
    ml2 = ML(ML.ob(my, my_), ML.ob(mz, mz_),
             copydiscard.Box("g", my, mz),
             copydiscard.Box("p2", my @ mz_, my_))
    ml3 = ML(ML.ob(mz, mz_), ML.ob(mw, mw_),
             copydiscard.Box("h", mz, mw),
             copydiscard.Box("p3", mz @ mw_, mz_))
    mg1, mg2, mg3 = (to_grothendieck_lens(M_Lenses, m)
                     for m in (ml1, ml2, ml3))
    assert M_Lenses.id(mg1.dom).fibre.inside.inside == ML.id(ml1.dom).put
    assert (mg1 >> mg2).base == (ml1 >> ml2).get
    assert (mg1 >> mg2).fibre.inside.inside == (ml1 >> ml2).put
    assert M_Lenses.Equation(M_Lenses.id(mg1.dom) >> mg1, mg1)
    assert not M_Lenses.Equation(mg1 >> M_Lenses.id(mg1.cod), mg1)
    assert not M_Lenses.Equation((mg1 >> mg2) >> mg3, mg1 >> (mg2 >> mg3))


def test_prisms_via_opposite_simple_fibration():
    """ Prisms over a cocartesian category C are Markov lenses over C^op, so
    Grothendieck(simple(op.Markov[C]) >> op.Op, op=True) recovers
    lens.Prism[C] via Prism.to_lens. """
    OpAdd = op.Markov[additive.Function]
    Prisms = Grothendieck(simple(OpAdd) >> op.Op, op=True)
    S, A = (lens.Ty[additive.Ty](t, t) for t in ((int, str), (int, )))
    left = lens.Prism[additive.Function](
        S, A,
        additive.Function(lambda obj, tag: (obj, 2 if tag == 0 else 1),
                          (int, str), (int, str, int)),
        additive.Function(lambda obj: (obj, 0), (int, ), (int, str)))
    nested = lens.Ty[additive.Ty]((int, str, str), (int, str, str))
    outer = lens.Prism[additive.Function](
        nested, S,
        additive.Function(
            lambda obj, tag: (obj, 2 if tag == 2 else tag + 3),
            (int, str, str), (int, str, str, int, str)),
        additive.Function(lambda obj, tag: (obj, tag),
                          (int, str), (int, str, str)))
    g_outer = to_grothendieck_lens(Prisms, outer.to_lens())
    g_left = to_grothendieck_lens(Prisms, left.to_lens())
    both_g = g_outer >> g_left
    both_p = outer >> left
    assert both_g.base.inside(2) == both_p.build(2) == (2, 0)
    assert both_g.fibre.inside.inside.inside(1, 0) == both_p.match(1, 0)
    assert both_g.fibre.inside.inside.inside("b", 1) == both_p.match("b", 1)
    assert both_g.fibre.inside.inside.inside("c", 2) == both_p.match("c", 2)


def test_myers_charts():
    """ Without op.Op, Grothendieck(simple(C), op=True) recovers Myers'
    charts: forward-mode AD on python.Function, strict linear charts on
    Matrix[int], and diagrammatic charts on biproduct.Diagram and
    copydiscard.Diagram. """
    Charts = Grothendieck(simple(Function), op=True)
    R = PyTy(float)
    inc = Charts(Charts.ob(R, R), Charts.ob(R, R),
                 Function(lambda x: x + 1., R, R),
                 Simple[Function, R](R, R, Function(lambda x, dx: dx, R @ R, R)))
    sq = Charts(Charts.ob(R, R), Charts.ob(R, R),
                Function(lambda x: x * x, R, R),
                Simple[Function, R](
                    R, R, Function(lambda x, dx: 2. * x * dx, R @ R, R)))
    assert (inc >> sq).base(3.) == 16.
    assert (inc >> sq).fibre.inside(3., 1.) == 8.
    assert (sq >> inc).base(3.) == 10.
    assert (sq >> inc).fibre.inside(3., 1.) == 6.
    assert (sq >> sq).base(3.) == 81.
    assert (sq >> sq).fibre.inside(3., 1.) == 108.
    assert Charts.Equation(Charts.id(sq.dom) >> sq, sq,
                           sq >> Charts.id(sq.cod))
    assert Charts.Equation((inc >> sq) >> sq, inc >> (sq >> sq))

    B = biproduct.Diagram
    B_Charts = Grothendieck(simple(B), op=True)
    x, u, y, v, z, w = map(biproduct.Ty, "xuyvzw")
    f, g = biproduct.Box("f", x, y), biproduct.Box("g", y, z)
    df, dg = biproduct.Box("df", x @ u, v), biproduct.Box("dg", y @ v, w)
    c1 = B_Charts(B_Charts.ob(x, u), B_Charts.ob(y, v), f,
                  Simple[B, x](u, v, df))
    c2 = B_Charts(B_Charts.ob(y, v), B_Charts.ob(z, w), g,
                  Simple[B, y](v, w, dg))
    expected = B.copy(x) @ u >> x @ df >> (f @ v) >> dg
    assert (c1 >> c2).base == f >> g
    assert (c1 >> c2).fibre.inside == expected
    assert B_Charts.Equation(B_Charts.id(c1.dom) >> c1, c1,
                             c1 >> B_Charts.id(c1.cod))

    D = copydiscard.Diagram
    M_Charts = Grothendieck(simple(D), op=True)
    mx, mu, my, mv, mz, mw = map(copydiscard.Ty, "xuyvzw")
    mf, mg = copydiscard.Box("f", mx, my), copydiscard.Box("g", my, mz)
    mdf = copydiscard.Box("df", mx @ mu, mv)
    mdg = copydiscard.Box("dg", my @ mv, mw)
    mc1 = M_Charts(M_Charts.ob(mx, mu), M_Charts.ob(my, mv), mf,
                   Simple[D, mx](mu, mv, mdf))
    mc2 = M_Charts(M_Charts.ob(my, mv), M_Charts.ob(mz, mw), mg,
                   Simple[D, my](mv, mw, mdg))
    assert (mc1 >> mc2).fibre.inside == (
        D.copy(mx) @ mu >> mx @ mdf >> (mf @ mv) >> mdg)
    assert M_Charts.Equation(M_Charts.id(mc1.dom) >> mc1, mc1)
    assert not M_Charts.Equation(mc1 >> M_Charts.id(mc1.cod), mc1)


def test_pseudofunctor_rejected():
    """ Strictness is enforced: an indexing needing a unitor or compositor
    fails on id or then, or falsifies the category laws. """
    M = Matrix[int]
    bad_unit = cat.Functor(
        lambda n: M,
        lambda m: cat.Functor(
            lambda k: k @ Nat(1), lambda a: a @ M.id(1), dom=M, cod=M),
        dom=M, cod=cat.Functor)
    G_unit = Grothendieck(bad_unit)
    with raises(AxiomError):
        G_unit.id(G_unit.ob(Nat(1), Nat(1)))

    bad_comp = cat.Functor(
        lambda n: M,
        lambda m: cat.Functor(
            lambda k: k if m == M.id(m.dom) else k @ Nat(1),
            lambda a: a if m == M.id(m.dom) else a @ M.id(1),
            dom=M, cod=M),
        dom=M, cod=cat.Functor)
    G_comp = Grothendieck(bad_comp)
    X = G_comp.ob(Nat(1), Nat(1))
    f = M([2], 1, 1)
    a = G_comp(X, X, f, M([1, 0], 2, 1))
    with raises(AxiomError):
        _ = a >> a

    swap2 = M([0, 1, 1, 0], 2, 2)
    bad_arrow_unit = cat.Functor(
        lambda n: M,
        lambda m: cat.Functor(
            lambda k: k,
            lambda a: swap2 >> a if a.dom == Nat(2) else a,
            dom=M, cod=M),
        dom=M, cod=cat.Functor)
    G_arrow = Grothendieck(bad_arrow_unit)
    X2 = G_arrow.ob(Nat(1), Nat(2))
    arrow = G_arrow(X2, X2, M.id(1), M.id(2))
    assert not G_arrow.unitality(arrow)


def test_errors_and_repr():
    M = Matrix[int]
    I = simple(M)
    Charts = Grothendieck(I, op=True)
    X = Charts.ob(Nat(1), Nat(2))
    assert str(X) == "(Nat(1), Nat(2))"
    assert repr(X).startswith("grothendieck.Ob[")
    assert repr(Charts.id(X)).startswith("grothendieck.Contravariant[")
    assert repr(Simple[M, Nat(1)].id(Nat(1))).startswith(
        "grothendieck.Simple[")
    assert indexing_name(cat.Functor(
        lambda n: M, lambda m: cat.Functor.id(M),
        dom=cat.Arrow, cod=cat.Functor)) == "cat.Arrow->matrix.Matrix"
    assert indexing_name(cat.Functor(
        lambda n: (_ for _ in ()).throw(KeyError(n)),
        lambda m: cat.Functor.id(M),
        dom=cat.Arrow, cod=cat.Functor)) == "cat.Arrow"
    assert indexing_name(cat.Functor({}, {}, cod=cat.Functor)) == "cat.Arrow"

    with raises(TypeError):
        Grothendieck(42)
    with raises(TypeError):
        Grothendieck(cat.Functor.id())
    with raises(TypeError):
        Grothendieck(cat.Arrow)
    with raises(TypeError):
        Ob(Nat(1), Nat(1))
    with raises(TypeError):
        Category(X, X, M.id(1), M.id(1))
    with raises(TypeError):
        Charts.ob("bad", Nat(1))
    with raises(TypeError):
        Charts.ob(Nat(1), "bad")
    with raises(TypeError):
        Charts(X, X, "bad", Simple[M, Nat(1)].id(Nat(2)))
    with raises(TypeError):
        Charts(X, X, M.id(1), M.id(2))
    with raises(AxiomError):
        Charts(X, Charts.ob(Nat(2), Nat(2)), M.id(1),
               Simple[M, Nat(1)].id(Nat(2)))
    with raises(AxiomError):
        Charts(X, X, M.id(1), Simple[M, Nat(1)].id(Nat(1)))
    with raises(TypeError):
        Charts.id(X) >> Grothendieck(I >> op.Op, op=True).id(
            Grothendieck(I >> op.Op, op=True).ob(Nat(1), Nat(2)))
    with raises(AxiomError):
        simple(symmetric.Diagram)
    with raises(AxiomError):
        simple(42)
    with raises(AxiomError):
        Simple[symmetric.Diagram, symmetric.Ty("x")](
            symmetric.Ty("x"), symmetric.Ty("x"),
            symmetric.Diagram.id(symmetric.Ty("x", "x")))
    with raises(TypeError):
        Simple[M, Nat(1)](Nat(1), Nat(1), Matrix[float]([1.0, 0.0], 2, 1))

    # Empty / disconnected base paths and strategies
    x, y = cat.Ob("x"), cat.Ob("y")
    f = cat.Box("f", x, y)
    assert paths(cat.Arrow, (), x, y) == []
    assert paths(cat.Arrow, (), x, x) == [cat.Arrow.id(x)]
    assert paths(cat.Arrow, (f, ), x, y) == [f]
    discrete = Grothendieck(cat.Functor({x: M, y: M}, {}, cod=cat.Functor))
    a = find(discrete.strategy(), lambda arr: arr.dom.base == x)
    assert a.base == cat.Arrow.id(x)
    cov_sample = Category[Category.checked_params()[0]]
    cov_arr = find(cov_sample.strategy(), lambda arr: len(arr.base) >= 1)
    assert cov_sample.unitality(cov_arr)
    assert Ob[I].checked_params() == ()
