import sys
from discopy.closed.monoidal import *
from discopy import closed, cat, monoidal
from discopy.testable import Related
from discopy.utils import dumps, loads
from pytest import mark, raises


def loads_renamed(data: bytes):
    """ Load a pickle of main, from before ``biclosed`` was renamed. """
    import io
    import pickle

    class Unpickler(pickle.Unpickler):
        def find_class(self, module, name):
            return super().find_class(module.replace(
                "discopy.biclosed", "discopy.closed.monoidal"), name)
    return Unpickler(io.BytesIO(data)).load()


def test_Over():
    X, Y = map(Ty, "XY")
    assert isinstance(X.Over(X, Y), cat.Ob)
    assert not isinstance(X.Over(X, Y), Ty)
    assert X.over(Y) == X << Y
    assert isinstance(X ** Y, Ty)
    assert not isinstance((X ** Y).inside[0], Ty)
    assert isinstance(X << Y, Ty)
    assert not isinstance((X << Y).inside[0], Ty)
    assert (X << Y).inside == (Over(X, Y), )
    assert repr(Over(X, Y))\
        == "closed.monoidal.Over(closed.monoidal.Ty(closed.monoidal.Wire('X')), "\
           "closed.monoidal.Ty(closed.monoidal.Wire('Y')))"
    assert {Over(X, Y): 42}[Over(X, Y)] == 42
    assert Over(X, Y) != Under(X, Y)


def test_exponential_name_is_lazy():
    X, Y = map(Ty, "XY")
    for exp in (Over(X, Y), Under(X, Y)):
        assert "name" not in vars(exp) and exp.name == str(exp)


def test_Under():
    X, Y = map(Ty, "XY")
    assert isinstance(Y.Under(Y, X), cat.Ob)
    assert not isinstance(Y.Under(Y, X), Ty)
    assert Y.under(X) == X >> Y
    assert isinstance(X >> Y, Ty)
    assert not isinstance((X >> Y).inside[0], Ty)
    assert (X >> Y).inside == (Under(Y, X), )
    assert repr(Under(X, Y))\
        == "closed.monoidal.Under(closed.monoidal.Ty(closed.monoidal.Wire('X')), "\
           "closed.monoidal.Ty(closed.monoidal.Wire('Y')))"
    assert {Under(X, Y): 42}[Under(X, Y)] == 42
    assert Under(X, Y) != Over(X, Y)


def test_Term():
    X, Y = map(Ty, "XY")
    assert isinstance((X << Y).inside[0], cat.Ob)
    assert not isinstance((X << Y).inside[0], Ty)
    f, g = (X << Y)("f"), (Y >> X)("g")
    a = Y("a")

    assert isinstance(f, TermBase)
    assert f(a).cod == X
    assert f(a).eval() == f.eval() @ a.eval() >> Eval(X << Y)
    assert a(g, left=True).cod == X
    assert a(g, left=True).eval() == a.eval() @ g.eval() >> Eval(Y >> X)

    var = Variable("var", Y)
    assert Lambda(var, f(var)).cod == X << Y
    assert Lambda(var, var(g, left=True), left=True).cod == Y >> X


def test_Term_str():
    X, Y = map(Ty, "XY")
    f, g = (Y << X)("f"), (X >> Y)("g")
    x, y = X("x"), Variable("y", X)
    assert str(f(x)) == "(Y << X)('f')(X('x'))"
    assert str(x(g, left=True)) == "X('x')((X >> Y)('g'), left=True)"
    assert str(X(lambda y: f(y))) == "X(lambda y: (Y << X)('f')(y))"
    assert str(f(y)) == "(Y << X)('f')(y)"


def test_Term_linear_planar():
    X, Y, Z = map(Ty, "XYZ")
    f = (X << Y)("f")
    fvar = Variable("fvar", X << Y)
    gvar = Variable("gvar", Y >> X)
    h = ((X << Y) << Y)("h")
    var = Variable("var", Y)

    with raises(ValueError):
        h(var)(var)
    with raises(ValueError):
        Z(lambda u, left=True: f(var))
    with raises(ValueError):
        Lambda(var, var(gvar, left=True))
    with raises(ValueError):
        Lambda(var, fvar(var), left=True)

    eta_over = Lambda(var, fvar(var))
    eta_under = Lambda(var, var(gvar, left=True), left=True)
    assert (eta_over.dom, eta_over.cod) == (X << Y, X << Y)
    assert (eta_under.dom, eta_under.cod) == (Y >> X, Y >> X)


def test_Ty_call_errors():
    X = Ty("X")
    with raises(NotImplementedError):
        X(lambda u, left=1: u)
    with raises(NotImplementedError):
        X(lambda u, v: u)
    with raises(ValueError):
        X(42)


def test_Term_context_order_and_composite_abstraction():
    X, Y, Z = map(Ty, "XYZ")
    x = Variable("x", X)
    f, g = Variable("f", X >> Y), Variable("g", Y << X)

    assert g(x).freevars == [g, x]
    assert g(x).dom == (Y << X) @ X
    assert x(f, left=True).freevars == [x, f]
    assert x(f, left=True).dom == X @ (X >> Y)

    XY, var = X @ Y, Variable("var", X @ Y)
    over, under = Variable("over", Z << XY), Variable("under", XY >> Z)
    abstractions = [
        Lambda(var, over(var)),
        Lambda(var, var(under, left=True), left=True)]
    assert [term.dom for term in abstractions] == [over.cod, under.cod]
    for term in abstractions:
        assert (term.eval().dom, term.eval().cod) == (term.dom, term.cod)


def test_Term_Functor():
    X, Y = map(Ty, "XY")
    f, a = (Y << X)("f"), X("a")
    g, b = (Y << X)("g"), X("b")
    var = Variable("v", X)
    F = Functor(ob_map={X: X, Y: Y}, ar_map={f: g, a: b})

    assert F(f(a)) == g(b)
    assert F(var) == var
    assert F(Lambda(var, f(var))) == Lambda(var, g(var))

    h, k = (X >> Y)("h"), (X >> Y)("k")
    G = Functor(ob_map={X: X, Y: Y}, ar_map={h: k, a: b})
    assert G(a(h, left=True)) == b(k, left=True)

    H = Functor(ob_map={X: X}, ar_map={}, cod=Map)
    assert H(var) == Map.id(X)


def test_then():
    X, Y, Z = map(Ty, "XYZ")
    y = Variable("y", Y)
    f, g = (X << Y)("f"), ((Z << Y) << X)("g")
    composite = f(y) >> X(lambda x: Y(lambda y: g(x)(y)))
    assert composite.freevars == [y] and composite.var.name == "y_"
    with raises(AxiomError):
        f(y) >> (Y @ Y)(lambda x: x)
    with raises(AxiomError):
        f(y) >> X(lambda x: ((Z << X) << Y)("h")(Variable("w", Y))(x))


def test_Abstraction_eval():
    X, Y = map(Ty, "XY")
    f, g = (Y << X)("f"), (X >> Y)("g")
    kappa = f.eval() @ Id(X) >> Diagram.ev(Y, X, left=True)
    left_kappa = Id(X) @ g.eval() >> Diagram.ev(Y, X, left=False)
    assert X(lambda v: f(v)).eval() == kappa
    assert X(lambda v, left=True: v(g, left=True)).eval() == left_kappa
    assert Ty()(lambda: X(lambda v: f(v))).eval() == kappa.curry(left=True)
    assert Ty()(lambda: X(lambda v, left=True: v(g, left=True))).eval()\
        == left_kappa.curry(left=False)


def test_Application_freevars_order():
    """The free variables of a term are ordered like the wires of its dom."""
    X, Y, Z = map(Ty, "XYZ")
    a, b = Variable("a", Y), Variable("b", X)
    func = a((Y >> (Z << X))("h"), left=True)

    under = b((X >> (Y >> Z))("k"), left=True)
    for term in [func(b), a(under, left=True)]:
        assert term.dom == Ty().tensor(*[var.cod for var in term.freevars])
        assert term.freevars == [a, b]


def test_Application_of_a_non_function():
    v, w = Variable("v", Ty("X")), Variable("w", Ty("Y"))
    with raises(TypeError, match="Expected v to have an exponential type"):
        Application(v, w)


def test_Abstraction_well_typed():
    """Lambda agrees with eval on both dom and cod, nesting included."""
    X, Y, Z = map(Ty, "XYZ")
    a, b = Variable("a", Y), Variable("b", X)
    term = a((Y >> (Z << X))("h"), left=True)(b)

    inner = Lambda(b, term)
    assert (inner.dom, inner.cod) == (Y, Z << X)
    outer = Lambda(a, inner, left=True)
    assert (outer.dom, outer.cod) == (Ty(), Y >> (Z << X))
    for abstraction in [inner, outer]:
        evaluated = abstraction.eval()
        assert (evaluated.dom, evaluated.cod) == (abstraction.dom,
                                                  abstraction.cod)

    with raises(ValueError):
        Lambda(a, term)


def test_to_rigid():
    from discopy import rigid

    X, Y = map(Ty, "XY")
    f = Box("f", X, Y)
    diagram = Id(X << Y) @ f >> Diagram.ev(X, Y, left=True)
    assert Diagram.to_rigid(X) == rigid.Ty("X")
    X_, Y_ = rigid.Ty("X"), rigid.Ty("Y")
    f_ = rigid.Box("f", X_, Y_)
    assert Diagram.to_rigid(diagram)\
        == rigid.Id(X_ @ Y_.l) @ f_ >> rigid.Id(X_) @ rigid.Cup(Y_.l, Y_)
    assert Box("f", X, Y, data=42).to_rigid().data == 42


def test_to_rigid_evaluates_terms():
    from discopy import rigid

    X, Y = map(Ty, "XY")
    f, a = (Y << X)("f"), X("a")
    X_, Y_ = rigid.Ty("X"), rigid.Ty("Y")
    f_ = rigid.Box("f", rigid.Ty(), Y_ @ X_.l)
    a_ = rigid.Box("a", rigid.Ty(), X_)
    assert f(a).eval().to_rigid()\
        == f_ >> Y_ @ X_.l @ a_ >> Y_ @ rigid.Cup(X_.l, X_)


def test_alpha_eq():
    X, Y = map(Ty, "XY")
    f, g, h = (Y << X)("f"), (X >> Y)("g"), ((Y << X) << X)("h")
    x, y = Variable("x", X), Variable("y", X)
    assert X(lambda x: f(x)).alpha_eq(X(lambda y: f(y)), X(lambda z: f(z)))
    assert not X(lambda x: f(x)).alpha_eq(X(lambda y: f(y)), f(x))
    assert f(x).alpha_eq(f(x)) and not f(x).alpha_eq(f(y))
    assert X(lambda x, left=True: x(g, left=True)).alpha_eq(
        X(lambda y, left=True: y(g, left=True)))
    assert not X(lambda x: f(x)).alpha_eq(
        X(lambda x, left=True: x(g, left=True)))
    assert not X(lambda x: x).alpha_eq(Y(lambda y: y))
    assert X(lambda x: X(lambda y: h(x)(y))).alpha_eq(
        X(lambda y: X(lambda x: h(y)(x))))
    assert not X(lambda x: X(lambda y: h(x)(y))).alpha_eq(
        X(lambda x: X(lambda y: ((Y << X) << X)("h_")(x)(y))))


def test_equality_reads_the_data_of_constants():
    X, Y = map(Ty, "XY")
    x = Variable("x", X)
    f, g = Constant("f", Y << X, data=1), Constant("f", Y << X, data=2)
    assert str(f(x)) == str(g(x)) and f(x) != g(x)
    assert X(lambda x: f(x)) != X(lambda x: g(x))


def test_constant_of_a_coloured_type():
    white = monoidal.Colour("white")
    X = Ty(Wire("X", dom=white, cod=white))
    assert X.Constant("f", X).dom == Ty.id(white)


def test_alpha_eq_under_restores_the_scopes():
    X, Y = map(Ty, "XY")
    f, x = (Y << X)("f"), Variable("x", X)
    scopes = [{x: 0}, {}]
    assert X(lambda x: f(x)).alpha_eq_under(
        scopes, [X(lambda y: f(y))], depth=1)
    assert scopes == [{x: 0}, {}]


def test_alpha_completeness():
    X, Y = map(Ty, "XY")
    shape, other = (Y << X, [8, 0, 0], [X]), [8, 1, 0]
    build = Canonical[TermBase].build
    assert TermBase.alpha_completeness(build(shape, None, "yz"))
    assert TermBase.alpha_completeness(build(shape, other, "yz"))
    first, second, canonical, _ = build(shape, other, "yz")
    assert first != second and not TermBase.alpha_completeness(
        Canonical[TermBase]([first, second, canonical, canonical]))


def test_related():
    X, Y = map(Ty, "XY")
    shape = (Y << X, [8, 0, 0], [X])
    first, second, canonical, _ = Canonical[TermBase].build(
        shape, [8, 1, 0], "yz")
    terms = Related[TermBase]((first, canonical, second))
    assert TermBase.symmetry(terms) and TermBase.transitivity(terms)
    assert not TermBase.transitivity(
        Related[TermBase]((first, second, canonical)))
    assert TermBase.equivalent(first, canonical)
    assert not TermBase.equivalent(first, second)


def test_generate():
    X, Y, Z = map(Ty, "XYZ")
    term = TermBase.generate(Y << X, [8, 0, 0], [X], "xy")
    assert term == Ty()(lambda: X(lambda x0: (Y << X)("c0")(x0)))
    assert term.alpha_eq(TermBase.generate(Y << X, [8, 0, 0], [X], "z"))
    spine = TermBase.generate((Z << Y) << X, [8, 8], [X], "x")
    assert spine == Ty()(lambda: X(
        lambda x0: Y(lambda x1: ((Z << Y) << X)("c0")(x0)(x1))))
    assert spine.alpha_eq(TermBase.generate((Z << Y) << X, [8, 8], [X], "yz"))


def test_Sampler():
    X, Y = map(Ty, "XY")
    x0, x1 = Variable("x0", X), Variable("x1", Y)
    sampler = Sampler(TermBase, iter([]), [X], "x")
    assert sampler.spine(Y, (x0, x1)) == ((Y << Y) << X)("c0")(x0)(x1)
    assert sampler.variable(X) == Variable("v1", X)
    assert sampler.bound(1, Y) == x1 and sampler.choose("abc") == "a"
    assert [leaf() for leaf in sampler.leaves(X, (x0, ), True)] == [x0]
    assert sampler.leaves(Y, (x0, ), True) == []
    assert len(sampler.splits(Constraints((x0, ), (x1, )))) == 5
    split = sampler.split(Y, Constraints(extra=False), Constraints(), False)
    assert isinstance(split(), Application)
    assert Sampler(TermBase, iter([1]), [X], "x").term(Y) == Variable("v0", Y)


@mark.slow
def test_deep_terms():
    X, limit = Ty("X"), sys.getrecursionlimit()
    sys.setrecursionlimit(100_000)
    try:
        term = TermBase.generate(X, [2, 0, 0] * 6000, [X], "x")
        assert term.alpha_eq(TermBase.generate(X, [2, 0, 0] * 6000, [X], "y"))
    finally:
        sys.setrecursionlimit(limit)
    depth = 0
    while isinstance(term, Application):
        depth, term = depth + 1, term.argument
    assert depth == 6000


def test_mapping_preserves_binding_and_lexical_boundaries():
    from discopy import closed
    X, Y, Z = map(closed.copydiscard.Ty, "XYZ")
    x, y = closed.copydiscard.Variable("v", X), closed.copydiscard.Variable("v", Y)
    f = (X >> (Y >> X))("f")
    g = (Z >> (Z >> Z))("g")
    F = closed.copydiscard.Functor({X: Z, Y: Z}, {f: g})
    term = closed.copydiscard.Lambda(x, f(x)(y))
    assert closed.copydiscard.Functor.id()(term) == term
    assert closed.copydiscard.Functor.id()(f(x)(y)) == f(x)(y)
    image = F(term)
    assert len(image.freevars) == 1 and image.dom == Z
    assert image.var != image.freevars[0]
    assert len(F(f(x)(y)).freevars) == 2
    a = X("a")
    for bad in [closed.copydiscard.Variable("v", Z), closed.copydiscard.Box("bad", Z, Z)]:
        with raises(AxiomError):
            closed.copydiscard.Functor({X: Z}, {a: bad})(a)
    unit = closed.copydiscard.Ty()
    with raises(AxiomError):
        closed.copydiscard.Functor({X: unit}, {a: closed.copydiscard.Variable("v", unit)})(a)


def test_transparency():
    X, Y = map(Ty, "XY")
    curry = Box("f", X @ Y, X).curry
    v, f, g = Variable("v", X), (Y << X)("f"), (X >> Y)("g")
    for box in [Eval(X << Y), Eval(Y >> X, left=False),
                curry(), curry(left=False), Constant("c", X), v, f(v),
                v(g, left=True), X(lambda u: f(u)),
                X(lambda u, left=True: u(g, left=True))]:
        assert eval(repr(box), {"closed": closed, "monoidal": monoidal})\
            == box
        assert loads(dumps(box)) == box


def test_repr_of_constants_keeps_their_data():
    env = {"closed": closed}
    for mod in (closed.monoidal, closed.copydiscard):
        X = mod.Ty("X")
        f, c = mod.Constant("f", X << X, data=1), mod.Constant("c", X, data=3)
        for term in (c, f(c)):
            assert eval(repr(term), env) == term


def test_Wire_of_another_level_raises():
    """ The objects of a biclosed type are biclosed wires: a name or a plain
    ``cat.Ob`` reads as one, in a pickle too, and the plain monoidal wires of
    dumps, pickles and printed text from before raise, in categorial types
    too, as types of two levels never mix. """
    import copy
    import pickle
    from discopy import closed, rigid
    X = Ty("X")
    assert Ty(Wire("X")) == X == Ty(cat.Ob("X")) and type(X.inside[0]) is Wire
    old = copy.copy(X)
    old.inside = (cat.Ob("X"), )
    assert type(pickle.loads(pickle.dumps(old)).inside[0]) is Wire
    wire = '{"factory": "monoidal.Wire", "name": "x"}'
    red = monoidal.Colour("red")
    for old in (
            lambda: eval("closed.monoidal.Ty(monoidal.Wire('x'))"),
            lambda: loads('{"factory": "closed.monoidal.Ty", "inside": ['
                          + wire + "]}"),
            lambda: loads('{"factory": "lambek.categorial.Ty", "inside": ['
                          + wire + "]}"),
            lambda: Ty(monoidal.Wire("X", red, red)),
            lambda: closed.copydiscard.Ty(monoidal.Wire("X"))):
        with raises(TypeError):
            old()
    atom = rigid.Wire("X", z=1)
    assert Ty(atom).inside == (atom, )


def test_the_empty_type_of_a_colour_reads_back():
    """ `Ty.id(colour)` prints as itself rather than as the uncoloured empty
    type, which the repr of `monoidal.Ty` already said and this one hid,
    see #636. """
    black = monoidal.Colour("black")
    unit = Ty.id(black)
    assert repr(unit) == "closed.monoidal.Ty.id(monoidal.Colour('black'))"
    assert eval(repr(unit), {"closed": closed, "monoidal": monoidal})\
        == unit != Ty()
    assert repr(Ty()) == "closed.monoidal.Ty()"


def test_rigid_type_is_biclosed():
    """ A rigid type is a biclosed type, its atoms are rigid wires. """
    from discopy import closed, rigid
    X, Y = rigid.Ty("X"), rigid.Ty("Y")
    f = rigid.Box("f", X, Y)
    assert f.to_rigid() == f
    assert closed.copydiscard.Ty.from_biclosed(X) == closed.copydiscard.Ty("X")
    with raises(TypeError):
        Functor.id(Diagram)(X)  # a type of another level, next#703


def test_pow_is_over():
    """ The exponential ``**`` is the default one, ``<<``, at every level with
    exponentials, so that the identity functor is the identity on a diagram
    written with it, built by hand or read back from a dump of main. """
    from discopy import rigid
    from discopy.lambek import categorial, pregroup
    for module in (closed.monoidal, rigid, pregroup, categorial):
        X, Y = module.Ty("X"), module.Ty("Y")
        assert X ** Y == X << Y
    X, Y = map(Ty, "XY")
    assert str(X ** Y) == "(X << Y)" and Ty(Exp(X, Y)) == X ** Y

    F, g = Functor.id(Diagram), Box("g", X, X ** Y)
    diagram = g @ Y >> Eval(X ** Y)
    assert F(diagram) == diagram == g @ Y >> Eval(X << Y)


def test_pow_reads_back_main_at_its_level():
    """ An exponential of no side is the ``over`` of the level of its base,
    as is the name of its evaluation, and a pickle of main reads back. """
    import base64
    import zlib
    from discopy.lambek import categorial
    X, Y = categorial.Ty("x"), categorial.Ty("y")
    assert categorial.Ty(Exp(X, Y)) == X ** Y == X << Y
    old = loads_renamed(zlib.decompress(base64.b64decode(
        "eJyFULtLw0AY7yNttT6og2JEsZstQukqdNRN4iI4hrvcmTtMciGXlGQo6FBRuM3P"
        "/9dLm6ahGbzpvsfv9b0bv7etxuopk3DpiDCbeMjH9G3ioJi6IuLIA9W758iNkA8/"
        "MP6ABYxUmwgfWEO1nrOyyTqWajuCgKW6PJCc0HzDeJrTaAs0MJK63yshrG+xAzXY"
        "qGPueEJSAsp44RHdAve5tAlyXU32vYYpI0A+BdVMIcFLYCbrJljt0TQUAQ3imgg7"
        "LerzgoCZqplVsOVAf68/N80+O6ka9EUgOMmv0nlEWTXaMRYplbaI7DgLqVyFf5jr"
        "zfJAFzVLR0U90CKX7KrioAxkePQ1hi9t9jBnG6XD2WyYjfWBCIoRWCtMjXi6m4Dd"
        "LNdR/9vdnZ5tnCR4yu4SPPkDcwPHWA==")))
    new = categorial.Eval(X ** Y)
    F = categorial.Functor.id(categorial.Diagram)
    assert old == new == F(old)


def test_Eval_on_the_wrong_side():
    X, Y = map(Ty, "XY")
    for exp, left in ((X << Y, False), (Y >> X, True)):
        with raises(AxiomError):
            Eval(exp, left=left)


def test_unit_exponential():
    """ An exponential of the unit is its base, so that currying no wire and
    evaluating at the unit are the identity, which converts to a map. """
    X, Y = map(Ty, "XY")
    assert X ** Ty() == X << Ty() == Ty() >> X == X
    f = Box("f", X, Y)
    assert f.curry(0) == f == f.curry(0, left=False)
    assert Diagram.ev(X, Ty()) == Id(X) == Diagram.ev(X, Ty(), left=False)
    assert f.curry(0).to_map().to_diagram() == f


def test_Curry_dagger():
    X = Ty("X")
    with raises(AxiomError):
        Box("f", X @ X, X).curry().dagger()


def test_Curry_too_many_wires():
    X, Z = map(Ty, "XZ")
    for n in (-1, 2):
        for left in (True, False):
            with raises(AxiomError):
                Curry(Box("f", X, Z), n, left)


def test_Curry_to_drawing():
    X = Ty("X")
    f = Box("f", X @ X @ X, X)
    for n in range(4):
        for left in (True, False):
            curry = f.curry(n, left=left)
            drawing = curry.to_drawing()
            assert (len(drawing.dom), len(drawing.cod))\
                == (len(curry.dom), len(curry.cod))


def test_Curry_of_no_wire_maps_as_its_argument():
    X, Y, Z = map(Ty, "XYZ")
    f = Box("f", X @ Y, Z)
    for left in (True, False):
        curry = Curry(f, 0, left=left)
        assert Functor.id(Diagram)(curry) == f
        assert curry.to_map() == f.to_map()


def test_Functor_identity_respects_codomain():
    from discopy import rigid
    from discopy.lambek import categorial
    from discopy.utils import identity

    X = Ty("X")
    k = X(lambda x: x)
    assert Functor(identity, identity)(k) == k
    assert Functor.id()(k) == k
    with raises(TypeError):
        Functor(identity, identity, cod=categorial.Diagram)(k)
    with raises(TypeError):
        Functor(identity, identity, cod=closed.copydiscard.Diagram)(k)
    assert Functor(identity, identity, cod=closed.copydiscard.Diagram)(
        Variable("x", Ty())) == closed.copydiscard.Id(closed.copydiscard.Ty())
    assert Functor(identity, identity, cod=rigid.Diagram)(
        Variable("x", Ty())) == rigid.Id(rigid.Ty())


def test_Functor_term_vs_diagram_without_constants():
    from discopy import rigid

    X, Y = Ty("X"), Ty("Y")
    f, h = (Y << X)("f"), (Y << X)("h")
    k, kf, kh = X(lambda x: x), X(lambda x: f(x)), X(lambda x: h(x))

    F = Functor(lambda ob: ob, lambda box: box, cod=Diagram)
    assert F(k) == Id(X) and isinstance(F(k), Diagram)
    assert F(kf) == kf.eval() and isinstance(F(kf), Diagram)

    g = Box("g", Ty(), Y << X)
    G = Functor({X: X, Y: Y}, {f: g}, cod=Diagram)
    assert G(k) == Id(X) and isinstance(G(k), Diagram)
    assert G(kf) == kf.eval(G) and isinstance(G(kf), Diagram)
    assert G(kh) == kh and isinstance(G(kh), Kappa)

    H = Functor({X: Y, Y: X}, {f: (X << Y)("g")}, cod=Diagram)
    assert H(k) == Y(lambda x: x) and isinstance(H(k), Kappa)
    assert H(kf) == Y(lambda x: (X << Y)("g")(x))

    assert closed.copydiscard.TermBase.from_biclosed(k)\
        == closed.copydiscard.Ty("X")(lambda x: x)

    R = Functor({X: rigid.Ty("X")}, {}, cod=rigid.Diagram)
    assert R(k) == rigid.Id(rigid.Ty("X"))

    S = Functor({X: closed.symmetric.Ty("X")}, {},
                cod=closed.symmetric.Diagram)
    assert S(k) == closed.symmetric.Id(closed.symmetric.Ty("X"))


def test_then_with_non_term_raises_type_error():
    X = Ty("X")
    k = X(lambda x: x)
    for bad in (Id(X), 42):
        with raises(TypeError):
            _ = k >> bad
        with raises(TypeError):
            _ = bad >> k
        with raises(TypeError):
            _ = k << bad
        with raises(TypeError):
            _ = bad << k


def test_Variable_casts_cod():
    from discopy import feedback
    from discopy.lambek import abstract, categorial

    x = closed.copydiscard.Variable("x", closed.copydiscard.Ty("X"))
    assert type(x.cod) is closed.copydiscard.Ty
    y = Variable("y", "Y")
    assert type(y.cod) is Ty and y.cod == Ty("Y")
    with raises(TypeError):
        Variable("a", monoidal.Ty("x"))
    with raises(TypeError):
        Variable("a", feedback.monoidal.Ty("x"))
    with raises(TypeError):
        closed.copydiscard.Variable("a", feedback.monoidal.Ty("x"))
    with raises(TypeError):
        closed.copydiscard.Variable("a", Ty("x"))
    with raises(TypeError):
        abstract.Variable("a", feedback.monoidal.Ty("x"))
    with raises(TypeError):
        categorial.Variable("a", feedback.monoidal.Ty("x"))


def test_Nat_has_no_exponential():
    from discopy.lambek import abstract

    for level in (Ty, closed.copydiscard.Ty, abstract.Ty):
        assert level("X") << level.Nat(2) == level("X") ** level.Nat(2)
        assert level.Nat(1) << level.Nat(0) == level.Nat(1)
        assert level.Nat(0) >> level.Nat(1) == level.Nat(1)
        with raises(TypeError, match="Nat"):
            level.Nat(1) << level.Nat(2)
        with raises(TypeError, match="Nat"):
            level.Nat(1) >> level.Nat(2)


def test_Eval_output_lies_under_its_function_type_after_composition():
    from discopy.closed.monoidal import Eval
    X, Y = Ty("X"), Ty("Y")
    drawing = (Eval(X << Y) @ Eval(Y >> X)).to_drawing()
    for j, k in [(0, 0), (1, -1)]:  # Function type on the left, the right.
        doms = sorted(p.x for n, p in drawing.positions.items()
                      if n.kind == "box_dom" and n.j == j)
        cod, = (p.x for n, p in drawing.positions.items()
                if n.kind == "box_cod" and n.j == j)
        assert cod == doms[k]


@mark.parametrize("left", [True, False])
def test_Curry_triangle_has_its_right_angle_over_the_function_type(left):
    from discopy.drawing.backend import Backend
    X, Y, Z = map(Ty, "XYZ")
    drawing = Box("f", X @ Y, Z).curry(left=left).to_drawing()
    drawing.add_box_corners()
    node, = (n for n in drawing.box_nodes
             if (n.box.shape or "").startswith("currying"))
    *flat, tip = Backend.wedge_corners(drawing.positions, node)
    right_angle, other = sorted(flat, key=lambda p: p.x != tip.x)
    assert right_angle.x == tip.x and right_angle.y < tip.y
    dom, cod = ([p.x for _, p in sorted(
        (n.i, p) for n, p in drawing.positions.items()
        if n.kind == kind and n.j == node.j)]
        for kind in ("box_dom", "box_cod"))
    function_type = cod[0 if left else -1]
    assert dom == [function_type]
    assert abs(function_type - right_angle.x) < abs(function_type - other.x)
