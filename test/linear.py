from pytest import raises

from discopy import linear
from discopy.linear import monoidal as bang
from discopy.linear.monoidal import *
from discopy.monoidal import let
from discopy.utils import AxiomError, dumps, loads


def test_LinearCategory_is_monoidal_not_biclosed():
    from discopy import closed, compact, rigid, tensor
    from discopy.abc import LinearCategory
    assert issubclass(Diagram, LinearCategory)
    for category in (
            closed.monoidal.Diagram, compact.Diagram, rigid.Diagram, tensor.Diagram):
        assert not issubclass(category, LinearCategory)
        assert not hasattr(category, "bang")


def test_bang_is_one_wire_and_a_bubble():
    X, Y = map(Ty, "XY")
    f, g = Box("f", X, Y), Box("g", Y, X)
    assert f.bang() == Bang(f) and f.bang().dom == X.bang() == Ty(BangOb(X))
    assert (X @ Y).bang() != X.bang() @ Y.bang()
    assert len((X @ Y).bang()) == 1 and (X @ Y).bang().inside[0].arg == X @ Y
    assert (f >> g).bang() != f.bang() >> g.bang()
    assert Id(X).bang() != Id(X.bang()) and Bang(Id(X)).arg == Id(X)
    assert Bang(f).dagger() == Bang(f[::-1])
    assert Ty().bang() == Ty(BangOb(Ty())) != Ty()


def test_structural_primitives_of_a_linear_category():
    X, Y = map(Ty, "XY")
    assert Dereliction(X).dom == X.bang() and Dereliction(X).cod == X
    assert Digging(X).cod == X.bang().bang()
    assert Contraction(X).cod == X.bang() @ X.bang()
    assert Weakening(X).dom == X.bang() and Weakening(X).cod == Ty()
    assert Exchange(X, Y).dom == X.bang() @ Y == Exchange(X, Y, True).cod
    assert Exchange(X, Y)[::-1] == Exchange(X, Y, True)
    assert Laxator(X, Y).dom == X.bang() @ Y.bang()
    assert Laxator(X, Y).cod == (X @ Y).bang()
    assert Laxator().dom == Ty() and Laxator().cod == Ty().bang()
    for method, box in [
            (Diagram.dereliction, Dereliction), (Diagram.digging, Digging),
            (Diagram.contraction, Contraction), (Diagram.weakening, Weakening)]:
        assert method(X) == box(X)
    assert Diagram.exchange(X, Y, True) == Exchange(X, Y, True)
    assert Diagram.laxator(X, Y) == Laxator(X, Y)
    assert Diagram.laxator() == Laxator()
    promotion = Digging(X) >> Box("g", X.bang(), Y).bang()
    assert (promotion.dom, promotion.cod) == (X.bang(), Y.bang())
    with raises(ValueError):
        Laxator(X)
    from discopy.utils import AxiomError
    for box in (Dereliction(X), Digging(X), Contraction(X), Weakening(X),
                Laxator()):
        with raises(AxiomError):
            box.dagger()


def test_bang_reads_back():
    X, Y = map(Ty, "XY")
    f = Box("f", X, Y)
    from discopy import linear
    namespace = vars(bang) | dict(X=X, Y=Y, f=f, linear=linear)
    for thing in (
            X.bang(), (X @ Y).bang().bang(), Ty().bang(), f.bang(), (f >> f[::-1]).bang(), Bang(f).bang(),
            Dereliction(X @ Y), Digging(X.bang()), Contraction(X),
            Weakening(X), Exchange(X, Y), Exchange(X, Y @ X, True),
            Laxator(X, Y), Laxator()):
        assert eval(repr(thing), namespace) == thing
        assert eval(str(thing), namespace) == thing
        assert loads(dumps(thing)) == thing
    assert str(X.bang()) == "X.bang()"
    assert str((X @ Y).bang()) == "(X @ Y).bang()"


def test_Functor_sends_the_bang_through_the_codomain():
    from discopy import tensor
    X, Y = map(Ty, "XY")
    f = Box("f", X, Y)
    F = Functor({X: Y, Y: X}, {f: f[::-1]})
    assert isinstance(F, linear.cat.Functor)
    assert F(X.bang()) == Y.bang() and F(f.bang()) == f[::-1].bang()
    assert F(Dereliction(X)) == Dereliction(Y)
    assert F(Exchange(X, Y, True)) == Exchange(Y, X, True)
    assert F(Laxator(X, Y)) == Laxator(Y, X) and F(Laxator()) == Laxator()
    assert F(Contraction(X) >> f.bang() @ Weakening(X)) == (
        Contraction(Y) >> f[::-1].bang() @ Weakening(Y))
    G = Functor.below(tensor.Diagram)(
        ob_map={X: tensor.Dim(2), Y: tensor.Dim(3),
                X.bang(): tensor.Dim(4), Y.bang(): tensor.Dim(5)},
        ar_map={Dereliction(X): tensor.Box("e", tensor.Dim(4), tensor.Dim(2))},
        dom=Diagram, cod=tensor.Diagram)
    assert G(X.bang()) == tensor.Dim(4)
    assert G(Dereliction(X)) == tensor.Box("e", tensor.Dim(4), tensor.Dim(2))


def test_symmetric_and_copydiscard_structure_of_the_bang():
    from discopy.linear import copydiscard, symmetric
    X, Y = Ty("X"), Ty("Y")
    f = Box("f", X, Y)
    for module in (symmetric, copydiscard):
        X1, Y1 = module.Ty("X"), module.Ty("Y")
        g = module.Box("f", X1, Y1)
        assert type(X1) is module.Ty is module.Diagram.ob and X1 != X
        with raises(TypeError):
            module.Box("f", X, Y)
        with raises(TypeError):
            X @ Y1
        F = Functor({X: X1, Y: Y1}, {f: g}, cod=module.Diagram)
        assert F(X) == X1 and F(X.bang()) == X1.bang()
        assert F(Exchange(X, Y)) == module.Swap(X1.bang(), Y1)
        assert F(Exchange(X, Y, True)) == module.Swap(Y1, X1.bang())
        assert F(f.bang()) == g.bang()
        assert type(X1(lambda a: a)) is symmetric.Kappa
    X1, Y1 = copydiscard.Ty("X"), copydiscard.Ty("Y")
    F = Functor({X: X1, Y: Y1}, {f: copydiscard.Box("f", X1, Y1)}, cod=copydiscard.Diagram)
    assert F(Contraction(X)) == copydiscard.Copy(X1.bang())
    assert F(Weakening(X)) == copydiscard.Discard(X1.bang())
    assert F(Dereliction(X)) == copydiscard.Dereliction(X1)
    assert isinstance(copydiscard.Swap(X1, Y1), copydiscard.Cofunction)
    g = copydiscard.Box("f", X1, X1)
    assert X1(lambda a: g(a)).eval() == g


def test_bang_is_drawn_with_an_exclamation_mark():
    X, Y = map(Ty, "XY")
    drawing = (Contraction(X) >> Box("f", X, Y).bang() @ Dereliction(X))\
        .to_drawing()
    assert [str(wire) for wire in drawing.dom.inside] == ["!X"]
    assert Ty(BangOb(X @ Y)).to_drawing().inside[0].name == "!(X @ Y)"
    assert {"Δ", "ε"} <= {box.drawing_name for box in drawing.boxes}


def test_wiring():
    X, Y = map(Ty, "XY")
    assert Diagram.wiring([1, 0], X @ Y.bang()) == Exchange(Y, X, True)
    assert Diagram.wiring([0, 1, 0, 1], X.bang() @ Y.bang())\
        == Contraction(X) @ Contraction(Y)\
        >> X.bang() @ Exchange(X, Y.bang()) @ Y.bang()
    assert Diagram.wiring([], X.bang()) == Weakening(X)
    for wiring, dom in [([1, 0], X @ Y), ([0, 0], X @ Y), ([1], X @ Y)]:
        with raises(AxiomError):
            Diagram.wiring(wiring, dom)
    for wiring, dom in [([0, 2], X.bang() @ Y), ([-1], X.bang())]:
        with raises(ValueError):
            Diagram.wiring(wiring, dom)


def test_terms_share_banged_variables():
    X, Y, Z = map(Ty, "XYZ")
    g = Box("g", X.bang() @ Y @ X.bang(), Z)
    term = (X.bang() @ Y)(lambda a, b: g(a, b, a))
    assert term.freevars == [] and term.stack == X.bang() @ Y
    assert term.eval() == Contraction(X) @ Y\
        >> X.bang() @ Exchange(X, Y) >> g
    assert term.normal_form() == term
    with raises(ValueError):
        (X @ Y)(lambda a, b: Box("h", X @ Y @ X, Z)(a, b, a))


def test_kappa_weakens_unused_banged_variables():
    X, Y, Z = map(Ty, "XYZ")
    g, h = Box("g", X.bang() @ X.bang(), Z), Box("h", X @ Y, Z)
    term = (X.bang() @ Y.bang() @ X.bang())(lambda a, b, c: g(a, c))
    assert term.stack == X.bang() @ Y.bang() @ X.bang()
    assert term.eval() == X.bang() @ Weakening(Y) @ X.bang() >> g
    a = Variable("a", X)
    right = (Y @ Y.bang())(lambda c, d: Constant(h)(a, c))
    assert right.freevars == [a] and right.offset == 1
    assert right.eval() == X @ Y @ Weakening(Y) >> h
    b, d = Variable("b", Y), Variable("d", Y.bang())
    with raises(ValueError, match="outermost or bound by a let"):
        Kappa((d, b), X(lambda a: Constant(h)(a, b)))
    f, s = Box("f", X, Y), Box("s", Ty(), X.bang())
    redex = let(Constant(s), lambda b: Constant(f)(a), offset=1)
    assert redex.normal_form().eval() == X @ s >> X @ Weakening(X) >> f
    with raises(ValueError):
        (X @ X)(lambda b, c: Constant(f)(c))


def test_a_term_with_no_box_is_a_bang_term():
    X, Y = map(Ty, "XY")
    for term, diagram in [
            ((X.bang() @ Y)(lambda a, b: b), Weakening(X) @ Y),
            (X.bang()(lambda a: a), Id(X.bang()))]:
        assert isinstance(term, Kappa) and term.eval() == diagram
        assert type(eval(str(term))) is Kappa and eval(str(term)) == term
    with raises(ValueError):
        (X @ Y)(lambda a, b: b)


def test_symmetric_and_copydiscard_terms_swap_and_share_only_banged():
    from discopy.linear import copydiscard, symmetric
    for level in (symmetric, copydiscard):
        x, y, z = map(level.Ty, "xyz")
        f = level.Box("f", y @ x, z)
        assert (x @ y)(lambda a, b: f(b, a)).eval() == level.Swap(x, y) >> f
        with raises(ValueError):
            (x @ y)(lambda a, b: level.Box("g", x @ x, z)(a, a))
        with raises(ValueError):
            (x @ y)(lambda a, b: level.Box("h", y, z)(b))
    g, h = copydiscard.Box("g", x.bang() @ x.bang(), z), copydiscard.Box("h", y, z)
    assert x.bang()(lambda a: g(a, a)).eval() == copydiscard.Copy(x.bang()) >> g
    assert (x.bang() @ y)(lambda a, b: h(b)).eval()\
        == copydiscard.Discard(x.bang()) @ y >> h


def test_functor_bangs_wires_through_banged():
    from discopy.abc import LinearCategory
    X = Ty("X")

    class Banged(Diagram):
        @classmethod
        def banged(cls, x):
            return Ty("B") @ x

    assert issubclass(Banged, LinearCategory)
    F = Functor(ob_map={X: X}, ar_map={}, cod=Banged)
    assert F(X.bang()) == Ty("B") @ X
    with raises(ValueError):
        Diagram.copy(X.bang(), -1)


def test_cat_needs_no_tensor():
    from discopy.linear import cat
    X, Y = cat.Ob("X"), cat.Ob("Y")
    f = cat.Box("f", X, Y)
    assert not hasattr(cat.Arrow, "tensor")
    promotion = cat.Digging(X) >> f.bang().bang()
    F = cat.Functor({X: Y, Y: X}, {f: f[::-1]})
    assert F(promotion) == cat.Digging(Y) >> f[::-1].bang().bang()
    assert loads(dumps(promotion)) == promotion
    with raises(AxiomError):
        cat.Dereliction(X).dagger()
