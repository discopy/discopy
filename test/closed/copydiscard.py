from __future__ import annotations

from pytest import raises

from discopy import closed
from discopy.closed.copydiscard import *
from discopy.closed.monoidal import Constraints, Sampler
from discopy.utils import dumps, from_tree, loads


U = Ty(Unitype())


def church(n, X):
    def body(f):
        def inner(x):
            result = x
            for _ in range(n):
                result = f(result)
            return result
        return X(inner)
    return Ty()(lambda: (X >> X)(body))


def test_exp():
    X, Y = map(Ty, "XY")
    assert X >> Y == Y ** X == Y << X
    assert X @ Ty() == X == Ty() @ X


def test_product():
    X, Y, Z = map(Ty, "XYZ")
    assert X * Y == Ty(Product(X, Y))
    assert (X * Y) * Z != X * (Y * Z) != X.product(Y, Z)
    assert (X * Y).is_product and (X * Y).factors == (X, Y)
    assert eval(str(X * Y)) == X * Y
    assert Pack(X * Y).dagger() == Unpack(X * Y)
    assert Unpack(X * Y).dagger() == Pack(X * Y)
    with raises(TypeError):
        Pack(X @ Y)
    with raises(TypeError):
        Unpack(X @ Y)


def test_product_and_exponential_names_are_lazy():
    X, Y = map(Ty, "XY")
    for typ in (X * Y, X >> Y):
        ob, = typ.inside
        assert "name" not in vars(ob)
        assert ob.name == str(ob)
    nested = Variable("x", X)
    for _ in range(1000):
        nested = Tuple(nested, Variable("x", X))


def test_product_str_round_trip():
    X, Y, Z = map(Ty, "XYZ")
    for typ in (X.product(Y, Z), X.product(), (X @ Y).product(Z, X)):
        assert eval(str(typ)) == typ
    assert eval(str(Product())) == Product()


def test_pack_to_hypergraph():
    X, Y = map(Ty, "XY")
    for box in (Pack(X * Y), Unpack(X * Y)):
        hypergraph = box.to_hypergraph()
        assert hypergraph.dom == box.dom and hypergraph.cod == box.cod
        assert hypergraph.to_diagram() == box


def test_constant_to_hypergraph():
    X, Y = map(Ty, "XY")
    g, a = (X >> Y)("g"), X("a")
    diagram = g(a).eval()
    assert diagram == g.eval() @ a.eval() >> Eval(X >> Y)
    assert Equation(diagram, diagram.to_hypergraph().to_diagram())


def test_pack_to_tree():
    X, Y = map(Ty, "XY")
    for box in (Pack(X * Y), Unpack(X * Y)):
        assert loads(dumps(box)) == box


def test_term_to_tree():
    X, Y = map(Ty, "XY")
    v, f = Variable("v", X), (X >> Y)("f")
    for term in (v, f, f(v), X(lambda u: f(u)), X(lambda u: f(v))):
        assert loads(dumps(term)) == term
    empty = Tuple()
    assert loads(dumps(empty)) == empty
    nested = Tuple(Tuple(), Tuple())
    assert loads(dumps(nested)) == nested
    assert loads(dumps(Projection(nested, 0))) == Projection(nested, 0)
    let_term = Let(Tuple(), (), Tuple())
    assert loads(dumps(let_term)) == let_term
    legacy = f(v).to_tree()
    legacy["func"] = legacy.pop("function")
    legacy["args"] = legacy.pop("argument")
    assert from_tree(legacy) == f(v)


def test_strictification():
    X, Y, Z = map(Ty, "XYZ")
    F = Functor({typ: typ @ typ for typ in (X, Y, Z)}, {})
    assert F((X * Y) * Z) == (X @ X * (Y @ Y)) * (Z @ Z)
    from discopy.python import Function, Ty as PyTy
    G = Functor({X: int, Y: bool, Z: float}, {}, cod=Function)
    assert G((X * Y) * Z) == PyTy(int, bool, float) == G(X.product(Y, Z))
    packed = G(Pack(X * Y))
    assert packed.dom == packed.cod == PyTy(int, bool)
    assert packed(5, True) == (5, True)


def test_tuple():
    X, Y = map(Ty, "XY")
    x, y = Variable("x", X), Variable("y", Y)
    assert Tuple(x, y).cod == X * Y
    assert Tuple(x, Tuple(y, x)).cod == X * (Y * X)
    assert Tuple(x, y).eval() == Pack(X * Y)
    assert Tuple(x, x).eval() == Copy(X) >> Pack(X * X)
    assert Tuple().cod == Ty() and Tuple().eval() == Id(Ty())


def test_projection():
    X, Y = map(Ty, "XY")
    x, y = Variable("x", X), Variable("y", Y)
    assert Projection(Tuple(x, y), 1).eval() == Discard(X) @ Y
    f = (X >> X * Y)("f")
    assert Projection(f(x), 1).eval()\
        == f.eval() @ X >> Diagram.ev(X * Y, X) >> Unpack(X * Y)\
        >> Discard(X) @ Y
    with raises(TypeError):
        Projection(x, 0)
    with raises(IndexError):
        Projection(Tuple(x, y), 2)


def test_let():
    X, Y, Z = map(Ty, "XYZ")
    f, g = (X >> Y)("f"), (Y >> Z)("g")
    x = Variable("x", X)
    t = let(f(x), lambda y: g(y))
    assert t.freevars == [x] and t.cod == Z
    assert t.eval() == f.eval() @ X >> Diagram.ev(Y, X)\
        >> g.eval() @ Y >> Diagram.ev(Z, Y)
    assert Substitution({x: x})(t) == t

    both = let(Tuple(f(x), x), lambda y, z: Tuple(z, y))
    assert both.cod == X * Y and both.eval().dom == X

    with raises(ValueError):
        Let(f(x), (x, ), x)
    with raises(ValueError):
        Let(f(x), (Variable("y", Z), ), x)
    with raises(ValueError):
        let(f(x), lambda y, z: y)
    with raises(ValueError):
        let(f(x), lambda *ys: ys[0])
    with raises(ValueError):
        let(f(x), lambda **ys: x)


def test_let_shared():
    X = Ty("X")
    x = Variable("x", X)
    effect = (X >> Ty())("effect")
    t = let(effect(x), lambda: x)
    assert t.cod == X and t.freevars == [x]
    assert t.eval().dom == X and t.eval().cod == X


def test_let_shadowing():
    X = Ty("X")
    x, y = Variable("x", X), Variable("y", X)
    f, g2 = (X >> X)("f"), ((X * X) >> X)("g2")
    term = Tuple(g2(Tuple(x, y)), let(f(y), lambda x: Tuple(x, y)))
    renamed = Tuple(g2(Tuple(x, y)), let(f(y), lambda x_: Tuple(x_, y)))
    assert term.eval() == renamed.eval()


def test_substitution():
    X, Y = map(Ty, "XY")
    f = (X >> Y)("f")
    x, z = Variable("x", X), Variable("z", X)
    s = Substitution({x: z})
    assert s(f) == f and s(x) == z
    assert s(f(x)) == f(z)
    assert s(Tuple(x, f(x))) == Tuple(z, f(z))
    assert s(Projection(Tuple(x, x), 0)) == Projection(Tuple(z, z), 0)
    assert s(Lambda(x, f(x))) == Lambda(x, f(x))
    assert s(let(f(x), lambda y: y)) == let(f(z), lambda y: y)


def test_substitution_capture():
    X = Ty("X")
    x, y, z = (Variable(name, X) for name in "xyz")
    g = (X >> X)("g")
    t = let(g(z), lambda y: Tuple(y, x))
    assert Substitution({x: z})(t) == let(g(z), lambda y: Tuple(y, z))
    y_ = Variable("y_", X)
    assert Substitution({x: y})(t) == let(g(z), lambda y_: Tuple(y_, y))
    assert Substitution({x: y})(Lambda(y, Tuple(y, x)))\
        == Lambda(y_, Tuple(y_, y))
    captured = Substitution({x: y})(Lambda(y, g(x)))
    assert captured.alpha_eq(Lambda(z, g(y)))
    assert not captured.alpha_eq(Lambda(y, g(y)))


def test_substitution_bind_ignores_unused_replacements():
    X = Ty("X")
    x, y, z = (Variable(name, X) for name in "xyz")
    term = Lambda(y, x)
    assert Substitution({z: y})(term) == term


def test_compact_str():
    E = Ty("E")
    query, feed_forward = (E >> E)("query"), (E >> E)("feed_forward")
    x = Variable("x", E)
    t = let(query(x), lambda q: feed_forward(q))
    assert str(t) == "let(query(x), lambda q: feed_forward(q))"
    assert eval(str(t), dict(
        let=let, query=query, feed_forward=feed_forward, x=x)) == t


def test_to_term():
    X, Y = map(Ty, "XY")
    f, g = Box("f", X, Y @ Y), Box("g", Y @ Y, Y)
    diagram = Diagram.copy(X) >> f @ Diagram.discard(X) >> g
    t = diagram.to_term()
    assert str(t) == "let(f(x0), lambda x1, x2: g(Tuple(x1, x2)))"
    x0 = Variable("x0", X)
    assert eval(str(t), dict(
        let=let, Tuple=Tuple, x0=x0,
        f=(X >> Y @ Y)("f"), g=(Y.product(Y) >> Y)("g"))) == t

    assert Copy(X).to_term() == Tuple(x0, x0)
    assert Box("h", X, Y).to_term() == (X >> Y)("h")(x0)
    effect = Box("effect", X, Ty())
    assert effect.to_term() == (X >> Ty())("effect")(x0)
    assert effect.to_term().cod == Ty()


def test_to_term_freevars_order():
    X, Y = map(Ty, "XY")
    diagram = Diagram.swap(X, Y) >> Box("f", Y @ X, X)
    term = diagram.to_term()
    x0, x1 = Variable("x0", X), Variable("x1", Y)
    assert str(term) == "f(Tuple(x1, x0))"
    assert term.freevars == [x1, x0]
    assert term.eval().dom == Y @ X != diagram.dom
    assert term.eval(context=[x0, x1]).dom == diagram.dom


def test_to_term_product_wire():
    from discopy.python import Function
    X, Y, Z = map(Ty, "XYZ")
    term = Box("f", X @ Y, X).to_term()
    assert str(term.eval().to_term()) == "let(f, lambda x2: "\
        "Eval((X * Y) >> X)(Tuple(x2, Tuple(x0, x1))))"
    h, k = Box("h", X, Y * Z), Box("k", Y * Z, X)
    diagram = h >> Diagram.copy(Y * Z) >> k @ k
    term = diagram.to_term()
    assert str(term) == "let(h(x0), lambda x4, x5: let(k(Tuple(x4, x5)), "\
        "lambda x2: let(k(Tuple(x4, x5)), lambda x3: Tuple(x2, x3))))"
    F = Functor({X: int, Y: int, Z: int}, {
        h: Function(lambda n: (n, n + 1), (int,), (int, int)),
        k: Function(lambda a, b: a * b, (int, int), (int,))}, cod=Function)
    constant_h, constant_k, _ = term.constants
    G = Functor({X: int, Y: int, Z: int}, {
        constant_h: Function(
            lambda: lambda n: (n, n + 1), (),
            Function.exp((int, int), (int,))),
        constant_k: Function(
            lambda: lambda a, b: a * b, (),
            Function.exp((int,), (int, int)))}, cod=Function)
    assert F(diagram)(3) == G(term)(3) == (12, 12)
    assert str((Unpack(X * Y) >> Box("g", X @ Y, Z)).to_term())\
        == "let(x0, lambda x1, x2: g(Tuple(x1, x2)))"


def test_to_term_round_trip():
    from discopy.python import Function
    X, Y = map(Ty, "XY")
    f, g = Box("f", X, Y @ Y), Box("g", Y @ Y, Y)
    diagram = Diagram.copy(X) >> f @ Diagram.discard(X) >> g
    term = diagram.to_term()
    F = Functor({X: int, Y: int}, {
        f: Function(lambda n: (n, n + 1), (int,), (int, int)),
        g: Function(lambda a, b: a * b, (int, int), (int,))}, cod=Function)
    constant_f, constant_g = term.constants
    G = Functor({X: int, Y: int}, {
        constant_f: Function(
            lambda: lambda n: (n, n + 1), (),
            Function.exp((int, int), (int,))),
        constant_g: Function(
            lambda: lambda a, b: a * b, (),
            Function.exp((int,), (int, int)))}, cod=Function)
    assert F(diagram)(3) == G(term)(3) == 12


def test_python_let():
    from discopy.python import Function
    X = Ty("X")
    f, g = (X >> X)("f"), (X.product(X) >> X)("g")
    v = Variable("v", X)
    t = let(Tuple(f(v), f(v)), lambda a, b: g(Tuple(a, b)))
    F = Functor({X: int}, {
        f: Function(lambda: lambda n: n + 1, (), Function.exp((int,), (int,))),
        g: Function(lambda: lambda a, b: a * b, (),
                    Function.exp((int,), (int, int)))}, cod=Function)
    assert F(t)(3) == 16
def test_unitype_hash():
    exp = Exp(U, U)
    assert Unitype() == exp and hash(Unitype()) == hash(exp)
    ob_map = {Unitype(): "unitype"}
    assert ob_map[exp] == "unitype"


def test_unitype_tree():
    from discopy.utils import from_tree
    assert from_tree(U.to_tree()) == U
    X = Ty("X")
    assert from_tree((X >> U @ X).to_tree()) == X >> U @ X


def test_str():
    X, Y = map(Ty, "XY")
    f = X(lambda x: (X >> Y)(lambda y: y(x)))
    assert str(f) == "X(lambda x: (X >> Y)(lambda y: y(x)))"


def test_python_Functor():
    X, Y, Z = map(Ty, "XYZ")
    f, g = Box("f", Y, X >> Z), Box("g", X @ Y, Z)

    from discopy.python import Function
    F = Functor(
        ob_map={X: complex, Y: bool, Z: float},
        ar_map={f: lambda y: lambda x: abs(x) ** 2 if y else 0,
            g: lambda x, y: abs(x + 1j if y else -1j)},
        cod=Function)

    assert F(f.uncurry().curry())(True)(1j) == F(f)(True)(1j)
    assert F(g.curry().uncurry())(1j, True) == F(g)(1j, True)


def test_church_addition():
    X = Ty("X")
    zero, one, two, three = [church(n, X) for n in range(4)]
    N, I = two.cod, X >> X
    add = N(lambda m: N(lambda n: I(lambda f: X(lambda x: m(f)(n(f)(x))))))
    assert add(one)(two).normal_form() == three
    assert add(zero)(two).normal_form() == two == add(two)(zero).normal_form()


def test_church_multiplication():
    X = Ty("X")
    zero, two, three = church(0, X), church(2, X), church(3, X)
    N, I = two.cod, X >> X
    mul = N(lambda m: N(lambda n: I(lambda f: m(n(f)))))
    assert mul(two)(three).normal_form() == church(6, X)
    assert mul(two)(zero).normal_form() == zero


def test_church_exponentiation():
    assert U == U >> U and U.base == U == U.exponent
    two, three = church(2, U), church(3, U)
    N = two.cod
    assert N == U
    exp = N(lambda m: N(lambda n: (U >> U)(lambda f: n(m)(f))))
    assert exp(two)(three).normal_form() == church(8, U)
    assert exp(three)(two).normal_form() == church(9, U)


def test_untyped_terms_evaluate_draw_and_map():
    two, F = church(2, U), Functor.id(Diagram)
    assert F(U) == U
    assert F(two.eval()) == two.eval()
    assert len(two.eval().to_drawing().cod) == 1


def test_normal_form_idempotent():
    two, three = church(2, U), church(3, U)
    exp = two.cod(lambda m: two.cod(lambda n: n(m)))
    result = exp(two)(three).normal_form()
    assert result == result.normal_form()
    x, y = Variable("x", U), Variable("x_", U)
    body = y
    for _ in range(8):
        body = x(body)
    assert result == Lambda(x, Lambda(y, body))


def test_reduce_budget():
    X = Ty("X")
    h = Variable("h", X >> (X >> X))
    c, d = Variable("c", X), Variable("d", X)
    identity = X(lambda x: x)
    term = h(identity(c))(identity(d))
    scope = (h, c, d)

    tree0 = term.reduce(budget=0)
    assert (tree0.head_cod, tree0.variables, tree0.head) == (X, scope, 0)
    assert tree0.spine == (identity(c), identity(d))
    with raises(ValueError):
        tree0[0]
    with raises(ValueError):
        tree0[1]
    with raises(ValueError):
        tree0.to_term()

    tree_negative = term.reduce(budget=-1)
    assert (tree_negative.head_cod, tree_negative.variables,
            tree_negative.head) == (X, scope, 0)
    with raises(ValueError):
        tree_negative[0]

    tree1 = term.reduce(budget=1)
    assert tree1[0].to_term(len(scope)) == c
    with raises(ValueError):
        tree1[1]
    with raises(ValueError):
        tree1.to_term()

    tree = term.reduce()
    assert tree[0].to_term(len(scope)) == c
    assert tree[1].to_term(len(scope)) == d
    assert tree.to_term(len(scope)) == h(c)(d)

    with raises(ValueError):
        term.normal_form(budget=1)
    assert term.normal_form(budget=2) == h(c)(d) == term.normal_form()


def test_reduce_strategy():
    X = Ty("X")
    h = Variable("h", X >> (X >> X))
    c, d = Variable("c", X), Variable("d", X)
    term = h(X(lambda x: x)(c))(X(lambda x: x)(d))
    scope = (h, c, d)

    tree = term.reduce(budget=1, strategy=RightmostFirst)
    assert tree.strategy.order(tree.spine) == (1, 0)
    with raises(ValueError):
        tree.to_term()
    assert tree[1].to_term(len(scope)) == d
    with raises(ValueError):
        tree[0]

    with raises(NotImplementedError):
        Strategy().order((c, ))
    e, g = Constant("e", X), Constant("g", X >> X)
    assert e.reduce().to_term() == e == e.normal_form()
    lam = Ty()(lambda: X(lambda x: g(x)))
    tagged = Constant("t", X, data=[1])
    assert lam.reduce().to_term() == lam and lam.reduce().cod() == lam.cod
    assert g(tagged).normal_form() == g(tagged)
    assert X(lambda x: g(x))(e).normal_form() == g(e)
    assert g(X(lambda x: x)(c)).normal_form() == g(c)


def test_normal_form_constants():
    from discopy.python import Function
    X = Ty("X")
    f, a = Constant("f", X >> (X >> X)), Constant("a", X)
    c, twice = Variable("c", X), (X >> X)(lambda g: X(lambda x: g(g(x))))
    shadow = Constant("x", X)
    terms = [
        f(a)(c),
        X(lambda x: f(x)(a))(c),
        twice(f(a))(X(lambda x: x)(c)),
        (X >> X)(lambda g: g(shadow))(X(lambda x: f(x)(shadow))),
        X(lambda y: twice(f(y)))(a)]
    expected = [
        f(a)(c), f(c)(a), f(a)(f(a)(c)), f(shadow)(shadow),
        Ty()(lambda: X(lambda x: f(a)(f(a)(x))))]
    F = Functor({X: int}, {
        f: Function(lambda: lambda m: lambda n: 2 * m - n, (),
                    Function.exp(Function.exp((int, ), (int, )), (int, ))),
        a: Function(lambda: 3, (), (int, )),
        shadow: Function(lambda: 5, (), (int, ))}, cod=Function)
    for term, normal in zip(terms, expected):
        assert term.normal_form() == normal == normal.normal_form()
        values = [t.eval(F, context=[c])(7) for t in (term, normal)]
        values = [v(1) if callable(v) else v for v in values]
        assert values[0] == values[1]


def test_bohm_tree_cod():
    X = Ty("X")
    two = church(2, X)
    tree = two.reduce()
    assert tree.cod() == two.cod
    assert tree.to_term() == two


def test_bohm_tree_validation_and_equality():
    X, Y = map(Ty, "XY")
    x, y = Variable("x", X), Variable("y", Y)
    term = (X >> X)(lambda f: X(lambda x: f(x)))
    assert term.reduce() == term.reduce(budget=10)

    with raises(AxiomError):
        BohmTree(X, (x, ), 1, Strategy(), ())
    with raises(AxiomError):
        BohmTree(X, (x, ), 0, Strategy(), (x, ))
    with raises(AxiomError):
        BohmTree(X, (Variable("f", X >> X), ), 0, Strategy(), (y, ))
    with raises(AxiomError):
        BohmTree(Y, (x, ), 0, Strategy(), ())


def test_substitution_under_binder():
    X = Ty("X")
    c, g, x = Constant("c", X), Variable("g", X >> X), Variable("x", X)
    assert Substitution({x: c})(g(x)) == g(c)
    assert Substitution({x: c})(g(c)) == g(c)
    h = Variable("h", X >> (X >> (X >> X)))
    f, y = Variable("f", X >> X), Variable("y", X)
    z, y_ = Variable("z", X), Variable("y_", X)
    term = X(lambda y: f(y))
    assert Substitution({f: h(y)(z)})(term)\
        == Kappa(y_, h(y)(z)(y_))


def test_Application_without_freevars():
    """ A closed application of constants has an empty domain, see #542. """
    X, Y = map(Ty, "XY")
    f, x = (X >> Y)("f"), X("x")
    assert f(x).freevars == [] and f(x).dom == Ty() and f(x).cod == Y
    assert f(x).eval() == f.eval() @ x.eval() >> Diagram.ev(Y, X)


def test_Application_freevars_order():
    """ Free variables keep first-occurrence order rather than going through a
    set, whose iteration order depends on hashing, see #543. """
    A, B, C, W, Z = map(Ty, "ABCWZ")
    f, F = (A >> (B >> (C >> W)))("f"), (W >> (A >> Z))("F")
    body = F(f(A("a"))(B("b"))(C("c")))(A("a"))
    assert body.freevars == [] and body.dom == Ty()

    t = Ty()(lambda: A(lambda a: B(lambda b: C(
        lambda c: F(f(a)(b)(c))(a)))))
    inside = t.body.body.body
    assert [x.name for x in inside.freevars] == ["a", "b", "c"]
    assert inside.dom == A @ B @ C
    assert t.cod == A >> (B >> (C >> Z))


def test_Abstraction_of_unused_variable():
    """ Abstracting a variable absent from the body discards it, see #541. """
    X, Y = map(Ty, "XY")
    h = (X >> Y)("h")
    t = Ty()(lambda: X(lambda x: h))
    assert t.freevars == [] and t.cod == X >> (X >> Y)
    curry, = t.eval().boxes
    assert curry.arg == Discard(X) >> h.eval()


def test_Abstraction_eval_preserves_dom_and_cod():
    """ Nested abstractions used to curry the wrong wire, see #544. """
    A, B, C, Z = map(Ty, "ABCZ")
    g, h = (A >> (B >> Z))("g"), (A >> (B >> (C >> Z)))("h")
    gg = (A >> (A >> Z))("gg")
    for t in [A(lambda a: g(a)),
              A(lambda a: B(lambda b: g(a)(b))),
              A(lambda a: B(lambda b: C(lambda c: h(a)(b)(c)))),
              A(lambda a: g),
              A(lambda a: gg(a)(a))]:
        assert (t.dom, t.cod) == (t.eval().dom, t.eval().cod)


def test_Abstraction_eval_curries_the_right_wire():
    """
    Binders of the same type have the same `dom` and `cod` whichever wire
    is curried, so only the diagram tells them apart, see #544.
    """
    A, Z = map(Ty, "AZ")
    g = (A >> (A >> Z))("g")
    swapped, straight = (A(lambda a: A(lambda b: g(a)(b))),
                         A(lambda a: A(lambda b: g(b)(a))))
    assert (swapped.dom, swapped.cod) == (straight.dom, straight.cod)
    assert swapped.eval() != straight.eval()


def test_nonlinear_eval():
    """ A repeated variable is copied, an unused one is discarded. """
    X, Y = map(Ty, "XY")
    g = (X >> (X >> Y))("g")
    copied, = Ty()(lambda: X(lambda x: g(x)(x))).eval().boxes
    assert not copied.arg.is_linear
    assert any(isinstance(box, Copy) for box in copied.arg.boxes)

    discarded, = Ty()(lambda: Y(lambda y: X(lambda x: g(x)(x)))).eval().boxes
    assert any(isinstance(box, Discard) for box in discarded.arg.boxes)


def test_is_linear():
    """ Bubbles, sums and terms are linear when their insides are. """
    X, Y = map(Ty, "XY")
    f, nonlinear = Box("f", X, Y), Copy(X) >> Box("g", X @ X, X)
    assert f.curry().is_linear and (f + f).is_linear
    assert not nonlinear.is_linear
    assert not nonlinear.curry().is_linear
    assert not (nonlinear + nonlinear).is_linear

    g, a = (X >> (X >> Y))("g"), X("a")
    assert g(a)(a).is_linear and X(lambda v: g(v)(a)).is_linear
    for term in [X(lambda v: g(v)(v)), X(lambda v: g(a)(a))]:
        assert not term.is_linear and not term.eval().is_linear


def test_eval_in_context():
    """
    A term evaluated in a context discards the variables it does not use
    and permutes the others, so that the diagram has the context as domain.
    """
    X, Y = map(Ty, "XY")
    x, y, f = Variable("x", X), Variable("y", Y), (X >> (Y >> Y))("f")
    assert x.eval(context=[y, x]) == Diagram.swap(Y, X) >> X @ Discard(Y)
    assert f.eval(context=[y]) == Discard(Y) >> f.eval()
    assert f(x)(y).eval(context=[y, x]) == Diagram.swap(Y, X)\
        >> f(x)(y).eval()
    for context in ([x, y], [y, x], [x, y, Variable("z", X)]):
        diagram = f(x)(y).eval(context=context)
        assert diagram.dom == Ty().tensor(*[v.cod for v in context])
        assert diagram.cod == Y


def test_discard():
    """ A discard in a closed diagram is a Discard, not a Copy with n=0. """
    X = Ty("X")
    assert Diagram.discard(X) == Copy(X, 0) == Discard(X)
    assert isinstance(Diagram.discard(X), Discard)
    from discopy import cat, closed  # noqa: F401  (used by eval)
    assert eval(repr(Discard(X))) == Discard(X)
    assert Diagram.discard(X @ X) == Discard(X) @ Discard(X)


def test_abstraction_eval_context():
    """
    Both branches of `Lambda.eval` curry on the right, so an
    abstraction applied to an argument sharing a free variable evaluates
    to a diagram with the type of the term (regression test for #562).
    """
    X, Y = map(Ty, "XY")
    x, f = Variable("x", X), Variable("f", X >> Y)
    g = Constant("g", X >> (X >> Y))
    t = Lambda(x, Lambda(f, f(x))(g(x)))
    assert t.eval().dom == t.dom and t.eval().cod == t.cod

    from discopy.python import Function
    F = Functor(ob_map={X: int, Y: str}, ar_map={}, cod=Function)
    F.ar_map[g.box] = Function(
        lambda: lambda n: lambda m: f"{n}|{m}", (), F(g.cod))
    assert F(t)()(7) == "7|7"


def test_abstraction_eval_left():
    """ A left abstraction evaluates as its right counterpart WLOG. """
    X, Y = map(Ty, "XY")
    x, f = Variable("x", X), Variable("f", X >> Y)
    assert Lambda(x, f(x), left=True).eval()\
        == Lambda(x, f(x)).eval()


def test_draw_copy_and_swap():
    """
    `closed.copydiscard.Diagram.to_drawing` routes through
    `closed.copydiscard.Functor` to get `Curry` and `Eval` right, which used to
    drag in the copydiscard, symmetric and balanced branches calling `copy`,
    `merge`, `swap`, `braid` and `twist` on a `string.Diagram` that has none of them,
    see issues #491 and #548.

    Falling through draws them the way copydiscard and symmetric diagrams are
    drawn today, so the closed drawing is the *same* drawing, not merely
    one that does not raise.
    """
    from discopy import copydiscard, symmetric
    X, mx, sx = Ty("X"), copydiscard.Ty("X"), symmetric.Ty("X")

    assert (Copy(X) >> Box("f", X @ X, X)).to_drawing()\
        == (copydiscard.Copy(mx) >> copydiscard.Box("f", mx @ mx, mx)).to_drawing()
    assert (Swap(X, X) >> Box("g", X @ X, X)).to_drawing()\
        == (symmetric.Swap(sx, sx)
            >> symmetric.Box("g", sx @ sx, sx)).to_drawing()
    assert (Copy(X) >> Swap(X, X) >> Box("h", X @ X, X)).to_drawing()\
        == (copydiscard.Copy(mx) >> copydiscard.Swap(mx, mx)
            >> copydiscard.Box("h", mx @ mx, mx)).to_drawing()
    assert Diagram.discard(X).to_drawing()\
        == copydiscard.Diagram.discard(mx).to_drawing()

    # A non-linear term evaluates to such a diagram, so it draws too.
    X = Ty("X")
    assert X(lambda x: (X >> X)(lambda f: f(x))).eval().to_drawing()


def test_alpha_eq_nonlinear():
    X, Y = map(Ty, "XY")
    f = (X >> (X >> Y))("f")
    assert X(lambda x: X(lambda x: x)).alpha_eq(X(lambda x: X(lambda y: y)))
    assert not X(lambda x: X(lambda x: x)).alpha_eq(X(lambda x: X(lambda y: x)))
    assert X(lambda x: f(x)(x)).alpha_eq(X(lambda y: f(y)(y)))
    assert not X(lambda x: X(lambda y: f(x)(y))).alpha_eq(
        X(lambda x: X(lambda y: f(y)(x))))
    assert X(lambda x: X(lambda y: y)).alpha_eq(X(lambda z: X(lambda y: y)))
    assert not X(lambda x: X(lambda y: f(x)(y))).alpha_eq(
        X(lambda x: X(lambda y: f(x)(x))))


def test_alpha_eq_tells_free_from_bound():
    X, Y = map(Ty, "XY")
    f, x0 = (X >> Y)("f"), Variable("x0", X)
    assert not X(lambda x0: f(x0)).alpha_eq(X(lambda y: f(x0)))
    assert X(lambda x0: f(x0)).alpha_eq(X(lambda y: f(y)))


def test_alpha_eq_compound():
    X, Y = map(Ty, "XY")
    f, g = (X >> Y)("f"), (X >> (Y * Y))("g")
    x, y, z = Variable("x", X), Variable("y", Y), Variable("z", Y)
    assert Tuple(x, f(x)).alpha_eq(Tuple(x, f(x)))
    assert not Tuple(x, f(x)).alpha_eq(Tuple(f(x), x), Tuple(x))
    assert Projection(Tuple(x, f(x)), 1).alpha_eq(
        Projection(Tuple(x, f(x)), 1))
    assert not Projection(Tuple(x, f(x)), 1).alpha_eq(
        Projection(Tuple(x, f(x)), 0))
    assert Let(f(x), (y, ), Tuple(y, y)).alpha_eq(
        Let(f(x), (z, ), Tuple(z, z)))
    assert not Let(f(x), (y, ), Tuple(y, y)).alpha_eq(
        Let(f(x), (z, ), Tuple(z, y)))
    assert not Let(f(x), (y, ), y).alpha_eq(
        Let(f(Variable("w", X)), (y, ), y))
    assert X(lambda x: let(f(x), lambda y: y)).alpha_eq(
        X(lambda z: let(f(z), lambda w: w)))
    assert Let(g(x), (y, z), Tuple(y, z)).alpha_eq(
        Let(g(x), (z, y), Tuple(z, y)))
    assert not Let(g(x), (y, z), Tuple(y, z)).alpha_eq(
        Let(g(x), (y, z), Tuple(z, y)))
    scopes = [{y: 0}, {}]
    assert Let(f(x), (y, ), y).alpha_eq_under(
        scopes, [Let(f(x), (z, ), z)], 1)
    assert scopes == [{y: 0}, {}]


def test_equality_reads_the_types_of_constants():
    A, B = map(Ty, "AB")
    first, second = (A << B)("c0")(B("c1")), (A << A)("c0")(A("c1"))
    assert str(first) == str(second) and first != second
    assert not first.alpha_eq(second)
    assert A(lambda x: first) != A(lambda x: second)
    shape, other = (A, [2, 1], [A, B]), [2]
    assert TermBase.alpha_completeness(
        closed.monoidal.Canonical[TermBase].build(shape, other, ("x", "x")))


def test_Sampler_nonlinear():
    X, Y = map(Ty, "XY")
    x0, x1 = Variable("x0", X), Variable("x1", X)
    sampler = Sampler(TermBase, iter([]), [X], "x", linear=False)
    assert [leaf() for leaf in sampler.leaves(X, (x0, x1), True)][2:] == [x0, x1]
    assert len(sampler.leaves(Y, (x0, x1), False)) == 1
    constraints = Constraints((x0, ), (x1, ))
    assert sampler.splits(constraints) == [(constraints, constraints)]
    choices = [4, 2, 0, 2, 0, 0, 2, 2]
    term = TermBase.generate(Y << X, choices, [X], "x")
    assert term.alpha_eq(TermBase.generate(Y << X, choices, [X], "y"))
    assert str(term) == "Ty()(lambda: X(lambda x0: c0(x0)(x0)))"


def test_from_biclosed():
    BX, BY = closed.monoidal.Ty("X"), closed.monoidal.Ty("Y")
    X, Y = map(Ty, "XY")
    assert Ty.from_biclosed(BX << BY) == Ty.from_biclosed(BY >> BX) == Y >> X
    assert Ty.from_biclosed(BX @ (BX >> BY)) == X @ (X >> Y)

    g, a, h = (BY << BX)("g"), BX("a"), (BX >> BY)("h")
    assert TermBase.from_biclosed(g(a))\
        == Constant("g", X >> Y)(Constant("a", X))
    assert TermBase.from_biclosed(a(h, left=True))\
        == Constant("h", X >> Y)(Constant("a", X))
    assert TermBase.from_biclosed(BX(lambda v: g(v)))\
        == X(lambda v: Constant("g", X >> Y)(v))


def test_from_biclosed_keeps_the_data_of_constants():
    BX, BY, X, Y = closed.monoidal.Ty("X"), closed.monoidal.Ty("Y"), Ty("X"), Ty("Y")
    g1, g2 = (closed.monoidal.Constant("g", BY << BX, data=d) for d in (1, 2))
    a = BX("a")
    closed_term = TermBase.from_biclosed
    assert closed_term(g1(a)) != closed_term(g2(a))
    assert closed_term(g1(a)) == Constant("g", X >> Y, data=1)(X("a"))


def test_Substitution():
    X, Y = map(Ty, "XY")
    f, a = (X >> Y)("f"), X("a")
    v, w = Variable("v", X), Variable("w", X)
    sub = Substitution({v: a})
    assert sub(f) == f
    assert sub(v) == a and sub(w) == w
    assert sub(f(v)) == f(a)
    assert sub(Lambda(v, f(v))) == Lambda(v, f(v))
    assert sub(Lambda(w, f(v))) == Lambda(w, f(a))
    with raises(TypeError):
        Substitution({a: v})
    with raises(ValueError):
        Substitution({v: Y("b")})


def test_discard_and_nonlinear_eval():
    X, Y = map(Ty, "XY")
    assert Diagram.discard(X) == Copy(X, 0) == Discard(X)
    assert not Copy(X).is_linear

    g = (X >> (X >> Y))("g")
    shared_abstraction = Ty()(lambda: X(lambda v: X(lambda w: g(w)(v))(v)))
    diagram = shared_abstraction.eval()
    assert diagram.dom == Ty() and diagram.cod == X >> Y


def test_eval_with_context_and_composite_binders():
    X, Y, Z = map(Ty, "XYZ")
    x, y = Variable("x", X), Variable("y", Y)
    g, h = (Y >> X)("g"), (Y >> (X >> Z))("h")

    for left in [False, True]:
        abstraction = Lambda(x, h(y)(x), left=left)
        argument = g(y)
        application = argument(abstraction, left=True)\
            if left else abstraction(argument)
        assert application.overlap
        assert (application.eval().dom, application.eval().cod)\
            == (application.dom, application.cod)

    XY, var = X @ Y, Variable("var", X @ Y)
    for term in [
            Lambda(var, (XY >> Z)("f")(var)),
            Lambda(var, Z("z"))]:
        assert (term.eval().dom, term.eval().cod) == (term.dom, term.cod)

    nested = X(lambda x: (X >> Z)(lambda f: f(x)))
    diagram, drawing = nested.eval(), nested.eval().to_drawing()
    assert (drawing.dom, drawing.cod)\
        == (diagram.dom.to_drawing(), diagram.cod.to_drawing())


def test_Application_context_order_is_stable():
    X, Y, Z, A, B = map(Ty, "XYZAB")
    x, y, z = Variable("x", X), Variable("y", Y), Variable("z", Z)
    func = (X >> (Y >> (A >> B)))("f")(x)(y)
    args = (Y >> (Z >> A))("a")(y)(z)
    term = func(args)

    assert term.overlap
    assert term.freevars == [x, y, z]
    assert term.dom == X @ Y @ Z
    assert (term.eval().dom, term.eval().cod) == (term.dom, term.cod)


def test_compose():
    """ Terms of function types compose, the first one applied first. """
    X, Y, Z = map(Ty, "XYZ")
    t, u, v = (X >> Y)("t"), (Y >> Z)("u"), (Z >> X)("v")
    assert t.compose() == t
    assert t.compose(u) == Ty()(lambda: X(lambda x: u(t(x))))
    assert t.compose(u, v) == Ty()(lambda: X(lambda x: v(u(t(x)))))
    free = Variable("x", X >> Y)
    assert free.compose(u, v).freevars == [free]
    for left, right in [(u, t), (X("a"), t)]:
        with raises(AxiomError):
            left.compose(right)
    with raises(AxiomError):
        t >> u
    with raises(AxiomError):
        t.compose(u, t)


def test_compound_name_is_lazy():
    X = Ty("X")
    x, y = Variable("x", X), Variable("y", X)
    f = (X >> X)("f")
    term = Let(f(x), (y, ), Tuple(y, Projection(Tuple(x, y), 0)))
    assert "name" not in vars(term) and "name" not in vars(term.body)
    assert str(term)\
        == "let(f(x), lambda y: Tuple(y, Projection(Tuple(x, y), 0)))"
    assert Tuple(x, y) == Tuple(x, y) != Tuple(y, x)
    assert hash(Tuple(x, y)) == hash(Tuple(x, y))


def test_ev_at_the_unit():
    X = Ty("X")
    assert Diagram.ev(X, Ty()) == Id(X) and Ty() >> X == X ** Ty() == X


def test_Eval_defaults_left():
    X, Y = map(Ty, "XY")
    assert Eval(X >> Y) == Diagram.ev(Y, X) == Eval(X >> Y, left=True)
    assert Eval(X >> Y).dom == (X >> Y) @ X


def test_Bubble_is_linear_and_has_no_term():
    X = Ty("X")
    f, g = Box("f", X, X), Box("g", X, X)
    assert f.bubble().is_linear and Diagram.copy(X).bubble(cod=X).is_linear
    with raises(AxiomError):
        (f.bubble() >> g).to_term()


def test_beta_redex_into_tensor():
    """ Regression for rel-int/discopy-next#676: β-equal terms, same tensor. """
    import numpy as np
    from discopy import tensor
    N, S = map(Ty, "NS")
    f, g, x = Variable("f", S << N), Variable("g", (S << N) << (S << N)), \
        Variable("x", N)
    F = Functor(ob_map={N: tensor.Dim(2), S: tensor.Dim(3)}, ar_map={},
                cod=tensor.Diagram)
    rng = np.random.default_rng(0)
    for redex, reduct in [((S << N)(lambda h: g(h)(x))(f), g(f)(x)),
                          (N(lambda y: f(y))(x), f(x))]:
        context = reduct.freevars
        states = tensor.Diagram.id(tensor.Dim(1)).tensor(*(
            tensor.Box(v.name, tensor.Dim(1), F(v.cod),
                       rng.random(F(v.cod).inside)) for v in context))
        assert np.allclose((states >> redex.eval(F, context)).eval().array,
                           (states >> reduct.eval(F, context)).eval().array)


def test_kappa_reduce_and_normal_form():
    X, Y = Ty("X"), Ty("Y")
    k = X(lambda x: x)
    tree = k.reduce()
    assert tree.is_kappa
    assert tree.cod() == X == k.cod
    assert tree.to_term() == k
    assert tree.to_term().eval() == Id(X)
    assert tree == eval(repr(tree))
    assert k.normal_form() == k

    h = (X >> X)(lambda f: X(lambda x: f(x)))
    assert h.reduce().to_term() == h and h.reduce().cod() == h.cod
    assert h.reduce().to_term().eval() == h.eval()

    f = (X >> Y)("f")
    redex = X(lambda x: X(lambda y: f(y))(x))
    assert redex.reduce().to_term() == X(lambda x: f(x)) == redex.normal_form()
    assert redex.reduce().cod() == Y

    y = Variable("y", X)
    g = (X >> (X >> Y))("g")
    open_k = X(lambda x: g(y)(x))
    open_tree = open_k.reduce()
    assert open_tree.cod(len(open_k.freevars)) == Y
    assert open_tree.to_term(len(open_k.freevars)) == open_k
    assert open_k.normal_form() == open_k
    assert open_tree.cod() == X >> Y
    assert open_tree.to_term() == y.cod.Lambda(y, open_k)

    lam = Ty()(lambda: X(lambda x: x))
    assert not lam.reduce().is_kappa
    assert lam.reduce().to_term() == lam and lam.reduce().cod() == X >> X
    assert lam.reduce().to_term().eval() == Id(X).curry()


def test_compound_normal_form():
    X, Y = Ty("X"), Ty("Y")
    x, y = Variable("x", X), Variable("y", Y)
    f = (X >> Y)("f")
    h = ((X * X) >> X)("h")

    assert X(lambda x: Tuple(x, x)).normal_form() == X(lambda x: Tuple(x, x))
    assert X(lambda x: Tuple(X(lambda z: z)(x), x)).normal_form()\
        == X(lambda x: Tuple(x, x))
    assert Ty()(lambda: X(lambda x: Tuple(x, x))).normal_form()\
        == Ty()(lambda: X(lambda x: Tuple(x, x)))
    assert Tuple().normal_form() == Tuple()
    assert X(lambda x: Tuple(x, x))(X("a")).normal_form()\
        == Tuple(X("a"), X("a"))
    assert Projection(Tuple(X(lambda z: z)(x), y), 0).normal_form()\
        == Projection(Tuple(x, y), 0)
    assert Let(
        Y(lambda z: z)(f(x)), (y, ), Tuple(Y(lambda w: w)(y), y)
    ).normal_form() == Let(f(x), (y, ), Tuple(y, y))
    assert h(Tuple(X(lambda z: z)(x), x)).normal_form() == h(Tuple(x, x))

    with raises(ValueError):
        X(lambda x: Tuple(X(lambda z: z)(x), x)).normal_form(budget=0)
    assert X(lambda x: Tuple(X(lambda z: z)(x), x)).normal_form(budget=1)\
        == X(lambda x: Tuple(x, x))
    assert X(lambda x: Tuple(X(lambda z: z)(x), x)).normal_form(
        strategy=RightmostFirst) == X(lambda x: Tuple(x, x))


def test_to_term_keeps_the_data_and_dagger_of_a_box():
    """ They were dropped, so that three boxes read as one term. """
    X = Ty("X")
    f = Box("f", X, X, data=42)
    terms = [box.to_term() for box in (f, f[::-1], Box("f", X, X))]
    assert len({repr(term) for term in terms}) == 3
    for box, term in zip((f, f[::-1]), terms):
        assert term.function.box.data == 42
        assert term.function.box.is_dagger == box.is_dagger
        assert loads(dumps(term)) == term
        assert eval(repr(term), {"closed": closed}) == term
        image = Functor({X: Ty("Y")}, {})(term).function.box
        assert (image.data, image.is_dagger) == (42, box.is_dagger)


def test_to_term_at_the_feedback_and_traced_levels():
    from discopy.feedback.closed import copydiscard as feedback
    from discopy.traced.closed import copydiscard as traced
    for mod in (feedback, traced):
        X, Y = mod.Ty("X"), mod.Ty("Y")
        assert str(mod.Box("f", X, Y).to_term()) == "f(x0)"
        assert mod.Diagram.id(X).to_term().eval() == mod.Diagram.id(X)
        pack = mod.Pack(X * Y)
        assert pack.to_term().eval() == pack
