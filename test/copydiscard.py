from __future__ import annotations
import warnings
from inspect import Parameter, signature

from pytest import importorskip, raises, warns

from discopy.copydiscard import *
from discopy import *
from discopy.utils import AxiomError


def test_Discard_has_no_copies():
    X = Ty("X")
    assert Copy(X, 0) == Discard(X) == Discard(X, 0)
    with raises(ValueError):
        Discard(X, 2)
    for box in (Copy, Discard):
        with raises(ValueError):
            box(X, -1)


def test_spider_factory():
    X = Ty("X")
    assert Diagram.Spider(1, 3, X) == Copy(X, 3)
    for n_legs_in, n_legs_out, phase in [(2, 2, None), (2, 1, None), (1, 2, .5)]:
        with raises(ValueError, match="only spiders of copydiscard.Diagram"):
            Diagram.Spider(n_legs_in, n_legs_out, X, phase)


def test_Copy_dagger():
    """ A copy-discard category is not a dagger category, see #94 on next. """
    X = Ty("X")
    for box in (Copy(X), Copy(X, 3), Discard(X)):
        with raises(AxiomError, match="not a dagger category"):
            box.dagger()


def test_deprecated_markov():
    from discopy.closed import markov as closed_markov
    with warns(DeprecationWarning, match="closed.copydiscard.Diagram"):
        assert closed_markov.Diagram is closed.copydiscard.Diagram
    assert not hasattr(Diagram, "merge")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        hypergraph.Diagram.merge(hypergraph.Ty("X"))


def test_Discard():
    assert isinstance(Discard(Ty("X")), Discard)
    assert isinstance(Copy(Ty("X"), n=0), Discard)
    X = Ty("X")
    assert str(Copy(X, 0)) == "Discard(X)" == str(Diagram.discard(X))
    assert eval(str(Discard(X))) == Copy(X, 0)


def test_equations():
    """ The laws of an abelian group in a copy-discard category, in the integers. """
    X = Ty("X")
    copy, discard = Copy(X), Copy(X, 0)
    add, minus, zero = Box("+", X @ X, X), Box("-", X, X), Box("0", Ty(), X)
    F = Functor({X: int}, {
        add: lambda a, b: a + b, minus: lambda a: -a, zero: lambda: 0},
        cod=python.Function)

    for sides in [
            (add >> copy, copy @ copy >> X @ Swap(X, X) @ X >> add @ add),
            (add >> discard, discard @ discard),
            (zero >> discard, Diagram.id(Ty())),
            (copy >> minus @ X >> add, discard >> zero,
             copy >> X @ minus >> add),
            (X @ zero >> X @ copy >> add @ X >> discard @ X,
             X @ zero @ zero >> discard @ discard @ X,
             discard >> zero)]:
        for xs in [(3, 5), (-2, 7)]:
            xs = xs[:len(sides[0].dom)]
            assert len({F(side)(*xs) for side in sides}) == 1


def test_neural_network():
    X = Ty("X")
    add = lambda n: Box("$+$", X ** n, X)
    ReLU = Box("$\\sigma$", X, X)
    weights = [Box("w{}".format(i), X, X) for i in range(4)]
    bias = Box("b", Ty(), X)

    network = Diagram.copy(X @ X, 2)\
    >> Diagram.tensor(*weights) @ bias >> add(5) >> ReLU

    F = Functor(ob_map={X: int}, ar_map={
            add(5): lambda *xs: sum(xs),
            ReLU: lambda x: max(0, x),
            bias: lambda: -1, **{
                weight: lambda x, w=w: x * w
                for weight, w in zip(weights, range(4))}},
        cod=python.Function)

    assert F(network)(42, 43) == max(0, sum([42 * 0, 43 * 1, 42 * 2, 43 * 3, -1]))


def test_Permutation():
    X, Y, Z = map(Ty, "XYZ")
    assert Diagram.Permutation is Permutation
    perm = Permutation(X @ Y @ Z, [2, 0, 1])
    assert isinstance(perm, Box) and perm.cod == Z @ X @ Y
    assert Equation(perm >> perm.dagger(), Id(X @ Y @ Z))
    assert isinstance(perm.inside[0], Layer)
    assert Box("f", X, Y).inside[0].boxes_or_types == (Box("f", X, Y), )
    assert type(perm.inside[0].boxes[0]) is Permutation
    assert Permutation(X @ Y, [1, 0]) == Swap(X, Y)
    assert issubclass(Swap, Permutation)
    assert Equation(perm, perm.to_swaps())


def test_copy_serialisation():
    from discopy.utils import dumps, loads
    X = Ty("X")
    for box in (Copy(X), Copy(X, 3), Discard(X)):
        assert loads(dumps(box)) == box
    assert loads(dumps(Copy(X) >> Discard(X) @ X)) == Copy(X) >> Discard(X) @ X
    assert repr(Copy(X, 3)) == "copydiscard.Copy(copydiscard.Ty(monoidal.Wire('X')), 3)"
    merge = comarkov.Merge(comarkov.Ty("X"), 3)
    tree = dumps(merge).replace("comarkov.Merge", "markov.Merge")
    with warns(DeprecationWarning):
        assert loads(tree) == merge


def test_copy_factory():
    from discopy.utils import category

    @category
    class Recipe(Diagram):
        """ A subclass with its own copies. """
        ob = Ty

    X = Ty("X")
    assert issubclass(Recipe.Copy, Copy) and issubclass(Recipe.Copy, Recipe)
    assert isinstance(Recipe.copy(X).boxes[0], Recipe.Copy)
    assert isinstance(Recipe.Copy(X, 0), Recipe.Discard)
    with raises(AxiomError, match="Recipe is not a dagger category"):
        Recipe.Copy(X).dagger()


def test_Copy_takes_index():
    from numpy import int64
    from discopy.abc import Nat
    X = Ty("X")
    assert Copy(X, int64(3)) == Copy(X, Nat(3)) == Copy(X, 3)
    assert Cofunction(X, int64([0, 0, 0])) == Copy(X, 3)
    zero = type("Zero", (), {"__index__": lambda _: 0})()
    for box in (Copy(X, zero), Cofunction(X, int64([]))):
        assert isinstance(box, Discard) and box == Discard(X)


def test_Cofunction_takes_index():
    from numpy import int64
    X, Y, Z = map(Ty, "XYZ")
    assert Cofunction(X @ Y, int64([1, 0, 0])) == Cofunction(X @ Y, [1, 0, 0])
    assert Cofunction(X, int64([0])) == Cofunction(X, [0])
    assert Permutation(X @ Y @ Z, int64([2, 0, 1]))\
        == Permutation(X @ Y @ Z, [2, 0, 1])


def test_Copy_pickle():
    from pickle import dumps, loads
    X = Ty("X")
    for box in (Copy(X), Copy(X, 3), Discard(X)):
        assert loads(dumps(box)) == box


def test_hypergraph():
    X = Ty("X")
    f, g, h = Box("f", Ty(), X), Box("g", Ty(), X), Box("h", X, X)
    graph = (f @ g >> X @ Copy(X)).to_hypergraph()
    assert graph.offsets == (0, 1)
    assert graph.to_diagram() == Diagram(
        (Layer(f, g), Layer(X, Copy(X))), Ty(), X @ X @ X)
    diagram = f @ g >> Copy(X) @ X >> h @ X @ X
    assert diagram.to_hypergraph().offsets == (0, 1, None)
    assert diagram.to_hypergraph().to_diagram() == Diagram(
        (Layer(f, g), Layer(Copy(X), X), Layer(h, X, X)), Ty(), X @ X @ X)
    diagram = f @ g >> Discard(X) @ X
    assert diagram.to_hypergraph().to_diagram() == diagram
    graph = (f >> Copy(X) >> h @ h).to_hypergraph()\
        >> (X @ X @ g).to_hypergraph()
    assert graph.offsets == (0, None, None, 2)
    assert graph.to_diagram() == Diagram(
        (Layer(f), Layer(Copy(X)), Layer(h, h, g)), Ty(), X @ X @ X)


def test_from_callable():
    X, Y = map(Ty, "XY")
    f = Box("f", X @ X, Y)

    @Diagram.from_callable(X @ X, Y)
    def diagram(a, b):
        f(b, a)
        return f(a, b)

    assert diagram == Diagram((
        Layer(Cofunction(X @ X, [0, 1, 0, 1])),
        Layer(X, f, X), Layer(X, Discard(Y), X), Layer(f)), X @ X, Y)


def test_functor_python_stream():
    from discopy.feedback.copydiscard import Box, Diagram, Functor, Ty
    X = Ty("X")
    zero, wait = Box("zero", Ty(), X), Diagram.wait(X)
    F = Functor(
        ob_map={X: int},
        ar_map={zero: lambda: 0},
        cod=stream.Stream[python.Function])
    assert F(wait @ zero).unroll(2).now(1, 2, 3) == (0, ) + (1, 0) + (2, 0) + (3, )


def test_Permutation_delay():
    from discopy.feedback.copydiscard import Permutation, Swap, Ty
    X, Y, Z = map(Ty, "XYZ")
    perm = Permutation(X @ Y @ Z, [2, 0, 1])
    assert perm.delay() == Permutation((X @ Y @ Z).delay(), [2, 0, 1])
    assert perm.delay(2) == perm.delay().delay()
    assert (perm >> Swap(Z, X) @ Y).delay()\
        == perm.delay() >> Swap(Z, X).delay() @ Y.delay()


def test_Discard_delay():
    from discopy.feedback.copydiscard import Diagram, Discard, Ty
    X = Ty("X")
    discard = Diagram.copy(X, n=0)
    assert isinstance(discard, Diagram) and isinstance(discard, Discard)
    assert (discard >> Diagram.id(Ty())).boxes == [discard]
    assert discard.delay() == Discard(X.delay())


def test_delayed_Copy_pickle():
    from discopy.feedback.copydiscard import Copy, Discard, Ty
    from pickle import dumps, loads
    X = Ty("X")
    for box in (Copy(X), Discard(X), Copy(X).delay(), Discard(X).delay()):
        assert loads(dumps(box)) == box


def test_Cofunction():
    X, Y = map(Ty, "XY")
    f = Cofunction(X @ Y, [1, 0, 0])
    assert f.cod == Y @ X @ X and f.size == 1 and isinstance(f, Box)
    assert Cofunction(X, [0, 0, 0]) == Copy(X, 3)
    assert isinstance(Swap(X, Y), Cofunction)
    assert isinstance(Copy(X), Cofunction)
    assert Diagram.copy(X @ Y, 0) == Discard(X) @ Discard(Y)
    assert Equation(f, Swap(X, Y) >> Y @ Copy(X))
    with raises(ValueError):
        Cofunction(X @ Y, [2])
    with raises(ValueError):
        Cofunction(X, [1])
    for box in (f, Copy(X), Swap(X, Y)):
        assert eval(repr(box)) == box


def test_Cofunction_serialisation():
    from pickle import dumps as pickle_dumps, loads as pickle_loads
    from discopy.utils import dumps, loads
    X, Y = map(Ty, "XY")
    f = Cofunction(X @ Y, [1, 0, 0])
    assert loads(dumps(f)) == f == pickle_loads(pickle_dumps(f))
    assert loads(dumps(f >> Y @ Discard(X) @ X)) == f >> Y @ Discard(X) @ X


def test_Cofunction_Functor():
    X, Y = map(Ty, "XY")
    f = Cofunction(X @ Y, [1, 0, 0])
    F = Functor({X: int, Y: str}, {}, cod=python.Function)
    assert F(f)(1, "a") == ("a", 1, 1)
    assert (f >> Box("g", Y @ X @ X, X)).to_hypergraph().to_diagram()\
        == f >> Box("g", Y @ X @ X, X)


def test_Functor_sends_a_Cofunction_to_one_Cofunction():
    X, Y = map(Ty, "XY")
    f = Cofunction(X @ Y, [1, 0, 0])
    assert Functor.id(Diagram)(f) == f
    G = Functor({X: X @ Y, Y: X}, {})
    assert G(f) == Cofunction(X @ Y @ X, [2, 0, 1, 0, 1])\
        == Diagram.cofunction([1, 0, 0], [X @ Y, X])


def test_Layer():
    X, Y = map(Ty, "XY")
    g = Box("g", X, Y)
    assert Layer(Copy(X), Copy(Y)).boxes_or_types == (
        Cofunction(X @ Y, [0, 0, 1, 1]), )
    assert Layer(X, g, Copy(X)).is_plumbing
    diagram = Copy(X) @ Y >> X @ Swap(X, Y) >> Discard(X) @ Y @ X
    assert diagram.foliation() == Cofunction(X @ Y, [1, 0])\
        == Swap(X, Y) == diagram.foliation().inside[0].boxes_or_types[0]
    assert (Copy(X) >> Discard(X) @ X).foliation() == Id(X)


def test_Box_flags():
    import pickle
    from discopy.utils import dumps, loads
    P, X = map(Ty, "PX")
    sample = Box("sample", P, X, is_deterministic=False)
    condition = Box("condition", X, Ty(), is_affine=False)
    assert Box("sample", P, X) != sample
    assert hash(sample) == hash(Box("sample", P, X, is_deterministic=False))
    assert repr(Box("f", P, X)) == "copydiscard.Box('f', "\
        "copydiscard.Ty(monoidal.Wire('P')), copydiscard.Ty(monoidal.Wire('X')))"
    for box in (sample, condition, sample.dagger(), sample @ condition):
        assert eval(repr(box)) == box
        assert loads(dumps(box)) == box == pickle.loads(pickle.dumps(box))
    assert not sample.dagger().is_deterministic
    assert not condition.dagger().dagger().is_affine
    assert Copy(X).is_cartesian and Swap(X, X).is_cartesian
    assert Id(X).is_cartesian
    f = Box("f", X, X)
    assert not f.dagger().is_cartesian and f.dagger().dagger() == f
    assert not (Copy(P) >> sample @ P).is_deterministic
    assert (Copy(P) >> sample @ P).is_affine
    assert not (sample >> condition).is_cartesian
    assert loads(dumps(Box("f", P, X))).is_cartesian


def test_Box_flags_cooperate():
    import numpy as np
    from discopy import closed, hypergraph, lambek, rigid, tensor
    from discopy.lambek.pregroup import Ty as Grammatical, Word
    from discopy.utils import dumps, loads
    X, d = hypergraph.Ty("X"), tensor.Dim(2)
    pack = hypergraph.Diagram.Pack(X * X)
    assert pack.is_cartesian and pack.dagger().is_cartesian
    f = hypergraph.Box("f", X, X, is_deterministic=True, is_affine=True)
    flagged = hypergraph.Box("f", X, X, is_deterministic=True)
    assert loads(dumps(flagged)) == flagged != f
    assert flagged.is_deterministic and not flagged.is_affine
    assert f.r[::-1][::-1] == f.r and f.r.dagger().z == 1
    assert flagged.r.l == flagged and not flagged.r.dagger().is_affine
    assert not f.r.is_cartesian and f.r.l.is_cartesian
    for m, k in [(m, k) for m in range(3) for k in range(3)]:
        spider = hypergraph.Spider(m, k, X)
        assert (spider.is_deterministic, spider.is_affine) == (m > 0, m == 1)
        assert spider.r.l == spider and loads(dumps(spider)) == spider
    assert not hypergraph.Spider(1, 1, X, 0.5).is_deterministic
    with raises(TypeError):
        hypergraph.Spider(1, 2, X, is_affine=False)
    cup, cap = hypergraph.Cup(X, X), hypergraph.Cap(X, X)
    assert cup.is_deterministic and not cup.is_affine
    assert not cap.is_deterministic and not cap.is_affine
    n, word = Grammatical("n"), Word("w", Grammatical("n"))
    assert (word.dagger().dom, word.dagger().cod) == (n, Grammatical())
    sample = Word("w", n, is_deterministic=False)
    assert sample.r.l == sample and sample.r.flags() == sample.flags()
    assert eval(repr(sample), {
        "Word": Word, "lambek": lambek, "rigid": rigid}) == sample
    constant = closed.copydiscard.Constant("c", closed.copydiscard.Ty("X"))
    assert loads(dumps(constant)) == constant
    t = tensor.Box("t", d, d, data=[[1, 2j], [3, 4]])
    assert np.allclose(t.r.dagger().eval().array, t.r.eval().dagger().array)
    assert not t.is_deterministic and not t.is_affine
    assert t != tensor.Box("t", d, d, data=t.data, is_deterministic=True)


def test_Box_flags_subs():
    importorskip("sympy")
    from sympy.abc import phi
    from discopy import tensor
    X, d = Ty("X"), tensor.Dim(2)
    sample = Box("sample", X, X, data=phi, is_deterministic=False)
    condition = tensor.Box(
        "c", d, d, data=[phi, 0, 0, 1], is_deterministic=True)
    assert sample.subs(phi, 1) == Box(
        "sample", X, X, data=1, is_deterministic=False)
    samples = (sample.dagger().lambdify(phi)(1),
               (X @ sample >> sample @ X).subs(phi, 1))
    conditions = (condition.subs(phi, 1), condition.r.lambdify(phi)(1))
    assert not any(diagram.is_deterministic for diagram in samples)
    assert not any(diagram.is_affine for diagram in conditions)
    assert condition.subs(phi, 1).flags() == {"is_affine": False}


def test_Bubble_flags():
    from discopy.egraph import Markov
    from discopy.utils import dumps, loads
    X = Ty("X")
    noisy = Box("sample", X, X, is_deterministic=False).bubble(
        is_deterministic=False, is_affine=False)
    assert noisy[::-1].affine is False
    plain = Box("sample", X, X, is_deterministic=False).bubble(is_affine=False)
    assert loads(dumps(plain)) == plain == eval(repr(plain))
    assert eval(repr(plain[::-1])).is_dagger
    assert plain != plain.arg.bubble()
    minus, zero = Box("-", X @ X, X), Box("0", Ty(), X)
    program = Diagram.copy(X) >> noisy @ noisy >> minus
    graph = Markov.from_diagram(program)
    *_, last = graph, *graph.saturate(
        (Diagram.copy(X) >> minus, Diagram.discard(X) >> zero))
    assert last.extract().to_diagram() == program.foliation()


def test_Bubble_flags_subs():
    importorskip("sympy")
    from sympy.abc import phi
    X = Ty("X")
    sample = Box("sample", X, X, data=phi, is_deterministic=False)
    noisy = sample.bubble(is_deterministic=False, is_affine=False)
    assert not noisy.subs(phi, 1).is_deterministic
    assert not noisy.lambdify(phi)(1).affine


def test_Box_signature():
    sig = signature(Box)
    assert list(sig.parameters) == [
        "name", "dom", "cod", "data", "is_dagger", "args", "method",
        "locations", "is_deterministic", "is_affine"]
    X = Ty("X")
    box = Box("f", X, X, **{
        name: param.default for name, param in sig.parameters.items()
        if param.default is not Parameter.empty})
    assert box == Box("f", X, X)


def test_term_copies_a_variable_used_twice():
    X, Y = map(Ty, "XY")
    f, g = Box("f", X, Y), Box("g", Y @ Y, X)
    diagram = Diagram.copy(X) >> f @ f >> g
    term = diagram.to_term()
    assert str(term) == "X(lambda x0: g(f(x0), f(x0)))"
    assert term.normal_form() == term and Equation(term.eval(), diagram)
    a = Variable("a", X)
    twice = Constant(Box("m", X @ X, Y))(a, a)
    assert twice.freevars == [a] and twice.count(a) == 2
    assert twice.eval() == Copy(X) >> Box("m", X @ X, Y)
    with raises(ValueError, match="disjoint free variables"):
        sx, sy = symmetric.Ty("X"), symmetric.Ty("Y")
        symmetric.Constant(symmetric.Box("m", sx @ sx, sy))(
            symmetric.Variable("a", sx), symmetric.Variable("a", sx))


def test_term_discards_an_alias_under_its_binder():
    X, Y = map(Ty, "XY")
    f, c = Constant(Box("f", X, Y)), Constant(Box("c", Ty(), Y))
    first = (X @ X)(lambda a, d: let(a, lambda b: f(d), 0))
    only = X(lambda a: let(a, lambda b: c, 0))
    assert first.canonical_form() == (X @ X)(lambda a, d: f(d))
    assert only.canonical_form() == X(lambda a: c, offset=0)
    assert TermBase.reading(first) and TermBase.reading(only)
    assert first.body.canonical_form().freevars == first.body.freevars
    assert only.body.canonical_form().freevars == only.body.freevars
    d = Variable("d", X)
    g = Constant(Box("g", X @ X, Y))
    open_term = (X @ X)(lambda a, b: let(a, lambda c: g(d, b), 0))
    assert open_term.canonical_form().context == open_term.context
    k = Constant(Box("k", X, X))
    nested = (X @ X)(lambda a, d: let(
        k(d), lambda e: let(a, lambda b: g(e, e), 0)))
    assert TermBase.reading(nested)
    assert nested.canonical_form() == (X @ X)(
        lambda a, d: let(k(d), lambda e: g(e, e)))


def test_term_keeps_a_statement_copied_or_discarded():
    X, Y = map(Ty, "XY")
    f, g = Box("f", X, Y), Box("g", Y @ Y, X)
    alias = Y(lambda a: let(a, lambda b: Constant(g)(b, b)))
    assert alias.canonical_form() == Y(lambda a: Constant(g)(a, a))
    assert TermBase.reading(alias) and TermBase.normal_form_soundness(alias)
    shared = f >> Diagram.copy(Y) >> g
    term = shared.to_term().normal_form()
    assert str(term) == "X(lambda x0: let(f(x0), lambda x1: g(x1, x1)))"
    assert Equation(term.eval(), shared)
    assert not Equation(shared, Diagram.copy(X) >> f @ f >> g)
    unused = f @ X >> Diagram.discard(Y) @ X
    term = unused.to_term().normal_form()
    assert str(term) == (
        "(X @ X)(lambda x0, x1: let(f(x0), lambda x2: x1, offset=0))")
    assert term.canonical_form() == term
    assert Equation(term.eval(), unused)
    assert not Equation(unused, Diagram.discard(X) @ X)
    assert eval(str(term), TermBase.str_environment(term)) == term
    a, b = Variable("a", X), Variable("b", X)
    redex = let(Constant(f)(a), lambda v: b, offset=1)
    assert redex.normal_form() == redex and redex.freevars == [b, a]
    assert redex.eval() == X @ f >> X @ Discard(Y)


def test_term_kappa_discards_what_its_body_does_not_use():
    X, Y = map(Ty, "XY")
    f, a, b = Constant(Box("f", X, Y)), Variable("a", X), Variable("b", Y)
    term = Kappa((b, a), f(a))
    assert term == (Y @ X)(lambda b, a: f(a)) and type(term) is Kappa
    assert term.stack == Y @ X and term.eval() == Discard(Y) @ f.box
    assert Kappa((b, ), f(a), 1).eval() == X @ Discard(Y) >> f.box
    assert Kappa((b, ), f(a), 0).eval() == Discard(Y) @ X >> f.box
    assert str(Kappa((b, ), f(a), 1)) == "Y(lambda b: f(a), offset=1)"
    with raises(ValueError, match="Expected an offset"):
        Kappa((b, ), f(a))
    with raises(ValueError, match="offset from 0 to 1"):
        Kappa((b, ), f(a), 2)
    with raises(ValueError, match="distinct variables to bind in f.a."):
        Kappa((a, a), f(a))
    low = symmetric.Constant(symmetric.Box(
        "f", symmetric.Ty("X"), symmetric.Ty("Y")))
    with raises(TypeError, match="Expected copydiscard.Diagram"):
        (Y @ X)(lambda b, a: low(a))
    assert type((Y @ X)(lambda b, a: a)) is Kappa
    assert type(X(lambda a: a)) is Kappa
    X, Y = symmetric.Ty("X"), symmetric.Ty("Y")
    low = symmetric.Constant(symmetric.Box(
        "f", symmetric.Ty("X"), symmetric.Ty("Y")))
    with raises(ValueError, match="distinct free variables"):
        (Y @ X)(lambda b, a: low(a))


def test_term_substitute_under_a_kappa_of_no_variable():
    X, Y = map(Ty, "XY")
    e, k = Constant(Box("e", X, Ty())), Constant(Box("k", X @ X, Y))
    a, b = Variable("a", X), Variable("b", X)
    term = (X @ X)(lambda a, b: let(e(a), lambda: k(b, a), offset=0))
    assert term.freevars == [] and term.eval() == Cofunction(
        X @ X, [0, 1, 0]) >> e.box @ X @ X >> k.box
    assert TermBase.reading(term) and TermBase.normal_form_soundness(term)
    assert term.eval().to_term() == term
    body = let(e(a), lambda: k(b, a), offset=0)
    assert body.context == ([a, b], Ty(), [])
    assert body.func.context == ([], Ty(), [b, a])


def test_term_functor_into_tensors():
    import numpy as np
    from discopy.tensor import Dim, Tensor
    X, Y = map(Ty, "XY")
    f, g = Box("f", X, Y), Box("g", Y @ Y, X)
    arrays = {f: np.array([[1, 2], [3, 4]]), g: np.arange(8).reshape(2, 2, 2)}
    F = Functor({X: Dim(2), Y: Dim(2)}, arrays, cod=Tensor[int])
    shared = (f >> Diagram.copy(Y) >> g).to_term()
    copied = (Diagram.copy(X) >> f @ f >> g).to_term()
    assert (shared.eval(F).array == np.einsum(
        "ab,bbc->ac", arrays[f], arrays[g])).all()
    assert (copied.eval(F).array == np.einsum(
        "ab,ac,bcd->ad", arrays[f], arrays[f], arrays[g])).all()
    assert (shared.eval(F).array != copied.eval(F).array).any()
    unused = (f @ X >> Diagram.discard(Y) @ X).to_term().normal_form()
    assert (unused.eval(F).array == np.einsum(
        "a,cd->acd", arrays[f].sum(axis=1), np.eye(2, dtype=int))).all()
    dropped = (Diagram.discard(X) @ X).to_term()
    assert (unused.eval(F).array != dropped.eval(F).array).any()


def test_term_laws():
    X, Y = map(Ty, "XY")
    laws = (
        TermBase.eta, TermBase.reading, TermBase.normal_form_soundness,
        TermBase.normal_form_idempotence, TermBase.repr_transparency,
        TermBase.str_transparency, TermBase.serialisation)
    shapes = [
        [1, 2, 1, 1, 0], [2, 1, 1, 2, 0, 1, 1, 0, 1], [0, 1, 2, 2, 1, 2, 1],
        [1, 0, 1, 1, 2, 2, 0, 1, 2], [2, 0, 2, 1, 1, 3, 1, 2, 0, 1, 0, 1]]
    wired = 0
    for shape in shapes:
        term = TermBase.generate(Y, shape, [X, Y], "ab")
        assert all(law(term) for law in laws)
        wired += any(isinstance(box, Cofunction) for box in term.eval().boxes)
        renamed = TermBase.generate(Y, shape, [X, Y], "c")
        assert term.alpha_eq(renamed)
        assert Equation(term.eval(), renamed.eval())
    assert wired
    v, w = Variable("v", X), Variable("w", X)
    assert str(Sampler(TermBase, iter([0, 0, 1]), [X], "a").state(
        Y, (v, w))) == "c0(v, w, v)"
    assert str(Sampler(TermBase, iter([0, 1, 2]), [X], "a").state(
        Y, (v, w))) == "c0(v)"
