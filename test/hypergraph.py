import pytest
from pytest import raises

from discopy.hypergraph import *
from discopy.utils import AxiomError


def test_Functor_call():
    X = Ty("X")
    cup, cap = Cup(X, X.r), Cap(X.r, X)
    box1, box2 = Box("box", X, X), Box("box", X @ X, X @ X)
    spider = Spider(0, 2, X)
    F = Functor(lambda x: x @ x, {box1: box2})
    assert F(cup) == Id(X) @ cup @ Id(X.r) >> cup
    assert F(cap) == Id(X.r) @ cap @ Id(X) << cap
    assert F(box1) == box2
    assert F(box1.l) == box2.l and F(box1.r) == box2.r
    assert F(spider) == Cospan(X @ X, [], [0, 1, 0, 1])
    assert Equation(F(spider), spider @ spider >> Id(X) @ Swap(X, X) @ Id(X))
    with raises(TypeError):
        F(F)


def test_Functor_phased_spider():
    X = Ty("X")
    phased, box = Spider(1, 1, X, .5), Box("box", X, X)
    F = Functor({X: X}, {phased: box})
    assert F(phased) == box and F(Spider(1, 1, X)) == Spider(1, 1, X)
    assert Functor.id(Diagram)(phased) == phased
    assert not Equation(phased, Spider(1, 1, X, .25))
    spider = Spider(1, 2, X, .5)
    assert Functor(lambda x: x, {})(spider)\
        == Box(spider.name, X, X @ X, data=.5)
    assert spider.to_hypergraph().boxes == (spider, )


def test_Spider_dagger():
    from discopy.lambek import pregroup
    X = Ty("X")
    phased, box = Spider(1, 1, X, .5), Box("box", X, X)
    F = Functor({X: X}, {phased: box})
    assert F(phased.dagger()) == F(phased).dagger() == box.dagger()
    for spider in (phased, Spider(2, 3, X, "$\\phi$")):
        dagger = spider.dagger()
        assert dagger.is_dagger and dagger.phase == spider.phase
        assert dagger.dagger() == spider and dagger.r == spider.r.dagger()
        assert dagger.unfuse() == spider.unfuse().dagger()
    assert eval(str(phased.dagger())) == phased.dagger()
    n = pregroup.Ty("n")
    word = pregroup.Spider(1, 2, n, "a")
    assert word.dagger().r == word.r.dagger()
    for spider in (Spider(1, 1, X, 0), Spider(1, 2, X, is_dagger=True)):
        assert not spider.is_dagger and spider.dagger().dagger() == spider
    assert Spider(1, 1, X, 0).dagger().is_cartesian
    assert Spider(1, 3, X, is_dagger=True).unfuse() == Spider(1, 3, X).unfuse()
    assert Spider(3, 1, X, 0).dagger().unfuse()\
        == Spider(1, 1, X, 0) >> Spider(1, 3, X).unfuse()


def test_Bubble_flags_rotate():
    X = Ty("X")
    f, g = Box("f", X, X), Box("g", X, X)
    noisy = f.bubble(is_affine=False).r
    assert not noisy.l.affine and Functor({X: X}, {f: g})(noisy) == (
        g.bubble(is_affine=False).r)


def test_rotated_bubble_to_hypergraph():
    bubble = Box("f", Ty("x"), Ty("y")).bubble()
    assert bubble.r.to_hypergraph() == bubble.to_hypergraph().transpose()


def test_Box_hash():
    X, Y = map(Ty, "XY")
    f = Box("f", X, Y)
    assert f == f @ Id()
    assert hash(f) == hash(f @ Id())
    assert hash(f) == hash(Id() @ f)
    assert f @ Id() in {f}
    assert {f: 42}[f @ Id()] == 42
    s = Spider(1, 2, X)
    assert hash(s) == hash(s @ Id())


def test_spider_adjoint():
    n = Ty("n")
    one = Box("one", Ty(), n)
    two = Box("two", Ty(), n)
    diagram = one @ two >> Spider(2, 1, n)

    assert diagram.r == diagram.l == Spider(1, 2, n) >> two.r @ n >> one.r


def test_spider_factory():
    A, B, C = map(Ty, "ABC")
    ts = [A, A @ B, A @ B @ C]
    for i in range(5):
        for j in range(5):
            for t in ts:
                s = Diagram.spiders(i, j, t)
                for k, ob in enumerate(t):
                    assert all(map(ob.__eq__, s.dom[k::len(t)]))
                    assert all(map(ob.__eq__, s.cod[k::len(t)]))


def test_spiders_take_index():
    from discopy import abc
    X, Y = map(Ty, "XY")
    assert Spider(abc.Nat(2), abc.Nat(1), X) == Spider(2, 1, X)
    for typ in (X, X @ Y):
        assert Diagram.spiders(abc.Nat(2), abc.Nat(0), typ)\
            == Diagram.spiders(2, 0, typ)


def test_spider_decomposition():
    n = Ty("n")

    assert Spider(0, 0, n).unfuse() == Spider(0, 1, n) >> Spider(1, 0, n)
    assert Spider(1, 0, n).unfuse() == Spider(1, 0, n)
    assert Spider(1, 1, n).unfuse() == Id(n)
    assert Spider(2, 1, n).unfuse() == Spider(2, 1, n)

    # 5 is the smallest number including both an even and odd decomposition
    assert Spider(5, 1, n).unfuse() == (Spider(2, 1, n) @ Spider(2, 1, n)
                                           @ Id(n) >> Spider(2, 1, n) @ Id(n)
                                           >> Spider(2, 1, n))


def test_unfuse_unfuses_the_spiders_of_a_cospan():
    X, Y = map(Ty, "XY")
    for diagram in (Spider(1, 4, X) @ Y, Spider(1, 3, X) @ Spider(1, 3, Y),
                    Diagram.spiders(1, 4, X @ Y)):
        unfused = diagram.unfuse()
        assert Equation(diagram, unfused)
        assert all(box.legs.left.count(k) + box.legs.right.count(k) <= 3
                   for box in unfused.boxes for k in range(box.legs.apex))


def test_Sum():
    f = Box("f", "x", "x")
    assert Sum([f]) == f
    assert isinstance(f + f, Sum) and (f + f).terms == (f, f)
    image = Functor(lambda x: x, {f: f + f})(f)
    assert isinstance(image, Sum) and image.terms == (f, f)


def test_Spider_to_tree():
    from discopy.utils import dumps, loads
    X = Ty("X")
    for spider in (Spider(1, 2, X), Spider(2, 0, X, 0.5), Spider(0, 3, X).l,
                   Spider(1, 2, X, is_dagger=True)):
        assert loads(dumps(spider)) == spider
        assert loads(dumps(spider)).phase == spider.phase
        assert loads(dumps(spider)).is_dagger == spider.is_dagger


def test_Spider_repr():
    from discopy import hypergraph
    X = Ty("X")
    assert repr(Spider(1, 2, X, 0.5))\
        == "hypergraph.Spider(1, 2, hypergraph.Ty(hypergraph.Wire('X')), 0.5)"
    for spider in (Spider(1, 2, X, 0.5), Spider(2, 0, X, is_dagger=True),
                   Spider(0, 1, X, 0.25, is_dagger=True)):
        assert eval(repr(spider)) == spider


def test_Spider_loads_a_legacy_state_with_its_legs_and_type():
    X = Ty("X")
    for n_legs_in, n_legs_out in [(2, 1), (0, 3)]:
        old = Spider.__new__(Spider)
        old.__setstate__({
            "_name": "Spider", "_data": None, "_dagger": False,
            "_dom": Nat(n_legs_in), "_cod": Nat(n_legs_out), "_boxes": [],
            "_layers": [], "_z": 0, "_typ": X})
        spider = Spider(n_legs_in, n_legs_out, X)
        assert old.name == spider.name and repr(old) == repr(spider)


def test_Wire_adjoints():
    from discopy.monoidal import Colour
    a, b = Colour("a"), Colour("b")
    x = Wire("x", dom=a, cod=b)
    for adjoint in (x.l, x.r):
        assert (adjoint.name, adjoint.dom, adjoint.cod) == ("x", b, a)
        assert adjoint.l == adjoint.r == x
    assert Ty(x).l == Ty(x).r == Ty(x.l) and Ty(x).l.dom == b
    assert Wire("y").l == Wire("y").r == Wire("y")


def test_Wire_modulo_windings():
    from pickle import dumps as pickle_dumps, loads as pickle_loads
    x = Wire("x")
    assert Wire("x", 1) == Wire("x", -1) == x and Wire("x", 1).l.l == x
    assert Functor({Ty("X"): Ty("Y")}, {})(Ty(Wire("X", 1))) == Ty("Y")
    wound = Wire("x")
    wound.z = 1
    assert pickle_loads(pickle_dumps(wound)) == x
    old = Wire.__new__(Wire)
    old.__setstate__({"name": "x", "_z": 1, "dom": None, "cod": None})
    assert old == x
    from discopy.utils import dumps, loads
    assert loads(dumps(Ty(Wire("X", 1)))) == Ty("X")


def test_feedback_is_the_trace():
    X = Ty("X")
    f = Box("f", X @ X, X @ X)
    for traced in (f.feedback(), f.feedback(mem=X), f.trace(mem=X)):
        assert isinstance(traced, Diagram) and traced == f.trace()
    assert Equation(f.feedback(2, left=True), f.trace(2, left=True))


def test_Cospan():
    from pickle import dumps as pickle_dumps, loads as pickle_loads
    from discopy import hypergraph
    from discopy.python import finset
    from discopy.utils import dumps, loads
    X, Y = map(Ty, "XY")
    f = Cospan(X @ Y, [0, 1, 0], [1, 1])
    assert f.dom == X @ Y @ X and f.cod == Y @ Y and f.size == 2
    assert f.legs == finset.Cospan([0, 1, 0], [1, 1])
    assert Cospan(X, [0], [0, 0]) == Spider(1, 2, X)
    assert Cospan(X, [0, 0], []) == Cup(X, X)
    assert Cospan(X, [], [0, 0]) == Cap(X, X)
    assert Cospan(X @ Y, [0, 1], [1, 0]) == Swap(X, Y)
    assert Cospan(Y @ X, [1, 0], [1, 0]) == Id(X @ Y)
    assert Cospan(Y @ X, [1, 1], [1]) == Cospan(X @ Y, [0, 0], [0])
    with raises(ValueError):
        Cospan(X, [1], [])
    assert f.dagger() == Cospan(Y @ X, [0, 0], [1, 0, 1])
    assert Equation(f, f.to_spiders()) and Equation(f.dagger(), f[::-1])
    assert f.is_deterministic and not f.is_affine
    assert not Cospan(X, [], [0]).is_deterministic
    for box in (f, Cospan(X @ Y, [], [], )):
        assert eval(repr(box), dict(hypergraph=hypergraph)) == box
        assert loads(dumps(box)) == box == pickle_loads(pickle_dumps(box))


def test_Cospan_fuse():
    X, Y = map(Ty, "XY")
    snake = X @ Cap(X, X) >> Cup(X, X) @ X
    assert snake.foliation() == Id(X)
    frobenius_law = Spider(1, 2, X) @ X >> X @ Spider(2, 1, X)
    assert frobenius_law.foliation() == Spider(2, 2, X)
    loop = Cap(X, X) >> Cup(X, X)
    assert loop.foliation() == Spider(0, 0, X) != Spider(0, 0, Y)
    f, g = Cospan(X @ Y, [0, 1, 0], [1, 1]), Cospan(Y @ X, [0, 0], [1, 1, 0])
    assert Equation((f >> g).foliation(), f >> g)
    assert (f >> g).foliation().inside[0].generator == f.fuse(g)


def test_Layer_with_Cospan():
    from discopy import tensor
    X, Y = map(Ty, "XY")
    box = Box("f", X, Y)
    assert Layer(Spider(1, 2, X), Y, box).boxes_or_types == (
        Cospan(X @ Y, [0, 1], [0, 0, 1]), box)
    assert Diagram.spiders(1, 2, X @ Y) == Cospan(X @ Y, [0, 1], [0, 1, 0, 1])
    assert Diagram.copy(X @ Y) == Diagram.spiders(1, 2, X @ Y)
    assert Diagram.from_cofunction([1, 0, 0], X @ Y)\
        == Cospan(X @ Y, [0, 1], [1, 0, 0])
    d = tensor.Dim(2)
    assert not tensor.Diagram.Layer.is_plumbing_box(
        tensor.Spider(1, 2, d))
    assert tensor.Diagram.Layer.is_plumbing_box(tensor.Swap(d, d))
    assert not Layer.is_plumbing_box(Spider(1, 1, X, .5))


def test_Cospan_Functor():
    from discopy import tensor
    X, Y = map(Ty, "XY")
    F = Functor({X: tensor.Dim(2), Y: tensor.Dim(3)}, {}, cod=tensor.Diagram)
    f, g = Cospan(X @ Y, [0, 1, 0], [1, 1]), Cospan(Y @ X, [0, 0], [1, 1, 0])
    assert F(f).eval() == F(X @ Swap(Y, X)).eval()\
        >> F(Spider(2, 0, X) @ Spider(1, 2, Y)).eval()
    assert (F(f) >> F(g)).eval() == F(f.fuse(g)).eval()


def test_identity_spider_in_a_layer():
    """ A spider with one leg on each side merges into the plumbing of its
    layer as the identity it is, rather than as a diagram. """
    X = Ty("X")
    f = Box("f", X, X)
    diagram = X @ (f >> Spider(1, 1, X)) @ f
    assert diagram.dom == diagram.cod == X @ X @ X
    assert all(isinstance(component, (Ty, Box))
               and not isinstance(component, Spider)
               for layer in diagram.inside for component in layer)


def test_str_transparency_of_a_spider():
    """ A spider names no generator of its own, its string is a call on its
    type, so a spider reads back from its string. """
    X = Ty("X")
    spider = Spider(0, 0, X)
    assert spider.atoms() == [X]
    assert eval(str(spider), Diagram.str_environment(spider)) == spider



def test_str_transparency_of_a_packed_layer():
    """ A layer that packs a cospan beside a box prints as their tensor,
    which reads back as two layers: the same hypergraph, not the same
    diagram, so the law holds up to :meth:`Diagram.to_hypergraph`. """
    A = Ty("A")
    f, cospan = Box("f", A, A), Cospan(A @ A, [0, 1], [1])
    packed = Diagram((Layer(cospan, f), ), cospan.dom @ A, cospan.cod @ A)
    unpacked = eval(str(packed), Diagram.str_environment(packed))
    assert unpacked != packed
    assert unpacked.to_hypergraph() == packed.to_hypergraph()
    assert Diagram.str_transparency(packed)


def test_tensor_drops_a_whiskered_identity_spider():
    """ Whiskering a spider with one leg on each side leaves the identity,
    i.e. no layer, so that the tensor serialises, foliates and draws. """
    from discopy.utils import dumps, loads
    X = Ty("X")
    f, spider = Box("f", X, X), Spider(1, 1, X)
    for diagram in (spider @ f, f @ spider, (f >> spider) @ f):
        assert all(layer.boxes for layer in diagram.inside)
        assert loads(dumps(diagram)) == diagram
        assert diagram.foliation().foliation() == diagram.foliation()
        assert diagram.to_drawing().dagger().dagger() == diagram.to_drawing()
    assert spider @ f == X @ f and f @ spider == f @ X


def test_relational_machine_calculus():
    """ The examples of Barrett, Castle and Heijltjes (LICS 2024). """
    X, Y = map(Ty, "XY")
    E, F, R = Box("E", X, X), Box("F", X, X), Box("R", X, Y)
    meet = X(lambda a: X.exists(
        lambda b: b << b.dagger() << F(a) << b.dagger() << E(a)))
    assert Equation(meet.eval(), Spider(1, 2, X) >> E @ F >> Spider(2, 1, X))
    M = X(lambda c: R(c))
    converse = (Y @ X).exists(
        lambda a, b: b << a.dagger() << M << b << a.dagger())
    assert converse.dom == Y and converse.cod == X
    assert Equation(converse.eval(), M.dagger().eval(), R.converse())
    gp, p = Box("gp", X @ X, Y), Box("p", X @ X, Y)
    clause = (X @ X @ X).exists(
        lambda u, v, w: p(u, v) << p(v, w) << gp(u, w).dagger())
    assert Equation(clause.eval(), gp.converse()
                    >> X @ Spider(0, 2, X) @ X >> p @ p)
    cells = (X @ Y).exists(lambda u, v: v.at("a") << u.at("b")
                           << v.at("b").dagger() << u.at("a").dagger())
    assert cells.dom == X @ Y and cells.cod == Y @ X
    assert Equation(cells.eval(), Swap(X, Y))
    with raises(TypeError):
        X(lambda a: a.dagger() << R(a))


def test_term_head_of_the_stack_is_the_first_wire():
    """ A kappa binds the wires in order and refuses a kappa in its body,
    which is a lambda (toumix, 2026-12-03). """
    X, Y = map(Ty, "XY")
    g, d = Box("g", X @ Y, X), Box("d", X, X @ Y)
    flat = (X @ Y)(lambda a, b: g(a, b))
    assert flat.dom == X @ Y and Equation(flat.eval(), g)
    assert Equation(X(lambda a: d(a)).eval(), d)
    with raises(ValueError, match="a kappa in a kappa is a lambda"):
        X(lambda a: Y(lambda b: g(a, b)))
    a, b = Variable("a", X), Variable("b", Y)
    assert (b << a).cod == Y @ X and b << a == a >> b == b(a)
    assert str(flat.dagger()) == (
        "(X @ Y).exists(lambda a, b: a << b << g(a, b).dagger())")


def test_term_of_a_level_below_reads_here():
    from discopy import hypergraph, copydiscard
    mx, my = copydiscard.Ty("X"), copydiscard.Ty("Y")
    mf, mg = copydiscard.Box("f", mx, my), copydiscard.Box("g", my @ my, mx)
    X, Y = map(Ty, "XY")
    f, g = Box("f", X, Y), Box("g", Y @ Y, X)
    names = {"X": X, "Y": Y, "f": f, "g": g, "let": hypergraph.let}
    for lower, diagram in [
            (mf @ mf >> mg, f @ f >> g),
            (copydiscard.Diagram.copy(mx) >> mf @ mf >> mg,
             Spider(1, 2, X) >> f @ f >> g),
            (mf >> copydiscard.Diagram.copy(my) >> mg, f >> Spider(1, 2, Y) >> g),
            (mf @ mx >> copydiscard.Diagram.discard(my) @ mx,
             f @ X >> Spider(1, 0, Y) @ X)]:
        for term in (lower.to_term(), lower.to_term().normal_form()):
            assert Equation(eval(str(term), dict(names)).eval(), diagram)


def test_from_diagram_reads_the_sum_of_its_category():
    from discopy import markov
    x = markov.Ty("x")
    f = markov.Box("f", x, x)
    terms = TermBase[markov.Diagram]
    assert terms.from_diagram(f + f)\
        == terms.from_diagram(f) + terms.from_diagram(f)
    copy = terms.from_diagram(markov.Diagram.copy(x))
    assert terms.from_diagram((copy + copy).eval()) == copy + copy


def test_from_diagram_flattens_a_nested_sum():
    from discopy import symmetric
    x = symmetric.Ty("x")
    f, g = symmetric.Box("f", x, x), symmetric.Box("g", x, x)
    read = TermBase[symmetric.Diagram].from_diagram
    assert read(symmetric.Sum((f + g, f), x, x)) == read(f + g + f)


def test_empty_terms_have_the_unit_of_their_category():
    from discopy import markov, tensor
    terms = TermBase[markov.Diagram]
    assert terms.id().dom == terms.id().eval().dom == markov.Ty()
    assert terms.zero().eval() == markov.Sum((), markov.Ty(), markov.Ty())
    assert TermBase[tensor.Diagram].zero().eval().dom == tensor.Dim(1)


def test_term_choice_and_failure():
    X, Y = map(Ty, "XY")
    f = Box("f", X, Y)
    copy, zero = X(lambda a: a << a), TermBase.zero()
    assert (copy + copy).typing == copy.typing
    for term in (copy + zero, zero + copy, (zero << zero) + copy,
                 X.exists(lambda a: zero) + copy):
        assert term.typing == copy.typing and term.eval() == copy.eval()
        assert eval(str(term), {"X": X, "Choice": Choice}) == term
    assert zero.is_zero and (zero + zero).is_zero and not X(lambda a: a).star().is_zero
    assert (copy << zero).eval() == Sum((), X, X @ X)
    with raises(TypeError):
        copy + X(lambda a: f(a))


def test_term_normal_form_keeps_locations():
    X = Ty("X")
    push = X.exists(lambda u: u.at("a"))
    pop = X.exists(lambda w: w.at("a").dagger())
    assert push.normal_form().typing == push.typing
    assert Equation((pop << push.normal_form()).eval(), (pop << push).eval())
    assert push.normal_form().normal_form() == push.normal_form()
    shared = X.exists(lambda u: u.at("a").dagger() << u.dagger())
    assert Equation(shared.normal_form().eval(), shared.eval(), Spider(2, 0, X))
    assert shared.normal_form().typing == shared.typing


def test_term_axioms():
    """ Every law of a term that holds, on a few derandomised examples: the
    property matrix checks them on many. """
    from hypothesis import given, settings
    few = settings(
        max_examples=3, derandomize=True, database=None, deadline=None)
    def check(law):
        @few
        @given(law.strategy())
        def holds(arguments):
            assert law(**arguments), law
        holds()
    for law in TermBase.axioms.values():
        if law.applicable and not law.broken:
            check(law)


def test_term_phase():
    from discopy.quantum import zx
    X = Ty("X")
    fused = X.exists(lambda a: X.exists(
        lambda b: b << b.dagger() << a << a.dagger(), phase=.5), phase=.25)
    with raises(AxiomError, match="no phases"):
        fused.eval()
    diagram = zx.Z(1, 1, .25) >> zx.Z(1, 1, .5) >> zx.H
    assert Equation(diagram.to_term().eval(), zx.Z(1, 1, .75) >> zx.H)
    for diagram in (zx.Z(1, 1, .25) >> zx.H, zx.X(2, 1, .5)):
        term = diagram.to_term()
        assert isinstance(term.eval(), zx.Diagram)
        assert Equation(term.eval(), diagram)
        assert Equation(term.dagger().eval(), diagram.converse())
        assert from_tree(term.to_tree()) == term
    with raises(ValueError, match="Expected 2 phases"):
        (X @ X).exists(lambda a, b: a << b, phase=.25)


def test_term_of_a_subclass():
    from discopy.lambek import pregroup
    from discopy.tensor import Box as TensorBox, Diagram as Tensor, Dim
    f = TensorBox("f", Dim(2), Dim(2, 3), list(range(12)))
    g = TensorBox("g", Dim(3, 2), Dim(2), list(range(12)))
    s = TensorBox("s", Dim(1), Dim(2), [0, 1])
    for diagram in (f >> Tensor.swap(Dim(2), Dim(3)) >> g, f, g, s):
        term = diagram.to_term()
        assert isinstance(term.eval(), Tensor)
        assert Equation(term.eval(), diagram)
        assert (term.eval().eval() == diagram.eval()).all()
        assert term.category is Tensor
        with raises(TypeError, match="a term has one category"):
            eval(str(term), {"Dim": Dim, "f": f, "g": g, "s": s})
    a = Variable[Tensor]("a", Dim(2))
    with raises(TypeError, match="a term has one category"):
        Sequence[Tensor]([a, Variable("b", Dim(2))])
    applied = Kappa[Tensor]((a, ), f(a))
    assert applied.body.category is Tensor
    assert applied.normal_form() == f.to_term()
    copy = Dim(2)(lambda a: a << a)
    assert copy.dom == Dim(2) and copy.cod == Dim(2, 2)
    assert str(copy) == "Dim(2)(lambda a: a << a)"
    n, s = pregroup.Ty("n"), pregroup.Ty("s")
    words = pregroup.Box("f", n, s) >> pregroup.Box("g", s, n)
    assert isinstance(words.to_term().eval(), pregroup.Diagram)
    assert words.to_term().eval() == words
    loves = pregroup.Word("loves", n.r @ s @ n.l)
    for diagram in (loves, pregroup.Cup(n, n.r)):
        with raises(ValueError, match="of the type of its spider"):
            diagram.to_term()


def test_term_long_sequence_is_typed_once():
    X = Ty("X")
    variables = [Variable(f"v{i}", X) for i in range(300)]
    term = TermBase.id()
    for variable in variables:
        term = term >> variable
    assert term.cod == X ** 300 and term == Sequence(tuple(variables[::-1]))
    assert term.typing == Sequence(tuple(variables[::-1])).typing
    with raises(ValueError):
        variables[0].dagger().to_hypergraph({"": Ty()})


def test_Ty_is_a_closed_markov_type():
    from discopy import closed
    assert isinstance(Ty("X"), closed.copydiscard.Ty)
    assert isinstance(Diagram.id(Ty("X")), closed.copydiscard.Diagram)


def test_loops_of_a_cospan_in_any_order():
    X, Y = map(Ty, "XY")
    loop = lambda w: Spider(0, 0, w)
    assert (loop(X) @ loop(Y)).foliation() == (loop(Y) @ loop(X)).foliation()
    assert (X @ loop(Y) @ loop(X)).foliation()\
        == (X @ loop(X) @ loop(Y)).foliation()
    graph = loop(X).to_hypergraph()
    assert graph.make_left_monogamous() == graph
    assert graph.make_right_monogamous() == graph


def test_spider_steps_are_the_laws_in_one_shape():
    X = Ty("X")
    steps = {
        Fusing(Spider(2, 1, X), Spider(1, 3, X)): Diagram.fusing.instance(
            X, 2, 3),
        EyePopping(X): Diagram.eye_popping.instance(X),
        LegCrossing(Spider(2, 1, X)): Diagram.leg_crossing.instance(X)}
    for step, law in steps.items():
        reverse = step.dagger()
        assert type(reverse) is type(step) and reverse.caption == step.caption
        assert (reverse.dom, reverse.cod) == (step.cod, step.dom)
        assert reverse.dagger() == step
        for step, law in ((step, law), (reverse, law.dagger())):
            assert step and step.terms == law.terms
            assert step.proof.cod == law
    for step in (Fusing(Spider(1, 2, X), Spider(2, 1, X), 1),
                 Fusing(Spider(1, 3, X), Spider(3, 1, X)),
                 Fusing(Spider(2, 3, X), Spider(2, 1, X), 1),
                 EyePopping(X, loop=True),
                 LegCrossing(Spider(3, 2, X), 0, out=True),
                 LegCrossing(Spider(3, 1, X), 1)):
        assert step and step.dagger() and step.proof is None
        assert Equation(step.dom, step.cod)
    with raises(AxiomError):
        LegCrossing(Box("f", X @ X, X))


def test_spider_steps_derived_from_the_laws():
    X = Ty("X")
    for step in (Fusing(Spider(3, 2, X), Spider(2, 1, X)),
                 Fusing(Spider(0, 2, X), Spider(2, 4, X)),
                 Fusing(Spider(1, 1, X), Spider(1, 2, X)),
                 Fusing(Spider(1, 1, X), Spider(3, 2, X), -1),
                 Fusing(Spider(2, 3, X), Spider(1, 1, X), 2),
                 LegCrossing(Spider(2, 3, X)),
                 LegCrossing(Spider(2, 0, X))):
        for step in (step, step.dagger()):
            cell = step.proof
            assert cell.dom == step
            assert (cell.cod.dom, cell.cod.cod) == (step.dom, step.cod)
            for layer in cell.cod.inside:
                law, = layer.steps
                args = (len(law.dom.dom), len(law.dom.cod))\
                    if law.name == "fusing" else ()
                instance = getattr(Diagram, law.name).instance(X, *args)
                assert law in (instance, instance.dagger())
    step = Fusing(Spider(3, 2, X), Spider(2, 1, X))
    assert step.proof.cod.captions\
        == ["fusing", "fusing", "eye popping", "fusing"]
    assert Fusing(Spider(1, 1, X), Spider(3, 2, X), -1).proof.cod.inside == ()


def test_eye_popping_keeps_the_wire_connected(tmp_path):
    import numpy as np
    from PIL import Image
    X = Ty("X")
    for loop in (False, True):
        step = EyePopping(X, loop=loop)
        start = step.frame(0)
        for t in (0, .25, .5, .734375, .75, .875, .9375, 1):
            frame = step.frame(t)
            assert frame == step.dagger().frame(1 - t)
            for node in start.dom_nodes + start.cod_nodes:
                assert frame.positions[node] == start.positions[node]
            if 0 < t <= .75:
                assert all(b.color[3] == 1 for b in frame.boxes
                           if b.draw_as_spider)
            if .75 <= t < 1:
                dot, = frame.box_nodes
                assert dot.box.draw_as_spider
                assert len(dot.box.dom) == len(dot.box.cod) == 1
                assert frame.positions[dot] == (
                    start.positions[start.dom_nodes[0]].x, start.height / 2)
                if t > .75:
                    assert 0 < dot.box.color[3] < 1
        # The wire spans every row through both contraction and fading.
        path = str(tmp_path / "eye.png")
        for t in (.734375, .9375):
            step.frame(t).draw(path=path, smooth_wires=True, wire_labels=False)
            with Image.open(path) as image:
                assert (np.asarray(image.convert("L")) < 230).any(axis=1).all()


def test_leg_crossing_leaves_the_other_leg_in_place():
    X = Ty("X")
    for step in (LegCrossing(Spider(3, 1, X), 1),
                 LegCrossing(Spider(1, 3, X), 0, out=True)):
        frames = (step >> step.dagger()).frames(8)
        assert frames == frames[::-1]
        for frame in frames:
            spider, = (n for n in frame.box_nodes if n.box.draw_as_spider)
            legs = frame.box_cod_nodes if step.out else frame.box_dom_nodes
            leg, = (n for n in legs if n.j == spider.j
                    and n.i == (2 if step.out else 0))
            offset = frame.positions[leg].y - frame.positions[spider].y
            assert offset == (-.25 if step.out else .25)


def test_spider_steps_move_continuously_inside_a_diagram():
    X = Ty("X")

    def visible(drawing):
        nodes = {}
        for node, point in drawing.positions.items():
            if not node.kind.startswith("box-corner"):
                nodes.setdefault(node.data.get("j"), []).append((node, point))
        hidden = {j for j, box in enumerate(drawing.boxes)
                  if isinstance(box.color, tuple) and box.color[3] < 1e-3
                  or len({(round(p.x, 3), round(p.y, 3))
                          for _, p in nodes.get(j, ())}) == 1}
        return [point for j, pairs in nodes.items() if j not in hidden
                for node, point in pairs if node.kind != "box"
                or not drawing.boxes[j].draw_as_wires]

    def distance(a, b):
        points = [visible(d) for d in (a, b)]
        return max(min(abs(p.x - q.x) + abs(p.y - q.y) for q in other)
                   for one, other in (points, points[::-1]) for p in one)

    for step in (Fusing(Spider(1, 3, X), Spider(3, 1, X), 1),
                 EyePopping(X), EyePopping(X, loop=True),
                 LegCrossing(Spider(3, 1, X), 1),
                 LegCrossing(Spider(1, 3, X), 0, out=True)):
        n, m = len(step.dom.dom), len(step.dom.cod)
        above = Cap(X, X) @ X ** n >> X ** n @ Swap(X, X)
        below = X ** (m + 1) @ Box("f", X, X) >> Cup(X, X) @ X ** m
        for rewrite in (step, step.dagger()):
            layer, = (X @ rewrite @ X).whisker(
                left=above, right=below).inside
            for t, u in ((0, 1e-6), (.25, .25 + 1e-6), (.5 - 1e-6, .5 + 1e-6),
                         (.75, .75 + 1e-6), (1, 1 - 1e-6)):
                a, b = layer.frame(t), layer.frame(u)
                assert abs(a.width - b.width) < 1e-3
                assert abs(a.height - b.height) < 1e-3
                assert distance(a, b) < 1e-3


def test_phased_term_dagger_and_laws():
    """ The dagger kept the phases and the laws raised, S1-8 of #1072. """
    import numpy as np
    from discopy.quantum import zx
    diagram = zx.Z(1, 1, .25) >> zx.H >> zx.Z(1, 1, .125)
    term = diagram.to_term().desugar()
    for reverse in (term.dagger().eval(), diagram.converse()):
        assert np.allclose(
            reverse.eval().array, diagram.dagger().eval().array)
    for law in (
            "dagger_soundness", "beta", "exchange", "extrusion"):
        assert getattr(type(term), law)(term), law


def test_a_permutation_is_a_total_function():
    X = Ty("X")
    perm = Diagram.permutation([1, 2, 0], X @ X @ X)
    assert perm.is_cartesian
    assert (Swap(X, X) @ X >> X @ Swap(X, X)).is_cartesian


@pytest.mark.parametrize("top, bottom", [
    (Spider(1, 2, Ty("X")), Spider(2, 0, Ty("X"))),
    (Spider(0, 1, Ty("X")), Spider(1, 2, Ty("X"))),
    (Spider(0, 2, Ty("X")), Spider(2, 1, Ty("X")))])
def test_fusing_at_beside_a_wire(top, bottom):
    Y = Ty("Y")
    step = Fusing(top, bottom)
    assert Fusing.at(step.dom @ Y, 0) == step.whisker(right=Y)
    assert Fusing.at(Y @ step.dom, 0) == step.whisker(left=Y)
