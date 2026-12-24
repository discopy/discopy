import operator
from itertools import product

from pytest import mark, raises

from discopy.peirce.alpha import black, white
from discopy.peirce.beta import *
from discopy.tensor import Dim

x = Ty("x")
R, S = Box("R", x, x), Box("S", x, x)


def test_coloured_wires():
    y = x.negative()
    for colour, C, typ in ((white, Assertion, x), (black, Denial, y)):
        for diagram in (
                C.Spider(1, 2, typ), C.Spider(2, 0, typ), C.Swap(typ, typ)):
            assert diagram.colour == colour
            assert diagram.negative().colour != colour
    with raises(TypeError):
        Swap(x, y)
    assert (~R).arg.dom == y and (~R).dom == x


def test_dunders():
    assert R & S == Spider(1, 2, x) >> R @ S >> Spider(2, 1, x)
    assert R | S == ~(~R & ~S)
    assert R.relative_sum(S) == ~(~R >> ~S)
    assert R.par(S) == ~(~R @ ~S)


def test_model():
    for r in product((0, 1), repeat=4):
        M = Model(ob={"x": 2}, ar={"R": r})
        assert M(~~R) == M(R) and M(R.negative()) == M(~R)
        assert (M(~R).array == ~M(R).array).all()
        assert (M(Id(x)) <= M(R)) == M(R).array.diagonal().all()


def test_empty_domain():
    M, start = Model(ob={"x": 0, "X": 0}, ar={"D": []}), Spider(0, 1, x)
    assert M(Spider(1, 2, x)).array.shape == (0, 0, 0)
    assert not M(start >> Spider(1, 0, x)).array
    X = Sort("X")
    D = (X >> Prop)("D")
    drinker = X.exists(lambda a: D(a) <= X.forall(lambda b: D(b)))
    assert not M(drinker.to_diagram()).array
    assert M((X.exists(lambda a: Top) <= drinker).to_diagram()).array
    Y = Sort("Y")
    Q = (Y >> Prop)("Q")
    some = (X >> Y).exists(lambda h: X.forall(lambda u: Q(h(u))))
    for n, expected in ((0, True), (1, False)):
        model = Model(ob={"X": n, "Y": 0}, ar={"Q": []})
        assert bool(model(some.to_diagram()).array) == expected


def test_axioms_hold():
    assert len(Model.axioms) == len(NPR) + 4
    for law in Model.axioms.values():
        for seed in range(9):
            assert law(model=Model(seed=seed)), (law.name, seed)


def test_axioms_reversed_fail():
    from discopy.testable import Inequation
    for region in (Assertion, Denial):
        instance = region.copying.canonical()
        assert not all(Inequation(*map(
            Model(seed=seed), (instance.cod, instance.dom)))
            for seed in range(9))


def test_rotated_cut():
    model = Model(ob={"x": 2}, ar={"R": [[1, 1], [0, 0]]})
    assert model((~R).r) == model(~R).r and model((~R).l) == model(~R).l
    assert (~R).r.up_to() == (~R).up_to().transpose()
    assert Assertion.rotate_contravariance_rigid(f=~R, g=~S)


def test_boundaries():
    from discopy.peirce.alpha import white
    R2, S2 = Box("R2", x @ x, x @ x), Box("S2", x @ x, x @ x)
    model = Model(ob={"x": 2}, ar={"R2": [1, 0] * 8, "S2": [1, 1, 0, 0] * 4})
    r, s = model(R2).array, model(S2).array
    assert (model(R2 & S2).array == (r & s)).all()
    assert (model(R2 | S2).array == (r | s)).all()
    p = Box("p", Ty.id(white), Ty.id(white))
    unit = Model(ar={"p": True})
    assert unit(p & p).array.all() and unit(p | ~p).array.all()
    assert Id().dom == Ty.id(white)


def test_flags():
    assert not R.is_deterministic and not R.is_affine
    assert not (~R).is_deterministic and not (~R).is_affine
    assert Box("f", x, x, is_deterministic=True).is_deterministic


def test_negative_keeps_flags():
    f = Box("f", x, x, is_deterministic=True, is_affine=True)
    assert f.negative().negative() == f and f.negative().is_deterministic


def test_cups_caps_traces():
    model = Model(ob={"x": 2}, ar={"R": [[1, 1], [0, 0]]})
    snake = x @ Assertion.caps(x, x) >> Assertion.cups(x, x) @ x
    assert model(snake) == model(Id(x))
    r = model(R).array.reshape(2, 2)
    assert (model((R @ x).trace()).array.reshape(2, 2) == r).all()


def test_unfuse_keeps_cuts():
    model = Model(ob={"x": 2}, ar={"R": [1, 0, 1, 1]})
    diagram = Spider(3, 2, x) >> ~R @ x
    assert isinstance(diagram.unfuse(), Diagram)
    assert model(diagram.unfuse()) == model(diagram)


def test_model_functor_default():
    model = Model(ob={"x": 2})
    assert model.functor()(Spider(1, 2, x)) == model(Spider(1, 2, x))


def test_permutations_keep_colours():
    model = Model(ob={"x": 2}, ar={"S": [1, 0, 1, 1, 0, 0, 1, 1] + 4 * [0, 1]})
    S = Box("S", x @ x, x @ x)
    swapped = S.permute(1, 0)
    assert swapped.cod == x @ x and swapped == S >> Swap(x, x)
    assert model(swapped) == model(S >> Swap(x, x))
    assert Assertion.from_cospan(x, [0], [0, 0]) == Spider(1, 2, x)
    y = Denial.Ty("y")
    assert Denial.permutation([1, 0], [y, y]).cod == y @ y


def test_sums_stay_peirce():
    S = Box("S", x, x)
    model = Model(ob={"x": 2}, ar={"R": [1, 0, 0, 0], "S": [0, 0, 0, 1]})
    assert isinstance(R + S, Sum) and isinstance((R + S).negative(), Diagram.Sum)
    assert model(R + S) == model(R) + model(S)
    assert model((R + S).negative()) == model(~(R + S))


def test_connectives_in_either_region():
    S = Box("S", x, x)
    for r, s in product(product((0, 1), repeat=4), repeat=2):
        model = Model(ob={"x": 2}, ar={"R": list(r), "S": list(s)})
        for d, e in ((R, S), (R.negative(), S.negative())):
            a, b = (model(f).array.astype(bool).reshape(2, 2) for f in (d, e))
            assert (model(d & e).array.reshape(2, 2) == (a & b)).all()
            assert (model(d | e).array.reshape(2, 2) == (a | b)).all()
            assert (model(d.relative_sum(e)).array.reshape(2, 2)
                    == (a[:, :, None] | b[None]).all(axis=1)).all()
            assert (model(d.par(e)).array.reshape(2, 2, 2, 2)
                    == (a[:, None, :, None] | b[None, :, None, :])).all()


def test_black_spiders_on_any_boundary():
    y = Denial.Ty("y")
    model = Model(ob={"y": 2})
    assert Denial.copy(y @ y).cod == y @ y @ y @ y
    assert Denial.copy(Denial.Ty()).dom == Denial.Ty()
    white_copy = Model(ob={"y": 2})(Denial.copy(y @ y).negative())
    assert model(Denial.copy(y @ y)) == white_copy.map(
        lambda v: not v, dtype=bool)


def test_empty_type_is_white():
    b = Box("b", Ty(), Ty())
    assert b.colour == white and (~b).colour == white
    assert (b @ R).colour == white
    model = Model(ar={"b": True})
    assert model(b).array.all() and not model(~b).array.any()


def test_black_connectives_add_no_cuts():
    Rb, Sb = R.negative(), S.negative()
    assert Rb | Sb == Rb.conjunction(Sb) and Rb & Sb == ~(~Rb | ~Sb)


def test_str_reads_back():
    for term in (~R, ~~R, (~R)[::-1], ~(R >> S), R | S):
        assert eval(str(term), type(term).str_environment(term)) == term
    assert str(~R) == "~R" and str((~R)[::-1]) == "~R[::-1]"


def test_cut_of_a_subclass():
    from discopy.utils import category

    @category
    class Gamma(Assertion):
        pass

    @category
    class GammaDenial(Denial):
        pass

    Gamma.Denial = GammaDenial.Denial = GammaDenial
    Gamma.Assertion = GammaDenial.Assertion = Gamma
    Gamma.ob.opposite, GammaDenial.ob.opposite = GammaDenial.ob, Gamma.ob

    y = Gamma.ob("x")
    box = Gamma.Box("R", y, y)
    assert isinstance(~box, Gamma.Cut) and issubclass(Gamma.Cut, Cut)
    assert isinstance((~box).arg, GammaDenial)
    assert (~box).negative().arg == box


X = Sort("X")
Rel, Pred, k = (X >> (X >> Prop))("R"), (X >> Prop)("S"), X("k")


def formulas(depth=3, variables=(), order=1):
    """ Closed formulas on R, S and k, quantifying over sorts of order 1
    and, for ``order`` above 1, over predicates of X. """
    from hypothesis import strategies as st
    individuals = [k, *(v for v in variables if v.cod == X)]
    predicates = [Pred, *(v for v in variables if v.cod == X >> Prop)]
    atoms = st.one_of(
        st.builds(lambda f, u: f(u), st.sampled_from(predicates),
                  st.sampled_from(individuals)),
        st.builds(Rel, st.sampled_from(individuals),
                  st.sampled_from(individuals)),
        st.builds(Eq, st.sampled_from(individuals),
                  st.sampled_from(individuals)),
        st.sampled_from([Top, Bottom]))
    if not depth:
        return atoms
    inner = formulas(depth - 1, variables, order)
    sorts = [X] + [X >> Prop] * (order > 1)

    def quantify(name, sort):
        var = Variable(f"v{len(variables)}", sort)
        return formulas(depth - 1, variables + (var, ), order).map(
            lambda body: Formula.logical(name, sort)(Lambda(var, body)))
    return st.one_of(
        atoms, inner.map(operator.invert),
        *(st.builds(f, inner, inner) for f in (
            operator.and_, operator.or_, operator.le, operator.xor)),
        st.sampled_from([(n, s) for n in ("Forall", "Exists")
                         for s in sorts]).flatmap(lambda pair: quantify(*pair)))


def models(sizes=(1, 2)):
    from hypothesis import strategies as st

    def model(n):
        return st.builds(
            lambda r, s, i: Model(ob={"X": n}, ar={
                "R": r, "S": s, "k": [j == i for j in range(n)]}),
            st.lists(st.booleans(), min_size=n * n, max_size=n * n),
            st.lists(st.booleans(), min_size=n, max_size=n),
            st.integers(0, n - 1))
    return st.sampled_from(sizes).flatmap(model)


def relations():
    from hypothesis import strategies as st
    leaves = [R, S, Id(x), black_id(x), Spider(1, 2, x) >> Spider(2, 1, x),
              x @ Assertion.caps(x, x) >> Assertion.cups(x, x) @ x,
              Spider(1, 0, x) >> Spider(0, 1, x),
              R[::-1]]
    return st.recursive(
        st.sampled_from(leaves), lambda inner: st.one_of(
            inner.map(operator.invert), inner.map(lambda d: d[::-1]),
            *(st.builds(f, inner, inner) for f in (
                operator.and_, operator.or_, operator.rshift,
                Diagram.relative_sum))), max_leaves=4)


def test_quantifiers_and_equality():
    u, v = Variable("u", X), Variable("v", X)
    assert Forall(X)(lambda u: Pred(u)) == Forall(X)(X(lambda u: Pred(u)))
    assert X.forall(lambda u: Pred(u)) == Forall(X)(lambda u: Pred(u))
    assert X.exists(lambda u: Pred(u)) == Exists(X)(lambda u: Pred(u))
    assert Forall(X, X)(lambda u, v: Rel(u, v)) == Forall(X)(
        lambda u: Forall(X)(lambda v: Rel(u, v)))
    assert Eq(u, v) == Eq(X)(u)(v) and Eq(X).cod == X >> (X >> Prop)
    assert Rel(u, v) == Rel(u)(v)
    higher = Forall(X >> Prop)(lambda P: Exists(X)(lambda u: P(u)))
    assert higher.cod == Prop and not higher.freevars
    with raises(TypeError):
        Forall(X, X)(lambda u: Pred(u))


def test_formula_printing():
    cases = {
        Forall(X)(lambda u: Rel(u, u) & ~Pred(u)): (
            "X.forall(lambda u: R(u, u) & ~S(u))",
            r"\forall u.\, R(u, u) \wedge \neg S(u)"),
        Exists(X)(lambda y: Pred(y) & Rel(y, k)): (
            "X.exists(lambda y: S(y) & R(y, k))",
            r"\exists y.\, S(y) \wedge R(y, k)"),
        Eq(k, k) <= Pred(k): ("Eq(k, k) <= S(k)", r"k = k \to S(k)"),
        Forall(X >> Prop)(lambda P: P(k)): (
            "(X >> Prop).forall(lambda P: P(k))", r"\forall P.\, P(k)"),
        Exists(X)(Pred): ("X.exists(S)", r"\exists\, S"),
        Eq(X): ("Eq(X)", r"\mathrm{Eq}"),
        Prop(lambda r: r & Prop("p")): ("Prop(lambda r: r & p)",
                                        r"\lambda r.\, r \wedge p")}
    for formula, (string, latex) in cases.items():
        assert str(formula) == string and formula.to_latex() == latex
        assert eval(str(formula), Formula.str_environment(formula)) == formula
        assert eval(repr(formula), Formula.environment()) == formula
    mortal, Thetis = (X >> Prop)("mortal"), X("Thetis")
    loves = (X >> (X >> Prop))("loves")
    assert Exists(X)(lambda y: mortal(y) & loves(y, Thetis))._repr_latex_()\
        == r"$\exists y.\, \mathrm{mortal}(y) \wedge "\
        r"\mathrm{loves}(y, \mathrm{Thetis})$"


def test_formula_normal_form():
    every = (X >> Prop)(lambda P: (X >> Prop)(
        lambda Q: Forall(X)(lambda u: P(u) <= Q(u))))
    term = every.nested()(Pred)(X(lambda u: Rel(u, k)).nested())
    assert term.normal_form() == Forall(X)(lambda u: Pred(u) <= Rel(u, k))
    prop_term = Prop(lambda r: r & Prop("p"))(Prop("q"))
    assert prop_term.normal_form() == Prop("q") & Prop("p")
    assert prop_term.eval(Model(ar={"p": 1, "q": 1})).array.all()
    assert type((Prop("p") & Prop("q")).to_diagram()) is Assertion
    assert isinstance((Prop("p") & Prop("q")).eval(), Syntax)


def test_formula_to_diagram_splits():
    formula = X(lambda u: X(lambda v: Rel(u, v)))
    assert formula.to_diagram().dom == Ty("X", "X")
    relation = formula.to_diagram(dom=Ty("X"), cod=Ty("X"))
    model = Model(ob={"X": 2}, ar={"R": [1, 1, 0, 1]})
    assert model(relation) == model(Box("R", Ty("X"), Ty("X")))
    with raises(ValueError):
        formula.to_diagram(dom=Ty("Y"))


def test_first_order_agrees_with_its_diagram():
    from hypothesis import given, settings

    @settings(max_examples=60, deadline=None)
    @given(formulas(), models())
    def check(formula, model):
        assert formula.eval(model) == model(formula.to_diagram())
        assert eval(str(formula), Formula.str_environment(formula))\
            == formula
    check()


def test_higher_order_agrees_with_its_diagram():
    from hypothesis import given, settings

    @settings(max_examples=30, deadline=None)
    @given(formulas(depth=2, order=2), models())
    def check(formula, model):
        assert formula.eval(model) == model(formula.to_diagram())
    check()


def test_third_order():
    Quantifier = (X >> Prop) >> Prop
    nonempty = Forall(Quantifier)(lambda Q: Q(Pred) | ~Q(Pred))
    some = Exists(Quantifier)(lambda Q: Forall(X >> Prop)(
        lambda P: Iff(Q(P), Exists(X)(lambda u: P(u)))))
    for n in (1, 2):
        model = Model(ob={"X": n}, ar={"S": [1] * n})
        assert nonempty.eval(model).array.all()
        assert some.eval(model).array.all()
    model = Model(ob={"X": 1}, ar={"S": [1]})
    assert model(some.to_diagram()).array.all()


def test_function_variables_read_back():
    Y = Sort("Y")
    Q = (Y >> Prop)("Q")
    formula = (X >> Y).exists(lambda h: X.forall(lambda u: Q(h(u))))
    diagram = formula.to_diagram()
    read_back = diagram.to_formula().to_diagram()
    for n, q in ((1, [1]), (3, [0, 0, 1]), (3, [0, 0, 0])):
        model = Model(ob={"X": 2, "Y": n}, ar={"Q": q})
        assert bool(model(read_back).array) == any(q)
        assert bool(model(diagram).array) == any(q)


def test_kappa_applied_to_an_abstraction_reads_back():
    a = Sort("a")
    c0, c1 = a("c0"), a("c1")
    f = (a >> a)(lambda x0: c0)
    formula = f(a(lambda x0: c1))
    assert str(formula) == "(a >> a)(lambda x0: c0)(lambda x0: c1)"
    assert f(lambda x0: c1) == formula
    assert eval(str(formula), Formula.str_environment(formula)) == formula


def test_diagram_agrees_with_its_formula():
    from hypothesis import given, settings, strategies as st

    @settings(max_examples=60, deadline=None)
    @given(relations(), models(), st.booleans())
    def check(diagram, model, negative):
        diagram = diagram.negative() if negative else diagram
        model = Model(ob={"x": model.ob["X"]}, ar=model.ar | {
            "S": model.ar["R"]})
        formula = diagram.to_formula()
        assert model(formula.to_diagram(dom=diagram.dom, cod=diagram.cod))\
            == model(diagram)
    check()


def test_simplify_fuses_the_lines_of_identity_of_every_region():
    E, P = Ty("E"), Box("P", Ty("E", "E"), unit)
    line = Spider(0, 1, E) >> Spider(1, 2, E) >> P
    diagram = line @ ~(line @ ~line)
    simplified = diagram.simplify()
    assert str(simplified) == "Cap(E, E) >> P >> ~(Cap(E, E) >> P"\
        " >> ~(Cap(E, E) >> P))"
    assert simplified.up_to() == diagram.up_to()
    named, = Cut(line.negative(), name="c", data=1).simplify().boxes
    assert (named.name, named.data) == ("c", 1)
    branch = Spider(0, 2, E) >> ~P
    assert str(branch.simplify()) == "Spider(0, 1, E) >> ~(Spider(1, 2, E) >> P)"


def test_simplify_keeps_converse():
    y = Ty("y")
    Q = Box("Q", x @ y, x)
    assert R[::-1].simplify() == R[::-1]
    assert (R >> R[::-1]).simplify() == R >> R[::-1]
    assert (~R[::-1]).simplify() == ~R[::-1]
    assert Q[::-1].simplify() == Q[::-1]
    M = Model(ob={"x": 2}, ar={"R": [[1, 1], [0, 0]]})
    assert M(R[::-1].simplify()) == M(R[::-1])


def test_spiders_cups_and_caps_read_back():
    u = Ty("X")
    for diagram in (Spider(2, 3, u), Assertion.cups(u, u), Assertion.caps(u, u),
                    Swap(u, u), Spider(0, 0, u), ~Id(u)):
        formula = diagram.to_formula()
        for n in (1, 2):
            model = Model(ob={"X": n})
            assert model(formula.to_diagram(
                dom=diagram.dom, cod=diagram.cod)) == model(diagram)
            assert formula.eval(model) == model(formula.to_diagram())
    assert str(Assertion.cups(u, u).to_formula())\
        == "X(lambda x0: X(lambda x1: Eq(x0, x1)))"


def test_model_of_formulas():
    assert Model(ob={"Prop": 3}).dim("Prop") == 2
    u, v = Variable("u", X), Variable("v", X)
    model = Model(ob={"X": 2}, ar={"S": [1, 0]})
    tensor = Pred(u).eval(model, context=[v, u])
    assert tensor.dom == Dim(2, 2)
    assert tensor.array.reshape(2, 2).astype(int).tolist() == [[1, 0], [1, 0]]


def test_inferences_on_relations():
    R, S = Box("R", x, x), Box("S", x, x)
    steps = [DoubleCutting(R), DoubleCutting(R.negative()), DoubleCutting(R & ~S),
             Erasing(R), Erasing(R & S), Inserting(R.negative()),
             Iterating(R, S), Iterating(R, ~S, is_dagger=True),
             Iterating(R.negative(), S.negative())]
    assert Erasing(R).cod == Spider(1, 0, x) >> Spider(0, 1, x)
    assert Iterating(R, S).cod == R & ~(R & S)
    for n in (1, 2):
        relations = list(product((0, 1), repeat=n * n))[::1 if n < 2 else 3]
        for r, s in product(relations, repeat=2):
            M = Model(ob={"x": n}, ar={"R": r, "S": s})
            for step in steps + [~step for step in steps]:
                assert all((M(layer.dom).array <= M(layer.cod).array).all()
                           for layer in step.inside), step
            for step in steps:
                if not isinstance(step, (Erasing, Inserting)):
                    assert M(step.dom) == M(step.cod), step


def test_double_cuts_of_formulas():
    X = Sort("X")
    P, Q = (X >> Prop)("P"), (X >> Prop)("Q")
    clean = Forall(X)(lambda v: P(v) <= Q(v)).to_diagram()
    assert clean.find_double_cut() is None
    twice = Forall(X)(lambda v: ~~(P(v) <= Q(v))).to_diagram()
    proof = twice.eliminate_double_cuts()
    assert type(proof) is Rewrite and proof.cod == clean
    layer, = proof.inside
    assert layer.frame(0) == twice.to_drawing()


def test_extend_is_sound():
    x = Ty("x")
    d, h = Box("D", x, Ty()), Box("H", x, Ty())
    step = Extending(d, h)
    for n in (1, 2, 3):
        for D, H in product(product((0, 1), repeat=n), repeat=2):
            M = Model(ob={"x": n}, ar={"D": list(D), "H": list(H)})
            assert (M(step.dom).array <= M(step.cod).array).all()
    assert step.dagger().symbols == (">=", )
    assert step.dagger().dagger() == step


def test_extend_grows_around_the_cut():
    """ The line of identity that Extending adds grows from a point outside
    the cut beside it, so that no node that ends outside the cut ever
    enters it. """
    from discopy.drawing.string import Node, corners
    x = Ty("x")
    step = Extending(Box("D", x, Ty()), Box("H", x, Ty()))
    target = step.cod.foliation().to_drawing().framed()
    move = step.dom.foliation().to_drawing().morphing(target)

    def key(node):
        return node.kind, node.data.get("i"), node.data.get("j")
    end = {key(node): p for node, p in target.positions.items()}
    for top, bottom in target.closings().items():
        low, high = corners(target.positions[Node(f"box-corner-{c}", j=n.j)]
                            for n in (top, bottom) for c in ("00", "11"))

        def inside(p, low=low, high=high):
            return low.x < p.x < high.x and low.y < p.y < high.y
        for t in (.7, .8, .9):
            frame = move(t)
            assert not any(
                inside(p) for node, p in frame.positions.items()
                if key(node) in end and not inside(end[key(node)]))


def test_no_wire_ends_on_nothing():
    """ While Extending morphs, a spider whose dot is hidden has no wire
    drawn to it, or two or more that meet there as one wire through it,
    never one that would end on nothing. """
    from discopy.drawing.backend import Backend
    x = Ty("x")
    step = Extending(Box("D", x, Ty()), Box("H", x, Ty()))
    move = step.dom.foliation().to_drawing().morphing(
        step.cod.foliation().to_drawing())
    for k in range(1, 24):
        frame = move(k / 24)
        for node in frame.box_nodes:
            if not node.box.draw_as_spider or node.box.color != "none":
                continue
            wires = [
                (u, v) for port in frame.graph.nodes
                if port.data.get("j") == node.j and port.kind != "box"
                for u, v in (*frame.graph.in_edges(port),
                             *frame.graph.out_edges(port))
                if node not in (u, v) and Backend.wire_colour(
                    getattr(u, "x", None) or v.x) != "none"
                and abs(frame.positions[u].x - frame.positions[v].x)
                + abs(frame.positions[u].y - frame.positions[v].y) > .01]
            assert len(wires) != 1


def test_lemmas():
    """ Six of the eight iterations and both projections are proved, each
    unfolded by the functor that sends a step to its proof into a rewrite of
    axioms, sound step by step in seeded models. """
    from discopy import rewrite

    def unfold(step):
        proof = getattr(step, "proof", None)
        return step if proof is None else F(proof.cod)
    F = rewrite.Functor(ar_map=unfold)
    y = Ty("y")
    d, e = Box("d", x, y), Box("e", x, y)
    derived = 0
    for d_, e_ in ((d, e), (d.negative(), e.negative())):
        steps = [Projecting(d_, e_)] + [
            Iterating(d_, into, is_dagger=is_dagger)
            for is_dagger in (False, True) for into in (None, e_)]
        for step in steps:
            if step.proof is None:
                continue
            derived += 1
            assert step.proof.terms[0] == step
            proof = F(step)
            assert (proof.dom, proof.cod) == (step.dom, step.cod)
            assert all(isinstance(layer.steps[0], (Copying, Discarding))
                       or layer.steps[0].name in Diagram.axioms for layer in proof.inside)
            for seed in range(6):
                model = Model(seed=seed)
                for layer in proof.inside:
                    assert model(layer.dom) <= model(layer.cod)
    assert derived == 8
    assert Iterating(d, into=e).dagger().proof is None


def test_halo_takes_the_colour_of_its_region():
    """ With smooth wires, the leg of a spider or the strand over of a braid
    is drawn over a halo that hides what it passes over, in the colour of the
    region it lies in: black in a black region, where a white one would show
    as a square on the white spider, the colour a red region is painted in,
    and white on a page with no colour, even under a leg of another colour.
    A leg between two colours hides nothing, so it has no halo. """
    from discopy import braided, hypergraph
    from discopy.drawing.backend import Matplotlib
    from discopy.monoidal import Colour

    def halos_and_regions(diagram):
        backend = Matplotlib()
        diagram.draw(backend=backend, smooth_wires=True, show=False)
        patches = backend.axis.patches
        return ({patch.get_edgecolor() for patch in patches
                 if patch.get_linewidth() == 7 * backend.linewidth},
                {patch.get_facecolor() for patch in patches
                 if (patch.get_gid() or "").startswith("region")})
    x, red = Ty("X"), Colour("red")
    halos, _ = halos_and_regions(~(Spider(0, 1, x) >> Spider(1, 0, x)))
    assert halos == {(0, 0, 0, 1)}
    X = hypergraph.Ty(hypergraph.Ty.Atom("x", dom=red, cod=red))
    halos, regions = halos_and_regions(
        hypergraph.Spider(1, 2, X) >> hypergraph.Spider(2, 1, X))
    assert halos == regions and len(halos) == 1
    X = hypergraph.Ty("x")
    X.inside[0].bubble_colour = "red"
    halos, _ = halos_and_regions(
        hypergraph.Spider(1, 2, X) >> hypergraph.Spider(2, 1, X))
    assert halos == {(1, 1, 1, 1)}
    Y = braided.Ty(braided.Ty.Atom("x", dom=red, cod=red))
    halos, regions = halos_and_regions(braided.Braid(Y, Y))
    assert halos == regions and len(halos) == 1
    step = braided.BraidSliding(braided.Box("f", Y, Y), Y)
    backend = Matplotlib()
    backend.draw_drawing(step.frame(.5).framed())
    assert {patch.get_edgecolor() for patch in backend.axis.patches
            if patch.get_linewidth() > 2 * backend.linewidth} == regions
    Z = hypergraph.Ty(
        hypergraph.Ty.Atom("x", dom=red, cod=Colour("blue")))
    halos, regions = halos_and_regions(hypergraph.Spider(1, 1, Z))
    assert not halos and len(regions) == 2


@mark.slow
def test_drinker():
    """ The drinker's paradox from the premise that the domain is not
    empty, ``∃x ⊤ ⊢ ∃x (D(x) → ∀y D(y))``, proved from the blank sheet: a
    proof of ``l ⊢ T`` by excluded middle on ``G = l & ~T``, sound step by
    step in every model of 0 to 3 elements, the gif of the docs. """
    X = Sort("X")
    D = (X >> Prop)("D")
    some = X.exists(lambda x: Top)
    drinker = X.exists(lambda x: D(x) <= X.forall(lambda y: D(y)))
    theorem = some <= drinker

    x, I, d = Ty("X"), Id(Ty()), D.to_box()
    l, T = some.to_diagram(), drinker.to_diagram()
    start, discard, copy = Spider(0, 1, x), Spider(1, 0, x), Spider(1, 2, x)
    E, A, G = start >> ~d, ~(start >> ~d), l @ ~T

    refute_G = (  # l, ~T |- false, inside the cut of ~(G & ~G)
        l @ Iterating(~T)
        >> l @ ~T @ Erasing(E).whisker(left=d).bubble()
        .whisker(left=start.negative()).bubble()
        >> Extending(discard, ~(d @ E)) @ A
        >> (DoubleCutting(d @ E) @ A).whisker(
            left=start >> copy >> discard @ x)
        >> Assertion.copy_counitality.instance(x)[0]
        .whisker(left=start, right=d @ E) @ A
        >> Erasing(start >> d) @ E @ A
        >> Iterating(E, into=I, is_dagger=True)
        >> Erasing(E) @ ~I)
    l_entails_T = (  # excluded middle ~(G & ~G), refute G, unwrap T
        l @ DoubleCutting(I, is_dagger=True)
        >> l @ (Inserting(G.negative()) @ ~I.negative()).bubble()
        >> l @ Iterating(G.negative(), into=I.negative()).bubble()
        >> l @ (G.negative() @ refute_G.bubble()).bubble()
        >> l @ (G.negative() @ DoubleCutting(I.negative())).bubble()
        >> Iterating(l, into=~T, is_dagger=True)
        >> l @ DoubleCutting(T) >> Erasing(l) @ T)
    proof = (  # from the blank sheet to ~(l & ~T)
        DoubleCutting(I, is_dagger=True)
        >> (Inserting(l.negative()) @ (~I).negative()).bubble()
        >> Iterating(l.negative(), into=I.negative()).bubble()
        >> (l.negative() @ l_entails_T.bubble()).bubble())
    assert proof.dom == I and proof.cod == theorem.to_diagram()
    for n in (0, 1, 2, 3):
        for bits in product((0, 1), repeat=n):
            M = Model(ob={"X": n}, ar={"D": list(bits)})
            assert all(M(layer.dom) <= M(layer.cod) for layer in proof.inside)
            assert M(proof.cod).array
    assert not Model(ob={"X": 0}, ar={"D": []})(drinker.to_diagram()).array
    proof.to_gif(
        captions=[f"$\\vdash {theorem.to_latex()}$", *proof.captions,
                  f"${theorem.to_latex()}$"],
        foliation=True, figsize=(6, 6), timestep=1200,
        doctest="docs/_static/peirce/drinker.gif")


def test_headline_to_lean():
    """ discolean/DisCoLean/Statements/Peirce.lean defines as ``Headline``
    what the parse of the headline of beta prints. """
    import doctest
    from pathlib import Path
    from discopy.peirce import beta
    printed, = (
        example.want for example in doctest.DocTestParser().get_examples(
            beta.__doc__) if "formula.to_lean(" in example.source)
    lean = Path(__file__).parents[2] / "discolean" / "DisCoLean"\
        / "Statements" / "Peirce.lean"
    text = lean.read_text(encoding="utf-8")
    _, statement = text.split("def Headline (S : Signature) : Prop :=\n")
    statement, _ = statement.split("\n\n", 1)
    assert printed.split() == statement.split()


@mark.slow
def test_headline_from_bobcat():
    """ Bobcat's parse of the headline prints the statement of the docs. """
    import doctest
    from pytest import importorskip
    importorskip("torch")
    importorskip("transformers")
    from discopy.lambek.bobcat import Parser
    from discopy.montague import Lexicon
    from discopy.peirce import beta
    printed, = (
        example.want for example in doctest.DocTestParser().get_examples(
            beta.__doc__) if "formula.to_lean(" in example.source)
    derivation = Parser.from_pretrained().derive(
        "Diagrams are a sound and complete axiomatisation of first-order "
        "logic")
    formula, = Lexicon().readings(derivation.conjoin())
    assert formula.to_lean(ob={"E": "Calculus S"}).split() == printed.split()


def test_to_lean_unapplied_logical_constant():
    p, X = Prop("p"), Sort("X")
    K = ((Prop >> Prop) >> Prop)("K")
    assert K(Not).to_lean() == "K Not"
    assert (And(p).to_lean(), Or(p).to_lean(), Iff(p).to_lean())\
        == ("And p", "Or p", "Iff p")
    assert Implies(p).to_lean() == "(fun a b : Prop => a → b) p"
    assert (Exists(X).to_lean(), Eq(X).to_lean()) == ("Exists", "Eq")
    assert Forall(X).to_lean() == "fun P : (X → Prop) => ∀ x : X, P x"
    assert Forall(Sort("P")).to_lean()\
        == "fun P0 : (P → Prop) => ∀ x : P, P0 x"
    assert (Prop("Not") & p).to_lean() == "«atom:Not» ∧ p"


def test_unfuse_and_foliation_keep_a_cut_as_it_is():
    x = Ty("x")
    R = Box("R", x, x)
    d = (~R).rotate()
    assert d.unfuse() == d and d.foliation() == d
    M = Model(ob={"x": 2}, ar={"R": [[1, 1], [0, 0]]})
    assert M(d.unfuse()) == M(d) == M(d.foliation())
    named = Cut(Spider(1, 3, x).negative(), name="c", data=1)
    for box in (*named.unfuse().boxes, *named.foliation().boxes):
        assert (box.name, box.data) == ("c", 1)


def test_shadowed_outer_binder_keeps_its_wire():
    X = Sort("X")
    R = (X >> (X >> Prop))("R")
    F = X(lambda x: X(lambda x: R(x, x)))
    G = X(lambda y: X(lambda x: R(x, x)))
    M = Model(ob={"X": 2}, ar={"R": [[1, 0], [0, 0]]})
    assert len(F.to_diagram().dom) == 2
    assert F.eval(M) == G.eval(M) == M(F.to_diagram())
