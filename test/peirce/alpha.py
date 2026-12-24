import operator
from itertools import product

from pytest import raises

from discopy.peirce.alpha import *
from discopy.tensor import Tensor
from discopy.utils import AxiomError

p, q = Box("p"), Box("q")


def test_colours():
    assert p.colour == white and p.negative().colour == black
    assert (~p).colour == white and (~p).arg == p.negative()
    assert p.negative().negative() == p and (~p).negative().colour == black


def test_cut_changes_colour():
    with raises(AxiomError):
        Cut(p, dom=p.dom, cod=p.cod)
    assert Cut(p.negative()) == ~p


def test_dunders():
    assert p & q == p @ q
    assert p | q == ~(~p & ~q)
    assert p.relative_sum(q) == ~(~p >> ~q)
    assert p.par(q) == ~(~p @ ~q)


def test_model():
    for P, Q in product((False, True), repeat=2):
        M = Model(ar={"p": P, "q": Q})
        truth = lambda d: bool(M(d).array.all())
        assert truth(p & q) == (P and Q) and truth(p | q) == (P or Q)
        assert truth(~p) == (not P) and truth(~~p) == P
        assert truth(p.negative()) == (not P)
        assert truth(p.relative_sum(q)) == truth(p.par(q)) == (P or Q)
        assert isinstance(M(p), Tensor)
    assert Model(ar={"p": True}) != Model(ar={"p": False})
    assert Model(ar={"p": 1, "q": 0}) == Model(ar={"q": 0, "p": 1})


def test_cut_checks_both_boundaries():
    with raises(TypeError):
        Cut(p.negative(), cod=p.negative().cod)


def test_black_connectives_add_no_cuts():
    P, Q = p.negative(), q.negative()
    assert P | Q == P @ Q and P.par(Q) == P @ Q and P.relative_sum(Q) == P >> Q
    assert P & Q == ~(~P | ~Q)
    for value_p, value_q in product((False, True), repeat=2):
        M = Model(ar={"p": value_p, "q": value_q})
        assert M(P & Q).array.all() == (not value_p and not value_q)
        assert M(P | Q).array.all() == (not value_p or not value_q)


def test_str_reads_back():
    for term in (~p, ~~p, ~(p @ q), p | q, (p | q).negative()):
        assert eval(str(term), type(term).str_environment(term)) == term
    assert str(~p) == "~p" and str(~~p) == "~~p"


def test_cut_fields():
    assert set((~p).to_tree()) == {"factory", "arg", "dom", "cod"}
    assert (~p).dagger() == ~p.dagger() and (~p).dagger().dagger() == ~p
    assert Cut(p.negative()).rebuild(args=(
        q.negative(), )) == ~q
    with raises(ValueError, match="commutes with the dagger"):
        Cut(p.negative(), is_dagger=True)


def test_types_are_empty():
    assert Ty() == Ty.id(white) and Denial.Ty() == Denial.Ty.id(black)
    for build in (lambda: Ty.id(black), lambda: Ty("x")):
        with raises(TypeError):
            build()


def test_model_needs_a_region():
    from discopy import monoidal
    with raises(TypeError, match="region"):
        Model()(Diagram.id(Diagram.ob.id(monoidal.Colour("red"))))


P, Q = Prop("p"), Prop("q")


def formulas():
    from hypothesis import strategies as st
    return st.recursive(
        st.sampled_from([P, Q, Prop("r"), Top, Bottom]),
        lambda inner: st.one_of(
            inner.map(operator.invert),
            *(st.builds(f, inner, inner) for f in (
                operator.and_, operator.or_, operator.xor,
                operator.le, operator.ge, Iff))),
        max_leaves=6)


def diagrams():
    from hypothesis import strategies as st
    white_diagrams = st.recursive(
        st.sampled_from([p, q, Id()]),
        lambda inner: st.one_of(
            inner.map(operator.invert),
            st.builds(operator.and_, inner, inner),
            st.builds(operator.or_, inner, inner)),
        max_leaves=5)
    return st.builds(
        lambda d, negative: d.negative() if negative else d,
        white_diagrams, st.booleans())


def models():
    from hypothesis import strategies as st
    return st.builds(lambda *v: Model(ar=dict(zip("pqr", v))),
                     *3 * [st.booleans()])


def test_formula_dunders():
    assert ~P == Not(P) and P & Q == And(P)(Q) and P | Q == Or(P)(Q)
    assert P ^ Q == Not(Iff(P)(Q)) and (P <= Q) == Implies(P)(Q)
    assert (P >= Q) == Implies(Q)(P) and Iff(P, Q) == Iff(P)(Q)
    assert (P <= Q <= P) == (Q <= P)  # Python chains, as documented
    assert P < Q and not Q < P and sorted([Q, P]) == [P, Q]
    assert {P & Q: 1}[And(P)(Q)] == 1


def test_formula_printing():
    cases = {
        P & ~Q: ("p & ~q", r"p \wedge \neg q"),
        (P | Q) & P: ("(p | q) & p", r"(p \vee q) \wedge p"),
        P <= (Q <= P): ("p <= (q <= p)", r"p \to q \to p"),
        (P <= Q) <= P: ("(p <= q) <= p", r"(p \to q) \to p"),
        P ^ Q: ("p ^ q", r"\neg (p \leftrightarrow q)"),
        Iff(Top, Bottom): ("Iff(Top, Bottom)", r"\top \leftrightarrow \bot"),
        ~(P & Q): ("~(p & q)", r"\neg (p \wedge q)"),
        And(P): ("And(p)", r"\mathrm{And}(p)"),
        Not: ("Not", r"\mathrm{Not}")}
    for formula, (string, latex) in cases.items():
        assert str(formula) == string and formula.to_latex() == latex
        assert formula._repr_latex_() == f"${latex}$"
        assert eval(str(formula), Formula.str_environment(formula)) == formula
        assert eval(repr(formula), Formula.environment()) == formula


def test_formula_propositional_types():
    from discopy.utils import from_tree
    assert type((P & Q).to_diagram()) is Assertion
    assert type(p.to_formula()) is Prop
    assert from_tree((P <= ~Q).to_tree()) == (P <= ~Q)
    assert from_tree(And(P).to_tree()) == And(P)
    assert (P & Q).atoms() == [P, Q]
    with raises(TypeError):
        Prop(lambda r: r)
    with raises(ValueError):
        Connective("p")
    with raises(TypeError):
        Not(P, Q)
    with raises(TypeError):
        Not(Not)
    with raises(TypeError):
        And(P).eval(Model(ar={"p": True}))


def test_formula_diagrams():
    assert (P <= Q).to_diagram() == ~(p @ ~q)
    assert (P | Q).to_diagram() == ~(~p @ ~q) and Top.to_diagram() == Id()
    with raises(TypeError):
        Not.to_diagram()


def test_formula_agrees_with_its_diagram():
    from hypothesis import given, settings

    @settings(max_examples=100, deadline=None)
    @given(formulas(), models())
    def check(formula, model):
        assert formula.eval(model) == model(formula.to_diagram())
        assert eval(str(formula), Formula.str_environment(formula))\
            == formula
    check()


def test_diagram_agrees_with_its_formula():
    from hypothesis import given, settings

    @settings(max_examples=100, deadline=None)
    @given(diagrams(), models())
    def check(diagram, model):
        formula = diagram.to_formula()
        assert model(formula.to_diagram()) == model(diagram)
        assert formula.eval(model) == model(diagram)
    check()


def entails(M, rewrite):
    return all((M(layer.dom).array <= M(layer.cod).array).all()
               for layer in rewrite.inside)


white_graphs = [p, q, p @ ~q, ~(p @ q), ~~p, Id(Ty())]
inferences = [DoubleCutting(d) for d in white_graphs + [
    d.negative() for d in white_graphs]] + [Erasing(d) for d in white_graphs]\
    + [Inserting(d.negative()) for d in white_graphs] + [
        Iterating(d, e) for d in white_graphs for e in white_graphs[:4]] + [
        Iterating(d.negative(), e.negative()) for d in white_graphs[:3]
        for e in white_graphs[:3]]


def test_inferences_are_sound():
    for P, Q in product((False, True), repeat=2):
        M = Model(ar={"p": P, "q": Q})
        for step in inferences:
            assert entails(M, step), step
            assert entails(M, ~step), step
            side = p if step.dom.colour == white else p.negative()
            assert entails(M, side @ step @ side), step
            if step.dom.colour == black:
                assert entails(M, step.bubble()), step
            if not isinstance(step, (Erasing, Inserting)):
                assert M(step.dom) == M(step.cod), step
                assert entails(M, step.dagger()), step


def test_negative_reverses():
    for step in inferences:
        negative = step.negative()
        assert (negative.dom, negative.cod) == (
            step.cod.negative(), step.dom.negative())
        assert negative.negative() == step
        assert ((~step).dom, (~step).cod) == (~step.cod, ~step.dom)


def test_erase_and_insert_by_region():
    with raises(AxiomError):
        Erasing(p.negative())
    with raises(AxiomError):
        Inserting(p)
    assert Erasing(p).dagger().symbols == (">=", )
    assert Erasing(p).dagger().cod == p and Erasing(p).dagger().dagger() == Erasing(p)
    assert Inserting(p.negative()).dagger().dom == p.negative()
    assert Erasing(p).negative() == Inserting(p.negative())
    assert ((p @ Erasing(q)).dom, (p @ Erasing(q)).cod)\
        == (p @ q, p)


def test_reversible_inferences():
    for step in (DoubleCutting(p @ ~q), Iterating(p, ~q)):
        assert step.dagger().dagger() == step
        assert (step >> step.dagger()).cod == step.dom
    assert Iterating(p, q).dom == p @ ~q
    assert Iterating(p, q).cod == p @ ~(p @ q)
    assert DoubleCutting(p).dom == ~~p == Cut(Denial.Cut(p))


def test_deep_inference():
    step = (p.negative() @ DoubleCutting(q.negative())).bubble()
    layer, = step.inside
    assert layer.steps == (DoubleCutting(q.negative()), )
    assert (step.dom, step.cod) == (~(p @ ~~q), ~(p @ q))
    assert layer.frame(0) == step.dom.to_drawing()
    assert layer.frame(1) == step.cod.to_drawing()
    assert len(step.frames(2)) >= 3


def test_eliminate_double_cuts():
    for d in (~~~p, ~(p @ ~~(q @ ~~~~p)), ~~p @ ~~~~q, p @ q):
        proof = d.eliminate_double_cuts()
        assert proof.cod.find_double_cut() is None
        assert all(isinstance(step, DoubleCutting)
                   for layer in proof.inside for step in layer.steps)
        for P, Q in product((False, True), repeat=2):
            M = Model(ar={"p": P, "q": Q})
            assert M(proof.dom) == M(proof.cod)
    assert (~~~p).eliminate_double_cuts().cod == ~p
    assert (~(p @ ~~(q @ ~~~~p))).eliminate_double_cuts().cod\
        == ~(p @ q @ p)


def test_modus_ponens_gif():
    proof = Iterating(p, ~q, is_dagger=True)\
        >> p @ DoubleCutting(q) >> Erasing(p) @ q
    assert (proof.dom, proof.cod) == (p @ ~(p @ ~q), q)
    frames = proof.frames(2)
    assert frames[0] == proof.dom.to_drawing()
    assert frames[-1] == proof.cod.to_drawing()


def test_formula_has_no_double_cut():
    for formula in (P <= Q, Not(P) | Q, Not(P) <= Not(Q), (P <= Q) | P):
        diagram = formula.to_diagram()
        assert diagram.find_double_cut() is None, formula
        for a, b in product((False, True), repeat=2):
            M = Model(ar={"p": a, "q": b})
            assert formula.eval(M) == M(diagram)


def test_double_cut_inside_a_named_cut():
    named = Cut((p @ ~~q).negative(), name="c")
    proof = named.eliminate_double_cuts()
    assert len(proof.inside) == 1
    assert proof.cod == Cut((p @ q).negative(), name="c")


def test_foliated_frames_animate_every_inference():
    """ Each step of modus ponens moves through frames of its own, from the
    drawing of its domain to that of its codomain, so that two steps meet on
    one frame, and a double cut thins onto what it cuts, which keeps its
    size. """
    p, q = Box("p"), Box("q")
    proof = Iterating(p, ~q, is_dagger=True)\
        >> DoubleCutting(q).whisker(left=p) >> Erasing(p).whisker(right=q)
    frames = proof.frames(4, foliation=True)
    assert len(frames) == 1 + 4 * len(proof.inside)
    for k, layer in enumerate(proof.inside):
        start, *middle, end = frames[4 * k:4 * k + 5]
        assert start == layer.dom.foliation().to_drawing()
        assert end == layer.cod.foliation().to_drawing()
        assert all(frame not in (start, end) for frame in middle)
    from discopy.drawing.string import corners
    step = DoubleCutting(q)
    source, target = step.dom.to_drawing(), step.cod.to_drawing()
    thin = source.morph(target, .5)

    def box(drawing, name):
        drawing = drawing.framed()
        j, = (node.j for node in drawing.box_nodes if node.box.name == name)
        return corners(p for node, p in drawing.positions.items()
                       if node.kind.startswith("box-corner") and node.j == j)
    (x0, y0), (x1, y1) = box(source, "q")
    low, high = box(thin, "q")
    assert (high.x - low.x, high.y - low.y) == (x1 - x0, y1 - y0)
    for node, point in thin.positions.items():
        if node.kind == "box" and node.box.name in ("top", "bot"):
            assert low.x - .01 <= point.x <= high.x + .01
            assert low.y - .01 <= point.y <= high.y + .01
    from discopy.drawing.backend import Backend
    shrinking = source.morph(target, .25)
    assert all(Backend.wire_colour(node.x) == "none"
               for node in shrinking.nodes
               if node.kind in ("box_dom", "box_cod")
               and shrinking.boxes[node.j].name in ("top", "bot"))
