from itertools import product

import numpy as np
from pytest import raises

from discopy import hypergraph, monoidal, peirce, python
from discopy.peirce.temporal import (
    Assertion, Box, Branching, Diagram, Eventually, Forever, Functor,
    Greatest, Least, Line, Model, Necessary, Next, Possible, SomeNext,
    Spider, Ty, Until, WeakUntil, lasso, occurrences)
from discopy.utils import AxiomError

x = Ty("x")
R = Box("R", x, x)


def successor(prefix, cycle):
    """ The next time point of each, read off the lasso by hand. """
    size = prefix + cycle
    return [t + 1 if t + 1 < size else prefix for t in range(size)]


def test_modalities_keep_their_type_in_both_regions():
    for modality in Necessary, Possible:
        for d in R, R.negative():
            assert isinstance(modality(d), modality)
            assert modality(d).region is d.region


def test_fixed_points_on_a_lasso_with_a_strict_gap():
    # The cycle never sees a, but b holds throughout it, so only the
    # greatest fixed point of a | (b & Next(z)) contains the cycle.
    M = Model(ob={"T": 3, "x": 1}, ar={
        "Next": lasso(1, 2), "a": [1, 0, 0], "b": [0, 1, 1]})
    gap = Model.least_below_greatest(M)
    assert gap
    least, greatest = gap.terms
    assert least.array.reshape(-1).tolist() == [True, False, False]
    assert greatest.array.all()
    for law in (Model.least_unfolding, Model.greatest_unfolding,
                Model.least_rolling, Model.greatest_rolling,
                Model.least_diagonal, Model.greatest_diagonal,
                Model.least_duality, Model.greatest_duality,
                Model.until_standard, Model.weak_until_standard,
                Model.until_expansion, Model.weak_until_expansion,
                Model.weak_until_by_until, Model.until_by_weak_until,
                Model.until_negation):
        assert law(M), law


def test_next_is_the_value_at_the_successor():
    rng = np.random.default_rng(0)
    for n, prefix, cycle in product((1, 2), (0, 1, 2), (1, 2, 3)):
        size, nxt = prefix + cycle, successor(prefix, cycle)
        r = rng.random((size, n, n)) < .5
        M = Model(ob={"T": size, "x": n}, ar={
            "R": r, "Next": lasso(prefix, cycle)})
        for d, expected in (
                (Next(R), r[nxt]), (Next(Next(R)), r[nxt][nxt]),
                (~Next(R), ~r[nxt]), (Next(~R), ~r[nxt]),
                (R & Next(R), r & r[nxt]), (R | Next(R), r | r[nxt]),
                (R >> Next(R), (r.astype(int) @ r[nxt].astype(int)) > 0)):
            assert (M(d).array.reshape(size, n, n) == expected).all(), d


def test_next_after_the_cycle_comes_back():
    # A prefix of two time points, then a cycle of one: p holds once, at the
    # second time point, and never again.
    p = Box("p", Ty(), Ty())
    M = Model(ob={"T": 3}, ar={"p": [0, 1, 0], "Next": lasso(2, 1)})
    assert M(Next(p)).array.astype(int).tolist() == [1, 0, 0]
    for prefix, cycle in ((1, 0), (-1, 2)):
        with raises(ValueError):
            lasso(prefix, cycle)


def test_laws_need_a_functional_successor():
    # A control: with no successor at the last time point, ``Next`` is
    # vacuously true there, and so is ``Next`` of the cut.
    p = Box("p", Ty(), Ty())
    M = Model(ob={"T": 2}, ar={"p": [0, 1], "Next": [[0, 1], [0, 0]]})
    assert M(Next(~p)).array.tolist() == [False, True]
    assert M(~Next(p)).array.tolist() == [False, False]


def until(p, q, nxt, weak):
    """ p U q (or p W q) at each time point, by walking the lasso by hand. """
    def at(t):
        seen = set()
        while t not in seen:
            if q[t]:
                return True
            if not p[t]:
                return False
            seen.add(t)
            t = nxt[t]
        return weak
    return [at(t) for t in range(len(p))]


def test_loops_are_until_and_weak_until():
    p, q = Box("p", Ty(), Ty()), Box("q", Ty(), Ty())
    rng = np.random.default_rng(0)
    for prefix, cycle in product((0, 1, 2, 3), (1, 2, 3)):
        size, nxt = prefix + cycle, successor(prefix, cycle)
        for _ in range(8):
            vp, vq = rng.random((2, size)) < .6
            M = Model(ob={"T": size}, ar={
                "p": vp, "q": vq, "Next": lasso(prefix, cycle)})
            for kind, weak in ((Least, False), (Greatest, True)):
                loop, expected = kind(lambda Z: q | (p & Next(Z))), until(
                    vp, vq, nxt, weak)
                assert M(loop).array.reshape(-1).tolist() == expected
                assert M(~loop).array.reshape(-1).tolist() == [
                    not v for v in expected]


def test_least_and_greatest_differ_when_q_never_comes():
    # The witness: p holds forever and q never, so p U q fails everywhere
    # and p W q holds everywhere.
    p, q = Box("p", Ty(), Ty()), Box("q", Ty(), Ty())
    M = Model(ob={"T": 3}, ar={
        "p": [1, 1, 1], "q": [0, 0, 0], "Next": lasso(1, 2)})
    assert M(Least(lambda Z: q | (p & Next(Z)))).array.tolist() == [False] * 3
    assert M(Greatest(lambda Z: q | (p & Next(Z)))).array.tolist()\
        == [True] * 3


def test_nested_loops_reach_the_outer_line():
    # νY. μZ. (p & Next(Y)) | Next(Z): p holds infinitely often. The line of
    # Y goes through the border of the inner loop.
    p = Box("p", Ty(), Ty())
    infinitely_often = Greatest(
        lambda Y: Least(lambda Z: (p & Next(Y)) | Next(Z)))
    for values, expected in (([1, 0, 0], [0, 0, 0]), ([0, 0, 1], [1, 1, 1])):
        M = Model(ob={"T": 3}, ar={"p": values, "Next": lasso(1, 2)})
        assert M(infinitely_often).array.astype(int).tolist() == expected
    inner, = infinitely_often.arg.boxes[-1:]
    assert len(inner.dom) == 1 and isinstance(inner.dom.inside[0], Line)
    print_form = "Greatest(lambda Z: Least(lambda Z1: ~(~(p >> Next(Z)) >> "\
        "~Next(Z1))))"
    assert str(infinitely_often) == print_form
    assert eval(print_form, globals() | {"p": p}) == infinitely_often
    names = {"peirce": peirce, "hypergraph": hypergraph, "monoidal": monoidal,
             "python": python}
    assert eval(repr(infinitely_often), names) == infinitely_often
    # A loop that does not use its line unfolds to its body.
    assert Least(lambda Z: Least(lambda Y: Next(Y))).unfold()\
        == Least(lambda Y: Next(Y))


def test_the_line_branches_as_a_line_of_identity():
    p = Box("p", Ty(), Ty())
    loop = Least(lambda Z: Next(Z) | (p & Next(Z)))

    def spiders(diagram):
        for box in diagram.boxes:
            yield from (s for arg in box.args for s in spiders(arg))
            if isinstance(box, Diagram.Spider):  # in either region
                yield box
    spiders = list(spiders(loop.arg))
    assert [(len(s.dom), len(s.cod)) for s in spiders] == [(1, 2)]
    assert len(list(occurrences(loop.arg))) == 2
    # Two occurrences are the same loop: Next(Z) | (p & Next(Z)) == Next(Z).
    for values in product((0, 1), repeat=3):
        M = Model(ob={"T": 3}, ar={"p": values, "Next": lasso(1, 2)})
        assert M(loop) == M(Least(lambda Z: Next(Z)))


def test_loops_are_guarded_and_positive():
    p = Box("p", Ty(), Ty())
    for kind, body in product((Least, Greatest), (
            lambda Z: Z, lambda Z: p | Z, lambda Z: ~~Z, lambda Z: ~Next(Z),
            lambda Z: Next(~Z) & p)):
        with raises(AxiomError):
            kind(body)
    for body in (lambda Z: Next(Z), lambda Z: ~~Next(Z),
                 lambda Z: Next(~~Z), lambda Z: p,
                 lambda Z: Least(lambda Y: Next(Z | Y))):
        Greatest(body)
    # The body of a loop given as a diagram starts with its line.
    with raises(AxiomError, match="starts with its line"):
        Least(Next(p))
    with raises(AxiomError, match="starts with its line"):
        Least(Greatest(lambda Z: Next(Z)).arg)


def test_a_loop_through_a_telling_or_a_question_is_refused():
    # A telling is a cut for a liar: its body is not monotone in the loop.
    for modality in (Assertion.Tell, Assertion.Ask):
        for kind in (Least, Greatest):
            with raises(AxiomError, match="not monotone"):
                kind(lambda Z, modality=modality: modality(
                    Next(Z), agent=Ty()))


def test_a_functor_maps_the_body_of_a_loop():
    p, q = Box("p", Ty(), Ty()), Box("q", Ty(), Ty())
    F = Functor({}, {p: q}, dom=Assertion, cod=Assertion)
    assert F(Least(lambda Z: p | Next(Z))) == Least(lambda Z: q | Next(Z))
    assert F(Until(p, q)) == Until(q, q) and F(~p) == ~q
    assert F(Least(lambda Z: ~~Next(Z))) == Least(lambda Z: ~~Next(Z))
    assert F(Greatest(lambda Z: p & Next(Z)))\
        == Greatest(lambda Z: q & Next(Z))
    assert F(Least(lambda Z: Next(Z) & Next(Z)))\
        == Least(lambda Z: Next(Z) & Next(Z))
    assert F(Greatest(lambda Z: Least(lambda Y: Next(p & Y & Z))))\
        == Greatest(lambda Z: Least(lambda Y: Next(q & Y & Z)))
    R, S = Box("R", x, x), Box("S", x, x)
    G = Functor({x: x}, {R: S}, dom=Assertion, cod=Assertion)
    assert G(Greatest(lambda Z: R & Next(Z), x, x))\
        == Greatest(lambda Z: S & Next(Z), x, x)


def test_a_rotated_variable_with_wires_is_refused():
    # A rotation is the converse, which a loop refuses on a variable.
    for body in (lambda Z: R | Next(Z.r), lambda Z: R | Next(Z.l)):
        with raises(ValueError, match="no converse of a variable"):
            Least(body, x, x)
    p = Box("p", Ty(), Ty())
    assert Least(lambda Z: p | Next(Z.r)) == Least(lambda Z: p | Next(Z))


def test_the_unfolding_of_a_daggered_loop():
    y = Ty("y")
    f = Box("f", x, y)
    rng = np.random.default_rng(0)
    M = Model(ob={"T": 3, "x": 2, "y": 3}, ar={
        "f": rng.random((3, 2, 3)) < .5, "Next": lasso(1, 2)})
    for kind in (Least, Greatest):
        loop = kind(lambda Z: f | Next(Z), x, y)[::-1]
        for times in range(3):
            assert loop.unfold(times).dom == loop.dom
            assert M(loop.unfold(times)) == M(loop)


def test_the_dagger_of_a_loop_is_its_converse():
    y = Ty("y")
    f = Box("f", x, y)
    rng = np.random.default_rng(0)
    for kind in (Least, Greatest):
        loop = kind(lambda Z: f | Next(Z), x, y)
        M = Model(ob={"T": 3, "x": 2, "y": 3}, ar={
            "f": rng.random((3, 2, 3)) < .5, "Next": lasso(1, 2)})
        assert (M(loop[::-1]).array.reshape(3, 3, 2)
                == M(loop).array.reshape(3, 2, 3).transpose(0, 2, 1)).all()


def test_forever_is_a_double_cut_around_a_least_loop():
    p = Box("p", Ty(), Ty())
    double_cut = ~Least(lambda Z: ~(p & Next(~Z)))
    assert Forever(p).dual() == double_cut
    # A control: without the cut on the variable, the loop is not monotone
    # in it and is refused.
    with raises(AxiomError):
        Least(lambda Z: ~(p & Next(Z)))
    for values in product((0, 1), repeat=3):
        M = Model(ob={"T": 3}, ar={"p": values, "Next": lasso(1, 2)})
        # 0 -> 1 -> 2 -> 1: time points 1 and 2 see each other.
        expected = [all(values)] + 2 * [bool(values[1] and values[2])]
        assert M(Forever(p)).array.tolist() == expected
        assert M(double_cut).array.tolist() == expected


def test_derived_operators_nest():
    # G F p, p infinitely often, and F G p, p from some point on.
    p = Box("p", Ty(), Ty())
    for values, often, finally_always in (
            ([1, 0, 0], [0, 0, 0], [0, 0, 0]),
            ([0, 1, 0], [1, 1, 1], [0, 0, 0]),
            ([0, 1, 1], [1, 1, 1], [1, 1, 1])):
        M = Model(ob={"T": 3}, ar={"p": values, "Next": lasso(1, 2)})
        assert M(Forever(Eventually(p))).array.astype(int).tolist() == often
        assert M(Eventually(Forever(p))).array.astype(int).tolist()\
            == finally_always


def test_the_dual_of_a_daggered_loop():
    y = Ty("y")
    f = Box("f", x, y)
    rng = np.random.default_rng(1)
    M = Model(ob={"T": 3, "x": 2, "y": 3}, ar={
        "f": rng.random((3, 2, 3)) < .5, "Next": lasso(1, 2)})
    for kind in (Least, Greatest):
        loop = kind(lambda Z: f | Next(Z), x, y)[::-1]
        assert loop.dual().dom == loop.dom and loop.dual().cod == loop.cod
        assert M(loop.dual()) == M(loop)


def test_derived_operators_capture_no_box():
    # An operand named Z is a box of its own: a loop binds no name.
    p, Z = Box("p", Ty(), Ty()), Box("Z", Ty(), Ty())
    M = Model(ob={"T": 2}, ar={"p": [0, 1], "Z": [1, 0], "Next": lasso(0, 2)})
    assert M(Eventually(Z)).array.tolist() == [True, True]
    assert M(Forever(Z)).array.tolist() == [False, False]
    assert M(Until(p, Z)).array.tolist() == [True, True]
    assert M(WeakUntil(Z, p)).array.tolist() == [True, True]
    # Nor does the fixed point overwrite a relation of the model.
    q = Box("Least 3", Ty(), Ty())
    M = Model(ob={"T": 2}, ar={
        "p": [0, 0], "Least 3": [1, 1], "Next": lasso(0, 2)})
    assert M(Eventually(q)).array.tolist() == [True, True]


def test_a_loop_reaches_its_line_through_a_converse():
    # A predicate is its own converse, so F p is also μZ. p | Next(Z)†.
    p = Box("p", Ty(), Ty())
    for values in product((0, 1), repeat=3):
        M = Model(ob={"T": 3}, ar={"p": values, "Next": lasso(1, 2)})
        assert M(Least(lambda Z: p | Next(~~Z).dagger())) == M(Eventually(p))
    # The converse of a relation is another relation: it is refused.
    with raises(ValueError, match="converse of a variable"):
        Least(lambda X: R | Next(R & X).dagger(), x, x)


def paths(successor, t, length):
    """ Every path of a successor relation from t, of a number of steps. """
    if not length:
        return [[t]]
    return [[t] + rest for s, edge in enumerate(successor[t]) if edge
            for rest in paths(successor, s, length - 1)]


def test_ctl_operators_quantify_over_paths():
    # Every path of length 2n reaches each lasso of a model of n time
    # points, so ``A`` and ``E`` of ``p U q`` and ``p W q`` read on those
    # prefixes are the loops, by walking every path by hand.
    rng = np.random.default_rng(0)
    p, q = Box("p", Ty(), Ty()), Box("q", Ty(), Ty())
    for size in (1, 2, 3, 4):
        for _ in range(20):
            successor = rng.random((size, size)) < .4
            successor[np.arange(size), rng.integers(size, size=size)] = True
            P, Q = (rng.random(size) < .5 for _ in "pq")
            M = Branching(ob={"T": size}, ar={
                "p": P, "q": Q, "Next": successor})

            def holds(path, weak):
                for t in path:
                    if Q[t]:
                        return True
                    if not P[t]:
                        return False
                return weak
            for (step, quantifier), weak in product(
                    ((Next, all), (SomeNext, any)), (False, True)):
                expected = [quantifier(holds(path, weak) for path in paths(
                    successor, t, 2 * size)) for t in range(size)]
                loop = (WeakUntil if weak else Until)(p, q, step=step)
                assert M(loop).array.reshape(size).tolist() == expected, (
                    loop, successor)


def test_branching_breaks_the_laws_of_a_function():
    # A committed witness: from 0, a future where p holds forever and one
    # where q comes at once.
    p, q = Box("p", Ty(), Ty()), Box("q", Ty(), Ty())
    successor = [[0, 1, 1], [0, 1, 0], [0, 0, 1]]
    M = Branching(ob={"T": 3}, ar={
        "p": [1, 1, 0], "q": [0, 0, 1], "Next": successor})
    assert M(Next(~q)).array.tolist() == [False, True, False]
    assert M(~Next(q)).array.tolist() == [True, True, False]
    assert M(Next(q | ~q)).array.tolist() == [True, True, True]
    assert M(Next(q) | Next(~q)).array.tolist() == [False, True, True]
    assert M(Eventually(q)).array.tolist() == [False, False, True]
    assert M(Eventually(q, step=SomeNext)).array.tolist() == [
        True, False, True]
    assert M(WeakUntil(p, q)).array.tolist() == [True, True, True]
    assert M(Until(p, q) | Forever(p)).array.tolist() == [False, True, True]
    with raises(ValueError, match="a next to each point"):
        Branching(ob={"T": 2}, ar={"Next": [[0, 1], [0, 0]]})


def test_loops_draw_their_outline_in_their_colour():
    p = Box("p", Ty(), Ty())

    def outline(diagram):
        """ The colours of the two sides of the outermost bubble. """
        opening = diagram.to_drawing().boxes[0]
        return [getattr(wire, "bubble_colour", "black")
                for wire in opening.cod.inside[::len(opening.cod) - 1]]
    assert outline(Next(p)) == ["black", "black"]
    assert outline(Least(lambda Z: p | Next(Z))) == ["red", "red"]
    assert outline(Greatest(lambda Z: p & Next(Z))) == ["blue", "blue"]
    green = Least(lambda Z: p | Next(Z), bubble_colour="green")
    assert outline(green) == outline(green.dagger()) == ["green", "green"]
    assert "bubble_colour" not in repr(Least(lambda Z: p | Next(Z)))
    names = globals() | {"p": p}
    assert eval(repr(green)) == green and eval(repr(green)).bubble_colour\
        == eval(str(green), names).bubble_colour == "green"


def test_a_loop_has_no_formula():
    p, q = Box("p", Ty(), Ty()), Box("q", Ty(), Ty())
    for loop in (Until(p, q), Eventually(p)):
        with raises(AxiomError, match=r"temporal\.Model"):
            loop.to_beta().to_formula()


def test_simplify_keeps_the_line_of_a_loop():
    g = Box("g", x @ x, Ty())
    loop = Least(lambda Z: g | Next(Z), x @ x, Ty())
    d = Spider(0, 1, x) >> Spider(1, 2, x) >> loop
    M = Model(ob={"T": 2, "x": 2}, ar={"Next": lasso(0, 2)}, seed=0)
    assert M(d.simplify()) == M(d)


def test_simplify_keeps_a_wire_named_after_a_line():
    from discopy.peirce.temporal import Id
    x = Ty("Least") @ Ty(Line("Least"))
    assert Id(x).simplify().dom == x
