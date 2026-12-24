from itertools import product

import numpy as np
from hypothesis import given
from pytest import mark, raises

from discopy.peirce import alpha, beta
from discopy.peirce.alpha import black
from discopy.peirce.gamma import *
from discopy.utils import AxiomError

x = Ty("x")
R = Box("R", x, x)


def relations(n):
    return [np.array(r, dtype=bool).reshape(n, n)
            for r in product((0, 1), repeat=n * n)]


def is_kd45(B):
    """ Serial, transitive and euclidean, by definition. """
    n = len(B)
    triples = list(product(range(n), repeat=3))
    return all(B[w].any() for w in range(n))\
        and all(B[w, u] for w, v, u in triples if B[w, v] and B[v, u])\
        and all(B[v, u] for w, v, u in triples if B[w, v] and B[w, u])


def test_kripke_semantics():
    rng = np.random.default_rng(0)
    for n, worlds, agents in product((1, 2), (1, 2, 3), (1, 2)):
        r = rng.random((worlds, n, n)) < .5
        acc = rng.random((worlds, agents, worlds)) < .5
        nec = rng.random((worlds, worlds)) < .5
        M = Model(ob={"W": worlds, "A": agents, "x": n}, ar={
            "R": r, "Believe": acc, "Necessary": nec})
        box = np.array([[[(~acc[w, k] | r[:, i, j]).all()
                          for i, j in product(range(n), repeat=2)]
                         for k in range(agents)] for w in range(worlds)])
        nec_box = np.array([[(~nec[w] | r[:, i, j]).all() for i, j in product(
            range(n), repeat=2)] for w in range(worlds)])
        diamond = np.array([[(nec[w] & r[:, i, j]).any() for i, j in product(
            range(n), repeat=2)] for w in range(worlds)])
        converse = box.reshape(worlds, agents, n, n).transpose(0, 3, 1, 2)
        for d, expected in ((Believe(R), box), (~Believe(R), ~box),
                            (Believe(R).negative(), ~box), (Necessary(R), nec_box),
                            (Possible(R), diamond)):
            assert (M(d).array.reshape(worlds, -1)
                    == expected.reshape(worlds, -1)).all(), d
        assert (M(Believe(R)[::-1]).array.reshape(worlds, n, agents, n)
                == converse).all()
        assert (M(Believe(R).r).array.reshape(worlds, n, n, agents)
                == box.reshape(worlds, agents, n, n).transpose(0, 3, 2, 1)
                ).all()
        assert (M(R.r).array.reshape(worlds, n, n)
                == r.transpose(0, 2, 1)).all()
        assert (M(Believe(R).r.l).array == M(Believe(R)).array).all()


def test_agents_are_lines_of_identity():
    # Two agents, the first believes p, the second does not: the first
    # believes it, someone does and not everyone does.
    p = Box("p", Ty(), Ty())
    first = Box("first", Ty(), A)
    M = Model(ob={"W": 2, "A": 2}, ar={
        "p": [0, 1], "first": [[1, 0], [1, 0]],
        "Believe": [[[0, 1], [1, 1]], [[0, 1], [1, 1]]]})
    for d, expected in ((first >> Believe(p), [1, 1]),
                        (Spider(0, 1, A) >> Believe(p), [1, 1]),
                        (~(Spider(0, 1, A) >> ~Believe(p)), [0, 0]),
                        (Spider(0, 1, A) >> ~Believe(p), [1, 1])):
        assert M(d).array.astype(int).tolist() == expected, d


def test_line_of_identity_into_a_bubble():
    # Of some x, j believes R(x, x), de re, or j believes that R(x, x) of
    # some x, de dicto: the line of identity starts outside or inside.
    j = Box("j", Ty(), A)
    loop = Spider(1, 2, x) >> R @ x >> Spider(2, 0, x)
    de_re = j @ Spider(0, 1, x) >> Believe(loop)
    de_dicto = j >> Believe(Spider(0, 1, x) >> loop)
    M = Model(ob={"W": 2, "A": 1, "x": 2}, ar={
        "j": [[1], [1]], "R": [[[1, 0], [0, 0]], [[0, 0], [0, 1]]],
        "Believe": [[[1, 1]], [[1, 1]]]})
    assert M(de_re).array.astype(int).tolist() == [0, 0]
    assert M(de_dicto).array.astype(int).tolist() == [1, 1]


def test_simplify_carries_a_branch_into_every_bubble():
    # Two lines of identity that branch into the cut of a belief cross the
    # cut and the belief once each, then branch inside.
    y, j = Ty("y"), Box("j", Ty(), A)
    Q = Box("Q", x @ y @ y @ x, Ty())
    diagram = j @ Spider(0, 1, x) @ Spider(0, 1, y)\
        >> A @ Spider(1, 2, x) @ Spider(1, 2, y)\
        >> A @ Assertion.permutation([0, 2, 3, 1], x @ x @ y @ y)\
        >> ~Believe(Q)
    simplified = diagram.simplify()
    cut, = (box for box in simplified.boxes if box.args)
    assert cut.dom == A @ x @ y and len(cut.arg.boxes[0].dom) == 3
    q = np.zeros((2, 2, 2, 2, 2), dtype=bool)
    q[0, 0, 1, 1, 0] = True
    M = Model(ob={"W": 2, "A": 1, "x": 2, "y": 2}, ar={
        "j": [[1], [1]], "Q": q, "Believe": [[[1, 0]], [[0, 1]]]})
    assert M(diagram).array.tolist() == M(simplified).array.tolist()


def test_modality():
    assert Believe(R) != Desire(R) and Possible(R) != Necessary(R) and Possible(R).name == "Possible"
    assert Believe(R).dom == A @ x and Necessary(R).dom == x
    assert Believe(R, agent=x).agent == x != Believe(R).agent
    assert Possible(R).access(beta.Ty("W")) == Necessary(R).access(beta.Ty("W"))
    for d in (Believe(R), Desire(R, agent=x), Necessary(R), Possible(R)):
        assert d.negative().colour == black == d.negative().arg.colour
        assert d.negative().negative() == d
        assert d.dagger().dagger() == d and d.dagger().agent == d.agent
        assert d.up_to() != R.up_to()
    with raises(ValueError):
        Believe(R, method="frame")
    with raises(AxiomError):
        Necessary(R, dom=Denial.Ty("x"))


def kripke(model, term, world, env=None):
    """
    Whether a modal formula holds at a world, by the definition of truth in a
    Kripke model rather than through its diagram: an individual is a number,
    a proposition the tuple of its truth values at each world and a function
    the tuple of its values.
    """
    env = env or {}
    worlds = range(model.ob["W"])

    def domain(typ):
        if typ == Prop:
            return list(product((False, True), repeat=len(worlds)))
        if not typ.is_exp:
            return list(range(model.ob[str(typ)]))
        size = len(domain(typ.exponent))
        return list(product(domain(typ.base), repeat=size))

    def denote(term, w):
        head, args = term.spine()
        if isinstance(head, Sort.Variable):
            value, typ = env[head], head.cod
            for arg in args:
                value = value[domain(typ.exponent).index(denote(arg, w))]
                typ = typ.base
            return value
        if term.cod == Prop:
            return tuple(kripke(model, term, v, env) for v in worlds)
        if term.cod.is_exp:
            var = Sort.Variable.fresh("z", term.cod.exponent, term, *env)
            body = term(var).normal_form()
            return tuple(tuple(
                kripke(model, body, v, {**env, var: value}) for v in worlds)
                for value in domain(var.cod))
        return int(np.argmax(model.ar[head.name][w]))

    head, args = term.spine()
    name = head.logic
    if name in ("Forall", "Exists"):
        var = Sort.Variable.fresh("z", head.binder, term, *env)
        body = args[0](var).normal_form()
        values = (kripke(model, body, world, {**env, var: value})
                  for value in domain(head.binder))
        return all(values) if name == "Forall" else any(values)
    if name == "Eq":
        return denote(args[0], world) == denote(args[1], world)
    if name == "Everywhere":
        return all(kripke(model, args[0], v, env) for v in worlds)
    if name in ("Necessary", "Possible"):
        values = [kripke(model, args[0], v, env) for v in worlds
                  if model.ar["Necessary"][world][v]]
        return all(values) if name == "Necessary" else any(values)
    if name is not None:
        return bool(Formula.connective(
            name, [kripke(model, arg, world, env) for arg in args]))
    if isinstance(head, Sort.Variable):
        return denote(term, world)[world]
    index = tuple(domain(arg.cod).index(denote(arg, world)) for arg in args)
    return bool(np.asarray(model.ar[head.name])[(world, *index)])


E = Sort("E")
S, I = (E >> Prop)("S"), (E >> Prop)("I")
c, q, K = E("c"), Prop("q"), (Prop >> Prop)("K")
Q = ((E >> Prop) >> Prop)("Q")
MODAL = {
    "de dicto": E.forall(lambda x: S(x) <= I(x)).necessary(),
    "de re": E.exists(lambda x: S(x) & I(x).necessary()),
    "nested": (~E.exists(lambda x: S(x).possible())).necessary().possible(),
    "a name inside and outside": S(c) & ~S(c).possible(),
    "nothing is contingent": (E >> Prop).forall(
        lambda P: E.forall(lambda x: P(x) <= P(x).necessary())),
    "a contingent proposition": Prop.exists(lambda p: p & ~p.necessary()),
    "a property applied to a name": (E >> Prop).exists(
        lambda P: P(c) & (~P(c)).possible()),
    "a property of an abstraction": Q(lambda x: ~S(x)),
    "a property of a modal abstraction": Q(lambda x: S(x).possible()),
    "an abstraction inside a bubble": Q(lambda x: ~S(x)).necessary(),
    "an attitude to a formula": K(q & ~S(c)),
    "equal properties": Formula.logical("Eq", E >> Prop)(S, I),
    "coextensive here": E.forall(
        lambda x: Formula.logical("Iff")(S(x), I(x))),
    "a function": (E >> E).exists(lambda f: E.forall(
        lambda x: ~beta.Eq(f(x), x) & S(f(x)).possible())),
    "everywhere": S(c).everywhere() | q}


def kripke_model(seed, worlds=2, size=2):
    # The first seed makes S and I the same property.
    rng = np.random.default_rng(seed)
    prop = 2 ** worlds
    S, I = rng.random((2, worlds, size)) < .5
    return Model(ob={"W": worlds, "E": size}, ar={
        "S": S, "I": I if seed else S,
        "c": np.eye(size, dtype=bool)[rng.integers(size, size=worlds)],
        "q": rng.random(worlds) < .5, "K": rng.random((worlds, prop)) < .5,
        "Q": rng.random((worlds, prop ** size)) < .5,
        "Necessary": rng.random((worlds, worlds)) < .5})


@mark.parametrize("name", MODAL)
def test_a_modal_formula_is_its_diagram(name):
    # One individual when an abstraction is named, a wire of its properties.
    formula, seen = MODAL[name], set()
    diagram = formula.to_diagram()
    size = 1 if "abstraction" in name or name == "equal properties" else 2
    for seed in range(5):
        M = kripke_model(seed, size=size)
        expected = [kripke(M, formula, w) for w in range(2)]
        assert M(diagram).array.tolist() == expected, seed
        seen.update(expected)
    assert seen == {True, False}
    assert formula.eval(M) == M(diagram)


def test_nothing_is_contingent():
    # A property varies between worlds, so that everything has its properties
    # by necessity exactly where a world reaches no other than itself.
    formula = MODAL["nothing is contingent"]
    for worlds, size in ((1, 2), (2, 1)):
        for R in relations(worlds):
            M = Model(ob={"W": worlds, "E": size}, ar={"Necessary": R})
            assert formula.eval(M).array.reshape(-1).tolist() == [
                not any(R[w, v] for v in range(worlds) if v != w)
                for w in range(worlds)]


def test_a_modality_reads_back():
    for name in ("de dicto", "de re", "nested", "a name inside and outside",
                 "everywhere"):
        diagram = MODAL[name].to_diagram()
        back = diagram.to_formula()
        assert isinstance(back, Formula)
        for seed in range(4):
            M = kripke_model(seed)
            assert M(back.to_diagram()) == M(diagram), name


def test_a_daggered_or_rotated_box_reads_back():
    f = Box("f", x @ Ty("y"), Ty("y"))
    M = Model(ob={"W": 2, "x": 2, "y": 3}, ar={
        "f": np.random.default_rng(1).random((2, 2, 3, 3)) < .5,
        "Necessary": [[1, 1], [0, 1]]})
    for box in (f, ~f, Necessary(f), Possible(f), Everywhere(f),
                Necessary(Possible(f)[::-1]), ~Necessary(f)):
        # A model of gamma does not read the rotation of a cut.
        rotated = () if isinstance(box, alpha.Diagram.Cut) else (
            box.r, box.l, box.r.r, box[::-1].r)
        for d in (box, box[::-1], *rotated):
            assert (d.to_formula().eval(M).array.reshape(-1)
                    == M(d).array.reshape(-1)).all(), d


def test_the_modal_formula_of_a_formula():
    X, prop = beta.Sort("E"), beta.Prop
    box = (prop >> prop)("Necessary")
    formula = (X >> prop).forall(
        lambda P: X.forall(lambda x: P(x) <= box(P(x))))
    assert Formula.from_beta(formula) == MODAL["nothing is contingent"]
    assert Formula.from_beta(X.forall(lambda x: (X >> prop)("S")(x) <= (
        X >> prop)("I")(x))).necessary() == MODAL["de dicto"]


def test_a_formula_has_no_agent():
    p, q = Box("p", Ty(), Ty()), Box("q", Ty(), Ty())
    for d in (Tell(p), ~Believe(p), Desire(Necessary(p)), ~~Ask(p)):
        for read in (Diagram.to_formula, beta.Formula.from_diagram,
                     alpha.Formula.from_diagram):
            with raises(AxiomError, match="to_beta"):
                read(d)
    assert Tell(p).to_beta().to_formula() != Tell(q).to_beta().to_formula()
    assert str((p @ ~q).to_formula()) == "p & ~q"
    for read in (beta.Formula.from_diagram, alpha.Formula.from_diagram):
        with raises(AxiomError, match="to_beta"):
            read(Necessary(p))


def test_laws_fail_off_their_frames():
    def model(**ar):
        return Model(ob={"W": 3, "A": 1, "x": 1}, ar={
            "a": [0, 1, 0], "b": [1, 1, 1], "Necessary": np.eye(3),
            **{key: np.array(value, dtype=bool).reshape(3, 1, 3)
               for key, value in ar.items()}})
    chain = [[0, 1, 0], [0, 0, 1], [0, 0, 1]]
    assert not Model.belief_positive_introspection(model(
        Believe=chain, Desire=chain))
    fork = [[0, 1, 1], [0, 1, 0], [0, 0, 1]]
    assert not Model.belief_negative_introspection(model(
        Believe=fork, Desire=fork))
    blind = [[0, 0, 0], [0, 1, 0], [0, 0, 1]]
    assert not Model.desire_consistency(model(Believe=np.eye(3), Desire=blind))


def test_desire_belief_possibility_frame():
    """
    On two worlds and two agents, a frame validates ``Desire(P) ⊸ Believe(Possible(P))``
    for every proposition ``P`` at each agent exactly when ``R_B ⊆ R_D ;
    R^op`` at that agent. The four propositions are the elements of a wire
    ``x``, each a valuation; the second agent believes and wants every world,
    valid on a serial ``Necessary``, so that each agent is checked on its own.
    """
    P = Box("P", x, Ty())
    valuations = np.array(list(product((0, 1), repeat=2)), dtype=bool).T
    left, right = Desire(P).to_beta(), Believe(Possible(P)).to_beta()
    validated = refuted = 0
    for B, D, N in product(
            filter(is_kd45, relations(2)),
            [D for D in relations(2) if D.any(axis=1).all()],
            relations(2)):
        if not N.any(axis=1).all():
            continue
        inclusion = (B <= (D.astype(int) @ N.T.astype(int) > 0)).all()
        full = np.ones((2, 2), dtype=bool)
        ar = {"Believe": np.stack([B, full], 1), "Desire": np.stack([D, full], 1),
              "Necessary": N, "P": valuations}
        assert bool(Model(ob={"W": 2, "A": 2}, ar=ar).believes_possible())\
            == inclusion
        M = beta.Model(ob={"W": 2, "A": 2, "x": 4}, ar=ar)
        holds = M(left).array.reshape(2, 2, 4) <= M(
            right).array.reshape(2, 2, 4)
        assert holds[:, 1].all() and holds[:, 0].all() == inclusion
        validated, refuted = validated + inclusion, refuted + (not inclusion)
    assert validated and refuted


@given(Model.strategy())
def test_strategy_draws_frames(M):
    B, D = np.array(M.ar["Believe"]), np.array(M.ar["Desire"])
    assert all(is_kd45(B[:, k]) for k in range(M.ob["A"]))
    assert D.any(axis=2).all() and np.array(M.ar["Should"]).any(axis=2).all()
    assert M.believes_possible()


def test_tell_is_its_definition_and_no_box():
    """
    ``Tell(R)`` from speaker, hearer and ``x`` to ``x`` holds exactly when
    the speaker is truthful iff ``R`` holds, whatever the hearer: so a liar
    tells the full relation false, which no box modality does.
    """
    rng = np.random.default_rng(0)
    for n, agents in product((1, 2), (1, 2, 3)):
        r = rng.random((n, n)) < .5
        t = rng.random(agents) < .5
        M = Model(ob={"W": 1, "A": agents, "x": n}, ar={
            "R": [r], "T": [t]})
        expected = np.array([[[t[s] == r[i, j] for i, j in product(
            range(n), repeat=2)] for _ in range(agents)]
            for s in range(agents)])
        assert (M(Tell(R)).array.reshape(agents, agents, -1)
                == expected).all()
        top = M(Tell(Assertion.blank(x, x))).array.reshape(agents, -1)
        assert (top.all(axis=1) == t).all()
        assert (M(~Tell(R)).array == ~M(Tell(R)).array).all()


def test_tell_twice_cancels_out():
    """
    A speaker telling what it tells cancels out, as a double cut does: a
    consequence of the veracity laws, checked here rather than in the
    property matrix, whose largest models make it take minutes.
    """
    twice = Spider(1, 2, A) @ Spider(1, 2, A) @ x\
        >> Assertion.permutation([0, 2, 1, 3, 4], A @ A @ A @ A @ x)
    rng = np.random.default_rng(0)
    for worlds, agents in product((1, 2), (1, 2)):
        r = rng.random((worlds, 2, 2)) < .5
        t = rng.random((worlds, agents)) < .5
        M = Model(ob={"W": worlds, "A": agents, "x": 2}, ar={"a": r, "T": t})
        assert M(twice >> Tell(Tell(a))) == M(content)


def test_trust_off_its_frame():
    """
    A trusted telling or request of ``a``, which holds only at the first
    world, while the obligations of its hearer see both, is no obligation
    of ``a``, until :func:`frame` adds the obligations to it; an untrusted
    one never is, so its law holds anyway.
    """
    for trust in (1, 0):
        ar = {"a": [[[1]], [[0]]], "Trusted": np.full((2, 2, 2), trust),
              **dict.fromkeys(("Believe", "Desire", "Should"), np.ones((2, 2, 2))),
              "Necessary": np.ones((2, 2)),
              **dict.fromkeys(("Tell", "Request"), np.tile(
                  np.array([1, 0], bool), (2, 2, 2, 1)))}
        ob = {"W": 2, "A": 2, "x": 1}
        assert bool(EventModel.trusted_telling(EventModel(ob, ar)))\
            == bool(Model.trusted_request(Model(ob, ar))) == (not trust)
        assert EventModel.trusted_telling(EventModel(ob, frame(ar)))
        assert Model.trusted_request(Model(ob, frame(ar)))


def test_ask_is_its_two_answers():
    """
    The two answers to ``Ask(p)`` go from the asker and the askee, as the
    question does, and the guards' reading of :class:`Tell` takes exactly
    one of them, while two events can both be told.
    """
    p = Box("p", Ty(), Ty())
    yes, no = Ask(p).alternatives()
    assert yes.dom == no.dom == Ask(p).dom == A @ A
    for t, v in product((0, 1), repeat=2):
        M = Model(ob={"W": 1, "A": 2}, ar={"p": [v], "T": [[t, 1 - t]]})
        assert (M(yes).array ^ M(no).array).all()
    M = EventModel(ob={"W": 1, "A": 2}, ar={
        "p": [1], "Tell": np.zeros((1, 2, 2, 1), bool)})
    assert M(yes).array.all() and M(no).array.all()
    with raises(AxiomError):
        Ask(p).to_beta()


def test_a_formula_has_no_necessity_of_an_agent():
    S, p = Box("S", x, Ty("y")), Box("p", Ty(), Ty())
    for d in (Necessary(p, agent=A), Possible(S, agent=x),
              Everywhere(S, agent=A), Necessary(p, agent=A).rotate()):
        with raises(AxiomError, match="to_beta"):
            d.to_formula()


def test_a_daggered_telling_resolves_to_its_own_boundary():
    R = Box("R", x, Ty("y"))
    tell, ask = Tell(R)[::-1], Ask(R)[::-1]
    for truthful in (True, False):
        resolved = tell.resolve(truthful)
        assert (resolved.dom, resolved.cod) == (tell.dom, tell.cod)
        assert resolved == Tell(R).resolve(truthful)[::-1]
    for alternative, d in zip(ask.alternatives(), Ask(R).alternatives()):
        assert (alternative.dom, alternative.cod) == (ask.dom, ask.cod)
        assert alternative == d[::-1]
