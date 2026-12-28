from dataclasses import dataclass

import pytest
from matplotlib import pyplot as plt

from discopy.lambek import abstract, categorial
from discopy.montague import (
    E, Lexicon, Quantifier, coordinator, determiner,
    intensional_verb, intransitive_verb, negation, proper_noun,
    surface_order, transitive_verb)
from discopy.peirce.beta import Formula, Prop


def w(word, cat):
    return {"word": word, "cat": cat}


def t(rule, cat, *children):
    return {"type": rule, "cat": cat, "children": list(children)}


THETIS = t("ba", "S[dcl]", w("Thetis", "NP"), t(
    "fa", r"S[dcl]\NP", w("loves", r"(S[dcl]\NP)/NP"),
    t("fa", "NP", w("a", "NP/N"), w("mortal", "N"))))


@dataclass(frozen=True)
class Derivation:
    """ A stand-in for ``bobcat.Derivation``, which needs torch. """
    cat: str
    word: str | None = None
    children: tuple = ()

    def to_tree(self):
        if self.word is not None:
            return {"word": self.word, "cat": self.cat}
        return {"type": "ba" if len(self.children) == 2 else "u",
                "cat": self.cat,
                "children": [child.to_tree() for child in self.children]}


@pytest.mark.parametrize("tree, expected", [
    (THETIS, "E.exists(lambda y: mortal(y) & loves(Thetis, y))"),
    (t("rule", "S[dcl]", t("ba", "S[dcl]", t("u", "NP", w("Dogs", "N")),
                           w("bark", r"S[dcl]\NP")), w(".", ".")),
     "E.exists(lambda y: Dogs(y) & bark(y))"),
    (t("ba", "S[dcl]", t("rule", "NP", w("Alice", "NP"), t(
        "rule", "NP[conj]", w("and", "conj"), w("Bob", "NP"))),
       w("sleep", r"S[dcl]\NP")), "sleep(Alice) & sleep(Bob)"),
    (t("ba", "S[dcl]", w("Alice", "NP"), t(
        "fa", r"S[dcl]\NP", t("fc", r"(S[dcl]\NP)/NP",
                              w("will", r"(S[dcl]\NP)/(S[b]\NP)"),
                              w("love", r"(S[b]\NP)/NP")),
        w("Bob", "NP"))), "will(lambda y: love(y, Bob), Alice)"),
    (t("ba", "S[dcl]", w("Alice", "NP"), t(
        "fa", r"S[dcl]\NP", w("does", r"(S[dcl]\NP)/(S[b]\NP)"), t(
            "fa", r"S[b]\NP", w("not", r"(S[b]\NP)/(S[b]\NP)"),
            w("sleep", r"S[b]\NP")))), "does(lambda y: ~sleep(y), Alice)"),
    (t("ba", "S[dcl]", w("Alice", "NP"), t(
        "fa", r"S[dcl]\NP", w("will", r"(S[dcl]\NP)/(S[b]\NP)"),
        w("sleep", r"S[b]\NP"))), "will(sleep, Alice)"),
    (t("ba", "S[dcl]", t("fa", "NP", w("every", "NP/N"), t(
        "ba", "N", w("man", "N"), t(
            "fa", r"N\N", w("who", r"(N\N)/(S[dcl]\NP)"),
            w("sleeps", r"S[dcl]\NP")))), w("snores", r"S[dcl]\NP")),
     "E.forall(lambda x: man(x) & sleeps(x) <= snores(x))"),
    (t("ba", "S[dcl]", w("Alice", "NP"), t(
        "fa", r"S[dcl]\NP", w("not", r"(S[dcl]\NP)/(S[b]\NP)"),
        w("sleep", r"S[b]\NP"))), "~sleep(Alice)"),
    (t("ba", "S[dcl]", w("Alice", "NP"), t(
        "fa", r"S[dcl]\NP", w("is", r"(S[dcl]\NP)/(S[adj]\NP)"),
        w("happy", r"S[adj]\NP"))), "happy(Alice)"),
    (t("ba", "S[dcl]", t("fa", "NP", w("the", "NP/N"), t(
        "fa", "N", w("old", "N/N"), w("king", "N"))),
       w("smiles", r"S[dcl]\NP")),
     "E.exists(lambda x: old(x) & king(x) & E.forall(lambda u: "
     "old(u) & king(u) <= Eq(u, x)) & smiles(x))"),
])
def test_bobcat_trees(tree, expected):
    formula = Lexicon()(tree)
    assert isinstance(formula, Formula) and formula.cod == Prop
    assert str(formula) == expected
    diagram = categorial.tree2diagram(tree)
    assert Lexicon()(diagram) == formula


def test_derivation():
    alice, runs = Derivation("NP", "Alice"), Derivation(r"S[dcl]\NP", "runs")
    derivation = Derivation("S[dcl]", children=(alice, runs))
    assert str(Lexicon()(derivation)) == "runs(Alice)"
    assert Lexicon().tree(derivation).children[0].word == "Alice"


def test_bobcat_derivation():
    pytest.importorskip("torch")
    from discopy.lambek import bobcat
    alice = bobcat.Derivation("NP", word="Alice")
    runs = bobcat.Derivation(r"S[dcl]\NP", word="runs")
    assert str(Lexicon()(bobcat.Derivation(
        "S[dcl]", children=(alice, runs)))) == "runs(Alice)"


def test_categorial_term():
    NP, N, S = map(categorial.Ty, ("NP", "N", "S"))
    every, man, sleeps = (NP << N)("every"), N("man"), (NP >> S)("sleeps")
    formula = Lexicon()(every(man)(sleeps, left=True))
    assert str(formula) == "E.forall(lambda x: man(x) <= sleeps(x))"


def test_spindle_terms():
    NP, N, S = map(abstract.Ty, ("NP", "N", "S"))
    gave = (NP >> (NP >> (NP >> S)))("gave")
    a, book, Alice, Bob = (N >> NP)("a"), N("book"), NP("Alice"), NP("Bob")
    formula = Lexicon()(gave(Alice)(Bob)(a(book)))
    assert str(formula) == "E.exists(lambda y: book(y) & gave(Alice, Bob, y))"
    seeks, unicorn, John = (NP >> (NP >> S))("seeks"), N("unicorn"), NP("John")
    assert str(Lexicon()(seeks(John)(a(unicorn)))) ==\
        "E.exists(lambda y: unicorn(y) & wants(John, find(John, y)))"
    ghost = (N >> NP)("N => NP")
    sleeps = (NP >> S)("sleeps")
    formula = Lexicon()(sleeps(ghost(N("dogs"))))
    assert formula.cod == Prop and not formula.freevars


@pytest.mark.parametrize("tree, expected", [
    (t("ba", "S[dcl]", w("Alice", "NP"), t(
        "fa", r"S[dcl]\NP", t("fa", r"(S[dcl]\NP)/NP",
                               w("gave", r"((S[dcl]\NP)/NP)/NP"),
                               w("Bob", "NP")),
        t("fa", "NP", w("a", "NP/N"), w("book", "N")))),
     "E.exists(lambda y: book(y) & gave(Alice, Bob, y))"),
    (t("ba", "S[dcl]", t("fa", "NP", w("the", "NP/N"), t(
        "ba", "N", w("cat", "N"), t("fa", r"N\N", w("on", r"(N\N)/NP"),
                                    w("Felix", "NP")))),
       w("sleeps", r"S[dcl]\NP")),
     "E.exists(lambda x: cat(x) & on(x, Felix) & E.forall(lambda u: "
     "cat(u) & on(u, Felix) <= Eq(u, x)) & sleeps(x))"),
    (t("ba", "S[dcl]", t("ba", "S[dcl]", w("Alice", "NP"),
                         w("sleeps", r"S[dcl]\NP")),
       t("fa", r"S[dcl]\S[dcl]", w("and", r"(S[dcl]\S[dcl])/S[dcl]"),
         t("ba", "S[dcl]", w("Bob", "NP"), w("snores", r"S[dcl]\NP")))),
     "sleeps(Alice) & snores(Bob)"),
    (t("ba", "S[dcl]", w("p", "S[dcl]"),
       t("fa", r"S[dcl]\S[dcl]", w("because", r"(S[dcl]\S[dcl])/S[dcl]"),
         w("q", "S[dcl]"))), "because(p, q)"),
])
def test_surface_order(tree, expected):
    assert str(Lexicon()(tree)) == expected


def test_surface_order_of_words():
    NP, N, S = map(categorial.Ty, ("NP", "N", "S"))
    assert surface_order((NP >> S) << NP) == [1, 0]
    assert surface_order(((NP >> S) << NP) << NP) == [2, 0, 1]
    assert surface_order((N >> N) << NP) == [1, 0]
    assert surface_order((S >> S) << S) == [1, 0]
    assert surface_order(NP >> (NP >> S)) == [1, 0]
    assert surface_order(NP << N) == [0]


def test_ar_map_and_errors():
    NP, S = abstract.Ty("NP"), abstract.Ty("S")
    runs = (NP >> S)("runs")
    L = Lexicon(ar_map={"runs": intransitive_verb("moves"),
                        NP("Alice"): proper_noun("alice")})
    assert str(L(runs(NP("Alice")))) == "moves(alice)"
    partial = Lexicon(ar_map={"runs": lambda typ: None})
    assert str(partial(runs(NP("Alice")))) == "runs(Alice)"
    assert str(Lexicon(ob_map={"NP": E}, closed_class=False)(
        runs(NP("Alice")))) == "runs(Alice)"
    for helper, arg in [(determiner, "most"), (transitive_verb, "loves"),
                        (intensional_verb, "de_facto")]:
        with pytest.raises(ValueError):
            helper(arg, "nope") if helper is transitive_verb\
                else helper(arg)
    with pytest.raises(ValueError):
        coordinator("but")
    assert negation(E) is None and coordinator("and", E) is None


def test_tree_draw(tmp_path):
    tree = Lexicon().tree(THETIS)
    assert [leaf.word for leaf in tree.leaves] == [
        "Thetis", "loves", "a", "mortal"]
    assert tree.formula == Lexicon()(THETIS)
    assert tree.children[1].formula.cod == Quantifier >> Prop
    tree.draw(path=tmp_path / "tree.svg", show=False)
    assert (tmp_path / "tree.svg").exists()
    tree.draw(show=False)


def test_tree_draw_fits_every_label(monkeypatch):
    dogs_bark = t("ba", "S[dcl]", t("u", "NP", w("Dogs", "N")),
                  w("bark", r"S[dcl]\NP"))
    boxes = []

    def show():
        figure = plt.gcf()
        renderer = figure.canvas.get_renderer()
        boxes.extend(text.get_window_extent(renderer)
                     for text in figure.axes[0].texts)
        assert all(figure.bbox.x0 <= box.x0 and box.x1 <= figure.bbox.x1
                   for box in boxes)
        plt.close(figure)
    monkeypatch.setattr(plt, "show", show)
    Lexicon().tree(dogs_bark).draw()
    assert len(boxes) == 4 and not any(
        first.overlaps(second) for i, first in enumerate(boxes)
        for second in boxes[i + 1:])


def test_readings_dedup():
    NP, N, S = map(abstract.Ty, ("NP", "N", "S"))
    loves = (NP >> (NP >> S))("loves")
    every, a = (N >> NP)("every"), (N >> NP)("a")
    assert len(Lexicon().readings(loves(NP("Alice"))(NP("Bob")))) == 1
    assert len(Lexicon().readings(loves(every(N("y")))(a(N("x"))))) == 2
    first, second = Lexicon().readings(loves(a(N("x")))(a(N("y"))))
    assert first.cod == second.cod == Prop and first != second
    assert repr(Lexicon()).startswith("montague.Lexicon(")


@pytest.mark.parametrize("word, connective", [("and", "&"), ("or", "|")])
def test_verb_phrases_coordinate_under_their_subject(word, connective):
    """ The quantified subject was copied into each conjunct, so that *a man
    sleeps and runs* read as *a man sleeps and a man runs*. """
    n, vp = abstract.Ty("n"), abstract.Ty("np") >> abstract.Ty("s")
    conj = (vp >> (vp >> vp))(word)
    for determined, expected in [
            ("a", "E.exists(lambda y: man(y) & (runs(y) {} sleeps(y)))"),
            ("every",
             "E.forall(lambda x: man(x) <= runs(x) {} sleeps(x))")]:
        subject = (n >> abstract.Ty("np"))(determined)(n("man"))
        reading = Lexicon()(conj(vp("runs"))(vp("sleeps"))(subject))
        assert str(reading) == expected.format(connective)


@pytest.mark.parametrize("word, connective", [("and", "&"), ("or", "|")])
def test_transitive_verbs_coordinate_under_both_quantifiers(word, connective):
    n, np, s = map(abstract.Ty, ("n", "np", "s"))
    tv = np >> (np >> s)
    conj = (tv >> (tv >> tv))(word)
    woman = (n >> np)("a")(n("woman"))
    man = (n >> np)("every")(n("man"))
    sentence = conj(tv("loves"))(tv("hates"))(woman)(man)
    assert str(Lexicon()(sentence)) == (
        "E.exists(lambda y: woman(y) & E.forall(lambda x: man(x) <= "
        f"loves(y, x) {connective} hates(y, x)))")
    assert str(Lexicon(scope="inverse")(sentence)) == (
        "E.forall(lambda x: man(x) <= E.exists(lambda y: woman(y) & "
        f"(loves(y, x) {connective} hates(y, x))))")


def test_transitive_coordinator_rejects_unknown_scope():
    np, s = map(abstract.Ty, ("np", "s"))
    tv = np >> (np >> s)
    with pytest.raises(ValueError, match="Expected 'surface' or 'inverse'"):
        Lexicon(scope="surfaec")((tv >> (tv >> tv))("and"))
