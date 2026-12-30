from pytest import raises

from discopy import cat, lambek, closed, monoidal
from discopy.utils import dumps, from_tree, loads
from discopy.lambek.categorial import *

tree = {
  "type": "ba",
  "cat": "S[dcl]",
  "children": [{"word": "that",
    "lemma": "XX",
    "pos": "XX",
    "entity": "XX",
    "chunk": "XX",
    "cat": "NP"},
   {"type": "fa",
    "cat": "S[dcl]\\NP",
    "children": [{"type": "bx",
      "cat": "(S[dcl]\\NP)/NP",
      "children": [{"word": "'s",
        "lemma": "XX",
        "pos": "XX",
        "entity": "XX",
        "chunk": "XX",
        "cat": "(S[dcl]\\NP)/NP"},
       {"word": "exactly",
        "lemma": "XX",
        "pos": "XX",
        "entity": "XX",
        "chunk": "XX",
        "cat": "(S\\NP)\\(S\\NP)"}]},
     {"type": "fa",
      "cat": "NP",
      "children": [{"word": "what",
        "lemma": "XX",
        "pos": "XX",
        "entity": "XX",
        "chunk": "XX",
        "cat": "NP/(S[dcl]/NP)"},
       {"type": "fc",
        "cat": "S[dcl]/NP",
        "children": [{"type": "tr",
          "cat": "S[X]/(S[X]\\NP)",
          "children": [{"word": "i",
            "lemma": "XX",
            "pos": "XX",
            "entity": "XX",
            "chunk": "XX",
            "cat": "NP"}]},
         {"type": "bx",
          "cat": "(S[dcl]\\NP)/NP",
          "children": [{"word": "showed",
            "lemma": "XX",
            "pos": "XX",
            "entity": "XX",
            "chunk": "XX",
            "cat": "(S[dcl]\\NP)/NP"},
           {"type": "fa",
            "cat": "(S\\NP)\\(S\\NP)",
            "children": [{"word": "to",
              "lemma": "XX",
              "pos": "XX",
              "entity": "XX",
              "chunk": "XX",
              "cat": "((S\\NP)\\(S\\NP))/NP"},
             {"word": "her",
              "lemma": "XX",
              "pos": "XX",
              "entity": "XX",
              "chunk": "XX",
              "cat": "NP"}]}]}]}]}]}]}


def test_Diagram():
    x, y, z = Ty("x"), Ty("y"), Ty("z")
    assert Diagram.id(x) == Id(x)
    assert Diagram.ba(x, y) == Eval(x >> y)
    assert Diagram.fa(x, y) == Eval(x << y)
    assert Diagram.fc(x, y, z)\
        == (Id(x << y) @ Id(y << z) @ Id(z)
            >> Id(x << y) @ Eval(y << z)
            >> Eval(x << y)).curry(left=True)
    assert Diagram.bc(x, y, z)\
        == (Id(x) @ Id(x >> y) @ Id(y >> z)
            >> Eval(x >> y) @ Id(y >> z)
            >> Eval(y >> z)).curry(left=False)
    assert Diagram.fx(x, y, z) == ForwardCrossedComposition(x << y, z >> y)
    assert Diagram.bx(x, y, z) == BackwardCrossedComposition(y << x, y >> z)

    left, middle, right = x @ y, y @ z, z @ x
    assert Diagram.fc(left, middle, right).cod == left << right
    assert Diagram.bc(left, middle, right).cod == left >> right


def test_BA_FA():
    X, Y = Ty("X"), Ty("Y")
    x = Constant("x", X)
    f, g = Constant("f", Y << X), Constant("g", X >> Y)

    assert FA(f, x).cod == Y == BA(x, g).cod

    with raises(TypeError):
        FA(x, f)
    with raises(TypeError):
        FA(g, x)

    assert FA(f, x).eval() == f.eval() @ x.eval() >> Eval(Y << X)


def test_terms_simplify_and_eval():
    X, Y, Z = Ty("X"), Ty("Y"), Ty("Z")
    x = Constant("x", X)
    f_left = Constant("f", Y << X)
    g_left = Constant("g", Z << Y)
    f_right = Constant("f", X >> Y)
    g_right = Constant("g", Y >> Z)
    var = Variable("x", X)
    abstraction = Lambda(var, f_left(var))

    assert x.simplify() is x
    assert var.simplify() is var
    assert abstraction.simplify() == abstraction
    assert f_left(x).simplify() == f_left(x)
    assert x(f_right, left=True).simplify() == x(f_right, left=True)

    for term in [FTR(Y, x), BTR(Y, x)]:
        assert term.freevars == []
        assert str(term) == f"{type(term).__name__}({Y}, {x})"
        assert isinstance(term.simplify(), Lambda)
        assert term.eval() == term.simplify().eval()
    assert FTR(Y, x).cod == Y << (X >> Y)
    assert BTR(Y, x).cod == (Y << X) >> Y

    fc, bc = FC(g_left, f_left), BC(f_right, g_right)
    assert fc.freevars == []
    assert str(fc) == f"FC({g_left}, {f_left})"
    x_var = Variable("x", X)
    assert fc.simplify() == Lambda(x_var, g_left(f_left(x_var)))
    assert bc.simplify() == Lambda(
        x_var, x_var(f_right, left=True)(g_right, left=True), left=True)
    assert fc.eval() == fc.simplify().eval()
    assert bc.eval() == bc.simplify().eval()

    assert FX(g_left, f_right).simplify() == FX(g_left, f_right)
    assert BX(f_left, g_right).simplify() == BX(f_left, g_right)


def test_term_to_tree():
    X, Y, Z = Ty("X"), Ty("Y"), Ty("Z")
    x, var = Constant("x", X), Variable("v", X)
    f_left, g_left = Constant("f", Y << X), Constant("g", Z << Y)
    f_right, g_right = Constant("f", X >> Y), Constant("g", Y >> Z)
    for term in (x, var, Lambda(var, f_left(var)), FA(f_left, x),
                 BA(x, f_right), FTR(Y, x), BTR(Y, x), FC(g_left, f_left),
                 BC(f_right, g_right), FX(g_left, f_right),
                 BX(f_left, g_right)):
        assert loads(dumps(term)) == term == from_tree(term.to_tree())


def test_complex_sentence():
    n, p, s = Ty("n"), Ty("p"), Ty("s")

    That = n("That")
    is_ = ((n >> s) << n)("is")
    exactly = (n << n)("exactly")
    what = (n << (s << n))("what")
    I = n("I")
    showed = (((n >> s) << p) << n)("showed")
    to = (p << n)("to")
    her = n("her.")

    sentence = That(is_(exactly(what(FC(
        FTR(s, I), BX(showed, BTR((n >> s), to(her))))))), left=True)

    assert sentence.constants == [That, is_, exactly, what, I, showed, to, her]
    assert eval(str(sentence)) == eval(repr(sentence)) == sentence


def test_FC_BC_FX_BX():
    X, Y, Z = Ty("X"), Ty("Y"), Ty("Z")
    f_left, g_left = Constant("f", Y << X), Constant("g", Z << Y)
    f_right, g_right = Constant("f", X >> Y), Constant("g", Y >> Z)

    assert FC(g_left, f_left).cod == BX(f_left, g_right).cod == Z << X
    assert BC(f_right, g_right).cod == FX(g_left, f_right).cod == X >> Z

    with raises(AssertionError):
        FC(f_right, g_left)
    with raises(AssertionError):
        BC(g_left, f_right)
    with raises(AssertionError):
        FX(f_right, g_right)
    with raises(AssertionError):
        BX(g_right, f_right)

    with raises(AxiomError):
        FC(f_left, g_left)
    with raises(AxiomError):
        BC(g_right, f_right)
    with raises(AxiomError):
        FX(f_left, g_right)
    with raises(AxiomError):
        BX(g_left, f_right)

    repeated = Variable("repeated", X << X)
    with raises(ValueError):
        FC(repeated, repeated)
    with raises(AxiomError):
        ForwardCrossedComposition(X << Y, Z >> X)
    with raises(AxiomError):
        BackwardCrossedComposition(Y << X, Z >> X)

    assert FX(g_left, f_right).eval()\
        == g_left.eval() @ f_right.eval()\
        >> ForwardCrossedComposition(Z << Y, X >> Y)
    assert BX(f_left, g_right).eval()\
        == f_left.eval() @ g_right.eval()\
        >> BackwardCrossedComposition(Y << X, Y >> Z)


def test_binary_term_repr():
    X, Y, Z, W = map(Ty, "XYZW")
    for term in (FC((Z << Y)("g"), (Y << X)("f")),
                 BC((X >> Y)("f"), (Y >> Z)("g")),
                 FX((Z << Y)("g"), (X >> Y)("f")),
                 BX((Y << X)("f"), (Y >> Z)("g"))):
        assert eval(repr(term)) == term
        assert hash(eval(repr(term))) == hash(term)
    assert FC((Z << Y)("g"), (Y << X)("f")) != FC((Z << W)("g"), (W << X)("f"))


def test_Functor():
    x, y, z = Ty("x"), Ty("y"), Ty("z")
    f = Box("f", x, y)
    F = Functor(lambda x: x, lambda f: f)
    assert F(x >> y << x) == x >> y << x
    assert F(Curry(f)) == Curry(f)
    assert F(ForwardCrossedComposition(x << y, z >> y))\
        == ForwardCrossedComposition(x << y, z >> y)
    assert F(BackwardCrossedComposition(y << x, y >> z))\
        == BackwardCrossedComposition(y << x, y >> z)


def test_to_tree():
    x, y, z = Ty("x"), Ty("y"), Ty("z")
    for diagram in [
            ForwardCrossedComposition(x << y, z >> y),
            BackwardCrossedComposition(y << x, y >> z)]:
        assert from_tree(diagram.to_tree()) == diagram


def test_to_pregroup():
    from discopy.lambek import pregroup
    from discopy.lambek.pregroup import Cup, Cap, Id, Swap
    x, y = Ty("x"), Ty("y")
    x_, y_ = pregroup.Ty("x"), pregroup.Ty("y")
    assert Diagram.ba(x, y).curry(left=True).to_pregroup().normal_form()\
        == Cap(y_, y_.l) @ Id(x_)
    assert Diagram.fa(x, y).curry(left=False).to_pregroup().normal_form()\
        == Id(y_) @ Cap(x_.r, x_)
    assert Diagram.to_pregroup(Diagram.fc(x, y, x)).normal_form()\
        == Id(x_) @ Cup(y_.l, y_) @ Id(x_.l)
    assert Diagram.to_pregroup(Diagram.bc(x, y, x)).normal_form()\
        == Id(x_.r) @ Cup(y_, y_.r) @ Id(x_)
    assert Diagram.to_pregroup(ForwardCrossedComposition(x << y, x >> y))\
        == Id(x_) @ Swap(y_.l, x_.r) @ Id(y_) >>\
        Swap(x_, x_.r) @ Cup(y_.l, y_)
    assert Diagram.to_pregroup(BackwardCrossedComposition(y << x, y >> x))\
        == Id(y_) @ Swap(x_.l, y_.r) @ Id(x_) >>\
        Cup(y_, y_.r) @ Swap(x_.l, x_)


def test_cat2ty():
    s, n = Ty("S"), Ty("NP")
    assert cat2ty("S") == s
    assert cat2ty(r"S[dcl]\NP") == n >> s
    assert cat2ty(r"(S[dcl]\NP)/NP") == (n >> s) << n

    assert cat2ty(r"(S\NP)") == n >> s
    assert cat2ty("((NP))") == n

    assert cat2ty(r"(S\NP)\(S\NP)[conj]") == (n >> s) >> (n >> s)
    assert cat2ty("NP[conj]") == n

    assert cat2ty(r"S\NP/NP") == cat2ty(r"(S\NP)/NP")
    assert cat2ty(r"S/NP\NP") == cat2ty(r"(S/NP)\NP")


def test_tree2diagram():
    from discopy.lambek import pregroup
    diagram = tree2diagram(tree).to_pregroup()
    words = [box.name for box in diagram.boxes if type(box) is pregroup.Box]
    assert len(words) + sum(isinstance(box, (
        pregroup.Cup, pregroup.Cap, pregroup.Diagram.Permutation))
        for box in diagram.boxes) == len(diagram)
    assert words == "that 's exactly what i showed to her".split()
    assert diagram.cod == pregroup.Ty("S")

    custom_tree = {
        "type": "custom",
        "cat": "S",
        "children": [
            {"word": "word", "cat": "NP"}]}
    assert tree2diagram(custom_tree) == Word("word", Ty("NP"))\
        >> Box("custom", Ty("NP"), Ty("S"))
    assert tree2diagram({"word": "word", "cat": "NP"}, dom=Ty("D"))\
        == Word("word", Ty("NP"), dom=Ty("D"))


def test_tree2diagram_gives_every_word_its_dom():
    D, NP, S = Ty("D"), Ty("NP"), Ty("S")
    sentence = {"type": "ba", "cat": "S", "children": [
        {"word": "Alice", "cat": "NP"}, {"word": "sleeps", "cat": r"S\NP"}]}
    assert tree2diagram(sentence, dom=D) == Word("Alice", NP, dom=D)\
        @ Word("sleeps", NP >> S, dom=D) >> Diagram.ba(NP, S)


def test_alpha_eq():
    X, Y, Z = Ty("X"), Ty("Y"), Ty("Z")
    f, g = Constant("f", Y << X), Constant("g", X << Z)
    x, w = Variable("x", X), Variable("w", X)
    assert FC(Lambda(x, f(x)), g).alpha_eq(FC(Lambda(w, f(w)), g))
    assert not FC(Lambda(x, f(x)), g).alpha_eq(FTR(Y, Lambda(x, f(x))))
    assert FTR(Y, Lambda(x, f(x))).alpha_eq(FTR(Y, Lambda(w, f(w))))
    assert not FTR(Y, Lambda(x, f(x))).alpha_eq(FTR(Z, Lambda(x, f(x))))



def test_eval_passes_the_functor_positionally():
    """ A binary term or a type raising evaluates inside a term that passes
    the functor positionally, where it took it as a keyword. """
    X, Y, Z, W = map(Ty, "XYZW")
    a, b = Constant("a", Z << W), Constant("b", W << Y)
    r = Constant("r", X >> Y)
    assert FX(FC(a, b), r).eval() == FC(a, b).eval() @ r.eval()\
        >> ForwardCrossedComposition(Z << Y, X >> Y)
    c, d = Constant("c", X), Constant("d", X >> Y)
    assert FA(FTR(Y, c), d).eval() == FTR(Y, c).eval() @ d.eval()\
        >> Eval(Y << (X >> Y))


def tokens(string):
    "The words of a string term, read by interpreting positions as lists."
    from discopy.lambek import abstract
    from discopy.python import Function
    python = abstract.Functor(
        {abstract.Position: list},
        lambda word: lambda: lambda xs: xs + [word.name], cod=Function)
    return python(string)()([])


def test_parse():
    from discopy.lambek.abstract import Diagram as Abstract, String
    n, np, s = Ty("n"), Ty("np"), Ty("s")
    vp = np >> s
    I, Mary, man = np("I"), np("Mary"), n("man")
    saw, the = (vp << np)("saw"), (np << n)("the")
    nominal, adverbial = ((n >> n) << np)("with"), ((vp >> vp) << np)("with")
    sentence = [[(I, 0.)], [(saw, 0.)], [(the, 0.)], [(man, 0.)],
                [(nominal, -1.), (adverbial, -2.)], [(Mary, 0.)]]
    parses = parse(sentence, k=10, goal=s)
    assert [score for _, score in parses] == [-1., -2.]
    assert parses[0][0] == I(saw(the(man(nominal(Mary), left=True))), left=True)

    def word(text):
        return String(text)
    strings = Functor(ob_map={n: String, np: String, s: String}, ar_map={
        I: word("I"), Mary: word("Mary"), man: word("man"),
        saw: String(lambda o: String(lambda x: x.compose(word("saw"), o))),
        the: String(lambda x: word("the").compose(x)),
        nominal: String(lambda o: String(
            lambda x: x.compose(word("with"), o))),
        adverbial: String(lambda o: (String >> String)(lambda v: String(
            lambda x: v(x).compose(word("with"), o))))}, cod=Abstract)
    for term, _ in parses:
        assert tokens(strings(term)) == "I saw the man with Mary".split()
    assert parse(sentence[:3], goal=s) == [] and parse([]) == []


def test_parse_normal_form():
    x, y, z = map(Ty, "xyz")
    f, g, a = (x << y)("f"), (y << z)("g"), z("a")
    assert parse([[(f, 0.)], [(g, 0.)], [(a, 0.)]], k=10)\
        == [(f(g(a)), 0.)]
    b, h, k = z("b"), (z >> y)("h"), (y >> x)("k")
    assert parse([[(b, 0.)], [(h, 0.)], [(k, 0.)]], k=10)\
        == [(b(h, left=True)(k, left=True), 0.)]
    assert parse([[(f, 0.)], [(g, 0.)]]) == [(FC(f, g), 0.)]


def test_parse_k_best():
    from random import Random
    random, x, y = Random(0), Ty("x"), Ty("y")
    types = [x, y, x << y, y << x, x >> y, y >> x, (x << y) << y, y >> (x >> x)]

    def every(sentence, i, j):
        return list(sentence[i]) if j == i + 1 else [
            (term, a + b) for middle in range(i + 1, j)
            for left, a in every(sentence, i, middle)
            for right, b in every(sentence, middle, j)
            for term in combine(left, right)]
    for _ in range(30):
        sentence = [[(ty(f"w{i}"), float(random.randint(-9, 0)))
                     for ty in random.sample(types, 3)]
                    for i in range(random.randint(1, 5))]
        for k in (1, 3):
            expected = sorted(
                (score for _, score in every(sentence, 0, len(sentence))),
                reverse=True)[:k]
            assert [score for _, score in parse(sentence, k)] == expected


def test_Word_dagger():
    n = Ty("n")
    Bob = Word("Bob", n)
    assert (Bob[::-1].dom, Bob[::-1].cod) == (n, Ty())
    assert (Bob >> Bob[::-1]).cod == Ty() and Bob[::-1][::-1] == Bob


def test_a_crossed_composition_has_no_dagger():
    from discopy.utils import AxiomError
    x, y, z = map(Ty, "xyz")
    for box in (ForwardCrossedComposition(x << y, z >> y),
                BackwardCrossedComposition(y << z, y >> x)):
        with raises(AxiomError, match="crossed composition"):
            box.dagger()
