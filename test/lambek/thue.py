from discopy import cat, lambek, monoidal
from discopy.lambek.thue import Rule, Word, Ty
from discopy.utils import dumps, loads


def test_dagger():
    n, s = Ty("n"), Ty("s")
    rule, word = Rule(n @ n, s, name="r"), Word("a", n, data=42)
    assert (rule[::-1].dom, rule[::-1].cod) == (s, n @ n)
    assert (word[::-1].dom, word[::-1].cod) == (n, Ty())
    for box in (rule, word):
        assert box[::-1][::-1] == box != box[::-1]
        assert (box >> box[::-1]).cod == box.dom
        for x in (box, box[::-1]):
            assert eval(repr(x), dict(
                cat=cat, monoidal=monoidal, lambek=lambek)) == x
            assert loads(dumps(x)) == x


def test_Rule_and_Word():
    s, n, v, p = map(Ty, "SNVP")
    rule, word = Rule(n @ p, s), Word("Jane", n, dom=v)
    assert (rule.dom, rule.cod, rule.name) == (n @ p, s, "Rule(N @ P, S)")
    assert (word.dom, word.cod, word.name) == (v, n, "Jane")
    assert Word("John", n).dom == Ty()
    assert isinstance(word, Rule) and isinstance(rule, monoidal.Box)


def test_sentence():
    s, n, v, p = map(Ty, "SNVP")
    r0, r1 = Rule(n @ p, s), Rule(v @ n, p)
    Jane, loves, John = Word("Jane", n), Word("loves", v), Word("John", n)
    sentence = Jane @ loves @ John >> n @ r1 >> r0
    assert (sentence.dom, sentence.cod) == (Ty(), s)
    assert sentence.boxes == [Jane, loves, John, r1, r0]


def test_repr():
    s, n = Ty("S"), Ty("N")
    scope = {"lambek": lambek, "monoidal": monoidal, "cat": cat}
    for box in [Rule(n, s), Rule(n, s, name="r"), Rule(n, s, name=""),
                Rule(n, s, name="")[::-1], Word("Jane", n),
                Word("Jane", n, dom=s)]:
        assert eval(repr(box), scope) == box
