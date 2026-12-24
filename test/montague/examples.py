from itertools import product

import numpy as np

from discopy.lambek.abstract import Ty
from discopy.montague import (
    E, Lexicon, Predicate, Relation)
from discopy.peirce import beta
from discopy.peirce.beta import Exists, Forall, Prop

n, np_, s = Ty("n"), Ty("np"), Ty("s")
a, every, no = ((n >> np_)(name) for name in ("a", "every", "no"))
Alice, John, Thetis = (np_(name) for name in ("Alice", "John", "Thetis"))
loves, kills, read, married, seeks, is_ = (
    (np_ >> (np_ >> s))(name)
    for name in ("loves", "kills", "read", "married", "seeks", "is"))
mortal, student, book, woman, man, unicorn, island = (
    n(name) for name in (
        "mortal", "student", "book", "woman", "man", "unicorn", "island"))
big, sleeps = (n >> n)("big"), (np_ >> s)("sleeps")


def relation(name):
    return Relation(name)


def predicate(name):
    return Predicate(name)


def holds(formula, model, diagram=True):
    """ The truth value of a formula, evaluated directly and, unless not
    ``diagram``, as a beta graph, which must agree. """
    direct = formula.eval(model)
    assert not diagram or direct == model(formula.to_diagram())
    return bool(direct.array.all())


def models(*predicates, relations=(), constants=(), size=2):
    """ Every model on ``size`` individuals of the predicates, relations and
    constants named, a constant being a function from the unit. """
    individuals = [list(np.eye(size, dtype=int)[i]) for i in range(size)]
    for values in product(
            *[list(product((0, 1), repeat=size))] * len(predicates),
            *[list(product((0, 1), repeat=size * size))] * len(relations),
            *[individuals] * len(constants)):
        yield beta.Model(ob={"E": size}, ar=dict(zip(
            [*predicates, *relations, *constants], map(list, values))))


def test_thetis_loves_a_mortal():
    formula = Lexicon()(loves(Thetis)(a(mortal)))
    assert formula == Exists(E)(lambda y: predicate("mortal")(y)
                                & relation("loves")(E("Thetis"), y))
    assert formula.to_latex() == (
        r"\exists y.\, \mathrm{mortal}(y) \wedge "
        r"\mathrm{loves}(\mathrm{Thetis}, y)")
    for M in models("mortal", relations=["loves"], constants=["Thetis"]):
        mortals = np.array(M.ar["mortal"], dtype=bool)
        love = np.array(M.ar["loves"], dtype=bool).reshape(2, 2)
        thetis = M.ar["Thetis"].index(1)
        assert holds(formula, M) == bool((love[thetis] & mortals).any())


def test_scope():
    for noun, verb, other in [
            (student, read, book), (woman, married, man)]:
        subject, obj, V = (predicate(noun.name), predicate(other.name),
                           relation(verb.name))
        sentence = verb(every(noun))(a(other))
        subject_wide, object_wide = Lexicon().readings(sentence)
        assert subject_wide == Lexicon(scope="surface")(sentence)\
            == Forall(E)(lambda x: subject(x) <= Exists(E)(
                lambda y: obj(y) & V(x, y)))
        assert object_wide == Lexicon(scope="inverse")(sentence)\
            == Exists(E)(lambda y: obj(y) & Forall(E)(
                lambda x: subject(x) <= V(x, y)))
        distinguished = False
        for i, M in enumerate(models(
                noun.name, other.name, relations=[verb.name])):
            if i % 3:
                continue
            wide, narrow = (holds(f, M, diagram=i % 48 == 0)
                            for f in (subject_wide, object_wide))
            assert narrow <= wide
            distinguished = distinguished or wide and not narrow
        assert distinguished
    M = beta.Model(ob={"E": 2}, ar={
        "woman": [1, 1], "man": [1, 1], "married": [1, 0, 0, 1]})
    sentence = married(every(woman))(a(man))
    subject_wide, object_wide = Lexicon().readings(sentence)
    assert holds(subject_wide, M) and not holds(object_wide, M)


def test_de_re_de_dicto():
    sentence = seeks(John)(a(unicorn))
    de_re, de_dicto = Lexicon().readings(sentence)
    wants, find = (E >> (Prop >> Prop))("wants"), relation("find")
    J, U = E("John"), predicate("unicorn")
    assert de_re == Lexicon(reading="de_re")(sentence) == Exists(E)(
        lambda y: U(y) & wants(J, find(J, y)))
    assert de_dicto == Lexicon(reading="de_dicto")(sentence) == wants(
        J, Exists(E)(lambda y: U(y) & find(J, y)))
    M = beta.Model(ob={"E": 2}, ar={
        "John": [1, 0], "unicorn": [0, 0], "find": [1, 1, 1, 1],
        "wants": [1, 0, 0, 0]})
    assert not holds(de_re, M) and holds(de_dicto, M)
    for wanted in product((0, 1), repeat=4):
        M.ar["wants"] = list(wanted)
        assert not holds(de_re, M)


def test_arxiv_2311_17813():
    L = Lexicon()
    alice_kills = L(kills(Alice)(a(mortal)))
    for M in models("mortal", relations=["kills"], constants=["Alice"]):
        mortals = np.array(M.ar["mortal"], dtype=bool)
        kill = np.array(M.ar["kills"], dtype=bool).reshape(2, 2)
        alice = M.ar["Alice"].index(1)
        assert holds(alice_kills, M) == bool((kill[alice] & mortals).any())
    every_big_man = L(sleeps(every(big(man))))
    no_island = L(is_(no(man))(a(island)))
    for i, M in enumerate(models("big", "man", "sleeps", "island")):
        big_, man_, sleeps_, island_ = (
            np.array(M.ar[name], dtype=bool)
            for name in ("big", "man", "sleeps", "island"))
        assert holds(every_big_man, M, i % 8 == 0) == all(
            not (big_[x] and man_[x]) or sleeps_[x] for x in range(2))
        assert holds(no_island, M, i % 8 == 0) == (not (man_ & island_).any())
