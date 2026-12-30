""" DisCoPy's property-testing module in action. """

import pickle
import sys
from typing import Self, TypeVar

from hypothesis import Phase, find, settings
from hypothesis import strategies as st
from hypothesis.errors import NoSuchExample
from pytest import mark, raises, warns

from discopy import (
    braided, cat, interaction, kraus, monoidal, ribbon, rigid, testable)
from discopy.abc import Category, ColouredMonoid, Group, MonoidalCategory, Nat
from discopy.testable import (
    L, R, Atom, Axiom, AxiomFailure, Dagger, Equation, Equivalence, Hom, Obj,
    Over, Related, Repeat, Tensor, Testable, TestableGeneric, Under, Unit, Var,
    axiom, inhabits, position, substitute)
from discopy.cat import Arrow, Box, Functor, Ob
from discopy.monoidal import Colour, Ty


class ParityEquation(Equation):
    """ An equation between integers which holds up to their parity. """

    up_to = staticmethod(lambda n: n % 2)


class Parity(int, Equivalence):
    """ An integer up to parity, an equivalence relation besides equality. """

    Equation = ParityEquation

    @classmethod
    def strategy(cls, **params):
        """ Generate an integer, no strategy being enrolled from a test. """
        return st.integers().map(cls)

    @classmethod
    def related(cls, **params):
        """ Generate an integer, another of the same parity and any third. """
        return st.tuples(st.integers(), st.integers(), st.integers()).map(
            lambda triple: (
                cls(triple[0]), cls(triple[0] + 2 * triple[1]),
                cls(triple[2])))


@axiom
def trivial[A: Obj[Ob], B: Obj[Ob]](
        cls, f: Hom[Self, A, B]) -> Equation[Self]:
    """ Every arrow is an identity, which a box refutes. """
    return Equation(f, cls.id(f.dom))


def test_Equivalence():
    assert Parity.equivalent(Parity(1), Parity(3), Parity(-5))
    assert not Parity.equivalent(Parity(1), Parity(2))
    assert Parity.reflexivity(Parity(2))
    assert Parity.symmetry(Related[Parity]((1, 3, 4)))
    assert Parity.transitivity(Related[Parity]((1, 3, 5)))
    assert Parity.transitivity(Related[Parity]((1, 3, 4)))
    assert not Parity.transitivity(Related[Parity]((1, 2, 3)))
    assert find(Related[Parity].strategy(), lambda t: t[2] % 2 == 1)[2] % 2
    with raises(ValueError):
        Related[Parity]((1, 3))
    arguments = find(
        Parity.transitivity.arguments(), lambda arguments: True)
    assert isinstance(arguments["terms"], Related[Parity])


def test_failing_when_the_terms_do_not_build():
    class Refusing(Arrow):
        @axiom
        def refusing(cls, f: Self) -> Equation:
            raise ValueError("No terms.")
        refusing = refusing.failing("Declared broken.")

    with raises(AxiomFailure) as error:
        Refusing.refusing(f=Arrow.id(Ob("x")))
    assert isinstance(error.value.equation, ValueError)


def test_axiom_failure_message_is_the_reason():
    f = Box("f", Ob("x"), Ob("x"))
    with raises(AxiomFailure) as error:
        trivial.bind(Arrow).failing("A box is no identity.")(f=f)
    restored = pickle.loads(pickle.dumps(error.value))
    assert str(error.value) == str(restored) == "A box is no identity."
    assert restored.equation.terms == error.value.equation.terms


def test_strategy():
    x, y = Ob("x"), Ob("y")
    find(Ob.strategy(), lambda ob: ob.name == "a")
    arrow = find(Arrow.search(dom=x, cod=y), lambda f: len(f) > 1)
    assert (arrow.dom, arrow.cod) == (x, y)
    identity = find(
        Arrow.search(fuel=0, within=Category), lambda f: not f.inside)
    assert identity == Arrow.id(identity.dom)
    assert find(Box.strategy(dom=x), lambda _: True).dom == x


def test_equation():
    f = Box("f", Ob("x"), Ob("x"))
    assert Equation(f, f, f).symbols == ("=", "=")
    with raises(ValueError):
        Equation(f, f, symbols=("=", "="))


def test_substitute_unhashable():
    """ A value that does not hash is never looked up in the scope. """
    A = TypeVar("A")
    unhashable = [Ty("x")]
    assert substitute(Var[list, A], {A: unhashable}).__args__ == (
        list, unhashable)


def test_position_of_a_group():
    """ The ``C1`` of a group is its arrows, as for any category. """
    assert position(Group.__type_params__[0], Group) == 1


def test_axiom_binding():
    assert repr(Axiom(lambda cls: NotImplemented)) == "Axiom(<lambda>)"
    assert eval(repr(Arrow.unitality)) == cat.Arrow.unitality
    assert hash(Arrow.unitality) == hash(eval(repr(Arrow.unitality)))
    assert Arrow.unitality != Functor.unitality
    with raises(TypeError):
        Axiom(lambda cls: NotImplemented)()
    with raises(TypeError):
        Axiom(lambda cls: NotImplemented).falsify()
    assert axiom(lambda cls: NotImplemented).bind(Arrow)() is NotImplemented
    box = Box("f", Ob("x"), Ob("y"))
    assert Arrow.unitality(f=box)
    broken = Arrow.unitality.weaken(max_leaves=1).failing("Declared broken.")
    assert broken.params == {"max_leaves": 1}
    assert broken(f=box)


def test_string_annotations():
    """ A law whose annotations are strings reads them as objects. """
    namespace = {}
    exec("from __future__ import annotations\n"
         "from discopy.testable import Equation, Hom, Obj\n"
         "def deferred[A: Obj[int]](cls, f: Hom[int, A, A])"
         " -> Equation[Hom[int, A, A]]: return NotImplemented", namespace)
    law = axiom(namespace["deferred"]).bind(Arrow)
    (A, ), annotations = law.function.__type_params__, law.annotations()
    assert annotations["f"] == Hom[int, A, A]
    assert annotations["return"] == Equation[Hom[int, A, A]]


def test_sequents():
    @axiom
    def law[X: Atom[Ty], Y: Obj[Ty], N: Nat](
            cls, x: Var[Ty, X], f: Hom[Self, X, Y], term: Self,
            n: Var[Nat, N]
    ) -> Equation[tuple[int, Var[Ty, X], bool, bool]]:
        """ Quantify over an atom, a morphism out of it, a term and a
        number. """
        return Equation(
            (len(x), f.dom, isinstance(term, cls),
             isinstance(n, Nat) and n.n <= 3),
            (1, x, True, True))

    bound = law.bind(monoidal.Diagram)
    scope, arguments = find(bound.sequents(), lambda _: True)
    assert set(arguments) == {"x", "f", "term", "n"} and bound(**arguments)
    assert inhabits(bound(**arguments), bound.output(scope))
    assert bound.canonical()


def test_sequents_over_identities_keep_atoms_atomic():
    from discopy.python import Function
    from discopy.python.function import Ty as Types

    @axiom
    def law[Y: Obj[Types], X: Atom[Types]](
            cls, f: Dagger[Self, Y, Y], x: Var[Types, X]) -> Equation[int]:
        """ An atom has one wire, even where the daggers are identities. """
        return Equation(len(x), 1)

    with raises(NoSuchExample):
        find(law.bind(Function).arguments(), lambda a: len(a["x"]) != 1,
             settings=settings(max_examples=100, database=None))


def test_formers():
    x, y = rigid.Ty("x"), rigid.Ty("y")
    assert Tensor[x, y] == x @ y and Unit[rigid.Ty] == rigid.Ty()
    assert (L[x], R[x]) == (x.l, x.r) and Repeat[x, 3] == x @ x @ x
    assert (Over[x, y], Under[y, x]) == (x << y, y >> x)
    f = rigid.Box("f", x, y)
    assert inhabits(f, Hom[rigid.Diagram, x, y])
    assert not inhabits(f, Hom[rigid.Diagram, y, x])
    assert not inhabits(Equation(f), Equation[Hom[rigid.Diagram, x, x]])


def test_classifiers():
    f = Box("f", Ob("x"), Ob("y"))
    broken = trivial.bind(Arrow).failing("Never holds.")
    with raises(AxiomFailure) as failure:
        broken(f=f)
    assert broken.broken and not failure.value.equation
    law = Arrow.unitality.inapplicable("No identities to cancel.")
    assert law() is NotImplemented
    assert law.__doc__ == "No identities to cancel."
    assert not law.applicable and Arrow.unitality.applicable
    assert Arrow.unitality.modulo(lambda term: term.dom)(f=f)


def test_rules():
    x, y = Ob("x"), Ob("y")
    f = Box("f", x, y)
    assert sorted(Arrow.rules) == ["id", "nil", "plus", "then"]
    identity, then = Arrow.rules["id"], Arrow.rules["then"]
    assert then(f, f[::-1]) == f >> f[::-1] and identity(x) == Arrow.id(x)
    assert then.is_recursive and not identity.is_recursive
    assert monoidal.Diagram.rules["tensor"].conclusion == (None, None)
    assert identity.given(x, y) == {"X": y}
    assert not any(hasattr(Category, name) for name in ("ax", "cut", "mix"))
    assert not hasattr(MonoidalCategory, "mix")
    assert braided.Diagram.atomic_braid.given(braided.Ty("x", "y")) == {}


def test_rule_dispatch():
    class Word(monoidal.Box):
        def then(self, *others):
            return self, others

        def tensor(self, *others):
            return others, self

    X, Y = Ty("X"), Ty("Y")
    f, g = Word("f", X, Y), monoidal.Box("g", Y, X)
    rules = monoidal.Diagram.rules
    assert rules["id"](x=X) == monoidal.Id(X)
    assert rules["then"](g=g, f=f) == (f, (g, ))
    assert rules["tensor"](f, g=g) == ((g, ), f)
    assert rules["id"].operation == "id"
    assert rules["then"].operation is rules["tensor"].operation is None
    assert Word.rules["then"].applicable and f.then(g, f) == (f, (g, f))
    pair, pairs = interaction.Ty(ribbon.Ty("x"), ribbon.Ty("y")), interaction.Ty
    assert pairs.rules["id"](x=pair.dom) == pairs.id() and pair.dom is None
    assert pairs.rules["then"](pair, pair) == pair.then(pair) == pair @ pair
    x = find(kraus.Ty.strategy(dom=None, cod=None), lambda _: True)
    assert kraus.Ty.rules["then"](x, x) == x @ x


def test_unbiased_rules():
    X, Y, Z = map(Ty, "XYZ")
    f, g, h = (monoidal.Box(name, A, B) for name, A, B in
               [("f", X, Y), ("g", Y, Z), ("h", Z, X)])
    for name, expected in [("then", f.then(g, h)), ("tensor", f.tensor(g, h))]:
        rule = monoidal.Diagram.rules[name]
        assert [p.name for p in rule.parameters] == ["f", "g"]
        assert rule(f) is f and rule(f, g, h) == expected
        with raises(TypeError):
            rule()
        with raises(TypeError):
            rule(f, g, g=h)


def test_equation_symbols():
    x = Ob("x")
    f, g = Box("f", x, x), Box("g", x, x)
    assert Equation(f).symbols == ()
    assert Equation(f, g, symbol="<").symbols == ("<", )
    assert Equation(f, f, g).symbols == ("=", "=")
    with raises(ValueError):
        Equation(f, g, symbols=("=", "="))


def test_Equation_eq_and_repr():
    equation = Equation(1, 2, symbol="<")
    assert repr(equation) == "testable.Equation(1, 2, symbols=('<',))"
    assert eval(repr(equation), {"testable": testable}) == equation
    assert hash(Equation(1, 2, symbol="<")) == hash(equation)
    assert equation != Equation(1, 2) != Equation(2, 1)
    assert Equation(1, 3) != ParityEquation(1, 3)
    assert equation.modulo(abs) == equation.modulo(abs) != equation
    assert Equation(1, 3).modulo(lambda n: n % 2)\
        != Equation(1, 3).modulo(lambda n: n % 2)
    assert Equation([1], [1]) == Equation([1], [1]) != Equation([1], [2])


def test_weaken():
    law = rigid.Diagram.dagger_involution.weaken(within=MonoidalCategory)
    assert law.params == {"within": MonoidalCategory}
    args = find(law.strategy(), lambda _: True, settings=settings(
        max_examples=1, database=None, phases=(Phase.generate, )))
    assert not any(
        isinstance(box, (rigid.Cup, rigid.Cap)) for box in args["f"].boxes)


def test_weaken_shape_of_self():
    from discopy.closed.monoidal import TermBase, Ty as Type
    x = Type("x")
    for law in (TermBase.symmetry, TermBase.alpha_renaming,
                TermBase.alpha_completeness):
        with raises(NoSuchExample):
            find(law.weaken(cod=x).strategy(),
                 lambda arguments: any(
                     term.cod != x for term in arguments["terms"]),
                 settings=settings(max_examples=50, database=None))


@mark.slow
def test_falsify():
    assert trivial.bind(Arrow).falsify()["f"].inside
    for law in (Arrow.unitality.failing("Declared broken."),
                Arrow.associativity):
        with raises(NoSuchExample):
            law.falsify(settings=settings(max_examples=50, database=None))


def test_failing_raises_only_on_a_counterexample():
    x = Ob("x")
    law = trivial.bind(Arrow)
    broken = law.failing("A box is no identity.")
    assert broken(f=Arrow.id(x))
    with raises(AxiomFailure) as failure:
        broken(f=Box("f", x, x))
    assert not failure.value.equation
    assert not law(**broken.falsify())
    assert Arrow.unitality.failing("Declared broken.")(f=Box("f", x, x))


def test_canonical():
    assert str(Arrow.associativity.canonical()) \
        == "Equation(f >> g >> h, f >> g >> h, name='associativity')"
    broken = trivial.bind(Arrow).failing("A box is no identity.")
    assert broken.canonical().name == "trivial"
    equation = rigid.Diagram.dagger_involution.canonical()
    assert equation.terms[1] == rigid.Box("f", rigid.Ty("A"), rigid.Ty("B"))


def test_falsify_refusal():
    @axiom
    def refusing(cls, f: Self) -> Equation[Self]:
        """ The terms build on an identity only, which a box refutes. """
        if f.inside:
            raise ValueError("Cannot build the terms.")
        return Equation(f, cls.id(f.dom))

    assert refusing.bind(Arrow).falsify()["f"].inside


def test_axioms_of_category():
    class Broken(Arrow):
        """ A category declaring an inherited law broken. """
        unitality = Arrow.unitality.failing("Never holds.")

    assert Broken.axioms["unitality"].broken
    assert not Arrow.axioms["unitality"].broken

    class Hidden(Arrow):
        """ Assigning a non-axiom over an inherited law drops it. """
        unitality = None

    assert "unitality" not in Hidden.axioms


def test_axiom_matrix():
    from discopy import biproduct, matrix, symmetric
    assert monoidal.Diagram in Testable.enrolled()
    assert monoidal.Ty in Testable.enrolled()
    assert cat.FreeCategory not in Testable.enrolled()
    local = cat.category(type("Shuffle", (symmetric.Diagram, ), {}))
    assert local not in Testable.enrolled()
    assert not hasattr(Testable, "matrix")
    once = Testable.axiom_matrix(once=True)
    assert rigid.Diagram.snaking in once
    assert cat.Arrow.dagger_involution not in once
    assert rigid.Diagram.unitality not in once
    assert set(once) <= set(Testable.axiom_matrix())
    assert set(biproduct.Diagram.axiom_matrix()) <= set(
        Testable.axiom_matrix())
    assert set(matrix.Matrix[int].axiom_matrix()) <= set(
        Testable.axiom_matrix())
    X = biproduct.Ty("X")
    assert biproduct.Diagram.matrix([[2]], [X], [X]).foliation()\
        == biproduct.Matrix(X, X, [[2]])
    assert matrix.Matrix[int].matrix(
        [[2]], [matrix.Nat(1)], [matrix.Nat(1)]) == matrix.Matrix[int](
            [[2]], 1, 1)


@mark.filterwarnings(
    "error::hypothesis.errors.HypothesisDeprecationWarning")
def test_canonical_instances():
    """ Every law of a free category holds on its canonical instance unless
    declared broken, types included, so that a law that crashes on its own
    statement fails here before the property matrix ever searches for a
    counterexample. """
    for category in Testable.enrolled():
        if not category.__module__.startswith("discopy.") or getattr(
                sys.modules[category.__module__], category.__qualname__,
                None) is not category:
            continue  # a category a test or a doctest defines
        box = getattr(category, "Box", None)
        if box is None or not (issubclass(box, category)
                               or issubclass(category, ColouredMonoid)):
            continue  # a map, a hypergraph, a type of one colour or a test
        if isinstance(getattr(category, "colour", None), Colour):
            continue  # the types of a peirce region, of its colour, not "A"
        try:
            category.ob("A")
        except TypeError:
            continue  # objects that take no name, e.g. the shapes of networks
        try:
            box("f", category.ob("A"), category.ob("A", "A"))
        except ValueError:
            continue  # boxes of one shape, e.g. the agents of a net
        except TypeError:
            pass  # objects of one wire, e.g. a colour
        for law in category.axioms.values():
            if law.broken or law.name == "str_transparency" and issubclass(
                    category, ColouredMonoid):
                continue  # a canonical type is coloured, which no str prints
            equation = law.canonical()
            assert equation is NotImplemented or equation, (category, law.name)


def test_extensional():
    from discopy.testable import Extensional, values
    from discopy.python import Function
    f, g = (Function(lambda x, k=k: x + k, int, int) for k in (1, 1))
    assert f != g and Extensional(f, g)
    assert Function.Equation(f >> Function.id(int), f)
    assert not Extensional(f, Function.id(int))
    with raises(TypeError):
        values(list)


def test_inequation():
    from discopy.matrix import Matrix
    from discopy.testable import Inequation
    R, S = Matrix[bool]([1, 0, 0, 0], 2, 2), Matrix[bool].id(2)
    assert Inequation(R, S) and Inequation(R, R) and not Inequation(S, R)
    assert Inequation(R >> R, R, S) and not Inequation(R, S, R)
    assert Inequation(S, R).modulo(lambda matrix: matrix.array.any())
    assert Inequation(1, 2) == eval(
        repr(Inequation(1, 2)), {"testable": testable})
    assert Inequation(1, 2) != Equation(1, 2)
    assert Inequation(1, 2).symbols == ("<=", )
    assert Equation(1, 2, symbol="<=") != Equation(1, 2)
    assert str(Inequation(1, 2)) == "Inequation(1, 2)"
    assert hash(Inequation(1, 2)) == hash(Inequation(1, 2))
    with raises(TypeError):
        bool(Inequation(1j, 2j))


def test_axiom_of_an_inequation():
    from discopy.matrix import Matrix
    from discopy.testable import Inequation

    @axiom
    def deflation(cls, f: Self) -> Inequation[Self]:
        """ Every relation is below the identity, which a full one is not. """
        return Inequation(f, cls.id(f.dom))

    law = deflation.bind(Matrix[bool])
    assert law(f=Matrix[bool]([1, 0, 0, 0], 2, 2))
    assert not law(f=Matrix[bool]([1, 1, 1, 1], 2, 2))
    with raises(AxiomFailure) as error:
        law.failing("A full relation is not below the identity.")(
            f=Matrix[bool]([1, 1, 1, 1], 2, 2))
    assert isinstance(error.value.equation, Inequation)
    full = Matrix[bool]([1, 1, 1, 1], 2, 2)
    assert inhabits(law(f=full), law.output({Self: Matrix[bool]}))
    assert inhabits(Equation(full, full), Inequation[Matrix[bool]])
    assert not inhabits(law(f=full), Equation[Matrix[bool]])
    assert not inhabits(law(f=full), Inequation[Matrix[int]])


def test_testable_generic():
    from discopy.kleisli import additive, Maybe, Powerset
    from discopy.utils import NamedGeneric
    for subclass in Testable.subclasses():
        if not subclass.__module__.startswith("discopy."):
            continue  # a class another test defines, e.g. test/utils.py's
        assert not issubclass(subclass, NamedGeneric)\
            or issubclass(subclass, TestableGeneric)
    assert additive.Channel[Maybe] not in Testable.enrolled()
    assert additive.Channel[Powerset] in Testable.enrolled()


def test_copying():
    x, y = Ob("x"), Ob("y")
    assert Arrow.copying(term=Box("f", x, y))
    assert "copying" in Arrow.axioms and "copying" in Ob.axioms


def test_str_transparency():
    from hypothesis.errors import Unsatisfiable
    from discopy import closed, monoidal
    x, y = monoidal.Ty("x"), monoidal.Ty("y")
    f = monoidal.Box("f", x, y)
    diagram = f @ x >> f[::-1] @ x
    assert monoidal.Diagram.str_environment(diagram)["f"] == f
    assert monoidal.Diagram.str_transparency(term=diagram)
    X, Y = closed.monoidal.Ty("X"), closed.monoidal.Ty("Y")
    assert closed.monoidal.TermBase.str_transparency(
        term=X(lambda v: (Y << X)("g")(v)))
    E = closed.copydiscard.Ty("E")
    query = (E >> E)("query")
    assert closed.copydiscard.TermBase.str_transparency(term=query(query(E("e"))))
    F = closed.copydiscard.Ty("F")
    assert closed.copydiscard.Ty.str_transparency(term=(E * F) >> E.product(F, E))
    U = closed.copydiscard.Ty(closed.copydiscard.Unitype())
    assert closed.copydiscard.Ty.str_transparency(term=E.product(U) >> U)
    assert find(Box.strategy(), lambda _: True).name.isidentifier()
    for clash in [monoidal.Box("x", x, x), monoidal.Box("Id", x, x)]:
        with raises(NameError):
            monoidal.Diagram.str_environment(clash)
        with raises(Unsatisfiable):
            find(st.just(clash), lambda term: monoidal.Diagram
                 .str_transparency(term=term))


def test_environment_binds_numpy_scalar_types():
    """ A dtype numpy names reads back, after the package names, see #162. """
    import numpy as np
    from discopy import matrix, tensor
    box = tensor.Box[np.float32]("f", tensor.Dim(2), tensor.Dim(2), [1., 0, 0, 1])
    environment = type(box).environment()
    assert eval(repr(box), environment) == box
    assert environment["matrix"] is matrix and "bool" not in environment


def test_legacy_factory():
    """ A ``*_factory`` written before factories still reads and assigns one. """
    from discopy import symmetric
    from discopy.utils import category
    with warns(DeprecationWarning, match="symmetric.Diagram.Swap"):
        assert symmetric.Diagram.swap_factory is symmetric.Swap

    @category
    class Recipe(symmetric.Diagram):
        pass

    class Step(symmetric.Box, Recipe):
        pass

    assert Recipe.Box is not Step
    with warns(DeprecationWarning, match="use .*Recipe.Box instead"):
        Recipe.box_factory = Step
    assert Recipe.Box is Step and issubclass(Recipe.Swap, Step)

    with warns(DeprecationWarning):
        @category
        class Boxless(symmetric.Diagram):
            box_factory = None

        assert Boxless.Box is None


def test_legacy_method():
    """
    A ``*_factory`` that a method or a plain attribute replaced, rather than
    a factory, reads it, and defining one in a body overrides it.
    """
    from discopy import monoidal
    from discopy import cospan
    from discopy.tensor import Tensor
    with warns(DeprecationWarning, match="use monoidal.Diagram.Equation"):
        assert monoidal.Diagram.equation_factory == monoidal.Diagram.Equation
    with warns(DeprecationWarning):
        assert Tensor.cup_factory == Tensor.Cup
    with warns(DeprecationWarning):
        assert cospan.hypergraph.Hypergraph.cap_factory == cospan.hypergraph.Hypergraph.Cap

    class Quotient(monoidal.Equation):
        pass

    with warns(DeprecationWarning, match="equation_factory"):
        class Diagram(monoidal.Diagram):
            @classmethod
            def equation_factory(cls, *terms):
                return Quotient(*terms)
    assert isinstance(Diagram.Equation(Diagram.id(), Diagram.id()), Quotient)
    with raises(AttributeError):
        monoidal.Diagram.no_such_factory


def test_order_is_total_across_levels():
    """
    Of two terms of distinct ``repr``, of any factories, exactly one is less,
    and less is transitive: on main, ``feedback.cat.Ob('x')`` and its delay,
    a wire and a colour of one name, or two boxes of one name were
    incomparable, and a type and a dimension raised.
    """
    from itertools import product
    from discopy import feedback, hypergraph, symmetric, tensor
    from discopy.closed import copydiscard
    from discopy.feedback import cat as feedback_cat
    red, x = monoidal.Colour("red"), monoidal.Ty("x")
    terms = [
        Ob("x"), Ob("y"), feedback_cat.Ob("x"), feedback_cat.Ob("x", 1),
        red, monoidal.Colour("x"), monoidal.Wire("x"),
        monoidal.Wire("x").dagger(), monoidal.Wire("x", red, red),
        rigid.Wire("x", 2), rigid.Wire("x", 10),
        feedback.monoidal.Wire("x", time_step=1),
        x, monoidal.Ty("y"), x @ x, monoidal.Ty.id(red), rigid.Ty("x").r,
        tensor.Dim(2), tensor.Dim(2, 3), monoidal.Nat(2),
        copydiscard.Ty("x") ** copydiscard.Ty("y"), copydiscard.Unitype(),
        Box("f", Ob("x"), Ob("y")), Box("f", Ob("x"), Ob("x")),
        Box("f", Ob("x"), Ob("y"), data=[1]),
        Box("f", Ob("x"), Ob("y")).dagger(), monoidal.Box("f", x, x),
        symmetric.Swap(symmetric.Ty("x"), symmetric.Ty("y")),
        hypergraph.Spider(2, 1, hypergraph.Ty("x"))]
    for a, b in product(terms, repeat=2):
        distinct = repr(a) != repr(b) or type(a) is not type(b)
        assert (a < b) + (b < a) == distinct
        assert (a <= b, a > b, a >= b) == (not b < a, b < a, not a < b)
    for a, b, c in product(terms, repeat=3):
        assert not (a < b < c) or a < c


def test_attribute_key_sets_and_dicts_are_order_independent():
    """
    Sets, frozensets and dicts are keyed in canonical sorted order, so equal
    located boxes compare equal under ``<`` regardless of hash-table order or
    ``PYTHONHASHSEED``, and equal dict payloads share an ``order_key``.
    """
    import os
    import subprocess
    import sys
    from discopy.testable import attribute_key

    x = monoidal.Ty("x")
    seen = {}
    s1 = s2 = None
    for i in range(64):
        s = f"loc{i}"
        bucket = hash(s) & 7
        if bucket in seen and repr(
                frozenset((seen[bucket], s))) != repr(
                frozenset((s, seen[bucket]))):
            s1, s2 = seen[bucket], s
            break
        seen[bucket] = s
    assert s1 is not None and s2 is not None
    ba = monoidal.Box("f", x, x, locations=frozenset((s1, s2)))
    bb = monoidal.Box("f", x, x, locations=frozenset((s2, s1)))
    assert ba == bb
    assert ba.order_key() == bb.order_key()
    assert not (ba < bb) and not (bb < ba) and ba <= bb and bb <= ba

    assert attribute_key({1, 2}) == attribute_key(frozenset({2, 1}))
    da = Box("f", Ob("x"), Ob("y"), data={"a": 1, "b": 2})
    db = Box("f", Ob("x"), Ob("y"), data={"b": 2, "a": 1})
    assert da == db and da.order_key() == db.order_key()

    from fractions import Fraction
    import numpy as np
    for u, v in ((Fraction(1, 2), 0.5), (np.float32(0.5), 0.5), (1 + 0j, 1)):
        assert {"a": u} == {"a": v}
        assert attribute_key({"a": u}) == attribute_key({"a": v})
    cyclic = {"a": 1}
    cyclic["self"] = (cyclic, )
    assert attribute_key(cyclic) == attribute_key(cyclic)

    snippet = (
        "from discopy import monoidal;"
        "x = monoidal.Ty('x');"
        "b = monoidal.Box('f', x, x, locations={'a', 'b', 'c', 'd'});"
        "print(repr(b.order_key()))"
    )
    keys = {
        subprocess.run(
            [sys.executable, "-c", snippet], check=True, text=True,
            capture_output=True,
            env=dict(os.environ, PYTHONHASHSEED=str(seed),
                     PYTHONPATH=os.pathsep.join(sys.path))).stdout
        for seed in range(6)}
    assert len(keys) == 1


def test_compare_computes_repr_only_on_order_key_tie():
    """
    ``Sortable.compare`` only falls back to ``repr`` when ``order_key``
    ties, avoiding unnecessary full-term serialisation on every comparison.
    """
    calls = []

    class Counted(Box):
        def __repr__(self):
            calls.append(self.name)
            return super().__repr__()

    x, y = Ob("x"), Ob("y")
    f, g = Counted("f", x, y), Counted("g", x, y)
    assert f < g and not calls
    a = Counted("f", x, y, data={"a": 1, "b": 2})
    b = Counted("f", x, y, data={"b": 2, "a": 1})
    assert (a < b) != (b < a) and calls


@mark.parametrize("module", (
    "braided", "balanced", "symmetric", "copydiscard", "markov", "cartesian",
    "mergenoise", "comarkov", "cocartesian", "biproduct",
    "feedback.monoidal", "feedback.biproduct", "rigid", "pivotal", "compact",
    "hypergraph", "closed.monoidal", "linear.monoidal"))
def test_structural_boxes_draw_their_own_class(module):
    from importlib import import_module
    diagram = import_module(f"discopy.{module}").Diagram
    for box in diagram.structural_boxes:
        drawn = find(box.strategy(), lambda _: True, settings=settings(
            database=None, phases=[Phase.generate]))
        assert isinstance(drawn, box) and drawn.ar is diagram
