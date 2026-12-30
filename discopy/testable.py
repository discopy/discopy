"""
Property-based testing of the axioms with `Hypothesis
<https://hypothesis.readthedocs.io>`_.

An :class:`Axiom` is an equation stated once on an abstract base class of
:mod:`~discopy.abc` and inherited by every category below it, its signature a
sequent: its type parameters are variables, e.g. objects ``A: Obj[C0]``, its
parameters premises, e.g. a morphism ``f: Hom[C1, A, B]`` from ``A`` to
``B``, and its return annotation the type of its output, e.g. an equation
``Equation[Hom[C1, A, B]]``, which every value can be checked against, see
:func:`inhabits`. A :class:`Rule` is stated the same way, an operation of
the structure with a morphism as conclusion:
the terms of a free category are those its rules derive from boxes, see
:meth:`~discopy.cat.Arrow.search`, and from symmetric categories on also
those of the combinatorial representation their equations compare by, see
:meth:`~discopy.symmetric.Diagram.strategy`. Every strategy of a free category
honours any boundary it is asked for.

A law a category breaks is declared :meth:`Declaration.failing` where it
breaks, one that does not apply :meth:`Declaration.inapplicable`, and one
that holds up to a quotient or on a subspace :meth:`Axiom.modulo` and
:meth:`Axiom.weaken`.

A :class:`Testable` category generates its own objects and arrows, and
:meth:`Testable.axiom_matrix` lists every law of every such category. A
:class:`Serialisable` type states the laws of writing a term down and
reading it back: from its representation, its string, its pickle, its deep
copy and its tree, and a :class:`Sortable` one is totally ordered by its
syntax. An :class:`Equivalence` is a testable type with an
equivalence relation besides equality, and states the laws of one once:
reflexivity, symmetry and transitivity. The matrix in ``proptest/`` checks
every axiom of every category against generated arguments, one cell per
pair: how to run it, select cells and falsify a law is in `Run the property
tests
<https://github.com/rel-int/discopy-next/blob/main/CONTRIBUTING.md#run-the-property-tests>`_.

Summary
-------

.. autosummary::
    :template: class.rst
    :nosignatures:
    :toctree:

    Equation
    Inequation
    Declaration
    Axiom
    Rule
    Factory
    Generator
    Deprecated
    AxiomFailure
    Constructor
    Tensor
    Unit
    L
    R
    Delay
    Head
    Tail
    Bang
    Reflexive
    Over
    Under
    Repeat
    Then
    Testable
    Sortable
    Serialisable
    Equivalence
    Related
    Generated

.. admonition:: Functions

    .. autosummary::
        :template: function.rst
        :nosignatures:
        :toctree:

        axiom
        rule
        factories
        inhabits
        substitute
        is_open
        position
        draw_morphisms
"""

from __future__ import annotations

import ast
import builtins
from fractions import Fraction
import inspect
import numbers
import textwrap
import pickle
import re
import sys
import types
import warnings
from abc import ABC, ABCMeta, abstractmethod
from collections.abc import Callable, Iterator
from copy import copy, deepcopy
from dataclasses import KW_ONLY, dataclass, field, replace
from functools import (
    cached_property, partial, partialmethod, reduce, wraps)
from operator import ge, gt, index, le, lt, matmul
from types import GenericAlias, NoneType, UnionType
from typing import (
    TYPE_CHECKING, Annotated, Any, ClassVar, Concatenate, ParamSpec, Self,
    TypeVar,
    TypeVarTuple,
    get_args, get_origin, overload)

from discopy import messages
from discopy.utils import (
    AxiomError,
    assert_isinstance,
    NamedGeneric,
    classproperty,
    dumps,
    factory_key,
    factory_name,
    from_tree,
    is_level,
    loads,
    tuplify,
)

if TYPE_CHECKING:
    from hypothesis import strategies as st


GENERATORS = tuple("abcde")
"""
The names the generators of a free category are sampled from.

They are finitely many and shared, so a generated functor can name every one
of them: composing two functors keeps only the keys of the left-hand map, so
a functor that named just a few would compose to one defined nowhere else.
"""

FUEL = 3
""" How deep the rules nest in a term of a free category, by default. """


class Inequation[T]:
    """
    An inequation is a list of ``terms`` in increasing order, compared up to
    a function ``up_to``, the identity by default: casting it to ``bool``
    checks that each term comes before the next in its :meth:`order`,
    ``<=`` by default. An axiom states an inclusion by returning one, e.g.
    between relations as Boolean matrices, and an equality by returning an
    :class:`Equation`, the inequation whose order is ``==``.

    Parameters:
        terms : The terms of the inequation.
        symbol : The symbol between each pair of terms, by default the
            :attr:`symbol` of the class, ``"<="``.
        symbols : The symbols between each pair of consecutive terms, one
            fewer than the terms, overriding ``symbol``.
        up_to : The function up to which ``bool(inequation)`` compares its
            terms, overriding the subclass' :attr:`up_to` if given.
        name : The name of the inequation, ``None`` by default. A named
            inequation is a generating 2-cell between its terms, so the name
            counts in equality as the name of a box does.

    Example
    -------
    >>> from discopy.matrix import Matrix
    >>> R, S = Matrix[bool]([1, 0, 0, 0], 2, 2), Matrix[bool].id(2)
    >>> assert Inequation(R, S) and not Inequation(S, R)
    >>> assert Inequation(R >> R, R, S) and not Inequation(R, S, R)
    >>> assert Inequation(S, R).modulo(lambda matrix: matrix.array.any())
    >>> Inequation(1, 2)
    testable.Inequation(1, 2)
    >>> print(Inequation(1, 2))
    Inequation(1, 2)

    Terms with no order raise ``TypeError``, as ``<=`` does:

    >>> bool(Inequation(1j, 2j))
    Traceback (most recent call last):
    ...
    TypeError: '<=' not supported between instances of 'complex' and 'complex'
    """
    up_to = None
    symbol = "<="

    @staticmethod
    def order(left, right) -> bool:
        """
        Whether ``left`` comes before ``right``, ``left <= right``.

        >>> assert Inequation.order(1, 2) and not Inequation.order(2, 1)
        """
        return left <= right

    def __init__(self, *terms, symbol=None, symbols=None, up_to=None,
                 name: str | None = None):
        if name is not None:
            assert_isinstance(name, str)
        self.terms, self.name = terms, name
        gaps = max(len(terms) - 1, 0)
        symbol = self.symbol if symbol is None else symbol
        self.symbols = gaps * (symbol, ) if symbols is None\
            else tuple(symbols)
        if len(self.symbols) != gaps:
            raise ValueError(
                f"Expected {gaps} symbols between {len(terms)} terms, "
                f"got {len(self.symbols)}.")
        if up_to is not None:
            self.up_to = up_to

    def modulo(self, up_to: Callable) -> Self:
        """
        The same equation compared up to the given function, rebinding
        :attr:`up_to`, whose name the attribute already takes.

        >>> from discopy.cat import Ob, Box, Equation
        >>> x = Ob("x")
        >>> f, g = Box("f", x, x), Box("g", x, x)
        >>> assert Equation(f >> g, g >> f).modulo(lambda _: True)
        """
        result = copy(self)
        vars(result).pop("up_to", None)
        if up_to is not None:
            result.up_to = up_to
        return result

    def __eq__(self, other):
        """
        Two equations are equal when they have the same type, terms,
        symbols and name, and equal ``up_to``: a function is equal only to
        itself, as when both equations take it from their type, a model of
        :mod:`~discopy.peirce` to one that reads every name the same. Whether
        an equation holds is :meth:`__bool__`, not this.

        >>> from discopy.cat import Ob, Box, Equation
        >>> x = Ob("x")
        >>> f, g = Box("f", x, x), Box("g", x, x)
        >>> assert Equation(f, g) == Equation(f, g) != Equation(g, f)
        >>> assert Equation(f, g) != Equation(f, g, symbol="->")
        >>> assert Equation(f, g, name="e") != Equation(f, g, name="d")
        >>> assert Equation(f, g).modulo(len) == Equation(f, g).modulo(len)
        >>> assert Equation(f, g).modulo(lambda term: term)\\
        ...     != Equation(f, g).modulo(lambda term: term)
        """
        return type(self) is type(other) and self.terms == other.terms\
            and self.symbols == other.symbols and self.name == other.name\
            and self.up_to == other.up_to

    def __hash__(self):
        """
        The hash of the type, terms, symbols and name, so that equal
        equations have equal hashes: as for a tuple, an equation is
        hashable when its terms are.

        >>> from discopy.cat import Ob
        >>> assert hash(Equation(Ob("x"))) == hash(Equation(Ob("x")))
        >>> hash(Equation([1], [1]))
        Traceback (most recent call last):
        ...
        TypeError: unhashable type: 'list'
        """
        return hash((
            factory_key(type(self)), self.terms, self.symbols, self.name))

    def __repr__(self):
        """
        The terms, then the symbols unless they are all the :attr:`symbol`
        of the class, then the name unless it is ``None``, so that
        an equation reads back from its representation, unless it was given
        an ``up_to`` of its own, a callable with no representation. A class
        subscripted by the category of its terms, e.g. a
        :class:`~discopy.cat.Equation`, is named without it, which its terms
        say.

        >>> from discopy.cat import Ob, Box
        >>> from discopy import cat
        >>> cat.Equation(Box("f", Ob("x"), Ob("x")))
        cat.Equation(cat.Box('f', cat.Ob('x'), cat.Ob('x')))
        >>> Equation(Ob("x"), Ob("y"), symbol="->", name="e")
        testable.Equation(cat.Ob('x'), cat.Ob('y'), symbols=('->',), name='e')
        """
        symbols = () if all(symbol == self.symbol for symbol in self.symbols)\
            else (f"symbols={self.symbols!r}", )
        name = () if self.name is None else (f"name={self.name!r}", )
        return factory_name(vars(type(self)).get("__origin__", type(self)))\
            + f"({', '.join((*map(repr, self.terms), *symbols, *name))})"

    def __str__(self):
        name = () if self.name is None else (f"name={self.name!r}", )
        return f"{vars(type(self)).get('__origin__', type(self)).__name__}"\
            f"({', '.join((*map(str, self.terms), *name))})"

    def __bool__(self):
        terms = self.terms if self.up_to is None\
            else list(map(self.up_to, self.terms))
        return all(map(self.order, terms, terms[1:]))


class Equation[T](Inequation[T]):
    """
    An equation is an :class:`Inequation` in both directions, i.e. whose
    :meth:`order` is ``==``: casting it to ``bool`` checks whether its terms
    are all equal up to ``up_to``. It takes the parameters of an inequation,
    its :attr:`symbol` being ``"="``.

    Example
    -------
    The number of boxes inside an arrow is left unchanged by associativity,
    so we can compare arrows up to the function that counts them modulo 2:

    >>> from discopy.cat import Ob, Box, Equation
    >>> x = Ob("x")
    >>> f, g = Box("f", x, x), Box("g", x, x)
    >>> parity = lambda term: len(term.inside) % 2
    >>> assert not Equation(f, f >> g >> g)
    >>> assert Equation(f, f >> g >> g, up_to=parity)

    A name labels an equation without changing whether it holds:

    >>> involution = Equation(f >> f, Box("id", x, x), name="involution")
    >>> print(involution)
    Equation(f >> f, id, name='involution')
    >>> assert involution != Equation(*involution.terms)
    """
    symbol = "="

    @staticmethod
    def order(left, right) -> bool:
        """
        Whether ``left`` and ``right`` are equal.

        >>> assert Equation.order(1, 1) and not Equation.order(1, 2)
        """
        return left == right


def quotient(category, term):
    """
    A term up to the equation of its category, i.e. its image under the
    ``up_to`` of :meth:`~discopy.abc.Category.Equation`, the term
    itself when the category compares on the nose, so that a construction
    over any category, e.g. a parametric map or a lens, compares its parts
    as that category does.

    >>> from discopy import symmetric
    >>> from discopy.matrix import Matrix
    >>> x = symmetric.Ty("x")
    >>> f = symmetric.Box("f", x, x)
    >>> assert quotient(symmetric.Diagram, f) == f.to_hypergraph()
    >>> m = Matrix[int].id(2)
    >>> assert quotient(Matrix[int], m) is m
    """
    equation = category.Equation
    up_to = equation.up_to if isinstance(equation, type)\
        else equation(term).up_to
    return term if up_to is None else up_to(term)


def values(typ: type) -> tuple:
    """
    A finite sample of the values of a Python type, the same every time, so
    that the two sides of an :class:`Extensional` equation are called on the
    same arguments: a few of each base type, the union of the samples of a
    union type, and ``TypeError`` for a type with no sample.

    Parameters:
        typ : The type to sample, e.g. ``int`` or ``int | None``.

    >>> assert values(bool) == (False, True)
    >>> assert values(int | None) == values(int) + (None, )
    """
    if typ is type(None):
        return (None, )
    if isinstance(typ, UnionType):
        return tuple(value for arg in get_args(typ) for value in values(arg))
    if typ not in VALUES:
        raise TypeError(messages.NO_VALUES.format(typ))
    return VALUES[typ]


VALUES: dict[type, tuple] = {
    bool: (False, True),
    int: (0, 1, -1, 2),
    float: (0., 1.5, -1.),
    str: ("", "a", "ab"),
    object: (None, False, 1, 1.5, "ab", (True, "a")),
}
""" The sample :func:`values` gives each base type. """


class Extensional[T](Equation[T]):
    """
    An equation of functions, compared by their graphs on a finite sample of
    their domain rather than by their insides, which are callables compared
    by identity: each term is called on every argument that the
    ``arguments`` of its category gives for its domain, see :func:`values`.

    >>> from discopy.python import Function
    >>> f = Function(lambda x: x + 1, int, int)
    >>> g = Function(lambda x: 1 + x, int, int)
    >>> assert f != g and Extensional(f, g)
    >>> assert not Extensional(f, Function(lambda x: x, int, int))
    """
    @staticmethod
    def up_to(term):
        """
        The graph of a term on the arguments of its domain, where an output
        of type ``object`` that is callable is a function of the untyped
        universe, compared by its own graph on the values of ``object``, or
        by itself when it rejects one of them, e.g. ``len``, and one that is
        a tuple by its entries, as the retracts of :mod:`~discopy.karoubi`
        need.

        >>> from discopy.python import Function
        >>> curry = Function(lambda x: (x, lambda y: x), object, object)
        >>> assert Extensional(curry, Function(
        ...     lambda x: (x, lambda y: x), object, object))
        >>> assert Extensional(*2 * [Function(lambda x: len, object, object)])
        """
        def observe(value, typ):
            if typ is not object:
                return value
            if isinstance(value, tuple):
                return tuple(observe(entry, object) for entry in value)
            if not callable(value):
                return value
            try:
                return tuple(observe(value(x), object) for x in values(object))
            except (TypeError, ValueError):
                return value

        def outputs(args):
            result = term(*args)
            if object not in term.cod.inside:
                return result
            return tuple(map(observe, tuplify(result, len(term.cod)),
                             term.cod.inside))
        return tuple(
            (args, outputs(args)) for args in type(term).arguments(term.dom))


def draw_morphisms(category, dom, cod, max_size: int) -> list:
    """
    Between one and ``max_size`` morphisms from ``dom`` to ``cod`` drawn from
    the strategy of a category, in the run of Hypothesis that calls it, else
    the smallest list the strategy finds, the same every time, see
    :meth:`Axiom.extensionally`.

    >>> from discopy.python import Function
    >>> f, = draw_morphisms(Function, bool, bool, 3)
    >>> assert (f.dom, f.cod) == (Function.ob(bool), Function.ob(bool))
    """
    # pylint: disable-next=import-outside-toplevel  # off the package
    from hypothesis import find, settings, strategies as st
    # pylint: disable-next=import-outside-toplevel  # off the package
    from hypothesis.control import current_build_context
    # pylint: disable-next=import-outside-toplevel  # off the package
    from hypothesis.errors import InvalidArgument
    strategy = st.lists(category.strategy(dom=dom, cod=cod),
                        min_size=1, max_size=max_size)
    try:
        return current_build_context().data.draw(strategy)
    except InvalidArgument:
        return find(strategy, lambda _: True, settings=settings(
            database=None, derandomize=True))


class AxiomFailure(AxiomError):
    """
    A law declared broken, raised when the bound axiom is called on a
    counterexample: the reason is the message and :attr:`equation` is the
    law evaluated on the arguments, whose sides say how it failed, or the
    error raised when its terms could not be built.
    """

    def __init__(self, reason: str, equation):
        super().__init__(reason, equation)
        self.equation = equation

    def __str__(self):
        return str(self.args[0])


type Obj[Coarse] = Annotated[Coarse, "object"]
"""
The sort of the objects of type ``Coarse``, as the bound of a variable
``A: Obj[C0]`` of a declaration. A typechecker reads it as ``Coarse``.
"""

type Atom[Coarse] = Annotated[Coarse, "atom"]
""" The sort of the atomic objects, i.e. a single wire, ``X: Atom[C0]``. """

type Var[Coarse, Value] = Annotated[Coarse, Value]
"""
The premise standing for the value of an expression over the variables of a
declaration, e.g. ``x: Var[C0, X]`` for ``X: Obj[C0]``, ``mem: Var[C0,
Tensor[M, X]]`` or ``n: Var[Nat, N]`` for ``N: Nat``. A typechecker reads
it as ``Coarse``.
"""

type Hom[Coarse, Dom, Cod] = Annotated[Coarse, Dom, Cod]
"""
The morphisms of type ``Coarse`` from ``Dom`` to ``Cod``, as a premise to
sample, e.g. ``f: Hom[C1, A, B]``, or the conclusion of a rule. A typechecker
reads it as ``Coarse``.
"""

type Dagger[Coarse, Dom, Cod] = Annotated[Coarse, Dom, Cod]
"""
The morphisms of type ``Coarse`` from ``Dom`` to ``Cod`` in the designated
wide dagger subcategory, i.e. with
:attr:`~discopy.abc.Category.has_dagger`, as a premise to sample, e.g.
``f: Dagger[C1, A, B]``. A typechecker reads it as ``Coarse``.
"""


type Perm[N] = Annotated[tuple[int, ...], N]
"""
The premise standing for a permutation of ``range(N)`` for ``N: Nat``,
as the list of where each position comes from, e.g. ``xs: Perm[N]`` in
``permutation(xs, doms)``. A typechecker reads it as a tuple of integers.
"""

type Objs[Coarse, N] = Annotated[tuple[Coarse, ...], N]
"""
The premise standing for ``N`` atomic objects of type ``Coarse``, e.g.
``doms: Objs[C0, N]``, drawn as ``N`` generators of ``category.ob``. A
typechecker reads it as a tuple of them.
"""


def is_open(annotation) -> bool:
    """
    Whether an annotation has a variable left in it, i.e. a type parameter
    of a declaration or of the class stating it.

    >>> X = TypeVar("X")
    >>> assert is_open(Hom[None, X, X]) and not is_open(Hom[None, 1, 1])
    """
    if isinstance(annotation, TypeVar | TypeVarTuple | ParamSpec):
        return True
    return any(map(is_open, get_args(annotation)))


def substitute(annotation, scope: dict):
    """
    The annotation with each variable of the scope replaced by its value,
    from the leaves up, so that an object expression is computed once its
    variables are, see :class:`Constructor`.

    >>> from discopy.monoidal import Ty
    >>> A, B = TypeVar("A"), TypeVar("B")
    >>> x, y = Ty("x"), Ty("y")
    >>> assert substitute(Tensor[A, B], {A: x, B: y}) == x @ y
    """
    if isinstance(annotation, TypeVar | TypeVarTuple | ParamSpec)\
            or annotation is Self:
        return scope.get(annotation, annotation)
    origin, args = get_origin(annotation), get_args(annotation)
    if origin is None or not args:
        return annotation
    args = tuple(substitute(arg, scope) for arg in args)
    return origin[args if len(args) > 1 else args[0]]


class Constructor:
    """
    A constructor of object expressions in a signature, e.g.
    ``Tensor[A, B]``: a type for a typechecker, an expression while a
    variable is left in it, see :func:`is_open`, and the object
    :meth:`form` builds once there is none. Subscripting a constructor is
    therefore not always a type: once every variable is substituted, see
    :func:`substitute`, ``Tensor[x, y]`` *is* the object ``x @ y``, which is
    how an annotation becomes the boundary a premise is drawn with.

    >>> from discopy.monoidal import Ty
    >>> A = TypeVar("A")
    >>> assert isinstance(Tensor[A, Ty("y")], GenericAlias)
    >>> assert Tensor[Ty("x"), Ty("y")] == Ty("x", "y")
    """
    def __class_getitem__(cls, args):
        args = args if isinstance(args, tuple) else (args, )
        if any(map(is_open, args)):
            return GenericAlias(cls, args)
        return cls.form(*args)

    @staticmethod
    def form(*args):
        """ The object the constructor builds from objects. """
        raise NotImplementedError


class Tensor[*Objects](Constructor):
    """
    The tensor of objects in a signature: ``Tensor[A, B]`` is a type for a
    typechecker and the object ``A @ B`` once the variables are sampled.

    >>> from discopy.monoidal import Ty
    >>> assert Tensor[Ty("x"), Ty("y")] == Ty("x", "y")
    """
    @staticmethod
    def form(*objects):
        return reduce(matmul, objects)


class Unit[Coarse](Constructor):
    """
    The unit of a monoid of objects in a signature: ``Unit[C0]`` is the
    object ``C0()``.

    >>> from discopy.monoidal import Ty
    >>> assert Unit[Ty] == Ty()
    """
    @staticmethod
    def form(*args):
        ob, = args
        return ob()


class L[Object](Constructor):
    """ The left adjoint of an object in a signature, ``x.l``. """
    @staticmethod
    def form(*args):
        obj, = args
        return obj.l


class R[Object](Constructor):
    """ The right adjoint of an object in a signature, ``x.r``. """
    @staticmethod
    def form(*args):
        obj, = args
        return obj.r


class Delay[Coarse, Object](Constructor):
    """
    The delay of an object by one time step in a signature, read off the
    delay of its identity in a category ``Coarse``, i.e.
    ``Coarse.id(M).delay().dom``, so that an object with no time step of
    its own, e.g. a natural number, is its own delay.

    >>> from discopy.feedback.monoidal import Ty, Diagram
    >>> assert Delay[Diagram, Ty("x")] == Ty("x").delay()
    """
    @staticmethod
    def form(*args):
        category, obj = args
        return category.id(obj).delay().dom


class Head[Object](Constructor):
    """
    The head of an object in a signature, ``x.head``, see
    :class:`~discopy.abc.DataflowCategory`.

    >>> from discopy.dataflow.symmetric import Ty
    >>> assert Head[Ty("x")] == Ty("x").head
    """
    @staticmethod
    def form(*args):
        obj, = args
        return obj.head


class Tail[Object](Constructor):
    """ The tail of an object in a signature, ``x.tail``. """
    @staticmethod
    def form(*args):
        obj, = args
        return obj.tail


class Times[Coarse, *Objects](Constructor):
    """
    The product of objects in a signature of a rig category ``Coarse``, read
    off the :meth:`~discopy.abc.RigCategory.otimes` of their identities, as
    :class:`Delay` reads an object off its identity.

    >>> from discopy.abc import Nat
    >>> from discopy.python.finset import Function
    >>> assert Times[Function, Nat(2), Nat(3)] == Nat(6)
    """
    @staticmethod
    def form(*args):
        category, *objects = args
        return category.id(objects[0]).otimes(
            *map(category.id, objects[1:])).dom


class Bang[Coarse, Object](Constructor):
    """
    The bang of an object in a signature, read off the bang of its identity
    in a category ``Coarse``, i.e. ``Coarse.id(M).bang().dom``, as
    :class:`Delay` reads the delay, so that a category whose bang is the
    identity reads each object as its own bang.

    >>> from discopy.linear.monoidal import Ty, Diagram
    >>> assert Bang[Diagram, Ty("x")] == Ty("x").bang()
    """
    @staticmethod
    def form(*args):
        category, obj = args
        return category.id(obj).bang().dom


class Reflexive[Coarse](Constructor):
    """
    The reflexive object of a :class:`~discopy.abc.GoISituation` ``Coarse`` in
    a signature, i.e. ``Coarse.reflexive()``.
    """
    @staticmethod
    def form(*args):
        category, = args
        return category.reflexive()


class Over[Base, Exponent](Constructor):
    """
    The exponential on the left in a signature, ``base << exponent``, called
    by its name :meth:`~discopy.abc.ResiduatedMonoid.over`: in a monoid
    with no exponential, ``<<`` is composition, see
    :class:`~discopy.abc.Monoid`.

    >>> from discopy.closed.monoidal import Ty
    >>> assert Over[Ty("x"), Ty("y")] == Ty("x") << Ty("y")
    >>> from discopy.monoidal import List
    >>> Over[List[int](1), List[int](2)]
    Traceback (most recent call last):
     ...
    AttributeError: 'List[int]' object has no attribute 'over'
    """
    @staticmethod
    def form(*args):
        base, exponent = args
        return base.over(exponent)


class Under[Exponent, Base](Constructor):
    """
    The exponential on the right in a signature, ``exponent >> base``,
    called by its name :meth:`~discopy.abc.ResiduatedMonoid.under`, as
    :class:`Over` is.

    >>> from discopy.closed.monoidal import Ty
    >>> assert Under[Ty("x"), Ty("y")] == Ty("x") >> Ty("y")
    """
    @staticmethod
    def form(*args):
        exponent, base = args
        return base.under(exponent)


class Repeat[Object, N](Constructor):
    """
    An object repeated a number of times in a signature, ``x ** n``.

    >>> from discopy.monoidal import Ty
    >>> assert Repeat[Ty("x"), 2] == Ty("x", "x")
    """
    @staticmethod
    def form(*args):
        obj, n = args
        return obj ** n


class Then[*Objects](Constructor):
    """
    The composite of objects in a signature, when the objects are themselves
    arrows, as the objects of a :class:`~discopy.abc.Precategory` are the
    cells one dimension down: ``Then[A, B]`` is the object ``A.then(B)``,
    which is ``A >> B`` but for the types of a closed category, where
    ``>>`` is the exponential.

    >>> from discopy.monoidal import Box, Ty
    >>> f, g = Box("f", Ty("x"), Ty("x")), Box("g", Ty("x"), Ty("x"))
    >>> assert Then[f, g] == f >> g
    """
    @staticmethod
    def form(*objects):
        return reduce(lambda left, right: left.then(right), objects)


def position(variable: TypeVar, category: type) -> int | None:
    """
    Which parameter of :meth:`~discopy.abc.Category.typeparams` a type
    parameter of a class above a category stands for.

    The answer is read off the class that defines ``typeparams``. A type
    parameter of a subclass gets there through the generic bases: e.g. a
    ``Monoid[C1]`` is a ``ColouredMonoid[NoneType, C1]``, which is a
    ``Category[NoneType, C1]``, so the ``C1`` of a monoid is the second
    parameter of a category. :obj:`None` when the bases lose the parameter
    before they reach that class.

    >>> from discopy.abc import Category, Monoid
    >>> assert position(Monoid.__type_params__[0], Monoid) == 1
    >>> assert position(Category.__type_params__[0], Category) == 0
    """
    owner = next((
        klass for klass in category.__mro__
        if variable in getattr(klass, "__type_params__", ())), None)
    while owner is not None and "typeparams" not in vars(owner):
        base = next((
            base for base in vars(owner).get("__orig_bases__", ())
            if variable in get_args(base)
            and getattr(get_origin(base), "__type_params__", ())), None)
        if base is None:
            return None
        owner, variable = get_origin(base), get_origin(base).__type_params__[
            get_args(base).index(variable)]
    return None if owner is None else owner.__type_params__.index(variable)


def inhabits(value, kind) -> bool:
    """
    Whether a value has an evaluated type of a sequent: a morphism of
    ``Hom[C, dom, cod]`` has that boundary, compared by the
    :meth:`~discopy.abc.Category.ob_equation` of ``C``, the value of
    ``Var[T, x]`` is ``x``, an equation of ``Equation[T]`` has terms of
    type ``T``, as an inequation of ``Inequation[T]`` does, a tuple of
    ``tuple[T, ...]`` has its elements of these types and ``type[T]`` is a
    subclass of ``T``.

    >>> from discopy.monoidal import Ty, Box, Diagram
    >>> x, y = Ty("x"), Ty("y")
    >>> f = Box("f", x, y)
    >>> assert inhabits(f, Hom[Diagram, x, y])
    >>> assert not inhabits(f, Hom[Diagram, y, x])
    >>> assert inhabits(Equation(f, f), Equation[Hom[Diagram, x, y]])
    >>> assert inhabits(Equation(1, 2), Inequation[int])
    >>> assert not inhabits(Inequation(1, 2), Equation[int])
    """
    origin, args = get_origin(kind), get_args(kind)
    if origin in (Hom, Dagger):
        return isinstance(value, args[0])\
            and bool(args[0].ob_equation(value.dom, args[1]))\
            and bool(args[0].ob_equation(value.cod, args[2]))\
            and (origin is Hom or value.has_dagger)
    if origin is Var:
        return value == args[1]
    if isinstance(origin, type) and issubclass(origin, Inequation):
        return isinstance(value, origin) and all(
            inhabits(term, args[0]) for term in value.terms)
    if origin is tuple:
        if not isinstance(value, tuple):
            return False
        if len(args) == 2 and args[1] is Ellipsis:
            return all(inhabits(item, args[0]) for item in value)
        return len(value) == len(args) and all(map(inhabits, value, args))
    if origin is type:
        return isinstance(value, type) and issubclass(value, args[0])
    return isinstance(value, kind)


@dataclass
class Declaration[**P, T]:
    """
    A declaration of a category, stated once on an abstract base class and
    inherited by every category below it: an :class:`Axiom`, a :class:`Rule`
    or a :class:`Factory`.

    The category is the class the declaration is bound to, e.g.
    :class:`~discopy.cat.Arrow` for those of :class:`~discopy.abc.Category`.
    Its function is a classmethod of it, implicitly: its first parameter is
    the category and the others are its arguments, sampled in order. Its
    signature is a sequent: each type parameter is a variable of the sort
    its bound states, ``A: Obj[C0]`` an object, ``X: Atom[C0]`` an atomic
    one and ``N: Nat`` a number, see :class:`~discopy.abc.Nat`, each
    parameter a premise, ``f: Hom[C1, A, B]`` a morphism from ``A`` to
    ``B``, ``x: Var[C0, X]`` the value of an
    object expression and :data:`typing.Self` a term, and the return
    annotation the type of its output, see :meth:`output`. Object
    expressions are built by :class:`Tensor`, :class:`Unit`, :class:`L`,
    :class:`R`, :class:`Delay`, :class:`Bang`, :class:`Over`, :class:`Under`
    and :class:`Repeat`, which stay expressions until the variables are
    substituted, see :func:`substitute`. The type parameters of the class
    stating it stand for what :meth:`~discopy.abc.Category.typeparams` says,
    see :func:`position`, and the annotations are read as objects, see
    :meth:`annotations`, so that a module stating a law may use ``from
    __future__ import annotations``.

    Parameters:
        function : The function the declaration states, from the category and
            its arguments.
        category : The class the declaration is bound to, :obj:`None` until
            :meth:`bind` or the attribute access on a class binds it.
        name : The attribute the declaration is stored under, the name of the
            function by default.
        params : The parameters passed to the strategy of every morphism the
            declaration quantifies over, see :meth:`Axiom.weaken`.
        broken : Whether the declaration is declared broken by
            :meth:`failing`.
        applicable : Whether the structure applies at all, ``False`` once
            declared :meth:`inapplicable`.
    """

    function: Callable[Concatenate[Any, P], T]
    _: KW_ONLY
    category: type = None  # ty: ignore[invalid-assignment]
    name: str = None  # ty: ignore[invalid-assignment]
    params: dict[str, Any] = None  # ty: ignore[invalid-assignment]
    broken: bool = False
    applicable: bool = True

    def __post_init__(self):
        if isinstance(self, classmethod):
            classmethod.__init__(self, self.function)
        self.name = self.name or self.function.__name__
        self.params = dict(self.params or {})
        self.__doc__ = self.function.__doc__

    def failing(self, reason: str) -> Self:
        """
        The same declaration declared broken: calling it returns what it
        evaluates to on the arguments when that is an :class:`Inequation`
        which holds on them, or :obj:`NotImplemented`, and otherwise raises
        an :class:`AxiomFailure` with the reason as message and what it
        evaluates to, e.g. an inequation of terms with no order, or the
        error raised when the implementation refuses to build it, e.g.
        ``braid_sliding =
        BraidedCategory.braid_sliding.failing("A free braid is a box.")``.
        A broken rule, which concludes a term rather than an equation,
        always raises.
        """
        @wraps(self.function)
        def equation(*args, **kwargs):
            try:
                evaluated = self.function(*args, **kwargs)
            except Exception as error:
                raise AxiomFailure(reason, error) from error
            try:
                holds = evaluated is NotImplemented\
                    or isinstance(evaluated, Inequation) and bool(evaluated)
            except TypeError:
                holds = False
            if holds:
                return evaluated
            raise AxiomFailure(reason, evaluated)
        equation.__doc__ = reason
        return replace(self, function=equation, broken=True)

    def inapplicable(self, reason: str) -> Self:
        """
        The same declaration declared not to apply to the category: it
        takes no argument and returns :obj:`NotImplemented`, with the reason
        as its documentation, e.g. ``trace_vanishing =
        TracedCategory.trace_vanishing.inapplicable("No trace.")``.
        """
        def law(_category):
            return NotImplemented
        law.__doc__ = reason
        return replace(
            self, function=law, params={}, broken=False, applicable=False)

    def __repr__(self):
        """
        A bound declaration is the attribute of its category, e.g.
        ``cat.Arrow.unitality``; an unbound one wraps a function and has no
        transparent representation.
        """
        if self.category is None:
            return f"{type(self).__name__}({self.name})"
        return f"{factory_name(self.category)}.{self.name}"

    def __hash__(self):
        """
        The hash of the name and the category's key, the same in every
        interpreter: the function is compared but not hashed, and the
        category is hashed by its :func:`factory_key`, the hash of a function
        or of a class being its address, see #506.
        """
        category = None if self.category is None\
            else factory_key(self.category)
        return hash((category, self.name))

    def bind(self, category: type[T]) -> Self:
        """ Bind the declaration to a concrete category. """
        return replace(self, category=category)

    def __get__(self, instance, owner: type[T]) -> Self:
        return self.bind(owner)

    @property
    def parameters(self) -> tuple[inspect.Parameter, ...]:
        """
        The parameters whose arguments are generated: all but the first,
        which is the category, and those with a default.
        """
        return tuple(
            parameter for parameter in tuple(
                inspect.signature(self.function).parameters.values())[1:]
            if parameter.default is inspect.Parameter.empty)

    def annotations(self) -> dict[str, Any]:
        """
        The annotations of the function read as objects, where ``from
        __future__ import annotations`` leaves strings: each is evaluated in
        the module of the function, with the type parameters of the class
        stating it and then those of the function itself in scope.
        """
        function = inspect.unwrap(self.function)
        owner = next((
            klass for klass in (self.category or object).__mro__
            if (klass.__module__, f"{klass.__qualname__}.{function.__name__}")
            == (function.__module__, function.__qualname__)), None)
        names = {
            parameter.__name__: parameter for parameter in (
                getattr(owner, "__type_params__", ())
                + function.__type_params__)}
        return {
            name: eval(annotation, function.__globals__, names)
            if isinstance(annotation, str) else annotation
            for name, annotation in function.__annotations__.items()}

    def scope(self, variable: Callable, given: dict | None = None) -> dict:
        """
        The values of the variables of a signature: the category for
        :data:`typing.Self`, what each type parameter of a class above it
        stands for, see :func:`position`, and then ``variable(name, sort)``
        for each type parameter of the declaration not ``given`` by name,
        the sort being its bound.
        """
        if self.category is None:
            raise TypeError(f"{self.name} is not bound to a class.")
        given, category = given or {}, self.category
        scope: dict[Any, Any] = {Self: category}
        for klass in category.__mro__:
            for parameter in getattr(klass, "__type_params__", ()):
                index = position(parameter, category)
                if index is not None:
                    scope[parameter] = category.typeparams()[index]
        for parameter in inspect.unwrap(self.function).__type_params__:
            name = parameter.__name__
            scope[parameter] = given[name] if name in given\
                else variable(name, substitute(parameter.__bound__, scope))
        return scope

    def instantiate(self, scope: dict, value: Callable) -> dict:
        """
        The arguments of the bound declaration: ``value(name, kind)`` for each
        of its :attr:`parameters`, their annotation substituted in the scope.
        """
        annotations = self.annotations()
        return {
            parameter.name: value(
                parameter.name, substitute(annotations[parameter.name], scope))
            for parameter in self.parameters}

    def output(self, scope: dict):
        """
        The type of the output of the declaration, its return annotation
        substituted in the scope its arguments were sampled in, which the
        output :func:`inhabits`.
        """
        return substitute(self.annotations()["return"], scope)

    def sequents(
            self, given: dict | None = None, **params
    ) -> st.SearchStrategy[tuple]:
        """
        Generate the scope and the arguments of the bound declaration: a
        variable of sort ``Obj`` from the strategy of the objects
        :meth:`~discopy.abc.Category.typeparams` names, :obj:`None` for the
        single object of a monoid, of sort ``Atom`` from their
        ``generator_strategy`` and of a testable sort, e.g. ``N: Nat``, from
        its own strategy, see :meth:`~discopy.abc.Nat.strategy`, then a premise
        ``Hom[C1, A, B]`` from the strategy of the category with its boundary
        and ``params``, a premise ``Var[T, x]`` the value ``x``, a premise
        ``Perm[N]`` a permutation, ``Objs[C0, N]`` that many atomic objects,
        a testable shape of ``Self``, e.g. ``Related[Self]``, from its own
        strategy over the category with ``params``, and :data:`typing.Self`
        a term, from the strategy of the category with ``params`` too.

        A premise ``Dagger[C1, A, B]`` is drawn as ``Hom[C1, A, B]`` among the
        morphisms with :attr:`~discopy.abc.Category.has_dagger`. When the
        category leaves ``has_dagger`` as it is declared on
        :class:`~discopy.abc.Category`, its daggers are its identities: the
        objects of a declaration over such premises are then all the same
        one, an atom when one of them is an ``Atom``, and each premise is
        its identity.
        """
        from hypothesis import strategies as st

        identities = any(get_origin(kind) is Dagger
                         for kind in self.annotations().values())\
            and len([klass for klass in self.category.__mro__
                     if "has_dagger" in vars(klass)]) == 1
        atomic = identities and any(
            get_origin(parameter.__bound__) is Atom
            for parameter in inspect.unwrap(self.function).__type_params__)

        @st.composite
        def sequents(draw):
            objects: list = []

            def variable(name, sort):
                if isinstance(sort, type) and issubclass(sort, Testable):
                    return draw(sort.strategy(), label=name)
                ob = self.category.typeparams()[0]
                if ob is NoneType:
                    return None
                if identities and objects:
                    return objects[0]
                objects.append(draw(
                    ob.generator_strategy()
                    if atomic or get_origin(sort) is Atom
                    else ob.strategy(), label=name))
                return objects[-1]

            def value(name, kind):
                if get_origin(kind) is Var:
                    return get_args(kind)[1]
                if get_origin(kind) is Perm:
                    n, = get_args(kind)
                    strategy = st.permutations(range(n)).map(tuple)
                elif get_origin(kind) is Objs:
                    n = index(get_args(kind)[1])
                    strategy = st.lists(
                        self.category.ob.generator_strategy(),
                        min_size=n, max_size=n).map(tuple)
                elif get_origin(kind) is Hom:
                    _, dom, cod = get_args(kind)
                    strategy = self.category.strategy(
                        dom=dom, cod=cod, **params)
                elif get_origin(kind) is Dagger and identities:
                    strategy = st.just(self.category.id(get_args(kind)[1]))
                elif get_origin(kind) is Dagger:
                    _, dom, cod = get_args(kind)
                    strategy = self.category.strategy(
                        dom=dom, cod=cod, **params).filter(
                            lambda f: f.has_dagger)
                elif isinstance(kind, type) and issubclass(kind, Testable)\
                        and getattr(kind, "category", None) is Self:
                    strategy = kind.__origin__[self.category].strategy(
                        **params)
                else:
                    strategy = self.category.strategy(**params)
                return draw(strategy, label=name)

            scope = self.scope(variable, given)
            return scope, self.instantiate(scope, value)

        return sequents()

    def arguments(
            self, given: dict | None = None, **params
    ) -> st.SearchStrategy[dict]:
        """ Generate the arguments of the bound declaration, see
        :meth:`sequents`. """
        return self.sequents(given, **params).map(lambda sequent: sequent[1])

    def __call__(self, *args: P.args, **kwargs: P.kwargs) -> T:
        if self.category is None:
            raise TypeError(f"{self.name} is not bound to a class.")
        return self.function(self.category, *args, **kwargs)


@dataclass(repr=False)
class Axiom[**P, T](Declaration[P, T], classmethod):
    """
    An axiom of a category: a :class:`Declaration` whose function states a
    law, from the category and its arguments to an :class:`Equation`, or to
    :obj:`NotImplemented` when the structure does not apply.

    Calling a bound axiom returns its own verdict: :obj:`NotImplemented`
    when the structure does not apply to the category, and the equation
    itself otherwise; a law declared broken raises an
    :class:`AxiomFailure` carrying that equation instead of returning it
    when it is false.

    A law is broken when *some* argument is a counterexample, not every one,
    so :attr:`broken` is declared by :meth:`failing` before any argument is
    generated — the property matrix marks such an axiom as an expected
    failure and lets the search find the counterexample, so that a law
    which holds after all passes unexpectedly.
    """

    __hash__ = Declaration.__hash__

    def modulo(self, up_to) -> Axiom[P, T]:
        """
        The same law with its equation compared up to a function, so that a
        category weakens an inherited axiom in one statement, e.g.
        ``Diagram.yanking = BalancedTracedCategory.yanking.modulo(
        Diagram.to_hypergraph)`` in :mod:`~discopy.feedback.symmetric`.
        """
        @wraps(self.function)
        def equation(*args, **kwargs):
            return self.function(*args, **kwargs).modulo(up_to)
        return replace(self, function=equation)

    def extensionally(self, max_size=3) -> Axiom[P, T]:
        """
        The same law with its equation compared by the graph of each term,
        ``category.graph(term, sample)``, as :meth:`modulo` compares up to a
        function, where a function among the arguments of a term is a
        morphism of the category: ``sample(dom, cod)`` is a few morphisms
        from ``dom`` to ``cod`` drawn from the strategy of the category,
        the same for every term of the equation, so that its sides are
        called on the same functions. Drawn in a run of Hypothesis, e.g. a
        cell of the property matrix or :meth:`falsify`, they shrink with
        the other arguments; outside of one, the sample is the smallest the
        strategy finds, the same every time.

        Parameters:
            max_size : The number of morphisms ``sample`` draws at most.

        >>> from discopy.python import Function, Ty, exp
        >>> eta = Function.currying_eta_left
        >>> X = Ty(bool)
        >>> assert eta(X, X)
        >>> assert exp(X, X) == eta(X, X).terms[0].dom
        """
        @wraps(self.function)
        def equation(category, *args, **kwargs):
            samples = {}

            def sample(dom, cod):
                if (dom, cod) not in samples:
                    samples[dom, cod] = draw_morphisms(
                        category, dom, cod, max_size)
                return samples[dom, cod]
            return self.function(category, *args, **kwargs).modulo(
                lambda term: category.graph(term, sample))
        return replace(self, function=equation)

    def weaken(self, **params) -> Axiom[P, T]:
        """
        The same law quantified over the morphisms the strategy of the
        category generates with the given parameters, e.g. the rigid
        diagrams of the underlying monoidal category
        ``RigidCategory.dagger_involution.weaken(within=MonoidalCategory)``,
        see :meth:`~discopy.cat.Arrow.search`. Assigned to its own attribute
        beside a ``.failing`` declaration, it shows the matrix one expected
        failure and one green cell instead of one blanket expected failure.
        """
        return replace(self, params=dict(self.params, **params))

    def strategy(self) -> st.SearchStrategy[dict]:
        """
        Generate the arguments of the bound axiom, with the parameters
        :meth:`weaken` declared, see :meth:`Declaration.arguments`.
        """
        return self.arguments(**self.params)

    def to_lean(self, context: dict | None = None) -> str:
        """
        The Lean statement of the law, bound to a category: that its
        definition in ``DisCoLean/ABC.lean`` is the statement compiled from
        it, proved by ``Iff.rfl``, see :func:`~discopy.lean.to_lean`.

        Parameters:
            context : The objects already declared, by identifier.

        >>> from discopy.cat import Arrow
        >>> print(Arrow.unitality.to_lean({Arrow: "C"}))
        ... # doctest: +NORMALIZE_WHITESPACE
        (Iff.rfl : C.unitality ↔ ∀ (A B : Ob) (f : Hom), C.dom f = A →
        C.cod f = B → C.comp (C.id (C.dom f)) f = f ∧
        f = C.comp f (C.id (C.cod f)))
        """
        # pylint: disable-next=import-outside-toplevel  # it imports this
        from discopy.lean import to_lean
        return to_lean(self, context)

    def instance(self, *args, **kwargs):
        """
        The instance of the law at the arguments, whether or not the
        category satisfies it: the equation of the function it was declared
        with, before :meth:`failing` or :meth:`modulo` wrapped it, built by
        the factory ``Equation`` of the category, or ``Inequation`` when it is
        not an :class:`Equation`, a rewrite step from its first term to its
        last, see :class:`~discopy.rewrite.Inequation`.

        >>> from discopy.monoidal import Box, Diagram, Ty
        >>> X = Ty("X")
        >>> f, g, I = Box("f", X, X), Box("g", X, X), Diagram.id(X)
        >>> step = Diagram.interchanging.instance(I, g, f, I)
        >>> print(step.name, "|", step.dom, "|", step.cod)
        interchanging | X @ g >> f @ X | f @ X >> X @ g
        """
        if self.category is None:
            raise TypeError(f"{self.name} is not bound to a class.")
        equation = inspect.unwrap(self.function)(
            self.category, *args, **kwargs)
        if equation is NotImplemented:
            raise TypeError(f"{self} does not apply, so has no instance.")
        factory = self.category.Equation if isinstance(equation, Equation)\
            else self.category.Inequation
        result = factory(*equation.terms, name=self.name)
        if equation.up_to is not None:
            result.up_to = equation.up_to
        return result

    def canonical(self) -> Equation:
        """
        The law as a schema: its equation with an object named after each
        type parameter, a ``Box`` named after each morphism, cast
        into the category when it is a generator rather than a term, e.g.
        the wire of a type, and two for each number, with objects ``X1`` and
        ``X2`` for a list of that many, the equation a law
        declared broken raises included, and ``NotImplemented`` for a law
        that assumes its instance away, e.g. :meth:`str_transparency`, whose
        box and objects share the name of their variable, or one about
        daggers on a box that has none. A category whose
        objects take no name, e.g. the shapes of a network, has none and
        raises ``TypeError``.

        The equation is named after the law, the generating 2-cell it states:

        >>> from discopy.cat import Arrow
        >>> print(Arrow.associativity.canonical())
        Equation(f >> g >> h, f >> g >> h, name='associativity')
        """
        try:
            self.category.ob("A")
        except TypeError as error:
            raise TypeError(f"{self} has no canonical instance: the objects "
                            f"of {self.category} take no name.") from error

        def value(name, kind):
            if get_origin(kind) is Var:
                return get_args(kind)[1]
            if get_origin(kind) is Perm:
                return tuple(reversed(range(get_args(kind)[0])))
            if get_origin(kind) is Objs:
                return tuple(self.category.ob(f"X{i + 1}")
                             for i in range(get_args(kind)[1]))
            dom, cod = get_args(kind)[1:] if get_origin(kind) in (Hom, Dagger)\
                else (self.category.ob(name), ) * 2
            box = self.category.Box(name, dom=dom, cod=cod)
            return box if isinstance(box, self.category)\
                else self.category.cast(box)

        scope = self.scope(lambda name, sort: getattr(
            sort, "canonical", None) or self.category.ob(name))
        arguments = self.instantiate(scope, value)
        annotations = self.annotations()
        if any(get_origin(annotations[name]) is Dagger
               and not arguments[name].has_dagger for name in arguments):
            return NotImplemented
        # pylint: disable-next=import-outside-toplevel  # off the package
        from hypothesis.errors import (
            HypothesisDeprecationWarning, UnsatisfiedAssumption)
        try:
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore", "Using `reject` outside a property-based test",
                    HypothesisDeprecationWarning)
                equation = self(**arguments)
        except AxiomFailure as failure:
            equation = failure.equation
        except UnsatisfiedAssumption:
            return NotImplemented
        if isinstance(equation, Inequation) and equation.name is None:
            equation = copy(equation)
            equation.name = self.name
        return equation  # ty: ignore[invalid-return-type]

    def draw(self, **params):
        """
        Draw the :meth:`canonical` equation of the law, the parameters those
        of :meth:`~discopy.monoidal.Equation.draw`.

        >>> from discopy import rigid
        >>> rigid.Diagram.snaking.draw(
        ...     doctest="docs/_static/rigid/snake-equations-law.svg")

        .. image:: /_static/rigid/snake-equations-law.svg
            :align: center
        """
        equation = self.canonical()
        if equation is NotImplemented:
            raise TypeError(f"{self} does not apply, so has nothing to draw.")
        draw = getattr(equation, "draw", None)
        if draw is None:
            raise TypeError(f"{self} is not an equation of diagrams.")
        return draw(**params)

    def falsify(self, **params) -> dict:
        """
        Search for a shrunk counterexample to the bound axiom: arguments for
        which the verdict fails — the equation is false, or the
        implementation refuses to build its terms — raising
        :class:`hypothesis.errors.NoSuchExample` when no counterexample is
        found. Keyword arguments are passed to :func:`hypothesis.find`.

        >>> from hypothesis import settings
        >>> from discopy.cat import Arrow
        >>> Arrow.associativity.falsify(
        ...     settings=settings(max_examples=10))  # doctest: +ELLIPSIS
        Traceback (most recent call last):
         ...
        hypothesis.errors.NoSuchExample: No examples found of condition ...
        """
        from hypothesis import errors, find

        def refutes(arguments):
            try:
                verdict = self(**arguments)
            except errors.UnsatisfiedAssumption:
                raise
            except Exception:  # pylint: disable=broad-exception-caught
                return True
            return verdict is not NotImplemented and not verdict

        return find(self.strategy(), refutes, **params)


@dataclass(repr=False)
class Rule[**P, T](Declaration[P, T], classmethod):
    """
    An inference rule of a category: a :class:`Declaration` whose function
    concludes a morphism from its premises, the objects and morphisms it
    quantifies over, forwarding to the method that implements the operation,
    e.g. the braiding ``atomic_braid``. Its return annotation ``Hom[C1, dom,
    cod]`` gives the boundary of its conclusion. A rule declared on the
    abstract operation it types, see :func:`rule`, shares its name, e.g.
    ``then``: a category implements the operation while
    :attr:`~Testable.rules` keeps the rule.

    >>> from discopy.cat import Arrow, Ob, Box
    >>> sorted(Arrow.rules)
    ['id', 'nil', 'plus', 'then']
    >>> f, g = Box("f", Ob("x"), Ob("y")), Box("g", Ob("y"), Ob("z"))
    >>> assert Arrow.rules["then"](f, g) == f >> g
    """

    __hash__ = Declaration.__hash__

    @cached_property
    def conclusion(self) -> tuple[str | None, ...]:
        """
        The type parameter each side of the conclusion is, or :obj:`None`
        for a side that is not a variable.

        >>> from discopy.abc import MonoidalCategory
        >>> MonoidalCategory.rules["then"].conclusion
        ('A', 'C')
        >>> MonoidalCategory.rules["tensor"].conclusion
        (None, None)
        """
        function = inspect.unwrap(self.function)
        sides = get_args(self.annotations()["return"])[1:]
        return tuple(
            side.__name__ if side in function.__type_params__ else None
            for side in sides)

    @cached_property
    def level(self) -> type:
        """
        The abstract base class declaring the rule, which a category must
        subclass for a functor to send a generator to the rule in it, e.g.
        :class:`~discopy.abc.BraidedCategory` for the braiding.

        >>> from discopy.braided import Diagram
        >>> from discopy.abc import BraidedCategory
        >>> assert Diagram.atomic_braid.level is BraidedCategory
        """
        return next(klass for klass in reversed(self.category.__mro__)
                    if any(isinstance(value, Rule) and value.name == self.name
                           for value in vars(klass).values()))

    @cached_property
    def operation(self) -> str | None:
        """
        The method of the category the rule calls first, which a codomain
        needs for a functor to send a generator to the rule there, see
        :class:`Generator`, or :obj:`None` when the rule calls none. A rule
        declared on an abstract operation calls it on the category when its
        first parameter, the category, has no annotation, e.g. ``id``, and on
        its first premise otherwise, e.g. ``then``.

        >>> from discopy.abc import BraidedCategory, RigidCategory
        >>> BraidedCategory.atomic_braid.operation
        'braid'
        >>> RigidCategory.counit.operation
        'cups'
        >>> RigidCategory.rules["id"].operation
        'id'
        >>> assert RigidCategory.rules["then"].operation is None
        """
        if not self.applicable:
            return None
        function = inspect.unwrap(self.function)
        if getattr(function, "__isabstractmethod__", False):
            first, *_ = inspect.signature(function).parameters.values()
            return function.__name__ if first.annotation is first.empty\
                else None
        tree = ast.parse(textwrap.dedent(inspect.getsource(function)))
        first = next(iter(tree.body[0].args.args), None)
        calls = sorted((
            node for node in ast.walk(tree) if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and first is not None and node.func.value.id == first.arg),
            key=lambda node: (node.lineno, node.col_offset))
        return calls[0].func.attr if calls else None

    @cached_property
    def is_recursive(self) -> bool:
        """
        Whether the rule has a morphism among its premises, i.e. a parameter
        annotated with ``Hom``.
        """
        annotations = self.annotations()
        return any(
            get_origin(annotations[parameter.name]) in (Hom, Dagger)
            for parameter in self.parameters)

    def given(self, dom=None, cod=None) -> dict:
        """
        The variables a goal from ``dom`` to ``cod`` binds: each side of the
        conclusion that is a variable takes the side of the goal, unless the
        variable is an :class:`Atom` and the side is not.

        >>> from discopy.abc import Category
        >>> from discopy.cat import Ob
        >>> Category.rules["then"].given(Ob("x"), Ob("y"))
        {'A': cat.Ob('x'), 'C': cat.Ob('y')}
        """
        variables = {
            variable.__name__: variable
            for variable in inspect.unwrap(self.function).__type_params__}
        return {
            name: side for name, side in zip(self.conclusion, (dom, cod))
            if name is not None and side is not None
            and (get_origin(variables[name].__bound__) is not Atom
                 or side.is_atomic)}

    def strategy(
            self, dom=None, cod=None, **params) -> "st.SearchStrategy[dict]":
        """
        Generate the premises of the rule for a conclusion from ``dom`` to
        ``cod``, see :meth:`Declaration.arguments`, the variables it binds
        :meth:`given` and the others sampled. The conclusion need not meet the
        goal on a side that is not a variable.
        """
        return self.arguments(self.given(dom, cod), **params)


def legacy_name(name: str) -> str:
    """
    The ``*_factory`` attribute that the :class:`Factory` named ``name``
    replaces, read and written by code written before it.

    >>> assert legacy_name("Swap") == "swap_factory"
    >>> assert legacy_name("DualRail") == "dual_rail_factory"
    """
    return "".join(
        f"_{c.lower()}" if c.isupper() and i else c.lower()
        for i, c in enumerate(name)) + "_factory"


def modern_name(legacy: str) -> str | None:
    """
    The name that replaced a ``*_factory`` attribute, the inverse of
    :func:`legacy_name`, or :obj:`None` for any other name.

    >>> assert modern_name("dual_rail_factory") == "DualRail"
    >>> assert modern_name("swap") is None
    """
    if not legacy.endswith("_factory") or legacy.startswith("_"):
        return None
    return "".join(map(str.capitalize, legacy.split("_")[:-1]))


class Deprecated(ABCMeta):
    """
    The metaclass of :class:`Testable`, which reads a ``*_factory`` attribute
    as the name that replaced it, see :func:`modern_name`, and assigns it in
    or after the body of a class, with a :class:`DeprecationWarning`. One
    assigned in the body of a class is read by its :class:`Factory`, see
    :meth:`Factory.resolve`; one assigned after it, e.g. ``box_factory`` or
    ``equation_factory``, assigns the name that replaced it.

    Example
    -------
    >>> import warnings
    >>> from discopy import monoidal, symmetric
    >>> with warnings.catch_warnings(record=True) as caught:
    ...     warnings.simplefilter("always")
    ...     assert symmetric.Diagram.swap_factory is symmetric.Swap
    ...     equation = monoidal.Diagram.equation_factory
    >>> assert equation == monoidal.Diagram.Equation
    >>> assert {w.category for w in caught} == {DeprecationWarning}
    """
    def __getattr__(cls, name: str):
        modern = modern_name(name)
        if modern is None or not hasattr(cls, modern):
            raise AttributeError(
                f"type object {cls.__name__!r} has no attribute {name!r}")
        cls.deprecate(name)
        return getattr(cls, modern)

    def __setattr__(cls, name: str, value):
        modern = modern_name(name)
        if modern is not None and hasattr(cls, modern):
            cls.deprecate(name)
            name = modern
        super().__setattr__(name, value)

    def deprecate(cls, name: str):
        """ Warn that the ``*_factory`` attribute ``name`` is deprecated. """
        import warnings
        warnings.warn(
            f"{factory_name(cls)}.{name} is deprecated, "
            f"use {factory_name(cls)}.{modern_name(name)} instead.",
            DeprecationWarning, stacklevel=3)


@dataclass(repr=False)
class Factory[**P, T](Declaration[P, T]):
    """
    The class of a generator, declared once by the category introducing it
    and built on first access by every level below, i.e. every subclass of
    the category decorated with :func:`~discopy.utils.category`, see
    :meth:`Testable.factory`.

    Its function is the class it builds the others from, its root, e.g.
    :class:`~discopy.symmetric.Swap` for ``symmetric.Diagram.Swap``. At a
    level below, the factory is the subclass of the factory of each base of the
    level, of the factories of the level that the root subclasses, and of the
    level itself when the root subclasses its category, so that
    ``closed.copydiscard.Swap`` subclasses ``copydiscard.Swap``,
    ``closed.symmetric.Swap``, ``closed.copydiscard.Permutation``,
    ``closed.copydiscard.Box`` and ``closed.copydiscard.Diagram``. A class
    attribute assigned by hand wins, :meth:`Testable.extend` adds a class
    of its own to the bases of a level and a subscript of a generic level, e.g.
    ``tensor.Diagram[complex]``, subscripts the factory of its origin.

    Code written before factories read and assigned their ``*_factory``, see
    :class:`Deprecated`: reading one is deprecated, and a level assigning
    one gets it as its factory, with a :class:`DeprecationWarning`.

    Example
    -------
    >>> from discopy import symmetric, copydiscard, closed
    >>> assert symmetric.Diagram.Swap is symmetric.Swap
    >>> from discopy.utils import BinaryBoxConstructor
    >>> assert closed.copydiscard.Swap.__bases__ == (
    ...     copydiscard.Swap, closed.symmetric.Swap,
    ...     closed.copydiscard.Permutation, BinaryBoxConstructor,
    ...     closed.copydiscard.Box, closed.copydiscard.Diagram)
    """
    cache: dict = field(default_factory=dict, init=False, compare=False)

    __hash__ = Declaration.__hash__

    def __set_name__(self, owner: type, name: str):
        self.category, self.name = owner, name

    def bind(self, category: type) -> Self:
        return self

    def __get__(self, instance, owner: type) -> type[T]:
        level = owner if owner in self.cache else getattr(owner, "ar", owner)
        if level not in self.cache:
            self.cache[level] = self.resolve(level)
        return self.cache[level]

    def __call__(self, *args: P.args, **kwargs: P.kwargs) -> T:
        return self.function(*args, **kwargs)

    def resolve(self, level: type) -> type[T]:
        """
        The factory at a ``level``, built unless it is the category declaring
        it, the subscript of a generic level, a level assigning its
        ``*_factory`` by hand or one that is an instance of the factory, e.g.
        the natural numbers of a level, which are their own.

        >>> from discopy import braided
        >>> assert braided.Ty.Nat.Nat is braided.Ty.Nat

        A root parametrised by its ``category`` is subscripted by the level,
        e.g. the instances of the laws of braided diagrams:

        >>> from discopy import rewrite
        >>> assert braided.Diagram.Inequation\\
        ...     is rewrite.Inequation[braided.Diagram]
        """
        if "category" in (param.__name__ for param in getattr(
                self.function, "__type_params__", ())):
            return self.function[level]  # ty: ignore[not-subscriptable]
        if level is self.category:
            return self.function
        if issubclass(level, self.function):
            return level
        legacy = legacy_name(self.name)
        for klass in level.__mro__:
            if legacy in vars(klass):
                import warnings
                warnings.warn(
                    f"{factory_name(klass)}.{legacy} is deprecated, "
                    f"assign {factory_name(klass)}.{self.name} instead.",
                    DeprecationWarning, stacklevel=4)
                return vars(klass)[legacy]
            if klass is self.category:
                break
        if vars(level).get("__is_named_generic__"):
            origin = getattr(level.__origin__, self.name)
            if type_params(origin) != type_params(level.__origin__):
                return origin
            try:
                return origin[level.__values__]
            except TypeError:
                return origin
        return self.build(level)

    @cached_property
    def of_category(self) -> bool:
        """
        Whether the root is an arrow of the category it is declared in,
        e.g. a box, which a level builds as one of its own arrows, rather
        than a cell of a higher ``dimension``, e.g. an
        :class:`~discopy.cat.Equation`, a step of the rewrites of the
        category, which a level inherits.

        >>> from discopy import cat
        >>> assert factories(cat.Arrow)["Box"].of_category
        >>> assert not factories(cat.Arrow)["Equation"].of_category
        """
        return issubclass(self.function, self.category) and getattr(
            self.function, "dimension", 1) == getattr(
                self.category, "dimension", 1)

    @cached_property
    def parents(self) -> tuple[str, ...]:
        """
        The names of the factories of the category that the root subclasses
        directly or through bases that are not factories, e.g. the box of
        :class:`~discopy.linear.cat.Structural`, or the ``Atom`` of a type,
        e.g. the wire of a :class:`~discopy.closed.copydiscard.Product`.
        """
        roots = {
            getattr(self.category, name): name for name in (
                *(() if "Box" in factories(self.category) else ("Atom", )),
                *factories(self.category))
            if name != self.name and hasattr(self.category, name)}

        def walk(klass: type) -> Iterator[str]:
            for base in klass.__bases__:
                if base in roots:
                    yield roots[base]
                elif issubclass(base, self.category):
                    yield from walk(base)
        is_cell = issubclass(self.function, self.category)\
            and not self.of_category
        return () if is_cell else tuple(dict.fromkeys(walk(self.function)))

    @cached_property
    def lower(self) -> tuple[str, ...]:
        """
        The names of the factories of a category above that the root
        subclasses, e.g. the braid of :class:`~discopy.symmetric.Swap`: at a
        level with a base above the category, e.g. the ribbon diagrams below
        compact diagrams, the factory subclasses theirs too.

        >>> from discopy import compact, ribbon
        >>> assert factories(compact.Diagram)["Swap"].lower == ("Braid", )
        >>> assert issubclass(compact.Swap, ribbon.Braid)
        """
        return tuple(dict.fromkeys(
            name for base in self.function.__bases__
            if not issubclass(base, self.category)
            and isinstance(category := getattr(base, "ar", None), type)
            for name in factories(category)
            if getattr(category, name, None) is base))

    def mixins(self, level: type) -> tuple[type, ...]:
        """
        The bases of a box's root that are no category, nor a class of one,
        nor a base of ``level`` or of its parents, e.g. the
        :class:`~discopy.utils.BinaryBoxConstructor` of a swap: the factory
        at ``level`` lists them before its box, as the root does, so that a
        swap puts its ``left`` and ``right`` before its box at every level,
        and the braid of a level above linearises with it.

        >>> from discopy import closed, utils
        >>> mro = closed.symmetric.Swap.__mro__
        >>> assert mro.index(utils.BinaryBoxConstructor) < mro.index(
        ...     closed.symmetric.Box)
        """
        def before_box(root: type, base: type) -> bool:
            mro = root.__mro__
            box = next(i for i, klass in enumerate(mro) if isinstance(
                category := getattr(klass, "ar", None), type)
                and getattr(category, "Box", None) is klass)
            return mro.index(base) < box
        roots = [getattr(base, self.name) for base in level.__bases__
                 if isinstance(getattr(base, self.name, None), type)]
        return () if "Box" not in self.parents else tuple(
            base for base in self.function.__bases__
            if not isinstance(getattr(base, "ar", None), type)
            and not issubclass(level, base) and not any(
                issubclass(getattr(level, parent), base)
                for parent in self.parents)
            and all(before_box(root, base) for root in roots
                    if issubclass(root, base)))

    def build(self, level: type, extension: type | None = None) -> type[T]:
        """
        The subclass of the factories of the bases of ``level``, its parents at
        ``level`` and ``level`` itself, with the ``extension`` first, or the
        root when no base of ``level`` has the factory. A class that depends on
        no level, i.e. that is no morphism, has no parent and refers to no
        category, e.g. :class:`~discopy.monoidal.Layer`, is that of the base,
        but a level is built anew at each level, e.g. the type of a diagram
        category, which knows the terms of its level.

        >>> from discopy import braided, monoidal
        >>> assert braided.Ty is not monoidal.Ty
        >>> assert issubclass(braided.Ty, monoidal.Ty)
        """
        roots = list(dict.fromkeys(
            value for base in level.__bases__
            if isinstance(value := getattr(base, self.name, None), type)))
        roots = [root for root in roots if not any(
            other is not root and issubclass(other, root) for other in roots)]
        lower = tuple(
            value for base in level.__bases__
            if not issubclass(base, self.category) for name in self.lower
            if isinstance(value := getattr(base, name, None), type))
        rebound = {
            key: level for klass in reversed([
                klass for root in (self.function, *roots)
                for klass in root.__mro__
                if vars(klass).get("ar") is not klass])
            for key, value in vars(klass).items()
            if isinstance(value, type) and value is not level
            and is_level(value)
            and issubclass(level, value)}
        if extension is None and not roots and not lower:
            return self.function
        if extension is None and len(roots) == 1 and not self.parents\
                and not rebound and not is_level(self.function)\
                and not self.of_category:
            return roots[0]
        name = (extension or self.function).__name__
        bases = tuple(dict.fromkeys((
            *(() if extension is None else (extension, )), *roots,
            *(getattr(level, parent) for parent in self.parents
              if parent != "Box"), *lower, *self.mixins(level),
            *(getattr(level, parent) for parent in self.parents
              if parent == "Box"),
            *((level, ) if self.of_category else ()))))
        module = sys.modules.get(level.__module__)
        existing = vars(module).get(name) if module is not None else None
        qualname = f"{level.__qualname__}.{name}"\
            if existing is not None and existing is not extension else name
        doc = extension.__doc__ if extension is not None else None
        if not doc:
            def reference(root):
                origin = vars(root).get("__origin__", root)
                path = f"{origin.__module__}.{origin.__qualname__}"
                return f":class:`{factory_name(root)} <{path}>`"

            description = inspect.cleandoc(self.function.__doc__ or name)
            paragraph = description.split("\n\n", 1)[0].replace("\n", " ")
            summary = re.split(r"\. +(?=[A-Z])", paragraph, maxsplit=1)[0]
            summary = summary.rstrip(".")
            references = ", ".join(map(reference, roots))
            doc = f"{summary} (from {references})." if roots else summary + "."
        namespace = rebound | {
            "__module__": level.__module__, "__qualname__": qualname,
            "__doc__": doc}
        built = types.new_class(
            name, bases, exec_body=lambda body: body.update(namespace))
        if is_level(self.function):
            built.ar = built
        return built


@dataclass(repr=False)
class Generator[**P, T](Factory[P, T]):
    """
    A :class:`Factory` whose class is the conclusion of an inference rule with
    no morphism among its premises, e.g. the braid of two atoms is
    :meth:`~discopy.abc.BraidedCategory.atomic_braid`. Every box it builds
    reads the rule as its ``rule`` and the objects the rule takes as its
    ``premises``, so that a functor sends it to the rule of its codomain on
    the image of its premises, see :meth:`~discopy.cat.Functor.__call__`,
    rather than each level matching the class of its boxes.

    A class whose boxes conclude different rules, e.g. an evaluation on
    the left or on the right, or one of them only when undecorated, e.g. a
    spider with no phase, defines its own ``rule``, :obj:`None` for a box
    that concludes none, which a functor then maps as any other box.

    Parameters:
        rule : The rule the generator concludes.

    Example
    -------
    >>> from discopy.abc import BraidedCategory
    >>> from discopy.braided import Braid, Ty
    >>> x, y = Ty("x"), Ty("y")
    >>> assert Braid.rule.function is BraidedCategory.atomic_braid.function
    >>> assert Braid(x, y).premises == {"x": x, "y": y}
    >>> assert Braid(x, y).rule(**Braid(x, y).premises) == Braid(x, y)
    """
    rule: Rule = None  # ty: ignore[invalid-assignment]

    __hash__ = Declaration.__hash__

    def __set_name__(self, owner: type, name: str):
        super().__set_name__(owner, name)
        if "rule" not in vars(self.function):
            self.function.rule = classproperty(
                lambda cls, rule=self.rule: rule.bind(cls.ar))


def type_params(cls: type) -> tuple[str, ...]:
    """
    The names of the type parameters of a class, those of the first class in
    its method resolution order that has any, as a subscript reads them.

    >>> from discopy import cat, tensor
    >>> assert type_params(tensor.Box) == ("dtype", )
    >>> assert type_params(cat.Equation) == ("category", )
    """
    return next((tuple(param.__name__ for param in klass.__type_params__)
                 for klass in cls.__mro__ if klass.__type_params__), ())


def factories(category: type) -> dict[str, Factory]:
    """
    The factories of a ``category``, by name, those of its subclasses
    overriding those of its bases. A factory that a level shadows with a
    behaviour, e.g. the trace of a pivotal diagram made of cups and caps, is
    still a factory of it: the class it builds there is the generator that
    level does not use.

    >>> from discopy import symmetric, pivotal
    >>> names = set(factories(symmetric.Diagram))
    >>> assert {"Box", "Swap", "Permutation"} <= names
    >>> assert "Trace" in factories(pivotal.Diagram)
    """
    return {
        name: value for base in reversed(category.__mro__)
        for name, value in vars(base).items() if isinstance(value, Factory)}


def axiom[**P, T](
        equation: Callable[Concatenate[Any, P], Equation[T]]
) -> Axiom[P, Equation[T]]:
    """
    Decorate an equation as a categorical axiom: a classmethod of its
    category, implicitly, whose remaining parameters are generated.
    """
    return Axiom(equation)


def rule[**P, T](
        function: Callable[Concatenate[Any, P], T]) -> Rule[P, T]:
    """
    Decorate an operation as an inference rule: a classmethod of its
    category, implicitly, from its premises to its conclusion.

    Above an abstract operation, e.g. ``then``, the rule is its signature:
    the parameters are the premises, the first one the receiver of an
    instance method, and calling the rule calls the operation of that
    receiver, or of the category for a classmethod. The rule shares the
    name of the operation, which a category implements as usual, and
    stays in :attr:`~Testable.rules`. ``@abstractmethod`` under it marks
    the operation abstract and lets type checkers accept the empty body.

    >>> from discopy.abc import Category
    >>> from discopy.cat import Arrow, Ob
    >>> f = Arrow.rules["id"](x=Ob("x"))
    >>> assert Category.rules["then"](g=f, f=f) == f.then(f)
    """
    sequent = getattr(function, "__func__", function)
    if not getattr(sequent, "__isabstractmethod__", False):
        return Rule(function)
    signature = inspect.signature(sequent)
    is_classmethod = isinstance(function, classmethod)

    @wraps(sequent)
    def dispatch(cls, *args, **kwargs):
        receiver, *premises = signature.bind(
            *(cls, *args) if is_classmethod else args, **kwargs).args
        return getattr(receiver, sequent.__name__)(*premises)

    parameters = list(signature.parameters.values())
    if not is_classmethod:
        parameters.insert(0, inspect.Parameter(
            "cls", inspect.Parameter.POSITIONAL_OR_KEYWORD))
    dispatch.__signature__ = signature.replace(parameters=parameters)
    return Rule(dispatch)


# B024: strategy is optional, see the docstring
class Testable[T](ABC, metaclass=Deprecated):  # noqa: B024
    """
    A testable class states axioms, which its subclasses inherit along with
    the structure they axiomatise, and says how to generate the terms those
    axioms quantify over with :meth:`strategy`.

    A :class:`~discopy.abc.Category` states the laws of a categorical
    structure, a :class:`Serialisable` those of writing a term down and
    reading it back, which is why the two meet here rather than in either.
    """

    @classmethod
    def strategy(cls, **params) -> st.SearchStrategy[T]:
        """
        Build a `search strategy
        <https://hypothesis.readthedocs.io/en/latest/data.html>`_ for the
        instances of ``cls``: implementing it is how a category enrols in
        the property matrix, see :meth:`enrolled`.

        An override that delegates to another strategy accepts
        ``**params``, pops the parameters it consumes and forwards the
        rest, so that a caller's bounds pass through unchanged. A terminal
        strategy instead declares exactly the parameters it implements: a
        constraint it cannot honour fails loudly as an unexpected keyword
        rather than being silently dropped.

        The default raises, deliberately not as an
        :func:`abc.abstractmethod`, which would make every category that has
        not implemented one uninstantiable rather than merely unchecked.

        >>> from discopy.abc import Category
        >>> Category.strategy()
        Traceback (most recent call last):
         ...
        NotImplementedError: No strategy implemented for abc.Category.
        """
        raise NotImplementedError(
            f"No strategy implemented for {factory_name(cls)}.")

    def __init_subclass__(cls, **kwargs):
        """
        A class assigned in the body of a subclass to the name of a
        :class:`Factory` it inherits, and subclassing the root of it, e.g.
        ``ob = Ty`` in a diagram category, is that factory at the subclass
        rather than an attribute hiding it, so that the levels below build
        theirs from it, as :meth:`extend` does.

        >>> from discopy import rigid, pivotal
        >>> assert "ob" not in vars(rigid.Diagram)
        >>> assert rigid.Diagram.ob is rigid.Ty
        >>> assert issubclass(pivotal.Diagram.ob, rigid.Ty)

        A ``*_factory`` defined in the body, e.g. an ``equation_factory``
        written before :meth:`~discopy.abc.Category.Equation`, defines the
        name that replaced it, see :class:`Deprecated`.
        """
        super().__init_subclass__(**kwargs)
        for name in [name for name in vars(cls) if modern_name(name)]:
            value = vars(cls)[name]
            type.__delattr__(cls, name)
            setattr(cls, name, value)
        for name, factory in factories(cls).items():
            value = vars(cls).get(name)
            if isinstance(value, type) and factory.category is not cls\
                    and issubclass(value, factory.function):
                factory.cache[cls] = value
                delattr(cls, name)

    @classmethod
    def declared[D: Declaration](cls, kind: type[D]) -> dict[str, D]:
        """
        The declarations of a kind inherited by ``cls``, by name, subclasses
        overriding bases, bound to ``cls``.

        Names are collected before they are filtered, so that assigning
        anything that is not a declaration over an inherited axiom drops it
        altogether, rather than restating it. Each axiom is named after the
        attribute it is stored under, so that a law weakened beside its
        failing declaration, e.g. ``dagger_involution_monoidal``, is a cell
        of its own in the matrix. A rule is named after itself and only a
        declaration replaces it, so that implementing the operation it is
        declared on, e.g. ``then``, keeps it, and declaring it
        :meth:`~Declaration.inapplicable` under another attribute does not
        hide the operation.
        """
        visible = {}
        for base in reversed(cls.__mro__):
            visible |= {
                value.name if isinstance(value, Rule) else name: value
                for name, value in base.__dict__.items()
                if isinstance(value, Rule)
                or not isinstance(visible.get(name), Rule)}
        return {name: replace(value.bind(cls), name=name)
                for name, value in visible.items()
                if isinstance(value, kind)}

    @overload
    @classmethod
    def factory[S: type](cls, root: S) -> S: ...

    @overload
    @classmethod
    def factory[S: type](cls, root: Rule) -> Callable[[S], S]: ...

    @classmethod
    def factory[S: type](cls, root: S | Rule) -> S | Callable[[S], S]:
        """
        Declare a class as a :class:`Factory` of ``cls`` named after it, e.g.
        ``@Diagram.factory`` above ``class Swap`` binds ``Diagram.Swap``, which
        every level below builds a subclass of, or, given a rule, as the
        :class:`Generator` concluding it, e.g.
        ``@Diagram.factory(BraidedCategory.atomic_braid)`` above
        ``class Braid``, which defines the ``premises`` of its boxes.

        Example
        -------
        >>> from discopy import braided, symmetric
        >>> assert isinstance(vars(braided.Diagram)["Braid"], Generator)
        >>> assert issubclass(symmetric.Diagram.Braid, braided.Braid)
        """
        if isinstance(root, Rule):
            return lambda klass: cls.declare(Generator(klass, rule=root))
        return cls.declare(Factory(root))

    @classmethod
    def declare[S: type](
            cls, factory: Factory[..., S], name: str | None = None) -> S:
        """
        Bind a :class:`Factory` to ``cls`` under ``name``, by default the
        name of its class, e.g. the wire
        :class:`~discopy.linear.monoidal.BangOb` of a linear type is its
        ``Bang``.

        Example
        -------
        >>> from discopy import symmetric
        >>> factory = vars(symmetric.Diagram)["Swap"]
        >>> assert factory.category is symmetric.Diagram
        >>> assert factory.name == "Swap"
        """
        name = name or factory.function.__name__
        factory.__set_name__(cls, name)
        setattr(cls, name, factory)
        return factory.function

    @classmethod
    def extend[S: type](cls, extension: S) -> S:
        """
        Extend the :class:`Factory` of ``cls`` named after a class, e.g.
        ``@Diagram.extend`` above ``class Swap`` in :mod:`~discopy.compact`.
        A class that subclasses the root of the factory or the level is the
        factory at that level as it is written, bases included. Any other class
        is a mixin holding what the level adds: the factory is built with it
        first among its bases.

        Raises:
            TypeError : When the factory was already built at that level.

        Example
        -------
        >>> from discopy import symmetric, compact
        >>> assert issubclass(compact.Swap, symmetric.Swap)
        >>> try:
        ...     compact.Diagram.extend(compact.Swap)
        ... except TypeError as error:
        ...     print(error)
        compact.Diagram.Swap was built before compact.Swap extends it.
        """
        factory = factories(cls)[extension.__name__]
        level = getattr(cls, "ar", cls)
        if level in factory.cache:
            raise TypeError(
                f"{factory_name(level)}.{factory.name} was built before "
                f"{factory_name(extension)} extends it.")
        factory.cache[level] = extension if issubclass(
            extension, (factory.function, level))\
            else factory.build(level, extension)
        return factory.cache[level]

    axioms = classproperty(lambda cls: cls.declared(Axiom))
    """ The axioms inherited by ``cls``, see :meth:`declared`. """

    rules = classproperty(lambda cls: cls.declared(Rule))
    """ The rules inherited by ``cls``, see :meth:`declared`. """

    @classmethod
    def subclasses(cls) -> tuple[type[Self], ...]:
        """
        Every transitive subclass of ``cls``, ``cls`` itself included, once,
        in the order a breadth-first walk of the subclass graph meets it.

        >>> from discopy.cat import Arrow, Box
        >>> assert Arrow.subclasses()[0] is Arrow
        >>> assert Box in Arrow.subclasses()
        """
        found, queue = {cls: None}, [cls]
        while queue:
            for subclass in queue.pop(0).__subclasses__():
                if subclass not in found:
                    found[subclass] = None
                    queue.append(subclass)
        return tuple(found)

    @classmethod
    def enrolled(cls) -> "tuple[type[Testable], ...]":
        """
        The categories the property matrix checks, by name: those that state
        laws, generate their terms and are their own ``ar``. A box inherits
        the strategy of the category it lives in, whose terms it is part of,
        rather than being a category of its own, while a type is a category
        of its own, the free coloured monoid on its wires. A box that is not
        the generator of its category but defines a strategy of its own,
        e.g. a lambda term, is checked on the terms that strategy generates,
        and so is a testable that is no category at all, e.g. a proof net,
        but not a structural box, e.g. a braid, which the laws of its
        category over :class:`Generated` boxes check instead, e.g.
        :meth:`~discopy.monoidal.Diagram.generation`.
        A class its module does not reach by its qualified name, e.g. one
        defined in a doctest, is not enrolled, so that the matrix does not
        depend on which doctests ran before it.
        A :class:`TestableGeneric` is checked on the subscripts by the
        parameters its ``checked_params`` names, and on no other, while a
        class of its own that subclasses a subscript, e.g. a circuit, a
        tensor diagram of complex numbers, is checked as any other class.

        >>> from discopy.cat import Arrow, Box
        >>> from discopy.quantum.circuit import Circuit
        >>> assert Circuit in Testable.enrolled()
        >>> from discopy.monoidal import Ty
        >>> from discopy.closed.monoidal import TermBase
        >>> assert Arrow in Testable.enrolled() and Ty in Testable.enrolled()
        >>> assert Box not in Testable.enrolled()
        >>> from discopy.lambek.abstract.proofnet import ProofNet
        >>> assert TermBase in Testable.enrolled()
        >>> assert ProofNet in Testable.enrolled()
        """
        def generates(testable):
            try:
                testable.strategy()
            except NotImplementedError:
                return False
            return True

        def own_terms(testable):
            ar = getattr(testable, "ar", None)
            return ar is testable or (ar is None or isinstance(ar, type))\
                and "strategy" in vars(testable)\
                and getattr(testable, "Box", None) is not testable\
                and testable not in getattr(ar, "structural_boxes", ())

        def is_reachable(testable):
            origin = testable.__origin__\
                if "__is_named_generic__" in vars(testable) else testable
            found = sys.modules.get(origin.__module__)
            for name in origin.__qualname__.split("."):
                found = getattr(found, name, None)
            return found is origin

        def is_subscripted(testable):
            return "__is_named_generic__" not in vars(testable) and any(
                "__is_named_generic__" in vars(base)
                for base in testable.__mro__[1:])

        checked = {
            generic[param] for generic in TestableGeneric.subclasses()[1:]
            if "__is_named_generic__" not in vars(generic)
            and not is_subscripted(generic)
            for param in generic.checked_params()}
        return tuple(sorted((
            testable for testable in cls.subclasses()
            if (testable in checked
                or not issubclass(testable, TestableGeneric)
                or is_subscripted(testable))
            and own_terms(testable) and is_reachable(testable)
            and testable.axioms and generates(testable)), key=factory_name))

    @classmethod
    def axiom_matrix(cls, once: bool = False,
                     kind: type[Declaration] = Axiom) -> list[Declaration]:
        """
        Every law of every :meth:`enrolled` category, or every declaration
        of another ``kind``, e.g. its rules, bound to it, or only ``once``
        per declaration: bound to the enrolled category nearest the class
        declaring it, rather than to every category inheriting it. A
        category restating a law, broken, weakened or modulo a quotient,
        declares it anew and is the nearest to that.

        >>> from discopy.abc import Category
        >>> for law in (Category.unitality, Category.rules["then"]):
        ...     assert len([cell for cell in Testable.axiom_matrix(
        ...         True, type(law)) if cell.function is law.function]) == 1
        """
        cells = [
            law for testable in cls.enrolled()
            for law in testable.declared(kind).values()]
        if not once:
            return cells
        nearest = {}
        for law in cells:
            distance, declaring = next(
                (i, base) for i, base in enumerate(law.category.__mro__)
                if law.name in (
                    {value.name for value in vars(base).values()
                     if isinstance(value, Rule)}
                    if isinstance(law, Rule) else vars(base)))
            key = (declaring, law.name)
            if key not in nearest or distance < nearest[key][0]:
                nearest[key] = (distance, law)
        return sorted(
            (law for _, law in nearest.values()),
            key=lambda law: (factory_name(law.category), law.name))


no_strategy = Testable.__dict__["strategy"]
"""
The default :meth:`Testable.strategy`, under a name that can be assigned: a
category that would inherit a strategy for terms it cannot read back, e.g.
a pregroup diagram, declares ``strategy = no_strategy`` to stay out of the
matrix until it implements its own.
"""


def attribute_key(value, _active: frozenset = frozenset()) -> tuple:
    """
    The key an attribute is compared by in :meth:`Sortable.order_key`,
    ranked by kind so that any two keys compare: ``None``, then numbers,
    strings, terms with :code:`serialised_attrs`, tuples, sets and frozensets
    (sorted by element key), dicts (sorted by item key), shortest first then
    lexicographically, and anything else by its ``repr``. A real number is
    ranked by its value, whatever its type, and so is a complex one with no
    imaginary part; a container met again inside itself is keyed by its
    ``repr``, the ids of those being read held in ``_active``.

    >>> assert attribute_key(None) < attribute_key(2) < attribute_key(10)
    >>> assert attribute_key(10) < attribute_key("a") < attribute_key(("b", ))
    >>> assert attribute_key(("b", )) < attribute_key(("a", "a"))
    >>> assert attribute_key({1, 2}) == attribute_key(frozenset({2, 1}))
    >>> assert attribute_key({"a": 1, "b": 2})\\
    ...     == attribute_key({"b": 2, "a": 1})
    """
    if value is None:
        return (0, )
    if isinstance(value, numbers.Complex) and not isinstance(
            value, numbers.Real) and value.imag == 0:
        value = value.real
    if isinstance(value, numbers.Real) and value == value:
        return (1, value)
    if isinstance(value, str):
        return (2, value)
    if isinstance(value, Sortable) and hasattr(value, "serialised_attrs"):
        return (3, value.order_key())
    if isinstance(value, (tuple, frozenset, set, dict)):
        if id(value) in _active:
            return (7, repr(value))
        key = partial(attribute_key, _active=_active | {id(value)})
        if isinstance(value, tuple):
            return (4, len(value), tuple(map(key, value)))
        if isinstance(value, (frozenset, set)):
            return (5, len(value), tuple(sorted(map(key, value))))
        return (6, len(value), tuple(sorted(
            (key(k), key(v)) for k, v in value.items())))
    return (7, repr(value))


class Sortable:
    """
    A mixin for the types whose terms are totally ordered by their syntax:
    a type that declares :code:`serialised_attrs`, the arguments of its
    constructor as its signature lists them, is ordered by them, see
    :meth:`compare`. A serialisable type with an order of its own, e.g. a
    matrix ordered pointwise, is not sortable.

    Example
    -------
    >>> from discopy.cat import Ob
    >>> from discopy.matrix import Matrix
    >>> assert isinstance(Ob("x"), Sortable)
    >>> assert not isinstance(Matrix.id(1), Sortable)
    >>> assert sorted(map(Ob, "zxy")) == list(map(Ob, "xyz"))
    """
    serialised_attrs: ClassVar[tuple[str, ...]]

    def order_key(self) -> tuple:
        """
        The factory of a term then the :func:`attribute_key` of each of its
        :code:`serialised_attrs`, which :meth:`compare` compares
        lexicographically.

        >>> from discopy.cat import Box, Ob
        >>> print(*Box("f", Ob("x"), Ob("y"), data=[1]).order_key())
        cat.Box (2, 'f') (3, ('cat.Ob', (2, 'x'))) (3, ('cat.Ob', (2, 'y'))) \
(1, False) (7, '[1]') (4, 0, ()) (2, 'bubble')
        """
        return (factory_name(type(self)), *(
            attribute_key(getattr(self, attr.lstrip("*")))
            for attr in self.serialised_attrs if attr != "*"))

    def compare(self, other, relation: Callable[[Any, Any], bool]) -> bool:
        """
        Whether two terms are in a ``relation`` between keys, e.g.
        :func:`operator.lt`: each is keyed by its :meth:`order_key`, i.e. by
        factory then by its :code:`serialised_attrs` lexicographically, then
        by ``repr``, which is how ``<``, ``<=``, ``>`` and ``>=`` are defined.
        Of two terms with distinct ``repr``, as transparency asks of unequal
        ones, exactly one is less than the other, and two equal terms of
        distinct ``repr``, e.g. colours of distinct labels, are ordered too.

        >>> from discopy.cat import Box, Ob
        >>> x, y, z = map(Ob, "xyz")
        >>> f, g = Box("f", x, y), Box("f", x, z)
        >>> assert f < g and not g < f and g > f and f <= f and g >= f
        >>> assert Box("f", y, y) < Box("g", x, x)
        >>> h = Box("f", x, y, data=1)
        >>> assert (f < h) != (h < f) and not f < f
        >>> assert sorted([g, f]) == sorted([f, g]) == [f, g]

        Wires are ordered by name, then by colours and dagger.

        >>> from discopy.monoidal import Colour, Diagram, Ty, Wire
        >>> w = Wire("x")
        >>> assert Wire("w") < w < w.dagger() and not w.dagger() < w
        >>> assert w.dagger() > w and not w > w.dagger() and not w < w

        Types are ordered by length first, then lexicographically on the
        objects inside, then by colour.

        >>> x, y, z = map(Ty, "xyz")
        >>> assert sorted([z, x @ y, x, y]) == [x, y, z, x @ y]
        >>> assert x < x[::-1] and x[::-1] > x and not x > x[::-1]
        >>> assert Ty.id(Colour("green")) < Ty.id(Colour("red"))

        Terms of distinct factories are ordered by factory, and a term with
        no :code:`serialised_attrs`, e.g. a diagram, is not ordered.

        >>> from discopy.tensor import Dim
        >>> assert Dim(2) < Colour("x") < Ty("x") < Wire("x")
        >>> Diagram.id(x) < Diagram.id(y)
        Traceback (most recent call last):
        ...
        TypeError: '<' not supported between instances of 'Diagram' and \
'Diagram'
        """
        if not all(hasattr(term, "serialised_attrs") and isinstance(
                term, Sortable) for term in (self, other)):
            return NotImplemented
        left, right = self.order_key(), other.order_key()
        if left != right:
            return relation(left, right)
        return relation(repr(self), repr(other))

    __lt__ = partialmethod(compare, relation=lt)
    __le__ = partialmethod(compare, relation=le)
    __gt__ = partialmethod(compare, relation=gt)
    __ge__ = partialmethod(compare, relation=ge)


class Serialisable[T](Testable[T]):
    """
    A type whose terms are written down and read back: by their
    representation, their string, their pickle, their deep copy and their
    tree, each with the law that it is a roundtrip. A serialisable type need
    not be ordered, e.g. a matrix, whose ``<=`` is pointwise: the syntactic
    order is :class:`Sortable`.
    """

    @classmethod
    def environment(cls) -> dict:
        """
        The namespace the representation of a term reads back in: the
        public names of the package, as ``from discopy import *`` binds
        them, so that a representation qualified by module such as
        ``cat.Box('f', cat.Ob('x'), cat.Ob('y'))`` evaluates, and then
        those of the module the type is defined in, so that one
        printing bare names such as ``Tensor[int]([0], dom=Dim(1),
        cod=Dim(1))`` evaluates too. The module comes second because a
        term prints the names its own module binds: ``Dim`` in
        ``discopy.tensor`` is the one a tensor is built from. Under both
        come numpy's scalar types whose names ``builtins`` lacks, where
        :func:`~discopy.utils.resolve_factory` reads a ``dtype``, so that
        ``Tensor[float32]([1.], dom=Dim(1), cod=Dim(1))`` evaluates, and
        :class:`~fractions.Fraction`, which an exact phase prints as.

        The import is local because the package imports this module.

        >>> import numpy as np
        >>> from discopy.tensor import Box, Dim
        >>> b = Box[np.float32]("f", Dim(1), Dim(1), [0.5])
        >>> assert eval(repr(b), type(b).environment()) == b
        """
        import numpy
        import discopy

        public = lambda namespace: {
            name: value for name, value in namespace.items()
            if not name.startswith("_")}
        scalars = {
            name: value for name, value in vars(numpy).items()
            if isinstance(value, type) and issubclass(value, numpy.generic)
            and name not in vars(builtins)}
        module = sys.modules[cls.__module__]
        return {**scalars, "Fraction": Fraction,
                **public(vars(discopy)), **public(vars(module))}

    @classproperty
    def axioms(cls) -> dict[str, Axiom]:
        """
        The axioms inherited by ``cls``, by name, subclasses overriding bases.

        Names are collected before they are filtered, so that assigning
        anything that is not an axiom over an inherited one drops it
        altogether, rather than restating it.
        """
        visible = {
            name: value
            for base in reversed(cls.__mro__)
            for name, value in base.__dict__.items()}
        return {name: value.bind(cls) for name, value in visible.items()
                if isinstance(value, Axiom)}

    def atoms(self) -> list:
        """
        The generators the string of a term names, see :meth:`str_environment`:
        none by default, e.g. for a matrix, whose string is its representation.
        """
        return []

    @classmethod
    def str_environment(cls, term: Self) -> dict:
        """
        The namespace the string of a term reads back in, under the naming
        convention of STYLE.md: the :meth:`environment` with each of its
        :meth:`atoms` named by an identifier bound to itself by that name,
        raising :class:`NameError` when two of them, or one and the
        environment, take the same name.
        """
        environment = cls.environment()
        for atom in term.atoms():
            name = str(atom)
            if name.isidentifier()\
                    and environment.setdefault(name, atom) != atom:
                raise NameError(messages.NAME_CLASH.format(name, term))
        return environment

    @axiom
    def repr_transparency(cls, term: Self) -> Equation[Self]:
        """
        The representation of a term evaluates back to it, in the
        :meth:`environment` of its type.
        """
        return Equation(eval(repr(term), cls.environment()), term)

    @axiom
    def str_transparency(cls, term: Self) -> Equation[Self]:
        """
        The string of a term evaluates back to it, in its
        :meth:`str_environment`, if its generators are named apart by
        identifiers, as those the strategies draw: a term with two of one
        name is assumed away, one named e.g. ``"a box"`` or ``"class"`` does
        not read back. Nor do the colours of a wire, which no string prints,
        a bubble of other than one argument or a gate with parameters, e.g.
        ``Rz(0.5)``.
        """
        try:
            environment = cls.str_environment(term)
        except NameError:
            # pylint: disable-next=import-outside-toplevel  # off the domain
            from hypothesis import reject
            return reject()
        return Equation(eval(str(term), environment), term)

    @axiom
    def pickling(cls, term: Self) -> Equation[tuple[type[Self], Self]]:
        """
        A term loads back from its pickle, of the same class: the equation
        is between the pairs of a class and a term, since a subscript of a
        :class:`~discopy.utils.NamedGeneric` is part of what a pickle keeps.
        """
        loaded = pickle.loads(pickle.dumps(term))
        return Equation((type(loaded), loaded), (type(term), term))

    @axiom
    def copying(cls, term: Self) -> Equation[tuple[type[Self], Self]]:
        """
        A term is equal to its deep copy, of the same class. Copying goes
        through the same protocol as :meth:`pickling` without the bytes, so
        a class whose reduction drops what its state needs breaks one law
        with the other.
        """
        copied = deepcopy(term)
        return Equation((type(copied), copied), (type(term), term))

    @axiom
    def serialisation(cls, term: Self) -> Equation[Self]:
        """
        A term decodes back from its tree and from the JSON of its tree.
        A type without a tree declares the law inapplicable.
        """
        return Equation(from_tree(term.to_tree()), loads(dumps(term)), term)


class TestableGeneric(NamedGeneric, Testable):
    """
    A testable class with type parameters, e.g. ``Hypergraph[C]``, which
    names the parameters of the subscripts the property matrix checks, see
    :meth:`Testable.enrolled`: a subscript is a class of its own, built on
    demand, so the matrix cannot find it by walking the subclasses, and not
    every subscript generates terms whose laws hold up to its equation.
    """
    @classmethod
    @abstractmethod
    def checked_params(cls) -> tuple:
        """
        The parameters of the subscripts of the class the property matrix
        checks, its default parameter for the class itself.
        """


class Related[category](TestableGeneric, tuple):
    """
    Three instances of the ``category``, an :class:`Equivalence`: two related
    by construction and a third that may be or not, see
    :meth:`Equivalence.related`.
    """
    def __new__(cls, terms):
        terms = tuple(terms)
        if len(terms) != 3:
            raise ValueError("Expected three terms.")
        return super().__new__(cls, terms)

    @classmethod
    def checked_params(cls) -> tuple:
        """ None, a sort of premises being drawn over a category. """
        return ()

    @classmethod
    def strategy(cls, **params) -> st.SearchStrategy[Related]:
        """ Generate the triples the category relates. """
        from hypothesis import strategies as st

        return st.builds(cls, cls.category.related(**params))


class Generated[category](TestableGeneric):
    """
    A box of the ``category`` drawn by the strategy of its class: one of its
    structural boxes, see
    :attr:`~discopy.monoidal.Diagram.structural_boxes`, or one of its plain
    boxes when it has none. The premise of the laws that each box a factory
    builds satisfies, e.g. :meth:`~discopy.monoidal.Diagram.generation`.

    >>> from hypothesis import find
    >>> from discopy import braided
    >>> box = find(Generated[braided.Diagram].strategy(), lambda _: True)
    >>> assert isinstance(box, braided.Braid)
    """
    @classmethod
    def checked_params(cls) -> tuple:
        """ None, a sort of premises being drawn over a category. """
        return ()

    @classmethod
    def strategy(cls, **params) -> st.SearchStrategy:
        """ Generate the boxes the factories of the category build. """
        del params
        from hypothesis import strategies as st

        boxes = cls.category.structural_boxes or (cls.category.Box, )
        return st.sampled_from(boxes).flatmap(lambda box: box.strategy())


class Equivalence(Testable):
    """
    A type with an equivalence relation on its instances besides equality,
    e.g. lambda terms up to the names of their bound variables, and the
    laws of an equivalence relation stated once: reflexivity, symmetry and
    transitivity.

    The relation is the :class:`Equation` subclass ``Equation``,
    which holds when its terms are related. A search over arbitrary
    instances would rarely meet related ones, so the two laws that need
    them quantify over :class:`Related` instances, which the type generates
    with :meth:`related`: two related by construction and a third that may
    be or not, so that a law runs in both directions.

    Example
    -------
    >>> from discopy.closed.monoidal import Ty, TermBase
    >>> X = Ty("X")
    >>> f, g = (X << X)("f"), (X << X)("g")
    >>> terms = X(lambda x: f(x)), X(lambda y: f(y)), g
    >>> assert TermBase.equivalent(*terms[:2])
    >>> assert not TermBase.equivalent(terms[0], g)
    >>> assert TermBase.transitivity(Related[TermBase](terms))
    """
    Equation: ClassVar[type[Equation]]

    @classmethod
    @abstractmethod
    def related(cls, **params) -> st.SearchStrategy[tuple]:
        """
        Generate three instances: two related by construction and a third
        comparable to them, related or not.
        """

    @classmethod
    def equivalent(cls, *terms) -> bool:
        """ Whether the terms are related, by the ``Equation``. """
        return bool(cls.Equation(*terms))

    @axiom
    # the testable.Equation the axiom checks, not the class attribute
    # pylint: disable-next=undefined-variable
    def reflexivity(cls, term: Self) -> Equation:
        """ A term is related to itself. """
        return cls.Equation(term, term)

    @axiom
    # the testable.Equation the axiom checks, not the class attribute
    # pylint: disable-next=undefined-variable
    def symmetry(cls, terms: Related[Self]) -> Equation:
        """ A term is related to another exactly when the other is to it. """
        first, _, third = terms
        return Equation(
            cls.equivalent(first, third), cls.equivalent(third, first))

    @axiom
    # the testable.Equation the axiom checks, not the class attribute
    # pylint: disable-next=undefined-variable
    def transitivity(cls, terms: Related[Self]) -> Equation:
        """
        Terms related to each other are related to the same terms: a third
        term is related to the first exactly when it is to the second,
        which is transitivity in both directions given symmetry.
        """
        first, second, third = terms
        return Equation(
            cls.equivalent(first, third), cls.equivalent(second, third))
