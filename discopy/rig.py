"""
CMon-enriched categories, whose free ones are the arrows of :mod:`~discopy.cat`
and the diagrams of :mod:`~discopy.monoidal` with their sums, rigs, their
one-object case, and the rigs of scalars, each with the strongest structure it
implements: a :class:`Rig` when its elements have no negatives, a
:class:`Ring` when they do.

A rig wraps a Python value and takes its two operations from its class:
``+`` is its sum and ``*``, also written ``@`` and ``>>`` as in any
:class:`~discopy.abc.Monoid`, its product, with ``zero()`` and ``id()`` as
their units.

Summary
-------

.. autosummary::
    :template: class.rst
    :nosignatures:
    :toctree:

    CMonCategory
    CMonMonoidalCategory
    Rig
    Ring
    Boolean
    Natural
    Tropical
    Viterbi
    Integer
    Real
    Complex

Example
-------
The same polynomial evaluates in every rig, e.g. :math:`x \\times y + z`
counts in :class:`Natural`, decides in :class:`Boolean` and finds the
shortest path in :class:`Tropical`:

>>> poly = lambda x, y, z: x * y + z
>>> assert poly(*map(Natural, (2, 3, 4))) == Natural(10)
>>> assert poly(*map(Boolean, (True, False, True))) == Boolean(True)
>>> assert poly(*map(Tropical, (2, 3, 4))) == Tropical(4)
"""

from __future__ import annotations

import operator
from abc import abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from math import inf
from numbers import (
    Complex as ComplexNumber, Integral, Real as RealNumber)
from types import NoneType
from typing import Any, ClassVar, Self

from discopy.abc import (
    Category, ColouredMonoid, Monoid, MonoidalCategory)
from discopy.testable import Equation, Hom, Obj, Tensor, Var, axiom, rule
from discopy.utils import assert_isinstance


class CMonCategory[C0, C1: CMonCategory](Category[C0, C1]):
    """
    A `CMon-enriched category
    <https://ncatlab.org/nlab/show/CMon-enriched+category>`_ is a category
    whose homs are commutative monoids, with the sum ``+`` of parallel
    arrows and the :meth:`zero` between any two objects as unit, such that
    composition is bilinear: it distributes over sums on either side and
    the zero absorbs it.

    Like every category, it comes with a designated wide dagger
    subcategory, the arrows with :attr:`~discopy.abc.Category.has_dagger`,
    which a functor preserves. The enrichment is stated here, not on
    :class:`~discopy.abc.Category`: a category need not have sums.

    Example
    -------
    >>> f, g = Natural(2), Natural(3)
    >>> assert f + g == g + f == Natural(5)
    >>> assert sum([f, g]) == f + g and f + Natural.zero() == f
    """
    @abstractmethod
    def __add__(self, other: C1) -> C1:
        """ The sum of two parallel arrows. """

    def __radd__(self, other):
        """ The sum starting from ``0``, as the builtin :func:`sum` does. """
        return self if other == 0 else NotImplemented

    @classmethod
    @abstractmethod
    def zero(cls, dom: C0, cod: C0) -> C1:
        """ The zero arrow, the unit of the sum, from ``dom`` to ``cod``. """

    @axiom
    def sum_associativity[A: Obj[C0], B: Obj[C0]](
            cls, f: Hom[C1, A, B], g: Hom[C1, A, B], h: Hom[C1, A, B]
    ) -> Equation[Hom[C1, A, B]]:
        """ The sum of arrows is associative. """
        return cls.Equation((f + g) + h, f + (g + h))

    @axiom
    def sum_commutativity[A: Obj[C0], B: Obj[C0]](
            cls, f: Hom[C1, A, B], g: Hom[C1, A, B]
    ) -> Equation[Hom[C1, A, B]]:
        """ The sum of arrows is commutative. """
        return cls.Equation(f + g, g + f)

    @axiom
    def sum_unitality[A: Obj[C0], B: Obj[C0]](
            cls, f: Hom[C1, A, B]) -> Equation[Hom[C1, A, B]]:
        """ The zero is a unit for the sum, on either side. """
        zero = cls.zero(f.dom, f.cod)
        return cls.Equation(zero + f, f, f + zero)

    @axiom
    def bilinearity[A: Obj[C0], B: Obj[C0], C: Obj[C0], D: Obj[C0]](
            cls, f: Hom[C1, B, C], g: Hom[C1, B, C], h: Hom[C1, A, B],
            k: Hom[C1, C, D]
    ) -> Equation[tuple[Hom[C1, A, C], Hom[C1, B, D]]]:
        """ Composition distributes over the sum, on either side. """
        return cls.tuple_equation(
            (h.then(f + g), (f + g).then(k)),
            (h.then(f) + h.then(g), f.then(k) + g.then(k)))

    @axiom
    def zero_absorption[A: Obj[C0], B: Obj[C0], C: Obj[C0]](
            cls, f: Hom[C1, A, B], g: Hom[C1, B, C]
    ) -> Equation[tuple[Hom[C1, A, C], Hom[C1, A, C]]]:
        """ Composing with a zero gives the zero, on either side. """
        return cls.tuple_equation(
            (cls.zero(f.dom, f.cod).then(g), f.then(cls.zero(g.dom, g.cod))),
            (cls.zero(f.dom, g.cod), cls.zero(f.dom, g.cod)))

    @rule
    def plus[A: Obj[C0], B: Obj[C0]](
            cls, f: Hom[C1, A, B], g: Hom[C1, A, B]) -> Hom[C1, A, B]:
        """ The sum of two parallel arrows is parallel to them. """
        return f + g

    @rule
    def nil[A: Obj[C0], B: Obj[C0]](
            cls, a: Var[C0, A], b: Var[C0, B]) -> Hom[C1, A, B]:
        """ The zero goes between the objects it is given. """
        return cls.zero(a, b)


class CMonMonoidalCategory[C0: ColouredMonoid, C1: CMonMonoidalCategory](
        CMonCategory[C0, C1], MonoidalCategory[C0, C1]):
    """
    A CMon-enriched monoidal category is a :class:`CMonCategory` and a
    :class:`~discopy.abc.MonoidalCategory` whose tensor is bilinear
    too: it distributes over sums and the zero absorbs it, on either side.

    Example
    -------
    >>> from discopy.monoidal import Box, Diagram
    >>> f, g, h = Box("f", "x", "y"), Box("g", "x", "y"), Box("h", "z", "w")
    >>> assert issubclass(Diagram, CMonMonoidalCategory)
    >>> assert (f + g) @ h == f @ h + g @ h
    >>> assert Diagram.zero(f.dom, f.cod) @ h == Diagram.zero(
    ...     f.dom @ h.dom, f.cod @ h.cod)
    """
    @axiom
    def tensor_bilinearity[A: Obj[C0], B: Obj[C0], C: Obj[C0], D: Obj[C0]](
            cls, f: Hom[C1, A, B], g: Hom[C1, A, B], h: Hom[C1, C, D]
    ) -> Equation[tuple[Hom[C1, Tensor[A, C], Tensor[B, D]],
                        Hom[C1, Tensor[C, A], Tensor[D, B]]]]:
        """ The tensor distributes over the sum, on either side. """
        return cls.tuple_equation(
            ((f + g).tensor(h), h.tensor(f + g)),
            (f.tensor(h) + g.tensor(h), h.tensor(f) + h.tensor(g)))

    @axiom
    def tensor_zero_absorption[
            A: Obj[C0], B: Obj[C0], C: Obj[C0], D: Obj[C0]](
            cls, f: Hom[C1, A, B], h: Hom[C1, C, D]
    ) -> Equation[tuple[Hom[C1, Tensor[A, C], Tensor[B, D]],
                        Hom[C1, Tensor[C, A], Tensor[D, B]]]]:
        """ The tensor with a zero is the zero, on either side. """
        return cls.tuple_equation(
            (cls.zero(f.dom, f.cod).tensor(h),
             h.tensor(cls.zero(f.dom, f.cod))),
            (cls.zero(f.dom @ h.dom, f.cod @ h.cod),
             cls.zero(h.dom @ f.dom, h.cod @ f.cod)))


@dataclass(frozen=True)
class Rig[C1: Rig](CMonCategory[NoneType, C1], Monoid[C1]):
    """
    A `rig <https://ncatlab.org/nlab/show/rig>`_, a ring without negatives,
    is a monoid whose elements also have a commutative sum over which the
    product distributes: a :class:`CMonCategory` with a single object, as a
    :class:`~discopy.abc.Group` is a :class:`~discopy.abc.Groupoid` with
    one. Its product is its composition, and :meth:`~CMonCategory.zero`
    ignores its two objects.

    An element wraps a Python value, and its class gives the operations on
    values: ``add`` and ``mul``, with units ``zero_value`` and
    ``one_value``. Its laws are those of a CMon-category:
    :meth:`~CMonCategory.bilinearity` is distributivity,
    :meth:`~CMonCategory.zero_absorption` the zero absorbing the product.

    Parameters:
        value : The Python value of the element.

    Example
    -------
    >>> class Max(Rig):
    ...     add, mul = staticmethod(max), staticmethod(min)
    ...     zero_value, one_value = 0, 1
    >>> assert Max(.5) + Max(.2) == Max(.5) and Max(.5) * Max(.2) == Max(.2)
    >>> assert issubclass(Rig, CMonCategory) and issubclass(Rig, Monoid)
    """
    has_dagger = True
    value: Any
    add: ClassVar[Callable] = staticmethod(operator.add)
    mul: ClassVar[Callable] = staticmethod(operator.mul)
    zero_value: ClassVar[Any] = 0
    one_value: ClassVar[Any] = 1
    values: ClassVar[tuple] = (0, 1, 2, 3)
    """ The values a law is checked on, exact under both operations. """

    def __post_init__(self):
        """ Check the value, which a subclass may restrict. """

    @classmethod
    def id(cls, dom=None) -> Self:
        """ The one of the rig, the unit of its product. """
        return cls(cls.one_value)

    @classmethod
    def zero(cls, dom=None, cod=None) -> Self:
        """ The zero of the rig, the unit of its sum. """
        return cls(cls.zero_value)

    def __add__(self, other: Self) -> Self:
        assert_isinstance(other, type(self))
        return type(self)(self.add(self.value, other.value))

    def dagger(self) -> Self:
        """
        The dagger of an element, itself: the product of every rig here
        commutes, so the identity reverses it. A rig whose product does not
        commute overrides it, and :class:`Complex` takes the conjugate.

        >>> assert Natural(2).dagger() == Natural(2)
        """
        return self

    def __repr__(self):
        value = f"float({str(self.value)!r})" if self.value in (inf, -inf)\
            else repr(self.value)
        return f"{type(self).__name__}({value})"

    def tensor(self, *others: Self) -> Self:
        """ The product of an element with ``others``, also written ``*``. """
        result = self
        for other in others:
            assert_isinstance(other, type(self))
            result = type(self)(self.mul(result.value, other.value))
        return result

    __mul__ = tensor

    @classmethod
    def strategy(cls, **_):
        """ Generate the elements of :attr:`values`. """
        from hypothesis import strategies as st

        return st.sampled_from(cls.values).map(cls)


class Ring[C1: Ring](Rig[C1]):
    """
    A `ring <https://ncatlab.org/nlab/show/ring>`_ is a :class:`Rig` whose
    elements have negatives, their inverses for the sum, here the negatives
    of their values.

    Example
    -------
    >>> assert Integer(2) - Integer(3) == -Integer(1)
    >>> assert issubclass(Ring, Rig) and "negation" in Ring.axioms
    """
    values: ClassVar[tuple] = (-2, -1, 0, 1, 2)

    def __neg__(self) -> Self:
        return type(self)(-self.value)

    def __sub__(self, other):
        return self + -other

    @axiom
    def negation[A: Obj[NoneType], B: Obj[NoneType]](
            cls, f: Hom[C1, A, B]) -> Equation[Hom[C1, A, B]]:
        """ An element plus its negative is the zero, on either side. """
        return cls.Equation(
            f + -f, cls.zero(f.dom, f.cod), -f + f)

    @rule
    def minus[A: Obj[NoneType], B: Obj[NoneType]](
            cls, f: Hom[C1, A, B]) -> Hom[C1, A, B]:
        """ The negative of an element is parallel to it. """
        return -f  # ty: ignore[invalid-return-type]


class Boolean(Rig):
    """
    The booleans with ``or`` as sum and ``and`` as product, the rig of
    relations.

    >>> assert Boolean(True) + Boolean(False) == Boolean(True)
    >>> assert Boolean(True) * Boolean(False) == Boolean.zero()
    """
    add = staticmethod(operator.or_)
    mul = staticmethod(operator.and_)
    zero_value, one_value, values = False, True, (False, True)

    def __post_init__(self):
        if not isinstance(self.value, bool):
            raise ValueError(f"Expected a boolean, got {self.value!r}.")


class Natural(Rig):
    """
    The natural numbers, the rig of counting.

    >>> assert Natural(2) * Natural(3) + Natural.id() == Natural(7)
    >>> Natural(-1)
    Traceback (most recent call last):
    ...
    ValueError: Expected a natural number, got -1.
    """
    def __post_init__(self):
        if operator.index(self.value) < 0:
            raise ValueError(f"Expected a natural number, got {self.value}.")


class Tropical(Rig):
    """
    The tropical rig, with ``min`` as sum and ``+`` as product, whose zero is
    infinity and one is zero: the rig of shortest paths.

    >>> assert Tropical(2) + Tropical(3) == Tropical(2)
    >>> assert Tropical(2) * Tropical(3) == Tropical(5)
    >>> assert Tropical(2) + Tropical.zero() == Tropical(2)
    >>> Tropical.zero()
    Tropical(float('inf'))
    """
    add, mul = staticmethod(min), staticmethod(operator.add)
    zero_value, one_value, values = inf, 0, (inf, 0, 1, 2, 3)

    def __post_init__(self):
        if not self.value > -inf:
            raise ValueError(f"Expected a number or inf, got {self.value}.")


class Viterbi(Rig):
    """
    The Viterbi rig of probabilities, with ``max`` as sum and ``*`` as
    product: the rig of most likely paths.

    >>> assert Viterbi(.5) + Viterbi(.25) == Viterbi(.5)
    >>> assert Viterbi(.5) * Viterbi(.5) == Viterbi(.25)
    """
    add = staticmethod(max)
    zero_value, one_value, values = 0., 1., (0., .25, .5, 1.)

    def __post_init__(self):
        if not 0 <= self.value <= 1:
            raise ValueError(f"Expected a probability, got {self.value}.")


class Integer(Ring):
    """
    The integers, the initial ring.

    >>> assert Integer(2) * -Integer(3) == Integer(-6)
    """
    def __post_init__(self):
        if not isinstance(self.value, Integral):
            raise ValueError(f"Expected an integer, got {self.value!r}.")


class Real(Ring):
    """
    The real numbers as floats, a ring up to rounding: its laws are checked
    on small integers, which floats hold exactly.

    >>> assert Real(.5) + Real(.5) == Real.id()
    """
    zero_value, one_value = 0., 1.
    values = (-2., -1., 0., .5, 1., 2.)

    def __post_init__(self):
        if not isinstance(self.value, RealNumber):
            raise ValueError(f"Expected a real number, got {self.value!r}.")


class Complex(Ring):
    """
    The complex numbers, a ring up to rounding like :class:`Real`.

    >>> assert Complex(1j) * Complex(1j) == -Complex.id()
    """
    zero_value, one_value = 0j, 1 + 0j
    values = (-1 + 0j, 0j, 1 + 0j, 1j, -1j, 1 + 1j)

    def __post_init__(self):
        if not isinstance(self.value, ComplexNumber):
            raise ValueError(
                f"Expected a complex number, got {self.value!r}.")

    def dagger(self) -> Self:
        """
        The dagger of a complex number, its conjugate.

        >>> assert Complex(1 + 2j).dagger() == Complex(1 - 2j)
        """
        return type(self)(self.value.conjugate())
