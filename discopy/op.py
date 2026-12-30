# -*- coding: utf-8 -*-

"""
The `opposite <https://ncatlab.org/nlab/show/opposite+category>`_ of a
category, i.e. the same objects with every arrow the other way round: an arrow
``f : x -> y`` of the opposite is an arrow ``f.inside : y -> x`` of the
underlying ``category``.

Composition is reversed and the tensor is not, so the opposite of a monoidal
or symmetric category is monoidal or symmetric, with the swap the other way
round. The opposite of a Markov category is comarkov, its copies read
backwards as merges, and vice versa: :class:`Markov` and :class:`Comarkov`
swap the two.

Summary
-------

.. autosummary::
    :template: class.rst
    :nosignatures:
    :toctree:

    Category
    Monoidal
    Symmetric
    Markov
    Comarkov
    Functor
    Transformation

.. admonition:: Functions

    .. autosummary::
        :template: function.rst
        :nosignatures:
        :toctree:

        opposite
        reverse

Example
-------
A :class:`~discopy.python.finset.Function` sends each input to an output,
so that the merge of two elements is an arrow from ``2`` to ``1``. Its
opposite is the category of cofunctions, i.e. functions read backwards, where
the copy is an arrow from ``1`` to ``2``:

>>> from discopy.abc import Nat
>>> from discopy.python.finset import Function
>>> FinSetOp = Markov[Function]
>>> copy = FinSetOp.copy(Nat(1))
>>> assert copy == FinSetOp(Function.merge(Nat(1)))
>>> assert (copy.dom, copy.cod) == (Nat(1), Nat(2))

Composition is that of the underlying category in the other order:

>>> discard = FinSetOp.discard(Nat(1))
>>> assert copy >> discard @ Nat(1) == FinSetOp.id(Nat(1))
>>> assert (copy >> discard @ Nat(1)).inside\\
...     == (discard @ Nat(1)).inside >> copy.inside

The opposite is a 2-functor from categories to categories, covariant on
functors, see :class:`Functor`, and contravariant on transformations, see
:class:`Transformation`. Its action is :func:`opposite`, and ``Op`` is the
functor on :class:`cat.Functor <discopy.cat.Functor>`, i.e. on the category
of categories, that sends a class, a functor or a transformation to its
opposite. It is involutive on the nose, the opposite of an opposite being
what it wraps, unless it has less structure than :func:`opposite` reads, in
which case it is wrapped again:

>>> from discopy import copydiscard
>>> assert Op(copydiscard.Diagram) is Comarkov[copydiscard.Diagram]
>>> assert Op(Op(copydiscard.Diagram)) is copydiscard.Diagram

so that an indexed category, i.e. a functor into categories, composes with
it into its fibrewise opposite:

>>> from discopy.cat import Ob, Box, Functor as F
>>> x, y = Ob("x"), Ob("y")
>>> g = Box("g", x, y)
>>> I = F({x: copydiscard.Diagram, y: copydiscard.Diagram},
...       {g: copydiscard.Functor.id(copydiscard.Diagram)}, cod=F)
>>> assert (I >> Op)(x) is Comarkov[copydiscard.Diagram]
>>> assert (I >> Op)(g) == Functor.id(Comarkov[copydiscard.Diagram])
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from typing import overload

from discopy import abc, cat, messages, monoidal, symmetric, testable
from discopy.abc import (
    ComarkovCategory, MarkovCategory, MonoidalCategory, SymmetricCategory)
from discopy.testable import (
    Equation, Serialisable, TestableGeneric, quotient)
from discopy.python import finset
from discopy.utils import (
    assert_isinstance, classproperty, factory_name, get_origin, unbiased)

NO_TREE = "The opposite of a category has no tree: it reads back from the "\
    "class of its arrow, which a tree does not name."


@dataclass
class Category[category](
        abc.Category, TestableGeneric, Serialisable["Category"]):
    """
    An arrow of the opposite of ``category``, i.e. an arrow ``inside`` of the
    category read from its codomain to its domain.

    Parameters:
        inside (category) : The arrow of the category, the other way round.

    .. admonition:: Summary

        .. autosummary::

            id
            then
    """
    category = cat.Arrow
    ob = classproperty(lambda cls: cls.category.ob)

    @classmethod
    def checked_params(cls) -> tuple:
        """ The default category, for the class itself, and integer matrices,
        a category with every structure an opposite reads, copies and merges
        included. """
        # pylint: disable-next=import-outside-toplevel  # it imports this
        from discopy.matrix import Matrix
        return (cls.category, Matrix[int])

    inside: category

    def __post_init__(self):
        assert_isinstance(self.inside, self.category)

    @property
    def dom(self):
        """ The domain of the opposite arrow, the codomain of ``inside``. """
        return self.inside.cod

    @property
    def cod(self):
        """ The codomain of the opposite arrow, the domain of ``inside``. """
        return self.inside.dom

    def __repr__(self):
        factory, category = map(
            factory_name, (get_origin(type(self)), self.category))
        return f"{factory}[{category}]({self.inside!r})"

    @classmethod
    def Equation(cls, *terms: Category, **params) -> testable.Equation:
        """
        The equation of a law, compared up to the equation of the underlying
        category.

        Example
        -------
        >>> from discopy.python import Function
        >>> f = Function(lambda x: x + 1, int, int)
        >>> g = Function(lambda x: 1 + x, int, int)
        >>> OpFn = Category[Function]
        >>> assert OpFn.Equation(OpFn(f), OpFn(g))
        """
        return Equation(*terms, **params, up_to=lambda arrow: (
            arrow.dom, arrow.cod, quotient(cls.category, arrow.inside)))

    @classmethod
    def id(cls, dom=None) -> Category:
        """
        The identity, i.e. the identity of the category.

        Parameters:
            dom : The object on which to take the identity.
        """
        return cls(cls.category.id(cls.ob() if dom is None else dom))

    @unbiased
    def then(self, other: Category) -> Category:
        """
        Composition, i.e. the composition of the category in the other order.

        Parameters:
            other : The arrow to compose with.
        """
        assert_isinstance(other, type(self))
        return type(self)(other.inside >> self.inside)

    @classmethod
    def strategy(cls, *, dom=None, cod=None, **params):
        """
        Generate the arrows of the category the other way round, i.e. those
        of its strategy from ``cod`` to ``dom``.
        """
        return cls.category.strategy(dom=cod, cod=dom, **params).map(cls)

    @classmethod
    def environment(cls) -> dict:
        """
        The namespace of :class:`Testable`, with that of the category on top
        so that the representation of ``inside`` reads back too: its own
        environment, or the public names of its module when it has none.
        """
        module = vars(sys.modules[cls.category.__module__])
        public = {
            name: value for name, value in module.items()
            if not name.startswith("_")}
        return dict(super().environment(), **getattr(
            cls.category, "environment", lambda: public)())

    serialisation = Serialisable.serialisation.inapplicable(NO_TREE)


class Monoidal(Category, MonoidalCategory):
    """
    An arrow of the opposite of a monoidal ``category``, with the tensor of
    the category, i.e. the opposite of a monoidal category is monoidal.

    Parameters:
        inside (category) : The arrow of the category, the other way round.
    """
    category = monoidal.Diagram

    @classmethod
    def checked_params(cls) -> tuple:
        """ Integer matrices only: free diagrams are compared on the nose,
        where their opposite does not interchange. """
        # pylint: disable-next=import-outside-toplevel  # it imports this
        from discopy.matrix import Matrix
        return (Matrix[int], )

    @unbiased
    def tensor(self, other: Monoidal) -> Monoidal:
        """
        The tensor, i.e. the tensor of the category in the same order.

        Parameters:
            other : The arrow to tensor with.
        """
        assert_isinstance(other, type(self))
        inside = self.inside @ other.inside  # ty: ignore[unsupported-operator]
        return type(self)(inside)


class Symmetric(Monoidal, SymmetricCategory):
    """
    An arrow of the opposite of a symmetric ``category``, with the swap of
    the category the other way round.

    Parameters:
        inside (category) : The arrow of the category, the other way round.
    """
    category = symmetric.Diagram

    @classmethod
    def swap(cls, left, right) -> Symmetric:
        """
        The swap of ``left`` and ``right``, i.e. that of ``right`` and
        ``left`` in the category.

        Parameters:
            left : The object on the left of the swap.
            right : The object on the right of the swap.
        """
        return cls(cls.category.swap(right, left))


class Markov(Symmetric, MarkovCategory):
    """
    An arrow of the opposite of a comarkov ``category``, whose copies are the
    merges of the category: the opposite of :class:`finset.Function
    <discopy.python.finset.Function>` by default, i.e.
    :class:`finset.Cofunction <discopy.python.finset.Cofunction>`, the free
    Markov category on one object.

    Parameters:
        inside (category) : The arrow of the category, the other way round.
    """
    category = finset.Function

    @classmethod
    def copy(cls, x, n: int = 2) -> Markov:
        """
        The ``n`` copies of ``x``, i.e. their merge in the category.

        Parameters:
            x : The object to copy.
            n : The number of copies.
        """
        return cls(
            cls.category.merge(x, n))  # ty: ignore[invalid-argument-type]


class Comarkov(Symmetric, ComarkovCategory):
    """
    An arrow of the opposite of a Markov ``category``, whose merges are the
    copies of the category: the opposite of :class:`Markov` by default, i.e.
    :class:`finset.Function <discopy.python.finset.Function>` again.

    Parameters:
        inside (category) : The arrow of the category, the other way round.
    """
    category = Markov[finset.Function]

    @classmethod
    def merge(cls, x, n: int = 2) -> Comarkov:
        """
        The merge of ``n`` copies of ``x``, i.e. its copy in the category.

        Parameters:
            x : The object to merge.
            n : The number of copies.
        """
        return cls(cls.category.copy(x, n))


LEVELS = (
    (ComarkovCategory, Markov), (MarkovCategory, Comarkov),
    (SymmetricCategory, Symmetric), (MonoidalCategory, Monoidal),
    (abc.Category, Category))


def reverse(arrow, category: type):
    """
    An arrow of ``category`` read as one of its :func:`opposite`, i.e. the
    arrow it wraps when ``category`` is an opposite, else wrapped.

    Parameters:
        arrow (category) : The arrow to read the other way round.
        category : The category of the arrow.

    Example
    -------
    >>> from discopy.cat import Ob, Box, Arrow
    >>> f = Box("f", Ob("x"), Ob("y"))
    >>> assert reverse(f, Arrow) == Category(f)
    >>> assert reverse(Category(f), Category) == f
    """
    result = opposite(category)
    if isinstance(category, type) and issubclass(category, Category)\
            and result is category.category:
        return arrow.inside
    return result(arrow)


class Functor(cat.Functor):
    """
    The action of the opposite on a functor ``F : C -> D``, i.e. the functor
    ``Op(F) : Op(C) -> Op(D)`` with the same objects, sending an arrow
    ``f`` to the arrow ``F(f)`` read the other way round.

    Parameters:
        functor : The functor ``F``.

    Example
    -------
    >>> from discopy.copydiscard import Ty, Box, Diagram, Functor as F
    >>> x, y = Ty("x"), Ty("y")
    >>> f, g = Box("f", x, y), Box("g", y, x)
    >>> G = F({x: y, y: x}, {f: g}, cod=Diagram)
    >>> h = Op(Diagram)(f)
    >>> assert (h.dom, h.cod) == (y, x)
    >>> assert Op(G)(h) == Op(Diagram)(g) and Op(G)(x) == y

    It is a functor, i.e. it preserves composition and identities:

    >>> assert Op(G)(h >> Op(Diagram)(f.dagger()))\\
    ...     == Op(G)(h) >> Op(G)(Op(Diagram)(f.dagger()))
    >>> assert Op(G)(Op(Diagram).id(x)) == Op(Diagram).id(y)
    """
    def __init__(self, functor: cat.Functor):
        assert_isinstance(functor, cat.Functor)
        self.functor = functor
        super().__init__(self, self, dom=opposite(functor.dom),
                         cod=opposite(functor.cod))

    @classmethod
    def id(cls, dom: type | None = None) -> Functor:
        """
        The identity on the opposite ``dom``, the action of the identity
        functor on the category it is the opposite of.

        Parameters:
            dom : The opposite category, :class:`Category` by default.

        Example
        -------
        >>> from discopy.cat import Functor as F
        >>> assert Op(F.id()) == Functor.id()
        """
        category = opposite(dom or Category)
        return cls(getattr(category, "Functor", cat.Functor).id(category))

    @unbiased
    def then(self, other: Functor) -> Functor:
        """
        The composition of the actions of two functors, the action of their
        composite: ``Op(F) >> Op(G) == Op(F >> G)``.

        Parameters:
            other : The other functor with which to compose.

        Example
        -------
        >>> from discopy.copydiscard import Ty, Diagram, Functor as F
        >>> x, y, z = map(Ty, "xyz")
        >>> G, H = F({x: y}, {}, cod=Diagram), F({y: z}, {}, cod=Diagram)
        >>> assert Op(G) >> Op(H) == Op(G >> H)

        Any other functor is composed as by :meth:`cat.Functor.then
        <discopy.cat.Functor.then>`, an identity dropped:

        >>> assert Op(G) >> cat.Functor.id(Op(Diagram)) == Op(G)
        """
        if isinstance(other, Functor):
            return type(self)(self.functor.then(other.functor))
        plain = cat.Functor(self, self, dom=self.dom, cod=self.cod)
        composite = plain.then(other)
        return self if composite is plain else composite

    def __call__(self, other):
        if isinstance(other, self.dom):
            return reverse(self.functor(reverse(other, self.dom)),
                           self.functor.cod)
        return self.functor(other)

    def __eq__(self, other):
        return type(self) is type(other) and self.functor == other.functor

    def __repr__(self):
        return f"{factory_name(type(self))}({self.functor!r})"


class Transformation(cat.Transformation):
    """
    The action of the opposite on a transformation ``alpha : F => G``, i.e.
    the transformation ``Op(alpha) : Op(G) => Op(F)`` with the same
    components, read the other way round: the opposite is contravariant on
    transformations.

    Parameters:
        transformation : The transformation ``alpha``.

    Example
    -------
    >>> from discopy.cat import Ob, Box, Functor as F
    >>> from discopy.cat import Transformation as T
    >>> X, Y = map(Ob, "XY")
    >>> f = Box("f", X, Y)
    >>> alpha = T({X: f, Y: f[::-1]}, F.id(), F({X: Y, Y: X}, {}))
    >>> assert Op(alpha).dom == Op(alpha.cod) and Op(alpha)(X) == Category(f)

    It is contravariant on composition and preserves identities:

    >>> beta = T({X: f[::-1], Y: f}, alpha.cod, alpha.dom)
    >>> assert Op(alpha >> beta) == Op(beta) >> Op(alpha)
    >>> assert Op(T.id(F.id())) == Transformation.id(Op(F.id()))
    """
    def __init__(self, transformation: cat.Transformation):
        assert_isinstance(transformation, cat.Transformation)
        self.transformation = transformation
        super().__init__(
            lambda x: reverse(transformation(x), transformation.dom.cod),
            Op(transformation.cod), Op(transformation.dom))

    @classmethod
    def id(cls, dom: Functor) -> Transformation:
        """
        The identity on the action ``dom`` of a functor, the action of the
        identity on the functor.

        Parameters:
            dom : The action of a functor.

        Example
        -------
        >>> from discopy.cat import Ob, Functor as F
        >>> G = Op(F({Ob("X"): Ob("Y")}, {}))
        >>> assert Transformation.id(G)(Ob("X")) == Category.id(Ob("Y"))
        """
        assert_isinstance(dom, Functor)
        return cls(cat.Transformation.id(dom.functor))

    @unbiased
    def then(self, other: Transformation) -> Transformation:
        """
        The vertical composition of the actions of two transformations, the
        action of their composite in the other order:
        ``Op(alpha) >> Op(beta) == Op(beta >> alpha)``.

        Parameters:
            other : The other transformation with which to compose.
        """
        assert_isinstance(other, Transformation)
        return type(self)(other.transformation.then(self.transformation))

    def __eq__(self, other):
        return type(self) is type(other)\
            and self.transformation == other.transformation

    def __repr__(self):
        return f"{factory_name(type(self))}({self.transformation!r})"


@overload
def opposite(category: cat.Transformation) -> cat.Transformation: ...


@overload
def opposite(category: cat.Functor) -> cat.Functor: ...


@overload
def opposite(category: type) -> type: ...


def opposite(category):
    """
    The opposite of a category, i.e. the subscript of the most structured of
    :class:`Markov`, :class:`Comarkov`, :class:`Symmetric`,
    :class:`Monoidal` and :class:`Category` whose structure it has, read the
    other way round, and the action of the opposite on a functor, a
    :class:`Functor`, or a transformation, a :class:`Transformation`. The
    opposite of an opposite is what it wraps when it is the opposite this
    builds from it, and the opposite of a less structured one is wrapped
    again, e.g. ``Category[Matrix[int]]`` itself, so that it is an
    involution.

    Parameters:
        category : A category, i.e. an arrow type, a functor or a
            transformation.

    Raises:
        TypeError : When `category` is none of these.

    Example
    -------
    >>> from discopy import cat, symmetric
    >>> from discopy.python.finset import Function
    >>> assert opposite(Function) is Markov[Function]
    >>> assert opposite(symmetric.Diagram) is Symmetric
    >>> assert opposite(opposite(Category[Function])) is Category[Function]
    >>> G = cat.Functor({cat.Ob("x"): cat.Ob("y")}, {})
    >>> assert opposite(opposite(G)) == G
    >>> opposite(int)
    Traceback (most recent call last):
    ...
    TypeError: Expected abc.Category, got int instead.
    """
    if isinstance(category, Functor):
        return category.functor
    if isinstance(category, Transformation):
        return category.transformation
    if isinstance(category, cat.Functor):
        return Functor(category)
    if isinstance(category, cat.Transformation):
        return Transformation(category)
    if isinstance(category, type) and issubclass(category, Category)\
            and opposite(category.category) is category:
        return category.category
    for level, construction in LEVELS:
        if isinstance(category, type) and issubclass(category, level):
            return construction[category]
    raise TypeError(messages.TYPE_ERROR.format(
        factory_name(abc.Category), factory_name(category)
        if isinstance(category, type) else type(category).__name__))


Op = cat.Functor(
    opposite,  # ty: ignore[invalid-argument-type]
    opposite,  # ty: ignore[invalid-argument-type]
    dom=cat.Functor, cod=cat.Functor)
