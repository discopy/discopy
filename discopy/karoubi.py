# -*- coding: utf-8 -*-

"""
The `Karoubi envelope <https://ncatlab.org/nlab/show/Karoubi+envelope>`_ of a
category, i.e. its idempotent splitting.

An object of the Karoubi envelope of a category ``C`` is an idempotent
``e : A -> A`` of ``C``, i.e. with ``e >> e == e``, standing for the pair
``(A, e)``, and a morphism ``f : (A, e) -> (B, e_)`` is a morphism
``f : A -> B`` of ``C`` that both idempotents absorb, i.e. with
``e >> f >> e_ == f``. Composition is that of ``C`` and the identity on
``(A, e)`` is ``e`` itself. The category ``C`` embeds fully and faithfully,
an object ``A`` going to ``(A, id(A))``, and every idempotent of ``C`` splits
there: the envelope is the free completion of ``C`` under the splitting of
idempotents :cite:p:`LambekScott86`. Defined on semicategories, i.e.
categories without identities, the envelope is the right adjoint of the
functor forgetting the identities of a category, which
``DisCoLean.Statements.Karoubi`` proves.

The envelope of a monoidal, symmetric or compact category is one too, with
the tensor, swaps, cups and caps of the category taken between the
idempotents, and that of a dagger category is restricted to the idempotents
that are their own dagger, the :class:`Projection` :cite:p:`Selinger08`.
Idempotence and absorption are checked when the category decides the
equality of morphisms, e.g. :class:`~discopy.tensor.Tensor`, and on sampled
inputs by the property matrix otherwise. A free category has no idempotent
but its identities, so the envelope is interesting over a category with
equations.

Types as retracts of the untyped universe
-----------------------------------------

The motivation is Scott's model of the untyped λ-calculus
:cite:p:`Scott80`: an object ``U`` of a cartesian closed category whose
functions ``U => U`` are a retract of it is a reflexive object, and its
idempotents form a cartesian closed category, the types as retracts of
``U``. Python's ``object`` is such a universe: a function is an object, and
so is a pair. A coercion such as ``bool`` or ``str`` is an idempotent
function on ``object`` and splits as the type of its values, a
:class:`Retract`, with products as pairs and exponentials as coerced
functions. An untyped function becomes typed once it is coerced on either
side, a morphism of :class:`Typed`:

>>> boolean, text = Retract.coercion(bool), Retract.coercion(str)
>>> negation = Function(lambda x: str(not x), object, object)
>>> g = Typed(boolean.idempotent >> negation >> text.idempotent, boolean, text)
>>> assert g.inside([]) == "True" and (g >> Typed.id(text)).inside(0) == "True"

Python cannot decide the equality of functions, so the laws are checked on
the sampled values of :func:`~discopy.testable.values`. That the retracts of
a reflexive object are cartesian closed is proved in Lean, for any cartesian
closed category, by ``DisCoLean.Statements.Karoubi``: Python is an instance of
that theorem that Lean does not check.

Summary
-------

.. autosummary::
    :template: class.rst
    :nosignatures:
    :toctree:

    Ty
    Projection
    Category
    Monoidal
    Symmetric
    Compact
    Dagger
    DaggerMonoidal
    DaggerSymmetric
    DaggerCompact
    Retract
    Typed
    Functor

.. admonition:: Functions

    .. autosummary::
        :template: function.rst
        :nosignatures:
        :toctree:

        Karoubi
        as_pair
        as_function
"""

from __future__ import annotations

from typing import Self, overload

from discopy import (
    abc, cat, compact, messages, monoidal, symmetric)
from discopy.abc import (
    CompactCategory, MonoidalCategory, Pregroup, SymmetricCategory)
from discopy.python.multiplicative import Function
from discopy.testable import (
    Equation, Equation as AbstractEquation, Extensional, Hom, Obj,
    TestableGeneric, Var, axiom, quotient)
from discopy.utils import (
    AxiomError, assert_isinstance, assert_iscomposable, classproperty,
    factory_key, factory_name, get_origin, unbiased, untuplify)


class Ty[category](Pregroup, TestableGeneric):
    """
    An object of the Karoubi envelope: an idempotent ``e : A -> A`` of the
    ``category``, standing for the pair ``(A, e)`` with :attr:`carrier` ``A``.
    Given an object of the category rather than a morphism, it is its
    identity, i.e. the object the category embeds as.

    Idempotence is checked when the category decides the equality of
    morphisms, e.g. :class:`~discopy.tensor.Tensor`, and not when it only
    samples it, e.g. :class:`~discopy.python.Function`, whose idempotents
    the property matrix checks instead, see :meth:`Category.idempotence`.

    Parameters:
        idempotent : The idempotent, or an object of the category.

    Example
    -------
    >>> from discopy.tensor import Tensor, Dim
    >>> e = Tensor[int]([1, 1, 0, 0], Dim(2), Dim(2))
    >>> X = Ty[Tensor[int]](e)
    >>> assert X.carrier == Dim(2) and X @ X == Ty[Tensor[int]](e @ e)
    >>> Ty[Tensor[int]](Tensor[int]([0, 1, 1, 0], Dim(2), Dim(2)))
    Traceback (most recent call last):
    ...
    discopy.utils.AxiomError: Tensor[int]([0, 1, 1, 0], dom=Dim(2), \
cod=Dim(2)) is not idempotent.
    """
    ob = type(None)
    category = cat.Arrow

    @classmethod
    def checked_params(cls) -> tuple:
        """ None, an object is checked as the boundary of its morphisms. """
        return ()

    def __init__(self, idempotent=None):
        category = type(self).category
        if idempotent is None:
            idempotent = category.ob()
        if not isinstance(idempotent, category):
            idempotent = category.id(idempotent)
        if idempotent.dom != idempotent.cod:
            raise AxiomError(messages.NOT_ENDO.format(idempotent))
        self.idempotent = idempotent
        self.check(idempotent)

    @classmethod
    def check(cls, idempotent):
        """
        Raise ``AxiomError`` when the category decides that ``idempotent`` is
        not one, see :meth:`decides`.

        Parameters:
            idempotent : The alleged idempotent.
        """
        if cls.decides(idempotent >> idempotent, idempotent) is False:
            raise AxiomError(messages.NOT_IDEMPOTENT.format(idempotent))

    @classmethod
    def decides(cls, *terms) -> bool | None:
        """
        Whether the terms are equal in the category, or ``None`` when it
        only samples their equality, as an :class:`Extensional` equation of
        functions does.

        >>> from discopy.python import Function
        >>> f = Function(bool, object, object)
        >>> assert Ty[Function].decides(f >> f, f) is None
        """
        equation = cls.category.Equation(*terms)
        return None if isinstance(equation, Extensional) else bool(equation)

    @property
    def carrier(self):
        """ The object ``A`` the idempotent ``e : A -> A`` is on. """
        return self.idempotent.dom

    @classmethod
    def strategy(cls):
        """
        Generate the identities of the objects of the category, the only
        idempotents of a free category, e.g. a morphism of a free monoidal
        category with a box has more boxes when composed with itself.
        """
        return cls.category.ob.strategy().map(cls)

    @classmethod
    def generator_strategy(cls, **params):
        """ Generate the identities of the atomic objects of the category. """
        return cls.category.ob.generator_strategy(**params).map(cls)

    def __eq__(self, other):
        if not isinstance(other, Ty) or self.category != other.category\
                or self.carrier != other.carrier:
            return False
        return self.idempotent is other.idempotent or bool(
            self.category.Equation(self.idempotent, other.idempotent))

    def __hash__(self):
        return hash((factory_key(Ty), self.carrier))

    def __repr__(self):
        factory, category = map(
            factory_name, (get_origin(type(self)), self.category))
        return f"{factory}[{category}]({self.idempotent!r})"

    def __str__(self):
        return f"Ty({self.idempotent})"

    def __len__(self):
        return len(self.carrier)

    def __getitem__(self, key) -> Ty:
        """
        A slice of an identity, i.e. of an object of the category: an
        idempotent that is not one splits into no atoms.

        >>> from discopy.compact import Ty as T
        >>> assert Ty[compact.Diagram](T("x", "y"))[1:] == Ty[
        ...     compact.Diagram](T("y"))
        """
        if self.decides(
                self.idempotent, self.category.id(self.carrier)) is not True:
            raise ValueError(messages.KAROUBI_COUNT.format(self))
        return type(self)(self.carrier[key])

    def tensor(self, *others: Ty) -> Ty:
        """
        The tensor of objects, i.e. of their idempotents.

        Parameters:
            others : The other objects to tensor.

        >>> from discopy import cat
        >>> X = Ty[cat.Arrow](cat.Ob("x"))
        >>> assert X.tensor(X) is NotImplemented
        """
        if not issubclass(self.category, MonoidalCategory) or any(
                not isinstance(other, type(self)) for other in others):
            return NotImplemented
        return type(self)(self.idempotent.tensor(
            *(other.idempotent for other in others)))

    __matmul__ = tensor

    def __rmatmul__(self, other):
        return NotImplemented

    @classmethod
    def unit(cls) -> Ty:
        return cls()

    @property
    def l(self) -> Ty:  # noqa: E743
        """ The left dual, the left transpose of the idempotent. """
        return type(self)(self.idempotent.l)

    @property
    def r(self) -> Ty:
        """ The right dual, the right transpose of the idempotent. """
        return type(self)(self.idempotent.r)


class Projection(Ty):
    """
    A projection :cite:p:`Selinger08`, i.e. an idempotent ``e`` that is its
    own dagger, ``e.dagger() == e``: the objects of the Karoubi envelope of
    a dagger category that has a dagger, see :class:`Dagger`.

    >>> from discopy.tensor import Tensor, Dim
    >>> e = Tensor[int]([1, 1, 0, 0], Dim(2), Dim(2))
    >>> Projection[Tensor[int]](e)
    Traceback (most recent call last):
    ...
    discopy.utils.AxiomError: Tensor[int]([1, 1, 0, 0], dom=Dim(2), \
cod=Dim(2)) is not its own dagger.
    """
    category = compact.Diagram

    @classmethod
    def check(cls, idempotent):
        super().check(idempotent)
        if cls.decides(idempotent.dagger(), idempotent) is False:
            raise AxiomError(messages.NOT_SELF_ADJOINT.format(idempotent))


class Category[category](abc.Category, TestableGeneric):
    """
    A morphism of the Karoubi envelope: a morphism ``f : A -> B`` of the
    ``category`` from ``(A, e)`` to ``(B, e_)`` with ``e >> f >> e_ == f``,
    checked when the category decides it, see :meth:`Ty.decides`.

    Parameters:
        inside : The morphism of the category.
        dom : The domain, an idempotent on ``inside.dom``.
        cod : The codomain, an idempotent on ``inside.cod``.

    Example
    -------
    >>> from discopy.tensor import Tensor, Dim
    >>> e = Tensor[int]([1, 1, 0, 0], Dim(2), Dim(2))
    >>> X = Ty[Tensor[int]](e)
    >>> assert Category[Tensor[int]].id(X).inside == e
    >>> Category[Tensor[int]](Tensor[int].id(Dim(2)), X, X)
    Traceback (most recent call last):
    ...
    discopy.utils.AxiomError: Tensor[int]([1, 0, 0, 1], dom=Dim(2), \
cod=Dim(2)) is not absorbed by its domain and codomain.

    .. admonition:: Summary

        .. autosummary::

            lift
            id
            split
            then
    """
    category = cat.Arrow
    ob = classproperty(lambda cls: Ty[cls.category])

    @classmethod
    def checked_params(cls) -> tuple:
        """
        None, the free categories having no idempotents but identities:
        :class:`DaggerCompact` checks the levels below it on compact
        diagrams, and :class:`Typed` checks idempotents that are not.
        """
        return ()

    def __init__(self, inside, dom: Ty, cod: Ty):
        assert_isinstance(inside, self.category)
        assert_isinstance(dom, self.ob)
        assert_isinstance(cod, self.ob)
        assert_iscomposable(dom.idempotent, inside)
        assert_iscomposable(inside, cod.idempotent)
        self.inside, self.dom, self.cod = inside, dom, cod
        if self.ob.decides(
                dom.idempotent >> inside >> cod.idempotent, inside) is False:
            raise AxiomError(messages.NOT_ABSORBED.format(inside))

    def __eq__(self, other):
        return type(self) is type(other) and (
            self.inside, self.dom, self.cod) == (
                other.inside, other.dom, other.cod)

    def __hash__(self):
        return hash((factory_key(type(self)), self.dom, self.cod))

    def __repr__(self):
        factory, category = map(
            factory_name, (get_origin(type(self)), self.category))
        return f"{factory}[{category}]"\
            f"({self.inside!r}, dom={self.dom!r}, cod={self.cod!r})"

    @classmethod
    def Equation(cls, *terms: Category, **params) -> AbstractEquation:
        """
        The equation of a law, compared by the boundaries of its terms and
        by the equation of the ``category`` on their insides.

        >>> from discopy.python import Function
        >>> f = Function(bool, object, object)
        >>> g = Function(lambda x: not not x, object, object)
        >>> X = Ty[Function](f)
        >>> assert Category[Function].Equation(
        ...     Category[Function](f, X, X), Category[Function](g, X, X))
        """
        return Equation(*terms, **params, up_to=lambda arrow: (
            arrow.dom, arrow.cod, quotient(cls.category, arrow.inside)))

    @classmethod
    def strategy(cls, *, dom=None, cod=None, **params):
        """
        Generate a morphism of the category between the bases of two
        objects, absorbed by their idempotents on either side.
        """
        from hypothesis import strategies as st

        @st.composite
        def arrows(draw):
            source, target = (
                draw(cls.ob.strategy()) if x is None else x
                for x in (dom, cod))
            inside = draw(cls.category.strategy(
                dom=source.carrier, cod=target.carrier, **params))
            return cls(source.idempotent >> inside >> target.idempotent,
                       source, target)
        return arrows()

    @classmethod
    def lift(cls, inside) -> Self:
        """
        A morphism of the category between the identities of its domain and
        codomain, i.e. the embedding of the category in its envelope.

        Parameters:
            inside : The morphism to lift.
        """
        return cls(inside, cls.ob(inside.dom), cls.ob(inside.cod))

    @classmethod
    def id(cls, dom: Ty | None = None) -> Self:
        """
        The identity on an object is its idempotent.

        Parameters:
            dom : The object, the unit by default.
        """
        dom = cls.ob() if dom is None else dom
        return cls(dom.idempotent, dom, dom)

    @classmethod
    def split(cls, x: Ty) -> tuple[Self, Self]:
        """
        The splitting of an object ``(A, e)``: its retraction
        ``e : (A, id(A)) -> (A, e)`` and its section
        ``e : (A, e) -> (A, id(A))``.

        Parameters:
            x : The object to split.

        >>> from discopy.tensor import Tensor, Dim
        >>> X = Ty[Tensor[int]](Tensor[int]([1, 1, 0, 0], Dim(2), Dim(2)))
        >>> retraction, section = Category[Tensor[int]].split(X)
        >>> assert retraction >> section == Category[Tensor[int]].lift(
        ...     X.idempotent)
        >>> assert section >> retraction == Category[Tensor[int]].id(X)
        """
        whole = cls.ob(x.carrier)
        return cls(x.idempotent, whole, x), cls(x.idempotent, x, whole)

    @unbiased
    def then(self, other: Category) -> Self:
        """
        The composition of the category.

        Parameters:
            other : The morphism to compose with.
        """
        assert_isinstance(other, type(self))
        assert_iscomposable(self, other)
        return type(self)(self.inside >> other.inside, self.dom, other.cod)

    @axiom
    def idempotence[X: Obj[Ty]](cls, x: Var[Ty, X]) -> AbstractEquation:
        """
        An object is an idempotent, which the property matrix checks on
        sampled inputs when the category cannot decide it.
        """
        return cls.category.Equation(
            x.idempotent >> x.idempotent, x.idempotent)

    @axiom
    def absorption[A: Obj[Ty], B: Obj[Ty]](
            cls, f: Hom[Self, A, B]) -> AbstractEquation:
        """ A morphism is absorbed by its domain and codomain. """
        return cls.category.Equation(
            f.dom.idempotent >> f.inside >> f.cod.idempotent, f.inside)

    @axiom
    def splitting[X: Obj[Ty]](cls, x: Var[Ty, X]) -> AbstractEquation:
        """
        Every idempotent of the category splits in its envelope: the lift of
        ``e : A -> A`` is the retraction ``e : (A, id(A)) -> (A, e)`` then
        the section ``e : (A, e) -> (A, id(A))``, which give back the
        identity on ``(A, e)`` the other way round.
        """
        retraction, section = cls.split(x)
        return Equation(
            (retraction >> section, section >> retraction),
            (cls.lift(x.idempotent), cls.id(x)),
            up_to=lambda pair: tuple(quotient(cls, f) for f in pair))


class Monoidal(Category, MonoidalCategory):
    """
    The Karoubi envelope of a monoidal ``category``: the tensor of objects
    and morphisms is that of the category, the tensor of two idempotents
    being one.

    >>> from discopy.tensor import Tensor, Dim
    >>> e = Tensor[int]([1, 1, 0, 0], Dim(2), Dim(2))
    >>> K = Monoidal[Tensor[int]]
    >>> assert K.id(K.ob(e)) @ K.id(K.ob(e)) == K.id(K.ob(e @ e))
    """
    category = monoidal.Diagram

    def tensor(self, *others: Monoidal) -> Self:
        """
        The tensor of the category.

        Parameters:
            others : The other morphisms to tensor.
        """
        for other in others:
            assert_isinstance(other, type(self))
        return type(self)(
            self.inside.tensor(*(other.inside for other in others)),
            self.dom.tensor(*(other.dom for other in others)),
            self.cod.tensor(*(other.cod for other in others)))


class Symmetric(Monoidal, SymmetricCategory):
    """
    The Karoubi envelope of a symmetric ``category``: the swap of two
    objects is that of their bases after their idempotents, natural in
    the category.

    >>> from discopy.tensor import Tensor, Dim
    >>> e = Tensor[int]([1, 1, 0, 0], Dim(2), Dim(2))
    >>> K = Symmetric[Tensor[int]]
    >>> X, Y = K.ob(e), K.ob(Dim(3))
    >>> assert K.swap(X, Y) >> K.swap(Y, X) == K.id(X @ Y)
    """
    category = symmetric.Diagram

    @classmethod
    def swap(cls, left: Ty, right: Ty) -> Self:
        """
        The swap of the category after the idempotents.

        Parameters:
            left : The object on the left.
            right : The object on the right.
        """
        inside = left.idempotent @ right.idempotent\
            >> cls.category.swap(left.carrier, right.carrier)
        return cls(inside, left @ right, right @ left)

    braid = swap


class Compact(Symmetric, CompactCategory):
    """
    The Karoubi envelope of a compact ``category``: the dual of an object is
    the transpose of its idempotent, and its cups and caps are those of the
    category, after and before the idempotents, and so is its trace, over
    an object given by keyword or a number of atoms of an identity.

    >>> from discopy.tensor import Tensor, Dim
    >>> e = Tensor[int]([1, 1, 0, 0], Dim(2), Dim(2))
    >>> K = Compact[Tensor[int]]
    >>> X = K.ob(e)
    >>> assert X @ K.caps(X.r, X) >> K.cups(X, X.r) @ X == K.id(X)
    """
    category = compact.Diagram

    @classmethod
    def cups(cls, left: Ty, right: Ty) -> Self:
        """
        The cups of the category after the idempotents.

        Parameters:
            left : The left-hand side of the cups.
            right : Its right dual.
        """
        if left.r != right:
            raise AxiomError(messages.NOT_ADJOINT.format(left, right))
        inside = left.idempotent @ right.idempotent\
            >> cls.category.cups(left.carrier, right.carrier)
        return cls(inside, left @ right, cls.ob())

    @classmethod
    def caps(cls, left: Ty, right: Ty) -> Self:
        """
        The caps of the category before the idempotents.

        Parameters:
            left : The left-hand side of the caps.
            right : Its left dual.
        """
        if left.l != right:
            raise AxiomError(messages.NOT_ADJOINT.format(left, right))
        inside = cls.category.caps(left.carrier, right.carrier)\
            >> left.idempotent @ right.idempotent
        return cls(inside, cls.ob(), left @ right)

    @property
    def l(self) -> Self:  # noqa: E743
        """ The left transpose, from the left dual of the codomain. """
        return type(self)(self.inside.l, self.cod.l, self.dom.l)

    @property
    def r(self) -> Self:
        """ The right transpose, from the right dual of the codomain. """
        return type(self)(self.inside.r, self.cod.r, self.dom.r)

    def trace(self, n: int = 1, left: bool = False, *,
              dom: Ty | None = None, cod: Ty | None = None,
              mem: Ty | None = None) -> Self:
        """
        The trace of the category over the carrier of ``mem``, which the
        idempotent of ``mem`` leaves alone, since ``self`` absorbs it. The
        ``n`` atoms of an identity are traced over when ``mem`` is not
        given, and the domain and codomain are what is left of an identity
        when they are not, see :meth:`Ty.__getitem__`.

        Parameters:
            n : The number of atoms to trace over, when ``mem`` is not given.
            left : Whether to trace on the left.
            dom : The domain of the trace.
            cod : The codomain of the trace.
            mem : The object traced over.
        """
        def rest(boundary, k):
            return boundary[k:] if left else boundary[:len(boundary) - k]
        if mem is None and not n:
            return self
        if mem is None:
            mem = self.dom[:n] if left else self.dom[len(self.dom) - n:]
        dom, cod = (rest(boundary, len(mem)) if x is None else x
                    for x, boundary in ((dom, self.dom), (cod, self.cod)))
        if (self.dom, self.cod) != (
                (mem @ dom, mem @ cod) if left else (dom @ mem, cod @ mem)):
            raise AxiomError(messages.NOT_TRACEABLE.format(self, mem))
        return type(self)(
            self.inside.trace(len(mem.carrier), left=left), dom, cod)

    rotate_contravariance = CompactCategory.rotate_contravariance.failing(
        messages.FEEDBACK_HAS_NO_ROTATION)
    adjunction = CompactCategory.adjunction.failing(
        messages.FEEDBACK_HAS_NO_ROTATION)


class Dagger(Category):
    """
    The Karoubi envelope of a dagger ``category`` restricted to its
    :class:`Projection`, on which the dagger of a morphism is that of the
    category :cite:p:`Selinger08`.

    >>> from discopy.tensor import Tensor, Dim
    >>> p = Tensor[int]([1, 0, 0, 0], Dim(2), Dim(2))
    >>> K = Dagger[Tensor[int]]
    >>> f = K(Tensor[int]([2, 0, 0, 0], Dim(2), Dim(2)), K.ob(p), K.ob(p))
    >>> assert f.dagger() == f and K.id(K.ob(p)).dagger() == K.id(K.ob(p))
    """
    has_dagger = True
    ob = classproperty(lambda cls: Projection[cls.category])

    def dagger(self) -> Self:
        """ The dagger of the category, from codomain to domain. """
        return type(self)(self.inside.dagger(), self.cod, self.dom)

    @axiom
    def self_adjointness[X: Obj[Ty]](cls, x: Var[Ty, X]) -> AbstractEquation:
        """ An object is its own dagger. """
        return cls.category.Equation(x.idempotent.dagger(), x.idempotent)


class DaggerMonoidal(Dagger, Monoidal):
    """
    The Karoubi envelope of a dagger monoidal ``category``.

    >>> from discopy.tensor import Tensor, Dim
    >>> p = Tensor[int]([1, 0, 0, 0], Dim(2), Dim(2))
    >>> K = DaggerMonoidal[Tensor[int]]
    >>> X = K.ob(p) @ K.ob(Dim(3))
    >>> assert K.id(X).dagger() == K.id(X)
    """
    category = monoidal.Diagram


class DaggerSymmetric(DaggerMonoidal, Symmetric):
    """
    The Karoubi envelope of a dagger symmetric ``category``.

    >>> from discopy.tensor import Tensor, Dim
    >>> p = Tensor[int]([1, 0, 0, 0], Dim(2), Dim(2))
    >>> K = DaggerSymmetric[Tensor[int]]
    >>> X, Y = K.ob(p), K.ob(Dim(3))
    >>> assert K.swap(X, Y).dagger() == K.swap(Y, X)
    """
    category = symmetric.Diagram


class DaggerCompact(DaggerSymmetric, Compact):
    """
    The Karoubi envelope of a dagger compact ``category``.

    >>> from discopy.tensor import Tensor, Dim
    >>> p = Tensor[int]([1, 0, 0, 0], Dim(2), Dim(2))
    >>> K = DaggerCompact[Tensor[int]]
    >>> X = K.ob(p)
    >>> assert K.cups(X, X.r).dagger() == K.caps(X, X.r)
    """
    category = compact.Diagram

    @classmethod
    def checked_params(cls) -> tuple:
        """ The compact diagrams, for the levels below as well. """
        return (cls.category, )


LEVELS = (
    (CompactCategory, Compact, DaggerCompact),
    (SymmetricCategory, Symmetric, DaggerSymmetric),
    (MonoidalCategory, Monoidal, DaggerMonoidal),
    (abc.Category, Category, Dagger))
""" The levels of the envelope by those of the category, without and with
a dagger, highest first. """


def as_pair(x) -> tuple:
    """
    A Python object as a pair: itself when it is a tuple of two, else the
    pair of it with itself, a retraction of ``object`` onto pairs of objects
    that the tuple of two objects is a section of.

    >>> assert as_pair((1, "a")) == (1, "a") and as_pair(1) == (1, 1)
    """
    return x if isinstance(x, tuple) and len(x) == 2 else (x, x)


def as_function(x):
    """
    A Python object as a function: itself when it is callable, else the
    constant function to it, a retraction of ``object`` onto the functions
    from ``object`` to ``object``, which are objects themselves.

    >>> assert as_function(len) is len and as_function(1)("a") == 1
    """
    return x if callable(x) else (lambda _: x)


class Retract(Ty):
    """
    A Python type as a retract of ``object``, the untyped universe: an
    idempotent function on a tuple of objects, e.g. a coercion such as
    ``bool`` or ``str``.

    The functions of one object to another are objects, and so are the
    pairs of objects, so the retracts of one object are closed under
    :meth:`product` and :meth:`exponential` :cite:p:`Scott80`.

    Parameters:
        idempotent : An idempotent :class:`~discopy.python.Function`, or the
            types of a tuple, e.g. ``object``.

    Example
    -------
    >>> boolean = Retract.coercion(bool)
    >>> assert boolean.idempotent([]) is False and boolean.carrier == Retract(
    ...     object).carrier
    """
    category = Function

    @classmethod
    def coercion(cls, function=None) -> Retract:
        """
        The retract of one object given by an idempotent Python function,
        the identity by default.

        Parameters:
            function : The idempotent, e.g. ``bool``.

        >>> assert Retract.coercion(str).idempotent(1) == "1"
        """
        return cls(Function(
            (lambda x: x) if function is None else function, object, object))

    def product(self, other: Retract) -> Retract:
        """
        The product of two retracts of one object, as pairs of objects.

        Parameters:
            other : The retract on the right of the pair.

        >>> both = Retract.coercion(bool).product(Retract.coercion(str))
        >>> assert both.idempotent((0, 1)) == (False, "1")
        """
        first, second = self.idempotent, other.idempotent

        def pair(x):
            left, right = as_pair(x)
            return first(left), second(right)
        return type(self)(Function(pair, object, object))

    def exponential(self, other: Retract) -> Retract:
        """
        The retract of the functions from ``other`` to ``self``, as functions
        of one object, coerced on either side.

        Parameters:
            other : The exponent, i.e. the retract of the inputs.

        >>> boolean = Retract.coercion(bool)
        >>> negation = boolean.exponential(boolean).idempotent(lambda x: not x)
        >>> assert negation("") is True and negation(1) is False
        """
        base, exponent = self.idempotent, other.idempotent

        def function(x):
            return lambda y: base(as_function(x)(exponent(y)))
        return type(self)(Function(function, object, object))

    @classmethod
    def strategy(cls):
        """
        Generate the unit or a retract of one object, from ``object``,
        ``bool``, ``str`` and the functions of an object, by one
        :meth:`product` or :meth:`exponential` at most: a law tensors up to
        three, and their equality is checked on every tuple of sampled
        values.
        """
        from hypothesis import strategies as st

        leaves = st.sampled_from((None, bool, str, as_function)).map(
            cls.coercion)
        trees = st.one_of(leaves, st.tuples(leaves, leaves).flatmap(
            lambda pair: st.sampled_from(
                (pair[0].product(pair[1]), pair[0].exponential(pair[1])))))
        return st.lists(trees, max_size=1).map(
            lambda xs: cls().tensor(*xs))


class Typed(Symmetric):
    """
    Python functions between retracts of ``object``, i.e. untyped functions
    that the coercions of their domain and codomain absorb: typed Python,
    checked on sampled inputs, see :func:`~discopy.testable.values`.

    >>> boolean = Retract.coercion(bool)
    >>> negation = Function(lambda x: not x, object, object)
    >>> f = Typed(boolean.idempotent >> negation, boolean, boolean)
    >>> assert Typed.Equation(f >> f, Typed.id(boolean))
    """
    category = Function
    ob = Retract

    @classmethod
    def checked_params(cls) -> tuple:
        """ Python functions, the class itself. """
        return (cls.category, )

    @classmethod
    def strategy(cls, *, dom=None, cod=None, **params):
        """
        Generate a function of objects tabled on the sampled values, and
        constant elsewhere, between the coercions on either side.
        """
        del params
        from hypothesis import reject, strategies as st

        @st.composite
        def functions(draw):
            source, target = (
                draw(cls.ob.strategy()) if x is None else x
                for x in (dom, cod))
            xs, ys = (Function.arguments(x.carrier) for x in (source, target))
            if xs and not ys:
                return reject()
            table = {args: draw(st.sampled_from(ys)) for args in xs}
            default = draw(st.sampled_from(ys)) if ys else ()
            inside = Function(
                lambda *args: untuplify(table.get(args, default)),
                source.carrier, target.carrier)
            return cls(source.idempotent >> inside >> target.idempotent,
                       source, target)
        return functions()


class Functor(cat.Functor):
    """
    The action of :func:`Karoubi` on a functor ``F : C -> D``, i.e. the
    functor applying ``F`` to idempotents and to morphisms alike.

    Parameters:
        functor : The functor ``F``.

    Example
    -------
    >>> from discopy.compact import Ty as T, Box, Diagram as D, Functor as F
    >>> x, y = T("x"), T("y")
    >>> G = F({x: y}, {Box("f", x, x): Box("g", y, y)}, cod=D)
    >>> f = Karoubi(D).lift(Box("f", x, x))
    >>> assert Karoubi(G)(f) == Karoubi(D).lift(Box("g", y, y))
    """
    def __init__(self, functor: cat.Functor):
        assert_isinstance(functor, cat.Functor)
        self.functor = functor
        super().__init__(self, self, dom=Karoubi(functor.dom),
                         cod=Karoubi(functor.cod))

    @unbiased
    def then(self, other: Functor) -> Functor:
        """
        The composition of the actions of two functors, the action of their
        composite: ``Karoubi(F) >> Karoubi(G) == Karoubi(F >> G)``. Any
        other functor is composed as by :meth:`cat.Functor.then
        <discopy.cat.Functor.then>`, an identity dropped.

        Parameters:
            other : The other functor with which to compose.

        Example
        -------
        >>> from discopy.compact import Ty, Diagram, Functor as F
        >>> G = F({Ty("x"): Ty("y")}, {}, cod=Diagram)
        >>> K = Karoubi(Diagram)
        >>> assert Karoubi(G) >> cat.Functor.id(K) == Karoubi(G)
        """
        if isinstance(other, Functor):
            return type(self)(self.functor.then(other.functor))
        plain = cat.Functor(self, self, dom=self.dom, cod=self.cod)
        composite = plain.then(other)
        return self if composite is plain else composite

    def __call__(self, other):
        if isinstance(other, Ty):
            return self.cod.ob(self.functor(other.idempotent))
        if isinstance(other, Category):
            return self.cod(*map(self, (other.inside, other.dom, other.cod)))
        return self.functor(other)

    def __eq__(self, other):
        return type(self) is type(other) and self.functor == other.functor

    def __repr__(self):
        return f"{factory_name(type(self))}({self.functor!r})"


@overload
def Karoubi(category: cat.Functor, dagger: bool = False) -> Functor: ...


@overload
def Karoubi(category: type, dagger: bool = False) -> type[Category]: ...


def Karoubi(category, dagger=False):
    """
    The Karoubi envelope of a ``category`` at the highest of its levels
    among compact, symmetric, monoidal and plain, restricted to its
    :class:`Projection` and with a dagger when ``dagger``, and its action
    on a functor, a :class:`Functor`.

    Parameters:
        category : A category, i.e. an arrow type, or a functor.
        dagger : Whether to take the dagger envelope of a dagger category.

    Raises:
        TypeError : When ``dagger`` and ``category`` has no dagger.

    Example
    -------
    >>> from discopy import cat, compact, monoidal
    >>> from discopy.python import Function
    >>> assert Karoubi(compact.Diagram) is Compact
    >>> assert Karoubi(compact.Diagram, dagger=True) is DaggerCompact
    >>> assert Karoubi(Function) is Symmetric[Function]
    >>> Karoubi(Function, dagger=True)
    Traceback (most recent call last):
    ...
    TypeError: python.multiplicative.Function has no dagger.
    >>> from discopy.interaction import Compact as Int
    >>> Karoubi(Int[Function], dagger=True)  # doctest: +ELLIPSIS
    Traceback (most recent call last):
    ...
    TypeError: interaction.Compact[...Function] has no dagger.
    """
    if isinstance(category, cat.Functor):
        return Functor(category)
    inner = category
    while isinstance(getattr(inner, "natural", None), type)\
            and issubclass(inner.natural, abc.Category):
        inner = inner.natural
    if dagger and abc.Category.has_dagger in (
            getattr(x, "has_dagger", abc.Category.has_dagger)
            for x in (category, inner)):
        raise TypeError(messages.NO_DAGGER_CATEGORY.format(
            factory_name(category)))
    level = next(
        levels[2 if dagger else 1] for levels in LEVELS
        if issubclass(category, levels[0]))
    return level[category]
