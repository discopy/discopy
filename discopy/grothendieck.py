# -*- coding: utf-8 -*-

"""
The strict `Grothendieck construction
<https://ncatlab.org/nlab/show/Grothendieck+construction>`_ of an indexed
category ``F : C -> Cat`` (a :class:`cat.Functor <discopy.cat.Functor>` whose
codomain is :class:`cat.Functor <discopy.cat.Functor>`), returning a category
class in the style of :func:`~discopy.para.Para`.

An object of :func:`Grothendieck` ``(F)`` is a pair ``(c, x)`` where ``c``
is an object of ``C`` and ``x`` is an object of ``F(c)``, see :class:`Ob`.
An arrow ``(c, x) -> (d, y)`` is a pair ``(f, phi)`` where ``f : c -> d``
in ``C`` and:

- covariantly (:class:`Category`, ``op=False``): ``phi : F(f)(x) -> y`` in
  ``F(d)``, composed by ``(f >> g, F(g)(phi) >> psi)``;
- contravariantly (:class:`Contravariant`, ``op=True``):
  ``phi : x -> F(f)(y)`` in ``F(c)``, composed by
  ``(f >> g, phi >> F(f)(psi))``.

Passing ``op=True`` lets a contravariant indexing be defined directly on
``C`` rather than on :class:`op.Category <discopy.op.Category>` ``[C]``.
Only strict indexings are supported: ``F`` must preserve identities and
composition on the nose, with no unitor or compositor.

:func:`simple` builds the simple fibration indexing of a Markov category
``C``: each fibre :class:`Simple` ``[C, c]`` is the coKleisli category of
the reader comonad ``c @ -``, and reindexing precomposes with ``f @ id``.
When ``C`` is cartesian, ``Grothendieck(simple(C), op=True)`` is the
category of Myers' charts over ``C``, and
``Grothendieck(simple(C) >> op.Op, op=True)`` recovers the category of
:class:`lens.Markov <discopy.lens.Markov>` lenses over ``C``.

Summary
-------

.. autosummary::
    :template: class.rst
    :nosignatures:
    :toctree:

    Ob
    Category
    Contravariant
    Simple

.. admonition:: Functions

    .. autosummary::
        :template: function.rst
        :nosignatures:
        :toctree:

        Grothendieck
        simple

Example
-------
Charts (forward-mode automatic differentiation) and lenses (reverse-mode
automatic differentiation) both arise from the simple indexing of
:class:`~discopy.python.multiplicative.Function`:

>>> from discopy import op
>>> from discopy.python import Function, Ty
>>> I = simple(Function)
>>> Charts = Grothendieck(I, op=True)
>>> Lenses = Grothendieck(I >> op.Op, op=True)
>>> R = Ty(float)
>>> f = Function(lambda x: x * x, R, R)
>>> df = Function(lambda x, dx: 2 * x * dx, R @ R, R)
>>> sq_chart = Charts(Charts.ob(R, R), Charts.ob(R, R), f,
...                   Simple[Function, R](R, R, df))
>>> assert (sq_chart >> sq_chart).base(3.) == 81.
>>> assert (sq_chart >> sq_chart).fibre.inside(3., 1.) == 108.
>>> sq_lens = Lenses(Lenses.ob(R, R), Lenses.ob(R, R), f,
...                  op.Category[Simple[Function, R]](
...                      Simple[Function, R](R, R, df)))
>>> assert (sq_lens >> sq_lens).base(3.) == 81.
>>> assert (sq_lens >> sq_lens).fibre.inside.inside(3., 1.) == 108.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from functools import cache
from typing import Any, ClassVar, TypeVar

from discopy import abc, cat, messages, testable
from discopy import op as opposite_mod
from discopy.abc import MarkovCategory
from discopy.testable import Equation, TestableGeneric, quotient
from discopy.utils import (
    AxiomError, NamedGeneric, assert_iscomposable, assert_isinstance,
    classproperty, factory_name, get_origin, unbiased)

CACHE: dict[type, list[tuple[cat.Functor, type]]] = {}


def assert_exact(value: Any, cls: type) -> None:
    """
    Raise ``TypeError`` unless ``isinstance(value, cls)`` (without stripping
    the subscript of a :class:`NamedGeneric` as :func:`assert_isinstance`
    does).

    Example
    -------
    >>> from discopy.matrix import Matrix, Nat
    >>> assert_exact(Matrix[int].id(1), Matrix[int])
    """
    if not isinstance(value, cls):
        raise TypeError(messages.TYPE_ERROR.format(
            factory_name(cls), factory_name(type(value))))


def assert_isindexing(indexing: Any) -> None:
    """
    Assert that ``indexing`` is a :class:`cat.Functor <discopy.cat.Functor>`
    whose codomain is :class:`cat.Functor <discopy.cat.Functor>`.

    Example
    -------
    >>> from discopy.matrix import Matrix
    >>> assert_isindexing(simple(Matrix[int]))
    """
    if not isinstance(indexing, cat.Functor)\
            or not issubclass(indexing.cod, cat.Functor):
        name = factory_name(indexing) if isinstance(indexing, type)\
            else factory_name(type(indexing))
        raise TypeError(messages.NOT_INDEXING.format(name))


def indexing_name(indexing: cat.Functor) -> str:
    """
    A deterministic short name for an indexing functor, with no memory
    addresses.

    Example
    -------
    >>> from discopy.matrix import Matrix
    >>> indexing_name(simple(Matrix[int]))
    'matrix.Matrix[int]->grothendieck.Simple'
    """
    dom = factory_name(indexing.dom)
    mapping = indexing.ob_map.mapping
    if isinstance(mapping, Mapping):
        fibres = dict.fromkeys(factory_name(c) for c in mapping.values())
        return f"{dom}->{','.join(fibres)}" if fibres else dom
    try:
        fibre = indexing(indexing.dom.ob())
    except (TypeError, KeyError, ValueError):
        return dom
    if isinstance(fibre, type) and issubclass(fibre, opposite_mod.Category):
        inner = factory_name(get_origin(fibre.category))
        return f"{dom}->op({inner})"
    return f"{dom}->{factory_name(get_origin(fibre))}"


def subscript(cls: type[NamedGeneric], indexing: Any) -> type:
    """
    Build or retrieve the cached subclass of ``cls`` parameterised by
    ``indexing``, comparing indexings by equality since functors are not
    hashable.

    Example
    -------
    >>> from discopy.matrix import Matrix
    >>> I = simple(Matrix[int])
    >>> assert subscript(Contravariant, I) is Grothendieck(I, op=True)
    """
    if isinstance(indexing, TypeVar) and indexing.__infer_variance__:
        return super(NamedGeneric, cls).__class_getitem__(indexing)
    origin = get_origin(
        cls.__bases__[0] if "__is_named_generic__" in vars(cls) else cls)
    assert_isindexing(indexing)
    entries = CACHE.setdefault(origin, [])
    for cached, subcls in entries:
        if cached == indexing:
            return subcls

    C = type(
        f"{origin.__name__}[{indexing_name(indexing)}]",
        (origin, ),
        {"__is_named_generic__": True,
         "__module__": origin.__module__,
         "__origin__": origin,
         "__values__": (indexing, ),
         "indexing": indexing})
    entries.append((indexing, C))
    return C


def paths(category: type, generators: tuple, dom, cod,
          max_length: int = 3) -> list:
    """
    All composable paths of at most ``max_length`` arrows from
    ``generators`` going from ``dom`` to ``cod`` in ``category``.

    Example
    -------
    >>> from discopy import cat
    >>> x, y = cat.Ob("x"), cat.Ob("y")
    >>> f = cat.Box("f", x, y)
    >>> assert paths(cat.Arrow, (f, ), x, y) == [f]
    """
    result = [category.id(dom)] if dom == cod else []
    frontier = [(dom, category.id(dom))]
    for _ in range(max_length):
        next_frontier = []
        for node, arrow in frontier:
            for box in generators:
                if box.dom == node:
                    extended = arrow >> box
                    next_frontier.append((box.cod, extended))
                    if box.cod == cod:
                        result.append(extended)
        frontier = next_frontier
        if not frontier:
            break
    return result


@dataclass(frozen=True)
class Ob[indexing](TestableGeneric):
    """
    An object ``(base, fibre)`` of the Grothendieck category of
    ``indexing``, with ``base`` an object of ``indexing.dom`` and ``fibre``
    an object of ``indexing(base)``.

    Parameters:
        base : The object in the base category ``indexing.dom``.
        fibre : The object in the fibre category ``indexing(base)``.

    Example
    -------
    >>> from discopy.matrix import Matrix, Nat
    >>> I = simple(Matrix[int])
    >>> obj = Ob[I](Nat(1), Nat(2))
    >>> assert (obj.base, obj.fibre) == (Nat(1), Nat(2))
    >>> c, x = obj
    >>> assert (c, x) == (Nat(1), Nat(2))
    """
    # pylint: disable=not-callable  # the indexing, set by subscripting
    indexing: ClassVar[cat.Functor]
    base: Any  # ty: ignore[invalid-attribute-override]
    fibre: Any

    def __class_getitem__(cls, values):  # pylint: disable=function-redefined
        return subscript(cls, values)

    @classmethod
    def checked_params(cls) -> tuple:
        """ None, objects being checked through their category. """
        return ()

    def __post_init__(self):
        if self.indexing is None:
            raise TypeError(messages.NO_INDEXING)
        assert_isinstance(self.base, get_origin(self.indexing.dom.ob))
        fibre_cat = self.indexing(self.base)
        assert_isinstance(self.fibre, get_origin(fibre_cat.ob))

    def __iter__(self):
        yield self.base
        yield self.fibre

    def __repr__(self):
        return f"{factory_name(type(self))}({self.base!r}, {self.fibre!r})"

    def __str__(self):
        return f"({self.base}, {self.fibre})"

    @classmethod
    def strategy(cls, **params):
        """
        Generate pairs ``(base, fibre)`` by drawing ``base`` from the base
        category (or the keys of ``ob_map`` when it is a finite mapping) and
        ``fibre`` from ``indexing(base)``.
        """
        del params
        # pylint: disable-next=import-outside-toplevel  # optional test dep
        from hypothesis import reject
        from hypothesis import strategies as st

        @st.composite
        def objects(draw):
            F = cls.indexing
            mapping = F.ob_map.mapping
            if isinstance(mapping, Mapping):
                if not mapping:
                    reject()
                base = draw(st.sampled_from(tuple(mapping)))
            else:
                base = draw(F.dom.ob.strategy())
            fibre = draw(F(base).ob.strategy())
            return cls(base, fibre)

        return objects()


@cache
def sample_indexings() -> tuple[cat.Functor, cat.Functor]:
    """
    Two strict indexings over a two-object free category with distinct fibre
    categories (integer matrices and their opposite) and non-trivial object
    and morphism actions, one covariant and one contravariant, for the
    property matrix.

    Example
    -------
    >>> cov, contra = sample_indexings()
    >>> assert cov.cod is cat.Functor and contra.cod is cat.Functor
    """
    # pylint: disable-next=import-outside-toplevel  # matrix imports op
    from discopy.matrix import Matrix, Nat

    M, M_op = Matrix[int], opposite_mod.Category[Matrix[int]]
    x, y = cat.Ob("x"), cat.Ob("y")
    f, g = cat.Box("f", x, y), cat.Box("g", y, x)
    to_op = cat.Functor(
        lambda n: n @ Nat(1),
        lambda m: M_op(  # ty: ignore[invalid-argument-type]
            (m @ M.id(1)).dagger()),
        dom=M, cod=M_op)
    from_op = cat.Functor(
        lambda n: n @ Nat(1),
        lambda m: (m.inside @ M.id(1)).dagger(),
        dom=M_op, cod=M)
    covariant = cat.Functor(
        {x: M, y: M_op},  # ty: ignore[invalid-argument-type]
        {f: to_op, g: from_op},  # ty: ignore[invalid-argument-type]
        cod=cat.Functor)
    contravariant = cat.Functor(
        {x: M, y: M_op},  # ty: ignore[invalid-argument-type]
        {f: from_op, g: to_op},  # ty: ignore[invalid-argument-type]
        cod=cat.Functor)
    return covariant, contravariant


@dataclass
class Category[indexing](abc.Category, TestableGeneric):
    """
    An arrow ``(base, fibre)`` from ``dom = (c, x)`` to ``cod = (d, y)`` in
    the covariant Grothendieck category of a strict indexing
    ``indexing : C -> Cat``: ``base : c -> d`` in ``C`` and
    ``fibre : indexing(base)(x) -> y`` in ``indexing(d)``.

    Parameters:
        dom (Ob) : The domain ``(c, x)``.
        cod (Ob) : The codomain ``(d, y)``.
        base : The base arrow ``f : c -> d`` in ``C``.
        fibre : The fibre arrow ``phi : F(f)(x) -> y`` in ``F(d)``.

    Example
    -------
    >>> from discopy import cat
    >>> from discopy.matrix import Matrix, Nat
    >>> M = Matrix[int]
    >>> x, y = cat.Ob("x"), cat.Ob("y")
    >>> f = cat.Box("f", x, y)
    >>> pad = cat.Functor(lambda n: n @ Nat(1), lambda m: m @ M.id(1),
    ...                   dom=M, cod=M)
    >>> G = Grothendieck(cat.Functor({x: M, y: M}, {f: pad}, cod=cat.Functor))
    >>> X, Y = G.ob(x, Nat(1)), G.ob(y, Nat(2))
    >>> arrow = G(X, Y, f, M.id(2))
    >>> assert (G.id(X) >> arrow) == arrow == (arrow >> G.id(Y))
    """
    # pylint: disable=not-callable  # the indexing, set by subscripting
    indexing: ClassVar[cat.Functor]
    contravariant: ClassVar[bool] = False
    ob = classproperty(
        lambda cls: Ob if cls.indexing is None else Ob[cls.indexing])

    dom: Any
    cod: Any
    base: Any  # ty: ignore[invalid-attribute-override]
    fibre: Any

    def __class_getitem__(cls, item):  # pylint: disable=function-redefined
        return subscript(cls, item)

    @classmethod
    def checked_params(cls) -> tuple:
        """ A strict covariant indexing on the free category into matrices
        and their opposite. """
        return (sample_indexings()[0], )

    @classmethod
    def reindex(cls, arrow) -> cat.Functor:
        """
        The reindexing functor of ``arrow`` under ``indexing``. When
        ``contravariant`` is true and the base is a free category, i.e. a
        subclass of :class:`cat.Arrow <discopy.cat.Arrow>` that is not
        monoidal, boxes are folded in reverse order so
        ``F(f >> g) = F(g) >> F(f)``.

        Parameters:
            arrow : An arrow of ``indexing.dom``.
        """
        F = cls.indexing
        if cls.contravariant and issubclass(F.dom, cat.Arrow)\
                and not issubclass(F.dom, abc.MonoidalCategory):
            result = F.cod.id(F(arrow.cod))
            for box in reversed(arrow.inside):
                result = result >> F(box)
            return result
        return F(arrow)

    def __post_init__(self):
        if self.indexing is None:
            raise TypeError(messages.NO_INDEXING)
        assert_exact(self.dom, self.ob)
        assert_exact(self.cod, self.ob)
        assert_isinstance(self.base, self.indexing.dom)
        base_id = self.indexing.dom.id
        assert_iscomposable(base_id(self.dom.base), self.base)
        assert_iscomposable(self.base, base_id(self.cod.base))
        reindexed = self.reindex(self.base)
        if self.contravariant:
            fibre_cat = self.indexing(self.dom.base)
            dom_fibre = self.dom.fibre
            cod_fibre = reindexed(self.cod.fibre)
        else:
            fibre_cat = self.indexing(self.cod.base)
            dom_fibre = reindexed(self.dom.fibre)
            cod_fibre = self.cod.fibre
        assert_exact(self.fibre, fibre_cat)
        assert_iscomposable(fibre_cat.id(dom_fibre), self.fibre)
        assert_iscomposable(self.fibre, fibre_cat.id(cod_fibre))

    def __repr__(self):
        return (f"{factory_name(type(self))}({self.dom!r}, {self.cod!r}, "
                f"{self.base!r}, {self.fibre!r})")

    @classmethod
    def Equation(cls, *terms: Category, **params) -> testable.Equation:
        """
        The equation of a law, compared by boundary and up to the equations
        of the base and fibre categories.
        """
        def key(arrow):
            fibre_cat = cls.indexing(
                arrow.dom.base if cls.contravariant else arrow.cod.base)
            return (arrow.dom, arrow.cod,
                    quotient(cls.indexing.dom, arrow.base),
                    quotient(fibre_cat, arrow.fibre))

        return Equation(*terms, **params, up_to=key)

    @classmethod
    def id(cls, dom: Ob) -> Category:
        """
        The identity arrow ``(id(c), id(x))`` on ``dom = (c, x)``.

        Parameters:
            dom : The object ``(c, x)``.
        """
        assert_exact(dom, cls.ob)
        base = cls.indexing.dom.id(dom.base)
        fibre = cls.indexing(dom.base).id(dom.fibre)
        return cls(dom, dom, base, fibre)

    @unbiased
    def then(self, other: Category) -> Category:
        """
        Sequential composition: ``(f >> g, F(g)(phi) >> psi)`` covariantly,
        or ``(f >> g, phi >> F(f)(psi))`` contravariantly.

        Parameters:
            other : The arrow to compose with.
        """
        assert_exact(other, type(self))
        assert_iscomposable(self, other)
        base = self.base >> other.base
        if self.contravariant:
            fibre = self.fibre >> self.reindex(self.base)(other.fibre)
        else:
            fibre = self.reindex(other.base)(self.fibre) >> other.fibre
        return type(self)(self.dom, other.cod, base, fibre)

    @classmethod
    def projection(cls) -> cat.Functor:
        """
        The projection functor ``pi : Grothendieck(F) -> C`` sending
        ``(c, x)`` to ``c`` and ``(f, phi)`` to ``f``.

        Example
        -------
        >>> from discopy.matrix import Matrix, Nat
        >>> Charts = Grothendieck(simple(Matrix[int]), op=True)
        >>> pi = Charts.projection()
        >>> X = Charts.ob(Nat(1), Nat(2))
        >>> assert pi(X) == Nat(1) and pi(Charts.id(X)) == Matrix[int].id(1)
        """
        return cat.Functor(
            ob_map=lambda ob: ob.base,
            ar_map=lambda arrow: arrow.base,
            dom=cls, cod=cls.indexing.dom)

    @classmethod
    def strategy(cls, *, dom=None, cod=None, max_length: int = 3, **params):
        """
        Generate arrows of the Grothendieck category by drawing a base arrow
        ``f : c -> d`` (or a composable path in ``ar_map`` when it is a
        finite mapping) and then a fibre arrow of the reindexed boundary.
        """
        # pylint: disable-next=import-outside-toplevel  # optional test dep
        from hypothesis import reject
        from hypothesis import strategies as st

        @st.composite
        def arrows(draw):
            source = draw(cls.ob.strategy()) if dom is None else dom
            target = draw(cls.ob.strategy()) if cod is None else cod
            F = cls.indexing
            mapping = F.ar_map.mapping
            if isinstance(mapping, Mapping):
                candidates = paths(
                    F.dom, tuple(mapping), source.base, target.base,
                    max_length)
                if not candidates:
                    reject()
                base = draw(st.sampled_from(candidates))
            else:
                base = draw(F.dom.strategy(
                    dom=source.base, cod=target.base, **params))
            reindexed = cls.reindex(base)
            if cls.contravariant:
                fibre_cat = F(source.base)
                fibre = draw(fibre_cat.strategy(
                    dom=source.fibre, cod=reindexed(target.fibre), **params))
            else:
                fibre_cat = F(target.base)
                fibre = draw(fibre_cat.strategy(
                    dom=reindexed(source.fibre), cod=target.fibre, **params))
            return cls(source, target, base, fibre)

        return arrows()


class Contravariant(Category):
    """
    An arrow ``(base, fibre)`` from ``dom = (c, x)`` to ``cod = (d, y)`` in
    the contravariant Grothendieck category of a strict indexing
    ``indexing : C^op -> Cat`` defined on ``C``: ``base : c -> d`` in ``C``
    and ``fibre : x -> indexing(base)(y)`` in ``indexing(c)``.

    Example
    -------
    >>> from discopy.matrix import Matrix, Nat
    >>> M = Matrix[int]
    >>> Charts = Contravariant[simple(M)]
    >>> X = Charts.ob(Nat(1), Nat(1))
    >>> f = M([2], 1, 1)
    >>> df = Simple[M, Nat(1)](Nat(1), Nat(1), M([1, 3], 2, 1))
    >>> a = Charts(X, X, f, df)
    >>> assert (Charts.id(X) >> a) == a == (a >> Charts.id(X))
    """
    contravariant = True

    @classmethod
    def checked_params(cls) -> tuple:
        """ A strict contravariant indexing on the free category, plus the
        simple indexing (charts) and its fibrewise opposite (lenses) over
        integer matrices. """
        return contravariant_checked_params()


@cache
def contravariant_checked_params() -> tuple[cat.Functor, ...]:
    """
    Cached indexings enrolled for :class:`Contravariant`.

    Example
    -------
    >>> assert len(contravariant_checked_params()) == 3
    """
    # pylint: disable-next=import-outside-toplevel  # matrix imports op
    from discopy.matrix import Matrix

    I = simple(Matrix[int])
    return (sample_indexings()[1], I, I >> opposite_mod.Op)


def Grothendieck(indexing: cat.Functor, op: bool = False) -> type[Category]:
    """
    The strict Grothendieck category of an indexed category
    ``indexing : C -> Cat``: covariant (:class:`Category`) by default, or
    contravariant (:class:`Contravariant`) when ``op=True``.

    Parameters:
        indexing : A :class:`cat.Functor <discopy.cat.Functor>` with
            ``cod=cat.Functor``.
        op : Whether to read ``indexing`` contravariantly on ``indexing.dom``.

    Raises:
        TypeError : When ``indexing`` is not a functor into ``cat.Functor``.

    Example
    -------
    >>> from discopy import op
    >>> from discopy.matrix import Matrix, Nat
    >>> I = simple(Matrix[int])
    >>> Charts = Grothendieck(I, op=True)
    >>> Lenses = Grothendieck(I >> op.Op, op=True)
    >>> assert issubclass(Charts, Contravariant)
    >>> assert issubclass(Lenses, Contravariant)
    >>> assert Charts.ob(Nat(1), Nat(1)) != Lenses.ob(Nat(1), Nat(1))
    """
    assert_isindexing(indexing)
    return (Contravariant if op else Category)[indexing]


@dataclass
class Simple[category, context](abc.Category, TestableGeneric):
    """
    The fibre over ``context`` of the simple fibration of a Markov
    ``category``, i.e. the coKleisli category of the reader comonad
    ``context @ -``: objects are those of ``category``, an arrow
    ``x -> y`` is a morphism ``context @ x -> y`` in ``category``, the
    identity discards ``context``, and composition copies ``context`` to
    feed both arrows.

    Parameters:
        dom : The domain ``x`` in ``category.ob``.
        cod : The codomain ``y`` in ``category.ob``.
        inside : The morphism ``context @ dom -> cod`` in ``category``.

    Example
    -------
    >>> from discopy.matrix import Matrix, Nat
    >>> M = Matrix[int]
    >>> F = Simple[M, Nat(1)]
    >>> a = F(Nat(1), Nat(1), M([1, 2], 2, 1))
    >>> assert F.Equation(F.id(Nat(1)) >> a, a, a >> F.id(Nat(1)))
    """
    category: ClassVar[Any] = None
    context: ClassVar[Any] = None
    ob = classproperty(lambda cls: cls.category.ob)

    dom: Any
    cod: Any
    inside: Any

    @classmethod
    def checked_params(cls) -> tuple:
        """ Integer matrices (cartesian) and free copy-discard diagrams:
        every copy-discard category gives a valid fibre category. """
        # pylint: disable-next=import-outside-toplevel  # matrix imports op
        from discopy import copydiscard
        # pylint: disable-next=import-outside-toplevel  # matrix imports op
        from discopy.matrix import Matrix, Nat

        return (
            (Matrix[int], Nat(1)),
            (copydiscard.Diagram, copydiscard.Ty("x")))

    def __post_init__(self):
        if not isinstance(self.category, type)\
                or not issubclass(self.category, MarkovCategory):
            raise AxiomError(messages.NOT_MARKOV.format(
                factory_name(self.category)))
        assert_isinstance(self.context, self.ob)
        assert_isinstance(self.dom, self.ob)
        assert_isinstance(self.cod, self.ob)
        assert_exact(self.inside, self.category)
        identity = self.category.id
        assert_iscomposable(identity(self.context @ self.dom), self.inside)
        assert_iscomposable(self.inside, identity(self.cod))

    def __repr__(self):
        return (f"{factory_name(type(self))}({self.dom!r}, {self.cod!r}, "
                f"{self.inside!r})")

    @classmethod
    def Equation(cls, *terms: Simple, **params) -> testable.Equation:
        """
        The equation of a law, compared by boundary and up to the equation
        of ``category``.
        """
        return Equation(*terms, **params, up_to=lambda arrow: (
            arrow.dom, arrow.cod, quotient(cls.category, arrow.inside)))

    @classmethod
    def id(cls, dom) -> Simple:
        """
        The identity on ``dom``: ``discard(context) @ id(dom)``.

        Parameters:
            dom : The object in ``category.ob``.
        """
        return cls(
            dom, dom, cls.category.discard(cls.context) @ cls.category.id(dom))

    @unbiased
    def then(self, other: Simple) -> Simple:
        """
        CoKleisli composition: copy ``context``, run ``self`` on one copy
        and ``dom``, then pass the other copy and the result to ``other``.

        Parameters:
            other : The fibre arrow to compose with.
        """
        assert_exact(other, type(self))
        assert_iscomposable(self, other)
        C, c = self.category, self.context
        inside = (C.copy(c) @ C.id(self.dom)
                  >> C.id(c) @ self.inside >> other.inside)
        return type(self)(self.dom, other.cod, inside)

    @classmethod
    def strategy(cls, *, dom=None, cod=None, **params):
        """
        Generate arrows of the simple fibre by drawing morphisms
        ``context @ dom -> cod`` in ``category``.
        """
        from hypothesis import strategies as st

        @st.composite
        def arrows(draw):
            source = draw(cls.ob.strategy()) if dom is None else dom
            target = draw(cls.ob.strategy()) if cod is None else cod
            inside = draw(cls.category.strategy(
                dom=cls.context @ source, cod=target, **params))
            return cls(source, target, inside)

        return arrows()


@cache
def simple(category: type) -> cat.Functor:
    """
    The simple fibration indexing ``I : category^op -> Cat`` of a Markov
    ``category``: each object ``c`` goes to :class:`Simple` ``[category, c]``
    and each arrow ``f : c -> d`` goes to the reindexing functor
    ``Simple[category, d] -> Simple[category, c]`` that precomposes with
    ``f @ id``.

    When ``category`` is cartesian (copy and discard are natural), this is a
    strict contravariant functor: ``Grothendieck(simple(category), op=True)``
    is the category of Myers' charts and
    ``Grothendieck(simple(category) >> op.Op, op=True)`` recovers
    :class:`lens.Markov <discopy.lens.Markov>` ``[category]``.

    Parameters:
        category : A :class:`~discopy.abc.MarkovCategory` class.

    Raises:
        AxiomError : When ``category`` has no copy or discard.

    Example
    -------
    >>> from discopy.matrix import Matrix, Nat
    >>> I = simple(Matrix[int])
    >>> assert I(Nat(2)) is Simple[Matrix[int], Nat(2)]
    >>> f = Matrix[int]([1, 0], 1, 2)
    >>> alpha = I(Nat(2))(Nat(1), Nat(1), Matrix[int]([2, 3, 4], 3, 1))
    >>> assert I(f)(alpha).inside == (f @ Matrix[int].id(1)) >> alpha.inside
    """
    if not isinstance(category, type)\
            or not issubclass(category, MarkovCategory):
        name = factory_name(category) if isinstance(category, type)\
            else str(category)
        raise AxiomError(messages.NOT_MARKOV.format(name))

    def reindex(arrow):
        dom = Simple[category, arrow.cod]  # ty: ignore[invalid-type-form]
        cod = Simple[category, arrow.dom]  # ty: ignore[invalid-type-form]
        return cat.Functor(
            ob_map=lambda x: x,
            ar_map=lambda alpha: cod(  # ty: ignore[invalid-argument-type]
                alpha.dom, alpha.cod,
                (arrow @ category.id(alpha.dom)) >> alpha.inside),
            dom=dom, cod=cod)

    def fibre(c):
        return Simple[category, c]  # ty: ignore[invalid-type-form]

    return cat.Functor(
        ob_map=fibre,
        ar_map=reindex,
        dom=category, cod=cat.Functor)
