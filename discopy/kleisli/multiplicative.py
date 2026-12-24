# -*- coding: utf-8 -*-

"""
The Kleisli category of a monad with tuple as tensor.

A :class:`~discopy.kleisli.channel.Channel` only has a single wire on
either side. Here a channel from a tuple of wires ``dom`` to a tuple of
wires ``cod`` is a Python function from ``dom`` to the monadic type
``M(pack(cod))``, where :func:`pack` turns a tuple of wire types into the
single type a :class:`~discopy.kleisli.monad.Monad` already knows how to
act on: the bare wire type itself if there is only one, else a
:class:`Row` of the values on all the wires.

.. admonition:: Why not ``tuple[X, Y]``?

    The obvious choice of composite type is a genuine tuple type, e.g.
    representing two wires ``X, Y`` by ``tuple[X, Y]``. But every
    :class:`~discopy.python.function.Function` composes by
    :func:`~discopy.utils.tuplify`-ing its result and splatting it into
    the next one, so that e.g. ``f : A -> (B, C)`` composes with
    ``g : (B, C) -> D`` by unpacking ``f``'s output as ``g``'s two
    arguments. If a *single* packed value already happens to be a tuple
    (as ``M(tuple[X, Y])``'s payload would), :func:`~discopy.utils.tuplify`
    cannot tell it apart from *several* values to splat, and composition
    silently sends the wrong number of arguments downstream. :class:`Row`
    is not a tuple, so it is never mistaken for one.

Whiskering a channel by a plain tuple of types on the left or right needs
no extra structure: the untouched wires are simply carried along by
functoriality, i.e. by the *strength* of the monad

.. math::
    \\mathrm{st}_L : X \\times M(Y) \\to M(X \\times Y)
    \\qquad\\qquad
    \\mathrm{st}_R : M(X) \\times Y \\to M(X \\times Y)

which any monad on the category of Python functions has pointwise, by
pairing a plain value with the result of a functorial action. The tensor of
two channels ``f : A -> M(B)`` and ``g : C -> M(D)`` is then given, as
everywhere else in DisCoPy, by composition and whiskering

.. math::
    f \\otimes g = (f \\otimes \\mathrm{id}_C) \\mathbin{;}
    (\\mathrm{id}_B \\otimes g) \\;:\\; A \\times C \\to M(B \\times D)

biased so that the effects of ``f`` run before those of ``g``. This makes
the Kleisli category a *premonoidal* category: unlike an ordinary monoidal
category, tensoring is not required to be a bifunctor, i.e. ``f @ g`` need
not agree with the differently biased composite that runs ``g`` first --
the two coincide for every ``f, g`` if and only if the monad is
*commutative*, see e.g. `the nLab <https://ncatlab.org/nlab/show/commutative
+monad>`_ and the tests in ``test/kleisli.py``.

A channel also comes with a canonical comonoid structure, i.e. methods
:meth:`Channel.copy` and :meth:`Channel.discard`, given by duplicating (or
discarding) the input before embedding it with the monad's unit -- this
makes the Kleisli category a copy-discard category.

Summary
-------

.. autosummary::
    :template: class.rst
    :nosignatures:
    :toctree:

    Row
    Channel

.. admonition:: Functions

    .. autosummary::
        :template: function.rst
        :nosignatures:
        :toctree:

        pack
        pack_value
        unpack_value
"""
from __future__ import annotations

from collections.abc import Callable
from functools import cache

from discopy.abc import Category
from discopy.testable import (
    Equation as AbstractEquation, Extensional, TestableGeneric)
from discopy.kleisli import channel
from discopy.kleisli.monad import Maybe, Monad, Powerset, Seed, Subdistribution
from discopy.python import function
from discopy.python.multiplicative import Function, Ty
from discopy.utils import (
    assert_iscomposable, assert_ismember, category, factory_name)


class Row:
    """
    A row of values packed into one, standing for the values on a tuple of
    wires, see the module docstring for why this needs to be its own class
    rather than a plain :class:`tuple`.

    Example
    -------
    >>> assert Row(1, 2) == eval(repr(Row(1, 2))) == Row(1, 2)
    >>> assert Row(1, 2) != (1, 2)
    """
    def __init__(self, *values):
        self.values = values

    def __eq__(self, other):
        return isinstance(other, Row) and self.values == other.values

    def __hash__(self):
        return hash(self.values)

    def __repr__(self):
        return f"Row{self.values!r}"


def pack(ty: Ty) -> type:
    """
    The composite Python type standing for a tuple of wires ``ty``, i.e.
    the single type a :class:`~discopy.kleisli.monad.Monad` acts on.

    Parameters:
        ty : The tuple of wire types to pack.

    Example
    -------
    >>> assert pack(()) is Row
    >>> assert pack((int, )) is int
    >>> assert pack((int, str)) is Row
    """
    ty = Ty.cast(ty)
    return ty.inside[0] if len(ty) == 1 else Row


def pack_value(xs: tuple):
    """
    Turn a tuple of values on some wires into the value of :func:`pack` of
    their types.

    Parameters:
        xs : The tuple of values to pack.
    """
    return xs[0] if len(xs) == 1 else Row(*xs)


def unpack_value(value, ty: Ty) -> tuple:
    """
    Turn a value of :func:`pack` of ``ty`` back into a tuple of values,
    inverse to :func:`pack_value`.

    Parameters:
        value : The value to unpack.
        ty : The tuple of wire types.
    """
    if len(Ty.cast(ty)) == 1 or not isinstance(value, Row):
        return (value, )
    return value.values


@category
class Channel[monad](Category, TestableGeneric):
    """
    A channel is a morphism in the Kleisli category of a monad ``M`` with
    tuple as tensor, i.e. a Python function from a tuple of wires ``dom``
    to the packed monadic type ``M(pack(cod))``.

    Parameters:
        inside : The underlying function, from ``dom`` to ``M(pack(cod))``.
        dom : The domain, i.e. a tuple of wire types.
        cod : The codomain, i.e. a tuple of wire types.

    Note
    ----
    Composition and identities are inherited from the single-wire
    :class:`~discopy.kleisli.channel.Channel` applied to the packed domain
    and codomain, see :func:`pack`.

    Example
    -------
    >>> from discopy.kleisli.monad import Maybe, Powerset
    >>> Safe = Channel[Maybe]
    >>> half = Safe(lambda x: x // 2 if x % 2 == 0 else None, int, int)
    >>> increment = Safe(lambda x: x + 1, int, int)
    >>> parallel = half @ increment
    >>> assert parallel(4, 10) == (2, 11)
    >>> assert parallel(3, 10) is None

    The comonoid structure makes copies and discards the input:

    >>> Nondet = Channel[Powerset]
    >>> copy = Nondet.copy((int, ))
    >>> assert copy(3) == frozenset({(3, 3)})
    >>> discard = Nondet.discard((int, ))
    >>> assert discard(3) == frozenset({()})
    """
    @classmethod
    def checked_params(cls) -> tuple:
        """
        The named monads.
        """
        return (Maybe, Powerset, Subdistribution, Seed)

    ob = Ty
    monad: Monad

    @classmethod
    def Equation(cls, *terms: Channel, **params) -> AbstractEquation:
        """
        The equation of a law, compared by the boundary of its terms and
        what the monad observes of their outputs on the arguments of
        :meth:`~discopy.python.multiplicative.Function.arguments`, so that
        the unit and associativity of composition are those of the monad.
        For ``Maybe`` the sample excludes ``None`` on each wire.

        Example
        -------
        >>> from discopy.kleisli.monad import Maybe
        >>> Safe = Channel[Maybe]
        >>> flip = Safe(lambda b: not b, bool, bool)
        >>> assert Safe.Equation(flip >> flip, Safe.id(bool))
        >>> assert not Safe.Equation(flip, Safe.id(bool))
        """
        return Extensional(*terms, **params, up_to=lambda term: (
            term.dom, term.cod, tuple(
                cls.monad.observe(term.raw(*args))
                for args in channel._arguments(
                    cls.monad, Function, term.dom))))

    @classmethod
    def strategy(cls, *, dom=None, cod=None, **_):
        """
        Generate channels: a table from each argument of the domain to a
        monadic value over the arguments of the codomain, drawn by the
        :attr:`~discopy.kleisli.monad.Monad.generate` of the monad.
        """
        from hypothesis import strategies as st
        generate = None if cls.monad is None else cls.monad.generate
        if generate is None:
            raise NotImplementedError

        @st.composite
        def channels(draw, generate: Callable):
            source = draw(cls.ob.strategy()) if dom is None else dom
            target = draw(cls.ob.strategy()) if cod is None else cod
            outcomes = tuple(map(pack_value, channel._arguments(
                cls.monad, Function, target)))
            table = draw(st.fixed_dictionaries({
                args: generate(outcomes)
                for args in channel._arguments(cls.monad, Function, source)}))
            return cls(lambda *xs: table[xs], source, target)
        return channels(generate)

    def __init__(self, inside: Callable, dom: Ty, cod: Ty):
        dom, cod = self.ob.cast(dom), self.ob.cast(cod)
        monad = type(self).monad
        packed_cls = channel.Channel[monad]  # ty: ignore[invalid-type-form]
        self.inside = inside if isinstance(inside, packed_cls) else\
            packed_cls(
                lambda v: inside(*unpack_value(v, dom)), pack(dom), pack(cod))
        self.dom, self.cod = dom, cod

    @classmethod
    @cache
    def id(cls, dom: Ty) -> Channel:
        """
        The identity channel on a tuple of wires ``dom``, given by the
        monad's unit: one channel for each ``dom``, which composition and
        whiskering keep, so that an identity is told apart by structure.

        >>> from discopy.kleisli.monad import Maybe
        >>> Safe = Channel[Maybe]
        >>> assert Safe.id((int, )) >> Safe.id((int, )) is Safe.id((int, ))
        >>> assert Safe.id((int, )) @ Safe.id((bool, )) is Safe.id((int, bool))

        Parameters:
            dom : The tuple of wire types on which to take the identity.
        """
        if cls.ob.cast(dom) is not dom:
            return cls.id(cls.ob.cast(dom))
        packed = channel.Channel[cls.monad]  # ty: ignore[invalid-type-form]
        return cls(packed.id(pack(dom)), dom, dom)

    def raw(self, *xs):
        """ Call ``self``, keeping the packed monadic type as is. """
        value = pack_value(xs)
        if len(self.dom) > 1:
            channel._check_input(type(self).monad, *unpack_value(
                value, self.dom))
        return self.inside(value)

    def __call__(self, *xs):
        monad, raw = type(self).monad, self.raw(*xs)
        if len(self.cod) == 1:
            return raw
        unpacking = function.Function(
            lambda b: unpack_value(b, self.cod), pack(self.cod), tuple)
        return monad(unpacking)(raw)

    def then(self, other: Channel) -> Channel:
        """
        The Kleisli composition of two channels, called with :code:`>>`.

        Parameters:
            other : The other channel to compose in sequence.
        """
        assert_ismember(other, type(self))
        assert_iscomposable(self, other)
        if self is self.id(self.dom):
            return other
        if other is self.id(other.dom):
            return self
        return type(self)(
            self.inside >> other.inside,  # ty: ignore[unsupported-operator]
            self.dom, other.cod)

    def right_whisker(self, Y: Ty) -> Channel:
        """
        ``self`` tensored with the identity on ``Y``, called with :code:`@`.

        Parameters:
            Y : The tuple of wire types to whisker on the right.
        """
        Y, monad, n = self.ob.cast(Y), type(self).monad, len(self.dom)
        if self is self.id(self.dom):
            return self.id(self.dom @ Y)

        def inside(*xs):
            values, y = xs[:n], xs[n:]
            pairing = function.Function(
                lambda b: pack_value(unpack_value(b, self.cod) + y),
                pack(self.cod), pack(self.cod @ Y))
            return monad(pairing)(self.raw(*values))
        return type(self)(inside, self.dom @ Y, self.cod @ Y)

    def left_whisker(self, X: Ty) -> Channel:
        """
        The identity on ``X`` tensored with ``self``, called with :code:`@`.

        Parameters:
            X : The tuple of wire types to whisker on the left.
        """
        X, monad, n = self.ob.cast(X), type(self).monad, len(X)
        if self is self.id(self.dom):
            return self.id(X @ self.dom)

        def inside(*xs):
            x, values = xs[:n], xs[n:]
            pairing = function.Function(
                lambda d: pack_value(x + unpack_value(d, self.cod)),
                pack(self.cod), pack(X @ self.cod))
            return monad(pairing)(self.raw(*values))
        return type(self)(inside, X @ self.dom, X @ self.cod)

    def tensor(self, other: Channel) -> Channel:
        """
        The tensor of two channels, called with :code:`@` and biased so
        that the effects of ``self`` run before those of ``other``, see
        the module docstring.

        Parameters:
            other : The other channel to tensor in parallel.
        """
        assert_ismember(other, type(self))
        return self.right_whisker(other.dom).then(
            other.left_whisker(self.cod))

    def __matmul__(self, other):
        return self.tensor(other) if isinstance(other, Channel)\
            else self.right_whisker(other)

    def __rmatmul__(self, other):
        return self.left_whisker(other)

    @classmethod
    def copy(cls, x: Ty, n: int = 2) -> Channel:
        """
        The channel making ``n`` copies of ``x``, given by the monad's
        unit applied to the ``n``-fold duplication of the input.

        Parameters:
            x : The tuple of wire types to copy.
            n : The number of copies.
        """
        x = cls.ob.cast(x)
        unit = cls.monad.unit(
            pack(x ** n))  # ty: ignore[invalid-argument-type]
        return cls(
            lambda *xs: unit(  # ty: ignore[call-non-callable]
                pack_value(n * xs)), x, x ** n)

    @classmethod
    def discard(cls, dom: Ty) -> Channel:
        """
        The channel discarding ``dom``, i.e. making zero copies.

        Parameters:
            dom : The tuple of wire types to discard.
        """
        return cls.copy(dom, 0)

    def __repr__(self):
        return factory_name(type(self))\
            + f"({self.inside!r}, dom={self.dom!r}, cod={self.cod!r})"
