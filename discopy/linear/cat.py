# -*- coding: utf-8 -*-

"""
The free comonad category, i.e. a category with a comonad ``!``, see
:class:`~discopy.abc.ComonadCategory`: the :class:`Bang` of an arrow, a box
with the arrow as its arg, the :class:`Dereliction` ``!x -> x`` and the
:class:`Digging` ``!x -> !!x``. It needs no tensor: the contraction, the
weakening, the laxator and the exchange are those of
:mod:`linear.monoidal <discopy.linear.monoidal>`.

Summary
-------

.. autosummary::
    :template: class.rst
    :nosignatures:
    :toctree:

    Ob
    BangOb
    Arrow
    Box
    Bang
    Structural
    Dereliction
    Digging
    Functor

Example
-------
The promotion of an arrow ``!x -> y`` to ``!x -> !y`` is the digging then
the bang, and derelicting it is the arrow up to the comonad laws, which the
free category does not quotient by.

>>> X, Y = map(Ob, "XY")
>>> g = Box("g", X.bang(), Y)
>>> promotion = Digging(X) >> g.bang()
>>> assert (promotion.dom, promotion.cod) == (X.bang(), Y.bang())
>>> assert promotion >> Dereliction(Y) != g
>>> print(promotion >> Dereliction(Y))
Digging(X) >> (g).bang() >> Dereliction(Y)
"""

from __future__ import annotations

from functools import cached_property
from typing import ClassVar

from discopy import cat, messages
from discopy.abc import Category, ComonadCategory
from discopy.cat import category
from discopy.utils import (
    export,
    AxiomError, assert_isinstance, factory_name, from_tree, get_origin)


class Ob(cat.Ob):
    """
    An object with a bang, a :class:`~discopy.cat.Ob` that may be banged.
    """
    Bang: ClassVar[type[BangOb]]

    def bang(self) -> Ob:
        """
        The bang ``!x`` of an object, a :class:`BangOb` holding it.

        Example
        -------
        >>> X = Ob("X")
        >>> assert X.bang() == BangOb(X) != X
        >>> assert eval(str(X.bang().bang())) == X.bang().bang()
        """
        return self.Bang(self)


class BangOb(Ob):
    """
    The bang ``!x`` of an object ``x``, an object of its own holding it.

    Parameters:
        arg : The object to bang.

    Example
    -------
    >>> from discopy import linear
    >>> X = Ob("X")
    >>> assert eval(repr(BangOb(X))) == BangOb(X)
    >>> assert str(BangOb(X)) == "X.bang()"
    """
    serialised_attrs = ("arg", )
    ob = Ob

    def __init__(self, arg: Ob):
        assert_isinstance(arg, self.ob)
        self.arg = arg
        super().__init__("")
        del self.name

    @cached_property
    def name(self):  # pylint: disable=method-hidden  # deleted by __init__
        "The name of a bang is its print, computed when first read."
        return str(self)

    def __eq__(self, other):
        return isinstance(other, type(self)) and self.arg == other.arg

    def __hash__(self):
        return hash(repr(self))

    def __str__(self):
        return f"{self.arg}.bang()"

    def __repr__(self):
        return factory_name(type(self)) + f"({self.arg!r})"

    def to_tree(self):
        return {"factory": factory_name(type(self)),
                "arg": self.arg.to_tree()}

    @classmethod
    def from_tree(cls, tree):
        return cls(from_tree(tree["arg"]))


Ob.Bang = BangOb


@category
class Arrow(cat.Arrow, ComonadCategory):
    """
    An arrow in the free comonad category: a :class:`~discopy.cat.Arrow` with
    :class:`Bang` boxes and the :class:`Dereliction` and :class:`Digging`
    boxes, see :class:`~discopy.abc.ComonadCategory`.

    Parameters:
        inside (tuple[Box, ...]) : The boxes inside the arrow.
        dom (Ob) : The domain of the arrow, i.e. its input.
        cod (Ob) : The codomain of the arrow, i.e. its output.
    """
    Box: ClassVar[type["cat.Box"]]
    Functor: ClassVar[type["Functor"]]
    Bang: ClassVar[type["Bang"]]
    Dereliction: ClassVar[type["Dereliction"]]
    Digging: ClassVar[type["Digging"]]

    ob = Ob

    def bang(self) -> Arrow:
        """
        Wrapper around :class:`Bang` called by :class:`Functor`: the bang of
        a free arrow is a box with the arrow as its arg, so it is a functor
        only up to the laws the free category declares failing.

        Example
        -------
        >>> X, Y = map(Ob, "XY")
        >>> f = Box("f", X, Y)
        >>> assert f.bang() == Bang(f) and f.bang().dom == X.bang()
        >>> assert Arrow.id(X).bang() != Arrow.id(X.bang())
        """
        return self.Bang(self)

    @classmethod
    def dereliction(cls, x: Ob) -> "Dereliction":
        """ Wrapper around :class:`Dereliction`. """
        return cls.Dereliction(x)

    @classmethod
    def digging(cls, x: Ob) -> "Digging":
        """ Wrapper around :class:`Digging`. """
        return cls.Digging(x)


@Arrow.factory
class Bang(Arrow.Box):
    """
    The bang ``!f : !x -> !y`` of an arrow ``f : x -> y``, a box with ``f``
    as its arg.

    Parameters:
        arg : The arrow to bang.

    Example
    -------
    >>> from discopy import linear
    >>> X, Y = map(Ob, "XY")
    >>> f = Box("f", X, Y)
    >>> assert Bang(f).dom == X.bang() and Bang(f).cod == Y.bang()
    >>> assert eval(repr(Bang(f))) == Bang(f) and eval(str(Bang(f))) == Bang(f)
    >>> print(Bang(f >> f[::-1]))
    (f >> f[::-1]).bang()
    """
    serialised_attrs = ("*args", )

    def __init__(self, arg: Arrow):
        dom, cod = arg.dom.bang(), arg.cod.bang()
        Arrow.Box.__init__(self, f"({arg}).bang()", dom, cod, args=(arg, ))

    def __str__(self):
        return self.name

    def dagger(self) -> Bang:
        """ The dagger of a bang is the bang of the dagger. """
        return type(self)(self.arg.dagger())


@Arrow.factory
class Structural(cat.Structural, Arrow.Box):
    """
    A structural box of a comonad category, built from objects rather than a
    name and a boundary, see :class:`cat.Structural
    <discopy.cat.Structural>`: its name is the call on them, which is its
    string.
    """
    has_dagger = False

    def dagger(self):
        """
        A structural box has no dagger, but for the exchange of
        :mod:`linear.monoidal <discopy.linear.monoidal>`.

        >>> Dereliction(Ob("X")).dagger()
        Traceback (most recent call last):
        ...
        discopy.utils.AxiomError: Dereliction(X) has no dagger: ...
        """
        raise AxiomError(messages.BANG_HAS_NO_DAGGER.format(self))


@Arrow.factory
class Dereliction(Structural):
    """
    The dereliction ``!x -> x``, the counit of the bang and the rule of !L*
    deriving ``Γ, !x, Δ ⊢ y`` from ``Γ, x, Δ ⊢ y``.

    Parameters:
        x : The object to derelict.

    Example
    -------
    >>> X = Ob("X")
    >>> assert Dereliction(X).dom == X.bang() and Dereliction(X).cod == X
    """
    serialised_attrs = ("x", )
    drawing_name = "ε"

    def __init__(self, x: Ob):
        self.x = x
        super().__init__(f"Dereliction({x})", x.bang(), x)


@Arrow.factory
class Digging(Structural):
    """
    The digging ``!x -> !!x``, the comultiplication of the bang.

    Parameters:
        x : The object to dig.

    Example
    -------
    >>> X = Ob("X")
    >>> assert Digging(X).cod == X.bang().bang()
    """
    serialised_attrs = ("x", )
    drawing_name = "δ"

    def __init__(self, x: Ob):
        self.x = x
        super().__init__(f"Digging({x})", x.bang(), x.bang().bang())


Id = Arrow.id
for law in sorted(set(ComonadCategory.axioms) - set(Category.axioms)):
    setattr(Arrow, law, getattr(ComonadCategory, law).failing(
        messages.FREE_BANG))


@Arrow.extend
class Functor(cat.Functor):
    """
    A functor from the free comonad category into a comonad category, which
    sends a :class:`BangOb`, a :class:`Bang` and the structural boxes through
    the bang and the structure of its codomain. Into any other category, map
    with the functor :meth:`~discopy.cat.Functor.below` it, which takes them
    through its ``ob_map`` and ``ar_map`` like generators.

    Example
    -------
    >>> X, Y = map(Ob, "XY")
    >>> f = Box("f", X, Y)
    >>> F = Functor({X: Y, Y: X}, {f: f[::-1]})
    >>> assert F(Digging(X) >> f.bang().bang() >> Dereliction(Y).bang())\\
    ...     == Digging(Y) >> f[::-1].bang().bang() >> Dereliction(X).bang()
    """
    dom = cod = Arrow
    requires = ComonadCategory

    @property
    def has_bang(self) -> bool:
        """
        Whether the codomain is a comonad category, which a :class:`BangOb`,
        a :class:`Bang` and the structural boxes are sent through.
        """
        return issubclass(get_origin(self.cod), ComonadCategory)

    def map_bang(self, other):
        """
        The image of a :class:`BangOb`, a :class:`Bang` or a structural box
        in a codomain with a bang, see :attr:`has_bang`.

        Parameters:
            other : The object or box to map.
        """
        if isinstance(other, BangOb):
            return self.cod.banged(self(other.arg))
        if isinstance(other, Bang):
            return self(other.arg).bang()
        method = getattr(self.cod, type(other).__name__.lower())
        return method(*map(self, other.__getnewargs__()))

    def __call__(self, other):
        if isinstance(other, (BangOb, Bang, Structural)):
            if self.has_bang:
                return self.map_bang(other)
            if isinstance(other, Bang):
                return self.ar_map[other]
        return super().__call__(other)


export(__name__)
