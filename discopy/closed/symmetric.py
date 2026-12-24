# -*- coding: utf-8 -*-

"""
The free `symmetric closed category
<https://ncatlab.org/nlab/show/symmetric+monoidal+closed+category>`_, i.e. a
symmetric monoidal category with exponentials, where left and right
exponentials coincide: ``x << y == x ** y == y >> x``. It has no copy and no
discard, see :mod:`~discopy.closed.copydiscard` for those.

Summary
-------

.. autosummary::
    :template: class.rst
    :nosignatures:
    :toctree:

    Wire
    Ty
    Exp
    Diagram
    Box
    Eval
    Curry
    Swap
    Permutation
    Sum
    Functor
    Equation
"""

from __future__ import annotations

from functools import cached_property
from typing import ClassVar

from discopy import closed, combinatorial, messages, monoidal, symmetric
from discopy import cospan
from discopy.abc import ClosedSymmetricCategory
from discopy.cat import category, Structural
from discopy.utils import export, factory_name


class Wire(closed.monoidal.Wire):
    """ A symmetric closed object is a biclosed object. """


@category
class Ty(closed.monoidal.Ty, symmetric.Ty):
    """
    A symmetric closed type is a biclosed type where left and right
    exponentials coincide.

    >>> X, Y = map(Ty, "XY")
    >>> assert X << Y == X ** Y == Y >> X

    Its terms, those of the linear lambda calculus, are not implemented: a
    type applied to a name or a function raises, see
    :mod:`~discopy.closed.copydiscard` for the terms of a closed copy-discard
    category.

    >>> X("a")
    Traceback (most recent call last):
    ...
    NotImplementedError: A symmetric closed type has no terms yet, see \
discopy.closed.copydiscard.
    """
    Atom = Wire

    def __call__(self, arg):
        raise NotImplementedError(messages.NO_SYMMETRIC_CLOSED_TERMS)


class Exp(Wire, closed.monoidal.Exp):
    """
    An exponential object in a symmetric closed category, called with
    ``**``, ``<<`` or ``>>`` alike.
    """
    ob = Ty

    @cached_property
    def name(self):  # pylint: disable=method-hidden  # deleted by __init__
        "The name of an exponential is its print, read when needed."
        return Exp.__str__(self)

    def show(self, base, exponent) -> str:
        return f"({exponent} >> {base})"

    to_latex = closed.monoidal.Under.to_latex

    def __repr__(self):
        return factory_name(type(self))\
            + f"({self.base!r}, {self.exponent!r})"


@category
class Diagram(
        closed.monoidal.Diagram, symmetric.Diagram, ClosedSymmetricCategory):
    """
    A symmetric closed diagram is a biclosed diagram and a symmetric diagram.

    Parameters:
        inside(Layer) : The layers of the diagram.
        dom (Ty) : The domain of the diagram, i.e. its input.
        cod (Ty) : The codomain of the diagram, i.e. its output.
    """
    Box: ClassVar[type["closed.monoidal.Box"]]
    Functor: ClassVar[type["closed.monoidal.Functor"]]
    Swap: ClassVar[type["symmetric.Swap"]]
    Permutation: ClassVar[type["symmetric.Permutation"]]
    Curry: ClassVar[type["closed.monoidal.Curry"]]
    Eval: ClassVar[type["Eval"]]
    Sum: ClassVar[type["closed.monoidal.Sum"]]
    ob = Ty

    @classmethod
    def ev(cls, base: Ty, exponent: Ty, left: bool = True):
        if not exponent:
            return cls.id(base)
        return cls.Eval(exponent >> base, left=left)

    def to_drawing(self):
        return monoidal.Diagram.to_drawing(self, functor=self.Functor)

    currying_symmetry = ClosedSymmetricCategory.currying_symmetry.failing(
        messages.FREE_CURRY)


@Diagram.extend
class Eval(Structural, closed.monoidal.Eval, Diagram.Box):
    """ The evaluation of an exponential type, on either side. """
    serialised_attrs = closed.monoidal.Eval.serialised_attrs + ("*", )

    def __str__(self):
        """
        The name of the evaluation, with its side when it is on the right:
        an exponential of a closed category is on either side, so its type
        alone does not say which.

        >>> X, Y = map(Ty, "XY")
        >>> print(Eval(X << Y, left=False))
        Eval(Y >> X, left=False)
        """
        return self.name if self.left else self.name[:-1] + ", left=False)"


Map = combinatorial.Map[Diagram]
Hypergraph = cospan.hypergraph.Hypergraph[Diagram]
Ty.Under = Ty.Over = staticmethod(Exp)
Id = Diagram.id


@Diagram.extend
class Equation(symmetric.Equation):
    """ The :class:`symmetric.Equation` of symmetric closed diagrams. """


Bubble = Diagram.Box.from_args

export(__name__)
