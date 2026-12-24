# -*- coding: utf-8 -*-

"""
The free symmetric traced closed category, the symmetric closed feedback
diagrams of :mod:`~discopy.feedback.closed.symmetric` whose delay is the
identity: the setting of the geometry of interaction,
:cite:t:`AbramskyEtAl02`.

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
    Trace
    Sum
    Functor

Example
-------
>>> X, Y = map(Ty, "XY")
>>> assert Equation(Swap(X, X).trace(), Id(X))
>>> assert (X ** Y).delay() == X ** Y
"""

from __future__ import annotations

from discopy import combinatorial, feedback, symmetric, traced
from discopy import cospan
from discopy.cat import category
import discopy.traced.symmetric  # noqa: F401  pylint: disable=unused-import
from discopy.traced.closed import balanced
from discopy.traced.closed import monoidal as planar
# pylint: disable-next=unused-import
from discopy.symmetric import Equation  # noqa: F401
from discopy.utils import export


class Wire(feedback.closed.symmetric.Wire, planar.Wire):
    """
    A symmetric traced closed object, its own delay.

    Example
    -------
    >>> x = Wire("x")
    >>> assert x.delay() == x
    """


@category
class Ty(feedback.closed.symmetric.Ty, balanced.Ty, traced.symmetric.Ty):
    """
    A symmetric traced closed type, its own delay.

    Example
    -------
    >>> x = Ty("x")
    >>> assert x.delay() == x
    """
    Atom = Wire


class Exp(Wire, feedback.closed.symmetric.Exp):
    """
    An exponential object, its own delay.

    Example
    -------
    >>> x = (Ty("x") >> Ty("y")).inside[0]
    >>> assert isinstance(x, Exp) and x.delay() == x
    """


@category
# pylint: disable-next=inconsistent-mro  # astroid's, not Python's
class Diagram(
        feedback.closed.symmetric.Diagram, balanced.Diagram,
        traced.symmetric.Diagram):
    """
    A symmetric traced closed diagram is a symmetric closed feedback diagram
    and a balanced traced closed diagram.

    Parameters:
        inside(Layer) : The layers of the diagram.
        dom (Ty) : The domain of the diagram, i.e. its input.
        cod (Ty) : The codomain of the diagram, i.e. its output.

    Example
    -------
    >>> f = Box("f", Ty("x", "m"), Ty("x", "m"))
    >>> assert f.feedback() == f.trace()
    >>> assert Diagram.wait(Ty("x")) == Diagram.id(Ty("x"))
    """
    ob = Ty
    Layer = traced.symmetric.Layer
    Twist = vars(symmetric.Diagram)["Twist"]
    Braid = vars(symmetric.Diagram)["Braid"]


Map = combinatorial.Map[Diagram]
Hypergraph = cospan.hypergraph.Hypergraph[Diagram]
Ty.Under = Ty.Over = staticmethod(Exp)

Id = Diagram.id

Bubble = Diagram.Box.from_args

export(__name__)
