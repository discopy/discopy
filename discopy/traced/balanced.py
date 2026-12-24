# -*- coding: utf-8 -*-

"""
The free balanced traced category, i.e. balanced diagrams with traces, the
balanced feedback diagrams of :mod:`~discopy.feedback.balanced` whose delay
is the identity, see :mod:`~discopy.traced`.

Summary
-------

.. autosummary::
    :template: class.rst
    :nosignatures:
    :toctree:

    Ty
    Layer
    Diagram
    Box
    Braid
    Twist
    Trace
    Sum
    Functor

Example
-------
>>> X = Ty("X")
>>> assert Braid(X, X).delay() == Braid(X, X)
>>> assert Braid(X, X).feedback() == Braid(X, X).trace()
"""

from __future__ import annotations

from discopy import combinatorial, feedback, traced
from discopy import cospan
from discopy.balanced import (  # noqa: F401  pylint: disable=unused-import
    Equation)
from discopy.cat import category, kappa_calculus
from discopy.utils import export


class Layer(feedback.balanced.Layer, traced.monoidal.Layer):
    """
    A balanced traced layer is a balanced feedback layer, its own delay.

    Example
    -------
    >>> layer = Layer(Ty(), Box("f", Ty("x"), Ty("x")), Ty())
    >>> assert layer.delay() == layer
    """


@category
class Diagram(feedback.balanced.Diagram, traced.monoidal.Diagram):
    """
    A balanced traced diagram is a balanced feedback diagram and a traced
    diagram.

    Parameters:
        inside(Layer) : The layers inside the diagram.
        dom (Ty) : The domain of the diagram, i.e. its input.
        cod (Ty) : The codomain of the diagram, i.e. its output.

    Example
    -------
    >>> f = Box("f", Ty("x", "m"), Ty("x", "m"))
    >>> assert f.feedback() == f.trace()
    >>> assert Diagram.wait(Ty("x")) == Diagram.id(Ty("x"))
    """
    Layer = Layer


Map = combinatorial.Map[Diagram]
Hypergraph = cospan.hypergraph.Hypergraph[Diagram]
Id = Diagram.id

TermBase = kappa_calculus(Diagram)
Term = TermBase.Variable | TermBase.Constant | TermBase.Application\
    | TermBase.Kappa | TermBase.Let | TermBase.TraceTerm

Bubble = Diagram.Box.from_args


export(__name__)
