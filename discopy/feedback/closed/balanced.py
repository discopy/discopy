# -*- coding: utf-8 -*-

"""
The free balanced closed feedback category, i.e. closed monoidal diagrams
with braids, twists and feedback, whose wires carry a time step, see
:mod:`~discopy.feedback.closed.monoidal`.

With the delay the identity, it is a balanced traced closed category, the
setting of :cite:t:`Hasegawa09`: a balanced traced category is closed if and
only if its embedding into :func:`~discopy.interaction.Int` has a right
adjoint (his Theorem 4.1). It is the balanced, and not merely braided,
notion of trace: :cite:t:`Selinger10` (Section 5.5) calls braided traced
categories somewhat unnatural, coherent only up to regular isotopy, and
balanced ones (Section 5.6) those coherent up to framed isotopy. A
:mod:`~discopy.ribbon` category is one where the exponential of ``x`` is its
dual: the braided linear lambda calculus of :cite:t:`Hasegawa21` and the
framed tangles are both interpreted in the ribbon combinatory algebras of
:cite:t:`HasegawaLechenne24`, which are the reflexive objects of a ribbon
category, and balanced combinatory algebras with a trace combinator.
There is no plain ``closed.balanced`` level: its braids and twists come from
:mod:`~discopy.feedback.balanced`.

>>> X, Y = map(Ty, "XY")
>>> assert Braid(X, X).trace().dom == X and Twist(X << Y).dom == X << Y

Summary
-------

.. autosummary::
    :template: class.rst
    :nosignatures:
    :toctree:

    Ty
    Diagram
    Box
    Eval
    Curry
    BraidWord
    Braid
    Twist
    Feedback
    Feedforward
    Trace
    Wait
    Sum
    Functor
"""

from __future__ import annotations

from discopy import combinatorial, messages
from discopy import cospan
from discopy.abc import BalancedTracedCategory
from discopy.cat import category
from discopy.feedback import balanced
from discopy.feedback.closed import monoidal as planar
# pylint: disable-next=unused-import
from discopy.feedback.closed.monoidal import (  # noqa: F401
    Wire, Exp, Equation)
from discopy.utils import export


@category
# pylint: disable-next=inconsistent-mro  # astroid's, not Python's
class Diagram(planar.Diagram, balanced.Diagram, BalancedTracedCategory):
    """
    A balanced closed feedback diagram is a closed feedback diagram and a
    balanced feedback diagram.

    Parameters:
        inside(Layer) : The layers of the diagram.
        dom (Ty) : The domain of the diagram, i.e. its input.
        cod (Ty) : The codomain of the diagram, i.e. its output.
    """
    yanking = BalancedTracedCategory.yanking.failing(messages.FREE_YANKING)
    spherical = BalancedTracedCategory.spherical.failing(
        messages.FREE_SPHERICAL)


Map = combinatorial.Map[Diagram]
Hypergraph = cospan.hypergraph.Hypergraph[Diagram]

Id = Diagram.id


Bubble = Diagram.Box.from_args

export(__name__)
