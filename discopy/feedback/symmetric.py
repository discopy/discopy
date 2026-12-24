# -*- coding: utf-8 -*-

"""
The free symmetric feedback category, i.e. symmetric diagrams with feedback,
whose wires carry a time step, see :mod:`~discopy.feedback`. Their traces
satisfy the axioms of a symmetric traced category, up to the hypergraph of
each side: see :class:`Equation`.

Summary
-------

.. autosummary::
    :template: class.rst
    :nosignatures:
    :toctree:

    Ty
    Nat
    Layer
    Diagram
    Box
    Permutation
    Swap
    Feedback
    Feedforward
    Trace
    Wait
    Sum
    Functor

Example
-------
>>> X = Ty("X")
>>> assert Equation(Swap(X, X).trace(), Id(X))

The wait, the small loop, is a primitive which a symmetric feedback category
equates to the big loop of the feedback of the swap: the free diagrams keep
the two apart, see
:meth:`~discopy.abc.SymmetricFeedbackCategory.wait_swap`.

>>> wait_swap = Equation(Wait(X), Swap(X, X.delay()).feedback())
>>> wait_swap.draw(doctest="docs/_static/feedback/wait.svg")

.. image:: /_static/feedback/wait.svg
    :align: center
"""

from __future__ import annotations

from discopy import combinatorial, feedback, messages, symmetric
from discopy import cospan
from discopy.abc import (
    BalancedTracedCategory, SymmetricFeedbackCategory, TracedCategory)
from discopy.cat import category, kappa_calculus
from discopy.feedback import balanced
# pylint: disable-next=unused-import
from discopy.feedback.monoidal import (  # noqa: F401
    Wire, Tuple, wait)
from discopy.symmetric import (  # noqa: F401  pylint: disable=unused-import
    Equation)
from discopy.utils import export


class Layer(symmetric.Layer, feedback.monoidal.Layer):
    """ A symmetric feedback layer is a symmetric layer that delays. """


@category
class Diagram(
        symmetric.Diagram, balanced.Diagram, SymmetricFeedbackCategory):
    """
    A symmetric feedback diagram is a symmetric diagram and a balanced
    feedback diagram.

    Parameters:
        inside(Layer) : The layers inside the diagram.
        dom (Ty) : The domain of the diagram, i.e. its input.
        cod (Ty) : The codomain of the diagram, i.e. its output.
    """
    Layer = Layer
    yanking = BalancedTracedCategory.yanking.modulo(
        symmetric.Diagram.to_hypergraph)
    tightening_left = TracedCategory.tightening_left
    tightening_right = TracedCategory.tightening_right
    looping_left = TracedCategory.looping_left
    looping_right = TracedCategory.looping_right
    trace_superposing_left = TracedCategory.trace_superposing_left
    trace_superposing_right = TracedCategory.trace_superposing_right
    spherical = BalancedTracedCategory.spherical

    wait_swap = SymmetricFeedbackCategory.wait_swap.failing(
        messages.FREE_WAIT_SWAP)


Map = combinatorial.Map[Diagram]
Hypergraph = cospan.hypergraph.Hypergraph[Diagram]
Id = Diagram.id

TermBase = kappa_calculus(Diagram)
TermBase.extend(feedback.monoidal.lifting(symmetric.Kappa))
Term = TermBase.Variable | TermBase.Constant | TermBase.Application\
    | TermBase.Kappa | TermBase.Let | TermBase._TraceTerm


Bubble = Diagram.Box.from_args

export(__name__)
