# -*- coding: utf-8 -*-

"""
The free symmetric traced category, i.e. symmetric diagrams with traces, the
symmetric feedback diagrams of :mod:`~discopy.feedback.symmetric` whose delay
is the identity, see :mod:`~discopy.traced`. Their traces satisfy the axioms
of a symmetric traced category up to the hypergraph of each side, see
:class:`Equation`.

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
    Permutation
    Swap
    Trace
    Sum
    Functor

Example
-------
>>> X = Ty("X")
>>> assert Equation(Swap(X, X).trace(), Id(X))
>>> assert Diagram.wait(X) == Id(X)
"""

from __future__ import annotations

from discopy import combinatorial, feedback, symmetric
from discopy import cospan
from discopy.abc import SymmetricFeedbackCategory
from discopy.cat import category, kappa_calculus
from discopy.symmetric import (  # noqa: F401  pylint: disable=unused-import
    Equation)
from discopy.traced import balanced
from discopy.utils import export


class Layer(feedback.symmetric.Layer, balanced.Layer):
    """
    A symmetric traced layer is a symmetric feedback layer, its own
    delay.

    Example
    -------
    >>> layer = Layer(Ty(), Box("f", Ty("x"), Ty("x")), Ty())
    >>> assert layer.delay() == layer
    """


@category
class Diagram(feedback.symmetric.Diagram, balanced.Diagram):
    """
    A symmetric traced diagram is a symmetric feedback diagram and a balanced
    traced diagram, whose wait, the identity, is the trace of the swap up to
    its hypergraph.

    Parameters:
        inside(Layer) : The layers inside the diagram.
        dom (Ty) : The domain of the diagram, i.e. its input.
        cod (Ty) : The codomain of the diagram, i.e. its output.

    Example
    -------
    >>> f = Box("f", Ty("x", "m"), Ty("x", "m"))
    >>> assert f.feedback() == f.trace()
    >>> assert Diagram.wait(Ty("x")) == Diagram.id(Ty("x"))

    The trace of the swap of an object with itself is its identity, on either
    side, which is called yanking:

    >>> S = Ty("S")
    >>> yanking = Equation(
    ...     Swap(S, S).trace(left=True), Id(S), Swap(S, S).trace())
    >>> assert yanking
    >>> yanking.draw(
    ...     doctest="docs/_static/traced/yanking.svg",
    ...     wire_labels=False, figsize=(4, 1))

    .. image:: /_static/traced/yanking.svg
        :align: center
    """
    Layer = Layer
    wait_swap = SymmetricFeedbackCategory.wait_swap.modulo(
        symmetric.Diagram.to_hypergraph)


Map = combinatorial.Map[Diagram]
Hypergraph = cospan.hypergraph.Hypergraph[Diagram]
Id = Diagram.id

TermBase = kappa_calculus(Diagram)
TermBase.extend(feedback.monoidal.lifting(symmetric.Kappa))
Term = TermBase.Variable | TermBase.Constant | TermBase.Application\
    | TermBase.Kappa | TermBase.Let | TermBase.TraceTerm

Bubble = Diagram.Box.from_args


def _trace(f, n):
    if not hasattr(f, "trace"):
        raise TypeError(f"Supply a trace for {f.ar}.")
    return f.trace(n)


export(__name__)
