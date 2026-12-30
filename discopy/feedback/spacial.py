# -*- coding: utf-8 -*-

"""
The free spacial feedback category, i.e. spacial diagrams with feedback,
whose wires carry a time step, see :mod:`~discopy.feedback`.

A spacial traced category is a planar traced category where scalars slide,
see :mod:`~discopy.spacial`, and where the left and the right trace of an
endomorphism are the same scalar, the spherical axiom, see
:cite:t:`Selinger10`: the loop goes round the back of the sphere from one
side of the diagram to the other.

Summary
-------

.. autosummary::
    :template: class.rst
    :nosignatures:
    :toctree:

    Ty
    Nat
    Diagram
    Box
    Feedback
    Feedforward
    Trace
    Wait
    Sum
    Functor
"""

from __future__ import annotations

from discopy import combinatorial, feedback, messages, spacial
from discopy import cospan
from discopy.abc import SpacialTracedCategory
from discopy.cat import category, kappa_calculus
# pylint: disable-next=unused-import
from discopy.feedback.monoidal import (  # noqa: F401
    Wire)
from discopy.spacial import (  # noqa: F401  pylint: disable=unused-import
    Equation)
from discopy.utils import export


@category
class Diagram(spacial.Diagram, feedback.monoidal.Diagram,
              SpacialTracedCategory):
    """
    A spacial feedback diagram is a spacial diagram and a feedback diagram.

    Parameters:
        inside(Layer) : The layers inside the diagram.
        dom (Ty) : The domain of the diagram, i.e. its input.
        cod (Ty) : The codomain of the diagram, i.e. its output.

    Example
    -------
    >>> X = Ty("X")
    >>> f = Box("f", X, X)
    >>> assert isinstance(f.trace() >> f.trace(left=True), Diagram)
    """
    spherical = SpacialTracedCategory.spherical.failing(
        messages.FREE_SPHERICAL)


Map = combinatorial.Map[Diagram]
Hypergraph = cospan.hypergraph.Hypergraph[Diagram]
Id = Diagram.id

TermBase = kappa_calculus(Diagram)
Term = TermBase.Variable | TermBase.Constant | TermBase.Application\
    | TermBase.Kappa | TermBase.Let | TermBase._TraceTerm


Bubble = Diagram.Box.from_args

export(__name__)
