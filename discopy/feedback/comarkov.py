# -*- coding: utf-8 -*-

"""
The free merge-noise feedback category, dual to
:mod:`~discopy.feedback.copydiscard`. Its wires carry a time step.
As in :mod:`~discopy.mergenoise`, noise need not be natural.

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
    Function
    Permutation
    Swap
    Merge
    Noise
    Feedback
    Feedforward
    Trace
    Wait
    Sum
    Functor

Example
-------
>>> X = Ty("X")
>>> assert Merge(X).delay() == Merge(X.d)
>>> assert Swap(X, X).trace().dom == X
"""

from __future__ import annotations

from discopy import combinatorial, mergenoise, monoidal
from discopy import cospan
from discopy.cat import category, kappa_calculus
from discopy.mergenoise import (  # noqa: F401  pylint: disable=unused-import
    Equation)
from discopy.feedback import symmetric
# pylint: disable-next=unused-import
from discopy.feedback.monoidal import (  # noqa: F401
    Wire, Tuple, wait)
from discopy.utils import export


class Layer(mergenoise.Layer, symmetric.Layer):
    """ A merge-noise layer that delays. """


@category
class Diagram(mergenoise.Diagram, symmetric.Diagram):
    """
    A merge-noise diagram with symmetric feedback.

    Parameters:
        inside(Layer) : The layers inside the diagram.
        dom (Ty) : The domain of the diagram, i.e. its input.
        cod (Ty) : The codomain of the diagram, i.e. its output.
    """
    Layer = Layer


Layer.plumbing = (monoidal.Ty, Diagram.Function)


Diagram.Function.register(Diagram.Permutation)


Map = combinatorial.Map[Diagram]
Hypergraph = cospan.hypergraph.Hypergraph[Diagram]
Id = Diagram.id

TermBase = kappa_calculus(Diagram)
Term = TermBase.Variable | TermBase.Constant | TermBase.Application\
    | TermBase.Kappa | TermBase.Let | TermBase._TraceTerm


Bubble = Diagram.Box.from_args

export(__name__)
