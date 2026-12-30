# -*- coding: utf-8 -*-

"""
The free traced merge-noise category, dual to
:mod:`~discopy.traced.copydiscard`. These are the diagrams of
:mod:`~discopy.feedback.comarkov` with the identity as delay.
As in :mod:`~discopy.mergenoise`, noise need not be natural.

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
    Merge
    Noise
    Trace
    Sum
    Functor

Example
-------
>>> X = Ty("X")
>>> assert Merge(X).delay() == Merge(X)
>>> assert not Equation(Noise(X) >> Box("f", X, X), Noise(X))
>>> assert (Merge(X) >> Box("f", X, X)).trace().dom == X
"""

from __future__ import annotations

from discopy import combinatorial, feedback
from discopy import cospan
from discopy.cat import category, kappa_calculus
from discopy.mergenoise import (  # noqa: F401  pylint: disable=unused-import
    Equation)
from discopy.traced import symmetric
from discopy.utils import export


class Layer(feedback.comarkov.Layer, symmetric.Layer):
    """
    A merge-noise layer that is its own delay.

    Example
    -------
    >>> layer = Layer(Ty(), Box("f", Ty("x"), Ty("x")), Ty())
    >>> assert layer.delay() == layer
    """


@category
class Diagram(feedback.comarkov.Diagram, symmetric.Diagram):
    """
    A merge-noise diagram with a symmetric trace.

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
