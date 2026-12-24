# -*- coding: utf-8 -*-

"""
The free copy-discard traced category, i.e. copy-discard diagrams with
traces, the copy-discard feedback diagrams of
:mod:`~discopy.feedback.copydiscard` whose delay is the identity, see
:mod:`~discopy.traced`.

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
    Copy
    Discard
    Trace
    Sum
    Functor

Example
-------
A fixpoint copies the output of a box back into its input.

>>> X = Ty("X")
>>> f = Box("f", X, X)
>>> loop = (f >> Copy(X)).trace(left=True)
>>> assert (loop.dom, loop.cod) == (Ty(), X)
>>> assert Copy(X).delay() == Copy(X)
"""

from __future__ import annotations

from discopy import combinatorial, feedback
from discopy import cospan
from discopy.cat import category, kappa_calculus
from discopy.copydiscard import (  # noqa: F401  pylint: disable=unused-import
    Equation)
from discopy.traced import symmetric
from discopy.utils import export


@category
class Ty(feedback.copydiscard.Ty, symmetric.Ty):
    """
    A copy-discard traced type, its own delay.

    Example
    -------
    >>> x = Ty("x")
    >>> assert x.delay() == x
    """


class Layer(feedback.copydiscard.Layer, symmetric.Layer):
    """
    A copy-discard traced layer, its own delay.

    Example
    -------
    >>> layer = Layer(Ty(), Box("f", Ty("x"), Ty("x")), Ty())
    >>> assert layer.delay() == layer
    """


@category
class Diagram(feedback.copydiscard.Diagram, symmetric.Diagram):
    """
    A copy-discard traced diagram is a copy-discard feedback diagram and a
    symmetric traced diagram.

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
    ob = Ty
    Layer = Layer


@Diagram.extend
class Box(feedback.copydiscard.Box, symmetric.Box, Diagram):
    """
    A copy-discard traced box is a copy-discard feedback box, its own delay.

    Parameters:
        name (str) : The name of the box.
        dom (Ty) : The domain of the box, i.e. its input.
        cod (Ty) : The codomain of the box, i.e. its output.
        is_deterministic : Whether copying commutes with the box.
        is_affine : Whether discarding commutes with the box.

    Example
    -------
    >>> f = Box("f", Ty("x"), Ty("y"))
    >>> assert f.delay() == f
    """


Map = combinatorial.Map[Diagram]
Hypergraph = cospan.hypergraph.Hypergraph[Diagram]
Id = Diagram.id

TermBase = kappa_calculus(Diagram)
Term = TermBase.Variable | TermBase.Constant | TermBase.Application\
    | TermBase.Kappa | TermBase.Let | TermBase.TraceTerm

Bubble = Box.from_args

export(__name__)
