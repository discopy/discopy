# -*- coding: utf-8 -*-

"""
The free biproduct feedback category, i.e. biproduct diagrams with feedback,
whose wires carry a time step: the traced biproduct categories of
:cite:t:`Selinger10` §6.4 with a delay, where a loop is data flow and
control flow at once.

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
    Matrix
    Permutation
    Swap
    Copy
    Discard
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
A running sum merges its input with its own output, delayed, then copies it
out and back:

>>> X = Ty("X")
>>> running_sum = (Merge(X) >> Copy(X)).trace()
>>> assert (running_sum.dom, running_sum.cod) == (X, X)
>>> assert Matrix(X, X, [[2]]).delay() == Matrix(X.d, X.d, [[2]])

Note
----
An :class:`~discopy.biproduct.Equation` compares the paths of a feedback
diagram as it does those of a biproduct diagram, a feedback, a trace and a
wait each being a box: the laws of feedback are declared failing, as in
:mod:`~discopy.feedback`, and so are those of the trace, which
:mod:`~discopy.feedback.copydiscard` checks up to hypergraph. A biproduct
hypergraph keeps merges and noise as boxes, so that a copy then a merge
keeps both paths.
"""

from __future__ import annotations

from discopy import biproduct, messages, monoidal
from discopy.abc import TracedCategory
from discopy.biproduct import (  # noqa: F401  pylint: disable=unused-import
    Equation)
from discopy.cat import category, kappa_calculus
from discopy.feedback import comarkov, copydiscard
# pylint: disable-next=unused-import
from discopy.feedback.monoidal import (  # noqa: F401
    Wire)
from discopy.utils import export


class Layer(biproduct.Layer, copydiscard.Layer, comarkov.Layer):
    """
    A biproduct feedback layer is a biproduct layer that delays.

    >>> X = Ty("X")
    >>> assert Layer(Copy(X), X).delay() == Layer(Copy(X.d), X.d)
    """


@category
class Diagram(biproduct.Diagram, copydiscard.Diagram, comarkov.Diagram):
    """
    A biproduct feedback diagram is a biproduct diagram and a copy-discard
    and a comarkov feedback diagram.

    Parameters:
        inside(Layer) : The layers inside the diagram.
        dom (Ty) : The domain of the diagram, i.e. its input.
        cod (Ty) : The codomain of the diagram, i.e. its output.

    Example
    -------
    >>> X = Ty("X")
    >>> f = Box("f", X, X)
    >>> loop = (Merge(X) >> f >> Copy(X)).trace()
    >>> assert Equation(loop >> Copy(X), Copy(X) >> loop @ loop)
    """
    Layer = Layer
    Spider = vars(biproduct.Diagram)["Spider"]
    hypergraph_section = monoidal.Diagram.hypergraph_section
    tightening_left = TracedCategory.tightening_left.failing(
        messages.OPAQUE_TRACE)
    tightening_right = TracedCategory.tightening_right.failing(
        messages.OPAQUE_TRACE)
    looping_left = TracedCategory.looping_left.failing(
        messages.OPAQUE_TRACE)
    looping_right = TracedCategory.looping_right.failing(
        messages.OPAQUE_TRACE)
    trace_superposing_left = TracedCategory.trace_superposing_left.failing(
        messages.OPAQUE_TRACE)
    trace_superposing_right = TracedCategory.trace_superposing_right.failing(
        messages.OPAQUE_TRACE)


@Diagram.extend
class Box:
    """
    A biproduct feedback box is a biproduct box and a feedback box.

    Parameters:
        name (str) : The name of the box.
        dom (Ty) : The domain of the box, i.e. its input.
        cod (Ty) : The codomain of the box, i.e. its output.
        time_step (int) : The number of times the box has been delayed.

    Example
    -------
    >>> X = Ty("X")
    >>> f = Box("f", X, X)
    >>> assert Equation(f.delay() >> Copy(X.d), Copy(X.d) >> f.d @ f.d)
    """
    serialised_attrs = copydiscard.Box.serialised_attrs


@Diagram.extend
class Matrix:
    """
    A matrix of paths in a biproduct feedback diagram, which delays as its
    wires do.

    >>> X = Ty("X")
    >>> assert Matrix(X, X @ X, [[1, 1]]) == Diagram.copy(X)
    """
    serialised_attrs = biproduct.Matrix.serialised_attrs


Layer.plumbing = (monoidal.Ty, Matrix)


Matrix.register(Diagram.Permutation)


@Diagram.extend
class Copy(biproduct.Copy, Matrix):
    """
    A copy in a biproduct feedback diagram.

    >>> X = Ty("X")
    >>> assert Copy(X).delay() == Copy(X.d)
    """


@Diagram.extend
class Discard(biproduct.Discard, Copy):
    """
    A discard in a biproduct feedback diagram.

    >>> X = Ty("X")
    >>> assert Discard(X).dagger() == Noise(X)
    """


@Diagram.extend
class Merge(biproduct.Merge, Matrix):
    """
    A merge in a biproduct feedback diagram.

    >>> X = Ty("X")
    >>> assert Merge(X).delay() == Merge(X.d)
    """


@Diagram.extend
class Noise(biproduct.Noise, Merge):
    """
    A noise in a biproduct feedback diagram.

    >>> X = Ty("X")
    >>> loop = Box("f", X @ X, X @ X).trace()
    >>> assert Equation(Noise(X) >> loop, Noise(X))
    """


Id = Diagram.id

TermBase = kappa_calculus(Diagram)
Term = TermBase.Variable | TermBase.Constant | TermBase.Application\
    | TermBase.Kappa | TermBase.Let | TermBase._TraceTerm


Bubble = Diagram.Box.from_args

export(__name__)
