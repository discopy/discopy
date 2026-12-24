# -*- coding: utf-8 -*-

"""
The free spacial traced category, i.e. spacial diagrams with traces, the
spacial feedback diagrams of :mod:`~discopy.feedback.spacial` whose delay is
the identity, see :mod:`~discopy.traced`.

Summary
-------

.. autosummary::
    :template: class.rst
    :nosignatures:
    :toctree:

    Ty
    Diagram
    Box
    Trace
    Sum
    Functor

Example
-------
>>> X = Ty("X")
>>> f = Box("f", X @ X, X @ X)
>>> assert f.delay() == f and f.feedback() == f.trace()
"""

from __future__ import annotations

from discopy import combinatorial, feedback, traced
from discopy import cospan
from discopy.cat import category, kappa_calculus
from discopy.spacial import (  # noqa: F401  pylint: disable=unused-import
    Equation)
from discopy.utils import export


@category
class Diagram(feedback.spacial.Diagram, traced.monoidal.Diagram):
    """
    A spacial traced diagram is a spacial feedback diagram and a traced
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


Map = combinatorial.Map[Diagram]
Hypergraph = cospan.hypergraph.Hypergraph[Diagram]
Id = Diagram.id

TermBase = kappa_calculus(Diagram)
Term = TermBase.Variable | TermBase.Constant | TermBase.Application\
    | TermBase.Kappa | TermBase.Let | TermBase.TraceTerm

Bubble = Diagram.Box.from_args

export(__name__)
