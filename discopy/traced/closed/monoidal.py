# -*- coding: utf-8 -*-

"""
The free traced closed monoidal category, i.e. the closed monoidal feedback
diagrams of :mod:`~discopy.feedback.closed.monoidal` whose delay is the
identity: an exponential is its own delay, and so is an evaluation.

Summary
-------

.. autosummary::
    :template: class.rst
    :nosignatures:
    :toctree:

    Wire
    Ty
    Exp
    Over
    Under
    Diagram
    Box
    Eval
    Curry
    Trace
    Sum
    Functor

Example
-------
>>> X, Y = map(Ty, "XY")
>>> assert (X << Y).delay() == X << Y
>>> assert Eval(X << Y, left=True).delay() == Eval(X << Y, left=True)
>>> f = Box("f", X @ Y, X @ Y)
>>> assert f.trace() == f.feedback() and f.delay() == f
"""

from __future__ import annotations

from discopy import combinatorial, feedback, traced
from discopy import cospan
from discopy.cat import category
# pylint: disable-next=unused-import
from discopy.closed.monoidal import Equation  # noqa: F401
from discopy.utils import export


class Wire(feedback.closed.monoidal.Wire, traced.monoidal.Wire):
    """
    A traced closed object, its own delay.

    Example
    -------
    >>> x = Wire("x")
    >>> assert x.delay() == x
    """


@category
class Ty(feedback.closed.monoidal.Ty, traced.monoidal.Ty):
    """
    A traced closed type, its own delay.

    Example
    -------
    >>> x = Ty("x")
    >>> assert x.delay() == x
    """
    Atom = Wire


class Exp(Wire, feedback.closed.monoidal.Exp):
    """
    An exponential object, its own delay.

    Example
    -------
    >>> x = (Ty("x") >> Ty("y")).inside[0]
    >>> assert isinstance(x, Exp) and x.delay() == x
    """


@Ty.extend
class Over(Exp, feedback.closed.monoidal.Over):
    """
    An exponent over a base, called with ``<<``.

    Example
    -------
    >>> x = Ty("x") << Ty("y")
    >>> assert isinstance(x.inside[0], Over)
    >>> assert x.delay() == x
    """


@Ty.extend
class Under(Exp, feedback.closed.monoidal.Under):
    """
    A base under an exponent, called with ``>>``.

    Example
    -------
    >>> x = Ty("x") >> Ty("y")
    >>> assert isinstance(x.inside[0], Under)
    >>> assert x.delay() == x
    """


@category
class Diagram(feedback.closed.monoidal.Diagram, traced.monoidal.Diagram):
    """
    A traced closed diagram is a closed feedback diagram and a traced
    diagram.

    Parameters:
        inside(Layer) : The layers of the diagram.
        dom (Ty) : The domain of the diagram, i.e. its input.
        cod (Ty) : The codomain of the diagram, i.e. its output.

    Example
    -------
    >>> f = Box("f", Ty("x", "m"), Ty("x", "m"))
    >>> assert f.feedback() == f.trace()
    >>> assert Diagram.wait(Ty("x")) == Diagram.id(Ty("x"))
    """
    ob = Ty
    Layer = traced.monoidal.Layer


@Diagram.extend
class Box(feedback.closed.monoidal.Box, traced.monoidal.Box, Diagram):
    """
    A traced closed box, its own delay.

    Example
    -------
    >>> f = Box("f", Ty("x"), Ty("y"))
    >>> assert f.delay() == f
    """


@Diagram.extend
class Eval:
    """
    The evaluation of an exponential type, its own delay.

    Example
    -------
    >>> f = Eval(Ty("x") >> Ty("y"))
    >>> assert f.delay() == f
    """
    # pylint: disable-next=unused-argument  # every delay is the identity
    def delay(self, n_steps=1):
        """ An evaluation, its own delay. """
        return self


@Diagram.extend
class Curry:
    """
    The currying of a traced closed diagram, its own delay.

    Example
    -------
    >>> f = Curry(Box("f", Ty("x") @ Ty("y"), Ty("x")))
    >>> assert f.delay() == f
    """
    delay = Eval.delay


Map = combinatorial.Map[Diagram]
Hypergraph = cospan.hypergraph.Hypergraph[Diagram]

Id = Diagram.id

Bubble = Box.from_args

export(__name__)
