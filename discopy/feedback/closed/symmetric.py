# -*- coding: utf-8 -*-

"""
The free symmetric closed feedback category, i.e. symmetric closed diagrams
with feedback, whose wires carry a time step, see
:mod:`~discopy.feedback.closed.monoidal`.

With the delay the identity, it is a traced symmetric monoidal closed
category, of which :mod:`~discopy.compact` is the case where the exponential
of ``x`` is its dual: :cite:t:`HajgatoHasegawa13` show that a traced
:math:`*`-autonomous category is compact closed. It is the setting of the
geometry of interaction, :cite:t:`AbramskyEtAl02`, where
:func:`~discopy.interaction.Int` takes a traced category to a compact one.

>>> X, Y = map(Ty, "XY")
>>> assert Swap(X, X).trace().dom == X

Summary
-------

.. autosummary::
    :template: class.rst
    :nosignatures:
    :toctree:

    Wire
    Ty
    Exp
    Diagram
    Box
    Eval
    Curry
    Swap
    Permutation
    Feedback
    Feedforward
    Trace
    Wait
    Sum
    Functor
"""

from __future__ import annotations

from functools import cached_property

from discopy import closed, combinatorial, feedback, symmetric
from discopy import cospan
from discopy.abc import (
    BalancedTracedCategory, TracedCategory)

from discopy.cat import category
from discopy.feedback.monoidal import str_delayed
from discopy.feedback.closed import balanced
from discopy.feedback.closed import monoidal as planar
# pylint: disable-next=unused-import
from discopy.symmetric import Equation  # noqa: F401
from discopy.utils import export, factory_name


class Wire(planar.Wire, closed.symmetric.Wire):
    """ A symmetric closed feedback object, with a time step. """


@category
class Ty(closed.symmetric.Ty, balanced.Ty, feedback.symmetric.Ty):
    """
    A symmetric closed feedback type is a symmetric closed type and a
    feedback type.
    """
    Atom = Wire


class Exp(Wire, closed.symmetric.Exp):
    """
    An exponential object with a time step, delayed as a whole.

    >>> X, Y = map(Ty, "XY")
    >>> assert eval(repr((X ** Y).delay())) == (X ** Y).delay()
    >>> assert str((X ** Y).delay()) == "(Y >> X).d"
    """
    serialised_attrs = ("base", "exponent", "*", "time_step")
    ob = Ty

    @cached_property
    def name(self):  # pylint: disable=method-hidden  # deleted by __init__
        "The name of an exponential is its undelayed print, read when needed."
        return str(self.reset())

    def __str__(self):
        return closed.symmetric.Exp.__str__(self)\
            + str_delayed(self.time_step)

    @property
    def drawing_name(self) -> str:
        return closed.symmetric.Exp.drawing_name.fget(self)\
            + str_delayed(self.time_step)

    def __repr__(self):
        return factory_name(type(self))\
            + f"({self.base!r}, {self.exponent!r}{self.repr_time_step()})"


@category
# pylint: disable-next=inconsistent-mro  # astroid's, not Python's
class Diagram(
        closed.symmetric.Diagram, balanced.Diagram,
        feedback.symmetric.Diagram):
    """
    A symmetric closed feedback diagram is a symmetric closed diagram and a
    balanced closed feedback diagram.

    Parameters:
        inside(Layer) : The layers of the diagram.
        dom (Ty) : The domain of the diagram, i.e. its input.
        cod (Ty) : The codomain of the diagram, i.e. its output.
    """
    ob = Ty
    Layer = feedback.symmetric.Layer
    yanking = BalancedTracedCategory.yanking.modulo(
        symmetric.Diagram.to_hypergraph)
    tightening_left = TracedCategory.tightening_left
    tightening_right = TracedCategory.tightening_right
    looping_left = TracedCategory.looping_left
    looping_right = TracedCategory.looping_right
    trace_superposing_left = TracedCategory.trace_superposing_left
    trace_superposing_right = TracedCategory.trace_superposing_right
    spherical = BalancedTracedCategory.spherical
    currying_symmetry = closed.symmetric.Diagram.currying_symmetry
    Twist = vars(symmetric.Diagram)["Twist"]
    Braid = vars(symmetric.Diagram)["Braid"]

    to_drawing = planar.Diagram.to_drawing


@Diagram.extend
class Box(balanced.Box, closed.symmetric.Box, feedback.symmetric.Box,
          Diagram):
    """ A symmetric closed feedback box. """
    serialised_attrs = feedback.monoidal.Box.serialised_attrs


@Diagram.extend
class Eval(  # ty: ignore[inconsistent-mro]
        balanced.Eval, closed.symmetric.Eval, Box):
    """ The evaluation of an exponential type, with a time step. """
    serialised_attrs = closed.symmetric.Eval.serialised_attrs\
        + ("time_step", )

    def __str__(self):
        """
        The name of the evaluation, with its side and its time step.

        >>> X, Y = map(Ty, "XY")
        >>> print(Eval(X << Y, left=False).delay())
        Eval(Y >> X, left=False).d
        """
        if not self.time_step:
            return super().__str__()
        return str(self.reset()) + str_delayed(self.time_step)


@Diagram.extend
class Functor(closed.symmetric.Functor, balanced.Functor,
              feedback.symmetric.Functor):
    """
    A symmetric closed feedback functor.

    Parameters:
        ob_map (Mapping[Ty, Ty]) : Map from atomic :class:`Ty` to
            :code:`cod.ob`.
        ar_map (Mapping[Box, Diagram]) : Map from :class:`Box` to :code:`cod`.
        cod (~discopy.abc.Category) : The codomain of the functor.
    """
    dom = cod = Diagram

    def __call__(self, other):
        if isinstance(other, (planar.Wire, planar.Box)) and other.time_step:
            return feedback.monoidal.Functor.__call__(self, other)
        return super().__call__(other)


Map = combinatorial.Map[Diagram]
Hypergraph = cospan.hypergraph.Hypergraph[Diagram]
Ty.Under = Ty.Over = staticmethod(Exp)

Id = Diagram.id


Bubble = Box.from_args

export(__name__)
