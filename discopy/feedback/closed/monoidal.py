# -*- coding: utf-8 -*-

"""
The free closed monoidal feedback category, i.e. closed monoidal diagrams
with feedback, whose wires carry a time step, see :mod:`~discopy.feedback`.

Its delay is a monoidal endofunctor but not a closed one: an exponential is
a wire of its own, delayed as a whole, leaving its base and its exponent
alone, and the delay of an evaluation evaluates the delayed exponential.

>>> X, Y = map(Ty, "XY")
>>> assert (X << Y).delay() != X.delay() << Y.delay()
>>> ev = Eval(X << Y, left=True).delay()
>>> assert ev.dom == (X << Y).delay() @ Y.delay() and ev.cod == X.d

With the delay the identity, it is a traced closed monoidal category, and a
:mod:`~discopy.pivotal` category is one where the exponential of ``x`` is
its adjoint. Its planar diagrams have no swap, so there is no Int here:
:cite:t:`Hasegawa09` shows that a balanced traced category is closed if and
only if its embedding into :func:`~discopy.interaction.Int` has a right
adjoint, a theorem that starts at :mod:`~discopy.feedback.closed.balanced`.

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
    Timed
    Eval
    Curry
    Feedback
    Feedforward
    Trace
    Wait
    Sum
    Functor
"""

from __future__ import annotations

from functools import cached_property
from typing import ClassVar

from discopy import closed, combinatorial, feedback, monoidal
from discopy import cospan
from discopy.cat import category, Structural
# pylint: disable-next=unused-import
from discopy.closed.monoidal import Equation  # noqa: F401
from discopy.feedback.monoidal import str_delayed
from discopy.utils import export, factory_name


class Wire(feedback.monoidal.Wire, closed.monoidal.Wire):
    """ A closed feedback object is a closed object with a time step. """


@category
class Ty(closed.monoidal.Ty, feedback.monoidal.Ty):
    """ A closed feedback type is a closed type and a feedback type. """
    Atom = Wire


class Exp(Wire, closed.monoidal.Exp):
    """ An exponential object with a time step, delayed as a whole. """
    serialised_attrs = ("base", "exponent", "*", "time_step")
    ob = Ty

    @cached_property
    def name(self):  # pylint: disable=method-hidden  # deleted by __init__
        "The name of an exponential is its undelayed print, read when needed."
        return str(self.reset())

    @property
    def drawing_name(self) -> str:
        return closed.monoidal.Exp.drawing_name.fget(self)\
            + str_delayed(self.time_step)

    def __repr__(self):
        return factory_name(type(self))\
            + f"({self.base!r}, {self.exponent!r}{self.repr_time_step()})"


@Ty.extend
class Over(Exp, closed.monoidal.Over):
    """
    An exponent over a base with a time step, called with ``<<``.

    >>> X, Y = map(Ty, "XY")
    >>> assert str((X << Y).delay()) == "(X << Y).d"
    >>> assert eval(repr((X << Y).delay())) == (X << Y).delay()
    """


@Ty.extend
class Under(Exp, closed.monoidal.Under):
    """ A base under an exponent with a time step, called with ``>>``. """


@category
class Diagram(closed.monoidal.Diagram, feedback.monoidal.Diagram):
    """
    A closed feedback diagram is a closed diagram and a feedback diagram.

    Parameters:
        inside(Layer) : The layers of the diagram.
        dom (Ty) : The domain of the diagram, i.e. its input.
        cod (Ty) : The codomain of the diagram, i.e. its output.
    """
    Trace: ClassVar[type["feedback.monoidal.Trace"]]
    ob = Ty
    Layer = feedback.monoidal.Layer

    def to_drawing(self):
        return monoidal.Diagram.to_drawing(self, functor=Functor)


@Diagram.extend
class Box(closed.monoidal.Box, feedback.monoidal.Box, Diagram):
    """ A closed feedback box is a closed box and a feedback box. """
    serialised_attrs = feedback.monoidal.Box.serialised_attrs


class Timed(Box):
    """
    A closed feedback box built from arguments rather than a name and a
    boundary, with a time step of its own: delayed, it keeps its arguments
    and delays its boundary, as the delay is not a closed functor. E.g. the
    delay of the evaluation of ``x << y`` evaluates ``(x << y).delay()`` at
    ``y.delay()`` into ``x.delay()``, where ``x.delay() << y.delay()`` is
    another exponential.

    Parameters:
        args : The arguments of the box at time step zero.
        time_step : The number of times the box has been delayed.

    Example
    -------
    >>> X, Y = map(Ty, "XY")
    >>> ev = Eval(X << Y, left=True).delay()
    >>> assert ev.x == X << Y and ev == Eval(X << Y, True, time_step=1)
    """
    def __init__(self, *args, time_step: int = 0, **params):
        super().__init__(*args, **params)
        if time_step:
            self._time_step = time_step
            monoidal.Box.__init__(self, self.name, self.dom.delay(time_step),
                                  self.cod.delay(time_step), args=self.args,
                                  method=self.method)

    time_step = property(lambda self: self._time_step)

    def delay(self, n_steps=1):
        return type(self)(
            *self.__getnewargs__(), time_step=self.time_step + n_steps)

    def dagger(self):
        return super().dagger().delay(self.time_step)

    @property
    def rule(self):
        """
        The rule the box concludes when it is not delayed: a functor sends a
        delayed box as any other, the delay being no closed functor.

        Example
        -------
        >>> ev = Eval(Ty("X") << Ty("Y"))
        >>> assert ev.rule is not None and ev.delay().rule is None
        """
        return None if self.time_step else super().rule

    def __str__(self):
        if not self.time_step:
            return super().__str__()
        return str(self.reset()) + str_delayed(self.time_step)


@Diagram.extend
class Eval(Structural, Timed, closed.monoidal.Eval):
    """
    The evaluation of an exponential type, with a time step.

    >>> X, Y = map(Ty, "XY")
    >>> print(Eval(Y >> X, left=False).delay())
    Eval(Y >> X).d
    """
    serialised_attrs = closed.monoidal.Eval.serialised_attrs\
        + ("*", "time_step")


@Diagram.extend
class Curry(Structural, Timed, closed.monoidal.Curry):
    """ The currying of a closed feedback diagram, with a time step. """
    serialised_attrs = closed.monoidal.Curry.serialised_attrs\
        + ("time_step", )


@Diagram.extend
class Functor(closed.monoidal.Functor, feedback.monoidal.Functor):
    """
    A closed feedback functor is a closed and a feedback functor: a delayed
    wire or box goes through the delay of the codomain.

    Parameters:
        ob_map (Mapping[Ty, Ty]) : Map from atomic :class:`Ty` to
            :code:`cod.ob`.
        ar_map (Mapping[Box, Diagram]) : Map from :class:`Box` to :code:`cod`.
        cod (~discopy.abc.Category) : The codomain of the functor.
    """
    dom = cod = Diagram

    def __call__(self, other):
        if isinstance(other, (Wire, Box)) and other.time_step:
            return feedback.monoidal.Functor.__call__(self, other)
        return super().__call__(other)


Map = combinatorial.Map[Diagram]
Hypergraph = cospan.hypergraph.Hypergraph[Diagram]

Id = Diagram.id


Bubble = Box.from_args

export(__name__)
