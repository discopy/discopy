# -*- coding: utf-8 -*-

"""
The free closed copy-discard feedback category, i.e. closed copy-discard
diagrams with feedback, whose wires carry a time step, see
:mod:`~discopy.feedback`.

An exponential and a product are wires of their own, delayed as a whole,
leaving their factors alone: the delay is not a closed functor.

>>> X, Y = map(Ty, "XY")
>>> assert (X << Y).delay() != X.delay() << Y.delay()
>>> assert (X * Y).delay() != X.delay() * Y.delay()

Summary
-------

.. autosummary::
    :template: class.rst
    :nosignatures:
    :toctree:

    Wire
    Ty
    Exp
    Product
    Unitype
    Diagram
    Box
    Timed
    Eval
    Curry
    Pack
    Unpack
    Cofunction
    Swap
    Permutation
    Copy
    Discard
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
from discopy.feedback.monoidal import str_delayed
from discopy.cat import category
# pylint: disable-next=unused-import
from discopy.closed.copydiscard import Equation  # noqa: F401
from discopy.feedback import copydiscard
from discopy.feedback.closed import symmetric
from discopy.utils import export, factory_name, from_tree


class Wire(symmetric.Wire, closed.copydiscard.Wire):
    """ A closed feedback object is a closed object with a time step. """


@category
class Ty(
        closed.copydiscard.Ty, copydiscard.Ty, symmetric.Ty):
    """ A closed feedback type is a closed type and a feedback type. """
    Atom = Wire


class Exp(Wire, closed.copydiscard.Exp, symmetric.Exp):
    """ An exponential object with a time step, delayed as a whole. """
    serialised_attrs = ("base", "exponent", "*", "time_step")
    ob = Ty

    @cached_property
    def name(self):  # pylint: disable=method-hidden  # deleted by __init__
        "The name of an exponential is its undelayed print, read when needed."
        return str(self.reset())

    def __str__(self):
        return closed.copydiscard.Exp.__str__(self)\
            + str_delayed(self.time_step)

    @property
    def drawing_name(self) -> str:
        return closed.copydiscard.Exp.drawing_name.fget(self)\
            + str_delayed(self.time_step)

    def __repr__(self):
        return factory_name(type(self))\
            + f"({self.base!r}, {self.exponent!r}{self.repr_time_step()})"


@Ty.extend
class Product(closed.copydiscard.Product, Wire):
    """
    The product of a tuple of types with a time step, delayed as a whole.

    >>> X, Y = map(Ty, "XY")
    >>> assert eval(repr((X * Y).delay())) == (X * Y).delay()
    """
    serialised_attrs = ("*factors", "time_step")
    ob = Ty

    @cached_property
    def name(self):  # pylint: disable=method-hidden  # deleted by __init__
        "The name of a product is its undelayed print, read when needed."
        return str(self.reset())

    def __eq__(self, other):
        return closed.copydiscard.Product.__eq__(self, other)\
            and self.time_step == other.time_step

    def __hash__(self):
        return hash(repr(self))

    def __str__(self):
        return closed.copydiscard.Product.__str__(self)\
            + str_delayed(self.time_step)

    def __repr__(self):
        args = ", ".join(map(repr, self.factors)) + self.repr_time_step()
        return factory_name(type(self)) + f"({args.removeprefix(', ')})"

    def to_tree(self):
        return feedback.monoidal.Wire.to_tree(self) | {
            "factors": [typ.to_tree() for typ in self.factors]}

    @classmethod
    def from_tree(cls, tree):
        return cls(*map(from_tree, tree["factors"]),
                   time_step=tree.get("time_step", 0))


class Unitype(closed.copydiscard.Unitype, Exp):
    """
    The unitype with a time step: delayed, it is the delay of its own
    exponential, which is not its own.

    Parameters:
        time_step : The number of times the unitype has been delayed.

    Example
    -------
    >>> U = Ty(Unitype())
    >>> assert U == U >> U
    >>> assert U.delay() == (U >> U).delay() != U.delay() >> U.delay()
    """
    serialised_attrs = ("time_step", )

    def __init__(self, time_step: int = 0):
        monoidal.Wire.__init__(self, "U")
        self.time_step = time_step
        self.base = self.exponent = Ty(Unitype() if time_step else self)

    def __eq__(self, other):
        return isinstance(other, Exp)\
            and self.time_step == other.time_step\
            and (isinstance(other, Unitype) or (
                other.base, other.exponent) == (self.base, self.exponent))

    def __hash__(self):
        return hash(Exp(
            self.base,  # ty: ignore[invalid-argument-type]
            self.exponent, time_step=self.time_step))

    def __str__(self):
        return "U" + str_delayed(self.time_step)

    @property
    def drawing_name(self) -> str:
        return str(self)

    def __repr__(self):
        return f"{factory_name(type(self))}("\
            f"{self.repr_time_step().removeprefix(', ')})"

    def to_tree(self):
        return {"factory": factory_name(type(self)),
                "time_step": self.time_step}

    @classmethod
    def from_tree(cls, tree):
        return cls(tree.get("time_step", 0))


@category
class Diagram(
        closed.copydiscard.Diagram, copydiscard.Diagram, symmetric.Diagram):
    """
    A closed feedback diagram is a closed diagram and a copy-discard feedback
    diagram.
    """
    Trace: ClassVar[type["feedback.monoidal.Trace"]]
    ob = Ty

    def to_drawing(self):
        return monoidal.Diagram.to_drawing(self, functor=Functor)


@Diagram.extend
class Box(closed.copydiscard.Box, copydiscard.Box, symmetric.Box, Diagram):
    """ A closed feedback box is a closed and a copy-discard feedback box. """
    serialised_attrs = copydiscard.Box.serialised_attrs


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
    >>> assert ev.dom == (X << Y).delay() @ Y.delay() and ev.cod == X.d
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
        return super().__str__() + str_delayed(self.time_step)


@Diagram.extend
class Eval(Timed, closed.copydiscard.Eval):
    """
    The evaluation of an exponential type, with a time step.

    >>> X, Y = map(Ty, "XY")
    >>> print(Eval(X << Y, left=False).delay())
    Eval(Y >> X, left=False).d
    """
    serialised_attrs = (
        closed.copydiscard.Eval.serialised_attrs + ("time_step", ))


@Diagram.extend
class Curry(Timed, closed.copydiscard.Curry):
    """ The currying of a closed feedback diagram, with a time step. """
    serialised_attrs = (
        closed.copydiscard.Curry.serialised_attrs + ("time_step", ))


@Diagram.extend
class Pack(Timed, closed.copydiscard.Pack):
    """
    The packing of a product type, with a time step.

    >>> X, Y = map(Ty, "XY")
    >>> assert Pack(X * Y).delay().dagger() == Unpack(X * Y, time_step=1)
    """
    serialised_attrs = (
        closed.copydiscard.Pack.serialised_attrs + ("time_step", ))

    def __init__(self, typ: Ty, time_step: int = 0):
        Timed.__init__(self, typ, time_step=time_step)
        self.deterministic = self.affine = True

    def __getnewargs__(self):
        """ The product type at time step zero, which a delay reads. """
        return (getattr(self, self.side).delay(-self.time_step), )

    def dagger(self):
        return self.ar.Unpack(*self.__getnewargs__(), time_step=self.time_step)

    __str__ = closed.copydiscard.Box.__str__


@Diagram.extend
class Unpack(Timed, closed.copydiscard.Unpack):
    """ The unpacking of a product type, with a time step. """
    serialised_attrs = (
        closed.copydiscard.Unpack.serialised_attrs + ("time_step", ))
    __init__ = Pack.__init__

    def dagger(self):
        return self.ar.Pack(*self.__getnewargs__(), time_step=self.time_step)

    __getnewargs__, __str__ = Pack.__getnewargs__, Pack.__str__


Diagram.Cofunction.register(Diagram.Permutation)


@Diagram.extend
class Functor(  # ty: ignore[inconsistent-mro]
        closed.copydiscard.Functor, copydiscard.Functor, symmetric.Functor):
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


@Diagram.extend
class Feedback:
    """
    A feedback is linear when its argument is.

    Example
    -------
    >>> X, Y = map(Ty, "XY")
    >>> f = Box("f", X @ Y.delay(), X @ Y)
    >>> assert issubclass(Diagram.Feedback, Feedback)
    >>> assert f.feedback().is_linear
    """
    is_linear = property(lambda self: self.arg.is_linear)


@Diagram.extend
class Feedforward:
    """
    A feedforward is linear when its argument is.

    Example
    -------
    >>> assert issubclass(Diagram.Feedforward, Feedforward)
    >>> assert Diagram.Feedforward.is_linear is Feedback.is_linear
    """
    is_linear = Feedback.is_linear


Map = combinatorial.Map[Diagram]
Hypergraph = cospan.hypergraph.Hypergraph[Diagram]
Ty.Under = Ty.Over = staticmethod(Exp)
Ty.Constant.functor = Ty.Variable.functor = Ty.Application.functor\
    = Ty.Lambda.functor = Ty.Kappa.functor = Ty.Tuple.functor\
    = Ty.Let.functor = Diagram.Functor.id(Diagram)

Id = Diagram.id

Bubble = Box.from_args

export(__name__)
