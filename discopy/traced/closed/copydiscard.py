# -*- coding: utf-8 -*-

"""
The free traced closed copy-discard category, the closed copy-discard
feedback diagrams of :mod:`~discopy.feedback.closed.copydiscard` whose delay
is the identity: an exponential and a product are their own delay.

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
    Eval
    Curry
    Pack
    Unpack
    Swap
    Copy
    Discard
    Trace
    Sum
    Functor

Example
-------
>>> X, Y = map(Ty, "XY")
>>> assert (X * Y).delay() == X * Y and (X << Y).delay() == X << Y
>>> assert Pack(X * Y).delay() == Pack(X * Y)
"""

from __future__ import annotations

from discopy import combinatorial, feedback, monoidal
from discopy import cospan
from discopy.cat import category
# pylint: disable-next=unused-import
from discopy.closed.copydiscard import Equation  # noqa: F401
from discopy.traced import copydiscard
from discopy.traced.closed import symmetric
from discopy.utils import export


class Wire(feedback.closed.copydiscard.Wire, symmetric.Wire):
    """
    A traced closed copy-discard object, its own delay.

    Example
    -------
    >>> x = Wire("x")
    >>> assert x.delay() == x
    """


@category
class Ty(feedback.closed.copydiscard.Ty, copydiscard.Ty, symmetric.Ty):
    """
    A traced closed copy-discard type, its own delay.

    Example
    -------
    >>> x = Ty("x")
    >>> assert x.delay() == x
    """
    Atom = Wire


class Exp(Wire, feedback.closed.copydiscard.Exp, symmetric.Exp):
    """
    An exponential object, its own delay.

    Example
    -------
    >>> x = (Ty("x") >> Ty("y")).inside[0]
    >>> assert isinstance(x, Exp) and x.delay() == x
    """


@Ty.extend
class Product(feedback.closed.copydiscard.Product, Wire):
    """
    The product of a tuple of types, its own delay.

    Example
    -------
    >>> x = Product(Ty("x"), Ty("y"))
    >>> assert x.delay() == x
    """


class Unitype(feedback.closed.copydiscard.Unitype, Exp):
    """
    The unitype, its own exponential and its own delay.

    >>> U = Ty(Unitype())
    >>> assert U == U >> U and U.delay() == U
    """
    def __init__(self, time_step: int = 0):
        monoidal.Wire.__init__(self, "U")
        self.time_step = time_step
        self.base = self.exponent = Ty(self)


@category
# pylint: disable-next=inconsistent-mro  # astroid's, not Python's
class Diagram(feedback.closed.copydiscard.Diagram, copydiscard.Diagram,
              symmetric.Diagram):
    """
    A traced closed copy-discard diagram is a closed copy-discard feedback
    diagram and a copy-discard traced diagram.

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


@Diagram.extend
class Box(feedback.closed.copydiscard.Box, copydiscard.Box, symmetric.Box,
          Diagram):
    """
    A traced closed copy-discard box, its own delay.

    Example
    -------
    >>> f = Box("f", Ty("x"), Ty("y"))
    >>> assert f.delay() == f
    """


class Untimed:
    """
    A closed copy-discard box of :mod:`~discopy.feedback.closed.copydiscard`
    built from arguments, its own delay.

    >>> X, Y = map(Ty, "XY")
    >>> assert Eval(X << Y).delay() == Eval(X << Y)
    """
    # pylint: disable-next=unused-argument  # every delay is the identity
    def delay(self, n_steps=1):
        """ A box built from arguments, its own delay. """
        return self


@Diagram.extend
class Eval(Untimed, feedback.closed.copydiscard.Eval, Box):
    """
    The evaluation of an exponential type, its own delay.

    Example
    -------
    >>> f = Eval(Ty("x") >> Ty("y"))
    >>> assert f.delay() == f
    """


@Diagram.extend
class Curry(Untimed, feedback.closed.copydiscard.Curry, Box):
    """
    The currying of a diagram, its own delay.

    Example
    -------
    >>> f = Curry(Box("f", Ty("x") @ Ty("y"), Ty("x")))
    >>> assert f.delay() == f
    """


@Diagram.extend
class Pack(Untimed, feedback.closed.copydiscard.Pack, Box):
    """
    The packing of a product type, its own delay.

    Example
    -------
    >>> f = Pack(Ty("x") * Ty("y"))
    >>> assert f.delay() == f
    """


@Diagram.extend
class Unpack(Untimed, feedback.closed.copydiscard.Unpack, Box):
    """
    The unpacking of a product type, its own delay.

    Example
    -------
    >>> f = Unpack(Ty("x") * Ty("y"))
    >>> assert f.delay() == f
    """


Map = combinatorial.Map[Diagram]
Hypergraph = cospan.hypergraph.Hypergraph[Diagram]
Ty.Under = Ty.Over = staticmethod(Exp)
Ty.Constant.functor = Ty.Variable.functor = Ty.Application.functor\
    = Ty.Lambda.functor = Ty.Kappa.functor = Ty.Tuple.functor\
    = Ty.Let.functor = Diagram.Functor.id(Diagram)

Id = Diagram.id

Bubble = Box.from_args

export(__name__)
