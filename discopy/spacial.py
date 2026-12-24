# -*- coding: utf-8 -*-

"""
The free spacial category, i.e. planar diagrams where scalars slide.

A monoidal category is spacial when a scalar ``s : Ty() -> Ty()`` slides
past every morphism, ``s @ f == f @ s``, see :cite:t:`Selinger10`. Since a
scalar can cross any wire, a component of a diagram that touches nothing
else lies in no face in particular: the map of a spacial diagram is the
diagram up to the axioms, see :class:`~discopy.combinatorial.Map`, so that
rewriting
it with :meth:`~discopy.combinatorial.Map.rewrite` is sound whether or not it
is
connected. Over :mod:`~discopy.monoidal`, a host must be connected.

Summary
-------

.. autosummary::
    :template: class.rst
    :nosignatures:
    :toctree:

    Ty
    Nat
    Diagram
    Box
    Sum
    Functor
    TermBase
    Variable
    Constant
    Application
    Kappa
    Let
    Equation
"""

from __future__ import annotations

from discopy import monoidal, combinatorial, messages
from discopy import cospan
from discopy.abc import SpacialCategory
from discopy.cat import category, kappa_calculus
from discopy.utils import export


@category
class Diagram(monoidal.Diagram, SpacialCategory):
    """
    A spacial diagram is a monoidal diagram whose scalars slide.

    Parameters:
        inside(Layer) : The layers inside the diagram.
        dom (monoidal.Ty) : The domain of the diagram, i.e. its input.
        cod (monoidal.Ty) : The codomain of the diagram, i.e. its output.

    Example
    -------
    A scalar slides on the map of a diagram, not on the nose, see
    :meth:`~discopy.abc.SpacialCategory.scalar_sliding`.

    >>> x = Ty("x")
    >>> f, s = Box("f", x, x), Box("s", Ty(), Ty())
    >>> assert s @ f != f @ s
    >>> assert len(list((f @ s).to_map().match((s @ f).to_map()))) == 1

    A scalar inside a circle is a scalar beside it, so that removing the circle
    leaves the scalar.

    >>> cap, cup = Box("cap", Ty(), x @ x), Box("cup", x @ x, Ty())
    >>> circle = (cap >> cup).to_map(), Id().to_map()
    >>> rewrite, = (cap >> x @ s @ x >> cup).to_map().rewrite(circle)
    >>> print(rewrite.to_diagram())
    s
    """
    scalar_sliding = SpacialCategory.scalar_sliding.failing(
        messages.FREE_SCALAR)


@Diagram.extend
class Equation(monoidal.Equation):
    """ The :class:`monoidal.Equation` of spacial diagrams. """


Map = combinatorial.Map[Diagram]
Hypergraph = cospan.hypergraph.Hypergraph[Diagram]
Id = Diagram.id

TermBase = kappa_calculus(Diagram)
Term = TermBase.Variable | TermBase.Constant | TermBase.Application\
    | TermBase.Kappa | TermBase.Let


Bubble = Diagram.Box.from_args

export(__name__)
