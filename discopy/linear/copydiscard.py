# -*- coding: utf-8 -*-

"""
The free copy-discard category with a bang, i.e. a copy-discard category whose
banged objects contract and weaken by their copy and discard: the
:class:`Contraction` of ``!x`` is ``Copy(!x)`` and its :class:`Weakening` is
``Discard(!x)``, so the comonoid that linear logic puts on a banged object
is the one every object of a copy-discard category already has.

There is no default bang. The identity is a linear exponential comonad only
in the cartesian case, where every morphism is deterministic, i.e. commutes
with the copies, as the morphisms of a bang do: in a copy-discard category with
proper stochastic morphisms, ``!f = f`` would make every ``f`` copyable.
A bang of a semantic category is a choice of its own, e.g. that of a
representable Markov category :cite:p:`FritzEtAl23`, whose distribution
functor is right adjoint to the inclusion of the deterministic morphisms by
a symmetric monoidal adjunction (their Proposition 3.15), or the Fock
space of
:mod:`~discopy.photonic`, see the notebook
:doc:`/notebooks/photonic/linear_logic`;
neither is built here.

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
    Cofunction
    Copy
    Discard
    Permutation
    Swap
    Sum
    Bang
    Structural
    Dereliction
    Digging
    Exchange
    Laxator
    Functor

Example
-------
>>> X, Y = map(Ty, "XY")
>>> f = Box("f", X, Y)
>>> assert Diagram.contraction(Y) == Copy(Y.bang())
>>> assert Diagram.weakening(Y) == Discard(Y.bang())
>>> twice = f.bang() >> Diagram.contraction(Y)\\
...     >> Dereliction(Y) @ Dereliction(Y)
>>> assert twice.dom == X.bang() and twice.cod == Y @ Y
"""

from __future__ import annotations

from discopy import copydiscard
from discopy.cat import category
from discopy.linear import symmetric as swaps
from discopy.utils import export


class Layer(copydiscard.Layer, swaps.Layer):
    """ A copy-discard linear layer, with permutations as plumbing. """


@category
class Diagram(copydiscard.Diagram, swaps.Diagram):
    """
    A copy-discard linear diagram is a copy-discard diagram and a symmetric
    linear diagram, whose :meth:`contraction` and :meth:`weakening` are the
    copy and the discard of a banged object.

    Parameters:
        inside(Layer) : The layers inside the diagram.
        dom (Ty) : The domain of the diagram, i.e. its input.
        cod (Ty) : The codomain of the diagram, i.e. its output.
    """
    Layer = Layer
    TermBase = swaps.Diagram.TermBase

    @classmethod
    def contraction(cls, x: copydiscard.Ty) -> Diagram:
        """
        The contraction ``!x -> !x @ !x`` is the copy of ``!x``.

        Parameters:
            x : The type whose bang is contracted.
        """
        return cls.copy(x.bang())

    @classmethod
    def weakening(cls, x: copydiscard.Ty) -> Diagram:
        """
        The weakening ``!x -> 1`` is the discard of ``!x``.

        Parameters:
            x : The type whose bang is weakened.
        """
        return cls.discard(x.bang())


Diagram.Cofunction.register(Diagram.Permutation)

Diagram.ob.TermBase = Diagram.TermBase
Id = Diagram.id

Bubble = Diagram.Box.from_args

export(__name__)
