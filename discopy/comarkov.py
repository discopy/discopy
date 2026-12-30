"""
The free comarkov category, dual to :mod:`~discopy.markov`. It extends
:mod:`~discopy.mergenoise` by making noise natural: a box fed only noise
produces noise. Merging need not be natural.

>>> X, Y = map(Ty, "XY")
>>> f = Box("f", X, Y)
>>> assert Equation(Noise(X) >> f, Noise(Y))
>>> assert not Equation(Merge(X) >> f, f @ f >> Merge(Y))

.. autosummary::
    :template: class.rst
    :nosignatures:
    :toctree:

    Ty
    Nat
    Layer
    Diagram
    Box
    Function
    Swap
    Permutation
    Merge
    Noise
    Functor
    Equation
    TermBase
    Variable
    Constant
    Application
    Kappa
    Let
"""

from __future__ import annotations

from typing import Self

from discopy import combinatorial, mergenoise, monoidal
from discopy import cospan
from discopy.cartesian import _normal_form
from discopy.cat import category, kappa_calculus, termwise
from discopy.mergenoise import (  # noqa: F401  pylint: disable=unused-import
    Layer, Wire)
from discopy.testable import Equation as AbstractEquation, Hom, Obj, axiom
from discopy.utils import export


@category
class Diagram(mergenoise.Diagram):
    """
    A merge-noise diagram in which every box preserves noise.

    >>> X = Ty("X")
    >>> assert Diagram.noise_naturality(Box("f", X, X))
    """
    @axiom
    def noise_naturality[A: Obj[monoidal.Ty], B: Obj[monoidal.Ty]](
            cls, f: Hom[Self, A, B]) -> AbstractEquation:
        """ Feeding noise to a box gives noise. """
        return cls.Equation(cls.noise(f.dom) >> f, cls.noise(f.cod))


@Diagram.extend
class Equation(mergenoise.Equation):
    """
    Compare the hypergraphs reachable from the inputs, without sharing
    equal boxes. Equality with ``==`` still compares layers.

    >>> X = Ty("X")
    >>> assert Equation(Box("s", Ty(), X), Noise(X))
    """
    up_to = staticmethod(termwise(lambda d: _normal_form(
        d.to_hypergraph(), dual=True, share=False)))


Diagram.Function.register(Diagram.Permutation)

Map = combinatorial.Map[Diagram]
Hypergraph = cospan.hypergraph.Hypergraph[Diagram]
Id = Diagram.id
TermBase = kappa_calculus(Diagram)
Term = TermBase.Variable | TermBase.Constant | TermBase.Application\
    | TermBase.Kappa | TermBase.Let
Bubble = Diagram.Box.from_args

export(__name__)
