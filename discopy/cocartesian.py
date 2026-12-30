"""
The free `cocartesian category
<https://ncatlab.org/nlab/show/cocartesian+monoidal+category>`_ extends
:mod:`~discopy.comarkov` by making merging natural too. It is dual to
:mod:`~discopy.cartesian`.

>>> from discopy.cocartesian import Ty, Box, Merge, Noise, Equation
>>> X, Y = map(Ty, "XY")
>>> f = Box("f", X, Y)
>>> assert Equation(Merge(X) >> f, f @ f >> Merge(Y))
>>> assert Equation(Noise(X) >> f, Noise(Y))

.. autosummary::
    :template: class.rst
    :nosignatures:
    :toctree:

    Ty
    Diagram
    Box
    Merge
    Noise
    Function
    Functor
    Equation
"""

from __future__ import annotations

from discopy import combinatorial, comarkov
from discopy import cospan
from discopy.abc import CocartesianCategory
from discopy.cartesian import _normal_form
from discopy.cat import category, kappa_calculus, termwise
from discopy.comarkov import Layer  # noqa: F401  pylint: disable=unused-import
from discopy.utils import export


@category
class Diagram(comarkov.Diagram, CocartesianCategory):
    """
    A comarkov diagram in which every box preserves merging and noise.

    >>> X = Ty("X")
    >>> f = Box("f", X, X)
    >>> assert Diagram.merge_naturality(f) and Diagram.noise_naturality(f)
    """
    @classmethod
    def Equation(cls, *terms, **params):
        """
        Compare laws in the free cocartesian category.

        >>> assert Diagram.Equation(Id(), Id())
        """
        return Equation(*terms, **params)

    def normal_form(self, normalize=None, **params):
        """
        Keep only boxes reached from the inputs and share equal boxes
        feeding the same ordered wires. An explicit rewrite uses the
        inherited planar normal form instead.

        >>> X = Ty("X")
        >>> f = Box("f", X, X)
        >>> assert (f @ f >> Merge(X)).normal_form() == Merge(X) >> f
        """
        if normalize is not None or params:
            return super().normal_form(normalize, **params)
        return _normal_form(self.to_hypergraph(), dual=True).to_diagram()


@Diagram.extend
class Functor(comarkov.Functor):
    """
    A functor preserving finite coproducts.

    >>> X = Ty("X")
    >>> assert Functor({X: X})(Merge(X)) == Merge(X)
    """
    dom = cod = Diagram
    requires = CocartesianCategory


class Equation(comarkov.Equation):
    """
    Compare normal hypergraphs, leaving ``==`` as equality of layers.

    >>> X = Ty("X")
    >>> assert Equation(Box("s", Ty(), X), Noise(X))
    """
    up_to = staticmethod(termwise(
        lambda d: _normal_form(d.to_hypergraph(), dual=True)))


Diagram.Function.register(Diagram.Permutation)

Map = combinatorial.Map[Diagram]
Hypergraph = cospan.hypergraph.Hypergraph[Diagram]
Id = Diagram.id
TermBase = kappa_calculus(Diagram)
Term = TermBase.Variable | TermBase.Constant | TermBase.Application\
    | TermBase.Kappa | TermBase.Let
Bubble = Diagram.Box.from_args

export(__name__)
