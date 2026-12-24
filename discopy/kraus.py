# -*- coding: utf-8 -*-

"""
Kraus representatives are diagonal :mod:`~discopy.lens` objects and lenses
whose backward leg is the dagger of the forward leg after a swap. No dual
is needed to form the pair. Residual sliding is an equation of the ambient
lenses: moving a map on just one leg need not preserve the pairing.

The pair of pants multiplies two copies of a doubled object by contracting
the middle wires. It lives in the compact base and need not commute, so it
does not supply spiders on Kraus maps.

.. autosummary::
    :template: class.rst
    :nosignatures:
    :toctree:

    Ty
    Symmetric
    Traced
    Compact
"""

import numpy as np

from discopy import compact, lens, messages
from discopy.feedback import symmetric as traced
from discopy.matrix import Array
from discopy.utils import AxiomError, classproperty


class Ty(lens.Compact.Ty):
    """
    A diagonal pair, with the same object on both legs.

    >>> from discopy.symmetric import Ty as T
    >>> X = Ty(T("x"))
    >>> assert (X @ X).negative == T("x", "x")
    """
    natural = lens.Ty.natural

    def __init__(self, positive=None, negative=None):
        super().__init__(positive, positive if negative is None else negative)
        if self.positive != self.negative:
            raise AxiomError("Expected a diagonal pair.")

    @classmethod
    def strategy(cls, *, dom=None, cod=None):
        # pylint: disable=unused-argument  # the monoid has one object
        return cls.natural.strategy().map(cls)

    @classmethod
    def generator_strategy(cls, *, dom=None, cod=None):
        return cls.natural.generator_strategy(dom=dom, cod=cod).map(cls)


class Symmetric(lens.Symmetric):
    """
    A forward map `A -> B @ E` with residual `E` in a dagger symmetric
    category. Composition and tensor are those of lenses. The designated
    maps must admit a monoidal dagger taking swaps to inverse swaps.
    For float and complex arrays, the backward leg need only be close to
    the swapped dagger, which is always the leg stored.

    >>> from discopy.symmetric import Ty as T, Box, Diagram
    >>> A, B, E = map(T, "ABE")
    >>> f = Box("f", A, B @ E)
    >>> k = Symmetric(Ty(A), Ty(B), f, residual=E)
    >>> assert k.backward == Diagram.swap(E, B) >> f.dagger()
    >>> assert Symmetric.lift(f).cod == Ty(B @ E)
    """
    ob = classproperty(lambda cls: Ty[cls.category.ob])

    def __init__(self, dom, cod, forward, backward=None, residual=None):
        if residual is None:
            residual = self.category.ob()
        paired = self.category.swap(residual, cod.positive) >> forward.dagger()
        if backward is not None:
            if isinstance(paired, Array) and np.issubdtype(
                    paired.dtype, np.inexact):
                tol = max(1e-8, np.finfo(paired.dtype).resolution)
                matches = paired.is_close(backward, rtol=tol, atol=tol)
            else:
                matches = self.category.Equation(backward, paired)
            if not matches:
                raise AxiomError(
                    "Expected the swapped dagger as backward leg.")
        super().__init__(dom, cod, forward, paired, residual)

    @classmethod
    def lift(cls, forward, backward=None):
        return cls(cls.ob(forward.dom), cls.ob(forward.cod), forward, backward)

    @classmethod
    def strategy(cls, *, dom=None, cod=None, **params):
        from hypothesis import strategies as st

        @st.composite
        def maps(draw):
            A = draw(cls.ob.strategy()) if dom is None else dom
            B = draw(cls.ob.strategy()) if cod is None else cod
            E = draw(cls.category.ob.strategy())
            f = draw(cls.category.strategy(
                dom=A.positive, cod=B.positive @ E, **params))
            return cls(A, B, f, residual=E)

        return maps()


class Traced(Symmetric, lens.Traced):
    """
    Trace the same wires on each leg when the dagger preserves trace.

    >>> X = Traced.ob(traced.Ty("x"))
    >>> assert Traced.Equation(Traced.swap(X, X).trace(), Traced.id(X))
    """
    category = traced.Diagram


class Compact(Traced, lens.Compact):
    """
    Diagonal compact lenses when the dagger takes cups to caps.

    >>> X = Compact.Ty(compact.Ty("x"))
    >>> assert Compact.snaking(X)
    """
    braid_unitarity, cup_dagger = (
        law.inapplicable(messages.NO_DESIGNATED_DAGGER) for law in (
            lens.Compact.braid_unitarity, lens.Compact.cup_dagger))
    category = compact.Diagram
    Ty = classproperty(lambda cls: cls.ob)
