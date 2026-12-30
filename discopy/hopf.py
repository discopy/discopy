# -*- coding: utf-8 -*-

"""
The ribbon category of representations of a finite-dimensional `Hopf algebra
<https://ncatlab.org/nlab/show/Hopf+algebra>`_.

Summary
-------

.. autosummary::
    :template: class.rst
    :nosignatures:
    :toctree:

    Algebra
    GroupAlgebra
    Double
    Representation
    Intertwiner
    Functor

A finite-dimensional quasitriangular Hopf algebra :math:`H` has a category of
representations :math:`\\mathrm{Rep}(H)` which is a ribbon category: the
braiding is the universal R-matrix, cups and caps come from the antipode, and
the twist is the trace of the braid. Both :class:`Representation` and
:class:`Intertwiner` are class generic over the choice of Hopf algebra:
``Representation[H]`` and ``Intertwiner[H]`` are the objects and morphisms of
:math:`\\mathrm{Rep}(H)` — an intertwiner holds the :class:`.tensor.Diagram`
of a linear map between the underlying spaces of two modules, and the ribbon
structure lives in the classmethods :meth:`Intertwiner.braid`,
:meth:`Intertwiner.twist`, ``cups`` and ``caps``. A quantum topological
invariant of tangles is then a ribbon :class:`Functor` from the free
:mod:`.ribbon` category into ``Intertwiner[H]``, evaluated as concrete
tensors (see :mod:`.tensor`).

The structural generators of a :class:`Algebra` (and of a
:class:`Representation`) are stored as :class:`.tensor.Diagram`\\ s, so that
composing them, e.g. ``H.comult >> H.mult``, builds a fine-grained network; the
network is only contracted (a single ``einsum``) when a morphism is evaluated —
by the axiom checks, or by the ribbon :class:`Functor` on a knot.

Link invariants
---------------
The Drinfeld double of the group algebra of :math:`\\mathbb{Z}/2` gives a
non-trivial link invariant: it separates the Hopf link from the two-component
unlink.

>>> from discopy.group import Cyclic
>>> import numpy as np
>>> from discopy import ribbon
>>> H = Double(GroupAlgebra(Cyclic[2]))
>>> assert H.is_valid() and H.dim == 4
>>> e = Representation[H].anyon(0, -1)
>>> m = Representation[H].anyon(1, 1)
>>> V = Representation[H].direct_sum([e, m])
>>> x = ribbon.Ty("x")
>>> F = Functor(ob_map={x: V}, ar_map={}, cod=Intertwiner[H])
>>> braid = ribbon.Braid(x, x)
>>> hopf_link = (braid >> braid).trace(n=2)
>>> unlink = (ribbon.Cap(x, x.r) >> ribbon.Cup(x, x.r)) @ (
...     ribbon.Cap(x, x.r) >> ribbon.Cup(x, x.r))

The functor gives the tensor network of each knot; contract it with ``.eval``:

>>> hopf = complex(F(hopf_link).eval(dtype=complex))
>>> split = complex(F(unlink).eval(dtype=complex))
>>> assert not np.isclose(hopf, split)
>>> assert np.isclose(hopf, 0) and np.isclose(split, 4)
"""

from __future__ import annotations

from functools import cached_property

import numpy as np

from discopy import monoidal, ribbon, tensor, hypergraph, messages
from discopy.tensor import Dim, Box, Id
from discopy.abc import RibbonCategory
from discopy.group import FiniteGroup, Action
from discopy.testable import TestableGeneric
from discopy.utils import (
    assert_isinstance, assert_iscomposable, classproperty, category,
    factory_name, from_tree, get_origin, product, unbiased)

Diagram = tensor.Diagram


class Algebra:
    """
    A finite-dimensional Hopf algebra whose structural generators are
    :class:`.tensor.Diagram`\\ s over one object ``ty``:

    ==============  ==============================
    ``unit``        :math:`1 \\to H` (:math:`\\eta`)
    ``counit``      :math:`H \\to 1` (:math:`\\epsilon`)
    ``mult``        :math:`H \\otimes H \\to H` (:math:`\\nabla`)
    ``comult``      :math:`H \\to H \\otimes H` (:math:`\\Delta`)
    ``antipode``    :math:`H \\to H` (:math:`S`)
    ``R``           :math:`1 \\to H \\otimes H` (optional, the R-matrix)
    ==============  ==============================

    An axiom is a diagram equation, checked by evaluating both sides (see
    :meth:`is_valid`). Build one from concrete structure arrays with
    :meth:`from_arrays`, or compose generators to derive new algebras (see
    :class:`Double`).

    Parameters:
        unit, counit, mult, comult, antipode : The generators as diagrams.
        R : The R-matrix generator (optional).

    An axiom of a Hopf algebra is an equation of diagrams, checked by
    contracting both sides, e.g. :meth:`is_associative`, :meth:`is_bialgebra`
    and :meth:`has_antipode`, which :meth:`is_valid` puts together.

    >>> from discopy.group import Cyclic
    >>> assert GroupAlgebra(Cyclic[2]).is_valid()
    """
    def __init__(self, unit, counit, mult, comult, antipode, R=None):
        self.unit, self.counit = unit, counit
        self.mult, self.comult, self.antipode = mult, comult, antipode
        self.R = R
        self.ty = mult.cod
        self.dim = product(self.ty.inside)

    @property
    def generators(self):
        """ The tuple of structural generators, in constructor order. """
        return (self.unit, self.counit, self.mult, self.comult,
                self.antipode, self.R)

    @cached_property
    def antipode_inv(self):
        """
        The inverse of the antipode, computed by inverting its matrix on
        first access — raising :class:`ValueError` if the antipode is not
        invertible.
        """
        array = self.antipode.eval(dtype=complex).array.reshape(
            self.dim, self.dim)
        if np.isclose(np.linalg.det(array), 0):
            raise ValueError("the antipode is not invertible")
        return Box[complex](
            "S⁻¹", self.ty, self.ty,
            np.linalg.inv(array).reshape(-1).tolist())

    @cached_property
    def arrays(self):
        """
        The structure constants of the generators, inverse to
        :meth:`from_arrays`: ``unit`` and ``counit`` of shape ``(dim, )``,
        ``mult`` and ``comult`` of shape ``(dim, dim, dim)``, ``antipode``
        and ``R`` of shape ``(dim, dim)``. Each generator — a composite
        network for a :class:`Double` — is contracted once on first access
        and reused by the elements below.
        """
        n = self.dim
        shapes = 2 * ((n, ), ) + 2 * ((n, n, n), ) + 2 * ((n, n), )
        return tuple(
            None if gen is None
            else gen.eval(dtype=complex).array.reshape(shape)
            for gen, shape in zip(self.generators, shapes))

    @cached_property
    def drinfeld_element(self):
        """
        The Drinfeld element :math:`u = \\nabla (S \\otimes 1) R_{21}` of a
        quasitriangular Hopf algebra, satisfying
        :math:`S^2(x) = u x u^{-1}` — computed as a single tensor on first
        access, a state :math:`1 \\to H`.
        """
        if self.R is None:
            raise ValueError(
                "the Drinfeld element needs a quasitriangular structure")
        _, _, mult, _, S, R = self.arrays
        return Box[complex]("u", Dim(1), self.ty,
                            np.einsum("ij,ja,aik->k", R, S, mult).tolist())

    @cached_property
    def pivotal_element(self):
        """
        The pivotal element as a state :math:`1 \\to H`: a grouplike
        :math:`g` conjugating the square of the antipode,
        :math:`S^2(x) = g x g^{-1}`, which makes the representation category
        pivotal. It is the ``unit`` whenever :math:`S^2 = 1`; otherwise it
        is found on first access by solving the linear system
        :math:`S^2(x) g = g x` for all basis :math:`x`, then reading the
        grouplikes off the solution space: since
        :math:`\\Delta(g) = g \\otimes g` implies
        :math:`(1 \\otimes \\varphi) \\Delta (g) = \\varphi(g) g`, they are
        among the eigenvectors of that operator for a fixed generic
        functional :math:`\\varphi`, exactly filtered — raising
        :class:`ValueError` when there is none. A pivot is not unique: an
        :meth:`is_ribbon` one is preferred (see :attr:`ribbon_element`).
        """
        n = self.dim
        _, counit, mult, comult, S, _ = self.arrays
        if np.allclose(S @ S, np.eye(n)):
            return self.unit
        system = np.einsum("xw,wgz->xzg", S @ S, mult).reshape(-1, n) \
            - np.einsum("gxz->xzg", mult).reshape(-1, n)
        _, values, vectors = np.linalg.svd(system, full_matrices=False)
        space = vectors[np.sum(values > 1e-7 * values[0]):].conj().T
        functional = np.exp(2j * np.pi * np.sqrt(2) * np.arange(n))
        operator = np.einsum("ipq,q->pi", comult, functional)
        projected = space.conj().T @ operator @ space
        candidates = [g / (counit @ g)
                      for g in (space @ np.linalg.eig(projected)[1]).T
                      if abs(counit @ g) > 1e-8]
        found = [g for g in candidates
                 if np.allclose(np.einsum("i,ipq->pq", g, comult),
                                np.outer(g, g), atol=1e-6)]
        if not found:
            raise ValueError("the square of the antipode is not inner "
                             "by a grouplike, there is no pivotal element")
        found.sort(key=lambda g: repr(np.round(g, 6).tolist()))
        states = [Box[complex]("g", Dim(1), self.ty, g.tolist())
                  for g in found]
        if self.R is not None and len(states) > 1:
            states.sort(key=lambda state: not self.is_ribbon(state))
        return states[0]

    def is_ribbon(self, pivot=None):
        """
        Whether the given ``pivot`` state — the :attr:`pivotal_element` by
        default — turns the Drinfeld element into a ribbon element: whether
        :math:`v = u g^{-1}` is central, fixed by the antipode and squares
        to :math:`u S(u)`. ``False`` without a quasitriangular structure.
        """
        if self.R is None:
            return False
        n = self.dim
        pivot = self.pivotal_element if pivot is None else pivot
        _, _, mult, _, S, _ = self.arrays
        u = self.drinfeld_element.eval(dtype=complex).array.reshape(n)
        g = pivot.eval(dtype=complex).array.reshape(n)
        v = np.einsum("i,j,ijk->k", u, S.T @ g, mult)
        return np.allclose(np.einsum("i,ijk->jk", v, mult),
                           np.einsum("i,jik->jk", v, mult), atol=1e-6) \
            and np.allclose(S.T @ v, v, atol=1e-6) \
            and np.allclose(
                np.einsum("i,j,ijk->k", v, v, mult),
                np.einsum("i,j,ijk->k", u, S.T @ u, mult), atol=1e-6)

    @cached_property
    def ribbon_element(self):
        """
        The ribbon element :math:`v = u g^{-1}` as a state
        :math:`1 \\to H`, for :math:`u` the Drinfeld element and :math:`g`
        the pivotal element: the invertible central element with
        :math:`v^2 = uS(u)`, :math:`S(v) = v` and :math:`\\epsilon(v) = 1`
        whose inverse acts as the twist, i.e. the trace of the braid,
        :math:`\\theta_V = \\rho_V(v^{-1})` — materialised as a single state
        box so that :meth:`Intertwiner.twist` is one state and one
        application of the action. The ribbon properties are checked by
        :meth:`is_ribbon` on first access, raising :class:`ValueError` when
        the algebra is not ribbon — e.g. the double of a Taft algebra of
        even dimension, by Kauffman and Radford's criterion.
        """
        if not self.is_ribbon():
            raise ValueError("this is not a ribbon Hopf algebra")
        n = self.dim
        _, _, mult, _, S, _ = self.arrays
        u = self.drinfeld_element.eval(dtype=complex).array.reshape(n)
        g = self.pivotal_element.eval(dtype=complex).array.reshape(n)
        v = np.einsum("i,j,ijk->k", u, S.T @ g, mult)
        return Box[complex]("v", Dim(1), self.ty, v.tolist())

    def __repr__(self):
        optional = "" if self.R is None else f", R={self.R!r}"
        return factory_name(type(self)) + (
            f"(unit={self.unit!r}, counit={self.counit!r}, "
            f"mult={self.mult!r}, comult={self.comult!r}, "
            f"antipode={self.antipode!r}{optional})")

    def __str__(self):
        return f"{type(self).__name__}({self.dim})"

    def __eq__(self, other):
        return isinstance(other, Algebra) \
            and self.generators == other.generators

    def __hash__(self):
        return hash(self.generators)

    def to_tree(self) -> dict:
        """
        Serialise an algebra by the trees of its generators.

        >>> from discopy.utils import dumps, loads
        >>> H = Algebra.sweedler()
        >>> assert loads(dumps(H)) == H
        """
        names = ("unit", "counit", "mult", "comult", "antipode", "R")
        return dict({"factory": factory_name(type(self))}, **{
            name: generator.to_tree()
            for name, generator in zip(names, self.generators)
            if generator is not None})

    @classmethod
    def from_tree(cls, tree: dict) -> Algebra:
        return cls(**{name: from_tree(generator)
                      for name, generator in tree.items()
                      if name != "factory"})

    @classmethod
    def from_arrays(cls, unit, counit, mult, comult, antipode, R=None):
        """
        Build a Hopf algebra from its structure arrays with respect to a basis
        :math:`e_0, \\dots, e_{n-1}`: ``mult[i, j, k]`` is the coefficient of
        :math:`e_k` in :math:`e_i e_j`, ``comult[i, p, q]`` of
        :math:`e_p \\otimes e_q` in :math:`\\Delta(e_i)`, ``antipode[i, j]`` of
        :math:`e_j` in :math:`S(e_i)`, and ``R[i, j]`` of :math:`e_i \\otimes
        e_j` in the R-matrix. Each is wrapped into a named
        :class:`.tensor.Box`.
        """
        ty = Dim(len(np.asarray(unit)))
        antipode = np.asarray(antipode, dtype=complex)

        def gen(name, dom, cod, data):
            array = np.asarray(data, dtype=complex).reshape(-1)
            return Box[complex](name, dom, cod, array.tolist())

        return cls(
            unit=gen("η", Dim(1), ty, unit),
            counit=gen("ε", ty, Dim(1), counit),
            mult=gen("∇", ty @ ty, ty, mult),
            comult=gen("Δ", ty, ty @ ty, comult),
            antipode=gen("S", ty, ty, antipode),
            R=None if R is None else gen("R", Dim(1), ty @ ty, R))

    def is_associative(self):
        """
        ``(mult @ ty) >> mult == (ty @ mult) >> mult``.

        >>> from discopy.group import Cyclic
        >>> from discopy.tensor import Equation
        >>> H = GroupAlgebra(Cyclic[2])
        >>> assert H.is_associative()
        >>> Equation(H.mult @ H.ty >> H.mult, H.ty @ H.mult >> H.mult).draw(
        ...     doctest="docs/_static/hopf/associativity.svg")

        .. image:: /_static/hopf/associativity.svg
            :align: center
        """
        ty = self.ty
        return (self.mult @ ty >> self.mult).eval(dtype=complex).is_close(
            (ty @ self.mult >> self.mult).eval(dtype=complex))

    def is_unital(self):
        """ The unit is a left and right identity for ``mult``. """
        ty = self.ty
        return all(
            lhs.eval(dtype=complex).is_close(rhs.eval(dtype=complex))
            for lhs, rhs in [
                (self.unit @ ty >> self.mult, Id(ty)),
                (ty @ self.unit >> self.mult, Id(ty))])

    def is_coassociative(self):
        """ ``comult >> (comult @ ty) == comult >> (ty @ comult)``. """
        ty = self.ty
        return (self.comult >> self.comult @ ty).eval(dtype=complex).is_close(
            (self.comult >> ty @ self.comult).eval(dtype=complex))

    def is_counital(self):
        """ The counit is a left and right identity for ``comult``. """
        ty = self.ty
        return all(
            lhs.eval(dtype=complex).is_close(rhs.eval(dtype=complex))
            for lhs, rhs in [
                (self.comult >> self.counit @ ty, Id(ty)),
                (self.comult >> ty @ self.counit, Id(ty))])

    def is_commutative(self):
        """ ``Swap >> mult == mult`` (a *property*, not an axiom). """
        ty = self.ty
        return (Diagram.swap(ty, ty) >> self.mult).eval(
            dtype=complex).is_close(self.mult.eval(dtype=complex))

    def is_cocommutative(self):
        """ ``comult >> Swap == comult`` (a *property*, not an axiom). """
        ty = self.ty
        return (self.comult >> Diagram.swap(ty, ty)).eval(
            dtype=complex).is_close(self.comult.eval(dtype=complex))

    def is_bialgebra(self):
        """
        ``comult`` and ``counit`` are algebra homomorphisms.

        >>> from discopy.group import Cyclic
        >>> from discopy.tensor import Diagram, Equation
        >>> H = GroupAlgebra(Cyclic[2])
        >>> ty = H.ty
        >>> lhs = H.mult >> H.comult
        >>> rhs = H.comult @ H.comult >> ty @ Diagram.swap(ty, ty) @ ty \\
        ...     >> H.mult @ H.mult
        >>> assert H.is_bialgebra()
        >>> Equation(lhs, rhs).draw(doctest="docs/_static/hopf/bialgebra.svg")

        .. image:: /_static/hopf/bialgebra.svg
            :align: center
        """
        ty = self.ty
        return all(
            lhs.eval(dtype=complex).is_close(rhs.eval(dtype=complex))
            for lhs, rhs in [
                (self.mult >> self.comult,
                 self.comult @ self.comult >> ty @ Diagram.swap(ty, ty) @ ty
                 >> self.mult @ self.mult),
                (self.mult >> self.counit, self.counit @ self.counit),
                (self.unit >> self.comult, self.unit @ self.unit),
                (self.unit >> self.counit, Id(Dim(1)))])

    def has_antipode(self):
        """
        ``comult >> (S @ ty) >> mult == counit >> unit ==
        comult >> (ty @ S) >> mult``.

        >>> from discopy.group import Cyclic
        >>> from discopy.tensor import Equation
        >>> H = GroupAlgebra(Cyclic[2])
        >>> left = H.comult >> H.antipode @ H.ty >> H.mult
        >>> right = H.comult >> H.ty @ H.antipode >> H.mult
        >>> assert H.has_antipode()
        >>> Equation(left, H.counit >> H.unit, right).draw(
        ...     doctest="docs/_static/hopf/antipode.svg")

        .. image:: /_static/hopf/antipode.svg
            :align: center
        """
        ty, unit = self.ty, self.counit >> self.unit
        return all(
            lhs.eval(dtype=complex).is_close(unit.eval(dtype=complex))
            for lhs in [
                self.comult >> self.antipode @ ty >> self.mult,
                self.comult >> ty @ self.antipode >> self.mult])

    def is_quasitriangular(self):
        """
        Whether ``R`` is a universal R-matrix: it intertwines ``comult`` with
        its opposite, :math:`R \\Delta = \\Delta^{op} R`, and satisfies the two
        hexagon equations :math:`(\\Delta \\otimes 1) R = R_{13} R_{23}` and
        :math:`(1 \\otimes \\Delta) R = R_{13} R_{12}`.
        """
        if self.R is None:
            return False
        ty, R, m, d = self.ty, self.R, self.mult, self.comult
        swap = Diagram.swap(ty, ty)
        return all(
            lhs.eval(dtype=complex).is_close(rhs.eval(dtype=complex))
            for lhs, rhs in [
                (R @ d >> ty @ swap @ ty >> m @ m,
                 (d >> swap) @ R >> ty @ swap @ ty >> m @ m),
                (R >> d @ ty,
                 R @ R >> ty @ swap @ ty >> ty @ ty @ m),
                (R >> ty @ d,
                 R @ R >> ty @ swap @ ty >> m @ ty @ ty >> ty @ swap)])

    def is_valid(self):
        """
        Whether the axioms of a Hopf algebra hold, and quasitriangularity
        whenever there is an R-matrix.
        """
        return self.is_associative() and self.is_unital() \
            and self.is_coassociative() and self.is_counital() \
            and self.is_bialgebra() and self.has_antipode() \
            and (self.R is None or self.is_quasitriangular())

    @classmethod
    def sweedler(cls):
        """
        Sweedler's four-dimensional Hopf algebra, the smallest one that is
        neither commutative nor cocommutative, with basis :math:`1, g, x, gx`
        (:math:`g^2 = 1`, :math:`x^2 = 0`, :math:`xg = -gx`) and
        :math:`S^2 \\neq \\mathrm{id}`.

        >>> H = Algebra.sweedler()
        >>> assert H.is_valid() and H.dim == 4
        >>> assert not H.is_commutative() and not H.is_cocommutative()
        """
        unit = np.array([1, 0, 0, 0])
        counit = np.array([1, 1, 0, 0])
        mult = np.zeros((4, 4, 4))
        for j in range(4):
            mult[0, j, j] = 1
        mult[1, 0, 1] = mult[1, 1, 0] = 1
        mult[1, 2, 3] = mult[1, 3, 2] = 1
        mult[2, 0, 2] = 1
        mult[2, 1, 3] = -1
        mult[3, 0, 3] = 1
        mult[3, 1, 2] = -1
        comult = np.zeros((4, 4, 4))
        comult[0, 0, 0] = 1
        comult[1, 1, 1] = 1
        comult[2, 2, 0] = comult[2, 1, 2] = 1
        comult[3, 3, 1] = comult[3, 0, 3] = 1
        antipode = np.zeros((4, 4))
        antipode[0, 0] = antipode[1, 1] = 1
        antipode[2, 3] = -1
        antipode[3, 2] = 1
        return cls.from_arrays(unit, counit, mult, comult, antipode)

    @classmethod
    def taft(cls, n):
        """
        The Taft algebra of dimension :math:`n^2`, generated by a grouplike
        :math:`g` — i.e. :math:`\\Delta(g) = g \\otimes g` — and a
        skew-primitive :math:`x` with
        :math:`\\Delta(x) = x \\otimes 1 + g \\otimes x`, with basis
        :math:`g^a x^b` for :math:`0 \\leq a, b < n` and relations
        :math:`g^n = 1`, :math:`x^n = 0` and :math:`xg = q\\,gx` for
        :math:`q` a primitive :math:`n`-th root of unity. The antipode is
        the anti-homomorphism with :math:`S(g) = g^{-1}` and
        :math:`S(x) = -g^{-1}x`, so :math:`S^2` is conjugation by
        :math:`g`: the generator is itself the :attr:`pivotal_element`, of
        order :math:`n`. Sweedler's algebra is the case :math:`n = 2` up to
        a change of basis; for :math:`n > 2` the structure constants are
        complex.

        >>> assert Algebra.taft(3).is_valid()
        """
        q = np.exp(2j * np.pi / n)
        N = n * n

        def idx(a, b):
            return (a % n) * n + b

        def qfactorial(k):
            result = 1
            for j in range(1, k + 1):
                result *= sum(q ** i for i in range(j))
            return result

        unit, counit = np.zeros(N), np.zeros(N)
        unit[idx(0, 0)] = 1
        for a in range(n):
            counit[idx(a, 0)] = 1
        mult = np.zeros((N, N, N), dtype=complex)
        for a in range(n):
            for b in range(n):
                for c in range(n):
                    for d in range(n - b):
                        mult[idx(a, b), idx(c, d), idx(a + c, b + d)] \
                            += q ** (b * c)
        comult = np.zeros((N, N, N), dtype=complex)
        for a in range(n):
            for b in range(n):
                for k in range(b + 1):
                    comult[idx(a, b), idx(a, b - k), idx(a + b - k, k)] += \
                        qfactorial(b) / (qfactorial(k) * qfactorial(b - k))
        antipode = np.zeros((N, N), dtype=complex)
        for a in range(n):
            for b in range(n):
                antipode[idx(a, b), idx(-a - b, b)] = \
                    (-1) ** b * q ** (-a * b - (b * (b - 1)) // 2 - b)
        return cls.from_arrays(unit, counit, mult, comult, antipode)


class GroupAlgebra(Algebra):
    """
    The group algebra :math:`k[G]` of a :class:`.group.FiniteGroup`, with
    basis the :meth:`.group.FiniteGroup.elements`: the product of two of
    them is their composition, :math:`e_g e_h = e_{h \\gg g}` i.e.
    :math:`h` first, so that a :class:`.group.Action` is a left module (see
    :meth:`Representation.permutation`). Each element is grouplike,
    :math:`\\Delta(e_g) = e_g \\otimes e_g`, the antipode is the inverse
    and the R-matrix is trivial, :math:`R = e_1 \\otimes e_1`.

    Parameters:
        group : The group.

    >>> from discopy.group import Symmetric
    >>> H = GroupAlgebra(Symmetric[3])
    >>> assert H.is_valid() and H.dim == 6 and not H.is_commutative()
    >>> H
    hopf.GroupAlgebra(group.Symmetric[3])
    """
    def __init__(self, group: type[FiniteGroup]):
        self.group, self.elements = group, tuple(group.elements())
        self.index = {g: i for i, g in enumerate(self.elements)}
        n = len(self.elements)
        unit, counit = np.zeros(n), np.ones(n)
        unit[self.index[group()]] = 1
        mult, comult = np.zeros((n, n, n)), np.zeros((n, n, n))
        antipode = np.zeros((n, n))
        for i, g in enumerate(self.elements):
            comult[i, i, i] = 1
            antipode[i, self.index[g.dagger()]] = 1
            mult[i, range(n), [self.index[h >> g] for h in self.elements]] = 1
        super().__init__(*Algebra.from_arrays(
            unit, counit, mult, comult, antipode, np.outer(unit, unit)
        ).generators)

    def __repr__(self):
        return factory_name(type(self)) + f"({factory_name(self.group)})"

    def to_tree(self) -> dict:
        """
        A group has no tree, so a group algebra is saved as the
        :class:`Algebra` of its generators, which it is equal to.

        >>> from discopy.utils import dumps, loads
        >>> from discopy.group import Cyclic
        >>> H = GroupAlgebra(Cyclic[2])
        >>> assert loads(dumps(H)) == H and type(loads(dumps(H))) is Algebra
        """
        return Algebra(*self.generators).to_tree()


class Double(Algebra):
    """
    The Drinfeld quantum double :math:`D(H) = H \\otimes H^*` of a
    :class:`Algebra` ``base`` (Def. 1.23 of *Hopf Algebras in Quantum
    Computation*), a quasitriangular Hopf algebra of dimension
    ``base.dim ** 2`` whose generators are **composites** of the base
    generators, their pivotal rotations ``.r`` (the :math:`H^*` structure:
    the transpose without conjugation, so complex structure constants
    dualise correctly, with a swap restoring the leg order on ``mult`` and
    ``comult``) and cups/caps — never materialised as big tensors.

    Parameters:
        base : The Hopf algebra to double.

    The coadjoint multiplication splits :math:`h` and :math:`\\phi'`
    each into three, pairs :math:`\\phi'_1` with :math:`S^{-1}(h_3)` and
    :math:`\\phi'_3` with :math:`h_1`, and multiplies
    :math:`\\phi \\phi'_2` in :math:`H^*` and :math:`h_2 h'` in
    :math:`H` — the ``order`` below routes the wires to
    :math:`\\phi'_1 h_3 \\phi'_3 h_1 \\phi \\phi'_2 h_2 h'`. The antipode
    is the anti-homomorphism :math:`(\\epsilon \\otimes S) \\circ
    ((S^{-1})^* \\otimes 1)` composed with that same multiplication.

    >>> from discopy.group import Cyclic
    >>> D = Double(GroupAlgebra(Cyclic[2]))
    >>> assert D.dim == 4 and D.is_valid()

    Its multiplication, the coadjoint product, drawn as a
    :class:`.tensor.Map`, the tensor network that gets contracted:

    >>> D.mult.to_map().draw(  # doctest: +EXTRA
    ...     doctest="docs/_static/hopf/double-mult.dot")

    .. graphviz:: /_static/hopf/double-mult.dot
        :align: center
    """
    def __init__(self, base):
        assert_isinstance(base, Algebra)
        self.base = base
        ty, Sinv = base.ty, base.antipode_inv
        swap = Diagram.swap(ty, ty)
        mstar, dstar = swap >> base.comult.r, base.mult.r >> swap

        unit = base.counit.r @ base.unit
        counit = base.unit.r @ base.counit
        comult = dstar @ base.comult \
            >> swap @ ty @ ty >> ty @ swap @ ty
        R = base.counit.r @ Diagram.caps(ty, ty) @ base.unit

        comult2 = base.comult >> base.comult @ ty
        cstar2 = dstar >> dstar @ ty
        split = Id(ty) @ comult2 @ cstar2 @ Id(ty)
        order = [4, 3, 6, 1, 0, 5, 2, 7]
        perm = [i for b in order
                for i in range(b * len(ty), b * len(ty) + len(ty))]
        route = Diagram.permutation(perm, split.cod)
        sinv = Id(ty) @ Sinv @ Id(ty ** 6)
        contract = Diagram.cups(ty, ty) @ Diagram.cups(ty, ty) \
            @ mstar @ base.mult
        mult = split >> route >> sinv >> contract

        prep = base.counit.r \
            @ (Sinv.r @ base.antipode) @ base.unit
        antipode = prep >> ty @ Diagram.swap(ty, ty) @ ty >> mult
        super().__init__(unit, counit, mult, comult, antipode, R=R)

    def __repr__(self):
        return factory_name(type(self)) + f"({self.base!r})"

    def to_tree(self) -> dict:
        """ Serialise a double by the tree of its base. """
        return {"factory": factory_name(type(self)),
                "base": self.base.to_tree()}

    @classmethod
    def from_tree(cls, tree: dict) -> Double:
        return cls(from_tree(tree["base"]))


class Representation[algebra](TestableGeneric, hypergraph.Dim):
    """
    A finite-dimensional (left) module over the class parameter ``algebra``:
    given a :class:`Algebra` ``H``, the class ``Representation[H]`` is
    the type of objects of :math:`\\mathrm{Rep}(H)`, the category
    :class:`Intertwiner`\\ ``[H]``, and ``algebra`` is accessible on both the
    class and its instances. A representation is a :class:`.tensor.Dim` —
    ``inside`` is the underlying vector space :math:`V` — carrying its
    ``action`` diagram :math:`H \\otimes V \\to V` (with ``V = action.cod``),
    which the ribbon classmethods of :class:`Intertwiner` read off.

    Parameters:
        dim : The underlying vector space :math:`V` as a single
            :class:`.tensor.Dim`, ``Dim(1)`` by default.
        action : The action diagram :math:`H \\otimes V \\to V`; when not
            given, the trivial action ``algebra.counit @ Id(dim)``.

    The product of representations (:meth:`tensor`) acts through the
    comultiplication and the adjoints :attr:`l`, :attr:`r` are the dual
    module with the action twisted by :math:`S^{-1}` and :math:`S`. Equality
    is that of the underlying :class:`.tensor.Dim`: two modules on the same
    space are distinguished by their ``action``, not by ``==``.

    A representation satisfies the two module axioms as diagram equations
    (:meth:`is_module`): the action is associative over ``mult`` and unital
    over ``unit``. Here is the associativity axiom
    ``(mult @ V) >> action == (H @ action) >> action`` for a direct sum of
    two anyon modules of :math:`D(\\mathbb{Z}/2)`, with the left-hand side
    drawn as the :class:`.tensor.Map` it contracts to:

    >>> from discopy.group import Cyclic
    >>> D = Double(GroupAlgebra(Cyclic[2]))
    >>> e = Representation[D].anyon(0, -1)
    >>> m = Representation[D].anyon(1, 1)
    >>> V = Representation[D].direct_sum([e, m])
    >>> assert V.algebra == D
    >>> assert V == Dim(2)
    >>> ty = V.action.cod
    >>> (D.mult @ ty >> V.action).to_map().draw(  # doctest: +EXTRA
    ...     doctest="docs/_static/hopf/module.dot")

    .. graphviz:: /_static/hopf/module.dot
        :align: center
    """
    @classmethod
    def checked_params(cls) -> tuple:
        """ None, a representation drawing no algebra. """
        return ()

    def __init__(self, dim=None, action=None):
        if self.algebra is None:
            raise ValueError(
                "a representation needs an algebra, use Representation[H]")
        dim = Dim(1) if dim is None else dim
        assert_isinstance(dim, hypergraph.Dim)
        dim = Dim(*dim.inside)
        if action is None:
            action = self.algebra.counit @ Id(dim)
        assert_isinstance(action, Diagram)
        if (action.dom, action.cod) != (self.algebra.ty @ dim, dim):
            raise ValueError(
                f"expected an action {self.algebra.ty @ dim} -> {dim}, "
                f"got {action.dom} -> {action.cod}")
        self.action = action
        super().__init__(*dim.inside)

    def __repr__(self):
        prefix = factory_name(get_origin(type(self)))
        return prefix + f"[{self.algebra!r}]" \
            + f"({Dim(*self.inside)!r}, action={self.action!r})"

    def __eq__(self, other):
        return isinstance(other, hypergraph.Dim) \
            and self.inside == other.inside \
            and (self.dom, self.cod) == (other.dom, other.cod)

    def __hash__(self):
        return hash(hypergraph.Dim(*self.inside))

    def to_tree(self) -> dict:
        """
        Serialise a module with the tree of its algebra and of its action, so
        that it loads as a member of the class subscripted by its algebra.

        >>> from discopy.group import Cyclic
        >>> from discopy.utils import dumps, loads
        >>> D = Double(GroupAlgebra(Cyclic[2]))
        >>> V = Representation[D].anyon(1, 1)
        >>> assert loads(dumps(V)) == V and loads(dumps(V)).action == V.action
        """
        return {"factory": factory_name(get_origin(type(self))),
                "algebra": self.algebra.to_tree(),
                "dim": Dim(*self.inside).to_tree(),
                "action": self.action.to_tree()}

    @classmethod
    def from_tree(cls, tree: dict) -> Representation:
        return cls[from_tree(tree["algebra"])](
            from_tree(tree["dim"]), from_tree(tree["action"]))

    def tensor(self, *others):
        """
        The product of representations: the underlying spaces concatenate as
        for a :class:`.tensor.Dim` and the product of modules acts through
        the comultiplication, :math:`\\rho_{V \\otimes W} = (\\rho_V \\otimes
        \\rho_W) (\\Delta \\otimes 1_{V \\otimes W})`. A plain
        :class:`.tensor.Dim` factor is taken as the trivial representation.

        >>> from discopy.group import Cyclic
        >>> D = Double(GroupAlgebra(Cyclic[2]))
        >>> e = Representation[D].anyon(0, -1)
        >>> m = Representation[D].anyon(1, 1)
        >>> assert (e @ m).is_module() and (e @ Dim(2)).is_module()
        """
        if any(not isinstance(other, monoidal.Ty) for other in others):
            return NotImplemented
        unit = type(self)()
        factors = [f if isinstance(f, Representation)
                   else type(self)(Dim(*f.inside))
                   for f in (self, ) + others]
        factors = [f for f in factors
                   if (f.inside, f.action) != (unit.inside, unit.action)]
        if not factors:
            return unit
        result, H = factors[0], self.algebra
        for other in factors[1:]:
            tyV, tyW = result.action.cod, other.action.cod
            action = H.comult @ Id(tyV @ tyW) \
                >> Id(H.ty) @ Diagram.swap(H.ty, tyV) @ Id(tyW) \
                >> result.action @ other.action
            result = type(self)(tyV @ tyW, action)
        return result

    def dual(self, antipode):
        """
        The dual module :math:`V^*` with :math:`\\rho^*(h) = \\rho(S h)^T`
        for the given ``antipode`` diagram :math:`S`: the
        :meth:`~discopy.abc.RigidCategory.transpose` of the twisted action,
        with the algebra wire bent back to the domain. The legs of
        :math:`V^*` come out in reversed order.
        """
        H, ty = self.algebra, self.action.cod
        twisted = (antipode @ Id(ty) >> self.action).transpose()
        action = Diagram.swap(H.ty, ty.r) >> twisted @ Id(H.ty) \
            >> Id(ty.r) @ Diagram.cups(H.ty.r, H.ty)
        return type(self)(ty.r, action)

    @property
    def r(self):
        """
        The right dual, :meth:`dual` for the antipode.

        >>> H = Algebra.sweedler()
        >>> assert Representation[H].regular().r.is_module()
        """
        return self.dual(self.algebra.antipode)

    @property
    def l(self):
        """
        The left dual, :meth:`dual` for the inverse antipode — it differs
        from :attr:`r` unless :math:`S^2 = 1`.

        >>> H = Algebra.sweedler()
        >>> assert Representation[H].regular().l.is_module()
        """
        return self.dual(self.algebra.antipode_inv)

    def qdim(self):
        """
        The quantum dimension: the value of a loop coloured by ``V``, i.e. the
        (co)evaluation :math:`\\cup \\circ \\cap` in ``Intertwiner[H]``,
        twisted by the pivotal element of ``H``.
        """
        C = Intertwiner[self.algebra]
        loop = C.caps(self, self.r) >> C.cups(self, self.r)
        return complex(loop.eval(dtype=complex).array)

    def is_module(self):
        """
        Whether ``action`` is a representation: the two module axioms hold as
        diagram equations — the action is associative over ``mult`` and
        unital over ``unit``. See the axiom drawn in the class docstring.
        """
        H, ty = self.algebra, self.action.cod
        return all(
            lhs.eval(dtype=complex).is_close(rhs.eval(dtype=complex))
            for lhs, rhs in [
                (H.mult @ ty >> self.action,
                 H.ty @ self.action >> self.action),
                (H.unit @ ty >> self.action, Id(ty))])

    @classmethod
    def regular(cls):
        """ The regular representation, acting on ``H`` by ``mult``. """
        return cls(cls.algebra.ty, cls.algebra.mult)

    @classmethod
    def anyon(cls, flux, charge):
        """
        An irreducible anyon module of the quantum double of a group algebra,
        labelled by the conjugacy class of the group element ``flux`` and an
        irrep of its centraliser ``charge``, each element given by its index in
        :attr:`GroupAlgebra.elements`: ``charge`` maps the indices of the
        centraliser elements to unitary matrices, or a scalar ``q`` for the
        cyclic character ``e_a -> q ** a``. The basis is one copy of the
        charge space per element of the class: :math:`\\delta_f \\otimes h`
        sends the flux :math:`c` to :math:`h c h^{-1}` when it equals
        :math:`f` and acts on the charge by :math:`\\pi(q_{h c h^{-1}}^{-1}
        h q_c)`, for :math:`q_c` a transversal conjugating ``flux`` to
        :math:`c`.

        >>> from discopy.group import Symmetric
        >>> D = Double(GroupAlgebra(Symmetric[3]))
        >>> sigma = Representation[D].anyon(1, {0: 1, 1: -1})
        >>> assert sigma == Dim(3) and sigma.is_module()
        """
        double = cls.algebra
        if not isinstance(double, Double) \
                or not isinstance(double.base, GroupAlgebra):
            raise ValueError(
                f"an anyon needs the Double of a GroupAlgebra, got {double}")
        base, n = double.base, double.base.dim
        table = np.array([[base.index[h >> g] for h in base.elements]
                          for g in base.elements])
        inverse = np.array([base.index[g.dagger()] for g in base.elements])
        conjugate = table[table, inverse[:, None]]
        orbit = sorted({int(c) for c in conjugate[:, flux]})
        transversal = {
            c: int(np.argmax(conjugate[:, flux] == c)) for c in orbit}
        if not isinstance(charge, dict):
            charge = {a: charge ** a for a in range(n)}
        pi = {z: np.atleast_2d(v) for z, v in charge.items()}
        d = len(next(iter(pi.values())))
        dim = len(orbit) * d
        array = np.zeros((n, n, dim, dim), dtype=complex)
        for h in range(n):
            for i, c in enumerate(orbit):
                new = int(conjugate[h, c])
                j = orbit.index(new)
                z = int(table[
                    table[inverse[transversal[new]], h], transversal[c]])
                array[new, h, i * d:(i + 1) * d, j * d:(j + 1) * d] = pi[z].T
        action = Box[complex](
            "ρ", double.ty @ Dim(dim), Dim(dim), array.reshape(-1).tolist())
        return cls(Dim(dim), action)

    @classmethod
    def permutation(cls, action: Action) -> Representation:
        """
        The permutation representation of a :class:`.group.Action`, i.e. the
        action followed by the functor sending each permutation to its
        matrix: :math:`e_g` sends the basis vector :math:`v_x` to
        :math:`v_{g(x)}`. The :meth:`.group.Action.tensor` of actions is
        the :meth:`tensor` of their permutation representations.

        Parameters:
            action : An action of the group of a :class:`GroupAlgebra`.

        >>> from discopy.group import Cyclic
        >>> H, a = GroupAlgebra(Cyclic[3]), Cyclic[3].action()
        >>> V = Representation[H].permutation(a)
        >>> assert V.is_module() and V == Dim(3)
        >>> W = Representation[H].permutation(a.tensor(a))
        >>> assert np.allclose(*(
        ...     U.action.eval().array.reshape(-1) for U in (V @ V, W)))
        """
        H, n = cls.algebra, action.size
        if not isinstance(H, GroupAlgebra) or H.group is not action.group:
            raise TypeError(f"expected an action of the group of {H}")
        array = np.zeros((H.dim, n, n))
        for i, g in enumerate(H.elements):
            array[i, range(n), list(action(g))] = 1
        return cls(Dim(n), Box[complex](
            "ρ", H.ty @ Dim(n), Dim(n), array.reshape(-1).tolist()))

    @classmethod
    def direct_sum(cls, reps):
        """
        The direct sum of modules over one algebra, acting block-diagonally.

        >>> from discopy.group import Cyclic
        >>> D = Double(GroupAlgebra(Cyclic[2]))
        >>> e = Representation[D].anyon(0, -1)
        >>> m = Representation[D].anyon(1, 1)
        >>> V = Representation[D].direct_sum([e, m])
        >>> assert V.is_module() and V == Dim(2)
        """
        H = cls.algebra
        dims = [product(rep.inside) for rep in reps]
        d = sum(dims)
        array = np.zeros(H.ty.inside + (d, d), dtype=complex)
        offset = 0
        for rep, dim in zip(reps, dims):
            block = rep.action.eval(dtype=complex).array
            block = block.reshape(H.ty.inside + (dim, dim))
            block_slice = slice(offset, offset + dim)
            array[..., block_slice, block_slice] = block
            offset += dim
        action = Box[complex](
            "ρ", H.ty @ Dim(d), Dim(d), array.reshape(-1).tolist())
        return cls(Dim(d), action)


@category
class Intertwiner[algebra](TestableGeneric, RibbonCategory):
    """
    The ribbon category :math:`\\mathrm{Rep}(H)` of representations of the
    class parameter ``algebra``: given a :class:`Algebra` ``H``, an
    ``Intertwiner[H]`` is a linear map between the underlying spaces of two
    modules that commutes with their actions. Its network ``inside`` is a
    :class:`.tensor.Diagram`, in :math:`\\mathbf{Vect}`, and only its ends
    ``dom`` and ``cod`` are ``Representation[H]``, the way an
    :class:`.interaction.Ribbon` holds a diagram of its underlying category:
    composition, tensor and :meth:`dagger` compose both the networks and the
    modules, while :meth:`eval`, :meth:`to_map` and :meth:`draw` are those of
    the network. It is a ribbon category, neither symmetric nor compact nor
    a hypergraph category, and no dagger category: the inverses of the braid
    and the twist are their ``is_dagger`` forms. Its ribbon structure is
    given by its classmethods — the
    braiding is :meth:`braid` (the R-matrix acting on the two strands, then a
    swap), the :meth:`twist` is the trace of the self-braiding, and the
    (co)evaluations :meth:`cups`/:meth:`caps` pair a module with its dual
    :attr:`Representation.r`, twisting by the pivotal element of the
    algebra when it is non-trivial.

    Parameters:
        inside : The network from the space of ``dom`` to that of ``cod``,
            or an array that it wraps in a single box, as for a
            :class:`.tensor.Tensor` — this is how a ribbon :class:`Functor`
            maps its generating boxes.
        dom : The domain, a plain :class:`.tensor.Dim` being taken as the
            trivial representation, as in :meth:`Representation.tensor`.
        cod : The codomain, likewise.

    Example
    -------
    An intertwiner ``f`` between modules is a map that commutes with the
    action, :math:`f \\circ \\rho_V = \\rho_W \\circ (1_H \\otimes f)`. We
    check this axiom for the braid on :math:`V \\otimes V`, whose product
    action :math:`\\rho_{V \\otimes V}` goes through the comultiplication
    (see :meth:`Representation.tensor`), and draw the left-hand side as the
    :class:`.tensor.Map` it contracts to:

    >>> from discopy.group import Cyclic
    >>> import numpy as np
    >>> D = Double(GroupAlgebra(Cyclic[2]))
    >>> e = Representation[D].anyon(0, -1)
    >>> m = Representation[D].anyon(1, 1)
    >>> V = Representation[D].direct_sum([e, m])
    >>> action = (V @ V).action
    >>> braid = Intertwiner[D].braid(V, V)
    >>> assert (braid >> braid).dom == V @ V
    >>> lhs, rhs = action >> braid.inside, Id(D.ty) @ braid.inside >> action
    >>> assert lhs.eval(dtype=complex).is_close(rhs.eval(dtype=complex))
    >>> lhs.to_map().draw(  # doctest: +EXTRA
    ...   doctest="docs/_static/hopf/intertwiner.dot")

    .. graphviz:: /_static/hopf/intertwiner.dot
        :align: center

    The braid contracts to the braiding matrix of the toric code:

    >>> matrix = braid.eval(dtype=complex).array.reshape(4, 4)
    >>> assert np.allclose(matrix, [[1, 0, 0, 0], [0, 0, -1, 0],
    ...                             [0, 1, 0, 0], [0, 0, 0, 1]])
    """
    ob = classproperty(
        lambda cls: hypergraph.Dim if cls.algebra is None
        else Representation[cls.algebra])

    @classmethod
    def checked_params(cls) -> tuple:
        """ None, an intertwiner drawing no algebra. """
        return ()

    def __init__(self, inside, dom, cod):
        for x in (dom, cod):
            if isinstance(x, Representation) and not isinstance(x, self.ob):
                raise ValueError(f"expected a module over {self.algebra}, "
                                 f"got one over {x.algebra}")
        dom, cod = (x if isinstance(x, self.ob) else self.ob(Dim(*x.inside))
                    for x in (dom, cod))
        spaces = Dim(*dom.inside), Dim(*cod.inside)
        if not isinstance(inside, Diagram):
            inside = Box("", *spaces, inside)
        if inside.dom != spaces[0]:
            raise ValueError(messages.WRONG_DOM.format(spaces[0], inside.dom))
        if inside.cod != spaces[1]:
            raise ValueError(messages.WRONG_COD.format(spaces[1], inside.cod))
        self.inside, self.dom, self.cod = inside, dom, cod

    def __eq__(self, other):
        return isinstance(other, Intertwiner) \
            and (self.algebra, self.inside, self.dom, self.cod) \
            == (other.algebra, other.inside, other.dom, other.cod)

    def __hash__(self):
        return hash(self.inside)

    def __repr__(self):
        prefix = factory_name(get_origin(type(self)))
        return prefix + f"[{self.algebra!r}]" \
            + f"({self.inside!r}, dom={self.dom!r}, cod={self.cod!r})"

    def __str__(self):
        return str(self.inside)

    def to_tree(self) -> dict:
        """
        Serialise an intertwiner with its algebra, its network and the
        trees of its modules, see :meth:`Representation.to_tree`. An
        unsubscripted intertwiner has no algebra in its tree.

        >>> from discopy.group import Cyclic
        >>> from discopy.utils import dumps, loads
        >>> D = Double(GroupAlgebra(Cyclic[2]))
        >>> V = Representation[D].anyon(1, -1)
        >>> braid = Intertwiner[D].braid(V, V)
        >>> assert loads(dumps(braid)) == braid
        """
        tree = {"factory": factory_name(get_origin(type(self))),
                "inside": self.inside.to_tree(),
                "dom": self.dom.to_tree(), "cod": self.cod.to_tree()}
        if self.algebra is not None:
            tree["algebra"] = self.algebra.to_tree()
        return tree

    @classmethod
    def from_tree(cls, tree: dict) -> Intertwiner:
        """ Load an intertwiner as a member of ``cls[algebra]``. """
        algebra = from_tree(tree["algebra"]) if "algebra" in tree else None
        return cls[algebra](*map(
            from_tree, (tree["inside"], tree["dom"], tree["cod"])))

    @classmethod
    def id(cls, dom=None):
        """ The identity network on the space of a module. """
        dom = cls.ob() if dom is None else dom
        return cls(Diagram.id(Dim(*dom.inside)), dom, dom)

    @unbiased
    def then(self, other):
        """ The composition of the networks, from the domain of ``self`` to
        the codomain of ``other``. """
        assert_isinstance(other, Intertwiner)
        if other.algebra not in (None, self.algebra):
            raise ValueError(f"expected an intertwiner over {self.algebra}, "
                             f"got one over {other.algebra}")
        assert_iscomposable(self, other)
        return type(self)(self.inside >> other.inside, self.dom, other.cod)

    @unbiased
    def tensor(self, other):
        """ The tensor of the networks, between the products of modules. """
        assert_isinstance(other, Intertwiner)
        if other.algebra not in (None, self.algebra):
            raise ValueError(f"expected an intertwiner over {self.algebra}, "
                             f"got one over {other.algebra}")
        return type(self)(self.inside @ other.inside,
                          self.dom @ other.dom, self.cod @ other.cod)

    def dagger(self):
        """
        The adjoint in :math:`\\mathbf{Vect}` of the network, from the
        codomain to the domain: between modules that are not unitary it is no
        morphism of :math:`\\mathrm{Rep}(H)`, e.g. the dagger of a twist over
        ``Double(Algebra.taft(3))`` is not its inverse
        ``twist(dom, is_dagger=True)``.
        """
        return type(self)(self.inside.dagger(), self.cod, self.dom)

    def trace(self, n=1, left=False):
        """
        The trace of the network over the last ``n`` factors of its space,
        or the first when ``left``: a module does not remember its factors,
        so that the ends of the trace are spaces, i.e. trivial modules, unless
        ``n == 0`` where the trace is the identity.
        """
        if n == 0:
            return self
        traced = self.inside.trace(n, left)
        return type(self)(traced, traced.dom, traced.cod)

    l = property(lambda self: type(self)(
        self.inside.l, self.cod.l, self.dom.l), doc="The left rotation.")
    r = property(lambda self: type(self)(
        self.inside.r, self.cod.r, self.dom.r), doc="The right rotation.")

    def eval(self, *args, **kwargs) -> tensor.Tensor:
        """ The contraction of the network, see :meth:`.tensor.Diagram.eval`.
        """
        return self.inside.eval(*args, **kwargs)

    def to_map(self) -> tensor.Map:
        """ The network as a combinatorial map, see :class:`.tensor.Map`.
        """
        return self.inside.to_map()

    def draw(self, **params):
        """ The drawing of the network, see :meth:`.tensor.Diagram.draw`. """
        return self.inside.draw(**params)

    @classmethod
    def braid(cls, left, right, is_dagger=False):
        """
        The braiding :math:`V \\otimes W \\to W \\otimes V` (its inverse
        :math:`R^{-1} = (S \\otimes 1) R` when ``is_dagger``): the R-matrix
        acting on the two strands, i.e. :math:`(\\rho_V \\otimes \\rho_W)(R)`,
        then a swap. Raises a :class:`ValueError` if the algebra has no
        R-matrix.
        """
        H = cls.algebra
        if H is None or H.R is None:
            raise ValueError("the braiding needs a quasitriangular structure")
        hn = len(H.ty)

        def r_action(a, b, r_matrix):
            tya, tyb = Dim(*a.inside), Dim(*b.inside)
            la, lb = len(tya), len(tyb)
            arrows = r_matrix @ Id(tya @ tyb)
            order = list(range(hn)) + list(range(2 * hn, 2 * hn + la)) \
                + list(range(hn, 2 * hn)) \
                + list(range(2 * hn + la, 2 * hn + la + lb))
            return arrows >> Diagram.permutation(order, arrows.cod) \
                >> a.action @ b.action

        swap = Diagram.swap(Dim(*left.inside), Dim(*right.inside))
        if is_dagger:
            body = swap >> r_action(right, left, H.R >> H.antipode @ Id(H.ty))
        else:
            body = r_action(left, right, H.R) >> swap
        return cls(body, left @ right, right @ left)

    @classmethod
    def twist(cls, dom, is_dagger=False):
        """
        The twist of ``dom``, i.e. the trace of the braid: the action of the
        inverse :math:`v^{-1}` of the ribbon element
        :attr:`Algebra.ribbon_element` (its inverse, the action of :math:`v`,
        when ``is_dagger``), as twists have their dagger as inverse.

        >>> from discopy.group import Cyclic
        >>> D = Double(GroupAlgebra(Cyclic[3]))
        >>> omega = np.exp(2j * np.pi / 3)
        >>> V = Representation[D].anyon(1, omega)
        >>> braid, cups, caps = (
        ...     getattr(Intertwiner[D], f) for f in ("braid", "cups", "caps"))
        >>> trace = V @ caps(V, V.r) >> braid(V, V) @ V.r >> V @ cups(V, V.r)
        >>> twist = Intertwiner[D].twist(V)
        >>> assert twist.eval(dtype=complex).is_close(
        ...     trace.eval(dtype=complex))
        >>> assert np.isclose(complex(twist.eval(dtype=complex)), omega)
        >>> untwist = Intertwiner[D].twist(V, is_dagger=True)
        >>> assert (twist >> untwist).eval(dtype=complex).is_close(
        ...     Id(V).eval(dtype=complex))
        """
        H = cls.algebra
        if H is None:
            raise ValueError("the twist needs a quasitriangular structure")
        state = H.ribbon_element
        if not is_dagger:
            unit, _, mult, *_ = H.arrays
            v = state.eval(dtype=complex).array.reshape(H.dim)
            inverse = np.linalg.solve(np.einsum("i,ijk->kj", v, mult), unit)
            state = Box[complex]("v⁻¹", Dim(1), H.ty, inverse.tolist())
        body = state @ Id(Dim(*dom.inside)) >> dom.action
        return cls(body, dom, dom)

    @classmethod
    def cups(cls, left, right):
        """
        The evaluation of a module against its dual. When ``right`` is the
        right dual of ``left``, or ``left`` the left dual of ``right`` —
        read off the ``action`` of the two modules, so that the standard
        :class:`.rigid.Functor` dispatch applies unchanged — this is the
        *pivotal* evaluation, twisting the right leg by the inverse of the
        pivotal element; the pairing of a right dual against its module,
        or of a module against its left dual, is the plain one. Both
        coincide whenever the pivotal element is trivial, and each is an
        intertwiner.

        >>> H = Algebra.taft(3)
        >>> V = Representation[H].regular()
        >>> for left, right in [(V, V.r), (V.r, V), (V.l, V), (V, V.l)]:
        ...     cup = Intertwiner[H].cups(left, right).inside
        ...     lhs = (left @ right).action >> cup
        ...     rhs = H.counit @ cup
        ...     assert lhs.eval(dtype=complex).is_close(
        ...         rhs.eval(dtype=complex))
        """
        body = Diagram.cups(Dim(*left.inside), Dim(*right.inside))
        if cls.algebra is not None \
                and all(isinstance(x, Representation) for x in (left, right)) \
                and (right.action == left.r.action
                     or left.action == right.l.action) \
                and cls.algebra.pivotal_element != cls.algebra.unit:
            H = cls.algebra
            g_inv = H.pivotal_element >> H.antipode
            body = Id(Dim(*left.inside)) \
                @ (g_inv @ Id(Dim(*right.inside)) >> right.action) >> body
        return cls(body, left @ right, cls.ob())

    @classmethod
    def caps(cls, left, right):
        """
        The coevaluation of a module against its dual. When ``right`` is
        the right dual of ``left``, or ``left`` the left dual of ``right``,
        this is the plain copairing; a right dual followed by its module,
        or a module followed by its left dual — read off the ``action`` of
        the two modules, as for :meth:`cups` — is the *pivotal*
        coevaluation, twisting the right leg by the inverse of the pivotal
        element. Both coincide whenever the pivotal element is trivial, and
        each is an intertwiner.

        >>> H = Algebra.taft(3)
        >>> V = Representation[H].regular()
        >>> for left, right in [(V, V.r), (V.r, V), (V.l, V), (V, V.l)]:
        ...     cap = Intertwiner[H].caps(left, right).inside
        ...     lhs = H.ty @ cap >> (left @ right).action
        ...     rhs = H.counit @ cap
        ...     assert lhs.eval(dtype=complex).is_close(
        ...         rhs.eval(dtype=complex))
        """
        body = Diagram.caps(Dim(*left.inside), Dim(*right.inside))
        if cls.algebra is not None \
                and all(isinstance(x, Representation) for x in (left, right)) \
                and (left.action == right.r.action
                     or right.action == left.l.action) \
                and cls.algebra.pivotal_element != cls.algebra.unit:
            H = cls.algebra
            g_inv = H.pivotal_element >> H.antipode
            body = body >> Id(Dim(*left.inside)) \
                @ (g_inv @ Id(Dim(*right.inside)) >> right.action)
        return cls(body, cls.ob(), left @ right)

    @classmethod
    def chart(cls, dom, cod):
        """
        The parametrised intertwiner ``Dim(r) @ dom -> cod`` whose slices
        form an orthonormal basis of the space of intertwiners
        :math:`\\mathrm{Hom}_H(V, W) = \\{T : \\rho_W(h) \\circ T
        = T \\circ \\rho_V(h)\\}`, so that every value of the ``r``
        parameters gives an intertwiner and every intertwiner arises this
        way. Each action is contracted once, the commutant constraints are
        stacked over a basis of the algebra and solved by one SVD — no
        semisimplicity is needed. Raises a :class:`ValueError` when the
        space of intertwiners is zero.

        Parameters:
            dom : The domain :class:`Representation`.
            cod : The codomain :class:`Representation`.

        Example
        -------
        The fusion spaces of the toric code: for ``V`` the sum of the four
        anyons of :math:`D(k[\\mathbb{Z}/2])`, each ordered pair of anyons
        fuses to a unique third, so :math:`\\mathrm{Hom}(V \\otimes V, V)`
        has dimension :math:`16`.

        >>> from discopy.group import Cyclic
        >>> D = Double(GroupAlgebra(Cyclic[2]))
        >>> V = Representation[D].direct_sum(
        ...     [Representation[D].anyon(f, c) for f in (0, 1)
        ...      for c in (1, -1)])
        >>> Q = Intertwiner[D].chart(V @ V, V)
        >>> assert Q.dom == Dim(16, 4, 4) and Q.cod == Dim(4)

        The parameters spectate in the intertwiner axiom, which holds for
        every value at once, :math:`\\rho_W \\circ (1_H \\otimes Q)
        = Q \\circ (1_r \\otimes \\rho_{V \\otimes V})`:

        >>> lhs = Id(D.ty) @ Q.inside >> V.action
        >>> rhs = Diagram.swap(D.ty, Dim(16)) @ Id(Dim(4, 4)) \\
        ...     >> Id(Dim(16)) @ (V @ V).action >> Q.inside
        >>> assert lhs.eval(dtype=complex).is_close(rhs.eval(dtype=complex))
        >>> lhs.to_map().draw(  # doctest: +EXTRA
        ...   doctest="docs/_static/hopf/chart.dot")

        .. graphviz:: /_static/hopf/chart.dot
            :align: center
        """
        H = cls.algebra
        if H is None:
            raise ValueError("the chart needs an algebra, use Intertwiner[H]")
        n, d, c = H.dim, product(dom.inside), product(cod.inside)
        rho = dom.action.eval(dtype=complex).array.reshape(n, d, d)
        sigma = cod.action.eval(dtype=complex).array.reshape(n, c, c)
        stack = np.concatenate([
            np.kron(np.eye(d), sigma[i].T) - np.kron(rho[i], np.eye(c))
            for i in range(n)])
        _, sv, vh = np.linalg.svd(stack)
        basis = vh[np.sum(~np.isclose(sv, 0)):].conj()
        if not basis.size:
            raise ValueError("the space of intertwiners is zero")
        return cls(basis.reshape((len(basis), ) + dom.inside + cod.inside),
                   cls.ob(Dim(len(basis))) @ dom, cod)


class Functor(ribbon.Functor):
    """
    A ribbon functor from :mod:`.ribbon` diagrams to :class:`Intertwiner`, i.e.
    it sends a knot to the intertwiner whose **tensor network** computes its
    invariant. Contract it yourself with :meth:`Intertwiner.eval`.

    Parameters:
        ob_map : A mapping from atomic :class:`.ribbon.Ty` to
            :class:`Representation`.
        ar_map : A mapping from generating :class:`.ribbon.Box` to arrays.
        cod : The category ``Intertwiner[H]`` of the target algebra.

    The inherited ribbon dispatch does the work: an atom goes to its
    :class:`Representation` (its dual :attr:`~Representation.l` or
    :attr:`~Representation.r` when the winding is odd), a product of atoms to
    the product of modules, and a cup/cap/twist to
    ``Intertwiner.cups``/``caps``/:meth:`~Intertwiner.twist`. The one override
    routes both crossings of a braid to :meth:`Intertwiner.braid` and both
    twists to :meth:`Intertwiner.twist`, the dagger being the inverse rather
    than the tensor adjoint, which is not an intertwiner.

    Example
    -------
    The left trace of the braid is the twist in any ribbon category. The
    functor sends the twist to the inverse ribbon element acting through
    the module, and the trace to a tensor network made of the R-matrix
    acting through the module and closed by the pivotal cups and caps,
    which contracts to the same matrix — drawn as the :class:`.tensor.Map`:

    >>> from discopy.group import Cyclic
    >>> import numpy as np
    >>> D = Double(GroupAlgebra(Cyclic[2]))
    >>> e = Representation[D].anyon(0, -1)
    >>> m = Representation[D].anyon(1, 1)
    >>> V = Representation[D].direct_sum([e, m])
    >>> x = ribbon.Ty("x")
    >>> F = Functor(ob_map={x: V}, ar_map={}, cod=Intertwiner[D])
    >>> network = F(ribbon.Braid(x, x).trace(left=True))
    >>> assert network.eval(dtype=complex).is_close(
    ...     F(ribbon.Twist(x)).eval(dtype=complex))
    >>> network.inside.to_map().draw(  # doctest: +EXTRA
    ...     doctest="docs/_static/hopf/ribbon-functor.dot")

    .. graphviz:: /_static/hopf/ribbon-functor.dot
        :align: center

    A single braid contracts to the braiding matrix of the toric code:

    >>> matrix = F(ribbon.Braid(x, x)).eval(dtype=complex).array
    >>> assert np.allclose(matrix.reshape(4, 4), [[1, 0, 0, 0], [0, 0, -1, 0],
    ...                                           [0, 1, 0, 0], [0, 0, 0, 1]])
    """
    dom, cod = ribbon.Diagram, Intertwiner

    def __call__(self, other):
        if isinstance(other, ribbon.Braid):
            return self.cod.braid(self(other.dom[:1]), self(other.dom[1:]),
                                  is_dagger=other.is_dagger)
        if isinstance(other, ribbon.Twist):
            return self.cod.twist(self(other.dom), is_dagger=other.is_dagger)
        return super().__call__(other)
