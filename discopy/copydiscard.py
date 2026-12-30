# -*- coding: utf-8 -*-

"""
The free copy-discard category, also called `gs-monoidal
<https://ncatlab.org/nlab/show/gs-monoidal+category>`_, i.e. a symmetric
category with a supply of commutative `comonoids
<https://ncatlab.org/nlab/show/comonoid>`_, see :cite:t:`FritzLiang23`.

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
    Swap
    Permutation
    Copy
    Discard
    Sum
    Functor
    Equation
    TermBase
    Variable
    Constant
    Application
    Kappa
    Let
    Sampler


Terms
-----

A diagram with copies and discards and exactly one output reads as a term
of the kappa calculus where a variable occurs any number of times, see
:class:`TermBase`: twice for a copy, not at all for a discard, and a box
that is copied or discarded keeps its ``let``.

>>> X, Y = map(Ty, "XY")
>>> diagram = Copy(X) @ Discard(Y) >> Box("f", X @ X, X)
>>> print(diagram.to_term())
(X @ Y)(lambda x0, x1: f(x0, x0))
>>> assert Equation(diagram.to_term().eval(), diagram)

Note
----
A copy-discard :class:`Equation` is checked by translation to hypergraph, where
copy boxes become spiders, while ``==`` is equality on the nose. Copy boxes
cannot be composed with the merge boxes of :mod:`~discopy.mergenoise`: the two
meet only in :mod:`~discopy.hypergraph`, where both are spiders and satisfy
the Frobenius axioms.
"""

from __future__ import annotations

from collections.abc import Sized
from dataclasses import dataclass
from inspect import Parameter, Signature
from operator import index
from typing import ClassVar, Self

from discopy import (
    cat, symmetric, monoidal, combinatorial, messages)
from discopy import cospan
from discopy.abc import (
    ComarkovCategory, MarkovCategory)

from discopy.testable import FUEL, Equation as AbstractEquation, axiom
from discopy.cat import category, Structural
from discopy.monoidal import (  # noqa: F401  pylint: disable=unused-import
    Wire, let)
from discopy.python import finset
from discopy.utils import (
    export,
    AxiomError, assert_isatomic, assert_iscomposable,
    factory_key, factory_name, from_tree)


class Layer(symmetric.Layer):
    """
    A tensor product of generators and non-empty plumbing, where plumbing is
    a type when it is the identity and a :class:`Cofunction` otherwise, i.e.
    copies, discards and permutations.

    Plumbing components are coalesced, so that the layer alternates between
    cofunctions and generators, which can be consecutive.

    Parameters:
        inside : Generators and plumbing, with at least one generator or one
                 cofunction other than the identity.

    Example
    -------
    >>> X, Y = map(Ty, "XY")
    >>> f = Box("f", X, Y)
    >>> assert Layer(Copy(X), Y, f, Discard(Y)).boxes_or_types == (
    ...     Cofunction(X @ Y, [0, 0, 1]), f, Discard(Y))
    """


@category
class Diagram(symmetric.Diagram, MarkovCategory):
    """
    A copy-discard diagram is a symmetric diagram with :class:`Copy` boxes.

    Parameters:
        inside(Layer) : The layers inside the diagram.
        dom (monoidal.Ty) : The domain of the diagram, i.e. its input.
        cod (monoidal.Ty) : The codomain of the diagram, i.e. its output.

    Note
    ----
    We can create arbitrary copy-discard diagrams with the standard notation
    for Python functions.

    >>> X = Ty("X")
    >>> f = Box("f", X, X)

    >>> copy_then_apply = Diagram.from_callable(X, X @ X)(
    ...     lambda x: (f(x), f(x)))

    >>> @Diagram.from_callable(X, X @ X)
    ... def apply_then_copy(x):
    ...     y = f(x)
    ...     return y, y

    >>> Equation(copy_then_apply, apply_then_copy, symbol="$\\\\neq$").draw(
    ...     doctest="docs/_static/copydiscard/copy_and_apply.svg")

    .. image:: /_static/copydiscard/copy_and_apply.svg

    See :mod:`~discopy.feedback.copydiscard` for the syntax of streams.
    """
    Copy: ClassVar[type["Copy"]]
    Discard: ClassVar[type["Discard"]]
    Cofunction: ClassVar[type["Cofunction"]]
    Layer = Layer

    @classmethod
    def quotient_strategy(cls, *, dom=None, cod=None, fuel=FUEL):
        """
        Sample copy-discard diagrams through their quotient: a hypergraph drawn
        by :meth:`~discopy.cospan.hypergraph.Hypergraph.strategy` with at most
        ``fuel + 1`` boxes, besides the one balancing box that may close its
        boundary, and the spiders that the category supports, i.e.
        copies and discards here and every spider in a hypergraph category,
        downgraded with
        :meth:`~discopy.cospan.hypergraph.Hypergraph.to_diagram`.
        """
        C = cospan.hypergraph.Hypergraph[cls]  # ty: ignore[invalid-type-form]
        # a strategy, which pylint infers as a hypergraph
        # pylint: disable-next=no-member
        return C.strategy(
            dom=dom, cod=cod, max_leaves=fuel + 1).map(
                lambda graph: graph.to_diagram())

    @classmethod
    def Spider(cls, n_legs_in, n_legs_out, typ, phase=None):
        """
        The spiders of a copy-discard category: the copies, with one leg in,
        see
        :meth:`~discopy.feedback.copydiscard.Diagram.Spider` for those with
        none.

        >>> X = Ty("X")
        >>> assert Diagram.Spider(1, 2, X) == Copy(X)
        """
        if phase is not None or n_legs_in != 1:
            raise ValueError(messages.NO_SUCH_SPIDER.format(
                factory_name(cls), "copies"))
        return cls.Copy(typ, n_legs_out)

    @classmethod
    def copy(cls, x: monoidal.Ty, n=2) -> Diagram:
        """
        Make :code:`n` copies of a given type :code:`x`.

        Parameters:
            x : The type to copy.
            n : The number of copies.

        Note
        ----
        A category with native cofunctions copies a type as one
        :class:`Cofunction`.

        >>> X, Y = map(Ty, "XY")
        >>> assert Diagram.copy(X @ Y) == Cofunction(X @ Y, [0, 1, 0, 1])
        """
        if cls.Cofunction.ar is cls:
            return cls.from_cofunction(
                finset.Function.merge(len(x), n), x)
        from discopy import hypergraph
        return hypergraph.Diagram.spiders.__func__(
            cls, 1, n, x)  # ty: ignore[invalid-argument-type]

    @classmethod
    def discard(cls, x: monoidal.Ty) -> Diagram:
        """
        The discard of a type :code:`x`, i.e. no copy of it at all.

        Parameters:
            x : The type to discard.
        """
        return cls.copy(x, 0)

    map_agreement = monoidal.Diagram.map_agreement.failing(
        messages.MAP_HAS_NO_SPIDERS)
    str_transparency = monoidal.Diagram.str_transparency.failing(
        messages.STR_SPLITS_LAYERS)

    @classmethod
    def cofunction(cls, xs, doms) -> Diagram:
        """
        The cofunction that copies, discards and permutes the types in
        ``doms``, one block each: the cofunction on their wires by
        :meth:`from_cofunction`, so a native :class:`Cofunction` box when
        the category has one.

        Parameters:
            xs : The type of ``doms`` that each output reads.
            doms : The types to copy, discard and permute.

        Example
        -------
        >>> X, Y, Z = map(Ty, "XYZ")
        >>> assert Diagram.cofunction([1, 0, 1], [X @ Y, Z])\\
        ...     == Cofunction(X @ Y @ Z, [2, 0, 1, 2])
        """
        doms = list(doms)
        sizes = [finset.Nat(len(typ)) for typ in doms]
        return cls.from_cofunction(
            finset.Cofunction.cofunction(list(xs), sizes).inside,
            cls.ob().tensor(*doms))

    @classmethod
    def from_cofunction(cls, cofunc, dom: monoidal.Ty) -> Diagram:
        """
        A native :class:`Cofunction` box when the category has a matching
        cofunction factory, its decomposition by
        :meth:`~discopy.abc.MarkovCategory.cofunction` otherwise. A bijection
        becomes :meth:`from_permutation`, the identity the identity diagram.

        Parameters:
            cofunc : The input each output reads, as a list or a
                   :class:`finset.Cofunction`.
            dom : The type to copy, discard and permute.

        Example
        -------
        >>> X, Y = map(Ty, "XY")
        >>> assert Diagram.from_cofunction([1, 0, 0], X @ Y)\\
        ...     == Cofunction(X @ Y, [1, 0, 0])
        >>> assert Diagram.from_cofunction([0, 1], X @ Y) == Id(X @ Y)
        """
        cofunc = list(cofunc)
        if sorted(cofunc) == list(range(len(dom))):
            return cls.from_permutation(
                cofunc, dom)  # ty: ignore[invalid-return-type]
        if cls.Cofunction.ar is cls:
            return cls.Cofunction(dom, cofunc)
        return super().cofunction(
            cofunc, [dom[i:i + 1] for i in range(len(dom))])

    @property
    def is_deterministic(self) -> bool:
        """
        Whether copying commutes with the diagram, i.e. its boxes are
        deterministic, see :class:`Box`.

        >>> X = Ty("X")
        >>> sample = Box("sample", X, X, is_deterministic=False)
        >>> assert Copy(X).is_deterministic
        >>> assert not (Copy(X) >> sample @ X).is_deterministic
        """
        return all(box.is_deterministic for box in self.boxes)

    @property
    def is_affine(self) -> bool:
        """
        Whether discarding commutes with the diagram, i.e. its boxes are
        affine, see :class:`Box`.

        >>> X = Ty("X")
        >>> condition = Box("condition", X, Ty(), is_affine=False)
        >>> assert Copy(X).is_affine
        >>> assert not (Copy(X) >> condition @ X).is_affine
        """
        return all(box.is_affine for box in self.boxes)

    @property
    def is_cartesian(self) -> bool:
        """
        Whether the diagram is deterministic and affine, i.e. a total
        function: copying and discarding both commute with it.
        """
        return self.is_deterministic and self.is_affine


@Diagram.extend
class Box(symmetric.Diagram.Box, Diagram):
    """
    A copy-discard box is a symmetric box in a copy-discard diagram, a total
    function unless it says otherwise.

    A box ``f`` is deterministic when ``f >> copy == copy >> f @ f`` and
    affine when ``f >> discard == discard``, e.g. a sample is affine but not
    deterministic, a condition deterministic but not affine. A deterministic
    box that is not affine is a hard constraint, i.e. a partial function: a
    weight ``w`` copied is ``w * w``, so it is zero or one, and a soft score
    is not deterministic. Both flags are attributes of each box rather than
    of its class, as an identity or a swap is a total function whatever its
    class, and they are part of its equality. They are declared of the box
    as ``deterministic`` and ``affine`` and hold of it but not of its dagger,
    as the converse of a total function need not be one, so that the dagger
    of a dagger is the box again.

    Parameters:
        name (str) : The name of the box.
        dom (monoidal.Ty) : The domain of the box, i.e. its input.
        cod (monoidal.Ty) : The codomain of the box, i.e. its output.
        is_deterministic : Whether copying commutes with the box.
        is_affine : Whether discarding commutes with the box.

    Example
    -------
    >>> P, X = map(Ty, "PX")
    >>> sample = Box("sample", P, X, is_deterministic=False)
    >>> assert sample != Box("sample", P, X)
    >>> sample
    copydiscard.Box('sample', copydiscard.Ty(monoidal.Wire('P')), \
copydiscard.Ty(monoidal.Wire('X')), is_deterministic=False)
    >>> assert not sample.dagger().dagger().is_deterministic

    >>> f = Box("f", P, X)
    >>> assert f.is_cartesian and not f.dagger().is_cartesian
    >>> assert f.dagger().dagger() == f and f.dagger().deterministic
    """
    serialised_attrs = symmetric.Diagram.Box.serialised_attrs + (
        "is_deterministic", "is_affine")
    deterministic = affine = True

    def __init__(self, *args, is_deterministic=True, is_affine=True,
                 **params):
        self.deterministic, self.affine = is_deterministic, is_affine
        super().__init__(*args, **params)

    @property
    def is_deterministic(self) -> bool:
        """
        Whether the box is declared deterministic and is no dagger: setting it
        declares it, as the constructor does.
        """
        return self.deterministic and not self.is_dagger

    @is_deterministic.setter
    def is_deterministic(self, value: bool):
        self.deterministic = value

    @property
    def is_affine(self) -> bool:
        """
        Whether the box is declared affine and is no dagger: setting it
        declares it, as the constructor does.
        """
        return self.affine and not self.is_dagger

    @is_affine.setter
    def is_affine(self, value: bool):
        self.affine = value

    def flags(self) -> dict[str, bool]:
        """
        The flags declared of the box that differ from those of a total
        function, by name.
        """
        return {name: False for name, value in [
            ("is_deterministic", self.deterministic),
            ("is_affine", self.affine)] if not value}

    def setoid(self):
        """
        Copy-discard boxes are equal when they are equal as :class:`cat.Box`
        and their flags are equal too.
        """
        return super().setoid() + (self.deterministic, self.affine)

    def flagged(self, other: Box) -> Box:
        """
        Give a box built from this one the flags declared of this one, as the
        rotations of a :class:`~discopy.hypergraph.Box` do.
        """
        other.deterministic, other.affine = self.deterministic, self.affine
        return other

    def fields(self, **changes) -> dict:
        """
        The fields of a box with the flags declared of it rather than those
        it has, which its dagger may lose, when its constructor takes them,
        else with those it computes, e.g. from its terms.

        >>> from sympy.abc import phi  # doctest: +EXTRA
        >>> X = Ty("X")
        >>> sample = Box("sample", X, X, data=phi, is_deterministic=False)
        >>> assert not sample.subs(phi, 1).is_deterministic
        >>> assert not sample.lambdify(phi)(1).is_deterministic
        >>> assert sample.rebuild(is_deterministic=True).is_deterministic
        >>> f = Box("f", X, X)
        >>> assert not Sum((f, )).rebuild(terms=(f, f)).is_deterministic
        >>> from discopy.utils import dumps, loads
        >>> box = Box("condition", Ty("X"), Ty(), is_affine=False)
        >>> assert loads(dumps(box)) == box
        """
        declared = {"is_deterministic": self.deterministic,
                    "is_affine": self.affine}
        return super().fields(**{
            name: value for name, value in declared.items()
            if name in self.serialised_attrs} | changes)


@Diagram.factory
class Cofunction(Structural, Box):
    """
    A cofunction between finite sets as plumbing: output ``i`` is a copy of
    input ``cofunc[i]``, i.e. ``cod[i] == dom[cofunc[i]]``. In a copy-discard
    category plumbing is a cofunction: the list is a function from outputs
    to inputs, read backwards. An input that no output reads is discarded,
    one that several outputs read is copied, so that a cofunction holds a
    :class:`finset.Cofunction <discopy.python.finset.Cofunction>`, an arrow
    of the free copy-discard category on one object, i.e. of the opposite of
    the category of finite sets and functions.

    It is the formal reverse of :class:`~discopy.mergenoise.Function` with the
    same arguments, which is its dagger in a category that is both. A
    :class:`Layer` stores it as plumbing rather than as a generator. A
    bijection constructs a :class:`Permutation`, a cofunction on one wire a
    :class:`Copy` or a :class:`Discard`, and the identity cofunction is the
    identity diagram, see :meth:`Diagram.from_cofunction`.

    Parameters:
        dom : The domain, i.e. the wires to copy, discard and permute.
        cofunc : The input each output reads, as a list or the
                 :class:`finset.Cofunction
                 <discopy.python.finset.Cofunction>` it reads backwards.

    Examples
    --------
    >>> X, Y = map(Ty, "XY")
    >>> f = Cofunction(X @ Y, [1, 0, 0])
    >>> assert f.cod == Y @ X @ X
    >>> assert Equation(f, Swap(X, Y) >> Y @ Copy(X))
    >>> assert Cofunction(X, [0, 0]) == Copy(X)
    >>> assert Cofunction(X, []) == Discard(X)
    >>> assert Cofunction(X @ Y, [1, 0]) == Swap(X, Y)

    Tensoring cofunctions gives one cofunction, as tensoring permutations
    does:

    >>> assert Copy(X) @ Discard(Y) == Cofunction(X @ Y, [0, 0])
    >>> assert X @ Copy(Y) == Cofunction(X @ Y, [0, 1, 1])

    A cofunction is drawn as the copies of each input, then the permutation
    of the copies.

    >>> f.draw(doctest="docs/_static/copydiscard/cofunction.svg")

    .. image:: /_static/copydiscard/cofunction.svg
        :align: center
    """
    @property
    def has_dagger(self) -> bool:
        """
        Whether the category is comarkov too, see :meth:`dagger`.

        >>> assert not Copy(Ty("x")).has_dagger
        """
        return issubclass(self.ar, ComarkovCategory)

    serialised_attrs = ("dom", "cofunc")

    def __new__(cls, dom: monoidal.Ty | None = None, cofunc=None):
        if dom is None or cls is not cls.ar.Cofunction:
            return super().__new__(cls)
        cofunc = list(getattr(  # ty: ignore[invalid-argument-type]
            cofunc, "inside", cofunc))
        if sorted(cofunc) == list(range(len(dom))):
            return cls.ar.Permutation(dom, cofunc)
        if len(dom) == 1 and not any(cofunc):
            return cls.ar.Copy(dom, len(cofunc))
        return super().__new__(cls)

    def __init__(self, dom: monoidal.Ty, cofunc):
        cofunc = list(getattr(cofunc, "inside", cofunc))
        self.cofunc = finset.Cofunction(finset.Function(
            cofunc, finset.Nat(len(cofunc)), finset.Nat(len(dom))))
        cod = dom[:0].tensor(*(dom[i] for i in self.cofunc.inside))
        Box.__init__(
            self, f"Cofunction({list(self.cofunc.inside)})", dom, cod)

    @property
    def is_identity(self) -> bool:
        """ Whether the underlying cofunction is the identity. """
        return list(self.cofunc.inside) == list(range(len(self.dom)))

    @property
    def size(self) -> int:
        """
        The number of copies and discards the cofunction fuses, i.e. of its
        inputs not read exactly once, so that a permutation counts zero.

        >>> X, Y = map(Ty, "XY")
        >>> assert Copy(X).size == Discard(X).size == 1
        >>> assert Cofunction(X @ Y, [0, 0]).size == 2
        >>> assert Cofunction(X @ Y, [1, 0, 0]).size == 1
        """
        counts, _ = self.cofunc.inside.factorise()
        return sum(n != 1 for n in counts)

    def setoid(self):
        if self.is_identity:
            return (), self.dom, self.cod
        return factory_key(type(self)), self.dom, tuple(self.cofunc.inside)

    def to_drawing(self):
        """ Draw the copies of each input, then the permutation. """
        from discopy.drawing import string
        counts, perm = self.cofunc.inside.factorise()
        copies = string.Diagram.id().tensor(*(
            self.Copy(self.dom[j:j + 1], n).to_drawing() if n != 1
            else string.Diagram.id(self.dom[j:j + 1].to_drawing())
            for j, n in enumerate(counts)))
        return copies >> string.Diagram.permutation(perm, [
            self.dom[j:j + 1].to_drawing()
            for j, n in enumerate(counts) for _ in range(n)])

    def to_tree(self) -> dict:
        """
        Serialise a cofunction, see :func:`~discopy.utils.dumps`.

        >>> from discopy.utils import dumps, loads
        >>> X, Y = map(Ty, "XY")
        >>> assert loads(dumps(Cofunction(X @ Y, [1, 0, 0])))\\
        ...     == Cofunction(X @ Y, [1, 0, 0])
        """
        return dict(factory=factory_name(type(self)),
                    dom=self.dom.to_tree(), cofunc=list(self.cofunc.inside))

    @classmethod
    def from_tree(cls, tree: dict) -> Cofunction:
        return cls(from_tree(tree["dom"]), tree["cofunc"])

    def dagger(self) -> Diagram:
        """
        The function of the same list, when the category is also comarkov.

        >>> from discopy import closed
        >>> closed.copydiscard.Copy(closed.copydiscard.Ty("X")).dagger()
        Traceback (most recent call last):
            ...
        discopy.utils.AxiomError: Copy(X) has no dagger: \
closed.copydiscard.Diagram is not a dagger category.
        """
        if not issubclass(self.ar, ComarkovCategory):
            raise AxiomError(messages.NOT_A_DAGGER.format(
                self, factory_name(self.ar)))
        return self.ar.Function(self.dom, list(self.cofunc.inside))

    def fuse(self, other: Cofunction) -> Diagram:
        """
        The composite with another cofunction as one cofunction, i.e. the
        identity diagram when it is the identity.

        Parameters:
            other : The cofunction to compose with.

        >>> X = Ty("X")
        >>> assert Copy(X).fuse(Discard(X) @ X) == Id(X)
        """
        assert_iscomposable(self, other)
        return self.ar.from_cofunction(
            (self.cofunc >> other.cofunc).inside, self.dom)

    def tensor(self, *others):
        """
        Tensoring plumbing with plumbing gives one wider cofunction: a run of
        cofunctions and types coalesces into the cofunction on the disjoint
        union of their underlying :class:`finset.Cofunction
        <discopy.python.finset.Cofunction>`, from which point the layers are
        those of an ordinary :meth:`~discopy.monoidal.Diagram.tensor`.

        >>> X, Y = map(Ty, "XY")
        >>> assert Copy(X).tensor(Y, Discard(X))\\
        ...     == Cofunction(X @ Y @ X, [0, 0, 1])
        """
        cofuncs, dom, plumbing = [self.cofunc], self.dom, 0
        while plumbing < len(others) and (
                isinstance(others[plumbing], monoidal.Ty)
                or isinstance(others[plumbing], Cofunction)
                and self.ar.Layer.is_plumbing_box(others[plumbing])
                or isinstance(others[plumbing], Diagram)
                and not others[plumbing].inside):
            other, plumbing = others[plumbing], plumbing + 1
            typ = other if isinstance(other, monoidal.Ty) else other.dom
            cofuncs.append(other.cofunc if isinstance(other, Cofunction)
                           else finset.Cofunction.id(len(typ)))
            dom = dom @ typ
        result = self if len(cofuncs) == 1 else self.ar.from_cofunction(
            cofuncs[0].tensor(*cofuncs[1:]).inside, dom)
        rest = others[plumbing:]
        return result if not rest else result.ar.tensor(result, *rest)

    def __rmatmul__(self, other):
        if not isinstance(other, monoidal.Ty):
            return super().__rmatmul__(other)
        cofunc = finset.Cofunction.id(len(other)).tensor(self.cofunc)
        return self.Cofunction(other @ self.dom, cofunc.inside)

    def __repr__(self):
        return f"{factory_name(type(self))}"\
            f"({self.dom!r}, {list(self.cofunc.inside)})"

    def __str__(self):
        return f"Cofunction({self.dom}, {list(self.cofunc.inside)})"


Layer.plumbing = (monoidal.Ty, Cofunction)


@Diagram.extend
class Permutation(symmetric.Permutation, Box):
    """
    A permutation in a copy-discard category, i.e. a bijective
    :class:`Cofunction`, registered as a virtual subclass so that it keeps
    the constructor of :class:`~discopy.symmetric.Permutation`.

    Parameters:
        dom (monoidal.Ty) : The domain, i.e. the wires to permute.
        perm : The permutation as a :class:`finset.Permutation` or a list.

    Example
    -------
    >>> X, Y = map(Ty, "XY")
    >>> assert isinstance(Swap(X, Y), Cofunction)
    >>> assert Swap(X, Y) @ Copy(X) == Cofunction(X @ Y @ X, [1, 0, 2, 2])
    """
    cofunc = property(lambda self: finset.Cofunction(finset.Function(
        list(self.perm),
        finset.Nat(len(self.cod)), finset.Nat(len(self.dom)))))
    fuse, tensor = Cofunction.fuse, Cofunction.tensor


Cofunction.register(Permutation)


@Diagram.factory(MarkovCategory.comultiplication)
class Copy(Cofunction):
    """
    The copy of an atomic type :code:`x` some :code:`n` number of times,
    i.e. the :class:`Cofunction` on one wire that ``n`` outputs read.

    Parameters:
        x : The type to copy.
        n : The number of copies, or the cofunction ``[0] * n`` when a
            :class:`Cofunction` constructs or rebuilds it.
    """
    serialised_attrs = ()

    def __init__(self, x: monoidal.Ty, n: int = 2):
        assert_isatomic(x, monoidal.Ty)
        n = getattr(n, "inside", n)
        n = len(n) if isinstance(n, Sized) else index(n)
        if n < 0:
            raise ValueError(f"A copy count is non-negative, got n={n}.")
        name = f"Copy({x}" + ("" if n == 2 else f", {n}") + ")" if n\
            else f"Discard({x})"
        Box.__init__(self, name, dom=x, cod=x ** n,
                     draw_as_spider=True, color="black", drawing_name="")

    @property
    def premises(self) -> dict:
        """
        The atom copied and the number of its copies, see :attr:`rule`.

        Example
        -------
        >>> copy = Copy(Ty("X"), 3)
        >>> assert copy.premises == {"x": Ty("X"), "n": 3}
        >>> assert copy.rule(**copy.premises) == copy
        """
        return {"x": self.dom, "n": len(self.cod)}

    def __new__(cls, x: monoidal.Ty, n: int = 2):
        n = getattr(n, "inside", n)
        n = len(n) if isinstance(n, Sized) else index(n)
        return super().__new__(cls) if n else\
            cls.Discard.__new__(cls.Discard, x)

    def __getnewargs__(self):
        """
        The arguments of :meth:`__new__`, which a pickle needs.

        >>> from pickle import dumps, loads
        >>> X = Ty("X")
        >>> assert loads(dumps(Copy(X))) == Copy(X)
        >>> assert loads(dumps(Discard(X))) == Discard(X)
        """
        return self.dom, len(self.cod)

    @classmethod
    # pylint: disable-next=arguments-differ  # drawn with no boundary
    def strategy(cls, *, types=None):
        """
        Generate two or three copies of an atomic type.

        Parameters:
            types : The strategy to draw the types from, see
                :meth:`atomic_strategy`.
        """
        from hypothesis import strategies as st

        return st.builds(
            cls, cls.atomic_strategy(types), st.sampled_from((2, 3)))

    cofunc = property(lambda self: finset.Cofunction.copy(1, len(self.cod)))

    def to_drawing(self):
        return super(Cofunction, self).to_drawing()

    def __repr__(self):
        return (
            factory_name(type(self)) + f"({repr(self.dom)}, {len(self.cod)})")

    def __str__(self):
        return self.name


@Diagram.factory
class Discard(Copy):
    """
    The discard of an atomic type :code:`x`.

    Parameters:
        x : The type to discard.
    """
    def __init__(self, x: monoidal.Ty, n: int = 0):
        super().__init__(x, n)
        if self.cod:
            raise ValueError(
                f"A discard has no copies, got n={len(self.cod)}.")

    @classmethod
    # pylint: disable-next=arguments-differ  # drawn with no boundary
    def strategy(cls, *, types=None):
        """
        Generate the discard of an atomic type.

        Parameters:
            types : The strategy to draw the types from, see
                :meth:`atomic_strategy`.
        """
        return cls.atomic_strategy(types).map(cls)


@Diagram.extend
class Sum(symmetric.Diagram.Sum, Box):  # ty: ignore[inconsistent-mro]
    """
    A copydiscard sum is a symmetric sum and a copydiscard box.

    Its flags are read off its terms: copying and discarding are linear, so
    that a sum is deterministic when it has at most one term and that term
    is, and affine when it has exactly one and that term is.

    Parameters:
        terms (tuple[Diagram, ...]) : The terms of the formal sum.
        dom (Ty) : The domain of the formal sum.
        cod (Ty) : The codomain of the formal sum.

    Example
    -------
    >>> X = Ty("X")
    >>> f = Box("f", X, X)
    >>> assert Sum((f, )).is_cartesian and not (f + f).is_deterministic
    >>> zero = Sum((), X, X)
    >>> assert zero.is_deterministic and not zero.is_affine
    """
    def __init__(self, terms, dom=None, cod=None):
        super().__init__(terms, dom, cod)
        self.deterministic = len(self.terms) < 2 and all(
            term.is_deterministic for term in self.terms)
        self.affine = len(self.terms) == 1 and self.terms[0].is_affine


@Diagram.extend
class Functor(symmetric.Functor):
    """
    A copy-discard functor is a symmetric functor that preserves copies.

    Parameters:
        ob_map (Mapping[monoidal.Ty, monoidal.Ty]) :
            Map from :class:`monoidal.Ty` to :code:`cod.ob`.
        ar_map (Mapping[Box, Diagram]) : Map from :class:`Box` to :code:`cod`.
        cod (~discopy.abc.Category) :
            The codomain, :code:`Diagram` by default.

    Example
    -------

    We build a functor into python functions.

    >>> X = Ty("X")
    >>> add = Box("add", X @ X, X)
    >>> from discopy import python
    >>> F = Functor({X: int}, {add: lambda a, b: a + b},
    ...             cod=python.Function)
    >>> copy = Copy(X)
    >>> bialgebra_l = copy @ copy >> Id(X) @ Swap(X, X) @ Id(X) >> add @ add
    >>> bialgebra_r = add >> copy
    >>> assert F(bialgebra_l)(54, 46) == F(bialgebra_r)(54, 46)

    >>> Equation(bialgebra_l, bialgebra_r, symbol="=").draw(
    ...     doctest="docs/_static/copydiscard/bialgebra.svg")

    .. image:: /_static/copydiscard/bialgebra.svg
    """
    dom = cod = Diagram
    requires = MarkovCategory

    def __call__(self, other):
        if isinstance(other, Cofunction) and other.rule is None\
                and not isinstance(other, symmetric.Permutation):
            return self.cod.cofunction(
                list(other.cofunc.inside), list(map(self, other.dom)))
        result = super().__call__(other)
        if isinstance(other, Box) and other.args\
                and isinstance(result, Box) and result.args:
            return other.flagged(result)
        return result


Box.__init__.__signature__ = Signature((
    Parameter("self", Parameter.POSITIONAL_ONLY), *cat.parameters(Box)))

Map = combinatorial.Map[Diagram]

Hypergraph = cospan.hypergraph.Hypergraph[Diagram]
Id = Diagram.id


@Diagram.extend
class Equation(symmetric.Equation):
    """ The :class:`symmetric.Equation` of copy-discard diagrams. """
    up_to = staticmethod(cat.termwise(Diagram.to_hypergraph))


class TermBase(symmetric.TermBase):
    """
    A term of a category with copies and discards, i.e. of the kappa
    calculus with contraction and weakening: a
    :class:`~discopy.symmetric.TermBase` where a variable occurs any number
    of times. The context of a term is its distinct free variables in the
    order of their first occurrence: an :class:`Application` copies the
    ones its function and its argument share, a :class:`Kappa` discards
    the ones its body does not use.

    Nothing is assumed of a box: a discard need not be natural, so that a
    statement whose variable is not used stays, as does one whose variable
    is used twice, a copy of the output of a box being no two boxes. Beta
    reduction only inlines a variable used exactly once, and a term
    evaluates to a diagram up to the axioms of copy-discard categories,
    see :class:`Equation`.

    Example
    -------
    >>> X, Y = map(Ty, "XY")
    >>> f, g = Box("f", X, Y), Box("g", Y @ Y, X)
    >>> diagram = Diagram.copy(X) >> f @ f >> g
    >>> print(diagram.to_term())
    X(lambda x0: g(f(x0), f(x0)))
    >>> assert Equation(diagram.to_term().eval(), diagram)

    >>> shared = f >> Diagram.copy(Y) >> g
    >>> print(shared.to_term().normal_form())
    X(lambda x0: let(f(x0), lambda x1: g(x1, x1)))
    >>> unused = f @ X >> Diagram.discard(Y) @ X
    >>> print(unused.to_term().normal_form())
    (X @ X)(lambda x0, x1: let(f(x0), lambda x2: x1, offset=0))
    >>> assert Equation(unused.to_term().eval(), unused)
    >>> assert not Equation(unused, Diagram.discard(X) @ X)
    """
    arrow = Diagram
    strategy = classmethod(symmetric.TermBase.strategy.__func__)

    @classmethod
    def rewire(cls, box, arguments):
        """ A cofunction is read as its inputs, copied and discarded. """
        return [arguments[i] for i in box.cofunc.inside]\
            if isinstance(box, Cofunction) else super().rewire(box, arguments)

    @staticmethod
    def wire(functor, wiring, dom):
        """
        The image under a functor of the wiring from a type to its wires
        at the given indices: that of their cofunction in its domain, which
        copies and discards them.
        """
        return functor(functor.dom.from_cofunction(wiring, dom))

    @axiom
    def eta(cls, term: Self) -> AbstractEquation:
        """
        Eta expansion: a term and its expansion evaluate to diagrams equal
        up to the axioms of copy-discard categories.
        """
        return Equation(term.expand().eval(), term.eval())


@TermBase.extend
class Application(TermBase, symmetric.Application):
    """
    The application of a term to an argument with no stack: the variables
    they share are copied, and their context is that of the function with
    the variables of the argument where its stack was, each one where it
    first occurs.

    Parameters:
        func : The term that is applied.
        arg : The argument, a term with no stack.

    Example
    -------
    >>> X, Y = map(Ty, "XY")
    >>> g, a = Constant(Box("g", X @ X, Y)), Variable("a", X)
    >>> assert g(a, a).freevars == [a] and g(a, a).dom == X
    >>> assert g(a, a).eval() == Copy(X) >> g.box
    """
    @staticmethod
    def share(*contexts):
        """ The distinct free variables of terms side by side. """
        return list(dict.fromkeys(x for context in contexts for x in context))

    def eval(self, functor=None):
        functor = self.identity(functor)
        left, _, right = self.func.context
        stack = list(range(len(self.stack)))
        before, _, after = self.context
        source = before + stack + after
        wiring = [source.index(wire)
                  for wire in left + self.arg.freevars + stack + right]
        return self.wire(functor, wiring, self.dom) >> super().eval(functor)


@TermBase.extend
class Kappa(TermBase, symmetric.Kappa):
    """
    The abstraction of some ``variables`` in a ``body``, in any order and
    whether it uses them or not: the ones it does not use are discarded.

    Parameters:
        variables : The variables to bind, in the order of the stack.
        body : The term in which they are bound.
        offset : The number of free variables left of the stack, needed
            when nothing says where it is: no stack in the body, which
            uses none of the variables.

    Example
    -------
    >>> X, Y = map(Ty, "XY")
    >>> f, a, b = Constant(Box("f", X, Y)), Variable("a", X), Variable("b", Y)
    >>> term = Kappa((b, a), f(a))
    >>> assert term == (Y @ X)(lambda b, a: f(a))
    >>> assert term.eval() == Discard(Y) @ f.box
    >>> print(Kappa((b, ), f(a), 1))
    Y(lambda b: f(a), offset=1)
    >>> assert Kappa((b, ), f(a), 1).eval() == X @ Discard(Y) >> f.box
    >>> Kappa((a, a), f(a))
    Traceback (most recent call last):
        ...
    ValueError: Expected distinct variables to bind in f(a), got a, a.
    """
    unbound = messages.NOT_DISTINCT

    @staticmethod
    def binds(variables, body):
        """ Whether the variables are distinct: a body need not use them. """
        # pylint: disable=unused-argument  # a discarded variable is not used
        return len(set(variables)) == len(variables)

    def canonical_form(self):
        """
        Discard a bound input directly when a statement ignores its alias.
        The abstraction keeps the input and the position of its stack.

        >>> X = Ty("X")
        >>> term = (X @ X)(lambda a, b: let(a, lambda c: b, 0))
        >>> assert term.canonical_form() == (X @ X)(lambda a, b: b)
        """
        def strip(body):
            if not isinstance(body, monoidal.Let):
                return body
            func = body.func
            inner = strip(func.body)
            if body.arg in self.variables and func.head not in inner.freevars:
                return inner
            if inner is func.body:
                return body
            return type(body)(self.bind(
                func.variables, inner, func.offset), body.arg)

        term = super().canonical_form()
        result = self.bind(self.variables, strip(term.body), self.offset)
        return result if result.context == self.context else term


@TermBase.extend
class Let:
    """
    The statement ``let x = c in e`` of a category with copies and
    discards, see :class:`~discopy.monoidal.Let`. A variable may be
    copied freely, but inlining a box requires exactly one use of its
    output: copying the output must not duplicate the box.

    Parameters:
        func : The kappa of the variables over the body.
        arg : The expression.

    Example
    -------
    >>> X, Y = map(Ty, "XY")
    >>> f, g = Constant(Box("f", X, Y)), Constant(Box("g", Y @ Y, X))
    >>> term = let(f(Variable("a", X)), lambda b: g(b, b))
    >>> assert term.normal_form() == term
    """
    @staticmethod
    def contractible(func, arg):
        """
        Whether a symmetric redex binds a variable to another variable
        or uses its expression exactly once.
        """
        return symmetric.TermBase.Let.contractible(func, arg)\
            and (isinstance(arg, cat.Variable)
                 or func.body.count(func.head) == 1)


@TermBase.extend
@dataclass
class Sampler(symmetric.Sampler):
    """
    Samples a term of a category with copies and discards as a
    :class:`~discopy.symmetric.Sampler` does, each subterm using its
    variables in an order of its own, one of them twice or not at all.

    Example
    -------
    >>> X, Y = map(Ty, "XY")
    >>> v, w = Variable("v", X), Variable("w", X)
    >>> print(Sampler(TermBase, iter([0, 0, 1]), [X], "a").state(Y, (v, w)))
    c0(v, w, v)
    >>> print(Sampler(TermBase, iter([0, 1, 2]), [X], "a").state(Y, (v, w)))
    c0(v)
    """
    def shuffle(self, bound):
        """ A rotation of the variables with the first copied or dropped. """
        bound = super().shuffle(bound)
        kind = self.choose(range(4)) if bound else 0
        return bound + bound[:1] if kind == 1\
            else bound[1:] if kind == 2 else bound


Diagram.TermBase = Diagram.ob.TermBase = TermBase


Bubble = Box.from_args

export(__name__)
