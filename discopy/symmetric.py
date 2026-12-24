# -*- coding: utf-8 -*-

"""
The free `symmetric category
<https://ncatlab.org/nlab/show/symmetric+monoidal+category>`_, i.e. diagrams
with swaps.

Summary
-------

.. autosummary::
    :template: class.rst
    :nosignatures:
    :toctree:

    Ty
    Nat
    Permutation
    Layer
    Diagram
    Box
    Swap
    SwapSliding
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

A symmetric diagram with exactly one output reads as a term of the linear kappa
calculus, see :class:`TermBase`: a swap is the order of the variables, and the
term evaluates back to the diagram up to the axioms of :class:`Diagram`.

>>> X, Y = map(Ty, "XY")
>>> diagram = Swap(X, Y) >> Box("f", Y @ X, X)
>>> print(diagram.to_term())
(X @ Y)(lambda x0, x1: f(x1, x0))
>>> assert Equation(diagram.to_term().eval(), diagram)
"""

from __future__ import annotations

import functools
import operator

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import ClassVar, Self

from discopy import (
    cat, monoidal, balanced, combinatorial, messages, rewrite)
from discopy import cospan
from discopy.abc import (
    BalancedCategory, ClosedMonoidalCategory, ClosedSymmetricCategory,
    CompactCategory, MonoidalCategory, PivotalCategory, RibbonCategory,
    RigidCategory, SpacialCategory, SymmetricCategory)

from discopy.testable import (
    FUEL, Axiom, Equation as AbstractEquation, Rule, axiom)
from discopy.cat import category, Structural
from discopy.monoidal import (  # noqa: F401  pylint: disable=unused-import
    Wire, let)
from discopy.python import finset
from discopy.utils import (
    export,
    AxiomError, BinaryBoxConstructor, assert_iscomposable, assert_isinstance,
    classproperty, factory_key, factory_name, from_tree)


class Layer(monoidal.Layer):
    """
    A tensor product of generators and non-empty plumbing, where plumbing is a
    type when it is the identity and a :class:`Permutation` otherwise.
    :class:`Swap` is the permutation ``[1, 0]`` on two atomic wires.

    Plumbing components are coalesced, so a permutation given between two
    types becomes one permutation. Generators can be consecutive. An
    identity permutation is stored as its type, hence a layer with a single
    permutation always permutes: the identity is the empty diagram, not a
    layer.

    A layer with no crossing is stored exactly as a
    :class:`~discopy.monoidal.Layer`.

    Parameters:
        inside : Generators and plumbing, with at least one generator or one
                 non-identity permutation.

    Examples
    --------
    >>> X, Y = map(Ty, "XY")
    >>> f, perm = Box("f", X, Y), Permutation(X @ Y, [1, 0])
    >>> assert Layer(X, f, Y).boxes_or_types == (X, f, Y)
    >>> assert Layer(X, f, perm).boxes_or_types == (X, f, perm)
    >>> assert Layer(X, perm, Y) == Layer(Permutation(X @ X @ Y @ Y,
    ...     [0, 2, 1, 3]))

    Forgetting the distinction between plumbing and generators, a
    permutation is one more box of the layer: :attr:`boxes`,
    :attr:`boxes_and_offsets` and the rewrites indexed by them count it as
    one.

    >>> assert Layer(X, f, perm).boxes_and_offsets == [(f, 1), (perm, 2)]
    """


@category
class Diagram(balanced.Diagram, SymmetricCategory):
    """
    A symmetric diagram is a balanced diagram with :class:`Swap` boxes.

    Parameters:
        inside(Layer) : The layers inside the diagram.
        dom (monoidal.Ty) : The domain of the diagram, i.e. its input.
        cod (monoidal.Ty) : The codomain of the diagram, i.e. its output.

    Note
    ----
    Equality and hashing of symmetric diagrams is always syntactic: two
    diagrams are equal if and only if they are built from the same layers.
    To compare diagrams up to hypergraph isomorphism (swaps, spider fusion,
    trace plumbing) use ``from discopy.symmetric import Equation``, i.e. the
    :class:`Equation` whose :attr:`~Equation.up_to` is :attr:`to_hypergraph`.

    >>> X, Y = map(Ty, "XY")
    >>> a = Swap(X, Y) >> Swap(Y, X)
    >>> assert a != Id(X @ Y)
    >>> assert Equation(a, Id(X @ Y))

    Note
    ----
    Symmetric diagrams can be defined using the standard syntax for functions.

    >>> X = Ty("X")
    >>> f = Box("f", X @ X, X)
    >>> g = Box("g", X, X @ X)

    >>> @Diagram.from_callable(X @ X @ X, X @ X @ X)
    ... def diagram(x0, x1, x2):
    ...     x3 = f(x2, x0)
    ...     x4, x5 = g(x1)
    ...     return x5, x3, x4
    >>> diagram.draw(wire_labels=False,
    ...              doctest="docs/_static/symmetric/decorator.svg")

    .. image:: /_static/symmetric/decorator.svg
        :align: center

    Every variable must be used exactly once or this will raise an error.

    >>> from pytest import raises
    >>> from discopy.utils import AxiomError

    >>> with raises(AxiomError) as err:
    ...     Diagram.from_callable(X, X @ X)(lambda x: (x, x))
    >>> print(err.value)
    This wiring is no morphism of symmetric.Diagram: each spider needs one \
producer and one consumer.

    >>> with raises(AxiomError) as err:
    ...     Diagram.from_callable(X, Ty())(lambda x: ())
    >>> print(err.value)
    This wiring is no morphism of symmetric.Diagram: each spider needs one \
producer and one consumer.

    Note
    ----
    The swaps of atomic types are generated by :attr:`Swap`, which every
    subclass decorated with :func:`category` builds as its own subclass of
    :class:`Swap`. It is the braid of a symmetric category, i.e.
    :attr:`braided.Diagram.Braid` reads it:

    >>> @category
    ... class Shuffle(Diagram): ...
    >>> assert issubclass(Shuffle.Swap, Swap)
    >>> assert issubclass(Shuffle.Swap, Shuffle)
    >>> assert Shuffle.Braid is Shuffle.Swap

    .. rubric:: The Yang-Baxter equation

    Also called the third Reidemeister move, it is a special case of the
    naturality of the swap, see
    :meth:`~discopy.abc.BraidedCategory.braid_sliding`:

    >>> X, Y, Z = map(Ty, "XYZ")
    >>> yang_baxter_left = Swap(X, Y) @ Z >> Y @ Swap(X, Z) >> Swap(Y, Z) @ X
    >>> yang_baxter_right = X @ Swap(Y, Z) >> Swap(X, Z) @ Y >> Z @ Swap(X, Y)
    >>> assert Equation(yang_baxter_left, yang_baxter_right)

    Both sides foliate to the same single permutation.

    >>> yang_baxter_middle = yang_baxter_left.foliation()
    >>> assert yang_baxter_middle == yang_baxter_right.foliation()
    >>> assert yang_baxter_middle == Permutation(X @ Y @ Z, [2, 1, 0])
    >>> Equation(yang_baxter_left, yang_baxter_middle, yang_baxter_right).draw(
    ...     doctest="docs/_static/symmetric/yang-baxter.svg", figsize=(5, 2))

    .. image:: /_static/symmetric/yang-baxter.svg
        :align: center
    """
    # A hypergraph is faithful from symmetric categories on.
    interchanging = SymmetricCategory.interchanging
    disjoint_interchange = monoidal.Diagram.disjoint_interchange.inapplicable(
        messages.SYMMETRIC_INTERCHANGE)
    dagger_monoidality = MonoidalCategory.dagger_monoidality
    dagger_monoidality_symmetric = MonoidalCategory.dagger_monoidality\
        .weaken(within=SymmetricCategory)
    braid_sliding = SymmetricCategory.braid_sliding
    braiding = SymmetricCategory.braiding
    atomic_inverse_braid = SymmetricCategory.atomic_inverse_braid
    twist_sliding = BalancedCategory.twist_sliding
    double_twisting = BalancedCategory.double_twisting

    Box: ClassVar[type["balanced.Box"]]
    Functor: ClassVar[type["Functor"]]
    Swap: ClassVar[type["Swap"]]
    Permutation: ClassVar[type["Permutation"]]
    Sum: ClassVar[type["balanced.Sum"]]
    Braid = classproperty(lambda cls: cls.Swap)
    Plumbing = None
    Layer = Layer
    Twist = classmethod(lambda cls, dom: cls.id(dom))

    @classmethod
    def strategy(  # pylint: disable=arguments-differ,too-many-arguments
            # terminal strategy: declares its own keyword-only bounds
            cls, *, dom=None, cod=None, fuel=FUEL, within=None,
            locations=False):
        """
        Draw a diagram by one of two ways: :meth:`search`, the derivation from
        the rules of the category, or :meth:`quotient_strategy`, the downgrade
        of its combinatorial representation, which draws larger diagrams in
        one go.
        A morphism premise of the search is drawn by this strategy in turn,
        so a derived diagram can contain a sampled one. A search ``within``
        the rules of a weaker structure is not mixed with the sample, which
        has all the structure of the category.

        Parameters are those of :meth:`search`, but ``locations``, which
        raises :class:`NotImplementedError` when true, see
        :meth:`~discopy.monoidal.Box.strategy`.

        >>> from hypothesis import find
        >>> X = Ty("X")
        >>> diagram = find(Diagram.strategy(dom=X, cod=X),
        ...                lambda d: len(d.boxes) > 1)
        >>> assert (diagram.dom, diagram.cod) == (X, X)
        """
        from hypothesis import strategies as st

        if locations:
            raise NotImplementedError(messages.SYMMETRIC_INTERCHANGE)
        derivations = cls.search(dom=dom, cod=cod, fuel=fuel, within=within)
        if within is not None:
            return derivations
        return st.one_of(derivations, cls.quotient_strategy(
            dom=dom, cod=cod, fuel=fuel))

    @classmethod
    def quotient_strategy(cls, *, dom=None, cod=None, fuel=FUEL):
        """
        Sample symmetric diagrams through their quotient: a combinatorial map
        drawn by :meth:`~discopy.combinatorial.Map.strategy` with at most
        ``fuel + 1``
        boxes, monogamous unless the category has cups and caps, downgraded
        with :meth:`~discopy.combinatorial.Map.to_diagram`, which makes its
        cycles
        explicit as traces and its crossings as swaps.
        """
        factory = combinatorial.Map[cls]  # ty: ignore[invalid-type-form]
        return factory.strategy(
            dom=dom, cod=cod, max_leaves=fuel + 1).map(
                lambda graph: graph.to_diagram())

    @classmethod
    def swap(cls, left: monoidal.Ty, right: monoidal.Ty) -> Diagram:
        """
        The diagram that swaps the ``left`` and ``right`` wires.

        Parameters:
            left : The type at the top left and bottom right.
            right : The type at the top right and bottom left.

        Note
        ----
        This calls :func:`balanced.hexagon` and :attr:`Swap`.

        Example
        -------
        >>> X, Y = Ty("X"), Ty("Y")
        >>> assert Diagram.swap(X, Y)[::-1] == Diagram.swap(Y, X)
        >>> assert Diagram.swap(Ty(), X) == Id(X) == Diagram.swap(X, Ty())
        """
        return cls.braid(left, right)  # ty: ignore[invalid-return-type]

    @classmethod
    def nat(cls, n: int) -> monoidal.Ty:
        """
        The default boundary of a permutation of ``n`` wires: the natural
        number ``n`` of the level, when it is a type of the category. A
        category whose objects say more than a number of wires, e.g. the
        dimensions of :class:`tensor.Diagram`, needs the boundary given.

        Example
        -------
        >>> assert Diagram.nat(2) == Ty.Nat(2)
        >>> from discopy.tensor import Diagram as TensorDiagram
        >>> TensorDiagram.nat(2)
        Traceback (most recent call last):
        ...
        TypeError: tensor.Diagram has no default boundary for a \
permutation of 2 wires: give its types, the doms of permutation or the dom \
of from_permutation.
        """
        if not issubclass(cls.ob.Nat, cls.ob):
            raise TypeError(messages.PERMUTATION_NEEDS_DOM.format(
                factory_name(cls), n))
        return cls.ob.Nat(n)

    @classmethod
    def permutation(
            cls, xs: Sequence[int],
            doms: Sequence[monoidal.Ty] | monoidal.Nat | None = None
    ) -> Diagram:
        """
        The diagram that permutes the types in ``doms``, one block each: a
        native :class:`Permutation` of their wires when the category has
        one, see :meth:`from_permutation`, a composition of swaps otherwise,
        see :meth:`Permutation.to_swaps`.

        Parameters:
            xs : A permutation, as a sequence of integers or a
                 :class:`finset.Permutation`.
            doms : A sequence of types of the same length as :code:`xs`,
                   default is :code:`nat(len(xs))`,
                   see :meth:`nat`.

        Example
        -------
        >>> X, Y, Z = map(Ty, "XYZ")
        >>> assert Diagram.permutation([1, 0], [X @ Y, Z])\\
        ...     == Permutation(X @ Y @ Z, [2, 0, 1])
        >>> assert Diagram.permutation([0, 1], [X @ Y, Z]) == Id(X @ Y @ Z)
        """

        types = cls.nat(len(xs)) if doms is None else doms
        size = len(types)
        nat = types if isinstance(types, monoidal.Nat)\
            else next(iter(types), None)
        unit = type(nat)() if isinstance(nat, monoidal.Nat)\
            else cls.ob() if nat is None else nat.id(nat.dom)
        tensor = lambda tys: unit.tensor(*tys)
        dom = tensor(types)

        xs = finset.Permutation(xs, size)
        if xs.is_identity:
            return cls.id(dom)
        if cls.Permutation.ar is cls:
            sizes = [1] * size if isinstance(types, monoidal.Nat)\
                else [len(typ) for typ in types]
            return cls.Permutation(dom, finset.Permutation(
                finset.Function.permutation(xs, sizes)).dagger())
        return cls.swaps(xs, types)

    @classmethod
    def swaps(
            cls, xs: Sequence[int],
            doms: Sequence[monoidal.Ty] | monoidal.Nat | None = None
    ) -> Diagram:
        """
        The composition of swaps that permutes the types in ``doms``, one
        block each, see :meth:`permutation`.

        Parameters:
            xs : A permutation, as a sequence of integers or a
                 :class:`finset.Permutation`.
            doms : A sequence of types of the same length as :code:`xs`,
                   default is :code:`nat(len(xs))`,
                   see :meth:`nat`.

        Example
        -------
        >>> X, Y, Z = map(Ty, "XYZ")
        >>> assert Equation(Diagram.swaps([1, 2, 0], [X, Y, Z]),
        ...                 Permutation(X @ Y @ Z, [1, 2, 0]))
        """
        types = cls.nat(len(xs)) if doms is None else doms
        size = len(types)
        nat = types if isinstance(types, monoidal.Nat)\
            else next(iter(types), None)
        unit = type(nat)() if isinstance(nat, monoidal.Nat)\
            else cls.ob() if nat is None else nat.id(nat.dom)
        tensor = lambda tys: unit.tensor(*tys)
        xs = finset.Permutation(xs, size)
        if xs.is_identity:
            return cls.id(tensor(types))
        i = xs[0]
        left, head, right = (
            types[slice]
            for slice in (
                slice(0, i), i, slice(i + 1, None)
            )
        )
        rest = (left @ right if isinstance(types, monoidal.Ty)
                else left + right)  # ty: ignore[unsupported-operator]
        return cls.swap(
            tensor(left), head  # ty: ignore[invalid-argument-type]
        ) @ tensor(right) >> head @ cls.swaps(
            [x - 1 if x > i else x for x in xs[1:]], rest)

    @classmethod
    def from_permutation(
            cls, perm: Sequence[int], dom: monoidal.Ty | None = None
    ) -> Diagram:
        """
        The :meth:`permutation` of the wires of ``dom``, one block each.

        Parameters:
            perm : A permutation, as a sequence of integers or a
                   :class:`finset.Permutation`.
            dom : A type of the same length as :code:`perm`,
                  default is :code:`nat(len(perm))`,
                  see :meth:`nat`.

        Examples
        --------
        >>> X, Y, Z = map(Ty, "XYZ")
        >>> assert Diagram.from_permutation([1, 2, 0], X @ Y @ Z)\\
        ...     == Permutation(X @ Y @ Z, [1, 2, 0])
        """
        dom = cls.nat(len(perm)) if dom is None else dom
        perm = finset.Permutation(perm, len(dom))
        if perm.is_identity:
            return cls.id(dom)
        if cls.Permutation.ar is cls:
            return cls.Permutation(dom, perm)
        return cls.permutation(perm, dom)

    def permute(self, *xs: int) -> Diagram:
        """
        Post-compose with a permutation written as the historical swap
        decomposition, i.e. its :meth:`swaps`, one transposition each. Use
        :meth:`permutation` or :meth:`from_permutation` to construct a
        native :class:`Permutation` box.

        Parameters:
            xs : A list of integers representing a permutation.

        Examples
        --------
        >>> X, Y, Z = map(Ty, "XYZ")
        >>> diagram = Id(X @ Y @ Z).permute(2, 0, 1)
        >>> assert diagram.cod == Z @ X @ Y
        >>> assert len(diagram) == 2
        """
        return self >> self.swaps(list(xs), self.cod)

    def simplify(self):
        """ Simplify by translating back and forth to hypergraph. """
        return self.to_hypergraph().to_diagram()

    def to_permutation(self) -> Permutation:
        """
        The one permutation a diagram of permutations alone composes to,
        each layer of it widened to one permutation, see :meth:`tensor`.

        >>> X = Ty("X")
        >>> diagram = Swap(X, X) @ X >> X @ Swap(X, X)
        >>> assert diagram.to_permutation() == Permutation(X ** 3, [1, 2, 0])
        >>> assert Id(X).to_permutation() == Permutation(X, [0])
        """
        perm = list(range(len(self.dom)))
        for layer in self.inside:
            box = functools.reduce(operator.matmul, layer.boxes_or_types)
            perm = [perm[k] for k in box.perm]
        return self.ar.Permutation(self.dom, perm)

    def passing(self, i: int, j: int) -> tuple[rewrite.Rewrite, bool] | None:
        """
        As :meth:`monoidal.Diagram.passing <discopy.monoidal.Diagram.passing>`,
        with the permutations between the two boxes: one of them slides
        through, see :class:`SwapSliding`, or when neither can, the
        permutations are split, see :meth:`split`. A box with no wire on the
        side of the other, nested in its wires in the next layer, moves to
        the end of them through a double swap inserted on its other side,
        see :class:`~discopy.rewrite.Substitution`; for a box with no wire
        at all, the double swap moves the wires on its left past it. The
        boxes do not pass each other yet.

        Parameters:
            i : The upper box.
            j : The lower box.

        Example
        -------
        >>> X = Ty("X")
        >>> f, g = Box("f", X, X), Box("g", X, X)
        >>> step, passed = (f @ X >> Swap(X, X) >> X @ g).passing(0, 2)
        >>> print(step)
        SwapSliding(f, Swap(X, X), 0) >> X @ g
        >>> assert not passed
        """
        if j == i + 1:
            passed = super().passing(i, j)
            if passed is not None or self.boxes[i].cod and self.boxes[j].dom:
                return passed
            k = i if not self.boxes[i].cod else j
            box, offset = self.boxes[k], self.offsets[k]
            wires = box.dom if k == i else box.cod
            dom = self[k].dom if k == i else self[k].cod
            legs = range(offset, offset + len(wires)) if wires\
                else range(offset)
            first = self.ar.Permutation(dom, [
                w for w in range(len(dom)) if w not in legs] + list(legs))
            at = k if k == i else k + 1
            result = rewrite.Substitution(
                self[at:at], first >> first.dagger()).whisker(
                    left=self[:at], right=self[at:])
            return result >> SwapSliding.at(
                result.cod, k + 2 if k == i else k, down=k != i), False
        for k, down in ((i, True), (j, False)):
            try:
                return SwapSliding.at(self, k, down=down), False
            except AxiomError:
                continue
        split = self.split(i, j)
        return None if split is None else (split, False)

    def split(self, i: int, j: int) -> rewrite.Rewrite | None:
        """
        The rewrite that brings the box at layer ``j`` right under the box
        at layer ``i`` of a diagram with one box in each layer, when there
        are only permutations between them and neither slides through them,
        their wires on either side not being together: the permutations are
        fused and written again as two, one that keeps the outputs of box
        ``i`` together and one the inputs of box ``j``, i.e. a double swap
        inserted, see :class:`~discopy.rewrite.Substitution`, then the boxes
        slide through them, see :class:`SwapSliding`.
        None if the boxes share a wire.

        Parameters:
            i : The upper box.
            j : The lower box.

        Example
        -------
        >>> X = Ty("X")
        >>> f, g = Box("f", Ty(), X @ X), Box("g", X @ X, Ty())
        >>> diagram = f @ X ** 4 >> Permutation(X ** 6, [0, 2, 1, 4, 3, 5])\\
        ...     >> X ** 3 @ g @ X
        >>> rewrite = diagram.split(0, 2)
        >>> for layer in rewrite.inside:  # doctest: +NORMALIZE_WHITESPACE
        ...     print(*layer.steps)
        Substitution()
        SwapSliding(f,
            Permutation(X @ X @ X @ X @ X @ X, [0, 1, 2, 4, 3, 5]), 0)
        SwapSliding(g,
            Permutation(X @ X @ X @ X, [0, 2, 1, 3]), 3, j=3)[::-1]
        >>> print(rewrite.cod[1:3])
        f @ X @ X @ X @ X >> X @ X @ X @ g @ X
        >>> assert rewrite.cod.to_hypergraph() == diagram.to_hypergraph()
        >>> shared = f @ X >> Permutation(X ** 3, [0, 2, 1]) >> g @ X
        >>> assert shared.split(0, 2) is None
        """
        dom, perm = self[i + 1:j].dom, list(
            self[i + 1:j].to_permutation().perm)
        upper = list(range(self.offsets[i], self.offsets[i] + len(
            self.boxes[i].cod)))
        lower = perm[self.offsets[j]:self.offsets[j] + len(self.boxes[j].dom)]
        if set(upper) & set(lower):
            return None
        rest = [w for w in perm if w not in upper]
        k = sum(w not in upper for w in perm[:min(
            (perm.index(w) for w in upper), default=0)])
        middle = rest[:k] + upper + rest[k:]
        first = self.ar.Permutation(dom, middle)
        second = self.ar.Permutation(
            first.cod, [middle.index(w) for w in perm])
        result = rewrite.Substitution(self[i + 1:j], first >> second).whisker(
            left=self[:i + 1], right=self[j:])
        below = i + 1 + len(first) + len(second)
        if len(first):
            step = SwapSliding.at(result.cod, i)
            below += len(step.cod) - len(step.dom)
            result >>= step
        if len(second):
            result >>= SwapSliding.at(result.cod, below, down=False)
        return result

    def depth(self):
        """
        The depth of a symmetric diagram.

        Examples
        --------
        >>> X = Ty("X")
        >>> f = Box("f", X, X)
        >>> assert Id(X).depth() == Id().depth() == 0
        >>> assert f.depth() == (f @ f).depth() == 1
        >>> assert (f @ f >> Swap(X, X)).depth() == 1
        >>> assert (f >> f).depth() == 2 and (f >> f >> f).depth() == 3
        """
        return self.to_hypergraph().depth()

    hypergraph_section = monoidal.Diagram.hypergraph_section


@Diagram.factory(SymmetricCategory.permuting)
class Permutation(Structural, Diagram.Box):
    """
    A permutation box, i.e. a :class:`Box` that reorders its input wires.

    A permutation holds a :class:`~discopy.python.finset.Permutation` ``perm``
    as attribute, with the convention that output wire ``i`` comes from input
    wire ``perm[i]``, i.e. ``cod[i] == dom[perm[i]]``.

    A :class:`Layer` stores it as plumbing rather than as a generator, and the
    identity permutation is the identity diagram. The transposition ``[1, 0]``
    on two atomic wires constructs a :class:`Swap`. Other permutations draw as
    a single band of crossing wires rather than a staircase of swaps.

    Parameters:
        dom : The domain, i.e. the wires to permute.
        perm : The permutation as a :class:`finset.Permutation`, a list or
            any iterable, which is read once into a list unless it is a
            sequence.

    Examples
    --------
    >>> X, Y, Z, W = map(Ty, "XYZW")
    >>> perm = Permutation(X @ Y @ Z, [1, 2, 0])
    >>> assert perm.cod == Y @ Z @ X
    >>> assert perm.dagger() == Permutation(Y @ Z @ X, [2, 0, 1])
    >>> assert Equation(perm >> perm.dagger(), Id(X @ Y @ Z))
    >>> assert perm @ Id(W) == Permutation(X @ Y @ Z @ W, [1, 2, 0, 3])
    >>> assert Permutation(X @ Y, [1, 0]) == Swap(X, Y)
    >>> assert Permutation(X @ Y, [0, 1]) == Id(X @ Y)
    >>> assert Permutation(X @ Y, iter([1, 0])) == Swap(X, Y)

    Writing permutations by hand keeps swap-heavy diagrams compact: a whole
    permutation occupies a single layer rather than a quadratic staircase of
    swaps. Reversing four wires before a single layer of boxes is a
    permutation layer followed by a box layer.

    >>> f0, f1 = Box("f0", W, X), Box("f1", Z, Y)
    >>> g0, g1 = Box("g0", Y, Z), Box("g1", X, W)
    >>> reverse = Permutation(X @ Y @ Z @ W, [3, 2, 1, 0])
    >>> diagram = reverse >> f0 @ f1 @ g0 @ g1
    >>> diagram.depth()
    1
    >>> diagram.draw(
    ...     doctest="docs/_static/symmetric/foliation.svg", figsize=(4, 4))

    .. image:: /_static/symmetric/foliation.svg
        :align: center
    """
    serialised_attrs = ("dom", "perm")

    def __new__(cls, dom: monoidal.Ty | None = None,
                perm: Iterable[int] | None = None):
        listed = finset.Permutation(perm, len(dom))\
            if isinstance(dom, monoidal.Ty) and perm is not None\
            and not isinstance(perm, Sequence | monoidal.Ty) else None
        perm = perm if listed is None else listed
        factory = cls.ar.Swap\
            if dom is not None and cls is not cls.ar.Swap\
            and isinstance(perm, Sequence)\
            and finset.Permutation.is_swap(perm) else cls
        result = super(Permutation, factory).__new__(factory)
        if listed is not None:
            result.perm = listed
        return result

    def __init__(self, dom: monoidal.Ty, perm: Iterable[int]):
        self.perm = finset.Permutation(
            perm if isinstance(perm, Sequence) else self.perm, len(dom))
        cod = dom[:0].tensor(*(dom[i] for i in self.perm))
        name = f"Permutation({list(self.perm)})"
        super().__init__(
            name, dom, cod, drawing_name=name,
            draw_as_wires=True, draw_as_permutation=True,
            permutation_indices=tuple(self.perm))

    @classmethod
    # pylint: disable-next=arguments-differ  # drawn with no boundary
    def strategy(cls, *, types=None):
        """
        Generate a permutation of two or three atomic types, other than the
        identity, which is no box.

        Parameters:
            types : The strategy to draw the types from, see
                :meth:`atomic_strategy`.
        """
        from hypothesis import strategies as st

        def permutations(dom):
            return st.permutations(range(len(dom))).map(
                lambda perm: cls(dom, perm))

        atoms = st.lists(cls.atomic_strategy(types), min_size=2, max_size=3)
        return atoms.map(lambda xs: xs[0].tensor(*xs[1:])).flatmap(
            permutations).filter(lambda perm: not perm.is_identity)

    @property
    def is_identity(self) -> bool:
        """
        Whether the underlying permutation is the identity.

        >>> assert Permutation(Ty("X", "Y"), [0, 1]).is_identity
        """
        return self.perm.is_identity

    @property
    def size(self) -> int:
        """ Structural permutations are not generator boxes in a layer. """
        return 0

    def setoid(self):
        if self.is_identity:
            return (), self.dom, self.cod
        return factory_key(type(self)), self.dom, tuple(self.perm)

    def to_drawing(self):
        """ Draw as a compact band, or as wires for the identity. """
        from discopy.drawing import string
        return string.Diagram.id(self.dom) if self.is_identity\
            else string.Diagram.from_box(self)

    def to_swaps(self) -> Diagram:
        """
        The same permutation built as a composition of swaps.

        >>> X, Y, Z = map(Ty, "XYZ")
        >>> perm = Permutation(X @ Y @ Z, [1, 2, 0])
        >>> assert Equation(perm.to_swaps(), perm)
        """
        doms = self.dom if isinstance(self.dom, monoidal.Nat)\
            else list(map(self.ob, self.dom.inside))
        return self.ar.swaps(self.perm, doms)

    def to_rails(self, rails: monoidal.Functor) -> Diagram:
        """
        The dual rail braids of its swaps, see
        :meth:`~discopy.balanced.Diagram.DualRail`.

        >>> X, Y, Z = map(Ty, "XYZ")
        >>> rails = Diagram.DualRail()
        >>> diagram = rails(Permutation(X @ Y @ Z, [1, 2, 0]))
        >>> assert diagram == rails(Swap(X, Y) @ Z >> Y @ Swap(X, Z))
        """
        swaps, dom = self.to_swaps(), self.dom
        if len(swaps) != 1:
            return rails(swaps)
        i = next(i for i, j in enumerate(self.perm) if i != j)
        braid = rails.cod.DualRailBraid(
            rails(dom[i:i + 1]), rails(dom[i + 1:i + 2]))
        return rails(dom[:i]) @ braid @ rails(dom[i + 2:])

    @property
    def premises(self) -> dict:
        """
        The permutation and the wires it permutes, which the permutation is
        the :attr:`~discopy.abc.SymmetricCategory.permuting` of.

        >>> X, Y = map(Ty, "XY")
        >>> perm = Permutation(X @ Y @ X, [1, 2, 0])
        >>> assert perm.premises == {"xs": (1, 2, 0), "doms": (X, Y, X)}
        >>> assert Equation(perm.rule(**perm.premises), perm)
        """
        doms = (self.ob.Nat(1), ) * len(self.dom)\
            if isinstance(self.dom, monoidal.Nat)\
            else tuple(map(self.ob, self.dom.inside))
        return {"xs": tuple(self.perm), "doms": doms}

    def to_tree(self) -> dict:
        """
        Serialise a permutation, see :func:`~discopy.utils.dumps`.

        >>> from discopy.utils import dumps, loads
        >>> X, Y = map(Ty, "XY")
        >>> assert loads(dumps(Permutation(X @ Y, [1, 0])))\\
        ...     == Permutation(X @ Y, [1, 0])
        """
        return dict(factory=factory_name(type(self)),
                    dom=self.dom.to_tree(), perm=list(self.perm))

    @classmethod
    def from_tree(cls, tree: dict) -> Permutation:
        return cls(from_tree(tree["dom"]), tree["perm"])

    def dagger(self) -> Permutation:
        return type(self)(self.cod, self.perm.dagger())

    def fuse(self, other: Permutation) -> Diagram:
        """
        The composite with another permutation as one permutation, i.e. the
        identity diagram when they are inverse.

        Parameters:
            other : The permutation to compose with.

        >>> X, Y = map(Ty, "XY")
        >>> assert Swap(X, Y).fuse(Swap(Y, X)) == Id(X @ Y)
        """
        assert_iscomposable(self, other)
        return self.ar.from_permutation(
            [self.perm[i] for i in other.perm], self.dom)

    def tensor(self, *others):
        """
        Tensoring plumbing with plumbing gives one wider permutation: a run
        of permutations and types coalesces into the permutation on the
        disjoint union of their underlying :class:`.finset.Permutation`.

        A generator interrupts the run, from which point the layers are
        those of an ordinary :meth:`.monoidal.Diagram.tensor`.

        >>> X = Ty("X")
        >>> perm = Permutation(X @ X, [1, 0])
        >>> assert perm.tensor(X, perm) == Permutation(
        ...     X ** 5, [1, 0, 2, 4, 3])
        """
        perms, dom, plumbing = [self.perm], self.dom, 0
        while plumbing < len(others) and (
                isinstance(others[plumbing], (Permutation, monoidal.Ty))
                or isinstance(others[plumbing], Diagram)
                and not others[plumbing].inside):
            other, plumbing = others[plumbing], plumbing + 1
            if isinstance(other, Permutation):
                perms.append(other.perm)
                dom = dom @ other.dom
            else:
                typ = other if isinstance(other, monoidal.Ty) else other.dom
                perms.append(finset.Permutation.id(len(typ)))
                dom = dom @ typ
        result = self if len(perms) == 1 else self.Permutation(
            dom, perms[0].tensor(*perms[1:]))
        rest = others[plumbing:]
        return result if not rest\
            else super(Permutation, result).tensor(*rest)

    def __rmatmul__(self, other):
        if not isinstance(other, monoidal.Ty):
            return super().__rmatmul__(other)
        perm = finset.Permutation.id(len(other)).tensor(self.perm)
        return self.Permutation(other @ self.dom, perm)

    def __repr__(self):
        return f"{factory_name(type(self))}({self.dom!r}, {list(self.perm)})"

    def __str__(self):
        return f"Permutation({self.dom}, {list(self.perm)})"


Layer.plumbing = (monoidal.Ty, Permutation)


@Diagram.factory
class Swap(Permutation, balanced.Diagram.Braid, BinaryBoxConstructor,
           Diagram.Box):
    """
    The permutation ``[1, 0]`` of two atomic types.

    Parameters:
        left : The type on the top left and bottom right.
        right : The type on the top right and bottom left.

    Important
    ---------
    :class:`Swap` is only defined for atomic types (i.e. of length 1).
    For complex types, use :meth:`Diagram.swap` instead.
    """
    serialised_attrs = ("left", "right")

    def __setstate__(self, state):
        state.setdefault("perm", finset.Permutation([1, 0], 2))
        super().__setstate__(state)

    def __init__(self, left, right):
        if not isinstance(right, monoidal.Ty) and len(left) == 2:
            perm = finset.Permutation(
                right if isinstance(right, Sequence) else self.perm, 2)
            if not perm.is_swap():
                raise ValueError(messages.NOT_A_SWAP.format(list(perm)))
            left, right = left[:1], left[1:]
        self.perm = finset.Permutation([1, 0], 2)
        balanced.Diagram.Braid.__init__(self, left, right)
        Diagram.Box.__init__(self, self.name, self.dom, self.cod,
                             draw_as_wires=True, draw_as_braid=False)

    @classmethod
    # pylint: disable-next=arguments-differ  # drawn with no boundary
    def strategy(cls, *, types=None):
        """
        Generate the swap of two atomic types.

        Parameters:
            types : The strategy to draw the types from, see
                :meth:`atomic_strategy`.
        """
        from hypothesis import strategies as st

        atoms = cls.atomic_strategy(types)
        return st.builds(cls, atoms, atoms)

    def dagger(self):
        return type(self)(self.right, self.left)

    def to_swaps(self):
        return self

    def to_drawing(self):
        return Diagram.Box.to_drawing(self)

    def __repr__(self):
        return balanced.Diagram.Braid.__repr__(self)

    def __str__(self):
        return self.name


@Diagram.extend
class Functor(balanced.Functor):
    """
    A symmetric functor is a monoidal functor that preserves swaps.

    Parameters:
        ob_map (Mapping[monoidal.Ty, monoidal.Ty]) :
            Map from :class:`monoidal.Ty` to :code:`cod.ob`.
        ar_map (Mapping[Box, Diagram]) : Map from :class:`Box` to :code:`cod`.
        cod (~discopy.abc.Category) :
            The codomain, :code:`Diagram` by default.

    Note
    ----
    A :class:`Permutation`, a :class:`Swap` included, is the conclusion of
    the rule :attr:`~discopy.abc.SymmetricCategory.permuting` and is sent to
    that rule in the codomain, on the images of its wires, one block per
    wire, as any generator is, see :meth:`cat.Functor.__call__`: a native
    permutation box when the codomain has one, so that the identity functor
    is the identity and a functor commutes with whiskering on the nose.

    >>> X, Y, Z = map(Ty, "XYZ")
    >>> perm = Permutation(X @ Y @ Z, [1, 2, 0])
    >>> assert Functor.id(Diagram)(perm) == perm
    >>> assert Functor.id(Diagram)(Swap(X, Y)) == Swap(X, Y)
    >>> G = Functor(lambda ob: ob @ ob, lambda box: box)
    >>> assert G(Swap(X, Y) @ Z) == G(Swap(X, Y)) @ G(Z)

    A balanced category is not symmetric, so it is no codomain of a symmetric
    functor:

    >>> Functor({}, {}, cod=balanced.Diagram)
    Traceback (most recent call last):
    ...
    TypeError: symmetric.Functor requires a codomain of \
abc.SymmetricCategory, got balanced.Diagram.
    """
    dom = cod = Diagram
    requires = SymmetricCategory


Map = combinatorial.Map[Diagram]

for level in (
        ClosedMonoidalCategory, ClosedSymmetricCategory, RigidCategory,
        PivotalCategory, CompactCategory):
    for name, law in vars(level).items():
        if isinstance(law, (Axiom, Rule)):
            setattr(Map, name, law.inapplicable(messages.MAP_HAS_NO_ADJOINTS))
for name in ("curling_cap", "curling_cup"):
    setattr(Map, name, getattr(RibbonCategory, name).inapplicable(
        messages.MAP_HAS_NO_ADJOINTS))

Hypergraph = cospan.hypergraph.Hypergraph[Diagram]
Id = Diagram.id


class SwapSliding[category](rewrite.Step):
    """
    A box slides down through a permutation that keeps the wires of its
    codomain together, in order: the naturality of the symmetry, a step of
    the rewrites of the ``category``, that of ``box`` when not given. Under
    the permutation, the box sits where its codomain went, and the
    permutation carries the wires of its domain instead.

    A box with no output, e.g. a cup, can sit anywhere under the permutation,
    by naturality with the unit, so where it goes is the wire ``j`` of
    ``perm.cod`` it lands before.

    Parameters:
        box : The box that slides.
        perm : The permutation under it.
        i : The wire of ``perm.dom`` where the codomain of ``box`` starts.
        is_dagger : Whether the box slides up instead.
        j : The wire of ``perm.cod`` where the box lands, read from ``i``
            unless the box has no output.

    Example
    -------
    >>> X, Y, Z = map(Ty, "XYZ")
    >>> f = Box("f", X @ X, Y)
    >>> step = SwapSliding(f, Permutation(Z @ Y @ Z, [1, 2, 0]), 1)
    >>> print(step.dom)
    Z @ f @ Z >> Permutation(Z @ Y @ Z, [1, 2, 0])
    >>> print(step.cod)
    Permutation(Z @ X @ X @ Z, [1, 2, 3, 0]) >> f @ Z @ Z
    >>> assert step.dagger().dom == step.cod
    >>> g = Box("g", X, Y @ Y)
    >>> SwapSliding(g, Permutation(Y @ Y @ Z, [0, 2, 1]), 0)
    Traceback (most recent call last):
    ...
    discopy.utils.AxiomError: Box g has no permutation ... at wire 0.

    A box with no output slides down to the wire ``j`` it is given:

    >>> e = Box("e", X @ X, Ty())
    >>> print(SwapSliding(e, Swap(Y, Z), 1, j=0).cod)
    Permutation(Y @ X @ X @ Z, [1, 2, 3, 0]) >> e @ Z @ Y
    """
    serialised_attrs = ("box", "perm", "i", "*", "is_dagger", "j")

    @classmethod
    def levels(cls, C) -> tuple[type, ...]:
        """
        The steps of the category, of which a slide is one.

        >>> from discopy import rewrite
        >>> assert SwapSliding.levels(Diagram) == (rewrite.Step[Diagram], )
        >>> assert issubclass(SwapSliding[Diagram], rewrite.Step[Diagram])
        """
        return (rewrite.Step[C], )

    @staticmethod
    def category_of(*args, **kwargs) -> type:
        """ The category of the box that slides, the first argument. """
        return (args[0] if args else kwargs["box"]).ar

    def __init__(self, box: monoidal.Box, perm: Permutation, i: int,
                 is_dagger=False, j: int | None = None):
        n, k, xs = len(box.cod), len(box.dom), list(perm.perm)
        if n:
            j = xs.index(i) if i in xs else None
        self.box, self.perm, self.i, self.j = box, perm, i, j
        if j is None or not 0 <= i <= len(xs) - n or not 0 <= j <= len(xs) - n\
                or perm.dom[i:i + n] != box.cod\
                or xs[j:j + n] != list(range(i, i + n)):
            raise AxiomError(messages.NO_PERMUTATION_TO_SLIDE.format(
                box, perm, i))
        ys = [x if x < i else x - n + k for x in xs[:j] + xs[j + n:]]
        ys[j:j] = range(i, i + k)
        dom = perm.dom[:i] @ box @ perm.dom[i + n:] >> perm
        cod = box.ar.from_permutation(
            ys, perm.dom[:i] @ box.dom @ perm.dom[i + n:])\
            >> perm.cod[:j] @ box @ perm.cod[j + n:]
        dom, cod = (cod, dom) if is_dagger else (dom, cod)
        rewrite.Step.__init__(
            self, f"SwapSliding({box}, {perm}, {i}" + ("" if n else f", j={j}")
            + ")", dom, cod, is_dagger=is_dagger)

    def __repr__(self):
        return f"symmetric.SwapSliding({self.box!r}, {self.perm!r}, {self.i}"\
            + (", is_dagger=True" if self.is_dagger else "")\
            + ("" if self.box.cod else f", j={self.j}") + ")"

    def dagger(self) -> SwapSliding:
        return type(self)(self.box, self.perm, self.i,
                          is_dagger=not self.is_dagger, j=self.j)

    def frame(self, t: float):
        """
        The crossings shrink into the box and grow out of its other side,
        see :meth:`~discopy.drawing.string.Diagram.slide`.

        Parameters:
            t : The fraction of the way, from ``0`` to ``1``.
        """
        return self.dom.to_drawing().slide(self.cod.to_drawing(), t)

    @classmethod
    def at(cls, diagram: Diagram, k: int, down=True) -> rewrite.Rewrite:
        """
        The slide of box ``k`` of a diagram with one box in each layer
        down through the permutation under it, or up through the one above
        it, whiskered by the rest. A box with no input slides up to where
        its outputs cross the fewest wires.

        Parameters:
            diagram : The diagram to rewrite.
            k : The index of the box to slide.
            down : Whether the box slides down, else up.

        Raises:
            AxiomError : When the box next to it is not a permutation that
                keeps the wires of the box together.

        Example
        -------
        >>> X, Y = map(Ty, "XY")
        >>> f = Box("f", X, Y)
        >>> diagram = f @ Y >> Swap(Y, Y) >> Y @ f.dagger()
        >>> print(SwapSliding.at(diagram, 0))
        SwapSliding(f, Swap(Y, Y), 0) >> Y @ f[::-1]
        >>> g = Box("g", Y @ Y, Y)
        >>> SwapSliding.at(Y @ Swap(Y, Y) >> g @ Y, 1, down=False)
        Traceback (most recent call last):
        ...
        discopy.utils.AxiomError: Box g has no permutation \
Permutation(Y @ Y @ Y, [0, 2, 1]) to slide through at wire 0.
        >>> SwapSliding.at(Swap(Y, Y) @ Y >> Y @ g, 1, down=False)
        Traceback (most recent call last):
        ...
        discopy.utils.AxiomError: Box g has no permutation \
Permutation(Y @ Y @ Y, [1, 0, 2]) to slide through at wire 1.
        >>> slide = SwapSliding.at(diagram, 2, down=False)
        >>> print(slide.cod)
        f @ Y >> f[::-1] @ Y >> Swap(X, Y)
        >>> assert slide.dom == diagram
        >>> SwapSliding.at(diagram, 3)
        Traceback (most recent call last):
        ...
        discopy.utils.AxiomError: Layers 3 and 4 of \
f @ Y >> Swap(Y, Y) >> Y @ f[::-1] do not have one box each.
        """
        if any(len(diagram.inside[j].boxes) != 1 for j in (k, k + 1)
               if 0 <= j < len(diagram)) or not 0 <= k - (not down) < len(
                   diagram) - 1:
            raise AxiomError(messages.NOT_ONE_BOX.format(k, k + 1, diagram))
        above = k if down else k - 1
        perm, box = diagram.boxes[above + down], diagram.boxes[k]
        offset, wires = diagram.offsets[above + down], diagram.inside[
            above + down].dom if down else diagram.inside[above].dom
        if not isinstance(perm, Permutation):
            raise AxiomError(messages.NO_PERMUTATION_TO_SLIDE.format(
                box, perm, diagram.offsets[k] - offset))
        if down:
            xs, i = list(perm.perm), diagram.offsets[k] - offset
            j = None if box.cod else min(
                range(len(xs) + 1), key=lambda j: sum(
                    (x < i) != (t < j) for t, x in enumerate(xs)))
            step = cls(box, perm, i, j=j)
        else:
            xs, j = list(perm.perm), diagram.offsets[k] - offset
            n, a = len(box.cod), len(box.dom)
            if not 0 <= j <= len(xs) - a:
                raise AxiomError(messages.NO_PERMUTATION_TO_SLIDE.format(
                    box, perm, j))
            i = xs[j] if a else min(range(len(xs) + 1), key=lambda i: sum(
                (t < j) != (x < i) for t, x in enumerate(xs)))
            if xs[j:j + a] != list(range(i, i + a)):
                raise AxiomError(messages.NO_PERMUTATION_TO_SLIDE.format(
                    box, perm, j))
            ys = [x if x < i else x - a + n for x in xs[:j] + xs[j + a:]]
            ys[j:j] = range(i, i + n)
            step = cls(box, box.ar.Permutation(
                perm.dom[:i] @ box.cod @ perm.dom[i + a:], ys), i,
                is_dagger=True, j=j)
        return step.whisker(
            left=wires[:offset], right=wires[offset + len(perm.dom):]
        ).whisker(left=diagram[:above], right=diagram[above + 2:])


@Diagram.extend
class Equation(monoidal.Equation):
    """
    The :class:`monoidal.Equation` of symmetric diagrams compared up to
    hypergraph isomorphism, i.e. up to swaps, spider fusion and trace plumbing,
    and their sums as multisets, see :func:`~discopy.rewrite.termwise`.

    Example
    -------
    >>> X, Y = map(Ty, "XY")
    >>> assert Equation(Swap(X, Y) >> Swap(Y, X), Id(X @ Y))
    """
    up_to = staticmethod(cat.termwise(Diagram.to_hypergraph))


Diagram.scalar_sliding = SpacialCategory.scalar_sliding.modulo(
    Diagram.to_hypergraph)


class TermBase(balanced.TermBase):  # ty: ignore[unsupported-base]
    """
    A term of a symmetric category, i.e. of the linear kappa calculus: a
    :class:`~discopy.monoidal.TermBase` with exchange, where a :class:`Kappa`
    binds its variables in any order, from anywhere in the context.

    A variable still occurs once and the context of a term is still in the
    order of the occurrences: a kappa is where the wires cross, so that it
    evaluates to a permutation followed by its body, and a term to a
    diagram up to the axioms of symmetric categories, see :class:`Equation`.

    Example
    -------
    >>> X, Y, Z = map(Ty, "XYZ")
    >>> f = Box("f", X @ Y, Z)
    >>> term = (Swap(Y, X) >> f).to_term()
    >>> print(term)
    (Y @ X)(lambda x0, x1: f(x1, x0))
    >>> assert term.eval() == Swap(Y, X) >> f

    A diagram reads box for box up to its swaps, which a term does not
    remember but as the order of its variables:

    >>> g = Box("g", X, Y)
    >>> diagram = Swap(X, X) >> X @ g >> Swap(X, Y) >> Swap(Y, X) >> f
    >>> print(diagram.to_term())
    (X @ X)(lambda x0, x1: f(x1, g(x0)))
    >>> assert diagram.to_term().eval() == Swap(X, X) >> X @ g >> f
    >>> assert diagram.to_term().eval() != diagram
    >>> assert Equation(diagram.to_term().eval(), diagram)

    A statement may use its variables in any order:

    >>> from discopy.monoidal import let
    >>> k, h = Constant(Box("k", X, Y @ X)), Constant(Box("h", X @ Y, X))
    >>> term = let(k(Variable("a", X)), lambda b, c: h(c, b))
    >>> assert isinstance(term, TermBase.Let)
    >>> assert term.eval() == k.box >> Swap(Y, X) >> h.box
    """
    arrow = Diagram
    strategy = classmethod(balanced.TermBase.strategy.__func__)

    @classmethod
    def rewire(cls, box, arguments):
        """ A permutation is read as its inputs, in the order it gives. """
        return [arguments[i] for i in box.perm]\
            if isinstance(box, Permutation) else None

    @staticmethod
    def wire(functor, wiring: list[int], dom: monoidal.Ty):
        """
        The image under a functor of the wiring from a type to its wires
        at the given indices: that of their permutation in its domain, the
        identity when nothing moves, so that a term evaluates wherever its
        diagram does, e.g. to braids in a braided category.

        Parameters:
            functor : The functor to evaluate the permutation.
            wiring : The index of the input each output reads.
            dom : The type of the inputs.
        """
        return functor(functor.dom.from_permutation(wiring, dom))

    @axiom
    def normal_form_soundness(cls, term: Self) -> AbstractEquation:
        """
        Beta reduction is sound: a term and its normal form evaluate to
        diagrams equal up to the axioms of symmetric categories.
        """
        return Equation(term.eval(), term.normal_form().eval())

    @axiom
    def relational_compilation(cls, term: Self) -> AbstractEquation:
        """
        A term compiles to one of the relational machine calculus, the
        :meth:`~discopy.hypergraph.TermBase.from_diagram` of its diagram,
        a term of its category, which evaluates back to it, so that the
        terms of a level are a restriction of those of
        :mod:`~discopy.hypergraph`.
        """
        from discopy import hypergraph
        terms = hypergraph.TermBase[cls.arrow]  # ty: ignore[invalid-type-form]
        compiled = terms.from_diagram(term.eval())
        return Equation(compiled.eval(), term.eval())


@TermBase.extend
class Kappa(TermBase, balanced.Kappa):
    """
    The abstraction of some of the free ``variables`` of the ``body``, in
    any order and from anywhere in its context: they join its stack, which
    stands where the stack of the body does among the variables left, or
    else where the first of the variables did.

    Parameters:
        variables : The variables to bind, in the order of the stack.
        body : The term in which they are bound.
        offset : The number of free variables left of the stack, needed
            when nothing says where it is, no variable and no stack in the
            body: the place for a box with no output.

    Example
    -------
    >>> X, Y = map(Ty, "XY")
    >>> f, g = Constant(Box("f", X @ Y, X)), Constant(Box("g", X @ X @ Y, X))
    >>> a, b, c = Variable("a", X), Variable("b", Y), Variable("c", X)
    >>> term = Kappa((b, a), f(a, b))
    >>> assert term == (Y @ X)(lambda b, a: f(a, b))
    >>> assert term.stack == Y @ X and term.eval() == Swap(Y, X) >> f.box
    >>> term = Kappa((c, a), g(a, c, b))
    >>> assert term.freevars == [b] and term.offset == 0
    >>> assert term.eval()\\
    ...     == Diagram.permutation([1, 0, 2], X @ X @ Y) >> g.box
    >>> Kappa((a, a), f(a, b))
    Traceback (most recent call last):
        ...
    ValueError: Expected distinct free variables of f(a, b), got a, a.
    """
    unbound = messages.NOT_FREE

    @staticmethod
    def place(variables, body):
        """
        The number of free variables left of the stack: those that are not
        bound and stand left of the stack of the body, or else left of the
        first of the variables it uses, ``None`` when there is neither.
        """
        used = [x for x in variables if x in body.freevars]
        if not body.stack and not used:
            return None
        anchor = body.offset if body.stack else body.freevars.index(used[0])
        return len(set(body.freevars[:anchor]).difference(variables))

    def __init__(self, variables: tuple[cat.Variable, ...],
                 body: cat.TermBase,
                 offset: int | None = None):
        # pylint: disable=super-init-not-called  # no block of variables
        assert_isinstance(body, cat.TermBase)
        self.scan_constants(body)
        self.variables, self.body = tuple(variables), body
        self.offset = self.start(self.variables, body, offset)
        self.freevars = [x for x in body.freevars if x not in self.variables]
        self.cod = body.cod
        self.stack = body.types(self.variables) @ body.stack

    def eval(self, functor=None):
        functor, body = self.identity(functor), self.body
        stack = list(range(len(body.stack)))
        left, _, right = body.context
        source = self.freevars[:self.offset] + list(self.variables) + stack\
            + self.freevars[self.offset:]
        wiring = [source.index(wire) for wire in left + stack + right]
        return self.name_inputs(
            self.wire(functor, wiring, self.dom) >> body.eval(functor))


@TermBase.extend
@dataclass
class Sampler(monoidal.Sampler):
    """
    Samples a term of a symmetric category as a
    :class:`~discopy.monoidal.Sampler` does, each subterm using its
    variables in an order of its own.

    Example
    -------
    >>> X, Y = map(Ty, "XY")
    >>> sampler = Sampler(TermBase, iter([0, 1]), [X], "a")
    >>> print(sampler.state(Y, (Variable("v", X), Variable("w", X))))
    c0(w, v)
    """
    def shuffle(self, bound):
        """ A rotation of the variables, picked by a choice. """
        start = self.choose(range(len(bound))) if len(bound) > 1 else 0
        return bound[start:] + bound[:start]


Diagram.TermBase = Diagram.ob.TermBase = TermBase


Bubble = Diagram.Box.from_args

export(__name__)
