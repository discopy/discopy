"""
Peirce's alpha graphs: propositions as diagrams on the unit type, with two
colours of region, the page :data:`white` and the inside of an odd number of
cuts :data:`black`, see :cite:t:`BonchiEtAl24`.

A white region is :class:`~discopy.tensor.Tensor` of ``bool`` on the unit
type: there are no wires, a box ``p`` is a truth value, and both composition
and tensor are conjunction ∧. A black region is the same structure conjugated
by negation ¬: a black box ``p`` is ¬p, and both black composition and black
tensor are disjunction ∨. The two regions are two categories,
:class:`Assertion` and :class:`Denial`, each with its own types,
:class:`Assertion.Ty` and :class:`Denial.Ty`, so that the colour of a diagram
is its type, and :meth:`Diagram.negative` is the isomorphism between them
that swaps the colours, reversing entailment. A :class:`Cut` is a box of one
category around a diagram of the other, read as the identity on values, so
that the complement ``~d`` is the cut of the negative of ``d``, with the
boundary of ``d``. :data:`Ty`, :data:`Box`, :data:`Cut` and :data:`Id` are
those of the sheet of assertion.

Summary
-------

.. autosummary::
    :template: class.rst
    :nosignatures:
    :toctree:

    Ty
    Diagram
    Assertion
    Denial
    Box
    Cut
    Functor
    Model
    Inference
    DoubleCutting
    Erasing
    Inserting
    Iterating
    Formula
    Prop
    Connective

.. admonition:: Functions

    .. autosummary::
        :template: function.rst
        :nosignatures:
        :toctree:

        latex_name
        lean_name
        complement

.. autodata:: Top
.. autodata:: Bottom
.. autodata:: Not
.. autodata:: And
.. autodata:: Or
.. autodata:: Implies
.. autodata:: Iff

Propositions in a model
-----------------------
>>> p, q = Box("p"), Box("q")
>>> M = Model(ar={"p": True, "q": False})
>>> assert M(p & q) == M(p) @ M(q) and not M(p & q).array.any()
>>> assert M(p | q).array.all() and not M(~p).array.any()

The double cut is the identity in every model:

>>> from itertools import product
>>> for P, Q in product((False, True), repeat=2):
...     M = Model(ar={"p": P, "q": Q})
...     assert M(~~(p & ~q)) == M(p & ~q)

A white diagram is one of :class:`Assertion`, a black one of
:class:`Denial`, and they never compose:

>>> assert isinstance(p, Assertion) and isinstance(p.negative(), Denial)
>>> p >> p.negative()
Traceback (most recent call last):
...
TypeError: Expected peirce.alpha.Assertion, got peirce.alpha.Denial.Box \
instead.

An implication is Peirce's scroll: the formula ``p <= q`` is compiled to
``p`` beside the cut of ``q``, all inside a cut, see
:meth:`Formula.to_diagram`, which reads back as the
formula ``~(p & ~q)`` with :meth:`Diagram.to_formula`, equal in every model:

>>> implication = Prop("p") <= Prop("q")
>>> scroll = implication.to_diagram()
>>> assert scroll == ~(p @ ~q)
>>> print(scroll.to_formula())
~(p & ~q)
>>> for P, Q in product((False, True), repeat=2):
...     M = Model(ar={"p": P, "q": Q})
...     assert implication.eval(M) == M(scroll) == scroll.to_formula().eval(M)
>>> scroll.draw(doctest="docs/_static/peirce/scroll.svg")

.. image:: /_static/peirce/scroll.svg
    :align: center

Proofs
------
Peirce's rules of inference are steps of :data:`Rewrite`, see
:class:`Inference`: the :class:`DoubleCutting`, the :class:`Erasing` of a
graph in the white region, the :class:`Inserting` of one in the black and the
:class:`Iterating` of a graph into a cut beside it. Each step goes from a
diagram to one it entails in every model, its region read as the model reads
it. Modus ponens, ``p & (p <= q)`` entails ``q``, deiterates ``p`` out of the
scroll, eliminates the double cut around ``q`` and erases ``p``:

>>> proof = Iterating(p, ~q, is_dagger=True)\\
...     >> p @ DoubleCutting(q) >> Erasing(p) @ q
>>> print(proof.dom.to_formula(), "|", proof.cod.to_formula())
p & ~(p & ~q) | q
>>> for layer in proof.inside: print(layer.dom.to_formula())
p & ~(p & ~q)
p & ~~q
p & q
>>> for P, Q in product((False, True), repeat=2):
...     M = Model(ar={"p": P, "q": Q})
...     for layer in proof.inside:
...         assert M(layer.dom).array <= M(layer.cod).array
>>> _ = proof.to_gif(
...     timestep=800, doctest="docs/_static/peirce/modus-ponens.gif")

.. image:: /_static/peirce/modus-ponens.gif
    :align: center

A step happens inside a cut as it does outside, see
:meth:`~discopy.rewrite.Rewrite.bubble`, and the complement of a step is the
cut of its negative, the other way round:

>>> inside = (p.negative() @ DoubleCutting(q.negative())).bubble()
>>> print(inside.dom.to_formula(), "|", inside.cod.to_formula())
~(p & ~~q) | ~(p & q)
>>> print((~Iterating(p, q)).dom.to_formula())
~(p & ~(p & q))
"""

from __future__ import annotations

import operator
import re
import zlib
from copy import copy
from functools import reduce
from typing import Self

import numpy

from discopy import messages, monoidal, rewrite
from discopy.monoidal import Colour
from discopy.tensor import Dim, Tensor
from discopy.testable import (
    Equation, Inequation, Serialisable, Sortable, axiom, factories)
from discopy.utils import (
    export, AxiomError, category, classproperty, factory_key, factory_name,
    from_tree)

white, black = Colour("white"), Colour("black")
""" The colours of the two regions, the page and the inside of a cut. """

NEGATIVE = {white: black, black: white}
""" The other colour of each region, which a cut changes to. """


def negative_wire(wire: monoidal.Wire) -> monoidal.Wire:
    """
    The wire with the colour on each side swapped, all else kept.

    >>> wire = monoidal.Wire("x", dom=white, cod=white)
    >>> assert negative_wire(wire).dom == black == negative_wire(wire).cod
    """
    result = copy(wire)
    dom, cod = wire.dom, wire.cod
    result.dom, result.cod = NEGATIVE[dom], NEGATIVE[cod]  # ty: ignore
    return result


class Region:
    """
    The colour of a region as the sort a law of its types quantifies over,
    the :data:`white` page, :class:`BlackRegion` for the other.

    >>> from hypothesis import find
    >>> assert find(Region.strategy(), lambda _: True) == white
    """
    colour = white

    @classmethod
    def strategy(cls):
        """ Generate the colour of the region. """
        from hypothesis import strategies as st

        return st.just(cls.colour)


class BlackRegion(Region):
    """
    The colour of the region inside an odd number of cuts, as a sort.

    >>> from hypothesis import find
    >>> assert find(BlackRegion.strategy(), lambda _: True) == black
    """
    colour = black


@category
class Ty(monoidal.Ty):
    """
    An alpha type is the empty type of a region: a proposition has no wires.
    The types of each region are a class of their own, :class:`Assertion.Ty`
    and :class:`Denial.Ty`, of one :attr:`colour`, which is that of the
    region.

    >>> assert Assertion.Ty().dom == white and Denial.Ty().dom == black
    >>> Assertion.Ty("x")
    Traceback (most recent call last):
    ...
    TypeError: An alpha type is the empty type of a region, got ('x',).
    """
    colour: Colour | None = None
    """ The colour of the region of the types of the class. """
    region = Region
    """ The colour of the region as a sort, see :meth:`typeparams`. """
    opposite: type[Ty]
    """ The types of the other region, see :meth:`negative`. """

    def __init__(self, *inside, dom=None, cod=None, **params):
        inside = tuple(params.pop("inside", inside))
        if inside:
            raise TypeError(
                f"An alpha type is the empty type of a region, got {inside}.")
        dom, cod = self.coloured(dom, cod)
        super().__init__(dom=dom, cod=cod, **params)

    @classmethod
    def coloured(cls, dom, cod) -> tuple[Colour, Colour]:
        """
        The colours of a type of the class, those of its region, else of
        ``dom`` and ``cod``, :data:`white` by default.

        >>> assert Denial.Ty.coloured(None, None) == (black, black)
        >>> Denial.Ty.coloured(white, None)
        Traceback (most recent call last):
        ...
        TypeError: A type of peirce.alpha.Denial.Ty is black, got white.
        """
        if cls.colour is None:
            dom = white if dom is None else dom
            return dom, dom if cod is None else cod
        for given in (dom, cod):
            if given is not None and given != cls.colour:
                raise TypeError(
                    f"A type of {factory_name(cls)} is {cls.colour.name}, "
                    f"got {given.name}.")
        return cls.colour, cls.colour

    def negative(self) -> Ty:
        """
        The type of the other region with the same wires, none for an alpha
        type.

        >>> assert Assertion.Ty().negative() == Denial.Ty()
        """
        return self.opposite()

    Box = None
    """ No wire is named, so there is no canonical instance of a law, see
    :meth:`~discopy.testable.Axiom.canonical`. """

    @classmethod
    def typeparams(cls) -> tuple[type, type]:
        """
        The objects of alpha types as a category are the colours of their
        regions, see :class:`Region`, but for its natural numbers, which
        have none.

        >>> assert Ty.typeparams() == (Region, Ty)
        """
        if issubclass(cls, monoidal.Nat):
            return monoidal.Ty.typeparams.__func__(cls)
        return cls.region, cls

    @classmethod
    def strategy(cls, dom=None, cod=None):
        """
        Generate the empty type of the region of the class, the types of a
        region of no colour being no category of their own.

        >>> from hypothesis import find
        >>> assert find(Denial.Ty.strategy(), lambda _: True) == Denial.Ty()
        """
        from hypothesis import strategies as st

        if cls.colour is None:
            raise NotImplementedError
        return st.just(cls.id(dom or cod or cls.colour))


@category
class Diagram(monoidal.Diagram):
    """
    An alpha diagram is a monoidal diagram on a region, :class:`Assertion`
    or :class:`Denial`, the dunders its connectives: ``&`` and ``|`` are ∧
    and ∨ in either region, the tensor ∧ in the white one and ∨ in the
    black. It is the class the two categories share, and no category of its
    own.

    >>> p, q = Box("p"), Box("q")
    >>> assert p & q == p @ q and p | q == ~(~p & ~q)
    >>> assert (~p).colour == p.colour == white and (~p).arg.colour == black
    >>> P, Q = p.negative(), q.negative()
    >>> assert P | Q == P @ Q and P & Q == ~(~P | ~Q)
    """
    ob = Ty

    @classmethod
    def generator_strategy(cls, *, dom=None, cod=None, **params):
        """
        Generate the boxes of a region and their cuts, nested at most twice.

        >>> from hypothesis import find
        >>> cut = find(Assertion.generator_strategy(),
        ...            lambda f: f.boxes[0].args)
        >>> assert cut.colour == white and cut.boxes[0].arg.colour == black
        """
        from hypothesis import strategies as st

        return st.recursive(
            super().generator_strategy(dom=dom, cod=cod, **params),
            lambda inner: inner.map(operator.invert), max_leaves=3)

    @classmethod
    def strategy(cls, **params):
        """
        Generate the diagrams of a region, those of :class:`Diagram` being
        of no region.

        >>> from hypothesis import find
        >>> assert find(Denial.strategy(), lambda d: d.boxes).colour == black
        """
        cls.ob.strategy()
        return super().strategy(**params)

    @classproperty
    # pylint: disable-next=no-self-argument  # a property of the class
    def other(cls) -> type[Diagram]:
        """
        The category of the other region, which :meth:`negative` and a
        :class:`Cut` go to.

        >>> assert Assertion.other is Denial and Denial.other is Assertion
        """
        return cls.Denial if issubclass(cls.ar, cls.Assertion)\
            else cls.Assertion

    @classmethod
    def entailment(cls, left: Diagram, right: Diagram,
                   **params) -> Inequation:
        """
        The entailment of a law stated in white, ``left <= right``, in the
        region of ``cls``: the step from ``left`` to ``right`` in
        :class:`Assertion`, from ``right`` to ``left`` in :class:`Denial`,
        where the negative reverses the order, so that a law stated once
        gives the black figure of the paper as its :class:`Denial` instance.

        Parameters:
            left : The term that entails the other in the white region.
            right : The term it entails.
            params : Passed to the ``Inequation`` of ``cls``, e.g. ``up_to``.

        >>> p, q = Box("p"), Box("q")
        >>> assert Assertion.entailment(p, q).terms == (p, q)
        >>> P, Q = p.negative(), q.negative()
        >>> assert Denial.entailment(P, Q).terms == (Q, P)
        """
        terms = (right, left) if issubclass(cls.ar, cls.Denial)\
            else (left, right)
        return cls.Inequation(*terms, **params)

    @property
    def colour(self) -> Colour:
        """
        The colour of the region around the diagram.

        >>> assert Box("p").colour == white and (~Box("p")).arg.colour == black
        """
        return self.dom.dom

    @classmethod
    def negative_functor(cls) -> Functor:
        """
        The functor that swaps the colours of every region, from the category
        of ``cls`` to the :attr:`other`: an isomorphism, the box of each
        class sent to the box of that class in the other category, the
        negative of a cut the cut of the negative of its arg.

        >>> F = Assertion.negative_functor()
        >>> assert F(Ty()) == Denial.Ty() and F(Box("p")) == Denial.Box("p")
        >>> assert F(Box("p")).negative() == Box("p")
        """
        source, target = cls.ar, cls.ar.other

        def ar_map(box):
            changes = {"dom": functor(box.dom), "cod": functor(box.cod)}
            if isinstance(box, Diagram.Cut):
                changes["arg"] = box.arg.negative()
            return getattr(target, type(box).__name__).construct(
                box.fields(**changes))
        functor = source.Functor(
            lambda typ: typ.negative(), ar_map, dom=source, cod=target,
            colour_map=NEGATIVE)
        return functor

    def negative(self) -> Diagram:
        """
        The photographic negative: the same diagram with the colour of every
        region swapped, which denotes its complement.

        >>> p = Box("p")
        >>> assert p.negative().colour == black
        >>> assert p.negative().negative() == p
        """
        return self.negative_functor()(self)

    def foliation(self) -> Diagram:
        """
        The foliation of the diagram, inside every cut too, see
        :meth:`~discopy.monoidal.Diagram.foliation`: nested cuts are drawn
        as short as they can be, side by side where they can.

        >>> p, q = Box("p"), Box("q")
        >>> assert len((~(p >> q)).foliation().boxes[0].arg.inside) == 1
        """
        def inside(box):
            if isinstance(box, Diagram.Cut):
                return box.rebuild(arg=box.arg.foliation())
            return box
        layers = tuple(type(layer)(*map(inside, layer.boxes_or_types))
                       for layer in self.inside)
        return super(Diagram, self.ar(layers, self.dom, self.cod)).foliation()

    def bubble(self, *args, **params) -> Cut:
        """
        The :class:`Cut` of a diagram, a box of the :attr:`other` category.

        >>> p = Box("p").negative()
        >>> assert p.bubble() == Cut(p) == ~Box("p")
        """
        return self.other.Cut(self, *args, **params)

    def __invert__(self):
        """
        The complement ``~d``, the cut of the :meth:`negative` of ``d`` with
        the boundary of ``d``.

        >>> p = Box("p")
        >>> assert ~p == Cut(p.negative()) and (~p).colour == white
        """
        return self.negative().bubble(dom=self.dom, cod=self.cod)

    def conjunction(self, other: Diagram) -> Diagram:
        """
        The juxtaposition of two diagrams in their region, their tensor: ∧ in
        the white region and ∨ in the black one.

        >>> p, q = Box("p"), Box("q")
        >>> assert p.conjunction(q) == p @ q
        """
        return self @ other

    def __and__(self, other: Diagram) -> Diagram:
        """
        The conjunction, :meth:`conjunction` in the white region and
        ``~(~d | ~e)`` in the black one, so that a model reads it as ∧ in
        either.

        >>> p, q = Box("p").negative(), Box("q").negative()
        >>> M = Model(ar={"p": False, "q": True})
        >>> assert M(p & q) == M(p) @ M(q) and M(p).array.all()
        """
        if self.colour == black:
            return ~(~self | ~other)
        return self.conjunction(other)

    def __or__(self, other: Diagram) -> Diagram:
        """
        The disjunction, :meth:`conjunction` in the black region and
        ``~(~d & ~e)`` in the white one, so that a model reads it as ∨ in
        either.

        >>> p, q = Box("p"), Box("q")
        >>> M = Model(ar={"p": True, "q": True})
        >>> assert M(p | q).array.all()
        >>> assert not M(p.negative() | q.negative()).array.any()
        """
        if self.colour == black:
            return self.conjunction(other)
        return ~(~self & ~other)

    def relative_sum(self, other: Diagram) -> Diagram:
        """
        The relative sum, ∀ over the middle wire: ``~(~d >> ~e)`` in the
        white region, and the composition of the black one.

        >>> P, Q = Box("p").negative(), Box("q").negative()
        >>> assert P.relative_sum(Q) == P >> Q
        """
        if self.colour == black:
            return self >> other
        return ~(~self >> ~other)

    def par(self, other: Diagram) -> Diagram:
        """
        The product ∨ of two relations: ``~(~d @ ~e)`` in the white region,
        and the tensor of the black one.

        >>> P, Q = Box("p").negative(), Box("q").negative()
        >>> assert P.par(Q) == P @ Q
        """
        if self.colour == black:
            return self @ other
        return ~(~self @ ~other)

    @classmethod
    def blank(cls, dom: Ty, cod: Ty) -> Diagram:
        """
        The blank graph of a region from ``dom`` to ``cod``, with no box:
        true in the white region and false in the black, see :class:`Erasing`
        and :class:`Inserting`. An alpha type has no wire, so it is the
        identity.

        Parameters:
            dom : The domain.
            cod : The codomain, equal to the domain.

        >>> assert Assertion.blank(Ty(), Ty()) == Id(Ty())
        >>> assert not Model()(Denial.blank(Denial.Ty(), Denial.Ty())).array
        """
        if dom != cod:
            raise AxiomError(f"An alpha type has no wire, got {dom}, {cod}.")
        return cls.id(dom)

    def find_double_cut(self) -> rewrite.Rewrite | None:
        """
        The elimination of the first double cut of a diagram, the outermost
        first, as a rewrite of one :class:`DoubleCutting`, ``None`` when there
        is none, see :meth:`eliminate_double_cuts`.

        >>> p, q = Box("p"), Box("q")
        >>> print(p.find_double_cut(), "|", (p @ ~~q).find_double_cut())
        None | p >> DoubleCutting(q)
        """
        for i, layer in enumerate(self.inside):
            for k, box in enumerate(layer.boxes_or_types):
                found = box.find_double_cut()\
                    if isinstance(box, Diagram.Cut) else None
                if found is None:
                    continue
                hole = found.inside[0].context
                inside = layer.boxes_or_types
                context = self[:i] >> self.ar(
                    (type(layer)(*inside[:k], hole, *inside[k + 1:]), ),
                    layer.dom, layer.cod) >> self[i + 1:]
                result = self.Rewrite.Layer(context)
                return self.Rewrite((result, ), result.dom, result.cod)
        return None

    def eliminate_double_cuts(self) -> rewrite.Rewrite:
        """
        The rewrite that eliminates every double cut of a diagram, the
        outermost first, each with a :class:`DoubleCutting`: a proof that it is
        equivalent to its codomain, with no double cut.

        >>> p, q = Box("p"), Box("q")
        >>> proof = (~~(p @ ~~~~q)).eliminate_double_cuts()
        >>> for layer in proof.inside: print(layer)
        DoubleCutting(p >> ~~~~q)
        p >> DoubleCutting(~~q)
        p >> DoubleCutting(q)
        >>> assert proof.cod == p @ q
        """
        result = self.Rewrite.id(self)
        while (step := result.cod.find_double_cut()) is not None:
            result = result >> step
        return result

    def to_formula(self) -> Formula:
        """
        The formula of a diagram, see :meth:`Formula.from_diagram`, which a
        model reads as the diagram, see :meth:`Formula.to_diagram`.

        >>> p, q = Box("p"), Box("q")
        >>> print((p @ ~q).to_formula(), (~(p @ ~q)).to_formula())
        p & ~q ~(p & ~q)
        """
        return self.formula.from_diagram(self)

    @property
    def region(self) -> type[Assertion] | type[Denial]:
        """
        The category of the region around the diagram, :class:`Assertion`
        for the white sheet, :class:`Denial` inside an odd number of cuts:
        the category of the diagram.

        >>> p = Box("p")
        >>> assert p.region is Assertion and p.negative().region is Denial
        """
        return self.ar

    # Peirce's rules of inference, each the law of an :class:`Inference`.
    @axiom
    def double_cutting(cls, d: Self) -> Equation[Self]:
        """
        Two cuts with nothing between them vanish, see
        :class:`DoubleCutting`.
        """
        return cls.Equation(~~d, d)

    @axiom
    def iterating(cls, d: Self, e: Self) -> Equation[Self]:
        """ A graph beside a cut may be copied into it, see :class:`Iterating`.
        """
        return cls.Equation(
            d.conjunction(~e), d.conjunction(~d.conjunction(e)))

    @axiom
    def contraction(cls, d: Self) -> Equation[Self]:
        """ A graph may be copied in its own area, see :class:`Iterating`. """
        return cls.Equation(d, d.conjunction(d))

    # The photographic negative, a functor to the other region.
    @axiom
    def negative_composition(cls, f: Self) -> Equation:
        """ The negative preserves composition, e.g. of ``f`` and its dagger.
        """
        # pylint: disable-next=no-member  # other is a classproperty
        return cls.other.Equation(
            (f >> f[::-1]).negative(), f.negative() >> f[::-1].negative())

    @axiom
    def negative_tensor(cls, f: Self, g: Self) -> Equation:
        """ The negative preserves the tensor. """
        # pylint: disable-next=no-member  # other is a classproperty
        return cls.other.Equation(
            (f @ g).negative(), f.negative() @ g.negative())

    @axiom
    def negative_identity(cls, f: Self) -> Equation:
        """ The negative preserves identities. """
        identity = cls.id(f.dom).negative()
        # pylint: disable-next=no-member  # other is a classproperty
        return cls.other.Equation(identity, cls.other.id(f.dom.negative()))

    @axiom
    def negative_involution(cls, f: Self) -> Equation[Self]:
        """ The negative is its own inverse: an isomorphism. """
        return cls.Equation(f.negative().negative(), f)


for law in ("double_cutting", "iterating", "contraction"):
    setattr(Diagram, law, getattr(Diagram, law).failing(
        "a free diagram is no model: the law holds in every model, "
        "see beta.Model"))

for law in ("hypergraph_identity", "hypergraph_composition",
            "hypergraph_tensor", "hypergraph_section", "map_agreement"):
    setattr(Diagram, law, getattr(Diagram, law).inapplicable(
        "a hypergraph or a map is symmetric, it would lose the colour of "
        "a region"))


@category
class Assertion(Diagram):
    """
    The sheet of assertion, the category of white diagrams, on
    :class:`Assertion.Ty`, whose laws are read by a :class:`Model` as
    relations: a box ``R`` is ``R``, composition ∃ over the middle wire,
    the identity equality. A diagram there entails another when a model
    reads the first as a subset of the second, so that a graph may be
    erased, see :meth:`erasing`. :meth:`Diagram.negative` sends it to
    :class:`Denial`, the order reversed: the negative of an instance ``d <=
    e`` here is ``e' <= d'`` there, see :meth:`Inference.negative`.

    >>> p = Box("p")
    >>> step = Assertion.erasing.instance(p)
    >>> print(step.name, "|", step.dom, "|", step.cod.to_formula())
    erasing | p | Top
    >>> assert isinstance(step, Assertion.Inequation)
    """
    @category
    class Ty(Ty):
        """
        The types of the sheet of assertion, the :data:`white` region.

        >>> assert Assertion.Ty() == Assertion.Ty.id(white)
        """
        colour = white
        Nat = Ty.Nat  # pylint: disable=no-member  # @category sets it

    ob = Ty

    @axiom
    def erasing(cls, d: Self) -> Inequation[Self]:
        """
        A graph entails the blank graph, see :class:`Erasing`, compared in
        the :class:`Model` of seed 0, where every name is drawn, the free
        category having no order of its own, on terms of little fuel, since
        a model reads a wide permutation as a dense array.
        """
        return cls.entailment(
            d, d.blank(d.dom, d.cod), up_to=Model(seed=0))

    erasing = erasing.weaken(fuel=1)


@category
class Denial(Diagram):
    """
    The region inside an odd number of cuts, the category of black
    diagrams, on :class:`Denial.Ty`, read by a :class:`Model` as the De Morgan
    dual of relations: a box ``R`` is ¬R, composition the relative sum ⋆,
    ``R ⋆ S = ¬(¬R ; ¬S)``, the identity inequality. The blank graph entails
    any graph there, see :meth:`inserting`, being the negative of an
    :class:`Assertion`, where the blank graph is entailed by any.

    >>> p = Box("p").negative()
    >>> step = Denial.inserting.instance(p)
    >>> print(step.name, "|", step.dom.to_formula(), "|", step.cod)
    inserting | ~Top | p
    """
    @category
    class Ty(Ty):
        """
        The types of the region inside an odd number of cuts, :data:`black`.

        >>> assert Denial.Ty() == Denial.Ty.id(black)
        """
        colour, region = black, BlackRegion

    ob = Ty

    @axiom
    def inserting(cls, d: Self) -> Inequation[Self]:
        """
        The blank graph entails any graph, see :class:`Inserting`, compared as
        :meth:`Assertion.erasing` is.
        """
        return cls.entailment(d, d.blank(d.dom, d.cod), up_to=Model(seed=0))

    inserting = inserting.weaken(fuel=1)


Diagram.Assertion, Diagram.Denial = Assertion, Denial
Assertion.Ty.opposite, Denial.Ty.opposite = Denial.Ty, Assertion.Ty


@Diagram.extend
class Box(monoidal.Box, Diagram):
    """
    An alpha box is a proposition, a box on the unit type of its region.

    >>> assert Box("p").dom == Box("p").cod == Assertion.Ty()
    >>> assert Denial.Box("p").dom == Denial.Ty()
    """
    def __init__(self, name: str, dom=None, cod=None, **params):
        dom = self.ob() if dom is None else dom
        cod = dom if cod is None else cod
        super().__init__(name, dom, cod, **params)


@Diagram.factory
class Cut(Box):
    """
    A cut is a box of a region around a diagram of the :attr:`other`
    region, its boundary the :meth:`Diagram.negative` of that of the diagram
    by default: :data:`Cut` from a diagram of :class:`Denial` to one of
    :class:`Assertion`, ``Denial.Cut`` the other way round. A model reads it
    as the identity, the negation being in how it reads the region inside,
    see :class:`Model`, so that the cut of the negative of a diagram is its
    complement, which commutes with the converse: the dagger of a cut is the
    cut of the dagger. It is no functor box, the negation preserving neither
    identities nor composition.

    >>> p = Box("p").negative()
    >>> assert Cut(p).colour == white and Cut(p).arg.colour == black
    >>> assert Cut(p).dagger() == Cut(p.dagger())
    >>> print(Cut(p), Cut(Cut(p).negative()))
    ~p ~~p
    >>> Cut(Box("p"))
    Traceback (most recent call last):
    ...
    discopy.utils.AxiomError: A cut of peirce.alpha.Assertion holds a \
diagram of peirce.alpha.Denial, got one of peirce.alpha.Assertion.
    """
    serialised_attrs = classproperty(lambda cls: ("arg", ) + tuple(
        attr for attr in cls.ar.Box.serialised_attrs
        if attr not in ("*", "args", "method", "is_dagger")))

    def __init__(self, arg: Diagram, dom=None, cod=None, name="", **params):
        # pylint: disable-next=isinstance-second-argument-not-valid-type
        if not isinstance(arg, self.other):  # a classproperty
            raise AxiomError(
                f"A cut of {factory_name(self.ar)} holds a diagram of "
                f"{factory_name(self.other)}, got one of "
                f"{factory_name(arg.ar)}.")
        dom = arg.dom.negative() if dom is None else dom
        cod = arg.cod.negative() if cod is None else cod
        if params.pop("method", "bubble") != "bubble":
            raise ValueError("A cut is a bubble, its method is 'bubble'.")
        if params.pop("is_dagger", False):
            raise ValueError(
                "A cut commutes with the dagger: take the cut of the dagger.")
        super().__init__(name, dom, cod, args=(arg, ), **params)

    @property
    def is_complement(self) -> bool:
        """
        Whether the cut is the complement ``~d`` of a diagram ``d``, i.e. it
        has the boundary of ``d``, no name and no data.

        >>> assert (~Box("p")).is_complement
        >>> assert not Cut(Box("p").negative(), name="c").is_complement
        """
        boundary = self.arg.dom.negative(), self.arg.cod.negative()
        return (self.dom, self.cod) == boundary and not self.name\
            and self.data is None and not getattr(self, "z", 0)

    def rebuild(self, **changes) -> Cut:
        """
        The cut with some fields changed, its one arg given as ``arg`` or as
        the ``args`` of a bubble.

        >>> p, q = Box("p").negative(), Box("q").negative()
        >>> assert Cut(p).rebuild(args=(q, )) == Cut(q)
        """
        if "args" in changes:
            changes["arg"], = changes.pop("args")
        return super().rebuild(**changes)

    def find_double_cut(self) -> rewrite.Rewrite | None:
        """
        The elimination of this double cut, else of the first double cut
        inside it, see :meth:`Diagram.find_double_cut`, drawn inside this cut.

        >>> p = Box("p")
        >>> print((~p).find_double_cut(), "|", (~~p).find_double_cut())
        None | DoubleCutting(p)
        >>> print((~~~p).find_double_cut(), "|",
        ...       (~(p @ ~~p)).find_double_cut())
        DoubleCutting(~p) | ~(p >> DoubleCutting(p))
        >>> named = Cut((p @ ~~p).negative(), name="c")
        >>> assert named.find_double_cut().cod\\
        ...     == Cut((p @ p).negative(), name="c")
        """
        inner = self.arg
        box = inner.boxes[0] if len(inner.boxes) == 1 else None
        if isinstance(box, Diagram.Cut) and box == inner and box.is_complement\
                and DoubleCutting(box.arg).dom == self:
            return DoubleCutting(box.arg)
        found = inner.find_double_cut()
        fields = {attr: getattr(self, attr)
                  for attr in ("dom", "cod", "name", "data")}
        return None if found is None else found.bubble(**fields)

    def dagger(self) -> Cut:
        """
        The cut of the dagger of the arg, as complement and converse commute.

        >>> p = Box("p").negative()
        >>> assert Cut(p).dagger() == Cut(p.dagger()) and not Cut(p).is_dagger
        """
        return self.rebuild(
            arg=self.arg.dagger(), dom=self.cod, cod=self.dom)

    def __str__(self):
        if not self.is_complement:
            return super().__str__()
        inside = str(self.arg.negative())
        return "~" + (inside if " " not in inside else f"({inside})")

    def atoms(self) -> list:
        """
        The atoms of the diagram the cut prints the complement of, those of
        its arg in the other colour, when it is a complement.

        >>> p = Box("p")
        >>> assert (~p).atoms() == p.atoms()
        """
        if not self.is_complement:
            return super().atoms()
        return self.arg.negative().atoms()


class Inference[category](rewrite.Inequation):
    """
    An inference of Peirce's, a step of the rewrites of the ``category`` of
    its diagram, an alpha or a beta :class:`Diagram`.

    An inference is sound in the region of its diagrams: ``M(r.dom) <=
    M(r.cod)`` in every :class:`Model` ``M``, which reads a black diagram as
    the complement of its image, e.g. the blank black region as false. Every
    context is monotone in that reading, a cut too, since ``M(Cut(d)) ==
    M(d)``: a rewrite inside a cut, see
    :meth:`~discopy.rewrite.Rewrite.bubble`, is as sound as it is outside.
    Each one is the instance of a law of :class:`Diagram` or of its region,
    :class:`Assertion` or :class:`Denial`, see
    :class:`~discopy.rewrite.Inequation`, which
    :class:`beta.Model <discopy.peirce.beta.Model>`
    checks. It is the :meth:`negative` that reverses an inference, so that the
    complement ``~r`` of an inference ``r`` from ``d`` to ``e`` goes from
    ``~e`` to ``~d``, the cut of its negative.

    >>> p = Box("p")
    >>> step = ~Erasing(p)
    >>> print(step, "|", step.dom.to_formula(), "|", step.cod.to_formula())
    ~Inserting(p) | ~Top | ~p
    >>> assert not Model(ar={"p": False})(step.dom).array
    """
    @classmethod
    def levels(cls, C) -> tuple[type, ...]:
        """
        The inequations of the category, of which an inference is one, an
        equivalence being an equation too, e.g. :class:`DoubleCutting`.

        >>> assert Inference.levels(Diagram) == (Diagram.Inequation, )
        >>> assert isinstance(DoubleCutting(Box("p")), Diagram.Equation)
        """
        return (C.Equation[C], ) if issubclass(cls, Equation)\
            else (C.Inequation, )

    __str__, to_tree = rewrite.Step.__str__, rewrite.Step.to_tree
    from_tree = classmethod(rewrite.Step.from_tree.__func__)

    @staticmethod
    def category_of(*args, **kwargs) -> type:
        """ The category of the diagram, the first argument. """
        return (args[0] if args else kwargs["diagram"]).ar

    def negative(self) -> Inference:
        """
        The inference on the negatives of its diagrams, the other way round.

        >>> p = Box("p")
        >>> assert Erasing(p).negative() == Inserting(p.negative())
        """
        raise NotImplementedError

    def __invert__(self) -> rewrite.Rewrite:
        return self.negative().bubble()


class DoubleCutting(Inference, rewrite.Equation):
    """
    The elimination of a double cut, from ``~~d`` to ``d``, or its
    introduction when ``is_dagger``: an equivalence in either region, on a
    diagram with any boundary.

    Parameters:
        diagram : The diagram ``d`` inside the double cut.
        is_dagger : Whether to introduce the double cut instead.

    >>> p = Box("p")
    >>> step = DoubleCutting(p)
    >>> print(step, "|", step.dom, "|", step.cod)
    DoubleCutting(p) | ~~p | p
    >>> assert step.dagger() == DoubleCutting(p, is_dagger=True)
    >>> assert step.negative() == DoubleCutting(p.negative()).dagger()
    """
    serialised_attrs = ("diagram", "*", "is_dagger")

    def __init__(self, diagram: Diagram, *, is_dagger=False):
        self.diagram = diagram
        self.instantiate(diagram.ar.double_cutting, diagram,
                         name=f"DoubleCutting({diagram})", is_dagger=is_dagger)

    def __repr__(self):
        return factory_name(type(self)) + f"({self.diagram!r}"\
            + (", is_dagger=True)" if self.is_dagger else ")")

    def dagger(self) -> DoubleCutting:
        return type(self)(self.diagram, is_dagger=not self.is_dagger)

    def negative(self) -> DoubleCutting:
        return DoubleCutting(
            self.diagram.negative(), is_dagger=not self.is_dagger)


class Erasing(Inference):
    """
    The erasure of a diagram on the sheet of assertion, to the blank graph
    with its boundary, see :meth:`Diagram.blank`: the instance of
    :meth:`Assertion.erasing`, and whiskered it erases one of two graphs side
    by side. Its dagger, from the blank graph back to the diagram, is the
    reversed inequation, read with ``>=``.

    Parameters:
        diagram : The diagram to erase, in the white region.
        is_dagger : Whether to read it backwards.

    >>> p, q = Box("p"), Box("q")
    >>> step = p @ Erasing(q)
    >>> print(step, "|", step.dom.to_formula(), "|", step.cod.to_formula())
    p >> Erasing(q) | p & q | p
    >>> print(Erasing(p).dagger().symbols, Erasing(p).dagger().cod)
    ('>=',) p
    >>> Erasing(p.negative())
    Traceback (most recent call last):
    ...
    discopy.utils.AxiomError: Erase in the white region, insert in the black.
    """
    serialised_attrs = ("diagram", "*", "is_dagger")

    def __init__(self, diagram: Diagram, *, is_dagger=False):
        if diagram.region is not diagram.ar.Assertion:
            raise AxiomError(
                "Erase in the white region, insert in the black.")
        self.diagram = diagram
        self.instantiate(diagram.region.erasing, diagram,
                         name=f"Erasing({diagram})", is_dagger=is_dagger)

    def __repr__(self):
        return factory_name(type(self)) + f"({self.diagram!r}"\
            + (", is_dagger=True)" if self.is_dagger else ")")

    def dagger(self) -> Erasing:
        return type(self)(self.diagram, is_dagger=not self.is_dagger)

    def negative(self) -> Inserting:
        return Inserting(self.diagram.negative(), is_dagger=self.is_dagger)


class Inserting(Inference):
    """
    The insertion of a diagram in the black region, from the blank graph
    with its boundary, see :meth:`Diagram.blank`: the instance of
    :meth:`Denial.inserting`, the negative of an :class:`Erasing`.

    Parameters:
        diagram : The diagram to insert, in the black region.
        is_dagger : Whether to read it backwards.

    >>> p, q = Box("p"), Box("q")
    >>> step = ~Erasing(q)
    >>> print(step, "|", step.dom.to_formula(), "|", step.cod.to_formula())
    ~Inserting(q) | ~Top | ~q
    >>> Inserting(p)
    Traceback (most recent call last):
    ...
    discopy.utils.AxiomError: Insert in the black region, erase in the white.
    """
    serialised_attrs = ("diagram", "*", "is_dagger")

    def __init__(self, diagram: Diagram, *, is_dagger=False):
        if diagram.region is not diagram.ar.Denial:
            raise AxiomError(
                "Insert in the black region, erase in the white.")
        self.diagram = diagram
        self.instantiate(diagram.region.inserting, diagram,
                         name=f"Inserting({diagram.negative()})",
                         is_dagger=is_dagger)

    def __repr__(self):
        return factory_name(type(self)) + f"({self.diagram!r}"\
            + (", is_dagger=True)" if self.is_dagger else ")")

    def dagger(self) -> Inserting:
        return type(self)(self.diagram, is_dagger=not self.is_dagger)

    def negative(self) -> Erasing:
        return Erasing(self.diagram.negative(), is_dagger=self.is_dagger)


class Iterating(Inference, rewrite.Equation):
    """
    The iteration of a diagram ``d`` into the cut ``~e`` beside it, from
    ``d & ~e`` to ``d & ~(d & e)``, or into its own area, from ``d`` to
    ``d & d``, when there is no ``into``, or its deiteration when
    ``is_dagger``: an equivalence in either region, ``&`` being the
    juxtaposition of the region, see :meth:`Diagram.conjunction`. Deeper cuts
    are reached by iterating again from the copy, then deiterating it.

    Parameters:
        diagram : The diagram ``d`` to iterate.
        into : The diagram ``e`` whose complement it is iterated into, if
            any.
        is_dagger : Whether to deiterate instead.

    >>> p, q = Box("p"), Box("q")
    >>> step = Iterating(p, q)
    >>> print(step, "|", step.dom.to_formula(), "|", step.cod.to_formula())
    Iterating(p, q) | p & ~q | p & ~(p & q)
    >>> assert step.negative() == Iterating(
    ...     p.negative(), q.negative(), is_dagger=True)
    >>> print(step.caption, step.dagger().caption)
    Iterating Deiterating
    >>> print(Iterating(~p).cod.to_formula())
    ~p & ~p
    """
    serialised_attrs = ("diagram", "into", "*", "is_dagger")

    def __init__(self, diagram: Diagram, into: Diagram | None = None, *,
                 is_dagger=False):
        self.diagram, self.into = diagram, into
        statement, args = (diagram.ar.contraction, (diagram, ))\
            if into is None else (diagram.ar.iterating, (diagram, into))
        self.instantiate(
            statement, *args, is_dagger=is_dagger,
            name="Iterating(" + ", ".join(map(str, args)) + ")")

    def __repr__(self):
        into = "" if self.into is None else f", {self.into!r}"
        return factory_name(type(self)) + f"({self.diagram!r}{into}"\
            + (", is_dagger=True)" if self.is_dagger else ")")

    @property
    def caption(self) -> str:
        """
        Deiterating when reversed, else Iterating.

        >>> print(Iterating(Box("p")).dagger().caption)
        Deiterating
        """
        return "Deiterating" if self.is_dagger else "Iterating"

    def dagger(self) -> Iterating:
        return type(self)(
            self.diagram, self.into, is_dagger=not self.is_dagger)

    def negative(self) -> Iterating:
        into = None if self.into is None else self.into.negative()
        return type(self).__origin__(
            self.diagram.negative(), into, is_dagger=not self.is_dagger)


@Diagram.extend
class Functor(monoidal.Functor):
    """
    An alpha functor is a monoidal functor on the diagrams of a region,
    which sends a :class:`Cut` where its ``ar_map`` does, the diagram inside
    being of the other region: e.g. :meth:`Diagram.negative`, or a
    :class:`Model`, which negates its image.

    >>> F = Model(ar={"p": True}).functor()
    >>> assert not F(~Box("p")).array.any()
    """
    dom = cod = Diagram

    def __call__(self, other):
        if isinstance(other, Diagram.Cut):
            return self.image(other)
        return super().__call__(other)


class Model:
    """
    A model sends each wire to a finite set, by its name, and each box to a
    relation, its truth values as a Boolean array: a box and its
    :meth:`Diagram.negative` share their name, and so their relation.

    A model reads a diagram of :class:`Assertion` as relations and one of
    :class:`Denial` as their De Morgan dual: a black box ``R`` is ¬R, black
    composition the relative sum and the black identity inequality. A cut
    is the identity on values: the cut of a black diagram is read as the
    black diagram is. It is computed with the functor :meth:`functor`
    gives, which forgets the colours and negates each cut, negated once more
    when the diagram is black.

    Parameters:
        ob : The size of the set of each wire, by name.
        ar : The truth values of each box, by name.
        seed : The seed of the sizes and truth values of the names not
            given, see :meth:`generator`, ``None`` for none.

    >>> p = Box("p")
    >>> M = Model(ar={"p": True})
    >>> assert M(p).array.all() and not M(p.negative()).array.any()
    >>> from discopy import peirce
    >>> assert eval(repr(M)) == M
    >>> assert Model(seed=1)(p) == Model(seed=1)(p)
    """
    def __init__(self, ob: dict | None = None, ar: dict | None = None,
                 seed: int | None = None):
        self.ob, self.ar, self.seed = dict(ob or {}), dict(ar or {}), seed

    def __eq__(self, other):
        """
        Two models are equal when they send each name to the same size and
        the same truth values, in whatever order they were given.

        >>> assert Model(ar={"p": 1, "q": 0}) == Model(ar={"q": 0, "p": 1})
        >>> assert Model(ar={"p": [1]}) == Model(ar={"p": 1})
        """
        def values(mapping):
            return sorted(
                (key, numpy.asarray(value).reshape(-1).tolist())
                for key, value in mapping.items())
        return type(self) is type(other) and all(
            values(getattr(self, attr)) == values(getattr(other, attr))
            for attr in ("ob", "ar")) and self.seed == other.seed

    __hash__ = None

    def __repr__(self):
        seed = "" if self.seed is None else f", seed={self.seed!r}"
        return f"{factory_name(type(self))}(ob={self.ob!r}, ar={self.ar!r}"\
            + seed + ")"

    diagram: type[Diagram]
    """ The category of diagrams the model interprets, by default. """

    def functor(self, dom: type[Diagram] | None = None) -> monoidal.Functor:
        """
        The functor from the diagrams ``dom`` of both regions into
        :class:`~discopy.tensor.Tensor` of ``bool`` this model gives, which
        forgets the colour of the region around a diagram, a cut the
        negation of the image of its arg.

        >>> M = Model(ar={"p": True})
        >>> assert M.functor()(Box("p").negative()).array.all()
        """
        dom = self.diagram if dom is None else dom

        def ob_map(typ):
            return Dim(*(self.dim(wire.name) for wire in typ.inside))

        def ar_map(box):
            if isinstance(box, Diagram.Cut):
                result = self.functor(box.arg.ar)(box.arg).map(
                    operator.not_, dtype=bool)
                for _ in range(abs(getattr(box, "z", 0))):
                    result = result.r if box.z > 0 else result.l
                return result
            return Tensor[bool](self.array(box), *map(
                functor, (box.dom, box.cod)))

        functor = dom.Functor(
            ob_map, ar_map, dom=dom, cod=Tensor[bool],
            colour_map=lambda _: None)
        return functor

    def generator(self, name: str) -> numpy.random.Generator:
        """
        The generator of the size or truth values of a name not given, seeded
        by the :attr:`seed` and the name, so that every diagram with a box of
        that name reads it the same.

        >>> assert Model(seed=0).generator("p").integers(9) == 6
        """
        if self.seed is None:
            raise KeyError(name)
        return numpy.random.default_rng((self.seed, zlib.crc32(name.encode())))

    def dim(self, name: str) -> int:
        """
        The size of the set of a wire, by name: 2 for ``"Prop"``, the truth
        values, else the one given in :attr:`ob`, else 0 to 3 drawn from
        the :meth:`generator` of the name: the empty set is a model too.

        >>> M = Model(ob={"X": 3})
        >>> assert M.dim("X") == 3 and M.dim("Prop") == 2
        >>> assert Model(seed=0).dim("X") in (0, 1, 2, 3)
        """
        if name == "Prop":
            return 2
        if name in self.ob:
            return self.ob[name]
        return int(self.generator(name).integers(0, 4))

    def array(self, box: Diagram) -> list | numpy.ndarray:
        """
        The truth values of a box, by name, as given in :attr:`ar`, else
        drawn from the :meth:`generator` of the name.

        >>> M = Model(ar={"p": True})
        >>> assert M.array(Box("p")) is True
        >>> assert Model(seed=0).array(Box("p")).shape == (1, )
        """
        if box.name in self.ar:
            return self.ar[box.name]
        size = reduce(operator.mul, (
            self.dim(wire.name) for wire in (box.dom @ box.cod).inside), 1)
        return self.generator(box.name).integers(2, size=size) == 1

    def __call__(self, diagram: Diagram) -> Tensor:
        if not isinstance(diagram, (Assertion, Denial)):
            raise TypeError(
                "Expected a diagram of a region, "
                f"got {factory_name(diagram.ar)}.")
        result = self.functor(diagram.ar)(diagram)
        return result if isinstance(diagram, Assertion)\
            else result.map(operator.not_, dtype=bool)


CONNECTIVES = {
    "Top": 0, "Bottom": 0, "Not": 1,
    "And": 2, "Or": 2, "Implies": 2, "Iff": 2}
""" The propositional connectives by name, with the number of their
arguments. """

PYTHON = {"Or": (" | ", 2, 2, 3), "And": (" & ", 4, 4, 5),
          "Implies": (" <= ", 1, 2, 2)}
LATEX = {"Iff": (r" \leftrightarrow ", 1, 2, 2),
         "Implies": (r" \to ", 2, 3, 2),
         "Or": (r" \vee ", 3, 3, 4), "And": (r" \wedge ", 4, 4, 5)}
SYMBOLS = {"Top": r"\top", "Bottom": r"\bot"}
LEAN = {"Iff": (" ↔ ", 1, 2, 2), "Implies": (" → ", 2, 3, 2),
        "Or": (" ∨ ", 3, 4, 3), "And": (" ∧ ", 4, 5, 4)}
""" The binary connectives in Lean, with the precedence of each and of its
arguments: ``∧``, ``∨`` and ``→`` associate to the right, ``↔`` to none. """


LEAN_KEYWORDS = frozenset([
    "abbrev", "at", "attribute", "axiom", "break", "by", "calc", "catch",
    "class", "continue", "decreasing_by", "def", "deriving", "do", "else",
    "end", "example", "export", "extends", "finally", "for", "forall",
    "from", "fun", "have", "if", "import", "in", "include", "inductive",
    "infix", "infixl", "infixr", "instance", "let", "local", "macro",
    "match", "mutual", "namespace", "noncomputable", "notation", "obtain",
    "omit", "opaque", "open", "partial", "postfix", "prefix", "private",
    "protected", "return",
    "scoped", "section", "set_option", "show", "structure", "suffices",
    "syntax", "termination_by", "then", "theorem", "try", "universe",
    "unless", "unsafe",
    "variable", "where", "with", "Prop", "Sort", "Type"])
""" The keywords of Lean, which a name is not, see :func:`lean_name`. """


def lean_name(name: str, dotted: bool = False) -> str:
    """
    A name as a Lean identifier. Quote syntax in guillemets and prefix
    names of logical constants with ``atom:``: guillemets alone would
    still refer to the same declaration. Double an existing prefix.

    Parameters:
        name : The name.
        dotted : Whether the name may be the path of a declaration, i.e.
            components separated by dots, each an identifier or, as Lean
            prints it, a name that is not one in guillemets.

    >>> print(*map(lean_name, ["mortal", "first-order", "fun", "class"]))
    mortal «first-order» «fun» «class»
    >>> names = "include omit termination_by decreasing_by forall".split()
    >>> print(*map(lean_name, names))
    «include» «omit» «termination_by» «decreasing_by» «forall»
    >>> print(*map(lean_name, ["And", "Eq", "atom:Eq", "_", "café"]))
    «atom:And» «atom:Eq» «atom:atom:Eq» «_» «café»

    A path keeps its dots, any other name is one name:

    >>> names = ["ZW.complete", "Foo.«first-order».fun", "Foo.«fun»"]
    >>> print(*(lean_name(name, dotted=True) for name in names))
    ZW.complete Foo.«first-order».«fun» Foo.«fun»
    >>> names = ["Thm 5.27", "2505.05306", "Foo.bar-baz", "Eq", "Eq.refl"]
    >>> print(*(lean_name(name, dotted=True) for name in names))
    «Thm 5.27» «2505.05306» «Foo.bar-baz» «atom:Eq» Eq.refl
    """
    def identifier(part):
        return part.isascii() and part.isidentifier()

    def quote(part):
        return part if identifier(part) and part != "_"\
            and part not in LEAN_KEYWORDS else f"«{part}»"
    if name.startswith("atom:") or name in {
            "True", "False", "And", "Or", "Not", "Iff", "Eq", "Exists"}:
        return f"«atom:{name}»"
    component = r"«[^«»]+»|[^.«»]+"
    parts = re.findall(component, name)
    if dotted and re.fullmatch(rf"({component})(\.({component}))+", name)\
            and all(quote(part[1:-1]) == part if part[0] == "«"
                    else identifier(part) for part in parts):
        return ".".join(part if part[0] == "«" else quote(part)
                        for part in parts)
    return quote(name)


def latex_name(name: str) -> str:
    """
    A name as LaTeX: itself when it is one letter, upright otherwise.

    >>> print(latex_name("x"), latex_name("mortal"), latex_name("x_1"))
    x \\mathrm{mortal} \\mathrm{x\\_1}
    """
    escaped = name.replace("_", r"\_")
    return name if len(name) == 1 else rf"\mathrm{{{escaped}}}"


def complement(diagram: Diagram) -> Diagram:
    """
    The complement ``~d`` of a diagram, or ``e`` when it is ``~e``, so that
    the diagram of a formula has no double cut its connectives make, see
    :meth:`Formula.to_diagram`.

    >>> p = Box("p")
    >>> assert complement(p) == ~p and complement(~p) == p
    """
    box = diagram.boxes[0] if len(diagram.boxes) == 1 else None
    if isinstance(box, Diagram.Cut) and box == diagram\
            and box.is_complement:
        return box.arg.negative()
    return ~diagram


class Formula(Sortable, Serialisable):
    """
    A formula of propositional logic, built from atomic propositions
    :class:`Prop` and the connectives :data:`Top`, :data:`Bottom`, :data:`Not`,
    :data:`And`, :data:`Or`, :data:`Implies` and :data:`Iff`.

    Each dunder is sugar for applying a connective, so that the formula is the
    same either way:

    ==============  ======================  ==============
    Python          formula                 dunder
    ==============  ======================  ==============
    ``~p``          ``Not(p)``              ``__invert__``
    ``p & q``       ``And(p)(q)``           ``__and__``
    ``p | q``       ``Or(p)(q)``            ``__or__``
    ``p ^ q``       ``Not(Iff(p)(q))``      ``__xor__``
    ``p <= q``      ``Implies(p)(q)``       ``__le__``
    ``p >= q``      ``Implies(q)(p)``       ``__ge__``
    ==============  ======================  ==============

    >>> p, q = Prop("p"), Prop("q")
    >>> assert ~p == Not(p) and p & q == And(p)(q) and p | q == Or(p)(q)
    >>> assert p ^ q == Not(Iff(p)(q)) and (p <= q) == Implies(p)(q)
    >>> assert (p >= q) == Implies(q)(p) and Iff(p, q) == Iff(p)(q)

    Note
    ----
    ``==`` is the syntactic equality of formulas, and ``bool`` is not
    overloaded either. ``<=`` and ``>=`` are implication, so Python reads the
    chain ``p <= q <= r`` as ``(p <= q) and (q <= r)``: write ``(p <= q) <= r``
    or ``p <= (q <= r)``. Formulas are still sorted by ``<`` and ``>``, see
    :class:`~discopy.testable.Sortable`.

    The string of a formula reads back in Python, :meth:`to_latex` prints it
    as on the board:

    >>> print(p & ~q, p <= (q | p), p ^ q, (p <= q) <= p)
    p & ~q p <= q | p p ^ q (p <= q) <= p
    >>> print((p & ~q <= Bottom).to_latex())
    p \\wedge \\neg q \\to \\bot

    A formula evaluates in a :class:`Model` to the same truth value as its
    diagram, see :meth:`eval` and :meth:`to_diagram`, and the formula of a
    diagram is read with :meth:`Diagram.to_formula`:

    >>> M = Model(ar={"p": True, "q": False})
    >>> formula = (p | q) & ~q
    >>> assert formula.eval(M) == M(formula.to_diagram())
    >>> assert formula.eval(M).array.all()
    >>> assert M(formula.to_diagram().to_formula().to_diagram()).array.all()
    """
    @classmethod
    def logical(cls, name: str) -> Formula:
        """
        The propositional connective of a name.

        Parameters:
            name : The name of a connective in :data:`CONNECTIVES`.

        >>> assert Formula.logical("Not") == Not
        """
        return Connective(name)

    @property
    def logic(self) -> str | None:
        """
        The name of the logical connective this formula is, if it is one.

        >>> assert And.logic == "And" and Prop("And").logic is None
        """
        return None

    def __call__(self, *args: Formula) -> Formula:
        raise TypeError(f"{self} is not callable.")

    def __invert__(self):
        return self.logical("Not")(self)

    def __and__(self, other):
        return self.logical("And")(self, other)

    def __or__(self, other):
        return self.logical("Or")(self, other)

    def __xor__(self, other):
        return ~self.logical("Iff")(self, other)

    def __le__(self, other):
        return self.logical("Implies")(self, other)

    def __ge__(self, other):
        return self.logical("Implies")(other, self)

    def spine(self) -> tuple[Formula, list[Formula]]:
        """
        The head of a formula and the arguments it is applied to, in order.

        >>> p, q = Prop("p"), Prop("q")
        >>> assert (p & q).spine() == (And, [p, q])
        """
        return self, []

    def __str__(self):
        return self.to_python()

    def to_python(self, level: int = 0) -> str:
        """
        The formula as Python, in parentheses when its precedence is below
        ``level``: 1 for ``<=``, 2 for ``|``, 3 for ``^``, 4 for ``&``, 5 for
        ``~`` and 6 for a call.

        >>> p, q = Prop("p"), Prop("q")
        >>> assert (p | q).to_python(level=4) == "(p | q)"
        """
        text, precedence = self.python_and_precedence()
        return f"({text})" if precedence < level else text

    def to_argument(self) -> str:
        """ The formula as Python in the arguments of a call. """
        return self.to_python()

    def python_and_precedence(self) -> tuple[str, int]:
        """
        The formula as Python with its precedence, see :meth:`to_python`.
        """
        head, args = self.spine()
        name = head.logic
        if name == "Not" and len(args) == 1:
            inner, pair = args[0].spine()
            if inner.logic == "Iff" and len(pair) == 2:
                return f"{pair[0].to_python(3)} ^ {pair[1].to_python(4)}", 3
            return "~" + args[0].to_python(5), 5
        if name in PYTHON and len(args) == 2:
            symbol, level, left, right = PYTHON[name]
            return args[0].to_python(left) + symbol\
                + args[1].to_python(right), level
        text = str(head.name)
        if args:
            text += f"({', '.join(arg.to_argument() for arg in args)})"
        return text, 6

    def to_latex(self, level: int = 0) -> str:
        """
        The formula in the notation of logic as LaTeX, in parentheses when its
        precedence is below ``level``: 0 for a binder, 1 for ↔, 2 for →, 3
        for ∨, 4 for ∧, 5 for =, 6 for ¬ and 7 for an application.

        >>> p, q = Prop("p"), Prop("q")
        >>> print((p | q <= Iff(q, Top)).to_latex())
        p \\vee q \\to (q \\leftrightarrow \\top)
        """
        text, precedence = self.latex_and_precedence()
        return f"({text})" if precedence < level else text

    def _repr_latex_(self) -> str:
        """
        The formula in math mode, which a notebook shows.

        >>> print(Prop("p")._repr_latex_())
        $p$
        """
        return f"${self.to_latex()}$"

    def latex_and_precedence(self) -> tuple[str, int]:
        """ The formula as LaTeX with its precedence, see :meth:`to_latex`. """
        head, args = self.spine()
        name = head.logic
        if name in ("Top", "Bottom"):
            return SYMBOLS[name], 7
        if name == "Not" and len(args) == 1:
            return r"\neg " + args[0].to_latex(6), 6
        if name in LATEX and len(args) == 2:
            symbol, level, left, right = LATEX[name]
            return args[0].to_latex(left) + symbol\
                + args[1].to_latex(right), level
        text = latex_name(name or str(head.name))
        if args:
            text += f"({', '.join(arg.to_latex() for arg in args)})"
        return text, 7

    def to_lean(self, level: int = 0, ob: dict[str, str] | None = None
                ) -> str:
        """
        The formula as a Lean proposition, in parentheses when its precedence
        is below ``level``: 0 for a binder, 1 for ↔, 2 for →, 3 for ∨, 4 for
        ∧, 5 for =, 6 for ¬, 7 for an application and 8 for an atom. A name
        is a Lean identifier, see :func:`lean_name`.

        Parameters:
            level : The precedence the context asks for.
            ob : The Lean type of each sort, by name, see
                :meth:`beta.Formula.to_lean
                <discopy.peirce.beta.Formula.to_lean>`.

        >>> p, q = Prop("p"), Prop("q-r")
        >>> print((p & q | ~p & Top).to_lean())
        p ∧ «q-r» ∨ ¬p ∧ True
        >>> print(((p & q) & p).to_lean())
        (p ∧ «q-r») ∧ p
        >>> print((Prop("True") & Top | Prop("False") & Bottom).to_lean())
        «atom:True» ∧ True ∨ «atom:False» ∧ False

        A connective missing arguments is its Lean declaration, ``→`` the
        function it denotes:

        >>> print(And(p).to_lean(), "|", Implies(p).to_lean())
        And p | (fun a b : Prop => a → b) p
        """
        text, precedence = self.lean_and_precedence(ob or {})
        return f"({text})" if precedence < level else text

    def lean_and_precedence(self, ob: dict[str, str]) -> tuple[str, int]:
        """
        The formula as Lean with its precedence, see :meth:`to_lean`.

        >>> print(*(~Prop("p")).lean_and_precedence({}))
        ¬p 6
        """
        head, args = self.spine()
        name = head.logic
        if name in ("Top", "Bottom"):
            return {"Top": "True", "Bottom": "False"}[name], 8
        if name == "Not" and len(args) == 1:
            return "¬" + args[0].to_lean(6, ob), 6
        if name in LEAN and len(args) == 2:
            symbol, level, left, right = LEAN[name]
            return args[0].to_lean(left, ob) + symbol\
                + args[1].to_lean(right, ob), level
        text = lean_name(str(head.name), dotted=True) if name is None\
            else "(fun a b : Prop => a → b)" if name == "Implies" else name
        if args:
            return text + "".join(
                " " + arg.to_lean(8, ob) for arg in args), 7
        return text, 8

    @staticmethod
    def connective(name: str, values: list[int]) -> int:
        """
        The truth value of a propositional connective on truth values ``0`` or
        ``1``.

        >>> assert Formula.connective("Implies", [1, 0]) == 0
        """
        a, b = (values + [0, 0])[:2]
        return int({
            "Top": True, "Bottom": False, "Not": not a, "And": a and b,
            "Or": a or b, "Implies": not a or b, "Iff": a == b}[name])

    def value(self, model: Model) -> int:
        """ The truth value of a propositional formula in a model, 0 or 1. """
        raise NotImplementedError

    def eval(self, model: Model) -> Tensor:
        """
        The truth value of a propositional formula in a :class:`Model`, as a
        scalar Boolean tensor.

        Parameters:
            model : The model assigning truth values to atomic propositions.

        >>> p, q = Prop("p"), Prop("q")
        >>> M = Model(ar={"p": True, "q": False})
        >>> assert (p & ~q).eval(M).array.all()
        >>> assert not (p <= q).eval(M).array.any()
        """
        return Tensor[bool](
            numpy.array([bool(self.value(model))], dtype=bool), Dim(), Dim(1))

    def to_diagram(self) -> Diagram:
        """
        The alpha diagram of a propositional formula: a conjunction is a
        tensor, a negation a :class:`Cut`, a disjunction ``~(~p & ~q)`` and an
        implication Peirce's scroll ``~(p & ~q)``, with no double cut its
        connectives make, see :func:`complement`.

        >>> p, q = Prop("p"), Prop("q")
        >>> assert (p & q).to_diagram() == Box("p") @ Box("q")
        >>> assert (p <= q).to_diagram() == ~(Box("p") @ ~Box("q"))
        """
        raise NotImplementedError

    @classmethod
    def read(cls, diagram: Diagram) -> Formula:
        """
        The propositional formula of an alpha diagram in one region, see
        :meth:`from_diagram`.
        """
        for box in diagram.boxes:
            if box.args and not isinstance(box, Diagram.Cut):
                raise AxiomError(messages.NO_MODALITY.format(box))
        formulas = [
            ~cls.read(box.arg) if isinstance(box, Diagram.Cut)
            else Prop(box.name)
            for box in diagram.boxes]
        return reduce(operator.and_, formulas) if formulas\
            else cls.logical("Top")

    @classmethod
    def from_diagram(cls, diagram: Diagram) -> Formula:
        """
        The propositional formula of an alpha diagram: a box is a
        :class:`Prop`, boxes side by side are a conjunction, a cut is a
        negation and a diagram in the black region is the negation of the one
        in white.

        >>> p, q = Box("p"), Box("q")
        >>> print(Formula.from_diagram(p @ ~q))
        p & ~q
        >>> print((p | q).negative().to_formula())
        ~~(~p & ~q)
        """
        result = cls.read(diagram)
        return ~result if diagram.colour == black else result

    @classmethod
    def strategy(cls):
        """
        Generate propositional formulas on ``p``, ``q``, ``r``, :data:`Top`
        and :data:`Bottom`.

        >>> from hypothesis import find
        >>> assert isinstance(find(Formula.strategy(), lambda _: True),
        ...                   Formula)
        """
        from hypothesis import strategies as st

        leaves = st.sampled_from([
            Prop("p"), Prop("q"), Prop("r"), Top, Bottom])
        return st.recursive(
            leaves, lambda inner: st.one_of(
                inner.map(operator.invert),
                *(st.builds(op, inner, inner) for op in (
                    operator.and_, operator.or_, operator.xor,
                    operator.le, operator.ge, Iff))),
            max_leaves=5)


class Prop(Formula):
    """
    An atomic proposition of propositional logic.

    Parameters:
        name : The name of the proposition.

    >>> p = Prop("p")
    >>> assert isinstance(p, Formula) and p.to_diagram() == Box("p")
    """
    serialised_attrs = ("name", )

    def __init__(self, name: str):
        if not isinstance(name, str):
            raise TypeError(f"Expected a proposition name, got {name!r}.")
        self.name = name

    def __eq__(self, other):
        return type(self) is type(other) and self.name == other.name

    def __hash__(self):
        return hash((factory_key(type(self)), self.name))

    def __repr__(self):
        return f"{factory_name(type(self))}({self.name!r})"

    def to_tree(self) -> dict:
        return {"factory": factory_name(type(self)), "name": self.name}

    @classmethod
    def from_tree(cls, tree: dict) -> Prop:
        return cls(tree["name"])

    def atoms(self) -> list:
        """ The atomic proposition itself. """
        return [self]

    def value(self, model: Model) -> int:
        return int(bool(numpy.asarray(model.array(Box(self.name)),
                                      dtype=bool).item()))

    def to_diagram(self) -> Diagram:
        return Box(self.name)


class Connective(Formula):
    """
    A propositional connective, applied to zero or more formulas up to its
    arity in :data:`CONNECTIVES`.

    Parameters:
        name : The name of the connective.
        args : The formulas it is applied to.

    >>> p, q = Prop("p"), Prop("q")
    >>> assert Connective("And", p, q) == And(p)(q) == p & q
    """
    serialised_attrs = ("name", "args")

    def __init__(self, name: str, *args: Formula, **params):
        if name not in CONNECTIVES:
            raise ValueError(
                f"Unknown connective {name!r}, "
                f"use Prop({name!r}) for an atom.")
        args = tuple(params.pop("args", args))
        if len(args) > CONNECTIVES[name]:
            raise TypeError(
                f"{name} takes at most {CONNECTIVES[name]} arguments, "
                f"got {len(args)}.")
        for arg in args:
            if not isinstance(arg, (Prop, Connective))\
                    or (isinstance(arg, Connective)
                        and len(arg.args) != arg.arity):
                raise TypeError(
                    f"Expected a propositional formula, got {arg}.")
        self.name, self.args = name, args

    @property
    def logic(self) -> str:
        return self.name

    @property
    def arity(self) -> int:
        """ The number of propositional arguments this connective takes. """
        return CONNECTIVES[self.name]

    def __call__(self, *args: Formula) -> Connective:
        return Connective(self.name, *self.args, *args)

    def spine(self) -> tuple[Formula, list[Formula]]:
        return (Connective(self.name), list(self.args)) if self.args\
            else (self, [])

    def __eq__(self, other):
        return type(self) is type(other)\
            and (self.name, self.args) == (other.name, other.args)

    def __hash__(self):
        return hash((factory_key(type(self)), self.name, self.args))

    def __repr__(self):
        args = "".join(f", {arg!r}" for arg in self.args)
        return f"{factory_name(type(self))}({self.name!r}{args})"

    def to_tree(self) -> dict:
        return {"factory": factory_name(type(self)), "name": self.name,
                "args": [arg.to_tree() for arg in self.args]}

    @classmethod
    def from_tree(cls, tree: dict) -> Connective:
        return cls(tree["name"], *(from_tree(arg)
                                   for arg in tree.get("args", ())))

    def atoms(self) -> list:
        """ The atomic propositions occurring in this formula. """
        return list(dict.fromkeys(
            atom for arg in self.args for atom in arg.atoms()))

    def value(self, model: Model) -> int:
        if len(self.args) != self.arity:
            raise TypeError(
                f"Expected a propositional formula, got {self}.")
        return self.connective(
            self.name, [arg.value(model) for arg in self.args])

    def to_diagram(self) -> Diagram:
        if len(self.args) != self.arity:
            raise TypeError(
                f"Expected a propositional formula, got {self}.")
        if self.name == "Top":
            return Id(Ty())
        if self.name == "Bottom":
            return ~Id(Ty())
        if self.name == "Not":
            return ~self.args[0].to_diagram()
        p, q = self.args
        if self.name == "And":
            return p.to_diagram() @ q.to_diagram()
        if self.name == "Or":
            return ~(complement(p.to_diagram()) @ complement(q.to_diagram()))
        if self.name == "Implies":
            return ~(p.to_diagram() @ complement(q.to_diagram()))
        return ((p <= q) & (q <= p)).to_diagram()


Top, Bottom, Not, And, Or, Implies, Iff = map(Formula.logical, CONNECTIVES)

Model.diagram = Diagram
Rewrite = rewrite.Rewrite[Assertion]
Ty, Box, Cut = (  # ty: ignore[invalid-assignment]
    Assertion.Ty, Assertion.Box, Assertion.Cut)


def Id(typ: Ty | None = None) -> Diagram:
    """
    The identity of a type in the region of its colour, as the string of an
    identity prints it, :class:`Assertion` by default.

    >>> assert Id(Denial.Ty()) == Denial.id(Denial.Ty())
    >>> assert Id() == Assertion.id()
    """
    region = Denial if isinstance(typ, Denial.Ty) else Assertion
    return region.id() if typ is None else region.id(typ)


Diagram.formula = Formula

globals().update({
    name: getattr(Assertion, name) for name in factories(Assertion)
    if name not in globals() and isinstance(getattr(Assertion, name), type)})

export(__name__)
