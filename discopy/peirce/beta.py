"""
Peirce's beta graphs: first-order logic as the calculus of neo-Peircean
relations (NPR) of :cite:t:`BonchiEtAl24`, a cartesian bicategory, the white
one, and a cocartesian one, the black one, on the same objects, as
:mod:`~discopy.hypergraph` diagrams with every wire coloured by its region.

Peirce's lines of identity are the white spiders. The black structure is the
white one seen through a cut: the black copy is ``~copy``, the black
composition :meth:`alpha.Diagram.relative_sum` and the black tensor
:meth:`alpha.Diagram.par`. A :class:`Model` is a functor into
:class:`~discopy.tensor.Tensor` of ``bool``.

Summary
-------

.. autosummary::
    :template: class.rst
    :nosignatures:
    :toctree:

    Wire
    Ty
    Diagram
    Box
    Spider
    Swap
    Cut
    Extending
    Iterating
    Copying
    Discarding
    Projecting
    Functor
    Model
    Sort
    Exp
    Syntax
    Formula
    Constant
    Variable
    Application
    Lambda
    Kappa
    Graph

.. admonition:: Functions

    .. autosummary::
        :template: function.rst
        :nosignatures:
        :toctree:

        Forall
        Exists
        Eq
        quantifier

.. autodata:: Prop
.. autodata:: Top
.. autodata:: Bottom
.. autodata:: Not
.. autodata:: And
.. autodata:: Or
.. autodata:: Implies
.. autodata:: Iff

The inferences :class:`~discopy.peirce.alpha.DoubleCutting`,
:class:`~discopy.peirce.alpha.Erasing`,
:class:`~discopy.peirce.alpha.Inserting` and
:class:`~discopy.peirce.alpha.Iterating` of :mod:`~discopy.peirce.alpha` are
imported here, steps of :data:`Rewrite` on beta diagrams.

A relation and its complement
-----------------------------
A relation ``R`` on a set of two elements, its complement, union and
intersection with its converse, its relative sum with itself:

>>> x = Ty("x")
>>> R = Box("R", x, x)
>>> M = Model(ob={"x": 2}, ar={"R": [[True, False], [True, True]]})
>>> M(R).array.astype(int).tolist()
[[1, 0], [1, 1]]
>>> M(~R).array.astype(int).tolist()
[[0, 1], [0, 0]]
>>> M(R & R[::-1]).array.astype(int).tolist()
[[1, 0], [0, 1]]
>>> M(R | R[::-1]).array.astype(int).tolist()
[[1, 1], [1, 1]]
>>> M(R.relative_sum(R)).array.astype(int).tolist()
[[1, 1], [1, 1]]

Each dunder is the relation of its definition, in every model of 0 to 3
elements, on all their relations up to two elements, a sample for three:

>>> from itertools import product
>>> import numpy as np
>>> S = Box("S", x, x)
>>> for n in (0, 1, 2, 3):
...     relations = list(product((0, 1), repeat=n * n))[::1 if n < 3 else 17]
...     for r, s in zip(relations, reversed(relations)):
...         M = Model(ob={"x": n}, ar={"R": r, "S": s})
...         rel = lambda d: M(d).array.reshape(n, n)
...         r, s = rel(R), rel(S)
...         assert (rel(~R) == ~r).all()
...         assert (rel(R & S) == (r & s)).all()
...         assert (rel(R | S) == (r | s)).all()
...         assert (rel(R >> S) == (r @ s > 0)).all()
...         assert (rel(R.relative_sum(S)) == ~(~r @ ~s > 0)).all()
...         assert (rel(R[::-1]) == r.T).all()

The double cut is the identity in every model of 0 to 3 elements, on every
relation of each:

>>> for n in (0, 1, 2, 3):
...     for r in product((0, 1), repeat=n * n):
...         M = Model(ob={"x": n}, ar={"R": r})
...         assert M(~~R) == M(R)

A formula of first-order logic is compiled to a beta graph, see
:meth:`Formula.to_diagram`: ``X.forall(lambda x:
P(x) <= Q(x))``, every ``P`` is ``Q``, is ``~X.exists(lambda x: P(x) &
~Q(x))``, a cut around a line of identity out of nothing into ``P`` and the
cut of ``Q``: Peirce's scroll, with no double cut. It reads back as that
formula, see :meth:`~discopy.peirce.alpha.Diagram.to_formula`, equal in
every model of two elements:

>>> X = Sort("X")
>>> P, Q = (X >> Prop)("P"), (X >> Prop)("Q")
>>> formula = X.forall(lambda x: P(x) <= Q(x))
>>> diagram = formula.to_diagram()
>>> print(diagram.to_formula())
~X.exists(lambda x0: P(x0) & ~Q(x0))
>>> for p, q in product(product((0, 1), repeat=2), repeat=2):
...     M = Model(ob={"X": 2}, ar={"P": list(p), "Q": list(q)})
...     assert formula.eval(M) == M(diagram) == diagram.to_formula().eval(M)
>>> diagram.draw(
...     figsize=(3.5, 7.5), doctest="docs/_static/peirce/forall.svg")

.. image:: /_static/peirce/forall.svg
    :align: center

A formula of higher-order logic is compiled in the same way: a variable of
the sort ``X >> Prop`` is a wire of the subsets of ``X``, applied by the box
``In`` of membership. ``(X >> Prop).forall(lambda P: X.exists(lambda x:
P(x)))``, every subset has an element, reads back with ``In`` as an atom and
is false in every model, the empty subset having none:

>>> higher = (X >> Prop).forall(lambda P: X.exists(lambda x: P(x)))
>>> powerset = higher.to_diagram()
>>> print(powerset)
~(Spider(0, 1, (X >> Prop)) >> ~((X >> Prop) @ Spider(0, 1, X) >> In))
>>> print(powerset.to_formula())
~(X >> Prop).exists(lambda x0: ~X.exists(lambda x1: In(x0, x1)))
>>> for n in (1, 2, 3):
...     M = Model(ob={"X": n})
...     assert not higher.eval(M).array.any()
...     assert higher.eval(M) == M(powerset) == powerset.to_formula().eval(M)
>>> powerset.draw(doctest="docs/_static/peirce/powerset.svg")

.. image:: /_static/peirce/powerset.svg
    :align: center

Proofs
------
The inferences of :mod:`~discopy.peirce.alpha` are steps of :data:`Rewrite`
on relations too, each line of identity shared by the graphs it joins. Modus
ponens for two relations, ``R & (R <= S)`` entails ``S``: deiterate ``R``
out of the scroll, eliminate the double cut around ``S``, erase ``R``, whose
lines are left loose. Each step is sound in every model of one or two
elements, and the last diagram is ``S`` in each:

>>> R, S = Box("R", x, x), Box("S", x, x)
>>> copy, merge = Spider(1, 2, x), Spider(2, 1, x)
>>> proof = Iterating(R, ~S, is_dagger=True)\\
...     >> (R @ DoubleCutting(S)).whisker(left=copy, right=merge)\\
...     >> (Erasing(R) @ S).whisker(left=copy, right=merge)
>>> assert proof.dom == R & ~(R & ~S)
>>> for layer in proof.inside: print(layer)
Iterating(R, ~S)[::-1]
Spider(1, 2, x) >> R @ x >> x @ DoubleCutting(S) >> Spider(2, 1, x)
Spider(1, 2, x) >> Erasing(R) @ x >> x @ S >> Spider(2, 1, x)
>>> for n in (1, 2):
...     for r, s in product(product((0, 1), repeat=n * n), repeat=2):
...         M = Model(ob={"x": n}, ar={"R": r, "S": s})
...         assert M(proof.cod) == M(S)
...         for layer in proof.inside:
...             assert (M(layer.dom).array <= M(layer.cod).array).all()
>>> _ = proof.to_gif(timestep=800,
...     doctest="docs/_static/peirce/relational-modus-ponens.gif")

.. image:: /_static/peirce/relational-modus-ponens.gif
    :align: center

A double cut is eliminated wherever it is, e.g. inside the cut of a
universal, see :meth:`~discopy.peirce.alpha.Diagram.eliminate_double_cuts`:

>>> twice = X.forall(lambda x: ~~(P(x) <= Q(x))).to_diagram()
>>> proof = twice.eliminate_double_cuts()
>>> print(*proof.inside)
~(Spider(0, 1, X) >> DoubleCutting(Spider(1, 2, X) >> P @ X >> ~Q))
>>> assert proof.cod == diagram

The drinker's paradox, in a bar that is not empty someone is such that if
they drink then everybody drinks, ``∃x ⊤ ⊢ ∃x (D(x) → ∀y D(y))``, is proved
from the blank sheet in 18 steps, by excluded middle: each step is sound in
every model of 0 to 3 elements, and the drinker alone is false in the empty
one.

.. image:: /_static/peirce/drinker.gif
    :align: center

Diagrams are a sound and complete axiomatisation of first-order logic
---------------------------------------------------------------------

This theorem concerns NPR in Lean. Python's :data:`NPR` still lacks the
two laws relating a box to its converse
(`#1060 <https://github.com/rel-int/discopy-next/issues/1060>`_).

The sentence compiles from its parse to a theorem of ``discolean/``, the
Lean of DisCoPy: it is proved equivalent to completeness, which is proved.
Bobcat, :meth:`~discopy.lambek.bobcat.Parser.from_pretrained`, parses it
into this derivation, with :meth:`~discopy.lambek.bobcat.Derivation.conjoin`
making *and* a word that coordinates two adjectives, written out here so that
the example runs without PyTorch; a slow test parses the sentence and checks
that it prints the same statement:

>>> headline = {"type": "ba", "cat": "S[dcl]", "children": [
...     {"type": "u", "cat": "NP", "children": [
...         {"cat": "N", "word": "Diagrams"}]},
...     {"type": "fa", "cat": r"S[dcl]\\NP", "children": [
...         {"cat": r"(S[dcl]\\NP)/NP", "word": "are"},
...         {"type": "fa", "cat": "NP", "children": [
...             {"cat": "NP[nb]/N", "word": "a"},
...             {"type": "fa", "cat": "N", "children": [
...                 {"type": "ba", "cat": "N/N", "children": [
...                     {"cat": "N/N", "word": "sound"},
...                     {"type": "fa", "cat": r"(N/N)\\(N/N)", "children": [
...                         {"cat": r"((N/N)\\(N/N))/(N/N)", "word": "and"},
...                         {"cat": "N/N", "word": "complete"}]}]},
...                 {"type": "fa", "cat": "N", "children": [
...                     {"cat": "N/PP", "word": "axiomatisation"},
...                     {"type": "fa", "cat": "PP", "children": [
...                         {"cat": "PP/NP", "word": "of"},
...                         {"type": "u", "cat": "NP", "children": [
...                             {"type": "fa", "cat": "N", "children": [
...                                 {"cat": "N/N", "word": "first-order"},
...                                 {"cat": "N", "word": "logic"}
...                             ]}]}]}]}]}]}]}]}

A Montague lexicon, :class:`~discopy.montague.Lexicon`, evaluates it to a
formula, its one reading, and :meth:`~discopy.peirce.alpha.Formula.to_lean`
prints it as Lean, the individuals ``E`` being the calculi on diagrams:

>>> from discopy.montague import Lexicon
>>> formula, = Lexicon().readings(headline)
>>> print(formula.to_lean(ob={"E": "Calculus S"}))
∃ y : Calculus S, Diagrams y ∧ (∃ y_ : Calculus S, ((sound y_ ∧ \
axiomatisation (of (fun Q : (Calculus S → Prop) => ∃ y : Calculus S, \
(«first-order» y ∧ logic y) ∧ Q y)) y_) ∧ complete y_ ∧ axiomatisation (of \
(fun Q : (Calculus S → Prop) => ∃ y : Calculus S, («first-order» y ∧ logic \
y) ∧ Q y)) y_) ∧ y = y_)
>>> from discopy.lambek.categorial import tree2diagram
>>> tree2diagram(headline).draw(
...     figsize=(12, 7), doctest="docs/_static/peirce/headline.svg")

.. image:: /_static/peirce/headline.svg
    :align: center

That proposition is ``Headline`` in ``discolean/DisCoLean/Statements/\
Peirce.lean``, which defines each word: *diagrams* are the derivations of the
laws of NPR in Lean, *first-order logic* is inclusion in every model, the
empty one included, *sound* and *complete* say that a calculus derives only
and all of it, and an *axiomatisation* of a logic derives what it does.
``soundness`` proves that the derivations of NPR hold in every model,
``headline_iff_complete`` that, given it, ``Headline`` is completeness, and
``completeness`` that every inclusion that holds in every model is derived,
with the model of a Henkin theory: ``headline`` is a theorem. The Lean states
the laws of :data:`NPR` in its own terms, e.g. ``box_unit`` for a box only,
that of every diagram, ``linear_adjoint``, being derived from it, and two
laws :data:`NPR` does not have yet, ``converse_cup`` and ``converse_cap``, a
box sliding through a cup or a cap as its converse, without which
completeness fails.

The reading is not the one a logician writes in three places. *And* needs
``conjoin``: on Bobcat's tree as it comes, the lexicon fails, its rule for
``N/N[conj]`` read as a composition. The bare plural *diagrams* is a
predicate and the copula an existential, so the subject is some calculus of
diagrams, the one there is. *Sound* and *complete* are intersective
adjectives, so they cannot say of what logic a calculus is sound, and their
definitions in Lean name first-order logic themselves.
"""

from __future__ import annotations

import operator
import re
from functools import reduce
from inspect import signature
from itertools import chain, count, product
from typing import Callable, Self, TypeVar, cast

import numpy

from discopy import (
    closed, hypergraph, messages, monoidal, rewrite, rigid, symmetric,
    testable)
from discopy import cospan
from discopy.abc import Category
from discopy.peirce import alpha
# pylint: disable-next=unused-import  # re-exported
from discopy.peirce.alpha import (  # noqa: F401
    white, Inference, DoubleCutting, Erasing, Inserting)
from discopy.tensor import Dim, Tensor
from discopy.testable import (
    Hom, Inequation, Obj, Testable, Unit, Var, axiom)
from discopy.utils import AxiomError, category, export


class Wire(hypergraph.Wire):
    """
    A beta wire is a hypergraph wire on one region, :data:`white` by default.

    >>> assert Wire("x").dom == Wire("x").cod == white
    """
    def __init__(self, name: str, z: int = 0, dom=white, cod=None,
                 **params):
        super().__init__(name, z, dom=dom, cod=dom if cod is None else cod,
                         **params)


@category
class Ty(hypergraph.Ty):
    """
    A beta type is a hypergraph type of :class:`Wire`, each wire of the
    colour of its region: the types of each region are a class of their
    own, :class:`Assertion.Ty` and :class:`Denial.Ty`, see
    :class:`alpha.Ty`.

    >>> assert Assertion.Ty("x", "y") == Assertion.Ty(Wire("x"), Wire("y"))
    >>> assert Denial.Ty("x").inside[0].dom == alpha.black
    >>> assert Assertion.Ty("x").negative() == Denial.Ty("x")
    >>> Assertion.Ty(Wire("x", dom=alpha.black))
    Traceback (most recent call last):
    ...
    TypeError: A type of peirce.beta.Assertion.Ty is white, got black.
    """
    Atom = Wire
    typeparams = classmethod(alpha.Ty.typeparams.__func__)
    coloured = classmethod(alpha.Ty.coloured.__func__)
    colour, region = None, alpha.Region
    opposite: type[Ty]

    def __init__(self, *inside, dom=None, cod=None, **params):
        if not inside and not params.get("inside"):
            dom, cod = self.coloured(dom, cod)
        super().__init__(*inside, dom=dom, cod=cod, **params)
        for wire in self.inside:
            self.coloured(wire.dom, wire.cod)

    # pylint: disable-next=redefined-outer-name  # x as in monoidal.Ty
    def cast_wire(self, x):
        """
        A wire of the type, a name given as a wire of its colour.

        >>> assert Denial.Ty().cast_wire("x") == Wire("x", dom=alpha.black)
        """
        if isinstance(x, str) and self.colour is not None:
            return self.Atom(x, dom=self.colour)
        return super().cast_wire(x)

    def negative(self) -> Ty:
        """
        The type of the other region with the same wires.

        >>> assert Denial.Ty("x").negative() == Assertion.Ty("x")
        """
        return self.opposite(*map(alpha.negative_wire, self.inside))

    @classmethod
    def strategy(cls, **params):
        """
        Generate the types of a region, see :meth:`alpha.Ty.strategy`.

        >>> from hypothesis import find
        >>> assert find(Denial.Ty.strategy(), len).colour == alpha.black
        """
        if cls.colour is None:
            raise NotImplementedError
        return super().strategy(**params)

    @classmethod
    def generator_strategy(cls, *, dom=None, cod=None):
        """
        Generate the types of one wire of the colour of the region.

        >>> from hypothesis import find
        >>> x = find(Assertion.Ty.generator_strategy(), lambda _: True)
        >>> assert len(x) == 1 and x.colour == white
        """
        # pylint: disable=unused-argument  # the colour is the region's
        return cls.Atom.strategy().map(lambda wire: cls(wire.name))


C0, C1 = (cast(TypeVar, param) for param in Category.__type_params__)
""" The objects and arrows of a sequent, as in :mod:`~discopy.abc`. """


@category
class Diagram(alpha.Diagram, hypergraph.Diagram):
    """
    A beta diagram is a hypergraph diagram with coloured wires, the dunders
    of :class:`alpha.Diagram` lifted from propositions to relations.

    >>> x = Ty("x")
    >>> R, S = Box("R", x, x), Box("S", x, x)
    >>> assert R & S == Spider(1, 2, x) >> R @ S >> Spider(2, 1, x)
    >>> assert R | S == ~(~R & ~S) and R.relative_sum(S) == ~(~R >> ~S)

    The axioms of NPR, Fig. 9 of :cite:t:`BonchiEtAl24`, are the laws of
    :data:`NPR`, each stated once on :class:`Diagram` in white, e.g.
    :meth:`Diagram.copying`, its figure in its documentation. A law is stated
    as an :meth:`~discopy.peirce.alpha.Diagram.entailment`, a step from its
    first term to its second in :class:`Assertion` and the other way round in
    :class:`Denial`, so the black figures are the :class:`Denial` cells of the
    white laws. On free diagrams the matrix declares the laws from
    ``discard_counit`` onwards failing. :class:`Model` checks the canonical
    instance of each in both regions, in models drawn by their seed:

    >>> step = Denial.copying.canonical()
    >>> print(step.dom, "|", step.cod)
    Spider(1, 2, A) >> f @ A >> B @ f | f >> Spider(1, 2, B)
    >>> assert all(Model.axioms[law](Model(seed=0)) for law in NPR)
    """
    ob = Ty
    strategy = classmethod(alpha.Diagram.strategy.__func__)
    Trace = classmethod(hypergraph.Diagram.dual_trace.__func__)

    def draw(self, **params):
        """
        Draw a beta diagram with the corner of every box cut, its bottom right
        and that of its converse top right, i.e. the mirror image, as in
        Table 1 of :cite:t:`BonchiEtAl24`, see
        :meth:`~discopy.drawing.backend.Backend.chop_corner`.

        >>> x = Ty("x")
        >>> R = Box("R", x, x)
        >>> (R >> R[::-1]).draw(
        ...     doctest="docs/_static/peirce/converse.svg")

        .. image:: /_static/peirce/converse.svg
            :align: center
        """
        return hypergraph.Diagram.draw(self, **{"asymmetry": .125, **params})

    def up_to(self) -> cospan.hypergraph.Hypergraph | frozenset:
        """
        The term a law compares a diagram as: the hypergraph of its
        :meth:`uncoloured` diagram, the multiset of them for a sum.

        >>> x = Ty("x")
        >>> R = Box("R", x, x)
        >>> assert (R @ x >> x @ R).up_to() == (x @ R >> R @ x).up_to()
        """
        return hypergraph.Equation.up_to(self.uncoloured())

    def unfuse(self) -> Diagram:
        """
        The diagram with its spiders unfused, see
        :meth:`hypergraph.Diagram.unfuse`, those inside a cut too, in the
        region of the cut.

        >>> x = Ty("x")
        >>> d = ~Spider(1, 3, x)
        >>> spider = Denial.Spider(1, 3, x.negative())
        >>> assert d.unfuse().boxes[0].arg == spider.unfuse() != spider
        """
        def ar_map(box):
            if isinstance(box, Diagram.Cut):
                return box.rebuild(arg=box.arg.unfuse())
            return box.unfuse() if isinstance(box, hypergraph.Spider) else box
        return self.ar.Functor(
            lambda typ: typ, ar_map, dom=self.ar, cod=self.ar)(self)

    def uncoloured(self) -> hypergraph.Diagram:
        """
        The hypergraph diagram with the colours forgotten, each cut a bubble.

        >>> x = Ty("x")
        >>> assert Box("R", x, x).uncoloured() == hypergraph.Box(
        ...     "R", hypergraph.Ty("x"), hypergraph.Ty("x"))
        """
        def ob_map(typ):
            return hypergraph.Ty(*(
                hypergraph.Wire(wire.name, wire.z) for wire in typ.inside))

        def ar_map(box):
            return hypergraph.Box(
                box.name, functor(box.dom), functor(box.cod), data=box.data)
        functor = hypergraph.Functor(
            ob_map, ar_map, dom=Diagram, cod=hypergraph.Diagram,
            colour_map=lambda _: None)
        return functor(self)

    def simplify(self) -> Diagram:
        """
        The diagram with the spiders of every region fused, its lines of
        identity each one spider, the inside of each bubble, i.e. each cut or
        modality, simplified first: each region goes back and forth to its
        hypergraph, its boxes and bubbles carried as they are, then
        takes its colour back. A line of identity with two ends is a cap or a
        cup, and one that branches into a bubble crosses it once, see
        :meth:`Box.copy_inside`.

        >>> E, R = Ty("E"), Box("R", Ty("E", "E"), unit)
        >>> line = Spider(0, 1, E) >> Spider(1, 2, E) >> R
        >>> print((~~line).simplify())
        ~(~(Cap(E, E) >> R))
        >>> assert (~~line).simplify().up_to() == (~~line).up_to()
        """
        colour, wires = self.colour, {}

        def ob_map(typ):
            keys = [repr((type(wire).__qualname__, wire.name))
                    for wire in typ.inside]
            wires.update(
                (key, (type(wire), wire.name))
                for key, wire in zip(keys, typ.inside))
            return hypergraph.Ty(*(
                hypergraph.Wire(key, wire.z)
                for key, wire in zip(keys, typ.inside)))

        def opaque(box):
            return hypergraph.Box(
                box.name, uncolour(box.dom), uncolour(box.cod), data=box)

        def image(box):
            if isinstance(box, Diagram.Cut):
                return opaque(box.rebuild(arg=box.arg.simplify()))
            if box.args:
                return opaque(box.rebuild(
                    args=tuple(arg.simplify() for arg in box.args)))
            return uncolour(box)
        uncolour = hypergraph.Functor(
            ob_map, opaque, dom=self.ar, cod=hypergraph.Diagram,
            colour_map=lambda _: None)
        recolour = hypergraph.Functor(
            lambda typ: self.ob(*(
                cls(name, wire.z, dom=colour)
                for wire in typ.inside
                for cls, name in [wires[wire.name]]),
                dom=colour),
            lambda box: box.data, dom=hypergraph.Diagram, cod=self.ar,
            colour_map=lambda _: colour)
        region = hypergraph.Diagram.id(uncolour(self.dom))
        for layer in self.inside:
            for box, offset in layer.boxes_and_offsets:
                cod = region.cod
                region >>= cod[:offset] @ image(box)\
                    @ cod[offset + len(box.dom):]
        graph, boxes, box_wires = region.to_hypergraph(), [], []
        for box, (legs, outputs) in zip(graph.boxes, graph.box_wires):
            data = box.data.dagger() if box.is_dagger else box.data
            bubble, legs = data.copy_inside(legs)
            boxes.append(opaque(bubble))
            box_wires.append((legs, outputs))
        return recolour(type(graph)(
            graph.dom, graph.cod, tuple(boxes),
            (graph.dom_wires, tuple(box_wires), graph.cod_wires),
            spider_types=graph.spider_types,
            offsets=graph.offsets).to_diagram())

    @classmethod
    def blank(cls, dom: Ty, cod: Ty) -> Diagram:
        """
        The blank graph of a region from ``dom`` to ``cod``: its lines of
        identity loose, discarded and started, the full relation in the
        white region and the empty one in the black, see :class:`Erasing`.

        Parameters:
            dom : The domain.
            cod : The codomain.

        >>> x = Ty("x")
        >>> M = Model(ob={"x": 2})
        >>> assert M(Assertion.blank(x, x)).array.all()
        >>> assert not M(Denial.blank(x.negative(), x.negative())).array.any()
        """
        return cls.spiders(1, 0, dom) >> cls.spiders(0, 1, cod)

    def conjunction(self, other: Diagram) -> Diagram:
        """
        The juxtaposition of two parallel relations in their region: copy,
        then both, then co-copy, their intersection in the white region and
        their union in the black one.

        >>> x = Ty("x")
        >>> R, S = Box("R", x, x), Box("S", x, x)
        >>> assert R.conjunction(S) == R & S
        """
        return self.spiders(1, 2, self.dom) >> self @ other\
            >> self.spiders(2, 1, self.cod)

    # The axioms of NPR, Fig. 9 of the paper, each stated once in white: the
    # black figures are their instances in Denial, the order reversed, see
    # alpha.Diagram.entailment. The equations of Fig. 2 are
    # the inherited laws of copy, merge and spiders, e.g.
    # copy_coassociativity and eye_popping.
    @axiom
    def discard_counit[X: Obj[C0]](
            cls, x: Var[C0, X]) -> Inequation[Hom[C1, Unit[C0], Unit[C0]]]:
        """ Starting then discarding a line entails nothing (Fig. 2). """
        start = cls.spiders(0, 1, x)
        return cls.entailment(
            start >> cls.spiders(1, 0, x), cls.id(start.dom), up_to=cls.up_to)

    @axiom
    def copy_counit[X: Obj[C0]](
            cls, x: Var[C0, X]
    ) -> Inequation[Hom[C1, testable.Tensor[X, X], testable.Tensor[X, X]]]:
        """ Merging then copying two lines entails them (Fig. 2). """
        return cls.entailment(
            cls.spiders(2, 1, x) >> cls.spiders(1, 2, x), cls.id(x @ x),
            up_to=cls.up_to)

    @axiom
    def discard_unit[X: Obj[C0]](
            cls, x: Var[C0, X]) -> Inequation[Hom[C1, X, X]]:
        """ A line entails a discarded and a started one (Fig. 2). """
        return cls.entailment(
            cls.id(x), cls.spiders(1, 0, x) >> cls.spiders(0, 1, x),
            up_to=cls.up_to)

    @axiom
    def copy_unit[X: Obj[C0]](
            cls, x: Var[C0, X]) -> Inequation[Hom[C1, X, X]]:
        """
        A line entails its copy merged (Fig. 2), redundant on purpose as in
        the paper: :meth:`eye_popping` is the equation.
        """
        return cls.entailment(
            cls.id(x), cls.spiders(1, 2, x) >> cls.spiders(2, 1, x),
            up_to=cls.up_to)

    @axiom
    def copying[A: Obj[C0], B: Obj[C0]](
            cls, f: Hom[C1, A, B]
    ) -> Inequation[Hom[C1, A, testable.Tensor[B, B]]]:
        """ A relation then copy entails copy then two of it (Fig. 2). """
        return cls.entailment(
            f >> cls.spiders(1, 2, f.cod), cls.spiders(1, 2, f.dom) >> f @ f,
            up_to=cls.up_to)

    @axiom
    def discarding[A: Obj[C0], B: Obj[C0]](
            cls, f: Hom[C1, A, B]) -> Inequation[Hom[C1, A, Unit[C0]]]:
        """ A relation then discard entails discard (Fig. 2). """
        return cls.entailment(
            f >> cls.spiders(1, 0, f.cod), cls.spiders(1, 0, f.dom),
            up_to=cls.up_to)

    @axiom
    def frobenius_law[X: Obj[C0]](
            cls, x: Var[C0, X]
    ) -> testable.Equation[
            Hom[C1, testable.Tensor[X, X], testable.Tensor[X, X]]]:
        """ The Frobenius law of copy and merge (Fig. 2). """
        copy, merge = cls.spiders(1, 2, x), cls.spiders(2, 1, x)
        return cls.Equation(copy @ x >> x @ merge, x @ copy >> merge @ x)

    @axiom
    def linear_distributivity_left[
            A: Obj[C0], B: Obj[C0], C: Obj[C0], D: Obj[C0]](
            cls, f: Hom[C1, A, B], g: Hom[C1, B, C], h: Hom[C1, C, D]
    ) -> Inequation[Hom[C1, A, D]]:
        """ Composition distributes over the relative sum (Fig. 4). """
        return cls.entailment(
            f >> ~(~g >> ~h), ~(~(f >> g) >> ~h), up_to=cls.up_to)

    @axiom
    def linear_distributivity_right[
            A: Obj[C0], B: Obj[C0], C: Obj[C0], D: Obj[C0]](
            cls, f: Hom[C1, A, B], g: Hom[C1, B, C], h: Hom[C1, C, D]
    ) -> Inequation[Hom[C1, A, D]]:
        """ The mirror image of :meth:`linear_distributivity_left` (Fig. 4).
        """
        return cls.entailment(
            ~(~f >> ~g) >> h, ~(~f >> ~(g >> h)), up_to=cls.up_to)

    @axiom
    def swap_white_unit[X: Obj[C0], Y: Obj[C0]](
            cls, x: Var[C0, X], y: Var[C0, Y]
    ) -> Inequation[Hom[C1, testable.Tensor[X, Y], testable.Tensor[X, Y]]]:
        """
        The white swap is left linear adjoint to the black one, its unit
        (Fig. 4): the counit is its :class:`Denial` instance.
        """
        return cls.entailment(
            cls.id(x @ y), ~(~cls.swap(x, y) >> ~~cls.swap(y, x)),
            up_to=cls.up_to)

    @axiom
    def swap_black_unit[X: Obj[C0], Y: Obj[C0]](
            cls, x: Var[C0, X], y: Var[C0, Y]
    ) -> Inequation[Hom[C1, testable.Tensor[X, Y], testable.Tensor[X, Y]]]:
        """
        The black swap is left linear adjoint to the white one, its unit
        (Fig. 4): the counit is its :class:`Denial` instance.
        """
        return cls.entailment(
            cls.id(x @ y), ~(~~cls.swap(x, y) >> ~cls.swap(y, x)),
            up_to=cls.up_to)

    @axiom
    def box_unit[A: Obj[C0], B: Obj[C0]](
            cls, f: Hom[C1, A, B]) -> Inequation[Hom[C1, A, A]]:
        """
        A relation is left linear adjoint to the complement of its converse
        (Fig. 4): the counit is the :class:`Denial` instance on ``f[::-1]``,
        the black unit and counit the instances on ``~f``.
        """
        return cls.entailment(
            cls.id(f.dom), ~(~f >> ~~f[::-1]), up_to=cls.up_to)

    @axiom
    def par_identity[X: Obj[C0], Y: Obj[C0]](
            cls, x: Var[C0, X], y: Var[C0, Y]
    ) -> Inequation[Hom[C1, testable.Tensor[X, Y], testable.Tensor[X, Y]]]:
        """ The white identity entails its black product (Fig. 4). """
        return cls.entailment(
            cls.id(x @ y), ~(~cls.id(x) @ ~cls.id(y)), up_to=cls.up_to)

    @axiom
    def linear_strength_left[
            A: Obj[C0], B: Obj[C0], C: Obj[C0], D: Obj[C0],
            E: Obj[C0], F: Obj[C0]](
            cls, f: Hom[C1, A, B], g: Hom[C1, B, C],
            h: Hom[C1, D, E], k: Hom[C1, E, F]
    ) -> Inequation[Hom[C1, testable.Tensor[A, D], testable.Tensor[C, F]]]:
        """
        The tensor is linearly strong over the relative sum (Fig. 4): the
        black product over composition is its :class:`Denial` instance on
        the complements ``~f``, ``~g``, ``~h``, ``~k``.
        """
        return cls.entailment(
            ~(~f >> ~g) @ ~(~h >> ~k), ~(~(f @ h) >> ~~(~g @ ~k)),
            up_to=cls.up_to)

    @axiom
    def linear_strength_right[
            A: Obj[C0], B: Obj[C0], C: Obj[C0], D: Obj[C0],
            E: Obj[C0], F: Obj[C0]](
            cls, f: Hom[C1, A, B], g: Hom[C1, B, C],
            h: Hom[C1, D, E], k: Hom[C1, E, F]
    ) -> Inequation[Hom[C1, testable.Tensor[A, D], testable.Tensor[C, F]]]:
        """ The mirror image of :meth:`linear_strength_left` (Fig. 4). """
        return cls.entailment(
            ~(~f >> ~g) @ ~(~h >> ~k), ~(~~(~f @ ~h) >> ~(g @ k)),
            up_to=cls.up_to)

    @axiom
    def copy_black_merge_unit[X: Obj[C0]](
            cls, x: Var[C0, X]) -> Inequation[Hom[C1, X, X]]:
        """
        Copy is left linear adjoint to the black merge (Fig. 5): the counit
        of black copy and merge is its :class:`Denial` instance.
        """
        return cls.entailment(cls.id(x), ~(
            ~cls.spiders(1, 2, x) >> ~~cls.spiders(2, 1, x)), up_to=cls.up_to)

    @axiom
    def discard_black_start_unit[X: Obj[C0]](
            cls, x: Var[C0, X]) -> Inequation[Hom[C1, X, X]]:
        """ Discard is left linear adjoint to the black start (Fig. 5). """
        return cls.entailment(cls.id(x), ~(
            ~cls.spiders(1, 0, x) >> ~~cls.spiders(0, 1, x)), up_to=cls.up_to)

    @axiom
    def black_copy_merge_unit[X: Obj[C0]](
            cls, x: Var[C0, X]) -> Inequation[Hom[C1, X, X]]:
        """ The black copy is left linear adjoint to merge (Fig. 5). """
        return cls.entailment(cls.id(x), ~(
            ~~cls.spiders(1, 2, x) >> ~cls.spiders(2, 1, x)), up_to=cls.up_to)

    @axiom
    def black_discard_start_unit[X: Obj[C0]](
            cls, x: Var[C0, X]) -> Inequation[Hom[C1, X, X]]:
        """ The black discard is left linear adjoint to start (Fig. 5). """
        return cls.entailment(cls.id(x), ~(
            ~~cls.spiders(1, 0, x) >> ~cls.spiders(0, 1, x)), up_to=cls.up_to)

    @axiom
    def merge_black_copy_unit[X: Obj[C0]](
            cls, x: Var[C0, X]
    ) -> Inequation[Hom[C1, testable.Tensor[X, X], testable.Tensor[X, X]]]:
        """ Merge is left linear adjoint to the black copy (Fig. 5). """
        return cls.entailment(cls.id(x @ x), ~(
            ~cls.spiders(2, 1, x) >> ~~cls.spiders(1, 2, x)), up_to=cls.up_to)

    @axiom
    def start_black_discard_unit[X: Obj[C0]](
            cls, x: Var[C0, X]) -> Inequation[Hom[C1, Unit[C0], Unit[C0]]]:
        """ Start is left linear adjoint to the black discard (Fig. 5). """
        start = cls.spiders(0, 1, x)
        return cls.entailment(cls.id(start.dom), ~(
            ~start >> ~~cls.spiders(1, 0, x)), up_to=cls.up_to)

    @axiom
    def black_merge_copy_unit[X: Obj[C0]](
            cls, x: Var[C0, X]
    ) -> Inequation[Hom[C1, testable.Tensor[X, X], testable.Tensor[X, X]]]:
        """ The black merge is left linear adjoint to copy (Fig. 5). """
        return cls.entailment(cls.id(x @ x), ~(
            ~~cls.spiders(2, 1, x) >> ~cls.spiders(1, 2, x)), up_to=cls.up_to)

    @axiom
    def black_start_discard_unit[X: Obj[C0]](
            cls, x: Var[C0, X]) -> Inequation[Hom[C1, Unit[C0], Unit[C0]]]:
        """ The black start is left linear adjoint to discard (Fig. 5). """
        start = cls.spiders(0, 1, x)
        return cls.entailment(cls.id(start.dom), ~(
            ~~start >> ~cls.spiders(1, 0, x)), up_to=cls.up_to)

    @axiom
    def linear_frobenius_black_white[X: Obj[C0]](
            cls, x: Var[C0, X]
    ) -> testable.Equation[
            Hom[C1, testable.Tensor[X, X], testable.Tensor[X, X]]]:
        """
        The Frobenius law of the black copy and the white merge (Fig. 5),
        that of the white copy and the black merge in the black region its
        :class:`Denial` instance.
        """
        copy, merge = cls.spiders(1, 2, x), cls.spiders(2, 1, x)
        return cls.Equation(~copy @ x >> x @ merge, x @ copy >> ~merge @ x)

    @axiom
    def linear_frobenius_white_black[X: Obj[C0]](
            cls, x: Var[C0, X]
    ) -> testable.Equation[
            Hom[C1, testable.Tensor[X, X], testable.Tensor[X, X]]]:
        """ The Frobenius law of the white copy and the black merge (Fig. 5).
        """
        copy, merge = cls.spiders(1, 2, x), cls.spiders(2, 1, x)
        return cls.Equation(copy @ x >> x @ ~merge, x @ ~copy >> merge @ x)

    @axiom
    def de_morgan[A: Obj[C0], B: Obj[C0]](
            cls, f: Hom[C1, A, B], g: Hom[C1, A, B]
    ) -> testable.Equation[Hom[C1, A, B]]:
        """ The complement of a conjunction is the disjunction of the
        complements. """
        return cls.Equation(~(f & g), ~f | ~g)


for law in ("str_transparency", "yanking", "scalar_sliding"):
    setattr(Diagram, law, getattr(Diagram, law).modulo(Diagram.up_to))

NPR = (
    "copy_coassociativity", "copy_counitality", "copy_cocommutativity",
    "merge_associativity", "merge_unitality", "merge_commutativity",
    "frobenius_law", "eye_popping", "double_cutting",
    "discard_counit", "copy_counit",
    "discard_unit", "copy_unit", "copying", "discarding",
    "linear_distributivity_left", "linear_distributivity_right",
    "swap_white_unit", "swap_black_unit", "box_unit", "par_identity",
    "linear_strength_left", "linear_strength_right", "copy_black_merge_unit",
    "discard_black_start_unit", "black_copy_merge_unit",
    "black_discard_start_unit", "merge_black_copy_unit",
    "start_black_discard_unit", "black_merge_copy_unit",
    "black_start_discard_unit", "linear_frobenius_black_white",
    "linear_frobenius_white_black", "de_morgan")
""" The axioms of NPR, Fig. 9 of :cite:t:`BonchiEtAl24`, by name, each
checked by :class:`Model` on its canonical instance in both regions. """

for law in NPR[NPR.index("discard_counit"):]:
    setattr(Diagram, law, getattr(Diagram, law).failing(
        "a free diagram is no model: the law holds in every model, "
        "see Model"))


@Diagram.extend
class Equation(hypergraph.Equation):
    """
    The equation of beta diagrams, compared up to the hypergraphs of its
    terms with their colours forgotten, see :meth:`Diagram.uncoloured`: a
    hypergraph has no coloured wire, and the colours of a term are those of
    its boundary, each cut swapping them.

    >>> x = Ty("x")
    >>> R = Box("R", x, x)
    >>> assert Equation(R @ x >> x @ R, x @ R >> R @ x)
    >>> assert not Equation(~R, R)
    """
    up_to = staticmethod(Diagram.up_to)


@category
class Assertion(alpha.Assertion, Diagram):
    """
    The sheet of assertion of beta graphs, see :class:`alpha.Assertion`,
    where a line of identity extends into a cut, see :meth:`extending`.

    >>> x = Ty("x")
    >>> assert Box("R", x, x).region is Assertion
    """
    @category
    class Ty(Ty):
        """
        The types of the sheet of assertion, their wires white.

        >>> assert Assertion.Ty("x").inside[0].dom == white
        """
        colour = white
        Nat = Ty.Nat  # pylint: disable=no-member  # @category sets it

    ob = Ty

    @axiom
    def extending[A: Obj[C0]](
            cls, p: Hom[C1, A, Unit[C0]], q: Hom[C1, A, Unit[C0]]
    ) -> Inequation[Hom[C1, Unit[C0], Unit[C0]]]:
        """
        A line of identity extends into a cut beside it: ``∃x p(x)`` and
        ``¬∃y q(y)`` entail ``∃x (p(x) ∧ ¬q(x))``, see :class:`Extending`,
        compared as :meth:`alpha.Assertion.erasing` is.
        """
        line = cls.spiders(0, 1, p.dom)
        return Inequation(
            (line >> p) @ ~(line >> q), line >> p.conjunction(~q),
            up_to=Model(seed=0))

    extending = extending.weaken(fuel=1)


@category
class Denial(alpha.Denial, Diagram):
    """
    The region inside an odd number of cuts of beta graphs, see
    :class:`alpha.Denial`, its generators those of :class:`Assertion` on
    black wires.

    >>> x = Ty("x")
    >>> assert Box("R", x, x).negative().region is Denial
    >>> assert Denial.Spider(1, 2, Denial.Ty("x"))\\
    ...     == Spider(1, 2, x).negative()
    """
    @category
    class Ty(Ty):
        """
        The types of the region inside an odd number of cuts, their wires
        black.

        >>> assert Denial.Ty("x").inside[0].dom == alpha.black
        """
        colour, region = alpha.black, alpha.BlackRegion

    ob = Ty
    str_transparency = Diagram.str_transparency.failing(
        "a string prints no colour: a black generator reads back white")


Diagram.Assertion, Diagram.Denial = Assertion, Denial
Assertion.Ty.opposite, Denial.Ty.opposite = Denial.Ty, Assertion.Ty


class Extending(Inference):
    """
    The extension of a line of identity into the cut beside it, from
    ``∃x d(x) ∧ ¬∃y h(y)`` to ``∃x (d(x) ∧ ¬h(x))``: the instance of
    :meth:`Assertion.extending`, sound in every model, see :class:`Model`.

    Parameters:
        diagram : The predicate ``d`` on the line, from its wire to nothing.
        target : The predicate ``h`` in the cut, from the same wire.

    >>> from itertools import product
    >>> x = Ty("x")
    >>> D = Box("D", x, Ty())
    >>> step = Extending(Spider(1, 0, x), D)
    >>> print(step.caption, "|", step.dom.to_formula())
    Extending | x.exists(lambda x0: ~x.exists(lambda x1: D(x1)))
    >>> print(step.cod.to_formula())
    x.exists(lambda x0: ~D(x0))
    >>> for n in (1, 2):
    ...     for bits in product((0, 1), repeat=n):
    ...         M = Model(ob={"x": n}, ar={"D": list(bits)})
    ...         assert M(step.dom).array <= M(step.cod).array
    """
    serialised_attrs = ("diagram", "target", "*", "is_dagger")

    def __init__(self, diagram: Diagram, target: Diagram, *,
                 is_dagger=False):
        self.diagram, self.target = diagram, target
        self.instantiate(diagram.ar.Assertion.extending, diagram, target,
                         name=f"Extending({diagram}, {target})",
                         is_dagger=is_dagger)

    def __repr__(self):
        return f"beta.Extending({self.diagram!r}, {self.target!r}"\
            + (", is_dagger=True)" if self.is_dagger else ")")

    def dagger(self) -> Extending:
        return type(self)(
            self.diagram, self.target, is_dagger=not self.is_dagger)


class Copying(Inference):
    """
    The copying of a relation: from ``d`` then copy to copy then ``d`` on
    each copy, the instance of :meth:`Diagram.copying`, as
    :class:`~discopy.braided.BraidSliding` is that of ``braid_sliding``.

    Parameters:
        diagram : The relation ``d`` to copy.
        is_dagger : Whether to read it backwards.

    >>> x = Ty("x")
    >>> d = Box("d", x, x)
    >>> step = Copying(d)
    >>> print(step.dom, "|", step.cod)
    d >> Spider(1, 2, x) | Spider(1, 2, x) >> d @ x >> x @ d
    >>> assert step.negative() == Copying(d.negative())
    """
    serialised_attrs = ("diagram", "*", "is_dagger")

    def __init__(self, diagram: Diagram, *, is_dagger=False):
        self.diagram = diagram
        self.instantiate(diagram.ar.copying, diagram,
                         name=f"Copying({diagram})", is_dagger=is_dagger)

    def __repr__(self):
        return f"beta.Copying({self.diagram!r}"\
            + (", is_dagger=True)" if self.is_dagger else ")")

    def dagger(self) -> Copying:
        return type(self)(self.diagram, is_dagger=not self.is_dagger)

    def negative(self) -> Copying:
        return Copying(self.diagram.negative(), is_dagger=self.is_dagger)


class Discarding(Inference):
    """
    The deleting of a relation: from ``d`` then discard to discard, the
    instance of :meth:`Diagram.discarding`.

    Parameters:
        diagram : The relation ``d`` to delete.
        is_dagger : Whether to read it backwards.

    >>> x = Ty("x")
    >>> step = Discarding(Box("d", x, x))
    >>> print(step.dom, "|", step.cod)
    d >> Spider(1, 0, x) | Spider(1, 0, x)
    """
    serialised_attrs = ("diagram", "*", "is_dagger")

    def __init__(self, diagram: Diagram, *, is_dagger=False):
        self.diagram = diagram
        self.instantiate(diagram.ar.discarding, diagram,
                         name=f"Discarding({diagram})", is_dagger=is_dagger)

    def __repr__(self):
        return f"beta.Discarding({self.diagram!r}"\
            + (", is_dagger=True)" if self.is_dagger else ")")

    def dagger(self) -> Discarding:
        return type(self)(self.diagram, is_dagger=not self.is_dagger)

    def negative(self) -> Discarding:
        return Discarding(self.diagram.negative(), is_dagger=self.is_dagger)


class Projecting(Inference):
    """
    The projection of a conjunction on its second relation, from ``d & e``
    to ``e`` in the white region and back in the black: a derived step,
    sound in every model, whose :attr:`proof` is a rewrite of axioms of NPR.

    Parameters:
        diagram : The relation ``d`` that is dropped.
        into : The relation ``e`` that is kept.
        is_dagger : Whether to read it backwards.

    >>> x = Ty("x")
    >>> d, e = Box("d", x, x), Box("e", x, x)
    >>> step = Projecting(d, e)
    >>> assert (step.dom, step.cod) == (d & e, e)
    >>> assert step.negative().dom == e.negative()
    """
    serialised_attrs = ("diagram", "into", "*", "is_dagger")

    def __init__(self, diagram: Diagram, into: Diagram, *, is_dagger=False):
        self.diagram, self.into = diagram, into
        terms = diagram.ar.entailment(diagram.conjunction(into), into).terms
        self.root.__init__(
            self, *(terms[::-1] if is_dagger else terms), up_to=Model(seed=0),
            name=f"Projecting({diagram}, {into})", is_dagger=is_dagger)

    def __repr__(self):
        return f"beta.Projecting({self.diagram!r}, {self.into!r}"\
            + (", is_dagger=True)" if self.is_dagger else ")")

    def dagger(self) -> Projecting:
        return type(self)(
            self.diagram, self.into, is_dagger=not self.is_dagger)

    def negative(self) -> Projecting:
        return Projecting(self.diagram.negative(), self.into.negative(),
                          is_dagger=self.is_dagger)

    @property
    def proof(self) -> rewrite.Equation:
        """
        The 3-cell from the step to the rewrite of axioms it stands for:
        ``d`` is entailed by the top relation, which is discarded, by
        :class:`Discarding`. In the black region, where the inequations go the
        other way, the proof is the dagger of the chain read backwards.

        >>> x = Ty("x")
        >>> d, e = Box("d", x, x), Box("e", x, x)
        >>> cell = Projecting(d, e).proof
        >>> print(*cell.cod.captions, sep=", ")
        discard unit, Discarding, copy counitality, interchanging, \
merge unitality
        >>> for step in (Projecting(d, e), Projecting(d, e).negative()):
        ...     assert (step.proof.cod.dom, step.proof.cod.cod)\\
        ...         == (step.dom, step.cod)
        """
        d, e = self.diagram, self.into
        C, A, B = d.ar, d.dom, d.cod
        copy, merge = C.spiders(1, 2, A), C.spiders(2, 1, B)
        start = C.spiders(0, 1, B)
        inequations = [
            (C.discard_unit.instance(B).whisker(left=d) @ A).whisker(
                left=copy, right=B @ e >> merge),
            (Discarding(d) @ A).whisker(
                left=copy, right=start @ A >> B @ e >> merge)]
        equations = [
            C.copy_counitality.instance(A)[0].whisker(
                right=start @ A >> B @ e >> merge),
            C.interchanging.instance(C.id(), e, start, C.id(B)).dagger()
            .whisker(right=merge),
            C.merge_unitality.instance(B)[0].whisker(left=e)]
        proof = reduce(operator.rshift, inequations + equations)\
            if issubclass(C, Assertion) else reduce(operator.rshift, [
                step.dagger() for step in inequations] + equations).dagger()
        return self.ar.Equation(
            self, proof.dagger() if self.is_dagger else proof,
            name=self.caption)


class Iterating(alpha.Iterating):
    """
    The iteration of a relation, see :class:`alpha.Iterating`, with its
    :attr:`proof` from the axioms of NPR.

    >>> x = Ty("x")
    >>> d, e = Box("d", x, x), Box("e", x, x)
    >>> step = Iterating(d, into=e)
    >>> assert step.dom == d & ~e and step.cod == d & ~(d & e)
    """
    @property
    def proof(self) -> rewrite.Equation | None:
        """
        The 3-cell from the step to the rewrite of axioms and derived steps
        it stands for, ``None`` for the two that need lemmas not derived
        yet, see `next#1045
        <https://github.com/rel-int/discopy-next/issues/1045>`_: deiterating
        out of a cut in white, iterating into a cut in black. Contraction is
        ``copy_unit`` then :class:`Copying`, its dagger :class:`Projecting`,
        and iterating into a cut :class:`Projecting` inside it, see
        :meth:`Inference.__invert__`, the order reversed in black. A
        :class:`~discopy.rewrite.Functor` that sends each step to its proof
        unfolds a rewrite into axioms.

        >>> x = Ty("x")
        >>> d, e = Box("d", x, x), Box("e", x, x)
        >>> cell = Iterating(d).proof
        >>> print(cell.name, "|", *cell.cod.captions, sep=", ")
        Iterating, |, copy unit, Copying
        >>> assert Iterating(d, into=e).proof.cod.dom == d & ~e
        >>> assert Iterating(d, into=e).dagger().proof is None
        """
        d, e, C = self.diagram, self.into, self.diagram.ar
        A, B, on_sheet = d.dom, d.cod, issubclass(C, Assertion)
        if e is None and self.is_dagger == on_sheet:
            proof = Projecting(d, d)
        elif e is None:
            steps = [C.copy_unit.instance(B).whisker(left=d),
                     Copying(d).whisker(right=C.spiders(2, 1, B))]
            proof = reduce(operator.rshift, steps if on_sheet else steps[::-1])
        elif self.is_dagger != on_sheet:
            proof = (B @ ~Projecting(d, e)).whisker(
                left=C.spiders(1, 2, A) >> d @ A,
                right=C.spiders(2, 1, B))
        else:
            return None
        return self.ar.Equation(self, proof, name=self.caption)


@Diagram.extend
class Box(hypergraph.Box, Diagram):
    """
    A beta box is a relation symbol, globular: its colour its region's. A
    relation need be neither total nor a function, so a box is neither
    deterministic nor affine unless it says so.

    >>> x = Ty("x")
    >>> assert not Box("R", x, x).is_deterministic
    >>> assert not Box("R", x, x).is_affine
    """
    # pylint: disable-next=too-many-arguments  # declares two flags
    def __init__(self, name: str, dom, cod, *, is_deterministic=False,
                 is_affine=False, **params):
        super().__init__(name, dom, cod, is_deterministic=is_deterministic,
                         is_affine=is_affine, **params)

    def copy_inside(self, legs: tuple) -> tuple[Box, tuple]:
        """
        A bubble, e.g. a :class:`Cut`, with the inputs of its arg labelled
        alike by ``legs`` merged into one and copied inside its arg, and the
        labels of its new inputs: a line of identity that branches into a
        bubble crosses it once and branches inside, see
        :meth:`Diagram.simplify`. Any other box is left as it is.

        >>> x, y = Ty("x"), Ty("y")
        >>> R = Box("R", x @ y @ x, unit)
        >>> cut, legs = (~R).copy_inside(("a", "b", "a"))
        >>> print(legs)
        ('a', 'b')
        >>> print(cut.arg)
        Spider(1, 2, x) @ y >> Permutation(x @ x @ y, [0, 2, 1]) >> R
        """
        if len(self.args) != 1 or self.is_dagger:
            return self, legs
        arg, = self.args
        offset = len(self.dom) - len(arg.dom)
        inputs = legs[offset:]
        labels = tuple(dict.fromkeys(inputs))
        if len(labels) == len(inputs):
            return self, legs
        first = [inputs.index(label) for label in labels]
        grouped = [k for label in labels
                   for k, other in enumerate(inputs) if other == label]
        copies = arg.id(arg.dom[:0]).tensor(*(
            arg.spiders(1, inputs.count(inputs[k]), arg.dom[k:k + 1])
            for k in first))
        wiring = copies >> arg.permutation(
            [grouped.index(k) for k in range(len(inputs))],
            [arg.dom[k:k + 1] for k in grouped])
        dom = self.dom[:offset].tensor(*(
            self.dom[offset + k:offset + k + 1] for k in first))
        inside = (wiring >> arg).simplify()
        return self.rebuild(args=(inside, ), dom=dom), legs[:offset] + labels


@Diagram.extend
class Spider(hypergraph.Spider, Box):
    """
    A beta spider is a hypergraph spider on a coloured wire.

    >>> x = Ty("x")
    >>> assert Spider(1, 2, x).negative().colour == alpha.black
    """


@Diagram.extend
class Cut(alpha.Diagram.Cut, Box):  # ty: ignore[inconsistent-mro]
    """
    A beta cut is an :class:`alpha.Cut` around a hypergraph diagram.

    >>> x = Ty("x")
    >>> assert (~Box("R", x, x)).arg == Box("R", x, x).negative()
    >>> assert not (~Box("R", x, x)).is_deterministic
    """
    # pylint: disable-next=too-many-arguments  # declares two flags
    def __init__(self, arg, dom=None, cod=None, *, is_deterministic=False,
                 is_affine=False, **params):
        super().__init__(arg, dom=dom, cod=cod,
                         is_deterministic=is_deterministic,
                         is_affine=is_affine, **params)


Rewrite = rewrite.Rewrite[Assertion]
Ty, Box, Spider, Cut, Swap, Id = (  # ty: ignore[invalid-assignment]
    Assertion.Ty, Assertion.Box, Assertion.Spider, Assertion.Cut,
    Assertion.Swap, Assertion.id)

unit = Ty.id(white)
""" The unit type of the white region. """


def black_id(typ: monoidal.Ty) -> alpha.Diagram:
    """
    The black identity, the difference relation.

    >>> x, M = Ty("x"), Model(ob={"x": 2})
    >>> M(black_id(x)).array.astype(int).tolist()
    [[0, 1], [1, 0]]
    """
    return ~Id(typ)


def complement(tensor: Tensor) -> Tensor:
    """
    The elementwise negation of a tensor of ``bool``.

    >>> x, M = Ty("x"), Model(ob={"x": 2})
    >>> assert complement(M(Id(x))) == M(black_id(x))
    """
    return tensor.map(operator.not_, dtype=bool)


class Model(alpha.Model, Testable):
    """
    A beta model sends each wire to a finite set and each box to a
    relation, those it is not given drawn from its seed, the axioms of NPR
    its laws: each holds on its canonical instance, see :data:`NPR`.

    >>> M = Model(ob={"f": 2}, seed=3)
    >>> from discopy import peirce
    >>> assert eval(repr(M)) == M
    >>> assert Model.copying(M) and Model.linear_distributivity_left(M)
    """
    # pylint: disable=unused-argument  # a law quantifies over models
    diagram = Diagram

    def dim(self, name: str) -> int:
        """
        The size of the set of a wire, by name: 2 for ``"Prop"``, the truth
        values, else the one given in :attr:`ob`, and ``n ** m`` for the
        name ``"(X >> Y)"`` of the functions from a set of size ``m`` to one
        of size ``n``, e.g. the subsets of ``X`` for ``"(X >> Prop)"``, see
        :meth:`Formula.to_diagram`, else the one its seed draws.

        >>> M = Model(ob={"X": 3})
        >>> assert M.dim("X") == 3 and M.dim("((X >> Prop) >> Prop)") == 256
        """
        if name == "Prop":
            return 2
        if name in self.ob:
            return self.ob[name]
        depth = 0
        for i, char in enumerate(name):
            depth += {"(": 1, ")": -1}.get(char, 0)
            if depth == 1 and name.startswith(" >> ", i):
                exponent, base = name[1:i], name[i + 4:-1]
                return self.dim(base) ** self.dim(exponent)
        return super().dim(name)

    def tabulate(self, typ: closed.copydiscard.Ty, function: Callable) -> int:
        """
        The value of a function of a sort ``typ = T >> U``, given as a
        Python ``function`` on the values of ``T``: the number written
        ``function(0) function(1) ...`` in base the size of ``U``, see
        :meth:`apply`.

        >>> M = Model(ob={"X": 3})
        >>> X = Sort("X")
        >>> assert M.tabulate(X >> Prop, lambda a: a != 1) == 0b101
        """
        size, base = (self.dim(str(t)) for t in (typ.exponent, typ.base))
        return sum(function(a) * base ** (size - 1 - a) for a in range(size))

    def apply(self, value: int, argument: int,
              typ: closed.copydiscard.Ty) -> int:
        """
        The value of a function of a sort ``typ = T >> U`` on an argument,
        the digit of its value at that argument, see :meth:`tabulate`.

        >>> M = Model(ob={"X": 3})
        >>> X = Sort("X")
        >>> assert [M.apply(5, a, X >> Prop) for a in range(3)] == [1, 0, 1]
        """
        size, base = (self.dim(str(t)) for t in (typ.exponent, typ.base))
        return value // base ** (size - 1 - argument) % base

    def array(self, box: alpha.Diagram) -> list | numpy.ndarray:
        """
        The truth values of a box, by name: the one given in :attr:`ar`,
        else that of the box ``Ev`` from ``(X >> Y) @ X`` to ``Y``, which
        evaluates a function, and of ``In`` from ``(X >> Prop) @ X`` to the
        unit, which is membership, see :meth:`Formula.to_diagram`, else the
        one its seed draws.

        >>> F, x = Ty("(X >> Prop)"), Ty("X")
        >>> In = Box("In", F @ x, unit)
        >>> M = Model(ob={"X": 2})
        >>> numpy.asarray(M.array(In)).astype(int).tolist()
        [[0, 0], [0, 1], [1, 0], [1, 1]]

        No function goes from a set of two to the empty set:

        >>> y = Ty("Y")
        >>> Ev = Box("Ev", Ty("(X >> Y)") @ x, y)
        >>> assert Model(ob={"X": 2, "Y": 0}).array(Ev).shape == (0, 2, 0)
        """
        if box.name in self.ar or box.name not in ("Ev", "In"):
            return super().array(box)
        function, *argument = (
            self.dim(w.name) for w in (box.dom @ box.cod).inside)
        size = argument[0] if argument else 1
        base = argument[1] if box.name == "Ev" else 2
        digits = numpy.array([[
            f // base ** (size - 1 - a) % base for a in range(size)]
            for f in range(function)], dtype=int).reshape(function, size)
        if box.name == "In":
            return digits == 1
        return digits[:, :, None] == numpy.arange(base)

    @classmethod
    def strategy(cls):
        """
        Generate a model by its seed, the size of each wire and the truth
        values of each box drawn by name, see :meth:`alpha.Model.generator`.

        >>> from hypothesis import find
        >>> M = find(Model.strategy(), lambda _: True)
        >>> assert M.seed is not None and M.dim("x") in (0, 1, 2, 3)
        """
        from hypothesis import strategies as st

        return st.integers(0, 2 ** 32 - 1).map(lambda seed: cls(seed=seed))

    def instance(self, statement: testable.Axiom) -> Inequation[Tensor]:
        """
        The reading of the canonical instance of a law of a region, see
        :meth:`~discopy.testable.Axiom.canonical`: an inequation of
        relations, an equation for a law that is one.

        >>> M = Model(seed=0)
        >>> assert M.instance(Assertion.copying)
        >>> assert M.instance(Denial.copying)
        """
        equation = statement.canonical()
        if isinstance(equation, testable.Equation):
            return testable.Equation(*map(self, equation.terms))
        return Inequation(self(equation.dom), self(equation.cod))

    # De Morgan through the cut, the laws of the reading itself.
    @axiom
    def cut_complement(cls, model: Self) -> testable.Equation[Tensor]:
        """ A cut reads as the complement, its arg as the black diagram. """
        f = Box("f", Ty("x"), Ty("x"))
        return testable.Equation(model(~f), model(f.negative()))

    @axiom
    def negative_complement(cls, model: Self) -> testable.Equation[Tensor]:
        """ The negative reads as the complement: an isomorphism of models.
        """
        f, g = (Box(name, Ty("x"), Ty("x")) for name in "fg")
        return testable.Equation(
            model((f >> g).negative()), complement(model(f >> g)))

    @axiom
    def denial_composition(cls, model: Self) -> testable.Equation[Tensor]:
        """ Black composition is the relative sum ``¬(¬R ; ¬S)``. """
        f, g = (Box(name, Ty("x"), Ty("x")) for name in "fg")
        R, S = (model(box.negative()) for box in (f, g))
        return testable.Equation(
            model(f.negative() >> g.negative()),
            complement(complement(R) >> complement(S)))

    @axiom
    def denial_identity(cls, model: Self) -> testable.Equation[Tensor]:
        """ The black identity is inequality. """
        n = model.dim("x")
        return testable.Equation(
            model(Id(Ty("x")).negative()),
            Tensor[bool](~numpy.eye(n, dtype=bool), Dim(n), Dim(n)))


def holds(name: str) -> testable.Axiom:
    """
    The law of :class:`Model` that a law of NPR holds, its canonical instance
    read in both regions, from its domain to its codomain, see
    :meth:`~discopy.peirce.alpha.Diagram.entailment`.

    >>> law = holds("copying").bind(Model)
    >>> assert law(Model(seed=1))
    """
    # pylint: disable-next=unused-argument  # a law quantifies over models
    def check(cls, model: Self  # ty: ignore[invalid-type-form]
              ) -> Inequation[Tensor]:
        readings = [model.instance(getattr(region, name))
                    for region in (Assertion, Denial)]
        return next((reading for reading in readings if not reading),
                    readings[0])
    check.__name__ = check.__qualname__ = name
    check.__doc__ = f"The canonical instance of :meth:`Diagram.{name}`."
    return axiom(check)


for law in NPR:
    setattr(Model, law, holds(law))

globals().update({
    name: getattr(Assertion, name) for name in testable.factories(Assertion)
    if name not in globals() and isinstance(getattr(Assertion, name), type)})

BINDERS = ("Forall", "Exists", "Eq")
""" The logical constants of a sort ``T``, ``(T >> Prop) >> Prop`` for the
quantifiers and ``T >> (T >> Prop)`` for equality. """

SYMBOLS = alpha.SYMBOLS | {"Forall": r"\forall", "Exists": r"\exists"}


@category
class Sort(closed.copydiscard.Ty):
    """
    A sort is the type of a formula, a closed Markov type: the truth values
    :data:`Prop` and the sorts of individuals, e.g. ``X = Sort("X")``, with
    their exponentials, e.g. the predicates ``X >> Prop`` and the
    quantifiers ``(X >> Prop) >> Prop``. Applying a sort to a string gives a
    :class:`Constant`, to a function the :class:`Kappa` of its variable.

    >>> X = Sort("X")
    >>> assert (X >> Prop).is_exp and (X >> Prop).base == Prop
    >>> assert X("x").cod == X and isinstance(X(lambda x: x), Kappa)

    ``T.forall(f)`` and ``T.exists(f)`` are ``Forall(T)(f)`` and
    ``Exists(T)(f)``, and a quantifier applied prints so:

    >>> P = (X >> Prop)("P")
    >>> assert X.forall(lambda y: P(y)) == Forall(X)(lambda y: P(y))
    >>> assert X.exists(lambda y: P(y)) == Exists(X)(lambda y: P(y))
    >>> print(X.exists(lambda y: P(y)))
    X.exists(lambda y: P(y))
    """
    def forall(self, function: Callable) -> Formula:
        """ The universal quantification of a function, ``Forall(T)(f)``. """
        return Forall(self)(function)

    def exists(self, function: Callable) -> Formula:
        """ The existential quantification of a function, ``Exists(T)(f)``. """
        return Exists(self)(function)


class Exp(closed.copydiscard.Exp):
    """
    The exponential of two sorts, ``X >> Y``.

    >>> X = Sort("X")
    >>> assert isinstance((X >> Prop).inside[0], Exp)
    """
    ob = Sort


Sort.Under = Sort.Over = staticmethod(Exp)


@category
class Syntax(closed.copydiscard.Diagram):
    """
    The closed copy-discard diagrams of sorts, which a :class:`Formula`
    evaluates to with no model, its constants as boxes, see
    :meth:`Formula.eval`.

    >>> p, q = Prop("p"), Prop("q")
    >>> assert isinstance((p & q).eval(), Syntax)
    """
    ob = Sort


class Formula(alpha.Formula, closed.copydiscard.TermBase):
    """
    A formula of first-order or higher-order logic, a lambda term of the free
    closed Markov category on sorts, with logical constants: the connectives
    :data:`Top`, :data:`Bottom`, :data:`Not`, :data:`And`, :data:`Or`,
    :data:`Implies` and :data:`Iff` of :data:`Prop`, the quantifiers
    :func:`Forall`, :func:`Exists` and equality :func:`Eq` of any sort.

    Each dunder is sugar for applying a constant, as in
    :class:`alpha.Formula <discopy.peirce.alpha.Formula>`, and ``R(x, y)`` is
    ``R(x)(y)``; a Python function given to a term of type ``(T >> U) >> V``
    is the :class:`Lambda` of its variable, ``f(lambda x: ...)`` for
    ``f(T(lambda x: ...))``.

    >>> X = Sort("X")
    >>> R, S = (X >> (X >> Prop))("R"), (X >> Prop)("S")
    >>> formula = X.forall(lambda y: R(y, y) & ~S(y))
    >>> print(formula)
    X.forall(lambda y: R(y, y) & ~S(y))
    >>> print(formula.to_latex())
    \\forall y.\\, R(y, y) \\wedge \\neg S(y)
    >>> M = Model(ob={"X": 2}, ar={"R": [1, 0, 0, 1], "S": [0, 0]})
    >>> assert formula.eval(M) == M(formula.to_diagram())
    >>> assert formula.eval(M).array.all()

    Higher order is the same syntax, here comprehension on a set of two:

    >>> P = Variable("P", X >> Prop)
    >>> comprehension = (X >> Prop).forall(lambda P: (X >> Prop).exists(
    ...     lambda Q: X.forall(lambda y: Iff(Q(y), ~P(y)))))
    >>> M = Model(ob={"X": 2})
    >>> assert comprehension.eval(M).array.all()
    >>> assert M(comprehension.to_diagram()).array.all()

    A diagram reads back as a formula, see
    :meth:`~discopy.peirce.alpha.Diagram.to_formula`:

    >>> x = Ty("X")
    >>> d = Box("R", x, x) & Box("R", x, x)[::-1]
    >>> print(d.to_formula())
    X(lambda x0: X(lambda x1: R(x0, x1) & R(x1, x0)))
    """
    functor, ob = Syntax.Functor.id(Syntax), Sort
    strategy = classmethod(closed.copydiscard.TermBase.strategy.__func__)
    diagram = Assertion
    """ The category of the diagrams of formulas, see :meth:`to_diagram`. """

    @classmethod
    def logical(cls, name: str, typ: Sort | None = None) -> Formula:
        """
        The logical constant of a name, of the sort ``typ`` for those of
        :data:`BINDERS`.

        Parameters:
            name : The name of a connective, a quantifier or ``"Eq"``.
            typ : The sort a quantifier binds or equality compares.

        >>> assert Formula.logical("Not") == Not
        """
        prop = cls.ob("Prop")
        if name in alpha.CONNECTIVES:
            cod = prop
            for _ in range(alpha.CONNECTIVES[name]):
                cod = prop >> cod
        elif name == "Eq":
            cod = typ >> (typ >> prop)
        else:
            cod = (typ >> prop) >> prop
        return cod(name)

    @property
    def binder(self) -> Sort | None:
        """
        The sort ``T`` of a constant named after a quantifier of type
        ``(T >> Prop) >> Prop``, or after ``Eq`` of type ``T >> (T >> Prop)``.

        >>> assert Prop("p").binder is None and Not.binder is None
        """
        cod = self.cod
        if self.name in ("Forall", "Exists") and cod.is_exp\
                and cod.exponent.is_exp:
            return cod.exponent.exponent
        if self.name == "Eq" and cod.is_exp:
            return cod.exponent
        return None

    @property
    def logic(self) -> str | None:
        """
        The name of the logical constant the term is, if it is one.

        >>> assert And.logic == "And" and Prop("And").logic is None
        """
        if not isinstance(self, self.ob.Constant)\
                or self.name not in (*alpha.CONNECTIVES, *BINDERS)\
                or self.name in BINDERS and self.binder is None:
            return None
        return self.name if self == self.logical(
            self.name, self.binder) else None

    def __call__(self, *args, left=False):
        """
        The application of a term to its arguments one after the other, a
        Python function being the abstraction of its variable.

        >>> X = Sort("X")
        >>> R, x = (X >> (X >> Prop))("R"), X("x")
        >>> assert R(x, x) == R(x)(x) and x(R, left=True) == R(x)

        A :class:`Kappa` applies as the :class:`Lambda` of its variable.

        >>> f = (X >> X)(lambda g: x)
        >>> assert f(lambda y: y) == f(X(lambda y: y))
        """
        if left:
            other, = args
            return other(self)
        result = self
        for arg in args:
            if callable(arg) and not isinstance(arg, Formula):
                arg = result.nested().cod.exponent.exponent(arg)
            result = result.cod.Application(result, arg)
        return result

    def spine(self) -> tuple[Formula, list[Formula]]:
        """
        The head of a term and the arguments it is applied to, in order.

        >>> p, q = Prop("p"), Prop("q")
        >>> assert (p & q).spine() == (And, [p, q])
        """
        head, args = self, []
        while isinstance(head, self.ob.Application):
            head, args = head.function, [head.argument] + args
        return head, args

    def binders(self) -> tuple[list[Variable], Formula]:
        """
        The variables bound by the outermost abstractions of a term, and the
        body under them.

        >>> X = Sort("X")
        >>> R = (X >> (X >> Prop))("R")
        >>> variables, body = X(lambda x: X(lambda y: R(x, y))).binders()
        >>> assert [v.name for v in variables] == ["x", "y"]

        An outer variable shadowed by an inner one is renamed, as it binds
        nothing in the body:

        >>> variables, _ = X(lambda x: X(lambda x: R(x, x))).binders()
        >>> assert [v.name for v in variables] == ["x0", "x"]
        """
        variables, body = [], self
        while isinstance(body, self.ob.Lambda):
            variables, body = variables + [body.var], body.body
        names = {v.name for v in variables + self.freevars}
        for i, var in enumerate(variables):
            if var in variables[i + 1:]:
                name = next(n for n in map(f"{var.name}{{}}".format, count())
                            if n not in names)
                names.add(name)
                variables[i] = self.ob.Variable(name, var.cod)
        return variables, body

    @property
    def context(self) -> list[Variable]:
        """
        The variables a formula is evaluated in, the wires of its diagram:
        its free variables then those of its outermost abstractions.

        >>> X = Sort("X")
        >>> P, x = (X >> Prop)("P"), Variable("x", X)
        >>> assert X(lambda y: P(x) & P(y)).context == [x, Variable("y", X)]
        """
        variables, _ = self.binders()
        return list(dict.fromkeys(self.freevars + variables))

    def __str__(self):
        if isinstance(self, self.ob.Lambda)\
                and not isinstance(self, self.ob.Kappa):
            return f"{self.var.cod[:0]}(lambda: {self.to_python()})"
        return self.to_python()

    def inner(self):
        return self.to_python()

    def atoms(self) -> list:
        """
        The atoms of a term: those of the sort of a quantifier or ``Eq``,
        which it prints, else as for any closed term.

        >>> X = Sort("X")
        >>> assert X("c").atoms() == [X("c")]
        >>> assert Formula.logical("Eq", X).atoms() == X.atoms()
        """
        if self.logic in BINDERS:
            return self.binder.atoms()
        return super().atoms()

    def to_argument(self) -> str:
        """
        The term as Python in the arguments of a call: an abstraction as a
        Python lambda, which the call makes an abstraction again.

        >>> X = Sort("X")
        >>> assert X(lambda x: x).nested().to_argument() == "lambda x: x"
        """
        if isinstance(self, self.ob.Lambda):
            return f"lambda {self.var}: {self.body.to_python()}"
        return super().to_argument()

    def python_and_precedence(self) -> tuple[str, int]:
        """
        The term as Python with its precedence, see
        :meth:`~discopy.peirce.alpha.Formula.to_python`.
        """
        if isinstance(self, self.ob.Lambda):
            return f"{self.var.cod}(lambda {self.var}: "\
                f"{self.body.to_python()})", 6
        head, args = self.spine()
        name = head.logic
        if name == "Eq" and len(args) == 2:
            return f"Eq({args[0].to_python()}, {args[1].to_python()})", 6
        if name in ("Forall", "Exists") and len(args) == 1:
            return f"{head.binder}.{name.lower()}("\
                f"{args[0].to_argument()})", 6
        if name in BINDERS or isinstance(head, self.ob.Lambda):
            sort = str(head.binder)[1:-1] if name in BINDERS\
                and head.binder.is_exp else str(head.binder)
            text = head.to_python(6) if isinstance(head, self.ob.Lambda)\
                else f"{name}({sort})"
            if args:
                text += f"({', '.join(arg.to_argument() for arg in args)})"
            return text, 6
        return super().python_and_precedence()

    def latex_and_precedence(self) -> tuple[str, int]:
        """
        The term as LaTeX with its precedence, see
        :meth:`~discopy.peirce.alpha.Formula.to_latex`.
        """
        if isinstance(self, self.ob.Lambda):
            return rf"\lambda {alpha.latex_name(self.var.name)}.\, "\
                + self.body.to_latex(), 0
        head, args = self.spine()
        name = head.logic
        if name == "Eq" and len(args) == 2:
            return f"{args[0].to_latex(6)} = {args[1].to_latex(6)}", 5
        if name in ("Forall", "Exists") and len(args) == 1:
            if isinstance(args[0], self.ob.Lambda):
                var = alpha.latex_name(args[0].var.name)
                return rf"{SYMBOLS[name]} {var}.\, "\
                    + args[0].body.to_latex(), 0
            return rf"{SYMBOLS[name]}\, " + args[0].to_latex(7), 0
        if isinstance(head, self.ob.Lambda):
            text = head.to_latex(7)
            if args:
                text += f"({', '.join(arg.to_latex() for arg in args)})"
            return text, 7
        return super().latex_and_precedence()

    def lean_and_precedence(self, ob: dict[str, str]) -> tuple[str, int]:
        """
        The term as Lean with its precedence, see
        :meth:`~discopy.peirce.alpha.Formula.to_lean`: a quantifier binds its
        variable with the Lean type of its sort, ``ob`` or its name.

        >>> X = Sort("X")
        >>> P, R = (X >> Prop)("P"), (X >> (X >> Prop))("R")
        >>> print(X.forall(lambda x: P(x) <= X.exists(
        ...     lambda y: R(x, y) & Eq(x, y))).to_lean(ob={"X": "M.X"}))
        ∀ x : M.X, P x → (∃ y : M.X, R x y ∧ x = y)

        A quantifier on a predicate binds a variable it does not use:

        >>> print(Forall(X)(R(Variable("x", X))).to_lean())
        ∀ x0 : X, (R x) x0

        A bound variable is renamed when a free one of another sort has its
        name:

        >>> Y = Sort("Y")
        >>> Q = (Y >> (X >> Prop))("Q")
        >>> print(X.exists(lambda x: Q(Variable("x", Y), x)).to_lean())
        ∃ x0 : X, Q x x0

        and so is it when a constant has its name, or when a dotted name in
        its scope, of a constant or a sort, starts with it, since Lean reads
        ``x.y`` as the field ``y`` of a variable ``x``:

        >>> print(X.exists(lambda x: P(X("x.y")) & P(x)).to_lean())
        ∃ x0 : X, P x.y ∧ P x0
        >>> T = Sort("x.T")
        >>> print(X.forall(lambda x: T.exists(
        ...     lambda y: (T >> Prop)("Q")(y) & P(x))).to_lean())
        ∀ x0 : X, ∃ y : x.T, Q y ∧ P x0

        A sort of functions is a Lean function type:

        >>> print((X >> Prop).exists(lambda P: P(Variable("x", X))).to_lean())
        ∃ P : (X → Prop), P x
        """
        def sort(typ):
            if str(typ) in ob:
                return ob[str(typ)]
            if typ.is_exp:
                return f"({sort(typ.exponent)} → {sort(typ.base)})"
            return "Prop" if typ == Prop\
                else alpha.lean_name(str(typ), dotted=True)

        def bind(var):
            return f"{alpha.lean_name(var.name)} : {sort(var.cod)}"

        def open_lambda(term):
            var, body = term.var, term.body
            variables = [v for v in body.freevars if v != var]
            names = [alpha.lean_name(c.name, dotted=True)
                     for c in body.constants] + [
                alpha.lean_name(v.name) for v in variables]
            scope = " ".join(names + [
                sort(t.cod) for t in body.constants + variables])

            def captured(name):
                name = alpha.lean_name(name)
                return name in names or re.search(
                    rf"(?<![\w'.«»]){re.escape(name)}\.", scope)
            if captured(var.name):
                var = self.ob.Variable(next(
                    name for name in map(f"{var.name}{{}}".format, count())
                    if not captured(name)), var.cod)
                body = closed.copydiscard.Substitution({term.var: var})(body)
            return var, body.to_lean(0, ob)
        if isinstance(self, self.ob.Lambda):
            var, text = open_lambda(self)
            return f"fun {bind(var)} => {text}", 0
        if isinstance(self, self.ob.Variable):
            return alpha.lean_name(self.name), 8
        head, args = self.spine()
        name = head.logic
        if name == "Eq" and len(args) == 2:
            return f"{args[0].to_lean(6, ob)} = {args[1].to_lean(6, ob)}", 5
        if name in ("Forall", "Exists") and len(args) == 1:
            symbol = {"Forall": "∀", "Exists": "∃"}[name]
            if isinstance(args[0], self.ob.Lambda):
                var, text = open_lambda(args[0])
                return f"{symbol} {bind(var)}, {text}", 0
            predicate = args[0].to_lean(8, ob)
            names = chain(["x"], map("x{}".format, count()))
            var = next(name for name in names
                       if name not in re.findall(r"[\w']+", predicate))
            return f"{symbol} {var} : {sort(head.binder)}, "\
                f"{predicate} {var}", 0
        if name == "Forall" and not args:
            words = re.findall(r"[\w']+", sort(head.binder))
            P, x = (next(n for n in chain([v], map(f"{v}{{}}".format, count()))
                         if n not in words) for v in "Px")
            return f"fun {P} : ({sort(head.binder)} → Prop) => "\
                f"∀ {x} : {sort(head.binder)}, {P} {x}", 0
        if isinstance(head, self.ob.Lambda | self.ob.Variable):
            return head.to_lean(8, ob) + "".join(
                " " + arg.to_lean(8, ob) for arg in args), 7
        return super().lean_and_precedence(ob)

    def eval(self, functor=None, context=None):
        """
        The truth value of a formula in a :class:`Model`, computed directly
        rather than through its diagram: a Boolean tensor from the sets of
        its :attr:`context` to the unit. A sort of individuals is a set of
        the size the model gives, :data:`Prop` the two truth values and
        ``T >> U`` all the functions from ``T`` to ``U``, so that a
        quantifier over a sort of higher order ranges over all of them, see
        :meth:`Model.dim`. Given anything else, a functor or nothing, it is
        the evaluation of a closed term into a closed category.

        Parameters:
            functor : A model, or the functor to evaluate the term.
            context : The variables to evaluate in, its :attr:`context` by
                default, those of its outermost abstractions appended, see
                :meth:`~discopy.closed.copydiscard.TermBase.weaken`.

        >>> p, q = Prop("p"), Prop("q")
        >>> M = Model(ar={"p": True, "q": False})
        >>> assert (p & ~q).eval(M).array.all()
        >>> assert not (p <= q).eval(M).array.any()
        """
        if not isinstance(functor, alpha.Model):
            parent = super(alpha.Formula, self)
            return parent.eval(  # pylint: disable=too-many-function-args
                functor, context)
        model = functor if isinstance(functor, Model)\
            else Model(functor.ob, functor.ar)
        variables, body = self.binders()
        context = self.context if context is None\
            else list(context) + variables
        dims = [model.dim(str(var.cod)) for var in context]
        array = numpy.array([
            bool(body.value(model, dict(zip(context, values))))
            for values in product(*map(range, dims))], dtype=bool)
        return Tensor[bool](array, Dim(*dims), Dim(1))

    def value(self, model: Model, env: dict) -> int:
        """
        The value of a term in a model, given those of its free variables
        in ``env``: an element of a sort as its index, a truth value as 0 or
        1 and a function ``f`` from ``T`` to ``U`` as the number written
        ``f(0) f(1) ...`` in base the size of ``U``, as :meth:`Model.array`
        reads it.

        >>> p, q = Prop("p"), Prop("q")
        >>> M = Model(ar={"p": True, "q": False})
        >>> assert (p | q).value(M, {}) == 1 and And(p).value(M, {}) == 0b01
        """
        if isinstance(self, self.ob.Variable):
            return env[self]
        if isinstance(self, self.ob.Lambda):
            return model.tabulate(self.cod, lambda a: self.body.value(
                model, {**env, self.var: a}))
        head, args = self.spine()
        values = [arg.value(model, env) for arg in args]
        if isinstance(head, self.ob.Constant):
            return head.call(model, values)
        result, typ = head.value(model, env), head.cod
        for value in values:
            result, typ = model.apply(result, value, typ), typ.base
        return result

    def call(self, model: Model, values: list[int]) -> int:
        """
        The value of a constant applied to the values of its arguments: a
        logical constant computes it, any other reads it off the array of
        its :meth:`to_box` in the model, its one output an element of a sort.

        >>> M = Model(ar={"p": True})
        >>> assert Implies.call(M, [1, 0]) == 0 and Prop("p").call(M, []) == 1
        """
        typ, arity = self.cod, 0
        while typ.is_exp:
            typ, arity = typ.base, arity + 1
        if len(values) < arity:
            rest = self.cod
            for _ in values:
                rest = rest.base
            return model.tabulate(rest, lambda a: self.call(
                model, values + [a]))
        name = self.logic
        if name in ("Forall", "Exists"):
            found = (model.apply(values[0], a, self.cod.exponent)
                     for a in range(model.dim(str(self.binder))))
            return int(all(found) if name == "Forall" else any(found))
        if name == "Eq":
            return int(values[0] == values[1])
        if name is not None:
            return self.connective(name, values)
        box = self.to_box()
        dims = [model.dim(w.name) for w in (box.dom @ box.cod).inside]
        entry = numpy.asarray(model.array(box), dtype=bool).reshape(
            dims)[tuple(values)]
        if typ == self.ob("Prop"):
            return int(entry)
        image = numpy.flatnonzero(entry)
        if len(image) != 1:
            raise ValueError(f"{self.name} is not a function in {model}.")
        return int(image[0])

    @classmethod
    def wire(cls, typ: Sort) -> monoidal.Ty:
        """
        The wire of a sort in the diagram of a formula, named after it, e.g.
        ``(X >> Prop)`` for the subsets of ``X``, see :meth:`Model.dim`.

        >>> assert Formula.wire(Sort()) == Formula.diagram.ob()
        """
        return cls.diagram.ob(str(typ)) if typ else cls.diagram.ob()

    def is_individual(self) -> bool:
        """
        Whether a term is an element of a set, which its diagram gives as a
        wire: a variable, or a constant that is not logical applied to all
        the arguments it takes, all individuals, and not a truth value.

        >>> X = Sort("X")
        >>> f, x = (X >> X)("f"), Variable("x", X)
        >>> assert f(x).is_individual() and not f.is_individual()
        """
        if isinstance(self, self.ob.Variable):
            return True
        head, args = self.spine()
        return isinstance(head, (self.ob.Constant, self.ob.Variable))\
            and head.logic is None and self.cod != self.ob("Prop")\
            and not self.cod.is_exp and all(
                arg.is_individual() for arg in args)

    def to_box(self) -> Diagram:
        """
        The box of a constant, from the wires of the sorts it takes to that
        of the sort it gives, the unit for :data:`Prop`: a predicate is a
        relation and a function its graph.

        >>> assert Prop("p").to_box() == Box("p", unit, unit)
        """
        types, cod = [], self.cod
        while cod.is_exp:
            types, cod = types + [cod.exponent], cod.base
        empty = self.diagram.ob()
        return self.diagram.Box(
            self.name, empty.tensor(*map(self.wire, types)),
            empty if cod == self.ob("Prop") else self.wire(cod))

    def to_diagram(self, dom=None, cod=None) -> Diagram:
        """
        The beta diagram of a formula, from the wires of its :attr:`context`
        to the unit, or with the last of them bent to the output ``cod``: a
        conjunction is a tensor, a negation a :class:`Cut`, a disjunction
        ``~(~p & ~q)``, an implication Peirce's scroll ``~(p & ~q)``, an
        existential a spider out of nothing, a universal ``~Exists(~...)``
        and equality a spider into nothing, all white. The complement of a
        cut is the diagram inside it, see
        :func:`~discopy.peirce.alpha.complement`, so
        ``X.forall(lambda x: P(x) <= Q(x))`` is ``~X.exists(lambda x: P(x)
        & ~Q(x))``, with no double cut.

        A variable of a sort ``T >> Prop`` is a wire of the subsets of
        ``T``, applied by the box ``In`` of membership, one of ``T >> U`` a
        wire of the functions, applied by the box ``Ev`` of evaluation, see
        :meth:`Model.array`. An argument that is no element, e.g. an
        abstraction, is named by comprehension, see :meth:`comprehension`.

        Parameters:
            dom : The wires of the domain, those of the context by default.
            cod : The wires of the codomain, the unit by default.

        >>> p, q = Prop("p"), Prop("q")
        >>> assert (p & q).to_diagram() == Box("p", unit, unit) @ Box(
        ...     "q", unit, unit)
        """
        context, D = self.context, self.diagram
        _, body = self.binders()
        if body.cod != self.ob("Prop"):
            raise TypeError(f"Expected a formula of type Prop, got {body}.")
        wires = [self.wire(var.cod) for var in context]
        split = len(wires) - (0 if cod is None else len(cod))
        for given, expected in ((dom, wires[:split]), (cod, wires[split:])):
            if given is not None and [w.name for w in given.inside]\
                    != [w.inside[0].name for w in expected]:
                raise ValueError(f"Expected wires {expected}, got {given}.")
        normal = body.normal_form()
        result = normal.relation(context)
        if split == len(wires):
            return result
        empty = D.ob()
        dom, cod = empty.tensor(*wires[:split]), empty.tensor(*wires[split:])
        return dom @ D.spiders(0, 2, cod) >> result @ cod

    @classmethod
    def wiring(cls, context: list, targets: list) -> Diagram:
        """
        The diagram from the wires of a ``context`` to those of ``targets``,
        variables of it, each copied as many times as it occurs there and
        discarded if it does not.
        """
        D, empty = cls.diagram, cls.diagram.ob()
        if list(context) == list(targets):
            return D.id(empty.tensor(*(cls.wire(var.cod) for var in context)))
        counts = [targets.count(var) for var in context]
        copies = D.id(empty).tensor(*(
            D.id(cls.wire(var.cod)) if n == 1
            else D.spiders(1, n, cls.wire(var.cod))
            for var, n in zip(context, counts)))
        source = [(v, i) for v, n in zip(context, counts) for i in range(n)]
        target = [(v, targets[:i].count(v)) for i, v in enumerate(targets)]
        return copies >> D.permutation(
            [source.index(pair) for pair in target],
            [cls.wire(var.cod) for var, _ in source])

    def relation(self, context: list) -> Diagram:
        """
        The diagram of a formula in normal form, from the wires of a
        ``context`` holding its free variables to the unit, see
        :meth:`to_diagram`.
        """
        D, empty = self.diagram, self.diagram.ob()
        head, args = self.spine()
        name, free = head.logic, self.freevars
        if name in ("Top", "Bottom"):
            result = D.id(empty) if name == "Top" else ~D.id(empty)
        elif name == "Not":
            result = ~args[0].relation(free)
        elif name == "Iff":
            p, q = args
            return ((p <= q) & (q <= p)).relation(context)
        elif name in ("And", "Or", "Implies"):
            p, q = (arg.relation(arg.freevars) for arg in args)
            p = alpha.complement(p) if name == "Or" else p
            q = q if name == "And" else alpha.complement(q)
            result = self.wiring(
                free, args[0].freevars + args[1].freevars) >> p @ q
            result = result if name == "And" else ~result
        elif name in ("Forall", "Exists"):
            result = self.quantified(name, head.binder, args[0])
        elif name == "Eq" and all(arg.is_individual() for arg in args):
            result = self.wiring(
                free, args[0].freevars + args[1].freevars)\
                >> args[0].element() @ args[1].element()\
                >> D.Spider(2, 0, self.wire(head.binder))
        elif not all(arg.is_individual() for arg in args):
            return self.comprehension().relation(context)
        else:
            result = self.applied()
        return self.wiring(context, free) >> result

    def quantified(self, name: str, typ: Sort, predicate: Formula):
        """
        The diagram of ``typ.exists(predicate)``, a spider out of nothing
        on the wire of ``typ``, or of ``typ.forall(predicate)`` the cut of
        that of the existential of the negation.
        """
        D, free = self.diagram, self.freevars
        var = predicate.var if isinstance(predicate, self.ob.Lambda)\
            else self.ob.Variable.fresh("x", typ, predicate)
        body = predicate.body if isinstance(predicate, self.ob.Lambda)\
            else predicate(var)
        if var in free:
            fresh = self.ob.Variable.fresh(var.name, typ, self, body)
            body = closed.copydiscard.Substitution({var: fresh})(body)
            var = fresh
        inside = body.relation(free + [var])
        spider = D.id(D.ob().tensor(*(self.wire(v.cod) for v in free)))\
            @ D.Spider(0, 1, self.wire(typ))
        return spider >> inside if name == "Exists"\
            else ~(spider >> alpha.complement(inside))

    def comprehension(self) -> Formula:
        """
        The formula with its first argument that is no element, e.g. an
        abstraction, replaced by a variable ``S`` that comprehension asks to
        be equal to it, extensionally.

        >>> X = Sort("X")
        >>> P, Q = (X >> Prop)("P"), ((X >> Prop) >> Prop)("Q")
        >>> print(Q(lambda x: ~P(x)).comprehension())
        (X >> Prop).exists(lambda S: X.forall(lambda u: Iff(S(u), ~P(u))) \
& Q(S))
        """
        _, args = self.spine()
        term = next(arg for arg in args if not arg.is_individual())
        var = self.ob.Variable.fresh("S", term.cod, self)
        return self.logical("Exists", term.cod)(self.ob.Lambda(
            var, var.extensional(term) & self.replace(term, var)))

    def extensional(self, other: Formula) -> Formula:
        """
        The formula that two terms of one sort are equal, extensionally:
        ``Iff`` for :data:`Prop`, for every argument for an exponential and
        ``Eq`` otherwise.

        >>> p, q = Prop("p"), Prop("q")
        >>> assert p.extensional(q) == Iff(p, q)
        """
        typ = self.cod
        if typ == self.ob("Prop"):
            return self.logical("Iff")(self, other)
        if not typ.is_exp:
            return self.logical("Eq", typ)(self, other)
        var = self.ob.Variable.fresh("u", typ.exponent, self, other)
        return self.logical("Forall", typ.exponent)(self.ob.Lambda(
            var, self(var).extensional(other(var).normal_form())))

    def replace(self, old: Formula, new: Formula) -> Formula:
        """
        The term with a subterm replaced, outside any abstraction.

        >>> p, q = Prop("p"), Prop("q")
        >>> assert (p & q).replace(q, p) == p & p
        """
        if self == old:
            return new
        if isinstance(self, self.ob.Application):
            return self.function.replace(old, new)(
                self.argument.replace(old, new))
        return self

    def element(self) -> Diagram:
        """
        The diagram of a term that :meth:`is_individual`, from the wires of
        its free variables to that of its sort.

        >>> p = Prop("p")
        >>> assert p.element() == p.applied() == p.to_box()
        """
        if isinstance(self, self.ob.Variable):
            return self.diagram.id(self.wire(self.cod))
        return self.applied()

    def applied(self) -> Diagram:
        """
        The diagram of the head of a term applied to its arguments, all
        elements: the :meth:`to_box` of a constant, or the boxes ``Ev`` and
        ``In`` after the wire of a variable.
        """
        D, empty = self.diagram, self.diagram.ob()
        head, args = self.spine()
        variable = isinstance(head, self.ob.Variable)
        parts = ([D.id(self.wire(head.cod))] if variable else []) + [
            arg.element() for arg in args]
        result = self.wiring(self.freevars, [head] * variable + [
            var for arg in args for var in arg.freevars])\
            >> D.id(empty).tensor(*parts)
        if not variable:
            return result >> head.to_box()
        typ, rest = head.cod, [self.wire(arg.cod) for arg in args]
        if not args:
            return result >> D.Box("In", self.wire(typ), empty)
        for i, _ in enumerate(args):
            box = D.Box("In", self.wire(typ) @ rest[i], empty)\
                if typ.base == self.ob("Prop")\
                else D.Box("Ev", self.wire(typ) @ rest[i], self.wire(typ.base))
            result, typ = result >> box @ empty.tensor(*rest[i + 1:]), typ.base
        return result

    @classmethod
    def from_diagram(cls, diagram: alpha.Diagram) -> Formula:
        """
        The formula of a diagram, the abstraction of a variable for each wire
        of its domain then its codomain: a box is an atom on the variables of
        its wires, the spiders, swaps, cups and caps say which variables are
        the same, a wire inside is an existential and a cut a negation.
        A diagram in the black region is the negation of the one in white.

        >>> x = Ty("x")
        >>> R = Box("R", x, x)
        >>> print(Formula.from_diagram(R & ~R))
        x(lambda x0: x(lambda x1: R(x0, x1) & ~R(x0, x1)))
        """
        names = count()

        def fresh(typ):
            return cls.ob.Variable(f"x{next(names)}", typ)
        boundary = [fresh(cls.ob(wire.name))
                    for wire in (diagram.dom @ diagram.cod).inside]
        result = cls.read(diagram, boundary[:len(diagram.dom)],
                          boundary[len(diagram.dom):], fresh)
        result = ~result if diagram.colour == alpha.black else result
        for var in reversed(boundary[1:]):
            result = cls.ob.Lambda(var, result)
        return cls.ob.Kappa(boundary[0], result) if boundary else result

    @classmethod
    def read(cls, diagram: alpha.Diagram, inputs: list, outputs: list,
             fresh: Callable) -> Formula:
        """
        The formula of a diagram in one region, with its boundary on the
        terms ``inputs`` and ``outputs``, see :meth:`from_diagram`.
        """
        graph = Graph(fresh, cls.ob)
        wires = [graph.node(term.cod, term) for term in inputs]
        atoms = []
        for box, offset in zip(diagram.boxes, diagram.offsets):
            bubble = cls.bubble(box) if box.args else None
            ins = wires[offset:offset + len(box.dom)]
            outs = graph.plumb(box, ins)
            if outs is None:
                outs = [graph.node(cls.ob(w.name)) for w in box.cod.inside]
                sides = (outs[::-1], ins[::-1])\
                    if getattr(box, "z", 0) % 2 else (ins, outs)
                atoms.append((
                    box, bubble, *(sides[::-1] if box.is_dagger else sides)))
            wires[offset:offset + len(box.dom)] = outs
        for wire, term in zip(wires, outputs):
            graph.union(wire, graph.node(term.cod, term))
        terms, equations, bound = graph.resolve()
        formulas = equations + [
            bubble(cls.read(box.arg, [terms[i] for i in ins],
                            [terms[i] for i in outs], fresh))
            if bubble is not None
            else cls.atom(box, [terms[i] for i in ins + outs])
            for box, bubble, ins, outs in atoms]
        result = reduce(operator.and_, formulas)\
            if formulas else cls.logical("Top")
        for var in reversed(bound):
            result = cls.logical("Exists", var.cod)(
                cls.ob.Lambda(var, result))
        return result

    @classmethod
    def bubble(cls, box: monoidal.Box) -> Formula:
        """
        The connective a box with a diagram inside reads as, negation for a
        cut, see :meth:`read`.

        >>> assert Formula.bubble(~Box("p", unit, unit)) == Not
        """
        if not isinstance(box, alpha.Diagram.Cut):
            raise AxiomError(messages.NO_MODALITY.format(box))
        return cls.logical("Not")

    @classmethod
    def atom(cls, box: monoidal.Box, terms: list) -> Formula:
        """
        The atom of a box on the terms of its wires, see :meth:`read`, none
        for a box carrying a bubble as its ``data``, whose name is not its
        meaning.
        """
        if isinstance(box.data, monoidal.Box) and box.data.args:
            raise AxiomError(messages.NO_MODALITY.format(box.data))
        cod = cls.ob("Prop")
        for term in reversed(terms):
            cod = term.cod >> cod
        return cod(box.name)(*terms)


class Graph:
    """
    The wires of a diagram in one region as the nodes of a graph, merged by
    the spiders, cups and caps, each one a variable of the formula of the
    diagram, see :meth:`Formula.read`: given on the boundary, existential
    inside, and equated when two given ones are merged.

    >>> X = Sort("X")
    >>> graph = Graph(lambda typ: Variable("y", typ), Sort)
    >>> a, b = graph.node(X, Variable("a", X)), graph.node(X)
    >>> graph.union(a, b)
    >>> terms, equations, bound = graph.resolve()
    >>> assert terms[b] == Variable("a", X) and not equations and not bound
    """
    def __init__(self, fresh: Callable, sort: type[Sort]):
        self.fresh, self.sort = fresh, sort
        self.parent, self.sorts, self.terms = [], [], {}

    def node(self, typ: Sort, term: Formula | None = None) -> int:
        """ A new node of a sort, given the ``term`` on the boundary. """
        self.parent.append(len(self.parent))
        self.sorts.append(typ)
        if term is not None:
            self.terms[len(self.sorts) - 1] = term
        return len(self.sorts) - 1

    def find(self, node: int) -> int:
        """ The first node of the class of a node. """
        while self.parent[node] != node:
            node = self.parent[node]
        return node

    def union(self, *nodes: int):
        """ Merge the classes of some nodes. """
        roots = sorted({self.find(node) for node in nodes})
        for root in roots[1:]:
            self.parent[root] = roots[0]

    def plumb(self, box: alpha.Diagram, ins: list[int]) -> list[int] | None:
        """
        The nodes out of a spider, a permutation, a cup or a cap on the nodes
        ``ins``, merging them as it says, ``None`` for any other box.
        """
        if isinstance(box, symmetric.Permutation):
            return [ins[i] for i in box.perm]
        if isinstance(box, rigid.Cup):
            self.union(*ins)
            return []
        if isinstance(box, rigid.Cap):
            return 2 * [self.node(self.sort(box.cod.inside[0].name))]
        if isinstance(box, hypergraph.Spider):
            width = len(box.typ)
            centres = [self.node(self.sort(w.name)) for w in box.typ.inside]
            for i, node in enumerate(ins):
                self.union(centres[i % width], node)
            return centres * (len(box.cod) // width)
        return None

    def resolve(self) -> tuple[dict, list, list]:
        """
        The term of each node, the equations between the given terms of one
        class and the variables of the classes with none, in order.
        """
        classes = {}
        for node in range(len(self.parent)):
            classes.setdefault(self.find(node), []).append(node)
        terms, equations, bound = {}, [], []
        for nodes in classes.values():
            given = list(dict.fromkeys(
                self.terms[node] for node in nodes if node in self.terms))
            if not given:
                bound.append(self.fresh(self.sorts[nodes[0]]))
            term = given[0] if given else bound[-1]
            equations += [term.extensional(other) for other in given[1:]]
            terms.update(dict.fromkeys(nodes, term))
        return terms, equations, bound


@Sort.extend
class Constant(Formula, closed.copydiscard.Constant):
    """
    A constant of a formula, e.g. a proposition or a connective.

    >>> assert isinstance(Prop("p"), Constant) and isinstance(Not, Constant)
    """


@Sort.extend
class Variable(Formula, closed.copydiscard.Variable):
    """
    A variable of a formula.

    >>> assert Variable("p", Prop).freevars == [Variable("p", Prop)]
    """


@Sort.extend
class Application(Formula, closed.copydiscard.Application):
    """
    The application of a formula to another, e.g. ``Not(p)``.

    >>> assert isinstance(~Prop("p"), Application)
    """


@Sort.extend
class Lambda(Formula, closed.copydiscard.Lambda):
    """
    The abstraction of a variable in a formula.

    >>> assert isinstance(Sort()(lambda: Prop(lambda p: ~p)), Lambda)
    """


@Sort.extend
class Kappa(Formula):
    """
    The outermost abstraction of a variable in a formula.

    >>> assert isinstance(Prop(lambda p: ~p), Kappa)
    """


Prop = Sort("Prop")
""" The sort of truth values. """

Top, Bottom, Not, And, Or, Implies, Iff = map(
    Formula.logical, alpha.CONNECTIVES)


def quantifier(name: str, *types: Sort) -> Formula | Callable:
    """
    The quantifier ``name`` of a sort, or of several sorts the function that
    binds one variable of each, the first one outermost.

    >>> X, Y = Sort("X"), Sort("Y")
    >>> R = (X >> (Y >> Prop))("R")
    >>> assert quantifier("Forall", X, Y)(lambda x, y: R(x, y))\\
    ...     == X.forall(lambda x: Y.forall(lambda y: R(x, y)))
    """
    if len(types) == 1:
        return types[0].Constant.logical(name, types[0])

    def bind(function):
        names = list(signature(function).parameters)
        if len(names) != len(types):
            raise TypeError(
                f"Expected a function of {len(types)} variables.")
        variables = [
            typ.Variable(n, typ) for n, typ in zip(names, types)]
        result = function(*variables)
        for var in reversed(variables):
            result = var.logical(name, var.cod)(
                var.cod.Lambda(var, result))
        return result
    return bind


def Forall(*types: Sort) -> Formula | Callable:  # noqa: N802
    """
    The universal quantifier of a sort ``T``, a constant of type
    ``(T >> Prop) >> Prop``, or of several sorts, see :func:`quantifier`.

    >>> X = Sort("X")
    >>> assert Forall(X).cod == (X >> Prop) >> Prop
    """
    return quantifier("Forall", *types)


def Exists(*types: Sort) -> Formula | Callable:  # noqa: N802
    """
    The existential quantifier of a sort ``T``, a constant of type
    ``(T >> Prop) >> Prop``, or of several sorts, see :func:`quantifier`.

    >>> X, Y = Sort("X"), Sort("Y")
    >>> print(Exists(X, Y)(lambda u, v: Eq(u, u)))
    X.exists(lambda u: Y.exists(lambda v: Eq(u, u)))
    """
    return quantifier("Exists", *types)


def Eq(*args: Sort | Formula) -> Formula:  # noqa: N802
    """
    Equality of a sort ``T``, a constant of type ``T >> (T >> Prop)``, or of
    two terms ``Eq(x, y)``, which is ``Eq(x.cod)(x)(y)``.

    >>> X = Sort("X")
    >>> u, v = Variable("u", X), Variable("v", X)
    >>> assert Eq(u, v) == Eq(X)(u)(v) and Eq(X).cod == X >> (X >> Prop)
    """
    if len(args) == 1 and isinstance(args[0], Sort):
        return args[0].Constant.logical("Eq", args[0])
    return args[0].logical("Eq", args[0].cod)(*args)


Diagram.formula = Formula

export(__name__)
