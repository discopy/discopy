# -*- coding: utf-8 -*-

r"""
The free `hypergraph category
<https://ncatlab.org/nlab/show/hypergraph+category>`_ with cospans of labeled
hypergraphs as arrows.

A :class:`Hypergraph` is a :class:`Wiring` of boxes to spiders, i.e. a cospan
of its input and output :class:`Wires` into the spiders with the
:class:`Boundary` of each box, and composition is the pushout over the wires
the codomain of one shares with the domain of the other, see
:cite:t:`BonchiEtAl22`.
Rewriting is double-pushout: a :class:`Rule` is a pair of parallel hypergraphs
``left, right``, a :class:`Match` is a homomorphism of ``left`` into a host
found by :meth:`Hypergraph.match`, and :meth:`Hypergraph.rewrite`,
:meth:`Hypergraph.normalize` and :meth:`Hypergraph.normal_form` apply rules,
as :class:`Rewriter` does in place.

Summary
-------

.. autosummary::
    :template: class.rst
    :nosignatures:
    :toctree:

    Spider
    Wires
    Boundary
    Wiring
    SpiderTypes
    Phases
    Match
    Rule
    Hypergraph
    Decoder
    Rewriter
    Functor

.. admonition:: Functions

    .. autosummary::
        :template: function.rst
        :nosignatures:
        :toctree:

        assert_transparent
        pushout
        add_phases
        relabeling

Example
-------
>>> from discopy.hypergraph import Ty, Box, Spider
>>> X = Ty("X")
>>> f = Box("f", X, X)
>>> assert (Spider(1, 2, X) >> Spider(2, 1, X)).to_hypergraph()\
...     == Spider(1, 1, X).to_hypergraph()
>>> assert (f >> f).to_hypergraph() == f.to_hypergraph() >> f.to_hypergraph()
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping
from copy import copy
from functools import cached_property
from inspect import isclass
from itertools import chain, product

import random
from typing import (
    Any, Iterable, Iterator, Union, TYPE_CHECKING, Self, Sequence)

import matplotlib.pyplot as plt

from networkx import (
    NetworkXUnfeasible,
    DiGraph as Graph,
    set_node_attributes,
    single_source_shortest_path_length,
    spring_layout,
    draw_networkx,
    has_path,
    topological_sort,
    weisfeiler_lehman_graph_hash,
    weisfeiler_lehman_subgraph_hashes,
)
from networkx.algorithms.isomorphism import is_isomorphic

from discopy import cat, combinatorial, messages
from discopy.abc import (
    BalancedCategory, BiproductCategory, BraidedCategory, Category,
    ColouredMonoid,
    ComarkovCategory, CompactCategory, DataflowCategory, DelayCategory,
    HypergraphCategory, MarkovCategory, MonoidalCategory, PivotalCategory,
    RigidCategory, SymmetricCategory, TracedCategory)
from discopy.testable import Equation, Serialisable, TestableGeneric, axiom
from discopy.drawing import Node, backend
from discopy.python.finset import Function, Permutation
from discopy.utils import (
    factory_name,
    from_tree,
    get_origin,
    resolve_factory,
    assert_isinstance,
    pushout,
    set_partitions,
    unbiased,
    AxiomError,
    assert_isatomic,
    assert_istraceable,
    classproperty,
    tuplify,
    untuplify,
)
if TYPE_CHECKING:
    from hypothesis import strategies as st
    from discopy.monoidal import Ty, Box, Diagram


Spider = Any
""" The labels of spiders can be of any type. """

Wires = tuple[Spider, ...]
""" Wires are n-tuples of :class:`Spider` labels. """

Boundary = tuple[Wires, Wires]
""" A boundary is a pair of input and output :class:`Wires`. """

Wiring = tuple[Wires, tuple[Boundary, ...], Wires]
"""
The wiring of a hypergraph is given by a triple
``dom_wires, box_wires, cod_wires`` where
``(dom_wires, cod_wires)`` is the :class:`Boundary` of the overall hypergraph
while ``box_wires`` are the boundaries for each of its boxes.
"""

SpiderTypes = Union[Mapping[Spider, "Ty"], Iterable["Ty"]]
"""
Mapping from :class:`Spider` to atomic :class:`hypergraph.Ty`.
"""

Phases = Union[Mapping[Spider, Any], Iterable[Any]]
"""
Mapping from :class:`Spider` to its phase, an element of an abelian group:
the fusion of spiders adds their phases, the dagger negates them, and a
spider with no phase has phase ``0``.
"""

Match = tuple[tuple[int, ...], tuple[int, ...]]
"""
A match of a pattern in a hypergraph is a homomorphism of their underlying
hypergraphs, given by the image of each spider and the image of each box.
"""

Rule = tuple["Hypergraph", "Hypergraph"]
"""
A rule is a pair of parallel hypergraphs ``left, right : dom -> cod``, i.e.
the span ``left <- dom + cod -> right`` of double-pushout rewriting whose legs
are the boundary wires of each side.
"""


def relabeling(flat_wires: Sequence, spiders: Iterable) -> dict:
    """
    The label a hypergraph gives each spider: the connected ones in the
    order they first occur in its flattened wires, then the others sorted, or
    in the order listed when their labels do not compare.

    Parameters:
        flat_wires : The spider on each port, in the order of the ports.
        spiders : Every spider, connected or not.

    >>> relabeling(("b", "a", "b"), ["a", "b", "c"])
    {'b': 0, 'a': 1, 'c': 2}
    >>> relabeling((), ["a", 0])
    {'a': 0, 0: 1}
    """
    connected = dict.fromkeys(flat_wires)
    others = [spider for spider in dict.fromkeys(spiders)
              if spider not in connected]
    try:
        others = sorted(others)
    except TypeError:
        pass
    return {spider: label for label, spider in enumerate([
        *connected, *others])}


def add_phases(pairs: Iterable[tuple[Spider, Any]]) -> dict[Spider, Any]:
    """
    The phase of each spider as the sum of the phases given for it, i.e. the
    phase of the spider that fusion merges them into.

    >>> add_phases([(0, .25), (1, .5), (0, .5)])
    {0: 0.75, 1: 0.5}
    """
    result = {}
    for spider, phase in pairs:
        if phase:
            result[spider] = result[spider] + phase if spider in result\
                else phase
    return result


def assert_transparent(diagram: "Diagram") -> None:
    """
    Raise ``AxiomError`` unless no wire of ``diagram`` has a colour: a
    hypergraph and a map are symmetric, and a swap is ill-typed across
    0-cells, so a coloured diagram has neither rather than losing its
    colours.

    >>> from discopy.monoidal import Box, Colour, Ty, Wire
    >>> red = Colour("red")
    >>> x = Ty(Wire("x", dom=red, cod=red))
    >>> Box("f", x, x).to_hypergraph()
    Traceback (most recent call last):
    ...
    discopy.utils.AxiomError: x is coloured: a hypergraph or a map is ...
    """
    from discopy.monoidal import Wire
    for typ in (diagram.dom, diagram.cod, *(
            obj for box in diagram.boxes for obj in (box.dom, box.cod))):
        if typ.dom is not None or typ.cod is not None or any(
                isinstance(wire, Wire) and (
                    wire.dom is not None or wire.cod is not None)
                for wire in typ.inside):
            raise AxiomError(messages.COLOURED_QUOTIENT.format(typ))


_DERIVED_NAME = object()


class _DiagramKey:
    """
    A hypergraph wrapped as a diagram stand-in for
    :meth:`Hypergraph.box_setoid`, so a box's own :meth:`setoid` reads its
    sub-diagrams as hypergraphs whether it stores them directly or calls
    :meth:`setoid` on them.
    """
    __slots__ = ("graph", )

    def __init__(self, graph):
        self.graph = graph

    def setoid(self):
        return self.graph

    def __eq__(self, other):
        return isinstance(other, _DiagramKey) and self.graph == other.graph

    def __hash__(self):
        return hash(self.graph)


class _Dagger:
    """
    A hypergraph has a dagger, its reflection, when its boxes do and the
    reflection is a morphism of the category too.
    """
    @property
    def has_dagger(self) -> bool:
        """
        Whether each box of the hypergraph has a dagger and, in a category
        that copies but does not merge or the converse, each spider has one
        producer and one consumer, since the reflection of a copy is a merge.

        >>> from discopy.dataflow.copydiscard import Box, Copy, Hypergraph, Ty
        >>> x = Ty("x")
        >>> f = Box("f", x, x)
        >>> assert Hypergraph.from_diagram(f).has_dagger
        >>> assert not Hypergraph.from_diagram(f >> Copy(x)).has_dagger
        """
        category = self.category
        one_sided = issubclass(category, MarkovCategory)\
            is not issubclass(category, ComarkovCategory)
        return all(box.has_dagger for box in self.boxes)\
            and not (one_sided and not self.is_monogamous)


class _BiproductPlumbing:
    """ Construct merge boxes without declaring the comarkov laws. """
    function = vars(ComarkovCategory)["function"]
    from_function = vars(ComarkovCategory)["from_function"]
    noise = vars(ComarkovCategory)["noise"]


class Hypergraph[category](
        MonoidalCategory["Ty", "Hypergraph"], TestableGeneric,
        Serialisable):
    """
    A hypergraph is given by:

    - a domain, a codomain and an n-tuple of boxes
    - a :class:`Wiring` triple ``dom_wires, box_wires, cod_wires`` where
        - ``(dom_wires, cod_wires)`` is the :class:`Boundary` of the hypergraph
        - ``box_wires: tuple[Boundary, ...]`` is the boundary of each box
    - an optional mapping :class:`SpiderTypes` from spiders to types
    - an optional mapping :class:`Phases` from spiders to phases, over a
      hypergraph whose phases form a group, i.e.
      :class:`~discopy.quantum.zx.Hypergraph`, see :meth:`reduce_phase`

    A :class:`Boundary` is just a pair of input and output :class:`Wires`.

    :class:`Wires` are n-tuples of :class:`Spider` labels.

    :class:`Spider` labels can be of any type.

    Parameters:
        dom (category.ob) : The domain of the diagram, i.e. its input.
        cod (category.ob) :
            The codomain of the diagram, i.e. its output.
        boxes (tuple[category, ...]) : The boxes inside the diagram.
        wires (Wiring) : List of wires from ports to spiders.
        spider_types (SpiderTypes) :
            Optional mapping from spiders to atomic types, if ``None`` then
            this is computed from the types of ports.
        offsets : tuple[int | None, ...]
            Number of wires left of each box, used by :meth:`to_diagram`.
        phases (Phases) :
            Optional mapping from spiders to phases, ``0`` when missing.
        unchecked :
            The labels of the spiders whose types are cast and checked
            against their ports, all of them by default: the others are
            taken as they are given, which a composition, a tensor or a
            cut uses to check only what it fuses or adds, see
            :meth:`scan_types`.

    Note
    ----
    Abstractly, a hypergraph diagram can be seen as a cospan for the boundary::

        range(len(dom)) -> range(n_spiders) <- range(len(cod))

    together with a cospan for each box in boxes::

        range(len(box.dom)) -> range(n_spiders) <- range(len(box.cod))

    Composition of two hypergraph diagram is given by the pushout of the span::

        range(self.n_spiders) <- range(len(self.cod)) -> range(other.n_spiders)

    Note
    ----
    The ``Hypergraph`` class is parameterised by a ``Category``, i.e. instances
    of ``Hypergraph[C]`` have ``dom: C.ob`` and ``cod: C.ob`` as boundary and
    ``boxes: tuple[C.ar, ...]`` as generators. For example:

    >>> from discopy.hypergraph import Hypergraph as H
    >>> from discopy.hypergraph import Ty, Diagram
    >>> assert H.category.ob == Ty and H.category == Diagram

    The :class:`Functor` used by :meth:`from_diagram` is read off the category
    itself, i.e. ``H.functor == H.category.Functor``.

    >>> from discopy.hypergraph import Functor
    >>> assert H.functor == Functor

    Thus subclasses of :class:`Diagram` get hypergraphs of their own category
    without a dedicated ``Hypergraph`` class, e.g. ``Hypergraph[Diagram]``.

    Examples
    --------
    >>> X, Y, Z = map(Ty, "XYZ")

    >>> assert H.id(X @ Y @ Z).n_spiders == 3
    >>> assert H.id(X @ Y @ Z).wires ==((0, 1, 2), (), (0, 1, 2))

    >>> assert H.swap(X, Y).n_spiders == 2
    >>> assert H.swap(X, Y).wires == ((0, 1), (), (1, 0))

    >>> assert H.spiders(1, 2, X @ Y).n_spiders == 2
    >>> assert H.spiders(1, 2, X @ Y).wires ==((0, 1), (), (0, 1, 0, 1))
    >>> assert H.spiders(0, 0, X @ Y @ Z).n_spiders == 3
    >>> assert H.spiders(0, 0, X @ Y @ Z).wires == ((), (), ())

    >>> from discopy.hypergraph import Box
    >>> f, g = Box("f", X, Y).to_hypergraph(), Box("g", Y, Z).to_hypergraph()

    >>> assert f.n_spiders == g.n_spiders == 2
    >>> assert f.wires == g.wires == ((0, ), (((0, ), (1, )), ), (1, ))

    >>> assert (f >> g).n_spiders == 3
    >>> assert (f >> g).wires == ((0,), (((0,), (1,)), ((1,), (2,))), (2,))

    >>> assert (f @ g).n_spiders == 4
    >>> assert (f @ g).wires == ((0, 1), (((0,), (2,)), ((1,), (3,))), (2, 3))
    """
    @classmethod
    def checked_params(cls) -> tuple:
        """
        The free categories whose wiring a hypergraph samples, from
        symmetric categories on.
        """
        # pylint: disable=import-outside-toplevel  # they import this
        from discopy import (
            closed, compact, feedback, hypergraph, copydiscard, symmetric)
        from discopy.lambek import abstract
        return tuple(category.Diagram for category in (
            symmetric, copydiscard, compact, hypergraph, closed.symmetric,
            closed.copydiscard, feedback.monoidal, abstract))

    MAX_ARITY = 3
    """ The largest number of ports :meth:`strategy` samples for a box. """

    @classmethod
    def levels(cls, category=None) -> tuple[type, ...]:
        """
        The abstract base classes of ``category`` that a hypergraph over it
        is a category of, i.e. its levels below that of hypergraph
        categories, which spiders and plumbing draw: a hypergraph over a
        closed category is not closed, for example, and one over a
        dataflow category is not traced, since its wires do not delay.

        A hypergraph has the dagger of a dagger category, unless the
        category is Markov or comarkov and not a hypergraph category: there
        the dagger of a copy, a spider, would be a merge. A Markov one keeps
        its merges as boxes, see :meth:`merge`, so that its hypergraphs are
        not comarkov either. This includes biproduct categories, where a
        copy then a merge gives two paths, not one. Their hypergraphs
        retain the operations that build merges as boxes.

        >>> from discopy import abc, hypergraph, copydiscard, symmetric
        >>> assert issubclass(
        ...     Hypergraph[hypergraph.Diagram], abc.HypergraphCategory)
        >>> assert issubclass(
        ...     Hypergraph[symmetric.Diagram], abc.SymmetricCategory)
        >>> assert not issubclass(
        ...     Hypergraph[symmetric.Diagram], abc.MarkovCategory)
        >>> assert (Hypergraph[symmetric.Diagram].has_dagger
        ...     is not abc.Category.has_dagger)
        >>> assert (Hypergraph[copydiscard.Diagram].has_dagger
        ...     is abc.Category.has_dagger)
        """
        mro = getattr(category, "__mro__", ())
        one_sided = (MarkovCategory in mro or ComarkovCategory in mro)\
            and HypergraphCategory not in mro
        shared = cls.keeps_merges_as_boxes(category)
        levels = [level for level in mro
                  if level.__module__ == "discopy.abc"
                  and issubclass(HypergraphCategory, level)
                  and not issubclass(cls, level)
                  and all(hasattr(cls, method) for method in (
                      level.__abstractmethods__
                      - HypergraphCategory.__abstractmethods__))
                  and not (issubclass(category, DataflowCategory)
                           and issubclass(level, DelayCategory))
                  and not (shared and issubclass(level, ComarkovCategory))]
        if getattr(category, "has_dagger", Category.has_dagger)\
                is not Category.has_dagger and not one_sided\
                and cls.has_dagger is Category.has_dagger:
            levels.insert(0, _Dagger)
        if shared and BiproductCategory in mro:
            levels.append(_BiproductPlumbing)
        return tuple(level for level in levels if not any(
            other is not level and issubclass(other, level)
            for other in levels))

    @staticmethod
    def keeps_merges_as_boxes(category) -> bool:
        """
        Whether a hypergraph over ``category`` keeps its merges as boxes,
        i.e. whether it is a Markov category but not a hypergraph
        category: a spider for both its copies and its merges
        would satisfy the Frobenius law, so its spiders copy and discard.

        >>> from discopy import hypergraph, copydiscard
        >>> assert Hypergraph.keeps_merges_as_boxes(copydiscard.Diagram)
        >>> assert not Hypergraph.keeps_merges_as_boxes(hypergraph.Diagram)
        """
        return isclass(category) and issubclass(category, MarkovCategory)\
            and not issubclass(category, HypergraphCategory)

    functor = classproperty(lambda cls: cls.category.Functor)
    ob = classproperty(lambda cls: cls.category.ob)

    @axiom
    def str_transparency(cls, term: Self) -> Equation[Self]:
        """
        The string of a hypergraph is that of the diagram it decodes to,
        which reads back in the environment of its category, and to the
        hypergraph through :meth:`from_diagram`.
        """
        diagram = term.to_diagram()
        try:
            environment = cls.category.str_environment(diagram)
        except NameError:
            # pylint: disable-next=import-outside-toplevel  # off the domain
            from hypothesis import reject
            return reject()
        return Equation(eval(str(term), environment).to_hypergraph(), term)

    @axiom
    def hypergraph_roundtrip(cls, graph: Self) -> Equation[Self]:
        """ A hypergraph reads back from the diagram it decodes to. """
        return Equation(graph.to_diagram().to_hypergraph(), graph)

    def __init__(
            self, dom: "Ty", cod: "Ty", boxes: "tuple[Box, ...]",
            wires: Wiring, spider_types: SpiderTypes | None = None,
            offsets: tuple[int | None, ...] | None = None,
            phases: Phases | None = None, _scan: bool = True,
            unchecked: Iterable | None = None):
        cast = self.category.ob.cast
        self.dom, self.cod, self.boxes = cast(dom), cast(cod), boxes
        dom_wires, box_wires, cod_wires = wires
        if _scan:
            self.scan_wires(wires)

        flat_wires = dom_wires + tuple(
            chain.from_iterable(x + y for x, y in box_wires)) + cod_wires

        if spider_types is None:
            unchecked = None
            spider_types = {spider: port.obj for spider, port in zip(
                flat_wires, self.ports)}
        if not isinstance(spider_types, Mapping):
            spider_types = dict(enumerate(spider_types))

        new_index = relabeling(flat_wires, spider_types.keys())
        unchecked = new_index if unchecked is None else set(unchecked)
        self.spider_types = tuple(
            cast(spider_types[s]).unwind() if s in unchecked
            else spider_types[s] for s in new_index)
        phases = phases or {}
        if not isinstance(phases, Mapping):
            phases = dict(enumerate(phases))
        self.phases = tuple(
            self.reduce_phase(phases[s]) if s in phases else 0
            for s in new_index)
        index = new_index.__getitem__
        self.flat_wires = tuple(map(index, flat_wires))
        self.wires = (tuple(map(index, dom_wires)), tuple(
            (tuple(map(index, x)), tuple(map(index, y))) for x, y in box_wires
        ), tuple(map(index, cod_wires)))
        self.dom_wires, self.box_wires, self.cod_wires = self.wires
        self.offsets = offsets or tuple(len(boxes) * [None])
        if _scan:
            self.scan_types(map(new_index.__getitem__, unchecked))
            self.scan_level()

    @classmethod
    def reduce_phase(cls, phase):
        """
        The phase a spider keeps for a given one, none here and modulo a
        turn in :class:`~discopy.quantum.zx.Hypergraph`, whose phases form
        a group. Phases need not be primitive, since they can be derived
        from the spider: they are just the endomorphisms that commute
        through the legs, see
        :meth:`~discopy.abc.HypergraphCategory.is_phase`. A phased
        :class:`~discopy.hypergraph.Spider` is a box.

        >>> from discopy.hypergraph import Ty, Hypergraph as H
        >>> H.spiders(1, 1, Ty("X"), [.25])
        Traceback (most recent call last):
        ...
        discopy.utils.AxiomError: hypergraph.Diagram has no phases on ...
        """
        if phase:
            raise AxiomError(messages.NO_PHASES.format(
                factory_name(cls.category)))
        return phase

    def scan_level(self) -> None:
        """
        Raise unless the wiring is that of a morphism of :attr:`category`,
        i.e. of the structure its level absorbs into wires, checked by
        :meth:`__init__` unless it is given ``_scan=False``. A hypergraph
        category takes any spider, a rigid one spiders with two ports, its
        cups and caps, along which a cycle is a snake rather than a trace, a
        Markov category spiders with one producer, which copy or discard it,
        a comarkov one spiders with one consumer and any other monogamous
        spiders, with one producer and one consumer; a symmetric traced
        category also takes a copy or a merge looped back onto itself,
        whose spider is left with no producer or no consumer, and only a
        symmetric traced or a rigid category has cycles, a traced category
        below symmetric keeping its traces as boxes,
        and below symmetric categories a boundary-connected monogamous wiring
        is planar, i.e. some line sweeps its map, see
        :meth:`~discopy.combinatorial.Map.sweep`.

        The hypergraphs of a level are thus a subclass of those of a level
        above it, as Python cannot say: the categories they represent are a
        superclass, which is what :meth:`levels` declares.

        >>> from discopy import monoidal, symmetric
        >>> x, y = monoidal.Ty('x'), monoidal.Ty('y')
        >>> M = Hypergraph[monoidal.Diagram]
        >>> M(x @ y, y @ x, (), ((0, 1), (), (1, 0)))
        Traceback (most recent call last):
        ...
        discopy.utils.AxiomError: This wiring is no morphism of ...
        >>> Hypergraph[symmetric.Diagram].copy(symmetric.Ty('x'))
        Traceback (most recent call last):
        ...
        discopy.utils.AxiomError: This wiring is no morphism of ...
        """
        category = self.category
        if not isclass(category) or issubclass(category, HypergraphCategory):
            return
        symmetric = issubclass(category, SymmetricCategory)
        rigid = issubclass(category, RigidCategory)
        traced = symmetric and issubclass(category, TracedCategory)
        if rigid:
            spiders, need = self.is_bijective, "a spider with two ports"
        elif issubclass(category, MarkovCategory):
            spiders, need = all(
                len(x) == 1 or traced and not x
                for x, y in self.spider_wires if x | y), "one producer"
        elif issubclass(category, ComarkovCategory):
            spiders, need = all(
                len(y) == 1 or traced and not y
                for x, y in self.spider_wires if x | y), "one consumer"
        else:
            spiders, need = self.is_monogamous, \
                "one producer and one consumer"
        if not spiders:
            raise AxiomError(messages.NOT_A_MORPHISM.format(
                factory_name(category), f"each spider needs {need}"))
        if not (rigid or traced or self.is_acyclic):
            trace = "its traces are boxes" if issubclass(
                category, TracedCategory) else "no trace"
            raise AxiomError(messages.NOT_A_MORPHISM.format(
                factory_name(category), f"it has a cycle and {trace}"))
        if symmetric or not (rigid or self.is_monogamous):
            return
        graph_map = self.to_map()
        if rigid and not self.is_monogamous:
            planar = graph_map.is_planar
        else:
            try:
                combinatorial.Map.sweep(*graph_map.wiring())
                planar = True
            except AxiomError:
                planar = False
        if not planar:
            raise AxiomError(messages.NOT_A_MORPHISM.format(
                factory_name(category), "it is not planar"))

    def scan_wires(self, wires: Wiring) -> None:
        """
        Raise unless the boundary and the boxes have objects of the category
        and as many wires as ports, checked by :meth:`__init__` unless it is
        given ``_scan=False``, e.g. by a rewriting that builds a rule for
        each match out of a hypergraph already checked.
        """
        assert_isinstance(self.dom, self.category.ob)
        assert_isinstance(self.cod, self.category.ob)
        for box in self.boxes:
            assert_isinstance(box, self.category)
        dom_wires, box_wires, cod_wires = wires
        if len(dom_wires) != len(self.dom):
            raise ValueError(messages.WRONG_NUMBER_OF_WIRES.format(
                len(self.dom), self.dom, len(dom_wires)))
        if len(cod_wires) != len(self.cod):
            raise ValueError(messages.WRONG_NUMBER_OF_WIRES.format(
                len(self.cod), self.cod, len(cod_wires)))
        if len(box_wires) != len(self.boxes):
            raise ValueError(messages.WRONG_NUMBER_OF_BOUNDARIES.format(
                len(self.boxes), len(box_wires)))
        for box, (box_dom_wires, box_cod_wires) in zip(
                self.boxes, box_wires):
            if len(box_dom_wires) != len(box.dom):
                raise ValueError(messages.WRONG_NUMBER_OF_WIRES.format(
                    len(box.dom), box.dom, len(box_dom_wires)))
            if len(box_cod_wires) != len(box.cod):
                raise ValueError(messages.WRONG_NUMBER_OF_WIRES.format(
                    len(box.cod), box.cod, len(box_cod_wires)))

    def scan_types(self, spiders: Iterable[int] | None = None) -> None:
        """
        Raise unless each spider is atomic, typed like each of its ports, and
        joins adjoint types when it is a cup or a cap, see :meth:`scan_wires`.

        Parameters:
            spiders : The spiders to check, all of them by default, e.g. only
                those a composition fuses, see the ``unchecked`` spiders of
                :class:`Hypergraph`.

        Example
        -------
        >>> from discopy.hypergraph import Ty, Hypergraph as H
        >>> X, Y = map(Ty, "XY")
        >>> graph = H(X, X, (), ((0, ), (), (0, )), {0: Y}, unchecked=())
        >>> graph.scan_types([])
        >>> graph.scan_types([0])
        Traceback (most recent call last):
        ...
        discopy.utils.AxiomError: ...
        """
        ports = self.ports
        spiders = range(self.n_spiders) if spiders is None else list(spiders)
        for spider in spiders:
            assert_isatomic(self.spider_types[spider], self.category.ob)
        for obj, (producers, consumers) in (
                (self.spider_types[spider], self.spider_wires[spider])
                for spider in spiders):
            for i in producers | consumers:
                if ports[i].obj.unwind() != obj:
                    raise AxiomError(messages.TYPE_ERROR.format(
                        obj, ports[i].obj))
            legs = consumers if not producers and len(consumers) == 2 else\
                producers if not consumers and len(producers) == 2 else None
            if legs is not None:  # a cup or a cap, its legs in port order
                left, right = (ports[i].obj for i in sorted(legs))
                self.assert_isadjoint(
                    *((left, right) if producers else (right, left)))

    @cached_property
    def spider_wires(self) -> list[tuple[set[int], set[int]]]:
        """
        The input and output wires for each spider of a hypergraph.

        Example
        -------
        >>> from discopy.hypergraph import Ty, Box, Hypergraph as H

        >>> X, Y = map(Ty, "XY")
        >>> f = Box("f", X, Y).to_hypergraph()
        >>> for wires in (f >> H.spiders(1, 2, Y)).spider_wires: print(wires)
        ({0}, {1})
        ({2}, {3, 4})
        """
        result = [(set(), set()) for _ in range(self.n_spiders)]
        for port, spider in enumerate(self.dom_wires):
            result[spider][0].add(port)
        n_ports = len(self.dom)
        for dom_wires, cod_wires in self.box_wires:
            for port, spider in enumerate(dom_wires):
                result[spider][1].add(port + n_ports)
            for port, spider in enumerate(cod_wires):
                result[spider][0].add(port + n_ports + len(dom_wires))
            n_ports += len(dom_wires + cod_wires)
        for port, spider in enumerate(self.cod_wires):
            result[spider][1].add(port + n_ports)
        return result

    @cached_property
    def ports(self) -> list[Node]:
        """
        The ports in a diagram.

        Examples
        --------
        >>> from discopy.hypergraph import Ty, Box, Hypergraph as H

        >>> X, Y, Z = map(Ty, "XYZ")
        >>> f = Box("f", X, Y @ Y).to_hypergraph()
        >>> g = Box("g", Y @ Y, Z).to_hypergraph()
        >>> for port in (f >> g).ports: print(port)
        Node('input', i=0, obj=hypergraph.Ty(hypergraph.Wire('X')))
        Node('dom', depth=0, i=0, obj=hypergraph.Ty(hypergraph.Wire('X')))
        Node('cod', depth=0, i=0, obj=hypergraph.Ty(hypergraph.Wire('Y')))
        Node('cod', depth=0, i=1, obj=hypergraph.Ty(hypergraph.Wire('Y')))
        Node('dom', depth=1, i=0, obj=hypergraph.Ty(hypergraph.Wire('Y')))
        Node('dom', depth=1, i=1, obj=hypergraph.Ty(hypergraph.Wire('Y')))
        Node('cod', depth=1, i=0, obj=hypergraph.Ty(hypergraph.Wire('Z')))
        Node('output', i=0, obj=hypergraph.Ty(hypergraph.Wire('Z')))
        """
        inputs = [Node("input", i=i, obj=obj)
                  for i, obj in enumerate(self.dom)]
        doms_and_cods = [
            Node(kind, depth=depth, i=i, obj=obj)
            for depth, box in enumerate(self.boxes)
            for kind, typ in [("dom", box.dom), ("cod", box.cod)]
            for i, obj in enumerate(typ)]
        outputs = [Node("output", i=i, obj=obj)
                   for i, obj in enumerate(self.cod)]
        return inputs + doms_and_cods + outputs

    def rebracket(
            self, flat_wires: Sequence[Spider], boxes=None, dom=None):
        """
        Rebracket a flat list of :class:`Spider` into a proper :class:`Wiring`.
        """
        dom = self.dom if dom is None else dom
        boxes = self.boxes if boxes is None else boxes
        box_wires, i = [], len(dom)
        dom_wires = tuple(flat_wires[:i])
        for box in boxes:
            box_wires.append(tuple(map(tuple, (
                flat_wires[i:i + len(box.dom)],
                flat_wires[
                    i + len(box.dom):i + len(box.dom) + len(box.cod)]))))
            i += len(box.dom) + len(box.cod)
        cod_wires = tuple(flat_wires[i:])
        return (dom_wires, tuple(box_wires), cod_wires)

    @property
    def n_spiders(self):
        """ The number of spiders in a hypergraph diagram. """
        return len(self.spider_types)

    @property
    def scalar_spiders(self):
        """ The zero-legged spiders in a hypergraph diagram. """
        return [
            i for i, (x, y) in enumerate(self.spider_wires) if not x and not y]

    @classmethod
    def id(cls, dom=None) -> "Hypergraph":
        dom = cls.category.ob() if dom is None else dom
        dom_wires = cod_wires = tuple(range(len(dom)))
        return cls(dom, dom, (), (dom_wires, (), cod_wires))

    @unbiased
    def then(self, other: "Hypergraph"):
        """
        Composition of two hypergraph diagrams, i.e. their :func:`pushout`,
        which adds the phases of the spiders it fuses.

        >>> from discopy.quantum.zx import Z
        >>> quarter = Z(1, 1, .25).to_hypergraph()
        >>> assert quarter >> quarter == Z(1, 1, .5).to_hypergraph()
        """
        if not self.cod == other.dom:
            raise AxiomError(messages.TYPE_ERROR.format(other.dom, self.cod))
        dom, cod = self.dom, other.cod
        boxes, offsets = self.boxes + other.boxes, self.offsets + other.offsets
        left, right = pushout(
            self.n_spiders, other.n_spiders, self.cod_wires, other.dom_wires)
        relabel = lambda d, ls: tuple(d[i] for i in ls)
        dom_wires = relabel(left, self.dom_wires)
        box_wires = tuple(
            (relabel(left, x), relabel(left, y)) for x, y in self.box_wires)
        box_wires += tuple(
            (relabel(right, x), relabel(right, y)) for x, y in other.box_wires)
        cod_wires = relabel(right, other.cod_wires)
        wires = (dom_wires, box_wires, cod_wires)
        spider_types = {
            left[i]: t for i, t in enumerate(self.spider_types)}
        spider_types.update({
            right[i]: t for i, t in enumerate(other.spider_types)})
        phases = add_phases(chain(
            ((left[i], phase) for i, phase in enumerate(self.phases)),
            ((right[i], phase) for i, phase in enumerate(other.phases))))
        return type(self)(
            dom, cod, boxes, wires, spider_types, offsets, phases,
            unchecked={left[i] for i in self.cod_wires})

    def tensor(self, *others: "Hypergraph"):
        """
        Tensor of ``n`` hypergraph diagrams, i.e. their disjoint union,
        with the spiders of every factor relabeled apart and its offsets
        shifted past the codomains of the factors before it.

        >>> from discopy.hypergraph import Ty, Box, Hypergraph as H
        >>> X = Ty("X")
        >>> f, g, h = (Box(name, X, X).to_hypergraph() for name in "fgh")
        >>> assert f.tensor(g, h) == f @ g @ h
        """
        if not others:
            return self

        def shifted(wires, shift):
            return tuple(shift + spider for spider in wires)

        boxes, offsets, spiders, phases, shift = [], [], [], [], 0
        dom_wires, box_wires, cod_wires = [], [], []
        for factor in (self, ) + others:
            boxes += factor.boxes
            offsets += [None if offset is None else len(cod_wires) + offset
                        for offset in factor.offsets]
            spiders += factor.spider_types
            phases += factor.phases
            dom_wires += shifted(factor.dom_wires, shift)
            cod_wires += shifted(factor.cod_wires, shift)
            box_wires += [(shifted(x, shift), shifted(y, shift))
                          for x, y in factor.box_wires]
            shift += factor.n_spiders
        wires = tuple(dom_wires), tuple(box_wires), tuple(cod_wires)
        return type(self)(
            self.dom.tensor(*(other.dom for other in others)),
            self.cod.tensor(*(other.cod for other in others)),
            tuple(boxes), wires, tuple(spiders), tuple(offsets),
            tuple(phases), unchecked=())

    def dagger(self):
        """
        Dagger of a hypergraph diagram, called with :code:`[::-1]`.

        Examples
        --------
        >>> from discopy.hypergraph import Ty, Box, Hypergraph as H
        >>> X, Y, Z = map(Ty, "XYZ")
        >>> f = Box("f", X, Y).to_hypergraph()
        >>> g = Box("g", Y, Z).to_hypergraph()
        >>> assert (f >> g)[::-1] == g[::-1] >> f[::-1]
        >>> assert H.spiders(1, 2, X @ Y)[::-1] == H.spiders(2, 1, X @ Y)
        >>> from discopy.quantum.zx import Z
        >>> assert Z(1, 1, .25).to_hypergraph()[::-1]\\
        ...     == Z(1, 1, -.25).to_hypergraph()
        """
        dom, cod = self.cod, self.dom
        boxes = tuple(box.dagger() for box in self.boxes[::-1])
        box_wires = tuple((y, x) for x, y in self.box_wires[::-1])
        wires = self.cod_wires, box_wires, self.dom_wires
        return type(self)(
            dom, cod, boxes, wires, self.spider_types, self.offsets[::-1],
            tuple(-phase for phase in self.phases))

    @classmethod
    def swap(cls, left, right):
        """
        The swap of a symmetric category, absorbed into the wiring.

        >>> from discopy import braided
        >>> X, Y = braided.Ty("X"), braided.Ty("Y")
        >>> Hypergraph[braided.Diagram].swap(X, Y)
        Traceback (most recent call last):
        ...
        discopy.utils.AxiomError: braided.Diagram is not symmetric, ...
        """
        if not issubclass(cls.category, SymmetricCategory):
            raise AxiomError(messages.NO_SWAP.format(
                factory_name(cls.category)))
        dom, cod, boxes = left @ right, right @ left, ()
        dom_wires = tuple(range(len(dom)))
        cod_wires = tuple(range(len(left), len(dom))) + tuple(range(len(left)))
        return cls(dom, cod, boxes, (dom_wires, (), cod_wires))

    @classmethod
    def braid(cls, left, right):
        """
        The braid of a braided category: the :meth:`swap` of a symmetric one,
        and boxes otherwise, a braid being no swap.

        >>> from discopy import braided
        >>> X, Y = braided.Ty("X"), braided.Ty("Y")
        >>> braid = Hypergraph[braided.Diagram].braid(X, Y)
        >>> assert braid.boxes == (braided.Braid(X, Y), )
        """
        if not issubclass(cls.category, BraidedCategory):
            raise AxiomError(messages.NO_BRAID.format(
                factory_name(cls.category)))
        if issubclass(cls.category, SymmetricCategory):
            return cls.swap(left, right)
        if len(left) == len(right) == 1:
            return cls.from_box(cls.category.Braid(left, right))
        return cls.from_diagram(cls.category.braid(left, right))

    @classmethod
    def twist(cls, dom):
        """
        The twist of a balanced category: the identity of a symmetric one,
        and boxes otherwise, a twist being no identity.

        >>> from discopy import balanced
        >>> X = balanced.Ty("X")
        >>> twist = Hypergraph[balanced.Diagram].twist(X)
        >>> assert twist.boxes == (balanced.Twist(X), )
        """
        if issubclass(cls.category, SymmetricCategory):
            return cls.id(dom)
        if not issubclass(cls.category, BalancedCategory):
            raise AxiomError(messages.NO_TWIST.format(
                factory_name(cls.category)))
        if len(dom) == 1:
            return cls.from_box(cls.category.Twist(dom))
        return cls.from_diagram(cls.category.twist(dom))

    @classmethod
    def permutation(cls, xs: Sequence[int], doms: Sequence) -> "Hypergraph":
        """
        The hypergraph that encodes a given permutation, with the same
        semantics as :meth:`~discopy.symmetric.Diagram.permutation` but
        built directly as wires rather than as a chain of swap boxes,
        i.e. in time linear rather than quadratic in ``len(xs)``.

        Parameters:
            xs : A list of integers representing a permutation.
            doms : A list of types of the same length as ``xs``.
        """
        xs = Permutation(xs, len(doms))
        dom = cls.ob.tensor(*doms) if doms else\
            doms if isinstance(doms, cls.ob) else cls.ob.unit()
        if xs.is_identity:
            return cls.id(dom)
        cod = cls.ob.tensor(*(doms[i] for i in xs)) if dom else cls.ob.unit()
        boxes = ()
        dom_wires = tuple(range(len(dom)))
        cod_wires = tuple(Permutation(Function.permutation(
            xs, [len(typ) for typ in doms])).dagger())
        return cls(dom, cod, boxes, (dom_wires, (), cod_wires))

    @classmethod
    def spiders(cls, n_legs_in, n_legs_out, typ, phases=None):
        """
        The spiders on each atom of a type, with an optional phase each.
        """
        dom, cod = typ ** n_legs_in, typ ** n_legs_out
        boxes, spider_types = (), tuple(typ)
        dom_wires = n_legs_in * tuple(range(len(typ)))
        cod_wires = n_legs_out * tuple(range(len(typ)))
        return cls(dom, cod, boxes, (dom_wires, (), cod_wires), spider_types,
                   phases=phases)

    @classmethod
    def copy(cls, typ, n=2) -> "Hypergraph":
        return cls.spiders(1, n, typ)

    @classmethod
    def merge(cls, typ, n=2) -> "Hypergraph":
        """
        The merge of a spider, or that of the host category as a box when it
        is Markov and not a hypergraph category, see :meth:`levels`:
        copy and merge on one spider would satisfy the Frobenius law.

        >>> from discopy import biproduct
        >>> x, H = biproduct.Ty("x"), Hypergraph[biproduct.Diagram]
        >>> frobenius = H.copy(x) @ x >> x @ H.merge(x)
        >>> assert frobenius != H.merge(x) >> H.copy(x)
        """
        category = cls.category
        if cls.keeps_merges_as_boxes(category) and hasattr(category, "merge"):
            merge = category.merge(typ, n)
            return cls.from_box(merge) if len(typ) == 1\
                and isinstance(merge, cat.Box) else cls.from_diagram(merge)
        return cls.spiders(n, 1, typ)

    Cup = classmethod(lambda cls, left, right: cls.from_box(
        cls.category.Cup(left, right)))
    Cap = classmethod(lambda cls, left, right: cls.from_box(
        cls.category.Cap(left, right)))

    @staticmethod
    def assert_isadjoint(left, right):
        """
        Raise ``AxiomError`` unless ``right`` is the right adjoint of
        ``left``, asked of the objects when they know, as
        :class:`~discopy.rigid.Ty` does, otherwise the adjoint of a type is
        its wires in reverse order, each its own adjoint: a type with no
        adjoints has no dagger to take of them either, which ``left[::-1]``
        would, e.g. turning the shape of a :class:`~discopy.tensor.Dim`.

        >>> from discopy.tensor import Dim
        """
        if hasattr(left, "assert_isadjoint"):
            left.assert_isadjoint(right)
        elif not (left.r == right if hasattr(left, "r")
                  else tuple(left)[::-1] == tuple(right)):
            raise AxiomError(messages.NOT_ADJOINT.format(left, right))

    @classmethod
    def cups(cls, left, right):
        """
        The cups of a type and its right adjoint: boxes over a rigid category
        that is not compact, whose cups are planar and oriented, and wiring
        from compact categories on, where a cup is faithfully a spider with
        two ports of the same kind.

        >>> from discopy import rigid, compact
        >>> X = rigid.Ty("X")
        >>> assert rigid.Cup(X, X.r).to_hypergraph().boxes == (
        ...     rigid.Cup(X, X.r), )
        >>> X = compact.Ty("X")
        >>> assert compact.Cup(X, X.r).to_hypergraph().boxes == ()
        """
        if not issubclass(cls.category, RigidCategory):
            raise AxiomError(messages.NO_CUPS.format(
                factory_name(cls.category)))
        if not issubclass(cls.category, CompactCategory):
            return cls.Cup(left, right) if len(left) == 1\
                else cls.from_diagram(cls.category.cups(left, right))
        cls.assert_isadjoint(left, right)
        dom_wires = tuple(range(len(left))) + tuple(reversed(range(len(left))))
        return cls(
            left @ right, cls.category.ob(), (), (dom_wires, (), ()))

    @classmethod
    def caps(cls, left, right):
        """
        The caps of a type and its left adjoint, e.g. ``Cap(x, x.l)`` and
        ``Cap(x.r, x)``, read the other way round from :meth:`cups` as
        :class:`~discopy.rigid.Cap` is from :class:`~discopy.rigid.Cup`: boxes
        over a rigid category that is not compact and wiring from compact
        categories on.

        >>> from discopy.rigid import Ty, Cap
        >>> X = Ty("X")
        >>> assert Cap(X, X.l).to_hypergraph().boxes == (Cap(X, X.l), )
        >>> assert Cap(X.r, X).to_hypergraph().boxes == (Cap(X.r, X), )
        """
        if not issubclass(cls.category, RigidCategory):
            raise AxiomError(messages.NO_CUPS.format(
                factory_name(cls.category)))
        if not issubclass(cls.category, CompactCategory):
            return cls.Cap(left, right) if len(left) == 1\
                else cls.from_diagram(cls.category.caps(left, right))
        cls.assert_isadjoint(right, left)
        cod_wires = tuple(range(len(left))) + tuple(reversed(range(len(left))))
        return cls(
            cls.category.ob(), left @ right, (), ((), (), cod_wires))

    def transpose(self, left=False):
        """ The transpose of a hypergraph diagram. """
        return self.category.transpose(self, left)

    def rotate(self, left=False):
        """
        The rotation of a hypergraph, called with ``.l`` and ``.r``: its
        :meth:`transpose`, as for a :class:`~discopy.combinatorial.Map` and for
        any
        functor, i.e. the boxes stay as they are and the wires bend around
        them, with cups and caps that are wiring from compact categories on
        and boxes below.

        >>> from discopy import rigid, compact
        >>> X, Y = compact.Ty("X"), compact.Ty("Y")
        >>> g = compact.Box("g", X, Y @ X)
        >>> assert g.to_hypergraph().r == g.transpose().to_hypergraph()
        >>> assert g.to_hypergraph().r.boxes == (g, )
        >>> X, Y = rigid.Ty("X"), rigid.Ty("Y")
        >>> g = rigid.Box("g", X, Y)
        >>> assert g.to_hypergraph().l.boxes == (
        ...     rigid.Cap(X, X.l), g, rigid.Cup(Y.l, Y))
        """
        return self.transpose(left)

    l = property(lambda self: self.rotate(left=True))
    r = property(lambda self: self.rotate(left=False))

    def explicit_trace(  # pylint: disable=too-many-locals  # the onion
            self, n=1, left=False):
        """
        The trace of ``n`` wires of a hypergraph with explicit boxes (trace,
        cup or cap), in one pass.

        Parameters:
            n : The number of wires to trace.
            left : Whether to trace on the left or right.

        Note
        ----
        When ``category.Trace`` is a subclass of ``category`` and the
        category has no duals, e.g. for symmetric diagrams, then the result is
        just one big trace box wrapped up as a hypergraph, whatever ``n``,
        since the trace of ``n`` wires of a diagram is its ``n`` one-wire
        traces nested, see :meth:`~discopy.feedback.monoidal.Diagram.feedback`.
        Nesting them on the diagram converts the hypergraph once instead of
        once per wire.

        Over a pivotal category, e.g. for hypergraph diagrams, the trace box is
        equal to a cap, the diagram and a cup, see
        :meth:`~discopy.pivotal.Diagram.dual_trace`, so we introduce cup and
        cap boxes, one pair per wire: the whole onion of ``n`` pairs goes to
        one constructor call rather than being composed pair by pair. So does a
        category whose ``Trace`` is ``dual_trace`` itself, e.g.
        :class:`~discopy.tensor.Diagram`; one overriding it with another class
        method gets the nest its own factory builds.

        >>> from discopy import hypergraph
        >>> from discopy.feedback import copydiscard
        >>> X = copydiscard.Ty("X")
        >>> f = copydiscard.Box("f", X @ X @ X, X @ X @ X).to_hypergraph()
        >>> assert f.explicit_trace(2) == f.explicit_trace().explicit_trace()
        >>> Y = hypergraph.Ty("Y")
        >>> g = hypergraph.Box("g", Y @ Y @ Y, Y @ Y @ Y).to_hypergraph()
        >>> assert g.explicit_trace(2) == g.explicit_trace().explicit_trace()

        Tracing no wire is the identity, whatever the category, so a graph
        with nothing to trace needs no traces, see
        :meth:`trace_backward_wires`; any other ``n`` is checked against the
        wires there are, as :meth:`trace` checks it.

        >>> from discopy import rigid
        >>> Z = rigid.Ty("Z")
        >>> h = rigid.Box("h", Z, Z).to_hypergraph()
        >>> assert h.explicit_trace(0) == h
        >>> f.explicit_trace(-1)
        Traceback (most recent call last):
         ...
        ValueError: Cannot split -1 atoms off f.
        """
        if n == 0:
            return self
        if not issubclass(self.category, TracedCategory):
            raise AxiomError(messages.NOT_TRACED.format(
                factory_name(self.category)))
        assert_istraceable(self, n, left)
        factory = self.category.Trace
        pivotal = issubclass(self.category, PivotalCategory)
        if isclass(factory) and issubclass(factory, self.category)\
                and not pivotal:
            return self.from_box(self.to_diagram().trace(n, left))
        # pylint: disable-next=import-outside-toplevel  # pivotal imports us
        from discopy.pivotal import Diagram as Pivotal
        if not isclass(factory)\
                and factory.__func__ is not Pivotal.dual_trace.__func__:
            result = self
            for _ in range(n):
                result = factory.__func__(type(self), result, left)
            return result
        dom, cod, legs, order, boxes = self.category.trace_boundary(
            self.dom, self.cod, self.boxes, n, left)
        (dom_wires, into), (cod_wires, out_of) = (
            (wires[n:], wires[:n]) if left else (wires[:-n], wires[-n:])
            for wires in (self.dom_wires, self.cod_wires))
        loop = tuple(range(self.n_spiders, self.n_spiders + n))
        cap_wires = [(loop[i], into[i]) if left else (into[i], loop[i])
                     for i in range(n)]
        cup_wires = [(loop[i], out_of[i]) if left else (out_of[i], loop[i])
                     for i in range(n)]
        box_wires = tuple(((), cap_wires[i]) for i in order) + self.box_wires\
            + tuple((cup_wires[i], ()) for i in order[::-1])
        spider_types = dict(enumerate(self.spider_types)) | {
            loop[i]: legs[i][0 if left else 1] for i in range(n)}
        offsets = n * (None, ) + tuple(
            offset if offset is None else offset + (n if left else 0)
            for offset in self.offsets) + n * (None, )
        return type(self)(
            dom, cod, boxes, (dom_wires, box_wires, cod_wires),
            spider_types, offsets, self.phases)

    def trace(self, n=1, left=False):
        """
        The trace of a hypergraph over a traced category: the traced outputs
        wired back to the traced inputs over a symmetric one, where this is
        faithful, and the trace of the category one wire at a time otherwise,
        see :meth:`explicit_trace`, e.g. a box over a planar traced category
        or its cups and caps, themselves boxes, over a pivotal one.

        Parameters:
            n : The number of wires to trace.
            left : Whether to trace on the left or right.

        >>> from discopy import feedback
        >>> from discopy.feedback import symmetric
        >>> X = symmetric.Ty("X")
        >>> f = symmetric.Box("f", X @ X, X @ X).to_hypergraph()
        >>> assert f.trace().cod == f.trace(left=True).cod == X
        >>> Y = feedback.monoidal.Ty("Y")
        >>> g = feedback.monoidal.Box("g", Y @ Y, Y @ Y)
        >>> assert g.to_hypergraph().trace().boxes == (g.trace(), )
        """
        if n == 0:
            return self
        if not issubclass(self.category, TracedCategory):
            raise AxiomError(messages.NOT_TRACED.format(
                factory_name(self.category)))
        assert_istraceable(self, n, left)
        if not issubclass(self.category, SymmetricCategory):
            return self.explicit_trace(n, left)
        return self.glue(n, left)

    def glue(self, n: int = 1, left: bool = False) -> Hypergraph:
        """
        Glue the last ``n`` outputs to the last ``n`` inputs, or the first
        when ``left``, i.e. the pushout that identifies their spiders. This
        is the :meth:`trace` over a traced symmetric category, and it needs
        no trace when the result is acyclic, as in :meth:`plug`. It keeps
        the spiders of a morphism of the category, each gluing a spider its
        producer writes to one its consumer reads, and is not checked by
        :meth:`scan_level`, so that the cycle it may close in a category
        with no trace waits for the plug that opens it.

        Parameters:
            n : The number of wires to glue.
            left : Whether to glue on the left or right.

        >>> from discopy.symmetric import Ty, Box
        >>> X = Ty("X")
        >>> f = Box("f", X @ X, X @ X).to_hypergraph()
        >>> assert f.glue().cod == X and not f.glue().is_acyclic
        >>> assert f.glue(0) == f == f.glue(0, left=True)
        >>> f.glue(3)
        Traceback (most recent call last):
        ...
        ValueError: Cannot split 3 atoms off f.
        """
        assert_istraceable(self, n, left)
        if n == 0:
            return self
        (dom, inputs, dom_wires), (cod, outputs, cod_wires) = (
            (typ[n:], wires[:n], wires[n:]) if left
            else (typ[:-n], wires[-n:], wires[:-n])
            for typ, wires in ((self.dom, self.dom_wires),
                               (self.cod, self.cod_wires)))
        # pylint: disable-next=import-outside-toplevel  # egraph imports us
        from discopy.egraph import partition, relabel
        find = partition(self.n_spiders, zip(outputs, inputs)).__getitem__
        wires = relabel((dom_wires, self.box_wires, cod_wires), find)
        spider_types = {
            find(spider): typ for spider, typ in enumerate(self.spider_types)}
        return type(self)(
            dom, cod, self.boxes, wires, spider_types, self.offsets,
            add_phases(zip(map(find, range(self.n_spiders)), self.phases)),
            _scan=False)

    def interchange(self, i: int, j: int) -> "Hypergraph":
        """
        Interchange boxes at indices ``i`` and ``j``.

        Parameters:
            i : The index of the first box.
            j : The index of the second box.

        Example
        -------
        >>> from discopy.hypergraph import Ty, Box, Hypergraph as H
        >>> X = Ty("X")
        >>> f = Box("f", Ty(), X).to_hypergraph()
        >>> g = Box("g", X, Ty()).to_hypergraph()
        >>> print((f >> g).interchange(0, 1))
        Cap(X, X) >> g @ X >> f @ X >> Cup(X, X)
        """
        boxes, offsets = list(self.boxes), list(self.offsets)
        boxes[i], boxes[j] = boxes[j], boxes[i]
        offsets[i], offsets[j] = offsets[j], offsets[i]
        boxes, offsets = tuple(boxes), tuple(offsets)
        box_wires = list(self.box_wires)
        box_wires[i], box_wires[j] = box_wires[j], box_wires[i]
        wires = self.dom_wires, tuple(box_wires), self.cod_wires
        return type(self)(
            self.dom, self.cod, boxes, wires, self.spider_types, offsets,
            self.phases)

    def simplify(self) -> "Hypergraph":
        """
        Simplify by applying interchangers eagerly until the length of the
        diagram is minimal: each pass decodes the interchange of every pair of
        boxes, i.e. it takes cubic time, and starts again after each one that
        shortens the diagram. An interchange that would reorder two boxes
        sharing a location is skipped, as that order takes precedence, see
        :meth:`topological_order`.

        Example
        -------
        >>> from discopy.hypergraph import Ty, Box, Hypergraph as H
        >>> X = Ty("X")
        >>> f = Box("f", Ty(), X).to_hypergraph()
        >>> g = Box("g", X, Ty()).to_hypergraph()
        >>> assert (f >> g).interchange(0, 1).simplify() == f >> g
        """
        locations = [
            frozenset(getattr(box, "locations", ())) for box in self.boxes]
        size = self.to_diagram().size
        for i in range(len(self.boxes)):
            for j in range(i + 1, len(self.boxes)):
                if any(locations[i] & locations[k]
                       for k in range(i + 1, j + 1)) or any(
                           locations[j] & locations[k] for k in range(i, j)):
                    continue
                result = self.interchange(i, j)
                if result.to_diagram().size < size:
                    return result.simplify()
        return self

    @cached_property
    def incidence(self) -> list[list[tuple[int, int, int]]]:
        """
        The box ports at each spider, as triples ``(box, side, position)``
        with ``side`` zero for the domain of the box and one for its codomain.

        Example
        -------
        >>> from discopy.hypergraph import Ty, Box
        >>> X = Ty("X")
        >>> f = Box("f", X, X @ X).to_hypergraph()
        >>> assert (f >> f[::-1]).incidence == [
        ...     [(0, 0, 0)], [(0, 1, 0), (1, 0, 0)], [(0, 1, 1), (1, 0, 1)],
        ...     [(1, 1, 0)]]
        """
        result = [[] for _ in range(self.n_spiders)]
        for box, wires in enumerate(self.box_wires):
            for side, spiders in enumerate(wires):
                for position, spider in enumerate(spiders):
                    result[spider].append((box, side, position))
        return result

    def homomorphisms(
            self, pattern: "Hypergraph",
            spiders: dict[int, int] | None = None,
            boxes: dict[int, int] | None = None, injective: bool = False
            ) -> Iterator[Match]:
        """
        The homomorphisms from the underlying hypergraph of a pattern,
        injective on boxes: each box goes to an equal box, each spider to a
        spider of the same type, and the wires of each box to the wires of
        its image. The boundary of the pattern is free to go anywhere.

        Parameters:
            pattern : The hypergraph to match.
            spiders : A partial map on spiders to extend, empty by default.
            boxes : A partial map on boxes to extend, empty by default.
            injective : Whether to keep only the maps injective on spiders.

        The search extends the partial maps one box at a time, through the
        spiders already mapped whenever it can, see :meth:`extend_boxes`.

        Example
        -------
        >>> from discopy.hypergraph import Ty, Box
        >>> X = Ty("X")
        >>> f = Box("f", X, X).to_hypergraph()
        >>> assert list((f >> f).homomorphisms(f)) == [
        ...     ((0, 1), (0, )), ((1, 2), (1, ))]
        """
        spiders, boxes = dict(spiders or {}), dict(boxes or {})
        if len(set(boxes.values())) < len(boxes) or injective and len(
                set(spiders.values())) < len(spiders) or any(
                self.spider_types[image] != pattern.spider_types[spider]
                for spider, image in spiders.items()):
            return
        for i, j in boxes.items():
            spiders = self.extend_box(pattern, i, j, spiders, injective)
            if spiders is None:
                return
        yield from self.extend_boxes(pattern, spiders, boxes, injective)

    def extend_box(
            self, pattern: Hypergraph, i: int, j: int,
            spiders: dict[int, int], injective: bool = False
            ) -> dict[int, int] | None:
        """
        Extend a partial map on spiders with the box ``i`` of a pattern sent
        to the box ``j``, or ``None`` when the boxes differ or their wires
        disagree with the map, or with its injectivity if required.

        Parameters:
            pattern : The hypergraph matched.
            i : A box of the pattern.
            j : A box of ``self``.
            spiders : The partial map on spiders to extend.
            injective : Whether the map must stay injective.

        Example
        -------
        >>> from discopy.hypergraph import Ty, Box
        >>> X = Ty("X")
        >>> f, g = (Box(name, X, X).to_hypergraph() for name in "fg")
        >>> assert (f >> g).extend_box(f, 0, 0, {}) == {0: 0, 1: 1}
        >>> assert (f >> g).extend_box(f, 0, 1, {}) is None
        """
        box, other = self.boxes[j], pattern.boxes[i]
        if box != other and self.box_setoid(box) != self.box_setoid(other):
            return None
        extended, used = dict(spiders), set(spiders.values())
        for spider, image in zip(
                chain(*pattern.box_wires[i]), chain(*self.box_wires[j])):
            if spider not in extended and injective and image in used:
                return None
            if extended.setdefault(spider, image) != image:
                return None
            used.add(image)
        return extended

    def extend_boxes(
            self, pattern: Hypergraph, spiders: dict[int, int],
            boxes: dict[int, int], injective: bool = False
            ) -> Iterator[Match]:
        """
        Extend a homomorphism defined on some boxes of a pattern to all of
        them, one box at a time, then to its other spiders.

        Parameters:
            pattern : The hypergraph matched.
            spiders : The partial map on spiders, consistent with ``boxes``.
            boxes : The partial map on boxes.
            injective : Whether the map must be injective on spiders.
        """
        todo = [i for i in range(len(pattern.boxes)) if i not in boxes]
        if not todo:
            yield from self.extend_spiders(pattern, spiders, boxes, injective)
            return
        i, candidates = self.candidates(pattern, todo, spiders, boxes)
        for j in candidates:
            extended = self.extend_box(pattern, i, j, spiders, injective)
            if extended is not None:
                yield from self.extend_boxes(
                    pattern, extended, boxes | {i: j}, injective)

    def candidates(
            self, pattern: Hypergraph, todo: list[int],
            spiders: dict[int, int], boxes: dict[int, int]
            ) -> tuple[int, list[int]]:
        """
        The next box of a pattern to map and its candidate images: a box
        with a port on a spider already mapped and the boxes with the same
        port on its image, otherwise the first box left and all the boxes.

        Parameters:
            pattern : The hypergraph matched.
            todo : The boxes of the pattern not mapped yet.
            spiders : The partial map on spiders.
            boxes : The partial map on boxes.
        """
        anchored = (
            (i, side, position, spiders[spider])
            for i in todo
            for side, wires in enumerate(pattern.box_wires[i])
            for position, spider in enumerate(wires) if spider in spiders)
        i, side, position, image = next(anchored, (todo[0], 0, 0, None))
        candidates = range(len(self.boxes)) if image is None else (
            j for j, *port in self.incidence[image]
            if port == [side, position])
        used = set(boxes.values())
        return i, [j for j in candidates if j not in used]

    def extend_spiders(
            self, pattern: Hypergraph, spiders: dict[int, int],
            boxes: dict[int, int], injective: bool = False
            ) -> Iterator[Match]:
        """
        Extend a homomorphism defined on every box of a pattern to the
        spiders without box ports, sent to any spider of the same type, one
        at a time and to one not used yet if it must be injective.

        Parameters:
            pattern : The hypergraph matched.
            spiders : The map on the spiders with box ports.
            boxes : The map on boxes.
            injective : Whether the map must be injective on spiders.

        Example
        -------
        >>> from discopy.hypergraph import Ty, Hypergraph as H
        >>> X = Ty("X")
        >>> assert list(H.id(X @ X).extend_spiders(H.id(X), {}, {})) == [
        ...     ((0, ), ()), ((1, ), ())]
        """
        rest = [s for s in range(pattern.n_spiders) if s not in spiders]
        if not rest:
            yield (tuple(spiders[s] for s in range(pattern.n_spiders)),
                   tuple(boxes[i] for i in range(len(pattern.boxes))))
            return
        used = set(spiders.values()) if injective else set()
        for image, typ in enumerate(self.spider_types):
            if typ == pattern.spider_types[rest[0]] and image not in used:
                yield from self.extend_spiders(
                    pattern, spiders | {rest[0]: image}, boxes, injective)

    def glues(self, pattern: Hypergraph, match: Match) -> bool:
        """
        Whether a homomorphism satisfies the gluing conditions of
        double-pushout rewriting with interfaces, i.e. whether it has a
        pushout complement, see :cite:t:`BonchiEtAl22`, Proposition 3.17:

        - no identification: the spiders it merges are on the boundary of
          the pattern,
        - no dangling: the spiders it deletes, i.e. the images of the
          others, have no port outside the image, the boundary included,
        - and each spider it deletes has the phase of its preimage, while a
          spider on the boundary keeps what the pattern does not take.

        Example
        -------
        >>> from discopy.hypergraph import Ty, Box, Hypergraph as H
        >>> X = Ty("X")
        >>> f, g = (Box(name, X, X).to_hypergraph() for name in "fg")
        >>> graph = f >> H.copy(X) >> g @ X
        >>> match, = graph.homomorphisms(f >> g)
        >>> assert not graph.glues(f >> g, match)
        """
        spiders, boxes = match
        interface, matched = set(pattern.dom_wires + pattern.cod_wires), set(
            boxes)
        inner = [image for spider, image in enumerate(spiders)
                 if spider not in interface]
        preimages = Counter(spiders)
        merged = any(preimages[image] > 1 for image in inner)
        dephased = any(
            self.reduce_phase(phase) != self.phases[spiders[spider]]
            for spider, phase in enumerate(pattern.phases)
            if spider not in interface)
        dangling = any(
            self.ports[port].kind in ("input", "output")
            or self.ports[port].depth not in matched
            for image in inner for port in set.union(
                *self.spider_wires[image]))
        return not merged and not dangling and not dephased

    def is_convex(self, match: Match, bounded: bool = True) -> bool:
        """
        Whether a match is convex, i.e. injective and such that no directed
        path leaves its image and comes back to it, see
        :cite:t:`BonchiEtAl22b`, Definition 25.

        Coming back to the image means writing into one of its spiders, so
        when the host has :attr:`ranks` the walk stops at the last box that
        does: no box of a larger rank can reach one. Without them, or when
        not ``bounded``, every box downstream of the image is walked, which
        is the slow check of the fast one.

        Parameters:
            match : The spiders and the boxes of the image.
            bounded : Whether to stop the walk at the last box writing into
                the image.

        Example
        -------
        >>> from discopy.symmetric import Ty, Box
        >>> X = Ty("X")
        >>> f, g = Box("f", X, X), Box("g", X, X)
        >>> graph = (f >> g >> f).to_hypergraph()
        >>> assert graph.is_convex(((0, 1), (0, )))
        >>> assert not graph.is_convex(((0, 1, 2, 3), (0, 2)))
        >>> assert not graph.is_convex(((0, 1, 2, 3), (0, 2)), bounded=False)
        """
        spiders, boxes = match
        if len(set(spiders)) < len(spiders) or len(set(boxes)) < len(boxes):
            return False
        image, inside = set(spiders), set(boxes)
        ranks = self.ranks if bounded else None
        if ranks is None:
            ranks, last = range(len(self.boxes)), len(self.boxes)
        else:
            last = max((ranks[box] for spider in image
                        for box, side, _ in self.incidence[spider]
                        if side == 1), default=None)
            if last is None:
                return True
        outside = [box for spider in image
                   for box, side, _ in self.incidence[spider]
                   if side == 0 and box not in inside and ranks[box] <= last]
        seen = set()
        while outside:
            box = outside.pop()
            if box in seen:
                continue
            seen.add(box)
            if image & set(self.box_wires[box][1]):
                return False
            outside += [next_box for spider in self.box_wires[box][1]
                        for next_box, side, _ in self.incidence[spider]
                        if side == 0 and next_box not in inside
                        and ranks[next_box] <= last]
        return True

    def assert_isrewritable(self) -> None:
        """
        Raise ``AxiomError`` unless double-pushout rewriting is sound for
        the hypergraph: over a hypergraph category, where it is complete
        modulo the Frobenius axioms, see :cite:t:`BonchiEtAl22`, Theorem 4.9,
        and over a symmetric category when it is monogamous and acyclic,
        where convex rewriting is complete modulo the axioms of symmetric
        monoidal categories, see :cite:t:`BonchiEtAl22b`, Theorem 27.

        The symmetric diagrams of DisCoPy are traced: convex rewriting is
        sound for them but not complete, it misses the rewrites that need a
        trace, e.g. :cite:t:`BonchiEtAl22b`, Example 4.2.

        A compact category rewrites any bijective hypergraph, with matches
        that need not be convex: a subgraph bends into a subdiagram with cups
        and caps, as the interaction nets of :mod:`~discopy.interaction` do.

        Example
        -------
        >>> from discopy.copydiscard import Ty, Hypergraph as H
        >>> H.copy(Ty("X")).assert_isrewritable()
        Traceback (most recent call last):
        ...
        discopy.utils.AxiomError: ... is not rewritable: ...
        >>> from discopy.compact import Ty, Hypergraph as H
        >>> H.caps(Ty("X"), Ty("X").r).assert_isrewritable()
        """
        if issubclass(self.category, HypergraphCategory) or issubclass(
                self.category, CompactCategory) and self.is_bijective:
            return
        if not issubclass(self.category, SymmetricCategory)\
                or not self.is_monogamous or not self.is_acyclic:
            raise AxiomError(messages.NOT_REWRITABLE.format(repr(self)))

    def match(self, pattern: Hypergraph) -> Iterator[Match]:
        """
        The matches of a pattern, i.e. the :meth:`homomorphisms` that have a
        pushout complement, see :meth:`glues`, and that are convex over a
        symmetric category that is neither a hypergraph category nor a
        compact one, see :meth:`is_convex`.

        Parameters:
            pattern : The hypergraph to match, e.g. the left of a rule.

        Example
        -------
        The two boxes ``f`` match the pattern ``f @ f`` in a hypergraph
        category, but not convexly in a symmetric one, as ``g`` sits between.

        >>> from discopy import hypergraph, symmetric
        >>> for module in (hypergraph, symmetric):
        ...     x = module.Ty("X")
        ...     f, g = module.Box("f", x, x), module.Box("g", x, x)
        ...     graph = (f >> g >> f).to_hypergraph()
        ...     print(list(graph.match((f @ f).to_hypergraph())))
        [((0, 2, 1, 3), (0, 2)), ((2, 0, 3, 1), (2, 0))]
        []
        """
        self.assert_isrewritable()
        pattern.assert_isrewritable()
        injective = not issubclass(self.category, HypergraphCategory)
        convex = injective and not issubclass(self.category, CompactCategory)
        for match in self.homomorphisms(pattern, injective=injective):
            if self.glues(pattern, match) and (
                    not convex or self.is_convex(match)):
                yield match

    def complements(
            self, pattern: "Hypergraph", match: Match
    ) -> Iterator["Hypergraph"]:
        """
        The pushout complements of a match, i.e. the contexts
        ``pattern.cod @ self.dom -> pattern.dom @ self.cod`` that give
        ``self`` back once the pattern is plugged in, see :meth:`plug`.

        The boxes of a context are those of ``self`` outside the match, its
        spiders those outside the image, and for each spider in the image of
        the boundary, a partition of the ports glued there: the ports of the
        boundary of the pattern, each block holding at least one and the
        pattern being connected through them, and the ports outside the
        match, in any block, see :cite:t:`BonchiEtAl22`, Section 4.5.

        Over a symmetric category that is not a hypergraph category, the
        only complement is the boundary complement, i.e. the monogamous one,
        see :cite:t:`BonchiEtAl22b`, Definition 23.

        Parameters:
            pattern : The hypergraph matched, e.g. the left of a rule.
            match : A match of the pattern, see :meth:`match`.

        Example
        -------
        The identity wire has five pushout complements in this graph, one
        for each way to split the spider between ``f`` and ``g`` below.

        >>> from discopy.hypergraph import Ty, Box, Hypergraph as H
        >>> X = Ty("X")
        >>> f, g = (Box(name, X, X).to_hypergraph() for name in "fg")
        >>> graph = H.copy(X) >> (f >> g) @ (f >> g)
        >>> match = ((3, ), ())
        >>> contexts = list(graph.complements(H.id(X), match))
        >>> assert len(contexts) == 5
        >>> assert all(context.plug(H.id(X)) == graph for context in contexts)
        """
        if not self.glues(pattern, match):
            return
        kept = [j for j in range(len(self.boxes)) if j not in match[1]]
        boxes = tuple(self.boxes[j] for j in kept)
        ports, splits = self.context_ports(pattern, match)
        flat_wires = [x if kind == "leg" else None for kind, x, _ in ports]
        outside = {spider: typ for spider, typ in enumerate(self.spider_types)
                   if spider not in set(match[0])}
        phases = add_phases(chain(enumerate(self.phases), (
            (match[0][spider], -pattern.phases[spider])
            for spider in set(pattern.dom_wires + pattern.cod_wires))))
        producers = None if issubclass(self.category, HypergraphCategory)\
            else {port for port, (*_, producer) in enumerate(ports)
                  if producer}
        dom = pattern.cod @ self.dom
        for labels in self.split(
                splits, producers):
            for port, label in labels.items():
                flat_wires[port] = label
            yield type(self)(
                dom, pattern.dom @ self.cod, boxes,
                self.rebracket(flat_wires, boxes, dom),
                outside | {label: self.spider_types[label[0]]
                           for label in labels.values()},
                tuple(self.offsets[j] for j in kept),
                phases | {label: phases.get(label[0], 0)
                          for label in labels.values() if label[1] == 0})

    def context_ports(self, pattern: Hypergraph, match: Match
                      ) -> tuple[list[tuple], list[tuple]]:
        """
        The ports of the contexts of a match, see :meth:`complements`: those
        of the boundary of the pattern, called holes, and the others, called
        legs, each with whether it produces, i.e. reads its spider from the
        left, in the order of the wires of a context. Also, for each spider
        in the image, the holes and the legs glued to it and the spider of
        the pattern of each hole, as :meth:`split` takes them.
        """
        spiders, boxes = match
        interface = pattern.dom_wires + pattern.cod_wires
        n_dom = len(pattern.dom)
        ports = [("hole", k, True) for k in range(n_dom, len(interface))]
        ports += [("leg", spider, True) for spider in self.dom_wires]
        ports += [
            ("leg", spider, side == 1)
            for j, wires in enumerate(self.box_wires) if j not in boxes
            for side, spiders_ in enumerate(wires) for spider in spiders_]
        ports += [("hole", k, False) for k in range(n_dom)]
        ports += [("leg", spider, False) for spider in self.cod_wires]
        image, fibres = set(spiders), {}
        for port, (kind, x, _) in enumerate(ports):
            spider = spiders[interface[x]] if kind == "hole" else x
            if spider in image:
                fibres.setdefault(spider, ([], []))[kind == "leg"].append(
                    port)
        return ports, [
            (spider, fibre, legs, [interface[ports[k][1]] for k in fibre])
            for spider, (fibre, legs) in fibres.items()]

    def split(self, splits: list[tuple], producers: set[int] | None = None
              ) -> Iterator[dict[int, tuple[int, int]]]:
        """
        The labels of the ports for each choice of a split of each spider,
        see :meth:`partitions`, one fibre at a time so that the first comes
        before the others are built.
        """
        if not splits:
            yield {}
            return
        (spider, fibre, legs, sources), rest = splits[0], splits[1:]
        for labels in self.partitions(spider, fibre, legs, sources, producers):
            for others in self.split(rest, producers):
                yield labels | others

    @staticmethod
    def partitions(
            spider: int, fibre: list[int], legs: list[int],
            sources: list[int], producers: set[int] | None = None
            ) -> Iterator[dict[int, tuple[int, int]]]:
        """
        The ways to split a spider in the image of the boundary of a
        pattern, i.e. the partitions of the ports of the boundary glued there
        that connect their ``sources`` in the pattern, with each other port
        in any block, as labels ``(spider, block)`` for each port.

        Parameters:
            spider : The spider to split.
            fibre : The ports of the boundary of the pattern glued there.
            legs : The other ports glued there.
            sources : The spider of the pattern for each port in ``fibre``.
            producers : The ports that produce, if given then only the
                monogamous splits, each block with one producer and one
                consumer, see :cite:t:`BonchiEtAl22b`, Definition 23.

        Example
        -------
        >>> from discopy.cospan.hypergraph import Hypergraph
        >>> for labels in Hypergraph.partitions(0, [0, 1], [2], [0, 0]):
        ...     print(sorted(labels.values()))
        [(0, 0), (0, 0), (0, 1)]
        [(0, 0), (0, 1), (0, 1)]
        [(0, 0), (0, 0), (0, 0)]
        """
        for blocks in set_partitions(list(range(len(fibre)))):
            components = []
            for block in blocks:
                component = {sources[k] for k in block}
                for other in [c for c in components if c & component]:
                    components.remove(other)
                    component |= other
                components.append(component)
            if len(components) > 1:
                continue
            labels = {fibre[k]: (spider, i)
                      for i, block in enumerate(blocks) for k in block}
            for choice in product(range(len(blocks)), repeat=len(legs)):
                split = labels | {
                    leg: (spider, i) for leg, i in zip(legs, choice)}
                count = Counter((label, port in producers)
                                for port, label in split.items()
                                ) if producers is not None else None
                if count is None or all(
                        count[label, True] == count[label, False] == 1
                        for label in split.values()):
                    yield split

    def plug(self, hole: Hypergraph) -> Hypergraph:
        """
        Plug a hole into a context, i.e. the pushout that glues the boundary
        of the hole ``dom -> cod`` to the start of the boundary of the
        context ``cod @ x -> dom @ y``, giving a hypergraph ``x -> y``.

        This is the hole then the context, glued along the boundary of the
        hole, see :meth:`glue`, as the pushout of a composition is the
        composition of pushouts.

        Parameters:
            hole : The hypergraph to plug in.

        Example
        -------
        >>> from discopy.hypergraph import Ty, Box, Hypergraph as H
        >>> X, Y, Z = map(Ty, "XYZ")
        >>> f = Box("f", X, Y).to_hypergraph()
        >>> context = Box("g", Y @ Z, X @ Z).to_hypergraph()
        >>> assert context.plug(f)\\
        ...     == (f @ Z >> context).glue(left=True)
        """
        n_dom, n_cod = len(hole.dom), len(hole.cod)
        if self.dom[:n_cod] != hole.cod or self.cod[:n_dom] != hole.dom:
            raise AxiomError(messages.NOT_A_HOLE.format(hole, self))
        result = (hole @ self.dom[n_cod:] >> self).glue(n_dom, left=True)
        return result.topological_order() if result.is_acyclic else result

    def rewrite(self, *rules: Rule) -> Iterator[Hypergraph]:
        """
        The rewrites of a hypergraph in one step, i.e. for each rule
        ``left, right``, each :meth:`match` of ``left`` and each of its
        :meth:`complements`, the hypergraph with ``right`` plugged in.

        This is sound and complete for rewriting modulo the axioms of
        hypergraph categories, see :cite:t:`BonchiEtAl22`, Theorem 4.9, and
        convex rewriting modulo those of symmetric monoidal categories, see
        :cite:t:`BonchiEtAl22b`, Theorem 27, and :meth:`assert_isrewritable`.

        Parameters:
            rules : The rules, each a pair of parallel hypergraphs.

        Example
        -------
        >>> from discopy.hypergraph import Ty, Box, Hypergraph as H
        >>> X = Ty("X")
        >>> f, g = (Box(name, X, X).to_hypergraph() for name in "fg")
        >>> rewrites = list((f >> g >> f).rewrite((f >> g, g >> f)))
        >>> assert rewrites == [g >> f >> f]
        """
        for left, right in rules:
            if not left.is_parallel(right):
                raise AxiomError(messages.NOT_PARALLEL.format(left, right))
            right.assert_isrewritable()
            for match in self.match(left):
                for context in self.complements(left, match):
                    yield context.plug(right)

    def normalize(self, *rules: Rule) -> Iterator[Hypergraph]:
        """
        Rewrite with the first of the :meth:`rewrite` steps until there are
        none, yielding each step: it terminates if the rules do.

        Parameters:
            rules : The rules, each a pair of parallel hypergraphs.

        Example
        -------
        The interaction combinators of :cite:t:`Lafont97` are boxes with a
        principal port as domain, rewritten when two principal ports meet.
        A net is a bijective hypergraph and its rules are left-linear, so
        each match has one context. This net reduces to a wiring in five
        steps, Lafont's Fig. 11.

        >>> from discopy.hypergraph import Ty, Box, Hypergraph as H
        >>> X = Ty("X")
        >>> gamma, delta = (
        ...     Box(name, X, X @ X).to_hypergraph() for name in "γδ")
        >>> rules = [
        ...     (gamma.transpose() >> gamma, H.id(X @ X)),
        ...     (delta.transpose() >> delta, H.swap(X, X)),
        ...     (gamma.transpose() >> delta, delta @ delta
        ...      >> X @ H.swap(X, X) @ X
        ...      >> gamma.transpose() @ gamma.transpose())]
        >>> net = H.caps(X, X) >> delta @ delta >> X @ H.cups(X, X) @ X\\
        ...     >> gamma.transpose() >> delta >> gamma @ gamma
        >>> steps = list(net.normalize(*rules))
        >>> assert len(steps) == 5 and all(s.is_bijective for s in steps)
        >>> assert steps[-1] == H.caps(X, X) @ H.caps(X, X)
        """
        graph = next(self.rewrite(*rules), None)
        while graph is not None:
            yield graph
            graph = next(graph.rewrite(*rules), None)

    def normal_form(self, *rules: Rule) -> Hypergraph:
        """
        The last step of :meth:`normalize`, i.e. a hypergraph to which no
        rule applies.

        Parameters:
            rules : The rules, each a pair of parallel hypergraphs.

        Example
        -------
        >>> from discopy.hypergraph import Ty, Box
        >>> X = Ty("X")
        >>> f, g = (Box(name, X, X).to_hypergraph() for name in "fg")
        >>> assert (f >> g >> f >> g).normal_form((g >> f, f >> g))\\
        ...     == f >> f >> g >> g
        """
        result = self
        for result in self.normalize(*rules):
            pass
        return result

    def __getitem__(self, key):
        if key == slice(None, None, -1):
            return self.dagger()
        raise NotImplementedError

    @classmethod
    def box_setoid(cls, box: Any) -> Any:
        """
        What :meth:`__eq__`, :meth:`__hash__`, :meth:`homomorphisms` and
        :class:`Rewriter` compare a box by: the box itself, unless it carries
        diagrams (as ``args`` or other diagram-valued attributes, e.g. a
        bubble, curry or feedback loop), in which case its own :meth:`setoid`
        with each sub-diagram read as a hypergraph, recursively. When the box
        has no ``name`` in its :code:`serialised_attrs` and its :meth:`setoid`
        includes its synthesized ``name``, that component is replaced by its
        serialised attributes so hypergraph-equal sub-diagrams compare equal.

        Parameters:
            box : The box to compare, or ``None``.

        Example
        -------
        >>> from discopy.closed.copydiscard import Ty, Box, Curry
        >>> X, Y = map(Ty, "XY")
        >>> f, g = Box("f", X, X), Box("g", Y, Y)
        >>> left, right = Curry(f @ g, 1), Curry(X @ g >> f @ Y, 1)
        >>> assert left != right
        >>> assert left.to_hypergraph() == right.to_hypergraph()
        >>> graph = left.to_hypergraph()
        >>> assert graph.box_setoid(left) == graph.box_setoid(right)
        """
        if box is None or not hasattr(box, "__dict__"):
            return box
        from discopy.monoidal import Diagram

        def convert(diagram: Diagram) -> _DiagramKey:
            try:
                return _DiagramKey(cls.from_diagram(diagram))
            except AxiomError:
                return _DiagramKey(diagram)

        diagrams: dict[str, Any] = {}
        for attr, value in vars(box).items():
            if attr.startswith("_") or attr in ("data", "inside"):
                continue
            if isinstance(value, Diagram):
                diagrams[attr] = convert(value)
            elif isinstance(value, tuple) and value and all(
                    isinstance(item, Diagram) for item in value):
                diagrams[attr] = tuple(map(convert, value))
        if not diagrams:
            return box
        stub = copy(box)
        for attr, value in diagrams.items():
            setattr(stub, attr, value)
        attrs = tuple(
            attr.lstrip("*")
            for attr in getattr(box, "serialised_attrs", ()) if attr != "*")
        derived_name = "name" not in attrs and "name" in vars(stub)
        if derived_name:
            stub.name = _DERIVED_NAME
        result = stub.setoid()
        if derived_name and isinstance(result, tuple) and any(
                item is _DERIVED_NAME for item in result):
            key = tuple(
                diagrams[attr] if attr in diagrams else getattr(box, attr)
                for attr in attrs)
            result = tuple(
                key if item is _DERIVED_NAME else item for item in result)
        return result

    def __eq__(self, other: Any):
        if not isinstance(other, Hypergraph):
            return False
        if not self.is_parallel(other):
            return False
        if (self.boxes, self.wires, self.spider_types, self.phases) == (
                other.boxes, other.wires, other.spider_types, other.phases):
            return True
        self_ok, other_ok = self.is_fast_eligible, other.is_fast_eligible
        if self_ok != other_ok:
            return False
        if self_ok:
            self_form = self.boundary_rooted_canonical()
            other_form = other.boundary_rooted_canonical()
            if self_form is not None and other_form is not None:
                return tuple(map(self.box_setoid, self_form.boxes))\
                    == tuple(map(self.box_setoid, other_form.boxes))\
                    and self_form.wires == other_form.wires\
                    and self_form.phases == other_form.phases
        graphs = self.to_graph(), other.to_graph()
        for graph in graphs:
            for _, data in graph.nodes(data=True):
                data["box"] = self.box_setoid(data["box"])
            # Isomorphisms fix the first input (or output for a state).
            # Its distances distinguish otherwise identical legs for VF2.
            if self.dom or self.cod:
                kind = "input" if self.dom else "output"
                root = next(v for v in graph if v.kind == kind and v.i == 0)
                distances = single_source_shortest_path_length(
                    graph.to_undirected(as_view=True), root)
                set_node_attributes(graph, distances, "distance")
            # VF2 tries candidates in the order of a set, hence of the hash
            # seed, and can backtrack for ever over identical boxes: label
            # each node by its neighbourhood, which an isomorphism keeps.
            set_node_attributes(graph, {node: repr((
                sorted(data), data.get("i"), data.get("j"),
                data.get("distance")))
                for node, data in graph.nodes(data=True)}, "label")
            set_node_attributes(graph, weisfeiler_lehman_subgraph_hashes(
                graph.to_undirected(as_view=True), node_attr="label"), "label")
        return is_isomorphic(*graphs, lambda x, y: x == y)

    def __hash__(self):
        if self.is_fast_eligible:
            return hash((
                self.dom, self.cod, len(self.boxes), self.n_spiders,
                tuple(sorted(hash(self.box_setoid(box))
                             for box in self.boxes)),
                tuple(sorted(map(repr, self.spider_types))),
                frozenset(Counter(self.phases).items())))
        graph = self.to_graph()
        for _, data in graph.nodes(data=True):
            key = self.box_setoid(data["box"])
            data["box"] = hash(key) if key is not data["box"]\
                else ascii(str(key))
        return hash((self.dom, self.cod, weisfeiler_lehman_graph_hash(
            graph, node_attr="box"),
            tuple(sorted(map(repr, self.spider_types))),
            frozenset(Counter(self.phases).items())))

    def box_dependencies(self):
        """
        Box-level dependency graph induced by the wiring, used to detect
        cycles and to compute a canonical box order in linear time, as an
        alternative to building the full port-level :meth:`causal_graph`.

        Returns a producer and a consumer box index for each spider
        (``-1`` for the global boundary), a mapping from each spider to its
        position in :attr:`dom_wires` and the resulting dependents/indegree
        lists for the boxes.
        """
        producer, consumer = [-1] * self.n_spiders, [-1] * self.n_spiders
        for i, (box_dom, box_cod) in enumerate(self.box_wires):
            for spider in box_dom:
                consumer[spider] = i
            for spider in box_cod:
                producer[spider] = i
        dom_port = {spider: i for i, spider in enumerate(self.dom_wires)}
        dependents = [[] for _ in self.boxes]
        indegree = [0] * len(self.boxes)
        for i, (box_dom, _) in enumerate(self.box_wires):
            for spider in box_dom:
                j = producer[spider]
                if j != -1:
                    dependents[j].append(i)
                    indegree[i] += 1
        return producer, consumer, dom_port, dependents, indegree

    @cached_property
    def is_boundary_connected(self) -> bool:
        """
        Checks boundary-connectedness, i.e. whether the graph with boxes as
        edges and spiders as vertices is connected, after adding one extra
        boundary node joined to every spider in :attr:`dom_wires` and
        :attr:`cod_wires`. The boundary node is always added, even when the
        boundary is empty, so that e.g. a closed diagram with a non-trivial
        interior (such as a trace of a tensor, or a scalar spider) is *not*
        boundary-connected: the boundary node then has no edges and is its
        own isolated component.

        Note this has nothing to do with acyclicity: there are acyclic
        diagrams that are not boundary-connected, e.g. a tensor of two
        scalar boxes, and there are boundary-connected diagrams that are
        cyclic, e.g. the trace of an endomorphism.

        Examples
        --------
        >>> from discopy.hypergraph import Ty, Box, Hypergraph as H
        >>> X, Y, Z = map(Ty, "XYZ")
        >>> f = Box("f", X, X).to_hypergraph()
        >>> assert f.is_boundary_connected

        >>> # The trace of an endomorphism with a non-empty boundary is
        >>> # boundary-connected even though it is cyclic.
        >>> g = Box("g", X @ Z, Y @ Z).to_hypergraph()
        >>> assert g.trace().is_boundary_connected

        >>> # Tracing away the whole domain leaves an empty, closed loop.
        >>> assert not f.trace().is_boundary_connected

        >>> scalar = Box("s", Ty(), Ty()).to_hypergraph()
        >>> assert not (scalar @ scalar).is_boundary_connected
        >>> assert not H.spiders(0, 0, X).is_boundary_connected

        >>> assert H.id(Ty()).is_boundary_connected
        """
        # pylint: disable-next=import-outside-toplevel  # egraph imports us
        from discopy.egraph import partition
        boundary = self.n_spiders + len(self.boxes)
        edges = [
            (self.n_spiders + i, spider)
            for i, (box_dom, box_cod) in enumerate(self.box_wires)
            for spider in box_dom + box_cod] + [
                (boundary, spider)
                for spider in self.dom_wires + self.cod_wires]
        return len(set(partition(boundary + 1, edges))) == 1

    @cached_property
    def is_fast_eligible(self) -> bool:
        """
        Whether :meth:`__eq__` and :meth:`__hash__` can use the linear-time
        boundary-rooted canonical form instead of graph isomorphism, which
        is not when a box has locations: the canonical form does not see the
        edges of :meth:`to_graph` that keep their order.
        """
        return self.is_monogamous and self.is_boundary_connected and not any(
            getattr(box, "locations", None) for box in self.boxes)

    def boundary_rooted_canonical(self) -> "Hypergraph | None":
        """
        Canonical form of a monogamous, boundary-connected hypergraph, used
        to compare such diagrams in linear time instead of checking for
        graph isomorphism. Computed by a deterministic breadth-first
        traversal rooted at the boundary, assigning each spider and box a
        canonical rank the first time it is reached; this tolerates cycles
        natively, unlike a topological sort. Two hypergraphs are then equal
        iff their canonical forms have equal ``boxes`` and ``wires``
        (compared as plain attributes, not with ``==``, to avoid recursing
        back into :meth:`__eq__`).

        Returns ``None`` if the traversal could not certify a complete
        canonical order, e.g. because of a genuine symmetry between two
        independent parts of the diagram, in which case the caller should
        fall back to a slower method.
        """
        producer, consumer, _, _, _ = self.box_dependencies()
        canon: dict[int, int] = {}
        order: list[int] = []

        def see(spider):
            if spider not in canon:
                canon[spider] = len(order)
                order.append(spider)

        for spider in self.dom_wires:
            see(spider)
        for spider in self.cod_wires:
            see(spider)

        box_rank: list[Any] = [None] * len(self.boxes)
        next_rank = 0
        position = 0
        while position < len(order):
            spider = order[position]
            position += 1
            for box in (producer[spider], consumer[spider]):
                if box != -1 and box_rank[box] is None:
                    box_rank[box] = next_rank
                    next_rank += 1
                    box_dom, box_cod = self.box_wires[box]
                    for s in box_dom:
                        see(s)
                    for s in box_cod:
                        see(s)

        if next_rank != len(self.boxes):
            return None
        for spider in sorted(self.scalar_spiders, key=lambda s: (
                repr(self.spider_types[s]), repr(self.phases[s]))):
            see(spider)
        if len(order) != self.n_spiders:
            return None

        box_order = sorted(range(len(self.boxes)), key=box_rank.__getitem__)
        boxes = tuple(self.boxes[i] for i in box_order)
        wires = (
            tuple(canon[s] for s in self.dom_wires),
            tuple(
                (tuple(canon[s] for s in self.box_wires[i][0]),
                 tuple(canon[s] for s in self.box_wires[i][1]))
                for i in box_order),
            tuple(canon[s] for s in self.cod_wires))
        spider_types = tuple(self.spider_types[s] for s in order)
        phases = tuple(self.phases[s] for s in order)
        return type(self)(
            self.dom, self.cod, boxes, wires, spider_types, phases=phases,
            _scan=False)

    def __repr__(self):
        """
        The representation of a hypergraph names the category it is
        parameterised by, so that it evaluates back to it.

        >>> from discopy.copydiscard import Ty, Box, Diagram
        >>> graph = Box("f", Ty("X"), Ty("Y")).to_hypergraph()
        >>> from discopy import (
        ...     cospan, copydiscard, monoidal, feedback, cat)
        >>> assert eval(repr(graph)) == graph
        >>> assert type(eval(repr(graph))) is Hypergraph[Diagram]
        """
        spider_types = f", spider_types={self.spider_types!r}"\
            if self.scalar_spiders else ""
        offsets = f", offsets={self.offsets!r}" if any(
            offset is not None for offset in self.offsets) else ""
        phases = f", phases={self.phases!r}" if any(self.phases) else ""
        return factory_name(type(self))\
            + f"(dom={repr(self.dom)}, cod={repr(self.cod)}, " \
              f"boxes={repr(self.boxes)}, " \
              f"wires={repr(self.wires)}{spider_types}{offsets}{phases})"

    def to_tree(self) -> dict:
        """
        Serialise a hypergraph, with the name of its category.

        >>> from discopy.utils import dumps, loads
        >>> from discopy.hypergraph import Ty, Hypergraph as H
        >>> graph = H.spiders(1, 2, Ty("X")) >> H.cups(Ty("X"), Ty("X"))
        >>> assert loads(dumps(graph)) == graph
        """
        dom_wires, box_wires, cod_wires = self.wires
        return {
            "factory": factory_name(get_origin(type(self))),
            "category": factory_name(self.category),
            "dom": self.dom.to_tree(),
            "cod": self.cod.to_tree(),
            "boxes": [box.to_tree() for box in self.boxes],
            "wires": [list(dom_wires), [
                [list(inputs), list(outputs)]
                for inputs, outputs in box_wires], list(cod_wires)],
            "spider_types": [typ.to_tree() for typ in self.spider_types]
        } | ({"offsets": list(self.offsets)}
             if any(offset is not None for offset in self.offsets) else {}
             ) | ({"phases": list(self.phases)} if any(self.phases) else {})

    @classmethod
    def from_tree(cls, tree: dict) -> "Hypergraph":
        """ Decode a serialised hypergraph, see :meth:`to_tree`. """
        factory = cls[resolve_factory(tree["category"])]
        dom_wires, box_wires, cod_wires = tree["wires"]
        wires = (tuple(dom_wires), tuple(
            (tuple(inputs), tuple(outputs)) for inputs, outputs in box_wires
        ), tuple(cod_wires))
        return factory(
            from_tree(tree["dom"]), from_tree(tree["cod"]),
            tuple(map(from_tree, tree["boxes"])), wires,
            tuple(map(from_tree, tree["spider_types"])),
            tuple(tree["offsets"]) if "offsets" in tree else None,
            tree.get("phases"))

    def __str__(self):
        return str(self.to_diagram())

    def atoms(self) -> list:
        """ The generators the string of the diagram it decodes to names. """
        return self.to_diagram().atoms()

    @property
    def bijection(self):
        """
        Bijection between ports.

        Raises
        ------
            ValueError : If the hypergraph is not bijective.

        Examples
        --------
        >>> from discopy.hypergraph import Ty, Box, Hypergraph as H
        >>> X, Y = map(Ty, "XY")
        >>> f = Box("f", X, Y).to_hypergraph()
        >>> for i, port in enumerate(f.ports): print(i, port)
        0 Node('input', i=0, obj=hypergraph.Ty(hypergraph.Wire('X')))
        1 Node('dom', depth=0, i=0, obj=hypergraph.Ty(hypergraph.Wire('X')))
        2 Node('cod', depth=0, i=0, obj=hypergraph.Ty(hypergraph.Wire('Y')))
        3 Node('output', i=0, obj=hypergraph.Ty(hypergraph.Wire('Y')))
        >>> for i, j in enumerate(f.bijection): print(f"{i} -> {j}")
        0 -> 1
        1 -> 0
        2 -> 3
        3 -> 2
        """
        if not self.is_bijective:
            raise ValueError(messages.NOT_BIJECTIVE.format(
                factory_name(type(self))))
        result, flat_wires = {}, list(self.flat_wires)
        for i, spider in enumerate(flat_wires):
            if spider not in flat_wires[i + 1:]:
                continue
            j = flat_wires[i + 1:].index(spider) + i + 1
            result[i], result[j] = j, i
        return [result[i] for i in sorted(result)]

    def _hypergraph_to_canonical(self) -> tuple[int, ...]:
        """ Relabel hypergraph port order to canonical map port order. """
        result = list(range(len(self.dom)))
        start = len(self.dom)
        for box in self.boxes:
            result.extend(start + i for i in range(len(box.dom)))
            result.extend(
                start + len(box.dom) + len(box.cod) - i - 1
                for i in range(len(box.cod)))
            start += len(box.dom @ box.cod)
        result.extend(range(start, start + len(self.cod)))
        return tuple(result)

    @classmethod
    def from_map(cls, old) -> "Hypergraph":
        """
        Forget orientation and return the underlying bijective hypergraph
        given by the edge permutation. A map is a morphism of the compact
        closure of its category, so its cups, caps and cycles are no wiring of
        that category: the hypergraph skips :meth:`scan_level`.

        >>> from discopy.compact import Ty, Box, Map, Hypergraph
        >>> X, Y = map(Ty, "XY")
        >>> cmap = Box("f", X, Y).to_map()
        >>> Hypergraph.from_map(cmap).to_map() == cmap
        True
        """
        hypergraph_to_canonical = list(range(len(old.dom)))
        start = len(old.dom)
        for box in old.boxes:
            hypergraph_to_canonical.extend(
                start + i for i in range(len(box.dom)))
            hypergraph_to_canonical.extend(
                start + len(box.dom) + len(box.cod) - i - 1
                for i in range(len(box.cod)))
            start += len(box.dom @ box.cod)
        hypergraph_to_canonical.extend(range(start, start + len(old.cod)))
        hypergraph_to_canonical = tuple(hypergraph_to_canonical)
        canonical_to_hypergraph = Permutation(hypergraph_to_canonical).dagger()
        edges = old.edges.conjugate(canonical_to_hypergraph)
        spider_types, flat_wires = [], [None] * old.n_ports
        for i in range(old.n_ports):
            j = edges[i]
            if i > j:
                continue
            spider = len(spider_types)
            spider_types.append(old.ports[hypergraph_to_canonical[i]].obj)
            flat_wires[i] = flat_wires[j] = spider
        spider_types.extend(old.loops)
        wires = cls.rebracket(
            None,  # ty: ignore[invalid-argument-type]
            flat_wires, dom=old.dom, boxes=old.boxes)
        factory = cls[old.category]
        return factory(
            old.dom, old.cod, old.boxes, wires, tuple(spider_types),
            _scan=False)

    def to_map(self):
        """
        Build a combinatorial map, introducing spider boxes if needed.
        """
        if not self.is_bijective:
            return self.make_bijective().to_map()
        factory = combinatorial.Map[self.category]
        canonical = Permutation(self._hypergraph_to_canonical())
        edges = Permutation(self.bijection).conjugate(canonical)
        loops = tuple(self.spider_types[i] for i in self.scalar_spiders)
        return factory(
            self.dom, self.cod, self.boxes, edges, loops=loops)

    @property
    def is_bijective(self) -> bool:
        """
        Checks bijectivity, i.e. each spider is connected to two or zero ports
        and has no phase.
        In that case, the diagram actually lives in a compact-closed category,
        i.e. it can be drawn using only swaps, cups and caps.

        Examples
        --------
        >>> from discopy.hypergraph import Ty, Box, Hypergraph as H
        >>> X, Y = map(Ty, "XY")
        >>> f = Box("f", X, Y).to_hypergraph()
        >>> assert f.is_bijective and f.transpose().is_bijective
        >>> assert H.cups(X, X).is_bijective and H.caps(X, X).is_bijective
        >>> assert H.spiders(0, 0, X).is_bijective
        >>> assert not H.spiders(1, 2, X).is_bijective
        >>> from discopy.quantum.zx import Z
        >>> assert not Z(1, 1, .5).to_hypergraph().is_bijective
        """
        return not any(self.phases) and all(
            len(x | y) in [0, 2] for x, y in self.spider_wires)

    @property
    def is_monogamous(self) -> bool:
        """
        Checks monogamy, i.e. each spider that is not a scalar has exactly one
        input wire, from the domain or the output of a box, and exactly one
        output wire, to the input of a box or the codomain. Counting the wires
        on each side, it follows that::

            len(self.dom) + sum(len(box.cod) for box in self.boxes)
            == self.n_spiders - len(self.scalar_spiders)
            == sum(len(box.dom) for box in self.boxes) + len(self.cod)

        In that case, the diagram actually lives in a traced category.

        Examples
        --------
        >>> from discopy.hypergraph import Ty, Box, Hypergraph as H

        >>> X, Y = map(Ty, "XY")
        >>> f = Box("f", X, Y).to_hypergraph()

        >>> assert f.is_monogamous
        >>> assert (f >> f[::-1]).is_monogamous

        >>> g = Box("g", X, X @ Y).to_hypergraph()
        >>> inputs = len(g.dom) + sum(len(box.cod) for box in g.boxes)
        >>> outputs = sum(len(box.dom) for box in g.boxes) + len(g.cod)
        >>> assert g.is_monogamous and inputs == g.n_spiders == outputs

        >>> assert H.spiders(0, 0, X).is_monogamous

        >>> cycle = H.caps(X, X) >> X @ (f >> f[::-1]) >> H.cups(X, X)
        >>> assert cycle.is_monogamous

        >>> assert not f.transpose().is_monogamous
        >>> assert not H.cups(X, X).is_monogamous
        >>> assert not H.spiders(1, 2, X).is_monogamous
        >>> assert not H.spiders(2, 3, X).is_monogamous
        """
        for input_wires, output_wires in self.spider_wires:
            if len(input_wires) != len(output_wires):
                return False
            if len(input_wires) + len(output_wires) not in [0, 2]:
                return False
        return True

    @property
    def is_left_monogamous(self) -> bool:
        """
        Checks left monogamy, i.e. if each non-scalar spider is connected
        to exactly one input port.
        """
        return all(len(x) == 1 for x, y in self.spider_wires if x.union(y))

    @property
    def is_right_monogamous(self) -> bool:
        """
        Checks right monogamy, i.e. if each non-scalar spider is connected
        to exactly one output port.
        """
        return all(len(y) == 1 for x, y in self.spider_wires if x.union(y))

    @property
    def is_causal(self) -> bool:
        """
        Checks causality, i.e. if each non-scalar spider is connected to
        exactly one input port, there is no directed cycle, and wires point
        forward in the current port order. It is equivalent to:
        - is_left_monogamous
        - is_acyclic
        - is_topological_ordered

        If the diagram is causal then it lives in a symmetric monoidal
        category with a supply of commutative comonoids.

        If the diagram is causal and monogamous then it actually lives in
        a symmetric monoidal category, i.e. it can be drawn using only swaps.

        Examples
        --------
        >>> from discopy.hypergraph import Ty, Box, Hypergraph as H
        >>> X, Y, Z = map(Ty, "XYZ")
        >>> f = Box("f", X, Y).to_hypergraph()
        >>> assert f.is_causal
        >>> assert (f >> H.spiders(1, 0, Y)).is_causal
        >>> assert (H.spiders(1, 2, X) >> f @ f).is_causal

        >>> g = Box("g", Y, Z).to_hypergraph()
        >>> assert (f >> g).interchange(0, 1).is_acyclic
        >>> assert not (f >> g).interchange(0, 1).is_causal

        >>> cycle = H.caps(X, X) >> H.cups(X, X)
        >>> assert not cycle.is_acyclic
        >>> assert not cycle.is_causal
        >>> assert cycle.make_causal().is_causal

        >>> assert not H.cups(X, X).is_causal
        """
        return all(len(input_wires) == 1 and all(
            u < v for u in input_wires for v in output_wires)
            for input_wires, output_wires in self.spider_wires)

    @property
    def is_cocausal(self) -> bool:
        """
        Checks cocausality, the mirror of :attr:`is_causal`: each non-scalar
        spider is connected to exactly one output port, there is no directed
        cycle and wires point forward in the current port order.

        If the diagram is cocausal then it lives in a symmetric monoidal
        category with a supply of commutative monoids.

        Examples
        --------
        >>> from discopy.comarkov import Ty, Box, Hypergraph as H
        >>> X, Y = map(Ty, "XY")
        >>> f = Box("f", X, Y).to_hypergraph()
        >>> assert f.is_cocausal
        >>> assert (f @ f >> H.spiders(2, 1, Y)).is_cocausal
        >>> assert (H.spiders(0, 1, X) >> f).is_cocausal
        >>> assert not (f @ f >> H.spiders(2, 1, Y)).is_causal
        >>> from discopy import hypergraph
        >>> copy = hypergraph.Hypergraph.spiders(1, 2, hypergraph.Ty("X"))
        >>> assert copy.is_causal and not copy.is_cocausal
        """
        return all(len(output_wires) == 1 and all(
            u < v for u in input_wires for v in output_wires)
            for input_wires, output_wires in self.spider_wires)

    @property
    def is_acyclic(self) -> bool:
        """
        Checks that the causal graph has no directed cycle, with a plain
        Kahn's algorithm on the box-level dependency graph, avoiding the
        construction of a full networkx graph on ports.
        As an edge case, we also need to check that there are no scalar
        spiders, otherwise the causal graph has 0 nodes and is thus trivially
        acyclic.

        Examples
        --------
        >>> from discopy.hypergraph import Ty, Box, Cap, Cup, Hypergraph as H
        >>> X, Y, Z = map(Ty, "XYZ")
        >>> f = Box("f", X, X)
        >>> g = Box("f", X @ Z, Y @ Z)

        >>> # Simple case: cup and caps and trace form cycles
        >>> assert not (
        ...     Cap(X, X) >> X @ f >> Cup(X, X)
        ... ).to_hypergraph().is_acyclic
        >>> assert not g.trace().to_hypergraph().is_acyclic

        >>> # Breaking causality but not acyclicity:
        >>> f_snake = (
        ...     Cap(X, X) @ X >> X @ f @ X >> X @ Cup(X, X)
        ... ).to_hypergraph()
        >>> assert not f_snake.is_causal and f_snake.is_acyclic

        >>> # Edge case: cyclic hypergraph without boxes
        >>> assert not (Cap(X, X) >> Cup(X, X)).to_hypergraph().is_acyclic
        """
        if self.scalar_spiders:
            return False
        _, _, _, dependents, indegree = self.box_dependencies()
        indegree, seen = list(indegree), 0
        ready = [i for i, d in enumerate(indegree) if d == 0]
        while ready:
            i = ready.pop()
            seen += 1
            for j in dependents[i]:
                indegree[j] -= 1
                if indegree[j] == 0:
                    ready.append(j)
        return seen == len(self.boxes)

    @cached_property
    def is_topologically_ordered(self) -> bool:
        """
        Checks that causal wires point forward in the current port order,
        hence that a box of a larger index is never in the past of a smaller
        one: :meth:`is_convex` reads it on every match, through
        :attr:`ranks`.
        """
        return all(all(
            u < v for u in input_wires for v in output_wires)
            for input_wires, output_wires in self.spider_wires)

    @cached_property
    def ranks(self) -> Sequence | None:
        """
        The rank of each box in a topological order, read by
        :meth:`is_convex`: its index when the hypergraph
        :attr:`is_topologically_ordered`, ``None`` otherwise.

        Example
        -------
        >>> from discopy.symmetric import Ty, Box
        >>> X = Ty("X")
        >>> f, g = Box("f", X, X), Box("g", X, X)
        >>> assert list((f >> g).to_hypergraph().ranks) == [0, 1]
        """
        return range(len(self.boxes)) if self.is_topologically_ordered\
            else None

    def causal_graph(self) -> Graph:
        """
        Directed graph on ports induced by spiders and boxes.
        """
        graph = Graph()
        graph.add_nodes_from(range(len(self.ports)))
        for input_wires, output_wires in self.spider_wires:
            graph.add_edges_from(
                (source, target)
                for source in input_wires for target in output_wires)
        port = len(self.dom)
        for box in self.boxes:
            dom_ports = range(port, port + len(box.dom))
            cod_ports = range(
                port + len(box.dom),
                port + len(box.dom @ box.cod)
            )
            graph.add_edges_from(
                (source, target)
                for source in dom_ports for target in cod_ports)
            port += len(box.dom @ box.cod)
        return graph

    def topological_order(self) -> "Hypergraph":
        """
        Reorder boxes so that causal wires point forward in ``flat_wires``,
        keeping the order of the boxes on each location, see
        :meth:`to_graph`: when the two orders contradict each other, the
        hypergraph is returned as it is.

        Example
        -------
        >>> from discopy.tensor import Dim, Box, Diagram
        >>> X = Dim(2)
        >>> f, g = (Box(name, X, X, [1, 2, 3, 4], locations={"io"})
        ...         for name in "fg")
        >>> snake = (X @ Diagram.caps(X, X) >> X @ X @ g >> f @ X @ X
        ...     >> Diagram.cups(X, X) @ X).to_hypergraph()
        >>> assert snake.topological_order() is snake
        """
        graph = Graph()
        graph.add_nodes_from(range(len(self.boxes)))
        for input_wires, output_wires in self.spider_wires:
            if len(input_wires) != 1:
                continue
            input_port, = input_wires
            input_node = self.ports[input_port]
            input_box = getattr(input_node, "depth", None)\
                if input_node.kind == "cod" else None
            for output_port in output_wires:
                output_node = self.ports[output_port]
                output_box = getattr(output_node, "depth", None)\
                    if output_node.kind == "dom" else None
                if input_box is not None and output_box is not None\
                        and input_box != output_box:
                    graph.add_edge(input_box, output_box)
        last: dict[str, int] = {}
        for i, box in enumerate(self.boxes):
            for location in sorted(getattr(box, "locations", ())):
                if location in last:
                    graph.add_edge(last[location], i)
                last[location] = i
        try:
            order = tuple(topological_sort(graph))
        except NetworkXUnfeasible:
            return self
        if order == tuple(range(len(self.boxes))):
            return self
        boxes = tuple(self.boxes[i] for i in order)
        box_wires = tuple(self.box_wires[i] for i in order)
        offsets = tuple(self.offsets[i] for i in order)
        return type(self)(
            self.dom, self.cod, boxes, (self.dom_wires, box_wires,
                                        self.cod_wires),
            self.spider_types, offsets, self.phases)

    def __call__(self, *xs):
        """
        Evaluate a left-monogamous causal hypergraph by calling each box in
        order: seed the domain wires with ``xs``, feed each box the values
        on its domain wires -- copied or discarded as the wiring dictates --
        and return the values on the codomain wires, or that value itself
        when there is only one. The outputs of a box are read off its
        codomain the same way: one value when it has one wire, a tuple of
        them otherwise.

        Over a category with merges and no copies, i.e. a
        :class:`ComarkovCategory` that is not a :class:`MarkovCategory`
        such as :class:`~discopy.python.additive.Function`, the tensor is a
        disjoint union and the hypergraph is evaluated by
        :meth:`pass_token` instead.

        Parameters:
            xs : One value for each wire in :attr:`dom_wires`, or the
                value of a token and the domain wire it enters on, as
                :meth:`pass_token` reads them.

        Raises
        ------
            AxiomError :
                If the hypergraph is not left-monogamous or not causal, or
                not right-monogamous when it passes a token.
            ValueError :
                If there is not one value for each domain wire, or a box
                returns a different number of values than it has codomain
                wires.

        Example
        -------
        The hypergraph below copies its first input into both inputs of
        ``add`` and forwards it to its second output, so that
        ``f(x, y) = (y + x, x)`` -- copying and discarding for free:

        >>> from discopy.python import Function, Ty
        >>> add = Function(lambda x, y: x + y, (int, int), int)
        >>> f = Hypergraph[Function](
        ...     dom=Ty(int, int), cod=Ty(int, int), boxes=(add, ),
        ...     wires=((0, 1), (((1, 0), (2, )), ), (2, 0)))
        >>> assert f(2, 3) == (5, 2)
        """
        if issubclass(self.category, ComarkovCategory)\
                and not issubclass(self.category, MarkovCategory):
            return self.pass_token(*xs)
        if not self.is_left_monogamous:
            raise AxiomError(messages.NOT_LEFT_MONOGAMOUS.format(
                factory_name(type(self))))
        if not self.is_causal:
            raise AxiomError(messages.NOT_CAUSAL.format(
                factory_name(type(self))))
        if len(xs) != len(self.dom_wires):
            raise ValueError(messages.WRONG_NUMBER_OF_WIRES.format(
                len(self.dom_wires), self.dom, len(xs)))
        values = dict(zip(self.dom_wires, xs))
        for box, (box_dom, box_cod) in zip(self.boxes, self.box_wires):
            inputs = (values[spider] for spider in box_dom)
            result = box(*inputs)  # ty: ignore[call-non-callable]
            ys = tuplify(result, len(box_cod))
            if len(ys) != len(box_cod):
                raise ValueError(messages.WRONG_NUMBER_OF_WIRES.format(
                    len(box_cod), box.cod, len(ys)))
            values.update(zip(box_cod, ys))
        return untuplify(tuple(values[spider] for spider in self.cod_wires))

    def pass_token(self, obj, tag=0):
        """
        Evaluate a right-monogamous hypergraph by passing a token through it,
        i.e. as a token machine of the geometry of interaction: the token
        ``(obj, tag)`` enters on the domain wire ``tag``, each wire has one
        consumer which the token goes to next, and each box it reaches moves
        it from one of its domain wires to one of its codomain wires, until
        it leaves on a codomain wire. A wire may have any number of
        producers, i.e. the token may reach it from several places, and a
        directed cycle is a while loop, as in the trace of
        :class:`~discopy.python.additive.Function`.

        Parameters:
            obj : The value carried by the token.
            tag : The domain wire on which the token enters.

        Returns:
            The value of the token when it leaves, tagged with the codomain
            wire it leaves on unless there is only one.

        Raises
        ------
            AxiomError : If the hypergraph is not right-monogamous.

        Example
        -------
        The trace of a box, i.e. its second output wired back to its second
        input, is a while loop: here one step of the Collatz map.

        >>> from discopy.feedback.comarkov import Ty, Box
        >>> from discopy.python.additive import Function
        >>> X = Ty("X")
        >>> f = Box("f", X @ X, X @ X)
        >>> collatz_step = lambda n, tag: (n, 0) if n == 1 else (
        ...     3 * n + 1 if n % 2 else n // 2, 1)
        >>> step = Function(collatz_step, (int, int), (int, int))
        >>> F = Functor({X: int}, {f: step}, cod=Function)
        >>> collatz = F(f.trace().to_hypergraph())
        >>> assert collatz(27) == step.trace()(27) == 1

        The disjoint union of two boxes takes the branch the token enters:

        >>> g, h = Box("g", X, X), Box("h", X, X)
        >>> G = Functor({X: int}, {g: Function(lambda n: n + 1, int, int),
        ...                        h: Function(lambda n: 10 * n, int, int)},
        ...             cod=Function)
        >>> both = G((g @ h).to_hypergraph())
        >>> assert both(5, 0) == (6, 0) and both(5, 1) == (50, 1)
        """
        if not self.is_right_monogamous:
            raise AxiomError(messages.NOT_RIGHT_MONOGAMOUS.format(
                factory_name(type(self))))
        consumers = {
            spider: (i, port) for i, (box_dom, _) in enumerate(self.box_wires)
            for port, spider in enumerate(box_dom)}
        exits = {spider: j for j, spider in enumerate(self.cod_wires)}
        spider = self.dom_wires[tag]
        while spider not in exits:
            i, port = consumers[spider]
            box = self.boxes[i]
            result = box(obj, port)  # ty: ignore[call-non-callable]
            obj, port = (result, 0) if len(box.cod) == 1 else result
            spider = self.box_wires[i][1][port]
        return obj if len(self.cod_wires) == 1 else (obj, exits[spider])

    def insert_boxes(self, insertions, rewiring, spider_types, phases=None
                     ) -> "Hypergraph":
        """
        Introduce boxes into a hypergraph in one pass, i.e. scanning its
        wires and its types once however many boxes are inserted. This is
        what the ``make_*`` methods below use to introduce every spider, cup,
        cap or trace they need at once.

        Parameters:
            insertions : Triples of a depth, a box and the spiders on its
                ports, in the order they are inserted, each depth an index
                into the box list **as it stands when that box goes in**,
                which is the depth each ``make_*`` method computes as it
                scans.
            rewiring : The new spider for each port of self that moves.
            spider_types : The type of every spider of the result, each
                spider that stays keeping its key.
            phases : The phase of every spider of the result by key, by
                default the phase of each spider that stays.

        Example
        -------
        >>> from discopy.hypergraph import Ty, Box, Spider, Hypergraph as H
        >>> X = Ty("X")
        >>> f = Box("f", X, X).to_hypergraph()
        >>> g = f.insert_boxes([(1, Spider(1, 1, X), (1, 2))], {3: 2},
        ...                    f.spider_types + f.spider_types[:1])
        >>> assert g.boxes == (f.boxes[0], Spider(1, 1, X))
        >>> assert g.wires == ((0, ), (((0, ), (1, )), ((1, ), (2, ))), (2, ))
        """
        if not isinstance(spider_types, Mapping):
            spider_types = dict(enumerate(spider_types))
        if phases is None:
            phases = {s: phase for s, phase in enumerate(self.phases)
                      if phase and s in spider_types}
        flat = [rewiring.get(port, spider)
                for port, spider in enumerate(self.flat_wires)]
        boxes, offsets = list(self.boxes), list(self.offsets)
        for depth, box, legs in insertions:
            port = len(self.dom) + sum(
                len(b.dom) + len(b.cod) for b in boxes[:depth])
            boxes.insert(depth, box)
            offsets.insert(depth, None)
            flat[port:port] = legs
        return type(self)(
            self.dom, self.cod, tuple(boxes),
            self.rebracket(flat, boxes=boxes), spider_types, tuple(offsets),
            phases)

    def shift_depths(self, depths: list[int], depth: int) -> list[int]:
        """
        Where the boxes at ``depths`` sit once one is inserted at ``depth``,
        so that a scan can keep computing depths against the box list it is
        growing, see :meth:`insert_boxes`.
        """
        return [d + 1 if d >= depth else d for d in depths]

    def make_bijective(self) -> "Hypergraph":
        """
        Introduces spider boxes to make self bijective.

        The box of a spider is inserted right after its last producer, or
        at its first consumer when it has none, but after every state that
        carries an offset and never past its first consumer. So a state keeps
        the scan in which :meth:`~discopy.monoidal.Diagram.to_hypergraph`
        recorded its offset: it comes before every box of the diagram that
        became wiring, and the first consumer of a spider reads a wire out of
        one.

        Raise ``AxiomError`` when a spider has one leg or more than two and
        the category has no spiders, i.e. is neither a Markov nor a Comarkov
        category.

        Example
        -------
        >>> from discopy.hypergraph import Ty, Spider, Hypergraph as H

        >>> spider = H.spiders(3, 2, Ty("X")).make_bijective()
        >>> assert spider.boxes == (Spider(3, 2, Ty("X")), )
        >>> assert spider.wires == ((0, 1, 2), (((0, 1, 2), (3, 4)),), (3, 4))

        >>> copy = H.spiders(1, 2, Ty("X", "Y")).make_bijective()
        >>> assert copy.boxes == (Spider(1, 2, Ty("X")), Spider(1, 2, Ty("Y")))

        A phased spider gets a box of its own, whatever its number of legs:

        >>> from discopy.quantum.zx import Z
        >>> phased = Z(1, 1, .5).to_hypergraph().make_bijective()
        >>> print(*phased.boxes)
        Z(1, 1, 1/2)

        >>> unit = H.spiders(0, 1, Ty("X", "Y")).make_bijective()
        >>> assert unit.boxes == (Spider(0, 1, Ty("Y")), Spider(0, 1, Ty("X")))

        >>> from discopy.copydiscard import Ty, Box, Copy
        >>> X = Ty("X")
        >>> f, g, h = Box("f", Ty(), X), Box("g", Ty(), X), Box("h", X, X)
        >>> graph = (f @ g >> Copy(X) @ X >> h @ X @ X).to_hypergraph()
        >>> assert graph.make_bijective().boxes == (f, g, Copy(X), h)
        """
        spider_types = dict(enumerate(self.spider_types))
        states = [depth for depth, (box, offset)
                  in enumerate(zip(self.boxes, self.offsets))
                  if offset is not None and not box.dom]
        depths, n_boxes = list(range(len(self.boxes))), len(self.boxes)
        insertions, rewiring, fresh = [], {}, self.n_spiders
        for spider, (typ, phase, (input_wires, output_wires)) in reversed(
                list(enumerate(zip(
                    self.spider_types, self.phases, self.spider_wires)))):
            n_legs = len(input_wires) + len(output_wires)
            if n_legs in [0, 2] and not phase:
                continue
            if not issubclass(
                    self.category, (MarkovCategory, ComarkovCategory)):
                raise AxiomError(messages.NOT_FROBENIUS.format(
                    factory_name(self.category)))
            after_states = depths[states[-1]] + 1 if states else 0
            consumer = getattr(
                self.ports[min(output_wires)], "depth", None
            ) if output_wires else None
            first = n_boxes if consumer is None else depths[consumer]
            producer = getattr(
                self.ports[max(input_wires)], "depth", None
            ) if input_wires else None
            depth = max(first if not input_wires else 0 if producer is None
                        else depths[producer] + 1, min(after_states, first))
            port_key = lambda port: (
                getattr(self.ports[port], "i", port), port)
            ports = tuple(sorted(input_wires, key=port_key))\
                + tuple(sorted(output_wires, key=port_key))
            legs = tuple(range(fresh, fresh + n_legs))
            fresh += n_legs
            rewiring.update(zip(ports, legs))
            spider_types.update(dict.fromkeys(legs, typ))
            del spider_types[spider]
            insertions.append((depth, self.category.Spider(
                len(input_wires), len(output_wires), typ,
                *([phase] if phase else [])), legs))
            depths, n_boxes = self.shift_depths(depths, depth), n_boxes + 1
        if not insertions:
            assert self.is_bijective
            return self
        return self.insert_boxes(insertions, rewiring, spider_types)

    def leg_order(self, *legs: int) -> tuple[int, ...]:
        """
        The legs of a cup or a cap, i.e. ports of one spider that are all
        written to or all read from, in the order in which their readers sit
        in the scan of :meth:`to_diagram`, or their writers for a cup.

        An output or an input sits at its index, and the port of a box at its
        index in the box after where the box sits, i.e. where its leftmost
        output is read for a reader, where its leftmost input is written for
        a writer, following the wires that point forward. So legs compare as
        the outputs they reach, or the inputs that reach them, and by their
        order in the first box that reads or writes both. They stay in port
        order when this does not tell them apart, e.g. when a reader is an
        effect, and outside a symmetric category, where they were checked in
        port order and there is no swap to save.

        Parameters:
            legs : The indices of the ports, in :attr:`ports`.

        Example
        -------
        >>> from discopy.compact import Ty, Box, Cap
        >>> X = Ty("X")
        >>> graph = (Cap(X.r, X) >> X.r @ Box("g", X, X)).to_hypergraph()
        >>> [graph.ports[i].kind for i in graph.leg_order(0, 2)]
        ['output', 'dom']
        >>> print(graph.to_diagram())
        Cap(X.r, X) >> X.r @ g
        """
        if not issubclass(self.category, SymmetricCategory):
            return legs
        ports, wires = self.ports, self.spider_wires
        reads = ports[legs[0]].kind in ("dom", "output")
        keys, box_ports = {}, {}
        for port, node in enumerate(ports):
            if node.kind == ("output" if reads else "input"):
                keys[port] = (node.i, )
            elif node.kind in ("dom", "cod"):
                box_ports.setdefault(node.depth, ([], []))[
                    node.kind == "cod"].append(port)
        for depth in sorted(box_ports, reverse=reads):
            sides, legs_of_box = box_ports[depth][::-1] if reads\
                else box_ports[depth]
            found = [keys[end] for side in sides
                     for end in set.union(*wires[self.flat_wires[side]])
                     if end in keys]
            keys.update({port: min(found) + (ports[port].i, )
                         for port in legs_of_box if found})
        found = [keys.get(leg) for leg in legs]
        if None in found or len(set(found)) < len(found):
            return legs
        return tuple(leg for _, leg in sorted(zip(found, legs)))

    def make_monogamous(self) -> "Hypergraph":
        """
        Introduce :class:`Cup` and :class:`Cap` boxes to make self monogamous,
        their legs in the order of :meth:`leg_order`.

        Example
        -------
        >>> from discopy.hypergraph import Ty, Box, Cup, Cap, Spider
        >>> X = Ty("X")
        >>> h = Box("f", X, X).transpose().to_hypergraph().make_monogamous()
        >>> assert list(zip(h.boxes, h.box_wires)) == [
        ...     (Cap(X, X),      ((),     (1, 2))),
        ...     (Box("f", X, X), ((1,),   (3,)  )),
        ...     (Cup(X, X),      ((0, 3), ()    ))]
        """
        if not self.is_bijective:
            return self.make_bijective().make_monogamous()
        spider_types = dict(enumerate(self.spider_types))
        depths, n_boxes = list(range(len(self.boxes))), len(self.boxes)
        insertions, rewiring, fresh = [], {}, self.n_spiders
        for kinds, cups in [(("input", "cod"), True),
                            (("dom", "output"), False)]:
            for source, spider in enumerate(self.flat_wires):
                if self.ports[source].kind not in kinds\
                        or spider not in self.flat_wires[source + 1:]:
                    continue
                target = (
                    self.flat_wires[source + 1:].index(spider) + source + 1)
                if self.ports[target].kind not in kinds:
                    continue
                consumer = None if cups else getattr(
                    self.ports[source], "depth", None)
                depth = n_boxes if consumer is None else depths[consumer]
                factory = self.category.Cup if cups\
                    else self.category.Cap
                legs = self.leg_order(source, target)
                spiders = (fresh, fresh + 1)
                insertions.append((depth, factory(
                    *(self.ports[leg].obj for leg in legs)), spiders))
                rewiring.update(zip(legs, spiders))
                spider_types.update(
                    dict.fromkeys(spiders, spider_types[spider]))
                del spider_types[spider]
                depths, n_boxes = self.shift_depths(depths, depth), n_boxes + 1
                fresh += 2
        if not insertions:
            assert self.is_monogamous
            return self
        return self.insert_boxes(insertions, rewiring, spider_types)

    def make_left_monogamous(self) -> "Hypergraph":
        """
        Introduce spider boxes to make self left monogamous.

        Example
        -------
        >>> from discopy.hypergraph import Ty, Box, Hypergraph as H, Spider
        >>> h = H.spiders(2, 3, Ty("X")).make_left_monogamous()
        >>> assert h.boxes == (Spider(2, 1, Ty("X")), )
        >>> assert h.wires == ((0, 1), (((0, 1), (2,)),), (2, 2, 2))
        """
        spider_types = dict(enumerate(self.spider_types))
        depths = list(range(len(self.boxes)))
        insertions, rewiring, fresh = [], {}, self.n_spiders
        for spider, (typ, (input_wires, output_wires)) in enumerate(
                zip(self.spider_types, self.spider_wires)):
            if len(input_wires) == 1 or not (input_wires or output_wires):
                continue
            producer = getattr(
                self.ports[max(input_wires)], "depth", None
            ) if input_wires else None
            depth = 0 if producer is None else depths[producer] + 1
            legs = tuple(range(fresh, fresh + len(input_wires)))
            fresh += len(input_wires)
            rewiring.update(zip(sorted(input_wires), legs))
            spider_types.update(dict.fromkeys(legs, typ))
            insertions.append((depth, self.category.Spider(
                len(input_wires), 1, typ), legs + (spider, )))
            depths = self.shift_depths(depths, depth)
        if not insertions:
            assert self.is_left_monogamous
            return self
        return self.insert_boxes(insertions, rewiring, spider_types)

    def make_right_monogamous(self) -> "Hypergraph":
        """
        Introduce spider boxes to make self right monogamous, the mirror of
        :meth:`make_left_monogamous`.

        Example
        -------
        >>> from discopy.hypergraph import Ty, Box, Hypergraph as H, Spider
        >>> h = H.spiders(3, 2, Ty("X")).make_right_monogamous()
        >>> assert h.boxes == (Spider(1, 2, Ty("X")), )
        >>> assert h.wires == ((0, 0, 0), (((0,), (1, 2)),), (1, 2))
        """
        spider_types = dict(enumerate(self.spider_types))
        depths, n_boxes = list(range(len(self.boxes))), len(self.boxes)
        insertions, rewiring, fresh = [], {}, self.n_spiders
        for spider, (typ, (input_wires, output_wires)) in enumerate(
                zip(self.spider_types, self.spider_wires)):
            if len(output_wires) == 1 or not (input_wires or output_wires):
                continue
            consumer = getattr(
                self.ports[min(output_wires)], "depth", None
            ) if output_wires else None
            depth = n_boxes if consumer is None else depths[consumer]
            legs = tuple(range(fresh, fresh + len(output_wires)))
            fresh += len(output_wires)
            rewiring.update(zip(sorted(output_wires), legs))
            spider_types.update(dict.fromkeys(legs, typ))
            insertions.append((depth, self.category.Spider(
                1, len(output_wires), typ), (spider, ) + legs))
            depths, n_boxes = self.shift_depths(depths, depth), n_boxes + 1
        if not insertions:
            assert self.is_right_monogamous
            return self
        return self.insert_boxes(insertions, rewiring, spider_types)

    def make_causal(self) -> "Hypergraph":
        """
        Introduce trace boxes to make self causal. A spider that is not left
        monogamous is first given a merge, see :meth:`make_left_monogamous`,
        unless the category has cups and caps but no merges, i.e. it is a
        :class:`RigidCategory` but not a :class:`ComarkovCategory`: it is
        then bent with cups and caps, see :meth:`make_monogamous`.

        Example
        -------
        >>> from discopy.hypergraph import Ty, Box, Cup, Cap
        >>> X = Ty("X")
        >>> f = Box("f", X @ X, X @ X).to_hypergraph()
        >>> assert f.trace().make_causal().boxes\\
        ...     == (Cap(X, X), f.boxes[0], Cup(X, X))

        >>> from discopy.hypergraph import Hypergraph as H, Spider
        >>> assert H.spiders(2, 1, X).make_causal().boxes\\
        ...     == (Spider(2, 1, X),)

        >>> from discopy import compact
        >>> Y = compact.Ty("Y")
        >>> assert compact.Cup(Y, Y.r).to_hypergraph().make_causal().boxes\\
        ...     == (compact.Cup(Y, Y.r), )
        """
        if self.is_left_monogamous:
            return self.trace_backward_wires()
        if issubclass(self.category, RigidCategory)\
                and not issubclass(self.category, ComarkovCategory):
            return self.make_monogamous().make_causal()
        return self.make_left_monogamous().make_causal()

    def make_cocausal(self) -> "Hypergraph":
        """
        Introduce trace boxes to make self cocausal, the mirror of
        :meth:`make_causal`.

        Example
        -------
        >>> from discopy.feedback.comarkov import Ty, Box, Merge
        >>> X = Ty("X")
        >>> f = Box("f", X @ X, X @ X)
        >>> graph = (Merge(X) @ X >> f).trace().to_hypergraph()
        >>> assert not graph.is_cocausal and graph.make_cocausal().is_cocausal
        """
        if not self.is_right_monogamous:
            return self.make_right_monogamous().make_cocausal()
        return self.trace_backward_wires()

    def trace_backward_wires(self) -> "Hypergraph":
        """
        Introduce trace boxes for the scalar spiders and for the wires that
        point backward, from a port to an earlier one or around a cycle, so
        that every wire points forward: a left-monogamous hypergraph becomes
        causal and a right-monogamous one cocausal, since cutting a wire
        open keeps either.

        Cutting one wire can make another point forward, so the wires to cut
        are not known before the first cut: they are cut one at a time, by
        :meth:`cut_backward_wire`, until every wire points forward. The
        traces all apply to the result of the last cut, so they are counted
        and taken in one pass, see :meth:`explicit_trace`.
        """
        graph, cuts = self, 0
        while (cut := graph.cut_backward_wire()) is not None:
            graph, cuts = cut, cuts + 1
        return graph.explicit_trace(cuts)

    def cut_backward_wire(self) -> "Hypergraph | None":
        """
        Cut open one scalar spider, or one wire that points backward, into an
        extra input and output to be traced, or ``None`` when every wire
        already points forward, see :meth:`trace_backward_wires`.
        """
        for spider in self.scalar_spiders:
            typ = self.spider_types[spider]
            dom, cod = self.dom @ typ, self.cod @ typ
            wires = (self.dom_wires + (spider, ), self.box_wires,
                     self.cod_wires + (spider, ))
            return type(self)(
                dom, cod, self.boxes, wires, self.spider_types, self.offsets,
                self.phases, unchecked=(spider, ))
        if self.is_topologically_ordered:
            return None
        causal_graph = self.causal_graph()
        input_spider, input_wire, output_wire = next(
            (spider, u, v)
            for spider, (us, vs) in enumerate(self.spider_wires)
            for u in us for v in vs
            if v < u or has_path(causal_graph, v, u))
        typ, obj = self.spider_types[input_spider], self.ports[input_wire].obj
        dom, cod = self.dom @ obj, self.cod @ obj
        spider_types = self.spider_types + (typ, )
        output_spider = len(spider_types) - 1
        fwires = list(self.flat_wires)
        fwires[output_wire] = output_spider
        fwires = fwires[:len(self.dom)] + [output_spider]\
            + fwires[len(self.dom):] + [input_spider]
        wires = self.rebracket(fwires, dom=dom)
        return type(self)(
            dom, cod, self.boxes, wires, spider_types, self.offsets,
            self.phases, unchecked=(input_spider, output_spider))

    @property
    def is_generator(self):
        """ Whether the hypergraph is a single generator. """
        return len(self.boxes) == 1 and self == self.from_box(self.boxes[0])

    @property
    def generator(self):
        """ Return the `f` from `Hypergraph.from_box(f)` if `is_generator`. """
        return self.boxes[0] if self.is_generator else None

    @classmethod
    def strategy(  # pylint: disable=arguments-differ,too-many-arguments
            # a terminal strategy declares exactly its keyword-only bounds
            cls, *, types=None, dom=None, cod=None, min_leaves=None,
            max_leaves=4, acyclic=None, max_scalars=None):
        """
        Generate hypergraphs of :attr:`category` by drawing their wiring,
        then a box of the category for each box of the wiring.

        The wiring is sampled port by port, in the order of :attr:`ports`,
        under the constraint the category puts on the producers (inputs and
        box outputs) and the consumers (box inputs and outputs) of a spider,
        from the most structure to the least:

        * a hypergraph category takes any spider, see :meth:`draw_any`;
        * a Markov category spiders with one producer, which copy or discard
          it, see :meth:`draw_directed`;
        * a compact category spiders with two ports, of the same kind only
          with adjoint types, i.e. cups and caps, see :meth:`draw_bijective`;
        * a symmetric category spiders with one producer and one consumer,
          see :meth:`draw_directed`;
        * a category with no symmetry has no hypergraphs generated, since a
          planar diagram is not determined by its wiring.

        The box types are free, so a boundary the sampled wiring does not match
        is closed by one extra balancing box: ``dom`` and ``cod`` are always
        honoured, with no filtering. Every choice is an integer whose zero is
        the simplest option, a fresh spider or the first candidate, so that
        examples shrink to few boxes with few connections.

        Parameters:
            types : A strategy for the types of boxes and boundaries.
            dom : The domain, sampled from ``types`` if ``None``.
            cod : The codomain, sampled from ``types`` if ``None``.
            min_leaves : The minimum number of boxes.
            max_leaves : The maximum number of boxes, not counting the
                balancing box.
            acyclic : Whether every consumer comes after its producers. It
                always holds when the category is not traced, which has no
                cycle, and by default for two hypergraphs in three when it
                is, shrinking to acyclic. Only applies to the directed
                wirings.
            max_scalars : The maximum number of spiders with no port, by
                default one in a traced category unless ``acyclic``. A
                scalar is sampled for about one hypergraph in four.

        Example
        -------
        >>> from hypothesis import find
        >>> from discopy.copydiscard import Ty, Diagram
        >>> X = Ty("X")
        >>> H = Hypergraph[Diagram]
        >>> graph = find(H.strategy(dom=X @ X, cod=X), lambda g: g.boxes)
        >>> assert (graph.dom, graph.cod) == (X @ X, X)
        >>> assert graph.is_left_monogamous
        """
        from hypothesis import strategies as st

        category = cls.category
        if category is None or not issubclass(category, SymmetricCategory):
            raise NotImplementedError(
                f"No strategy implemented for {factory_name(cls)}.")
        is_traced = issubclass(category, TracedCategory)
        if max_scalars is None:
            max_scalars = 1 if is_traced and acyclic is not True else 0
        types = cls.ob.strategy() if types is None else types
        min_leaves = min_leaves or 0

        @st.composite
        def hypergraphs(draw):
            n_boxes = draw(
                st.integers(min_leaves, max(min_leaves, max_leaves)))
            # In a traced category, two hypergraphs in three are acyclic.
            is_acyclic = not is_traced or (
                draw(st.integers(0, 2)) < 2 if acyclic is None else acyclic)
            bounds = {"dom": dom, "cod": cod, "n_boxes": n_boxes}
            if issubclass(category, HypergraphCategory):
                wiring = cls.draw_any(draw, types, **bounds)
            elif issubclass(category, MarkovCategory):
                wiring = cls.draw_directed(
                    draw, types, monogamous=False, acyclic=is_acyclic,
                    **bounds)
            elif issubclass(category, RigidCategory):
                wiring = cls.draw_bijective(draw, types, **bounds)
            else:
                wiring = cls.draw_directed(
                    draw, types, monogamous=True, acyclic=is_acyclic,
                    **bounds)
            domain, codomain, box_types, wires, spider_types = wiring
            # A scalar is drawn one time in four, so as not to be in most.
            n_scalars = max(0, draw(st.integers(0, max_scalars + 2)) - 2)
            spider_types += [
                cls.draw_atom(
                    draw, types)  # ty: ignore[invalid-argument-type]
                for _ in range(n_scalars)]
            boxes = tuple(
                draw(category.Box.strategy(dom=x, cod=y))
                for x, y in box_types)
            return cls(domain, codomain, boxes, wires, spider_types)

        return hypergraphs()

    @staticmethod
    def draw_atom(draw: Callable, types: st.SearchStrategy[Ty]) -> Ty:
        """ Draw an atomic type from a non-empty one. """
        from hypothesis import strategies as st

        typ = draw(types.filter(len))
        i = draw(st.integers(0, len(typ) - 1))
        return typ[i:i + 1]

    @classmethod
    def draw_any(  # pylint: disable=too-many-arguments  # one per bound
            cls, draw: Callable, types: st.SearchStrategy[Ty], *,
            dom: Ty | None, cod: Ty | None, n_boxes: int) -> tuple:
        """
        Draw the types of the boundary and the boxes, then merge each port
        into a spider of its type or into a new one, the wiring of a
        hypergraph category. It is drawn as the arguments of a hypergraph
        but its boxes, their types in their place.
        """
        from hypothesis import strategies as st

        dom = draw(types) if dom is None else dom
        box_types = tuple((draw(types), draw(types)) for _ in range(n_boxes))
        cod = draw(types) if cod is None else cod
        opened = []

        def merge(obj):
            candidates = [
                spider for spider, typ in enumerate(opened)
                if typ.unwind() == obj.unwind()]
            k = draw(st.integers(0, len(candidates)))
            if k:
                return candidates[k - 1]
            opened.append(obj)
            return len(opened) - 1

        dom_wires = tuple(map(merge, dom))
        box_wires = tuple(
            (tuple(map(merge, x)), tuple(map(merge, y))) for x, y in box_types)
        wires = dom_wires, box_wires, tuple(map(merge, cod))
        return dom, cod, box_types, wires, opened

    @classmethod
    def draw_directed(  # pylint: disable=too-many-arguments,too-many-locals
            # one per bound, one per kind of port
            cls, draw: Callable, types: st.SearchStrategy[Ty], *,
            dom: Ty | None, cod: Ty | None, n_boxes: int, monogamous: bool,
            acyclic: bool) -> tuple:
        """
        Draw a wiring where each spider has exactly one producer, and at most
        one consumer if ``monogamous``, those of a symmetric and of a Markov
        category: each producer opens a spider, which each consumer picks
        among the available ones, those opened before the box it feeds first,
        so that closing a cycle is never the simplest choice. A balancing box
        takes the producers left over and produces the outputs no spider
        could feed. Unless ``acyclic``, the outputs of every box are opened
        before any input is wired, so that a box can read the output of a
        later one. It is drawn as in :meth:`draw_any`.
        """
        from hypothesis import strategies as st

        opened, consumed = [], []

        def open_spider(obj):
            opened.append(obj)
            consumed.append(False)
            return len(opened) - 1

        def available(obj=None, before=None):
            spiders = [
                spider for spider, typ in enumerate(opened)
                if not (monogamous and consumed[spider])
                and (obj is None or typ == obj)]
            return spiders if before is None\
                else sorted(spiders, key=lambda spider: spider >= before)

        def pick(pool):
            spider = pool[draw(st.integers(0, len(pool) - 1))]
            consumed[spider] = True
            return spider

        def picks(before=None):
            wires = []
            for _ in range(draw(st.integers(0, cls.MAX_ARITY))):
                pool = available(before=before)
                if not pool:
                    break
                wires.append(pick(pool))
            return wires

        dom = draw(types) if dom is None else dom
        dom_wires = [open_spider(obj) for obj in dom]
        box_cods = [list(draw(types)) for _ in range(n_boxes)]
        box_cod_wires = [] if acyclic else [
            [open_spider(obj) for obj in box_cod] for box_cod in box_cods]
        box_dom_wires = []
        for depth, box_cod in enumerate(box_cods):
            box_dom_wires.append(picks(
                before=len(dom) + sum(map(len, box_cods[:depth]))))
            if acyclic:
                box_cod_wires.append([open_spider(obj) for obj in box_cod])
        missing_wires, cod_wires = [], []
        if cod is not None:
            for obj in cod:
                pool = available(obj)
                spider = pick(pool) if pool else open_spider(obj)
                missing_wires += [] if pool else [spider]
                consumed[spider] = True
                cod_wires.append(spider)
        elif monogamous:
            while pool := available():
                cod_wires.append(pick(pool))
        else:
            cod_wires = picks()
        leftovers = available() if monogamous else []
        if leftovers or missing_wires:
            box_dom_wires.append([pick([spider]) for spider in leftovers])
            box_cods.append([opened[spider] for spider in missing_wires])
            box_cod_wires.append(missing_wires)
        ob = type(dom)
        box_types = tuple(
            (ob().tensor(*(opened[s] for s in box_dom)), ob().tensor(*box_cod))
            for box_dom, box_cod in zip(box_dom_wires, box_cods))
        wires = (tuple(dom_wires), tuple(
            (tuple(x), tuple(y)) for x, y in zip(box_dom_wires, box_cod_wires)
        ), tuple(cod_wires))
        cod = ob().tensor(*(opened[s] for s in cod_wires))
        return dom, cod, box_types, wires, opened

    @classmethod
    def draw_bijective(  # pylint: disable=too-many-arguments,too-many-locals
            # one per bound, one per kind of port
            cls, draw: Callable, types: st.SearchStrategy[Ty], *,
            dom: Ty | None, cod: Ty | None, n_boxes: int) -> tuple:
        """
        Draw a wiring where each port is paired with an earlier open one or
        left open, that of a compact category: ports of different kinds pair
        when they have the same type, ports of the same kind when they have
        adjoint types, i.e. by a cup or a cap. Without ``cod``, the ports left
        open are the outputs, otherwise a balancing box closes them. It is
        drawn as in :meth:`draw_any`.
        """
        from hypothesis import strategies as st

        opened, open_ports = [], []  # (spider, is_producer, obj)

        def port(is_producer, obj=None):
            candidates = [
                (i, required if obj is None else obj)
                for i, (_, other_is_producer, other) in enumerate(open_ports)
                for required in [other if is_producer != other_is_producer
                                 else other.r]
                if obj is None or obj == required
                or is_producer == other_is_producer and obj.r == other]
            k = draw(st.integers(0, len(candidates)))
            if k:
                i, obj = candidates[k - 1]
                return open_ports.pop(i)[0], obj
            obj = cls.draw_atom(draw, types) if obj is None else obj
            opened.append(obj)
            open_ports.append((len(opened) - 1, is_producer, obj))
            return len(opened) - 1, obj

        def ports(is_producer):
            return [port(is_producer)
                    for _ in range(draw(st.integers(0, cls.MAX_ARITY)))]

        dom = draw(types) if dom is None else dom
        ob = type(dom)
        dom_wires = [port(True, obj)[0] for obj in dom]
        boxes: list[tuple] = [
            (ports(False), ports(True)) for _ in range(n_boxes)]
        if cod is None:
            outputs = [
                open_ports.pop(draw(st.integers(0, len(open_ports) - 1)))
                for _ in range(len(open_ports))]
            cod_wires = [spider for spider, _, _ in outputs]
            cod = ob().tensor(*(
                obj if is_producer else obj.r
                for _, is_producer, obj in outputs))
        else:
            cod_wires = [port(False, obj)[0] for obj in cod]
        if open_ports:
            boxes.append(tuple(
                [(spider, obj) for spider, is_producer, obj in open_ports
                 if is_producer == kind] for kind in (True, False)))
        box_types = tuple(
            tuple(ob().tensor(*(obj for _, obj in pairs)) for pairs in box)
            for box in boxes)
        wires = (tuple(dom_wires), tuple(
            tuple(tuple(spider for spider, _ in pairs) for pairs in box)
            for box in boxes), tuple(cod_wires))
        return dom, cod, box_types, wires, opened

    @classmethod
    def from_box(cls, box: Box) -> Hypergraph:
        """
        Turn a box into a hypergraph with binary spiders for each wire.

        Over a rigid category, a box with a winding number ``z``, i.e. a
        rotation of a generator, is the :meth:`rotate` of the hypergraph of
        that generator, i.e. its transpose, whatever functor
        :meth:`from_diagram` uses, e.g. a symmetric one.

        Over a category that keeps its merges as boxes, see
        :meth:`keeps_merges_as_boxes`, a function into several wires is the
        permutation and the merges of one wire each that it factors into, so
        that it compares with them.

        Parameters:
            box : The box to turn into a hypergraph.

        Example
        -------
        >>> from discopy.hypergraph import Ty, Box, Hypergraph as H
        >>> X, Y, Z = map(Ty, "XYZ")
        >>> for p in Box("f", X, Y @ Z).to_hypergraph().ports: print(p)
        Node('input', i=0, obj=hypergraph.Ty(hypergraph.Wire('X')))
        Node('dom', depth=0, i=0, obj=hypergraph.Ty(hypergraph.Wire('X')))
        Node('cod', depth=0, i=0, obj=hypergraph.Ty(hypergraph.Wire('Y')))
        Node('cod', depth=0, i=1, obj=hypergraph.Ty(hypergraph.Wire('Z')))
        Node('output', i=0, obj=hypergraph.Ty(hypergraph.Wire('Y')))
        Node('output', i=1, obj=hypergraph.Ty(hypergraph.Wire('Z')))

        >>> f = Box("f", X, Y)
        >>> assert H.from_box(f.r) == H.from_box(f).transpose()
        """
        if issubclass(cls.category, RigidCategory) and getattr(box, "z", 0):
            z, generator = box.z, box
            for _ in range(abs(z)):
                generator = generator.l if z > 0 else generator.r
            result = cls.from_box(generator)
            for _ in range(abs(z)):
                result = result.l if z < 0 else result.r
            return result
        if cls.keeps_merges_as_boxes(cls.category) and len(box.cod) > 1\
                and isinstance(box, getattr(cls.category, "Function", ())):
            return ComarkovCategory.function.__func__(
                cls, list(box.func), list(box.cod))
        spider_types = tuple(box.dom @ box.cod)
        left = tuple(range(len(box.dom)))
        right = tuple(range(len(box.dom), len(box.dom @ box.cod)))
        wires = (left, ((left, right), ), right)
        return cls(box.dom, box.cod, (box, ), wires, spider_types)

    @classmethod
    def from_glued(cls, dom: "Ty", cod: "Ty",
                   images: "Iterable[tuple[Hypergraph, int]]") -> "Hypergraph":
        """
        Glue a sequence of hypergraphs onto a scan of open wires, in one pass.

        Each spider of the result is a connected component of the spiders of
        the ``images``, computed by union-find as they are glued. This is the
        colimit of the diagram of gluings, i.e. the same hypergraph as the
        iterated :meth:`then` of the ``images`` whiskered at their offsets,
        but built once rather than rebuilt at every step.

        Parameters:
            dom : The domain of the result.
            cod : The codomain of the result.
            images : Each hypergraph to glue, together with the offset at
                which its domain meets the scan.

        Example
        -------
        >>> from discopy.hypergraph import Ty, Box, Hypergraph as H
        >>> X = Ty("X")
        >>> f = Box("f", X, X).to_hypergraph()
        >>> g = Box("g", X, X).to_hypergraph()
        >>> H.from_glued(X, X, [(f, 0), (g, 0)]) == f >> g
        True

        A cap glued directly onto a cup leaves a closed loop, kept as a
        scalar spider rather than dropped:

        >>> caps, cups = H.caps(X, X), H.cups(X, X)
        >>> H.from_glued(H.category.ob(), H.category.ob(), [
        ...     (caps, 0), (cups, 0)]).scalar_spiders
        [0]
        """
        parent, objects, phases = [], [], []

        def fresh(obj, phase=0):
            parent.append(len(parent))
            objects.append(obj)
            phases.append(phase)
            return len(parent) - 1

        def find(spider):
            while parent[spider] != spider:
                parent[spider] = parent[parent[spider]]
                spider = parent[spider]
            return spider

        def union(source, target):
            source, target = sorted([find(source), find(target)])
            if source != target:
                parent[target] = source

        dom_wires = tuple(fresh(obj) for obj in dom)
        scan = list(dom_wires)
        boxes, box_wires, offsets = [], [], []
        for image, offset in images:
            local = [fresh(t, phase) for t, phase in zip(
                image.spider_types, image.phases)]
            for i, spider in enumerate(image.dom_wires):
                union(scan[offset + i], local[spider])
            boxes += list(image.boxes)
            box_wires += [
                (tuple(local[s] for s in x), tuple(local[s] for s in y))
                for x, y in image.box_wires]
            offsets += list(image.offsets)
            scan[offset:offset + len(image.dom)] = [
                local[s] for s in image.cod_wires]
        cod_wires = tuple(scan)

        relabel = lambda wires: tuple(find(spider) for spider in wires)
        wires = (
            relabel(dom_wires),
            tuple((relabel(x), relabel(y)) for x, y in box_wires),
            relabel(cod_wires))
        spider_types = {
            find(spider): objects[find(spider)]
            for spider in range(len(parent))}
        return cls(
            dom, cod, tuple(boxes), wires, spider_types, tuple(offsets),
            add_phases((find(spider), phase)
                       for spider, phase in enumerate(phases)))

    @classmethod
    def from_diagram(cls, old: "Diagram") -> "Hypergraph":
        """
        Turn a :class:`Diagram` into a :class:`Hypergraph`.

        Parameters:
            old : The planar diagram to encode as hypergraph.

        Note
        ----
        The image of each box is computed by the functor into ``cls``, then
        the images are glued in a single pass with :meth:`from_glued`,
        rather than folding them one at a time with :meth:`then`, which
        relabels the whole hypergraph built so far at every box. The image
        of a permutation is its :meth:`permutation`, read from its ``perm``
        rather than by mapping it wire by wire, and that of a trace over a
        symmetric category is its argument with the traced wires wired back,
        :meth:`trace`. The trace of a planar traced category, which a
        hypergraph cannot wire, is a box of its own, as decoding its argument
        would need swaps.

        Example
        -------
        >>> from discopy.hypergraph import Ty, Hypergraph as H
        >>> X, Y = map(Ty, "XY")
        >>> back_n_forth = lambda d: H.from_diagram(d.to_diagram())
        >>> for d in [H.spiders(0, 0, X),
        ...           H.spiders(2, 3, X),
        ...           H.spiders(1, 2, X @ Y)]:
        ...     assert back_n_forth(d) == d
        """
        assert_transparent(old)
        category = type(old).ar
        factory = cls if cls.category is category else cls[category]
        if any(isinstance(box, cat.Sum) for box in old.boxes):
            raise AxiomError(messages.NO_SUMS.format(factory_name(factory)))
        functor = factory.functor.below(factory)(
            ob_map=lambda typ: typ, ar_map=factory.from_box,
            dom=category, cod=factory)
        trace = getattr(category, "Trace", ())
        if not isclass(trace):
            trace = ()
        symmetric = issubclass(category, SymmetricCategory)
        permutation = getattr(category, "Permutation", ())
        wait = getattr(category, "Wait", ())
        if not isclass(wait):
            wait = ()
        matrix = getattr(category, "Matrix", ())
        if not isclass(matrix) or not issubclass(category, BiproductCategory):
            matrix = ()

        def image(box):
            if isinstance(box, trace) and symmetric:
                return cls.from_diagram(box.arg).trace(
                    len(box.arg.dom) - len(box.dom), left=box.left)
            if isinstance(box, trace)\
                    or isinstance(box, wait) and box.dom != box.cod:
                return factory.from_box(box)
            if isinstance(box, permutation):
                wires = tuple(range(len(box.dom))), (), tuple(box.perm)
                return factory(
                    box.dom, box.cod, (), wires, tuple(box.dom), _scan=False)
            if isinstance(box, matrix):
                return BiproductCategory.matrix.__func__(
                    factory, box.rows, list(box.dom), list(box.cod))
            return functor(box)
        return factory.from_glued(old.dom, old.cod, [
            (image(box), offset)
            for layer in old.inside
            for box, offset in layer.boxes_and_offsets])

    def to_diagram(self) -> "Diagram":
        """
        Downgrade to :class:`Diagram`, called by :code:`print`. When the
        hypergraph is boundary-connected, the boxes are grouped into wide
        layers (a foliation) rather than a staircase, by scanning the boundary
        in one pass; this is what :meth:`~discopy.symmetric.Diagram.foliation`
        relies on.

        The open wires are scanned from left to right by a :class:`Decoder`,
        placing the boxes in the order of :attr:`boxes`. An offset recorded
        on a state by :meth:`~discopy.monoidal.Diagram.to_hypergraph` is a hint
        read in the scan of this pass, which :meth:`make_bijective` keeps as
        it was recorded, its spider boxes coming after every such state; a
        hint past the end of the scan, e.g. one given by hand, is clamped to
        it. A state with no offset goes on the left, unless it is a cap, e.g.
        one of :meth:`make_monogamous`: it then goes beside the wire that the
        first box or output reading it reads next to it, if there is one.

        Below symmetric categories, where a state cannot be swapped into
        place, a boundary-connected hypergraph needs no offset: its wiring
        determines where each state goes, read off the faces of its map by
        :meth:`~discopy.combinatorial.Map.sweep`. An offset only says where a
        scalar
        lies, i.e. a component that does not reach the boundary.

        >>> from discopy.monoidal import Ty, Box, Hypergraph as M
        >>> x, y, z = map(Ty, "xyz")
        >>> f, s = Box('f', x, y), Box('s', Ty(), z)
        >>> graph = (x @ s >> f @ z).to_hypergraph()
        >>> print(M(graph.dom, graph.cod, graph.boxes, graph.wires)\\
        ...     .to_diagram())
        x @ s >> f @ z

        Note
        ----
        Hypergraphs can be translated to planar diagrams in two different ways:

        * either we first :meth:`make_bijective` (introducing spiders) then
          :meth:`make_monogamous` (introducing cups and caps) and finally
          :meth:`make_causal` (introducing traces)
        * or we first :meth:`make_left_monogamous` (introducing merges) then
          :meth:`make_causal` (introducing traces) and finally
          :meth:`make_bijective` (introducing copies)
        * or we first :meth:`make_right_monogamous` (introducing copies) then
          :meth:`make_cocausal` (introducing traces) and finally
          :meth:`make_bijective` (introducing merges).

        We use the first order whenever :attr:`category` is a subclass of
        :class:`HypergraphCategory`, i.e. it has a self-dual supply of spiders,
        or when it has cups and caps. Otherwise, if it is a subclass of
        :class:`MarkovCategory`, i.e. it has a supply of comonoids, we use the
        second order and introduce copies, and if it is a subclass of
        :class:`ComarkovCategory`, i.e. it has a supply of monoids, we use
        the third order and introduce merges. When the category has none, a
        non-monogamous hypergraph cannot be downgraded and we raise an error.

        Examples
        --------
        >>> from discopy.hypergraph import Ty, Box, Hypergraph as H
        >>> X = Ty("X")
        >>> v = Box("v", Ty(), X @ X).to_hypergraph()
        >>> print(v >> H.swap(X, X) >> v[::-1])
        v >> Swap(X, X) >> v[::-1]
        >>> print(X @ H.swap(X, X) >> v[::-1] @ X)
        Permutation(X @ X @ X, [0, 2, 1]) >> v[::-1] @ X
        >>> from discopy.hypergraph import Diagram
        >>> print(Diagram.permutation([2, 0, 1], X @ X @ X).simplify())
        Permutation(X @ X @ X, [2, 0, 1])
        """
        if self.scalar_spiders or any(self.phases)\
                or not self.is_causal or not self.is_monogamous:
            if issubclass(self.category, HypergraphCategory):
                return self.make_monogamous().make_causal().to_diagram()
            if issubclass(self.category, MarkovCategory):
                return self.make_causal().make_bijective().to_diagram()
            if issubclass(self.category, ComarkovCategory):
                return self.make_cocausal().make_bijective().to_diagram()
            if not self.is_monogamous and not issubclass(
                    self.category, RigidCategory):
                raise AxiomError(messages.NOT_RIGID.format(
                    factory_name(self.category)))
            return self.make_monogamous().make_causal().to_diagram()
        if self.is_boundary_connected\
                and not issubclass(self.category, SymmetricCategory):
            graph_map = self.to_map()
            dom, vertices, cod = graph_map.wiring()
            decoder = Decoder(
                self.category, self.dom, dom, foliate=True, fuse=True)
            for i, offset in combinatorial.Map.sweep(
                    dom, vertices, cod, before=graph_map.location_order()):
                decoder.place(self.boxes[i], *vertices[i], offset)
            return decoder.close(cod)
        decoder = Decoder(
            self.category, self.dom, self.dom_wires,
            foliate=self.is_boundary_connected,
            fuse=not issubclass(self.category, BiproductCategory))
        caps = getattr(self.category, "Cap", None)
        caps = caps if isclass(caps) else ()

        def beside(depth):
            _, cod_wires = self.box_wires[depth]
            first, last = (next((
                dom for dom, _ in self.box_wires[depth + 1:] if wire in dom),
                self.cod_wires) for wire in (cod_wires[0], cod_wires[-1]))
            offset = decoder.beside(cod_wires, first, last)
            return 0 if offset is None else offset

        for depth, (box, offset) in enumerate(zip(self.boxes, self.offsets)):
            dom_wires, cod_wires = self.box_wires[depth]
            if offset is None and not dom_wires:
                offset = beside(depth) if isinstance(box, caps) else 0
            decoder.place(box, dom_wires, cod_wires, offset)
        return decoder.close(self.cod_wires)

    @classmethod
    def from_callable(
            cls, dom: "Ty", cod: "Ty") -> "Callable[[Callable], Hypergraph]":
        """
        Turns an arbitrary Python function into a causal hypergraph.

        Parameters:
            dom : The domain of the hypergraph.
            cod : The codomain of the hypergraph.
        """
        def decorator(func):
            graph, box_nodes, spider_nodes = Graph(), [], []

            def apply(box, *inputs, offset=None):
                for node in inputs:
                    assert_isinstance(node, Node)
                if len(inputs) != len(box.dom):
                    raise AxiomError(f"Expected {len(box.dom)} inputs, "
                                     f"got {len(inputs)} instead.")
                depth = len(box_nodes)
                box_node = Node("box", box=box, depth=depth, offset=offset)
                box_nodes.append(box_node)
                graph.add_node(box_node)
                for i, obj in enumerate(box.dom):
                    if inputs[i].obj != obj:
                        raise AxiomError(f"Expected {obj} as input, "
                                         f"got {inputs[i].obj} instead.")
                    dom_node = Node("dom", obj=obj, i=i, depth=depth)
                    graph.add_edge(inputs[i], dom_node)
                    graph.add_edge(dom_node, box_node)
                outputs = []
                for i, obj in enumerate(box.cod):
                    cod_node = Node("cod", obj=obj, i=i, depth=depth)
                    spider = Node("spider", obj=obj, i=len(spider_nodes))
                    graph.add_edge(box_node, cod_node)
                    graph.add_edge(cod_node, spider)
                    spider_nodes.append(spider)
                    outputs.append(spider)
                return untuplify(outputs)

            for i, obj in enumerate(dom):
                input_node = Node("input", obj=obj, i=i)
                input_spider = Node("spider", obj=obj, i=i)
                spider_nodes.append(input_spider)
                graph.add_edge(input_node, input_spider)
            previous = vars(cls.category).get("__call__")
            cls.category.__call__ = apply
            try:
                outputs = tuplify(func(*spider_nodes))
            finally:
                if previous is None:
                    del cls.category.__call__
                else:
                    cls.category.__call__ = previous
            for i, spider in enumerate(outputs):
                assert_isinstance(spider, Node)
                node = Node("output", obj=spider.obj, i=i)
                graph.add_edge(spider, node)
            result = cls.from_graph(graph)
            if result.cod != cod:
                raise AxiomError(f"Expected diagram.cod == {cod}, "
                                 f"got {result.cod} instead.")
            return result

        return decorator

    @classmethod
    def from_graph(cls, graph: Graph) -> "Hypergraph":
        """
        The inverse of :meth:`to_graph`. Its location nodes are skipped: the
        boxes carry their locations.

        >>> from discopy.symmetric import Ty, Box
        >>> X = Ty("X")
        >>> f, g = (Box(name, X, X, locations={"io"}) for name in "fg")
        >>> graph = (f @ X >> X @ g >> Box("h", X @ X, X)).to_hypergraph()
        >>> assert type(graph).from_graph(graph.to_graph()) == graph
        """
        def predecessor(node):
            result, = graph.predecessors(node)
            return result

        def successor(node):
            result, = graph.successors(node)
            return result

        inputs, outputs, box_nodes, spider_nodes = [], [], [], []
        for node in graph.nodes:
            for kind, nodelist in zip(
                    ["input", "output", "box", "spider"],
                    [inputs, outputs, box_nodes, spider_nodes]):
                if node.kind == kind:
                    nodelist.append(node)
        dom = cls.category.ob().tensor(*(n.obj for n in inputs))
        cod = cls.category.ob().tensor(*(n.obj for n in outputs))
        boxes = tuple(n.box for n in box_nodes)
        offsets = tuple(getattr(n, "offset", None) for n in box_nodes)
        spider_types = {n: n.obj for n in spider_nodes}
        phases = {n: graph.nodes[n].get("phase", 0) for n in spider_nodes}
        wires = tuple(map(successor, sorted(inputs, key=lambda node: node.i)))
        for box_node in box_nodes:
            for case, neighbours, follow in [
                    ("dom", graph.predecessors, predecessor),
                    ("cod", graph.successors, successor)]:
                ports = (n for n in neighbours(box_node) if n.kind == case)
                wires += tuple(map(follow, sorted(
                    ports, key=lambda node: getattr(node, "j", node.i))))
        wires += tuple(map(
            predecessor, sorted(outputs, key=lambda node: node.i)))
        wires = Hypergraph.rebracket(
            None,  # ty: ignore[invalid-argument-type]
            wires, dom=dom, boxes=boxes)
        return cls(dom, cod, boxes, wires, spider_types, offsets, phases)

    def to_graph(self) -> Graph:
        """
        Translate a hypergraph into a labeled graph with nodes for inputs,
        outputs, boxes, domain, codomain and spiders, with their phases.

        Each location of a box, see
        :attr:`~discopy.monoidal.Diagram.locations`, is a node between it and
        the next box in the list with that location, so that an isomorphism
        keeps the order of the boxes on each location, the runtime wire of
        :cite:t:`RomanSobocinski25`.

        >>> from discopy.symmetric import Ty, Box
        >>> X = Ty("X")
        >>> f, g = (Box(name, X, X, locations={"io"}) for name in "fg")
        >>> assert (f @ X >> X @ g).to_hypergraph()\\
        ...     != (X @ g >> f @ X).to_hypergraph()
        >>> h = Box("h", X, X)
        >>> assert (f @ X >> X @ h).to_hypergraph()\\
        ...     == (X @ h >> f @ X).to_hypergraph()
        """
        graph = Graph()
        graph.add_nodes_from(
            (Node("spider", i=i, obj=obj),
             dict(obj=obj, box=None, phase=phase))
            for i, (obj, phase) in enumerate(
                zip(self.spider_types, self.phases)))
        graph.add_nodes_from(
            (Node("input", i=i, obj=obj), {"i": i, "box": None})
            for i, obj in enumerate(self.dom))
        graph.add_edges_from(
            (Node("input", i=i, obj=obj),
             Node("spider", i=j, obj=self.spider_types[j]))
            for i, (j, obj) in enumerate(
                zip(self.dom_wires, self.dom)))
        for i, (box, (dom_wires, cod_wires)) in enumerate(
                zip(self.boxes, self.box_wires)):
            box_node = Node("box", box=box, i=i)
            graph.add_node(box_node, box=box)
            for case, wires in [("dom", dom_wires), ("cod", cod_wires)]:
                for j, spider in enumerate(wires):
                    obj = self.spider_types[spider]
                    spider_node = Node("spider", i=spider, obj=obj)
                    port_node = Node(case, i=i, j=j)
                    graph.add_node(port_node, j=j, box=None)
                    if case == "dom":
                        graph.add_edge(spider_node, port_node)
                        graph.add_edge(port_node, box_node)
                    else:
                        graph.add_edge(box_node, port_node)
                        graph.add_edge(port_node, spider_node)
        last: dict[str, int] = {}
        for i, box in enumerate(self.boxes):
            for location in sorted(getattr(box, "locations", ())):
                if location in last:
                    node = Node("location", name=location, i=i)
                    graph.add_node(node, location=location, box=None)
                    graph.add_edge(Node(
                        "box", box=self.boxes[last[location]],
                        i=last[location]), node)
                    graph.add_edge(node, Node("box", box=box, i=i))
                last[location] = i
        graph.add_nodes_from(
            (Node("output", i=i, obj=obj), {"i": i, "box": None})
            for i, obj in enumerate(self.cod))
        graph.add_edges_from(
            (Node("spider", i=j, obj=self.spider_types[j]),
             Node("output", i=i, obj=obj))
            for i, (j, obj) in enumerate(zip(self.cod_wires, self.cod)))
        return graph

    def depth(self) -> int:
        """
        The depth of a hypergraph, i.e. the largest number of boxes on a
        directed path once it is made causal by :meth:`make_causal`: the
        number of layers of its shortest foliation, swaps being wiring.

        >>> from discopy.hypergraph import Ty, Box, Hypergraph as H
        >>> X = Ty("X")
        >>> state, effect = Box("f", Ty(), X), Box("g", X, Ty())
        >>> assert H.id(X).depth() == 0
        >>> assert state.to_hypergraph().depth() == 1
        >>> assert (state >> effect).to_hypergraph().depth() == 2
        """
        graph, depth = self.make_causal().to_graph(), {}
        for node in topological_sort(graph):
            depth[node] = (node.kind == "box") + max(
                (depth[before] for before in graph.predecessors(node)),
                default=0)
        return max(depth.values(), default=0)

    def spring_layout(self, seed=None, k=None):
        """ Computes a layout using a force-directed algorithm. """
        rng = random.Random(seed)
        graph, pos = self.to_graph().to_undirected(), {}
        height = len(self.boxes) + self.n_spiders
        width = max(len(self.dom), len(self.cod))
        for i, obj in enumerate(self.dom):
            pos[Node("input", i=i, obj=obj)] = (i, height)
        for i, (dom_wires, cod_wires) in enumerate(self.box_wires):
            box_node = Node("box", i=i, box=self.boxes[i])
            pos[box_node] = (
                rng.uniform(-width / 2, width / 2),
                rng.uniform(0, height))
            for kind, wires in [("dom", dom_wires), ("cod", cod_wires)]:
                for j in range(len(wires)):
                    pos[Node(kind, i=i, j=j)] = pos[box_node]
        for i, obj in enumerate(self.spider_types):
            pos[Node("spider", i=i, obj=obj)] = (
                rng.uniform(-width / 2, width / 2),
                rng.uniform(0, height))
        for i, obj in enumerate(self.cod):
            pos[Node("output", i=i, obj=obj)] = (i, 0)
        fixed = self.ports[:len(self.dom)] + self.ports[
            len(self.ports) - len(self.cod):] or None
        pos = spring_layout(graph, pos=pos, fixed=fixed, k=k, seed=seed)
        return graph, pos

    @backend.matplotlib_context()
    def draw(self, seed=None, k=.25, path=None, doctest=None):
        """
        Draw a hypegraph using a force-based layout algorithm.

        Examples
        --------
        >>> from discopy.hypergraph import Ty, Box, Hypergraph as H
        >>> X, Y, Z = map(Ty, "XYZ")
        >>> f = Box("f", X, Y @ Z).to_hypergraph()
        >>> f.draw(
        ...     doctest="docs/_static/cospan/box.svg", seed=42)

        .. image:: /_static/cospan/box.svg
            :align: center

        >>> (H.spiders(2, 2, X) >> f @ X).draw(
        ...     doctest="docs/_static/cospan/diagram.svg", seed=42)

        .. image:: /_static/cospan/diagram.svg
            :align: center
        """
        graph, pos = self.spring_layout(seed=seed, k=k)
        for i, (box, (dom_wires, cod_wires)) in enumerate(
                zip(self.boxes, self.box_wires)):
            box_node = Node("box", i=i, box=box)
            for kind, wires in [("dom", dom_wires), ("cod", cod_wires)]:
                for j in range(len(wires)):
                    port_node = Node(kind, i=i, j=j)
                    x, y = pos[box_node]
                    if not getattr(box, "draw_as_spider", False):
                        y += .25 if kind == "dom" else -.25
                        x -= .25 * (len(wires[:-1]) / 2 - j)
                    pos[port_node] = x, y
        labels = {
            node: self.spider_types[node.i] if node.kind == "spider"
            else self.boxes[node.i].name if node.kind == "box" else ""
            for node in graph.nodes}
        nodelist = list(graph.nodes)
        node_size = [
            300 if node.kind in ["spider", "box"] else 0 for node in nodelist]
        draw_networkx(
            graph, pos=pos, labels=labels,
            nodelist=nodelist, node_size=node_size,
            node_color="white", edgecolors="black")
        path, compare = backend.doctest_or_path(path, doctest)
        if path is not None:
            try:
                backend.savefig(path, compare=compare)
            finally:
                plt.close()
        plt.show()


class Decoder:
    """
    A diagram being decoded from a :class:`Wiring`, with the wires open below
    it from left to right, i.e. the scan. It is the one decoder of
    :meth:`Hypergraph.to_diagram` and
    :meth:`~discopy.combinatorial.Map.to_diagram`,
    which differ in the order they place the boxes in, in where a box with
    no domain goes and in whether boxes side by side share a layer.

    Each box gathers its domain wires at its offset with one permutation, see
    :meth:`~discopy.python.finset.Permutation.gather`, emitted with
    :meth:`~discopy.abc.SymmetricCategory.from_permutation`, i.e. a
    :class:`~discopy.symmetric.Permutation` box when the category has a native
    one and its ``permutation`` otherwise, then its codomain wires replace
    them in the scan.

    Parameters:
        category : The category of the diagram.
        dom : The domain of the diagram.
        wires : The wires of the domain.
        foliate : Whether boxes side by side share a layer.
        fuse : Whether a layer of plumbing alone is fused into the one
            before it, e.g. the copies of a Markov category into the
            permutation that follows them.

    Example
    -------
    >>> from discopy.symmetric import Ty, Box, Diagram
    >>> X, Y = map(Ty, "XY")
    >>> f, g = Box("f", Y @ X, X), Box("g", X, Y)
    >>> decoder = Decoder(Diagram, X @ Y, (0, 1))
    >>> decoder.place(f, (1, 0), (2, ))
    >>> decoder.place(g, (2, ), (3, ))
    >>> print(decoder.close((3, )))
    Swap(X, Y) >> f >> g
    """
    def __init__(  # pylint: disable=too-many-arguments  # a flag per encoding
            self, category: type, dom: Ty, wires: Wires, *,
            foliate: bool = False, fuse: bool = False):
        self.category, self.foliate, self.fuse = category, foliate, fuse
        self.diagram, self.wires = category.id(dom), tuple(wires)
        self.layer = []

    def permute(self, perm: Permutation) -> Diagram:
        """
        The permutation of the scan, which needs a symmetric category.

        Parameters:
            perm : The permutation of the open wires.
        """
        if not issubclass(self.category, SymmetricCategory):
            raise AxiomError(messages.NOT_SYMMETRIC.format(
                factory_name(self.category)))
        return self.category.from_permutation(perm, self.diagram.cod)

    def then(self, other: Diagram) -> None:
        """
        Compose with ``other``, fusing a layer of plumbing alone into the one
        before it when :attr:`fuse`.

        Parameters:
            other : The diagram to compose with.
        """
        layers = self.diagram.inside[-1:] + other.inside[:1]\
            if self.fuse else ()
        if len(layers) == 2 and all(
                getattr(layer, "is_plumbing", False) and layer.is_generator
                for layer in layers):
            fused = layers[0].generator.fuse(layers[1].generator)
            self.diagram = self.diagram.ar(
                self.diagram.inside[:-1] + fused.inside + other.inside[1:],
                self.diagram.dom, other.cod)
        else:
            self.diagram >>= other

    def flush(self) -> None:
        """
        Compose with the :attr:`layer` of boxes placed side by side, each
        with its offset in the scan, as one layer of :attr:`category`. It is
        whiskered box by box instead when a layer cannot hold it: when one of
        them is a diagram rather than a box, or in a category with no layers,
        e.g. a :class:`~discopy.tensor.Tensor` in a ``Map[Tensor]``.
        """
        if not hasattr(self.diagram, "Layer") or not all(
                isinstance(box, cat.Box) for box, _ in self.layer):
            for box, offset in self.layer:
                dom = self.diagram.cod
                self.then(dom[:offset] @ box @ dom[offset + len(box.dom):])
        elif self.layer:
            dom, parts, cursor, shift = self.diagram.cod, [], 0, 0
            for box, offset in self.layer:
                parts += [dom[cursor:offset - shift], box]
                cursor = offset - shift + len(box.dom)
                shift += len(box.cod) - len(box.dom)
            parts.append(dom[cursor:])
            layer = self.diagram.Layer(*parts)
            self.then(self.diagram.ar((layer, ), layer.dom, layer.cod))
        self.layer = []

    def place(self, box: Box, dom_wires: Wires, cod_wires: Wires,
              offset: int = None) -> None:
        """
        Place a box, gathering its domain wires at an offset in the scan.
        The box shares the layer of the box before it if :attr:`foliate`,
        no permutation comes between them and it lies on its right. A cup of
        a symmetric category reads its legs in the order they are in the
        scan, so that no permutation crosses them before it: the cup of
        ``x.r @ x`` in place of that of ``x @ x.r`` after a swap.

        >>> from discopy.compact import Ty, Diagram, Cup
        >>> X = Ty("X")
        >>> decoder = Decoder(Diagram, X @ X.r, (0, 1))
        >>> decoder.place(Cup(X.r, X), (1, 0), ())
        >>> print(decoder.close(()))
        Cup(X, X.r)

        Parameters:
            box : The box to place.
            dom_wires : The wires of its domain.
            cod_wires : The wires of its codomain.
            offset : Where in the scan, before the domain wires are gathered,
                by default at the first of them, or at the end of the scan for
                a box with no domain, where an offset past it is clamped to it.
        """
        positions = [self.wires.index(wire) for wire in dom_wires]
        cups = getattr(self.category, "Cup", None)
        if isclass(cups) and isinstance(box, cups)\
                and issubclass(self.category, SymmetricCategory)\
                and positions[0] > positions[1]:
            box = cups(box.dom[1:], box.dom[:1])
            dom_wires, positions = dom_wires[::-1], positions[::-1]
        if offset is None:
            offset = positions[0] if positions else len(self.wires)
        offset -= sum(j < offset for j in positions)
        if not dom_wires:
            offset = min(offset, len(self.wires))
        if offset < 0 or positions != list(
                range(offset, offset + len(positions))):
            perm = Permutation.gather(positions, len(self.wires), offset)
            self.flush()
            self.then(self.permute(perm))
            self.wires = tuple(self.wires[j] for j in perm)
        if self.layer:
            last, last_offset = self.layer[-1]
            box_locations = getattr(box, "locations", ())
            if offset < last_offset + len(last.cod) or (
                    box_locations and any(
                        box_locations & getattr(prev, "locations", frozenset())
                        for prev, _ in self.layer)):
                self.flush()
        self.layer.append((box, offset))
        self.wires = self.wires[:offset] + tuple(cod_wires)\
            + self.wires[offset + len(dom_wires):]
        if not self.foliate:
            self.flush()

    def beside(self, wires: Wires, first: Wires, last: Wires) -> int | None:
        """
        Where a box with no domain goes next to the wire that the reader of
        its first wire reads on the left of it, or else the one that the
        reader of its last wire reads on the right of it, when that wire is
        in the scan, e.g. a cap of :meth:`Hypergraph.make_monogamous`.

        Parameters:
            wires : The wires of the codomain of the box.
            first : The wires the reader of its first wire reads.
            last : The wires the reader of its last wire reads.
        """
        if wires[0] in first[1:]:
            before = first[first.index(wires[0]) - 1]
            if before in self.wires:
                return self.wires.index(before) + 1
        if wires[-1] in last[:-1]:
            after = last[last.index(wires[-1]) + 1]
            if after in self.wires:
                return self.wires.index(after)
        return None

    def close(self, wires: Wires) -> Diagram:
        """
        The decoded diagram, with the scan permuted into the codomain.

        Parameters:
            wires : The wires of the codomain.
        """
        self.flush()
        perm = Permutation(
            [self.wires.index(wire) for wire in wires], len(self.wires))
        if not perm.is_identity:
            self.then(self.permute(perm))
        return self.diagram


class Rewriter:
    """
    A hypergraph rewritten in place with left-linear rules, i.e. rules whose
    boundary wires go to distinct spiders on the left: their pushout
    complement is unique, the host without the image of the left side minus
    its boundary, see :cite:t:`BonchiEtAl22`, Proposition 3.18. Over a
    symmetric category that is not a hypergraph category, the matches are
    convex and this is the boundary complement, see :cite:t:`BonchiEtAl22b`,
    Proposition 24.

    Each step costs the size of the rule rather than of the host, as the
    boxes and spiders are kept with their ids and deleted ones are ``None``.
    The match search is the one of :class:`Hypergraph`, sharing its methods.
    A rewrite can give a box a spider written by a later one, so the ids are
    no topological order: over a symmetric category, the rewriter keeps
    :attr:`ranks` that are one, so that :meth:`is_convex` stops at the last
    box writing into a match rather than walking the whole cone below it.

    Parameters:
        graph : The hypergraph to rewrite.

    Example
    -------
    >>> from discopy.hypergraph import Ty, Box, Hypergraph as H
    >>> X = Ty("X")
    >>> f, g, h = (Box(name, X, X).to_hypergraph() for name in "fgh")
    >>> rewriter = Rewriter(f >> g >> f >> g)
    >>> assert rewriter.normalize((f >> g, h)) == 2
    >>> assert rewriter.to_hypergraph() == h >> h
    """
    homomorphisms = Hypergraph.homomorphisms
    extend_box = Hypergraph.extend_box
    extend_boxes = Hypergraph.extend_boxes
    candidates = Hypergraph.candidates
    extend_spiders = Hypergraph.extend_spiders
    is_convex = Hypergraph.is_convex

    def box_setoid(self, box: Any) -> Any:
        """
        The box comparison key of :attr:`ar`, see
        :meth:`Hypergraph.box_setoid`: a box carrying diagrams is compared
        with each of them read as a hypergraph.

        Parameters:
            box : The box to compare, or ``None``.

        Example
        -------
        >>> from discopy.closed.copydiscard import Ty, Box, Curry
        >>> X, Y = map(Ty, "XY")
        >>> f, g = Box("f", X, X), Box("g", Y, Y)
        >>> left, right = Curry(f @ g, 1), Curry(X @ g >> f @ Y, 1)
        >>> rewriter = Rewriter(left.to_hypergraph())
        >>> assert left != right
        >>> assert rewriter.box_setoid(left) == rewriter.box_setoid(right)
        >>> assert rewriter.box_setoid(f) != rewriter.box_setoid(g)
        """
        return self.ar.box_setoid(box)

    def __init__(self, graph: Hypergraph):
        self.ar, self.dom, self.cod = type(graph), graph.dom, graph.cod
        self.boxes, self.box_wires = list(graph.boxes), list(graph.box_wires)
        self.offsets = list(graph.offsets)
        self.spider_types = list(graph.spider_types)
        self.phases = list(graph.phases)
        self.incidence = [dict.fromkeys(ports) for ports in graph.incidence]
        self.dom_wires = list(graph.dom_wires)
        self.cod_wires = list(graph.cod_wires)
        self.ports = [0] * graph.n_spiders
        for spider in self.dom_wires + self.cod_wires:
            self.ports[spider] += 1
        self.parent = list(range(graph.n_spiders))
        self.injective = not issubclass(graph.category, HypergraphCategory)
        self.convex = self.injective and not issubclass(
            graph.category, CompactCategory)
        self.ranks: list[tuple[int, ...]] | None = None
        if self.injective:
            graph.assert_isrewritable()
        if self.convex:
            *_, dependents, _ = graph.box_dependencies()
            order = Graph()
            order.add_nodes_from(range(len(self.boxes)))
            order.add_edges_from(
                (j, k) for j, ks in enumerate(dependents) for k in ks)
            self.ranks = len(self.boxes) * [()]
            for rank, j in enumerate(topological_sort(order)):
                self.ranks[j] = (rank, )

    def find(self, spider: int) -> int:
        """ The spider that ``spider`` was merged into, itself if none. """
        while self.parent[spider] != spider:
            self.parent[spider] = self.parent[self.parent[spider]]
            spider = self.parent[spider]
        return spider

    def neighbours(self, spider: int) -> Iterator[int]:
        """ The boxes with a port on a spider, each once. """
        return iter(dict.fromkeys(box for box, *_ in self.incidence[spider]))

    def add_spider(self, typ: Ty, phase=0) -> int:
        """ Add a spider of a given type and phase, returning its id. """
        self.spider_types.append(typ)
        self.phases.append(self.ar.reduce_phase(phase))
        self.incidence.append({})
        self.ports.append(0)
        self.parent.append(len(self.parent))
        return len(self.spider_types) - 1

    def add_box(
            self, box: Box, dom: Wires, cod: Wires, offset: int | None = None
            ) -> int:
        """
        Add a box with its domain and codomain wires, and its offset for
        :meth:`Hypergraph.to_diagram` if any, returning its id.
        """
        j = len(self.boxes)
        self.boxes.append(box)
        self.box_wires.append((tuple(dom), tuple(cod)))
        self.offsets.append(offset)
        for side, wires in enumerate((dom, cod)):
            for position, spider in enumerate(wires):
                self.incidence[spider][j, side, position] = None
        if self.ranks is not None:
            self.ranks.append((j, ))
        return j

    def add_phase(self, spider: int, phase) -> None:
        """ Add a phase to that of a spider. """
        self.phases[spider] = self.ar.reduce_phase(
            self.phases[spider] + phase)

    def remove_box(self, j: int) -> None:
        """ Remove a box, keeping its spiders. """
        for side, wires in enumerate(self.box_wires[j]):
            for position, spider in enumerate(wires):
                del self.incidence[spider][j, side, position]
        self.boxes[j] = None  # ty: ignore[invalid-assignment]
        self.box_wires[j] = None  # ty: ignore[invalid-assignment]

    def merge(self, spider: int, other: int) -> int:
        """
        Merge two spiders, i.e. the pushout that glues them and adds their
        phases, returning the one that is kept: the one with more ports, so
        that a sequence of merges moves each port a logarithmic number of
        times.
        """
        if spider == other:
            return spider
        if len(self.incidence[spider]) + self.ports[spider] < len(
                self.incidence[other]) + self.ports[other]:
            spider, other = other, spider
        for j, side, position in self.incidence[other]:
            wires = list(self.box_wires[j][side])
            wires[position] = spider
            self.box_wires[j] = (tuple(wires), self.box_wires[j][1])\
                if side == 0 else (self.box_wires[j][0], tuple(wires))
            self.incidence[spider][j, side, position] = None
        if self.ports[other]:
            for wires in (self.dom_wires, self.cod_wires):
                wires[:] = [spider if s == other else s for s in wires]
        self.ports[spider] += self.ports[other]
        self.incidence[other], self.ports[other] = {}, 0
        if self.phases[other]:
            self.add_phase(spider, self.phases[other])
            self.phases[other] = 0
        self.spider_types[other], self.parent[other] = None, spider
        return spider

    def glues(self, pattern: Hypergraph, match: Match) -> bool:
        """
        The gluing conditions of :meth:`Hypergraph.glues`, read off the ports
        of each spider deleted.
        """
        spiders, boxes = match
        interface = set(pattern.dom_wires + pattern.cod_wires)
        inner = [image for spider, image in enumerate(spiders)
                 if spider not in interface]
        if len(set(inner)) < len(inner) or set(inner) & {
                spiders[spider] for spider in interface}:
            return False
        if any(self.ar.reduce_phase(phase) != self.phases[spiders[spider]]
               for spider, phase in enumerate(pattern.phases)
               if spider not in interface):
            return False
        matched = set(boxes)
        return not any(
            self.ports[image] or any(
                j not in matched for j, *_ in self.incidence[image])
            for image in inner)

    def substitute(
            self, left: Hypergraph, right: Hypergraph, match: Match
            ) -> list[int]:
        """
        Rewrite a match of a left-linear rule ``left, right`` in place, i.e.
        delete the image of ``left`` minus its boundary, then glue ``right``
        along its boundary, merging the spiders it identifies. A spider on
        the boundary loses the phase of ``left`` there and gains that of
        ``right``. The match is assumed to satisfy :meth:`glues`.

        The new boxes take the place of the lowest box deleted in the
        :attr:`ranks`, in the order of ``right``, and :meth:`reorder` mends
        each edge through a spider of the image that this leaves backward.

        Parameters:
            left : The left side of the rule, left-linear.
            right : Its right side, parallel to it.
            match : A match of ``left``.

        Returns the new boxes.
        """
        interface = left.dom_wires + left.cod_wires
        if len(set(interface)) < len(interface):
            raise AxiomError(messages.NOT_LEFT_LINEAR.format(left))
        spiders, boxes = match
        spiders = [self.find(spider) for spider in spiders]
        for j in boxes:
            self.remove_box(j)
        for spider in set(range(left.n_spiders)) - set(interface):
            self.spider_types[spiders[spider]] = None
            self.phases[spiders[spider]] = 0
        for spider in interface:
            if left.phases[spider]:
                self.add_phase(spiders[spider], -left.phases[spider])
        image = {}
        for k, spider in enumerate(right.dom_wires + right.cod_wires):
            host = spiders[interface[k]]
            image[spider] = self.merge(self.find(image[spider]), self.find(
                host)) if spider in image else self.find(host)
        for spider, (typ, phase) in enumerate(
                zip(right.spider_types, right.phases)):
            if spider not in image:
                image[spider] = self.add_spider(typ, phase)
            elif phase:
                self.add_phase(self.find(image[spider]), phase)
        new = [self.add_box(box, *(  # ty: ignore[invalid-argument-type]
            [self.find(image[spider]) for spider in wires]
            for wires in right.box_wires[i]),
            right.offsets[i])  # ty: ignore[too-many-positional-arguments]
            for i, box in enumerate(right.boxes)]
        ranks = self.ranks
        if ranks is None:
            return new
        if boxes:
            lowest = min(ranks[j] for j in boxes)
            for i, j in enumerate(new):
                ranks[j] = lowest + (i, )
        for spider in dict.fromkeys(self.find(s) for s in image.values()):
            ports = self.incidence[spider]
            for source, target in product(
                    [j for j, side, _ in ports if side == 1],
                    [j for j, side, _ in ports if side == 0]):
                self.reorder(source, target)
        return new

    def reorder(self, source: int, target: int) -> None:
        """
        Keep :attr:`ranks` a topological order once the box ``source`` writes
        into the box ``target``, by :cite:t:`PearceKelly06`: when ``target``
        ranks below ``source``, the boxes ranked between them that reach
        ``source`` and those that ``target`` reaches swap their ranks around,
        the first below the second, each in its own order.

        Example
        -------
        >>> from discopy.symmetric import Ty, Box
        >>> X = Ty("X")
        >>> f, g = Box("f", X, X), Box("g", X, X)
        >>> rewriter = Rewriter((f >> g).to_hypergraph())
        >>> rewriter.ranks = [(1, ), (0, )]
        >>> rewriter.reorder(0, 1)
        >>> rewriter.ranks
        [(0,), (1,)]
        """
        ranks = self.ranks
        if ranks is None or ranks[source] < ranks[target]:
            return
        lower, upper = ranks[target], ranks[source]
        moved = []
        for start, side in ((source, 0), (target, 1)):
            seen, todo = {start: None}, [start]
            while todo:
                found = dict.fromkeys(
                    k for spider in self.box_wires[todo.pop()][side]
                    for k, other, _ in self.incidence[spider]
                    if other != side and k not in seen
                    and lower < ranks[k] < upper)
                seen.update(found)
                todo += found
            moved += sorted(seen, key=ranks.__getitem__)
        for j, rank in zip(moved, sorted(ranks[j] for j in moved)):
            ranks[j] = rank

    def matches(self, left: Hypergraph, j: int) -> Iterator[Match]:
        """
        The matches of a pattern with one of its boxes sent to the box ``j``,
        injective over a symmetric category, and convex unless it is compact.
        """
        target = self.box_setoid(self.boxes[j])
        for i, box in enumerate(left.boxes):
            if box != self.boxes[j] and self.box_setoid(box) != target:
                continue
            for match in self.homomorphisms(
                    left, boxes={i: j}, injective=self.injective):
                if self.glues(left, match) and (
                        not self.convex or self.is_convex(match)):
                    yield match

    def normalize(self, *rules: Rule) -> int:
        """
        Rewrite with left-linear rules, each with at least one box on the
        left, until none applies, returning the number of steps: each box is
        tried once, and again whenever a step touches one of its spiders.

        Parameters:
            rules : The rules, each a pair of parallel hypergraphs.
        """
        for left, right in rules:
            if not left.boxes:
                raise AxiomError(messages.NOT_LEFT_LINEAR.format(left))
            if not left.is_parallel(right):
                raise AxiomError(messages.NOT_PARALLEL.format(left, right))
            left.assert_isrewritable()
            right.assert_isrewritable()
        todo, steps = dict.fromkeys(range(len(self.boxes))), 0
        while todo:
            j = next(iter(todo))
            del todo[j]
            if self.boxes[j] is None:
                continue
            for left, right in rules:
                match = next(self.matches(left, j), None)
                if match is None:
                    continue
                touched = [self.find(spider) for spider in match[0]]
                todo.update(dict.fromkeys(
                    self.substitute(left, right, match)))
                for spider in {self.find(spider) for spider in touched}:
                    if self.spider_types[spider] is not None:
                        todo.update(dict.fromkeys(self.neighbours(spider)))
                steps += 1
                break
        return steps

    def to_hypergraph(self) -> Hypergraph:
        """ The hypergraph rewritten so far. """
        spiders = [s for s, typ in enumerate(self.spider_types)
                   if typ is not None]
        index = {spider: i for i, spider in enumerate(spiders)}
        kept = [j for j, box in enumerate(self.boxes) if box is not None]
        wires = (
            tuple(index[s] for s in self.dom_wires),
            tuple(tuple(tuple(index[s] for s in side)
                        for side in self.box_wires[j]) for j in kept),
            tuple(index[s] for s in self.cod_wires))
        return self.ar(
            self.dom, self.cod, tuple(self.boxes[j] for j in kept),
            wires,  # ty: ignore[invalid-argument-type]
            tuple(self.spider_types[s] for s in spiders),
            tuple(self.offsets[j] for j in kept),
            tuple(self.phases[s] for s in spiders))


class Functor(cat.Functor):
    """
    A hypergraph functor applies ``ob_map`` to each spider type and
    ``ar_map`` to each box of a hypergraph while keeping its wiring
    untouched, i.e. it preserves spiders.

    Parameters:
        ob_map : Mapping from atomic types to atomic ``cod.ob``.
        ar_map : Mapping from boxes to arrows of ``cod``.
        cod : The codomain category.

    Note
    ----
    The boundary of the image is the tensor of the images of the spiders on
    the boundary wires, so that the functor applies to hypergraphs over any
    category: with ``cod=Function``, ``ob_map`` sends each atomic type to a
    Python type, embedded as an atomic :class:`monoidal.List`, and the
    boundary is the list of them. A composite object is mapped atom by atom
    the same way, so that a raw callable in ``ar_map`` is wrapped into an
    arrow of ``cod`` between the images of the boundary of its box.

    The scalar of a hypergraph that has one, e.g. a
    :class:`~discopy.quantum.zx.Hypergraph`, is kept when the hypergraphs of
    the codomain have one too, dropped otherwise.

    Example
    -------
    A hypergraph in a free symmetric category is mapped to a hypergraph of
    Python functions, which can then be evaluated directly by
    :meth:`Hypergraph.__call__` -- the swaps are absorbed into the wiring:

    >>> from discopy.symmetric import Ty, Box, Diagram
    >>> from discopy.python import Function
    >>> X = Ty("X")
    >>> f = Box("f", X @ X, X)
    >>> add = Function(lambda a, b: a + b, (int, int), int)
    >>> F = Functor({X: int}, {f: add}, cod=Function)
    >>> assert F(f.to_hypergraph())(1, 2) == 3
    >>> both = Diagram.swap(X, X) >> f
    >>> assert F(both.to_hypergraph())(1, 2) == 3
    """
    def __call__(self, other):
        if isinstance(other, ColouredMonoid) and not isinstance(
                other, cat.Arrow) and not other.is_atomic:
            return self.cod.ob().tensor(*map(self, other))
        if not isinstance(other, Hypergraph):
            return super().__call__(other)
        spider_types = tuple(map(self, other.spider_types))
        dom, cod = (
            self.cod.ob().tensor(*(spider_types[spider] for spider in wires))
            for wires in (other.dom_wires, other.cod_wires))
        boxes = tuple(map(self, other.boxes))
        result = getattr(self.cod, "Hypergraph", Hypergraph)[self.cod](
            dom, cod, boxes, other.wires, spider_types, other.offsets,
            other.phases)
        scalar = getattr(other, "scalar", None)
        return result if scalar is None or not hasattr(result, "scaled")\
            else result.scaled(scalar)
