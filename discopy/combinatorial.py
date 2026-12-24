
"""
An implementation of open `combinatorial maps
<https://en.wikipedia.org/wiki/Combinatorial_map>`_.
See :cite:`DelpeuchVicary22` for a comprehensive overview of combinatorial
maps in relation to string diagrams.

A combinatorial map is fully described by a pair of permutations :math:`v` and
:math:`e` acting on a set of ports :math:`P` (also called darts or
half-edges) where:

* :math:`v` is an arbitrary permutation whose decomposition induces a node for
  each cycle, giving an orientation on ports;
* :math:`e` is a fixpoint-free involution, hence its cycle decomposition
  only contains transpositions which are to be understood as wires of the map.

A map morphism from :math:`(P, v, e)` to :math:`(P', v', e')` is then defined
as a function :math:`f : P \\rightarrow P'` such that:

* :math:`f` defines a homomorphism of the underlying graph:
  :math:`e; f = f; e'`;
* :math:`f` respects orientation: :math:`v; f = f; v'`.

A map with every wire going down from a box output to a box input is the map
of a diagram in a monoidal category exactly when a line can sweep it down,
see :meth:`Map.sweep`, and a connected one is that diagram up to
interchange. Double-pushout rewriting of planar diagrams is then done on
maps, see :meth:`Map.rewrite`: a match is a homomorphism of maps whose image
can be cut out of the plane without crossing a wire.

Summary
-------

.. autosummary::
    :template: class.rst
    :nosignatures:
    :toctree:

    PortKind
    Port
    Map
"""

from __future__ import annotations

import operator
import shutil
import subprocess
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from enum import StrEnum
from functools import cached_property, reduce
from inspect import isclass
from io import BytesIO
from itertools import accumulate, product
from math import inf, lcm
from numbers import Integral
from typing import TYPE_CHECKING, Literal, Self

from discopy import cat, messages
from discopy import cospan
from discopy.abc import (
    BalancedCategory,
    BraidedCategory,
    ComarkovCategory,
    CompactCategory,
    HypergraphCategory,
    MarkovCategory,
    PivotalCategory,
    Pregroup,
    RigidCategory,
    SpacialCategory,
    SymmetricCategory,
    TracedCategory,
)
from discopy.testable import (
    Equation, Equation as AbstractEquation, Serialisable, TestableGeneric,
    axiom)
from discopy.cat import Ob, Sum
from discopy.python.finset import Permutation
from discopy.utils import (
    AxiomError,
    assert_isatomic,
    assert_istraceable,
    assert_isinstance,
    classproperty,
    factory_name,
    from_tree,
    resolve_factory,
    get_origin,
    unbiased,
)

if TYPE_CHECKING:
    from discopy.monoidal import Box, Diagram, Match, Ty


class PortKind(StrEnum):
    """ The four kinds of ports in a :class:`Map`. """

    INPUT = "input"
    OUTPUT = "output"
    DOM = "dom"
    COD = "cod"

    @property
    def is_negative(self) -> bool:
        """ Whether the port is a box input or map output. """
        return self == "dom" or self == "output"

    @property
    def is_positive(self) -> bool:
        """ Whether the port is a map input or box output. """
        return self == "input" or self == "cod"

    @property
    def is_boundary(self) -> bool:
        """ Whether the port belongs to the map boundary. """
        return self == "input" or self == "output"

    @property
    def is_input(self) -> bool:
        """ Whether the port is drawn on the input side. """
        return self == "input" or self == "dom"

    @property
    def is_output(self) -> bool:
        """ Whether the port is drawn on the output side. """
        return self == "cod" or self == "output"


@dataclass(frozen=True)
class Port:
    """
    A port in a combinatorial map.

    Parameters:
        kind : The kind of boundary or box port.
        i : The position within its boundary or box side.
        obj : The type carried by the port.
        depth : The box index, with inputs at ``-inf`` and outputs at ``+inf``.
        side : The vertical side on which the port is drawn.
    """
    kind: PortKind
    i: int
    obj: Ob
    depth: float
    side: Literal["up", "down"]


class Map[category](
        CompactCategory, TestableGeneric,
        Serialisable):
    r"""
    An open combinatorial map, i.e. a diagram represented as a bijection
    between its ports.

    Contrary to the abstract definition, which has unstructured nodes arising
    from the given orientation permutation, we take DisCoPy boxes as nodes and
    derive a canonical clockwise port orientation on boxes: every box of arity
    :math:`m` and coarity :math:`n` maps to a :math:`(m+n)`-cycle in the
    generated permutation, consisting of contiguous port indices.
    Additionally, we allow two kinds of scalars:

    * `scalar loops` arising from composing cups and caps, parametrized by an
      atomic type;
    * `scalar boxes`, i.e. boxes with empty domain and codomain

    As for the open structure, we represent the map boundary by a virtual apex
    node, whose signature is the dagger of the that of the overall map.

    By default, `Map` defines the free compact category over a set of boxes,
    but we also want to be able to encode weaker structure, disallowing cups
    and caps or even traced structure altogether.
    We therefore further distinguish port sides by assigning a negative
    polarity on domain ports and a positive polarity on codomain ports
    by equipping the map with a polarity assignment
    :math:`m : P \rightarrow \{-1, +1\}`.

    Following :class:`Hypergraph`, the map is parametrised by a category.
    The functor used by :meth:`from_diagram` is read from
    ``category.Functor``; :meth:`Diagram.to_map` parameterises
    ``Map`` with the concrete diagram category automatically.
    A map is always compact, whatever the category that hosts it, so that
    every compact operation is available when manipulating maps. It is
    :meth:`to_diagram` that needs the structure of ``category``:

    * cups and caps, i.e. same-polarity pairings :math:`e; m = m` (see
      :attr:`is_monogamous`), are made explicit by :meth:`make_monogamous`,
      which needs a category with cups and caps;
    * traces, i.e. cycles and loops (see :attr:`is_acyclic`), are made
      explicit by :meth:`make_causal`, which needs a traced category.

    Parameters:
        dom : The domain of the map.
        cod : The codomain of the map.
        boxes : The boxes inside the map.
        edges : A fixpoint-free involution on ports.
        loops : The types of closed wire components with no ports, a
            multiset stored sorted by ``repr``, so that maps compare their
            loops whatever order they closed in.
        check : Whether to :meth:`validate` the involution and the wire types.

    Example
    -------
    >>> from discopy.compact import Ty, Box, Map
    >>> from discopy.python.finset import Permutation
    >>> X, Y, Z = map(Ty, "XYZ")
    >>> f, g = map(Map.from_box, [
    ...     Box("f", X @ Y, X @ Z),
    ...     Box("g", Z @ Z, Z),
    ... ])
    >>> cm = f @ Z >> X @ g
    >>> # apex: 10 : X, 11 : Z ⊢ 2 : X, 1 : Y, 0 : Z
    >>> # f:    3 : X, 4 : Y ⊢ 6 : X, 5 : Z
    >>> # g:    7 : Z, 8 : Z ⊢ 9 : Z
    >>> cm.edges == Permutation.from_cycles([
    ...     (0, 3), (1, 4), (2, 8), (5, 7), (6, 10), (9, 11)], 12)
    True
    >>> cm.orientation == Permutation.from_cycles([
    ...     (2, 1, 0, 10, 11), (3, 4, 5, 6), (7, 8, 9)], 12)
    True
    >>> cm.draw(
    ...     doctest="docs/_static/combinatorial/simple-cmap.dot",
    ...     port_indices=True,
    ...     show=False,
    ... )

    .. graphviz:: /_static/combinatorial/simple-cmap.dot
        :align: center

    Swaps affect the edge permutation but leave the vertex permutation
    fixed:

    >>> f, g = map(Map.from_box, [
    ...     Box("f", X @ Y, Z @ X),
    ...     Box("g", Z @ Z, Z),
    ... ])
    >>> cm = (f >> Map.swap(Z, X)) @ Z >> X @ g
    >>> cm.draw(
    ...     doctest="docs/_static/combinatorial/swapped-cmap.dot",
    ...     port_indices=True,
    ...     show=False,
    ... )

    .. graphviz:: /_static/combinatorial/swapped-cmap.dot
        :align: center
    """
    has_dagger = True

    @classmethod
    def checked_params(cls) -> tuple:
        """
        The free symmetric and compact categories, the ones a map is the
        coherence theorem of.
        """
        # pylint: disable-next=import-outside-toplevel  # they import this
        from discopy import compact, symmetric
        return (symmetric.Diagram, compact.Diagram)

    functor = classproperty(lambda cls: cls.category.Functor)
    ob = classproperty(lambda cls: cls.category.ob)

    dom: "Ty"
    cod: "Ty"
    loops: "tuple[Ty, ...]"
    edges: Permutation

    @axiom
    def cmap_roundtrip(cls, term: Self) -> AbstractEquation[Self]:
        """
        A map reads back from the diagram it decodes to, up to the order of
        its boxes, i.e. as a hypergraph, see :meth:`Equation`.
        """
        return cls.Equation(term.to_diagram().to_map(), term)

    def __init__(
            self, dom: "Ty", cod: "Ty", boxes: "tuple[Box, ...]",
            edges: Iterable[int],
            loops: "tuple[Ty, ...]" = (), *, check: bool = True):
        cast = self.category.ob.cast
        dom, cod, loops = cast(dom), cast(cod), tuple(map(cast, loops))
        assert_isinstance(dom, self.category.ob)
        assert_isinstance(cod, self.category.ob)
        for box in boxes:
            assert_isinstance(box, self.category)
        for loop in loops:
            assert_isatomic(loop, self.category.ob)
        self.dom, self.cod, self.boxes = dom, cod, tuple(boxes)
        self.loops = tuple(sorted(loops, key=repr))

        self.edges = Permutation(edges, self.n_ports)
        if check:
            self.validate()

    @cached_property
    def ports(self) -> list[Port]:
        """ The ports in canonical orientation order. """
        def port(kind, i, obj, depth):
            if not kind.is_boundary:
                depth += 0.5 if kind.is_input else -0.5
            return Port(
                kind, i=i, obj=obj, depth=depth,
                side="up" if kind.is_input else "down")

        inputs = [port(PortKind.INPUT, i=i, obj=obj, depth=-inf)
                  for i, obj in enumerate(self.dom)]
        box_ports = reduce(operator.iadd, [
            [
              port(kind, i=i, obj=obj, depth=depth)
              for i, obj in indexed_typ
            ]
            for depth, box in enumerate(self.boxes)
            for kind, indexed_typ in [
                (PortKind.DOM, tuple(enumerate(box.dom))),
                (PortKind.COD, tuple(reversed(tuple(enumerate(box.cod)))))
            ]
        ], [])
        outputs = [port(PortKind.OUTPUT, i=i, obj=obj, depth=inf)
                   for i, obj in enumerate(self.cod)]
        return inputs + box_ports + outputs

    @property
    def n_ports(self) -> int:
        """ The number of ports. """
        return len(self.dom) + sum(
            len(box.dom) + len(box.cod) for box in self.boxes) + len(self.cod)

    @cached_property
    def _box_port_indices(self) -> tuple[tuple[int, ...], ...]:
        """ The consecutive port indices belonging to each box. """
        result, start = [], len(self.dom)
        for box in self.boxes:
            stop = start + len(box.dom) + len(box.cod)
            result.append(tuple(range(start, stop)))
            start = stop
        return tuple(result)

    @staticmethod
    def logical_order(arity: int, coarity: int) -> tuple[int, ...]:
        """
        The offsets of the ports of a box in logical order, i.e. its domain
        ports followed by its codomain ports, within the clockwise order
        which stores the codomain ports reversed.

        Parameters:
            arity : The number of domain ports.
            coarity : The number of codomain ports.

        Example
        -------
        >>> Map.logical_order(2, 3)
        (0, 1, 4, 3, 2)
        """
        return tuple(range(arity)) + tuple(
            reversed(range(arity, arity + coarity)))

    @property
    def faces(self) -> Permutation:
        """ The face permutation, computed as ``edges ; orientation``. """
        return self.edges.then(self.orientation)

    @property
    def n_vertices(self) -> int:
        """ The number of vertices, including the boundary apex if present. """
        return len(self.boxes) + bool(len(self.dom) or len(self.cod))

    @property
    def n_edges(self) -> int:
        """ The number of edges. """
        return self.n_ports // 2 + len(self.loops)

    @property
    def n_faces(self) -> int:
        """ The number of faces, including closed scalar components. """
        portless_boxes = sum(
            not len(box.dom) and not len(box.cod) for box in self.boxes)
        cycles = tuple(self.faces.cycles())
        return len(cycles) + portless_boxes + len(self.loops)

    @property
    def euler_characteristic(self) -> int:
        """
        Euler characteristic ``V - E + F`` with boundary at infinity.

        For maps with non-empty domain or codomain, the input and output ports
        are treated as one virtual boundary/apex, ordered clockwise as inputs
        left-to-right followed by outputs right-to-left. Fully closed maps have
        no boundary apex.

        >>> from discopy.symmetric import Ty, Box, Swap
        >>> X, Y, Z = map(Ty, "XYZ")
        >>> f = Box("f", X @ Y, Z)
        >>> f.to_map().euler_characteristic
        2
        >>> (Swap(Y, X) >> f).to_map().euler_characteristic
        0
        """
        if len(self.connected_components) != 1:
            raise ValueError(messages.NOT_CONNECTED.format(self))
        if not self.n_ports and not self.boxes and not self.loops:
            return 2
        return self.n_vertices - self.n_edges + self.n_faces

    @property
    def is_scalar(self) -> bool:
        """
        Whether the map is a scalar, i.e. an endomorphism of the unit.

        Scalars are the maps with no boundary, so they are closed under
        tensor:

        >>> from discopy.compact import Ty, Box, Map
        >>> X = Ty("X")
        >>> loop = Map.caps(X.r, X) >> Map.cups(X.r, X)
        >>> box = Box("s", Ty(), Ty()).to_map()
        >>> assert loop.is_scalar and box.is_scalar
        >>> assert (loop @ box).is_scalar
        >>> assert not Map.id(X).is_scalar
        """
        return not self.dom and not self.cod

    @property
    def genus(self) -> int:
        r"""
        The genus of a connected map, i.e. the number of handles of the
        smallest orientable surface it embeds in without crossings.

        This is :math:`(2 - \chi) / 2` for the Euler characteristic
        :math:`\chi` of :attr:`euler_characteristic`, which it defers to and
        which raises :class:`ValueError` on a map that is not connected.

        A map with no vertex, i.e. a loop, has genus zero: a circle does
        embed in the sphere, but Euler's formula only counts it once a
        vertex has subdivided it, which a loop by definition has not. This
        is the only degenerate case -- a closed map is a scalar and has a
        genus like any other.

        >>> from discopy.symmetric import Ty, Box, Swap
        >>> X, Y, Z = map(Ty, "XYZ")
        >>> f = Box("f", X @ Y, Z)
        >>> f.to_map().genus
        0
        >>> (Swap(Y, X) >> f).to_map().genus
        1
        """
        characteristic = self.euler_characteristic
        return 0 if not self.n_vertices else (2 - characteristic) // 2

    @property
    def is_planar(self) -> bool:
        """
        Whether the combinatorial map is planar, i.e. all of its components
        have :attr:`genus` zero.
        """
        return all(
            component.genus == 0
            for component in self.connected_components)

    @property
    def orientation(self) -> Permutation:
        """
        The closed orientation permutation.

        The first cycle is the boundary apex, when the boundary is non-empty.
        Each following non-empty cycle is the contiguous port interval of a
        box in canonical order: domain ports, then codomain ports.

        >>> from discopy.compact import Ty, Box, Map
        >>> from discopy.python.finset import Permutation
        >>> X, Y, Z = map(Ty, "XYZ")
        >>> f, g = Box("f", X @ Y, X @ Z), Box("g", Z @ Z, Z)
        >>> cm = (f @ Z >> X @ g).to_map()
        >>> assert cm.orientation == Permutation.from_cycles([
        ...     (2, 1, 0, 10, 11), # boundary
        ...     (3, 4, 5, 6),      # f
        ...     (7, 8, 9),         # g
        ... ], 12), f"got {cm.orientation.cycles()!r}"
        """
        boundary = (self.boundary_cycle, ) if self.boundary_cycle else ()
        return Permutation.from_cycles(
            boundary + self._box_port_indices, len(self.ports))

    @property
    def boundary_cycle(self) -> tuple[int, ...]:
        """ The clockwise cycle of the virtual boundary apex. """
        inputs = tuple(range(len(self.dom)))
        outputs = tuple(range(self.n_ports - len(self.cod), self.n_ports))
        return tuple(reversed(inputs)) + outputs

    def validate(self):
        """ Validate the edges involution and the types of each wire. """
        ports = self.ports
        if not self.edges.is_fixpoint_free_involution():
            raise ValueError(messages.NOT_AN_INVOLUTION.format(self.edges))

        for i, j in enumerate(self.edges):
            if i > j:
                continue
            type(self).validate_wire(ports[i], ports[j])

    @classmethod
    def assert_isrigid(cls):
        """ Assert that :attr:`category` has cups and caps. """
        if not issubclass(cls.category, RigidCategory):
            raise AxiomError(messages.NOT_RIGID.format(
                factory_name(cls.category)))

    @classmethod
    def assert_istraced(cls):
        """ Assert that :attr:`category` has traces. """
        if not issubclass(cls.category, TracedCategory):
            raise AxiomError(messages.NOT_TRACED.format(
                factory_name(cls.category)))

    @property
    def connected_components(self) -> list[Self]:
        """ The connected components, with the boundary component first. """
        if not self.n_ports:
            # Avoid recursively rebuilding the same portless component.
            if len(self.boxes) + len(self.loops) <= 1:
                return [self]
            components = [
                type(self)(self.ob(), self.ob(), (box, ), (), check=False)
                for box in self.boxes]
            components += [
                type(self)(
                    self.ob(), self.ob(), (), (), loops=(loop, ), check=False)
                for loop in self.loops]
            return components

        component_of = self.edges.coequalizer(self.orientation)
        boundary = set(range(len(self.dom))) | set(range(
            self.n_ports - len(self.cod), self.n_ports))
        boundary_component = component_of[next(iter(boundary))]\
            if boundary else None

        ports_by_component: dict[int, list[int]] = {}
        for port, component in component_of.items():
            ports_by_component.setdefault(component, []).append(port)

        boxes_by_component: dict[int, list[tuple[int, Box]]] = {}
        portless_boxes: list[Box] = []
        for box_index, box in enumerate(self.boxes):
            box_ports = self._box_port_indices[box_index]
            if not box_ports:
                portless_boxes.append(box)
                continue
            component = component_of[box_ports[0]]
            boxes_by_component.setdefault(component, []).append((
                box_index, box))

        if len(ports_by_component) == 1 and not portless_boxes\
                and not self.loops:
            return [self]

        def make_component(component: int) -> Self:
            dom = self.dom if component == boundary_component else self.ob()
            cod = self.cod if component == boundary_component else self.ob()
            boxes = tuple(box for _, box in boxes_by_component.get(
                component, ()))

            kept_ports = []
            if component == boundary_component:
                kept_ports += list(range(len(self.dom)))
            for box_index, _ in boxes_by_component.get(component, ()):
                kept_ports += list(self._box_port_indices[box_index])
            if component == boundary_component:
                kept_ports += list(range(
                    self.n_ports - len(self.cod), self.n_ports))
            mapping = {old: new for new, old in enumerate(kept_ports)}
            edges = Permutation.from_transpositions(
                ((mapping[i], mapping[j])
                 for i, j in enumerate(self.edges)
                 if i < j and i in mapping and j in mapping),
                len(kept_ports))
            return type(self)(dom, cod, boxes, edges, check=False)

        ordered_components = sorted(
            ports_by_component,
            key=lambda component: (
                component != boundary_component,
                min(ports_by_component[component])))
        components = [make_component(component)
                      for component in ordered_components]
        components += [
            type(self)(self.ob(), self.ob(), (box, ), (), check=False)
            for box in portless_boxes]
        components += [
            type(self)(
                self.ob(), self.ob(), (), (), loops=(loop, ), check=False)
            for loop in self.loops]
        return components

    def splice(
            self, edges: Permutation,
            glue: Permutation,
            ports: list[Port]) -> tuple[Permutation, tuple]:
        """
        Compute the edges and scalars created by a gluing operation.
        """
        components = edges.coequalizer(glue)
        removed = {port for port in range(len(glue)) if glue[port] != port}
        removed_by_component: dict[int, list[int]] = {}
        for port in removed:
            removed_by_component.setdefault(components[port], []).append(port)
        kept = [i for i in range(len(edges)) if i not in removed]
        mapping = {old: new for new, old in enumerate(kept)}
        surviving: dict[int, list[int]] = {}
        for port, component in components.items():
            if port not in removed:
                surviving.setdefault(component, []).append(port)

        edge_pairs = [
            tuple(sorted(mapping[port] for port in ports))
            for ports in surviving.values() if len(ports) == 2]
        scalars, scalar_components = [], set()
        for component, removed_ports in removed_by_component.items():
            if component in surviving or component in scalar_components:
                continue
            scalar = ports[removed_ports[0]].obj
            scalar = scalar if isinstance(scalar, self.category.ob)\
                else self.ob(scalar)
            scalars.append(
                scalar.r if getattr(scalar, "z", 0) % 2 else scalar)
            scalar_components.add(component)
        return (
            Permutation.from_transpositions(edge_pairs, len(kept)),
            tuple(scalars)
        )

    @classmethod
    def validate_equal_types(cls, source: Port, target: Port):
        """ Validate a wire between equal types. """
        if not source.obj == target.obj:
            raise AxiomError(messages.NOT_ADJOINT.format(
                source.obj, target.obj))

    @classmethod
    def validate_adjoint_types(cls, source: Port, target: Port):
        """
        Validate a wire between adjoint types, i.e. a cup or a cap, its ends
        in logical order as :meth:`make_monogamous` reads them, a box's
        outputs left to right: the right end of a cup is the right adjoint
        of its left end, the left end of a cap is the right adjoint of its
        right end.

        >>> from discopy.rigid import Ty, Diagram
        >>> X = Ty("X")
        >>> print(Map[Diagram](Ty(), X @ X.l, (), (1, 0)).to_diagram())
        Cap(X, X.l)
        >>> Map[Diagram](Ty(), X.l @ X, (), (1, 0))
        Traceback (most recent call last):
        ...
        discopy.utils.AxiomError: X is not the left adjoint of X.l, ...
        """
        source, target = sorted(
            (source, target), key=lambda port: (port.depth, port.i))
        left, right = (source.obj, target.obj) if source.kind.is_positive\
            else (target.obj, source.obj)
        if not hasattr(left, "r"):
            raise AxiomError(messages.NOT_ADJOINT.format(left, right))
        cospan.hypergraph.Hypergraph.assert_isadjoint(left, right)

    @classmethod
    def validate_wire(cls, source: Port, target: Port):
        """
        Validate type compatibility for a wire between two ports.

        Raises:
            AxiomError : If the types or orientations are incompatible.
        """
        if source.kind.is_positive and target.kind.is_negative:
            cls.validate_equal_types(source, target)
        elif target.kind.is_positive and source.kind.is_negative:
            cls.validate_equal_types(target, source)
        else:
            cls.validate_adjoint_types(source, target)

    @property
    def is_monogamous(self) -> bool:
        """
        Checks monogamy, i.e. every wire connects a positive to a negative
        port, so that the map has no cups or caps. This is the analogue of
        :attr:`Hypergraph.is_monogamous`, in which case the map lives in a
        traced category.

        >>> from discopy.compact import Ty, Map
        >>> X = Ty("X")
        >>> assert Map.id(X).is_monogamous
        >>> assert not Map.cups(X, X.r).is_monogamous
        """
        ports = self.ports
        return all(
            ports[i].kind.is_positive != ports[j].kind.is_positive
            for i, j in enumerate(self.edges) if i < j)

    @property
    def box_edges(self) -> Iterable[tuple[int, int]]:
        """
        The directed wires from the codomain of a box to the domain of
        another, as pairs of source and target port indices.
        """
        ports = self.ports
        for i, j in enumerate(self.edges):
            if i > j:
                continue
            source, target = (i, j) if ports[i].kind.is_positive else (j, i)
            if ports[source].kind == PortKind.COD\
                    and ports[target].kind == PortKind.DOM:
                yield source, target

    @cached_property
    def box_ranks(self) -> tuple[int, ...] | None:
        """
        The rank of each box, i.e. the longest directed path of
        :attr:`box_edges` that reaches it, or ``None`` if there is a cycle.
        """
        ports = self.ports
        dependents = [[] for _ in self.boxes]
        indegree = [0] * len(self.boxes)
        for source, target in self.box_edges:
            i = int(ports[source].depth + 0.5)
            j = int(ports[target].depth - 0.5)
            dependents[i].append(j)
            indegree[j] += 1
        ranks = [0] * len(self.boxes)
        ready = [i for i, degree in enumerate(indegree) if not degree]
        seen = 0
        while ready:
            source = ready.pop()
            seen += 1
            for target in dependents[source]:
                ranks[target] = max(ranks[target], ranks[source] + 1)
                indegree[target] -= 1
                if not indegree[target]:
                    ready.append(target)
        return tuple(ranks) if seen == len(self.boxes) else None

    @property
    def is_acyclic(self) -> bool:
        """
        Whether the directed wiring has no cycles or scalar loops, i.e.
        whether :attr:`box_edges` admits a topological sort.

        >>> from discopy.compact import Ty, Box
        >>> X = Ty("X")
        >>> f = Box("f", X, X).to_map()
        >>> assert f.is_acyclic
        >>> assert not f.trace().is_acyclic
        """
        return not self.loops and self.box_ranks is not None

    @property
    def is_topologically_ordered(self) -> bool:
        """
        Whether every directed wire points forward in the box order, i.e.
        every wire from the codomain of a box to the domain of another goes
        to a box of greater :attr:`Port.depth`.

        >>> from discopy.compact import Ty, Box
        >>> X = Ty("X")
        >>> f, g = Box("f", X, X), Box("g", X, X)
        >>> assert (f.to_map() >> g.to_map()).is_topologically_ordered
        >>> snakes = f.transpose(left=True) >> g.transpose(left=True)
        >>> assert not snakes.to_map().is_topologically_ordered
        """
        ports = self.ports
        return all(
            int(ports[i].depth + 0.5) < int(ports[j].depth - 0.5)
            for i, j in self.box_edges)

    def reorder(self, order: Iterable[int]) -> "Map":
        """ Relabel ports to put boxes in the given order. """
        order = tuple(order)
        boxes = tuple(self.boxes[i] for i in order)
        mapping = list(range(self.n_ports))
        start = len(self.dom)
        for old in order:
            old_ports = self._box_port_indices[old]
            for source, target in zip(
                    old_ports, range(start, start + len(old_ports))):
                mapping[source] = target
            start += len(old_ports)
        edges = self.edges.conjugate(Permutation(mapping))
        return type(self)(
            self.dom, self.cod, boxes, edges,
            loops=self.loops, check=False)

    def topological_order(self) -> "Map":
        """
        Reorder the boxes so that every directed wire points forward.

        This relabels the box order without touching the wiring. It is the
        identity on :attr:`is_causal` maps.

        Raises:
            AxiomError : If the map has a directed cycle, i.e. it is not
                :attr:`is_acyclic`, so that no such order exists.

        >>> from discopy.compact import Ty, Box
        >>> X = Ty("X")
        >>> f, g = Box("f", X, X), Box("g", X, X)
        >>> snakes = (f.transpose(left=True) >> g.transpose(left=True))
        >>> assert not snakes.to_map().is_topologically_ordered
        >>> assert snakes.to_map().topological_order().boxes == (g, f)
        >>> ordered = (f.to_map() >> g.to_map()) @ f.to_map()
        >>> assert ordered.topological_order() is ordered
        >>> f.to_map().trace().topological_order()
        Traceback (most recent call last):
        ...
        discopy.utils.AxiomError: ... has a directed cycle, ...
        """
        ranks = self.box_ranks
        if ranks is None:
            raise AxiomError(messages.NOT_ACYCLIC.format(self))
        if self.is_topologically_ordered:
            return self
        return self.reorder(tuple(sorted(
            range(len(self.boxes)), key=lambda i: (ranks[i], i))))

    @property
    def is_causal(self) -> bool:
        """
        Checks causality, i.e. the map is :attr:`is_monogamous` with no
        loops and :attr:`is_topologically_ordered`, which implies
        :attr:`is_acyclic`. A causal map lives in a symmetric category,
        i.e. it can be drawn using only swaps.

        >>> from discopy.compact import Ty, Box, Map
        >>> X = Ty("X")
        >>> f = Box("f", X, X).to_map()
        >>> assert (f >> f).is_causal
        >>> assert not f.trace().is_causal
        >>> assert not Map.cups(X, X.r).is_causal
        """
        return not self.loops and self.is_monogamous\
            and self.is_topologically_ordered

    def __repr__(self):
        return factory_name(type(self))\
            + f"(dom={self.dom!r}, cod={self.cod!r}, " \
              f"boxes={self.boxes!r}, edges={tuple(self.edges)!r}, " \
              f"loops={self.loops!r})"

    def __eq__(self, other: object):
        return isinstance(other, Map) and (
            self.dom, self.cod, self.boxes, self.edges, self.loops
        ) == (
            other.dom, other.cod, other.boxes, other.edges, other.loops)

    def __hash__(self):
        return hash((
            self.dom, self.cod, self.boxes, self.edges, self.loops))

    def to_tree(self) -> dict:
        """
        Serialise a map, with the name of its category.

        >>> from discopy.utils import dumps, loads
        >>> from discopy.compact import Ty, Box, Map
        >>> X = Ty("X")
        >>> cmap = Map.caps(X, X.r) >> Box("f", X, X).to_map() @ X.r
        >>> assert loads(dumps(cmap)) == cmap
        """
        return {
            "factory": factory_name(get_origin(type(self))),
            "category": factory_name(self.category),
            "dom": self.dom.to_tree(),
            "cod": self.cod.to_tree(),
            "boxes": [box.to_tree() for box in self.boxes],
            "edges": [int(i) for i in self.edges],
            "loops": [loop.to_tree() for loop in self.loops]}

    @classmethod
    def from_tree(cls, tree: dict) -> "Map":
        """ Decode a serialised map, see :meth:`to_tree`. """
        factory = cls[resolve_factory(tree["category"])]
        return factory(
            from_tree(tree["dom"]), from_tree(tree["cod"]),
            tuple(map(from_tree, tree["boxes"])), tree["edges"],
            loops=tuple(map(from_tree, tree["loops"])))

    @classmethod
    def Equation(cls, *terms: "Map", **params) -> AbstractEquation:
        """
        The equation of a law, compared up to isomorphism by the hypergraphs
        of its terms: equality of maps compares their boxes and loops in the
        order they are listed, which composition and tensor permute.

        >>> from discopy.symmetric import Ty, Box, Map
        >>> X = Ty("X")
        >>> f, g = (Box(name, Ty(), X).to_map() for name in "fg")
        >>> assert f @ g != g @ f >> Map.swap(X, X)
        >>> assert Map.Equation(f @ g, g @ f >> Map.swap(X, X))
        """
        return Equation(*terms, **params, up_to=cls.to_hypergraph)

    @classmethod
    def id(cls, dom=None) -> "Map":
        """ The identity map, with each input wired to its output. """
        dom = cls.ob() if dom is None else dom
        n_ports = 2 * len(dom)
        edge = Permutation.from_transpositions(
            ((i, i + len(dom)) for i in range(len(dom))), n_ports)
        return cls(dom, dom, (), edge, check=False)

    @classmethod
    def strategy(  # pylint: disable=too-many-arguments  # keyword-only bounds
            cls, *, types=None, dom=None, cod=None, min_leaves=None,
            max_leaves=4, max_loops=None):
        """
        Generate maps of :attr:`category` by drawing their edge involution,
        which pairs ports of different kinds with equal types, and ports of
        the same kind with adjoint types when the category is compact: this
        is the wiring :meth:`Hypergraph.strategy` samples for a symmetric or a
        compact category, which the map reads off with
        :meth:`Hypergraph.to_map`.

        A map is how the coherence theorem of a symmetric or compact category
        is sampled: a planar diagram has an orientation that a map does not
        record, and a Markov or hypergraph category has spiders that a map
        cannot draw, so their maps are not generated.

        Parameters:
            types : A strategy for the types of boxes and boundaries.
            dom : The domain, sampled from ``types`` if ``None``.
            cod : The codomain, sampled from ``types`` if ``None``.
            min_leaves : The minimum number of boxes.
            max_leaves : The maximum number of boxes, not counting the
                balancing box of :meth:`Hypergraph.strategy`.
            max_loops : The maximum number of scalar loops, see
                ``max_scalars`` in :meth:`Hypergraph.strategy`.

        Example
        -------
        >>> from hypothesis import find
        >>> from discopy.compact import Ty, Diagram
        >>> X = Ty("X")
        >>> cmap = find(
        ...     Map[Diagram].strategy(dom=X, cod=X),
        ...     lambda m: not m.is_monogamous)
        >>> assert (cmap.dom, cmap.cod) == (X, X)
        """
        if cls.category is None\
                or not issubclass(cls.category, SymmetricCategory)\
                or issubclass(cls.category, MarkovCategory):
            raise NotImplementedError(
                f"No strategy implemented for {factory_name(cls)}.")
        graphs = cospan.hypergraph.Hypergraph[cls.category].strategy(
            types=types, dom=dom, cod=cod, min_leaves=min_leaves,
            max_leaves=max_leaves, max_scalars=max_loops)
        # a strategy, which pylint infers as a hypergraph
        # pylint: disable-next=no-member
        return graphs.map(lambda graph: graph.to_map())

    @classmethod
    def from_box(cls, box: "Box") -> "Map":
        """ Embed a box, wiring its boundary to fresh box ports. """
        left = len(box.dom)
        right = len(box.cod)
        n_ports = 2 * (left + right)
        edge = Permutation.from_transpositions(
            [(i, left + i) for i in range(left)]
            + [(2 * left + right - i - 1, 2 * left + right + i)
               for i in range(right)],
            n_ports)
        return cls(box.dom, box.cod, (box, ), edge, check=False)

    @classmethod
    def from_glued(cls, dom: "Ty", cod: "Ty",
                   images: "Iterable[tuple[Map, int]]") -> "Map":
        """
        Glue a sequence of maps onto a scan of open wires, in one pass.

        Each wire of the result is a connected component of the wires of the
        ``images``, computed by union-find as they are glued. This is the
        colimit of the diagram of gluings, i.e. the same map as the iterated
        :meth:`then` of the ``images`` whiskered at their offsets, but built
        once rather than rebuilt at every step.

        Parameters:
            dom : The domain of the result.
            cod : The codomain of the result.
            images : Each map to glue, together with the offset at which its
                domain meets the scan.

        >>> from discopy.compact import Ty, Box, Map
        >>> X = Ty("X")
        >>> f, g = map(Map.from_box, [Box("f", X, X), Box("g", X, X)])
        >>> Map.from_glued(X, X, [(f, 0), (g, 0)]) == f >> g
        True
        >>> Map.from_glued(Ty(), Ty(), [
        ...     (Map.caps(X.r, X), 0), (Map.cups(X.r, X), 0)]).loops == (X, )
        True
        """
        wires, ends, origins = [], [], []

        def fresh(origin=None):
            wires.append(len(wires))
            ends.append([])
            origins.append(origin)
            return len(wires) - 1

        def find(wire):
            while wires[wire] != wire:
                wires[wire] = wires[wires[wire]]
                wire = wires[wire]
            return wire

        def union(source, target):
            source, target = sorted([find(source), find(target)])
            if source != target:
                ends[source] += ends[target]
                wires[target] = source

        scan = []
        for i in range(len(dom)):
            scan.append(fresh())
            ends[scan[i]].append(i)
        boxes, loops, start = (), (), len(dom)
        for image, offset in images:
            arity, coarity = len(image.dom), len(image.cod)
            local = {}
            for source, target in enumerate(image.edges):
                if source <= target:
                    local[source] = local[target] = fresh((image, source))
            for port in range(arity, image.n_ports - coarity):
                ends[find(local[port])].append(start + port - arity)
            for i in range(arity):
                union(scan[offset + i], local[i])
            scan[offset:offset + arity] = [
                local[image.n_ports - coarity + i] for i in range(coarity)]
            boxes, loops = boxes + image.boxes, loops + image.loops
            start += image.n_ports - arity - coarity
        for i, wire in enumerate(scan):
            ends[find(wire)].append(start + i)

        edges = list(range(start + len(cod)))
        for wire in {find(wire) for wire in range(len(wires))}:
            if not ends[wire]:
                image, source = origins[wire]
                loop = image.ports[source].obj
                loop = loop if isinstance(loop, cls.category.ob)\
                    else cls.ob(loop)
                loops = loops + (
                    loop.r if getattr(loop, "z", 0) % 2 else loop, )
            else:
                source, target = ends[wire]
                edges[source], edges[target] = target, source
        return cls(dom, cod, boxes, edges, loops=loops)

    @classmethod
    def from_wiring(cls, boxes: tuple, wires, loops: tuple = ()) -> "Map":
        """
        A closed map given by boxes and wires between pairs ``(box_index,
        port_position)``, where the position counts the domain ports of the
        box followed by its codomain ports, in :meth:`logical_order`.

        Parameters:
            boxes : The boxes of the map.
            wires : Pairs of ``(box_index, port_position)`` pairs.
            loops : The types of the closed components with no ports.

        Raises:
            ValueError : If a wire names a box or a port that does not exist,
                or if a port is left unwired or wired twice.

        Example
        -------
        >>> from discopy.symmetric import Ty, Box, Map
        >>> X = Ty("X")
        >>> f, g = Box("f", X, X @ X), Box("g", X @ X, X)
        >>> cm = Map.from_wiring((f, g), [
        ...     ((0, 0), (1, 2)), ((0, 1), (1, 0)), ((0, 2), (1, 1))])
        >>> assert cm.edges.is_fixpoint_free_involution()
        >>> assert Map.from_wiring((), [], loops=(X, )).loops == (X, )
        >>> Map.from_wiring((f, ), [((0, 0), (0, 0))])
        Traceback (most recent call last):
            ...
        ValueError: Port (0, 0) is wired to itself.
        """
        boxes = tuple(boxes)
        starts, n_ports = [], 0
        for box in boxes:
            assert_isinstance(box, cls.category)
            starts.append(n_ports)
            n_ports += len(box.dom) + len(box.cod)

        def global_index(box_index: int, position: int) -> int:
            if not isinstance(box_index, Integral) \
                    or not 0 <= box_index < len(boxes):
                raise ValueError(f"There is no box {box_index}.")
            box = boxes[box_index]
            offsets = cls.logical_order(len(box.dom), len(box.cod))
            if not isinstance(position, Integral) \
                    or not 0 <= position < len(offsets):
                raise ValueError(f"Box {box_index} has no port {position}.")
            return starts[box_index] + offsets[position]

        pairs, seen = [], set()
        for (one, other) in wires:
            i, j = global_index(*one), global_index(*other)
            if i == j:
                raise ValueError(f"Port {one} is wired to itself.")
            for port, position in ((i, one), (j, other)):
                if port in seen:
                    raise ValueError(f"Port {position} is wired twice.")
            seen.update((i, j))
            pairs.append((i, j))
        if len(seen) != n_ports:
            missing = sorted(set(range(n_ports)) - seen)
            raise ValueError(f"Ports {missing} are left unwired.")
        edges = Permutation.from_transpositions(pairs, n_ports)
        return cls(cls.ob(), cls.ob(), boxes, edges, loops=loops)

    @classmethod
    def from_diagram(cls, old: "Diagram") -> "Map":
        """
        Turn a :class:`Diagram` into a :class:`Map`.

        Structure available at the map's categorical level becomes wiring;
        structure from the next level remains represented by boxes.

        The image of each box is computed by the functor into ``cls``, then
        the images are glued in a single pass with :meth:`from_glued`. The
        image of a permutation is its :meth:`permutation`, read from its
        ``perm`` rather than by mapping it wire by wire, when the functor is
        symmetric: a map pinned below symmetric keeps it as a box. The trace
        of a planar traced category is a box, as for
        :meth:`Hypergraph.from_diagram`.

        >>> from discopy.braided import Ty, Braid
        >>> from discopy.monoidal import Map
        >>> X, Y = map(Ty, "XY")
        >>> Map.from_diagram(Braid(X, Y)).boxes == (Braid(X, Y),)
        True
        >>> from discopy.symmetric import Ty as STy, Swap
        >>> X, Y = map(STy, "XY")
        >>> Swap(X, Y).to_map().boxes
        ()
        """
        cospan.hypergraph.assert_transparent(old)
        category = type(old).ar
        factory = cls if cls.category is category else cls[category]
        if any(isinstance(box, Sum) for box in old.boxes):
            raise AxiomError(messages.NO_SUMS.format(factory_name(factory)))
        functor = (factory.functor if cls.category is None else cls.functor)\
            .below(factory)(ob_map=lambda typ: typ, ar_map=factory.from_box,
                            dom=category, cod=factory)
        trace = getattr(category, "Trace", ())
        if not isclass(trace) or issubclass(category, SymmetricCategory):
            trace = ()
        permutation = getattr(category, "Permutation", ())
        if not issubclass(cls.category or category, SymmetricCategory):
            permutation = ()

        def image(box):
            if isinstance(box, trace):
                return factory.from_box(box)
            if isinstance(box, permutation):
                edges = Permutation.from_transpositions(
                    ((i, len(box.dom) + j) for j, i in enumerate(box.perm)),
                    2 * len(box.dom))
                return factory(box.dom, box.cod, (), edges, check=False)
            return functor(box)
        return factory.from_glued(old.dom, old.cod, [
            (image(box), offset)
            for layer in old.inside
            for box, offset in layer.boxes_and_offsets])

    @classmethod
    def swap(cls, left: "Ty", right: "Ty") -> "Map":
        """
        The swap of a symmetric category, absorbed into the edges.

        >>> from discopy import braided
        >>> X, Y = braided.Ty("X"), braided.Ty("Y")
        >>> Map[braided.Diagram].swap(X, Y)
        Traceback (most recent call last):
        ...
        discopy.utils.AxiomError: braided.Diagram is not symmetric, ...
        """
        if not issubclass(cls.category, SymmetricCategory):
            raise AxiomError(messages.NO_SWAP.format(
                factory_name(cls.category)))
        dom, cod = left @ right, right @ left
        left_len, right_len = len(left), len(right)
        output_start = len(dom)
        edge = Permutation.from_transpositions(
            [(i, output_start + right_len + i)
             for i in range(left_len)]
            + [(left_len + i, output_start + i)
               for i in range(right_len)],
            2 * len(dom))
        return cls(dom, cod, (), edge, check=False)

    @classmethod
    def braid(cls, left: "Ty", right: "Ty") -> "Map":
        """
        The braid of a braided category: the :meth:`swap` of a symmetric one,
        and boxes otherwise, a braid being no swap.

        >>> from discopy import braided
        >>> X, Y = braided.Ty("X"), braided.Ty("Y")
        >>> braid = Map[braided.Diagram].braid(X, Y)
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
    def twist(cls, dom: "Ty") -> "Map":
        """
        The twist of a balanced category: the identity of a symmetric one,
        and boxes otherwise, a twist being no identity.

        >>> from discopy import balanced
        >>> X = balanced.Ty("X")
        >>> twist = Map[balanced.Diagram].twist(X)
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
    def permutation(cls, xs: Sequence[int], doms: "Sequence[Ty]") -> "Map":
        """
        A permutation encoded as boundary wiring, i.e. with no boxes.

        The default of :class:`~discopy.abc.SymmetricCategory` composes
        one :meth:`swap` per object, moving it across the ones before it,
        so it builds and composes as many maps of the whole boundary,
        quadratic in the number of wires, where a permutation of the
        boundary of a map is one involution.

        Parameters:
            xs : The permutation, sending input ``xs[j]`` to output ``j``.
            doms : The objects to permute, tensored as the domain.

        Example
        -------
        >>> from discopy.symmetric import Ty, Map
        >>> X, Y, Z = map(Ty, "XYZ")
        >>> permutation = Map.permutation([2, 0, 1], [X, Y, Z])
        >>> assert permutation.boxes == () and permutation.cod == Z @ X @ Y
        >>> assert permutation == Map.swap(X @ Y, Z)
        """
        xs, doms = list(xs), list(doms)
        if sorted(xs) != list(range(len(doms))):
            raise ValueError(
                f"{xs} is not a permutation of {len(doms)} objects")
        dom = cls.ob.tensor(*doms) if doms else cls.ob()
        cod = cls.ob.tensor(*(doms[x] for x in xs)) if doms else cls.ob()
        starts = [0, *accumulate(len(objects) for objects in doms)]
        inputs = [
            starts[x] + offset for x in xs for offset in range(len(doms[x]))]
        edge = Permutation.from_transpositions(
            ((i, len(dom) + j) for j, i in enumerate(inputs)), 2 * len(dom))
        return cls(
            dom, cod, (), edge, check=False)

    Cup = classmethod(lambda cls, left, right: cls.from_box(
        cls.category.Cup(left, right)))
    Cap = classmethod(lambda cls, left, right: cls.from_box(
        cls.category.Cap(left, right)))

    @classmethod
    def cups(cls, left: "Ty", right: "Ty") -> "Map":
        """
        A cup between a type and its right adjoint: a box over a rigid host
        that is not compact, whose cups are planar and oriented, see
        :meth:`Hypergraph.cups`, and boundary wiring otherwise, a map being
        compact whatever hosts it.

        >>> from discopy import rigid, compact
        >>> X = rigid.Ty("X")
        >>> assert rigid.Cup(X, X.r).to_map().boxes == (rigid.Cup(X, X.r), )
        >>> X = compact.Ty("X")
        >>> assert compact.Cup(X, X.r).to_map().boxes == ()
        """
        if cls.is_planar_rigid():
            return cls.Cup(left, right) if len(left) == 1\
                else cls.from_diagram(cls.category.cups(left, right))
        assert_isinstance(left, Pregroup)
        assert_isinstance(right, Pregroup)
        left.assert_isadjoint(right)
        size = len(left)
        edge = Permutation.from_transpositions(
            ((i, size + size - 1 - i) for i in range(size)),
            2 * size)
        return cls(left @ right, cls.ob(), (), edge, check=False)

    @classmethod
    def caps(cls, left: "Ty", right: "Ty") -> "Map":
        """ A cap between a type and its left adjoint, see :meth:`cups`. """
        if cls.is_planar_rigid():
            return cls.Cap(left, right) if len(left) == 1\
                else cls.from_diagram(cls.category.caps(left, right))
        assert_isinstance(left, Pregroup)
        assert_isinstance(right, Pregroup)
        right.assert_isadjoint(left)
        size = len(left)
        edge = Permutation.from_transpositions(
            ((i, size + size - 1 - i) for i in range(size)),
            2 * size)
        return cls(cls.ob(), left @ right, (), edge, check=False)

    @classmethod
    def levels(cls, category=None) -> tuple[type, ...]:
        """
        The levels of ``category`` that a map over it is a category of
        besides compact ones: hypergraph, Markov and comarkov categories when
        it is one, whose spiders, copies and merges the map keeps as boxes,
        see :meth:`spiders`, :meth:`copy` and :meth:`merge`.

        >>> from discopy import (
        ...     abc, comarkov, hypergraph, copydiscard, symmetric)
        >>> assert issubclass(Map[hypergraph.Diagram], abc.HypergraphCategory)
        >>> assert issubclass(Map[copydiscard.Diagram], abc.MarkovCategory)
        >>> assert issubclass(Map[comarkov.Diagram], abc.ComarkovCategory)
        >>> assert not issubclass(Map[symmetric.Diagram], abc.MarkovCategory)
        """
        if not isinstance(category, type):
            return ()
        if issubclass(category, HypergraphCategory):
            return (HypergraphCategory, )
        return tuple(level for level in (MarkovCategory, ComarkovCategory)
                     if issubclass(category, level))

    @classmethod
    def is_planar_rigid(cls) -> bool:
        """ Whether the host category is rigid but not compact, so that its
        cups and caps are boxes of the map rather than its wiring. """
        return issubclass(cls.category, RigidCategory)\
            and not issubclass(cls.category, CompactCategory)

    @classmethod
    def copy(cls, typ: "Ty", n: int = 2) -> "Map":
        """
        The map of the copy of the host category, where the copy of an
        atomic object is kept as a box: one input cannot wire to many outputs.
        """
        copy = cls.category.copy(typ, n)
        return cls.from_box(copy) if len(typ) == 1\
            and isinstance(copy, cat.Box) else cls.from_diagram(copy)

    @classmethod
    def merge(cls, typ: "Ty", n: int = 2) -> "Map":
        """
        The map of the merge of the host category, where the merge of an
        atomic object is kept as a box: many inputs cannot wire to one output.
        """
        merge = cls.category.merge(typ, n)
        return cls.from_box(merge) if len(typ) == 1\
            and isinstance(merge, cat.Box) else cls.from_diagram(merge)

    @classmethod
    def discard(cls, typ: "Ty") -> "Map":
        """ Discard keeps a box per atomic object, see :meth:`copy`. """
        return cls.copy(typ, 0)

    @classmethod
    def noise(cls, typ: "Ty") -> "Map":
        """ Noise keeps a box per atomic object, see :meth:`merge`. """
        return cls.merge(typ, 0)

    @classmethod
    def ev(cls, base: "Ty", exponent: "Ty", left: bool = True) -> "Map":
        """
        Evaluation is kept as an explicit box by default, or comes from the
        wiring of cups when the host category is rigid.
        """
        if issubclass(cls.category, RigidCategory):
            return super().ev(base, exponent, left)
        return cls.from_box(cls.category.ev(base, exponent, left))

    def curry(self, n: int = 1, left: bool = True) -> "Map":
        """
        Currying is kept as an explicit curry box by default, the more
        rigorous representation, or comes from the wiring of caps when the
        host category is rigid.

        Parameters:
            n : The number of objects to curry.
            left : Whether to curry on the left or right.

        >>> from discopy.compact import Ty, Box
        >>> X, Y, Z = map(Ty, "XYZ")
        >>> f = Box("f", X @ Y, Z).to_map()
        >>> assert f.curry(left=False).uncurry(left=False) == f
        >>> f.curry(left=False).draw(
        ...     doctest="docs/_static/combinatorial/compact-curry.dot",
        ...     show=False)

        .. graphviz:: /_static/combinatorial/compact-curry.dot
            :align: center
        """
        if issubclass(self.category, RigidCategory):
            return super().curry(n, left)
        if n < 0 or n > len(self.dom):
            raise ValueError(messages.NOT_SPLITTABLE.format(n, self.dom))
        if not n:
            return self
        return self.from_box(self.category.Curry(
            self.to_diagram(), n, left))

    def base_and_exponent(self, n: int, left: bool) -> "tuple[Ty, Ty]":
        """
        The base and exponent that :meth:`uncurry` evaluates, read off the
        codomain as in the host category.

        Parameters:
            n : The number of objects to uncurry.
            left : Whether to uncurry on the left or right.
        """
        return self.category.base_and_exponent(self, n, left)

    l = property(lambda self: self.transpose(left=True))
    r = property(lambda self: self.transpose(left=False))

    def dagger(self) -> "Map":
        """
        Reverse a combinatorial map: swap the boundary, dagger each box in
        reverse order and conjugate the edges by the port relabeling.

        Boundary ports keep their order while each box block is reversed:
        the clockwise port order of a daggered box is the reversed clockwise
        order of the original.

        >>> from discopy.compact import Ty, Box
        >>> X, Y = map(Ty, "XY")
        >>> f, g = Box("f", X, Y @ Y), Box("g", Y @ Y, X)
        >>> assert (f >> g).dagger().to_map() == (f >> g).to_map().dagger()
        >>> assert (f >> g).to_map().dagger().dagger() == (f >> g).to_map()
        """
        n, n_dom, n_cod = self.n_ports, len(self.dom), len(self.cod)
        boxes = tuple(box.dagger() for box in reversed(self.boxes))
        dom_mapping = list(range(n - n_dom, n))
        box_mapping = list(reversed(range(n_cod, n - n_dom)))
        cod_mapping = list(range(n_cod))
        mapping = dom_mapping + box_mapping + cod_mapping
        edges = self.edges.conjugate(Permutation(mapping))
        return type(self)(
            self.cod, self.dom, boxes, edges,
            loops=self.loops, check=False)

    @classmethod
    def spiders(
            cls, n_legs_in: int, n_legs_out: int,
            typ: "Ty", phases=None) -> "Map":
        """
        Spiders are kept as boxes on each atomic object, including their
        phase data.

        Example
        -------
        >>> from discopy.tensor import Map, Dim, Tensor
        >>> assert Map.spiders(1, 2, Dim(2, 3)).eval().is_close(
        ...     Tensor.spiders(1, 2, Dim(2, 3)))
        """
        spiders = cls.category.spiders(n_legs_in, n_legs_out, typ, phases)
        if len(typ) == 1:
            if isinstance(spiders, cat.Box):
                return cls.from_box(spiders)
            factory = getattr(cls.category, "Spider", None)
            if len(spiders) == 1 and isinstance(factory, type)\
                    and isinstance(spiders.boxes[0], factory):
                return cls.from_box(spiders.boxes[0])
        return cls.from_diagram(spiders)

    @unbiased
    def then(self, other: "Map") -> "Map":
        """
        Compose maps by gluing output ports to input ports.

        Closed components created by gluing are retained in :attr:`loops`.

        >>> from discopy.compact import Ty, Map
        >>> X = Ty("X")
        >>> scalar = Map.caps(X.r, X) >> Map.cups(X.r, X)
        >>> scalar.boxes
        ()
        >>> scalar.loops == (X,)
        True
        """
        if not self.cod == other.dom:
            raise AxiomError(messages.TYPE_ERROR.format(other.dom, self.cod))
        dom, cod = self.dom, other.cod
        boxes = self.boxes + other.boxes
        edge = self.edges.tensor(other.edges)
        ports = self.ports + other.ports
        glue = Permutation.id(self.n_ports - len(self.cod)).tensor(
            Permutation.swap(len(self.cod), len(other.dom)),
            Permutation.id(other.n_ports - len(other.dom)))
        edge, new_scalars = self.splice(
            edge, glue, ports)
        loops = self.loops + other.loops + new_scalars
        return type(self)(
            dom, cod, boxes, edge, loops=loops, check=False)

    def trace(self, n: int = 1, left: bool = False) -> "Map":
        """
        Trace boundary wires by splicing the selected inputs and outputs, a
        map being compact whatever hosts it, except over a planar traced
        category, i.e. traced but not symmetric, whose trace is not wiring:
        there it is the trace of the category, one wire at a time, see
        :meth:`explicit_trace` and :meth:`Hypergraph.trace`.

        Parameters:
            n : The number of wires to trace.
            left : Whether to trace the leftmost rather than rightmost wires.

        >>> from discopy.feedback.monoidal import Box, Ty
        >>> f = Box("f", Ty("X"), Ty("X"))
        >>> assert f.to_map().trace().boxes == (f.trace(), )
        """
        if n < 0:
            raise ValueError(messages.NOT_SPLITTABLE.format(n, self.dom))
        if not n:
            return self
        assert_istraceable(self, n, left)
        if issubclass(self.category, TracedCategory)\
                and not issubclass(self.category, SymmetricCategory):
            return self.explicit_trace(n, left)

        if left:
            dom, cod = self.dom[n:], self.cod[n:]
            traced_inputs = range(n)
            traced_outputs = range(
                self.n_ports - len(self.cod),
                self.n_ports - len(self.cod) + n)
        else:
            dom, cod = self.dom[:-n], self.cod[:-n]
            traced_inputs = range(len(dom), len(self.dom))
            traced_outputs = range(self.n_ports - n, self.n_ports)

        glue = Permutation.from_transpositions(
            zip(traced_inputs, traced_outputs), self.n_ports)
        edge, new_scalars = self.splice(
            self.edges, glue, self.ports)
        loops = self.loops + new_scalars
        return type(self)(
            dom, cod, self.boxes, edge, loops=loops, check=False)

    def tensor(self, *others: "Map") -> "Map":
        """
        Tensor product given by disjoint union of ``n`` maps.

        The ports of a map come as ``dom``, then the ports of its boxes,
        then ``cod``, so the disjoint union is the concatenation of the
        factors read back in that order.

        >>> from discopy.compact import Ty, Box
        >>> X = Ty("X")
        >>> f, g, h = (Box(name, X, X).to_map() for name in "fgh")
        >>> assert f.tensor(g, h) == f @ g @ h
        """
        if not others:
            return self
        factors = (self, ) + others
        n_box_ports = [
            factor.n_ports - len(factor.dom) - len(factor.cod)
            for factor in factors]
        mapping, i, j = [], 0, sum(len(factor.dom) for factor in factors)
        k = j + sum(n_box_ports)
        boxes, loops = [], []
        for factor, n_box in zip(factors, n_box_ports):
            mapping += list(range(i, i + len(factor.dom)))
            mapping += list(range(j, j + n_box))
            mapping += list(range(k, k + len(factor.cod)))
            i, j, k = i + len(factor.dom), j + n_box, k + len(factor.cod)
            boxes += factor.boxes
            loops += factor.loops
        edges = self.edges.tensor(*(other.edges for other in others))
        return type(self)(
            self.dom.tensor(*(other.dom for other in others)),
            self.cod.tensor(*(other.cod for other in others)),
            tuple(boxes), edges.conjugate(Permutation(mapping)),
            loops=tuple(loops), check=False)

    def interchange(self, i: int, j: int) -> "Map":
        """
        Interchange boxes at indices ``i`` and ``j``.

        The edges permutation is relabeled so that ports follow the canonical
        order induced by the new box order. Unlike
        :meth:`Diagram.interchange`, the boxes need not commute: the result
        is the same map with its boxes out of order, which
        :meth:`topological_order` can put back.

        >>> from discopy.compact import Ty, Box
        >>> X, Y = map(Ty, "XY")
        >>> f, g = Box("f", X, X), Box("g", Y, Y)
        >>> cmap = f.to_map() @ g.to_map()
        >>> cmap.interchange(0, 1).boxes == (g, f)
        True
        >>> assert not (f.to_map() >> f.to_map()).interchange(
        ...     0, 1).is_topologically_ordered
        """
        order = list(range(len(self.boxes)))
        order[i], order[j] = order[j], order[i]
        return self.reorder(order)

    def plug_input(
            self, input_index: int, box: "Box",
            cod: "Ty", root_index: int = 0) -> "Map":
        """
        Plug an input boundary and the output root into a new box.

        If ``self : A @ x -> y`` and ``box : y -> z @ x``, then
        ``self.plug_input(i, box, z)`` removes the ``i``-th input, wires the
        old output to the domain of ``box``, wires the removed input to the
        non-root output of ``box``, and leaves ``root_index`` as the new root.

        The new box comes last but wires back to the domain of an earlier box,
        so this can introduce a cycle, which needs a traced category.

        Raises:
            ValueError : If the map or box does not have the required arity,
                or either index is out of range.
        """
        assert_isinstance(box, self.category)
        if len(self.cod) != 1 or len(box.dom) != 1 or len(box.cod) != 2:
            raise ValueError(messages.NOT_PLUGGABLE.format(box, self.cod))
        if root_index not in [0, 1]:
            raise ValueError(messages.NOT_AN_INDEX.format(2, root_index))
        if input_index < 0 or input_index >= len(self.dom):
            raise ValueError(messages.NOT_AN_INDEX.format(
                len(self.dom), input_index))

        old_input, old_output = input_index, self.n_ports - 1
        new_dom = self.ob()
        for i, obj in enumerate(self.dom):
            if i != input_index:
                new_dom = new_dom @ obj
        boxes = self.boxes + (box, )

        mapping, new_index = {}, 0
        for i in range(len(self.dom)):
            if i != old_input:
                mapping[i] = new_index
                new_index += 1
        for i in range(len(self.dom), self.n_ports - len(self.cod)):
            mapping[i] = new_index
            new_index += 1

        box_dom = new_index
        box_outputs = tuple(
            new_index + 1 + len(box.cod) - i - 1
            for i in range(len(box.cod)))
        box_root = box_outputs[root_index]
        box_parameter = box_outputs[1 - root_index]
        new_output = new_index + 3

        edge_pairs = []
        for i, j in enumerate(self.edges):
            if i < j and i not in [old_input, old_output]\
                    and j not in [old_input, old_output]:
                edge_pairs.append((mapping[i], mapping[j]))

        input_partner = self.edges[old_input]
        output_partner = self.edges[old_output]
        if input_partner == old_output:
            edge_pairs.append((box_parameter, box_dom))
        else:
            edge_pairs.append((mapping[input_partner], box_parameter))
            edge_pairs.append((mapping[output_partner], box_dom))
        edge_pairs.append((box_root, new_output))
        edge = Permutation.from_transpositions(edge_pairs, new_output + 1)

        return type(self)(
            new_dom, cod, boxes, edge,
            loops=self.loops)

    def explicit_trace(  # pylint: disable=too-many-locals  # the onion
            self, n: int = 1, left: bool = False) -> "Map":
        """
        The trace of ``n`` wires of a map with explicit boxes (trace, cup or
        cap), in one pass, like :meth:`Hypergraph.explicit_trace`.

        Parameters:
            n : The number of wires to trace.
            left : Whether to trace on the left or right.

        Note
        ----
        When ``category.Trace`` is a class and the category has no
        duals, e.g. for a planar traced category, then the result is just one
        big trace box wrapped up as a map, whatever ``n``, since the trace of
        ``n`` wires of a diagram is its ``n`` one-wire traces nested: nesting
        them on the diagram converts the map once instead of once per wire.

        Over a pivotal category, e.g. for compact diagrams, the trace box is
        equal to a cap, the diagram and a cup, see
        :meth:`~discopy.pivotal.Diagram.dual_trace`, so we introduce cup and
        cap boxes, one pair per wire: the whole onion of ``n`` pairs goes to
        one constructor call rather than being composed pair by pair. So does a
        category whose ``Trace`` is ``dual_trace`` itself, e.g.
        :class:`~discopy.tensor.Diagram`; one overriding it with another class
        method gets the nest its own factory builds, like
        :meth:`Hypergraph.explicit_trace`.

        >>> from discopy import compact, feedback
        >>> X = feedback.monoidal.Ty("X")
        >>> f = feedback.monoidal.Box("f", X @ X @ X, X @ X @ X).to_map()
        >>> assert f.explicit_trace(2) == f.explicit_trace().explicit_trace()
        >>> Y = compact.Ty("Y")
        >>> g = compact.Box("g", Y @ Y @ Y, Y @ Y @ Y).to_map()
        >>> assert g.explicit_trace(2) == g.explicit_trace().explicit_trace()

        Tracing no wire is the identity, whatever the category, so a map with
        nothing to trace needs no traces, see :meth:`make_causal`.

        >>> assert g.explicit_trace(0) == g

        Any other ``n`` is checked against the wires there are, as
        :meth:`trace` and :meth:`Hypergraph.explicit_trace` check it: a
        negative count raises rather than tracing nothing.
        """
        if n == 0:
            return self
        type(self).assert_istraced()
        assert_istraceable(self, n, left)
        factory = self.category.Trace
        if isclass(factory) and not issubclass(
                self.category, PivotalCategory):
            return self.from_box(self.to_diagram().trace(n, left))
        # pylint: disable-next=import-outside-toplevel  # pivotal imports us
        from discopy.pivotal import Diagram as Pivotal
        if not isclass(factory)\
                and factory.__func__ is not Pivotal.dual_trace.__func__:
            result = self
            for _ in range(n):
                result = factory.__func__(type(self), result, left)
            return result
        dom, cod, _, _, boxes = self.category.trace_boundary(
            self.dom, self.cod, self.boxes, n, left)
        inside = self.n_ports - len(self.dom) - len(self.cod)
        caps = len(dom)
        cups = caps + 2 * n + inside
        outputs = cups + 2 * n
        # The traced wire and the adjoint leg of each cap and cup, the cap of
        # the i-th wire sitting outside the cap of the next one: a box lists
        # its domain forwards and its codomain backwards.
        cap_legs = [(caps + 2 * (n - 1 - i), caps + 2 * (n - 1 - i) + 1)
                    if left else (caps + 2 * i + 1, caps + 2 * i)
                    for i in range(n)]
        cup_legs = [(cups + 2 * i + 1, cups + 2 * i) if left
                    else (cups + 2 * (n - 1 - i), cups + 2 * (n - 1 - i) + 1)
                    for i in range(n)]
        into, out_of = ([wire for wire, _ in cap_legs],
                        [wire for wire, _ in cup_legs])
        untraced = [outputs + i for i in range(len(cod))]
        moved = (into + list(range(caps)) if left
                 else list(range(caps)) + into)\
            + [port + n for port in range(
                len(self.dom), len(self.dom) + inside)]\
            + (out_of + untraced if left else untraced + out_of)
        edges = Permutation.from_transpositions([
            (moved[source], moved[target])
            for source, target in enumerate(self.edges) if source < target
        ] + [(cap_legs[i][1], cup_legs[i][1]) for i in range(n)],
            outputs + len(cod))
        return type(self)(dom, cod, boxes, edges, loops=self.loops)

    def leg_order(self, *legs: int) -> tuple[int, ...]:
        """
        The ends of a wire between two ports of the same polarity, i.e. the
        legs of a cup or a cap, in the order of
        :meth:`Hypergraph.leg_order`: where their writers or readers sit in
        the scan of :meth:`to_diagram`.

        Parameters:
            legs : The indices of the ports, in :attr:`ports`.

        >>> from discopy.compact import Ty, Box, Cap
        >>> X = Ty("X")
        >>> cmap = (Cap(X.r, X) >> X.r @ Box("g", X, X)).to_map()
        >>> [cmap.ports[i].kind for i in cmap.leg_order(0, 2)]
        [<PortKind.OUTPUT: 'output'>, <PortKind.DOM: 'dom'>]
        >>> print(cmap.to_diagram())
        Cap(X.r, X) >> X.r @ g
        """
        def logical(port):
            for box, ports in zip(self.boxes, self._box_port_indices):
                if port in ports:
                    return ports[0] + self.logical_order(
                        len(box.dom), len(box.cod))[port - ports[0]]
            return port
        if not issubclass(self.category, SymmetricCategory):
            return tuple(sorted(legs, key=logical))
        logicals = [logical(leg) for leg in legs]
        return tuple(legs[logicals.index(port)] for port in (
            self.to_hypergraph().leg_order(*sorted(logicals))))

    def make_monogamous(self) -> "Map":
        """
        Introduce cup and cap boxes to make self :attr:`is_monogamous`,
        i.e. so that every wire connects a positive and a negative port,
        their legs in the order of :meth:`leg_order`.

        The boxes come from ``category.Cup`` and
        ``category.Cap``, so this needs a rigid category.

        Example
        -------
        >>> from discopy.compact import Ty, Cup, Cap, Map
        >>> X = Ty("X")
        >>> assert Map.cups(X, X.r).make_monogamous()\\
        ...     == Map.from_box(Cup(X, X.r))
        >>> assert Map.caps(X.r, X).make_monogamous()\\
        ...     == Map.from_box(Cap(X.r, X))
        """
        type(self).assert_isrigid()
        ports = self.ports
        for i, j in enumerate(self.edges):
            if i > j or ports[i].kind.is_positive\
                    != ports[j].kind.is_positive:
                continue
            i, j = self.leg_order(i, j)
            source, target = ports[i].obj, ports[j].obj
            if ports[i].kind.is_positive:
                box = self.category.Cup(source, target)
                boxes = self.boxes + (box, )
                insert = self.n_ports - len(self.cod)
                box_wires = [(insert, i), (insert + 1, j)]
            else:
                box = self.category.Cap(source, target)
                boxes = (box, ) + self.boxes
                insert = len(self.dom)
                box_wires = [(insert + 1, i), (insert, j)]
            shift = lambda p: p if p < insert else p + 2
            edges = Permutation.from_transpositions(
                [(a, shift(b)) for a, b in box_wires]
                + [(shift(a), shift(b)) for a, b in enumerate(self.edges)
                   if a < b and a not in (i, j)],
                self.n_ports + 2)
            return type(self)(
                self.dom, self.cod, boxes, edges,
                loops=self.loops, check=False).make_monogamous()
        return self

    def make_causal(self) -> "Map":
        """
        Make self :attr:`is_causal`, i.e. so that every wire points forward
        and there are no loops. Boxes that are merely out of order are put
        back in order with :meth:`topological_order`; only a wire that closes
        a cycle is cut into a trace, which needs a traced category.

        Example
        -------
        >>> from discopy.feedback.monoidal import Ty, Box, Trace, Map
        >>> f = Box("f", Ty("X"), Ty("X"))
        >>> assert f.to_map().trace().make_causal()\\
        ...     == Map.from_box(Trace(f))
        """
        if not self.is_monogamous:
            return self.make_monogamous().make_causal()
        if self.is_acyclic:
            return self.topological_order()
        type(self).assert_istraced()

        ports, box_edges = self.ports, list(self.box_edges)

        def depth(port):
            return int(ports[port].depth + (
                .5 if ports[port].kind.is_output else -.5))

        successors = [[] for _ in self.boxes]
        for source, target in box_edges:
            successors[depth(source)].append(depth(target))

        def closes_a_cycle(source, target):
            seen, todo = set(), [depth(target)]
            while todo:
                seen.add(todo[-1])
                todo = todo[:-1] + [
                    box for box in successors[todo[-1]] if box not in seen]
            return depth(source) in seen

        cuts = [
            (i, j, ports[i].obj) for i, j in box_edges
            if depth(i) >= depth(j) and closes_a_cycle(i, j)]

        n_traces = len(self.loops) + len(cuts)
        shift = lambda p: p if p < len(self.dom) else p + n_traces
        typ = self.ob().tensor(*self.loops, *(obj for _, _, obj in cuts))
        boundary = [
            (len(self.dom) + i, self.n_ports + n_traces + i)
            for i in range(len(self.loops))]
        for i, (source_port, target_port, _) in enumerate(
                cuts, len(self.loops)):
            boundary += [
                (len(self.dom) + i, shift(target_port)),
                (shift(source_port), self.n_ports + n_traces + i)]
        cut_wires = {
            tuple(sorted(wire[:2])) for wire in cuts}
        edges = Permutation.from_transpositions(
            boundary + [
                (shift(a), shift(b)) for a, b in enumerate(self.edges)
                if a < b and (a, b) not in cut_wires],
            self.n_ports + 2 * n_traces)
        result = type(self)(
            self.dom @ typ, self.cod @ typ, self.boxes, edges,
            check=False)
        return result.explicit_trace(n_traces)

    def eval(self, *args, **params):
        """
        Evaluate the map directly with the ``eval`` of the host category,
        e.g. contract a tensor map in a single ``einsum`` call, see
        :meth:`~discopy.tensor.Diagram.eval`.
        """
        return self.category.eval(self, *args, **params)

    def to_diagram(self) -> "Diagram":
        """
        Downgrade to a diagram directly, preserving box orientation.

        This is where a map has to be a morphism of :attr:`category`: its
        cups, caps and traces are made explicit with :meth:`make_monogamous`
        and :meth:`make_causal`, which raise unless the category is rigid
        resp. traced, then its boxes are put in the order in which they are
        applied with :meth:`topological_order`.

        >>> from discopy.monoidal import Ty, Box, Map
        >>> X = Ty("X")
        >>> f = Box("f", X, X)
        >>> Map(Ty(), Ty(), (f, ), (1, 0)).to_diagram()
        Traceback (most recent call last):
        ...
        discopy.utils.AxiomError: monoidal.Diagram has no traces for the \
cycles of this map.

        What remains is decoded by the
        :class:`~discopy.cospan.hypergraph.Decoder` of
        :meth:`Hypergraph.to_diagram`: we scan the open wires from left to
        right, and each box gathers its domain wires at the position of the
        first one with a single permutation.

        >>> from discopy.compact import Ty, Box, Map
        >>> X, Y, Z = map(Ty, "XYZ")
        >>> cmap = Box("f", X, Y).to_map()
        >>> cmap.to_diagram().to_map() == cmap
        True
        >>> print(Map.permutation([2, 0, 1], X @ Y @ Z).to_diagram())
        Permutation(X @ Y @ Z, [2, 0, 1])

        A box with no domain has no wire to gather: it goes in the gap of the
        scan that its face reaches, i.e. the cycle of :attr:`faces` through
        the corner above it. Walking that face back to the wire on its left,
        or on to the wire on its right, the turns add up to half a turn when
        that wire is its neighbour in a planar drawing: a corner between two
        wires turns by half a turn, a corner around a state or an effect by
        minus half a turn and the side of a box not at all. When the two
        walks disagree, it goes next to the wire that its first reader reads
        beside it. When neither reaches the scan yet, the box waits for its
        first reader if it is a cap or the category has no swaps, so that
        the other boxes keep their order, and it goes on the right of the
        open wires when nothing says where, e.g. when the map is not planar.

        >>> from discopy.monoidal import Ty, Box
        >>> X, Y = map(Ty, "XY")
        >>> s, e = Box("s", Ty(), Y), Box("e", Y @ X, Ty())
        >>> print((s @ X).to_map().to_diagram())
        s @ X
        >>> print((s @ X >> e).to_map().to_diagram())
        s @ X >> e

        Without swaps, a monogamous acyclic map is placed by :meth:`sweep`
        instead: each state goes in the gap that keeps every face turning by
        a full turn, so that a map which some layering has always decodes.
        """
        if not issubclass(self.category, SymmetricCategory)\
                and self.is_monogamous and self.is_acyclic:
            dom, vertices, cod = self.wiring()
            decoder = cospan.hypergraph.Decoder(self.category, self.dom, dom)
            for i, offset in self.sweep(
                    dom, vertices, cod, before=self.location_order()):
                decoder.place(self.boxes[i], *vertices[i], offset)
            return decoder.close(cod)
        if not self.is_causal:
            return self.make_causal().to_diagram()

        edge_wire = {}
        for i, j in enumerate(self.edges):
            if i <= j:
                edge_wire[i] = edge_wire[j] = len(edge_wire) // 2

        ports, walk = self.ports, self.faces
        back, first_output = walk.dagger(), self.n_ports - len(self.cod)
        right_side = None if not self.cod\
            else len(self.dom) - 1 if self.dom else first_output
        decoder = cospan.hypergraph.Decoder(self.category, self.dom, [
            edge_wire[i] for i in range(len(self.dom))])
        outputs = [edge_wire[i] for i in range(first_output, self.n_ports)]
        placed, waiting = set(), []
        symmetric = issubclass(self.category, SymmetricCategory)
        caps = getattr(self.category, "Cap", None)
        caps = caps if isclass(caps) else ()

        def turn(port):
            """ The turn at the corner before a port, in half turns, or
            ``None`` when that corner is above the scan. """
            kind, i = ports[port].kind, ports[port].i
            if kind.is_boundary:
                return 1 if kind == PortKind.OUTPUT and i else None
            depth = int(ports[port].depth + (-.5 if kind.is_input else .5))
            box = self.boxes[depth]
            this, that = (box.dom, box.cod) if kind.is_input\
                else (box.cod, box.dom)
            if depth in placed:
                return None
            if i > 0 if kind.is_input else i < len(this) - 1:
                return 1
            return 0 if that else -1

        def from_the_left(corner):
            total, port = 0, back[corner]
            while port != corner:
                if edge_wire[port] in decoder.wires:
                    return decoder.wires.index(edge_wire[port]) + 1\
                        if total == 1 and ports[port].kind.is_positive\
                        else None
                if port == first_output:
                    return 0 if total == 0 else None
                if turn(port) is None:
                    return None
                total, port = total + turn(port), back[port]
            return None

        def from_the_right(corner):
            total, port = 0, walk[corner]
            while port != corner:
                if port == right_side:
                    return len(decoder.wires) if total == 0 else None
                if turn(port) is None:
                    return None
                total += turn(port)
                if edge_wire[port] in decoder.wires:
                    return decoder.wires.index(edge_wire[port])\
                        if total == 1 and ports[port].kind.is_negative\
                        else None
                port = walk[port]
            return None

        def wires(depth):
            box, box_ports = self.boxes[depth], self._box_port_indices[depth]
            return [edge_wire[i] for i in box_ports[:len(box.dom)]], [
                edge_wire[i] for i in reversed(box_ports[len(box.dom):])]

        def gaps(depth):
            box_ports = self._box_port_indices[depth]
            return {from_the_left(box_ports[0]), from_the_right(
                box_ports[0])} - {None} if box_ports\
                else {len(decoder.wires)}

        def beside(depth, reads):
            return decoder.beside(wires(depth)[1], reads, reads)

        def reader(depth):
            _, cod_wires = wires(depth)
            return next((
                wires(later)[0] for later in range(depth + 1, len(self.boxes))
                if set(cod_wires).intersection(wires(later)[0])), outputs)

        def where(depth):
            found = gaps(depth)
            near = None if len(found) == 1 else beside(depth, reader(depth))
            return min(found, default=len(decoder.wires))\
                if near is None else near

        def force(depth):
            while not gaps(depth) and beside(depth, reader(depth)) is None\
                    and waiting[0] != depth:
                force(waiting[0])
            waiting.remove(depth)
            place(depth, where(depth))

        def place(depth, offset=None):
            decoder.place(self.boxes[depth], *wires(depth), offset)
            placed.add(depth)

        def settle():
            ready = [depth for depth in waiting if gaps(depth)]
            while ready:
                waiting.remove(ready[0])
                place(ready[0], where(ready[0]))
                ready = [depth for depth in waiting if gaps(depth)]

        for depth, box in enumerate(self.boxes):
            reads, _ = wires(depth)
            for other in [other for other in waiting
                          if set(reads).intersection(wires(other)[1])]:
                if other in waiting:
                    force(other)
            if box.dom or symmetric and not isinstance(box, caps):
                place(depth, None if box.dom else where(depth))
            else:
                waiting.append(depth)
            settle()
        while waiting:
            force(waiting[0])
        return decoder.close(outputs)

    def wiring(self, ends: Iterable[int] = ()) -> tuple[
            tuple[int, ...], list[tuple[tuple[int, ...], tuple[int, ...]]],
            tuple[int, ...]]:
        """
        The wires of a monogamous map, each named by the port it starts at:
        those of its domain, the inputs and outputs of each box, and those
        of its codomain.

        Parameters:
            ends : The ports whose wire is named by its end instead.

        Raises:
            AxiomError : If the map is not :attr:`is_monogamous` or has loops.

        Example
        -------
        >>> from discopy.monoidal import Ty, Box
        >>> X = Ty("X")
        >>> f = Box("f", X, X @ X).to_map()
        >>> f.wiring()
        ((0,), [((0,), (3, 2))], (3, 2))
        """
        if not self.is_monogamous or self.loops:
            raise AxiomError(messages.NOT_DOWNWARD.format(self))
        ends = set(ends)
        names = [port if port in ends else wire
                 for port, wire in enumerate(self.edges)]
        boxes = [
            (tuple(names[port] for port in ports[:len(box.dom)]),
             ports[len(box.dom):][::-1])
            for box, ports in zip(self.boxes, self._box_port_indices)]
        return tuple(range(len(self.dom))), boxes, tuple(
            names[self.n_ports - len(self.cod):])

    @staticmethod
    def turns(vertices, cut, cod) -> tuple[dict, dict]:
        """
        The rotation of the corners of a planar map below a cut, and how
        much each one turns, with the cut as a state on top and the codomain
        as an effect at the bottom, joined by a wire ``-1`` on the far left.

        A dart is a pair of a wire and its end, ``0`` at its start and ``1``
        at its end, and a corner is named by the dart it starts at, going
        clockwise. A corner turns by ``+1`` between two inputs or two
        outputs, by ``-1`` above a state and below an effect, and by ``0``
        on the sides of a box, see :cite:t:`BertolazziEtAl94`.

        Parameters:
            vertices : The inputs and outputs of each box below the cut.
            cut : The wires that cross the cut, from left to right.
            cod : The wires of the codomain.
        """
        rotation, turn = {}, {}
        for inputs, outputs in [((), (-1, *cut)), ((-1, *cod), ())] + [
                vertex for vertex in vertices if vertex[0] or vertex[1]]:
            darts = [(wire, 1) for wire in inputs] + [
                (wire, 0) for wire in outputs[::-1]]
            turns = [1] * (len(darts) - 1) + [-1] if not inputs or not outputs\
                else [1] * (len(inputs) - 1) + [0] + [1] * (
                    len(outputs) - 1) + [0]
            for i, dart in enumerate(darts):
                rotation[dart] = darts[(i + 1) % len(darts)]
                turn[dart] = turns[i]
        return rotation, turn

    @staticmethod
    def walks(rotation: dict) -> tuple[dict, list[list]]:
        """
        The faces of a map, as the face of each corner and the corners met
        walking around each face: from a corner, along the wire of the next
        dart to its other end.

        Parameters:
            rotation : The next dart around the vertex of each dart.
        """
        face, result = {}, []
        for dart in rotation:
            walk = []
            while dart not in face:
                face[dart] = len(result)
                walk.append(dart)
                wire, end = rotation[dart]
                dart = (wire, 1 - end)
            if walk:
                result.append(walk)
        return face, result

    @staticmethod
    def gap(
            turn: dict, face: dict, walks: list[list], cut, outputs
    ) -> int | None:
        """
        Where a state goes in a cut, or ``None`` if it cannot go yet.

        The state goes in a gap of the cut in the face above it, the one
        that leaves the face turning by a full turn on each side: ``+2`` for
        an inner face and ``-2`` for the outer one, the face of the corner
        above the cut, see :cite:t:`BertolazziEtAl94`. A state in a face
        with no gap of the cut is part of a component that touches neither
        the cut nor the codomain: it goes on the right.

        Parameters:
            turn : How much each corner turns, see :meth:`turns`.
            face : The face of each corner, see :meth:`walks`.
            walks : The corners of each face, see :meth:`walks`.
            cut : The wires that cross the cut, from left to right.
            outputs : The outputs of the state.
        """
        start, top = (outputs[0], 0), (-1, 0)
        walk = walks[face[start]]
        gaps = [q for q, corner in enumerate([(w, 0) for w in cut] + [top])
                if face[corner] == face[start]]
        if not gaps:
            total = sum(turn[port] for port in walk)
            return len(cut) if total == -2 else None
        j, n = walk.index(start), len(walk)
        outer = walk.index(top) if face[top] == face[start] else None
        for q in reversed(gaps):
            i = walk.index((cut[q], 0) if q < len(cut) else top)
            arc = [(i + d) % n for d in range(1, (j - i) % n)]
            if sum(turn[walk[k]] for k in arc) + 1 == (
                    -2 if outer in arc else 2):
                return q
        return None

    def location_order(
            self, vertex_of: Sequence[int] | None = None
    ) -> dict[int, set[int]]:
        """
        The vertices each vertex must follow because their boxes share a
        :attr:`~discopy.monoidal.Diagram.locations` name, the last one before
        it with that name, see :meth:`sweep`.

        Parameters:
            vertex_of : The vertex of each box, the box itself by default,
                e.g. with the boxes of a hole in :meth:`match` one vertex.

        Example
        -------
        >>> from discopy.monoidal import Ty, Box
        >>> X = Ty("X")
        >>> f, h = (Box(name, X, X, locations={"io"}) for name in "fh")
        >>> g = Box("g", X, X, locations={"mem"})
        >>> cmap = (f >> g >> h).to_map()
        >>> assert cmap.location_order() == {2: {0}}
        >>> assert cmap.location_order([0, 0, 1]) == {1: {0}}
        """
        before: dict[int, set[int]] = {}
        last: dict[str, int] = {}
        for i, box in enumerate(self.boxes):
            vertex = i if vertex_of is None else vertex_of[i]
            for location in getattr(box, "locations", ()):
                prev = last.get(location)
                if prev is not None and prev != vertex:
                    before.setdefault(vertex, set()).add(prev)
                last[location] = vertex
        return before

    @classmethod
    def step(cls, vertices: dict, cut: list, cod,
             before: dict[int, set[int]] | None = None) -> tuple[int, int]:
        """
        The next box a line sweeping down a planar map meets, and its offset:
        the first box whose inputs are side by side in the cut, or the first
        state with a :meth:`gap`.

        Parameters:
            vertices : The inputs and outputs of each box below the cut.
            cut : The wires that cross the cut, from left to right.
            cod : The wires of the codomain.
            before : Vertices that must be swept before each vertex, e.g.
                from shared :attr:`~discopy.monoidal.Diagram.locations`.
        """
        position, faces = {wire: i for i, wire in enumerate(cut)}, None
        for vertex, (inputs, outputs) in vertices.items():
            if before and (preds := before.get(vertex))\
                    and not preds.isdisjoint(vertices):
                continue
            i = position.get(inputs[0]) if inputs else None
            if i is not None and tuple(cut[i:i + len(inputs)]) == inputs:
                return vertex, i
            if not inputs and not outputs:
                return vertex, len(cut)
            if inputs:
                continue
            if faces is None:
                rotation, turn = cls.turns(vertices.values(), cut, cod)
                faces = (turn, *cls.walks(rotation))
            offset = cls.gap(*faces, cut, outputs)
            if offset is not None:
                return vertex, offset
        raise AxiomError(messages.NOT_PROGRESSIVE.format(cut))

    @classmethod
    def sweep(cls, dom, vertices, cod,
              before: dict[int, set[int]] | None = None
              ) -> list[tuple[int, int]]:
        """
        The order in which a line sweeping down a planar map meets its boxes,
        each with its offset in the line, see :meth:`step`.

        A box with inputs can go as soon as they are side by side in the
        line, and a state as soon as it has a :meth:`gap`: placing either
        keeps every face turning by a full turn, so that the sweep never
        gets stuck on a map that some line can sweep.

        Parameters:
            dom : The wires of the domain.
            vertices : The inputs and outputs of each box.
            cod : The wires of the codomain.
            before : Vertices that must be swept before each vertex.

        Raises:
            AxiomError : If no line sweeps the map, i.e. it is not
                :attr:`is_progressive`.
        """
        cut, remaining, order = list(dom), dict(enumerate(vertices)), []
        while remaining:
            vertex, offset = cls.step(remaining, cut, cod, before)
            inputs, outputs = remaining.pop(vertex)
            cut[offset:offset + len(inputs)] = outputs
            order.append((vertex, offset))
        if tuple(cut) != tuple(cod):
            raise AxiomError(messages.NOT_PROGRESSIVE.format(cut))
        return order

    def encode(self) -> tuple[Ty, list[tuple[Box, int]]]:
        """
        The domain, boxes and offsets of a diagram whose map this is, one box
        per layer as :meth:`~discopy.monoidal.Diagram.decode` reads them, see
        :meth:`sweep`.

        Example
        -------
        >>> from discopy.monoidal import Ty, Box
        >>> X = Ty("X")
        >>> u, f = Box("u", Ty(), X), Box("f", X @ X, X)
        >>> dom, boxes_and_offsets = (X @ u >> f).to_map().encode()
        >>> assert boxes_and_offsets == [(u, 1), (f, 0)]
        """
        return self.dom, [
            (self.boxes[i], offset) for i, offset in self.sweep(
                *self.wiring(), before=self.location_order())]

    @property
    def is_progressive(self) -> bool:
        """
        Whether the map is the map of a diagram in a monoidal category, i.e.
        it can be drawn in the plane with every wire going down.

        This needs more than :attr:`is_planar`: the wires of a map have
        a direction, a cap that crosses into a cup is still a circle.

        Example
        -------
        >>> from discopy.monoidal import Ty, Box, Map
        >>> X = Ty("X")
        >>> cap, cup = Box("cap", Ty(), X @ X), Box("cup", X @ X, Ty())
        >>> circle = Map(Ty(), Ty(), (cap, cup), [3, 2, 1, 0])
        >>> crossed = Map(Ty(), Ty(), (cap, cup), [2, 3, 0, 1])
        >>> assert circle.is_planar and crossed.is_planar
        >>> assert circle.is_progressive and not crossed.is_progressive
        """
        try:
            self.encode()
        except AxiomError:
            return False
        return True

    def assert_isprogressive(self) -> None:
        """
        Raise ``AxiomError`` unless the map :attr:`is_progressive`, e.g. when
        it has a loop, a cup or a cap, see :meth:`wiring`.
        """
        self.encode()

    @cached_property
    def owners(self) -> dict[int, tuple[int, int]]:
        """ The box of each box port, and its position among those of it. """
        return {
            port: (box, i)
            for box, ports in enumerate(self._box_port_indices)
            for i, port in enumerate(ports)}

    def image(self, pattern: Map, port: int, boxes: dict) -> int:
        """ The image of a box port of a pattern, given its boxes' images. """
        box, i = pattern.owners[port]
        return self._box_port_indices[boxes[box]][i]

    def preserves(self, pattern: Map, box: int, boxes: dict) -> bool:
        """ Whether a box of a pattern keeps its wires to boxes mapped. """
        return all(
            self.edges[self.image(pattern, port, boxes)]
            == self.image(pattern, pattern.edges[port], boxes)
            for port, (owner, _) in pattern.owners.items() if owner == box
            and pattern.owners.get(pattern.edges[port], (None, ))[0] in boxes)

    def candidates(
            self, pattern: Map, todo: list[int], boxes: dict
            ) -> tuple[int, list[int]]:
        """
        The next box of a pattern to map and its candidate images: a box
        wired to one already mapped and the box at the other end of that
        wire in ``self``, otherwise the first box left and all the boxes.
        """
        anchored = (
            (box, port) for port, (box, _) in pattern.owners.items()
            if box in todo
            and pattern.owners.get(pattern.edges[port], (None, ))[0] in boxes)
        box, port = next(anchored, (todo[0], None))
        images = range(len(self.boxes))
        if port is not None:
            image, i = self.owners.get(self.edges[self.image(
                pattern, pattern.edges[port], boxes)], (None, None))
            images = [image] if i == pattern.owners[port][1] else []
        used = set(boxes.values())
        return box, [j for j in images
                     if j not in used and self.boxes[j] == pattern.boxes[box]]

    def homomorphisms(
            self, pattern: "Map", boxes: dict[
                int, int] = None,  # ty: ignore[invalid-parameter-default]
            beside: bool = False
            ) -> Iterator[tuple[tuple[int, ...], tuple[int, ...]]]:
        """
        The homomorphisms of maps from a pattern, injective on boxes: each
        box goes to an equal box, each wire between two boxes to the wire
        between their images, and each wire from the domain of the pattern
        straight to its codomain to any wire of the same type.

        The search extends the map on boxes one box at a time, along the
        wires of those already mapped whenever it can.

        Parameters:
            pattern : The map to match.
            boxes : A partial map on boxes to extend, empty by default.
            beside : Whether to send straight wires only to those
                :meth:`beside` the image, as a :meth:`complement` needs.

        Returns:
            The image of each box, and of each straight wire as the port it
            starts at.

        Example
        -------
        >>> from discopy.monoidal import Ty, Box
        >>> X = Ty("X")
        >>> f = Box("f", X, X)
        >>> assert list((f >> f).to_map().homomorphisms(f.to_map())) == [
        ...     ((0, ), ()), ((1, ), ())]
        """
        boxes = {} if boxes is None else boxes
        todo = [i for i in range(len(pattern.boxes)) if i not in boxes]
        if not todo:
            image = tuple(boxes[i] for i in range(len(pattern.boxes)))
            ports = self.beside(image) if beside else range(self.n_ports)
            straight = [i for i in range(len(pattern.dom))
                        if pattern.edges[i] not in pattern.owners]
            for wires in product(*(
                    [w for w in ports if self.ports[w].kind.is_positive
                     and self.ports[w].obj == pattern.ports[i].obj]
                    for i in straight)):
                yield image, wires
            return
        box, images = self.candidates(pattern, todo, boxes)
        for image in images:
            if self.preserves(pattern, box, boxes | {box: image}):
                yield from self.homomorphisms(
                    pattern, boxes | {box: image}, beside)

    def beside(self, boxes: Iterable[int]) -> list[int]:
        """
        The wires of an acyclic map that start neither at some boxes nor
        below them and end neither at them nor above them, named by the port
        they start at: the wires that can run beside the boxes.
        """
        def owner(port):
            return self.owners.get(port, (None, ))[0]
        ranks, below = self.box_ranks or (), set(boxes)
        above = set(below)
        edges = sorted(self.box_edges, key=lambda edge: ranks[owner(edge[0])])
        for source, target in edges:
            if owner(source) in below:
                below.add(owner(target))
        for source, target in reversed(edges):
            if owner(target) in above:
                above.add(owner(source))
        return [port for port in range(self.n_ports)
                if self.ports[port].kind.is_positive
                and owner(port) not in below
                and owner(self.edges[port]) not in above]

    def hole(
            self, pattern: Map, homomorphism: tuple
            ) -> tuple[tuple[int, ...], tuple[int, ...]] | None:
        """
        The wires into and out of the image of a pattern, named as in
        :meth:`wiring`, a straight wire of the pattern cut in two at the
        hole, or ``None`` if a wire would go through the hole twice.

        Parameters:
            pattern : The map matched.
            homomorphism : A homomorphism from it, see :meth:`homomorphisms`.
        """
        boxes, wires = homomorphism
        straight = dict(zip((
            i for i in range(len(pattern.dom))
            if pattern.edges[i] not in pattern.owners), wires))
        start = pattern.n_ports - len(pattern.cod)
        inputs, outputs = [], [None] * len(pattern.cod)
        for i in range(len(pattern.dom)):
            if i in straight:
                inputs.append(straight[i])
                outputs[pattern.edges[i] - start] = self.edges[straight[i]]
            else:
                inputs.append(self.edges[self.image(
                    pattern, pattern.edges[i], boxes)])
        for j, port in enumerate(pattern.edges[start:]):
            if port in pattern.owners:
                outputs[j] = self.image(pattern, port, boxes)
        image = {port for j in boxes for port in self._box_port_indices[j]}
        kinds = [
            self.ports[port].kind  # ty: ignore[invalid-argument-type]
            for port in outputs]
        positive = [kind.is_positive for kind in kinds]
        ends = [self.edges[port] if is_positive else port
                for port, is_positive in zip(outputs, positive)]
        if image & set(inputs + ends) or len(set(inputs)) < len(inputs)\
                or len(set(ends)) < len(ends):
            return None
        return tuple(inputs), tuple(outputs)  # ty: ignore[invalid-return-type]

    def complement(self, pattern: Map, homomorphism: tuple) -> Match:
        """
        The pushout complement of a homomorphism, i.e. the diagram with a
        hole that gives back the diagram of ``self`` up to interchange once
        the pattern is put in it, or ``None`` if there is none.

        This is the map with the image of the pattern contracted into one
        box, the :meth:`hole`, and swept down with :meth:`sweep`: if no line
        sweeps it, the pattern cannot be cut out of ``self`` without
        crossing a wire. A connected map is a diagram up to interchange, see
        :cite:t:`DelpeuchVicary22`, Section 8, so that over a planar
        category, unlike a hypergraph category, there is at most one
        pushout complement. Over a :class:`SpacialCategory`, so is any map:
        a component that touches nothing else, the hole included when the
        pattern has no boundary, can go in any face.

        Parameters:
            pattern : The map matched.
            homomorphism : A homomorphism from it, see :meth:`homomorphisms`.
        """
        hole, (boxes, _) = self.hole(pattern, homomorphism), homomorphism
        floating = not pattern.dom and not pattern.cod\
            and len(boxes) < len(self.boxes)
        if hole is None or floating and not issubclass(
                self.category, SpacialCategory):
            return None  # ty: ignore[invalid-return-type]
        last: dict[str, int] = {}
        for p, box in enumerate(pattern.boxes):
            host_index = boxes[p]
            for location in getattr(box, "locations", ()):
                if location in last and last[location] > host_index:
                    return None  # ty: ignore[invalid-return-type]
                last[location] = host_index
        dom, vertices, cod = self.wiring(
            port for port in hole[1] if not self.ports[port].kind.is_positive)
        kept = [j for j in range(len(self.boxes)) if j not in boxes]
        vertices = [vertices[j] for j in kept] + [hole]
        kept_index = {j: idx for idx, j in enumerate(kept)}
        vertex_of = [kept_index.get(j, len(kept))
                     for j in range(len(self.boxes))]
        before = self.location_order(vertex_of)
        try:
            order = self.sweep(dom, vertices, cod, before=before)
        except AxiomError:
            return None  # ty: ignore[invalid-return-type]
        return self.context(vertices, order, kept)

    def context(
            self, vertices: list, order: list[tuple[int, int]],
            kept: list[int]) -> Match:
        """
        The diagram with a hole met by a line sweeping down a map, see
        :meth:`sweep`, the hole being the last of the vertices.

        Parameters:
            vertices : The inputs and outputs of each box and of the hole.
            order : The order of the vertices and the offset of each.
            kept : The boxes of ``self`` that each vertex but the last is.
        """
        # pylint: disable=import-outside-toplevel
        from discopy.monoidal import Match
        cut, step = list(range(len(self.dom))), [
            vertex for vertex, _ in order].index(len(kept))
        for vertex, offset in order[:step + 1]:
            inputs, outputs = vertices[vertex]
            left, right = (
                self.ob().tensor(*(self.ports[wire].obj for wire in wires))
                for wires in (cut[:offset], cut[offset + len(inputs):]))
            cut[offset:offset + len(inputs)] = outputs
        above, below = ([(self.boxes[kept[vertex]], i) for vertex, i in part]
                        for part in (order[:step], order[step + 1:]))
        return Match(
            above=self.category.decode(self.dom, above),
            below=self.category.decode(self.ob().tensor(*(
                self.ports[wire].obj for wire in cut)), below),
            left=left, right=right)

    def match(self, pattern: Map) -> Iterator[Match]:
        """
        The matches of a pattern, each a diagram with a hole, see
        :meth:`complement`.

        Parameters:
            pattern : The map to match, e.g. the left side of a rule.

        Raises:
            AxiomError : If the map or the pattern is not
                :attr:`is_progressive`, or if the map is not connected and the
                category is not a :class:`SpacialCategory`: the map of a
                diagram does not say in which face a component that touches
                nothing else lies, which only a spacial category does not
                mind, see :mod:`~discopy.spacial`.

        Example
        -------
        The caps of the spiral look nested, but three of their six pairs can
        be pulled side by side.

        >>> from discopy.drawing import spiral
        >>> diagram = spiral(3)
        >>> cap = diagram.boxes[1]
        >>> host, pattern = diagram.to_map(), (cap @ cap).to_map()
        >>> len(list(host.homomorphisms(pattern)))
        6
        >>> matches = list(host.match(pattern))
        >>> len(matches)
        3
        >>> assert all(
        ...     match.substitute(cap @ cap).normal_form()
        ...     == diagram.normal_form() for match in matches)
        """
        if len(self.connected_components) > 1 and not issubclass(
                self.category, SpacialCategory):
            raise AxiomError(messages.NOT_CONNECTED.format(self))
        self.assert_isprogressive()
        pattern.assert_isprogressive()
        for homomorphism in self.homomorphisms(pattern, beside=True):
            context = self.complement(pattern, homomorphism)
            if context is not None:
                yield context

    def rewrite(self, *rules: tuple[Map, Map]) -> Iterator[Map]:
        """
        The rewrites of a map in one step, i.e. for each rule
        ``left, right`` and each :meth:`match` of ``left``, the map with
        ``right`` put in the hole.

        Parameters:
            rules : The rules, each a pair of parallel maps.

        Example
        -------
        >>> from discopy.monoidal import Ty, Box
        >>> X = Ty("X")
        >>> f, g = Box("f", X, X), Box("g", X, X)
        >>> rule = ((f >> g).to_map(), (g >> f).to_map())
        >>> rewrite, = (f >> g >> f).to_map().rewrite(rule)
        >>> print(rewrite.to_diagram())
        g >> f >> f
        """
        for left, right in rules:
            if (left.dom, left.cod) != (right.dom, right.cod):
                raise AxiomError(messages.NOT_PARALLEL.format(left, right))
            target = right.to_diagram()
            for context in self.match(left):
                yield context.substitute(target).to_map()

    def normalize(self, *rules: tuple[Map, Map]) -> Iterator[Map]:
        """
        Rewrite with the first of the :meth:`rewrite` steps until there are
        none, yielding each step: it terminates if the rules do.

        Parameters:
            rules : The rules, each a pair of parallel maps.

        Example
        -------
        The spiral of :cite:t:`DelpeuchVicary22` is a path wound around its
        centre, a cap whose right leg ends in a counit, so that rewriting
        from there unwinds it to nothing in ``2n + 1`` steps. Pulling
        its boxes until the pattern is in one piece would take a cubic
        number of steps instead, and the normal form of the spiral, where
        the counit is the last box, does not have it in one piece at all.

        >>> from discopy.drawing import spiral
        >>> from discopy.monoidal import Ty, Id
        >>> X = Ty("x")
        >>> unit, cap, counit, cup = (spiral(1).boxes[i] for i in range(4))
        >>> rules = [((cap >> X @ counit).to_map(), unit.to_map()),
        ...          ((unit @ X >> cup).to_map(), counit.to_map()),
        ...          ((unit >> counit).to_map(), Id().to_map())]
        >>> for diagram in (spiral(5), spiral(5).normal_form()):
        ...     steps = list(diagram.to_map().normalize(*rules))
        ...     assert len(steps) == 11 and steps[-1] == Id().to_map()
        """
        graph = next(self.rewrite(*rules), None)
        while graph is not None:
            yield graph
            graph = next(graph.rewrite(*rules), None)

    def normal_form(self, *rules: tuple[Map, Map]) -> Map:
        """
        The last step of :meth:`normalize`, i.e. a map to which no rule
        applies.

        Parameters:
            rules : The rules, each a pair of parallel maps.
        """
        result = self
        for result in self.normalize(*rules):
            pass
        return result

    def to_hypergraph(self):
        """
        Forget orientation and return the underlying bijective hypergraph
        given by the edge permutation. See documentation of
        :func:``Hypergraph.from_map`` for an example.
        """
        return cospan.hypergraph.Hypergraph[self.category].from_map(self)

    def to_dot(
            self, engine="dot", seed=None, graph_attr=None,
            port_indices=False) -> str:
        """
        Encode the combinatorial map as Graphviz DOT.

        The drawing has HTML-table nodes for the boundary interfaces and for
        each box, with one table port for each object in the signature, and
        one direct edge per 2-cycle of ``edges``.

        Parameters:
            engine : The Graphviz layout engine.
            seed : An optional Graphviz layout seed.
            graph_attr : Additional graph attributes.
            port_indices : Whether to display port indices.

        >>> from discopy.compact import Ty, Map
        >>> Map.id(Ty("X")).to_dot().startswith("graph cmap")
        True
        """
        attrs = {
            "layout": engine,
            "rankdir": "TB",
            "overlap": "false",
            "splines": "true",
            "outputorder": "edgesfirst",
            "bgcolor": "white",
            "fontname": "DejaVu Sans",
            "margin": "0.04",
        } | (graph_attr or {})
        if seed is not None:
            attrs["start"] = str(seed)

        class Html:
            def __init__(self, value):
                self.value = value

        def escape(value):
            return str(value).replace("\\", "\\\\").replace('"', r'\"')

        def escape_html(value):
            return str(value).replace("&", "&amp;").replace(
                "<", "&lt;").replace(">", "&gt;").replace(
                    '"', "&quot;")

        def attr_string(attributes):
            return ", ".join(
                f"{key}=<{value.value}>" if isinstance(value, Html)
                else f'{key}="{escape(value)}"'
                for key, value in sorted(attributes.items()))

        def boundary_label(port_index):
            return f"{port_index}" if port_indices else ""

        def boundary_cell(port_index, port):
            tooltip = escape_html(f"{port.kind} {port.i}: {port.obj}")
            return (
                f'<TD PORT="p{port_index}" TOOLTIP="{tooltip}" '
                f'BORDER="0" CELLPADDING="4">'
                f'{escape_html(boundary_label(port_index))}</TD>')

        def boundary_table(port_indices):
            return (
                '<TABLE BORDER="0" CELLBORDER="0" CELLSPACING="0"><TR>'
                + "".join(
                    boundary_cell(port_index, self.ports[port_index])
                    for port_index in port_indices)
                + "</TR></TABLE>")

        def port_cell(port_index, port, colspan, width):
            tooltip = escape_html(
                f"{port.kind} {port.i}: {port.obj} ({port.side})")
            text = escape_html(port_index) if port_indices else ""
            cellpadding = 2 if port_indices else 0
            height = 18 if port_indices else 0
            fixedsize = ' FIXEDSIZE="TRUE"' if port_indices else ""
            return (
                f'<TD PORT="p{port_index}" TOOLTIP="{tooltip}" '
                f'BORDER="0" CELLPADDING="{cellpadding}" '
                f'COLSPAN="{colspan}" WIDTH="{width}" '
                f'HEIGHT="{height}"{fixedsize}>{text}</TD>')

        def port_row(port_indices, grid, box_width):
            colspan = grid // len(port_indices)
            width = round(box_width / len(port_indices))
            return "<TR>" + "".join(
                port_cell(
                    port_index, self.ports[port_index], colspan, width)
                for port_index in port_indices) + "</TR>"

        def box_table(vertex, box):
            box_ports = self._box_port_indices[vertex]
            dom_ports = box_ports[:len(box.dom)]
            cod_ports = tuple(reversed(box_ports[len(box.dom):]))
            dom_arity, cod_arity = len(dom_ports), len(cod_ports)
            grid = lcm(dom_arity or 1, cod_arity or 1)
            box_width = 18 * max(dom_arity, cod_arity, 1)
            rows = []
            if dom_ports:
                rows.append(port_row(dom_ports, grid, box_width))
            box_label = getattr(box, "drawing_name", box.name)
            rows.append(
                f'<TR><TD BORDER="1" CELLPADDING="6" '
                f'COLSPAN="{grid}" WIDTH="{box_width}">'
                f'{escape_html(box_label)}</TD></TR>')
            if cod_ports:
                rows.append(port_row(cod_ports, grid, box_width))
            return (
                '<TABLE BORDER="0" CELLBORDER="0" CELLSPACING="0">'
                + "".join(rows) + "</TABLE>")

        node_attrs = {
            "color": "black", "fontname": "DejaVu Sans", "fontsize": "12",
            "margin": "0", "shape": "plain"}
        edge_attrs = {
            "color": "black", "fontname": "DejaVu Sans", "fontsize": "9",
            "headclip": "true", "penwidth": "1.4", "tailclip": "true"}
        lines = [
            "graph cmap {",
            f"  graph [{attr_string(attrs)}];",
            f"  node [{attr_string(node_attrs)}];",
            f"  edge [{attr_string(edge_attrs)}];",
        ]

        port_nodes = {}
        for vertex in range(len(self.boxes)):
            box = self.boxes[vertex]
            attributes = {"label": Html(box_table(vertex, box))}
            lines.append(
                f"  v{vertex} [{attr_string(attributes)}];")
            for port_index in self._box_port_indices[vertex]:
                compass = "n" if self.ports[
                    port_index].kind == "dom" else "s"
                port_nodes[port_index] = (
                    f"v{vertex}:p{port_index}:{compass}")
        input_ports = [
            i for i, port in enumerate(self.ports)
            if port.kind == PortKind.INPUT]
        output_ports = [
            i for i, port in enumerate(self.ports)
            if port.kind == PortKind.OUTPUT]
        for name, ports, compass in [
                (PortKind.INPUT, input_ports, "s"),
                (PortKind.OUTPUT, output_ports, "n")]:
            if not ports:
                continue
            attributes = {"label": Html(boundary_table(ports))}
            lines.append(f"  {name} [{attr_string(attributes)}];")
            for port_index in ports:
                port_nodes[port_index] = f"{name}:p{port_index}:{compass}"

        for rank, name, ports in [
                ("min", "input", input_ports),
                ("max", "output", output_ports)]:
            if ports:
                lines.append(f"  {{ rank={rank}; {name}; }}")

        for i, loop in enumerate(self.loops):
            attributes = {
                "label": "",
                "width": "0.08",
                "height": "0.08",
                "shape": "point",
                "tooltip": f"loop {i}: {loop}"}
            lines.append(f"  loop{i} [{attr_string(attributes)}];")
            attributes = {"len": "0.85", "label": loop}
            lines.append(
                f"  loop{i} -- loop{i} "
                f"[{attr_string(attributes)}];")

        def node_name(port_index):
            return port_nodes[port_index]

        def port_label(port_index):
            return self.ports[port_index].obj

        def edge_labels(left, right):
            left_label, right_label = port_label(left), port_label(right)
            if left_label == right_label:
                return {"label": left_label}
            return {"taillabel": left_label, "headlabel": right_label}

        for i, j in enumerate(self.edges):
            if i < j:
                attributes = {
                    "len": "0.85", "labeldistance": "1.6"} | edge_labels(i, j)
                lines.append(
                    f"  {node_name(i)} -- {node_name(j)} "
                    f"[{attr_string(attributes)}];")
        lines.append("}")
        return "\n".join(lines) + "\n"

    def draw(
            self, path=None, doctest=None, engine="dot", format=None,
            seed=None, show=None, graph_attr=None, port_indices=False,
            block=True, tol=20):
        """
        Draw as a combinatorial map using Graphviz.

        This is intended for map-like pictures rather than the usual DisCoPy
        box-and-wire drawing.

        If ``path`` ends in ``.dot`` or ``.gv``, write DOT source. Otherwise,
        render with Graphviz. When ``show`` is true, display the rendered graph
        in a matplotlib window.

        Parameters:
            path : The output path, or ``None`` to display the map.
            engine : The Graphviz layout engine.
            format : The rendered format, inferred from ``path`` by default.
            seed : An optional Graphviz layout seed.
            show : Whether to display the rendered image.
            graph_attr : Additional Graphviz graph attributes.
            port_indices : Whether to display port indices.
            block : Whether displaying blocks execution.

        Scalar loops are drawn as dots with a loop, but the combinatorial map
        structure does not let us retain inclusion of such loops:

        >>> from discopy.compact import Ty, Map
        >>> X, Y, Z = map(Ty, "XYZ")
        >>> (Map.caps((X @ Y).r, X @ Y) >> Map.cups((X @ Y).l, X @ Y)).draw(
        ...     doctest="docs/_static/combinatorial/scalar-loop.dot",
        ...     show=False)

        .. graphviz:: /_static/combinatorial/scalar-loop.dot
            :align: center
        """
        dot = self.to_dot(
            engine=engine, seed=seed, graph_attr=graph_attr,
            port_indices=port_indices)

        from discopy.drawing import backend
        path, compare = backend.doctest_or_path(path, doctest)
        show = show if show is not None else path is None
        if path is not None:
            path_str = str(path)
            suffix = path_str.rsplit(".", 1)[-1].lower()\
                if "." in path_str else ""
            if suffix in ["dot", "gv"]:
                def save(actual_path):
                    with open(
                            actual_path, "w", encoding="utf-8",
                            newline="\n") as stream:
                        stream.write(dot)
                if compare:
                    backend.save_and_compare(path, save, tol=tol)
                else:
                    save(path)
                return

        executable = shutil.which(engine) or shutil.which("dot")
        if executable is None:
            raise RuntimeError(
                f"Graphviz executable {engine!r} was not found.")

        if path is not None:
            output_format = format or suffix or "svg"

            def save(actual_path):
                subprocess.run(
                    [executable, f"-T{output_format}", "-o", actual_path],
                    input=dot.encode(), check=True)
            if compare:
                backend.save_and_compare(path, save, tol=tol)
            else:
                save(path)
        if not show:
            return

        png = subprocess.run(
            [executable, "-Tpng"], input=dot.encode(),
            capture_output=True, check=True).stdout
        import matplotlib.image as mpimg
        import matplotlib.pyplot as plt
        image = mpimg.imread(BytesIO(png), format="png")
        height, width = image.shape[:2]
        figsize = (max(width / 100, 1), max(height / 100, 1))
        figure, axis = plt.subplots(figsize=figsize, facecolor="white")
        axis.imshow(image)
        axis.axis("off")
        figure.subplots_adjust(
            top=1, bottom=0, right=1, left=0, hspace=0, wspace=0)
        plt.show(block=block)
        return
