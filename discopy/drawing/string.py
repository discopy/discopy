"""
The category of labeled progressive plane graphs.

This was first defined in :cite:t:`JoyalStreet88`.

Summary
-------

.. autosummary::
    :template: class.rst
    :nosignatures:
    :toctree:

    Point
    PlaneGraph
    Diagram

Gallery
-------

The drawing parameters below are exercised by the documentation itself.

>>> from discopy import monoidal
>>> Ty, Box, Id = monoidal.Ty, monoidal.Box, monoidal.Diagram.id
>>> X = Ty("X")

Boxes and wires reserve enough horizontal space for their labels:

>>> (Box("f", X, X @ X)
...  >> Box("a_box_with_a_very_long_name", X @ X, X)
...  >> Box("g", X, X)).draw(
...      aspect="equal", doctest="docs/_static/drawing/long-box-name.svg")

.. image:: /_static/drawing/long-box-name.svg
    :align: center

>>> (Box("$\\\\Lambda$", X, X, min_width=3) @ Box("f", X, X)).draw(
...     aspect="equal", doctest="docs/_static/drawing/box-min-width.svg")

.. image:: /_static/drawing/box-min-width.svg
    :align: center

>>> long_type = Ty("a_long_type_name")
>>> long_type.inside[0].min_right_margin = 1.5
>>> Id(X @ long_type @ X).draw(aspect="equal",
...     doctest="docs/_static/drawing/wire-min-right-margin.svg")

.. image:: /_static/drawing/wire-min-right-margin.svg
    :align: center

>>> custom = Ty("custom_margin_wire")
>>> custom.inside[0].right_margin = 3
>>> Id(X @ custom @ X).draw(
...     aspect="equal", doctest="docs/_static/drawing/wire-custom-margin.svg")

.. image:: /_static/drawing/wire-custom-margin.svg
    :align: center

>>> Box("f", X, X @ Ty("a_long_output_type")).draw(
...     aspect="equal", doctest="docs/_static/drawing/wire-auto-margin.svg")

.. image:: /_static/drawing/wire-auto-margin.svg
    :align: center

>>> (Box("$\\\\int_a^b f(x)\\\\,dx = \\\\sqrt{2}$", X, X)
...  @ Box("f", X, X)).draw(
...      aspect="equal", doctest="docs/_static/drawing/long-latex-name.svg")

.. image:: /_static/drawing/long-latex-name.svg
    :align: center

Bubbles, grammatical diagrams and quantum circuits use the same backend:

>>> (X @ Box("s", Ty(), Ty())).bubble().draw(
...     wire_labels=False,
...     doctest="docs/_static/drawing/bubble-straight-wire.svg")

.. image:: /_static/drawing/bubble-straight-wire.svg
    :align: center

A bubble whose inside and outside have a different number of wires keeps its
boundary, see issue #520:

>>> Box("f", X, X ** 3).bubble(dom=X ** 3, cod=X).draw(
...     doctest="docs/_static/drawing/bubble-uneven-wires.svg")

.. image:: /_static/drawing/bubble-uneven-wires.svg
    :align: center

>>> from discopy.compact import (
...     Cap, Ty as RTy, Box as RBox, Id as RId)
>>> n, s = map(RTy, "ns")
>>> who = (Cap(n.r, n) >> RId(n.r) @ RBox("copy", n, n @ n)
...        >> RId(n.r @ n) @ Cap(s, s.l) @ RId(n)
...        >> RId(n.r) @ RBox("update", n @ s, s) @ RId(s.l @ n))
>>> who.draw(aspect="equal", doctest="docs/_static/drawing/who-ansatz.svg")

.. image:: /_static/drawing/who-ansatz.svg
    :align: center

>>> from discopy.lambek.categorial import Eval, Ty as CTy, Word
>>> s, n = map(CTy, "sn")
>>> sentence = (Word("Alice", n) @ Word("loves", (n >> s) << n)
...             @ Word("Bob", n) >> n @ Eval((n >> s) << n) >> Eval(n >> s))
>>> sentence.draw(
...     aspect="equal", doctest="docs/_static/drawing/categorial-grammar.svg")

.. image:: /_static/drawing/categorial-grammar.svg
    :align: center

>>> from discopy.quantum.zx import Z, X, Id as ZId, SWAP
>>> bialgebra = (Z(1, 2) @ Z(1, 2) >> ZId(1) @ SWAP @ ZId(1)
...              >> X(2, 1) @ X(2, 1))
>>> (bialgebra + bialgebra).draw(
...     aspect="equal", doctest="docs/_static/drawing/bialgebra.svg")

.. image:: /_static/drawing/bialgebra.svg
    :align: center

>>> from discopy.quantum import qubit, H, sqrt, Bra, Ket, CX
>>> bell = sqrt(2) >> Ket(0, 0) >> H @ qubit >> CX >> Bra(0) @ qubit
>>> bell.draw(aspect="equal", doctest="docs/_static/drawing/bell-state.svg")

.. image:: /_static/drawing/bell-state.svg
    :align: center

A controlled gate over distinct wires, e.g. a classically-controlled gate,
picks the x-coordinate of its control from the wire it sits on:

>>> bit, qubit = Ty("bit"), Ty("qubit")
>>> gate = Box("F", qubit, qubit)
>>> controlled = Box(
...     "CF", bit @ qubit, bit @ qubit,
...     draw_as_controlled=True, controlled=gate, distance=1)
>>> left_controlled = Box(
...     "FC", qubit @ bit, qubit @ bit,
...     draw_as_controlled=True, controlled=gate, distance=-1)
>>> (controlled @ left_controlled).draw(
...     doctest="docs/_static/drawing/controlled-classical.svg")

Coloured regions are also checked as part of the gallery:

>>> Colour, Wire = monoidal.Colour, monoidal.Wire
>>> ol, o1, o2, o_r, o3, o4 = map(
...     Colour, ("red", "orange", "gold", "green", "blue", "purple"))
>>> il, i1, i_r, i2 = map(
...     Colour, ("cyan", "magenta", "brown", "pink"))
>>> outer_dom = Ty(
...     Wire("d", ol, o1), Wire("c", o1, o2), Wire("c", o2, o_r))
>>> outer_cod = Ty(
...     Wire("b", ol, o3), Wire("a", o3, o4), Wire("a", o4, o_r))
>>> inner_dom = Ty(Wire("a", il, i1), Wire("b", i1, i_r))
>>> inner_cod = Ty(Wire("c", il, i2), Wire("d", i2, i_r))
>>> Box("f", inner_dom, inner_cod).bubble(
...     dom=outer_dom, cod=outer_cod, name="g").draw(wire_labels=False,
...         doctest="docs/_static/drawing/coloured-bubble.svg")

.. image:: /_static/drawing/coloured-bubble.svg
    :align: center

The regions of a crossing follow its strands, see
:meth:`~discopy.drawing.backend.Backend.region_separators`:

>>> from discopy import symmetric
>>> red, blue = Colour("red"), Colour("blue")
>>> symmetric.Permutation(symmetric.Ty(*(
...     symmetric.Wire(name, dom, cod) for name, dom, cod in [
...         ("x", red, blue), ("y", blue, red), ("z", red, blue)])),
...     [2, 1, 0]).draw(
...     doctest="docs/_static/drawing/coloured-permutation.svg")

.. image:: /_static/drawing/coloured-permutation.svg
    :align: center
"""


from __future__ import annotations

import itertools
from copy import copy
from math import isfinite
from typing import Callable, Iterable, NamedTuple, TYPE_CHECKING, Sequence
import dataclasses
from dataclasses import dataclass

import networkx as nx

from discopy import messages
from discopy.drawing import backend, Node, Point
from discopy.config import (
    BOX_DRAWING_ATTRIBUTES, COLOUR_DRAWING_ATTRIBUTES, TRANSPARENT, WEDGES)
from discopy.abc import (
    MonoidalCategory, SymmetricCategory, TracedCategory)

from discopy.python import finset
from discopy.utils import (
    assert_isinstance, assert_iscomposable, unbiased, category, RichDisplay)

if TYPE_CHECKING:
    from discopy import monoidal


def trailing_margin(ob) -> float:
    """ The extra width needed to the right of the last wire of a type. """
    return max(
        0, getattr(ob, "right_margin", 0) - 0.5,
        getattr(ob, "min_right_margin", 0))


def sign(number: float) -> int:
    """ The sign of a number, -1, 0 or 1. """
    return (number > 0) - (number < 0)


def cross(a: Point, b: Point, c: Point, d: Point) -> bool:
    """ Whether the segments ``ab`` and ``cd`` properly intersect. """
    def side(p, q, r):
        return sign((q.x - p.x) * (r.y - p.y) - (q.y - p.y) * (r.x - p.x))
    return side(a, b, c) * side(a, b, d) < 0 and side(c, d, a) * side(
        c, d, b) < 0


def through(a: Point, b: Point, low: Point, high: Point) -> bool:
    """
    Whether the segment ``ab`` passes through the inside of the rectangle
    with corners ``low, high``, by Liang-Barsky clipping: touching its sides
    does not count.
    """
    start, end = 0., 1.
    for p, q in [(a.x - b.x, a.x - low.x), (b.x - a.x, high.x - a.x),
                 (a.y - b.y, a.y - low.y), (b.y - a.y, high.y - a.y)]:
        if p == 0 and q <= 0:
            return False
        if p < 0:
            start = max(start, q / p)
        elif p > 0:
            end = min(end, q / p)
    return start < end


def touch(a: Point, b: Point, c: Point, d: Point) -> bool:
    """ Whether the closed segments ``ab`` and ``cd`` share a point. """
    def side(p, q, r):
        return sign((q.x - p.x) * (r.y - p.y) - (q.y - p.y) * (r.x - p.x))

    def within(p, q, r):
        return min(p.x, q.x) <= r.x <= max(p.x, q.x)\
            and min(p.y, q.y) <= r.y <= max(p.y, q.y)
    sides = side(a, b, c), side(a, b, d), side(c, d, a), side(c, d, b)
    if sides[0] * sides[1] < 0 and sides[2] * sides[3] < 0:
        return True
    return any(s == 0 and within(p, q, r) for s, (p, q, r) in zip(sides, [
        (a, b, c), (a, b, d), (c, d, a), (c, d, b)]))


def curve(a: Point, b: Point, steps: int = 8) -> list[tuple[Point, Point]]:
    """
    The quadratic Bézier curve from ``a`` to ``b`` with control point
    ``(a.x, b.y)``, the way a backend draws a wire, as ``steps`` segments.

    >>> curve(Point(0, 0), Point(2, 1), steps=2)
    [(Point(x=0.0, y=0.0), Point(x=0.5, y=0.75)), \
(Point(x=0.5, y=0.75), Point(x=2.0, y=1.0))]
    """
    points = [Point(a.x + t * t * (b.x - a.x), a.y + (2 - t) * t * (b.y - a.y))
              for t in (i / steps for i in range(steps + 1))]
    return list(zip(points, points[1:]))


def between(a: Point, b: Point, t: float) -> Point:
    """ The point a fraction ``t`` of the way from ``a`` to ``b``.

    >>> between(Point(0, 0), Point(4, 2), .25)
    Point(x=1.0, y=0.5)
    """
    return Point(a.x + t * (b.x - a.x), a.y + t * (b.y - a.y))


def ease(t: float) -> float:
    """ The smoothstep of ``t``, slow at both ends, see :meth:`Diagram.morph`.

    >>> [ease(t) for t in (0, .25, .5, 1)]
    [0, 0.15625, 0.5, 1]
    """
    return t * t * (3 - 2 * t)


def corners(points) -> tuple[Point, Point]:
    """ The lower left and upper right corners of the box around ``points``.

    >>> corners([Point(0, 2), Point(1, 1)])
    (Point(x=0, y=1), Point(x=1, y=2))
    """
    points = list(points)
    return (Point(min(p.x for p in points), min(p.y for p in points)),
            Point(max(p.x for p in points), max(p.y for p in points)))


def align(xs: Sequence, ys: Sequence, score) -> list[tuple[int, int]]:
    """
    The pairs ``(i, j)``, increasing in both, of the order-preserving
    matching of ``xs`` with ``ys`` of greatest total ``score``, which pairs
    no two items of score ``0`` or less, as a longest common subsequence.

    >>> align("abcd", "acxd", lambda x, y: float(x == y))
    [(0, 0), (2, 1), (3, 3)]
    """
    best = [[0.] * (len(ys) + 1) for _ in range(len(xs) + 1)]
    for i, x in reversed(list(enumerate(xs))):
        for j, y in reversed(list(enumerate(ys))):
            best[i][j] = max(best[i + 1][j], best[i][j + 1],
                             best[i + 1][j + 1] + max(score(x, y), 0))
    pairs, i, j = [], 0, 0
    while i < len(xs) and j < len(ys):
        if best[i][j] == best[i + 1][j]:
            i += 1
        elif best[i][j] == best[i][j + 1]:
            j += 1
        else:
            pairs, i, j = pairs + [(i, j)], i + 1, j + 1
    return pairs


def meet(test, path: list, other: list) -> bool:
    """ Whether ``test`` holds of a segment of ``path`` and of ``other``. """
    return any(test(*p, *q) for p in path for q in other)


def overlap(a: Point, b: Point, c: Point, d: Point) -> bool:
    """ Whether the rectangles with corners ``a, b`` and ``c, d`` overlap. """
    return a.x < d.x and c.x < b.x and a.y < d.y and c.y < b.y


class PlaneGraph(NamedTuple):
    """ A plane graph is a graph with a mapping from nodes to points. """
    graph: nx.DiGraph
    positions: dict[Node, Point]

    def __repr__(self):
        """
        The graph as the adjacency of each of its nodes sorted by
        :attr:`~discopy.utils.Node.index`, rather than its address: the order
        the graph happens to store its nodes in is no part of the plane
        graph, and an adjacency also names a node with no edge, which an
        edge list would lose.

        Example
        -------
        >>> from discopy import monoidal
        >>> from discopy.drawing import string
        >>> from discopy.monoidal import Ty, Box
        >>> X = Ty("X")
        >>> f = Box("f", X, X)
        >>> assert eval(repr(f.to_drawing())) == f.to_drawing()
        """
        def key(node):
            return node.index, repr(node)

        nodes = sorted(self.graph.nodes, key=key)
        adjacency = {
            node: sorted(self.graph.successors(node), key=key)
            for node in nodes}
        positions = dict(
            sorted(self.positions.items(), key=lambda item: key(item[0])))
        return f"PlaneGraph(graph=nx.DiGraph({adjacency}), "\
               f"positions={positions})"


def swap_colours(wire):
    """
    The wire a trace loops back along, the colours on its sides swapped,
    e.g. a ribbon edge coming back up on the other side of its ribbon.
    """
    result = copy(wire)
    result.dom, result.cod = wire.cod, wire.dom
    result.ribbon = COLOUR_DRAWING_ATTRIBUTES["ribbon"](result)
    return result


def bubble_columns(
        arg_wire_map: tuple[int | None, ...], inside: int
        ) -> tuple[list[int], list[int], list[int], int]:
    """
    The columns of the wires outside and inside one side of a bubble, given
    for each wire outside the index of the wire inside it goes straight
    through as, or ``None``: each wire that goes straight shares its column,
    the others each have their own, in the order of the wires.

    Parameters:
        arg_wire_map : The index inside for each wire outside, or ``None``.
        inside : The number of wires inside.

    Returns:
        The columns of the wires outside, of those inside, those of the wires
        that end at the bubble, and the number of columns.

    >>> bubble_columns((None, 0), 1)
    ([0, 1], [1], [0], 2)
    >>> bubble_columns((1, ), 2)
    ([1], [0, 1], [0], 2)
    """
    mapped = [k for k in arg_wire_map if k is not None]
    if mapped != sorted(set(mapped)) or any(
            not 0 <= k < inside for k in mapped):
        raise ValueError(
            "A wire map sends the wires outside a bubble to distinct wires "
            f"inside in the same order, got {arg_wire_map} "
            f"for {inside} wires.")
    outer, inner, free, column = [], [], [], 0
    for k in arg_wire_map:
        if k is None:
            outer.append(column)
            free.append(column)
            column += 1
            continue
        while len(inner) <= k:
            if len(inner) < k:
                free.append(column)
            inner.append(column)
            column += 1
        outer.append(inner[k])
    while len(inner) < inside:
        free.append(column)
        inner.append(column)
        column += 1
    return outer, inner, free, column


@category
@dataclass
class Diagram(
        SymmetricCategory["monoidal.Ty", "Diagram"],
        TracedCategory["monoidal.Ty", "Diagram"], RichDisplay):
    """
    A string diagram drawn in the plane, i.e. a plane graph with designated
    input and output types.

    Its dagger is the reflection along the horizontal axis, which is
    involutive, while the layout is compared on the nose: reversing a
    composite or a tensor can lay the same diagram out with other positions,
    see :meth:`dagger`.

    Parameters:
        inside (PlaneGraph) : The plane graph underlying the drawing.
        dom (monoidal.Ty) : The domain of the drawing, i.e. its input type.
        cod (monoidal.Ty) : The codomain of the drawing, i.e. its output type.
        boxes (tuple[monoidal.Box, ...]) : The boxes inside the drawing.
        width (float) : The width of the drawing.
        height (float) : The height of the drawing.
        _check (bool) : Whether to call :meth:`validate_attributes` and
            give each box the drawing attributes it lacks.

    With ``_check``, the constructor gives each box of the drawing, i.e. of
    ``boxes``, of its nodes, its edges and its positions, every attribute of
    ``BOX_DRAWING_ATTRIBUTES`` it lacks, at its default, as
    :meth:`from_box` does, and a dagger those of the box it is the dagger
    of. This writes onto the boxes it is given. The repr of
    a box leaves out its drawing attributes at their default, so this is what
    makes ``eval(repr(drawing))`` draw as the drawing.

    Example
    -------
    >>> from discopy.monoidal import Box, Ty
    >>> f = Box("f", Ty("x"), Ty("y"))
    >>> drawing = f.to_drawing()
    >>> assert isinstance(drawing, Diagram)
    >>> assert (drawing.dom, drawing.cod) == (f.dom, f.cod)
    >>> assert drawing.dagger().dagger() == drawing

    .. admonition:: Summary

        .. autosummary::

            validate_attributes
            draw
            from_box
            id
            then
            tensor
            dagger
            bubble
            frame
    """
    has_dagger = True
    inside: PlaneGraph
    dom: "monoidal.Ty"
    cod: "monoidal.Ty"
    boxes: tuple["monoidal.Box", ...] = ()
    width: float = 0
    height: float = 0

    graph = property(lambda self: self.inside.graph)
    nodes = property(lambda self: self.graph.nodes)
    edges = property(lambda self: self.graph.edges)
    positions = property(lambda self: self.inside.positions)

    yanking = TracedCategory.yanking.inapplicable(
        messages.PLANAR_YANKING)
    dagger_contravariance = MonoidalCategory.dagger_contravariance\
        .failing(messages.DRAWING_DAGGER_LAYOUT)
    dagger_monoidality = MonoidalCategory.dagger_monoidality.failing(
        messages.DRAWING_DAGGER_LAYOUT)
    permutation_composition = SymmetricCategory.permutation_composition\
        .failing(messages.DRAWING_PLUMBING)
    permutation_inverse = SymmetricCategory.permutation_inverse.failing(
        messages.DRAWING_PLUMBING)
    permutation_swaps = SymmetricCategory.permutation_swaps.failing(
        messages.DRAWING_PLUMBING)
    swapping = SymmetricCategory.swapping.failing(
        messages.DRAWING_PLUMBING)
    braiding = SymmetricCategory.braiding.failing(
        messages.DRAWING_PLUMBING)
    hexagon_left = SymmetricCategory.hexagon_left.failing(
        messages.DRAWING_PLUMBING)
    hexagon_right = SymmetricCategory.hexagon_right.failing(
        messages.DRAWING_PLUMBING)
    braid_sliding = SymmetricCategory.braid_sliding.failing(
        messages.DRAWING_PLUMBING)

    def to_tree(self) -> dict:
        """
        A drawing has no tree, see :func:`~discopy.utils.dumps`: serialise the
        diagram it is the drawing of instead.

        >>> from discopy.monoidal import Box
        >>> from discopy.utils import dumps
        >>> dumps(Box("f", "x", "y").to_drawing())
        Traceback (most recent call last):
        ...
        TypeError: A drawing has no tree: it is the layout of a diagram, \
which to_drawing recomputes.
        """
        raise TypeError(messages.NO_TREE_DRAWING)

    def nodes_of_kind(self, kind):
        """
        The nodes of a kind, sorted by their :attr:`Node.index`: the order the
        graph happens to store them in is no part of the drawing.

        >>> from discopy.monoidal import Box
        >>> f, g = Box("f", "x", "y"), Box("g", "y", "z")
        >>> drawing = (f >> g).to_drawing()
        >>> assert drawing.dagger().dagger() == drawing
        """
        return sorted((node for node in self.nodes if node.kind == kind),
                      key=lambda node: node.index)

    box_nodes = property(lambda self: self.nodes_of_kind("box"))
    dom_nodes = property(lambda self: self.nodes_of_kind("dom"))
    cod_nodes = property(lambda self: self.nodes_of_kind("cod"))
    box_dom_nodes = property(lambda self: self.nodes_of_kind("box_dom"))
    box_cod_nodes = property(lambda self: self.nodes_of_kind("box_cod"))

    def __init__(
            self, inside, dom, cod, boxes=(), width=0, height=0, _check=True):
        self.inside, self.dom, self.cod = inside, dom, cod
        self.boxes, self.width, self.height = boxes, width, height
        if _check:
            self.validate_attributes()
            for box in (*boxes, *(node.box for nodes in (
                    self.nodes, self.positions, *self.edges) for node in nodes
                    if node.kind == "box")):
                # The repr of a dagger is that of the box it is the dagger
                # of, so it leaves out the defaults of that box.
                source = box.dagger() if box.is_dagger else box
                for attr, default in BOX_DRAWING_ATTRIBUTES.items():
                    if not hasattr(source, attr):
                        setattr(source, attr, default(source))
                    if not hasattr(box, attr):
                        setattr(box, attr, getattr(source, attr))

    def validate_attributes(self):
        """
        Check that the attributes of a drawing are consistent.

        >>> from discopy.monoidal import Ty, Id
        >>> X = Ty("X")
        >>> drawing = Id(X).to_drawing()
        >>> drawing.add_edges([(Node("cod", i=0, x=X), Node("dom", i=0, x=X))])
        >>> drawing.validate_attributes()  # doctest: +NORMALIZE_WHITESPACE
        Traceback (most recent call last):
        ...
        ValueError: Wrong edge
            Node('cod', i=0, x=monoidal.Ty(monoidal.Wire('X')))
            -> Node('dom', i=0, x=monoidal.Ty(monoidal.Wire('X')))
        """
        from discopy.monoidal import Ty, Box
        assert_isinstance(self.dom, Ty)
        assert_isinstance(self.cod, Ty)
        for box in self.boxes:
            assert_isinstance(box, Box)
        assert self.dom_nodes == [
            Node("dom", i=i, x=x) for i, x in enumerate(self.dom)]
        assert self.cod_nodes == [
            Node("cod", i=i, x=x) for i, x in enumerate(self.cod)]
        assert self.box_nodes == [
            Node("box", j=j, box=box) for j, box in enumerate(self.boxes)]
        is_bubble = [any(getattr(box, attr, False) for attr in (
            "bubble_opening", "bubble_closing")) for box in self.boxes]
        for j, box in enumerate(self.boxes):
            box_node = self.box_nodes[j]
            box_dom_nodes, box_cod_nodes = ([
                Node(f"box_{kind}", i=i, j=j, x=x)
                for i, x in enumerate(xs)] for kind, xs in [
                    ("dom", box.dom), ("cod", box.cod)])
            dom_nodes, cod_nodes = (sorted(
                nodes, key=lambda node: node.index) for nodes in (
                    self.graph.predecessors(box_node),
                    self.graph.successors(box_node)))
            if is_bubble[j]:  # its wires may go straight through
                assert set(dom_nodes) <= set(box_dom_nodes)
                assert set(cod_nodes) <= set(box_cod_nodes)
            else:
                assert dom_nodes == box_dom_nodes
                assert cod_nodes == box_cod_nodes
        for source, target in self.edges:
            if source.kind == "box":
                assert target.kind == "box_cod"
            elif source.kind == "box_dom":
                assert target.kind == "box" or target.kind == "box_cod"\
                    and target.j == source.j and is_bubble[source.j]
            elif source.kind in ("dom", "box_cod"):
                assert target.kind in ("cod", "box_dom")
            else:
                raise ValueError(f"Wrong edge {source} -> {target}")

        assert self.height >= (1 if self.boxes else 0)
        assert self.width >= (1 if self.boxes else 0)
        assert self.width >= max(
            (x for (x, _) in self.positions.values()), default=0)
        assert self.height >= max(
            (y for (_, y) in self.positions.values()), default=0)

        assert set(self.positions.keys()) == set(self.nodes) == set(
            self.dom_nodes + self.cod_nodes) | set(
                self.box_dom_nodes + self.box_nodes + self.box_cod_nodes)
        assert all(isinstance(x, Point) for x in self.positions.values())

    def __repr__(self):
        """
        The drawing as ``string.Diagram(...)``, qualified so that it never
        reads as the ``Diagram`` of a level, e.g. under
        ``from discopy.compact import *``.

        Example
        -------
        >>> from discopy.monoidal import Box
        >>> drawing = Box("f", "x", "y").to_drawing()
        >>> assert repr(drawing).startswith("string.Diagram(inside=")
        """
        fields = ", ".join(
            f"{field.name}={getattr(self, field.name)!r}"
            for field in dataclasses.fields(self) if field.repr)
        return f"string.Diagram({fields})"

    def __eq__(self, other):
        if not isinstance(other, Diagram):
            return False
        return self.is_parallel(other) and self.positions == other.positions\
            and set(self.edges) == set(other.edges)

    @backend.matplotlib_context()
    def draw(self, **params):
        """
        Call :meth:`add_box_corners` and :meth:`frame_dual_rail` on a copy,
        then :func:`backend.draw`, so that drawing never changes the drawing
        and draws it the same every time.

        >>> from discopy import ribbon
        >>> X = ribbon.Ty("X")
        >>> drawing = ribbon.Braid(X, X).trace().to_ribbons().to_drawing()
        >>> svg = drawing.to_svg()
        >>> assert drawing.to_svg() == svg
        """
        params.setdefault("asymmetry", self.asymmetry())
        return backend.draw(self.framed(), **params)

    def framed(self) -> Diagram:
        """
        A copy with its box corners added and its dual rails framed: what a
        backend draws, so that drawing never changes the drawing.
        """
        result = self.relabel_nodes()
        result.add_box_corners()
        result.frame_dual_rail()
        return result

    def asymmetry(self) -> float:
        """
        The shift of one corner of each box drawn as a polygon when nothing
        else is asked for: :code:`0.125` when some box is a conjugate, a
        transpose or a dagger not drawn as a braid, :code:`0` otherwise,
        counting the boxes of the drawings nested in its boxes and the frames
        drawn around them, see :meth:`Backend.draw_frame_corner`.
        """
        return 0.125 * any(
            box.is_conjugate or box.is_transpose or (
                box.is_dagger and not box.draw_as_braid) or getattr(
                box, "frame_corner", 3) not in (None, 3) or (
                any(nested.asymmetry()
                    for nested in getattr(box, "nested", None) or ()))
            for box in self.boxes)

    def to_typst(self, **params):
        """
        The :class:`~discopy.drawing.typst_ast.Document` of the drawing,
        whose ``render`` is its Typst source.

        >>> from discopy.monoidal import Ty, Box
        >>> drawing = Box("f", Ty("X"), Ty("Y")).to_drawing()
        >>> nodes = len(drawing.positions)
        >>> assert "canvas" in drawing.to_typst().render()
        >>> assert len(drawing.positions) == nodes
        """
        params.setdefault("asymmetry", self.asymmetry())
        return backend.Typst(**params).draw(
            self.framed(), **params).to_document(**params)

    def frame_dual_rail(self, margin=0.5):
        """
        Reframe a dual rail drawing so its boundary box contains the cup and
        cap arcs, which fold past the layout, with a uniform ``margin`` on each
        side. The input and output (identity) wires still run all the way to
        the top and bottom borders, only the folds are held a ``margin`` away.
        Drawings without dual rail cups or caps (found by the
        ``draw_as_dual_rail_cup`` and ``draw_as_dual_rail_cap`` attributes)
        are left unchanged.
        """
        from discopy.config import RIBBON_FOLD_DEPTH
        folds = [node for node in self.box_nodes
                 if getattr(node.box, "draw_as_dual_rail_cup", False)
                 or getattr(node.box, "draw_as_dual_rail_cap", False)]
        if not folds:
            return self
        xs = [p.x for p in self.positions.values()]
        # The folds may bulge below the bottom (cups) or above the top (caps).
        left, right = min(xs), max(xs)
        bottom, top = 0.0, self.height
        for node in folds:
            box = node.box
            kind, wires = ("box_dom", box.dom) if box.dom\
                else ("box_cod", box.cod)
            ends = [self.positions[Node(kind, i=i, j=node.j, x=wires[i])]
                    for i in (0, 3)]
            radius, wire_y = abs(ends[1].x - ends[0].x) / 2, ends[0].y
            depth = min(radius, RIBBON_FOLD_DEPTH)  # The fold is capped.
            if box.dom:  # A cup folds downwards.
                bottom = min(bottom, wire_y - depth)
            else:  # A cap folds upwards.
                top = max(top, wire_y + depth)
        self.relabel_nodes(copy=False, positions={
            n: p.shift(x=margin - left, y=margin - bottom)
            for n, p in self.positions.items()})
        self.width = right - left + 2 * margin
        self.height = top - bottom + 2 * margin
        # The identity wires run to the borders rather than stopping a margin
        # short, so that the diagram still composes along its inputs/outputs.
        for node in self.dom_nodes:
            self.positions[node] = Point(self.positions[node].x, self.height)
        for node in self.cod_nodes:
            self.positions[node] = Point(self.positions[node].x, 0)
        return self

    def add_box_corners(self):
        """
        Recenter boxes w.r.t their wires then draw the corners: a box is its
        ``height`` minus the half of a wire high, at least half a wire.

        >>> from discopy.monoidal import Ty, Box
        >>> X = Ty("X")
        >>> f, g = Box("f", X, X, height=2), Box("g", X, X)
        >>> (f @ g >> g @ f).draw(
        ...     doctest="docs/_static/drawing/box-height.svg")

        .. image:: /_static/drawing/box-height.svg
            :align: center
        """
        for j, box in enumerate(self.boxes):
            box_node = Node("box", j=j, box=box)
            if all(Node(f"box-corner-{a}{b}", j=j) in self.positions
                   for a in range(2) for b in range(2)):
                continue
            box_x, box_y = self.positions[box_node]
            box_dom_nodes, box_cod_nodes = ([
                    Node(kind, i=i, j=j, x=x) for i, x in enumerate(xs)]
                for kind, xs in [("box_dom", box.dom), ("box_cod", box.cod)])
            xs = [self.positions[n].x for n in box_dom_nodes + box_cod_nodes]
            left, right = min(xs + [box_x]) - 0.25, max(xs + [box_x]) + 0.25
            half = max(box.height / 2 - 0.25, 0.25)
            if box.min_width and right - left < box.min_width:
                center = (left + right) / 2
                left = center - box.min_width / 2
                right = center + box.min_width / 2
            self.add_nodes({
                Node(f"box-corner-{a}{b}", j=j): Point(x, box_y + y)
                for a, x in enumerate([left, right])
                for b, y in enumerate([-half, half])})
            if box.draw_as_wires or box.draw_as_spider:
                if len(box.dom) == 1 or len(box.cod) == 1:
                    continue
            if box.arg_wire_map is not None and (
                    box.bubble_opening or box.bubble_closing):
                continue  # Where the wires that end at the bubble meet it.
            self.positions[box_node] = Point(
                (right + left) / 2, self.positions[box_node].y)

    def ordered_nodes(self) -> list[Node]:
        """
        The nodes of a drawing in a fixed order: by kind, then by box and wire.

        >>> from discopy.monoidal import Box
        >>> for node in Box("f", "x", "y").to_drawing().ordered_nodes():
        ...     print(node)  # doctest: +NORMALIZE_WHITESPACE
        Node('box', box=monoidal.Box('f',
            monoidal.Ty(monoidal.Wire('x')), monoidal.Ty(monoidal.Wire('y'))),
            j=0)
        Node('box_cod', i=0, j=0, x=monoidal.Ty(monoidal.Wire('y')))
        Node('box_dom', i=0, j=0, x=monoidal.Ty(monoidal.Wire('x')))
        Node('cod', i=0, x=monoidal.Ty(monoidal.Wire('y')))
        Node('dom', i=0, x=monoidal.Ty(monoidal.Wire('x')))
        """
        return sorted(self.nodes, key=lambda node: (
            node.kind, node.index, repr(node)))

    def layout(self) -> tuple[float, ...]:
        """
        The geometry of a drawing as a vector: the coordinates of each of
        :meth:`ordered_nodes` once its box corners are added, so that it holds
        the width and the height of each box, the gaps between wires and the
        heights of layers. :meth:`relayout` takes it back.

        >>> from discopy.monoidal import Box
        >>> Box("f", "x", "y").to_drawing().layout()
        (0.5, 0.5, 0.25, 0.25, 0.25, 0.75, 0.75, 0.25, 0.75, 0.75, 0.5, 0.25, \
0.5, 0.75, 0.5, 0, 0.5, 1)
        """
        drawing = self.relabel_nodes()
        drawing.add_box_corners()
        return tuple(coordinate for node in drawing.ordered_nodes()
                     for coordinate in drawing.positions[node])

    def relayout(self, layout: Sequence[float]) -> Diagram:
        """
        The drawing with the geometry of a vector given by :meth:`layout`.

        Parameters:
            layout : Two coordinates for each of the :meth:`ordered_nodes` of
                the drawing with its box corners.

        Raises:
            ValueError : When the layout has the wrong length or when it is
                not feasible, see :meth:`is_feasible`.

        >>> from discopy.monoidal import Ty, Box
        >>> X = Ty("X")
        >>> drawing = (Box("f", X, X @ X) >> Box("g", X @ X, X)).to_drawing()
        >>> svg = drawing.to_svg()
        >>> assert drawing.relayout(drawing.layout()).to_svg() == svg
        >>> wider = [2 * c for c in drawing.layout()]
        >>> drawing.relayout(wider).draw(
        ...     doctest="docs/_static/drawing/relayout.svg")

        .. image:: /_static/drawing/relayout.svg
            :align: center
        """
        reference = self.relabel_nodes()
        reference.add_box_corners()
        nodes = reference.ordered_nodes()
        if len(layout) != 2 * len(nodes):
            raise ValueError(messages.LAYOUT_LENGTH.format(
                len(layout), 2 * len(nodes)))
        positions = {
            node: Point(float(layout[2 * k]), float(layout[2 * k + 1]))
            for k, node in enumerate(nodes)}
        result = reference.relabel_nodes(positions=positions)
        result.width = reference.width + max(
            (p.x for p in positions.values()), default=0) - max(
                (p.x for p in reference.positions.values()), default=0)
        result.height = reference.height + max(
            (p.y for p in positions.values()), default=0) - max(
                (p.y for p in reference.positions.values()), default=0)
        if not result.is_feasible(reference):
            raise ValueError(messages.LAYOUT_NOT_FEASIBLE)
        return result

    def interpolate(self, other: Diagram, t: float,
                    left: bool | None = None,
                    blocks: tuple[int, int] | None = None) -> Diagram:
        """
        The drawing a fraction ``t`` of the way from ``self`` to ``other``,
        when the drawings are of diagrams one interchanger apart: their plane
        graphs are equal once the indices of two consecutive boxes are
        swapped.

        When the plane graphs are equal, e.g. two drawings of one diagram,
        this is a laxator of :meth:`~discopy.rewrite.Rewrite.to_gif`: every
        node moves vertically, then horizontally. Along each half which side
        of a straight wire a node is on is linear in ``t``, so a box that is
        on the same side at both ends never crosses it, which moving both
        ways at once does not ensure.

        This is a planar isotopy, see
        :class:`~discopy.monoidal.Interchanging`: the two boxes move apart
        (:meth:`apart`), swap their rows and move back, so they never
        overlap. The box moved to the right is the one for which both ends
        pushed apart are still feasible drawings of their diagrams, see
        :meth:`is_feasible`, e.g. a state that goes from under an effect to
        the left of it moves left. When the drawings are not an
        interchanger apart, this is :meth:`slide`, and when they are not one
        slide apart either, see :meth:`morph`, it raises.

        Parameters:
            other : The drawing to move to.
            t : The fraction of the way, from ``0`` to ``1``.
            left : Whether the upper of the two boxes is the one on the left,
                guessed if ``None``, see
                :class:`~discopy.monoidal.Interchanging`.
            blocks : The numbers of boxes of an upper and a lower block, the
                first boxes of ``self``, when the drawings are of diagrams
                that interchange the two blocks, see
                :meth:`~discopy.monoidal.Interchanging.at`: each block moves
                as one box does.

        Raises:
            ValueError : When the drawings are not one move apart.

        Example
        -------
        >>> from discopy.monoidal import Ty, Box
        >>> X = Ty("X")
        >>> f, g = Box("f", X, X), Box("g", X, X)
        >>> a, b = (f @ X >> X @ g).to_drawing(), (X @ g >> f @ X).to_drawing()
        >>> assert a.interpolate(b, 0) == a and a.interpolate(b, 1) == b
        >>> box = Node("box", box=f, j=0)
        >>> a.interpolate(b, .5).positions[box]
        Point(x=0.5, y=1.0)
        >>> a.interpolate(f.to_drawing(), .5)
        Traceback (most recent call last):
        ...
        ValueError: These drawings are not of diagrams one move apart.

        Two blocks of boxes interchange as two boxes do, each keeping its
        shape:

        >>> a = (f @ X >> g @ X >> X @ g).to_drawing()
        >>> b = (X @ g >> f @ X >> g @ X).to_drawing()
        >>> half = a.interpolate(b, .5, left=True, blocks=(2, 1))
        >>> top, middle, bottom = (half.positions[n] for n in half.box_nodes)
        >>> assert top.x == middle.x < bottom.x and top.y > middle.y

        """
        source = dict(zip(self.nodes, self.nodes))
        edges = set(self.edges)
        if blocks is None:
            pairs = [((), ())] + [((j, ), (j + 1, ))
                                  for j in range(len(self.box_nodes) - 1)]
        else:
            n, m = blocks
            pairs = [(tuple(range(n)), tuple(range(n, n + m)))]
        for upper, lower in pairs:
            swap = {j: j + len(lower) for j in upper}
            swap.update({j: j - len(upper) for j in lower})
            back = {k: j for j, k in swap.items()}
            mapping = {node: Node(node.kind, **dict(
                node.data, j=back[node.data["j"]]))
                if node.data.get("j") in back else node
                for node in other.nodes}
            if set(mapping.values()) == set(self.nodes) and edges == {
                    (mapping[a], mapping[b]) for a, b in other.edges}:
                break
        else:
            return self.slide(other, t)
        if t == 1:
            return other
        start = dict(self.positions)
        end = {mapping[node]: p for node, p in other.positions.items()}
        stops = [start, end]
        if not swap:
            stops[1:1] = [{node: Point(p.x, end[node].y)
                           for node, p in start.items()}]
            stops = [stop for i, stop in enumerate(stops)
                     if i in (0, 2) or stop not in (start, end)]
        if swap:
            def centre(drawing, boxes):
                return sum(drawing.centre(j).x for j in boxes) / len(boxes)

            def image(boxes):
                return tuple(swap[j] for j in boxes)
            orders = [(upper, lower)[::1 if left else -1]]\
                if left is not None else sorted(
                    [(upper, lower), (lower, upper)], key=lambda order: (
                        centre(self, order[1]) - centre(self, order[0])
                        + centre(other, image(order[1]))
                        - centre(other, image(order[0]))) < 0)
            west, east = next((
                (j, k) for j, k in orders
                if self.apart(j, k).is_feasible(self) and other.apart(
                    image(j), image(k)).is_feasible(other)), orders[0])
            stops[1:1] = [dict(self.apart(west, east).positions), {
                mapping[node]: p for node, p in other.apart(
                    image(west), image(east)).positions.items()}]
            stops = [stops[0]] + [stops[1]] * (stops[1] != stops[0])\
                + [stops[2]] * (stops[2] != stops[3]) + [stops[3]]
        phase = min(int(t * (len(stops) - 1)), len(stops) - 2)
        s = t * (len(stops) - 1) - phase
        return self.relabel_nodes(positions={
            node: between(stops[phase][node], stops[phase + 1][node], s)
            for node in source}).resized(self, other, t)

    def slide(  # pylint: disable=too-many-locals  # its matching
            self, other: Diagram, t: float) -> Diagram:
        """
        The drawing a fraction ``t`` of the way from ``self`` to ``other``
        when a box slides through the crossings next to it, i.e. the boxes
        drawn as a braid or as wires, as by
        :meth:`~discopy.braided.Diagram.naturality`. The crossings that move
        shrink into the box until ``t = .5``, the drawing then takes the
        edges of ``other`` and they grow out of the other side of the box,
        while every other node moves in a straight line, and a spider moves
        its dot and its legs together, which keep their shape. The nodes of
        the crossings follow, from where they start, the points they shrink
        to in the current frame: a port on a strand of the box the port of
        the box that strand leads to, so that its wires only shrink, a port
        wired out of the crossings the point of the box nearest the other
        end of its wire, every other port where its strand leaves the
        crossings, and the node of each crossing the middle of its inputs
        and outputs, or for a spider the corner of the box around its legs
        on the side of the other end of its wire. Through a spider, only the
        ports on its legs follow it: the other nodes of the crossings move
        straight to where they are halfway, so the braid stays behind while
        the dot passes, rather than sticking to it. So a wire passing a
        spider goes under it, hidden near its legs with ``smooth_wires``,
        see :meth:`~discopy.drawing.backend.Backend.draw_halo`.

        Parameters:
            other : The drawing to move to.
            t : The fraction of the way, from ``0`` to ``1``.

        Raises:
            ValueError : When the drawings are not of the same boxes in the
                same order, or differ beyond one box and the crossings that
                touch it.

        Example
        -------
        >>> from discopy.braided import Ty, Box, Braid
        >>> X, Y = map(Ty, "XY")
        >>> f = Box("f", X, Y)
        >>> a = (X @ f >> Braid(X, Y)).to_drawing()
        >>> b = (Braid(X, X) >> f @ X).to_drawing()
        >>> assert a.slide(b, 0) == a and a.slide(b, 1) == b
        >>> middle = a.slide(b, .5)
        >>> for node in middle.box_nodes:
        ...     print(node.box, middle.positions[node])
        Braid(X, X) Point(x=1.0, y=1.25)
        f Point(x=1.0, y=1.0)
        """
        ends = (self, other)
        crossings = [{
            node.j: (node.box, drawing.positions[node])
            for node in drawing.box_nodes
            if node.box.draw_as_braid or node.box.draw_as_permutation
            or node.box.draw_as_wires and len(node.box.dom) == 2
            == len(node.box.cod)}
            for drawing in ends]
        moving = [{j for j, crossing in mine.items()
                   if crossing not in theirs.values()}
                  for mine, theirs in (crossings, crossings[::-1])]

        def key(node, k):
            j, data = node.data.get("j"), dict(node.data)
            if j in crossings[k]:
                del data["j"]
                return Node(node.kind, at=crossings[k][j][1], **data)
            ranks = sorted(n.j for n in ends[k].box_nodes
                           if n.j not in crossings[k])
            return node if j is None else Node(
                node.kind, **dict(data, j=ranks.index(j)))

        labels = [{node: key(node, k) for node in drawing.nodes
                   if node.data.get("j") not in moving[k]}
                  for k, drawing in enumerate(ends)]
        wirings = [{
            labels[k][v] for u in group
            for v in nx.all_neighbors(drawing.graph, u) if v in labels[k]}
            for k, drawing in enumerate(ends)
            for group in nx.connected_components(drawing.graph.subgraph(
                node for node in drawing.nodes
                if node.data.get("j") in moving[k]).to_undirected())]
        touched = {node.data.get("j") for nodes in wirings
                   for node in nodes} - {None}
        wired = set().union(*(
            nodes for nodes in wirings
            if any(node.data.get("j") in touched for node in nodes)))
        kept = [{(labels[k][a], labels[k][b]) for a, b in drawing.edges
                 if a in labels[k] and b in labels[k]}
                for k, drawing in enumerate(ends)]
        if len(touched) != 1 or set(labels[0].values()) != set(
                labels[1].values()) or not all(
                    set(edge) <= wired
                    or any(node.data.get("j") in touched for node in edge)
                    for edge in kept[0] ^ kept[1]):
            raise ValueError(messages.NO_INTERPOLATION)
        middle = {
            labels[0][node]: between(p, other.positions[next(
                n for n, label in labels[1].items()
                if label == labels[0][node])], .5)
            for node, p in self.positions.items() if node in labels[0]}
        k, s = (0, 2 * t) if t < .5 else (1, 2 - 2 * t)
        drawing = ends[k]
        boxes = {node.j: node.box for node in drawing.box_nodes}

        def strand(node):
            indices = boxes[node.j].permutation_indices\
                if boxes[node.j].draw_as_permutation else (1, 0)
            kind, i = ("box_cod", indices.index(node.i))\
                if node.kind == "box_dom" else ("box_dom", indices[node.i])
            return Node(kind, i=i, j=node.j, x=boxes[node.j].dom[i]
                        if kind == "box_dom" else boxes[node.j].cod[i])

        def anchors(s):
            current = {labels[k][node]: between(p, middle[labels[k][node]], s)
                       for node, p in drawing.positions.items()
                       if node in labels[k]}
            box = next(node for node, label in labels[k].items()
                       if label.kind == "box"
                       and label.data.get("j") in touched)
            (left, low), (right, high) = drawing.relabel_nodes(positions={
                node: current[label] for node, label in labels[k].items()
            }).rectangle(box.j)
            dot = current[labels[k][box]]
            legs = [p for label, p in current.items()
                    if label.data.get("j") == labels[k][box].j]
            width = max(abs(p.x - dot.x) for p in legs) + .25
            height = max(abs(p.y - dot.y) for p in legs) or .25

            ends_of = {}
            for port in drawing.nodes:
                if port in labels[k] and port.kind != "box"\
                        and labels[k][port].data.get("j") in touched:
                    queue = [port]
                    while queue:
                        node = queue.pop()
                        for n in itertools.chain(
                                drawing.graph.predecessors(node),
                                drawing.graph.successors(node),
                                [strand(node)] if node in ends_of else []):
                            if n.data.get("j") in moving[k]\
                                    and n.kind != "box" and n not in ends_of:
                                ends_of[n] = current[labels[k][port]]
                                queue.append(n)

            def behind(node, _):
                if node in ends_of:
                    return ends_of[node]
                if node.kind == "box" and box.box.draw_as_spider:
                    return dot
                if node.kind == "box":
                    ports = {kind: [
                        behind(n, None) for n in drawing.nodes
                        if n.kind == kind and n.data.get("j") == node.j]
                        for kind in ("box_dom", "box_cod")}
                    return Point(
                        sum(p.x for side in ports.values() for p in side)
                        / sum(map(len, ports.values())),
                        (min(p.y for p in ports["box_dom"])
                         + max(p.y for p in ports["box_cod"])) / 2)
                q = next((current[labels[k][n]] for n in itertools.chain(
                    drawing.graph.predecessors(node),
                    drawing.graph.successors(node))
                    if n in labels[k] and n.kind != "box"), None)
                if box.box.draw_as_spider:
                    if q is None:
                        return dot
                    return dot.shift(
                        width if q.x > dot.x else -width,
                        height if q.y > dot.y else -height)
                if q is None:
                    while node not in labels[k]:
                        node = next(drawing.graph.successors(
                            strand(node) if node.kind == "box_dom" else node))
                    q = current[labels[k][node]]
                return Point(min(max(q.x, left), right),
                             min(max(q.y, low), high))

            return current, {node: behind(node, None)
                             for node in drawing.nodes
                             if node not in labels[k]}, set(ends_of)

        current, anchor, on_legs = anchors(s)
        _, start, _ = anchors(0)
        _, fixed, _ = anchors(1)
        shrink = max(0, 1 - 2 * s)
        sliding = next(
            node for node, label in labels[k].items()
            if label.kind == "box" and label.data.get("j") in touched)

        def position(node, p):
            if node in labels[k]:
                return current[labels[k][node]]
            if node in on_legs or not sliding.box.draw_as_spider:
                return anchor[node].shift(
                    shrink ** 2 * (p.x - start[node].x),
                    shrink * (p.y - start[node].y))
            return between(p, fixed[node], 1 - shrink ** 2)
        return drawing.relabel_nodes(positions={
            node: position(node, p)
            for node, p in drawing.positions.items()}).resized(self, other, t)

    def matching(self, other: Diagram) -> dict[Node, Node]:
        """
        The nodes of ``other`` matched with those of ``self``: the boxes of
        both in their order, see :func:`align`, equal boxes before boxes of
        the same name in a region of the same colour, of which the closest
        to the centre of its drawing when there is a choice, then the equal
        boxes left, which the foliation may have reordered, but not to one
        on the other side of a bubble beside it, which would go through the
        bubble to get there. A bubble matches
        a bubble with its contents, so that nothing is matched across its
        boundary, see :meth:`forest`, but for a bubble around one bubble and
        nothing else, e.g. a double cut, whose contents may match those of
        its parent, since crossing both keeps the colour of each region.
        Then the ports of two matched boxes in their order, by their types,
        the corners of their boxes, see :meth:`add_box_corners`, and the
        wires of their boundaries.

        Parameters:
            other : The drawing to match with this one.

        Example
        -------
        >>> from discopy.monoidal import Ty, Box
        >>> X = Ty("X")
        >>> f, g, h = Box("f", X, X), Box("g", X, X), Box("h", X, X)
        >>> a, b = (f >> g >> h).to_drawing(), (f >> h).to_drawing()
        >>> for node, match in sorted(a.matching(b).items(),
        ...         key=lambda item: item[0].index):
        ...     if node.kind == "box": print(node.box, node.j, match.j)
        f 0 0
        h 1 2
        """
        def kin(x, y):
            return 1. if x == y else .5 if str(x) == str(y) else 0.

        def centred(drawing, node):
            point = drawing.positions[node]
            return Point(point.x - drawing.width / 2,
                         point.y - drawing.height / 2)
        bonus = .25 / (len(self.boxes) + len(other.boxes) + 1)

        def score(a, b):
            p, q = centred(self, a), centred(other, b)
            kind = kin(a.box, b.box) if (a.box.dom.dom, a.box.cod.cod) == (
                b.box.dom.dom, b.box.cod.cod) else 0
            distance = abs(p.x - q.x) + abs(p.y - q.y)
            return kind and kind + bonus / (1 + distance)
        result = {}

        def ports(drawing, kind, j=None):
            return sorted((node for node in drawing.nodes if node.kind == kind
                           and node.data.get("j") == j),
                          key=lambda node: node.i)
        closings, boxes, cache, cells = self.closings(), {}, {}, {}
        their_closings = other.closings()
        forests = self.forest(), other.forest()

        def chain(items, tail=None):
            for item in reversed(items):
                tail = cells.setdefault((id(item), id(tail)), (item, tail))
            return tail

        def solve(xs, ys):
            if xs is None or ys is None:
                return 0., None
            if (id(xs), id(ys)) not in cache:
                (x, inside), (y, theirs) = xs[0], ys[0]
                kind = (inside is None) == (theirs is None) and score(x, y)
                options = [solve(xs[1], ys), solve(xs, ys[1])]
                if kind:
                    rest = solve(xs[1], ys[1])
                    options.append((kind + rest[0] + (
                        inside is not None
                        and solve(chain(inside), chain(theirs))[0]),
                        ((xs[0], ys[0]), rest[1])))
                if double(xs[0]) is not None:
                    options.append(solve(chain(double(xs[0]), xs[1]), ys))
                if double(ys[0]) is not None:
                    options.append(solve(xs, chain(double(ys[0]), ys[1])))
                cache[id(xs), id(ys)] = max(
                    options, key=lambda option: option[0])
            return cache[id(xs), id(ys)]

        def double(item):
            _, inside = item
            if inside is not None and len(inside) == 1\
                    and inside[0][1] is not None:
                return inside[0][1]
            return None

        def match(xs, ys):
            pairs = solve(chain(xs), chain(ys))[1]
            while pairs is not None:
                ((a, inside), (b, theirs)), pairs = pairs
                boxes[b] = a
                if inside is not None:
                    boxes[their_closings[b]] = closings[a]
                    match(inside, theirs)
        match(*forests)

        def parents(forest, parent=None):
            for node, inside in forest:
                yield node, parent
                yield from parents(inside or (), node)
        mine, theirs = (dict(parents(forest)) for forest in forests)

        def matched(parent, family, matches):
            while parent is not None and parent not in matches:
                parent = family[parent]
            return parent

        def side(drawing, node, top):
            x0, x1 = sorted(drawing.positions[
                Node(f"box-corner-{c}", j=top.j)].x for c in ("00", "10"))
            x = drawing.positions[node].x
            return (x > x1) - (x < x0)

        def stays(a, b):
            return all(side(self, a, boxes[top]) * side(other, b, top) >= 0
                       for top in their_closings if top in boxes
                       and theirs[top] == theirs[b]
                       and mine[boxes[top]] == mine[a])
        found = set(boxes.values())
        left = [a for a in mine if a not in found and a not in closings]
        for b in theirs:
            equal = [a for a in left if b not in boxes and a.box == b.box
                     and b not in their_closings
                     and matched(mine[a], mine, found) == boxes.get(
                         matched(theirs[b], theirs, boxes))
                     and stays(a, b)]
            if equal:
                boxes[b] = max(equal, key=lambda a, b=b: score(a, b))
                left.remove(boxes[b])
        for b, a in boxes.items():
            result[b] = a
            for kind in ("box_dom", "box_cod"):
                xs, ys = ports(self, kind, a.j), ports(other, kind, b.j)
                result.update({ys[n]: xs[m] for m, n in align(
                    xs, ys, lambda u, v: kin(u.x, v.x))})
            result.update({
                Node(f"box-corner-{c}", j=b.j): Node(f"box-corner-{c}", j=a.j)
                for c in ("00", "01", "10", "11")})
        for kind in ("dom", "cod"):
            xs, ys = ports(self, kind), ports(other, kind)
            result.update({ys[n]: xs[m] for m, n in align(
                xs, ys, lambda u, v: kin(u.x, v.x))})
        return {node: match for node, match in result.items()
                if node in other.positions and match in self.positions}

    def forest(self) -> tuple[tuple[Node, tuple | None], ...]:
        """
        The box nodes in their order, each a pair of its node and ``None``,
        but for the opening of a bubble, paired with the forest inside it,
        see :meth:`closings`.

        >>> from discopy.monoidal import Ty, Box
        >>> f = Box("f", Ty("x"), Ty("x"))
        >>> for node, inside in f.bubble().to_drawing().forest():
        ...     print(node.box, [(n.box, more) for n, more in inside])
        top [(monoidal.Box('f', monoidal.Ty(monoidal.Wire('x')), \
monoidal.Ty(monoidal.Wire('x'))), None)]
        """
        closings, stack = self.closings(), [[]]
        for node in self.box_nodes:
            if node in closings:
                stack.append([node])
            elif node in closings.values():
                top, *inside = stack.pop()
                stack[-1].append((top, tuple(inside)))
            else:
                stack[-1].append((node, None))
        return tuple(stack[0])

    def closings(self) -> dict[Node, Node]:
        """
        The box node closing each bubble, keyed by the one opening it.

        >>> from discopy.monoidal import Ty, Box
        >>> f = Box("f", Ty("x"), Ty("x"))
        >>> drawing = f.bubble().bubble().to_drawing()
        >>> for top, bot in drawing.closings().items(): print(top.j, bot.j)
        1 3
        0 4
        """
        stack, result = [], {}
        for node in self.box_nodes:
            if getattr(node.box, "bubble_opening", False):
                stack.append(node)
            elif getattr(node.box, "bubble_closing", False) and stack:
                result[stack.pop()] = node
        return result

    def morph(self, other: Diagram, t: float) -> Diagram:
        """
        The drawing a fraction ``t`` of the way from ``self`` to ``other``,
        whatever the diagrams they are drawings of: the nodes they share, see
        :meth:`matching`, move in a straight line from one drawing to the
        other, those of ``self`` that ``other`` lacks shrink away before, and
        those of ``other`` that ``self`` lacks grow after, each phase taking
        the same time, a phase with nothing to do none.

        A connected group of nodes shrinks onto the shared nodes it encloses,
        e.g. a double cut around a diagram, or to the point in its middle,
        each node carried by the shared node nearest to it, so that it is
        never drawn across a wire or a box that it was not across, and the
        regions it bounds are those of ``self`` until they have no area. A
        box or a wire that shrinks to less than half its size loses its
        label. No wire is ever left ending on nothing: a group stays drawn
        until it has collapsed onto a point, and then only one that is not
        the end of a wire disappears, i.e. one that no wire joins to the
        rest of the drawing, whose wires vanish with it, or that two or more
        wires join, which then meet at that point as one wire through it.
        A bubble between coloured regions loses its outline as soon as it
        shrinks, since the colours draw where it is, so that it does not
        leave its outline around what it shrinks onto. Growing is the same
        backwards, from ``other``.

        Parameters:
            other : The drawing to move to.
            t : The fraction of the way, from ``0`` to ``1``.

        Example
        -------
        >>> from discopy.monoidal import Ty, Box
        >>> X = Ty("X")
        >>> f, g = Box("f", X, X), Box("g", X, X)
        >>> a, b = (f >> g).to_drawing(), f.to_drawing()
        >>> assert a.morph(b, 0) == a and a.morph(b, 1) == b
        >>> half = a.morph(b, .5)
        >>> low, high = corners(p for node, p in half.positions.items()
        ...     if node.kind.startswith("box-corner") and node.j == 1)
        >>> assert high.x - low.x < .01 and high.y - low.y < .01
        """
        return self.morphing(other)(t)

    def morphing(  # pylint: disable=too-many-locals  # its three phases
            self, other: Diagram) -> Callable[[float], Diagram]:
        """
        The function from ``t`` to the :meth:`morph` a fraction ``t`` of the
        way from ``self`` to ``other``, which matches their nodes once, see
        :meth:`matching`, rather than once a frame.

        Parameters:
            other : The drawing to move to.

        Example
        -------
        >>> from discopy.monoidal import Ty, Box
        >>> X = Ty("X")
        >>> f, g = Box("f", X, X), Box("g", X, X)
        >>> a, b = (f >> g).to_drawing(), f.to_drawing()
        >>> move = a.morphing(b)
        >>> assert move(0) == a and move(.5) == a.morph(b, .5)
        """
        source, target = self.framed(), other.framed()
        back = source.matching(target)
        forth = {match: node for node, match in back.items()}
        gone = [node for node in source.nodes if node not in forth]
        new = [node for node in target.nodes if node not in back]
        moves = any(source.positions[match] != target.positions[node]
                    for node, match in back.items())
        phases = [name for name, active in zip(
            ("shrink", "move", "grow"), (gone, moves, new)) if active]

        def groups(drawing, hidden):
            hidden = set(hidden)
            pinned = {node for node in hidden if node.kind in (
                "box_dom", "box_cod") and Node(
                    "box", j=node.j, box=drawing.boxes[node.j]) not in hidden}
            graph = drawing.graph.to_undirected(as_view=True)
            result = {}
            for group in nx.connected_components(
                    graph.subgraph(hidden - pinned)):
                ends = {u for u in group for v in graph[u] if v not in group}
                joins = sum(1 for u in ends for v in graph[u]
                            if v not in group)
                result.update({node: (joins, node in ends) for node in group})
            return result
        hiding = {"source": groups(source, gone),
                  "target": groups(target, new)}

        def outline(drawing, node):
            box, wire = drawing.boxes[node.j], node.x.inside[0]
            return (box.bubble_opening or box.bubble_closing) and None not in (
                wire.dom, wire.cod) and wire.dom != wire.cod

        def faded(drawing, hidden, amount):
            boxes, mapping = list(drawing.boxes), {}
            group = hiding["target" if drawing is target else "source"]
            for node in hidden:
                joins, end = group.get(node, (0, True))
                fade = amount >= 1 and node in group and joins != 1
                clear = node in group and node.kind in (
                    "box_dom", "box_cod") and outline(drawing, node)\
                    or fade and not (end and joins > 1)
                if node.kind in ("dom", "cod", "box_dom", "box_cod") and (
                        clear or amount >= .5):
                    wire, typ = copy(node.x.inside[0]), copy(node.x)
                    wire.skip_label, typ.inside = amount >= .5, (wire, )
                    if clear:
                        wire.bubble_colour = TRANSPARENT
                    mapping[node] = Node(node.kind, **dict(node.data, x=typ))
                if node.kind == "box" and amount >= .5:
                    box = copy(node.box)
                    box.drawing_name = ""
                    if fade:
                        box.color = box.bubble_colour = TRANSPARENT
                    boxes[node.j], mapping[node] = box, Node(
                        "box", j=node.j, box=box)
            return Diagram(drawing.inside, drawing.dom, drawing.cod,
                           tuple(boxes), drawing.width, drawing.height,
                           _check=False), mapping

        def frame(t):
            if t <= 0 or t >= 1:
                return self if t <= 0 else other
            if not phases:
                return target
            at = t * len(phases)
            phase = phases[min(int(at), len(phases) - 1)]
            progress = {name: float(phases.index(name) < at) if name != phase
                        else at - phases.index(phase) for name in phases}
            move = ease(progress.get("move", 0))

            def current(node):
                return between(source.positions[node],
                               target.positions[forth[node]], move)
            positions = {match: current(match) for match in forth}
            if new and progress.get("grow", 0) > 0 or not gone and new:
                drawing, hidden = target, new
                positions = {
                    forth[match]: p for match, p in positions.items()}
                amount = 1 - ease(progress["grow"])
            else:
                drawing, hidden = source, gone
                amount = ease(progress.get("shrink", 0))
            positions.update(drawing.collapsed(hidden, positions, amount))
            drawing, mapping = faded(drawing, hidden, amount)
            result = drawing.relabel_nodes(mapping, positions)
            s = move if moves else t
            result.width = self.width + s * (other.width - self.width)
            result.height = self.height + s * (other.height - self.height)
            return result
        return frame

    def collapsed(self, nodes, shared: dict[Node, Point], amount: float
                  ) -> dict[Node, Point]:
        """
        The positions of ``nodes`` a fraction ``amount`` of the way to their
        collapse, see :meth:`morph`. A port of a shared box stays on its box,
        so that a wire grows out of the box rather than the box out of
        shape. Every other connected group of them, a box with its ports and
        its corners, shrinks onto the rectangle around the shared nodes
        inside the bubbles it opens and closes, e.g. a double cut, else onto
        the node it is wired to nearest its middle, so that a wire grows out
        of what it is wired to, else onto its middle. It shrinks to a
        thousandth of its size, so that nested bubbles stay nested and the
        regions between them keep their order, if not their area, and
        collapsed, it follows where it shrank to as the shared nodes move.
        Each node goes in a straight line to the point it shrinks onto, so
        when that point would take one across the boundary of a shared
        bubble, the group shrinks onto the nearest point that lies on the
        same side of every such bubble as each of its nodes, e.g. above and
        to the left of a cut for a node above it and a node to its left: a
        straight line between two points on the same side of a rectangle
        stays on that side, so no node crosses a bubble by construction.

        Parameters:
            nodes : The nodes to collapse.
            shared : The current position of each other node.
            amount : From ``0``, where they are, to ``1``, collapsed.

        Example
        -------
        >>> from discopy.monoidal import Ty, Box
        >>> X = Ty("X")
        >>> f, g = Box("f", X, X), Box("g", X, X)
        >>> drawing = (f >> g).to_drawing().framed()
        >>> gone = [node for node in drawing.nodes if node.data.get("j") == 1]
        >>> shared = {node: point for node, point in drawing.positions.items()
        ...           if node not in gone}
        >>> low, high = corners(drawing.collapsed(gone, shared, 1).values())
        >>> assert high.x - low.x < .01 and high.y - low.y < .01
        """
        graph = nx.Graph(self.graph.subgraph(nodes).to_undirected())
        graph.add_edges_from(
            (node, Node("box", j=node.j, box=self.boxes[node.j]))
            for node in nodes if node.kind != "box"
            and node.data.get("j") is not None)
        result, closings = {}, self.closings()
        for node in nodes:
            if node.kind not in ("box_dom", "box_cod"):
                continue
            box = Node("box", j=node.j, box=self.boxes[node.j])
            if box in shared:
                p, q = self.positions[node], self.positions[box]
                result[node] = Point(p.x + shared[box].x - q.x,
                                     p.y + shared[box].y - q.y)
        nodes = [node for node in nodes if node not in result]
        bubbles = [corners(self.positions[Node(f"box-corner-{c}", j=n.j)]
                           for n in pair for c in ("00", "01", "10", "11"))
                   for pair in closings.items()
                   if all(n in shared for n in pair)]

        def side(p, low, high):
            return ((p.x >= high.x) - (p.x <= low.x),
                    (p.y >= high.y) - (p.y <= low.y))

        def sees(c, p):
            for low, high in bubbles:
                (px, py), (cx, cy) = side(p, low, high), side(c, low, high)
                if not ((cx, cy) == (0, 0) if (px, py) == (0, 0)
                        else px and px == cx or py and py == cy):
                    return False
            return True

        def in_sight(a, points):
            xs = sorted({a.x, *(q.x + d for box in bubbles for q in box
                                for d in (-1e-3, 1e-3))})
            ys = sorted({a.y, *(q.y + d for box in bubbles for q in box
                                for d in (-1e-3, 1e-3))})
            return min((Point(x, y) for x in xs for y in ys
                        if all(sees(Point(x, y), p) for p in points)),
                       default=a, key=lambda c: (
                           abs(c.x - a.x) + abs(c.y - a.y), c.x, c.y))
        for group in nx.connected_components(graph.subgraph(nodes)):
            points = [self.positions[node] for node in group]
            rims = {node.j for pair in closings.items()
                    if set(pair) <= group for node in pair}
            rim = [self.positions[node] for node in group
                   if node.data.get("j") in rims]
            inside = [node for node in shared if rim and all(
                min(p[k] for p in rim) < self.positions[node][k]
                < max(p[k] for p in rim) for k in (0, 1))]
            if inside:
                was = corners(self.positions[node] for node in inside)
                now = corners(shared[node] for node in inside)
            else:
                middle = between(*corners(points), .5)
                current = {**shared, **result}
                ends = {n for u in group for n in nx.all_neighbors(
                    self.graph, u) if n not in group and n in current}
                node = min(ends or shared, default=None, key=lambda n: (
                    abs(self.positions[n].x - middle.x)
                    + abs(self.positions[n].y - middle.y), n.index))
                if ends:
                    middle = self.positions[node]
                if not all(sees(middle, p) for p in points):
                    middle = in_sight(middle, points)
                moved = middle if node is None else Point(
                    middle.x + current[node].x - self.positions[node].x,
                    middle.y + current[node].y - self.positions[node].y)
                was, now = (middle, middle), (moved, moved)
            for node in group:
                p = self.positions[node]
                c = Point(min(max(p.x, was[0].x), was[1].x),
                          min(max(p.y, was[0].y), was[1].y))
                end = Point(*(
                    now[0][k] + (c[k] - was[0][k]) * (
                        (now[1][k] - now[0][k]) / (was[1][k] - was[0][k])
                        if was[1][k] != was[0][k] else 1)
                    + 1e-3 * (p[k] - c[k]) for k in (0, 1)))
                result[node] = between(p, end, amount)
        return result

    def strands(self) -> dict[Node, int]:
        """
        The strand of each node that is not a box, the index of the input
        wire it follows down through the crossings, i.e. the boxes drawn as
        a braid or as wires, see :meth:`slide`: a box that is not a
        crossing ends its strands, and the nodes under it are on none.

        Example
        -------
        >>> from discopy.braided import Ty, Braid
        >>> X, Y = map(Ty, "XY")
        >>> drawing = (Braid(X, Y) >> Braid(X, Y)[::-1]).to_drawing()
        >>> sorted((node.kind, node.i, node.j, k)
        ...        for node, k in drawing.strands().items()
        ...        if node.kind == "box_cod")
        [('box_cod', 0, 0, 1), ('box_cod', 0, 1, 0), ('box_cod', 1, 0, 0), \
('box_cod', 1, 1, 1)]

        A cup or a cap is drawn as wires, but it is not a crossing:

        >>> from discopy import rigid
        >>> Z = rigid.Ty("Z")
        >>> snake = Z @ rigid.Cap(Z.r, Z) >> rigid.Cup(Z, Z.r) @ Z
        >>> len(snake.to_drawing().strands())
        2
        """
        result = {}
        for node in self.nodes:
            if node.kind != "dom":
                continue
            k, queue = node.i, [node]
            while queue:
                current = queue.pop()
                result[current] = k
                for following in self.graph.successors(current):
                    if following.kind != "box":
                        queue.append(following)
                        continue
                    box = following.box
                    if not (box.draw_as_braid or box.draw_as_permutation
                            or box.draw_as_wires
                            and len(box.dom) == 2 == len(box.cod)):
                        continue
                    indices = box.permutation_indices\
                        if box.draw_as_permutation else (1, 0)
                    queue.append(Node(
                        "box_cod", i=indices.index(current.i),
                        j=following.j,
                        x=box.cod[indices.index(current.i)]))
        return result

    def resized(self, source: Diagram, target: Diagram, t: float) -> Diagram:
        """
        The drawing with the width and height a fraction ``t`` of the way from
        those of ``source`` to those of ``target``, wide enough for its nodes,
        see :meth:`interpolate`.

        >>> from discopy.monoidal import Box
        >>> f, g = Box("f", "x", "y").to_drawing(), Box("g", "x", "y")
        >>> f.resized(f, g.to_drawing(), .5).width
        1.0
        """
        def margin(drawing):
            return drawing.width - max(
                (p.x for p in drawing.positions.values()), default=0)
        self.width = max(
            source.width + t * (target.width - source.width),
            max((p.x for p in self.positions.values()), default=0)
            + margin(source) + t * (margin(target) - margin(source)))
        self.height = source.height + t * (target.height - source.height)
        return self

    def centre(self, j: int) -> Point:
        """
        The centre of the rectangle of box ``j``, see :meth:`rectangle`.

        >>> from discopy.monoidal import Box
        >>> Box("f", "x", "y").to_drawing().centre(0)
        Point(x=0.5, y=0.5)
        """
        (x0, y0), (x1, y1) = self.rectangle(j)
        return Point((x0 + x1) / 2, (y0 + y1) / 2)

    def rectangle(self, j: int) -> tuple[Point, Point]:
        """
        The bottom left and top right corners of box ``j``, as
        :meth:`add_box_corners` draws them.

        >>> from discopy.monoidal import Box
        >>> Box("f", "x", "y").to_drawing().rectangle(0)
        (Point(x=0.25, y=0.25), Point(x=0.75, y=0.75))
        """
        drawing = self.relabel_nodes()
        drawing.add_box_corners()
        return tuple(drawing.positions[Node(f"box-corner-{a}{a}", j=j)]
                     for a in range(2))

    def apart(self, left: int | Iterable[int], right: int | Iterable[int],
              gap: float = .5) -> Diagram:
        """
        The drawing with box ``right`` pushed right, if need be, until box
        ``left`` is ``gap`` left of it, with every node right of its left
        edge but those of box ``left`` and those beyond it, i.e. on the side
        away from box ``right`` and under it, whose wires never pass box
        ``right``. Along an interchanger, :meth:`interpolate` moves the two
        boxes apart, swaps their rows and moves them back: while they swap,
        the right edge of the one and the left edge of the other move
        linearly, so they never overlap.

        Parameters:
            left : The index of the box to keep on the left, or those of
                a block of boxes.
            right : The index of the box to push right, or those of a
                block of boxes, which moves as one.
            gap : The space to leave between them.

        Example
        -------
        >>> from discopy.monoidal import Ty, Box
        >>> f, g = Box("f", Ty("X"), Ty()), Box("g", Ty(), Ty("X"))
        >>> drawing = (f >> g).to_drawing().apart(1, 0)
        >>> drawing.rectangle(1)[1].x + .5 == drawing.rectangle(0)[0].x
        True
        """
        left, right = (
            {side} if isinstance(side, int) else set(side)
            for side in (left, right))
        rights = [self.rectangle(j) for j in right]
        lefts = [self.rectangle(j) for j in left]
        edge, top = min(a.x for a, _ in rights), max(b.y for _, b in rights)
        low, end = min(a.y for a, _ in lefts), max(b.x for _, b in lefts)
        high = max(b.y for _, b in lefts)
        shift = end + gap - edge
        if shift <= 0:
            return self

        def beyond(p):
            return p.y < low if top > high else p.y > high

        result = self.relabel_nodes(positions={
            node: p.shift(x=shift) for node, p in self.positions.items()
            if node.data.get("j") in right or p.x >= edge
            and node.data.get("j") not in left
            and (p.x > end or not beyond(p))})
        result.width = self.width + shift
        return result

    def wires(self) -> list[tuple[Node, Node]]:
        """
        The edges of a drawing that are wires, i.e. not ending at a box node.

        >>> from discopy.monoidal import Box
        >>> len(Box("f", "x", "y").to_drawing().wires())
        2
        """
        return sorted(((u, v) for u, v in self.edges
                       if "box" not in (u.kind, v.kind)), key=repr)

    def crossings(self) -> set[tuple[int, int]]:
        """
        The pairs of :meth:`wires`, by index, that cross away from their ends,
        each wire drawn as its :func:`curve`.

        >>> from discopy.monoidal import Ty
        >>> drawing = Diagram.id(Ty("X", "Y"))
        >>> assert not drawing.crossings()
        >>> x, y = drawing.cod_nodes
        >>> drawing.relabel_nodes(positions={
        ...     x: drawing.positions[y], y: drawing.positions[x]}).crossings()
        {(0, 1)}
        """
        ends = [(self.positions[u], self.positions[v])
                for u, v in self.wires()]
        paths = [curve(*end) for end in ends]
        return {(i, j) for i, j in itertools.combinations(range(len(ends)), 2)
                if not set(ends[i]) & set(ends[j])
                and meet(cross, paths[i], paths[j])}

    def rectangles(self) -> list[tuple[Point, Point]]:
        """
        The bottom left and top right corners of each box, once added by
        :meth:`add_box_corners`.
        """
        return [(self.positions[Node("box-corner-00", j=j)],
                 self.positions[Node("box-corner-11", j=j)])
                for j, _ in enumerate(self.boxes)
                if Node("box-corner-00", j=j) in self.positions]

    def has_rectangles(self) -> bool:
        """
        Whether the four corners of each box are those of a rectangle, with
        its sides parallel to the axes.
        """
        return all(
            self.positions[Node("box-corner-01", j=j)]
            == Point(left.x, right.y)
            and self.positions[Node("box-corner-10", j=j)]
            == Point(right.x, left.y)
            and left.x < right.x and left.y < right.y
            for j, (left, right) in enumerate(self.rectangles()))

    def shape(self) -> dict[str, object]:
        """
        What a layout keeps of a drawing, see :meth:`is_feasible`: the
        direction of each edge, the :meth:`crossings` of wires, which wires
        with no end in common touch, which wires pass through which box, each
        wire drawn as its :func:`curve`, which boxes overlap, where each port
        and each box node sits with respect to the sides of its box, and the
        order from left to right of the wires at each boundary and at each
        side of each box.

        >>> from discopy.monoidal import Box
        >>> drawing = Box("f", "x", "y").to_drawing()
        >>> drawing.add_box_corners()
        >>> drawing.shape()["ports"]
        ((0, 1, -1, 1, 1), (0, 0, -1, 1, 1), (0, 1, 0, 1, 1))
        """
        positions, rectangles, wires = (
            self.positions, self.rectangles(), self.wires())
        paths = [curve(positions[u], positions[v]) for u, v in wires]
        ports = sorted((node for node in self.nodes
                        if node.kind in ("box_dom", "box_cod", "box")),
                       key=repr)
        rows: dict[tuple, list] = {}
        for node in sorted(self.nodes, key=repr):
            if node.kind in ("dom", "cod", "box_dom", "box_cod"):
                rows.setdefault((node.kind, node.index[0]), []).append(node)
        return {
            "edges": tuple(sign(positions[u].y - positions[v].y)
                           for u, v in sorted(
                               ((u, v) for u, v in self.edges), key=repr)),
            "crossings": self.crossings(),
            "touchings": {
                (i, j) for i, j in itertools.combinations(range(len(wires)), 2)
                if not set(wires[i]) & set(wires[j])
                and meet(touch, paths[i], paths[j])},
            "through": {(i, j) for i, path in enumerate(paths)
                        for j, rectangle in enumerate(rectangles)
                        if meet(through, path, [rectangle])},
            "overlaps": {(i, j) for i, j in itertools.combinations(
                range(len(rectangles)), 2)
                if overlap(*rectangles[i], *rectangles[j])},
            "ports": tuple(
                (node.j, *(sign(a - b) for a, b in [
                    (positions[node].y, rectangles[node.j][0].y),
                    (positions[node].y, rectangles[node.j][1].y),
                    (positions[node].x, rectangles[node.j][0].x),
                    (rectangles[node.j][1].x, positions[node].x)]))
                for node in ports if node.j < len(rectangles)),
            "order": tuple(
                (key, tuple(node.index[1] for node in sorted(
                    row, key=lambda node: positions[node].x)))
                for key, row in sorted(rows.items()))}

    def is_feasible(self, reference: Diagram) -> bool:
        """
        Whether a drawing with the nodes of a reference draws the same
        diagram: every coordinate is finite and not negative, the corners of
        each box make a rectangle and its :meth:`shape` is the reference's,
        once both have their box corners.

        Parameters:
            reference : The drawing it was laid out from.

        >>> from discopy.monoidal import Ty, Box
        >>> X = Ty("X")
        >>> drawing = (Box("f", X, X) @ Box("g", X, X)).to_drawing()
        >>> layout = list(drawing.layout())
        >>> assert drawing.relabel_nodes().is_feasible(drawing)
        >>> layout[1] += 10
        >>> drawing.relayout(layout)
        Traceback (most recent call last):
        ...
        ValueError: This layout does not draw the same diagram.
        """
        drawing, reference = self.relabel_nodes(), reference.relabel_nodes()
        drawing.add_box_corners()
        reference.add_box_corners()
        return all(isfinite(c) and c >= 0
                   for p in drawing.positions.values() for c in p)\
            and drawing.has_rectangles()\
            and drawing.shape() == reference.shape()

    def union(self, other, dom, cod, width=None, height=None, _check=True):
        """ Take the union of two drawings, assuming nodes are distinct. """
        graph = nx.union(self.inside.graph, other.inside.graph)
        inside = PlaneGraph(graph, self.positions | other.positions)
        boxes = self.boxes + other.boxes
        width = width or max(self.width, other.width)
        height = height or max(self.height, other.height)
        return Diagram(inside, dom, cod, boxes, width, height, _check)

    def add_nodes(self, positions: dict[Node, Point]):
        """ Add nodes to the graph given their positions. """
        if not positions:
            return
        self.graph.add_nodes_from(positions)
        self.positions.update(positions)
        self.width = max(self.width, max(i for (i, _) in positions.values()))
        self.height = max(self.height, max(j for (_, j) in positions.values()))

    def add_edges(self, edges: list[tuple[Node, Node]]):
        """ Add edges from a list. """
        self.graph.add_edges_from(edges)

    def relabel_nodes(
            self, mapping=dict(), positions=dict(), copy=True, _check=False):
        """ Relabel nodes and/or their positions. """
        graph = nx.relabel_nodes(self.graph, mapping, copy)
        if not copy:
            self.positions.update(positions)
            return self
        positions = {mapping.get(node, node): positions.get(node, pos)
                     for node, pos in self.positions.items()}
        inside = PlaneGraph(graph, positions)
        dom, cod, boxes = self.dom, self.cod, self.boxes
        x, y = self.width, self.height
        return Diagram(inside, dom, cod, boxes, x, y, _check=_check)

    def make_space(self, space, x,
                   y_min=None, y_max=None, exclusive=False, copy=False,
                   start=None):
        """
        Make some horizontal space after position x
        for all nodes between y_min and y_max (inclusive).

        With a ``start`` left of ``x``, the nodes in between are stretched
        rather than left behind: each moves by a share of ``space`` that
        grows with its distance from ``start`` as a smootherstep, so that the
        positions it makes are smooth functions of the positions it is
        given, with every node kept on the same side of every other, see
        :meth:`then`.

        Example
        -------
        >>> from discopy.monoidal import Ty, Box
        >>> X, Y, Z = map(Ty, "XYZ")
        >>> f = Diagram.from_box(Box("f", X @ Y, Z))
        >>> f.make_space(2, 0.5, 0.75, 1.0, copy=True).draw(
        ...     aspect="equal", doctest="docs/_static/drawing/make-space.svg")

        .. image:: /_static/drawing/make-space.svg
            :align: center
        """
        y_min = 0 if y_min is None else y_min
        y_max = self.height if y_max is None else y_max

        def shift(p):
            if exclusive and p.x == x:
                return 0
            if p.x >= x:
                return space
            if start is None or p.x <= start:
                return 0
            t = (p.x - start) / (x - start)
            return space * t ** 3 * (10 - 15 * t + 6 * t ** 2)
        result = self.relabel_nodes(copy=copy, positions={
            n: p.shift(x=shift(p))
            for n, p in self.positions.items() if y_min <= p.y <= y_max})
        result.width += space
        return result

    def reposition_box_dom(self, j=0):
        """ Recenter dom nodes, used when drawing frames. """
        box_dom = self.boxes[j].dom
        xs = [self.positions[n].x for n in self.nodes
              if n.kind == "box_cod" and n.j == j]
        box_x = self.positions[self.box_nodes[j]].x
        left, right = min(xs + [box_x]), max(xs + [box_x])
        offsets = box_dom.wire_offsets()
        for i, x in enumerate(box_dom):
            target = Node("box_dom", i=i, j=j, x=x)
            source, = self.graph.predecessors(target)
            for n in (source, target):
                x = (right + left - offsets[-1]) / 2 + offsets[i]
                self.positions[n] = Point(x, self.positions[n].y)

    def reposition_box_cod(self, j=-1):
        """
        Recenter cod nodes to recover legacy behaviour for layers, unless
        the outputs of other boxes come between them.

        >>> from discopy.monoidal import Ty, Box
        >>> A, B = Ty("A"), Ty("B")
        >>> f, g = Box("f", Ty(), A @ B), Box("g", Ty(), Ty("C", "D"))
        >>> (f >> A @ g @ B).bubble(draw_as_square=True).draw(
        ...     doctest="docs/_static/drawing/nested-outputs.svg")

        .. image:: /_static/drawing/nested-outputs.svg
            :align: center
        """
        j = j if j >= 0 else len(self.boxes) + j
        box = self.boxes[j]
        if box.bubble_closing and (
                len(box.dom[1:-1]) == len(box.cod) or box.arg_wire_map):
            return  # Otherwise the wires would bend when coming out.
        outputs = [target.i for i, x in enumerate(box.cod)
                   for target in self.graph.successors(
                       Node("box_cod", i=i, j=j, x=x)) if target.kind == "cod"]
        if outputs and max(outputs) - min(outputs) >= len(outputs):
            return  # Otherwise the wires would cross those in between.
        xs = [self.positions[n].x for n in self.nodes
              if n.kind == "box_dom" and n.j == j]
        box_x = self.positions[self.box_nodes[j]].x
        left, right = min(xs + [box_x]), max(xs + [box_x])
        offsets = box.cod.wire_offsets()
        if not offsets:
            return
        start = (right + left - offsets[-1]) / 2 if box.shape not in WEDGES\
            else min(xs) if box.shape.endswith("left")\
            else max(xs) - offsets[-1]  # Under the function type.
        for i, x in enumerate(box.cod):
            source = Node("box_cod", i=i, j=j, x=x)
            target, = self.graph.successors(source)
            if target.kind != "cod":
                return  # Otherwise we would have to reposition everything.
            for n in (source, target):
                x = start + offsets[i]
                self.positions[n] = Point(x, self.positions[n].y)
            if box.draw_as_spider and len(box.cod) == 1:
                box_node = Node("box", box=box, j=j)
                self.positions[box_node] = Point(x, self.positions[box_node].y)

    def align_box_cod(self, j=-1):
        """
        Align outputs with inputs of the same arity, except at a crossing:
        its ports move independently during
        :meth:`~discopy.braided.DoubleBraiding.frame`.
        """
        j = j if j >= 0 else len(self.boxes) + j
        box = self.boxes[j]
        if box.is_crossing:
            return
        for i, (x_dom, x_cod) in enumerate(zip(box.dom, box.cod)):
            dom_node = Node("box_dom", i=i, j=j, x=x_dom)
            cod_node = Node("box_cod", i=i, j=j, x=x_cod)
            target, = self.graph.successors(cod_node)
            if target.kind != "cod":
                return  # Otherwise we would have to reposition everything.
            x, _ = self.positions[dom_node]
            for n in (cod_node, target):
                self.positions[n] = Point(x, self.positions[n].y)

    @property
    def is_identity(self):
        """ A drawing with no boxes is the identity. """
        return not self.boxes

    @property
    def is_empty(self):
        """ A drawing with no boxes and no wires is empty. """
        return self.is_identity and not self.dom

    @property
    def is_box(self):
        """ Whether the drawing is just one box. """
        return len(self.boxes) == 1 and self.is_parallel(self.boxes[0])

    @property
    def is_layer(self):
        """ Whether the drawing is just one box with wires on both sides. """
        return len(self.boxes) == 1

    @property
    def box(self):
        """ Syntactic sugar for self.boxes[0] when self.is_box """
        if not self.is_layer:
            raise ValueError
        return self.boxes[0]

    def strand_end(self, node: Node) -> Node | None:
        """
        The node of the boundary that a wire from ``node``, another node of
        the boundary, ends on, followed round the cups and caps it bends
        through, or ``None`` when it ends on a box.

        Parameters:
            node : A node of the domain or the codomain.

        Example
        -------
        >>> from discopy.rigid import Ty, Box, Cap, Cup
        >>> x = Ty("x")
        >>> snake = (x @ Cap(x.r, x) >> Cup(x, x.r) @ x).to_drawing()
        >>> end = snake.strand_end(snake.dom_nodes[0])
        >>> print(end.kind, end.i)
        cod 0
        >>> f = Box("f", x, x).to_drawing()
        >>> assert f.strand_end(f.dom_nodes[0]) is None
        """
        previous, current = None, node
        while True:
            following = [n for n in nx.all_neighbors(self.graph, current)
                         if n != previous]
            if not following:
                return None
            previous, current = current, following[0]
            if current.kind in ("dom", "cod"):
                return current
            box = getattr(current, "box", None)
            if current.kind == "box" and not (
                    box.draw_as_wires and not (box.dom and box.cod)
                    and len(box.dom) + len(box.cod) == 2):
                return None

    @property
    def left_is_whiskered(self):
        """
        Whether `self = x @ f` for some non-empty type `x`, up to the cups
        and caps its first wire bends through, e.g. a snake being yanked.
        """
        if len(self.dom) == 0:
            return False
        end = self.strand_end(self.dom_nodes[0])
        return end is not None and end.kind == "cod" and end.i == 0

    @property
    def right_is_whiskered(self):
        """
        Whether `self = f @ x` for some non-empty type `x`, up to the cups
        and caps its last wire bends through.
        """
        if len(self.dom) == 0:
            return False
        end = self.strand_end(self.dom_nodes[-1])
        return end is not None and end.kind == "cod"\
            and end.i == len(self.cod) - 1

    @classmethod
    def swap(cls, left: "monoidal.Ty", right: "monoidal.Ty") -> Diagram:
        """
        Draw the swap of two blocks of wires, see :meth:`permutation`.

        >>> from discopy.monoidal import Ty
        >>> X, Y, Z = map(Ty, "XYZ")
        >>> drawing = Diagram.swap(X @ Y, Z)
        >>> assert drawing.dom == (X @ Y @ Z).to_drawing()
        >>> assert drawing.cod == (Z @ X @ Y).to_drawing()
        >>> assert drawing == Diagram.permutation([1, 0], [X @ Y, Z])
        """
        return cls.permutation([1, 0], [left, right])

    @classmethod
    def permutation(cls, xs: Sequence[int], doms) -> Diagram:
        """
        Draw a permutation of blocks of wires, the ``i``-th block of its
        codomain being the ``xs[i]``-th of ``doms``, as in
        :meth:`~discopy.abc.SymmetricCategory.permutation`.

        >>> from discopy.monoidal import Ty
        >>> X, Y, Z = map(Ty, "XYZ")
        >>> drawing = Diagram.permutation([1, 0], [X @ Y, Z])
        >>> assert drawing.cod == (Z @ X @ Y).to_drawing()
        """
        doms = list(doms)
        dom = cls.ob().tensor(*doms)
        wires = finset.Permutation(finset.Function.permutation(
            xs, [len(block) for block in doms])).dagger()
        if wires.is_identity:
            return Diagram.id(dom)
        return Diagram.from_box(Diagram.permutation_box(dom, wires))

    @staticmethod
    def permutation_box(dom: "monoidal.Ty", perm) -> "monoidal.Box":
        """
        The box of a permutation in a drawing: a box on the wires of the
        drawing ``dom``, of its level, that holds the permutation ``perm``
        and is drawn as its wires, as a
        :class:`Permutation <discopy.symmetric.Permutation>` is.

        >>> from discopy.monoidal import Ty
        >>> box = Diagram.permutation_box(Ty("X", "Y"), [1, 0])
        >>> assert box.cod == Ty("Y", "X") and list(box.perm) == [1, 0]
        """
        from discopy import symmetric
        from discopy.monoidal import Box
        wires = (symmetric.Wire(x.name, x.dom, x.cod) for x in dom.inside)
        drawn = symmetric.Permutation(symmetric.Diagram.ob(*wires), perm)
        box = Box(
            drawn.name, dom, dom[:0].tensor(*(dom[i] for i in drawn.perm)))
        vars(box).update((attr, value) for attr, value in vars(drawn).items()
                         if attr in BOX_DRAWING_ATTRIBUTES)
        box.perm = drawn.perm
        return box

    @staticmethod
    def from_box(box: "monoidal.Box") -> Diagram:
        """
        Draw a diagram with just one box.

        A :class:`Permutation <discopy.symmetric.Permutation>` reindexes its
        domain as its codomain, so its drawing gets a copy of the codomain
        rather than the domain itself: the label attributes of one side stay
        on that side, and a wire the permutation keeps in place is drawn with
        one label rather than two.

        >>> from discopy.monoidal import Ty, Box
        >>> X, Y, Z = map(Ty, "XYZ")
        >>> f = Box("f", X, Y @ Z)
        >>> assert f.to_drawing() == Diagram.from_box(f)
        >>> for node, point in f.to_drawing().positions.items():
        ...     print(node.kind, point)
        box Point(x=1.0, y=0.5)
        dom Point(x=1.0, y=1)
        box_dom Point(x=1.0, y=0.75)
        box_cod Point(x=0.5, y=0.25)
        box_cod Point(x=1.5, y=0.25)
        cod Point(x=0.5, y=0)
        cod Point(x=1.5, y=0)
        >>> f.draw(doctest="docs/_static/drawing/box.svg")

        .. image:: /_static/drawing/box.svg
            :align: center
        """
        from discopy.monoidal import Box
        box_dom, box_cod = box.dom.to_drawing(), box.cod.to_drawing()
        old_box = box
        perm = getattr(old_box, "perm", None)
        box = Diagram.permutation_box(box_dom, perm)\
            if perm is not None else Box(
                old_box.name, box_dom, box_cod,
                is_dagger=old_box.is_dagger)
        if perm is not None:
            box.cod = box_cod
            for i, obj in enumerate(box.cod.inside):
                if perm[i] == i:
                    obj.skip_label = True

        for attr, default in BOX_DRAWING_ATTRIBUTES.items():
            setattr(box, attr, getattr(old_box, attr, default(box)))
        if perm is None:
            # Its label is that of the box it draws, e.g. ``f^r`` for a
            # rotation, its dagger apart, which it keeps as is_dagger.
            box.latex = (old_box.dagger() if old_box.is_dagger
                         else old_box).to_latex()

        if box.draw_as_wires and not box.frame_boundary:
            for i, obj in enumerate(box.cod.inside):
                obj.reposition_label = 0.5 if (
                    box.bubble_closing or box.bubble_opening and i) else 0.25

        is_bubble = box.bubble_opening or box.bubble_closing
        offsets_dom = box.dom.wire_offsets()
        offsets_cod = box.cod.wire_offsets()
        span_dom = offsets_dom[-1] if offsets_dom else -1
        span_cod = offsets_cod[-1] if offsets_cod else -1

        if box.bubble_opening:
            content = max(1, len(box.dom), len(box.cod) - 2) + 0.5
        elif box.bubble_closing:
            content = max(1, len(box.dom) - 2, len(box.cod)) + 0.5
        else:
            content = max(1, span_dom + 1, span_cod + 1)

        content = max(content, box.min_width + 0.5)\
            if box.min_width else content

        columns = None
        if is_bubble and box.arg_wire_map is not None:
            # The wires going straight through a bubble share a column, those
            # that end at it each have their own, where the bubble meets them.
            columns = bubble_columns(
                box.arg_wire_map[0 if box.bubble_opening else 1],
                len(box.cod if box.bubble_opening else box.dom) - 2)
            content = max(content, columns[-1] + 0.5)

        trailing = 0 if is_bubble else max(
            (trailing_margin(row.inside[-1])
             for row in (box.dom, box.cod) if row.inside), default=0)
        width, height = content + trailing, box.height

        left, right = 0.25, content - 0.25

        inside = PlaneGraph(nx.DiGraph(), dict())
        result = Diagram(
            inside, box.dom, box.cod, (box, ), width, height, _check=False)

        box_node = Node("box", box=box, j=0)
        box_x = content / 2 if columns is None or not columns[2]\
            else (content - columns[-1]) / 2 + 0.5 + sum(
                columns[2]) / len(columns[2])
        result.add_nodes({box_node: Point(box_x, height / 2)})

        dom = [Node("dom", i=i, x=x) for i, x in enumerate(box.dom)]
        cod = [Node("cod", i=i, x=x) for i, x in enumerate(box.cod)]
        box_dom = [Node("box_dom", i=i, j=0, x=x.x) for i, x in enumerate(dom)]
        box_cod = [Node("box_cod", i=i, j=0, x=x.x) for i, x in enumerate(cod)]

        result.add_edges(list(zip(dom, box_dom)))
        result.add_edges([(x, box_node) for x in box_dom])
        result.add_edges([(box_node, x) for x in box_cod])
        result.add_edges(list(zip(box_cod, cod)))

        if box.bubble_opening:
            result.add_nodes({
                cod[0]: Point(left, 0),
                box_cod[0]: Point(left, 0),
                box_cod[-1]: Point(right, 0),
                cod[-1]: Point(right, 0)})
            cod, box_cod = cod[1:-1], box_cod[1:-1]
        elif box.bubble_closing:
            result.add_nodes({
                dom[0]: Point(left, height),
                box_dom[0]: Point(left, height),
                box_dom[-1]: Point(right, height),
                dom[-1]: Point(right, height)})
            dom, box_dom = dom[1:-1], box_dom[1:-1]

        if is_bubble:
            offsets_dom = list(range(len(dom)))
            offsets_cod = list(range(len(cod)))
            span_dom = offsets_dom[-1] if offsets_dom else -1
            span_cod = offsets_cod[-1] if offsets_cod else -1
        if columns is not None:
            outer, inner, _, count = columns
            offsets_dom, offsets_cod = (outer, inner) if box.bubble_opening\
                else (inner, outer)
            span_dom = span_cod = count - 1

        result.add_nodes({
            x: Point((content - span - 1) / 2 + 0.5 + offsets[i], y)
            for xs, y, offsets, span in [
                (dom, height, offsets_dom, span_dom),
                (box_dom, height if box.draw_as_wires else height - 0.25,
                 offsets_dom, span_dom),
                (box_cod, 0 if box.draw_as_wires else 0.25,
                 offsets_cod, span_cod),
                (cod, 0, offsets_cod, span_cod)]
            for i, x in enumerate(xs)})
        if box.shape in WEDGES and dom and cod:
            # The wire through the tip of an evaluation, or of its dagger,
            # lies under or over the function type, on its side.
            k = 0 if box.shape.endswith("left") else -1
            (fixed, _), (port, moved) = (
                (box_dom, dom), (box_cod, cod)) if box.shape.startswith(
                "evaluation") else ((box_cod, cod), (box_dom, dom))
            shift = result.positions[fixed[k]].x - result.positions[port[k]].x
            result.add_nodes({x: result.positions[x].shift(x=shift)
                              for x in port + moved})
        return result

    @staticmethod
    def id(dom: "monoidal.Ty" | None = None) -> Diagram:
        """
        Draw the identity diagram.

        >>> from discopy.monoidal import Ty
        >>> Diagram.id(Ty()).draw(doctest="docs/_static/drawing/empty.svg")

        .. image:: /_static/drawing/empty.svg
            :align: center

        >>> Diagram.id(Ty("X")).draw(doctest="docs/_static/drawing/idx.svg")

        .. image:: /_static/drawing/idx.svg
            :align: center

        >>> Diagram.id(Ty("X", "Y")).draw(
        ...     doctest="docs/_static/drawing/idxy.svg")

        .. image:: /_static/drawing/idxy.svg
            :align: center
        """
        from discopy.monoidal import Ty
        dom = (Ty() if dom is None else dom).to_drawing()
        inside = PlaneGraph(nx.DiGraph(), dict())
        offsets = dom.wire_offsets()
        height = 0.5
        width = 0.5 + offsets[-1] + trailing_margin(
            dom.inside[-1]) if dom else 0.5
        result = Diagram(inside, dom, dom, (), width, height, _check=False)
        dom_nodes = [Node("dom", i=i, x=x) for i, x in enumerate(dom)]
        cod_nodes = [Node("cod", i=i, x=x) for i, x in enumerate(dom)]
        result.add_nodes({
            x: Point(0.25 + offsets[i], 1) for i, x in enumerate(dom_nodes)})
        result.add_nodes({
            x: Point(0.25 + offsets[i], 0) for i, x in enumerate(cod_nodes)})
        result.add_edges(list(zip(dom_nodes, cod_nodes)))
        return result

    @unbiased
    def then(self, other: Diagram,
             draw_step_by_step=False) -> Diagram | list[Diagram]:
        """
        Draw one diagram composed with another.

        This is done by calling :meth:`make_space` to align the output wires of
        `self` and the input wires of `other` while keeping them straight.
        A box with an explicit ``span`` between its port rows keeps its
        port positions, since realigning them would undo its rotation.

        Parameters:
            other : The drawing to compose with.
            draw_step_by_step : Whether to return the list of drawings that
                connect one wire at a time, e.g. for
                :func:`~discopy.drawing.to_gif`, rather than the composite,
                for one ``other`` only.

        Example
        -------
        >>> from discopy import monoidal
        >>> from discopy.monoidal import Ty, Box
        >>> X = Ty("X")
        >>> f = Diagram.from_box(Box("f", X, X @ X @ X))
        >>> g = Diagram.from_box(Box("g", X @ X, X))
        >>> u = Diagram.from_box(Box("u", Ty(), X ** 3))
        >>> v = Diagram.from_box(Box("v", X ** 7, Ty()))

        >>> top, bottom = u >> g @ f, g @ f @ f >> v
        >>> monoidal.Diagram.to_gif(  # doctest: +EXTRA
        ...     *top.then(bottom, draw_step_by_step=True), loop=True,
        ...     wire_labels=False, draw_box_labels=False,
        ...     doctest="docs/_static/drawing/composition.gif")
        <IPython.core.display.HTML object>

        .. image:: /_static/drawing/composition.gif
            :align: center
        """
        assert_iscomposable(self, other)
        for side, rest in [(self, other), (other, self)]:
            if side.is_identity and side.height <= 1:
                result = rest.relabel_nodes()
                return [result] if draw_step_by_step else result
        dom, cod = self.dom, other.cod

        tmp_cod = [Node("tmp_cod", i=i) for i, n in enumerate(self.cod_nodes)]
        mapping = dict(zip(self.cod_nodes, tmp_cod))
        positions = {
            n: p.shift(y=other.height + 1) for n, p in self.positions.items()}

        tmp_dom = [Node("tmp_dom", i=i) for i, n in enumerate(other.dom_nodes)]
        other_mapping = dict(zip(other.dom_nodes, tmp_dom))
        other_mapping.update({
            n: n.shift_j(len(self.boxes))
            for n in other.nodes if "box" in n.kind})

        result = self.relabel_nodes(mapping, positions, _check=False).union(
                other.relabel_nodes(other_mapping), dom, cod, _check=False)
        result.height = self.height + other.height + 1

        cut, top_width, bot_width = other.height + 0.5, self.width, other.width
        if draw_step_by_step:
            steps = [result.relabel_nodes(copy=True)]
        for i, (u, v) in enumerate(zip(self.cod_nodes, other.dom_nodes)):
            top = result.positions[tmp_cod[i]].x
            bot = result.positions[tmp_dom[i]].x
            top_start, bot_start = (None, None) if not i else (
                result.positions[tmp_cod[i - 1]].x,
                result.positions[tmp_dom[i - 1]].x)
            if top > bot:
                bot_width += top - bot
                result.make_space(
                    top - bot, (i > 0) * bot, 0, cut, start=bot_start)
            elif top < bot:
                top_width += bot - top
                result.make_space(
                    bot - top, (i > 0) * top, cut, result.height,
                    start=top_start)
            source, = self.graph.predecessors(u)
            target, = other.graph.successors(v)
            result.add_edges([(source, other_mapping.get(target, target))])
            if draw_step_by_step:
                steps.append(result.relabel_nodes(copy=True))

        result.graph.remove_nodes_from(tmp_dom + tmp_cod)
        [result.positions.pop(n) for n in tmp_dom + tmp_cod]
        result.relabel_nodes(copy=False, positions={
            n: p.shift(y=-1)
            for n, p in result.positions.items() if p.y > other.height})
        result.height = self.height + other.height
        result.width = max(top_width, bot_width)
        for j, box in enumerate(other.boxes):  # Recover legacy behaviour.
            if box.placed or "span" in other.graph.nodes[other.box_nodes[j]]:
                continue
            if len(box.dom) == len(box.cod) and not box.frame_boundary:
                result.align_box_cod(len(self.boxes) + j)
            else:
                result.reposition_box_cod(len(self.boxes) + j)
        if draw_step_by_step:
            for step in steps:
                step.width = result.width
        return steps if draw_step_by_step else result

    def stretch(self, y, copy=True):
        """
        Stretch input and output wires to increase the height of a diagram
        by a given length.
        .
        Example
        -------
        >>> from discopy.monoidal import Box
        >>> f = Diagram.from_box(Box("f", "x", "x"))
        >>> f.stretch(2).draw(doctest="docs/_static/drawing/stretch.svg")

        .. image:: /_static/drawing/stretch.svg
            :align: center
        """
        if not y:
            # Nothing to stretch: avoid shifting middle nodes by y / 2 == 0.0,
            # which would turn integer coordinates into floats.
            return self.relabel_nodes(copy=copy)
        result = self.relabel_nodes(copy=copy, positions={n: p.shift(y=(
                y if n.kind == "dom" else 0 if n.kind == "cod" else y / 2))
            for n, p in self.positions.items()})
        result.height += y
        return result

    @unbiased
    def tensor(self, other: Diagram) -> Diagram:
        """
        Draw two diagrams side by side. Bare wires of unit height follow
        a shrinking diagram all the way to height zero.

        Example
        -------
        >>> from discopy.monoidal import Box
        >>> f = Diagram.from_box(Box("f", "x", "x"))
        >>> d = (f >> f >> f) @ (f >> f)
        >>> d.draw(doctest="docs/_static/drawing/tensor.svg")

        .. image:: /_static/drawing/tensor.svg
            :align: center
        """
        if self.is_empty:
            return other.relabel_nodes()
        if other.is_empty:
            return self.relabel_nodes()
        mapping = {
            n: n.shift_j(len(self.boxes))
            for n in other.nodes if "box" in n.kind}
        mapping.update({n: n.shift_i(len(self.dom)) for n in other.dom_nodes})
        mapping.update({n: n.shift_i(len(self.cod)) for n in other.cod_nodes})
        height = max((d.height for d in (self, other)
                      if not (d.is_identity and d.height == 1)), default=1)
        if self.height != height:
            self = self.stretch(height - self.height)
        if other.height != height:
            other = other.stretch(height - other.height)
        x_shift = self.width + (
            0.25 if self.right_is_whiskered or other.left_is_whiskered else 0)
        result = self.union(other.relabel_nodes(mapping, positions={
            n: p.shift(x=x_shift) for n, p in other.positions.items()}),
            dom=self.dom @ other.dom, cod=self.cod @ other.cod, _check=False)
        result.width = x_shift + other.width
        return result

    def trace(self, n=1, left=False) -> Diagram:
        """
        The trace of the last ``n`` wires, the first when ``left``, drawn as
        a cap, the drawing and a cup, the loop coming back along each wire
        with its colours swapped. The two rails of a ribbon are traced in one
        loop, its cap and cup drawn as the constant-width folds of
        :class:`~discopy.ribbon.DualRailCap` and
        :class:`~discopy.ribbon.DualRailCup`, so that the ribbon keeps its
        width all the way round; other wires one at a time, the last first.
        """
        from discopy.monoidal import Box, Ty
        if n == 0:
            return self
        traced_dom = self.dom[:n] if left else self.dom[-n:]
        traced_cod = self.cod[:n] if left else self.cod[-n:]
        is_ribbon = any(
            getattr(wire, "ribbon", None) for wire in traced_dom.inside)
        step = 2 if is_ribbon else 1
        if n > step:
            return self.trace(step, left).trace(n - step, left)
        dom = self.dom[n:] if left else self.dom[:-n]
        cod = self.cod[n:] if left else self.cod[:-n]
        back = traced_dom.ar(
            *map(swap_colours, reversed(traced_dom.inside)))
        cap_cod, cup_dom = (
            back @ traced_dom, back @ traced_cod) if left else (
            traced_dom @ back, traced_cod @ back)
        fold = len(cap_cod) == 4 and is_ribbon
        cup = Box("cup", cup_dom, Ty.id(cup_dom.dom), draw_as_wires=not fold,
                  draw_as_dual_rail_cup=fold).to_drawing()
        cap = Box("cap", Ty.id(cap_cod.dom), cap_cod, draw_as_wires=not fold,
                  draw_as_dual_rail_cap=fold).to_drawing()
        return (
            cap @ dom >> back @ self >> cup @ cod if left
            else dom @ cap >> self @ back >> cod @ cup)

    def dagger(self) -> Diagram:
        """ The reflection of a drawing along the the horizontal axis. """
        def box_dagger(box):
            # A box with is_dagger=None is self-adjoint: it reflects to itself.
            result = Diagram.permutation_box(box.cod, box.perm.dagger())\
                if hasattr(box, "perm") else box.rebuild(
                    dom=box.cod, cod=box.dom) if box.is_dagger is None\
                else box.dagger()
            for attr in BOX_DRAWING_ATTRIBUTES:
                if not hasattr(result, attr):
                    setattr(result, attr, getattr(box, attr))
            if getattr(box, "frame_corner", None) is not None:
                # The edge of a frame is reflected with its corners.
                vars(result).update(frame_corner=box.frame_corner ^ 1,
                                    frame_name=box.frame_name)
            if getattr(box, "nested", None):
                # The reflection of a transpose is a conjugate, and back.
                vars(result).update(
                    is_transpose=box.is_conjugate,
                    is_conjugate=box.is_transpose)
            return result

        if self.is_box:
            return Diagram.from_box(box_dagger(self.box))

        mapping = {
            n: Node("box", box=box_dagger(n.box), j=len(self.boxes) - n.j - 1)
            for n in self.nodes if n.kind == "box"}
        mapping.update({
            n: Node(kd, i=n.i, j=len(self.boxes) - n.j - 1, x=n.x)
            for (k, kd) in [("box_dom", "box_cod"), ("box_cod", "box_dom")]
            for n in self.nodes if n.kind == k})
        mapping.update({
            n: Node(f"box-corner-{n.kind[-2]}{1 - int(n.kind[-1])}",
                    j=len(self.boxes) - n.j - 1)
            for n in self.nodes if n.kind.startswith("box-corner-")})
        mapping.update({
            n: Node("cod", i=i, x=n.x) for i, n in enumerate(self.dom_nodes)})
        mapping.update({
            n: Node("dom", i=i, x=n.x) for i, n in enumerate(self.cod_nodes)})
        graph = nx.relabel_nodes(self.graph, mapping).reverse()
        inside = PlaneGraph(graph, positions={
            mapping[n]: Point(x, self.height - y)
            for n, (x, y) in self.positions.items()})
        dom, cod = self.cod, self.dom
        boxes = tuple(map(box_dagger, self.boxes[::-1]))
        return Diagram(
            inside, dom, cod, boxes, self.width, self.height, _check=False)

    @staticmethod
    def bubble_opening(dom, arg_dom, left, right, frame_boundary=False,
                       arg_wire_map=None):
        """
        Construct the opening of a bubble, i.e. a box drawn as wires.

        >>> from discopy.monoidal import Ty
        >>> X, Y, Z = map(Ty, "XYZ")
        >>> Diagram.bubble_opening(X, Y, Z, Ty("")).draw(
        ...     doctest="docs/_static/drawing/bubble-opening.svg")

        .. image:: /_static/drawing/bubble-opening.svg
            :align: center
        """
        from discopy.monoidal import Box
        return Box(
            "top", dom, left @ arg_dom @ right,
            bubble_opening=True, frame_boundary=frame_boundary,
            arg_wire_map=arg_wire_map,
            height=(0.5 if frame_boundary else 1)).to_drawing()

    @staticmethod
    def bubble_closing(arg_cod, cod, left, right, frame_boundary=False,
                       arg_wire_map=None):
        """
        Construct the closing of a bubble, i.e. a box drawn as wires.

        >>> from discopy.monoidal import Ty
        >>> X, Y, Z = map(Ty, "XYZ")
        >>> Diagram.bubble_closing(X, Y, Z, Ty("")).draw(
        ...     doctest="docs/_static/drawing/bubble-closing.svg")

        .. image:: /_static/drawing/bubble-closing.svg
            :align: center
        """
        from discopy.monoidal import Box
        return Box(
            "bot", left @ arg_cod @ right, cod,
            bubble_closing=True, frame_boundary=frame_boundary,
            arg_wire_map=arg_wire_map,
            height=(0.5 if frame_boundary else 1)).to_drawing()

    @staticmethod
    def frame_opening(dom, arg_dom, left, right):
        """
        Construct the opening of a frame as the opening of a bubble squashed to
        zero height so that it looks like the upper half of a rectangle.

        >>> from discopy.monoidal import Ty
        >>> X, Y, Z = map(Ty, "XYZ")
        >>> Diagram.frame_opening(X, Y, Z, Ty("")).draw(
        ...     doctest="docs/_static/drawing/frame-opening.svg")

        .. image:: /_static/drawing/frame-opening.svg
            :align: center
        """
        result = Diagram.bubble_opening(
            dom, arg_dom, left, right, frame_boundary=True)
        box_dom_nodes = result.box_dom_nodes
        box_cod_nodes = result.box_cod_nodes
        result.relabel_nodes(copy=False, positions={
            n: result.positions[n].shift(y=-0.25) for n in box_dom_nodes})
        result.relabel_nodes(copy=False, positions={
            n: result.positions[n].shift(y=0.25) for n in box_cod_nodes})
        result.graph.remove_edges_from([
            (u, v) for u in box_dom_nodes for v in result.box_nodes] + [
            (u, v) for u in result.box_nodes for v in box_cod_nodes[1:-1]])
        return result

    @staticmethod
    def frame_closing(arg_cod, cod, left, right):
        """
        Construct the closing of a frame as the closing of a bubble squashed to
        zero height so that it looks like the lower half of a rectangle.

        >>> from discopy.monoidal import Ty
        >>> X, Y, Z = map(Ty, "XYZ")
        >>> Diagram.frame_closing(X, Y, Z, Ty("")).draw(
        ...     doctest="docs/_static/drawing/frame-closing.svg")

        .. image:: /_static/drawing/frame-closing.svg
            :align: center
        """
        result = Diagram.bubble_closing(
            arg_cod, cod, left, right, frame_boundary=True)
        box_dom_nodes = result.box_dom_nodes
        box_cod_nodes = result.box_cod_nodes
        result.relabel_nodes(copy=False, positions={
            n: result.positions[n].shift(y=-0.25) for n in box_dom_nodes})
        result.relabel_nodes(copy=False, positions={
            n: result.positions[n].shift(y=0.25) for n in box_cod_nodes})
        result.graph.remove_edges_from([
            (u, v) for u in box_dom_nodes[1:-1] for v in result.box_nodes] + [
            (u, v) for u in result.box_nodes for v in box_cod_nodes])
        return result

    def bubble(self, dom=None, cod=None, name=None, width=None, height=None,
               draw_as_square=None, frame_sides=False,
               colour="black", arg_wire_map=None, dotted=None) -> Diagram:
        """
        Draw a closed line around a drawing, with some wires coming in and out.

        Parameters:
            dom (monoidal.Ty) : The wires coming into the bubble.
            cod (monoidal.Ty) : The wires coming out of the bubble.
            name (str) : The label of the bubble, drawn on the top left.
            width : The width of the bubble, its natural width by default.
            height : The height of the bubble, its natural height by default.
            draw_as_square : Whether to draw the closed line as a square
                rather than a bubble, by default when the wires coming in and
                out are not as many as those of the drawing inside. A bubble
                around more wires has the others start or end at its border,
                e.g. the line of a :class:`~discopy.peirce.temporal.Loop`.
            frame_sides : Whether to draw the left and right sides with zero
                width, as :meth:`slot` and :meth:`frame` do: the colours of
                the regions they separate show the edge in their place. A
                bubble drawn as a square has no such colours, so it keeps its
                sides.
            colour : The colour of the closed line, black by default.
            arg_wire_map : For each input and output, the index of the wire
                inside that it goes straight through as,
                or ``None`` for a wire that ends at the bubble. By default,
                each wire goes straight when there are as many inside as
                outside. A bubble with a wire map is not drawn as a square
                unless told so.
            dotted : The half of the closed line drawn dotted, ``"left"`` or
                ``"right"``, e.g. the half of the bubble of a
                :class:`~discopy.closed.monoidal.Curry` away from its loop.

        >>> from discopy.symmetric import *
        >>> A, B, C, D = map(Ty, "ABCD")
        >>> f = Box("f", A @ B, C @ D).to_drawing()
        >>> f.bubble(D @ C @ C, B @ A @ A, name="g").draw(
        ...     doctest="docs/_static/drawing/bubble-drawing.svg")

        .. image:: /_static/drawing/bubble-drawing.svg
            :align: center
        """
        dom = self.dom if dom is None else dom.to_drawing()
        cod = self.cod if cod is None else cod.to_drawing()
        arg_dom, arg_cod = self.dom, self.cod
        from discopy.monoidal import Wire, Ty
        left = Ty(Wire(name or "", dom.dom, arg_dom.dom))
        right = Ty(Wire("", arg_dom.cod, dom.cod))
        left.inside[0].always_draw_label = True
        if colour != "black":
            left.inside[0].bubble_colour = right.inside[0].bubble_colour\
                = colour
        if arg_wire_map is not None and tuple(map(len, arg_wire_map)) != (
                len(dom), len(cod)):
            raise ValueError(
                f"A wire map has an entry for each of the {len(dom)} wires "
                f"coming in and the {len(cod)} coming out, "
                f"got {arg_wire_map}.")
        wires_can_go_straight = arg_wire_map is not None or (
            len(dom), len(cod)) == (len(arg_dom), len(arg_cod))
        if dotted is not None:
            (left if dotted == "left" else right).inside[0].dotted = True
        if frame_sides:
            left.inside[0].frame_boundary = right.inside[0].frame_boundary \
                = True
        if draw_as_square or draw_as_square is None\
                and not wires_can_go_straight:
            top = Diagram.frame_opening(dom, arg_dom, left, right)
            bot = Diagram.frame_closing(arg_cod, cod, left, right)
        else:
            top = Diagram.bubble_opening(
                dom, arg_dom, left, right, arg_wire_map=arg_wire_map)
            bot = Diagram.bubble_closing(
                arg_cod, cod, left, right, arg_wire_map=arg_wire_map)
        middle = self if height is None else self.stretch(height - self.height)
        result = top >> left @ middle @ right >> bot
        result.make_space(-0.25, 0.25, exclusive=True)
        result.make_space(-0.25, result.width - 0.25)
        if width is not None and result.width != width:
            if result.width > width:
                raise ValueError
            space = (width - result.width) / 2
            result.make_space(space, 0.25, exclusive=True)
            result.make_space(space, result.width - 0.25)
        if arg_wire_map is None:
            arg_wire_map = tuple(
                tuple(range(len(outside))) if len(outside) == len(inside)
                else len(outside) * (None, )
                for outside, inside in [(dom, arg_dom), (cod, arg_cod)])
        last = len(result.boxes) - 1
        outer, inner = (list(dom), list(cod)), (list(arg_dom), list(arg_cod))
        for j, box, pairs in [
                (0, top.box, [
                    (Node("box_dom", i=i, j=0, x=outer[0][i]),
                     Node("box_cod", i=k + 1, j=0, x=inner[0][k]))
                    for i, k in enumerate(arg_wire_map[0]) if k is not None]),
                (last, bot.box, [
                    (Node("box_dom", i=k + 1, j=last, x=inner[1][k]),
                     Node("box_cod", i=i, j=last, x=outer[1][i]))
                    for i, k in enumerate(arg_wire_map[1]) if k is not None])]:
            node = Node("box", j=j, box=box)
            result.graph.add_edges_from(pairs)
            result.graph.remove_edges_from(
                [(x, node) for x, _ in pairs] + [(node, y) for _, y in pairs])
        return result

    def slot(self, colour, **params):
        """
        Wrap the drawing in a square slot filled with a background ``colour``,
        so that several terms can be tiled on the same background.

        This is shared by :meth:`frame`, for its arguments, and by
        :meth:`add`, for the terms of an :class:`Equation` between
        differently-coloured diagrams.

        Parameters:
            colour : The :class:`monoidal.Colour` of the slot's background,
                or ``None`` for the page.
            params : Passed to :meth:`bubble`, e.g. ``height`` or ``width``.
        """
        from discopy.monoidal import Ty
        frame_type = Ty.id(colour)
        return self.bubble(
            frame_type, frame_type,
            draw_as_square=True, frame_sides=True, **params)

    def frame(self, *others: Diagram,
              dom=None, cod=None, name=None, draw_vertically=False,
              frame_colour=None, min_width=0) -> Diagram:
        """
        Draw a frame around ``self`` and ``others``, side by side or one on
        top of the other when ``draw_vertically``, at least ``min_width``
        wide, e.g. to leave room for a label drawn in one of its corners.

        >>> from discopy.monoidal import *
        >>> X, Y = map(Ty, "XY")
        >>> f, g, h = Box("f", X, Y ** 3), Box("g", Y, Y @ Y), Box("h", X, Y)
        >>> f.bubble(dom=X @ X, cod=Y @ Y, name="b", draw_as_frame=True
        ...     ).draw(doctest="docs/_static/drawing/single-frame.svg")

        .. image:: /_static/drawing/single-frame.svg
            :align: center

        >>> Bubble(f, g, h >> h[::-1], dom=X, cod=Y @ Y
        ...     ).draw(doctest="docs/_static/drawing/horizontal-frame.svg")

        .. image:: /_static/drawing/horizontal-frame.svg
            :align: center

        >>> Bubble(f, g, h, dom=X, cod=Y @ Y, draw_vertically=True
        ...     ).draw(doctest="docs/_static/drawing/vertical-frame.svg")

        .. image:: /_static/drawing/vertical-frame.svg
            :align: center
        """
        from discopy.monoidal import Colour
        frame_colour = frame_colour or \
            BOX_DRAWING_ATTRIBUTES["frame_colour"](self)
        colour = Colour(frame_colour)
        args = (self, ) + others
        method = "then" if draw_vertically else "tensor"
        params = dict(
                width=max([arg.width for arg in args] + [0]) + 1
            ) if draw_vertically else dict(
                height=max([arg.height for arg in args] + [0]))
        slots = tuple(arg.slot(colour, **params) for arg in args)
        inside = getattr(slots[0], method)(*slots[1:])
        result = inside.bubble(
            dom, cod, name, draw_as_square=True, frame_sides=True)
        if result.width < min_width:
            result = inside.bubble(dom, cod, name, width=min_width,
                                   draw_as_square=True, frame_sides=True)
        result.reposition_box_dom()
        result.reposition_box_cod()
        return result

    @staticmethod
    def zero(dom, cod):
        from discopy.monoidal import Box
        result = Box(
            "zero", dom.to_drawing(), cod.to_drawing()).to_drawing()
        result.zero_drawing = True
        return result

    def add(self, other: Diagram, symbol="+", space=1):
        """ Concatenate two drawings with a symbol in between. """
        from discopy.monoidal import Box, Ty
        if getattr(self, "zero_drawing", False):
            return other
        if getattr(other, "zero_drawing", False):
            return self
        height = max(self.height, other.height)
        self = self.stretch(height - self.height)
        other = other.stretch(height - other.height)
        scalar = Box(
            symbol, Ty(), Ty(), draw_as_spider=True, color=TRANSPARENT
        ).to_drawing()
        if self.cod.cod is not None or other.dom.dom is not None:
            # The boundary colours are painted, e.g. an Equation between
            # terms of different colours: give each term its own uncoloured
            # slot, as for Diagram.frame.
            self, other = (
                term.slot(None, height=height)
                for term in (self, other))
        result = self @ scalar @ other
        result.make_space(space - 1, self.width + 1)  # Right of the scalar.
        result.make_space(space - 1, self.width)  # Left of the scalar.
        return result

    __add__ = add

    def to_drawing(self):
        return self
