"""
Polygon layout: a closed planar diagram drawn with every side of length one
and every bounded region a regular polygon.

.. warning::

    Work in progress: the interface may change without deprecation.

A closed diagram in a pivotal category is a plane graph, read by
:class:`~discopy.drawing.optimiser.PlanarMap`: a vertex for each box, an edge
for each wire, cups and caps being turning points of wires, and the cyclic
order of the ports of each box fixed. A box with a single wire, i.e. a state
or an effect, is a leaf: neither it nor its wire is drawn, and leaves are
removed until none is left, so a box leading only to leaves is not drawn
either.

The ports of each box are in clockwise order, so the bounded regions go
round anticlockwise and the outside clockwise. When every bounded region is a
cycle of boxes and they are glued along wires into a tree, each region is
drawn as the regular polygon on its boxes with sides of length one, from the
region it shares a wire with, the outside being the region left over. A
region of two boxes is drawn as a single segment. A box with two wires and a
bounded region on either side, such as the wobble of an RNA pair, is no
corner: its two angles would add up to a full turn, which no two regular
polygons do, so it is drawn along a side, which keeps length one. The angles
then tell the regions apart: a square has right angles, a pentagon angles of
108 degrees. Each bounded region is coloured by the number of boxes around
it, so two regions with as many boxes have the same colour, and the outside
is transparent unless it is given a colour.

Regular polygons leave no freedom: a long branch can run into its neighbour.
The layout then raises rather than draw two wires on top of each other.

Summary
-------

.. autosummary::
    :template: class.rst
    :nosignatures:
    :toctree:

    Polygons

.. autosummary::
    :template: function.rst
    :nosignatures:
    :toctree:

    to_polygons

Example
-------

An RNA hairpin is a strand of bases, a box each, with a cup for each pair of
bases. Its two ends are joined by the trace, which closes the outside of the
strand into a region too.

>>> from discopy.pivotal import Ty, Box, Cup
>>> X, Y = Ty("X"), Ty("Y")
>>> f, g, u = Box("f", X, X @ Y), Box("g", X, X @ Y.r), Box("u", X, X)
>>> strand = (u >> f >> f @ Y >> u @ Y @ Y >> u @ Y @ Y >> u @ Y @ Y
...           >> g @ Y @ Y >> X @ Cup(Y.r, Y) @ Y
...           >> g @ Y >> X @ Cup(Y.r, Y) >> u)
>>> hairpin = to_polygons(strand.trace())
>>> sorted(len(set(face)) for face in hairpin.faces)
[4, 4, 5, 9]
>>> hairpin.draw(doctest="docs/_static/drawing/polygon-hairpin.svg")

.. image:: /_static/drawing/polygon-hairpin.svg
    :align: center

The square of the stacked pair and the square closed by the trace have the
same colour, the pentagon of the loop another, and the outside, around which
are all nine boxes, is left transparent.

Six hairpins of twelve bases each, side by side on one strand, close the
outside into a polygon of twelve sides, with a polygon of twelve sides on
every other side of it. Neighbouring hairpins then run into each other:

>>> loop = f >> u @ Y >> u @ Y >> u @ Y >> u @ Y >> u @ Y >> u @ Y\\
...     >> u @ Y >> u @ Y >> u @ Y >> u @ Y >> g @ Y >> X @ Cup(Y.r, Y)
>>> to_polygons((loop >> loop >> loop >> loop >> loop >> loop).trace())
Traceback (most recent call last):
...
ValueError: A polygon layout of this diagram has overlapping wires.
"""

from __future__ import annotations

from math import atan2, cos, pi, sin
from typing import NamedTuple

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch, Polygon

from discopy import messages
from discopy.drawing import backend
from discopy.drawing.optimiser import PlanarMap

Port = tuple[int, int]
""" A wire and the end it leaves from, ``0`` or ``1``. """


class Polygons(NamedTuple):
    """
    The polygon layout of a closed planar diagram.

    Parameters:
        labels : The name of the box at each vertex.
        positions : The position of each vertex.
        edges : The two vertices of each wire that is drawn.
        faces : The vertices around each region, in order, the outside
            first, the others each a regular polygon.

    Example
    -------
    >>> from discopy.pivotal import Ty, Box, Cup
    >>> X, Y = Ty("X"), Ty("Y")
    >>> f, g, u = Box("f", X, X @ Y), Box("g", X, X @ Y.r), Box("u", X, X)
    >>> square = (f >> u @ Y >> u @ Y >> g @ Y >> X @ Cup(Y.r, Y)).trace()
    >>> polygons = to_polygons(square)
    >>> polygons.labels, polygons.positions.round(2).tolist()
    (('f', 'u', 'u', 'g'), [[1.0, 0.0], [0.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    """
    labels: tuple[str, ...]
    positions: np.ndarray
    edges: tuple[tuple[int, ...], ...]
    faces: tuple[tuple[int, ...], ...]

    def draw(self, path=None, doctest=None, show=True, figsize=None,
             fontsize=8, outside="none"):
        """
        Draw the layout with Matplotlib, each bounded region filled with the
        colour of the number of boxes around it.

        Parameters:
            path : Where to save the drawing.
            doctest : The baseline to compare the drawing with.
            show : Whether to show the drawing.
            figsize : The size of the figure, by default half an inch for
                each unit of length.
            fontsize : The size of the labels of the boxes.
            outside : The colour of the outside, transparent by default.
        """
        path, compare = backend.doctest_or_path(path, doctest)
        inside = self.faces[1:]
        sizes = sorted({len(set(face)) for face in inside})
        palette = plt.get_cmap("Set3").colors
        colour = {n: palette[k % len(palette)] for k, n in enumerate(sizes)}
        low = self.positions.min(axis=0) - 1
        high = self.positions.max(axis=0) + 1
        width, height = high - low
        fig, axis = plt.subplots(
            figsize=figsize or (width / 2 + 2, height / 2))
        fig.subplots_adjust(left=0, right=width / (width + 4), bottom=0, top=1)
        axis.add_patch(Polygon(
            [low, (high[0], low[1]), high, (low[0], high[1])],
            facecolor=outside, edgecolor="none"))
        for face in inside:
            axis.add_patch(Polygon(self.positions[list(face)],
                                   facecolor=colour[len(face)],
                                   edgecolor="none"))
        for edge in self.edges:
            axis.plot(*self.positions[list(edge)].T,
                      color="black", linewidth=1.5, zorder=2)
        axis.scatter(*self.positions.T, s=24 * fontsize, color="white",
                     edgecolor="black", linewidth=.8, zorder=3)
        for label, (x, y) in zip(self.labels, self.positions):
            axis.text(x, y, label, ha="center", va="center",
                      fontsize=fontsize, zorder=4)
        axis.legend(handles=[Patch(color=colour[n], label=f"{n} boxes")
                             for n in sizes],
                    loc="upper left", bbox_to_anchor=(1, 1), frameon=False)
        axis.set_xlim(low[0], high[0])
        axis.set_ylim(low[1], high[1])
        axis.set_aspect("equal")
        axis.set_axis_off()
        if path is not None:
            backend.savefig(path, compare=compare)
        if show:
            plt.show()
        plt.close(fig)


def plane_graph(diagram) -> tuple:
    """
    The plane graph of a closed diagram, its leaves removed: the name of the
    box at each vertex, the two vertices at the ends of each wire and the
    ports out of each vertex, in clockwise order.

    Example
    -------
    >>> from discopy.pivotal import Ty, Box, Cup
    >>> X, Y = Ty("X"), Ty("Y")
    >>> f, g, u = Box("f", X, X @ Y), Box("g", X, X @ Y.r), Box("u", X, X)
    >>> square = (f >> u @ Y >> u @ Y >> g @ Y >> X @ Cup(Y.r, Y)).trace()
    >>> labels, ends, rotation = plane_graph(square)
    >>> labels, ends
    (('f', 'u', 'u', 'g'), ((0, 1), (1, 2), (2, 3), (3, 0), (0, 3)))
    """
    if diagram.dom or diagram.cod:
        raise NotImplementedError(messages.POLYGON_OPEN)
    drawing = diagram.to_drawing()
    planar = PlanarMap.from_drawing(drawing)
    vertices = list(range(len(planar.boxes)))
    while True:
        degree = [0] * len(planar.boxes)
        for wire in planar.wires:
            ends = [planar.ports[end][0] for end in (wire[0], wire[-1])]
            if all(box in vertices for box in ends):
                for box in ends:
                    degree[box] += 1
        if all(degree[k] > 1 for k in vertices):
            break
        vertices = [k for k in vertices if degree[k] > 1]
    index = {k: v for v, k in enumerate(vertices)}
    wires = [(wire[0], wire[-1]) for wire in planar.wires
             if all(planar.ports[end][0] in index
                    for end in (wire[0], wire[-1]))]
    rotation: dict[int, list] = {v: [] for v in range(len(vertices))}
    for w, wire in enumerate(wires):
        for e, end in enumerate(wire):
            box, (dx, dy), _ = planar.ports[end]
            rotation[index[box]].append((-atan2(dy, dx), w, e))
    return (
        tuple(drawing.boxes[planar.boxes[k]].name for k in vertices),
        tuple(tuple(index[planar.ports[end][0]] for end in wire)
              for wire in wires),
        {v: [(w, e) for _, w, e in sorted(ports)]
         for v, ports in rotation.items()})


def regions(rotation: dict) -> list[list[Port]]:
    """
    The regions of a plane graph, as the ports around each: with the
    ports out of each vertex in clockwise order, the bounded regions go
    round anticlockwise and the outside clockwise.

    Example
    -------
    >>> from discopy.pivotal import Ty, Box, Cup
    >>> X, Y = Ty("X"), Ty("Y")
    >>> f, g, u = Box("f", X, X @ Y), Box("g", X, X @ Y.r), Box("u", X, X)
    >>> square = (f >> u @ Y >> u @ Y >> g @ Y >> X @ Cup(Y.r, Y)).trace()
    >>> for face in regions(plane_graph(square)[2]):
    ...     print(face)
    [(0, 0), (1, 0), (2, 0), (4, 1)]
    [(0, 1), (3, 1), (2, 1), (1, 1)]
    [(3, 0), (4, 0)]
    """
    successor = {
        here: there for ports in rotation.values()
        for here, there in zip(ports, ports[1:] + ports[:1])}
    faces, seen = [], set()
    for start in sorted(successor):
        port, face = start, []
        while port not in seen:
            seen.add(port)
            face.append(port)
            port = successor[(port[0], 1 - port[1])]
        if face:
            faces.append(face)
    return faces


def outer_region(faces, ends, rotation) -> tuple[int, set[int]]:
    """
    The region left over, the one with the most ports such that all the
    others are cycles of boxes glued along wires into a tree, and the
    vertices that are no corners: those with two wires, each shared by two
    of the others.

    Example
    -------
    >>> from discopy.pivotal import Ty, Box, Cup
    >>> X, Y = Ty("X"), Ty("Y")
    >>> f, g, u = Box("f", X, X @ Y), Box("g", X, X @ Y.r), Box("u", X, X)
    >>> square = (f >> u @ Y >> u @ Y >> g @ Y >> X @ Cup(Y.r, Y)).trace()
    >>> _, ends, rotation = plane_graph(square)
    >>> outer_region(regions(rotation), ends, rotation)
    (0, set())
    """
    for outer in sorted(range(len(faces)), key=lambda i: -len(faces[i])):
        bounded = [face for i, face in enumerate(faces) if i != outer]
        of_port = {d: i for i, face in enumerate(bounded) for d in face}
        shared = {w for w, e in of_port if e == 0 and (w, 1) in of_port}
        inner = {v for v, ports in rotation.items() if len(ports) == 2
                 and all(w in shared for w, _ in ports)}
        corners = [[ends[w][e] for w, e in face if ends[w][e] not in inner]
                   for face in bounded]
        glued = {frozenset((of_port[(w, 0)], of_port[(w, 1)]))
                 for w in shared}
        reached, frontier = {0}, [0]
        while frontier:
            i = frontier.pop()
            for pair in glued:
                if i in pair and not pair <= reached:
                    j, = pair - {i}
                    reached.add(j)
                    frontier.append(j)
        if bounded and len(glued) == len(bounded) - 1 == len(reached) - 1\
                and all(1 < len(c) == len(set(c)) for c in corners):
            return outer, inner
    raise NotImplementedError(messages.POLYGON_TREE)


def sides(face: list[Port], ends, inner: set[int]) -> list[list[Port]]:
    """
    The sides of a region from its first port, split at its corners.

    Example
    -------
    >>> from discopy.pivotal import Ty, Box, Cup
    >>> X, Y = Ty("X"), Ty("Y")
    >>> f, g, u = Box("f", X, X @ Y), Box("g", X, X @ Y.r), Box("u", X, X)
    >>> square = (f >> u @ Y >> u @ Y >> g @ Y >> X @ Cup(Y.r, Y)).trace()
    >>> _, ends, rotation = plane_graph(square)
    >>> sides(regions(rotation)[2], ends, set())
    [[(3, 0)], [(4, 0)]]
    """
    result, side = [], []
    for w, e in face:
        side.append((w, e))
        if ends[w][1 - e] not in inner:
            result.append(side)
            side = []
    return result


def place(bounded, ends, inner: set[int], size: int) -> np.ndarray:
    """
    The position of each vertex: the region with the most ports is the
    regular polygon on the unit segment from the origin, and each other is
    the regular polygon on the other side of the side it shares with a
    region placed before it.

    Example
    -------
    >>> from discopy.pivotal import Ty, Box, Cup
    >>> X, Y = Ty("X"), Ty("Y")
    >>> f, g, u = Box("f", X, X @ Y), Box("g", X, X @ Y.r), Box("u", X, X)
    >>> square = (f >> u @ Y >> u @ Y >> g @ Y >> X @ Cup(Y.r, Y)).trace()
    >>> _, ends, rotation = plane_graph(square)
    >>> place(regions(rotation)[1:], ends, set(), 4).round(2).tolist()
    [[1.0, 0.0], [0.0, 0.0], [0.0, 1.0], [1.0, 1.0]]
    """
    of_port = {d: i for i, face in enumerate(bounded) for d in face}
    positions = np.zeros((size, 2))
    root = max(range(len(bounded)), key=lambda i: len(bounded[i]))
    start = next(port for port in bounded[root]
                 if ends[port[0]][port[1]] not in inner)
    queue, placed = [(start, (0., 0.), (1., 0.))], {root}
    while queue:
        start, tail, head = queue.pop()
        face = bounded[of_port[start]]
        k = face.index(start)
        polygon = sides(face[k:] + face[:k], ends, inner)
        turn = 2 * pi / len(polygon)
        point, step = np.array(tail), np.array(head) - np.array(tail)
        for side in polygon:
            for k, (w, e) in enumerate(side):
                positions[ends[w][e]] = point + k / len(side) * step
            twin = (side[-1][0], 1 - side[-1][1])
            if twin in of_port and of_port[twin] not in placed:
                placed.add(of_port[twin])
                queue.append((twin, tuple(point + step), tuple(point)))
            point = point + step
            step = np.array([cos(turn) * step[0] - sin(turn) * step[1],
                             sin(turn) * step[0] + cos(turn) * step[1]])
    return positions


def overlapping(positions: np.ndarray, edges, faces, tol=1e-6) -> bool:
    """
    Whether a layout draws two things on top of each other: two wires with no
    box in common that cross or touch, two wires from one box along the same
    ray, or a box inside a bounded region it is not around. Parallel wires
    between the same two boxes, a region of two boxes, are one segment.

    Parameters:
        positions : The position of each vertex.
        edges : The two vertices of each wire.
        faces : The vertices around each bounded region.
        tol : How close two wires may come.

    Example
    -------
    >>> square = np.array([[0., 0.], [1., 0.], [1., 1.], [0., 1.]])
    >>> overlapping(square, [(0, 1), (1, 2), (2, 3), (3, 0)], [(0, 1, 2, 3)])
    False
    >>> overlapping(square, [(0, 2), (1, 3)], [])
    True
    """
    segments = sorted({tuple(sorted(edge)) for edge in edges
                       if edge[0] != edge[1]})
    for i, (a, b) in enumerate(segments):
        for c, d in segments[i + 1:]:
            if {a, b} & {c, d}:
                shared, = {a, b} & {c, d}
                x, = {a, b} - {shared}
                y, = {c, d} - {shared}
                u = positions[x] - positions[shared]
                v = positions[y] - positions[shared]
                if abs(u[0] * v[1] - u[1] * v[0]) < tol and u @ v > 0:
                    return True
            elif distance(*positions[[a, b, c, d]]) < tol:
                return True
    for face in faces:
        corners = positions[list(face)]
        for v, point in enumerate(positions):
            if v not in face and inside(point, corners, tol):
                return True
    return False


def distance(p, q, r, s) -> float:
    """
    The distance between the segments from ``p`` to ``q`` and from ``r`` to
    ``s``.

    Example
    -------
    >>> origin, x, y = np.zeros(2), np.array([1., 0.]), np.array([0., 1.])
    >>> float(distance(origin, x, y, x + y))
    1.0
    """
    def side(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    if side(p, q, r) * side(p, q, s) < 0 and side(r, s, p) * side(r, s, q) < 0:
        return 0.

    def to_segment(x, a, b):
        length = (b - a) @ (b - a)
        t = np.clip((x - a) @ (b - a) / length, 0, 1) if length else 0
        return np.linalg.norm(x - a - t * (b - a))
    return min(to_segment(p, r, s), to_segment(q, r, s),
               to_segment(r, p, q), to_segment(s, p, q))


def inside(point, corners, tol=1e-6) -> bool:
    """
    Whether a point is strictly inside a polygon, by more than ``tol``.

    Example
    -------
    >>> square = np.array([[0., 0.], [1., 0.], [1., 1.], [0., 1.]])
    >>> inside(np.array([.5, .5]), square), inside(np.array([1., .5]), square)
    (True, False)
    """
    result, n = False, len(corners)
    for k in range(n):
        a, b = corners[k], corners[(k + 1) % n]
        if distance(point, point, a, b) < tol:
            return False
        if (a[1] > point[1]) != (b[1] > point[1]) and point[0] < (
                a[0] + (point[1] - a[1]) * (b[0] - a[0]) / (b[1] - a[1])):
            result = not result
    return result


def to_polygons(diagram) -> Polygons:
    """
    The polygon layout of a closed planar diagram.

    Parameters:
        diagram : The diagram to draw, with no input and no output.

    Raises:
        NotImplementedError : When the diagram is open, or its regions but
            one are not cycles of boxes glued along wires into a tree.
        ValueError : When two wires cross or touch, or a box falls inside a
            region it is not around.

    Example
    -------
    >>> from discopy.pivotal import Ty, Box, Cup
    >>> X, Y = Ty("X"), Ty("Y")
    >>> f, g, u = Box("f", X, X @ Y), Box("g", X, X @ Y.r), Box("u", X, X)
    >>> square = (f >> u @ Y >> u @ Y >> g @ Y >> X @ Cup(Y.r, Y)).trace()
    >>> to_polygons(square).faces
    ((0, 1, 2, 3), (1, 0, 3, 2), (3, 0))
    """
    labels, ends, rotation = plane_graph(diagram)
    faces = regions(rotation)
    outer, inner = outer_region(faces, ends, rotation)
    bounded = [face for i, face in enumerate(faces) if i != outer]
    positions = place(bounded, ends, inner, len(labels))
    vertices = tuple(tuple(ends[w][e] for w, e in face)
                     for face in [faces[outer]] + bounded)
    if overlapping(positions, ends, vertices[1:]):
        raise ValueError(messages.POLYGON_OVERLAP)
    return Polygons(labels, positions, ends, vertices)
