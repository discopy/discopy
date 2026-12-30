"""
The drawings that animate the rewrite steps of :mod:`~discopy.rigid`.

Summary
-------

.. autosummary::
    :template: function.rst
    :nosignatures:
    :toctree:

    snaking
"""

from __future__ import annotations

import copy

from typing import TYPE_CHECKING

from networkx import node_connected_component

from discopy.utils import Node, Point
from discopy.drawing import string
from discopy.drawing.string import between

if TYPE_CHECKING:
    from discopy.rigid import Snaking


def snaking(step: Snaking, t: float) -> string.Diagram:
    """
    The frame ``t`` of the way through a :class:`~discopy.rigid.Snaking`:
    the wire bends into a snake. In the dagger, each node moves in a
    straight line to the bottom of its wire, and the height to zero, that
    of a wire composed with other drawings, see
    :meth:`~discopy.drawing.string.Diagram.then`, so that the drawing around
    the snake closes up without a jump at ``t = 1``, where it is the drawing of
    the wire. The caps stay above the cups throughout. The cups and caps
    are ``placed``, so that :meth:`~discopy.drawing.string.Diagram.then` moves
    none of their ports and the two ends of the wire meet in any context,
    see :meth:`~discopy.drawing.string.Diagram.strand_end`.

    Parameters:
        step : The step to draw.
        t : The fraction of the way, from ``0`` to ``1``.

    Example
    -------
    >>> from discopy.rigid import Id, Ty, Snaking
    >>> X = Ty("X")
    >>> step = Snaking(X)
    >>> assert snaking(step, 0) == Id(X).to_drawing()
    >>> assert snaking(step, 1) == step.cod.to_drawing()
    >>> middle = snaking(step, .5)
    >>> sorted(p.x for node, p in middle.positions.items()
    ...        if node.kind in ("dom", "cod"))
    [0.375, 1.375]
    >>> middle.height
    1.0
    """
    if not step.is_dagger:
        return snaking(step.dagger(), 1 - t)
    snake, wire = step.dom.to_drawing(), step.cod.to_drawing()
    if t == 1:
        return wire
    strands = snake.graph.to_undirected()
    target = {}
    for node in snake.nodes:
        if node.kind == "dom":
            x = wire.positions[node].x
            for other in node_connected_component(strands, node):
                target[other] = Point(x, 0)
    result = snake.relabel_nodes(positions={
        node: between(p, target[node], t)
        for node, p in snake.positions.items()}).resized(snake, wire, t)
    result.height = (1 - t) * snake.height
    placed = {node: Node("box", j=node.j, box=copy.copy(node.box))
              for node in result.box_nodes}
    for node in placed.values():
        node.box.placed = True
    result = result.relabel_nodes(placed)
    result.boxes = tuple(node.box for node in result.box_nodes)
    return result
