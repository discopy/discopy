"""
The drawings that animate the rewrite steps of :mod:`~discopy.monoidal`.

Summary
-------

.. autosummary::
    :template: function.rst
    :nosignatures:
    :toctree:

    interchanging
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from discopy.drawing import string

if TYPE_CHECKING:
    from discopy.monoidal import Interchanging


def interchanging(step: Interchanging, t: float) -> string.Diagram:
    """
    The frame ``t`` of the way through an
    :class:`~discopy.monoidal.Interchanging`: the two boxes, or blocks of
    layers, move apart, swap their rows and move back, ``top`` on its side,
    each block as one box, see
    :meth:`~discopy.drawing.string.Diagram.interpolate`.

    Parameters:
        step : The step to draw.
        t : The fraction of the way, from ``0`` to ``1``.

    Example
    -------
    >>> from discopy.monoidal import Box, Interchanging, Ty
    >>> X = Ty("X")
    >>> f, g = Box("f", X, X), Box("g", X, X)
    >>> step = Interchanging(f >> f, g, left=True)
    >>> assert interchanging(step, 0) == step.dom.to_drawing()
    >>> assert interchanging(step, 1) == step.cod.to_drawing()
    """
    blocks = (len(step.top.to_drawing().boxes),
              len(step.bottom.to_drawing().boxes))
    return step.dom.to_drawing().interpolate(
        step.cod.to_drawing(), t, left=step.left, blocks=blocks)
