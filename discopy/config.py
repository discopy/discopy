# -*- coding: utf-8 -*-

"""
DisCoPy configuration, i.e. module-level settings.

Only ``OVERRIDE_DOCTEST_IMAGES``, ``MAX_EINSUM_INDICES`` and ``BRAID_TILT``
are always read at call time. ``DEFAULT_BACKEND``, ``TRANSPARENT``,
``RIBBON_FOLD_DEPTH`` and ``DUAL_RAIL_TWIST_TILT``, some uses of
``NUMPY_THRESHOLD`` and
``DRAWING_DEFAULT``, and the dicts, are bound when the modules that use them
are imported: mutate the dicts in place
rather than rebinding them, and change the backend with
:func:`~discopy.matrix.set_backend`.

* ``DEFAULT_BACKEND``: the array backend of :class:`~discopy.matrix.Matrix`
  and :class:`~discopy.tensor.Tensor`.
* ``OVERRIDE_DOCTEST_IMAGES``: when ``True``, ``draw(doctest=...)``
  overwrites the baseline image instead of comparing against it.
* ``NUMPY_THRESHOLD``: the number of array entries printed before a ``repr``
  elides.
* ``MAX_EINSUM_INDICES``: the number of indices one ``einsum`` call in
  :mod:`~discopy.tensor` can take.
* ``BOX_DRAWING_ATTRIBUTES``, ``WIRE_DRAWING_ATTRIBUTES`` and
  ``COLOUR_DRAWING_ATTRIBUTES``: the default drawing attributes of each box,
  wire and coloured region.
* ``WIRE_DRAWING_FLAGS``: the drawing flags a wire may carry, unset by
  default.
* ``DRAWING_DEFAULT``: the default parameters of ``draw``.
* ``BRAID_TILT``: the maximum turn in radians of a sliding diagram, halved
  if it contains a braid, see :meth:`~discopy.braided.BraidSliding.frame`.
* ``TRANSPARENT``, ``COLORS``, ``SHAPES``, ``RIBBON_FOLD_DEPTH`` and
  ``DUAL_RAIL_TWIST_TILT``: the colours, shapes, ribbon folds and twists of
  drawings, with ``darken`` for the back of a twisting ribbon.
"""

from math import pi
from typing import Any, Callable

from discopy.utils import latex_name, text_width

DEFAULT_BACKEND = "numpy"
OVERRIDE_DOCTEST_IMAGES = False
NUMPY_THRESHOLD = 16
MAX_EINSUM_INDICES = 52
IGNORE_WARNINGS = [
    "No GPU/TPU found, falling back to CPU.",
    "Casting complex values to real discards the imaginary part"]


#: Mapping from attribute to function from box to default value.
BOX_DRAWING_ATTRIBUTES: dict[str, Callable[[Any], Any]] = {
    "height": lambda _: 1,
    "is_conjugate": lambda _: False,
    "is_transpose": lambda _: False,
    "bubble_opening": lambda _: False,
    "bubble_closing": lambda _: False,
    "frame_boundary": lambda _: False,
    # Whether the drawing a box is in already puts its outputs where they
    # go, e.g. a frame of a rewrite, so that composing it moves none.
    "placed": lambda _: False,
    "frame_colour": lambda _: "lightgrey",
    # The colour of the closed line of a bubble, that of its class unless
    # given, e.g. a least or a greatest loop of discopy.peirce.temporal.
    "bubble_colour": lambda box: getattr(type(box), "bubble_colour", "black"),
    # For the wires coming in and out of a bubble, the index of the wire of
    # its arg each one goes straight through as, or None, e.g. the agent of
    # a modality of discopy.peirce.gamma. None draws a bubble with as many
    # wires inside as outside with all of them going straight.
    "arg_wire_map": lambda box: getattr(
        box, "default_wire_map", lambda: None)(),
    # Whether a reflection of the drawing, not the dagger of the diagram,
    # mirrors the drawings nested in a box.
    "draw_as_permutation": lambda _: False,
    "permutation_indices": lambda _: None,  # Used for drawing permutations.
    "draw_as_braid": lambda _: False,
    "draw_as_cup": lambda _: False,
    "draw_as_cap": lambda _: False,
    "draw_as_dual_rail_braid": lambda _: False,
    "draw_as_dual_rail_twist": lambda _: False,
    "draw_as_dual_rail_cup": lambda _: False,
    "draw_as_dual_rail_cap": lambda _: False,
    # A crossing other than the symmetry, e.g. the crossing x of the ZW
    # calculus, drawn as the wires of a swap with a circle where they meet.
    "draw_as_crossing": lambda _: False,
    "draw_as_wires": lambda box: any(getattr(box, a) for a in [
        "bubble_opening", "bubble_closing", "draw_as_braid",
        "draw_as_cup", "draw_as_cap", "draw_as_crossing"]),
    # A box whose wires cross over each other, drawn as its own smooth curves.
    "is_crossing": lambda box: box.draw_as_permutation
    or box.draw_as_braid or (
        box.draw_as_wires and len(box.dom) == 2 == len(box.cod)
        and not box.bubble_opening and not box.bubble_closing),
    "draw_as_spider": lambda _: False,
    "draw_as_brakets": lambda _: False,
    "draw_as_discards": lambda _: False,
    "draw_as_measures": lambda _: False,
    # A wait, drawn as a small loop on its wire.
    "draw_as_loop": lambda _: False,
    "draw_as_controlled": lambda _: False,
    "controlled": lambda _: None,  # Used for drawing controlled gates.
    "distance": lambda _: None,  # Used for drawing controlled gates.
    "_digits": lambda _: None,  # Used for drawing brakets.
    # "circle" for a spider, "triangle" for a box drawn as a triangle.
    "shape": lambda box:
        "circle" if getattr(box, "draw_as_spider", False) else None,
    "color": lambda box:
        "black" if getattr(box, "draw_as_spider", False) else "white",
    "drawing_name": lambda box: box.name,
    # The label as LaTeX, see :meth:`~discopy.monoidal.Box.to_latex`.
    "latex": lambda box: latex_name(getattr(box, "drawing_name", box.name)),
    # Framed drawings drawn left to right inside the box, one after the
    # other, right of its label.
    "nested": lambda _: None,
    # For the top and bottom edges of a frame, the corner cut off as for a
    # box, see Backend.draw_box, and the label drawn in the corner opposite.
    "frame_corner": lambda _: None,
    "frame_name": lambda _: None,
    "no_label": lambda box: any([
        box.draw_as_wires, box.draw_as_spider, box.draw_as_brakets,
        box.draw_as_controlled, box.draw_as_discards, box.draw_as_measures,
        box.draw_as_dual_rail_braid, box.draw_as_dual_rail_twist,
        box.draw_as_dual_rail_cup, box.draw_as_dual_rail_cap,
        box.draw_as_loop]),
    "min_width": lambda box:
        0 if box.no_label else text_width(
            drawing.math_label(box.to_latex())),
    "tikzstyle_name": lambda box: (
        box.name if box.name.isidentifier() else "symbol")
}


WIRE_DRAWING_ATTRIBUTES = {
    "right_margin": lambda ob: text_width(drawing.wire_label(ob, "latex")),
}

#: The drawing flags a wire may carry besides its
#: ``WIRE_DRAWING_ATTRIBUTES`` and ``COLOUR_DRAWING_ATTRIBUTES``, all unset by
#: default, see :meth:`monoidal.Ty.to_drawing` and
#: ``Backend.draw_wire_label``.
WIRE_DRAWING_FLAGS = (
    "frame_boundary", "always_draw_label", "skip_label", "reposition_label",
    "bubble_colour")

#: Mapping from attribute to function from object to default value, for the
#: coloured region on either side of a wire: ``min_right_margin`` adds extra
#: space to the right of a wire, e.g. to make room for a long label, while
#: ``ribbon`` is the region to the right of a wire whenever it carries a
#: ``width``, i.e. the inside of a :class:`~discopy.balanced.Ribbon` whose
#: two rails are ``width`` apart, see :meth:`monoidal.Ty.wire_offsets`.
COLOUR_DRAWING_ATTRIBUTES = {
    "min_right_margin": lambda _: 0,
    "ribbon": lambda ob:
        ob.cod if hasattr(getattr(ob, "cod", None), "width") else None,
}

#: Default drawing parameters. In Matplotlib, ``fontsize`` is the size of the
#: labels of boxes and wires, and ``fontsize_spiders`` the size of the labels
#: of spiders, e.g. the symbol of an :class:`~discopy.monoidal.Equation`,
#: which do not follow the ``fontsize`` given to ``draw``.
DRAWING_DEFAULT: dict[str, Any] = {
    # How labels are typeset: "latex" as LaTeX mathematics, by matplotlib's
    # mathtext, which needs no TeX, "usetex" by TeX itself, or "text" as the
    # plain strings of the boxes and wires, see drawing.wire_label.
    "labels": "latex",
    "fontsize": 10,
    "fontsize_spiders": 12,
    "margins": (0, 0),
    "textpad": (2**-4, 2**-4),
    # The least distance between two wires of a box, and between a wire and
    # the side of its box.
    "wire_gap": .5,
    "box_margin": .25,
    # The margin between the drawings nested in a box, see draw_nested.
    "nested_margin": .25,
    "facecolor": "white",
    "edgecolor": "black",
    "use_tikzstyles": False,
    "braid_shadow": (.3, .1),
    # Fixed hash salt so that SVG element ids are deterministic, see
    # https://matplotlib.org/stable/users/explain/customizing.html
    "svg_hashsalt": "discopy",
    # Legend width in inches is legend_base_width + legend_char_width
    # times the length of the longest label.
    "legend_base_width": 0.5,
    "legend_char_width": 0.085,
    # Gap in inches between the diagram and the legend.
    "legend_margin": 0.4,
    "ribbon_width": 0.25,
    # The band above a drawing that holds its caption, in units of the
    # drawing, and the font size of the caption, see drawing.to_gif.
    "caption_space": 1,
    "fontsize_caption": 14,
    "plt_tol": 20,
    "svg_tol": 1,
}

#: Both matplotlib and TikZ spell transparency this way.
TRANSPARENT = "none"

#: Mapping from tikz colors to hexcodes.
COLORS = {
    "white": "#ffffff",
    "red": "#e8a5a5",
    "green": "#d8f8d8",
    "blue": "#776ff3",
    "yellow": "#f7f700",
    "gray": "#cccccc",
    "black": "#000000",
}


def darken(hexcode, factor=0.6):
    """ A darker shade of a hexcode, keeping ``factor`` of each RGB channel
    and the alpha channel, if any.

    Used to fill the back of a twisting ribbon with a darker shade of the
    colour filling its front, see
    :meth:`~discopy.drawing.backend.Backend.draw_dual_rail_twist`.
    """
    return "#" + "".join(f"{round(int(hexcode[i:i + 2], 16) * factor):02x}"
                         for i in (1, 3, 5)) + hexcode[7:]


# A key ``f"dark_{name}"`` for every named colour, mapping to a darker shade
# of its hexcode, see :func:`darken`.
COLORS.update({f"dark_{name}": darken(hexcode)
               for name, hexcode in COLORS.items()})

#: The maximum depth of a ribbon cup or cap fold in the dual rail drawing. It
#: caps the depth of the fold's half circle, so that a wide cup flattens into
#: an ellipse rather than a deep semicircle and the drawing stays compact.
RIBBON_FOLD_DEPTH = 1.0

BRAID_TILT = pi / 6

#: How far, as a fraction of half the height of the box, the nearest and
#: furthest ribbons of a twist of several turn edge on above and below the
#: others, the band being seen from slightly above, so that the ribbons cross
#: where both have a width, see
#: :meth:`~discopy.drawing.backend.Backend.draw_dual_rail_twist`.
DUAL_RAIL_TWIST_TILT = .25

#: The shapes of an evaluation and of the triangle of a currying, its dagger:
#: right-angled triangles with their right angle on the side of the function
#: type, the wires through their tip under or over it, see
#: :meth:`~discopy.drawing.backend.Backend.wedge_corners`.
WEDGES = ("evaluation_left", "evaluation_right",
          "currying_left", "currying_right")

#: Mapping from tikz shapes to matplotlib shapes.
SHAPES = {
    "rectangle": "s",
    "triangle_up": "^",
    "triangle_down": "v",
    "circle": "o",
    "plus": "+",
}

# The defaults above draw labels with discopy.drawing, whose modules import
# this one, so it is imported last and read only when a default is computed.
# pylint: disable-next=wrong-import-position
from discopy import drawing  # noqa: E402
