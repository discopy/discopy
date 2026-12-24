# -*- coding: utf-8 -*-

"""
`Rewrites <https://ncatlab.org/nlab/show/rewriting>`_, i.e. the `2-cells
<https://ncatlab.org/nlab/show/2-morphism>`_ between diagrams, composed from
steps.

A :class:`Rewrite` is parametrised by the class of its diagrams, as
:class:`~discopy.combinatorial.Map` is, and each level of the hierarchy has its
own,
e.g. ``monoidal.Rewrite = Rewrite[monoidal.Diagram]``, with the steps of its
axioms defined in its module.

The objects of the category :class:`Rewrite` are diagrams and its arrows are
sequences of :class:`Layer`, each a diagram with holes, its ``context``,
where every hole is filled by a :class:`Step`, a generating 2-cell, e.g. an
:class:`~discopy.monoidal.Interchanging` or a
:class:`~discopy.braided.BraidSliding` of a box through a braid. Each step
of a layer happens at once, so that a rewrite can rewrite in parallel.

Rewrites form a precategory :cite:p:`ForestMimram22`, see
:class:`~discopy.abc.Precategory`: they compose vertically
with ``>>``, as in :mod:`~discopy.cat`, and they are whiskered by diagrams
(:meth:`Rewrite.whisker`) and tensored (:meth:`Rewrite.tensor`), but they do
not satisfy the interchange law of a 2-category. Their equality is strict:
two rewrites are equal when their layers are, so the two orders in which two
steps can happen one after the other differ, as do both and doing them at
once. The axioms of the free monoidal 2-category, e.g. the naturality of the
interchanger, are not checked.

The construction iterates: the objects of ``Rewrite[Rewrite[Diagram]]`` are
rewrites and its arrows rewrites of rewrites, e.g. a 4-cell between the two
interchangers of two scalars, whose layers are rewrites with holes filled by
a :class:`Functor` of rewrites, see :meth:`Layer.fill`, and whiskered by
cells of every lower dimension. The equation of the cells of a precategory is
a cell one dimension up, an :class:`Equation`, which the laws of
:class:`~discopy.abc.Precategory` return.

Drawing a rewrite is a pseudofunctor into animations, see
:meth:`Rewrite.to_gif`: the frame of a layer at time ``t`` is the drawing of
its context with each hole drawn by the frame of its step at time ``t``, see
:meth:`Step.frame`. The last frame of a layer and the first of the next are
both drawings of the same diagram, laid out around different holes, so they
need not be equal: the animation plays the laxator from one to the other,
see :meth:`~discopy.drawing.string.Diagram.interpolate`.

Summary
-------

.. autosummary::
    :template: class.rst
    :nosignatures:
    :toctree:

    Rewrite
    Layer
    Step
    Substitution
    Equation
    Functor

.. admonition:: Functions

    .. autosummary::
        :template: function.rst
        :nosignatures:
        :toctree:

        termwise

Example
-------
Two interchangers take one scalar round the other: the side each one goes
is an argument of the step, since both interchangers of two scalars have the
same domain and codomain.

>>> from discopy.monoidal import Box, Interchanging, Ty
>>> s0, s1 = Box("s0", Ty(), Ty()), Box("s1", Ty(), Ty())
>>> loop = Interchanging(s0, s1, left=True) >> Interchanging(s1, s0, left=True)
>>> print(loop)
Interchanging(s0, s1, left=True) >> Interchanging(s1, s0, left=True)
>>> assert loop.dom == s0 >> s1 == loop.cod
>>> assert Interchanging(s0, s1).dom == Interchanging(s0, s1, left=True).dom
>>> _ = loop.to_gif(tween=12, timestep=60, loop=True,
...     doctest="docs/_static/rewrite/eckmann-hilton.gif")

.. image:: /_static/rewrite/eckmann-hilton.gif
    :align: center

The steps that normalise a diagram are a rewrite, and so is the way from one
diagram to another through their normal form:

>>> X = Ty("X")
>>> f, g, h = Box("f", X, X), Box("g", X @ X, X), Box("h", X, X @ X)
>>> source = f @ X @ X >> X @ g >> X @ h
>>> target = X @ g >> X @ h >> f @ X @ X
>>> rewrite = source.normalization() >> target.normalization().dagger()
>>> for layer in rewrite.inside: print(layer)
Interchanging(f, g, left=True) >> X @ h
X @ g >> Interchanging(f, h, left=True)
>>> _ = rewrite.to_gif(tween=8, timestep=80, loop=True,
...     doctest="docs/_static/rewrite/planar-isotopy.gif")

.. image:: /_static/rewrite/planar-isotopy.gif
    :align: center
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Hashable, Mapping
from copy import copy
from functools import cached_property, partial
from typing import TYPE_CHECKING

from discopy import abc, cat, messages, testable
from discopy.drawing import string, Node, Point, to_gif
from discopy.drawing.string import between
from discopy.testable import Serialisable, TestableGeneric
from discopy.utils import (
    AxiomError, NamedGeneric, assert_isinstance, classproperty, category)

if TYPE_CHECKING:
    import manim
    import sympy

    from discopy import monoidal
    from discopy.manim import Canvas, Movie


class Parallel[category](NamedGeneric):
    """
    The cells of a ``category`` in one hom, from and to its
    :meth:`boundary`, which the property matrix draws the objects of a law of
    rewrites from, see :meth:`Rewrite.typeparams`: a step goes between
    parallel cells only, and objects drawn each with its own boundary are
    seldom parallel.

    Called with no arguments, it is the identity cell on the boundary, the
    unit a cell of the category is whiskered by as the identity, see
    :meth:`~discopy.abc.Precategory.whisker_unit`.

    >>> from discopy.monoidal import Diagram, Ty
    >>> assert Parallel[Diagram].boundary() == Ty("x")
    >>> assert Parallel[Rewrite[Diagram]].boundary() == Diagram.id(Ty("x"))
    >>> assert Parallel[Diagram]() == Diagram.id(Ty("x"))
    """
    def __new__(cls):
        return cls.category.id(cls.boundary())

    @classmethod
    def boundary(cls):
        """ The object named ``x``, or the identity on the boundary of the
        cells one dimension down for a category of rewrites. """
        if issubclass(cls.category, Rewrite):
            return cls.category.ob.id(Parallel[cls.category.ob].boundary())
        return cls.category.ob("x")

    @classmethod
    def strategy(cls):
        """ The cells of the category from and to the :meth:`boundary`. """
        return cls.category.strategy(dom=cls.boundary(), cod=cls.boundary())


def above(cell, category: type) -> bool:
    """
    Whether a cell is of higher dimension than the cells of a ``category``,
    i.e. a rewrite of them, or of rewrites of them, and so on.

    Parameters:
        cell : Any cell, e.g. a type, a diagram or a rewrite.
        category : The category of the cells to compare with.

    >>> from discopy.monoidal import Box, Diagram, Interchanging, Ty
    >>> f = Box("f", Ty(), Ty())
    >>> step = Interchanging(f, f)
    >>> assert above(step, Diagram) and not above(f, Diagram)
    >>> assert above(Step("s", step, step), Diagram)
    >>> assert not above(step, type(step).ar)
    """
    ar = getattr(cell, "ar", None)
    while isinstance(ar, type) and issubclass(ar, Rewrite):
        ar = ar.category
        if ar is category:
            return True
    return False


class Layer[category](cat.Box, TestableGeneric):
    """
    A layer of a rewrite of diagrams of the ``category``, taken from the
    ``context`` when not given: a diagram in which each box with
    a :class:`Step` as ``data`` is a hole, the :attr:`Step.hole` of that
    step. Its domain is the context with each hole replaced by the domain of
    its step and its codomain the same with their codomains.

    Parameters:
        context : The diagram with holes, or for a rewrite of rewrites the
            rewrite with holes, its steps with a step as ``data``, see
            :meth:`holes`.

    Example
    -------
    >>> from discopy.monoidal import Box, Diagram, Interchanging, Ty
    >>> X = Ty("X")
    >>> f, g = Box("f", X, X), Box("g", X, X)
    >>> step = Interchanging(f, g)
    >>> layer = Layer(f @ X >> step.hole)
    >>> assert type(layer) is Layer[Diagram]
    >>> print(layer, "|", layer.dom, "|", layer.cod)
    f @ X >> Interchanging(f, g) | f @ X >> X @ f >> g @ X \
| f @ X >> g @ X >> X @ f
    >>> assert layer.steps == (step, )
    """
    ob = classproperty(lambda cls: cls.category)
    serialised_attrs = ("context", )

    def __new__(cls, context: monoidal.Diagram | Rewrite):
        return object.__new__(
            cls if cls.category is not None else cls[context.ar])

    @classmethod
    def checked_params(cls) -> tuple:
        """ None, a layer is checked with its rewrites, see
        :meth:`Rewrite.checked_params`. """
        return ()

    def __init__(self, context: monoidal.Diagram | Rewrite):
        self.context = context
        dom = self.fill(lambda step: step.dom)
        cod = self.fill(lambda step: step.cod)
        cat.Box.__init__(  # its objects are diagrams, not cat.Ob
            self, str(context), dom, cod)  # ty: ignore[invalid-argument-type]

    @property
    def steps(self) -> tuple[Step, ...]:
        """
        The steps of the holes, in the order of the boxes, those inside the
        args of a box in the order of its args, e.g. a hole inside a bubble.

        >>> from discopy.monoidal import Box, Interchanging, Ty
        >>> X = Ty("X")
        >>> f, g = Box("f", X, X), Box("g", X, X)
        >>> step = Interchanging(f, g)
        >>> layer = Layer(step.hole.bubble() >> f @ X)
        >>> assert layer.steps == (step, )
        >>> assert layer.dom == step.dom.bubble() >> f @ X
        """
        return tuple(self.holes(self.context))

    def atoms(self) -> list:
        """
        The atoms of a layer: those of its steps and of its boundary, not the
        layer itself, whose name is the string of its context.

        >>> from discopy.monoidal import Box, Ty
        >>> X = Ty("X")
        >>> f, g = Box("f", X, X), Box("g", X, X)
        >>> step = Step("s", f, g)
        >>> assert step in Layer(step.hole @ X).atoms()
        """
        return [atom for step in self.steps for atom in step.atoms()]\
            + self.dom.atoms() + self.cod.atoms()

    @property
    def free_symbols(self) -> "set[sympy.Symbol]":
        """
        The free symbols of the context and of the steps in its holes.

        >>> from sympy.abc import phi  # doctest: +EXTRA
        >>> from discopy.monoidal import Box, Interchanging, Ty
        >>> X = Ty("X")
        >>> f, g = Box("f", X, X, data=phi), Box("g", X, X)
        >>> assert (Interchanging(f, g) @ X).free_symbols == {phi}
        """
        return self.dom.free_symbols.union(self.cod.free_symbols, *(
            step.free_symbols for step in self.steps))

    def subs(self, *args) -> "Layer":
        """
        The layer with a substitution in its context and in the steps of its
        holes.

        >>> from sympy.abc import phi  # doctest: +EXTRA
        >>> from discopy.monoidal import Box, Interchanging, Ty
        >>> X = Ty("X")
        >>> f, g = Box("f", X, X, data=phi), Box("g", X, X)
        >>> step = Interchanging(f, g)
        >>> assert (step @ X).subs(phi, 1) == step.subs(phi, 1) @ X
        """
        return self._map(lambda arrow: arrow.subs(*args))

    def lambdify(self, *symbols: "sympy.Symbol", **kwargs) -> Callable:
        """
        The function from values of the ``symbols`` to the layer substituted
        with them, as :meth:`subs` substitutes.

        >>> from sympy.abc import phi  # doctest: +EXTRA
        >>> from discopy.monoidal import Box, Interchanging, Ty
        >>> X = Ty("X")
        >>> f, g = Box("f", X, X, data=phi), Box("g", X, X)
        >>> step = Interchanging(f, g)
        >>> assert (step @ X).lambdify(phi)(1) == step.subs(phi, 1) @ X
        """
        return lambda *xs: self._map(
            lambda arrow: arrow.lambdify(*symbols, **kwargs)(*xs))

    def _map(self, method: Callable) -> "Layer":
        """ The layer with ``method`` applied to its boxes and its steps. """
        if isinstance(self.context, Rewrite):
            return type(self)(method(self.context))
        return type(self)(self.fill_holes(
            self.context, lambda step: method(step).hole, method))

    @staticmethod
    def holes(diagram: monoidal.Diagram | Rewrite):
        """
        The steps of the holes of a diagram, inside the args of its boxes too,
        or of a rewrite: those of its steps with a :class:`Step` as ``data``,
        each the :attr:`Step.hole` of a step one dimension up.

        Parameters:
            diagram : The diagram or the rewrite with holes.

        >>> from discopy.monoidal import Box, Interchanging, Ty
        >>> X = Ty("X")
        >>> step = Interchanging(Box("f", X, X), Box("g", X, X))
        >>> assert list(Layer.holes(step.hole.bubble().bubble())) == [step]
        >>> up = Step("up", step, step)
        >>> assert list(Layer.holes(up.hole)) == [up]
        """
        if isinstance(diagram, Rewrite):
            for layer in diagram.inside:
                yield from (
                    step.data for step in layer.steps
                    if isinstance(step.data, Step))
            return
        for box in diagram.boxes:
            if isinstance(box.data, Step):
                yield box.data
            for arg in getattr(box, "args", ()):
                yield from Layer.holes(arg)

    def fill(self, side, functor=None) -> monoidal.Diagram | Rewrite:
        """
        The context with each hole replaced by ``side`` of its step, and the
        rest sent by ``functor``, the identity by default: the image of the
        context by its ``Functor``, a
        :class:`monoidal.Functor <discopy.monoidal.Functor>` when it is a
        diagram and a :class:`rewrite.Functor <Functor>` when it is a
        rewrite, i.e. when the layer is a cell of dimension four or more.

        Parameters:
            side : The function from a step to the diagram in its hole, or
                to the rewrite when the context is a rewrite.
            functor : The functor on the cells one dimension down that sends
                the context around the holes, if any.
        """
        if functor is None and not isinstance(self.context, Rewrite):
            return self.fill_holes(self.context, side)
        factory_ = self.context.ar
        below = functor.lower if isinstance(functor, Functor) else functor
        return self.context.Functor(
            ob_map=below or (lambda x: x),
            ar_map=lambda box: side(box.data) if isinstance(box.data, Step)
            else box if functor is None else functor(box),
            dom=factory_, cod=factory_ if functor is None else functor.cod
        )(self.context)

    @staticmethod
    def fill_holes(diagram: monoidal.Diagram, side, other=lambda box: box
                   ) -> monoidal.Diagram:
        """
        The diagram with each hole replaced by ``side`` of its step, those
        inside the args of a box too, which may be of another category,
        e.g. inside a functor box or a cut.

        >>> from discopy.monoidal import Box, Interchanging, Ty
        >>> X = Ty("X")
        >>> f, g = Box("f", X, X), Box("g", X, X)
        >>> step = Interchanging(f, g)
        >>> context = step.hole.bubble()
        >>> assert Layer.fill_holes(context, lambda s: s.cod)\\
        ...     == step.cod.bubble()
        """
        def ar_map(box):
            if isinstance(box.data, Step):
                return side(box.data)
            if any(next(Layer.holes(arg), None) is not None
                   for arg in box.args):
                return box.rebuild(args=tuple(
                    Layer.fill_holes(arg, side, other) for arg in box.args))
            return other(box)
        return diagram.id(diagram.dom).then(*(
            diagram.id().tensor(*(
                ar_map(x) if isinstance(x, cat.Arrow) else diagram.id(x)
                for x in layer)) for layer in diagram.inside))

    def frame(self, t: float, foliation: bool = False) -> string.Diagram:
        """
        The drawing of the context with each hole drawn by the frame of its
        step at time ``t``, see :meth:`Step.frame`, a box with holes inside
        its args drawn around their frames, e.g. a bubble.

        Parameters:
            t : The fraction of the way, from ``0`` to ``1``.
            foliation : Whether to draw the :meth:`~discopy.monoidal.\
Diagram.foliation` of the context, as short as it can be, the first and
                the last frame that of the domain and of the codomain, so
                that the frames of consecutive layers agree, and a layer of
                substitutions a morph from one to the other, see
                :meth:`~discopy.drawing.string.Diagram.morph`.

        >>> from discopy.monoidal import Box, Interchanging, Ty
        >>> X = Ty("X")
        >>> f, g = Box("f", X, X), Box("g", X, X)
        >>> layer = Layer(Interchanging(f, g).hole.bubble())
        >>> assert layer.frame(0) == layer.dom.to_drawing()
        """
        if foliation and t in (0, 1):
            return (self.cod if t else self.dom).foliation().to_drawing()
        if foliation and self.is_substitution:
            return self.morphing(t)
        context = self.context.foliation() if foliation else self.context
        return self._draw(context, lambda step: step.frame(t))

    def _draw(self, context, draw_step):
        # pylint: disable-next=import-outside-toplevel,redefined-outer-name
        from discopy.monoidal import Functor  # monoidal imports this module

        def ar_map(box):
            if isinstance(box.data, Step):
                return draw_step(box.data)
            if any(next(self.holes(arg), None) is not None
                   for arg in box.args):
                return box.to_drawing([draw(arg) for arg in box.args])
            return box.to_drawing()

        def draw(diagram):
            return Functor(ob_map=lambda x: x.to_drawing(), ar_map=ar_map,
                           dom=diagram.ar, cod=string.Diagram)(diagram)
        return draw(context)

    @cached_property
    def morphing(self) -> Callable[[float], string.Diagram]:
        """
        The :meth:`~discopy.drawing.string.Diagram.morphing` from the drawing
        of the foliation of the domain to that of the codomain, the foliated
        frames of a layer of substitutions, see :meth:`frame`.

        >>> from discopy.monoidal import Box, Ty
        >>> X = Ty("X")
        >>> f, g = Box("f", X, X), Box("g", X, X)
        >>> layer = Layer(Step("s", f, g >> f).hole)
        >>> assert layer.morphing(0) == f.to_drawing()
        """
        return self.dom.foliation().to_drawing().morphing(
            self.cod.foliation().to_drawing())

    @property
    def is_substitution(self) -> bool:
        """
        Whether every step of the layer is a substitution, see
        :attr:`Step.is_substitution`, which :meth:`to_manim` animates.

        >>> from discopy.monoidal import Box, Ty
        >>> X = Ty("X")
        >>> f, g = Box("f", X, X), Box("g", X, X)
        >>> assert Layer(Step("s", f, g >> f).hole @ X).is_substitution
        >>> assert not Layer(f @ X).is_substitution
        """
        return bool(self.steps) and all(
            step.is_substitution for step in self.steps)

    def to_manim(  # pylint: disable=too-many-locals  # the three phases
            self, canvas: Canvas, easing: str = "rewrite"
    ) -> Callable[[float], "manim.VGroup"]:
        """
        The animation of a layer of substitutions, see
        :attr:`is_substitution`, as a function from time, from ``0`` to
        ``1``, to manim mobjects, which needs manim: a dashed outline
        appears around the domain of each step, which shrinks to the centre
        of its hole by the first half of the way, its labels dropped once
        a third of its size, and its codomain grows out of it by the second,
        while each node of the context moves in a straight line from where
        it is around one to where it is around the other. The hole keeps
        its ports and size while its interior disappears, so the wires of
        the two sides are never drawn at once. The outline then fades. It
        is twice as thick as the wires, not the halos under their crossings,
        so that it scales with the drawing.

        By default, the outline fades in over the first tenth of the way and
        out over the last, while the drawing stands still, and the motion
        between starts and stops at rest. With ``easing="steady"``, as in
        :meth:`Rewrite.to_manim`, the drawing moves at one speed from the
        start of the way to its end, the outline fading in over its first
        quarter and out over its last, so that a substitution keeps the speed
        of the moves around it.

        Parameters:
            canvas : The canvas each frame is drawn on, e.g. that of
                :meth:`Rewrite.to_manim`.
            easing : ``"steady"`` to move all the way, the outline over
                the motion, else to stand still while the outline fades.

        Example
        -------
        >>> from discopy.monoidal import Box, Rewrite, Ty
        >>> X = Ty("X")
        >>> f, g = Box("f", X, X), Box("g", X, X)
        >>> step = Step("s", f, g >> g)
        >>> from discopy.manim import Canvas
        >>> height, params = step.canvas(step.frames(2))
        >>> layer, = step.inside
        >>> move = layer.to_manim(Canvas(height, **params))  # doctest: +EXTRA
        >>> print(*(type(move(t)[-1]).__name__ for t in (0, .5, 1)))
        VMobjectFromSVGPath DashedVMobject VMobjectFromSVGPath
        """
        # pylint: disable-next=import-outside-toplevel  # it needs manim
        from manim import (
            BLACK, DL, WHITE, DashedVMobject, Rectangle, config, smooth)
        # pylint: disable-next=import-outside-toplevel  # it imports this
        from discopy.drawing.backend import Backend
        # pylint: disable-next=import-outside-toplevel  # it imports this
        from discopy.manim import background
        # pylint: disable-next=import-outside-toplevel  # it imports this
        from discopy.monoidal import Box, Id, Ty
        height, params = canvas.height, canvas.params

        def hole(step, side):
            drawing = step.frame(side)
            result = string.Diagram.from_box(Box(
                "", drawing.dom, drawing.cod, draw_as_wires=True))
            result.box.blanked = drawing
            ports = {node: drawing.positions[Node(
                "dom" if "dom" in node.kind else "cod", i=node.i, x=node.x)]
                for node in result.nodes if node.kind != "box"}
            ports[result.box_nodes[0]] = Point(
                drawing.width / 2, drawing.height / 2)
            result = result.relabel_nodes(positions=ports)
            result.width, result.height = drawing.width, drawing.height
            return result

        ends = [self._draw(self.context, partial(hole, side=side))
                for side in (0, 1)]

        def colour():  # read as each frame is drawn, under its config
            return WHITE if Backend.readable_foreground(
                config.background_color.to_hex()) == "white" else BLACK

        fulls = [self.frame(side) for side in (0, 1)]

        def owners(side):  # each box of fulls[side]: its box of ends[side]
            result, shift = {}, 0
            for j, box in enumerate(ends[side].boxes):
                size = len(box.blanked.boxes) if hasattr(box, "blanked") else 1
                result.update({j + shift + k: (j, hasattr(box, "blanked"))
                               for k in range(size)})
                shift += size - 1
            return result
        owned = [owners(side) for side in (0, 1)]
        rectangles = [{j: fulls[side].rectangle(j)
                       for j, (_, inside) in owned[side].items() if inside}
                      for side in (0, 1)]

        def quiet(drawing, owner):
            """ The drawing with no label on the boxes and wires of holes. """
            def unlabelled(node):
                if node.kind == "box":
                    box = copy(node.box)
                    box.drawing_name = ""
                    return Node("box", **dict(node.data, box=box))
                wires = tuple(map(copy, node.x.inside))
                for wire in wires:
                    wire.skip_label = True
                return Node(node.kind, **dict(node.data, x=type(node.x)(
                    *wires)))
            mapping = {node: unlabelled(node) for node in drawing.nodes
                       if node.kind in ("box", "box_cod")
                       and owner[node.j][1]}
            result = drawing.relabel_nodes(mapping)
            result.boxes = tuple(
                mapping.get(node, node).box for node in drawing.box_nodes)
            return result

        def substituted(s):
            blank = ends[0].relabel_nodes(positions={
                node: between(p, ends[1].positions[node], s)
                for node, p in ends[0].positions.items()}).resized(*ends, s)
            side, scale = (0, 1 - 2 * s) if s < .5 else (1, 2 * s - 1)
            full, owner = fulls[side], owned[side]

            def inward(k, p):  # p in the hole k, scaled towards its centre
                start = ends[side].positions[ends[side].box_nodes[k]]
                centre = blank.positions[blank.box_nodes[k]]
                return Point(centre.x + scale * (p.x - start.x),
                             centre.y + scale * (p.y - start.y))

            def position(node, p):
                j = node.data.get("j")
                if j is None:
                    return blank.positions[node]
                k, inside = owner[j]
                return inward(k, p) if inside else blank.positions[
                    Node(node.kind, **dict(node.data, j=k))]
            result = full.relabel_nodes(positions={
                node: position(node, p) for node, p in full.positions.items()})
            if scale < 1 / 3:  # its labels would pile up at the centre
                result = quiet(result, owner)
            result.add_nodes({
                Node(f"box-corner-{a}{b}", j=j): inward(owner[j][0], Point(
                    corners[a].x, corners[b].y))
                for j, corners in rectangles[side].items()
                for a in range(2) for b in range(2)})
            result.width, result.height = blank.width, blank.height
            return result, blank

        wire = Id(Ty("x")).to_drawing()
        wire = min(width for part in wire.stretch(height - wire.height)
                   .to_manim(**params).family_members_with_points()
                   if (width := part.get_stroke_width()))

        def frame(t):  # pylint: disable=too-many-locals
            if easing == "steady":
                s, opacity = t, smooth(min(1, 4 * t, 4 - 4 * t))
            else:
                s = smooth(min(1, max(0, (t - .1) / .8)))
                opacity = smooth(min(1, 10 * t, 10 - 10 * t))
            drawing, blank = substituted(s)
            drawing = drawing.stretch(height - drawing.height)
            blank = blank.stretch(height - blank.height)
            result = canvas.draw(drawing)
            if not opacity:
                return result
            (cx, cy), corner = (
                params["xlim"][1], params["ylim"][1]), result.get_corner(DL)

            line = min((width for part in result.family_members_with_points()
                        if (width := part.get_stroke_width())), default=wire)

            def place(x, y):
                if params["left_to_right"]:
                    x, y = height - y, drawing.width - x
                return corner + (x / cx * result.width, y / cy * result.height,
                                 0)
            for j, box in enumerate(ends[0].boxes):
                if not hasattr(box, "blanked"):
                    continue
                centre, sizes = blank.positions[blank.box_nodes[j]], [
                    (end.boxes[j].blanked.width, end.boxes[j].blanked.height)
                    for end in ends]
                w, h = (a + s * (b - a) for a, b in zip(*sizes))
                low, high = (place(centre.x - w / 2, centre.y - h / 2),
                             place(centre.x + w / 2, centre.y + h / 2))
                outline = Rectangle(width=abs(high[0] - low[0]),
                                    height=abs(high[1] - low[1]))
                with background(canvas.background_color):
                    result.add(DashedVMobject(
                        outline.move_to((low + high) / 2),
                        num_dashes=round(8 * max(sum(size) for size in sizes)))
                        .set_stroke(colour(), 2 * line, opacity))
            return result
        return frame

    def dagger(self) -> Layer:
        """ The layer in the same context, with each step reversed. """
        return type(self)(self.fill(lambda step: step.dagger().hole))

    def locate(self, i: int, n: int = 1) -> int:
        """
        The index in the context of the layers ``i`` to ``i + n`` of the
        codomain, when they are in no hole, nor in a box with a hole inside
        its args, and every layer of the context has one box.

        Parameters:
            i : The index of the first layer of the codomain.
            n : The number of layers.

        Raises:
            AxiomError : When the context is a rewrite rather than a
                diagram, one of the layers is in a hole or in a box with a
                hole inside its args, or a layer of the context has more
                than one box.

        Example
        -------
        >>> from discopy.monoidal import Box, Interchanging, Ty
        >>> X = Ty("X")
        >>> f, g = Box("f", X, X), Box("g", X, X)
        >>> step = Interchanging(f, g).whisker(left=f @ X, right=f @ X)
        >>> layer, = step.inside
        >>> print(layer)
        f @ X >> Interchanging(f, g) >> f @ X
        >>> layer.locate(3)
        2
        >>> layer.locate(1)
        Traceback (most recent call last):
        ...
        discopy.utils.AxiomError: Layer 1 of ... is in a hole.
        """
        if isinstance(self.context, Rewrite):
            raise AxiomError(messages.CONTEXT_IS_A_REWRITE.format(self))
        index, at = {}, 0
        for k, layer in enumerate(self.context.inside):
            if len(layer.boxes) != 1:
                raise AxiomError(messages.NOT_ONE_BOX_IN.format(k, self))
            if isinstance(layer.boxes[0].data, Step):
                at += len(layer.boxes[0].data.cod)
            elif next(Layer.holes(layer), None) is not None:
                at += 1
            else:
                index[at] = k
                at += 1
        if i not in index or any(
                index.get(i + t) != index[i] + t for t in range(n)):
            raise AxiomError(messages.IN_A_HOLE.format(i, self))
        return index[i]

    def position(self, other: Layer) -> tuple[int, int, Step]:
        """
        The index ``k`` of the hole of ``other``, a layer after this one
        with one step, the index ``q`` in this context of the layers that
        step rewrites, see :meth:`locate`, and the step.

        Parameters:
            other : The layer after, with one step.

        Raises:
            AxiomError : When ``other`` does not have one step, either
                context is a rewrite rather than a diagram, a layer of
                either context has more than one box, see :meth:`locate`,
                or the step of ``other`` rewrites a layer that this one
                rewrites.

        Example
        -------
        >>> from discopy.monoidal import Box, Interchanging, Ty
        >>> X = Ty("X")
        >>> f, g = Box("f", X, X), Box("g", X, X)
        >>> first = Interchanging(f, g).whisker(right=f @ X >> X @ g)
        >>> then = Interchanging(f, g, left=True).whisker(left=first.cod[:2])
        >>> k, q, step = first.inside[0].position(then.inside[0])
        >>> print(k, q, step)
        2 1 Interchanging(f, g, left=True)
        """
        if isinstance(other.context, Rewrite):
            raise AxiomError(messages.CONTEXT_IS_A_REWRITE.format(other))
        holes = [k for k, layer in enumerate(other.context.inside)
                 if any(isinstance(box.data, Step) for box in layer.boxes)]
        if len(holes) != 1 or len(other.steps) != 1:
            raise AxiomError(messages.NOT_ONE_STEP.format(other))
        (k, ), (step, ) = holes, other.steps
        for t, layer in enumerate(other.context.inside):
            if len(layer.boxes) != 1:
                raise AxiomError(messages.NOT_ONE_BOX_IN.format(t, other))
        return k, self.locate(k, len(step.dom)), step

    def commute(self, other: Layer) -> tuple[Layer, Layer]:
        """
        The layers ``other`` then ``self`` that rewrite as ``self`` then
        ``other``, when ``other`` has one step and does nothing to the
        layers ``self`` rewrites: an instance of the interchange law, which
        the equality of rewrites does not quotient by, see :class:`Rewrite`.

        Parameters:
            other : The layer after, with one step.

        Raises:
            AxiomError : As :meth:`position`.

        Example
        -------
        >>> from discopy.monoidal import Box, Interchanging, Ty
        >>> X = Ty("X")
        >>> f, g = Box("f", X, X), Box("g", X, X)
        >>> first = Interchanging(f, g).whisker(right=f @ X >> X @ g)
        >>> then = Interchanging(f, g, left=True).whisker(left=first.cod[:2])
        >>> before, after = first.inside[0].commute(then.inside[0])
        >>> print(before)
        X @ f >> g @ X >> Interchanging(f, g, left=True)
        >>> print(after)
        Interchanging(f, g) >> X @ g >> f @ X
        >>> assert (before.dom, after.cod) == (first.dom, then.cod)
        """
        k, q, step = self.position(other)
        r = q + sum(len(box.data.dom) - 1 for box in self.context[:q].boxes
                    if isinstance(box.data, Step))
        before = type(self)(self.dom[:r] >> other.context[k:k + 1]
                            >> self.dom[r + len(step.dom):])
        after = type(self)(self.context[:q] >> other.cod[k:k + len(step.cod)]
                           >> self.context[q + len(step.dom):])
        return before, after

    def merge(self, other: Layer) -> Layer:
        """
        The layer doing the steps of ``self`` and the step of ``other`` at
        once, when ``other`` does nothing to the layers ``self`` rewrites.

        Parameters:
            other : The layer after, with one step.

        Raises:
            AxiomError : As :meth:`position`.

        Example
        -------
        >>> from discopy.monoidal import Box, Interchanging, Ty
        >>> X = Ty("X")
        >>> f, g = Box("f", X, X), Box("g", X, X)
        >>> first = Interchanging(f, g).whisker(right=f @ X >> X @ g)
        >>> then = Interchanging(f, g, left=True).whisker(left=first.cod[:2])
        >>> both = first.inside[0].merge(then.inside[0])
        >>> print(both)
        Interchanging(f, g) >> Interchanging(f, g, left=True)
        >>> assert (both.dom, both.cod) == (first.dom, then.cod)
        """
        k, q, step = self.position(other)
        return type(self)(self.context[:q] >> other.context[k:k + 1]
                          >> self.context[q + len(step.dom):])

    def __eq__(self, other):
        return isinstance(other, Layer) and self.context == other.context

    def __hash__(self):
        return hash(self.context)

    def __repr__(self):
        return f"rewrite.Layer({self.context!r})"


@category
class Rewrite[category](cat.Arrow, abc.Precategory, TestableGeneric):
    """
    A rewrite of diagrams of the ``category`` is a sequence of composable
    :class:`Layer` from a diagram ``dom`` to a diagram ``cod``. Each level
    of the hierarchy has its own, its :attr:`Diagram.Rewrite
    <discopy.monoidal.Diagram.Rewrite>`, with the steps of its
    axioms, e.g. :class:`~discopy.monoidal.Interchanging` from
    :mod:`~discopy.monoidal` up and :class:`~discopy.braided.BraidSliding` from
    :mod:`~discopy.braided` up.

    Parameters:
        inside : The layers of the rewrite.
        dom : The diagram it rewrites.
        cod : The diagram it rewrites into.

    Example
    -------
    >>> from discopy import braided, monoidal
    >>> X = monoidal.Ty("X")
    >>> f = monoidal.Box("f", X, X)
    >>> assert monoidal.Rewrite is Rewrite[monoidal.Diagram]
    >>> assert type(monoidal.Interchanging(f, f)).ar is monoidal.Rewrite
    >>> braided.Rewrite.id(f)
    Traceback (most recent call last):
    ...
    TypeError: Expected braided.Diagram, got monoidal.Box instead.
    """
    ob = classproperty(lambda cls: cls.category)
    dimension = 2
    """ The dimension of its cells: a rewrite is a 2-cell between arrows. """
    Layer = classproperty(lambda cls: Layer[cls.category])
    str_transparency = Serialisable.str_transparency.failing(
        "a rewrite whiskered by a box, e.g. s @ s, prints its boundary type,"
        " see next#1047")
    Box = classproperty(lambda cls: Step[cls.category])

    @property
    def free_symbols(self) -> "set[sympy.Symbol]":
        """
        The free symbols of the layers and of the boundary.

        >>> from sympy.abc import phi  # doctest: +EXTRA
        >>> from discopy.monoidal import Box, Diagram, Ty
        >>> f = Box("f", Ty("X"), Ty("X"), data=phi)
        >>> assert Diagram.Rewrite.id(f).free_symbols == {phi}
        """
        return super().free_symbols.union(
            self.dom.free_symbols, self.cod.free_symbols)

    def subs(self, *args) -> Rewrite:
        """
        The rewrite with a substitution in its layers and its boundary.

        >>> from sympy.abc import phi  # doctest: +EXTRA
        >>> from discopy.monoidal import Box, Diagram, Ty
        >>> X = Ty("X")
        >>> f, g = Box("f", X, X, data=phi), Box("f", X, X, data=1)
        >>> assert Diagram.Rewrite.id(f).subs(phi, 1) == Diagram.Rewrite.id(g)
        """
        return self.ar(
            tuple(layer.subs(*args) for layer in self.inside),
            self.dom.subs(*args), self.cod.subs(*args), _scan=False)

    def lambdify(self, *symbols: "sympy.Symbol", **kwargs) -> Callable:
        """
        The function from values of the ``symbols`` to the rewrite
        substituted with them, as :meth:`subs` substitutes.

        >>> from sympy.abc import phi  # doctest: +EXTRA
        >>> from discopy.monoidal import Box, Diagram, Ty
        >>> X = Ty("X")
        >>> f, g = Box("f", X, X, data=phi), Box("f", X, X, data=1)
        >>> assert Diagram.Rewrite.id(f).lambdify(phi)(1)\\
        ...     == Diagram.Rewrite.id(g)
        """
        def function(*xs):
            inside, (dom, cod) = tuple(
                layer.lambdify(*symbols, **kwargs)(*xs)
                for layer in self.inside), (
                    x.lambdify(*symbols, **kwargs)(*xs)
                    for x in (self.dom, self.cod))
            return self.ar(inside, dom, cod, _scan=False)
        return function

    @classmethod
    def environment(cls) -> dict:
        """
        The namespace a rewrite reads back in: that of a rewrite, under that
        of its cells, see :meth:`~discopy.testable.Serialisable.environment`,
        with ``Id`` the identity one dimension up from its argument, as
        :meth:`__str__` prints it at every dimension.

        >>> from discopy.monoidal import Box, Diagram, Ty
        >>> x = Ty("x")
        >>> f = Box("f", x, x)
        >>> C = Rewrite[Rewrite[Diagram]]
        >>> print(C.id(Rewrite.id(f)), "|", C.id(Rewrite.id(Diagram.id(x))))
        Id(Id(f)) | Id(Id(Id(x)))
        >>> for cell in (C.id(Rewrite.id(f)), C.id(Rewrite.id(Diagram.id(x)))):
        ...     assert eval(str(cell), C.str_environment(cell)) == cell
        """
        below = cls.category.environment()
        identity = below["Id"]
        return {**super().environment(), **below, "Id": lambda cell: cls.id(
            cell) if isinstance(cell, cls.category) else identity(cell)}

    @classmethod
    def cast_ob(cls, x):
        """ A diagram of the category, which is not cast but checked. """
        assert_isinstance(x, cls.ob)
        return x

    @classmethod
    def checked_params(cls) -> tuple:
        """
        The rewrites the property matrix checks: those of monoidal diagrams,
        the 3-cells, and the rewrites of those, the 4-cells, so that it
        checks the laws of :class:`~discopy.abc.Precategory` in two
        dimensions with the same code.

        >>> from discopy.testable import Testable
        >>> from discopy.monoidal import Diagram
        >>> assert Rewrite[Rewrite[Diagram]] in Testable.enrolled()
        """
        # pylint: disable-next=import-outside-toplevel  # it imports this
        from discopy import monoidal
        return (monoidal.Diagram, Rewrite[monoidal.Diagram])

    def __new__(cls, *args, **kwargs):
        if cls.category is not None:
            return object.__new__(cls)
        dom = kwargs["dom"] if "dom" in kwargs else args[1]
        return object.__new__(cls[dom.ar])

    @classmethod
    def typeparams(cls) -> tuple[type, type]:
        """
        The cells one dimension down, in one hom, see :class:`Parallel`,
        and the rewrites: a step goes between parallel cells only, so the
        property matrix draws every object of a law in the same hom.

        >>> from discopy.monoidal import Diagram, Ty
        >>> assert Rewrite[Diagram].typeparams()[0].boundary() == Ty("x")
        """
        return Parallel[cls.category], cls

    @classmethod
    def strategy(cls, **params):
        """
        The rewrites the rules of a precategory derive from free steps,
        see :meth:`~discopy.cat.Arrow.search`, between the cells ``dom``
        and ``cod`` when given, else from one hom, see :class:`Parallel`.

        >>> from hypothesis import find
        >>> from discopy.monoidal import Diagram
        >>> f = find(Rewrite[Diagram].strategy(), lambda f: len(f.inside) > 1)
        >>> assert f.dom.dom == f.dom.cod == Parallel[Diagram].boundary()
        """
        from hypothesis import strategies as st

        cells = Parallel[cls.category].strategy()
        dom, cod = params.pop("dom", None), params.pop("cod", None)
        return st.tuples(
            cells if dom is None else st.just(dom),
            cells if cod is None else st.just(cod)).flatmap(
                lambda boundary: cls.search(
                    dom=boundary[0], cod=boundary[1], **params))

    @classmethod
    def generator_strategy(cls, *, dom=None, cod=None, **_):
        """
        Free steps from ``dom`` to ``cod``, named by identifiers.

        >>> from hypothesis import find
        >>> from discopy.monoidal import Box, Diagram, Ty
        >>> f = Box("f", Ty("x"), Ty("x"))
        >>> step = find(Rewrite[Diagram].generator_strategy(dom=f, cod=f),
        ...             lambda _: True)
        >>> assert isinstance(step, Step) and step.dom == step.cod == f
        """
        from hypothesis import strategies as st

        return st.uuids().map(lambda uuid: Step(f"s_{uuid.hex}", dom, cod))

    @property
    def generator(self) -> cat.Box | None:
        """
        The step of a rewrite of one layer that is the hole of that step
        and nothing else, else its layer, so that a step is equal to the
        rewrite of its hole, as a box is equal to the diagram of its layer.

        >>> from discopy.monoidal import Box, Interchanging, Rewrite, Ty
        >>> X = Ty("X")
        >>> step = Interchanging(Box("f", X, X), Box("g", X, X))
        >>> assert Rewrite.id(step.dom) >> step == step
        >>> assert Rewrite(step.inside, step.dom, step.cod).generator == step
        """
        layer = super().generator
        if layer is None or isinstance(self, Step):
            return layer
        steps = layer.steps
        return steps[0] if len(steps) == 1 and layer.context == steps[0].hole\
            else layer

    def whisker(self, *, left=None, right=None) -> Rewrite:
        """
        The rewrite in the context ``left >> - >> right``, where each of
        them is a cell of any lower dimension: a cell one dimension down,
        e.g. a diagram for a rewrite of diagrams, is composed before and
        after each layer, and a cell lower still, e.g. a type, whiskers each
        layer in turn, i.e. is tensored on its left and right.

        Parameters:
            left : The cell on the left, if any.
            right : The cell on the right, if any.

        Example
        -------
        >>> from discopy.monoidal import Box, Interchanging, Ty
        >>> X = Ty("X")
        >>> f, g = Box("f", X, X), Box("g", X, X)
        >>> step = Interchanging(f, g).whisker(right=X).whisker(left=f @ X @ X)
        >>> print(step)
        f @ X @ X >> Interchanging(f, g) @ X
        >>> print(step.cod)
        f @ X @ X >> g @ X @ X >> X @ f @ X

        A rewrite of rewrites is whiskered by rewrites, diagrams and types:

        >>> up = Step("up", Interchanging(f, g), Interchanging(f, g))
        >>> after = Interchanging(g, f, left=True)
        >>> print(up.whisker(right=after).whisker(left=X).dom)
        X @ Interchanging(f, g) >> X @ Interchanging(g, f, left=True)

        For a rewrite of diagrams, ``whisker(left=f)`` composes ``f``
        before it, whereas ``f @ step`` tensors ``f`` beside it, as for any
        cell of lower dimension; a cell of higher dimension does not
        whisker:

        >>> assert Interchanging(f, g).whisker(left=f @ X).dom\\
        ...     == f @ X >> Interchanging(f, g).dom
        >>> assert (f @ Interchanging(f, g)).dom == f @ Interchanging(f, g).dom
        >>> Interchanging(f, g).whisker(left=up)
        Traceback (most recent call last):
        ...
        TypeError: Cannot whisker Interchanging(f, g) by up, a cell of higher \
dimension: whisker the higher cell instead, e.g. with @.
        """
        for other in (left, right):
            if above(other, self.category) or above(other, self.ar):
                raise TypeError(messages.WHISKER_BY_HIGHER.format(self, other))

        def around(cell):
            for side, other in (("left", left), ("right", right)):
                if other is None:
                    continue
                if not isinstance(other, self.category):
                    cell = cell.whisker(**{side: other})
                else:
                    cell = other >> cell if side == "left" else cell >> other
            return cell
        return self.ar(
            tuple(self.Layer(around(layer.context))
                  for layer in self.inside),
            around(self.dom), around(self.cod))

    def bubble(self, **params) -> Rewrite:
        """
        The rewrite inside a bubble, deep inference: each layer with its
        context in the bubble, see :meth:`~discopy.monoidal.Diagram.bubble`,
        from the bubble of the domain to that of the codomain.

        Parameters:
            params : Passed to :meth:`~discopy.monoidal.Diagram.bubble`.

        Example
        -------
        >>> from discopy.monoidal import Box, Interchanging, Ty
        >>> X = Ty("X")
        >>> f, g = Box("f", X, X), Box("g", X, X)
        >>> inside = Interchanging(f, g).bubble()
        >>> assert inside.dom == Interchanging(f, g).dom.bubble()
        >>> assert inside.cod == Interchanging(f, g).cod.bubble()
        >>> _ = inside.to_gif(tween=8, timestep=80, loop=True,
        ...     doctest="docs/_static/rewrite/bubble.gif")

        .. image:: /_static/rewrite/bubble.gif
            :align: center
        """
        dom, cod = self.dom.bubble(**params), self.cod.bubble(**params)
        result = dom.ar.Rewrite
        return result(
            tuple(result.Layer(layer.context.bubble(**params))
                  for layer in self.inside), dom, cod)

    def tensor(self, other: Rewrite | monoidal.Diagram) -> Rewrite:
        """
        The rewrites side by side, at once: the layers of both in turn, each
        tensored with the one of the other at the same position, the shorter
        padded with layers with no holes. A cell of lower dimension, e.g. a
        type or a diagram, is tensored on the right of each layer. Called
        with ``@``, which tensors a lower cell on the left too.

        Parameters:
            other : The rewrite or the cell on the right.

        Example
        -------
        >>> from discopy.monoidal import Box, Interchanging, Ty
        >>> X = Ty("X")
        >>> f, g = Box("f", X, X), Box("g", X, X)
        >>> both = Interchanging(f, g, left=True)\\
        ...     @ Interchanging(g, f, left=True)
        >>> layer, = both.inside
        >>> assert len(layer.steps) == 2
        >>> print(both.cod)
        X @ g @ X @ X >> f @ X @ X @ X >> X @ X @ X @ f >> X @ X @ g @ X
        >>> print((f @ Interchanging(f, g)).dom)
        f @ X @ X >> X @ X @ f >> X @ g @ X
        """
        if above(other, self.ar):
            raise TypeError(messages.WHISKER_BY_HIGHER.format(self, other))
        if not isinstance(other, self.ar):
            return self.ar(
                tuple(self.Layer(layer.context @ other)
                      for layer in self.inside),
                self.dom @ other, self.cod @ other)
        length = max(len(self.inside), len(other.inside))

        def padded(rewrite):
            return rewrite.inside + (self.Layer(rewrite.cod), )\
                * (length - len(rewrite.inside))
        return self.ar(tuple(
            self.Layer(this.context @ that.context)
            for this, that in zip(padded(self), padded(other))),
            self.dom @ other.dom, self.cod @ other.cod)

    def __matmul__(self, other):
        return NotImplemented if above(other, self.ar) else self.tensor(other)

    def __rmatmul__(self, other):
        return self.ar(
            tuple(self.Layer(other @ layer.context)
                  for layer in self.inside),
            other @ self.dom, other @ self.cod)

    def foliation(self) -> Rewrite:
        """
        The rewrite with each step done as early as it can, at once with the
        steps of an earlier layer: a step goes up past each layer that does
        nothing to the layers it rewrites, see :meth:`Layer.commute`, and
        into the earliest of them, see :meth:`Layer.merge`. It is equal to
        the rewrite up to the interchange law, has the same steps, and its
        animation is shorter, see :meth:`to_gif`.

        Example
        -------
        >>> from discopy.monoidal import Box, Interchanging, Ty
        >>> X = Ty("X")
        >>> f, g = Box("f", X, X), Box("g", X, X)
        >>> source = (f @ X @ X @ X >> X @ g @ X @ X
        ...     >> X @ X @ f @ X >> X @ X @ X @ g)
        >>> target = (X @ g @ X @ X >> f @ X @ X @ X
        ...     >> X @ X @ X @ g >> X @ X @ f @ X)
        >>> rewrite = source.interchanges_to(target)
        >>> print(len(rewrite.inside), len(rewrite.foliation().inside))
        2 1
        >>> layer, = rewrite.foliation().inside
        >>> for step in layer.steps: print(step)
        Interchanging(f, g, left=True)
        Interchanging(f, g, left=True)
        """
        layers = []
        for layer in self.inside:
            earliest, current, afters = None, layer, {}
            for j in reversed(range(len(layers))):
                try:
                    merged = layers[j].merge(current)
                    current, afters[j] = layers[j].commute(current)
                except AxiomError:
                    break
                earliest = j, merged
            if earliest is None:
                layers.append(layer)
                continue
            j, layers[j] = earliest
            layers[j + 1:] = [afters[i] for i in range(j + 1, len(layers))]
        return self.ar(tuple(layers), self.dom, self.cod)

    def moves(self, foliation: bool = False
              ) -> list[Callable[[float], string.Diagram]]:
        """
        The moves of the animation of the rewrite, each a function from time,
        from ``0`` to ``1``, to drawings: the frame of each layer, see
        :meth:`Layer.frame`, and between two drawings of one diagram that are
        not equal, e.g. the drawing of the domain and the first frame of a
        layer, the laxator from one to the other, see
        :meth:`~discopy.drawing.string.Diagram.interpolate`. The first move
        starts at the drawing of the domain and the last ends at that of the
        codomain, unless a layer is drawn as a picture, e.g. by
        :class:`~discopy.braided.BraidSliding`: there is no laxator between
        drawings of two kinds, and the picture plays alone.

        Parameters:
            foliation : Whether to draw the foliation of each diagram, see
                :meth:`frames`.

        Example
        -------
        >>> from discopy.monoidal import Box, Interchanging, Rewrite, Ty
        >>> X = Ty("X")
        >>> e, s = Box("e", X, Ty()), Box("s", Ty(), X @ X @ X)
        >>> m = Box("m", X @ X, X)
        >>> rewrite = Interchanging(e, s, left=True).whisker(left=m)
        >>> laxator, layer = rewrite.moves()
        >>> assert laxator(0) == rewrite.dom.to_drawing()
        >>> assert laxator(1) == layer(0) != laxator(0)
        >>> assert layer(1) == rewrite.cod.to_drawing()
        >>> assert Rewrite.id(m).moves() == []
        """
        def draw(diagram):
            return (diagram.foliation() if foliation else diagram).to_drawing

        def add(source, target):
            start, end = source(), target()
            if start != end and type(start) is type(end):
                result.append(partial(laxator, source, target))
        result, last = [], draw(self.dom)
        for layer in self.inside:
            move = partial(layer.frame, foliation=True) if foliation\
                else layer.frame
            add(last, partial(move, 0))
            result.append(move)
            last = partial(move, 1)
        add(last, draw(self.cod))
        return result

    def frames(self, tween: int = 1, foliation: bool = False
               ) -> list[string.Diagram]:
        """
        The drawings of each move at times ``k / tween`` for ``k`` from
        ``1`` to ``tween``, see :meth:`moves`, after the start of the first,
        the drawing of the domain unless it is a picture.

        Parameters:
            tween : The number of frames for each layer and each laxator.
            foliation : Whether to draw the foliation of each diagram, see
                :meth:`Layer.frame`, a layer from its domain to its codomain
                drawn as theirs, so that the frames of consecutive layers
                agree.

        Example
        -------
        >>> from discopy.monoidal import Box, Interchanging, Rewrite, Ty
        >>> X = Ty("X")
        >>> e, s = Box("e", X, Ty()), Box("s", Ty(), X @ X @ X)
        >>> m = Box("m", X @ X, X)
        >>> rewrite = Interchanging(e, s, left=True).whisker(left=m)
        >>> layer, = rewrite.inside
        >>> assert layer.frame(0) != rewrite.dom.to_drawing()
        >>> assert len(rewrite.frames(4)) == 1 + 4 + 4
        >>> assert len(Rewrite.id(m).frames(4)) == 1
        """
        if tween < 1:
            raise ValueError(messages.NOT_TWEEN.format(tween))
        moves = self.moves(foliation)
        first = moves[0](0) if moves else (
            self.dom.foliation() if foliation else self.dom).to_drawing()
        return [first] + [
            move(k / tween) for move in moves for k in range(1, tween + 1)]

    @property
    def captions(self) -> list[str]:
        """
        The caption of each layer, the :attr:`Step.caption` of its steps.

        >>> from discopy.monoidal import Box, Interchanging, Ty
        >>> X = Ty("X")
        >>> f, g = Box("f", X, X), Box("g", X, X)
        >>> step = Interchanging(f, g)
        >>> print((step >> step.dagger()).captions)
        ['Interchanging', 'Interchanging']
        """
        return [", ".join(step.caption for step in layer.steps)
                for layer in self.inside]

    def to_gif(self, tween: int = 1, captions=None, foliation=False,
               **params):
        """
        Animate the rewrite, its :meth:`frames`, see
        :func:`~discopy.drawing.to_gif`, which loops round a rewrite that ends
        where it starts. Every frame is stretched to the height of the
        tallest, see :meth:`~discopy.drawing.string.Diagram.stretch`, so that
        its boundary wires reach the top and the bottom of the gif.

        Parameters:
            tween : The number of frames for each layer and each laxator.
            captions : The caption of the domain then of each layer, e.g.
                its :attr:`captions`, and of one more frame of the codomain
                at the end if given.
            foliation : Whether to draw the foliation of each diagram, as
                short as it can be, see :meth:`frames`.
            params : Passed to :func:`~discopy.drawing.to_gif`.
        """
        if captions is None:
            frames = self.frames(tween, foliation)
        else:
            frames, captions = self.captioned_frames(
                list(captions), tween, foliation)
            params["captions"] = captions
        params.setdefault("smooth_wires", tween > 1)
        height, params = self.canvas(frames, **params)
        return to_gif(*(frame.stretch(height - frame.height)
                        for frame in frames), **params)

    def captioned_frames(self, captions: list, tween: int = 1,
                         foliation: bool = False
                         ) -> tuple[list[string.Diagram], list]:
        """
        The frames of each layer in turn, see :meth:`frames`, each with the
        caption of its layer, the first with that of the domain, and one
        more frame of the codomain when there is one more caption.

        Parameters:
            captions : The caption of the domain then of each layer, and
                optionally of the codomain.
            tween : The number of frames for each layer and each laxator.
            foliation : Whether to draw the foliation of each diagram.

        >>> from discopy.monoidal import Box, Interchanging, Ty
        >>> X = Ty("X")
        >>> step = Interchanging(Box("f", X, X), Box("g", X, X))
        >>> _, captions = step.captioned_frames(
        ...     ["f, g", *step.captions, "g, f"])
        >>> print(captions)
        ['f, g', 'Interchanging', 'g, f']
        """
        if len(captions) not in (len(self.inside) + 1, len(self.inside) + 2):
            raise ValueError(messages.NOT_CAPTIONS.format(
                len(self.inside) + 1, len(captions)))
        frames = self.ar((), self.dom, self.dom).frames(tween, foliation)
        result = captions[:1]
        for layer, caption in zip(self.inside, captions[1:]):
            new = self.ar((layer, ), layer.dom, layer.cod).frames(
                tween, foliation)[1:]
            frames, result = frames + new, result + [caption] * len(new)
        if len(captions) == len(self.inside) + 2:
            frames, result = frames + frames[-1:], result + captions[-1:]
        return frames, result

    def canvas(self, frames: list[string.Diagram], **params
               ) -> tuple[float, dict]:
        """
        The height of the tallest of the ``frames``, to which each is
        stretched, see :meth:`~discopy.drawing.string.Diagram.stretch`, so that
        its boundary wires reach the top and the bottom, and the ``params``
        that draw every frame on one canvas the size of the largest.

        Parameters:
            frames : The frames, e.g. :meth:`frames`.
            params : The params of the drawing, which are kept.

        Example
        -------
        >>> from discopy.monoidal import Box, Interchanging, Ty
        >>> X = Ty("X")
        >>> rewrite = Interchanging(Box("f", Ty(), X), Box("g", X, Ty()))
        >>> height, params = rewrite.canvas(rewrite.frames(2))
        >>> assert params["figsize"] == (2, height) == (2, 2)
        >>> assert (params["xlim"], params["ylim"]) == ((0, 2), (0, 2))
        """
        params.setdefault("left_to_right", getattr(
            type(self.dom), "draw_left_to_right", False))
        width, height = (max(getattr(frame, attr) for frame in frames)
                         for attr in ("width", "height"))
        size = (height, width) if params["left_to_right"] else (width, height)
        params.setdefault("xlim", (0, size[0]))
        params.setdefault("ylim", (0, size[1]))
        params.setdefault("figsize", size)
        return height, params

    def lengths(self, tween: int = 8) -> list[float]:
        """
        How far the drawing travels in each of the :meth:`moves`: the sum,
        over its frames at times ``k / tween``, of the Hausdorff distance
        between the points of one frame and of the next, those of the
        drawing it lies over included, see
        :attr:`~discopy.drawing.optimiser.Optimised.under`, which does not
        depend on how the nodes are named. The points are those drawn, once
        :meth:`~discopy.drawing.string.Diagram.add_box_corners` centres the
        boxes, so that a node moving where it is not drawn, e.g. that of a cap,
        does not count.

        Parameters:
            tween : The number of steps each move is measured in.

        Example
        -------
        >>> from discopy.monoidal import Box, Interchanging, Ty
        >>> X = Ty("X")
        >>> rewrite = Interchanging(Box("f", Ty(), X), Box("g", X, Ty()))
        >>> print([round(length, 2) for length in rewrite.lengths()])
        [2.0]
        >>> rewrite.lengths(0)
        Traceback (most recent call last):
        ...
        ValueError: tween must be a positive integer, not 0.

        The boxes swap heights, by one each, then the one that is now on top
        moves one to the left.
        """
        if tween < 1:
            raise ValueError(messages.NOT_TWEEN.format(tween))
        import numpy as np

        def points(drawing):
            framed, under = drawing.relabel_nodes(), getattr(
                drawing, "under", None)
            framed.add_box_corners()
            return [tuple(p) for p in framed.positions.values()] + (
                [] if under is None else points(under))

        def hausdorff(first, second):
            a, b = (np.array(points(d)).reshape(-1, 2)
                    for d in (first, second))
            if not len(a) or not len(b):
                return 0.
            distances = np.linalg.norm(a[:, None] - b[None], axis=2)
            return max(distances.min(axis=0).max(),
                       distances.min(axis=1).max())
        result = []
        for move in self.moves():
            frames = [move(k / tween) for k in range(tween + 1)]
            result.append(float(sum(
                hausdorff(*pair) for pair in zip(frames, frames[1:]))))
        return result

    def to_manim(self, run_time: float = 1., tween: int = 8,
                 path: str | None = None, easing: str = "rewrite",
                 background_color: str | None = "white",
                 doctest: str | None = None, **params) -> "manim.Scene":
        """
        Animate the rewrite as a `manim <https://www.manim.community>`_
        scene, which needs manim: the scene plays its ``animation``, then
        waits a second on the codomain, in one play so that the video has
        no seam where the wait begins. The :meth:`moves` play for
        ``run_time`` seconds each on average, eased by manim's
        ``smootherstep``, which starts and stops with no speed and no
        acceleration: once over the whole rewrite by default, each move then
        taking a share of the time in proportion to how far it travels, see
        :meth:`lengths`, so that the drawing keeps one speed from move to
        move, or once for each move with ``easing="move"``, each then
        playing for ``run_time`` seconds. Every frame of the video is drawn
        at its own time by DisCoPy, see :meth:`~discopy.manim.Canvas.move`,
        on one canvas the size of the largest of the :meth:`frames`, see
        :meth:`canvas`.

        The animation draws on one mobject, its ``mobject``, which fits the
        frame of the scene and may be moved or scaled before it plays: each
        frame keeps its height and its centre. It can also be played in a
        scene of one's own, whose background should then be
        ``background_color``, which the frames are drawn for, or pass
        ``background_color=None`` to draw them for manim's. The scene is
        white by default, as are the drawings of :meth:`to_gif`: on a dark
        background a stroke of a fixed colour, e.g. the black rails of a
        ribbon, would disappear.

        A layer of steps with no move of their own, e.g. a box replaced by
        two, plays as a substitution, see :meth:`Layer.to_manim`: a dashed
        outline appears around each domain, which turns into its codomain
        while the rest of the diagram moves, then fades. By default, the
        motion eases to rest before a substitution and from rest after it,
        so that its outline fades in and out while the drawing stands
        still, and each run of other moves between is eased at once, as the
        whole rewrite is with ``easing="steady"``, where a substitution keeps
        the speed of the moves around it and its outline fades over the
        motion.

        With a ``path``, the scene is rendered there before it is returned,
        in the format its extension names, e.g. ``gif`` or ``mp4``, under
        manim's ``config``. With a ``doctest``, a gif of the docs, the scene
        is baked into pure manim code, see :meth:`to_movie`, checked against
        the ``.py`` beside the gif, and the gif rendered from that code only
        when it changes, see :meth:`~discopy.manim.Movie.doctest`.

        Parameters:
            run_time : The seconds of each move, on average.
            tween : The number of frames of each move that size the canvas.
            path : Where to render the scene, if anywhere.
            easing : ``"rewrite"`` to ease each run of moves between
                substitutions at once, ``"steady"`` to ease the whole rewrite
                at once, ``"move"`` to ease each move.
            background_color : The colour of the scene, manim's if ``None``.
            doctest : The gif of the docs the scene is checked against.
            params : Passed to :meth:`~discopy.utils.RichDisplay.to_manim`.

        Example
        -------
        >>> from discopy.monoidal import Box, Interchanging, Ty
        >>> s0, s1 = Box("s0", Ty(), Ty()), Box("s1", Ty(), Ty())
        >>> loop = Interchanging(s0, s1, left=True)\\
        ...     >> Interchanging(s1, s0, left=True)
        >>> scene = loop.to_manim(run_time=2)  # doctest: +EXTRA
        >>> print(len(scene.animation.animations), scene.animation.run_time)
        2 4.0
        >>> move, _ = scene.animation.animations
        >>> print(scene.animation.rate_func(.5), move.rate_func(.25))
        0.5 0.25
        >>> scene = loop.to_manim(easing="move")  # doctest: +EXTRA
        >>> move, _ = scene.animation.animations
        >>> whole, each = scene.animation.rate_func, move.rate_func
        >>> print(whole(.25), round(each(.25), 3))
        0.25 0.104
        >>> print(scene.camera.background_color.to_hex())  # doctest: +EXTRA
        #FFFFFF
        >>> loop.to_manim(tween=0)
        Traceback (most recent call last):
        ...
        ValueError: tween must be a positive integer, not 0.

        Rendered to a gif of the docs, from its baked code:

        >>> scene = loop.to_manim(run_time=2,  # doctest: +EXTRA
        ...     doctest="docs/_static/rewrite/eckmann-hilton-manim.gif")

        .. image:: /_static/rewrite/eckmann-hilton-manim.gif
            :align: center
        """
        if tween < 1:
            raise ValueError(messages.NOT_TWEEN.format(tween))
        if easing not in ("rewrite", "steady", "move"):
            raise ValueError(messages.NOT_EASING.format(easing))
        # pylint: disable-next=import-outside-toplevel  # it needs manim
        from manim import Succession
        from manim.utils.rate_functions import linear, smootherstep
        # pylint: disable-next=import-outside-toplevel  # it imports this
        from discopy.manim import (
            Canvas, background, bake, render, scene_class)
        moves = self.moves() or [
            partial(laxator, self.dom.to_drawing, self.dom.to_drawing)]
        params.setdefault("smooth_wires", True)
        height, params = self.canvas(self.frames(tween), **params)
        canvas = Canvas(height, background_color, **params)
        with background(background_color):
            mobject = canvas.fit(canvas.draw(moves[0](0)))
        substitutions = [
            isinstance(getattr(move, "__self__", None), Layer)
            and move.__self__.is_substitution for move in moves]
        moves = [move.__self__.to_manim(canvas, easing) if substitution
                 else move for move, substitution in zip(moves, substitutions)]
        groups: list[list[int]] = []  # the runs of moves eased at once
        for k, substitution in enumerate(substitutions):
            if not groups or easing == "move" or easing == "rewrite" and (
                    substitution or substitutions[k - 1]):
                groups.append([])
            groups[-1].append(k)
        times = [run_time] * len(moves)
        lengths = self.lengths(tween) if easing != "move" else []
        for group in groups if lengths else ():
            total = sum(lengths[k] for k in group)
            for k in group if len(group) > 1 and total else ():
                times[k] = run_time * len(group) * lengths[k] / total

        def play(k, rate_func):
            return canvas.move(
                mobject, moves[k], run_time=times[k], rate_func=rate_func)

        def eased(group):
            return Succession(*(play(k, linear) for k in group),
                              rate_func=smootherstep)
        animation = eased(groups[0]) if len(groups) == 1 and easing != "move"\
            else Succession(*(
                play(group[0], smootherstep) if len(group) == 1
                else eased(group) for group in groups), rate_func=linear)
        cls = scene_class(animation, background_color)
        if doctest is not None:
            return bake(cls()).doctest(doctest)
        return cls() if path is None else render(cls, path)

    def to_movie(self, *args, frame_rate: int | None = None,
                 **params) -> Movie:
        """
        The scene of :meth:`to_manim` baked into its frames, see
        :func:`~discopy.manim.bake`, which prints as pure manim code, with
        no import of DisCoPy: the control data of a gif of the docs.

        Parameters:
            args : Passed to :meth:`to_manim`.
            frame_rate : The frames per second, by default
                :data:`~discopy.manim.FRAME_RATE`.
            params : Passed to :meth:`to_manim`.

        Example
        -------
        >>> from discopy.monoidal import Box, Interchanging, Ty
        >>> X = Ty("X")
        >>> rewrite = Interchanging(Box("f", Ty(), X), Box("g", X, Ty()))
        >>> code = rewrite.to_movie(run_time=1).code()  # doctest: +EXTRA
        >>> assert "import discopy" not in code and "from discopy" not in code
        """
        # pylint: disable-next=import-outside-toplevel  # it imports this
        from discopy.manim import FRAME_RATE, bake
        return bake(self.to_manim(*args, **params),
                    FRAME_RATE if frame_rate is None else frame_rate)


def laxator(source: Callable[[], string.Diagram],
            target: Callable[[], string.Diagram], t: float) -> string.Diagram:
    """
    The drawing a fraction ``t`` of the way from ``source()`` to
    ``target()``, two drawings of one diagram, see
    :meth:`~discopy.drawing.string.Diagram.interpolate`, or their
    :meth:`~discopy.drawing.string.Diagram.morph` when their plane graphs
    are not one move apart, e.g. a permutation drawn as one box or as its
    swaps: a move of
    :meth:`Rewrite.moves`, given by the calls that draw its ends, e.g.
    ``partial(layer.frame, 1)``, drawn only when the move is played.

    Parameters:
        source : The call that draws the start.
        target : The call that draws the end.
        t : The fraction of the way, from ``0`` to ``1``.

    Example
    -------
    >>> from discopy.monoidal import Box, Interchanging, Ty
    >>> X = Ty("X")
    >>> step = Interchanging(Box("f", Ty(), X), Box("g", X, Ty()))
    >>> source, target = step.dom.to_drawing, step.cod.to_drawing
    >>> assert laxator(source, target, 1) == step.cod.to_drawing()
    """
    start, end = source(), target()
    try:
        return start.interpolate(end, t)
    except ValueError:
        return start.morph(end, t)


@Rewrite.extend
class Functor(cat.Functor):
    """
    A functor of rewrites, from the rewrites ``dom`` to the rewrites ``cod``,
    i.e. a functor of precategories: ``ob_map`` is a functor on the cells
    one dimension down, the identity by default, and ``ar_map`` sends each
    step to a rewrite from the image of its domain to that of its codomain,
    a step that it does not name being its own image, and the dagger of a
    step the dagger of its image. The image of a layer
    is its context sent by ``ob_map``, see :meth:`Layer.fill`, as many
    times as the longest image of its steps, the ``k``-th with each step
    replaced by the ``k``-th layer of its image, or by the codomain of that
    image once it is done, so that a step whose image is an identity is
    done at once and the steps of a layer stay in parallel.

    This is how a layer of a rewrite of rewrites fills its holes, see
    :meth:`Layer.fill`, as a monoidal functor fills those of a layer of
    diagrams, so that the same code gives every dimension, e.g. a functor
    of rewrites of rewrites with a functor of rewrites as ``ob_map``.

    Parameters:
        ob_map : The functor on the cells one dimension down, if any.
        ar_map : The map from steps to rewrites between their images. A
            dictionary sends the dagger of a step to the dagger of its
            image, a function is called on each step as it is, e.g. on a
            derived step whose dagger has a proof of its own.
        dom : The rewrites the functor maps, those of the domain of
            ``ob_map`` by default.
        cod : The rewrites it maps them to, those of the codomain of
            ``ob_map`` by default.

    Example
    -------
    >>> from discopy.monoidal import Box, Interchanging, Rewrite, Ty
    >>> s0, s1 = Box("s0", Ty(), Ty()), Box("s1", Ty(), Ty())
    >>> step = Interchanging(s0, s1, left=True)
    >>> loop = step >> Interchanging(s1, s0, left=True)
    >>> F = Functor(ar_map={step: loop >> loop.dagger() >> step},
    ...             dom=Rewrite, cod=Rewrite)
    >>> assert (F(step).dom, F(step).cod) == (step.dom, step.cod)
    >>> assert len(F(step).inside) == 5 and F(loop.dagger()) == loop.dagger()

    With a functor on diagrams, e.g. one that doubles a box, each step is
    sent to a rewrite between the images of its boundaries:

    >>> from discopy import monoidal
    >>> G = monoidal.Functor(ar_map={s0: s0 >> s0})
    >>> H = Functor(G, {step: Interchanging(s0 >> s0, s1, left=True)})
    >>> assert H(step).dom == G(step.dom) and H(step).cod == G(step.cod)
    >>> Functor(G, {step: step})(step)
    Traceback (most recent call last):
    ...
    discopy.utils.AxiomError: The image of Interchanging(s0, s1, left=True) \
goes from s0 >> s1 to s1 >> s0, expected from s0 >> s0 >> s1 to s1 >> s0 >> s0.
    """
    dom = cod = Rewrite

    def __init__(self, ob_map=None, ar_map=None, dom=None, cod=None):
        self.lower = ob_map if isinstance(ob_map, cat.Functor) else None
        if self.lower is not None:
            dom = Rewrite[ob_map.dom] if dom is None else dom
            cod = Rewrite[ob_map.cod] if cod is None else cod
        super().__init__(ob_map or (lambda x: x), ar_map, dom, cod)

    def default(self, generator: Step) -> Step:
        """ A step that ``ar_map`` does not name is its own image. """
        return generator

    def __call__(self, other):
        if isinstance(other, Layer):
            images = {}
            for step in other.steps:
                image = self.image(step.dagger()).dagger()\
                    if step.is_dagger and isinstance(
                        self.ar_map.mapping, Mapping) else self.image(step)
                expected = self(step.dom), self(step.cod)
                if (image.dom, image.cod) != expected:
                    raise AxiomError(messages.NOT_AN_IMAGE.format(
                        step, image.dom, image.cod, *expected))
                images[step] = image
            length = max(
                (len(rewrite.inside) for rewrite in images.values()),
                default=1)
            return self.cod(tuple(self.cod.Layer(other.fill(
                lambda step, k=k: images[step].inside[k].context
                if k < len(images[step].inside) else images[step].cod,
                self.lower))
                for k in range(length)), self(other.dom), self(other.cod))
        if isinstance(other, self.dom):
            return self.cod.id(self(other.dom)).then(
                *map(self, other.inside))
        return self.ob_map[other]


class Step[category](cat.Box, Rewrite):
    """
    A step is a generating rewrite from a diagram ``dom`` to a diagram
    ``cod`` with the same domain and codomain, of the ``category`` of
    ``dom`` when not given. It is the rewrite of one layer with one hole,
    its :attr:`hole`, a box named after the step with the step as ``data``.

    A step is drawn by :meth:`frame`. Its subclasses are the steps the axioms
    give, each in the module of its axiom with its own frames, e.g.
    :class:`~discopy.monoidal.Interchanging` and
    :class:`~discopy.braided.BraidSliding`, and a user's own 2-cells. Such a
    subclass takes the category from its arguments, see :meth:`category_of`.

    Parameters:
        name : The name of the step.
        dom : The diagram it rewrites.
        cod : The diagram it rewrites into.
        data : Extra data in the step, default is ``None``.
        is_dagger : Whether the step is reversed.

    Example
    -------
    >>> from discopy.monoidal import Box, Diagram, Rewrite, Ty
    >>> X = Ty("X")
    >>> f, g = Box("f", X, X), Box("g", X, X)
    >>> step = Step("commute", f >> g, g >> f)
    >>> assert isinstance(step, Rewrite) and type(step) is Step[Diagram]
    >>> print(step.dagger(), "|", step.dagger().dom)
    commute[::-1] | g >> f
    >>> Step("wrong", f, Box("h", X, X @ X))
    Traceback (most recent call last):
    ...
    discopy.utils.AxiomError: Expected parallel arrows, got f: X -> X and \
h: X -> X @ X instead.
    """
    @classmethod
    def levels(cls, C) -> tuple[type, ...]:
        """
        The rewrites of the category, of which a step is one.

        >>> from discopy.monoidal import Diagram
        >>> assert Step.levels(Diagram) == (Rewrite[Diagram], )
        """
        return (Rewrite[C], )

    @staticmethod
    def category_of(*args, **kwargs) -> type:
        """ The category of the diagram ``dom``, the second argument. """
        return (args[1] if len(args) > 1 else kwargs["dom"]).ar

    def __new__(cls, *args, **kwargs):
        return object.__new__(cls if cls.category is not None
                              else cls[cls.category_of(*args, **kwargs)])

    # pylint: disable-next=too-many-arguments,too-many-positional-arguments
    def __init__(self, name: str, dom: monoidal.Diagram,  # cat.Box's
                 cod: monoidal.Diagram, data=None, is_dagger=False):
        cat.Box.__init__(  # its objects are diagrams, not cat.Ob
            self, name, dom, cod,  # ty: ignore[invalid-argument-type]
            data, is_dagger)
        if (self.dom.dom, self.dom.cod) != (self.cod.dom, self.cod.cod):
            raise AxiomError(messages.NOT_PARALLEL.format(*(
                f"{d}: {d.dom} -> {d.cod}" for d in (self.dom, self.cod))))

    @cached_property
    def hole(self) -> cat.Box:
        """
        The box named after the step with the step as ``data``, built when
        the step is first used as a rewrite, its ``data`` set once built so
        that a category whose boxes read their data as an array, e.g.
        tensors, does not read the step as one.

        >>> from discopy.monoidal import Box, Ty
        >>> X = Ty("X")
        >>> step = Step("s", Box("f", X, X), Box("g", X, X))
        >>> assert step.hole.data is step and step.hole.dom == X
        """
        hole = self.dom.ar.Box(str(self), self.dom.dom, self.dom.cod)
        hole.data = self
        return hole

    @property
    def inside(self) -> tuple[Layer, ...]:
        """
        The layers of the step, one with its :attr:`hole` by default.

        >>> from discopy.monoidal import Box, Ty
        >>> X = Ty("X")
        >>> step = Step("s", Box("f", X, X), Box("g", X, X))
        >>> assert step.inside == (Layer(step.hole), )
        """
        if "layers" not in vars(self):
            self.layers = (Layer[self.category](self.hole), )
        return self.layers

    @inside.setter
    def inside(self, layers: tuple):
        if layers[:1] != (self, ):
            self.layers = layers

    @property
    def free_symbols(self) -> "set[sympy.Symbol]":
        """
        The free symbols of the step's data and of its fields that are
        diagrams.

        >>> from sympy.abc import phi  # doctest: +EXTRA
        >>> from discopy.monoidal import Box, Interchanging, Ty
        >>> X = Ty("X")
        >>> assert Interchanging(Box("f", X, X, data=phi), Box("g", X, X))\\
        ...     .free_symbols == {phi}
        """
        return super().free_symbols.union(*(
            arrow.free_symbols for value in self.fields().values()
            for arrow in (value if isinstance(value, tuple) else (value, ))
            if isinstance(arrow, cat.Arrow)))

    def subs(self, *args) -> cat.Box:
        """
        The step with a substitution in its data and in each of its fields
        that is a diagram or a tuple of them, e.g. the boxes of an
        interchanger or the arguments of a :class:`Peirce inference
        <discopy.peirce.alpha.Inference>`.

        >>> from sympy.abc import phi  # doctest: +EXTRA
        >>> from discopy.monoidal import Box, Interchanging, Ty
        >>> X = Ty("X")
        >>> f, g = Box("f", X, X, data=phi), Box("g", X, X)
        >>> assert Interchanging(f, g).subs(phi, 1)\\
        ...     == Interchanging(Box("f", X, X, data=1), g)
        """
        return self.map_fields(lambda arrow: arrow.subs(*args))(
            super().subs(*args))

    def lambdify(self, *symbols: "sympy.Symbol", **kwargs) -> Callable:
        """
        The function from values of the ``symbols`` to the step substituted
        with them, as :meth:`subs` substitutes.

        >>> from sympy.abc import phi  # doctest: +EXTRA
        >>> from discopy.monoidal import Box, Interchanging, Ty
        >>> X = Ty("X")
        >>> f, g = Box("f", X, X, data=phi), Box("g", X, X)
        >>> assert Interchanging(f, g).lambdify(phi)(1)\\
        ...     == Interchanging(Box("f", X, X, data=1), g)
        """
        step = super().lambdify(*symbols, **kwargs)
        fields = self.map_fields(
            lambda arrow: arrow.lambdify(*symbols, **kwargs))
        return lambda *xs: fields(step(*xs), lambda field: field(*xs))

    def map_fields(self, method: Callable) -> Callable:
        """
        The function that rebuilds a step with ``method`` applied to each
        of the fields of this one that is a diagram or a tuple of them,
        passed through ``then``, the identity by default, see :meth:`subs`.

        >>> from discopy.monoidal import Box, Interchanging, Ty
        >>> X = Ty("X")
        >>> step = Interchanging(Box("f", X, X), Box("g", X, X))
        >>> assert step.map_fields(lambda arrow: arrow)(step) == step
        """
        def mapped(value):
            if isinstance(value, cat.Arrow):
                return method(value)
            return tuple(method(x) if isinstance(x, cat.Arrow) else x
                         for x in value)
        fields = {name: mapped(value) for name, value in self.fields().items()
                  if isinstance(value, cat.Arrow) or isinstance(value, tuple)
                  and any(isinstance(x, cat.Arrow) for x in value)}

        def rebuild(step, then=lambda field: field):
            return step.rebuild(**{
                name: then(value) if not isinstance(value, tuple)
                else tuple(then(x) if callable(x) else x for x in value)
                for name, value in fields.items()})
        return rebuild

    @cached_property
    def morphing(self) -> Callable[[float], string.Diagram]:
        """
        The :meth:`~discopy.drawing.string.Diagram.morphing` from the drawing
        of the domain to that of the codomain, the frames of a substitution,
        see :meth:`frame`.

        >>> from discopy.monoidal import Box, Ty
        >>> X = Ty("X")
        >>> f, g = Box("f", X, X), Box("g", X, X)
        >>> assert Step("s", f, g >> f).morphing(1) == (g >> f).to_drawing()
        """
        return self.dom.to_drawing().morphing(self.cod.to_drawing())

    @property
    def is_substitution(self) -> bool:
        """
        Whether the step has no move of its own to draw: its class does not
        define :meth:`frame` and its diagrams are not one interchanger or
        one slide apart, see
        :meth:`~discopy.drawing.string.Diagram.interpolate`, so it substitutes
        its domain by its codomain, see :meth:`Layer.to_manim`.

        >>> from discopy.monoidal import Box, Interchanging, Ty
        >>> X = Ty("X")
        >>> f, g = Box("f", X, X), Box("g", X, X)
        >>> assert Step("s", f, g >> f).is_substitution
        >>> step = Interchanging(f, g)
        >>> assert not Step("s", step.dom, step.cod).is_substitution
        """
        if type(self).frame is not Step.frame:
            return False
        try:
            self.dom.to_drawing().interpolate(self.cod.to_drawing(), 0)
        except ValueError:
            return True
        return False

    def frame(self, t: float) -> string.Diagram:
        """
        The drawing a fraction ``t`` of the way from ``dom`` to ``cod``, by
        :meth:`~discopy.drawing.string.Diagram.interpolate` when they are one
        interchanger or one slide apart, else their
        :meth:`~discopy.drawing.string.Diagram.morph`, which moves what the two
        drawings share, shrinks what goes and grows what comes, see
        :attr:`is_substitution`.

        Parameters:
            t : The fraction of the way, from ``0`` to ``1``.

        >>> from discopy.monoidal import Box, Ty
        >>> X = Ty("X")
        >>> f, g = Box("f", X, X), Box("g", X, X)
        >>> step = Step("s", f, g >> f)
        >>> assert step.frame(0) == f.to_drawing()
        >>> assert step.frame(1) == (g >> f).to_drawing()
        >>> assert step.frame(.5) not in (step.frame(0), step.frame(1))
        """
        try:
            return self.dom.to_drawing().interpolate(self.cod.to_drawing(), t)
        except ValueError:
            return self.morphing(t)

    @property
    def caption(self) -> str:
        """
        The name of the step in a frame of an animation, see
        :meth:`Rewrite.to_gif`: its name, without its arguments, words apart.

        >>> from discopy.monoidal import Box, Diagram, Interchanging, Ty
        >>> X = Ty("X")
        >>> print(Interchanging(Box("f", X, X), Box("g", X, X)).caption)
        Interchanging
        >>> f, g = Box("f", X, X), Box("g", X, X)
        >>> assert Diagram.Inequation(f, g).caption == ""
        """
        return (self.name or "").split("(")[0].replace("_", " ")


class Substitution[category](Step):
    """
    The step that rewrites a diagram ``dom`` into a diagram ``cod`` with the
    same boundary at once, e.g. the left side of a rule into its right side
    in the block where :meth:`~discopy.monoidal.Diagram.gather` brought it,
    a step of the rewrites of the ``category``, that of ``dom`` when not
    given. The boxes it keeps are the pairs ``kept`` of the index of a box
    of ``dom`` and of the same box in ``cod``, its ``data``: the others of
    ``dom`` are substituted by the others of ``cod``, and it is named after
    those of ``dom`` that are not structural, e.g. not cups, caps or swaps.

    Parameters:
        dom : The diagram before.
        cod : The diagram after, with the same boundary.
        kept : The indices of each box kept, in ``dom`` and in ``cod``.

    Example
    -------
    >>> from discopy.symmetric import Box, Swap, Ty
    >>> X = Ty("X")
    >>> f, g = Box("f", X @ X, X), Box("g", X, X)
    >>> step = Substitution(
    ...     Swap(X, X) >> Swap(X, X) >> f >> g, f >> g, ((2, 0), (3, 1)))
    >>> print(step, "|", step.dagger())
    Substitution() | Substitution()
    >>> print(Substitution(f >> g, f >> g @ X[:0], ((0, 0), )))
    Substitution(g)
    >>> assert step.dagger().dagger() == step
    >>> assert step.frame(0) == step.dom.to_drawing()
    >>> assert step.frame(1) == step.cod.to_drawing()

    A step that substitutes no box is checked to be an equation of
    hypergraphs, e.g. permutations fused or split:

    >>> Substitution(Swap(X, X), Swap(X, X).id(X @ X))
    Traceback (most recent call last):
    ...
    discopy.utils.AxiomError: Swap(X, X) and Id(X @ X) substitute no box but \
differ as hypergraphs: not an exact move.
    """
    serialised_attrs = ("dom", "cod", "kept")

    @classmethod
    def levels(cls, C) -> tuple[type, ...]:
        """
        The steps of the category, of which a substitution is one.

        >>> from discopy.monoidal import Diagram
        >>> assert Substitution.levels(Diagram) == (Step[Diagram], )
        """
        return (Step[C], )

    def __init__(self, dom: monoidal.Diagram, cod: monoidal.Diagram,
                 kept: tuple[tuple[int, int], ...] = ()):
        self.kept = tuple(map(tuple, kept))
        for j, k in self.kept:
            if dom.boxes[j] != cod.boxes[k]:
                raise AxiomError(
                    f"Box {j} of {dom} is not box {k} of {cod}.")
        kept_boxes = {j for j, _ in self.kept}
        names = ", ".join(
            str(box) for j, box in enumerate(dom.boxes)
            if j not in kept_boxes and not isinstance(box, cat.Structural))
        substituted = [
            box for boxes, kept in ((dom.boxes, kept_boxes), (
                cod.boxes, {k for _, k in self.kept}))
            for j, box in enumerate(boxes)
            if j not in kept and not isinstance(box, cat.Structural)]
        if not substituted and dom.to_hypergraph() != cod.to_hypergraph():
            raise AxiomError(messages.NOT_EXACT.format(dom, cod))
        Step.__init__(
            self, f"Substitution({names})", dom, cod, data=self.kept)

    def dagger(self) -> Substitution:
        return type(self)(self.cod, self.dom, tuple(
            (k, j) for j, k in self.kept))

    def frame(self, t: float) -> string.Diagram:
        """
        The drawing of ``dom`` shrinking until half way, then of ``cod``
        growing: every node moves in a straight line, those of the boxes
        substituted to the middle of the drawing at half way, the boundary
        and the boxes kept to half way between where they are in ``dom``
        and where they are in ``cod``. With no box kept, the drawing is
        flat at half way, its height zero, so that the diagram around it
        closes up, as round a snake that the dagger of
        :class:`~discopy.rigid.Snaking` yanks.

        Parameters:
            t : The fraction of the way, from ``0`` to ``1``.

        Example
        -------
        >>> from discopy.monoidal import Box, Ty
        >>> X = Ty("X")
        >>> f, g = Box("f", X, X), Box("g", X, X)
        >>> step = Substitution(f >> f, g)
        >>> middle = step.frame(.5)
        >>> middle.height, sorted({p.y for p in middle.positions.values()})
        (0.0, [0.0])
        >>> assert step.frame(.49).height < .1 * step.frame(0).height
        """
        ends = (self.dom.to_drawing(), self.cod.to_drawing())
        pairs = (dict(self.kept), {k: j for j, k in self.kept})
        heights = [end.height or 1 for end in ends]
        height = sum(heights) / 2 if self.kept else 0.

        def partner(node, side):
            j = node.data.get("j")
            if j is None:
                return node
            return None if j not in pairs[side] else Node(
                node.kind, **dict(node.data, j=pairs[side][j]))

        def flat(point, side):
            return point if self.kept\
                else Point(point.x, point.y / heights[side] * height)
        middles = [{
            node: between(flat(p, side), flat(
                ends[1 - side].positions[other], 1 - side), .5)
            for node, p in ends[side].positions.items()
            if (other := partner(node, side)) is not None}
            for side in range(2)]
        points = [p for side in range(2)
                  for node, p in ends[side].positions.items()
                  if node not in middles[side]]\
            or list(middles[0].values()) or [Point(0, 0)]
        centre = Point(sum(p.x for p in points) / len(points), height / 2)
        side, s = (0, 2 * t) if t < .5 else (1, 2 - 2 * t)
        result = ends[side].relabel_nodes(positions={
            node: between(p, middles[side].get(node, centre), s)
            for node, p in ends[side].positions.items()}).resized(*ends, t)
        result.height = (1 - s) * ends[side].height + s * height
        return result


class Inequation[category](testable.Inequation, Step):
    """
    An inequation of diagrams of the ``category``, its terms parallel: a
    step from its first term to its last, e.g. the instance of a law, see
    :meth:`~discopy.testable.Axiom.instance`, named after it. A chain ``a <=
    b <= c`` of more than two terms is read as the :class:`Rewrite` of one
    step between each two neighbouring terms. Its dagger is the reversed
    inequation, a step from the larger term to the smaller read with
    ``>=``, sound where the order is reversed, e.g. inside a cut, see
    :mod:`~discopy.peirce.alpha`. Its equality and hash are those of an
    :class:`~discopy.testable.Inequation`, which counts the name.

    Each category of diagrams has its own, its ``Inequation``, and its
    ``Equation`` is the special case, see :class:`Equation`.

    Parameters:
        terms : The terms of the inequation, from its domain to its
            codomain.
        symbol : The symbol between each pair of terms.
        symbols : The symbols between each pair of consecutive terms.
        up_to : The function up to which the terms are compared.
        name : The name of the inequation, e.g. that of a law.
        is_dagger : Whether it is read backwards.

    Example
    -------
    >>> from discopy.monoidal import Box, Diagram, Ty
    >>> X = Ty("X")
    >>> f, g = Box("f", X, X), Box("g", X, X)
    >>> step = Diagram.Inequation(f, g, name="f <= g")
    >>> print(step, "|", step.dom, "|", step.cod)
    Inequation(f, g, name='f <= g') | f | g
    >>> print(repr(step.dagger().symbols), step.dagger().dom)
    ('>=',) g
    >>> assert step.dagger().dagger() == step != step.dagger()
    >>> Diagram.Inequation(f, Box("h", X, X @ X))
    Traceback (most recent call last):
    ...
    discopy.utils.AxiomError: Expected parallel arrows, got f: X -> X and \
h: X -> X @ X instead.
    """
    serialised_attrs = ("*terms", "name", "is_dagger")
    dagger_symbol = ">="

    @classmethod
    def levels(cls, C) -> tuple[type, ...]:
        """ The steps of the category, of which an inequation is one. """
        return (Step[C], )

    @staticmethod
    def category_of(*args, **kwargs) -> type:
        """ The category of the first term. """
        return (args[0] if args else kwargs["terms"][0]).ar

    # pylint: disable-next=too-many-arguments
    def __init__(self, *terms, symbol=None, symbols=None, up_to=None,
                 name: str | None = None, is_dagger=False):
        if symbol is None and is_dagger:
            symbol = self.dagger_symbol
        testable.Inequation.__init__(
            self, *terms, symbol=symbol, symbols=symbols, up_to=up_to,
            name=name)
        Step.__init__(self, name or "", terms[0], terms[-1],
                      is_dagger=is_dagger)
        self.name = name

    @property
    def inside(self) -> tuple[Layer, ...]:
        if "layers" not in vars(self) and len(self.terms) > 2:
            self.layers = tuple(Layer[self.category](self[i].hole)
                                for i in range(len(self.terms) - 1))
        return Step.inside.fget(self)

    @inside.setter
    def inside(self, layers: tuple):
        Step.inside.fset(self, layers)

    @property
    def root(self) -> type[Inequation]:
        """ The ``Inequation`` or ``Equation`` of the category. """
        return self.category.Equation if isinstance(self, testable.Equation)\
            else self.category.Inequation

    def instantiate(self, law, *args, name: str, is_dagger=False):
        """
        Initialise a subclass as the instance of ``law`` at ``args``, read
        backwards when ``is_dagger``, e.g. an interchanger of
        ``interchanging``, with a ``name`` of its own.
        """
        instance = law.instance(*args)
        terms = instance.terms
        self.root.__init__(
            self, *(terms[::-1] if is_dagger else terms), name=name,
            is_dagger=is_dagger)
        instance.with_up_to(self)

    def __eq__(self, other):
        """
        Equal to an inequation as one, see
        :meth:`~discopy.testable.Inequation.__eq__`, and to a rewrite of
        which it is the generator, as a step is to the rewrite of its hole.

        >>> from discopy.monoidal import Box, Interchanging, Rewrite, Ty
        >>> X = Ty("X")
        >>> step = Interchanging(Box("f", X, X), Box("g", X, X))
        >>> assert Rewrite.id(step.dom) >> step == step != step.dagger()
        >>> assert len({step, Rewrite.id(step.dom) >> step}) == 1
        """
        if isinstance(other, Rewrite)\
                and not isinstance(other, testable.Inequation):
            other = other.generator
        return self.equality(other)

    equality = testable.Inequation.__eq__
    __hash__ = testable.Inequation.__hash__

    def setoid(self):
        """ Itself, so that a rewrite it generates is equal to it. """
        return self

    def __bool__(self):
        """
        Whether each term comes before the next, compared unfolded, see
        :meth:`~discopy.cat.Arrow.unfold`, so that a functor box equals the
        image of its arg, and backwards when reversed.

        >>> from discopy.monoidal import Box, Diagram, Functor, Ty
        >>> X = Ty("X")
        >>> f, g = Box("f", X, X), Box("g", X, X)
        >>> F = Functor(lambda x: x, {f: g >> g})
        >>> assert Diagram.Equation(F[f], F(f))
        """
        step = self.dagger() if self.is_dagger else self
        terms = [term.unfold() for term in step.terms]
        terms = terms if step.up_to is None else list(map(step.up_to, terms))
        return all(map(step.order, terms, terms[1:]))

    __str__ = testable.Inequation.__str__

    def __repr__(self):
        result = testable.Inequation.__repr__(self)
        return result if not self.is_dagger\
            else result[:-1] + ", is_dagger=True)"

    def __getitem__(self, key):
        """
        The step between the terms ``key`` and ``key + 1`` of a chain, else
        the slice of a step, e.g. its dagger ``[::-1]``.

        >>> from discopy.markov import Diagram, Ty
        >>> chain = Diagram.copy_counitality.instance(Ty("X"))
        >>> assert chain[1].terms == chain[-1].terms == chain.terms[1:]
        """
        if isinstance(key, int) and len(self.terms) > 2:
            key = range(len(self.terms) - 1)[key]
            a, b = self.terms[key:key + 2]
            return self.with_up_to(self.root(
                a, b, symbol=self.symbols[key], name=self.name,
                is_dagger=self.is_dagger))
        return super().__getitem__(key)

    def dagger(self) -> Inequation:
        reverse = {self.symbol: self.dagger_symbol,
                   self.dagger_symbol: self.symbol}
        return self.with_up_to(type(self)(
            *self.terms[::-1], name=self.name, is_dagger=not self.is_dagger,
            symbols=tuple(reverse.get(s, s) for s in reversed(self.symbols))))

    def with_up_to(self, other: Inequation) -> Inequation:
        """ The ``other`` step compared up to what this one is. """
        if "up_to" in vars(self):
            other.up_to = self.up_to
        return other


def termwise(up_to: Callable[[cat.Arrow], Hashable]
             ) -> Callable[[cat.Arrow], Hashable]:
    """
    Lift a quotient of arrows to their formal sums: a sum of one term goes to
    the image of that term, any other to the multiset of the images of its
    terms, so that sums compare up to the order of their terms, e.g. as
    hypergraphs, which cannot encode one. When an image is not hashable,
    e.g. a box holding an array, the multiset is a list whose equality
    matches its images pairwise by ``==``.

    Parameters:
        up_to : The quotient of an arrow with no sum, e.g. its hypergraph.

    Example
    -------
    >>> from discopy.cat import Arrow, Box, Ob
    >>> X, Y = Ob("X"), Ob("Y")
    >>> f, g = Box("f", X, Y), Box("g", X, Y)
    >>> up_to = termwise(lambda arrow: arrow)
    >>> assert f + g != g + f and up_to(f + g) == up_to(g + f)
    >>> assert up_to(f + g) != up_to(f + f)
    >>> assert up_to(f + Arrow.zero(X, Y)) == up_to(f) == f
    >>> h, k = (Box(name, X, Y, data=[name]) for name in "hk")
    >>> assert up_to(h + k) == up_to(k + h) != up_to(h + h)
    >>> assert not up_to(h + k) != up_to(k + h)
    """
    class Multiset(list):
        """ A list equal to another with the same elements by ``==``. """
        def __eq__(self, other):
            rest = list(other)
            for x in self:
                match = next((i for i, y in enumerate(rest) if x == y), None)
                if match is None:
                    return False
                del rest[match]
            return not rest

        def __ne__(self, other):
            return not self == other

        __hash__ = None

    def quotient(arrow: cat.Arrow) -> Hashable:
        if not isinstance(arrow, cat.Sum):
            return up_to(arrow)
        if len(arrow.terms) == 1:
            return quotient(arrow.terms[0])
        images = list(map(quotient, arrow.terms))
        try:
            return frozenset(Counter(images).items())
        except TypeError:
            return Multiset(images)
    return quotient


class Equation[category](testable.Equation, Inequation):
    """
    An equation of diagrams of the ``category``, its terms parallel: the
    :class:`Inequation` whose order is ``==``, so that its dagger is an
    equation too. It is the ``Equation`` of each category of diagrams,
    e.g. :class:`~discopy.monoidal.Equation`, which draws.

    Example
    -------
    >>> from discopy.markov import Diagram, Ty
    >>> X = Ty("X")
    >>> chain = Diagram.copy_counitality.instance(X)
    >>> assert isinstance(chain, Diagram.Equation)
    >>> assert isinstance(chain, Diagram.Inequation)
    >>> for layer in chain.inside: print(*layer.steps[0].terms, sep=" | ")
    Copy(X) >> Cofunction(X @ X, [1]) | Id(X)
    Id(X) | Copy(X) >> Cofunction(X @ X, [0])
    >>> step = Diagram.copy_cocommutativity.instance(X)
    >>> print(step.dagger(), "|", step.dagger().caption)
    Equation(Copy(X), Copy(X) >> Swap(X, X), name='copy_cocommutativity') \
| copy cocommutativity
    >>> assert step.dagger().dagger() == step != step.dagger()

    The equations and inequations of the rewrites of a category are its
    3-cells, as those of its diagrams are its 2-cells:

    >>> R = Diagram.Rewrite
    >>> assert R.Equation is Equation[R] and R.Inequation is Inequation[R]

    e.g. the Eckmann-Hilton argument, a 3-cell between the two ways of
    interchanging two scalars:

    >>> from discopy.monoidal import Box, Interchanging, Rewrite, Ty
    >>> s0, s1 = Box("s0", Ty(), Ty()), Box("s1", Ty(), Ty())
    >>> left = Interchanging(s0, s1, left=True)
    >>> right = Interchanging(s0, s1)
    >>> eh = Rewrite.Equation(left, right, name="eh")
    >>> assert (eh.dom, eh.cod) == (left, right) and not eh
    """
    dagger_symbol = "="
    up_to = staticmethod(termwise(lambda arrow: arrow))

    @classmethod
    def levels(cls, C) -> tuple[type, ...]:
        """ The inequations of the category, of which an equation is one.
        """
        return (C.Inequation, )

    __eq__ = Inequation.__eq__
    equality = testable.Equation.__eq__
    __hash__ = testable.Equation.__hash__


Rewrite.factory(Equation)
