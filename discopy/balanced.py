# -*- coding: utf-8 -*-

"""
The free `balanced category
<https://ncatlab.org/nlab/show/balanced+monoidal+category>`_, i.e. diagrams
with braids and a twist.

Summary
-------

.. autosummary::
    :template: class.rst
    :nosignatures:
    :toctree:

    Ty
    Nat
    Diagram
    Box
    BraidWord
    Braid
    Twist
    Ribbon
    DualRailBraid
    DualRailTwist
    Sum
    Functor
    TermBase
    Variable
    Constant
    Application
    Kappa
    Let
    Equation

.. admonition:: Functions

    .. autosummary::
        :template: function.rst
        :nosignatures:
        :toctree:

        double_rail

The dual rail encoding :meth:`Diagram.to_braided` doubles every wire of a
balanced diagram into its two rails, see :meth:`Diagram.DualRail` and
:func:`double_rail`.
"""

from __future__ import annotations

from copy import copy
from dataclasses import dataclass

from discopy import config, monoidal, braided, combinatorial, messages
from discopy import cospan
from discopy.abc import BalancedCategory, FeedbackCategory
from discopy.cat import category, kappa_calculus, Structural
from discopy.monoidal import (  # noqa: F401  pylint: disable=unused-import
    Colour)
from discopy.utils import export, factory_name, assert_isatomic


@dataclass(frozen=True)
class Ribbon(Colour):
    """
    The coloured region between the two rails of a ribbon in the dual rail
    drawing of a balanced or ribbon diagram, see :func:`double_rail`. Like
    any :class:`~discopy.monoidal.Colour` it fills the region between the two
    wires on either side of it; it also carries the ``width`` of the ribbon,
    i.e. how far apart its two rails are drawn. Taking the adjoint of a
    doubled type swaps the sides of each object, so the two rails stay one
    colour region when their order is reversed.

    Parameters:
        name : The colour filling the inside of the ribbon, ``"gray"`` by
            default with the back of a twisting ribbon filled dark gray.
        label : An optional label for the drawing legend.
        width : The gap between the two rails, defaults to the
            ``ribbon_width`` in :data:`~discopy.config.DRAWING_DEFAULT`.

    Example
    -------
    >>> assert Ribbon() == Ribbon("gray", width=0.25)
    """
    serialised_attrs = ("name", "label", "width")
    name: str = "gray"
    width: float | None = None

    def __post_init__(self):
        super().__post_init__()
        if self.width is None:
            object.__setattr__(
                self, "width", config.DRAWING_DEFAULT["ribbon_width"])

    def __repr__(self):
        label = "" if self.label is None else f", label={self.label!r}"
        return factory_name(type(self))\
            + f"({self.name!r}{label}, width={self.width})"

    def to_tree(self):
        return dict(super().to_tree(), width=self.width)

    @classmethod
    def from_tree(cls, tree):
        return cls(tree["name"], label=tree.get("label"),
                   width=tree["width"])


def double_rail(
        typ: monoidal.Ty, width: float | None = None, colour="gray"
) -> monoidal.Ty:
    """
    Doubles every object of a type into the two rails of a ribbon, i.e. two
    copies of the object with a shared :class:`Ribbon` as the colour region
    between them, carrying the colour and the width of the ribbon.

    Parameters:
        typ : The type to double.
        width : The gap between the two rails, defaults to the ``ribbon_width``
            in :data:`~discopy.config.DRAWING_DEFAULT`.
        colour : The name of the colour filling the inside of each ribbon,
            or a function from object to colour name.
    """
    rails = []
    for ob in typ.inside:
        left, right = copy(ob), copy(ob)
        left.cod = right.dom = Ribbon(
            colour(ob) if callable(colour) else colour, width=width)
        rails += [left, right]
    return type(typ)(*rails)


@category
class Diagram(braided.Diagram, BalancedCategory):
    """
    A balanced diagram is a braided diagram with :class:`Twist`, see
    :mod:`~discopy.feedback.balanced` for the traced ones.

    Parameters:
        inside(Layer) : The layers inside the diagram.
        dom (Ty) : The domain of the diagram, i.e. its input.
        cod (Ty) : The codomain of the diagram, i.e. its output.
    """
    twist_sliding = BalancedCategory.twist_sliding.failing(
        messages.FREE_TWIST)

    @classmethod
    def DualRail(  # pylint: disable=invalid-name  # a functor, as upstream
            cls, width: float | None = None, colour="gray"
    ) -> monoidal.Functor:
        """
        The dual rail encoding of the category, a functor to itself doubling
        every object into the two rails of a ribbon, see :func:`double_rail`,
        every box into the ``DualRail`` factory named after its class or the
        first of its bases that has one, on the rails of its fields, e.g. a
        :class:`Braid` into a single :class:`DualRailBraid` crossing two
        ribbons as a whole, else into a box of the same name on its rails. A
        plumbing box goes to the dual rail of its generators, unless it gives
        its own image with ``to_rails``.

        It sends a braid or a twist to a box rather than to the same structure,
        so it is a monoidal functor and not a balanced one, which its maps
        determine and which composes as any other. In a feedback category it
        is a feedback functor, so that a trace goes to a trace.

        Parameters:
            width : The gap between the two rails of each ribbon, defaults
                to the ``ribbon_width`` of
                :data:`~discopy.config.DRAWING_DEFAULT`.
            colour : The name of the colour filling the inside of each ribbon
                (or a function from object to colour name).

        Example
        -------
        >>> X, Y = map(Ty, "XY")
        >>> F, G = Diagram.DualRail(), Diagram.DualRail(colour="red")
        >>> assert F(Braid(X, Y)) == DualRailBraid(F(X), F(Y))
        >>> assert F(Twist(X)) == DualRailTwist(F(X))
        >>> assert F(Box("f", X, Y)) == Box("f", F(X), F(Y))
        >>> f = Braid(X, Y) >> Twist(Y) @ X
        >>> assert (F >> G)(f) == G(F(f)) and len(G(F(X))) == 4
        """
        width = config.DRAWING_DEFAULT["ribbon_width"]\
            if width is None else width
        level, functor = cls.ar, monoidal.Functor
        if issubclass(level, FeedbackCategory):
            from discopy.feedback.monoidal import Functor as functor

        def image(box) -> monoidal.Diagram:
            if hasattr(box, "to_generators"):
                return rails(box.to_generators())
            if hasattr(box, "to_rails"):
                return box.to_rails(rails)
            fields = (getattr(box, attr) for attr in box.serialised_attrs)
            for base in type(box).__mro__:
                if hasattr(level, factory := "DualRail" + base.__name__):
                    return getattr(level, factory)(*(
                        rails(x) if isinstance(x, monoidal.Ty) else x
                        for x in fields))
            return level.Box(box.name, rails(box.dom), rails(box.cod),
                             is_dagger=box.is_dagger)
        rails = functor(
            ob_map=lambda x: level.ob(*double_rail(x, width, colour).inside),
            ar_map=image, dom=level, cod=level)
        return rails

    @classmethod
    def twist(cls, dom: monoidal.Ty) -> Diagram:
        """
        The twist on an object.

        Parameters:
            dom : The domain of the twist.

        Note
        ----
        This calls :attr:`Twist`.
        """
        if len(dom) == 0:
            return cls.id()
        return cls.braid(dom[0], dom[1:])\
            >> cls.twist(dom[1:]) @ cls.Twist(dom[0])\
            >> cls.braid(dom[1:], dom[0])

    def to_braided(self, width: float | None = None, colour="gray"):
        """
        The dual rail encoding of a diagram, see :meth:`DualRail`: it doubles
        every object and sends the twist to its two rails crossing twice. It
        lands in balanced :class:`Diagram`, as the dual rail of a ribbon
        diagram lands in ribbon diagrams.

        Parameters:
            width : The width of a ribbon, i.e. the gap between the two wires
                encoding each object, defaults to the ``ribbon_width`` in
                :data:`~discopy.config.DRAWING_DEFAULT`. Set to ``0`` to return
                the diagram as is, i.e. without doubling it into dual rails.
            colour : The name of the colour filling the inside of each ribbon
                (or a function from object to colour name), passed on to
                :func:`double_rail`.

        Example
        -------

        >>> X = Ty("X")
        >>> braided_twist = Diagram.twist(X).to_braided()

        >>> from discopy.drawing import side_by_side
        >>> side_by_side(Twist(X), braided_twist, symbol="$\\\\mapsto$").draw(
        ...     wire_labels=False,
        ...     doctest="docs/_static/balanced/twist_dual_rail.svg")

        .. image:: /_static/balanced/twist_dual_rail.svg
        """
        width = config.DRAWING_DEFAULT["ribbon_width"]\
            if width is None else width
        return self if not width else self.DualRail(width, colour)(self)


@Diagram.factory
class DualRailBraid(Structural, Diagram.Box):
    """
    The crossing of two ribbons in the dual rail encoding of a swap.

    Unlike the braid of the doubled types (which decomposes into four wire
    crossings via the hexagon equation), this box is drawn as the two ribbons
    crossing as a whole. It is only used by :meth:`Diagram.to_braided`.

    Parameters:
        left : The ribbon (doubled type) on the top left and bottom right.
        right : The ribbon on the top right and bottom left.
        is_dagger (bool) : Which ribbon goes over the other.
    """
    serialised_attrs = ("left", "right", "is_dagger")

    def __init__(self, left: monoidal.Ty, right: monoidal.Ty, is_dagger=False):
        self.left, self.right = left, right
        name = type(self).__name__ + f"({left}, {right})"
        Diagram.Box.__init__(
            self, name, left @ right, right @ left,
            is_dagger=is_dagger, draw_as_dual_rail_braid=True)

    def __repr__(self):
        str_is_dagger = ", is_dagger=True" if self.is_dagger else ""
        return factory_name(type(self))\
            + f"({self.left!r}, {self.right!r}{str_is_dagger})"

    def dagger(self):
        return type(self)(self.right, self.left, not self.is_dagger)


@Diagram.factory
class DualRailTwist(Structural, Diagram.Box):
    """
    The twist of a ribbon in the dual rail encoding, i.e. its two rails
    crossing each other twice. It is only used by :meth:`Diagram.to_braided`.

    Parameters:
        dom : The ribbon (doubled type) being twisted.
        is_dagger (bool) : Which way the rails twist.
    """
    serialised_attrs = ("dom", "is_dagger")

    def __init__(self, dom: monoidal.Ty, is_dagger=False):
        name = type(self).__name__ + f"({dom})"
        Diagram.Box.__init__(
            self, name, dom, dom,
            is_dagger=is_dagger, draw_as_dual_rail_twist=True)

    def __repr__(self):
        str_is_dagger = ", is_dagger=True" if self.is_dagger else ""
        return factory_name(type(self)) + f"({self.dom!r}{str_is_dagger})"

    def dagger(self):
        return type(self)(self.dom, not self.is_dagger)


@Diagram.factory(BalancedCategory.atomic_twist)
class Twist(Structural, Diagram.Box):
    """
    The twist on atomic type :code:`dom`.

    Parameters:
        dom : the domain of the twist.
        is_dagger (bool) : Whether this is the inverse twist.

    Important
    ---------
    :class:`Twist` is only defined for atomic types (i.e. of length 1).
    For complex types, use :meth:`Diagram.twist` instead.
    """
    serialised_attrs = ("dom", "is_dagger")

    @property
    def premises(self) -> dict[str, monoidal.Ty]:
        """
        The atom the twist is the :attr:`rule` of.

        Example
        -------
        >>> twist = Twist(Ty("X"))
        >>> assert twist.rule(**twist.premises) == twist
        """
        return {"x": self.dom}
    drawing_name = "Twist"

    def __init__(self, dom: monoidal.Ty, is_dagger=False):
        assert_isatomic(dom, monoidal.Ty)
        name = type(self).__name__ + f"({dom})"
        Diagram.Box.__init__(self, name, dom, dom, is_dagger=is_dagger)

    @classmethod
    # pylint: disable-next=arguments-differ  # drawn with no boundary
    def strategy(cls, *, types=None):
        """
        Generate the twist of an atomic type, or its inverse.

        Parameters:
            types : The strategy to draw the types from, see
                :meth:`atomic_strategy`.
        """
        from hypothesis import strategies as st

        return st.builds(cls, cls.atomic_strategy(types), st.booleans())

    def dagger(self):
        return type(self)(self.dom, not self.is_dagger)


@Diagram.extend
class Functor(braided.Functor):
    """
    A balanced functor is a braided functor that twists.

    Parameters:
        ob_map (Mapping[monoidal.Ty, monoidal.Ty]) :
            Map from :class:`monoidal.Ty` to :code:`cod.ob`.
        ar_map (Mapping[Box, Diagram]) : Map from :class:`Box` to :code:`cod`.
        cod (~discopy.abc.Category) :
            The codomain, :code:`Diagram` by default.
    """
    dom = cod = Diagram
    requires = BalancedCategory


Map = combinatorial.Map[Diagram]
Hypergraph = cospan.hypergraph.Hypergraph[Diagram]
Id = Diagram.id


@Diagram.extend
class Equation(braided.Equation):
    """ The :class:`braided.Equation` of balanced diagrams. """


TermBase = kappa_calculus(Diagram)
Term = TermBase.Variable | TermBase.Constant | TermBase.Application\
    | TermBase.Kappa | TermBase.Let


Bubble = Diagram.Box.from_args

export(__name__)
