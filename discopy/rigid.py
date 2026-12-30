# -*- coding: utf-8 -*-

"""
The free `rigid category
<https://ncatlab.org/nlab/show/rigid+monoidal+category>`_, i.e. diagrams with
cups and caps.

Summary
-------

.. autosummary::
    :template: class.rst
    :nosignatures:
    :toctree:

    Wire
    Ty
    Nat
    Layer
    Diagram
    Box
    Cup
    Cap
    Snaking
    BendSliding
    CupSliding
    CapSliding
    Sum
    Functor
    Equation

.. admonition:: Functions

    .. autosummary::
        :template: function.rst
        :nosignatures:
        :toctree:

        nesting
"""

from __future__ import annotations

import copy
from abc import abstractmethod
from functools import cached_property

from collections.abc import Callable

from typing import Iterator, Self, ClassVar

from discopy import cat, monoidal, closed, messages, rewrite
from discopy.config import BOX_DRAWING_ATTRIBUTES
from discopy.abc import (
    Pregroup, RigidCategory)
from discopy.testable import GENERATORS, Rule
from discopy.cat import category, Structural
from discopy.drawing import string
from discopy.utils import (
    export,
    assert_isatomic,
    assert_isinstance,
    AxiomError,
    BinaryBoxConstructor,
    deprecated_alias,
    factory_name,
    latex_power,
)


class Wire(closed.monoidal.Wire):
    """
    A rigid object has adjoints :meth:`Wire.l` and :meth:`Wire.r`.

    Parameters:
        name : The name of the object.
        z : The winding number.
        dom : The domain colour.
        cod : The codomain colour.

    Note
    ----
    Taking an adjoint reverses the direction of the wire, hence it
    swaps the domain and codomain colours.

    Example
    -------
    >>> A = Wire("A")
    >>> assert A.l.r == A.r.l == A and A != A.l.l != A.r.r
    """
    serialised_attrs = ("name", "z", "dom", "cod")

    def __setstate__(self, state):
        if "_z" in state:  # Backward compatibility
            self.z = state["_z"]
            del state["_z"]
        super().__setstate__(state)

    def __init__(self, name: str, z: int = 0,
                 dom: monoidal.Colour | None = None,
                 cod: monoidal.Colour | None = None):
        assert_isinstance(z, int)
        self.z = z
        super().__init__(name, dom, cod)

    def dagger(self) -> Wire:
        raise AxiomError(messages.RIGID_TYPE_HAS_NO_DAGGER)

    def atoms(self) -> list[Wire]:
        """
        The wire with no winding, which the string of an adjoint rotates,
        e.g. ``x.r``.

        >>> X = Wire("X")
        >>> assert X.r.atoms() == X.l.atoms() == [X]
        """
        dom, cod = (self.dom, self.cod) if self.z % 2 == 0\
            else (self.cod, self.dom)
        return [type(self)(self.name, dom=dom, cod=cod)]

    @property
    def l(self) -> Self:
        """ The left adjoint of the object. """
        return type(self)(self.name, self.z - 1, dom=self.cod, cod=self.dom)

    @property
    def r(self) -> Self:
        """ The right adjoint of the object. """
        return type(self)(self.name, self.z + 1, dom=self.cod, cod=self.dom)

    def unwind(self) -> Wire:
        """ The object with winding number zero and the same colours. """
        result = copy.copy(self)
        result.z = 0
        return result

    windings = (0, 1, -1)
    """ The winding numbers :meth:`strategy` draws from, simplest first. """

    @classmethod
    def strategy(cls):
        """ Generate named objects with a winding number in
        :attr:`windings`. """
        from hypothesis import strategies as st

        return st.tuples(
            st.sampled_from(GENERATORS), st.sampled_from(cls.windings),
        ).map(lambda args: cls(args[0], z=args[1]))

    def __eq__(self, other):
        return monoidal.Wire.__eq__(self, other)\
            and isinstance(other, Wire) and self.z == other.z

    def __hash__(self):
        return hash(repr(self))

    def __repr__(self):
        cls_name = factory_name(type(self))
        z_repr = ", z=" + repr(self.z) if self.z else ""
        if self.dom is None and self.cod is None:
            return f"{cls_name}({self.name!r}{z_repr})"
        return f"{cls_name}({self.name!r}{z_repr}, " \
            f"dom={self.dom!r}, cod={self.cod!r})"

    def __str__(self):
        return str(self.name) + (
            - self.z * ".l" if self.z < 0 else self.z * ".r")

    def to_latex(self) -> str:
        """
        The object as LaTeX mathematics, its adjoints as a superscript, or a
        star for its dual when they coincide, as in a pivotal category.

        >>> x = Wire("x")
        >>> print(x.r.to_latex(), x.l.l.to_latex(), Wire("x1", -1).to_latex())
        x^{r} x^{ll} x_{1}^{l}
        >>> from discopy.pivotal import Wire as Dual
        >>> print(Dual("X").r.to_latex(), Dual("X").delay().l.to_latex())
        X^{*} \\partial X^{*}
        """
        adjoints = ("*" if self.z else "") if type(self).r is type(self).l\
            else ("r" if self.z > 0 else "l") * abs(self.z)
        return latex_power(super().to_latex(), adjoints)

    def to_tree(self):
        tree = super().to_tree()
        if self.z:
            tree["z"] = self.z
        return tree

    @classmethod
    def from_tree(cls, tree):
        base = monoidal.Wire.from_tree(tree)  # Parses the dom/cod colours.
        return cls(base.name, tree.get("z", 0), dom=base.dom, cod=base.cod)


@category
class Ty(Pregroup, closed.monoidal.Ty):
    """
    A rigid type is a biclosed type with rigid objects inside.

    Parameters:
        inside (tuple[Wire, ...]) : The objects inside the type.

    Example
    -------
    >>> s, n = Ty("s"), Ty("n")
    >>> assert n.l.r == n == n.r.l
    >>> assert (s @ n).l == n.l @ s.l and (s @ n).r == n.r @ s.r
    """
    Atom = Wire

    def __setstate__(self, state):
        if "_z" in state:  # Backward compatibility
            del state["_z"]
        super().__setstate__(state)

    @property
    def l(self) -> Self:
        """
        The left adjoint of the type, i.e. the left adjoints of the objects
        inside in reverse order.

        The empty type is its own adjoint, colour and all: it has one colour
        on both sides, which reversing the wire swaps for itself, and there
        is no object left to read it off.

        Example
        -------
        >>> from discopy.monoidal import Colour
        >>> unit = Ty.id(Colour("black"))
        >>> assert unit.l == unit == unit.r
        """
        return self if not self.inside\
            else self.ar(*[x.l for x in self.inside[::-1]])

    @property
    def r(self) -> Self:
        """ The right adjoint of the type, see :meth:`Ty.l`. """
        return self if not self.inside\
            else self.ar(*[x.r for x in self.inside[::-1]])

    @property
    def z(self) -> int:
        """ The winding number is only defined for types of length 1. """
        assert_isatomic(self)
        return self.inside[0].z

    def unwind(self) -> Ty:
        """
        The atomic type with winding number zero, see :meth:`Wire.unwind`.
        This method is only defined for atomic types.

        The previous normalisation applied ``.r`` once, which is only an
        involution for pivotal types: it sent rigid ``n.r`` to ``n.r.r``.

        Example
        -------
        >>> n = Ty("n")
        >>> assert n.r.r.unwind() == n.l.unwind() == n
        """
        assert_isatomic(self)
        return self.ar(self.inside[0].unwind())


@Ty.extend
@category
class Nat(monoidal.Nat, Ty):
    """
    A rigid ``Nat`` is a natural number ``n`` seen as a rigid type of
    length ``n``. It is self-dual, so it has no winding: ``l``, ``r`` and
    :meth:`unwind` are the identity.

    Parameters
    ----------
    n : int
        The natural number.

    Example
    -------
    >>> assert Nat(1).l == Nat(1).r == Nat(1).unwind() == Nat(1)
    """
    l = r = property(lambda self: self)

    def unwind(self) -> "Nat":
        """
        The identity: a natural number has no winding.

        >>> assert Nat(1).unwind() == Nat(1)
        """
        return self


class Layer(monoidal.Layer):
    """
    A rigid layer is a monoidal layer that can be rotated.

    Parameters:
        inside : Boxes and non-empty types, with at least one box.
    """
    def rotate(self, left=False):
        return type(self)(
            *(x.l if left else x.r for x in list(self)[::-1]), normalise=False)

    l = property(lambda self: self.rotate(left=True))
    r = property(lambda self: self.rotate(left=False))


@category
class Diagram(closed.monoidal.Diagram, RigidCategory):
    """
    A rigid diagram is a biclosed diagram
    with :class:`Cup` and :class:`Cap` boxes.

    Parameters:
        inside (tuple[Layer, ...]) : The layers of the diagram.
        dom (Ty) : The domain of the diagram, i.e. its input.
        cod (Ty) : The codomain of the diagram, i.e. its output.

    Example
    -------
    >>> I, n, s = Ty(), Ty("n"), Ty("s")
    >>> Alice, jokes = Box("Alice", I, n), Box("jokes", I, n.r @ s)
    >>> d = Alice >> Id(n) @ jokes >> Cup(n, n.r) @ Id(s)
    >>> d.draw(figsize=(3, 2),
    ...        doctest="docs/_static/rigid/diagram-example.svg")

    .. image:: /_static/rigid/diagram-example.svg
        :align: center

    Currying and evaluation come from cups and caps:

    >>> from discopy.monoidal import Equation
    >>> X = Ty("X")
    >>> g = Box("g", X @ X, X)
    >>> assert g.curry().uncurry().normal_form() == g
    >>> assert g.curry(left=False).uncurry(left=False).normal_form() == g
    >>> from discopy.drawing import side_by_side
    >>> side_by_side(g.curry(left=False), g, g.curry(),
    ...     symbols=("$\\\\mapsfrom$", "$\\\\mapsto$")).draw(
    ...         doctest="docs/_static/rigid/curry.svg")

    .. image:: /_static/rigid/curry.svg
        :align: center

    .. rubric:: Coloured wires and adjunctions

    Objects may be coloured on both sides, i.e. an object ``F : a -> b`` is a
    wire separating a region ``a`` on its left from a region ``b`` on its
    right. Taking an adjoint reverses the direction of the wire, hence it
    swaps the two regions: ``G = F.r : b -> a``. The unit and counit of the
    adjunction, i.e. ``eta = Cap(G, F)`` and ``epsilon = Cup(F, G)``, then
    satisfy the snake equations, one for ``F`` and one for ``G``, for any
    colours ``a`` and ``b``:

    >>> from discopy.monoidal import Colour
    >>> a = Colour("cornflowerblue", label="Function")
    >>> b = Colour("palegreen", label="Morphism")
    >>> F = Ty(Wire("F", dom=a, cod=b))
    >>> G = F.r
    >>> eta, epsilon = Cap(G, F), Cup(F, G)
    >>> left_snake = Id(F) @ eta >> epsilon @ Id(F)
    >>> right_snake = eta @ Id(G) >> Id(G) @ epsilon
    >>> assert left_snake.normal_form() == Id(F)
    >>> assert right_snake.normal_form() == Id(G)

    >>> from discopy.monoidal import Equation
    >>> Equation(left_snake, Id(F)).draw(
    ...     figsize=(3, 2), legend=True,
    ...     doctest="docs/_static/rigid/coloured-snake-equation.svg")
    >>> Equation(right_snake, Id(G)).draw(
    ...     figsize=(3, 2), legend=True,
    ...     doctest="docs/_static/rigid/coloured-snake-equation-G.svg")

    .. image:: /_static/rigid/coloured-snake-equation.svg
        :align: center

    .. image:: /_static/rigid/coloured-snake-equation-G.svg
        :align: center

    This is an instance of the free-forgetful adjunction between sets and
    monoids, with ``F`` the free monoid functor, sending a set of generators to
    the monoid of words over it, and ``G`` the forgetful functor, sending a
    monoid to its underlying set. The unit ``eta`` sends a generator to the
    length-one word on it, while the counit ``epsilon`` evaluates a word of
    elements of a monoid as their product:

    >>> from functools import lru_cache
    >>> from discopy.abc import ColouredMonoid
    >>> from discopy.python.function import Function
    >>> from discopy.cat import Ob as CatOb, Functor, Transformation

    >>> class Z3(ColouredMonoid):
    ...     ''' The monoid of integers modulo three, with addition. '''
    ...     ob, dom, cod = type(None), None, None
    ...     def __init__(self, n):
    ...         self.n = n % 3
    ...     def __eq__(self, other):
    ...         return isinstance(other, Z3) and self.n == other.n
    ...     def __repr__(self):
    ...         return f"Z3({self.n})"
    ...     @classmethod
    ...     def id(cls, dom=None):
    ...         return cls(0)
    ...     def tensor(self, *others):
    ...         return Z3(self.n + sum(other.n for other in others))

    >>> @lru_cache
    ... def Free(X):
    ...     ''' The free monoid on a set ``X``, i.e. words over ``X``. '''
    ...     class Word(ColouredMonoid):
    ...         ob, dom, cod = type(None), None, None
    ...         def __init__(self, xs=()):
    ...             self.xs = list(xs)
    ...         def __eq__(self, other):
    ...             return isinstance(other, Word) and self.xs == other.xs
    ...         def __repr__(self):
    ...             return f"Word({self.xs})"
    ...         @classmethod
    ...         def id(cls, dom=None):
    ...             return cls()
    ...         def tensor(self, *others):
    ...             return Word(
    ...                 self.xs + sum((other.xs for other in others), []))
    ...     return Word

    >>> class Morphism(Function):
    ...     ''' A morphism of monoids; homomorphism not enforced. '''

    The forgetful functor ``G`` does nothing to objects, it just views a monoid
    as a set, while the free functor ``F`` sends a set to its words. We spell
    out the two objects needed below as ``cat.Ob`` instances so that
    ``Transformation`` can validate the domains and codomains of its
    components:

    >>> X_, M_ = CatOb("X"), CatOb("M")
    >>> Id_set = Functor({X_: str, M_: Z3}, {}, cod=Function)
    >>> GF = Functor({X_: Free(str), M_: Free(Z3)}, {}, cod=Function)
    >>> Id_monoid = Functor({M_: Z3}, {}, cod=Morphism)
    >>> FG = Functor({M_: Free(Z3)}, {}, cod=Morphism)

    >>> eta = Transformation(
    ...     lambda obj: Function(
    ...         lambda x: Free(Id_set(obj).inside[0])([x]),
    ...         Id_set(obj), GF(obj)),
    ...     Id_set, GF)
    >>> epsilon = Transformation(
    ...     lambda obj: Morphism(
    ...         lambda w: Id_monoid(obj).inside[0].id().tensor(*w.xs),
    ...         FG(obj), Id_monoid(obj)),
    ...     FG, Id_monoid)

    >>> X, M = str, Z3
    >>> assert all(eta(X_)(x) == Free(X)([x]) for x in ("a", "b"))
    >>> assert epsilon(M_)(Free(M)([Z3(1), Z3(1), Z3(2)])) == Z3(1 + 1 + 2)
    >>> assert all(epsilon(M_)(eta(M_)(x)) == x for x in (Z3(0), Z3(1), Z3(2)))
    """
    Box: ClassVar[type["Box"]]
    Cup: ClassVar[type["Cup"]]
    Cap: ClassVar[type["Cap"]]
    Sum: ClassVar[type["Sum"]]
    Functor: ClassVar[type["Functor"]]

    ob = Ty
    Layer = Layer

    to_drawing = monoidal.Diagram.to_drawing

    ev = classmethod(RigidCategory.ev.__func__)
    curry = RigidCategory.curry

    @classmethod
    def cups(cls, left: Ty, right: Ty) -> Diagram:
        """
        Construct a diagram of nested cups for types ``left`` and ``right``.

        Parameters:
            left : The type left of the cup.
            right : Its right adjoint.

        Example
        -------
        >>> A, B = map(Ty, "AB")
        >>> Diagram.cups(A.l @ B, B.r @ A).draw(figsize=(3, 1),\\
        ... margins=(0.3, 0.05), doctest="docs/_static/rigid/cups.svg")

        .. image:: /_static/rigid/cups.svg
            :align: center
        """
        return nesting(cls, cls.Cup)(left, right)

    @classmethod
    def caps(cls, left: Ty, right: Ty) -> Diagram:
        """
        Construct a diagram of nested caps for types ``left`` and ``right``.

        Parameters:
            left : The type left of the cap.
            right : Its left adjoint.

        Example
        -------
        >>> A, B = map(Ty, "AB")
        >>> Diagram.caps(A.r @ B, B.l @ A).draw(figsize=(3, 1),\\
        ... margins=(0.3, 0.05), doctest="docs/_static/rigid/caps.svg")

        .. image:: /_static/rigid/caps.svg
            :align: center
        """
        return nesting(cls, cls.Cap)(left, right)

    def rotate(self, left=False):
        """
        The half-turn rotation of a diagram, called with ``.l`` and ``.r``.

        Example
        -------
        >>> X, Y = map(Ty, "XY")
        >>> f = Box("f", Ty(), X)
        >>> g = Box("g", Ty(), X.r @ Y)
        >>> diagram = f @ g >> Cup(X, X.r) @ Y
        >>> from discopy.drawing import side_by_side
        >>> side_by_side(diagram.l, diagram, diagram.r,
        ...     symbols=("$\\\\mapsfrom$", "$\\\\mapsto$")).draw(
        ...         figsize=(8, 3), doctest="docs/_static/rigid/rotate.svg")

        .. image:: /_static/rigid/rotate.svg
            :align: center
        """
        dom, cod = (x.l if left else x.r for x in (self.cod, self.dom))
        inside = tuple(
            layer.l if left else layer.r for layer in self.inside[::-1])
        return self.ar(inside, dom, cod, _scan=False)

    l = property(lambda self: self.rotate(left=True))
    r = property(lambda self: self.rotate(left=False))

    def transpose_box(self, i, j=0, left=False):
        """
        Transpose the box at index ``i``.

        Parameters:
            i : The vertical index of the box to transpose.
            j : The horizontal index of the box to transpose, only needed if
                the layer ``i`` has more than one box.
            left : Whether to transpose left or right.

        Example
        -------
        >>> x, y, z = Ty(*"xyz")
        >>> f, g = Box("f", x, y), Box("g", y, z)
        >>> d = (f @ g).foliation()
        >>> transpose_l = d.transpose_box(0, 0, left=True)
        >>> transpose_r = d.transpose_box(0, 1, left=False)
        >>> Equation(
        ...     transpose_l, d, transpose_r,
        ...     symbols=("$\\\\mapsfrom$", "$\\\\mapsto$")).draw(
        ...         figsize=(8, 3),
        ...         doctest="docs/_static/rigid/transpose_box.svg")

        .. image:: /_static/rigid/transpose_box.svg
        """
        layer = self.inside[i]
        k = [position for position, x in enumerate(layer)
             if isinstance(x, monoidal.Box)][j]
        transposed_box = (layer[k].r if left else layer[k].l).transpose(left)
        top, bottom = self[:i], self[i + 1:]
        left_layer, right_layer = [
            self.id().tensor(*(
                x if isinstance(x, monoidal.Box) else self.id(x) for x in xs))
            for xs in [layer[:k], layer[k + 1:]]]
        return top >> left_layer @ transposed_box @ right_layer >> bottom

    def snake_removal(self, left=False) -> Iterator[Diagram]:
        """
        Return a generator which yields normalization steps, yanking snakes
        before it interchanges boxes with
        :meth:`~discopy.monoidal.Diagram.normalize`, whose note says where
        these planar rewrites apply.

        Parameters:
            left : Passed to :meth:`~discopy.monoidal.Diagram.normalize`.

        Example
        -------
        >>> from discopy.rigid import *
        >>> n, s = Ty("n"), Ty("s")
        >>> cup, cap = Cup(n, n.r), Cap(n.r, n)
        >>> f, g, h = Box("f", n, n), Box("g", s @ n, n), Box("h", n, n @ s)
        >>> diagram = g @ cap >> f[::-1] @ Id(n.r) @ f >> cup @ h
        >>> for d in diagram.normalize(): print(d)
        g >> f[::-1] >> n @ Cap(n.r, n) >> n @ n.r @ f >> Cup(n, n.r) @ n >> h
        g >> f[::-1] >> n @ Cap(n.r, n) >> Cup(n, n.r) @ n >> f >> h
        g >> f[::-1] >> f >> h

        A diagram with more than one box in a layer is split into staircases
        first, see :meth:`~discopy.monoidal.Diagram.to_staircases`, and that
        is the first step.

        >>> snake = n @ cap >> cup @ n
        >>> *_, normal_form = (f @ snake).foliation().normalize()
        >>> assert normal_form == f @ n
        """
        from discopy import monoidal
        from discopy.rigid import Cup, Cap

        def follow_wire(diagram, i, j):
            """
            Given a diagram, the index of a box i and the offset j of an output
            wire, returns (i, j, obstructions) where:
            - i is the index of the box which takes this wire as input, or
            len(diagram) if it is connected to the bottom boundary.
            - j is the offset of the wire at its bottom end.
            - obstructions is a pair of lists of indices for the boxes on
            the left and right of the wire we followed.
            """
            left_obstruction, right_obstruction = [], []
            while i < len(diagram) - 1:
                i += 1
                box, off = diagram.boxes[i], diagram.offsets[i]
                if off <= j < off + len(box.dom):
                    return i, j, (left_obstruction, right_obstruction)
                if off <= j:
                    j += len(box.cod) - len(box.dom)
                    left_obstruction.append(i)
                else:
                    right_obstruction.append(i)
            return len(diagram), j, (left_obstruction, right_obstruction)

        def find_snake(diagram):
            """
            Given a diagram, returns (cup, cap, obstructions, left_snake)
            if there is a yankable pair, otherwise returns None.
            """
            for cap in range(len(diagram)):
                if not isinstance(diagram.boxes[cap], Cap):
                    continue
                for left_snake, wire in [(True, diagram.offsets[cap]),
                                         (False, diagram.offsets[cap] + 1)]:
                    cup, wire, obstructions =\
                        follow_wire(diagram, cap, wire)
                    not_yankable =\
                        cup == len(diagram)\
                        or not isinstance(diagram.boxes[cup], Cup)\
                        or left_snake and diagram.offsets[cup] + 1 != wire\
                        or not left_snake and diagram.offsets[cup] != wire
                    if not_yankable:
                        continue
                    return cup, cap, obstructions, left_snake
            return None

        def unsnake(diagram, cup, cap, obstructions, left_snake=False):
            """
            Given a diagram and the indices for a cup and cap pair
            and a pair of lists of obstructions on the left and right,
            returns a new diagram with the snake removed.

            A left snake is one of the form Id @ Cap >> Cup @ Id.
            A right snake is one of the form Cap @ Id >> Id @ Cup.
            """
            left_obstruction, right_obstruction = obstructions
            if left_snake:
                for box in left_obstruction:
                    diagram = diagram.interchange(box, cap)
                    yield diagram
                    for i, right_box in enumerate(right_obstruction):
                        if right_box < box:
                            right_obstruction[i] += 1
                    cap += 1
                for box in right_obstruction[::-1]:
                    diagram = diagram.interchange(box, cup)
                    yield diagram
                    cup -= 1
            else:
                for box in left_obstruction[::-1]:
                    diagram = diagram.interchange(box, cup)
                    yield diagram
                    for i, right_box in enumerate(right_obstruction):
                        if right_box > box:
                            right_obstruction[i] -= 1
                    cup -= 1
                for box in right_obstruction:
                    diagram = diagram.interchange(box, cap)
                    yield diagram
                    cap += 1
            inside = diagram.inside[:cap] + diagram.inside[cup + 1:]
            yield diagram.ar(
                inside, diagram.dom, diagram.cod, _scan=False)

        diagram = self
        if any(len(layer.boxes) > 1 for layer in self.inside):
            diagram = self.to_staircases()
            yield diagram
        while True:
            yankable = find_snake(diagram)
            if yankable is None:
                break
            for _diagram in unsnake(diagram, *yankable):
                yield _diagram
                diagram = _diagram
        for _diagram in monoidal.Diagram.normalize(diagram, left=left):
            yield _diagram  # ty: ignore[invalid-yield]

    normalize = snake_removal

    def rewrite_to(self, other: Diagram, left=False) -> rewrite.Rewrite:
        """
        The rewrite of one step from the diagram to ``other``: an
        interchanger, see :meth:`~discopy.monoidal.Diagram.rewrite_to`, or
        the dagger of :class:`Snaking` when ``other`` is the diagram without
        a cap and the cup under it.

        Parameters:
            other : The diagram to rewrite into.
            left : Passed to :meth:`~discopy.monoidal.Diagram.rewrite_to`.

        Example
        -------
        >>> X = Ty("X")
        >>> snake = X @ Cap(X.r, X) >> Cup(X, X.r) @ X
        >>> print(snake.rewrite_to(Id(X)))
        Snaking(X)[::-1]
        """
        if len(self) == len(other) + 2:
            i = next((i for i, (layer, that) in enumerate(
                zip(self.inside, other.inside)) if layer != that),
                len(other))
            try:
                step = Snaking.at(self, i)
            except AxiomError:
                step = None
            if step is not None and step.cod == other:
                return step
        return super().rewrite_to(other, left)

    def normal_form(self, **params):
        """
        Implements the normalisation of rigid categories,
        see Dunn and Vicary :cite:`DunnVicary19`, definition 2.12.

        Examples
        --------
        >>> A, B = map(Ty, "AB")
        >>> double_snake = Id(A @ B).transpose()
        >>> two_snakes = Id(B).transpose() @ Id(A).transpose()
        >>> double_snake == two_snakes
        False
        >>> *_, two_snakes_nf = monoidal.Diagram.normalize(two_snakes)
        >>> assert double_snake == two_snakes_nf

        >>> A, B = map(Ty, "AB")
        >>> double_snake = Id(A @ B).transpose(left=True)
        >>> snakes = Id(B).transpose(left=True) @ Id(A).transpose(left=True)
        >>> double_snake == snakes
        False
        >>> *_, two_snakes_nf = monoidal.Diagram.normalize(
        ...     snakes, left=True)
        >>> assert double_snake == two_snakes_nf
        """
        return super().normal_form(**params)

    # The curry of a rigid diagram is made of caps, which a map and a
    # hypergraph both read as wiring, so the two agree.
    map_agreement = monoidal.Diagram.map_agreement
    currying_left = RigidCategory.currying_left.failing(
        messages.NOT_BOUNDARY_CONNECTED)
    currying_right = RigidCategory.currying_right.failing(
        messages.NOT_BOUNDARY_CONNECTED)
    currying_eta_left = RigidCategory.currying_eta_left.failing(
        messages.NOT_BOUNDARY_CONNECTED)
    currying_eta_right = RigidCategory.currying_eta_right.failing(
        messages.NOT_BOUNDARY_CONNECTED)
    currying_naturality_left = RigidCategory.currying_naturality_left\
        .failing(messages.NOT_BOUNDARY_CONNECTED)
    currying_naturality_right = RigidCategory.currying_naturality_right\
        .failing(messages.NOT_BOUNDARY_CONNECTED)

    def bend(self, j: int, i: int) -> rewrite.Rewrite | None:
        """
        The rewrite of a diagram with one box in each layer that bends the
        first output of box ``j`` from which a path reaches box ``i``, by a
        snake under ``j``, see :class:`Snaking`, or None if there is none.
        Its cap is where the wire then starts, so that the path is cut: the
        match of two boxes where the second feeds the first is not convex
        (:cite:t:`BonchiEtAl22b`, Definition 25), and the snakes make it so,
        as a rigid category may.

        Parameters:
            j : The box whose output to bend.
            i : The box that its output must not reach.

        Example
        -------
        >>> x = Ty("x")
        >>> f, g = Box("f", x, x @ x), Box("g", x @ x, x)
        >>> print((f >> g).bend(0, 1).cod)
        f >> x @ Cap(x.r, x) @ x >> Cup(x, x.r) @ x @ x >> g
        >>> assert (f >> g).bend(1, 0) is None
        """
        n = next((n for n, k in enumerate(self.successors()[j])
                  if k is not None and i in self.reaches([k])), None)
        if n is None:
            return None
        wires, port = self.inside[j].cod, self.offsets[j] + n
        step = Snaking[self.ar](wires[port:port + 1])
        return step.whisker(left=wires[:port], right=wires[port + 1:])\
            .whisker(left=self[:j + 1], right=self[j + 1:])

    snaking = RigidCategory.snaking.modulo(normal_form)
    cap_sliding = RigidCategory.cap_sliding.modulo(normal_form)
    cup_sliding = RigidCategory.cup_sliding.modulo(normal_form)
    transpose_contravariance = RigidCategory.transpose_contravariance.failing(
        messages.NOT_BOUNDARY_CONNECTED)


@Diagram.extend
class Box(closed.monoidal.Box, Diagram):
    """
    A rigid box is a biclosed box in a rigid diagram.

    Parameters:
        name : The name of the box.
        dom : The domain of the box, i.e. its input.
        cod : The codomain of the box, i.e. its output.
        z : The winding number of the box,
            i.e. the number of half-turn rotations.

    Example
    -------
    >>> A, B = map(Ty, "AB")
    >>> f = Box("f", A, B.l @ B)
    >>> assert f.l.z == -1 and f.z == 0 and f.r.z == 1
    >>> assert f.r.l == f == f.l.r
    >>> assert f.l.l != f != f.r.r
    """
    serialised_attrs = closed.monoidal.Box.serialised_attrs + ("z", )
    z = 0

    def __setstate__(self, state):
        if "_z" in state:  # Backward compatibility
            self.z = state["_z"]
            del state["_z"]
        super().__setstate__(state)

    def __init__(self, name: str, dom: Ty, cod: Ty, data=None, z=0, **params):
        self.z = z
        closed.monoidal.Box.__init__(self, name, dom, cod, data=data, **params)

    def __str__(self):
        return cat.Box.__str__(self) if not self.z\
            else str(self.r) + ".l" if self.z < 0 else str(self.l) + ".r"

    def to_latex(self) -> str:
        """
        The box as LaTeX mathematics, its rotations as a superscript, e.g.
        ``f^r`` for ``f.r`` and ``f^ll`` for ``f.l.l``, before its dagger: in
        a rigid category the corner cut off tells a box from its transpose
        but not ``f.r`` from ``f.l``, see
        :meth:`~discopy.monoidal.Box.to_latex`.

        >>> f = Box("f", Ty("X"), Ty("Y"))
        >>> print(f.to_latex(), f.r.to_latex(), f.l.l.to_latex())
        f f^{r} f^{ll}
        >>> print(f.l.dagger().to_latex())
        f^{l\\dagger}
        >>> print(repr(Box("", Ty("X"), Ty("Y")).r.to_latex()))
        ''
        """
        latex = getattr(self, "latex", None)
        latex = BOX_DRAWING_ATTRIBUTES["latex"](self) if latex is None\
            else latex
        if not latex:
            return latex
        rotation = ("r" if self.z > 0 else "l") * abs(self.z)
        dagger = r"\dagger" if self.is_dagger else ""
        return latex_power(latex, rotation + dagger)

    def atoms(self) -> list:
        """
        The atoms of the box its string rotates, e.g. ``f.r`` names ``f``.

        >>> f = Box("f", Ty("X"), Ty("Y"))
        >>> assert f.r.atoms() == f.l.l.atoms() == f.atoms()
        """
        return super().atoms() if not self.z\
            else self.r.atoms() if self.z < 0 else self.l.atoms()

    def setoid(self):
        """
        Rigid boxes are equal when they are equal as :class:`cat.Box` and their
        winding numbers `z` are also equal.
        """
        return super().setoid() + (self.z, )

    def rotate(self, left=False):
        """
        The rotation of a rigid box, which its dagger keeps, as in a dagger
        pivotal category, see :meth:`~discopy.pivotal.Diagram.conjugate`.

        >>> f = Box("f", Ty("A"), Ty("B"))
        >>> assert f.r[::-1] == f[::-1].r and f.r[::-1].z == 1
        """
        dom, cod = (
            getattr(x, "l" if left else "r") for x in (self.cod, self.dom))
        return self.rebuild(dom=dom, cod=cod, z=self.z + (-1 if left else 1))

    @classmethod
    def strategy(cls, **params):
        """
        Generate free boxes as :meth:`cat.Box.strategy` does, rotated up to
        twice either way when their boundaries are free, so that the laws
        of a rigid category see boxes with a winding number.
        """
        from hypothesis import strategies as st

        boxes = super().strategy(**params)
        if params.get("dom") is not None or params.get("cod") is not None:
            return boxes

        def rotate(box, z):
            for _ in range(abs(z)):
                box = box.rotate(left=z < 0)
            return box
        return st.builds(rotate, boxes, st.integers(-2, 2))

    @property
    def is_transpose(self):
        """ Whether the box is an odd rotation of a generator. """
        return not self.is_dagger and self.z and bool(self.z % 2)

    def to_drawing(self, args=None):
        if args is not None and self.z:
            raise NotImplementedError(
                f"{self} is drawn around its args rotated, not drawings.")
        if self.args and self.z and all(
                hasattr(arg, "rotate")
                and type(arg).draw_left_to_right == self.draw_left_to_right
                for arg in self.args):
            # A box drawn around its args is turned with them: each one as
            # many times as the box, and side by side in reverse order when
            # turned an odd number of times, i.e. half way round.
            args = self.args[::-1] if self.z % 2 else self.args
            for _ in range(abs(self.z)):
                args = tuple(arg.rotate(left=self.z < 0) for arg in args)
            box = copy.copy(self)
            box.args = args
            return super(Box, box).to_drawing()
        # the box a factory builds, which pylint misreads
        # pylint: disable-next=no-value-for-parameter
        result = super().to_drawing(args)
        if not self.args:
            result.is_transpose = self.is_transpose
        return result


@Diagram.extend
class Sum(closed.monoidal.Sum, Box):  # ty: ignore[inconsistent-mro]
    """
    A rigid sum is a biclosed sum that can be transposed.

    Parameters:
        terms (tuple[Diagram, ...]) : The terms of the formal sum.
        dom (Ty) : The domain of the formal sum.
        cod (Ty) : The codomain of the formal sum.
    """

    def rotate(self, left=False) -> Sum:
        if left:
            return self.Sum(
                tuple(term.l for term in self.terms), self.cod.l, self.dom.l)
        return self.Sum(
            tuple(term.r for term in self.terms), self.cod.r, self.dom.r)


@Diagram.factory(RigidCategory.counit)
class Cup(Structural, BinaryBoxConstructor, Box):
    """
    The counit of the adjunction for an atomic type.

    Parameters:
        left : The atomic type.
        right : Its right adjoint.

    Example
    -------
    >>> n = Ty("n")
    >>> Cup(n, n.r).draw(figsize=(2,1), margins=(0.5, 0.05),\\
    ... doctest="docs/_static/rigid/cup.svg")

    .. image:: /_static/rigid/cup.svg
        :align: center
    """
    has_dagger = False
    serialised_attrs = ("left", "right")

    @property
    def rule(self) -> Rule | None:
        """
        The counit of the category, unless left and right adjoints coincide,
        e.g. in a pivotal category, where a functor need not send ``x.l``
        to the left adjoint of the image of ``x``: the cup is then
        sent to the cups on the image of its boundary.

        Example
        -------
        >>> X = Ty("X")
        >>> cup = Cup(X, X.r)
        >>> assert cup.rule == Diagram.counit and cup.rule(X) == cup
        """
        return None if self.left.l == self.left.r else self.ar.counit

    @property
    def premises(self) -> dict[str, Ty]:
        """
        The atom on the left of the cup, see :attr:`rule`.

        Example
        -------
        >>> X = Ty("X")
        >>> assert Cup(X, X.r).premises == {"x": X}
        """
        return {"x": self.left}

    def __init__(self, left: Ty, right: Ty):
        assert_isatomic(left, Ty)
        assert_isatomic(right, Ty)
        left.assert_isadjoint(right)
        name = f"Cup({left}, {right})"
        dom, cod = left @ right, self.ob(dom=left.dom, cod=left.dom)
        BinaryBoxConstructor.__init__(self, left, right)
        Box.__init__(self, name, dom, cod, draw_as_cup=True)

    @classmethod
    # pylint: disable-next=arguments-differ  # drawn with no boundary
    def strategy(cls, *, types=None):
        """
        Generate the cup of an atomic type and its right adjoint.

        Parameters:
            types : The strategy to draw the types from, see
                :meth:`atomic_strategy`.
        """
        return cls.atomic_strategy(types).map(lambda x: cls(x, x.r))

    def rotate(self, left=False):
        return self.Cap(self.right.l, self.left.l) if left\
            else self.Cap(self.right.r, self.left.r)

    def dagger(self):
        """
        The dagger of a rigid cup is ill-defined,
        use a :class:`pivotal.Cup` instead.
        """
        raise AxiomError("Rigid cups have no dagger, use pivotal instead.")


@Diagram.factory(RigidCategory.unit)
class Cap(Structural, BinaryBoxConstructor, Box):
    """
    The unit of the adjunction for an atomic type.

    Parameters:
        left : The atomic type.
        right : Its left adjoint.

    Example
    -------
    >>> n = Ty("n")
    >>> Cap(n, n.l).draw(figsize=(2,1), margins=(0.5, 0.05),\\
    ... doctest="docs/_static/rigid/cap.svg")

    .. image:: /_static/rigid/cap.svg
        :align: center
    """
    has_dagger = False
    serialised_attrs = ("left", "right")

    @property
    def rule(self) -> Rule | None:
        """
        The unit of the category, unless left and right adjoints coincide,
        e.g. in a pivotal category, where a functor need not send ``x.l``
        to the left adjoint of the image of ``x``: the cap is then
        sent to the caps on the image of its boundary.

        Example
        -------
        >>> X = Ty("X")
        >>> cap = Cap(X, X.l)
        >>> assert cap.rule == Diagram.unit and cap.rule(X) == cap
        """
        return None if self.left.l == self.left.r else self.ar.unit

    @property
    def premises(self) -> dict[str, Ty]:
        """
        The atom on the left of the cap, see :attr:`rule`.

        Example
        -------
        >>> X = Ty("X")
        >>> assert Cap(X, X.l).premises == {"x": X}
        """
        return {"x": self.left}

    def __init__(self, left: Ty, right: Ty):
        assert_isatomic(left, Ty)
        assert_isatomic(right, Ty)
        right.assert_isadjoint(left)
        name = f"Cap({left}, {right})"
        dom, cod = self.ob(dom=left.dom, cod=left.dom), left @ right
        BinaryBoxConstructor.__init__(self, left, right)
        Box.__init__(self, name, dom, cod, draw_as_cap=True)

    @classmethod
    # pylint: disable-next=arguments-differ  # drawn with no boundary
    def strategy(cls, *, types=None):
        """
        Generate the cap of an atomic type and its left adjoint.

        Parameters:
            types : The strategy to draw the types from, see
                :meth:`atomic_strategy`.
        """
        return cls.atomic_strategy(types).map(lambda x: cls(x, x.l))

    def rotate(self, left=False):
        return self.Cup(self.right.l, self.left.l) if left\
            else self.Cup(self.right.r, self.left.r)

    def dagger(self):
        """
        The dagger of a rigid cap is ill-defined,
        use a :class:`pivotal.Cap` instead.
        """
        raise AxiomError("Rigid caps have no dagger, use pivotal instead.")


@Diagram.extend
class Functor(closed.monoidal.Functor):
    """
    A rigid functor is a biclosed functor that preserves cups and caps.

    Parameters:
        ob_map (Mapping[Ty, Ty]) :
            Map from atomic :class:`Ty` to :code:`cod.ob`.
        ar_map (Mapping[Box, Diagram]) : Map from :class:`Box` to :code:`cod`.
        cod (~discopy.abc.Category) : The codomain of the functor.

    Example
    -------
    >>> s, n = Ty("s"), Ty("n")
    >>> Alice, Bob = Box("Alice", Ty(), n), Box("Bob", Ty(), n)
    >>> loves = Box("loves", Ty(), n.r @ s @ n.l)
    >>> love_box = Box("loves", n @ n, s)
    >>> ob = {s: s, n: n}
    >>> ar = {Alice: Alice, Bob: Bob}
    >>> ar.update({loves: Cap(n.r, n) @ Cap(n, n.l) >> n.r @ love_box @ n.l})
    >>> F = Functor(ob, ar)
    >>> sentence = Alice @ loves @ Bob >> Cup(n, n.r) @ s @ Cup(n.l, n)
    >>> assert F(sentence).normal_form() == Alice >> Id(n) @ Bob >> love_box

    >>> Equation(F[sentence], F(sentence)).draw(
    ...     figsize=(6, 3), doctest="docs/_static/rigid/functor-example.svg")

    .. image:: /_static/rigid/functor-example.svg
        :align: center
    """
    dom = cod = Diagram
    requires = RigidCategory

    def __call__(self, other):
        if isinstance(other, Ty) or isinstance(other, Wire) and other.z == 0:
            return super().__call__(other)
        if isinstance(other, Wire):
            return self(other.r).l if other.z < 0 else self(other.l).r
        if isinstance(other, Cup) and other.rule is None:
            return self.cod.cups(self(other.dom[:1]), self(other.dom[1:]))
        if isinstance(other, Cap) and other.rule is None:
            return self.cod.caps(self(other.cod[:1]), self(other.cod[1:]))
        if isinstance(other, Box):
            if not other.z:
                return super().__call__(other)
            z = other.z
            for _ in range(abs(z)):
                other = other.l if z > 0 else other.r
            result = super().__call__(other)
            for _ in range(abs(z)):
                result = result.l if z < 0 else result.r
            return result
        return super().__call__(other)


def nesting[T](cls: type[T], factory: Callable) -> Callable[[Ty, Ty], T]:
    """
    Take a :code:`factory` for cups or caps of atomic types
    and extends it recursively, to types of the same length.

    Parameters:
        cls : A diagram factory, e.g. :class:`Diagram`.
        factory :
            A factory for cups (or caps) of atomic types, e.g. :class:`Cup`.

    Example
    -------
    >>> X = Ty("X")
    >>> Diagram.cups(X @ X, X.r)
    Traceback (most recent call last):
        ...
    discopy.utils.AxiomError: X @ X and X.r are not adjoints.
    """
    def method(left: Ty, right: Ty) -> Diagram:
        if len(left) != len(right):
            raise AxiomError(messages.NOT_ADJOINT.format(left, right))
        if len(left) == 0:
            return cls.id(left[:0])
        head, tail = factory(left[0], right[-1]), method(left[1:], right[:-1])
        if head.dom:  # We are nesting cups.
            return left[0] @ tail @ right[-1] >> head
        return head >> left[0] @ tail @ right[-1]

    return method  # ty: ignore[invalid-return-type]


def to_rigid(self):
    return Functor(
        ob_map=lambda x: Ty(x.inside[0].name),
        ar_map=lambda f: Box(
            f.name, to_rigid(f.dom), to_rigid(f.cod), data=f.data),
        dom=closed.monoidal.Diagram, cod=Diagram)(self)


closed.monoidal.Diagram.to_rigid = to_rigid


Rewrite = rewrite.Rewrite[Diagram]


class Snaking[category](rewrite.Step):
    """
    Bend a wire into a snake, an instance of ``snaking`` of
    :class:`~discopy.abc.RigidCategory`. The step belongs to the rewrites
    of the ``category``, :class:`Diagram` when not given.

    Parameters:
        x : The type of the wire.
        left : Whether the snake bends through the left adjoint ``x.l``,
            else through the right adjoint ``x.r``.
        is_dagger : Whether to straighten the snake instead.

    Example
    -------
    >>> X = Ty("X")
    >>> step = Snaking(X)
    >>> print(step.dom, "|", step.cod)
    Id(X) | X @ Cap(X.r, X) >> Cup(X, X.r) @ X
    >>> print(Snaking(X, left=True).cod)
    Cap(X, X.l) @ X >> X @ Cup(X.l, X)
    >>> print(step.dagger(), "|", step.dagger().cod)
    Snaking(X)[::-1] | Id(X)

    :meth:`Diagram.normalize` yanks snakes with the dagger of this step,
    between interchangers that move the boxes in the way, see
    :meth:`Diagram.rewrite_to`:

    >>> n = Ty("n")
    >>> f, g = Box("f", n, n), Box("g", n, n)
    >>> diagram = g @ Cap(n.r, n) >> n @ n.r @ f >> Cup(n, n.r) @ n
    >>> for layer in diagram.normalization().inside: print(layer)
    g >> n @ Cap(n.r, n) >> Interchanging(f, Cup(n, n.r))
    g >> Snaking(n)[::-1] >> f
    >>> _ = diagram.normalization().to_gif(
    ...     tween=8, timestep=80, loop=True,
    ...     doctest="docs/_static/rigid/unsnake.gif")

    .. image:: /_static/rigid/unsnake.gif
        :align: center
    """
    serialised_attrs = ("x", "*", "left", "is_dagger")

    @classmethod
    def levels(cls, C) -> tuple[type, ...]:
        """
        The steps of the category, of which snaking is one.

        >>> assert Snaking.levels(Diagram) == (rewrite.Step[Diagram], )
        """
        return (rewrite.Step[C], )

    @staticmethod
    def category_of(*args, **kwargs) -> type:
        """ Rigid diagrams, unless the class is given a category. """
        return Diagram

    def __init__(self, x: Ty, *, left=False, is_dagger=False):
        self.x, self.left = x, left
        if left:
            snake = self.category.caps(x, x.l) @ x\
                >> x @ self.category.cups(x.l, x)
        else:
            snake = x @ self.category.caps(x.r, x)\
                >> self.category.cups(x, x.r) @ x
        wire = self.category.id(x)
        rewrite.Step.__init__(
            self, f"Snaking({x}" + (", left=True)" if left else ")"),
            *((snake, wire) if is_dagger else (wire, snake)),
            is_dagger=is_dagger)

    def __repr__(self):
        if self.is_dagger:
            return repr(self.dagger()) + ".dagger()"
        return f"rigid.Snaking({self.x!r}"\
            + (", left=True)" if self.left else ")")

    def dagger(self) -> Snaking:
        return type(self)(
            self.x, left=self.left, is_dagger=not self.is_dagger)

    def frame(self, t: float) -> string.Diagram:
        """
        The wire bends into a snake, see
        :func:`~discopy.drawing.rigid.snaking`.

        Parameters:
            t : The fraction of the way, from ``0`` to ``1``.
        """
        from discopy.drawing.rigid import snaking
        return snaking(self, t)

    @classmethod
    def at(cls, diagram: Diagram, i: int) -> rewrite.Rewrite:
        """
        Cancel the cap at layer ``i`` and the cup at layer
        ``i + 1`` of a diagram with one box in each layer, whiskered by the
        rest: the diagram without them is its codomain.

        Parameters:
            diagram : The diagram to rewrite.
            i : The layer of the cap.

        Raises:
            AxiomError : When the two layers are not a snake.

        Example
        -------
        >>> X, Y = map(Ty, "XY")
        >>> diagram = Y @ X @ Cap(X.r, X) >> Y @ Cup(X, X.r) @ X
        >>> print(Snaking.at(diagram, 0))
        Y @ Snaking(X)[::-1]
        >>> Snaking.at(diagram >> diagram, 1)
        Traceback (most recent call last):
        ...
        discopy.utils.AxiomError: Layers 1 and 2 are not a snake.
        """
        factory_ = cls if cls.category is not None else cls[diagram.ar]
        cap, cup = diagram.boxes[i:i + 2] if i + 1 < len(diagram) else (
            None, None)
        if isinstance(cap, Cap) and isinstance(cup, Cup):
            offset, wires = diagram.offsets[i], diagram.inside[i].dom
            left = diagram.offsets[i + 1] == offset + 1
            start = offset if left else offset - 1
            if start >= 0:
                step = factory_(cap.cod[:1] if left else cap.cod[1:],
                                left=left).dagger()
                outside = wires[:start], wires[start + 1:]
                if diagram[i:i + 2] == outside[0] @ step.dom @ outside[1]:
                    return step.whisker(
                        left=outside[0], right=outside[1]).whisker(
                            left=diagram[:i], right=diagram[i + 2:])
        raise AxiomError(messages.NOT_A_SNAKE.format(i, i + 1))


class BendSliding[category](rewrite.Equation):
    """
    Dinaturality of a bend, either :class:`CupSliding` or :class:`CapSliding`.
    Its dagger reverses the step without taking the dagger of a cup or cap.

    Example
    -------
    >>> f = Box("f", Ty("X"), Ty("Y"))
    >>> step = CupSliding(f)
    >>> assert isinstance(step, BendSliding) and isinstance(step, Equation)
    >>> print(step.dagger())
    CupSliding(f)[::-1]
    """
    serialised_attrs = ("f", "*", "is_dagger")
    f: Diagram
    __str__, to_tree = rewrite.Step.__str__, rewrite.Step.to_tree
    from_tree = classmethod(rewrite.Step.from_tree.__func__)

    @classmethod
    def levels(cls, C) -> tuple[type, ...]:
        """ The equations of the category. """
        return (C.Equation[C], )

    @staticmethod
    def category_of(*args, **kwargs) -> type:
        """ The category of the diagram that slides. """
        return (args[0] if args else kwargs["f"]).ar

    def __repr__(self):
        return f"rigid.{self.caption}({self.f!r})"\
            + (".dagger()" if self.is_dagger else "")

    def dagger(self) -> Self:
        return type(self)(self.f, is_dagger=not self.is_dagger)

    @abstractmethod
    def forward(self, diagram: Diagram) -> rewrite.Rewrite:
        """ Insert a snake, then interchange its bend with ``diagram``. """

    @cached_property
    def motion(self) -> list[Callable[[float], string.Diagram]]:
        """ The moves of the forward slide, read backwards for the dagger. """
        return self.forward(self.cod if self.is_dagger else self.dom).moves()

    def frame(self, t: float) -> string.Diagram:
        """
        Play the snake and interchangers in equal time intervals. With more
        than one box in a layer the interchangers do not apply, so show the
        two sides as for an ordinary equation.
        """
        if self.dom == self.cod or any(
                len(layer.boxes) != 1 for layer in self.f.inside):
            return super().frame(t)
        time = (1 - t if self.is_dagger else t) * len(self.motion)
        i = min(int(time), len(self.motion) - 1)
        return self.motion[i](time - i)


class CupSliding[category](BendSliding):
    """
    Slide ``f`` from the left leg of a cup to its right as its transpose.

    Example
    -------
    >>> X, Y = map(Ty, "XY")
    >>> f = Box("f", X, Y)
    >>> step = CupSliding(f)
    >>> assert step.dom == f @ Y.r >> Cup(Y, Y.r)
    >>> assert step.cod == X @ f.transpose() >> Cup(X, X.r)
    """
    def __init__(self, f: Diagram, *, is_dagger=False):
        self.f = f
        self.instantiate(self.category.cup_sliding, f,
                         name=f"CupSliding({f})", is_dagger=is_dagger)

    def forward(self, diagram: Diagram) -> rewrite.Rewrite:
        """ Move the cups of the snake below the original diagram. """
        snake = Snaking[self.category](self.f.dom) @ self.f.cod.r
        result = snake.whisker(right=diagram)
        n = len(self.f.dom)
        for start in reversed(range(n, 2 * n)):
            for i in range(start, start + len(diagram)):
                result >>= monoidal.Interchanging.at(result.cod, i, left=True)
        return result


class CapSliding[category](BendSliding):
    """
    Slide ``f`` from the right leg of a cap to its left as its transpose.

    Example
    -------
    >>> X, Y = map(Ty, "XY")
    >>> f = Box("f", X, Y)
    >>> step = CapSliding(f)
    >>> assert step.dom == Cap(X.r, X) >> X.r @ f
    >>> assert step.cod == Cap(Y.r, Y) >> f.transpose() @ Y
    """
    def __init__(self, f: Diagram, *, is_dagger=False):
        self.f = f
        self.instantiate(self.category.cap_sliding, f,
                         name=f"CapSliding({f})", is_dagger=is_dagger)

    def forward(self, diagram: Diagram) -> rewrite.Rewrite:
        """ Move the caps of the snake above the original diagram. """
        snake = self.f.dom.r @ Snaking[self.category](self.f.cod)
        result = snake.whisker(left=diagram)
        for end in range(len(self.f.cod)):
            for i in reversed(range(end, end + len(diagram))):
                result >>= monoidal.Interchanging.at(result.cod, i, left=True)
        return result


Id = Diagram.id


@Diagram.extend
class Equation(closed.monoidal.Equation):
    """ The :class:`closed.monoidal.Equation` of rigid diagrams. """


__getattr__ = deprecated_alias(__name__, {"Ob": "Wire", "PRO": "Nat"})


Bubble = Box.from_args

Diagram.Eval, Diagram.Curry = closed.monoidal.Eval, closed.monoidal.Curry

export(__name__)
