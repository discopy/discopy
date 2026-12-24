# -*- coding: utf-8 -*-

"""
The free symmetric category with a supply of spiders, also known as special
commutative `Frobenius algebras
<https://ncatlab.org/nlab/show/Frobenius+algebra>`_.

Diagrams in the free hypergraph category are faithfully encoded as
:class:`~discopy.cospan.hypergraph.Hypergraph`, i.e. cospans of labelled
hypergraphs, see :cite:t:`BonchiEtAl22`.

Their terms are those of the relational machine calculus of
:cite:t:`BarrettEtAl24`, see :class:`TermBase`: programs for a stack
machine that push and pop values, where a variable is a spider and each of
its pushes and pops one of its legs, so that a term has any number of
outputs and its dagger is its converse. A sequence reads from right to left
as the composition of functions does, and the head of the stack is its first
wire, so that a term reads from left to right as its outputs do.

>>> X, Y, Z = map(Ty, "XYZ")
>>> assert Equation(X(lambda a: a << a << a.dagger()).eval(), Spider(2, 2, X))
>>> assert Equation((X @ Y @ Z)(lambda a, b, c: c << a << b).eval(),
...                 Diagram.permutation([2, 0, 1], X @ Y @ Z))

Summary
-------

.. autosummary::
    :template: class.rst
    :nosignatures:
    :toctree:

    Wire
    Ty
    Nat
    Dim
    Layer
    Diagram
    Box
    Cospan
    Cup
    Cap
    Permutation
    Swap
    Spider
    Sum
    Feedback
    Feedforward
    Trace
    Wait
    Functor
    Equation
    SpiderStep
    Fusing
    EyePopping
    LegCrossing
    TermBase
    Value
    Variable
    Application
    Push
    Pop
    Sequence
    Choice
    Star
    Exists
    Kappa
    Machine

.. admonition:: Functions

    .. autosummary::
        :template: function.rst
        :nosignatures:
        :toctree:

        interleaving
        coherence
        let
"""

from __future__ import annotations

from abc import abstractmethod
from collections.abc import Callable
from copy import copy
from functools import reduce
from inspect import signature
from itertools import count, islice, product, repeat
from operator import index
from typing import TYPE_CHECKING, ClassVar, Self

from discopy import (
    cat, monoidal, copydiscard, mergenoise, compact, pivotal, combinatorial,
    symmetric, messages, rewrite)
from discopy import cospan
from discopy.abc import (
    Category, HypergraphCategory, MonoidalCategory)

from discopy.cat import category, parameters
from discopy.feedback.closed import copydiscard as traced
from discopy.testable import Rule
from discopy.python import finset
from discopy.testable import (
    Equation as AbstractEquation, Serialisable, Sortable, TestableGeneric,
    axiom)
from discopy.drawing import string
from discopy.drawing.string import Node, Point, between
from discopy.utils import (
    export, AxiomError, NamedGeneric,
    assert_isatomic, assert_iscomposable, deprecated_alias, factory_key,
    factory_name, from_tree)

if TYPE_CHECKING:
    from hypothesis import strategies as st


DEFAULT = ""
""" The location of a push or a pop that names none: the default stack. """


class Wire(compact.Wire):
    """
    A hypergraph object is a self-dual pivotal object: its adjoints are the
    object itself the other way round, from its codomain to its domain.

    It has one winding, so its winding number is read modulo one, i.e. it is
    always zero.

    Parameters:
        name : The name of the object.
        z : The winding number, zero up to its one winding.

    >>> from discopy.monoidal import Colour
    >>> x = Wire("x", dom=Colour("a"), cod=Colour("b"))
    >>> assert x.l == x.r and (x.l.dom, x.l.cod) == (x.cod, x.dom)
    >>> assert x.l.l == x and Wire("y").l == Wire("y")
    >>> assert Wire("y", 1) == Wire("y") and Wire("y", 1).l.l == Wire("y")
    """
    def __setstate__(self, state):
        super().__setstate__(state)
        self.z %= len(self.windings)

    def __init__(self, *args, **params):
        super().__init__(*args, **params)
        self.z %= len(self.windings)

    @property
    def l(self) -> Self:
        """ The object the other way round, from its codomain to its domain.
        """
        result = copy(self)
        result.dom, result.cod = self.cod, self.dom
        return result

    r = l
    windings = (0, )


@category
class Ty(compact.Ty, traced.Ty, mergenoise.Ty):
    """
    A hypergraph type is a compact type with hypergraph objects inside, and a
    closed copy-discard feedback type, as a hypergraph diagram is a compact
    diagram and a traced closed copy-discard one.

    >>> from discopy import closed
    >>> X = Ty("X")
    >>> assert isinstance(X, closed.copydiscard.Ty)
    >>> assert isinstance(Diagram.id(X), closed.copydiscard.Diagram)

    Parameters:
        inside (hypergraph.Wire) : The objects inside the type.
    """
    Atom = Wire

    def __call__(self, function: Callable | str,
                 location: str = DEFAULT) -> TermBase:
        """
        The kappa abstraction of a Python function from a variable for each
        wire of the type to a term of the relational machine calculus, see
        :class:`Kappa`: it binds the variables and pops the stack into them,
        the first variable first, as the head of the stack is its first
        wire. A kappa is only outermost or the head of a ``let``: a kappa in
        a kappa would be a lambda, which is not built yet, so it is refused
        rather than read as a pop. A string is a constant: the box of that
        name with no input, applied to no value.

        Parameters:
            function : The body, as a function of the variables.
            location : The stack the variables are popped from.

        Example
        -------
        >>> X, Y = map(Ty, "XY")
        >>> copy = X(lambda a: a << a)
        >>> assert copy.desugar() == X.exists(lambda a: a << a << a.dagger())
        >>> assert Equation(copy.eval(), Spider(1, 2, X))
        >>> g = Box("g", X @ Y, X)
        >>> assert Equation((X @ Y)(lambda a, b: g(a, b)).eval(), g)
        >>> X(lambda a: Y(lambda b: g(a, b)))
        Traceback (most recent call last):
            ...
        ValueError: Expected a kappa outermost or bound by a let, got \
Y(lambda b: g(a, b)): a kappa in a kappa is a lambda.
        >>> assert X("c") == Box("c", Ty(), X)()
        """
        if isinstance(function, str):
            return Application(Diagram.Box(function, self[:0], self))
        variables, body = self.bind(function)
        if isinstance(body, Kappa):
            raise ValueError("Expected a kappa outermost or bound by a let, "
                             f"got {body}: a kappa in a kappa is a lambda.")
        return Kappa(variables, body, location) if variables else body

    def exists(self, function: Callable, phase=None) -> TermBase:
        """
        The binding of a fresh variable for each wire of the type in the
        term a Python function returns, the :math:`\\exists x. M` of the
        relational machine calculus, see :class:`Exists`.

        Parameters:
            function : The body, as a function of the variables.
            phase : The phase of the spider of its variable, or a tuple of
                one for each, none if ``None``.

        Example
        -------
        >>> X = Ty("X")
        >>> cap = X.exists(lambda a: a << a)
        >>> assert Equation(cap.eval(), Spider(0, 2, X))
        >>> print(X.exists(lambda a: a << a.dagger(), phase=.25))
        X.exists(lambda a: a << a.dagger(), phase=0.25)
        """
        variables, body = self.bind(function)
        if phase is not None and not isinstance(phase, tuple):
            phase = (phase, )
        return Exists(variables, body, phase) if variables else body

    def bind(self, function: Callable
             ) -> tuple[tuple[Variable, ...], TermBase]:
        """
        A variable for each wire of the type, named by the parameters of a
        Python function, and the term the function returns on them.

        >>> X = Ty("X")
        >>> variables, body = (X @ X).bind(lambda a, b: b << a)
        >>> assert variables == (Variable("a", X), Variable("b", X))
        >>> assert body == variables[1] << variables[0]
        """
        names = list(signature(function).parameters)
        if len(names) != len(self):
            raise ValueError(f"Expected {len(self)} variables for {self}, "
                             f"got {', '.join(names) or 'none'}.")
        variables = tuple(map(Variable, names, self))
        return variables, TermBase.cast(function(*variables))


@category
class Dim(monoidal.Dim, Ty):
    """
    A dimension is a tuple of integers greater than one seen as a type. Its
    adjoints are its reversal and it has no winding, so :meth:`unwind` is
    the identity.

    Example
    -------
    >>> assert Dim(2, 3).l == Dim(2, 3).r == Dim(3, 2)
    >>> assert Dim(2).unwind() == Dim(2)
    """

    Nat = Ty.Nat
    l = r = property(lambda self: self.ar(*self.inside[::-1]))

    def unwind(self) -> Dim:
        """
        The identity: a dimension has no winding.

        >>> assert Dim(2).unwind() == Dim(2)
        """
        return self


class Layer(compact.Layer):
    """
    A tensor product of generators and non-empty plumbing, where plumbing is
    a type when it is the identity and a :class:`Cospan` otherwise, i.e.
    permutations, phase-free spiders and the cups and caps of a self-dual
    wire. Plumbing components are coalesced, so that the layer alternates
    between cospans and generators.

    A category below hypergraph whose spiders are not its own cospans, e.g.
    :mod:`~discopy.tensor`, keeps them as generators, and only its
    permutations as plumbing.

    Parameters:
        inside : Generators and plumbing, with at least one generator or one
                 cospan other than the identity.

    Example
    -------
    >>> X, Y = map(Ty, "XY")
    >>> f = Box("f", X, Y)
    >>> assert Layer(Spider(1, 2, X), Y, f).boxes_or_types == (
    ...     Cospan(X @ Y, [0, 1], [0, 0, 1]), f)
    """
    @classmethod
    def is_plumbing_box(cls, value: Ty | Box) -> bool:
        """
        Whether a component is a permutation, or a cospan of a category that
        has its own, see :attr:`Diagram.Cospan`.
        """
        return isinstance(value, symmetric.Permutation)\
            or getattr(value, "legs", None) is not None\
            and value.ar.Cospan.ar is value.ar


@category
class Diagram(
        compact.Diagram, traced.Diagram, mergenoise.Diagram,
        HypergraphCategory):
    """
    A hypergraph diagram is a compact, copy-discard and merge-noise diagram.

    Parameters:
        inside(Layer) : The layers of the diagram.
        dom (Ty) : The domain of the diagram, i.e. its input.
        cod (Ty) : The codomain of the diagram, i.e. its output.
    """
    Sum: ClassVar[type["compact.Sum"]]
    Box: ClassVar[type["Box"]]
    Functor: ClassVar[type["Functor"]]
    Cup: ClassVar[type["Cup"]]
    Cap: ClassVar[type["Cap"]]
    Swap: ClassVar[type["Swap"]]
    Permutation: ClassVar[type["Permutation"]]

    ob = Ty
    Layer = Layer
    Plumbing = None

    def converse(self) -> Diagram:
        """
        The relational converse of the diagram: its hypergraph with its
        domain and codomain exchanged, every box kept as it is, i.e. each
        wire of the boundary bent to the other side in the same order, and
        the phase of each spider negated, as the dagger of a Z spider does. It
        is the :meth:`TermBase.dagger` of the relational machine calculus,
        which keeps a box and pops what it pushed, so that the converse of
        a box is its rotation followed by the swap that restores the order
        of its wires, not its :meth:`dagger`.

        Example
        -------
        >>> X, Y = map(Ty, "XY")
        >>> f = Box("f", X @ Y, X)
        >>> assert Equation(f.converse(), f.rotate() >> Swap(Y, X))
        >>> assert Equation(f.converse().converse(), f)
        """
        graph = self.to_hypergraph()
        return type(graph)(
            graph.cod, graph.dom, graph.boxes,
            (graph.cod_wires, graph.box_wires, graph.dom_wires),
            graph.spider_types, phases=tuple(-p for p in graph.phases)
        ).to_diagram()  # ty: ignore[invalid-return-type]

    def to_term(self) -> TermBase:
        """
        The term of the relational machine calculus of the diagram, in
        normal form and of any number of outputs, see
        :meth:`TermBase.from_diagram`, rather than the lambda term of
        :meth:`~discopy.closed.copydiscard.Diagram.to_term`, a term of the
        category of the diagram.

        >>> X = Ty("X")
        >>> print(Spider(1, 2, X).to_term())
        X(lambda x0: x0 << x0)
        >>> assert Spider(1, 2, X).to_term().category is Diagram
        """
        return self.TermBase[self.ar].from_diagram(self)

    dagger_involution = Category.dagger_involution
    dagger_contravariance = Category.dagger_contravariance
    dagger_monoidality = MonoidalCategory.dagger_monoidality

    @classmethod
    def from_cospan(cls, apex: Ty, left, right) -> Diagram:
        """
        A native :class:`Cospan` box when the category has a matching
        cospan factory, its decomposition by
        :meth:`~discopy.abc.HypergraphCategory.cospan` otherwise. A bijection
        becomes :meth:`from_permutation`, the identity the identity diagram.

        Parameters:
            apex : The type of each point of the apex.
            left : The point of each input.
            right : The point of each output.

        Example
        -------
        >>> X, Y = map(Ty, "XY")
        >>> assert Diagram.from_cospan(X @ Y, [1, 0], [0, 1]) == Swap(Y, X)
        """
        left, right = list(left), list(right)
        dom = apex[:0].tensor(*(apex[k:k + 1] for k in left))
        if len(left) == len(right) == len(apex)\
                and sorted(left) == sorted(right) == list(range(len(apex))):
            perm = [left.index(k) for k in right]
            result = cls.from_permutation(perm, dom)
            return result  # ty: ignore[invalid-return-type]
        if cls.Cospan.ar is cls:
            return cls.Cospan(apex, left, right)
        return super().from_cospan(apex, left, right)

    @classmethod
    def from_cofunction(cls, cofunc, dom: Ty) -> Diagram:
        """
        The cospan of a cofunction, i.e. with the identity as left leg.

        >>> X, Y = map(Ty, "XY")
        >>> assert Diagram.from_cofunction([1, 0, 0], X @ Y)\\
        ...     == Cospan(X @ Y, [0, 1], [1, 0, 0])
        """
        if cls.Cospan.ar is not cls:
            return super().from_cofunction(
                cofunc, dom)  # ty: ignore[invalid-return-type]
        return cls.from_cospan(dom, range(len(dom)), cofunc)

    @classmethod
    def from_function(cls, func, cod: Ty) -> Diagram:
        """
        The cospan of a function, i.e. with the identity as right leg.

        >>> X, Y = map(Ty, "XY")
        >>> assert Diagram.from_function([1, 0, 0], X @ Y)\\
        ...     == Cospan(X @ Y, [1, 0, 0], [0, 1])
        """
        if cls.Cospan.ar is not cls:
            return super().from_function(
                func, cod)  # ty: ignore[invalid-return-type]
        return cls.from_cospan(cod, func, range(len(cod)))

    @classmethod
    def caps(cls, left, right):
        return cls.cups(left, right).dagger()

    @classmethod
    def spiders(cls, n_legs_in: int, n_legs_out: int, typ: Ty, phases=None
                ) -> Diagram:
        """
        The spiders on a given type with ``n_legs_in`` and ``n_legs_out`` and
        some optional vector of ``phases``.

        Parameters:
            n_legs_in : The number of legs in for each spider.
            n_legs_out : The number of legs out for each spider.
            typ : The type of the spiders.
            phases : The phase for each spider.
        """
        n_legs_in, n_legs_out = index(n_legs_in), index(n_legs_out)
        if phases is None and len(typ) != 1\
                and getattr(cls, "Cospan", None)\
                and cls.Cospan.ar is cls:
            spiders = finset.Cospan.spiders(n_legs_in, n_legs_out, len(typ))
            return cls.from_cospan(typ, spiders.left, spiders.right)
        return interleaving(cls, cls.Spider)(
            n_legs_in, n_legs_out, typ, phases)

    def unfuse(self) -> Diagram:
        """
        Unfuse arbitrary spiders into spiders with one or three legs.

        See Also
        --------
        This calls :func:`coherence`.

        Example
        -------
        >>> spider = Spider(3, 5, Ty(""), "$\\\\phi$") @ Ty()
        >>> Equation(spider, spider.unfuse(), symbol="$\\\\mapsto$").draw(
        ...     doctest="docs/_static/cospan/unfuse.svg")

        .. image:: /_static/cospan/unfuse.svg
            :align: center
        """
        F = compact.Functor(
            ob_map=lambda x: x, ar_map=lambda f:
                f.unfuse() if isinstance(f, Spider)
                else f.to_spiders().unfuse() if isinstance(f, Cospan) else f,
            dom=self.ar, cod=self.ar)
        return F(self)


@Diagram.extend
class Box(traced.Diagram.Box, compact.Box, mergenoise.Diagram.Box, Diagram):
    """
    A hypergraph box is a compact, copy-discard and merge-noise box in a
    diagram, its rotations keeping its flags as its dagger does, which hold
    of neither, as the transpose of a total function need not be one.

    Parameters:
        name (str) : The name of the box.
        dom (Ty) : The domain of the box, i.e. its input.
        cod (Ty) : The codomain of the box, i.e. its output.

    Example
    -------
    >>> X = Ty("X")
    >>> f = Box("f", X, X)
    >>> assert not f.is_deterministic and not f.is_affine
    >>> assert f.r[::-1][::-1] == f.r and f.r.l == f
    >>> g = Box("g", X, X, is_deterministic=True, is_affine=True)
    >>> assert g.is_cartesian and not g.r.is_affine
    """
    serialised_attrs = pivotal.Box.serialised_attrs + (
        "is_deterministic", "is_affine")

    def __init__(self, *args, is_deterministic=False, is_affine=False,
                 **params):
        super().__init__(*args, **params)
        self.deterministic, self.affine = is_deterministic, is_affine

    @property
    def is_deterministic(self) -> bool:
        """ Whether the box is deterministic, never when it is rotated. """
        return super().is_deterministic and not self.z

    @property
    def is_affine(self) -> bool:
        """ Whether the box is affine, never when it is rotated. """
        return super().is_affine and not self.z

    @is_deterministic.setter
    def is_deterministic(self, value: bool):
        self.deterministic = value

    @is_affine.setter
    def is_affine(self, value: bool):
        self.affine = value

    def rotate(self, left=False):
        return self.flagged(super().rotate(left))

    def __call__(self, *args: Value) -> Value:
        """
        The box applied to values, a value of the relational machine
        calculus of the category of the box, see :class:`Application`,
        unless a class below calls a box otherwise, as
        :meth:`Diagram.from_callable` does while it runs.

        >>> X, Y = map(Ty, "XY")
        >>> f, a = Box("f", X, Y), Variable("a", X)
        >>> assert f(a) == Application(f, (a, )) and f(a).cod == Y
        """
        try:
            call = super().__call__
        except AttributeError:
            return Application[self.ar](self, args)
        return call(*args)


class Cospan(Box):
    """
    A cospan of finite sets as plumbing: input ``i`` and output ``j`` are
    legs of the spiders ``left[i]`` and ``right[j]`` of the apex, i.e.
    ``dom[i] == apex[left[i]]`` and ``cod[j] == apex[right[j]]``, so that a
    cospan holds a :class:`finset.Cospan <discopy.python.finset.Cospan>`, an
    arrow of the free hypergraph category on one object, see
    :cite:t:`Lack04`. A point that no leg reaches is a spider with no legs.

    It is the :class:`~discopy.mergenoise.Function` ``left`` into its apex
    then the :class:`~discopy.copydiscard.Cofunction` ``right`` out of it, i.e.
    its merges then its copies. A :class:`Layer` stores it as plumbing. A
    bijection constructs a :class:`Permutation`, a cospan with one point a
    :class:`Spider`, see :meth:`Diagram.from_cospan`, and the points are
    numbered as :class:`finset.Cospan <discopy.python.finset.Cospan>` does.
    It is the plumbing of Frobenius diagrams alone, not a factory, and their
    functions, copies and discards are those of copy-discard diagrams, their
    cofunctions, merges and noise those of merge-noise ones: a level below,
    e.g. :mod:`~discopy.quantum.zx`, inherits them all and so composes its
    own spiders and permutations instead.

    Parameters:
        apex : The type of each point of the apex.
        left : The point of each input.
        right : The point of each output.

    Examples
    --------
    >>> X, Y = map(Ty, "XY")
    >>> f = Cospan(X @ Y, [0, 1, 0], [1, 1])
    >>> assert f.dom == X @ Y @ X and f.cod == Y @ Y
    >>> assert Equation(f, X @ Swap(Y, X) >> Spider(2, 0, X) @ Spider(1, 2, Y))
    >>> assert Cospan(X, [0], [0, 0]) == Spider(1, 2, X)
    >>> assert Cospan(X @ Y, [0, 1], [1, 0]) == Swap(X, Y)

    Tensoring cospans gives one cospan, and so does a cup or a spider:

    >>> assert Spider(2, 0, X) @ Spider(1, 2, Y) @ X\\
    ...     == Cospan(X @ Y @ X, [0, 0, 1, 2], [1, 1, 2])
    >>> f.draw(doctest="docs/_static/hypergraph/cospan.svg")

    .. image:: /_static/hypergraph/cospan.svg
        :align: center
    """
    def __new__(cls, apex: Ty | None = None, left=None, right=None):
        if apex is None or cls is not cls.ar.Cospan:
            # the box a factory builds, which pylint misreads
            # pylint: disable-next=no-value-for-parameter
            return super().__new__(cls)
        left, right = list(
            left), list(right)  # ty: ignore[invalid-argument-type]
        if len(apex) == 1 and not any(left + right)\
                and not len(left) == len(right) == 1:
            factory = {(2, 0): cls.ar.Cup, (0, 2): cls.ar.Cap
                       }.get((len(left), len(right)))
            return factory(apex, apex) if factory\
                else cls.ar.Spider(len(left), len(right), apex)
        if len(left) == len(right) == len(apex)\
                and sorted(left) == sorted(right) == list(range(len(apex))):
            return cls.ar.from_cospan(apex, left, right)
        # the box a factory builds, which pylint misreads
        # pylint: disable-next=no-value-for-parameter
        return super().__new__(cls)

    def __init__(self, apex: Ty, left, right):
        order = finset.Cospan.order(left, right, len(apex))
        reached = len(set(left) | set(right))
        order[reached:] = sorted(
            order[reached:], key=lambda k: repr(apex[k:k + 1]))
        self.apex = apex[:0].tensor(*(apex[k:k + 1] for k in order))
        self.legs = finset.Cospan(left, right, len(apex))
        dom, cod = (self.apex[:0].tensor(*(
            self.apex[k:k + 1] for k in leg))
            for leg in (self.legs.left, self.legs.right))
        ins = [self.legs.left.count(k) for k in range(self.legs.apex)]
        Box.__init__(
            self, f"Cospan({self.legs.left}, {self.legs.right})", dom,
            cod, is_deterministic=all(ins), is_affine=set(ins) <= {1})

    def __getnewargs__(self):
        """
        The arguments of :meth:`__new__`, which a pickle reads.

        >>> X, Y = map(Ty, "XY")
        >>> f = Cospan(X @ Y, [0, 1, 0], [1, 1])
        >>> assert Cospan(*f.__getnewargs__()) == f
        """
        return self.apex, self.legs.left, self.legs.right

    @property
    def is_identity(self) -> bool:
        """ Whether the underlying cospan is the identity. """
        return self.legs == finset.Cospan.id(len(self.dom))

    @property
    def size(self) -> int:
        """
        The number of spiders the cospan fuses, i.e. of the points of its
        apex without exactly one leg in and one out, so that a permutation
        counts zero and a cup or a cap one, as their boxes do.

        >>> X, Y = map(Ty, "XY")
        >>> assert Diagram.spiders(2, 1, X @ Y).size == 2
        >>> assert Cospan(X @ Y, [0, 1], [1, 0]).size == 0
        """
        left, right = self.legs.left, self.legs.right
        return sum((left.count(k), right.count(k)) != (1, 1)
                   for k in range(self.legs.apex))

    def setoid(self):
        if self.is_identity:
            return (), self.dom, self.cod
        return factory_key(type(self)), self.apex, tuple(
            self.legs.left), tuple(
            self.legs.right)

    def to_spiders(self) -> Diagram:
        """
        The same cospan as the permutation that gathers the inputs of each
        point, its spider, then the permutation that scatters its outputs, a
        point with one leg on each side being a wire and one with two legs on
        the same side a cup or a cap. It is how a cospan is drawn and how a
        functor sends it, as each of these boxes.

        >>> X, Y = map(Ty, "XY")
        >>> print(Cospan(X @ Y, [0, 1, 0], [1, 1]).to_spiders())
        Permutation(X @ Y @ X, [0, 2, 1]) >> Cup(X, X) @ Spider(1, 2, Y)
        """
        left, right, apex = self.legs.left, self.legs.right, self.legs.apex
        m, n = len(self.dom), len(self.cod)
        ins, gather = finset.Function(
            left, m, apex).factorise()  # ty: ignore[invalid-argument-type]
        outs, scatter = finset.Function(
            right, n, apex).factorise()  # ty: ignore[invalid-argument-type]
        points = [self.apex[k:k + 1] for k in range(len(self.apex))]
        spiders = []
        for x, m, n in zip(points, ins, outs):
            spider = x if (m, n) == (1, 1)\
                else self.Cup(x, x) if (m, n) == (2, 0)\
                else self.Cap(x, x) if (m, n) == (0, 2)\
                else self.Spider(m, n, x)
            if spiders and isinstance(spider, Ty)\
                    and isinstance(spiders[-1], Ty):
                spiders[-1] = spiders[-1] @ spider
            else:
                spiders.append(spider)
        middle = self.Layer(*spiders, normalise=False)
        return self.ar.from_permutation(gather.dagger(), self.dom)\
            >> self.ar((middle, ), middle.dom, middle.cod)\
            >> self.ar.from_permutation(scatter, middle.cod)

    def to_drawing(self):
        """ Draw the cospan as its spiders, see :meth:`to_spiders`. """
        return self.to_spiders().to_drawing()

    def dagger(self) -> Diagram:
        """ The cospan the other way round, i.e. its legs swapped. """
        return self.ar.from_cospan(
            self.apex, self.legs.right, self.legs.left)

    def rotate(self, left=False):
        """ The cospan with each leg reversed and swapped with the other. """
        del left
        return self.ar.from_cospan(
            self.apex, self.legs.right[::-1], self.legs.left[::-1])

    def fuse(self, other: Cospan) -> Diagram:
        """
        The composite with another cospan as one cospan, i.e. their pushout,
        the identity diagram when it is the identity.

        Parameters:
            other : The cospan to compose with.

        >>> X = Ty("X")
        >>> assert Spider(1, 2, X).fuse(Spider(2, 1, X)) == Id(X)
        >>> assert Cap(X, X).fuse(Cup(X, X)) == Spider(0, 0, X)
        """
        assert_iscomposable(self, other)
        cospan, points = self.legs.pushout(other.legs)
        apex = [None] * cospan.apex
        for k, x in zip(points, self.apex @ other.apex):
            apex[k] = x
        return self.ar.from_cospan(
            self.apex[:0].tensor(*apex), cospan.left, cospan.right)

    def tensor(self, *others):
        """
        Tensoring plumbing with plumbing gives one wider cospan, a run of
        cospans and types coalescing into the disjoint union of their
        apexes, from which point the layers are those of an ordinary
        :meth:`~discopy.monoidal.Diagram.tensor`.

        >>> X, Y = map(Ty, "XY")
        >>> assert Spider(1, 0, X).tensor(Y, Cup(X, X))\\
        ...     == Cospan(X @ Y @ X, [0, 1, 2, 2], [1])
        """
        if not self.ar.Layer.is_plumbing_box(self):
            return self.ar.tensor(self, *others)
        left, right, apex = self.legs.left, self.legs.right, self.apex
        plumbing = 0
        while plumbing < len(others) and (
                isinstance(others[plumbing], Ty)
                or self.ar.Layer.is_plumbing_box(others[plumbing])
                or isinstance(others[plumbing], Diagram)
                and not others[plumbing].inside):
            other, plumbing = others[plumbing], plumbing + 1
            typ = other if isinstance(other, Ty) else other.dom
            ins, outs = 2 * (range(len(typ)), ) if isinstance(other, Ty)\
                or not other.inside else (other.legs.left, other.legs.right)
            left = left + [len(apex) + i for i in ins]
            right = right + [len(apex) + j for j in outs]
            apex = apex @ (typ if isinstance(other, Ty) or not other.inside
                           else other.apex)
        result = self.ar.from_cospan(apex, left, right) if plumbing\
            else self
        rest = others[plumbing:]
        return result if not rest else result.ar.tensor(result, *rest)

    def __rmatmul__(self, other):
        if not isinstance(other, Ty)\
                or not self.ar.Layer.is_plumbing_box(self):
            return super(Box, self).__rmatmul__(other)
        cospan = finset.Cospan.id(len(other)) @ self.legs
        return self.ar.from_cospan(
            other @ self.apex, cospan.left, cospan.right)

    def __str__(self):
        return f"Cospan({self.apex}, {self.legs.left}, {self.legs.right})"


@Diagram.extend
class Cup(compact.Cup, Box):  # ty: ignore[inconsistent-mro]
    """
    A hypergraph cup is a compact cup in a hypergraph diagram, i.e. the spider
    with two legs in, deterministic but not affine.

    Parameters:
        left (Ty) : The atomic type.
        right (Ty) : Its adjoint.
    """
    apex = property(lambda self: self.left)
    legs = property(lambda self: finset.Cospan.cups(1, 1)
                    if self.left == self.right else None)
    tensor, __rmatmul__, fuse = Cospan.tensor, Cospan.__rmatmul__, Cospan.fuse

    def __init__(self, left, right):
        super().__init__(left, right)
        self.affine = False

    def __setstate__(self, state):
        """
        Load a cup with its flags, which a pickle from before them lacks.

        >>> X = Ty("X")
        >>> cup, state = Cup(X, X.r), dict(Cup(X, X.r).__dict__)
        >>> del state["affine"]
        >>> old = Cup.__new__(Cup)
        >>> old.__setstate__(state)
        >>> assert old == cup and not old.is_affine
        """
        super().__setstate__(state)
        if "affine" not in state:
            self.affine = False


@Diagram.extend
class Cap(compact.Cap, Box):  # ty: ignore[inconsistent-mro]
    """
    A hypergraph cap is a compact cap in a hypergraph diagram, i.e. the spider
    with two legs out, neither deterministic nor affine.

    Parameters:
        left (Ty) : The atomic type.
        right (Ty) : Its adjoint.
    """
    apex = Cup.apex
    legs = property(lambda self: finset.Cospan.caps(1, 1)
                    if self.left == self.right else None)
    tensor, __rmatmul__, fuse = Cospan.tensor, Cospan.__rmatmul__, Cospan.fuse

    def __init__(self, left, right):
        super().__init__(left, right)
        self.deterministic = self.affine = False

    def __setstate__(self, state):
        super().__setstate__(state)
        if "affine" not in state:
            self.deterministic = self.affine = False


@Diagram.extend
class Permutation(  # ty: ignore[inconsistent-mro]
        compact.Permutation, traced.Permutation, mergenoise.Permutation,
        Box):
    """
    A permutation in a Frobenius diagram, i.e. a bijective :class:`Cospan`.

    >>> X, Y = map(Ty, "XY")
    >>> assert isinstance(Swap(X, Y), Cospan)
    >>> assert Swap(X, Y).legs == finset.Cospan([0, 1], [1, 0])
    """
    apex = property(lambda self: self.dom)
    legs = property(lambda self: finset.Cospan(
        list(range(len(self.dom))), list(self.perm), len(self.dom)))
    tensor, fuse = Cospan.tensor, Cospan.fuse

    is_deterministic = is_affine = property(lambda self: True)

    def to_drawing(self):
        """
        Draw the permutation of the wires it moves, between the wires it
        fixes on either side, so that it is drawn the same whiskered or
        not, as a hypergraph layer tensors the wires beside a permutation
        into it.

        >>> X = Ty("X")
        >>> perm = Permutation(X ** 4, [0, 2, 1, 3])
        >>> assert perm == X @ Swap(X, X) @ X
        >>> assert perm.to_drawing() == (X @ Swap(X, X) @ X).to_drawing()\\
        ...     == X.to_drawing() @ Swap(X, X).to_drawing() @ X.to_drawing()
        """
        perm, n = list(self.perm), len(self.dom)
        left = next((i for i, j in enumerate(perm) if i != j), n)
        right = n - next((i for i, j in reversed(list(enumerate(perm)))
                          if i != j), -1) - 1
        if left == n or (left, right) == (0, 0):
            return super().to_drawing()
        inside = self.ar.Permutation(self.dom[left:n - right], [
            j - left for j in perm[left:n - right]])
        return self.dom[:left].to_drawing() @ inside.to_drawing()\
            @ self.dom[n - right:].to_drawing()


@Diagram.extend
class Swap(Permutation, compact.Swap, traced.Diagram.Swap,
           mergenoise.Diagram.Swap, Box):
    """
    A hypergraph swap is a compact, copy-discard and merge-noise swap in a
    diagram.

    Parameters:
        left (Ty) : The type on the top left and bottom right.
        right (Ty) : The type on the top right and bottom left.
    """

    def rotate(self, left=False):
        del left
        return self


@Diagram.factory
class Spider(Box):
    """
    The spider with :code:`n_legs_in` and :code:`n_legs_out`
    on a given atomic type, with some optional phase as ``data``.

    Its flags are those of its legs and phase, by spider fusion: it is
    deterministic when it has a leg in and no phase, affine when it has
    exactly one leg in and no phase.

    Parameters:
        n_legs_in : The number of legs in.
        n_legs_out : The number of legs out.
        typ : The type of the spider.
        data : The phase of the spider.
        is_dagger : Whether the spider is marked as a dagger, which only
            a phased one is.

    Examples
    --------
    >>> X = Ty("X")
    >>> spider = Spider(1, 2, X)
    >>> assert spider.dom == X and spider.cod == X @ X
    >>> assert spider.is_cartesian and not spider.r.is_affine
    >>> assert not Spider(1, 2, X, 0.5).is_deterministic
    """
    draw_as_spider = True
    color = "black"
    deterministic = affine = True
    apex = property(lambda self: self.typ)
    legs = property(lambda self: finset.Cospan.spiders(
        len(self.dom), len(self.cod), 1) if self.phase is None else None)
    tensor, __rmatmul__, fuse = Cospan.tensor, Cospan.__rmatmul__, Cospan.fuse

    @property
    def rule(self) -> Rule | None:
        """
        The spider of the category, but for a spider with a phase.

        Example
        -------
        >>> spider = Spider(2, 1, Ty("X"))
        >>> assert spider.rule(**spider.premises) == spider
        >>> assert Spider(2, 1, Ty("X"), data=.5).rule is None
        """
        return None if self.phase is not None else self.ar.spider

    @property
    def premises(self) -> dict:
        """
        The type of the spider and the number of its legs.

        Example
        -------
        >>> spider = Spider(2, 1, Ty("X"))
        >>> assert spider.premises == {"x": Ty("X"), "m": 2, "n": 1}
        """
        return {"x": self.typ, "m": len(self.dom), "n": len(self.cod)}

    serialised_attrs = ()

    def __init__(self, n_legs_in: int, n_legs_out: int, typ: Ty, data=None,
                 is_dagger=False, **params):
        assert_isatomic(typ)
        n_legs_in, n_legs_out = index(n_legs_in), index(n_legs_out)
        self.typ = typ
        is_dagger = is_dagger and bool(data)
        str_data = "" if data is None else f", {data}"
        n_in, n_out = (n_legs_out, n_legs_in) if is_dagger\
            else (n_legs_in, n_legs_out)
        name = type(self).__name__ + f"({n_in}, {n_out}, {typ}{str_data})"
        dom, cod = typ ** n_legs_in, typ ** n_legs_out
        Box.__init__(
            self, name, dom, cod, data=data, is_dagger=is_dagger,
            is_deterministic=n_legs_in > 0 and not data,
            is_affine=n_legs_in == 1 and not data, **params)
        self.drawing_name = "" if not data else str(data)

    def __setstate__(self, state):
        if "_name" in state and state["_name"] == type(self).__name__:
            phase = state.get("_data", None)
            str_data = "" if phase is None else f", {phase}"
            dom, cod, state["typ"] = (
                state["_dom"], state["_cod"], state.pop("_typ"))
            state["_name"] = type(self).__name__\
                + f"({dom.n}, {cod.n}, {state['typ']}{str_data})"
        super().__setstate__(state)
        if "affine" not in state:
            self.deterministic = len(self.dom) > 0 and not self.phase
            self.affine = len(self.dom) == 1 and not self.phase

    def __getnewargs__(self):
        """ The arguments of the constructor, which a pickle reads.

        >>> X = Ty("X")
        >>> spider = Spider(1, 2, X, .5)
        >>> assert Spider(*spider.__getnewargs__()) == spider
        """
        return (
            len(self.dom), len(self.cod), self.typ, self.phase, self.is_dagger)

    @classmethod
    # pylint: disable-next=arguments-differ  # drawn with no boundary
    def strategy(cls, *, types=None):
        """
        Generate a spider on an atomic type with up to two legs a side,
        with or without a phase, and a phased one marked as a dagger or not.

        Parameters:
            types : The strategy to draw the types from, see
                :meth:`atomic_strategy`.
        """
        from hypothesis import strategies as st

        legs = st.sampled_from(((0, 1), (1, 0), (1, 2), (2, 1), (2, 2)))
        phases = st.sampled_from((None, 0.25, 0.5))
        return st.tuples(
            legs, cls.atomic_strategy(types), phases, st.booleans()).map(
                lambda args: cls(*args[0], *args[1:3], is_dagger=args[3]))

    @property
    def phase(self):
        """ The phase of the spider. """
        return self.data

    def __repr__(self):
        phase = "" if self.phase is None else f", {repr(self.phase)}"
        is_dagger = ", is_dagger=True" if self.is_dagger else ""
        return factory_name(type(self)) + f"({len(self.dom)}, {len(self.cod)}"\
            f", {repr(self.typ)}{phase}{is_dagger})"

    def dagger(self):
        """
        The dagger of a spider with no phase, i.e. ``None`` or zero as for its
        flags, is the spider with its legs swapped. A phased spider is a
        generator: its dagger keeps its phase and is marked as a dagger, so
        that any phase has one, a functor maps it to the dagger of its image,
        and negating a phase is left to :mod:`~discopy.quantum.zx`, where
        phases form a group.

        >>> X = Ty("X")
        >>> spider = Spider(1, 2, X, "$\\\\phi$")
        >>> print(spider.dagger())
        Spider(1, 2, X, $\\phi$)[::-1]
        >>> assert spider.dagger().dagger() == spider
        >>> assert Spider(1, 2, X).dagger() == Spider(2, 1, X)
        >>> assert Spider(1, 2, X, 0).dagger() == Spider(2, 1, X, 0)
        >>> assert Spider(1, 2, X, is_dagger=True) == Spider(1, 2, X)
        """
        return type(self)(len(self.cod), len(self.dom), self.typ, self.phase,
                          is_dagger=not self.is_dagger)

    @classmethod
    def from_tree(cls, tree: dict) -> Spider:
        """
        Decode a spider from its tree, whose phase a tree from before
        rel-int/discopy-next#763 holds as :code:`phase`.

        >>> from discopy.utils import dumps, loads
        >>> X = Ty("X")
        >>> assert loads(dumps(Spider(1, 2, X, .5))) == Spider(1, 2, X, .5)
        >>> tree = Spider(1, 2, X).to_tree() | {"phase": .5}
        >>> assert Spider.from_tree(tree) == Spider(1, 2, X, .5)
        """
        return super().from_tree({
            "data" if key == "phase" and "phase" not in {
                param.name for param in parameters(cls)} else key: value
            for key, value in tree.items()})

    def rotate(self, left=False):
        del left
        return type(self)(len(self.cod), len(self.dom), self.typ, self.phase,
                          is_dagger=self.is_dagger)

    def unfuse(self) -> Diagram:
        if self.is_dagger:
            return self.dagger().unfuse().dagger()
        return coherence(self.ar, type(self))(
            len(self.dom), len(self.cod), self.typ, self.phase)


@Diagram.extend
class Sum:
    """ A Frobenius sum, which has a converse. """
    def converse(self) -> Sum:
        """
        The sum of the :meth:`Diagram.converse` of its terms.

        Example
        -------
        >>> X, Y = map(Ty, "XY")
        >>> f, g = Box("f", X, Y), Box("g", X, Y)
        >>> assert Equation((f + g).converse(), f.converse() + g.converse())
        """
        return type(self)(
            tuple(term.converse() for term in self.terms),
            self.cod, self.dom)


@Diagram.extend
class Functor(compact.Functor, traced.Functor, mergenoise.Functor):
    """
    A hypergraph functor is a compact functor that preserves spiders.

    A spider with no phase is the Frobenius structure, mapped to the spiders
    of the codomain; a spider with a phase is a generator, mapped by
    ``ar_map`` like any box, e.g. the Z and X spiders of
    :mod:`~discopy.quantum.zx`.

    Parameters:
        ob_map (Mapping[Ty, Ty]) :
            Map from atomic :class:`Ty` to :code:`cod.ob`.
        ar_map (Mapping[Box, Diagram]) : Map from :class:`Box` to :code:`cod`.
        cod (~discopy.abc.Category) : The codomain of the functor.
    """

    dom = cod = Diagram
    requires = HypergraphCategory

    def __call__(self, other):
        if isinstance(other, Cospan)\
                and not isinstance(other, symmetric.Permutation):
            return self(other.to_spiders())
        if isinstance(other, copydiscard.Copy)\
                or isinstance(other, Box) and other.args:
            return copydiscard.Functor.__call__(self, other)
        if isinstance(other, mergenoise.Merge):
            return mergenoise.Functor.__call__(self, other)
        return compact.Functor.__call__(self, other)


def interleaving(cls: type, factory: Callable
                 ) -> Callable[..., Diagram]:
    """
    Take a ``factory`` for spiders of atomic types and extend it recursively.

    Parameters:
        cls : A diagram factory, e.g. :class:`Diagram`.
        factory : A factory for spiders of atomic types, e.g. :class:`Spider`.
    """
    def method(n_legs_in, n_legs_out, typ, phases=None):
        phases = phases or len(typ) * [None]
        if len(typ) == 1:
            return factory(n_legs_in, n_legs_out, typ, phases[0])
        result = cls.id(typ[:0]).tensor(*[
            factory(n_legs_in, n_legs_out, x, p) for x, p in zip(typ, phases)])
        for i, t in enumerate(typ):
            for j in range(n_legs_in - 1):
                result <<= result.dom[:i * j + i + j] @ cls.swap(
                    t, result.dom[i * j + i + j:i * n_legs_in + j]
                ) @ result.dom[i * n_legs_in + j + 1:]
            for j in range(n_legs_out - 1):
                result >>= result.cod[:i * j + i + j] @ cls.swap(
                    result.cod[i * j + i + j:i * n_legs_out + j], t
                ) @ result.cod[i * n_legs_out + j + 1:]
        return result

    return method


def coherence(cls: type, factory: Callable
              ) -> Callable[..., Diagram]:
    """
    Take a ``factory`` for spiders with one or three legs of atomic types
    and extend it recursively to arbitrary spiders of atomic types.

    Parameters:
        cls : A diagram factory, e.g. :class:`Diagram`.
        factory : A factory for spiders of atomic types, e.g. :class:`Spider`.

    See Also
    --------
    This is called by :meth:`hypergraph.Diagram.unfuse`.

    Note
    ----
    If the spider has a non-trivial phase then we also output a phase shifter.

    Example
    -------
    >>> print(Spider(2, 2, Ty("X"), 0.5).unfuse())
    Spider(2, 1, X) >> Spider(1, 1, X, 0.5) >> Spider(1, 2, X)
    """
    def method(a, b, x, phase=None):
        if phase is not None:  # Coherence for phase shifters.
            return method(a, 1, x)\
                >> factory(1, 1, x, phase)\
                >> method(1, b, x)
        if (a, b) in [(0, 1), (1, 0), (2, 1), (1, 2)]:
            return factory(a, b, x)
        if (a, b) == (1, 1):  # Speciality: one-to-one spiders are identity.
            return cls.id(x)
        if a < b:  # Cut the work in two.
            return method(b, a, x[::-1]).rotate()
        if b != 1:
            return method(a, 1, x) >> method(1, b, x)
        if a % 2:  # We can now assume a is odd and b == 1.
            return method(a - 1, 1, x) @ x >> factory(2, 1, x)
        # We can now assume a is even and b == 1.
        half_spiders = method(a // 2, 1, x)
        return half_spiders @ half_spiders >> factory(2, 1, x)

    return method


Map = combinatorial.Map[Diagram]

Diagram.map_agreement = vars(copydiscard.Diagram)["map_agreement"]
Diagram.TermBase = Ty.TermBase = copydiscard.Diagram.TermBase
# Frobenius diagrams make no generators of their own for the plumbing their
# spiders absorb: a cospan is theirs alone, a copy or a merge a Markov one.
Diagram.Cospan = Cospan
Diagram.Cofunction = copydiscard.Cofunction
Diagram.Function = mergenoise.Function
Diagram.Copy, Diagram.Discard = copydiscard.Copy, copydiscard.Discard
Diagram.Merge, Diagram.Noise = mergenoise.Merge, mergenoise.Noise
Layer.plumbing = (Ty, Cospan)
Cospan.register(Permutation)
Diagram.str_transparency = compact.Diagram.str_transparency.modulo(
    Diagram.to_hypergraph)
Hypergraph = cospan.hypergraph.Hypergraph[Diagram]
Id = Diagram.id


class SpiderStep[category](rewrite.Equation):
    """
    A step of the rewrites of spiders, i.e. of the laws of a special
    commutative Frobenius algebra: :class:`Fusing`, :class:`EyePopping` and
    :class:`LegCrossing`, whose frames all move the drawing of the domain to
    that of the codomain, see :meth:`frame`, each node to its :meth:`place`.

    Each is an equation of diagrams, see :class:`~discopy.rewrite.Equation`,
    the instance of its law in one shape, a step derived from the laws in
    the others: its :attr:`proof` is the 3-cell from the step to the
    instance, or to the rewrite of instances it is derived as.

    Example
    -------
    >>> X = Ty("X")
    >>> step = LegCrossing(Spider(2, 1, X), 0)
    >>> assert isinstance(step, SpiderStep) and step
    >>> assert isinstance(step, Diagram.Equation)
    >>> assert SpiderStep.levels(Diagram) == (Diagram.Equation[Diagram], )
    """
    __str__, to_tree = rewrite.Step.__str__, rewrite.Step.to_tree
    from_tree = classmethod(rewrite.Step.from_tree.__func__)

    @classmethod
    def levels(cls, C) -> tuple[type, ...]:
        """ The equations of the category, of which a spider step is one. """
        return (C.Equation[C], )

    @staticmethod
    def category_of(*args, **kwargs) -> type:
        """ The category of the first argument, a spider. """
        return (args[0] if args else next(iter(kwargs.values()))).ar

    def dagger(self) -> SpiderStep:
        return self.rebuild(is_dagger=not self.is_dagger)

    def law(self) -> rewrite.Rewrite | None:
        """
        The instance of the law the step is, or the rewrite of instances of
        the laws of spiders it is derived as, in the order the step goes,
        ``None`` when the step has a shape not derived from them.
        """

    @property
    def proof(self) -> rewrite.Equation | None:
        """
        The 3-cell from the step to the instance of its law or the rewrite
        of instances it is derived as, see :meth:`law`, ``None`` for the
        shapes that do not follow from the laws of spiders alone, see
        `next#1309 <https://github.com/rel-int/discopy-next/issues/1309>`_.

        >>> X = Ty("X")
        >>> cell = Fusing(Spider(2, 1, X), Spider(1, 3, X)).dagger().proof
        >>> print(cell.cod.captions)
        ['fusing']
        >>> assert cell.cod.dom == Spider(2, 3, X)
        >>> assert Fusing(Spider(1, 2, X), Spider(2, 1, X), 1).proof is None
        """
        law = self.law()
        return None if law is None else self.ar.Equation(
            self, law, name=self.caption)

    def place(self, node: Node, source: string.Diagram,
              target: string.Diagram) -> Point:
        """
        Where a node of the drawing of the domain goes in that of the
        codomain: the same node on the boundary by default.

        Parameters:
            node : The node of ``source``.
            source : The drawing of the domain, as it is drawn.
            target : The drawing of the codomain, as it is drawn.
        """
        del source
        return target.positions[Node(node.kind, **node.data)]

    def frame(self, t: float) -> string.Diagram:
        """
        Every node moves in a straight line to its :meth:`place` in the
        codomain, at constant speed for fusion, easing in and out for an
        eye or a crossing. The wire left by an eye keeps both ends fixed
        and occupies the space of the eye until the next layout move,
        see :meth:`~discopy.rewrite.Rewrite.moves`.
        A spider stays where its node is, rather than between its legs as
        :meth:`~discopy.drawing.string.Diagram.add_box_corners` puts it, and
        the spiders fade out when the codomain has none. Each box is
        ``placed``, so that :meth:`~discopy.drawing.string.Diagram.then` moves
        none of its outputs and the frame is drawn the same in any context. The
        dagger plays it backwards.

        Parameters:
            t : The fraction of the way, from ``0`` to ``1``.

        Example
        -------
        >>> X = Ty("X")
        >>> step = Fusing(Spider(1, 2, X), Spider(2, 1, X), 1)
        >>> half = step.frame(.5)
        >>> top, bottom = half.box_nodes
        >>> print(half.positions[top], half.positions[bottom])
        Point(x=1.0, y=1.0) Point(x=1.5, y=0.5)
        >>> assert step.frame(1) == step.cod.to_drawing()
        >>> assert step.dagger().frame(.25) == step.frame(.75)
        """
        if self.is_dagger:
            return self.dagger().frame(1 - t)
        source, target = self.dom.to_drawing(), self.cod.to_drawing()
        if target.is_identity:
            target = target.relabel_nodes(positions={
                n: source.positions[n] for n in target.nodes})
            target.width, target.height = source.width, source.height
        if t in (0, 1):
            return (source, target)[int(t)]
        opacity = 1.
        if isinstance(self, EyePopping):
            if t >= .75:
                u = 4 * (1 - t)
                opacity = u * u * (3 - 2 * u)
                # SVG rounds to six decimals. Manim reads no colour at zero.
                if not round(opacity, 6):
                    return target
                source = self.category.Spider(1, 1, self.x).to_drawing()
            t = min(1., t / .75)
        start, end = source.framed(), target.framed()

        if not isinstance(self, Fusing):
            t = t * t * (3 - 2 * t)
        positions = {
            n: between(start.positions[n], self.place(n, start, end), t)
            for n in source.nodes}
        result = source.relabel_nodes(positions=positions)
        result.width = start.width + t * (end.width - start.width)
        result.height = start.height + t * (end.height - start.height)
        result.add_box_corners()
        result.relabel_nodes(copy=False, positions={
            node: positions[node] for node in result.box_nodes})
        placed = {node: Node("box", j=node.j, box=copy(node.box))
                  for node in result.box_nodes}
        for node in placed.values():
            node.box.placed = True
            if target.is_identity and node.box.draw_as_spider:
                # A halo wider than the shrinking eye cuts its own wire.
                node.box.fading = True
                node.box.color = (0, 0, 0, opacity)
            if isinstance(self, LegCrossing) and node.box.is_crossing:
                node.box.absorption = t ** 4, self.out
        result = result.relabel_nodes(placed)
        result.boxes = tuple(node.box for node in result.box_nodes)
        return result


class Fusing(SpiderStep):
    """
    Spider fusion, a step of the rewrites of the ``category``, that of
    ``top`` when not given: a spider ``top`` above a spider ``bottom`` of
    the same type, connected by at least one wire, fuse into one spider
    whose legs are all their other legs. Its dagger splits a spider in two.

    The wires of the domain are the legs of either spider: those of the
    outputs of ``top`` that ``bottom`` does not take go round it, those of
    the inputs of ``bottom`` that ``top`` does not give come from above, so
    the fused spider has, from left to right, the inputs of ``bottom`` left
    of ``top``, those of ``top`` and those of ``bottom`` on its right, and
    the same for its outputs.

    Parameters:
        top : The spider above.
        bottom : The spider below.
        i : The output of ``top`` where the inputs of ``bottom`` start,
            negative when ``bottom`` also takes wires on the left of ``top``.
        is_dagger : Whether the spider splits instead.

    Example
    -------
    >>> X = Ty("X")
    >>> split, merge = Spider(1, 2, X), Spider(2, 1, X)
    >>> step = Fusing(split, merge, 1)
    >>> assert type(step) is Fusing[Diagram]
    >>> assert step.dom == split @ X >> X @ merge
    >>> print(step.cod)
    Spider(2, 2, X)
    >>> assert Fusing(split, merge).cod == Spider(1, 1, X)
    >>> assert step.dagger().dom == step.cod and step.dagger().cod == step.dom
    >>> Fusing(split, merge, 2)
    Traceback (most recent call last):
    ...
    discopy.utils.AxiomError: Spiders Spider(1, 2, X) and Spider(2, 1, X) \
do not fuse at wire 2: they need one type, no phase and a wire between them.

    The two spiders slide together along the wires between them, which
    shrink to nothing where they meet, at the fused spider:

    >>> left = Spider(1, 3, X) @ X >> X @ Spider(3, 1, X)
    >>> _ = Fusing.at(left, 0).to_gif(
    ...     tween=16, timestep=60, loop=True, wire_labels=False,
    ...     doctest="docs/_static/hypergraph/fusing.gif")

    .. image:: /_static/hypergraph/fusing.gif
        :align: center
    """
    serialised_attrs = ("top", "bottom", "i", "*", "is_dagger")

    def __init__(self, top: monoidal.Box, bottom: monoidal.Box, i: int = 0,
                 is_dagger=False):
        self.top, self.bottom, self.i = top, bottom, i
        n, m = len(top.cod), len(bottom.dom)
        if not all(isinstance(s, Spider) and s.phase is None
                   for s in (top, bottom)) or top.typ != bottom.typ\
                or max(0, i) >= min(n, i + m):
            raise AxiomError(messages.NOT_FUSING.format(top, bottom, i))
        x = top.typ
        dom = top.whisker(left=x ** max(0, -i), right=x ** max(0, i + m - n))
        dom >>= bottom.whisker(
            left=x ** max(0, i), right=x ** max(0, n - i - m))
        cod = top.ar.Spider(len(dom.dom), len(dom.cod), x)
        dom, cod = (cod, dom) if is_dagger else (dom, cod)
        rewrite.Equation.__init__(
            self, dom, cod, name=f"Fusing({top}, {bottom}, {i})",
            is_dagger=is_dagger)

    def __repr__(self):
        return f"hypergraph.Fusing({self.top!r}, {self.bottom!r}, {self.i}"\
            + (", is_dagger=True)" if self.is_dagger else ")")

    def law(self) -> rewrite.Rewrite | None:
        """
        The instance of ``fusing`` when ``top`` has one output and
        ``bottom`` one input. Along two wires, each spider splits into a
        merge and a copy by the dagger of ``fusing``, the eye between them
        pops and the merge fuses with the copy. A spider with one leg in
        and one out beside a wire is that wire, so when either spider is
        one, with wires round it, the domain is already the codomain and
        the rewrite is the identity. ``None`` in the other shapes, which do
        not follow from the laws of spiders alone, see `next#1309
        <https://github.com/rel-int/discopy-next/issues/1309>`_.

        >>> X = Ty("X")
        >>> step = Fusing(Spider(3, 2, X), Spider(2, 1, X))
        >>> print(*step.law().captions, sep=", ")
        fusing, fusing, eye popping, fusing
        >>> step = Fusing(Spider(1, 1, X), Spider(2, 1, X), -1)
        >>> assert step.dom == step.cod and step.law() == step.ar.id(step.dom)
        >>> assert Fusing(Spider(1, 2, X), Spider(2, 1, X), 1).law() is None
        """
        top, bottom, x, C = self.top, self.bottom, self.top.typ, self.category
        a, b, fusing = len(top.dom), len(bottom.cod), C.fusing.instance
        merge, copy = C.Spider(a, 1, x), C.Spider(1, b, x)
        if (len(top.cod), len(bottom.dom), self.i) == (1, 1, 0):
            law = fusing(x, a, b)
        elif (len(top.cod), len(bottom.dom), self.i) == (2, 2, 0):
            law = fusing(x, a, 2).dagger().whisker(right=bottom)\
                >> fusing(x, 2, b).dagger().whisker(
                    left=merge >> C.Spider(1, 2, x))\
                >> C.eye_popping.instance(x).whisker(left=merge, right=copy)\
                >> fusing(x, a, b)
        elif self.dom == self.cod:
            return self.ar.id(self.dom)
        else:
            return None
        return law.dagger() if self.is_dagger else law

    def place(self, node: Node, source: string.Diagram,
              target: string.Diagram) -> Point:
        """
        The fused spider for each spider and each end of a wire between
        them, the leg of the fused spider it becomes for any other leg.

        Parameters:
            node : The node of ``source``.
            source : The drawing of the domain, as it is drawn.
            target : The drawing of the codomain, as it is drawn.

        Example
        -------
        >>> X = Ty("X")
        >>> step = Fusing(Spider(1, 2, X), Spider(2, 1, X), 1)
        >>> source = step.dom.to_drawing()
        >>> target = step.cod.to_drawing()
        >>> print(*{step.place(node, source, target)
        ...         for node in source.box_nodes})
        Point(x=1.0, y=0.5)
        """
        if node.kind not in ("box", "box_dom", "box_cod"):
            return super().place(node, source, target)
        fused, = target.box_nodes
        if node.kind == "box":
            return target.positions[fused]
        n, m, k = len(self.top.cod), len(self.bottom.dom), len(self.bottom.cod)
        x, o, j, w = max(0, -self.i), max(0, self.i), node.j, node.i
        legs = target.box_dom_nodes if node.kind == "box_dom"\
            else target.box_cod_nodes
        if node.kind == "box_dom" and j == 0:
            leg = x + w
        elif node.kind == "box_dom":
            w += self.i
            leg = None if 0 <= w < n\
                else x + w + len(self.top.dom) - n if w >= n else x + w
        elif j == 1:
            leg = o + w
        else:
            leg = None if self.i <= w < self.i + m\
                else o + k + w - self.i - m if w >= self.i + m else w
        return target.positions[fused if leg is None else legs[leg]]

    @classmethod
    def at(cls, diagram: Diagram, k: int) -> rewrite.Rewrite:
        """
        The fusing of the spider of layer ``k`` with that of layer
        ``k + 1``, in a diagram where each of the two layers is one spider
        and wires, whiskered by the rest.

        Parameters:
            diagram : The diagram to rewrite.
            k : The layer of the spider above.

        Raises:
            AxiomError : When either layer is not one spider and wires, or
                the two spiders do not fuse.

        Example
        -------
        >>> X = Ty("X")
        >>> diagram = X @ (Spider(1, 2, X) @ X >> X @ Spider(2, 1, X)) @ X
        >>> step = Fusing.at(diagram, 0)
        >>> print(step)
        X @ Fusing(Spider(1, 2, X), Spider(2, 1, X), 1) @ X
        >>> assert step.dom == diagram
        >>> assert step.cod == X @ Spider(2, 2, X) @ X
        """
        if any(len(diagram.inside[j].boxes) != 1 for j in (k, k + 1)):
            raise AxiomError(messages.NOT_ONE_BOX.format(k, k + 1, diagram))
        (top, at_top), (bottom, at_bottom) = (cls.spider_at(
            diagram.boxes[j], diagram.offsets[j]) for j in (k, k + 1))
        step = cls(top, bottom, at_bottom - at_top)
        wires, start = diagram.inside[k].dom, min(at_top, at_bottom)
        return step.whisker(
            left=wires[:start], right=wires[start + len(step.dom.dom):]
        ).whisker(left=diagram[:k], right=diagram[k + 2:])

    @staticmethod
    def spider_at(box: monoidal.Box, offset: int
                  ) -> tuple[monoidal.Box, int]:
        """
        The one spider of a box and where it is: the box itself or, for a
        :class:`Cospan`, the spider of its one point with legs other than
        one in and one out, at its wire, when the other points are wires
        on either side of it, even with two legs on one side and none on
        the other, which :meth:`Cospan.to_spiders` draws as a cup or a cap.

        Parameters:
            box : The spider or the cospan.
            offset : The wire of the box.

        >>> X = Ty("X")
        >>> print(*Fusing.spider_at(X @ Spider(2, 1, X), 3))
        Spider(2, 1, X) 4
        """
        if not isinstance(box, Cospan):
            return box, offset
        left, right = box.legs.left, box.legs.right
        points = [k for k in range(box.legs.apex)
                  if (left.count(k), right.count(k)) != (1, 1)]
        if len(points) != 1:
            return box, offset
        k, = points
        m, n = left.count(k), right.count(k)
        at = (left if m else right).index(k)
        spider = box.Spider(m, n, box.apex[k:k + 1])
        if box.dom[:at] @ spider @ box.dom[at + m:] != box:
            return box, offset
        return spider, offset + at


class EyePopping(SpiderStep):
    """
    Speciality, a step of the rewrites of the ``category``,
    :class:`Diagram` when not given: the eye, a merge after a split, pops
    into a plain wire, and its dagger puts an eye into a wire. With
    ``loop``, the eye is the shape a fusion of its two spiders along one
    wire leaves, one spider with a self-loop, i.e. its trace.

    Parameters:
        x : The atomic type of the wire.
        loop : Whether the eye is one spider with a self-loop.
        is_dagger : Whether the eye opens instead.

    Example
    -------
    >>> X = Ty("X")
    >>> step = EyePopping(X)
    >>> assert type(step) is EyePopping[Diagram]
    >>> print(step.dom, "|", step.cod)
    Spider(1, 2, X) >> Spider(2, 1, X) | Id(X)
    >>> assert EyePopping(X, loop=True).dom == Spider(2, 2, X).trace()
    >>> assert step.dagger().dom == step.cod and step.dagger().cod == step.dom

    The eye and the self-loop each contract to a single solid spider on
    the wire. Only in the last quarter does this stationary spider fade.
    Compose each step with its dagger to see it open again:

    >>> _ = (step >> step.dagger()).to_gif(
    ...     tween=16, timestep=60, loop=True, wire_labels=False,
    ...     doctest="docs/_static/hypergraph/eye-popping.gif")
    >>> loop = EyePopping(X, loop=True)
    >>> _ = (loop >> loop.dagger()).to_gif(
    ...     tween=16, timestep=60, loop=True, wire_labels=False,
    ...     doctest="docs/_static/hypergraph/self-loop.gif")

    .. image:: /_static/hypergraph/eye-popping.gif
        :align: center

    .. image:: /_static/hypergraph/self-loop.gif
        :align: center
    """
    serialised_attrs = ("x", "loop", "*", "is_dagger")

    @staticmethod
    def category_of(*args, **kwargs) -> type:
        """ :class:`Diagram`, since the type of a wire has no category. """
        del args, kwargs
        return Diagram

    def __init__(self, x: Ty, loop=False, is_dagger=False):
        assert_isatomic(x)
        self.x, self.loop = x, loop
        spider = self.category.Spider
        eye = spider(2, 2, x).trace() if loop\
            else spider(1, 2, x) >> spider(2, 1, x)
        dom, cod = eye, self.category.id(x)
        dom, cod = (cod, dom) if is_dagger else (dom, cod)
        rewrite.Equation.__init__(
            self, dom, cod, is_dagger=is_dagger,
            name=f"EyePopping({x}" + (", loop=True)" if loop else ")"))

    def __repr__(self):
        return f"hypergraph.EyePopping({self.x!r}"\
            + (", loop=True" if self.loop else "")\
            + (", is_dagger=True)" if self.is_dagger else ")")

    def law(self) -> rewrite.Equation | None:
        """
        The instance of ``eye_popping``, without a loop. ``None`` with a
        loop, which does not follow from the laws of spiders alone, see
        `next#1309 <https://github.com/rel-int/discopy-next/issues/1309>`_.
        """
        if self.loop:
            return None
        law = self.category.eye_popping.instance(self.x)
        return law.dagger() if self.is_dagger else law

    def place(self, node: Node, source: string.Diagram,
              target: string.Diagram) -> Point:
        """
        The eye contracts to the midpoint of the wire, as does the loop
        together with its spider. Only the two boundary ends stay apart.

        Parameters:
            node : The node of ``source``.
            source : The drawing of the domain, as it is drawn.
            target : The drawing of the codomain, as it is drawn.

        Example
        -------
        >>> X = Ty("X")
        >>> step = EyePopping(X)
        >>> source = step.dom.to_drawing()
        >>> target = step.cod.to_drawing()
        >>> print(*(step.place(node, source, target)
        ...         for node in source.box_nodes))
        Point(x=0.25, y=0.5) Point(x=0.25, y=0.5)
        """
        if node.kind in ("dom", "cod"):
            return super().place(node, source, target)
        return between(target.positions[target.dom_nodes[0]],
                       target.positions[target.cod_nodes[0]], .5)


class LegCrossing(SpiderStep):
    """
    Commutativity, a step of the rewrites of the ``category``, that of
    ``spider`` when not given: a spider absorbs a swap of its legs ``i`` and
    ``i + 1``, above it or, with ``out``, below it, and its dagger crosses
    two legs.

    Parameters:
        spider : The spider.
        i : The first of the two legs.
        out : Whether the legs are outputs, else inputs.
        is_dagger : Whether the legs cross instead.

    Example
    -------
    >>> X = Ty("X")
    >>> step = LegCrossing(Spider(2, 1, X), 0)
    >>> assert type(step) is LegCrossing[Diagram]
    >>> print(step.dom, "|", step.cod)
    Swap(X, X) >> Spider(2, 1, X) | Spider(2, 1, X)
    >>> step = LegCrossing(Spider(1, 3, X), 1, out=True)
    >>> assert step.dom == Spider(1, 3, X) >> X @ Swap(X, X)
    >>> assert step.dagger().dom == step.cod and step.dagger().cod == step.dom
    >>> LegCrossing(Spider(2, 1, X), 1)
    Traceback (most recent call last):
    ...
    discopy.utils.AxiomError: Spider(2, 1, X) has no legs 1 and 2 to cross, \
or it has a phase.

    The crossing slides into the spider, and its two wires become legs:

    >>> inputs = LegCrossing(Spider(3, 1, X), 1)
    >>> _ = (inputs >> inputs.dagger()).to_gif(
    ...     tween=16, timestep=60, loop=True, wire_labels=False,
    ...     doctest="docs/_static/hypergraph/leg-crossing.gif")
    >>> outputs = LegCrossing(Spider(1, 3, X), 0, out=True)
    >>> _ = (outputs >> outputs.dagger()).to_gif(
    ...     tween=16, timestep=60, loop=True, wire_labels=False,
    ...     doctest="docs/_static/hypergraph/leg-crossing-outputs.gif")

    .. image:: /_static/hypergraph/leg-crossing.gif
        :align: center

    .. image:: /_static/hypergraph/leg-crossing-outputs.gif
        :align: center
    """
    serialised_attrs = ("spider", "i", "out", "*", "is_dagger")

    def __init__(self, spider: Spider, i: int = 0, out=False,
                 is_dagger=False):
        self.spider, self.i, self.out = spider, i, out
        legs = len(spider.cod if out else spider.dom)\
            if isinstance(spider, Spider) else 0
        if not legs or spider.phase is not None or not 0 <= i < legs - 1:
            raise AxiomError(messages.NOT_CROSSING.format(spider, i, i + 1))
        x = spider.typ
        swap = x ** i @ spider.ar.Swap(x, x) @ x ** (legs - i - 2)
        dom, cod = (spider >> swap) if out else (swap >> spider), spider
        dom, cod = (cod, dom) if is_dagger else (dom, cod)
        rewrite.Equation.__init__(
            self, dom, cod, is_dagger=is_dagger,
            name=f"LegCrossing({spider}, {i}"
            + (", out=True)" if out else ")"))

    def __repr__(self):
        return f"hypergraph.LegCrossing({self.spider!r}, {self.i}"\
            + (", out=True" if self.out else "")\
            + (", is_dagger=True)" if self.is_dagger else ")")

    def law(self) -> rewrite.Rewrite | None:
        """
        The instance of ``leg_crossing``, for the swap of the two inputs of
        a spider with one output. With any other number of outputs, the
        spider splits into a merge and a copy by the dagger of ``fusing``,
        the merge absorbs the swap and fuses with the copy. ``None`` in the
        other shapes, which do not follow from the laws of spiders alone,
        see `next#1309 <https://github.com/rel-int/discopy-next/issues/1309>`_.

        >>> X = Ty("X")
        >>> print(*LegCrossing(Spider(2, 3, X)).law().captions, sep=", ")
        fusing, leg crossing, fusing
        >>> assert LegCrossing(Spider(1, 2, X), out=True).law() is None
        """
        spider, x, C = self.spider, self.spider.typ, self.category
        if self.out or len(spider.dom) != 2:
            return None
        law, n = C.leg_crossing.instance(x), len(spider.cod)
        if n != 1:
            split = C.fusing.instance(x, 2, n)
            law = split.dagger().whisker(left=C.swap(x, x))\
                >> law.whisker(right=C.Spider(1, n, x)) >> split
        return law.dagger() if self.is_dagger else law

    def place(self, node: Node, source: string.Diagram,
              target: string.Diagram) -> Point:
        """
        The two short wires from the swap to the spider contract to its
        centre. The outer ports of the swap take their places on the spider,
        and each other leg goes straight to its corresponding port.

        Parameters:
            node : The node of ``source``.
            source : The drawing of the domain, as it is drawn.
            target : The drawing of the codomain, as it is drawn.

        Example
        -------
        >>> X = Ty("X")
        >>> step = LegCrossing(Spider(2, 1, X), 0)
        >>> source = step.dom.to_drawing()
        >>> target = step.cod.to_drawing()
        >>> swap, spider = source.box_nodes
        >>> print(step.place(spider, source, target))
        Point(x=1.0, y=0.5)
        """
        if node.kind not in ("box", "box_dom", "box_cod"):
            return super().place(node, source, target)
        centre, = (target.positions[n] for n in target.box_nodes)
        if node.kind == "box":
            return centre
        out = node.kind == "box_cod"
        legs = target.box_cod_nodes if out else target.box_dom_nodes
        if source.boxes[node.j].draw_as_spider:
            if out == self.out and node.i in (self.i, self.i + 1):
                return centre
            return target.positions[legs[node.i]]
        return target.positions[legs[self.i + node.i]] if out == self.out \
            else centre


@Diagram.extend
class Equation(compact.Equation):
    """
    The :class:`compact.Equation` of Frobenius diagrams, which compares a
    formal :class:`Sum` as the multiset of the hypergraphs of its terms, a
    sum of one term as that term.

    Example
    -------
    >>> X, Y = map(Ty, "XY")
    >>> f, g = Box("f", X, Y), Box("g", X, Y)
    >>> assert Equation(f + g, g + f)
    >>> assert not Equation(f + g, f + f)
    >>> assert Equation(f + Sum((), X, Y), f)
    """
    up_to = staticmethod(cat.termwise(
        lambda diagram: diagram.to_hypergraph()))


type Typing = dict[str, tuple[Ty, Ty]]
""" The stack a term pops and the one it pushes, at each location. """


class TermBase[category](Sortable, TestableGeneric, Serialisable):
    # pylint: disable=too-many-public-methods  # its laws are methods
    """
    A term of the relational machine calculus of :cite:t:`BarrettEtAl24`,
    a program for a machine with a stack of values at each location:

    - a :class:`Value`, i.e. a :class:`Variable` or an :class:`Application`
      of a box to values, used as a term is its push on the default stack,
      :math:`[t]`, and :meth:`Value.at` pushes it on another one,
      :math:`[t]a`, see :class:`Push`
    - its :meth:`dagger` is its pop :math:`\\langle t \\rangle`, which
      unifies the head of the stack with it, see :class:`Pop`
    - a :class:`Sequence` :math:`M ; N` is ``N << M``, read from right to
      left as the composition of functions is, also written ``M >> N``,
      and the empty one is skip :math:`\\star`, see :meth:`id`
    - an :class:`Exists` :math:`\\exists x. M` binds a fresh variable,
      see :meth:`Ty.exists`, and a type applied to a Python function is
      a :class:`Kappa`, which :meth:`desugar` compiles to
      :math:`\\exists x. \\langle x \\rangle ; M`
    - a :class:`Choice` :math:`M + N` is ``M + N``, the empty one is failure
      :math:`0`, see :meth:`zero`, and a :class:`Star` :math:`M^*` is
      ``M.star()``

    The head of a stack is its first wire. So a term reads from left to
    right as its outputs do, ``b << a`` pushes ``a`` then ``b`` and its
    codomain is that of ``b`` then that of ``a``, a box applies to the
    first wires of the stack, and a kappa in a kappa binds the wires in
    order as at the levels below, see :meth:`Ty.__call__`. What a term
    does not touch lies to the right: the :math:`k \\otimes M` of the
    paper, a term on a larger stack, is ``M @ k`` on diagrams.

    The dagger of a term reverses it and exchanges push and pop. A term
    has a type at each location, see :attr:`typing`: the stack it pops and
    the one it pushes, the least of them. It evaluates to a diagram, see
    :meth:`eval`, by running the machine on spiders rather than values, see
    :class:`Machine`, in the category of its boxes. The sum-free, star-free
    terms with no box are the free hypergraph category, Theorem 6.5, but
    for a variable bound and never used, which is a spider with no leg, as
    in :class:`~discopy.copydiscard.TermBase` a discard is kept.

    Nothing is assumed of a box, which need not commute with copies and
    discards. So beta, :math:`\\exists x. N ; [t] ; \\langle x \\rangle ; M
    = \\{t / x\\} (N ; M)`, holds of a value with boxes only when the
    variable occurs once in the rest of the term, as at
    :class:`~discopy.copydiscard.TermBase`, and the laws of unification hold of
    values but not of the boxes they evaluate to.

    A diagram reads back as a term in normal form, see
    :meth:`from_diagram`, with any number of outputs.

    A term is a term of a ``category``, ``TermBase[C]``, which it evaluates
    in: a :class:`Kappa` of ``C`` is a ``Kappa[C]``, as a hypergraph of ``C``
    is a ``Hypergraph[C]``, and the terms it builds are of ``C`` too. The
    classes themselves are subscripted by that of this module,
    ``Kappa[Diagram]`` being ``Kappa``, so that a term of another category
    always says so, e.g. :meth:`Diagram.to_term` gives one of the category
    of the diagram. A term has one category, so the terms of two do not
    compose, and the variables of a term of another category have its
    subscript too.
    The terms of a level below are those that evaluate in it: its
    :class:`~discopy.cospan.hypergraph.Hypergraph` refuses the others, e.g. a
    variable pushed twice at :mod:`~discopy.symmetric` or popped twice at
    :mod:`~discopy.markov`. The kappa terms of the level compile to these,
    the term of their diagram, see
    :meth:`~discopy.symmetric.TermBase.relational_compilation`.

    Attributes:
        typing (Typing) : The least type of the term at each location.
        dom (Ty) : The stacks it pops, see :meth:`boundary`.
        cod (Ty) : The stacks it pushes.
        category (type) : The category the term evaluates in.

    Example
    -------
    >>> X, Y, Z = map(Ty, "XYZ")
    >>> frobenius = X(lambda a: a << a << a.dagger())
    >>> print(frobenius)
    X(lambda a: a << a << a.dagger())
    >>> assert frobenius.dom == X @ X and frobenius.cod == X @ X
    >>> assert Equation(frobenius.eval(), Spider(2, 2, X))
    >>> assert Equation(frobenius.dagger().eval(), frobenius.eval())
    >>> print(X(lambda a: a << a).dagger())
    X.exists(lambda a: a << a.dagger() << a.dagger())
    >>> print(Spider(1, 2, X).to_term())
    X(lambda x0: x0 << x0)

    >>> rotate = (X @ Y @ Z)(lambda a, b, c: c << a << b)
    >>> assert rotate.dom == X @ Y @ Z and rotate.cod == Z @ X @ Y
    >>> assert rotate.desugar() == (X @ Y @ Z).exists(
    ...     lambda a, b, c: c << a << b
    ...     << c.dagger() << b.dagger() << a.dagger())

    >>> from discopy import symmetric, markov
    >>> x = markov.Ty("x")
    >>> a = Variable[markov.Diagram]("a", x)
    >>> copy = Kappa[markov.Diagram]((a, ), a << a)
    >>> merge = Exists[markov.Diagram]((a, ), a << a.dagger() << a.dagger())
    >>> assert copy.eval() == markov.Copy(x)
    >>> assert copy.category is markov.Diagram
    >>> assert copy.dagger().category is (a << a).category is markov.Diagram
    >>> merge.eval()
    Traceback (most recent call last):
        ...
    discopy.utils.AxiomError: This wiring is no morphism of markov.Diagram: \
each spider needs one producer.
    >>> b = Variable[symmetric.Diagram]("b", symmetric.Ty("x"))
    >>> Kappa[symmetric.Diagram]((b, ), b << b).eval()
    Traceback (most recent call last):
        ...
    discopy.utils.AxiomError: This wiring is no morphism of \
symmetric.Diagram: each spider needs one producer and one consumer.
    >>> Kappa[markov.Diagram]((a, ), Variable("a", x))
    Traceback (most recent call last):
        ...
    TypeError: Expected the terms of markov.Diagram, got one of \
hypergraph.Diagram: a term has one category.
    >>> copy >> Variable("b", x).dagger()
    Traceback (most recent call last):
        ...
    TypeError: Expected the terms of markov.Diagram, got one of \
hypergraph.Diagram: a term has one category.
    >>> g = markov.Constant(markov.Box("g", x @ x, x))
    >>> term = x(lambda a: g(a, a))
    >>> print(TermBase[markov.Diagram].from_diagram(term.eval()))
    x(lambda x0: x.exists(lambda x1: x1 << x1.dagger() << g(x0, x0)))
    """
    typing: Typing
    dom: Ty
    cod: Ty
    serialised_attrs: ClassVar[tuple[str, ...]]
    category = Diagram

    def __new__(cls, *args, **kwargs) -> Self:
        parts = (part for arg in (*args, *kwargs.values())
                 for part in (
                     arg if isinstance(arg, (tuple, list)) else (arg, )))
        other = next((part.category for part in parts
                      if isinstance(part, TermBase)
                      and part.category is not cls.category), None)
        if other is not None:
            raise TypeError(
                f"Expected the terms of {factory_name(cls.category)}, "
                f"got one of {factory_name(other)}: a term has one category.")
        return super().__new__(cls)

    @classmethod
    def checked_params(cls) -> tuple:
        """
        The category of this module, whose terms the matrix checks.

        >>> assert TermBase[TermBase.checked_params()[0]] is TermBase
        """
        return (Diagram, )

    @property
    def parts(self) -> tuple:
        """ What the term is built from, in the order of its arguments. """
        return tuple(getattr(self, attr) for attr in self.serialised_attrs)

    def __eq__(self, other):
        return type(self) is type(other) and self.parts == other.parts

    def __hash__(self):
        return hash((type(self).__name__, ) + self.parts)

    def __repr__(self):
        return factory_name(type(self))\
            + f"({', '.join(map(repr, self.parts))})"

    def to_tree(self) -> dict:
        """ The tree of a term: its factory and the trees of its parts. """
        return {"factory": factory_name(type(self)), **{
            attr: [x.to_tree() if hasattr(x, "to_tree") else x for x in part]
            if isinstance(part, tuple)
            else part.to_tree() if hasattr(part, "to_tree") else part
            for attr, part in zip(self.serialised_attrs, self.parts)}}

    @classmethod
    def from_tree(cls, tree: dict) -> Self:
        """ The term of a tree, see :meth:`to_tree`. """
        return cls(*(
            tuple(from_tree(x) if isinstance(x, dict) else x for x in part)
            if isinstance(part, list)
            else from_tree(part) if isinstance(part, dict) else part
            for part in (tree[attr] for attr in cls.serialised_attrs)))

    @staticmethod
    def cast(term: TermBase) -> TermBase:
        """ A term, raising :class:`TypeError` on anything else. """
        if not isinstance(term, TermBase):
            raise TypeError(f"Expected a term, got {term!r} instead.")
        return term

    @staticmethod
    def tensor(*types: Ty) -> Ty:
        """
        The tensor of some types, of the class of the first one that has a
        wire, so that the terms of a subclass keep its types.

        >>> assert TermBase.tensor(Ty(), Dim(2), Dim(1), Dim(3)) == Dim(2, 3)
        >>> assert TermBase.tensor(Dim(1), Ty()) == Dim(1)
        """
        types = tuple(typ for typ in types if len(typ)) or types[:1]
        return types[0].tensor(*types[1:]) if types else Ty()

    def boundary(self, typing: Typing) -> tuple[Ty, Ty]:
        """
        The stacks a typing pops and pushes, one location after the other,
        the default first and then the others by name, types of the
        category of the term even when there are none.
        """
        return tuple(self.tensor(self.category.ob(), *(
            typing[key][i] for key in sorted(typing))) for i in (0, 1))

    @staticmethod
    def stacks(first: Typing, second: Typing):
        """
        Each location of two typings in order, with what each of them pops
        and pushes there: nothing when it does not name the location.
        """
        for location in sorted(set(first) | set(second)):
            typ, _ = (first | second)[location]
            empty = (typ[:0], typ[:0])
            yield (location, first.get(location, empty),
                   second.get(location, empty))

    @staticmethod
    def compose(first: Typing, second: Typing) -> Typing:
        """
        The least typing of one term then another: at each location, what
        the second pops and the first did not push is popped first, from
        under what the first pops.

        >>> X, Y = map(Ty, "XY")
        >>> first, second = {DEFAULT: (X, Y @ X)}, {DEFAULT: (Y @ X @ X, Y)}
        >>> assert TermBase.compose(first, second) == {DEFAULT: (X @ X, Y)}
        """
        typing = {}
        for location, (dom, mid), (top, cod) in TermBase.stacks(first, second):
            n = min(len(mid), len(top))
            if mid[:n] != top[:n]:
                raise TypeError(f"Expected {top} at location {location!r} "
                                f"to start as {mid} does.")
            typing[location] = (dom @ top[n:], cod @ mid[n:])
        return typing

    @staticmethod
    def join(first: Typing, second: Typing) -> Typing:
        """
        The least typing of a choice between two terms: at each location,
        that of one of them, the other's with the same stack under it.

        >>> X, Y = map(Ty, "XY")
        >>> first, second = {DEFAULT: (Y @ X, X @ X)}, {DEFAULT: (Y, X)}
        >>> assert TermBase.join(first, second) == first
        >>> TermBase.join({DEFAULT: (X, Y)}, {})
        Traceback (most recent call last):
            ...
        TypeError: Expected Ty() -> Ty() to extend to X -> Y at ''.
        """
        typing = {}
        for location, *pairs in TermBase.stacks(first, second):
            (dom, cod), (other_dom, other_cod) = sorted(
                pairs, key=lambda pair: -len(pair[0]))
            under = dom[len(other_dom):]
            if (dom, cod) != (other_dom @ under, other_cod @ under):
                raise TypeError(f"Expected {other_dom} -> {other_cod} to "
                                f"extend to {dom} -> {cod} at {location!r}.")
            typing[location] = (dom, cod)
        return typing

    def then(self, *others: TermBase) -> TermBase:
        """
        The sequence of the term then others, ``self >> other``, i.e.
        ``other << self``, see :class:`Sequence`: the term itself when
        there is only one. Its typing is that of the terms composed, each
        of them typed already, so that a long sequence is typed once.

        >>> X = Ty("X")
        >>> a, b, c = (Variable(name, X) for name in "abc")
        >>> assert a.then(b, c) == a >> b >> c == c << b << a
        """
        terms = (self, *map(self.cast, others))
        parts = tuple(part for term in reversed(terms) for part in (
            term.terms if isinstance(term, Sequence) else (term, )))
        typing = reduce(self.compose, (term.typing for term in terms))
        return parts[0] if len(parts) == 1\
            else Sequence[self.category](parts, typing)

    __rshift__ = then

    def __lshift__(self, other: TermBase) -> TermBase:
        """ The sequence of another term then this one, see :meth:`then`. """
        return self.cast(other).then(self)

    def __call__(self, *arguments: TermBase) -> TermBase:
        """
        The term applied to arguments, i.e. run on the stack they push,
        the first of them its head: ``M(s, t)`` is ``M << s << t``.

        >>> X, Y = map(Ty, "XY")
        >>> f, g = Box("f", X, Y), Box("g", Y @ Y, X)
        >>> a = Variable("a", X)
        >>> redex = Y(lambda b: g(b, b))(f(a))
        >>> assert redex == Y(lambda b: g(b, b)) << f(a)
        >>> assert Equation(X(lambda a: redex).eval(),
        ...                 f >> Spider(1, 2, Y) >> g)
        """
        return self.id().then(*reversed(arguments), self)

    def __add__(self, other: TermBase) -> Choice:
        """ The choice between two terms, see :class:`Choice`. """
        return Choice[self.category](tuple(
            choice for term in (self, self.cast(other))
            for choice in (term.terms if isinstance(term, Choice)
                           and term.terms else (term, ))))

    def star(self) -> Star:
        """ The Kleene star of the term, see :class:`Star`. """
        return Star[self.category](self)

    @classmethod
    def id(cls) -> Sequence:
        """ Skip, the empty sequence of the category. """
        return Sequence[cls.category](())

    @classmethod
    def zero(cls) -> Choice:
        """ Failure, the empty choice of the category. """
        return Choice[cls.category](())

    @property
    def is_zero(self) -> bool:
        """
        Whether the term is failure by its syntax alone, i.e. it has no
        branch: an empty choice, or a sequence or a binding of one. Failure
        has every type, so a choice is typed by its other branches.

        >>> X = Ty("X")
        >>> copy = X(lambda a: a << a)
        >>> assert (TermBase.zero() << copy).is_zero and not copy.is_zero
        >>> assert (copy + TermBase.zero()).typing == copy.typing
        """
        return False

    @abstractmethod
    def dagger(self) -> TermBase:
        """
        The term reversed with its pushes and pops exchanged, an involution
        on syntax which evaluates to the :meth:`Diagram.converse`.
        """

    def atoms(self) -> list:
        """
        The generators the string of the term names: its free variables,
        its boxes and the wires of the types of its variables.
        """
        return []

    @property
    def freevars(self) -> list[Variable]:
        """ The free variables of the term, in order of occurrence. """
        return list(dict.fromkeys(
            atom for atom in self.atoms() if isinstance(atom, Variable)))

    def substitute(self, substitution: dict[Variable, Value]) -> TermBase:
        """
        The term with each of its free variables replaced by its value in a
        substitution, raising :class:`ValueError` when a binder would
        capture a variable of a value.

        Example
        -------
        >>> X = Ty("X")
        >>> f = Box("f", Ty(), X)
        >>> a, b = Variable("a", X), Variable("b", X)
        >>> print((a << b.dagger()).substitute({a: f(), b: a}))
        f() << a.dagger()
        >>> print(X(lambda a: a << b).substitute({a: b, b: f()}))
        X(lambda a: a << f())
        >>> X(lambda a: b).substitute({b: a})
        Traceback (most recent call last):
            ...
        ValueError: Expected no capture of a in X(lambda a: b).
        """
        return type(self)(*(
            part.substitute(substitution) if isinstance(part, TermBase)
            else tuple(term.substitute(substitution)
                       if isinstance(term, TermBase) else term
                       for term in part)
            if type(part) is tuple else part for part in self.parts))

    def desugar(self) -> TermBase:
        """
        The term with each :class:`Kappa` compiled to the binding of its
        variables and their pops, which is all a kappa means.

        Example
        -------
        >>> X = Ty("X")
        >>> print((X @ X)(lambda a, b: a << b).desugar())
        (X @ X).exists(lambda a, b: a << b << b.dagger() << a.dagger())
        """
        return type(self)(*(
            part.desugar() if isinstance(part, TermBase)
            else tuple(term.desugar() if isinstance(term, TermBase)
                       else term for term in part)
            if type(part) is tuple else part for part in self.parts))

    def branches(self) -> list[TermBase]:
        """
        The sum-free terms whose choice is the term, raising
        :class:`ValueError` on a star, which has no finite one.
        """
        return [self]

    @abstractmethod
    def run(self, machine: Machine, scope: dict[Variable, int]) -> None:
        """
        Run the sum-free, star-free term on a machine, the spider of each
        variable bound around it in a scope.
        """

    def to_hypergraph(self, dom: dict[str, Ty] | None = None) -> Hypergraph:
        """
        The hypergraph the machine builds by running the sum-free term on a
        stack of spiders at each location, see :class:`Machine`, those of
        its own domain or of a larger one.
        """
        dom = dom or {location: typ for location, (typ, _) in sorted(
            self.typing.items())}
        machine = Machine[
            self.category](dom)  # ty: ignore[invalid-type-form]
        self.run(machine, {})
        return machine.to_hypergraph()

    def eval(self, functor: Functor | None = None) -> Diagram:
        """
        The diagram of the term in the category of its boxes, that of this
        module when it has none: a formal sum of those of its branches when
        it has several or none, under a functor if any. A free variable is
        a spider of no boundary: the term evaluates as if it bound it, so
        that only on closed terms is evaluation a functor.

        Example
        -------
        >>> X, Y = map(Ty, "XY")
        >>> f, g = Box("f", X, Y), Box("g", Y @ Y, X)
        >>> term = X(lambda a: g(f(a), f(a)))
        >>> assert Equation(term.eval(), Spider(1, 2, X) >> f @ f >> g)
        >>> top = (X @ X).exists(lambda a, b: b << a.dagger())
        >>> assert Equation(top.eval(), Spider(1, 0, X) >> Spider(0, 1, X))
        >>> assert (term + top).eval() == Sum((term.eval(), top.eval()))
        >>> a = Variable("a", X)
        >>> assert Equation((a << a.dagger()).eval(), Id(X))
        >>> assert not Equation(a.dagger().eval() >> a.eval(), Id(X))
        """
        dom = {location: typ for location, (typ, _) in self.typing.items()}
        diagrams = [branch.to_hypergraph(dom).to_diagram()
                    for branch in self.branches()]
        diagram = diagrams[0] if len(diagrams) == 1\
            else (diagrams[0] if diagrams else self.category).Sum(
                tuple(diagrams), self.dom, self.cod)
        if functor is not None:
            return functor(diagram)
        return diagram  # ty: ignore[invalid-return-type]

    def draw(self, **params):
        """ Draw the diagram of the term, see :meth:`eval`. """
        return self.eval().draw(**params)

    @classmethod
    def from_hypergraph(
            cls, graph: Hypergraph, typing: Typing | None = None) -> TermBase:
        """
        The term in normal form of a hypergraph, in the shape of Corollary
        4.9 with a redex for each box, since a box does not unify. Read from
        right to left: the pops of the domain, each box applied to its
        inputs and popped into its outputs, the pushes of the codomain. It
        has a variable ``x{i}`` for each spider, but for the names its
        generators take, and it is a kappa abstraction of the domain when
        no two of its wires share a spider.

        Parameters:
            graph : The hypergraph, each wire of the type of its spider,
                so not a pregroup cup.
            typing : What each location pops and pushes, the default stack
                the whole boundary if none.

        Example
        -------
        >>> X, Y = map(Ty, "XY")
        >>> print(TermBase.from_diagram(Box("f", X, Y)))
        X(lambda x0: Y.exists(lambda x1: x1 << x1.dagger() << f(x0)))
        >>> print(TermBase.from_diagram(Spider(2, 0, X)))
        X.exists(lambda x0: x0.dagger() << x0.dagger())
        >>> print(Box("f", Ty("x1"), Ty("x0")).to_term())
        x1(lambda x2: x0.exists(lambda x3: x3 << x3.dagger() << f(x2)))
        >>> swap = TermBase.from_hypergraph(
        ...     Swap(X, Y).to_hypergraph(), {"a": (X, Y), "b": (Y, X)})
        >>> print(swap)
        (X @ Y).exists(lambda x0, x1: \
x0.at('b') << x1.at('a') << x1.at('b').dagger() << x0.at('a').dagger())
        """
        ports = ((graph.dom, graph.dom_wires), (graph.cod, graph.cod_wires),
                 *((typ, wires) for box, box_wires in zip(
                     graph.boxes, graph.box_wires)
                   for typ, wires in zip((box.dom, box.cod), box_wires)))
        mismatch = next((
            (typ[i:i + 1], graph.spider_types[spider])
            for typ, wires in ports for i, spider in enumerate(wires)
            if typ[i:i + 1] != graph.spider_types[spider]), None)
        if mismatch:
            raise ValueError(
                "Expected each wire of the type of its spider, "
                "got {} on a spider of type {}.".format(*mismatch))
        taken = {str(atom) for part in (*graph.spider_types, *graph.boxes)
                 for atom in part.atoms()}
        names = (name for name in (f"x{i}" for i in count())
                 if name not in taken)
        variables = tuple(map(
            Variable[cls.category], names, graph.spider_types))
        typing = dict(sorted((typing or {  # ty: ignore[invalid-assignment]
            DEFAULT: (graph.dom, graph.cod)}).items()))
        ins, outs = iter(graph.dom_wires), iter(graph.cod_wires)
        popped = {location: tuple(variables[i] for i in islice(ins, len(dom)))
                  for location, (dom, _) in typing.items()}
        pushed = {location: tuple(variables[i] for i in islice(outs, len(cod)))
                  for location, (_, cod) in typing.items()}
        bound = popped.pop(DEFAULT, ())
        phase = dict(zip(variables, graph.phases))
        if len(set(bound)) < len(bound) or any(map(phase.get, bound)):
            popped, bound = {DEFAULT: bound, **popped}, ()
        steps = [variable.at(location).dagger()
                 for location, block in popped.items() for variable in block]
        steps += [step for box, (ins, outs) in zip(
            graph.boxes, graph.box_wires) for step in (
                Application[cls.category](
                    box, tuple(variables[i] for i in ins)),
                *(variables[i].dagger() for i in outs))]
        steps += [variable.at(location) for location, block in pushed.items()
                  for variable in reversed(block)]
        rest = tuple(
            variable for variable in variables if variable not in bound)
        inner = cls.id().then(*steps)
        inner = Exists[cls.category](rest, inner, tuple(map(
            phase.get, rest))) if rest else inner
        return Kappa[cls.category](bound, inner) if bound else inner

    @classmethod
    def from_diagram(cls, diagram: Diagram) -> TermBase:
        """
        The term of a diagram, see :meth:`from_hypergraph`, the choice of
        those of its terms for a formal sum, flattened as by :meth:`__add__`.

        >>> X, Y = map(Ty, "XY")
        >>> f, g = Box("f", X, Y), Box("g", X, Y)
        >>> assert (f + g).to_term() == f.to_term() + g.to_term()
        >>> assert Sum((), X, Y).to_term() == TermBase.zero()
        """
        if isinstance(diagram, cat.Sum):
            terms = tuple(
                choice for term in map(cls.from_diagram, diagram.terms)
                for choice in (term.terms if isinstance(term, Choice)
                               and term.terms else (term, )))
            return terms[0] if len(terms) == 1 else Choice[cls.category](terms)
        return cls.from_hypergraph(
            diagram.to_hypergraph())  # ty: ignore[invalid-argument-type]

    def normal_form(self) -> TermBase:
        """
        The choice of the normal forms of the branches, each with the
        typing of the term, see :meth:`from_hypergraph`. It is a section of
        :meth:`eval`, a term of the same hypergraph at the same locations,
        so one term for each way a hypergraph lists its boxes and not one
        for each class of terms the laws of the calculus equate.

        >>> X = Ty("X")
        >>> term = X.exists(lambda a: a.at("s"))
        >>> assert term.normal_form() == term.normal_form().normal_form()
        >>> assert term.normal_form().typing == term.typing
        """
        dom = {location: typ for location, (typ, _) in self.typing.items()}
        forms = [self.from_hypergraph(branch.to_hypergraph(dom), self.typing)
                 for branch in self.branches()]
        return forms[0] if len(forms) == 1\
            else Choice[self.category](tuple(forms))

    def expand(self) -> TermBase:
        """
        The term then the identity on what it pushes, as a kappa
        abstraction at each location that pops and pushes it back.
        """
        identities = (Kappa[self.category](variables, self.id().then(*(
            variable.at(location) for variable in reversed(variables))),
            location)
            for location, (_, cod) in sorted(self.typing.items()) if cod
            for variables in [tuple(
                Variable[self.category](f"eta{i}", wire)
                for i, wire in enumerate(cod))])
        return self.then(*identities)

    @classmethod
    def strategy(cls, **params) -> st.SearchStrategy[TermBase]:
        """
        Generate closed terms with no star: an :class:`Exists` of variables
        of types ``x`` and ``y`` around pushes and pops of them and of boxes
        applied to them, on the default stack and on ``"a"``, each pop of
        what the stack holds, with a segment of them sometimes a choice of
        copies of itself, with boxes of other names, or itself then failure,
        which keeps its type, and the first variables sometimes bound by a
        :class:`Kappa` instead.
        """
        # pylint: disable=unused-argument  # the matrix passes its params
        from hypothesis import strategies as st
        wires = (Ty("x"), Ty("y"))

        def render(step, prefix):
            kind, location, i, value = step
            if kind in ("box", "unbox"):
                args, cod = value
                box = Box(f"{prefix}{i}", Ty().tensor(*(
                    arg.cod for arg in args)), Ty().tensor(*cod))
                value = Application(box, args)
            return value.at(location).dagger() if kind in ("pop", "unbox")\
                else value.at(location)

        @st.composite
        def terms(draw):
            variables = tuple(Variable(f"v{i}", draw(st.sampled_from(wires)))
                              for i in range(draw(st.integers(1, 3))))
            stacks, steps = {DEFAULT: [], "a": []}, []
            for i in range(draw(st.integers(0, 6))):
                location = draw(st.sampled_from(sorted(stacks)))
                stack = stacks[location]
                kind = draw(st.sampled_from(["push", "pop", "box", "unbox"]))
                if kind == "box" or kind == "unbox" and stack:
                    args = tuple(draw(st.lists(
                        st.sampled_from(variables), max_size=2)))
                    k = draw(st.integers(0, min(len(stack), 2)))
                    cod = stack[len(stack) - k:][::-1] if kind == "unbox"\
                        else draw(st.lists(st.sampled_from(wires), max_size=2))
                    if kind == "unbox":
                        del stack[len(stack) - k:]
                    else:
                        stack.extend(reversed(cod))
                    steps.append((kind, location, i, (args, tuple(cod))))
                    continue
                if kind in ("push", "unbox"):
                    variable = draw(st.sampled_from(variables))
                    steps.append(("push", location, i, variable))
                    stack.append(variable.cod)
                    continue
                variable = draw(st.sampled_from([
                    variable for variable in variables
                    if not stack or variable.cod == stack[-1]] or variables))
                if stack and variable.cod != stack[-1]:
                    continue
                steps.append(("pop", location, i, variable))
                stack[-1:] = []
            start = draw(st.integers(0, len(steps)))
            end = draw(st.integers(start, len(steps)))
            copies = draw(st.sampled_from([1, 1, 0, 2, 3]))
            segment = [render(step, "f") for step in steps[start:end]]
            choice = cls.id().then(*segment, cls.zero()) if not copies\
                else cls.id().then(*segment) if copies == 1 else Choice(
                    tuple(cls.id().then(*(
                        render(step, prefix) for step in steps[start:end]))
                        for prefix in "fgh"[:copies]))
            body = [*(render(step, "f") for step in steps[:start]), choice,
                    *(render(step, "f") for step in steps[end:])]
            body, k = cls.id().then(*body), draw(st.integers(0, 1)) and draw(
                st.integers(1, len(variables)))
            inner = Exists(variables[k:], body) if variables[k:] else body
            return Kappa(variables[:k], inner) if k else inner
        return terms()

    @axiom
    def eta(cls, term: Self) -> AbstractEquation:
        """
        Eta, :math:`\\exists x. \\langle x \\rangle ; [x] = \\star` on what
        a term pushes: a term and its :meth:`expand` evaluate alike.
        """
        return Equation(term.expand().eval(), term.eval())

    @axiom
    def beta(cls, term: Self) -> AbstractEquation:
        """
        Beta, :math:`\\exists x. N ; [t] ; \\langle x \\rangle ; M
        = \\{t / x\\} (N ; M)`, cut in the middle of the body of a binding:
        ``t`` is another variable bound there, or a box of no input when
        ``x`` occurs exactly once, since a box does not commute with copies
        and discards, see :class:`TermBase`. The phase of ``x`` is added to
        that of the variable ``t``, a box having no spider to take it.
        """
        # pylint: disable-next=import-outside-toplevel  # off the domain
        from hypothesis import reject
        binding = term.desugar()
        if not isinstance(binding, Exists):
            return reject()
        variable, *others = binding.variables
        steps = binding.body.terms[::-1] if isinstance(binding.body, Sequence)\
            else (binding.body, )
        values = [other for other in others if other.cod == variable.cod]
        if not values and binding.body.atoms().count(variable) == 1:
            values = [Application(Box("t", Ty(), variable.cod))]
        if not values:
            return reject()
        phases = dict(zip(binding.variables, binding.phases or ()))
        if phases.get(variable):
            if values[0] not in others:
                return reject()
            phases[values[0]] += phases[variable]
        middle = len(steps) // 2
        redex = cls.id().then(
            *steps[:middle], values[0], variable.dagger(), *steps[middle:])
        reduct = binding.body.substitute({variable: values[0]})
        if others:
            reduct = type(binding)(tuple(others), reduct, tuple(
                phases[x] for x in others) if phases else None)
        return Equation(
            type(binding)(binding.variables, redex, binding.phases).eval(),
            reduct.eval())

    @axiom
    def extrusion(cls, term: Self) -> AbstractEquation:
        """
        The scope extrusion of section 4.1, :math:`M ; \\exists x. N
        = \\exists x. (M ; N)` when :math:`x` is not free in :math:`M` and
        its dual: the body of a binding cut in the middle, each variable
        bound around the half it occurs in alone, if any.
        """
        # pylint: disable-next=import-outside-toplevel  # off the domain
        from hypothesis import reject
        binding = term.desugar()
        if not isinstance(binding, Exists):
            return reject()
        steps = binding.body.terms[::-1] if isinstance(binding.body, Sequence)\
            else (binding.body, )
        halves = (cls.id().then(*steps[:len(steps) // 2]),
                  cls.id().then(*steps[len(steps) // 2:]))
        phases = dict(zip(binding.variables, binding.phases or ()))

        def bind(variables, body):
            return type(binding)(variables, body, tuple(
                phases[x] for x in variables) if phases else None)
        blocks = [tuple(variable for variable in binding.variables
                        if variable in half.freevars
                        and variable not in other.freevars)
                  for half, other in (halves, halves[::-1])]
        shared = tuple(variable for variable in binding.variables
                       if not any(variable in block for block in blocks))
        first, second = (bind(block, half) if block else half
                         for block, half in zip(blocks, halves))
        extruded = first.then(second)
        return Equation(binding.eval(), (
            bind(shared, extruded) if shared else extruded).eval())

    @axiom
    def exchange(cls, term: Self) -> AbstractEquation:
        """
        :math:`\\exists x. \\exists y. M = \\exists y. \\exists x. M`: the
        order of the variables of a binding does not matter.
        """
        # pylint: disable-next=import-outside-toplevel  # off the domain
        from hypothesis import reject
        binding = term.desugar()
        if not isinstance(binding, Exists):
            return reject()
        return Equation(binding.eval(), type(binding)(
            binding.variables[::-1], binding.body,
            binding.phases and binding.phases[::-1]).eval())

    @axiom
    def garbage(cls, term: Self) -> AbstractEquation:
        """
        :math:`\\exists x. M = M` when :math:`x` is not free in :math:`M`.
        """
        fresh = Variable("fresh", Ty("x"))
        return Equation(Exists((fresh, ), term).eval(), term.eval())

    garbage = garbage.failing(
        "A variable bound and never used is a spider with no leg, which is "
        "not the empty diagram, as a discard is kept in copydiscard.")

    @axiom
    def normal_form_soundness(cls, term: Self) -> AbstractEquation:
        """
        A term and its normal form evaluate to equal diagrams, failure,
        which has every type, read at the type of the term.
        """
        normal, evaluated = term.normal_form().eval(), term.eval()
        if isinstance(normal, Sum) and not normal.terms:
            normal = Sum((), evaluated.dom, evaluated.cod)
        return Equation(normal, evaluated)

    @axiom
    def normal_form_typing(cls, term: Self) -> AbstractEquation:
        """
        A term and its normal form pop and push the same stack at each
        location, so that one stands for the other inside any term, but
        for failure, which has every type.
        """
        if term.is_zero or not term.branches():
            # pylint: disable-next=import-outside-toplevel  # off the domain
            from hypothesis import reject
            return reject()
        return AbstractEquation(*(
            {location: pair for location, pair in form.typing.items()
             if any(pair)} for form in (term.normal_form(), term)))

    @axiom
    def normal_form_idempotence(cls, term: Self) -> AbstractEquation:
        """ A normal form is its own normal form, on the nose. """
        normal_form = term.normal_form()
        return AbstractEquation(normal_form.normal_form(), normal_form)

    @axiom
    def reading(cls, term: Self) -> AbstractEquation:
        """
        Reading is a section of evaluation: the diagram of a term reads as
        a term that evaluates back to it.
        """
        diagram = term.eval()
        read = cls.from_diagram(diagram).eval()
        if isinstance(read, Sum) and not read.terms:
            read = Sum((), diagram.dom, diagram.cod)
        return Equation(read, diagram)

    @axiom
    def dagger_involution(cls, term: Self) -> AbstractEquation:
        """
        The dagger of a term is an involution on the nose, once its kappas
        are desugared, since that of a kappa is not one.
        """
        return AbstractEquation(term.dagger().dagger(), term.desugar())

    @axiom
    def dagger_soundness(cls, term: Self) -> AbstractEquation:
        """ The dagger of a term evaluates to the converse of its diagram. """
        return Equation(term.dagger().eval(), term.eval().converse())

    @axiom
    def functoriality(cls, term: Self) -> AbstractEquation:
        """
        Evaluation is a functor on closed terms, here a term then its
        dagger, which composes with it at every location.
        """
        return Equation((term >> term.dagger()).eval(),
                        term.eval() >> term.dagger().eval())


class Value(TermBase):
    """
    An algebraic term of the relational machine calculus, a value the
    machine pushes and pops: a :class:`Variable` or an :class:`Application`.
    Used as a term, a value is its push on the default stack.

    >>> X = Ty("X")
    >>> a = Variable("a", X)
    >>> assert a.dom == Ty() and a.cod == X and a.at("b") == Push(a, "b")
    """

    @property
    def typing(self) -> Typing:
        """ A value pushes its type on the default stack. """
        return {DEFAULT: (self.cod[:0], self.cod)}

    def at(self, location: str = DEFAULT) -> TermBase:
        """ The push of the value on a location, see :class:`Push`. """
        return self if location == DEFAULT\
            else Push[self.category](self, location)

    def dagger(self) -> Pop:
        return Pop[self.category](self)

    def run(self, machine, scope):
        self.push(machine, DEFAULT, scope)

    @abstractmethod
    def push(self, machine: Machine, location: str, scope: dict) -> None:
        """ Push the spiders of the value on a stack of the machine. """

    @abstractmethod
    def pop(self, machine: Machine, location: str, scope: dict) -> None:
        """ Pop the spiders of the value from a stack of the machine. """


class Variable(Value):
    """
    A variable of a type of one wire, a spider when the machine runs.

    >>> X = Ty("X")
    >>> a = Variable("a", X)
    >>> assert Equation((a << a).eval(), Spider(0, 2, X))

    Parameters:
        name : The name of the variable.
        cod : Its type.
    """
    serialised_attrs = ("name", "cod")

    def __init__(self, name: str, cod: Ty):
        assert_isatomic(cod, monoidal.Ty)
        self.name, self.dom, self.cod = name, cod[:0], cod

    def __str__(self):
        return self.name

    def atoms(self):
        return [self]

    def substitute(self, substitution):
        return substitution.get(self, self)

    def push(self, machine, location, scope):
        machine.put(location, [machine.lookup(self, scope)])

    def pop(self, machine, location, scope):
        spider, = machine.take(location, 1)
        machine.unify(spider, machine.lookup(self, scope))


class Application(Value):
    """
    A box applied to values, an algebraic term :math:`f(t_1, \\dots, t_n)`
    with the box as function symbol, of any number of outputs: its push
    pushes the arguments, the last one first, then applies the box, its
    pop pops the outputs of the box and unifies its inputs with the
    arguments, i.e. applies its :meth:`Diagram.converse`.

    Parameters:
        box : The box.
        args : The values it is applied to, as many wires as it takes.

    Example
    -------
    >>> X, Y = map(Ty, "XY")
    >>> f, a, b = Box("f", X @ Y, X), Box("a", Ty(), X), Box("b", Ty(), Y)
    >>> unify = (X @ Y).exists(lambda u, v: f(a(), v).dagger() << f(u, b()))
    >>> print(unify)
    (X @ Y).exists(lambda u, v: f(a(), v).dagger() << f(u, b()))
    >>> assert Equation(unify.eval(), Spider(0, 1, X) @ b >> f\\
    ...     >> f.converse() >> a.converse() @ Spider(1, 0, Y))
    """
    serialised_attrs = ("box", "args")

    def __init__(self, box: monoidal.Box, args: tuple[Value, ...] = ()):
        dom = box.dom[:0].tensor(*(arg.cod for arg in args))
        if dom != box.dom:
            raise TypeError(f"Expected arguments of type {box.dom} for "
                            f"{box}, got {dom} instead.")
        self.box, self.args = box, tuple(args)
        self.dom, self.cod = box.dom[:0], box.cod

    def __str__(self):
        return f"{self.box}({', '.join(map(str, self.args))})"

    def atoms(self):
        return self.box.atoms() + [
            atom for arg in self.args for atom in arg.atoms()]

    def push(self, machine, location, scope):
        for arg in reversed(self.args):
            arg.push(machine, location, scope)
        machine.apply(self.box, location)

    def pop(self, machine, location, scope):
        machine.apply(self.box, location, converse=True)
        for arg in self.args:
            arg.pop(machine, location, scope)


class Push(TermBase):
    """
    The push :math:`[t]a` of a value on a location other than the default
    one, where a value used as a term is its own push, see :meth:`Value.at`.

    Parameters:
        value : The value pushed.
        location : The name of the stack.

    Example
    -------
    >>> X, Y = map(Ty, "XY")
    >>> cells = (X @ Y).exists(lambda u, v: v.at("a") << u.at("b")
    ...     << v.at("b").dagger() << u.at("a").dagger())
    >>> assert cells.dom == X @ Y and Equation(cells.eval(), Swap(X, Y))
    """
    serialised_attrs = ("value", "location")

    def __init__(self, value: Value, location: str):
        if location == DEFAULT:
            raise ValueError("Expected a location, a value pushes itself "
                             "on the default stack.")
        self.value, self.location = value, location
        self.dom, self.cod = self.boundary(self.typing)

    @property
    def typing(self) -> Typing:
        """ A push pushes the type of its value on its location. """
        return {self.location: (self.value.cod[:0], self.value.cod)}

    def __str__(self):
        return f"{self.value}.at({self.location!r})"

    def atoms(self):
        return self.value.atoms()

    def dagger(self):
        return Pop[self.category](self.value, self.location)

    def run(self, machine, scope):
        self.value.push(machine, self.location, scope)


class Pop(TermBase):
    """
    The pop :math:`a \\langle t \\rangle` of a value from a location, the
    :meth:`dagger` of its push: the head of the stack is unified with it.

    >>> X = Ty("X")
    >>> a = Variable("a", X)
    >>> assert a.dagger() == Pop(a) and Pop(a).dagger() == a
    >>> assert Pop(a, "b").dom == X and Pop(a, "b").cod == Ty()

    Parameters:
        value : The value popped.
        location : The name of the stack, the default one if none.
    """
    serialised_attrs = ("value", "location")

    def __init__(self, value: Value, location: str = DEFAULT):
        self.value, self.location = value, location
        self.dom, self.cod = self.boundary(self.typing)

    @property
    def typing(self) -> Typing:
        """ A pop pops the type of its value from its location. """
        return {self.location: (self.value.cod, self.value.cod[:0])}

    def __str__(self):
        return f"{self.value.at(self.location)}.dagger()"

    def atoms(self):
        return self.value.atoms()

    def dagger(self):
        return self.value.at(self.location)

    def run(self, machine, scope):
        self.value.pop(machine, self.location, scope)


class Sequence(TermBase):
    """
    The sequence of terms ``M1 << ... << Mn``, of none or at least two,
    flat: the last one runs first, as functions compose, so that it is the
    :math:`M_n ; \\dots ; M_1` of the paper, also written
    ``Mn >> ... >> M1``, and skip :math:`\\star` when empty.

    >>> X, Y = map(Ty, "XY")
    >>> a, b = Variable("a", X), Variable("b", Y)
    >>> assert b << a == a >> b == Sequence((b, a)) and (b << a).cod == Y @ X
    >>> assert TermBase.id() == Sequence() and (b << a).dagger() \\
    ...     == a.dagger() << b.dagger()

    Parameters:
        terms : The terms as they are written with ``<<``, the last first
            to run.
        typing : That of the terms composed, see :meth:`TermBase.compose`,
            computed from them if not given, see :meth:`TermBase.then`.
    """
    serialised_attrs = ("terms", )

    def __init__(self, terms: tuple[TermBase, ...] = (),
                 typing: Typing | None = None):
        if len(terms) == 1 or any(isinstance(t, Sequence) for t in terms):
            raise ValueError("Expected a flat sequence of none or several "
                             "terms, see TermBase.then.")
        self.terms = tuple(map(self.cast, terms))
        self.typing = reduce(self.compose, (
            term.typing for term in self.terms[::-1]), {})\
            if typing is None else typing
        self.dom, self.cod = self.boundary(self.typing)

    def __str__(self):
        return " << ".join(
            f"({term})" if isinstance(term, Choice) and term.terms
            else str(term) for term in self.terms) or "Sequence()"

    @property
    def is_zero(self):
        return any(term.is_zero for term in self.terms)

    def atoms(self):
        return [atom for term in self.terms for atom in term.atoms()]

    def dagger(self):
        return self.id().then(*(term.dagger() for term in self.terms))

    def branches(self):
        return [self.id().then(*reversed(terms)) for terms in product(
            *(term.branches() for term in self.terms))]

    def run(self, machine, scope):
        for term in reversed(self.terms):
            term.run(machine, scope)


class Choice(TermBase):
    """
    The choice :math:`M_1 + \\dots + M_n` between terms, ``M1 + ... + Mn``,
    of none or at least two, flat: failure :math:`0` when empty. It
    evaluates to the formal sum of the diagrams of its branches, and its
    typing is the least one of its branches that are not failure, which
    has every type, see :attr:`TermBase.is_zero`.

    >>> X, Y = map(Ty, "XY")
    >>> f, g = Box("f", X, Y), Box("g", X, Y)
    >>> term = X(lambda a: f(a)) + X(lambda a: g(a))
    >>> assert isinstance(term, Choice) and term.eval() == Sum((
    ...     X(lambda a: f(a)).eval(), X(lambda a: g(a)).eval()))
    >>> assert TermBase.zero() == Choice()
    >>> assert (term + TermBase.zero()).eval() == term.eval()

    Parameters:
        terms : The terms to choose from.
    """
    serialised_attrs = ("terms", )

    def __init__(self, terms: tuple[TermBase, ...] = ()):
        if len(terms) == 1 or any(
                isinstance(t, Choice) and t.terms for t in terms):
            raise ValueError("Expected a flat choice of none or several "
                             "terms, see TermBase.__add__.")
        self.terms = tuple(map(self.cast, terms))
        typings = [term.typing for term in self.terms if not term.is_zero]
        self.typing = reduce(self.join, typings) if typings else {}
        self.dom, self.cod = self.boundary(self.typing)

    def __str__(self):
        return " + ".join(
            f"({term})" if isinstance(term, Sequence) and term.terms
            else str(term) for term in self.terms) or "Choice()"

    @property
    def is_zero(self):
        return all(term.is_zero for term in self.terms)

    def atoms(self):
        return [atom for term in self.terms for atom in term.atoms()]

    def dagger(self):
        return type(self)(tuple(term.dagger() for term in self.terms))

    def branches(self):
        return [branch for term in self.terms for branch in term.branches()]

    def run(self, machine, scope):
        raise ValueError("Expected a term with no choice, see branches.")


class Star(TermBase):
    """
    The Kleene star :math:`M^*` of a term, ``M.star()``, any number of
    sequences of it: it pushes what it pops at each location, and has no
    diagram, the machine running it for ever.

    Parameters:
        body : The term repeated.

    Example
    -------
    >>> X, Y = map(Ty, "XY")
    >>> f = Box("f", X, X)
    >>> print(X(lambda a: f(a)).star())
    X(lambda a: f(a)).star()
    >>> f(Variable("a", X)).star()
    Traceback (most recent call last):
        ...
    TypeError: Expected the same type at '' in and out, got Ty() -> X.
    """
    serialised_attrs = ("body", )

    def __init__(self, body: TermBase):
        self.body = self.cast(body)
        for location, (dom, cod) in body.typing.items():
            if dom != cod:
                raise TypeError(f"Expected the same type at {location!r} "
                                f"in and out, got {dom} -> {cod}.")
        self.typing = body.typing
        self.dom, self.cod = self.boundary(self.typing)

    def __str__(self):
        return f"({self.body}).star()" if isinstance(
            self.body, (Sequence, Choice)) and self.body.terms\
            else f"{self.body}.star()"

    def atoms(self):
        return self.body.atoms()

    def dagger(self):
        return type(self)(self.body.dagger())

    def branches(self):
        raise ValueError(f"Expected a term with no star, got {self}.")

    def run(self, machine, scope):
        self.branches()


class Exists(TermBase):
    """
    The binding :math:`\\exists x_1 \\dots x_n. M` of fresh variables, as
    many spiders, in a term, see :meth:`Ty.exists`, and a
    :class:`Kappa` when it pops them first.

    Parameters:
        variables : The variables bound, at least one, each of its own name.
        body : The term in which they are bound.
        phases : The phase of the spider of each variable, ``None`` when
            none has one. Their spiders fuse when the machine unifies them,
            which adds their phases, and the :meth:`dagger` negates them, as
            :meth:`Diagram.converse` does.

    Example
    -------
    >>> X = Ty("X")
    >>> top = (X @ X).exists(lambda a, b: b << a.dagger())
    >>> assert top == Exists((Variable("a", X), Variable("b", X)), top.body)
    >>> print(top, top.dagger(), sep="\\n")
    (X @ X).exists(lambda a, b: b << a.dagger())
    (X @ X).exists(lambda a, b: a << b.dagger())
    >>> Exists((Variable("a", X), Variable("a", Ty("Y"))), top.body)
    Traceback (most recent call last):
        ...
    ValueError: Expected variables of different names, got a, a.
    >>> phased = (X @ X).exists(lambda a, b: b << a.dagger(), (.5, 0))
    >>> print(phased)
    (X @ X).exists(lambda a, b: b << a.dagger(), phase=(0.5, 0))
    >>> assert eval(str(phased)) == phased

    Its phases are those of the hypergraph of its category, which only
    :class:`~discopy.quantum.zx.Hypergraph` carries:

    >>> phased.eval()
    Traceback (most recent call last):
        ...
    discopy.utils.AxiomError: hypergraph.Diagram has no phases on ...
    """
    serialised_attrs = ("variables", "body", "phases")

    def __init__(self, variables: tuple[Variable, ...], body: TermBase,
                 phases: tuple | None = None):
        names = [variable.name for variable in variables]
        if not names or len(set(names)) < len(names):
            raise ValueError("Expected variables of different names, got "
                             f"{', '.join(names) or 'none'}.")
        if phases is not None and len(phases) != len(names):
            raise ValueError(f"Expected {len(names)} phases, got {phases}.")
        self.phases = tuple(phases) if phases and any(phases) else None
        self.variables, self.body = tuple(variables), self.cast(body)
        self.typing = body.typing
        self.dom, self.cod = self.boundary(self.typing)

    @property
    def names(self) -> tuple[str, str]:
        """ The names of the variables and their type, as they print. """
        dom = self.tensor(*(variable.cod for variable in self.variables))
        dom = str(dom) if len(dom) == 1 else f"({dom})"
        return dom, ", ".join(variable.name for variable in self.variables)

    def __str__(self):
        dom, names = self.names
        phases = self.phases or ()
        phase = "" if not phases else (
            f", phase={phases[0]!r}" if len(phases) == 1
            else f", phase={phases!r}")
        return f"{dom}.exists(lambda {names}: {self.body}{phase})"

    @property
    def is_zero(self):
        return self.body.is_zero

    def atoms(self):
        return [wire for variable in self.variables for wire in variable.cod]\
            + [atom for atom in self.body.atoms()
               if atom not in self.variables]

    def dagger(self):
        return type(self)(self.variables, self.body.dagger(),
                          self.phases and tuple(-p for p in self.phases))

    def substitute(self, substitution):
        inner = {variable: value for variable, value in substitution.items()
                 if variable not in self.variables}
        captured = [variable.name for value in inner.values()
                    for variable in value.freevars
                    if variable in self.variables]
        if captured:
            raise ValueError(
                f"Expected no capture of {', '.join(captured)} in {self}.")
        return type(self)(self.variables, self.body.substitute(inner),
                          *self.parts[2:])

    def branches(self):
        return [type(self)(self.variables, branch, *self.parts[2:])
                for branch in self.body.branches()]

    def run(self, machine, scope):
        self.body.run(machine, scope | {
            variable: machine.spider(variable.cod, phase)
            for variable, phase in zip(
                self.variables, self.phases or repeat(0))})


class Kappa(Exists):
    """
    The kappa abstraction :math:`\\kappa x_1 \\dots x_n. M` of variables
    in a term, ``A(lambda x1, ..., xn: M)``, see :meth:`Ty.__call__`: it
    pops them from a location, the first one first, then runs the term.
    It prints as such and is compiled, only by :meth:`desugar`, to the
    :math:`\\exists x. \\langle x \\rangle ; M` of section 3.3, which
    is also its :meth:`dagger`, since the dagger of a pop is a push.

    Parameters:
        variables : The variables bound, at least one, each of its own name.
        body : The term run once they are popped.
        location : The stack they are popped from.

    Example
    -------
    >>> X = Ty("X")
    >>> copy = X(lambda a: a << a)
    >>> print(copy, copy.desugar(), copy.dagger(), sep="\\n")
    X(lambda a: a << a)
    X.exists(lambda a: a << a << a.dagger())
    X.exists(lambda a: a << a.dagger() << a.dagger())
    >>> assert Equation(copy.eval(), copy.desugar().eval(), Spider(1, 2, X))
    >>> print(X(lambda a: a, location="b"))
    X(lambda a: a, location='b')
    """
    serialised_attrs = ("variables", "body", "location")

    def __init__(self, variables: tuple[Variable, ...], body: TermBase,
                 location: str = DEFAULT):
        super().__init__(variables, body)
        self.location = location
        self.typing = self.id().then(*(
            variable.at(location).dagger() for variable in self.variables),
            self.body).typing
        self.dom, self.cod = self.boundary(self.typing)

    def __str__(self):
        dom, names = self.names
        location = "" if self.location == DEFAULT\
            else f", location={self.location!r}"
        return f"{dom}(lambda {names}: {self.body}{location})"

    def desugar(self):
        return Exists[self.category](self.variables, self.id().then(*(
            variable.at(self.location).dagger()
            for variable in self.variables), self.body.desugar()))

    def dagger(self):
        return self.desugar().dagger()

    def run(self, machine, scope):
        self.desugar().run(machine, scope)


type Term = Variable | Application | Push | Pop | Sequence | Choice | Star\
    | Exists | Kappa


def let(expression: TermBase, body: Callable, offset: int | None = None
        ) -> TermBase:
    """
    Bind what an expression pushes in the body of a Python function, i.e.
    the kappa of its codomain applied to it, so that the ``let`` that a
    term of a level below prints reads at this one.

    Parameters:
        expression : The term that runs first.
        body : A function from a variable for each of its outputs to a term.
        offset : Where a planar level puts a body of no input, read and
            ignored: wires swap here.

    Example
    -------
    >>> from discopy import copydiscard
    >>> X = copydiscard.Ty("X")
    >>> f, g = copydiscard.Box("f", X, X @ X), copydiscard.Box("g", X @ X, X)
    >>> string = str((f >> g).to_term())
    >>> print(string)
    X(lambda x0: let(f(x0), lambda x1, x2: g(x1, x2)))
    >>> X = Ty("X")
    >>> f, g = Box("f", X, X @ X), Box("g", X @ X, X)
    >>> assert Equation(eval(string).eval(), f >> g)
    >>> a = Variable("a", X)
    >>> assert let(f(a), lambda b, c: g(b, c))\\
    ...     == (X @ X)(lambda b, c: g(b, c)) << f(a)
    """
    del offset
    return expression.cod(body)(expression)


class Machine[category](NamedGeneric):
    """
    The relational machine of :cite:t:`BarrettEtAl24` on spiders: a stack
    of spiders at each location, where a push of a variable pushes its
    spider, a pop unifies the head of the stack with it, i.e. merges their
    spiders, a box pops its inputs and pushes a spider for each output, and
    its converse the other way round, so that what it builds is the
    :class:`Hypergraph` of the term it runs, see :meth:`TermBase.eval`.

    It runs in a ``category``, :class:`Diagram` by default, that of the
    hypergraph it builds, see :meth:`TermBase.eval`.

    Parameters:
        dom : The stack each location starts with, one spider per wire,
            its head the first.

    Example
    -------
    >>> X = Ty("X")
    >>> machine = Machine({DEFAULT: X @ X})
    >>> machine.unify(*machine.stacks[DEFAULT])
    >>> graph = machine.to_hypergraph()
    >>> assert graph.n_spiders == 1 and Equation(
    ...     graph.to_diagram(), Spider(2, 2, X))
    >>> machine.take(DEFAULT, 3)
    Traceback (most recent call last):
        ...
    ValueError: Expected 3 wires on the stack at '', got 2.

    Attributes:
        parent (list[int]) : The spider each spider was merged into, if any.
        types (list[Ty]) : The type of each spider.
        phases (list) : The phase each spider was made with, added up over
            the spiders that fuse when :meth:`to_hypergraph` reads them, in
            a category whose hypergraph carries phases.
        boxes (list[Box]) : The boxes applied, in order.
        box_wires (list[tuple[list[int], list[int]]]) : Their spiders.
        stacks (dict[str, list[int]]) : The stack at each location, its
            head the last.
        dom_wires (list[int]) : The spiders the stacks started with.
        free (dict[Variable, int]) : The spider of each free variable.
    """
    category = Diagram

    def __init__(self, dom: dict[str, Ty]):
        self.parent, self.types, self.phases = [], [], []
        self.boxes, self.box_wires = [], []
        self.free = {}
        self.dom_wires = [self.spider(wire) for _, typ in sorted(dom.items())
                          for wire in typ]
        spiders = iter(self.dom_wires)
        self.stacks = {location: list(islice(spiders, len(typ)))[::-1]
                       for location, typ in sorted(dom.items())}

    def spider(self, typ: Ty, phase=0) -> int:
        """ A fresh spider of a type of one wire, with a phase. """
        self.parent.append(len(self.parent))
        self.types.append(typ)
        self.phases.append(phase)
        return len(self.parent) - 1

    def find(self, spider: int) -> int:
        """ The spider a spider was merged into. """
        while self.parent[spider] != spider:
            spider = self.parent[spider]
        return spider

    def unify(self, spider: int, other: int) -> None:
        """ Merge a spider into another. """
        self.parent[self.find(spider)] = self.find(other)

    def take(self, location: str, n: int) -> list[int]:
        """ Pop the first wires of a stack, its head the first of them. """
        stack = self.stacks.setdefault(location, [])
        if len(stack) < n:
            raise ValueError(f"Expected {n} wires on the stack at "
                             f"{location!r}, got {len(stack)}.")
        spiders = stack[len(stack) - n:][::-1]
        del stack[len(stack) - n:]
        return spiders

    def put(self, location: str, spiders: list[int]) -> None:
        """ Push spiders on a stack, the first of them its new head. """
        self.stacks.setdefault(location, []).extend(reversed(spiders))

    def lookup(self, variable: Variable, scope: dict) -> int:
        """ The spider of a variable, bound in a scope or else free. """
        if variable in scope:
            return scope[variable]
        if variable not in self.free:
            self.free[variable] = self.spider(variable.cod)
        return self.free[variable]

    def apply(
            self, box: monoidal.Box, location: str, converse: bool = False):
        """ Apply a box, or its converse, to the head of a stack. """
        dom, cod = (box.cod, box.dom) if converse else (box.dom, box.cod)
        args = self.take(location, len(dom))
        outs = list(map(self.spider, cod))
        self.put(location, outs)
        self.boxes.append(box)
        self.box_wires.append((outs, args) if converse else (args, outs))

    def to_hypergraph(self) -> Hypergraph:
        """
        The hypergraph built so far, from the start to the stacks, in the
        category of the machine.
        """
        find = self.find
        C = self.category
        graph = getattr(
            C, "Hypergraph", cospan.hypergraph.Hypergraph)[C]
        cod_wires = [spider for location in sorted(self.stacks)
                     for spider in reversed(self.stacks[location])]
        dom, cod = (
            TermBase.tensor(C.ob(), *(self.types[i] for i in wires))
            for wires in (self.dom_wires, cod_wires))
        return graph(
            dom, cod, tuple(self.boxes), (
                tuple(map(find, self.dom_wires)), tuple(
                    (tuple(map(find, ins)), tuple(map(find, outs)))
                    for ins, outs in self.box_wires),
                tuple(map(find, cod_wires))),
            {find(s): typ for s, typ in enumerate(self.types)},
            phases=cospan.hypergraph.add_phases(
                (find(s), phase) for s, phase in enumerate(self.phases)))


Diagram.TermBase = Ty.TermBase = TermBase


__getattr__ = deprecated_alias(__name__, {"Ob": "Wire", "PRO": "Nat"})


Bubble = Box.from_args

export(__name__)
