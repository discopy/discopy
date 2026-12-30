# -*- coding: utf-8 -*-

"""
The `free category <https://ncatlab.org/nlab/show/free+category>`_ generated
by a `dagger <https://ncatlab.org/nlab/show/dagger+category>`_ signature,
with a chosen dagger subcategory.

Summary
-------

.. autosummary::
    :template: class.rst
    :nosignatures:
    :toctree:

    Ob
    FreeCategory
    Arrow
    Box
    Sum
    Id
    Functor
    Transformation
    Equation
    TermBase
    Variable
    Constant
    Application
    Kappa
    AlphaEquivalence
    AlphaEquation
    Renamed
    Canonical

.. admonition:: Functions

    .. autosummary::
        :template: function.rst
        :nosignatures:
        :toctree:

        category
        dumps
        loads
        kappa_calculus

Terms
-----

An arrow also reads as a term of the kappa calculus, see :class:`TermBase`:
a variable for its domain under the sequence of its boxes.

>>> X, Y, Z = map(Ob, "XYZ")
>>> f, g, h = Box("f", X, Y), Box("g", Y, Z), Box("h", Z, X)
>>> arrow = f >> g >> h
>>> print(arrow.to_term())
X(lambda x0: h(g(f(x0))))
>>> assert arrow.to_term().eval() == arrow

A term of a category is a kappa of one variable around a sequence of
applications, so that it is already in normal form: its terms are its arrows,
i.e. sequences. A statement ``let`` naming the output of a box is a term of
:mod:`~discopy.monoidal` and up, see :class:`~discopy.monoidal.Let`.

>>> a, (c, d, e) = Variable("a", X), map(Constant, (f, g, h))
>>> assert X(lambda a: e(d(c(a)))).eval() == arrow

Every module of the hierarchy below
:mod:`closed.monoidal <discopy.closed.monoidal>` has terms of its own, each a
variant of the kappa calculus: planar and linear in :mod:`~discopy.monoidal`,
linear in :mod:`~discopy.symmetric`, with copy and discard in
:mod:`~discopy.copydiscard`. A module that adds no way to bind a variable, e.g.
:mod:`~discopy.braided`, gets its terms from :func:`kappa_calculus`, with its
structural boxes as constants. From
:mod:`closed.monoidal <discopy.closed.monoidal>` up, terms are those of the
lambda calculus.

Every module up the hierarchy has terms of its own, subclasses of these
which say what a context is: one variable in a category, a list of variables
each used once and in order in a monoidal one, see
:class:`~discopy.monoidal.TermBase`. Below
:mod:`closed.monoidal <discopy.closed.monoidal>`, which adds the abstraction
of the lambda calculus, they are variants of the kappa calculus.
"""

from __future__ import annotations

from abc import abstractmethod
from copy import copy
from functools import cache, cached_property, reduce
from inspect import Parameter, Signature, signature
from itertools import count
from types import FunctionType
from typing import (
    Any, Callable, ClassVar, Mapping, Iterable, Self, Sequence,
    TYPE_CHECKING)


from discopy import messages, utils
from discopy.abc import (
    Category, FeedbackCategory, MonoidalCategory, Nat,
    TracedCategory)
from discopy.rig import CMonCategory
from discopy.testable import (
    FUEL, GENERATORS, Equation as AbstractEquation, Equivalence, Rule,
    Serialisable, Sortable, TestableGeneric, axiom)
from discopy.utils import (  # noqa: F401
    classproperty,
    category,
    factory_key,
    factory_name,
    from_tree,
    resolve_factory,
    rsubs,
    subclass,
    unbiased,
    MappingOrCallable,
    assert_isinstance,
    assert_iscomposable,
    assert_isparallel,
    get_origin,
    identity,
)

if TYPE_CHECKING:
    import sympy
    from hypothesis import strategies as st
    from discopy.kleisli.monad import Monad
    from discopy.monad.algebra import Algebra

dumps, loads = utils.dumps, utils.loads


class Ob(Sortable, Serialisable["Ob"]):
    """
    An object with a string as :code:`name`.

    Parameters:
        name : The name of the object.

    Example
    -------
    >>> X, X_, Y = Ob("X"), Ob("X"), Ob("Y")
    >>> assert X == X_ and X != Y
    """
    Equation: ClassVar[type[AbstractEquation]]
    serialised_attrs = ("name", )
    variable: str | None = None

    def __setstate__(self, state):
        if "name" not in state and "_name" in state:
            state["name"] = state["_name"]
            del state["_name"]
        self.__dict__.update(state)

    def __init__(self, name: str = ""):
        assert_isinstance(name, str)
        self.name = name

    def __repr__(self):
        return f"{factory_name(type(self))}({repr(self.name)})"

    def __str__(self):
        return str(self.name)

    def to_latex(self) -> str:
        """
        The object as LaTeX mathematics, its name as
        :func:`~discopy.utils.latex_name` writes it, as a drawing labels its
        wire.

        >>> print(*(Ob(name).to_latex() for name in ["x", "x1", "Alice"]))
        x x_{1} \\text{Alice}
        """
        return utils.latex_name(self.name)

    def atoms(self) -> list[Ob]:
        """ An object is its own atom, the generator its string names. """
        return [self]

    def named(self, variable: str | None) -> Ob:
        """
        The object as a wire that carries the name of a variable, which
        reading the diagram of a term back gives the variable, see
        :meth:`Arrow.to_term`, and a drawing labels ``x: X``. The name is
        data on the wire: equality, hashing and the representation ignore
        it, so that diagrams are equal whatever their wires are named.

        Parameters:
            variable : The name of the variable, ``None`` for no name.

        Example
        -------
        >>> X = Ob("X")
        >>> assert X.named("x") == X and X.named("x").variable == "x"
        >>> assert X.variable is None
        """
        if variable == self.variable:
            return self
        result = object.__new__(type(self))
        result.__dict__.update(vars(self), variable=variable)
        return result

    def __call__(
            self, function: Callable, offset: int | None = None) -> TermBase:
        """
        The kappa abstraction of a Python function from a variable for each
        wire of this type to a term, see :class:`Kappa`, of the module of
        the type, see :attr:`TermBase`, as a type of a closed category
        applied to a function is a lambda abstraction, see
        :class:`~discopy.closed.monoidal.Ty`.

        Parameters:
            function : The body, as a function of the variables.
            offset : Passed to :class:`Kappa`.

        Example
        -------
        >>> X = Ob("X")
        >>> f = Box("f", X, X)
        >>> assert X(lambda a: Constant(f)(Constant(f)(a))).eval()\\
        ...     == f >> f
        """
        return self.TermBase.Kappa.from_callable(
            self, offset)(function)

    def __eq__(self, other):
        return type(self) is type(other) and self.name == other.name

    def __hash__(self):
        return hash(repr(self))

    @classmethod
    def strategy(cls):
        """Generate named objects."""
        from hypothesis import strategies as st

        return st.sampled_from(GENERATORS).map(cls)

    def to_lean(self, context: dict | None = None) -> str:
        """
        The Lean term of an object, as the image of the functor of
        :func:`~discopy.lean.to_lean` into Lean terms, a whole Lean file
        without a ``context``.

        Parameters:
            context : The objects already declared, by identifier.

        Example
        -------
        >>> x, y = Ob("x"), Ob("y")
        >>> print(Box("f", x, y).dom.to_lean({Arrow: "C", x: "x"}))
        x
        """
        # pylint: disable-next=import-outside-toplevel  # it imports this
        from discopy.lean import to_lean
        return to_lean(self, context)

    def to_tree(self) -> dict:
        """
        Serialise a DisCoPy object, see :func:`dumps`.

        Example
        -------
        >>> Ob("X").to_tree()
        {'factory': 'cat.Ob', 'name': 'X'}
        """
        tree = {"factory": factory_name(type(self)), "name": self.name}
        if self.variable is not None:
            tree["variable"] = self.variable
        return tree

    @classmethod
    def from_tree(cls, tree: dict) -> Ob:
        """
        Decode a serialised DisCoPy object, see :func:`loads`.

        Parameters:
            tree : DisCoPy serialisation.

        Example
        -------
        >>> X = Ob("X")
        >>> assert Ob.from_tree(X.to_tree()) == X
        """
        return cls(tree["name"])


class FreeCategory(Category):
    """
    A category whose arrows are paths of generating arrows.

    Note
    ----
    Subclasses are assumed to have an ``Atom`` class attribute
    for the type of the generators and an arrow factory ``ar`` whose
    constructor accepts ``inside``, ``dom``, ``cod`` and ``_scan`` as
    keyword arguments. New arrows are always built internally through that
    constructor by keyword (passing ``_scan=False`` to skip the
    composability check when it is guaranteed by construction), so that
    subclasses are free to expose a different, more user-friendly positional
    signature without breaking the machinery below.
    """

    Atom: type = None  # ty: ignore[invalid-assignment]

    def __init__(self, inside, dom, cod, _scan=True):
        dom, cod = map(self.cast_ob, (dom, cod))
        self.dom, self.cod, self.inside = dom, cod, tuple(inside)
        if _scan:
            for generator in self.inside:
                assert_isinstance(generator, self.Atom)
            previous = dom
            for generator in self.inside:
                if previous != generator.dom:
                    raise utils.AxiomError(messages.NOT_COMPOSABLE.format(
                        previous, generator, previous, generator.dom))
                previous = generator.cod
            if previous != cod:
                raise utils.AxiomError(messages.NOT_COMPOSABLE.format(
                    previous, cod, previous, cod))

    @classmethod
    def cast_ob(cls, x):
        """ Turn a boundary argument into an object of ``cls.ob``. """
        return x if isinstance(x, cls.ob) else cls.ob(x)

    @classmethod
    def id(cls, dom=None):
        """The identity path on ``dom``, with no generators inside."""
        dom = cls.ob() if dom is None else dom
        return cls.ar(inside=(), dom=dom, cod=dom, _scan=False)

    def then(self, *others):
        inside, dom, cod = self.inside, self.dom, self.cod
        for other in others:
            assert_isinstance(other, self.ar)
            assert_isinstance(self, other.ar)
            if cod != other.dom:
                raise utils.AxiomError(messages.NOT_COMPOSABLE.format(
                    self, other, cod, other.dom))
            inside, cod = inside + other.inside, other.cod
        return self.ar(inside=inside, dom=dom, cod=cod, _scan=False)

    @classmethod
    def search(cls, *, dom=None, cod=None, fuel=FUEL, within=None, **params):
        """
        Derive the terms of a free category from its rules: a generator, or the
        conclusion of one of its :attr:`rules` chosen at random, its morphism
        premises sampled by the :meth:`strategy` of the category with one less
        unit of ``fuel``, but not of a rule declared broken, which always
        raises, see
        :meth:`Rule.strategy <discopy.testable.Rule.strategy>`. Once the fuel
        runs out, only the rules with no morphism premise are applied. A
        conclusion that misses ``dom`` or ``cod`` is composed with a generator
        from or to it, so that both are honoured, with no filtering, whenever
        the :meth:`generator_strategy` reads them: that of a type does not,
        since every generated colour is transparent. Every choice shrinks to
        a generator.

        Parameters:
            dom : The domain, sampled if ``None``.
            cod : The codomain, sampled if ``None``.
            fuel : How deep the rules nest.
            within : The class whose rules a term is derived from, e.g.
                :class:`~discopy.abc.MonoidalCategory` for the terms of the
                underlying monoidal category, the category itself if
                ``None``.
            params : Forwarded to :meth:`generator_strategy` and
                :meth:`Rule.strategy <discopy.testable.Rule.strategy>`.

        Example
        -------
        >>> from hypothesis import find
        >>> X, Y = map(Ob, "XY")
        >>> term = find(Arrow.search(dom=X, cod=Y), lambda f: len(f) > 2)
        >>> assert (term.dom, term.cod) == (X, Y)
        """
        from hypothesis import strategies as st

        rules = [
            rule for name, rule in cls.rules.items()
            if rule.applicable and not rule.broken
            and name in (within or cls).rules
            and (fuel > 0 or not rule.is_recursive)]

        @st.composite
        def terms(draw):
            rule = draw(st.sampled_from([None, *rules]))
            if rule is None:
                return draw(cls.generator_strategy(
                    dom=dom, cod=cod, **params))
            term = rule(**draw(rule.strategy(
                dom, cod, fuel=fuel - 1, within=within, **params)))
            if dom is not None and term.dom != dom:
                term = draw(cls.generator_strategy(
                    dom=dom, cod=term.dom, **params)) >> term
            if cod is not None and term.cod != cod:
                term = term >> draw(cls.generator_strategy(
                    dom=term.cod, cod=cod, **params))
            return term

        return terms()

    @classmethod
    def generator_strategy(cls, *, dom=None, cod=None):
        """
        Generate the generators of the free category as terms of it, from
        ``dom`` to ``cod`` when given: a path of one :attr:`Atom`.
        """
        return cls.Atom.strategy(dom=dom, cod=cod).map(
            lambda generator: cls.ar(
                inside=(generator, ), dom=generator.dom, cod=generator.cod))

    def __iter__(self):
        return iter(self.inside)

    def __len__(self):
        return len(self.inside)

    def __getitem__(self, key):
        if isinstance(key, int):
            if key >= len(self) or key < -len(self):
                raise IndexError
            key = key + len(self) if key < 0 else key
            return self[key:key + 1]
        if not isinstance(key, slice):
            raise TypeError
        start, _, step = key.indices(len(self))
        inside = self.inside[key]
        if step < 0:  # A negative step reverses the path, hence the dagger.
            inside = tuple(gen.dagger() for gen in inside)
        if inside:
            dom, cod = inside[0].dom, inside[-1].cod
        elif 0 <= start < len(self):
            dom = cod = self.inside[start].dom
        else:
            dom = cod = self.cod if step > 0 else self.dom
        return self.ar(inside=inside, dom=dom, cod=cod, _scan=abs(step) > 1)

    def dagger(self):
        """ Contravariant involution, called with :code:`[::-1]`. """
        return self[::-1]


@category
class Arrow(
        FreeCategory, CMonCategory, Sortable, Serialisable["Arrow"]):
    """
    An arrow is a tuple of composable boxes :code:`inside` with a pair of
    objects :code:`dom` and :code:`cod` as domain and codomain.

    Parameters:
        inside: The tuple of boxes inside an arrow.
        dom: The domain of an arrow, i.e. its input.
        cod: The codomain of an arrow, i.e. output
        _scan: Whether to check composition.

    .. admonition:: Summary

        .. autosummary::

            id
            then
            dagger
            bubble

    Tip
    ---
    For code clarity, it is recommended not to initialise arrows directly but
    to use :meth:`Arrow.id` and :meth:`Arrow.then` instead. For example:

    >>> X, Y, Z = map(Ob, "XYZ")
    >>> f, g = Box("f", X, Y), Box("g", Y, Z)
    >>> arrow = Arrow.id(X).then(f, g)  # Do this...
    >>> arrow_ = Arrow((f, g), X, Z)    # ...rather than that!
    >>> assert arrow == arrow_

    Note
    ----
    Arrows can be indexed and sliced using square brackets. Indexing behaves
    like that of strings, i.e. when we index an arrow we get an arrow back.

    >>> assert (f >> g)[0] == f and (f >> g)[1] == g
    >>> assert f[:0] == Arrow.id(f.dom)
    >>> assert f[1:] == Arrow.id(f.cod)

    Note
    ----
    If ``dom`` or ``cod`` are not instances of ``ob``, they are
    automatically cast. This means one can use e.g. ``int`` instead of ``Ob``,
    see :class:`monoidal.Nat`.
    """
    plus, nil = (rule.inapplicable(messages.NO_SUMS_DRAWN)
                 for rule in (CMonCategory.plus, CMonCategory.nil))

    Box: ClassVar[type["Box"]]

    @property
    def has_dagger(self) -> bool:
        """
        Whether an arrow has a dagger: when each of its boxes has one, as a
        free category designates every box but those whose dagger is not
        defined, e.g. a curry or a copy.

        >>> from discopy.closed.monoidal import Box, Ty
        >>> f = Box("f", Ty("x"), Ty("y"))
        >>> assert f.has_dagger and not f.curry().has_dagger
        >>> assert not (f.curry() >> Box("g", f.curry().cod, Ty())).has_dagger
        """
        return all(box.has_dagger for box in self.inside)

    Sum: ClassVar[type["Sum"]]
    Functor: ClassVar[type["Functor"]]
    ob = Ob

    @classmethod
    def strategy(cls, **params):
        """
        The strategy the property matrix samples the terms of a free category
        from: its :meth:`search`, which a category with a combinatorial
        representation mixes with the :meth:`quotient_strategy` of it, e.g.
        :meth:`~discopy.symmetric.Diagram.strategy`.

        Parameters are those of :meth:`search`.
        """
        return cls.search(**params)

    @classmethod
    def generator_strategy(cls, *, dom=None, cod=None, **params):
        """ Generate the boxes of the category, see :meth:`Box.strategy`. """
        return cls.Box.strategy(dom=dom, cod=cod, **params)

    def __setstate__(self, state):
        if "_dom" in state:  # Backward compatibility
            self.dom, self.cod, self.inside = (
                state["_dom"], state["_cod"], tuple(state["_boxes"]))
            del state["_dom"], state["_cod"], state["_boxes"]
        self.__dict__.update(state)

    def __repr__(self):
        if not self.inside:  # i.e. self is identity.
            return f"{factory_name(type(self))}.id({repr(self.dom)})"
        return f"{factory_name(self.ar)}(inside={repr(self.inside)}, " \
               f"dom={repr(self.dom)}, cod={repr(self.cod)})"

    def __str__(self):
        """
        The string of an arrow, the image of the functor
        :func:`~discopy.text.TEXT`: its boxes joined by ``>>``, or the
        identity on its domain.

        >>> X, Y = Ob("X"), Ob("Y")
        >>> f = Box("f", X, Y)
        >>> print(f >> f[::-1], "|", Arrow.id(X))
        f >> f[::-1] | Id(X)
        """
        # pylint: disable-next=import-outside-toplevel  # it imports this
        from discopy.text import TEXT
        return str(TEXT(self.ar)(self))

    def atoms(self) -> list:
        """
        The atoms of an arrow, i.e. the generators its string names: those of
        its domain and of each box inside.
        """
        return self.dom.atoms() + [
            atom for box in self.inside for atom in box.atoms()]

    def name_wires(self, dom: Sequence[str | None] = (),
                   cod: Sequence[str | None] = ()) -> Arrow:
        """
        The arrow with its domain and its codomain carrying the names of
        variables, see :meth:`Ob.named`, ``None`` for no name.

        Parameters:
            dom : The name of the domain, in a list of one.
            cod : The name of the codomain, in a list of one.

        Example
        -------
        >>> X = Ob("X")
        >>> f = Box("f", X, X)
        >>> assert f.name_wires(dom=["a"]).dom.variable == "a"
        >>> assert f.name_wires(dom=["a"]) == f
        """
        dom_name, = list(dom) or [None]
        cod_name, = list(cod) or [None]
        result = copy(self)
        if dom_name is not None:
            result.dom = self.dom.named(dom_name)
        if cod_name is not None:
            result.cod = self.cod.named(cod_name)
        return result

    def to_term(self) -> TermBase:
        """
        Read an arrow as a term of the kappa calculus, see
        :class:`TermBase`: a variable ``x0`` for its domain under the
        sequence of its boxes, so that :meth:`TermBase.eval` gives the
        arrow back and equal arrows read as equal terms.

        Example
        -------
        >>> X, Y, Z = map(Ob, "XYZ")
        >>> f, g = Box("f", X, Y), Box("g", Y, Z)
        >>> print((f >> g).to_term())
        X(lambda x0: g(f(x0)))
        >>> print(Arrow.id(X).to_term())
        X(lambda x0: x0)
        >>> assert (f >> g).to_term().eval() == f >> g
        """
        return self.TermBase.from_diagram(self)

    def __add__(self, other):
        return self.Sum((self, )) + other

    def __radd__(self, other):
        return self if other == 0 else NotImplemented

    @property
    def is_generator(self):
        """ Whether an `Arrow` is a generator, i.e. it has length 1. """
        return len(self.inside) == 1

    @property
    def generator(self):
        """ Returns the only box in an `Arrow` of length 1. """
        return self.inside[0] if self.is_generator else None

    def setoid(self):
        """
        Returns data that faithfully describes an `Arrow` making sure that
        `self.generator.setoid == self.setoid` when `self.is_generator`.
        This is used to define `Arrow.__eq__` and `Arrow.__hash__`.

        Abstract
        --------
        We are defining a [setoid](https://en.wikipedia.org/wiki/Setoid) with
        the type `Arrow` quotiented by `f.setoid() == g.setoid()` so that the
        equivalence class satisfies the axioms of category theory e.g.

        >>> f = Box("f", Ob("X"), Ob("Y"))
        >>> f_ = f >> Id(f.cod)
        >>> assert f.setoid() == f_.setoid()
        >>> assert f is not f_ and f == f_

        Warning
        -------
        Messing around with this method can lead to so-called **setoid hell**.
        In Python there is no way to give a formal proof that a function, e.g.
        functor application, is in fact a morphism of setoids, i.e. that it
        sends equal inputs to equal outputs.
        """
        generator = self.generator
        if generator is None:
            return (self.inside, self.dom, self.cod)
        return generator.setoid()

    def __eq__(self, other):
        return isinstance(other, self.ar) and self.setoid() == other.setoid()

    def __hash__(self):
        return hash(self.setoid())

    def then(self, *others: Arrow) -> Arrow:
        """
        Sequential composition, called with :code:`>>` and :code:`<<`.

        Parameters:
            others : The other arrows to compose.

        Raises:
            AxiomError : Whenever `self` and `others` do not compose.

        Example
        -------
        >>> assert Arrow.id() == Id() == Id(Ob())
        >>> assert Arrow.id("X") == Id("X") == Id(Ob("X"))
        """
        if any(isinstance(other, Sum) for other in others):
            return self.Sum((self, )).then(*others)
        return super().then(*others)

    @classmethod
    def zero(cls, dom, cod):
        """
        Return the empty sum with a given domain and codomain.

        Parameters:
            dom : The domain of the empty sum.
            cod : The codomain of the empty sum.
        """
        return cls.Sum((), dom, cod)

    @classmethod
    def algebra(cls, monad: Monad, dom: Ob, cod: Ob) -> Algebra:
        """
        The algebra of a monad on the arrows from ``dom`` to ``cod``, by which
        a functor into arrows extends to the change of base of its domain,
        see :class:`~discopy.enriched.Functor`: the formal
        :class:`Sum` of a list of arrows, for the
        :attr:`~discopy.kleisli.monad.List` monad.

        Parameters:
            monad : The monad, the list monad alone here.
            dom : The domain of the arrows.
            cod : The codomain of the arrows.

        Raises:
            TypeError : For any monad but the list monad.

        Example
        -------
        >>> from discopy.kleisli.monad import List
        >>> X, Y = map(Ob, "XY")
        >>> f, g = Box("f", X, Y), Box("g", X, Y)
        >>> total = Arrow.algebra(List, X, Y)
        >>> assert total([f, g]) == f + g and total([]) == Arrow.zero(X, Y)
        >>> assert total.unitality(f) and total.associativity([[f], [], [g]])

        The algebra is named by its homset, so that two homsets have two:

        >>> total
        monad.algebra.Algebra[List]('sum X -> Y', cat.Arrow)
        >>> assert total != Arrow.algebra(List, Y, X)
        """
        # pylint: disable-next=import-outside-toplevel  # they import cat
        from discopy.kleisli.monad import List
        # pylint: disable-next=import-outside-toplevel  # they import cat
        from discopy.monad import algebra
        if monad != List:
            raise TypeError(messages.NO_ALGEBRA.format(
                factory_name(cls), monad))
        dom, cod = map(cls.cast_ob, (dom, cod))
        return algebra.Algebra[List](  # ty: ignore[invalid-type-form]
            f"sum {dom} -> {cod}", cls,
            lambda arrows: sum(arrows, cls.zero(dom, cod)))

    def unfold(self) -> Arrow:
        """
        The arrow with each :class:`FunctorBox` inside it replaced by the
        image of its arg, see :meth:`FunctorBox.unfold`, the arrow itself
        when it has none.

        >>> X = Ob("X")
        >>> f = Box("f", X, X)
        >>> F = Functor({X: X}, {f: f >> f})
        >>> assert (f >> F[f]).unfold() == f >> f >> f
        >>> assert f.unfold() is f
        """
        inside = [box.unfold() for box in self.inside]
        if all(new is old for new, old in zip(inside, self.inside)):
            return self
        return self.id(self.dom).then(*inside)

    def bubble(self, *args, **kwargs) -> "Box":
        """
        The box with this arrow and some others as ``args``, i.e. an operator
        on homsets, see :meth:`Box.from_args`.
        """
        return self.Box.from_args(self, *args, **kwargs)

    @property
    def free_symbols(self) -> "set[sympy.Symbol]":
        """
        The free :code:`sympy` symbols in an arrow.

        Example
        -------

        >>> from sympy.abc import phi, psi  # doctest: +EXTRA
        >>> X, Y = map(Ob, "XY")
        >>> f = Box("f", X, Y, data={"Alice": [phi + 1]})
        >>> g = Box("g", Y, X, data={"Bob": [psi / 2]})
        >>> diagram = (f >> g).bubble() + Id(X)
        >>> assert diagram.free_symbols == {phi, psi}
        """
        return {x for box in self.inside for x in box.free_symbols}

    def subs(self, *args) -> Arrow:
        """
        Substitute a variable by an expression.

        Parameters:
            var (sympy.Symbol) : The substituted variable.
            expr (sympy.Expr) : The substituting expression.

        Tip
        ---
        As with :code:`sympy.subs`, you can give a list of :code:`(var, expr)`
        or a dict :code:`{var: expr}` for multiple substitution.

        Example
        -------
        >>> from sympy.abc import phi, psi  # doctest: +EXTRA
        >>> X, Y = map(Ob, "XY")
        >>> f = Box("f", X, Y, data={"Alice": [phi + 1]})
        >>> g = Box("g", Y, X, data={"Bob": [psi / 2]})
        >>> assert (f >> g).subs(phi, phi + 1) == f.subs(phi, phi + 1) >> g
        >>> assert (f >> g).subs(phi, 1) == f.subs(phi, 1) >> g
        >>> assert (f >> g).subs(psi, 1) == f >> g.subs(psi, 1)
        >>> assert (f >> g).subs([(phi, 1), (psi, 2)])\\
        ...     == (f >> g).subs({phi: 1, psi: 2})\\
        ...     == f.subs(phi, 1) >> g.subs(psi, 2)
        """
        inside = tuple(box.subs(*args) for box in self.inside)
        return self.ar(inside, self.dom, self.cod, _scan=False)

    def lambdify(self, *symbols: "sympy.Symbol", **kwargs) -> Callable:
        """
        Turn a symbolic diagram into a function from parameters to diagram.

        Parameters:
            symbols : The inputs of the function.
            kwargs : Passed to :code:`sympy.lambdify`.

        Example
        -------
        >>> from sympy.abc import phi, psi  # doctest: +EXTRA
        >>> X, Y, Z = map(Ob, "XYZ")
        >>> f, g = Box("f", X, Y, data=phi), Box("g", Y, Z, data=psi)
        >>> assert f.lambdify(psi)(42) == f
        >>> assert (f >> g).lambdify(phi, psi)(42, 43)\\
        ...     == Box("f", X, Y, data=42) >> Box("g", Y, Z, data=43)
        """
        return lambda *xs: self.ar(
            dom=self.dom, cod=self.cod, inside=tuple(
                box.lambdify(*symbols, **kwargs)(*xs) for box in self.inside))

    def to_lean(self, context: dict | None = None) -> str:
        """
        The Lean term of an arrow, e.g. a diagram or a rewrite, as the
        image of the functor of :func:`~discopy.lean.to_lean` into Lean
        terms, a whole Lean file without a ``context``.

        Parameters:
            context : The objects already declared, by identifier.

        Example
        -------
        >>> x, y = Ob("x"), Ob("y")
        >>> f, g = Box("f", x, y), Box("g", y, x)
        >>> print((f >> g).to_lean({Arrow: "C", x: "x", y: "y", f: "f"}))
        variable (g : Hom)
        variable (hg : C.dom g = y ∧ C.cod g = x)
        C.comp f g
        """
        # pylint: disable-next=import-outside-toplevel  # it imports this
        from discopy.lean import to_lean
        return to_lean(self, context)

    def to_tree(self) -> dict:
        """
        Serialise a DisCoPy arrow, see :func:`~discopy.utils.dumps`: its
        ``factory`` and the image of the functor :func:`~discopy.tree.TREE`,
        the tree of its domain, of its codomain and of each of its boxes.

        Example
        -------
        >>> from pprint import PrettyPrinter
        >>> pprint = PrettyPrinter(indent=4, width=70, sort_dicts=False).pprint
        >>> f = Box("f", "X", "Y", data=42)
        >>> pprint((f >> f[::-1]).to_tree())
        {   'factory': 'cat.Arrow',
            'inside': [   {   'factory': 'cat.Box',
                              'name': 'f',
                              'dom': {'factory': 'cat.Ob', 'name': 'X'},
                              'cod': {'factory': 'cat.Ob', 'name': 'Y'},
                              'data': 42},
                          {   'factory': 'cat.Box',
                              'name': 'f',
                              'dom': {'factory': 'cat.Ob', 'name': 'Y'},
                              'cod': {'factory': 'cat.Ob', 'name': 'X'},
                              'is_dagger': True,
                              'data': 42}],
            'dom': {'factory': 'cat.Ob', 'name': 'X'},
            'cod': {'factory': 'cat.Ob', 'name': 'X'}}
        """
        # pylint: disable-next=import-outside-toplevel  # it imports this
        from discopy.tree import TREE
        return TREE(self.ar)(self).to_tree()

    @classmethod
    def from_tree(cls, tree: dict) -> Arrow:
        """
        Decode a serialised DisCoPy arrow, see :func:`~discopy.utils.loads`.

        Parameters:
            tree : DisCoPy serialisation.

        Example
        -------
        >>> f = Box("f", "X", "Y", data=42)
        >>> assert Arrow.from_tree((f >> f[::-1]).to_tree()) == f >> f[::-1]
        """
        dom, cod = map(from_tree, (tree["dom"], tree["cod"]))
        inside = tuple(map(from_tree, tree["inside"]))
        return cls(inside, dom, cod, _scan=False)


def star_attr(cls: type) -> str | None:
    """
    The name of the attribute a box spreads as the positional arguments of
    its constructor, :code:`*name` in its :code:`serialised_attrs`, if any.

    >>> from discopy.feedback.monoidal import Trace
    >>> assert star_attr(Trace) == "args" and star_attr(Box) is None
    """
    return next((attr[1:] for attr in getattr(cls, "serialised_attrs", ())
                 if attr.startswith("*") and attr != "*"), None)


def code_signature(function: Callable) -> Signature:
    """
    The signature of a function as its code reads it, rather than the one
    it shows, e.g. that of :class:`copydiscard.Box <discopy.copydiscard.Box>`
    which lists the parameters it forwards.

    >>> from discopy import copydiscard
    >>> print(code_signature(copydiscard.Box.__init__))
    (self, *args, is_deterministic=True, is_affine=True, **params)
    """
    if "__signature__" not in getattr(function, "__dict__", {}):
        return signature(function)
    code = FunctionType(
        function.__code__, function.__globals__, function.__name__,
        function.__defaults__, function.__closure__)
    code.__kwdefaults__ = function.__kwdefaults__
    return signature(code)


@cache
def parameters(cls: type) -> tuple[Parameter, ...]:
    """
    The parameters a class takes, read along its MRO: those its constructor
    names, then those of the base constructor it forwards its ``*args`` to,
    positionally, and its ``**params`` to, by keyword, until one forwards
    neither, the keywords of a base first, skipping the mixins that are no
    boxes. A ``*args`` is forwarded, any other ``*name`` is taken as it is,
    e.g. the values of the attribute a box spreads, see :func:`star_attr`.

    >>> from discopy.feedback.closed.copydiscard import Eval
    >>> [param.name for param in parameters(Eval)]
    ['x', 'left', 'time_step']
    """
    result, keywords, names, positional = [], [], set(), True
    for klass in (klass for klass in cls.__mro__
                  if "__init__" in vars(klass) and issubclass(klass, Box)):
        forward_args = forward_params = False
        keywords.insert(0, [])
        for param in list(code_signature(
                vars(klass)["__init__"]).parameters.values())[1:]:
            if param.kind == param.VAR_POSITIONAL and positional\
                    and param.name != "args":
                result.append(param)
            elif param.kind == param.VAR_POSITIONAL:
                forward_args = True
            elif param.kind == param.VAR_KEYWORD:
                forward_params = True
            elif param.name in names:
                continue
            elif positional and param.kind == param.POSITIONAL_OR_KEYWORD:
                result.append(param)
            else:
                keywords[0].append(param.replace(kind=param.KEYWORD_ONLY))
            if param.kind not in (param.VAR_POSITIONAL, param.VAR_KEYWORD):
                names.add(param.name)
        positional = positional and forward_args
        if not (positional or forward_params):
            break
    return tuple(result) + sum(map(tuple, keywords), ())


@Arrow.factory
class Box(Arrow):
    """
    A box is a named arrow that can take other arrows as arguments.
    Its :code:`inside` is the tuple containing just the box itself.
    It is an operation symbol of arity n: it takes n arrows :code:`args` and
    gives an arrow from :code:`dom` to :code:`cod`, a generator being a box of
    arity zero. A box with args, also called a bubble, is sent by a
    :class:`Functor` to the call of its :code:`method` on the images of its
    args.

    Parameters:
        name : The name of the box.
        dom : The domain of the box, i.e. the input.
        cod : The codomain of the box, i.e. the output.
        data (any) : Extra data in the box, default is :code:`None`.
        is_dagger : Whether the box is dagger.
        args : The arrows inside the box, none for a generator.
        method : The method a functor calls on the images of the args.

    Note
    ----
    The :code:`serialised_attrs` of a box are the arguments of its
    constructor, each an attribute of the box, as its signature lists them:
    by position up to a star, :code:`*args` unpacked, by name after it.
    :meth:`rebuild` reads them, and so :meth:`dagger`, :meth:`subs`,
    :meth:`lambdify` and the rotations of a rigid box keep them. A subclass
    whose constructor takes other arguments, or in another order, declares
    its own. A subclass whose constructor takes those of this box but not
    one that a level adds, e.g. :code:`time_step`, nor :code:`**params`, gets
    it set on the new box once built.

    Example
    -------

    >>> X, Y = map(Ob, "XY")
    >>> f = Box("f", X, Y, data=[42])
    >>> assert f.inside == (f, ) and f.args == ()

    A box with args is built by :meth:`Arrow.bubble`, its boundary that of
    its args by default, or by :meth:`from_args`.

    >>> bubble = f.bubble(name="b")
    >>> assert bubble == Box("b", X, Y, args=(f, ))
    >>> assert bubble == Box.from_args(f, name="b")
    >>> print(bubble)
    (f).bubble(name='b')
    >>> bubble
    cat.Box('b', cat.Ob('X'), cat.Ob('Y'), args=(cat.Box('f', cat.Ob('X'), \
cat.Ob('Y'), data=[42]),))
    """
    serialised_attrs = (
        "name", "dom", "cod", "*", "is_dagger", "data", "args", "method")

    @property
    def has_dagger(self) -> bool:
        """
        Whether the box has a dagger: when its args have one, which
        :meth:`dagger` daggers, e.g. a bubble of a box without a dagger has
        none.

        >>> from discopy.closed.monoidal import Box, Ty
        >>> f = Box("f", Ty("x"), Ty("y"))
        >>> assert f.has_dagger and f.bubble().has_dagger
        >>> assert not f.curry().bubble().has_dagger
        """
        return all(arg.has_dagger for arg in self.args)

    @classmethod
    def strategy(
            cls, *, types=None, dom=None, cod=None):
        """
        Generate fresh free boxes with optional exact boundaries, each named
        by an identifier, as the law of :meth:`str_transparency` asks.
        """
        from hypothesis import strategies as st

        types = cls.ob.strategy() if types is None else types
        doms = types if dom is None else st.just(dom)
        cods = types if cod is None else st.just(cod)
        return st.tuples(st.uuids(), doms, cods).map(
            lambda args: cls(f"f_{args[0].hex}", args[1], args[2]))

    def __setstate__(self, state):
        if "_name" in state:  # Backward compatibility
            self.name, self.data, self.is_dagger = (
                state["_name"], state["_data"], state["_dagger"])
            del state["_name"], state["_data"], state["_dagger"]
        super().__setstate__(state)

    args: tuple[Arrow, ...] = ()
    method = "bubble"
    rule: Rule | None = None
    """ The rule a box concludes, :obj:`None` but for a generator, see
    :class:`~discopy.testable.Generator`, which defines its ``premises``. """

    def __init__(
            self, name: str, dom: Ob, cod: Ob, data=None, is_dagger=False,
            args: tuple[Arrow, ...] = (), method="bubble"):
        assert_isinstance(name, str)
        self.name, self.data, self.is_dagger = name, data, is_dagger
        self.args, self.method = tuple(args), method
        Arrow.__init__(self, (self, ), dom, cod, _scan=False)

    @classmethod
    def from_args(cls, *args: Arrow, dom: Ob | None = None,
                  cod: Ob | None = None, name="", **params) -> Self:
        """
        The box with some ``args``, its boundary that of its args unless
        given.

        Parameters:
            args : The arrows inside the box.
            dom : The domain of the box, default is that of its args.
            cod : The codomain of the box, default is that of its args.
            name : The name of the box, empty by default.
            params : Passed to the constructor, e.g. :code:`method`.

        Raises:
            ValueError : When dom (resp. cod) is None and the args do not all
                have the same dom (resp. cod).

        Example
        -------
        >>> X, Y = map(Ob, "XY")
        >>> Box.from_args(Box("f", X, X), Box("g", Y, X))
        Traceback (most recent call last):
        ...
        ValueError: A bubble needs a dom given when its args do not all share \
one, they have [cat.Ob('X'), cat.Ob('Y')].
        """
        dom, cod = (
            given if given is not None else cls.common(args, attr)
            for attr, given in [("dom", dom), ("cod", cod)])
        return cls(name, dom, cod, args=args, **params)

    @staticmethod
    def common(args: tuple[Arrow, ...], attr: str) -> Ob:
        """ The domain or codomain the args all share. """
        values = list(dict.fromkeys(getattr(arg, attr) for arg in args))
        if len(values) != 1:
            raise ValueError(messages.NO_COMMON_BOUNDARY.format(
                attr, ", ".join(map(repr, values))))
        return values[0]

    def unfold(self) -> Box:
        """
        The box with its args unfolded, see :meth:`Arrow.unfold`, the box
        itself when they are.

        >>> X = Ob("X")
        >>> f = Box("f", X, X)
        >>> F = Functor({X: X}, {f: f >> f})
        >>> assert F[f].bubble().unfold() == (f >> f).bubble()
        """
        args = tuple(arg.unfold() for arg in self.args)
        if all(new is old for new, old in zip(args, self.args)):
            return self
        return self.rebuild(args=args)

    @property
    def arg(self):
        """ The arrow inside the box if there is exactly one. """
        if len(self.args) == 1:
            return self.args[0]
        raise ValueError(f"{self} has {len(self.args)} args.")

    @property
    def is_id_on_objects(self):
        """ Whether the box has one arg, with its boundary. """
        return len(self.args) == 1 and (
            self.dom, self.cod) == (self.arg.dom, self.arg.cod)

    @property
    def free_symbols(self) -> "set[sympy.Symbol]":
        def recursive_free_symbols(data):
            if isinstance(data, Arrow):  # it iterates over itself
                return data.free_symbols
            if isinstance(data, Mapping):
                data = data.values()
            if not getattr(getattr(data, "dtype", None), "hasobject", True):
                return set()
            if isinstance(data, Iterable) and not isinstance(data, str):
                # Handles numpy 0-d arrays, which are actually not iterable.
                if not hasattr(data, "shape") or data.shape != ():
                    return set().union(*map(recursive_free_symbols, data))
            return getattr(data, "free_symbols", set())
        return recursive_free_symbols(self.data).union(
            *[f.free_symbols for f in self.args])

    def subs(self, *args) -> Box:
        if not self.free_symbols:
            return self
        if isinstance(self.data, Arrow):  # set once built, as a hole's is
            box = copy(self)
            box.data = self.data.subs(*args)
            return box
        changes = self.data_changes(rsubs(self.data, *args))\
            if self.data is not None or not self.args else {}
        if self.args:
            changes["args"] = tuple(arg.subs(*args) for arg in self.args)
        return self.rebuild(**changes)

    def data_changes(self, data) -> dict:
        """
        The changes of :meth:`fields` that replace the data of a box, under
        each name its constructor reads it, e.g. the :code:`phase` of a
        spider, as :meth:`subs` and :meth:`lambdify` do.

        >>> from sympy.abc import phi  # doctest: +EXTRA
        >>> from discopy.quantum.zx import Z
        >>> Z(1, 1, phi).data_changes(0)
        {'phase': 0, 'data': 0}
        """
        return {name: data for name, value in self.fields().items()
                if value is self.data} | {"data": data}

    def lambdify(self, *symbols: "sympy.Symbol", **kwargs) -> Callable:
        if not self.free_symbols & set(symbols):
            return lambda *xs: self
        if isinstance(self.data, Arrow):
            data = self.data.lambdify(*symbols, **kwargs)

            def hole(*xs):
                box = copy(self)
                box.data = data(*xs)
                return box
            return hole
        args = [arg.lambdify(*symbols, **kwargs) for arg in self.args]

        def function(*xs):
            changes = self.data_changes(rsubs(
                self.data, dict(zip(symbols, xs)), **kwargs))\
                if self.data is not None or not self.args else {}
            if self.args:
                changes["args"] = tuple(f(*xs) for f in args)
            return self.rebuild(**changes)
        return function

    def fields(self, **changes) -> dict:
        """
        The :code:`serialised_attrs` of the box and the arguments of its
        constructor, by name, but for some ``changes``: the arguments are
        those :code:`__getnewargs__` gives when the box has it, else the
        attributes they are named after.

        Example
        -------
        >>> f = Box("f", Ob("X"), Ob("Y"), data=42)
        >>> assert f.fields(data=43)["data"] == 43
        """
        result = {name: getattr(self, name) for name in (
            attr.removeprefix("*") for attr in self.serialised_attrs)
            if name} | changes
        star = star_attr(type(self))
        values = result[star] if star else getattr(
            self, "__getnewargs__", lambda: ())()
        for param, value in zip((
                param for param in parameters(type(self))
                if param.kind != param.KEYWORD_ONLY), values):
            if param.kind == param.VAR_POSITIONAL:
                result.setdefault(star or param.name, values)
                break
            if param.kind == param.POSITIONAL_OR_KEYWORD:
                result.setdefault(param.name, value)
        for name, param in list(
                code_signature(type(self).__init__).parameters.items())[1:]:
            if name not in result and param.kind not in (
                    param.VAR_POSITIONAL, param.VAR_KEYWORD)\
                    and name in vars(self):
                result[name] = getattr(self, name)
        return result

    @classmethod
    def arguments(cls, fields: dict) -> tuple[list, dict, dict]:
        """
        The positional and keyword arguments of the constructor of ``cls``
        for some ``fields``, see :meth:`fields`, and the fields it does not
        take: those its :func:`parameters` name are passed, by keyword unless
        it spreads a ``*name`` or its ``__new__`` takes them only by position,
        and a parameter none of them names gets the next of the
        :code:`serialised_attrs` before ``"*"`` that no parameter names.

        Example
        -------
        >>> f = Box("f", Ob("X"), Ob("Y"))
        >>> args, kwargs, rest = Box.arguments(f.fields() | {"z": 1})
        >>> assert Box(*args, **kwargs) == f and rest == {"z": 1}
        """
        fields, args, kwargs = dict(fields), [], {}
        star, params = star_attr(cls), parameters(cls)
        unnamed = iter([attr for attr in cls.serialised_attrs[:list(
            cls.serialised_attrs + ("*", )).index("*")] if attr not in {
                param.name for param in params
                if param.kind == param.POSITIONAL_OR_KEYWORD}])
        spread = any(param.kind == param.VAR_POSITIONAL for param in params)
        keywords = utils.keywords(cls.__new__)
        for param in params:
            positional = param.kind == param.POSITIONAL_OR_KEYWORD and (
                spread or keywords is not None
                and param.name not in keywords)
            if param.kind == param.VAR_POSITIONAL:
                if (star or param.name) not in fields:
                    raise TypeError(messages.MISSING_ARGUMENT.format(
                        factory_name(cls), star or param.name))
                args += fields.pop(star or param.name)
            elif param.name == star:
                continue
            elif param.name in fields and positional:
                args.append(fields.pop(param.name))
            elif param.name in fields and (
                    keywords is None or param.name in keywords):
                kwargs[param.name] = fields.pop(param.name)
            elif param.kind == param.KEYWORD_ONLY or param.name in fields:
                continue
            elif param.default is param.empty and (
                    attr := next(unnamed, None)) in fields:
                args.append(fields.pop(attr))
            elif param.default is param.empty:
                raise TypeError(messages.MISSING_ARGUMENT.format(
                    factory_name(cls), param.name))
            elif positional:
                args.append(param.default)
        return args, kwargs, fields

    @classmethod
    def construct(cls, fields: dict) -> Self:
        """
        The box of ``cls`` with some ``fields``, see :meth:`fields`: built
        from the :meth:`arguments` they give its constructor, with the others
        set on the box once built, e.g. the :code:`is_dagger` of a box whose
        constructor takes none.

        Example
        -------
        >>> f = Box("f", Ob("X"), Ob("Y"))
        >>> fields = f.fields(dom=f.cod, cod=f.dom, is_dagger=True)
        >>> assert Box.construct(fields) == f.dagger()
        """
        args, kwargs, rest = cls.arguments(fields)
        box = cls(*args, **kwargs)
        for name, value in rest.items():
            try:
                setattr(box, name, value)
            except AttributeError:
                if not utils.same(getattr(box, name, None), value):
                    raise
        return box

    def rebuild(self, **changes) -> Self:
        """
        The box of the same type with the same :meth:`fields`, but for some
        ``changes``.

        Parameters:
            changes : The fields that change, by name.

        Example
        -------
        >>> f = Box("f", Ob("X"), Ob("Y"), data=42)
        >>> assert f.rebuild(data=43) == Box("f", Ob("X"), Ob("Y"), data=43)
        """
        return self.construct(self.fields(**changes))

    def dagger(self) -> Box:
        """
        The dagger of a box, that of its args too. Bubbling and daggering do
        not commute, as :meth:`__str__` prints them: the dagger of a bubble is
        not the bubble of a dagger, so that a functor cannot separate equal
        bubbles, e.g. into :class:`~discopy.tensor.Elementwise` where the two
        have different arrays.

        >>> f = Box("f", Ob("X"), Ob("Y"))
        >>> assert f.bubble().dagger() != f.dagger().bubble()
        >>> assert f.bubble().dagger().dagger() == f.bubble()
        """
        changes = {"args": tuple(arg.dagger() for arg in self.args)}\
            if self.args else {}
        return self.rebuild(
            dom=self.cod, cod=self.dom, is_dagger=not self.is_dagger,
            **changes)

    def __getitem__(self, key):
        if key == slice(None, None, -1):
            return self.dagger()
        return super().__getitem__(key)

    def __repr__(self):
        """
        The call of the constructor on the :meth:`arguments` of the box, the
        parameters with no default by position and the others by keyword
        when they differ from it, or the dagger of the box that is not when
        it is a dagger.

        >>> f = Box("f", Ob("X"), Ob("Y"), data=42)
        >>> print(repr(f.dagger()))
        cat.Box('f', cat.Ob('X'), cat.Ob('Y'), data=42).dagger()
        """
        if self.is_dagger:
            dagger = self.dagger()
            if type(dagger) is type(self) and not dagger.is_dagger:
                return repr(dagger) + ".dagger()"
        args, kwargs, _ = type(self).arguments(self.fields())
        result = list(map(repr, args))
        for param in parameters(type(self)):
            if param.name not in kwargs:
                continue
            value = kwargs.pop(param.name)
            if param.default is Parameter.empty\
                    and param.kind == param.POSITIONAL_OR_KEYWORD:
                result.append(repr(value))
            elif param.default is Parameter.empty\
                    or type(value) is not type(param.default)\
                    or not utils.same(param.default, value):
                result.append(f"{param.name}={utils.field_repr(value)}")
        result += [f"{key}={utils.field_repr(value)}"
                   for key, value in kwargs.items()]
        return f"{factory_name(type(self))}({', '.join(result)})"

    def __str__(self):
        """
        A box prints as its name, a box with args as a call on them, a
        daggered one as the dagger of the box: bubbling and daggering need
        not commute, so printing the dagger on the args would read back as
        the other value, e.g. in :class:`~discopy.tensor.Elementwise`.

        >>> f = Box("f", Ob("X"), Ob("Y"))
        >>> print(f.bubble().dagger())
        (f).bubble()[::-1]
        >>> print(f.dagger().bubble())
        (f[::-1]).bubble()
        >>> print(f.bubble(data=1))
        (f).bubble(data=1)
        """
        if not self.args:
            return str(self.name) + ("[::-1]" if self.is_dagger else "")
        if self.is_dagger:
            return f"{self.dagger()}[::-1]"
        str_args = ",".join(map(str, self.args))
        str_kwargs = [] if self.is_id_on_objects else [
            f"dom={self.dom}", f"cod={self.cod}"]
        str_kwargs += [f"name={self.name!r}"] if self.name else []
        str_kwargs += [] if self.method == "bubble"\
            else [f"method={self.method!r}"]
        str_kwargs += [] if self.data is None else [f"data={self.data!r}"]
        return f"({str_args}).bubble({', '.join(str_kwargs)})"

    def atoms(self) -> list:
        """
        The atoms of a box: itself undaggered, and its boundary's. A box
        built from its arguments, e.g. a swap or a spider, names no
        generator of its own: its string is a call on those arguments, which
        name the atoms of the objects and arrows among them. A box
        with args has the atoms of its boundary and its args.
        """
        arguments = getattr(self, "__getnewargs__", None)
        if callable(arguments):
            return [atom for arg in arguments()
                    if isinstance(arg, (Ob, Arrow)) for atom in arg.atoms()]
        if self.args:
            return self.dom.atoms() + self.cod.atoms() + [
                atom for arg in self.args for atom in arg.atoms()]
        return [self.dagger() if self.is_dagger else self]\
            + self.dom.atoms() + self.cod.atoms()

    def setoid(self):
        """
        The equality and hash of a box is given by hashing its type as well as
        its internal attributes `name, dom, cod, is_dagger` and `data`, its
        `method` and its `args`. In particular if the `data` is not hashable
        then neither is the `Box`.

        >>> f = Box("f", Ob("X"), Ob("Y"))
        >>> assert f.bubble(data=1) != f.bubble(data=2)
        >>> assert f.bubble(method="m") != f.bubble()
        """
        args = tuple(f.setoid() for f in self.args)
        return (factory_key(type(self)), self.name, self.dom, self.cod,
                self.is_dagger, self.method, args, self.data)

    def to_tree(self) -> dict:
        """
        The tree of a box: its :meth:`fields`, each a tree in turn when it
        has one, but those equal to their default in the constructor of the
        box or of a base, the nearest first. Its ``data`` is written as it
        is, but for an arrow, e.g. the step in the hole of a rewrite, see
        :class:`~discopy.rewrite.Layer`, which is written as its tree.

        >>> f = Box("f", Ob("X"), Ob("Y"))
        >>> f.to_tree()  # doctest: +NORMALIZE_WHITESPACE
        {'factory': 'cat.Box', 'name': 'f',
         'dom': {'factory': 'cat.Ob', 'name': 'X'},
         'cod': {'factory': 'cat.Ob', 'name': 'Y'}}
        >>> g = Box("g", Ob("X"), Ob("Y"), data=f)
        >>> assert g.to_tree()["data"] == f.to_tree()
        >>> assert Box.from_tree(g.to_tree()) == g
        """
        defaults = {
            name: param.default for klass in reversed(type(self).__mro__)
            if "__init__" in vars(klass) for name, param in code_signature(
                klass.__init__).parameters.items()
            if param.default is not param.empty}
        return {"factory": factory_name(type(self))} | {
            name: utils.field_tree(value)
            if name != "data" or isinstance(value, Arrow) else value
            for name, value in self.fields().items()
            if name not in defaults
            or type(value) is not type(defaults[name])
            or not utils.same(value, defaults[name])}

    @classmethod
    def from_tree(cls, tree: dict) -> Box:
        """
        Decode a box from its tree, see :meth:`to_tree`. A tree from before
        #560 holds its one arg as :code:`arg`, and a bubble of a tree from
        before its name was kept has the empty name. A ``data`` whose
        factory names an arrow of DisCoPy is the tree of that arrow, any
        other ``data`` is read as it is, see :func:`is_arrow_tree`.
        """
        fields = {
            key: utils.field_value(value)
            if key != "data" or is_arrow_tree(value) else value
            for key, value in tree.items() if key != "factory"}
        if "arg" in fields and "arg" not in {
                param.name for param in parameters(cls)}:
            fields["args"] = (fields.pop("arg"), )
        if "args" in fields and any(
                param.name == "name" and param.default is param.empty
                for param in parameters(cls)):
            fields = {"name": ""} | fields
        return cls.construct(fields)


def is_arrow_tree(data) -> bool:
    """
    Whether the ``data`` of a box tree is the tree of an arrow, e.g. the step
    in the hole of a rewrite, see :class:`~discopy.rewrite.Layer`: a dict
    whose factory names a subclass of :class:`Arrow`. Any other dict, e.g.
    one naming an object or a node no class of DisCoPy reads, is data.

    >>> f = Box("f", Ob("x"), Ob("y"))
    >>> assert is_arrow_tree(f.to_tree())
    >>> assert not is_arrow_tree(Ob("x").to_tree())
    >>> assert not is_arrow_tree({"factory": "sympy.sin", "args": []})

    A user ``data`` dict whose factory names an arrow is read back as the
    tree of that arrow, so one that is not the tree of an arrow does not
    read back:

    >>> from discopy.utils import from_tree
    >>> g = Box("g", Ob("x"), Ob("x"), data={"factory": "cat.Arrow"})
    >>> from_tree(g.to_tree())
    Traceback (most recent call last):
    ...
    KeyError: 'dom'
    """
    if not isinstance(data, dict) or not isinstance(data.get("factory"), str):
        return False
    try:
        cls = resolve_factory(data["factory"])
    except (AttributeError, ImportError, TypeError, ValueError):
        return False
    return isinstance(cls, type) and issubclass(cls, Arrow)


class Structural:
    """
    A box built from the arguments of its constructor rather than a name and
    a boundary, e.g. a swap, a cup or a controlled gate: each is the
    attribute of the same name, and its delay is built from their delays,
    see :meth:`~discopy.feedback.monoidal.Box.delay`. A box whose arguments
    are not its attributes, e.g. a copy of ``n`` wires, gives them
    with a :code:`__getnewargs__` of its own.

    Example
    -------
    >>> from discopy.symmetric import Ty, Swap
    >>> swap = Swap(Ty("X"), Ty("Y"))
    >>> assert isinstance(swap, Structural)
    >>> assert swap.__getnewargs__() == (Ty("X"), Ty("Y"))
    """
    def __getnewargs__(self) -> tuple:
        """ The arguments of the constructor, which a pickle reads. """
        return tuple(getattr(self, param.name) for param in parameters(
            type(self)) if param.kind == param.POSITIONAL_OR_KEYWORD)


@Arrow.factory
class Sum(Box):
    """
    A sum is a tuple of arrows :code:`terms` with the same domain and
    codomain, a box of the free category enriched in monoids.

    Composition distributes over the sum: the terms of ``f >> g`` are the
    composites of a term of ``f`` with a term of ``g``, and the unit is the
    empty sum of a given type, the zero arrow. A sum of one term is equal to
    that term, and a functor sends a sum to the sum of the images of its
    terms.

    Parameters:
        terms : The terms of the formal sum.
        dom : The domain of the formal sum.
        cod : The codomain of the formal sum.

    Example
    -------
    >>> X, Y, Z = map(Ob, "XYZ")
    >>> f, g = Box("f", X, Y), Box("g", Y, Z)
    >>> zero = Sum((), X, Y)
    >>> assert f + zero == f == zero + f
    >>> assert f >> (g + g) == (f >> g) + (f >> g) == (f + f) >> g
    >>> print(f + f)
    (f) + (f)
    >>> f + f
    cat.Sum(terms=(cat.Box('f', cat.Ob('X'), cat.Ob('Y')), \
cat.Box('f', cat.Ob('X'), cat.Ob('Y'))))

    Important
    ---------
    Domain and codomain are optional only if the terms are non-empty.

    Note
    ----
    The sum is a list, i.e. :code:`Sum([f, g]) != Sum([g, f])`, but an
    :class:`Equation` compares sums up to the order of their terms.
    """
    @property
    def has_dagger(self) -> bool:
        """
        Whether each term of the sum has a dagger.

        >>> from discopy.closed.monoidal import Box, Ty
        >>> f = Box("f", Ty("x"), Ty("y"))
        >>> assert (f + f).has_dagger
        >>> assert not (f.curry() + f.curry()).has_dagger
        """
        return all(term.has_dagger for term in self.terms)

    serialised_attrs = ("terms", "dom", "cod")

    def __init__(
            self, terms: tuple[Arrow, ...],
            dom: Ob | None = None, cod: Ob | None = None):
        terms = tuple(terms)
        if not terms and (dom is None or cod is None):
            raise ValueError(messages.MISSING_TYPES_FOR_EMPTY_SUM)
        dom = terms[0].dom if dom is None else dom
        cod = terms[0].cod if cod is None else cod
        unit = self.Sum((), dom, cod) if terms else None
        for arrow in terms:
            assert_isparallel(unit, arrow)  # ty: ignore[invalid-argument-type]
        self.terms = terms
        super().__init__("", dom, cod)
        del self.name

    @cached_property
    def name(self):  # pylint: disable=method-hidden  # deleted by __init__
        """ The name of a sum is its :code:`repr`, computed when needed. """
        str_args = "" if self.terms\
            else f", dom={repr(self.dom)}, cod={repr(self.cod)}"
        return factory_name(type(self))\
            + f"(terms={repr(self.terms)}{str_args})"

    @property
    def is_generator(self):
        return len(self.terms) == 1 and self.terms[0].is_generator

    @property
    def generator(self):
        return self.terms[0].generator if self.is_generator else None

    def setoid(self):
        """ Ensure that a singleton sum is in fact equal to its only term. """
        return self.terms[0].setoid() if len(self.terms) == 1 else (
            factory_key(type(self)), self.terms, self.dom, self.cod)

    def __repr__(self):
        return self.name

    def __str__(self):
        return " + ".join(f"({arrow})" for arrow in self.terms)\
            if self.terms else\
            f"{factory_name(type(self))}((), {self.dom}, {self.cod})"

    def atoms(self) -> list:
        """ The atoms of a sum: those of its boundary and of its terms. """
        return self.dom.atoms() + self.cod.atoms() + [
            atom for term in self.terms for atom in term.atoms()]

    def __add__(self, other):
        assert_isparallel(self, other)
        other = other if isinstance(other, Sum)\
            else self.Sum((other, ))
        return self.Sum(
            (*self.terms, *other.terms), self.dom, self.cod)

    def __bool__(self):
        """
        A sum is false when it is the zero arrow, i.e. each of its terms is a
        zero sum, none if it has none: it is one box, not the sequence of its
        terms, which :attr:`terms` gives.

        >>> f = Box("f", Ob("X"), Ob("Y"))
        >>> zero = Sum((), f.dom, f.cod)
        >>> assert f + f and not zero and not Sum((zero, ))
        >>> assert Sum((Arrow.id(f.dom), ))
        """
        return any(not isinstance(term, Sum) or term for term in self.terms)

    @unbiased
    def then(self, other):
        assert_iscomposable(self, other)
        other = other if isinstance(other, Sum)\
            else self.Sum((other, ))
        terms = tuple(f.then(g) for f in self.terms for g in other.terms)
        return self.Sum(terms, self.dom, other.cod)

    def dagger(self):
        terms = tuple(f.dagger() for f in self.terms)
        return self.Sum(terms, self.cod, self.dom)

    @property
    def free_symbols(self):
        return {x for box in self.terms for x in box.free_symbols}

    def subs(self, *args):
        terms = tuple(f.subs(*args) for f in self.terms)
        return self.Sum(terms, self.dom, self.cod)

    def lambdify(self, *symbols, **kwargs):
        return lambda *xs: self.Sum(
            tuple(box.lambdify(*symbols, **kwargs)(*xs) for box in self.terms),
            dom=self.dom, cod=self.cod)


Bubble = Box.from_args


@Arrow.factory
@category
class Functor(Category[type, "Functor"]):
    """
    A functor is a pair of maps :code:`ob_map` and :code:`ar_map` and an
    optional codomain category :code:`cod`.

    Parameters:
        ob_map : Mapping from :class:`Ob` to :code:`cod.ob`.
        ar_map : Mapping from :class:`Box` to :code:`cod`.
        cod : The codomain, :code:`Arrow` by default.

    Example
    -------
    >>> X, Y, Z = map(Ob, "XYZ")
    >>> f, g = Box("f", X, Y), Box("g", Y, Z)
    >>> ob_map, ar_map = {X: Y, Y: Z, Z: Y}, {f: g, g: g[::-1]}
    >>> F = Functor(ob_map, ar_map)
    >>> assert F(X) == Y and F(f) == g

    A functor preserves identities, composition, the dagger and bubbles:

    >>> assert F(Id(X)) == Id(F(X))
    >>> assert F(f >> g) == F(f) >> F(g)
    >>> assert F(f[::-1]) == F(f)[::-1]
    >>> assert F(f.bubble()) == F(f).bubble()

    Tip
    ---
    Both :code:`ob_map` and :code:`ar_map` can be a function rather than a
    dictionary.
    In conjunction with :attr:`Box.data`, this can be used to create a
    :class:`Functor` from a free category with infinitely many generators.

    >>> ob_map = lambda x: x
    >>> ar_map = lambda f: Box(f.name, f.dom, f.cod, data=f.data + 1)
    >>> F = Functor(ob_map, ar_map)
    >>> h = Box("h", X, X, data=42)
    >>> assert F(h).data == 43 and F(F(h)).data == 44

    If :attr:`Box.data` is a mutable object, then so can be the image of a
    :class:`Functor` on it.

    >>> ar_map = lambda f: f if all(f.data) else f[::-1]
    >>> F = Functor(ob_map, ar_map)
    >>> m = Box("m", X, X, data=[True])
    >>> assert F(m) == m
    >>> m.data.append(False)
    >>> assert F(m) == m[::-1]

    Note
    ----
    A daggered box is mapped as the dagger of the image of the box, when the
    codomain designates more daggers than its identities and that image
    :attr:`~discopy.abc.Category.has_dagger`. When it does not, e.g.
    a functor into :class:`~discopy.stream.Stream`,
    :class:`python.Function <discopy.python.Function>`,
    :class:`additive.Function <discopy.python.additive.Function>` or integer
    diagrams over :class:`python.Function <discopy.python.Function>`, the
    image of a daggered box is read off :code:`ar_map` like that of any other
    box.

    >>> from discopy import python
    >>> F = Functor(
    ...     ob_map={X: int, Y: int},
    ...     ar_map=lambda f: (lambda n: n - 1) if f.is_dagger
    ...                      else (lambda n: n + 1),
    ...     cod=python.Function)
    >>> assert F(f)(1) == 2 and F(f[::-1])(1) == 0

    A constant of a term, see :class:`TermBase`, stands for its box as a key
    of :code:`ar_map`, which keeps the box: one functor maps diagrams and
    terms alike.

    >>> F = Functor({X: Y, Y: Z}, {Constant(f): g})
    >>> assert list(F.ar_map.mapping) == [f]
    >>> assert F(f) == g and Constant(f)(Variable("x", X)).eval(F) == g

    A functor whose domain is :class:`Functor`, i.e. the category of
    categories, sends a category, i.e. a class, by :code:`ob_map` and
    anything else, e.g. a functor, by :code:`ar_map`, which is then a
    callable since functors are not hashable. A functor into it, i.e.
    an indexed category sending each object to a category and each box to a
    functor, then composes with one.

    >>> I = Functor({X: Arrow, Y: Arrow}, {f: Functor.id()}, cod=Functor)
    >>> Same = Functor(lambda C: C, lambda F: F, dom=Functor, cod=Functor)
    >>> assert Same(Arrow) is Arrow and (I >> Same)(f) == Functor.id()
    """
    ob = type[Category]
    dom: type[Any] = Arrow
    cod: type[Any] = Arrow
    requires: type[Category] = Category

    @classmethod
    def id(cls, dom: type | None = None) -> Self:
        """
        The identity functor on a given category ``dom``, with the shared
        :func:`~discopy.utils.identity` as both of its maps.

        Parameters:
            dom : The domain of the functor.

        Example
        -------
        >>> assert Functor.id() == Functor.id()
        """
        return cls(identity, identity, dom=dom, cod=dom)

    @unbiased
    def then(self, other: Functor) -> Functor:
        """
        The composition of functor with another.

        Parameters:
            other : The other functor with which to compose.

        Note
        ----
        An identity functor, see :meth:`id`, is dropped on either side so that
        composition is unital. Otherwise functors given by functions compare
        as functions, e.g. their composition is associative only in action.

        The composite sends each object and box to its image under ``other``
        of its image under ``self``.

        Example
        -------
        >>> X, Y = map(Ob, "XY")
        >>> F, G = Functor({X: Y}, {}), Functor({Y: X}, {})
        >>> print(F >> G)
        cat.Functor(ob_map={cat.Ob('X'): cat.Ob('X')}, ar_map={})
        >>> assert Functor.id() >> F == F == F >> Functor.id()
        """
        assert_isinstance(other, Functor)
        assert_iscomposable(self, other)
        if self.ob_map.mapping is self.ar_map.mapping is identity\
                and self == self.id(self.dom):
            return other
        if other.ob_map.mapping is other.ar_map.mapping is identity\
                and other == other.id(other.dom):
            return self
        ob_map, ar_map = (
            {key: other(value if isinstance(
                value := mapping[key], AlphaEquivalence) else self(key))
             for key in mapping}
            if isinstance(mapping, Mapping) else (lambda key: other(self(key)))
            for mapping in (self.ob_map.mapping, self.ar_map.mapping))
        return type(self)(ob_map, ar_map, dom=self.dom, cod=other.cod)

    def __init__(
            self,
            ob_map: Mapping[Ob, Ob] | Callable[[Ob], Ob] | None = None,
            ar_map: Mapping[Box, Arrow] | Callable[[Box], Arrow] | None = None,
            dom: type | None = None, cod: type | None = None):
        self.dom, self.cod = dom or type(self).dom, cod or type(self).cod
        if not issubclass(self.cod, self.requires):
            raise TypeError(messages.NOT_REQUIRED.format(
                factory_name(type(self)), factory_name(self.requires),
                factory_name(self.cod)))
        self.ob_map: MappingOrCallable[Ob, Ob] = MappingOrCallable(
            ob_map or {})
        if isinstance(mapping := getattr(ar_map, "mapping", ar_map), Mapping):
            ar_map = {key.box if isinstance(key, AlphaEquivalence) else key:
                      value for key, value in mapping.items()}
        self.ar_map: MappingOrCallable[Box, Arrow] = MappingOrCallable(
            ar_map or {})

    def __eq__(self, other):
        return type(self) is type(other)\
            and (self.ob_map, self.ar_map, self.dom, self.cod)\
            == (other.ob_map, other.ar_map, other.dom, other.cod)

    def __repr__(self):
        dom_cod_repr = "".join(
            "" if value == getattr(type(self), attr)
            else f", {attr}={factory_name(value)}"
            for attr, value in [("dom", self.dom), ("cod", self.cod)])
        return factory_name(type(self))\
            + f"(ob_map={self.ob_map}, ar_map={self.ar_map}{dom_cod_repr})"

    def to_lean(self, context: dict | None = None) -> str:
        """
        The Lean term of a functor whose maps are dictionaries, its image of
        each generator a hypothesis, see :func:`~discopy.lean.to_lean`, a
        whole Lean file without a ``context``.

        Parameters:
            context : The objects already declared, by identifier.

        Example
        -------
        >>> x, y = Ob("x"), Ob("y")
        >>> F = Functor({x: y, y: x}, {}, dom=Arrow, cod=Arrow)
        >>> print(F.to_lean({Arrow: "C", x: "x", y: "y"}))
        variable (F : CMonCategory.Functor C C)
        variable (F_x : F.ob x = y)
        variable (F_y : F.ob y = x)
        (F : CMonCategory.Functor C C)
        """
        # pylint: disable-next=import-outside-toplevel  # it imports this
        from discopy.lean import to_lean
        return to_lean(self, context)

    def to_tree(self) -> dict:
        """
        Serialise a functor whose maps are dictionaries, each as the list of
        its pairs, with the names of its domain and codomain, which are
        classes of DisCoPy. A map that is a Python callable has no tree.

        Example
        -------
        >>> from discopy.utils import dumps, loads
        >>> X, Y = map(Ob, "XY")
        >>> f = Box("f", X, Y)
        >>> F = Functor({X: Y, Y: X}, {f: f[::-1]})
        >>> assert loads(dumps(F)) == F
        >>> dumps(Functor(lambda x: x, {}))
        Traceback (most recent call last):
        ...
        TypeError: A functor has no tree: its ob_map is a Python callable, \
which JSON cannot hold.
        """
        for C in (self.dom, self.cod):
            if not utils.is_discopy_class(C):
                raise TypeError(messages.NOT_JSON_SERIALISABLE.format(
                    type(C).__name__))
        tree = {"factory": factory_name(type(self))}
        for attr in ("ob_map", "ar_map"):
            mapping = getattr(self, attr).mapping
            if not isinstance(mapping, Mapping):
                raise TypeError(messages.NO_TREE_CALLABLE.format(
                    "A functor", attr))
            for key in mapping:
                if not hasattr(key, "to_tree"):
                    raise TypeError(messages.NOT_JSON_SERIALISABLE.format(
                        type(key).__name__))
            tree[attr] = [[key.to_tree(), value.to_tree()
                           if hasattr(value, "to_tree") else value]
                          for key, value in mapping.items()]
        return tree | {
            "dom": factory_name(self.dom), "cod": factory_name(self.cod)}

    @classmethod
    def from_tree(cls, tree: dict) -> Functor:
        """
        Decode a serialised functor, see :meth:`to_tree`, where a value that
        is not a tree, i.e. has no factory, is the value itself, e.g. the
        array of a box.
        """
        ob_map, ar_map = ({
            from_tree(key): from_tree(value)
            if isinstance(value, dict) and "factory" in value
            else value for key, value in tree[attr]}
            for attr in ("ob_map", "ar_map"))
        dom, cod = map(resolve_factory, (tree["dom"], tree["cod"]))
        for C in (dom, cod):
            if not utils.is_discopy_class(C):
                raise AttributeError(messages.NO_SUCH_CLASS.format(
                    factory_name(C)))
        return cls(ob_map, ar_map, dom=dom, cod=cod)

    @classmethod
    def below(cls, cod: type) -> type[Functor]:
        """
        The functor of the highest level, along the method resolution order,
        whose domain has no rule that ``cod`` lacks: the plain functor that a
        construction into a category of a lower level uses, e.g. a drawing,
        a hypergraph or a map, whose ``ar_map`` maps the other generators as
        boxes, e.g. an evaluation drawn as a box.

        The traces of a feedback level do not count against a codomain with
        feedback: the feedback functor is kept, and a trace met on the way
        raises, e.g. into streams. Neither do the sums of a
        :class:`~discopy.rig.CMonCategory`: a functor sends a sum to the sum
        of the images of its terms, which raises in a codomain with none.

        Parameters:
            cod : The category to map into.

        Example
        -------
        >>> from discopy import monoidal
        >>> from discopy.closed import monoidal as closed
        >>> from discopy.drawing import string
        >>> assert closed.Functor.below(closed.Diagram) is closed.Functor
        >>> assert closed.Functor.below(string.Diagram) is monoidal.Functor
        >>> from discopy import stream
        >>> from discopy.feedback import symmetric as feedback
        >>> assert feedback.Functor.below(stream.Stream) is feedback.Functor
        """
        def has(dom, level):
            return issubclass(cod, level) or level is CMonCategory or (
                issubclass(level, TracedCategory)
                and issubclass(dom, FeedbackCategory)
                and issubclass(cod, FeedbackCategory))
        return next(functor for functor in cls.__mro__
                    if issubclass(functor, Functor)
                    and issubclass(cod, functor.requires) and all(
                        has(functor.dom, rule.bind(functor.dom).level)
                        for klass in getattr(functor.dom, "__mro__", ())
                        for rule in vars(klass).values()
                        if isinstance(rule, Rule)))

    def __call__(self, other):
        if isinstance(other, AlphaEquivalence):
            return other.eval(self)
        if isinstance(other, Ob) and isinstance(self.ob_map.mapping, Mapping)\
                and other not in self.ob_map.mapping:
            return self.default(other)
        if isinstance(other, Ob):
            origin, result = get_origin(self.cod.ob), self.ob_map[other]
            if isinstance(result, Ob) and hasattr(origin, "cast"):
                return self.cod.ob.cast(result)
            if isinstance(result, origin):
                return result
            if isinstance(result, tuple) and not issubclass(origin, Nat):
                return self.cod.ob(*result)
            return self.cod.ob(result)
        if type(self) is Functor and issubclass(self.dom, MonoidalCategory)\
                and not isinstance(self.ar_map.mapping, Mapping)\
                and isinstance(other, self.dom):
            return self.ar_map[other]
        if isinstance(other, Sum):
            return sum(map(self, other.terms),
                       self.cod.zero(self(other.dom), self(other.cod)))
        if isinstance(other, Box) and other.args\
                and not isinstance(other, FunctorBox)\
                and hasattr(self.cod, other.method):
            dom, cod = map(self, (other.dom, other.cod))
            if other.method == "bubble" and issubclass(self.cod, Arrow):
                return self.cod.bubble(
                    *map(self, other.args), dom=dom, cod=cod, name=other.name,
                    data=other.data, is_dagger=other.is_dagger)
            return getattr(self.cod, other.method)(
                *map(self, other.args), dom=dom, cod=cod)
        if isinstance(other, Box) and other.is_dagger\
                and issubclass(self.cod, Category)\
                and self.cod.has_dagger is not Category.has_dagger:
            image = self(other.dagger())
            if image.has_dagger:
                return image.dagger()
        rule = getattr(other, "rule", None)\
            if isinstance(other, Box) and not other.is_dagger else None
        level = rule and getattr(type(self).dom, rule.name, None)
        if isinstance(level, Rule) and not issubclass(self.cod, level.level):
            raise TypeError(messages.NO_LEVEL.format(
                factory_name(level.level), factory_name(self.cod), other))
        if isinstance(level, Rule) and issubclass(self.cod, level.level):
            return level.bind(self.cod)(**{
                key: self(value) if isinstance(value, Ob)
                else tuple(map(self, value)) if isinstance(value, tuple)
                and value and all(isinstance(x, Ob) for x in value)
                else value for key, value in other.premises.items()})
        if isinstance(other, Box):
            return self.image(other)
        if not issubclass(self.dom, Arrow):
            if issubclass(self.dom, Functor):
                return self.ob_map[other] if isinstance(other, type)\
                    else self.ar_map[other]
            if isinstance(other, self.dom):
                return self.ar_map[other]
            if isinstance(other, get_origin(self.dom.ob)):
                return self.ob_map[other]
        assert_isinstance(other, self.dom.ar)
        result = self.cod.id(self(other.dom))
        for box in other.inside:
            result = result >> self(box)
        return result

    def __getitem__(self, arrow: Arrow) -> FunctorBox:
        """
        The :class:`FunctorBox` ``F[f]`` of this functor around an arrow, a
        box of the codomain category.

        Parameters:
            arrow : The arrow inside the box.

        >>> X = Ob("X")
        >>> F = Functor({X: X}, {})
        >>> assert F[Arrow.id(X)].unfold() == Arrow.id(X)
        """
        return self.cod.FunctorBox(self, arrow)

    def image(self, box: Box) -> Arrow:
        """
        The image of a box by :attr:`ar_map`, cast to the codomain with the
        image of its boundary when it is not an arrow of it, whatever
        structure the box has, e.g. a generator, see :meth:`__call__`.

        Example
        -------
        >>> X, Y = map(Ob, "XY")
        >>> f, g = Box("f", X, X), Box("g", Y, Y)
        >>> F = Functor({X: Y}, {f: g >> g})
        >>> assert F.image(f) == g >> g == F(f)
        """
        if isinstance(self.ar_map.mapping, Mapping)\
                and box not in self.ar_map.mapping:
            return self.default(box)
        result = self.ar_map[box]
        if isinstance(result, AlphaEquivalence):
            return (result if box.dom else result.nested()).eval()
        return result if isinstance(result, self.cod)\
            else self.cod(result, self(box.dom), self(box.cod))

    def default(self, generator: Ob | Box):
        """
        The image of a generator missing from the dictionary of a functor:
        the box of the codomain with the same name and data and the image of
        its boundary, or the object of the same name, so that
        :code:`ob_map` and :code:`ar_map` only override it. A codomain with
        no box, e.g. :class:`~discopy.matrix.Matrix`, or whose objects have
        no name, e.g.
        :class:`~discopy.monoidal.Dim`, has none: the generator is missing.

        Raises:
            KeyError : When the codomain has no generator to send it to.

        Example
        -------
        >>> X, Y = map(Ob, "XY")
        >>> f = Box("f", X, X, data=42)
        >>> F = Functor({X: Y}, {})
        >>> assert F(f) == F.default(f) == Box("f", Y, Y, data=42)
        >>> assert F(Ob("Z")) == Ob("Z")
        >>> from discopy.matrix import Matrix
        >>> Functor({X: 1}, {}, cod=Matrix)(f)
        Traceback (most recent call last):
        ...
        KeyError: cat.Box('f', cat.Ob('X'), cat.Ob('X'), data=42)
        """
        if isinstance(generator, FunctorBox):
            raise KeyError(generator)
        if isinstance(generator, Box):
            box = getattr(self.cod, "Box", None)
            if not isinstance(box, type) or not issubclass(box, Box):
                raise KeyError(generator)
            return box(generator.name, self(generator.dom),
                       self(generator.cod), data=generator.data)
        if not isinstance(self.cod.ob, type)\
                or not issubclass(self.cod.ob, Ob)\
                or "Atom" in dir(self.cod.ob):
            raise KeyError(generator)
        return self.cod.ob(generator.name)


Arrow.Atom = Box


@category
class Transformation(Category[Functor, "Transformation"]):
    """
    A (not necessarily natural) transformation between two parallel functors.

    Parameters:
        components :
            A mapping from objects ``x`` in the domain category to arrows
            ``components[x] : dom(x) -> cod(x)`` in the codomain category,
            or :func:`~discopy.utils.identity` for the identity, see
            :meth:`id`.
        dom : The domain functor.
        cod : The codomain functor.

    Example
    -------
    >>> X, Y = map(Ob, "XY")
    >>> f = Box("f", X, Y)
    >>> F, G = Functor.id(), Functor({X: Y, Y: X}, {})
    >>> alpha = Transformation({X: f, Y: f[::-1]}, F, G)
    >>> assert alpha(X) == f and alpha(Y) == f[::-1]
    >>> beta = Transformation.id(G)
    >>> assert (alpha >> beta)(X) == alpha(X) >> beta(X)
    """
    ob = Functor

    def __init__(
            self, components: Mapping[Ob, Arrow] | Callable[[Ob], Arrow],
            dom: Functor, cod: Functor):
        assert_isinstance(dom, Functor)
        assert_isinstance(cod, Functor)
        if dom.dom != cod.dom or dom.cod != cod.cod:
            raise utils.AxiomError(
                "Transformation.dom and Transformation.cod must "
                "have the same domain and codomain.")
        self.dom, self.cod = dom, cod
        self.components: MappingOrCallable[Ob, Arrow] = MappingOrCallable(
            components)

    def __call__(self, x: Ob) -> Arrow:
        """
        The component of the transformation at a given object ``x``,
        i.e. the arrow from ``dom(x)`` to ``cod(x)`` -- from ``F(x)`` to
        ``G(x)`` for the functors ``F = self.dom`` and ``G = self.cod``.

        Parameters:
            x : The object at which to take the component.

        Example
        -------
        >>> X, Y = map(Ob, "XY")
        >>> f = Box("f", X, Y)
        >>> F, G = Functor.id(), Functor({X: Y, Y: X}, {})
        >>> alpha = Transformation({X: f, Y: f[::-1]}, F, G)
        >>> alpha(X)
        cat.Box('f', cat.Ob('X'), cat.Ob('Y'))
        >>> assert alpha(X).dom == F(X) and alpha(X).cod == G(X)
        """
        component = self.dom.cod.id(self.dom(x))\
            if self.components.mapping is identity else self.components[x]
        if component.dom != self.dom(x) or component.cod != self.cod(x):
            raise utils.AxiomError(
                f"The component at {x} must be an arrow "
                f"from {self.dom(x)} to {self.cod(x)}.")
        return component

    @classmethod
    def id(cls, dom: Functor) -> Transformation:
        """
        The identity transformation on a given functor ``dom``, i.e. the
        transformation whose component at each object ``x`` is the
        identity arrow on ``dom(x)``, with the shared
        :func:`~discopy.utils.identity` as its components. A component is read
        by calling the transformation, as ``alpha(x)``: ``components[x]`` is
        what was given, i.e. ``x`` itself for the identity.

        Parameters:
            dom : The functor on which to take the identity transformation.

        Example
        -------
        >>> X, Y = map(Ob, "XY")
        >>> F = Functor({X: Y, Y: X}, {})
        >>> alpha = Transformation.id(F)
        >>> alpha(X)
        cat.Arrow.id(cat.Ob('Y'))
        >>> assert alpha(X) == F.cod.id(F(X)) and alpha.components[X] == X
        >>> assert Transformation.id(F) == Transformation.id(F)
        """
        return cls(identity, dom, dom)

    @unbiased
    def then(self, other: Transformation) -> Transformation:
        """
        The vertical composition of a transformation with another.

        Parameters:
            other : The other transformation with which to compose.

        Note
        ----
        An identity transformation, see :meth:`id`, is dropped on either side
        so that composition is unital, and components given by a dictionary
        compose into a dictionary over the same objects, so that composition
        is associative. Otherwise transformations given by functions compare
        as functions, e.g. their composition is associative only in action.

        Example
        -------
        >>> X, Y = map(Ob, "XY")
        >>> f = Box("f", X, Y)
        >>> F, G = Functor.id(), Functor({X: Y, Y: X}, {})
        >>> alpha = Transformation({X: f, Y: f[::-1]}, F, G)
        >>> beta = Transformation({X: f[::-1], Y: f}, G, F)
        >>> assert (alpha >> beta).components == {
        ...     X: f >> f[::-1], Y: f[::-1] >> f}
        >>> idF, idG = Transformation.id(F), Transformation.id(G)
        >>> assert idF >> alpha == alpha == alpha >> idG
        >>> assert (alpha >> beta) >> alpha == alpha >> (beta >> alpha)
        """
        assert_isinstance(other, Transformation)
        if self.cod != other.dom:
            raise utils.AxiomError(messages.NOT_COMPOSABLE.format(
                self, other, self.cod, other.dom))
        if self.components.mapping is identity and self == self.id(self.dom):
            return other
        if other.components.mapping is identity\
                and other == other.id(other.dom):
            return self
        mapping = self.components.mapping
        components = {x: self(x) >> other(x) for x in mapping}\
            if isinstance(mapping, Mapping) else lambda x: self(x) >> other(x)
        return type(self)(components, self.dom, other.cod)

    def __eq__(self, other):
        return isinstance(other, Transformation) and (
            self.components, self.dom, self.cod) == (
                other.components, other.dom, other.cod)

    def __repr__(self):
        return factory_name(type(self)) + (
            f"(components={self.components}, "
            f"dom={self.dom!r}, cod={self.cod!r})")


@Arrow.factory
class FunctorBox(Box):
    """
    A functor box ``F[f]``, the box with an arrow ``f`` inside it labelled by
    a functor ``F``, from ``F(f.dom)`` to ``F(f.cod)``: the syntax of applying
    ``F`` to ``f`` without applying it, which :meth:`unfold` does, see
    :cite:t:`Mellies06`. The arrow inside may live in another category than
    the box, the codomain of ``F``. An equation compares its terms unfolded,
    see :class:`~discopy.rewrite.Inequation`, so the image of an arrow under
    a functor is a true equation ``F[f] = F(f)``.

    A functor ``G`` sends a functor box where its ``ar_map`` sends it, which
    decides what happens to the arrow inside: there is no default, as ``G``
    need not apply to the category inside.

    Parameters:
        functor : The functor ``F``.
        arg : The arrow ``f`` inside the box.
        name : The name of the functor, drawn on the box, ``"F"`` by
            default.
        is_dagger : Whether the box is reversed.

    Example
    -------
    >>> X, Y = Ob("X"), Ob("Y")
    >>> f = Box("f", X, Y)
    >>> F = Functor({X: Y, Y: X}, {f: f[::-1]})
    >>> box = F[f]
    >>> print(box, "|", box.dom, "->", box.cod, "|", box.unfold())
    F[f] | Y -> X | f[::-1]
    >>> assert Equation(box, F(f)) and not Equation(box, Box("g", Y, X))

    The image can itself contain a functor box:

    >>> H = Functor({X: Y, Y: X}, {f: box})
    >>> assert Equation(H[f], f[::-1]) and H[f].dagger().unfold() == f

    A functor sends it where its ``ar_map`` does, and nowhere by default:

    >>> G = Functor({X: X, Y: Y}, {box: f[::-1]})
    >>> assert G(box) == f[::-1]
    >>> try:
    ...     Functor({X: X, Y: Y}, {})(box)
    ... except KeyError:
    ...     print("no default")
    no default
    """
    serialised_attrs = ("functor", "arg", "*", "name", "is_dagger")
    functor: Functor
    """ The functor ``F`` of the box. """

    def __new__(cls, *_, **__):
        return object.__new__(cls)

    def __init__(self, functor: Functor, arg: Arrow, *, name="F",
                 is_dagger=False):
        dom, cod = functor(arg.dom), functor(arg.cod)
        dom, cod = (cod, dom) if is_dagger else (dom, cod)
        self.functor = functor
        vars(self)["drawing_name"] = name
        super().__init__(name, dom, cod, is_dagger=is_dagger, args=(arg, ))

    def unfold(self) -> Arrow:
        """ The unfolded image of the unfolded arg, reversed if the box is. """
        image = self.functor(self.arg.unfold()).unfold()
        return image.dagger() if self.is_dagger else image

    def rebuild(self, **changes) -> FunctorBox:
        """ The box with some fields changed, its one arg as ``arg``. """
        if "args" in changes:
            changes["arg"], = changes.pop("args")
        for attr in ("dom", "cod", "data", "method"):
            changes.pop(attr, None)
        return super().rebuild(**changes)

    def dagger(self) -> FunctorBox:
        return self.rebuild(is_dagger=not self.is_dagger)

    def __eq__(self, other):
        """
        Two functor boxes are equal when their functors are and so are their
        name, boundary and arg.

        >>> X, f = Ob("X"), Box("f", Ob("X"), Ob("X"))
        >>> F, G = Functor({X: X}, {f: f}), Functor({X: X}, {f: f[::-1]})
        >>> assert F[f] == F[f] and F[f] != G[f]
        """
        return super().__eq__(other) and (
            not isinstance(other, FunctorBox) or self.functor == other.functor)

    def __hash__(self):
        """
        The hash of the name, boundary and arg, as a functor need not be
        hashable.

        >>> X = Ob("X")
        >>> F = Functor({X: X}, {})
        >>> assert hash(F[Arrow.id(X)]) == hash(F[Arrow.id(X)])
        """
        return hash((self.name, self.dom, self.cod, self.arg, self.is_dagger))

    def __str__(self):
        return f"{self.name}[{self.arg}]" + (
            "[::-1]" if self.is_dagger else "")


Ob.Equation = AbstractEquation
Id = Arrow.id


class Renamed[category](TestableGeneric, tuple):
    """
    Alpha-equivalent terms of the ``category``: one shape generated under two
    or more namings of its bound variables, see :meth:`TermBase.generate`.

    Example
    -------
    >>> from hypothesis import find
    >>> terms = find(
    ...     Renamed[TermBase].strategy(), lambda terms: len(terms) == 3)
    >>> assert terms[0].alpha_eq(*terms[1:])
    """
    @classmethod
    def checked_params(cls) -> tuple:
        """ None, a sort of premises being drawn over a category. """
        return ()

    @classmethod
    def strategy(cls, **params) -> "st.SearchStrategy[Renamed]":
        """
        Generate a shape and at least two namings of it.

        Parameters:
            params : Passed to :meth:`TermBase.shapes`.
        """
        from hypothesis import strategies as st

        C = cls.category
        return st.builds(
            lambda shape, namings: cls(
                C.generate(*shape, letters) for letters in namings),
            C.shapes(**params),
            st.lists(C.namings(), min_size=2, max_size=3))


class Canonical[category](TestableGeneric, tuple):
    """
    Two terms of the ``category`` followed by their canonical forms: two
    shapes of one type, the second the first's or another, each generated
    under its own naming and then under the one naming ``"x"``, which names
    every bound variable by its level, so that the two terms are
    alpha-equivalent exactly when their canonical forms are equal. Where
    :class:`Renamed` draws terms alpha-equivalent by construction, this
    decides the alpha-equivalence of any pair, see
    :meth:`AlphaEquivalence.alpha_completeness`.

    Example
    -------
    >>> from hypothesis import find
    >>> first, second, *canonical = find(
    ...     Canonical[TermBase].strategy(),
    ...     lambda terms: terms[0] != terms[1] and terms[2] == terms[3])
    >>> assert first.alpha_eq(second)
    """
    @classmethod
    def checked_params(cls) -> tuple:
        """ None, a sort of premises being drawn over a category. """
        return ()

    @classmethod
    def build(cls, shape: tuple, others: list[int] | None,
              namings: tuple[Sequence[str], Sequence[str]]) -> "Canonical":
        """
        The terms of a shape and of another, the same when ``others`` is
        ``None``, under their namings and then under the canonical one.
        """
        cod, choices, types = shape
        shapes = (choices, choices if others is None else others)
        return cls(
            cls.category.generate(cod, each, types, letters)
            for each, letters in zip(2 * shapes, (*namings, "x", "x")))

    @classmethod
    def strategy(cls, **params) -> "st.SearchStrategy[Canonical]":
        """
        Generate a shape, its choices again or others, and two namings.

        Parameters:
            params : Passed to :meth:`TermBase.shapes`.
        """
        from hypothesis import strategies as st

        C = cls.category
        return st.builds(
            cls.build, C.shapes(**params),
            st.none() | C.choices(),
            st.tuples(C.namings(), C.namings()))


class AlphaEquivalence(Equivalence):
    """
    Terms with bound variables, an :class:`~discopy.testable.Equivalence` up
    to their names, see :meth:`alpha_eq`: the terms of the kappa calculus,
    see :class:`TermBase`, and those of the lambda calculus, see
    :class:`closed.monoidal.TermBase <discopy.closed.monoidal.TermBase>`.

    """
    def alpha_eq(self, *others: Term) -> bool:
        """
        Whether the terms are all alpha-equivalent to this one, i.e. equal up
        to the names of their bound variables, in one pass over the terms.

        Free variables are compared by name and bound ones by the depth of
        the binder they refer to, see :meth:`alpha_eq_under`.
        Alpha-equivalent terms evaluate to the same diagram, the converse
        does not hold.

        Example
        -------
        >>> X, Y = map(Ob, "XY")
        >>> f = Constant(Box("f", X, Y))
        >>> a, b = Variable("a", X), Variable("b", X)
        >>> assert X(lambda a: f(a)).alpha_eq(
        ...     X(lambda b: f(b)), X(lambda c: f(c)))
        >>> assert f(a).eval() == f(b).eval() and not f(a).alpha_eq(f(b))
        >>> assert not X(lambda a: a).alpha_eq(Y(lambda a: a))
        """
        scopes = [{} for _ in (self, *others)]
        return self.alpha_eq_under(scopes, list(others))

    def alike(self, others: Sequence) -> bool:
        """
        Whether terms are built by the term former of this one, at
        whichever level of the hierarchy: the class of each is that of this
        one, a subclass of it or one it subclasses.
        """
        return all(isinstance(other, type(self))
                   or isinstance(self, type(other)) for other in others)

    def alpha_eq_under(  # pylint: disable=unused-argument  # a constant
            self, scopes: list[dict[Variable, int]], others: list[Term],
            depth: int = 0) -> bool:
        """
        Whether the terms, this one and the ``others``, are alpha-equivalent
        under a scope for each of them, mapping each variable bound above it
        to the depth of its binder, i.e. its de Bruijn level, the same in
        every term: the terms are alpha-equivalent when they are equal with
        their bound variables read as levels, which is checked without
        building anything. A :class:`Variable` compares its levels, itself
        when its scope says nothing of it; a term that binds nothing and
        refers to no binder, i.e. a :class:`Constant`, is alpha-equivalent
        to its equals, reading neither ``scopes`` nor ``depth``; every
        other term former recurses into its subterms, with the arguments
        spelt out rather than unpacked, so that the recursion runs in
        Python frames, as deep as the recursion limit allows, rather than
        through C.

        Entering a binder extends every scope in place with the variable it
        binds at the current ``depth`` and leaving it restores them, so that
        comparing the terms is one pass over them, linear in their size, and
        the scopes read the same after the call.

        Example
        -------
        >>> X = Ob("X")
        >>> a, b = Variable("a", X), Variable("b", X)
        >>> c, d = Constant(Box("c", X, X)), Constant(Box("d", X, X))
        >>> assert a.alpha_eq_under([{a: 0}, {b: 0}], [b])
        >>> assert not a.alpha_eq_under([{a: 0}, {b: 1}], [b])
        >>> assert not a.alpha_eq_under([{a: 0}, {}], [b])
        >>> assert c.alpha_eq_under([{a: 0}, {}], [c])
        >>> assert not c.alpha_eq_under([{}, {}], [d])
        """
        return all(other == self for other in others)

    @staticmethod
    def alpha_eq_bound(scopes, bodies, variables, depth=0) -> bool:
        """
        Whether bodies are alpha-equivalent under their scopes extended with
        the variables each one binds, read as the levels from ``depth`` on,
        the scopes being restored on the way out.

        Parameters:
            scopes : The scope of each body.
            bodies : The bodies, one per scope.
            variables : The variables each body binds, in order.
            depth : The level of the first variable bound.

        Example
        -------
        >>> X, Y = map(Ob, "XY")
        >>> f, v, w = Constant(Box("f", X, Y)), Variable("v", X), \\
        ...     Variable("w", X)
        >>> scopes = [{v: 0}, {}]
        >>> assert TermBase.alpha_eq_bound(scopes, [f(v), f(w)], [[v], [w]])
        >>> assert scopes == [{v: 0}, {}]
        """
        shadowed = [{x: scope[x] for x in bound if x in scope}
                    for scope, bound in zip(scopes, variables)]
        for scope, bound in zip(scopes, variables):
            scope.update({x: depth + i for i, x in enumerate(bound)})
        result = bodies[0].alpha_eq_under(
            scopes, list(bodies[1:]), depth + len(variables[0]))
        for scope, bound, levels in zip(scopes, variables, shadowed):
            for x in bound:
                del scope[x]
            scope.update(levels)
        return result

    @classmethod
    def choices(cls) -> st.SearchStrategy[list[int]]:
        """ Generate the choices of :meth:`generate`, one per node. """
        from hypothesis import strategies as st

        return st.lists(st.integers(min_value=0, max_value=11), max_size=12)

    @classmethod
    def generate(cls, cod, choices: Sequence[int], types: Sequence,
                 letters: Sequence[str]):
        """
        Build a term of codomain ``cod`` from a sequence of ``choices``,
        with variables of the given ``types`` and the bound ones named by
        the ``letters``, see :meth:`TermBase.generate`.
        """
        # pylint: disable=unused-argument  # each calculus builds its own
        raise NotImplementedError

    @classmethod
    def shapes(cls, *, types=None, cod=None) -> st.SearchStrategy[tuple]:
        """
        Generate the arguments of :meth:`generate` but its letters: a
        codomain, the choices and the types of the variables, so that one
        shape under several namings gives :class:`Renamed` terms.
        """
        # pylint: disable=unused-argument  # each calculus draws its own
        raise NotImplementedError

    @classmethod
    def namings(cls) -> st.SearchStrategy[list[str]]:
        """ Generate the letters naming the bound variables, one per level. """
        from hypothesis import strategies as st

        return st.lists(st.sampled_from("xyz"), min_size=1, max_size=3)

    @classmethod
    def strategy(cls, **params) -> st.SearchStrategy[Term]:
        """
        Generate terms, one :meth:`generate` call per shape and naming.

        Parameters:
            params : Passed to :meth:`shapes`.
        """
        from hypothesis import strategies as st

        return st.builds(
            lambda shape, letters: cls.generate(
                shape[0], shape[1], shape[2], letters),
            cls.shapes(**params), cls.namings())

    @classmethod
    def related(cls, **params) -> st.SearchStrategy[tuple]:
        """
        Generate a term, its canonical form and a second term of the same
        type, the first again under another naming or another shape, see
        :class:`Canonical`: the first two alpha-equivalent by construction,
        the third alpha-equivalent to them or not.

        Parameters:
            params : Passed to :meth:`shapes`.
        """
        from hypothesis import strategies as st

        return st.builds(
            lambda terms: (terms[0], terms[2], terms[1]),
            Canonical[cls].strategy(**params))  # ty: ignore[invalid-type-form]

    @axiom
    def alpha_renaming(cls, terms: Renamed[Self]) -> AbstractEquation:
        """ A term is alpha-equivalent to its renamings, however many. """
        return cls.Equation(*terms)

    @axiom
    def alpha_soundness(cls, terms: Renamed[Self]) -> AbstractEquation:
        """ Alpha-equivalent terms evaluate to the same diagram. """
        return AbstractEquation(*(term.eval() for term in terms))

    @axiom
    def alpha_completeness(cls, terms: Canonical[Self]) -> AbstractEquation:
        """
        Alpha-equivalence is decided by the canonical naming of the bound
        variables: two terms are alpha-equivalent exactly when their
        canonical forms are equal, see :class:`Canonical`. The other laws
        hold of a relation that says yes too often; this one fails when
        terms that are not alpha-equivalent are.
        """
        first, second, *canonical = terms
        return AbstractEquation(
            first.alpha_eq(second), canonical[0] == canonical[1])


class TermBase(Sortable, Serialisable, AlphaEquivalence):
    # pylint: disable=too-many-public-methods  # its laws are methods
    """
    A term of the kappa calculus of :cite:t:`Hasegawa95`, the first-order
    half of the lambda calculus: a term denotes an arrow rather than an
    element of a function type, so it needs no exponential. In a category
    it needs no tensor either: a term has one input, either its free
    variable :math:`x : a \\vdash e : b` or its stack
    :math:`\\vdash e : a \\to b`, the input still to be applied.

    - a :class:`Variable` :math:`x : a \\vdash x : a` is an identity
    - a :class:`Constant` :math:`\\vdash f : a \\to b` is a box
    - an :class:`Application` :math:`e(c)` is :math:`c` then :math:`e`
    - a :class:`Kappa` :math:`\\kappa x. e` moves the variable to the stack:
      it is the identity on arrows

    A term of a category is a variable under a sequence of boxes, so that
    its terms are its arrows, see :meth:`normal_form_completeness`: a
    statement ``let x = c in e`` is a term of a monoidal category and up,
    see :class:`~discopy.monoidal.Let`.

    The modules up the hierarchy subclass these terms and relax what a
    context is, e.g. a :class:`~discopy.monoidal.TermBase` has a list of
    variables, each used once and in order, around a stack of many inputs.

    Attributes:
        freevars (list[Variable]): The context, one variable or none.
        stack (Ob | None): The input still to be applied, if any.
        offset (int | None): The number of free variables left of the
            stack, ``None`` when the term has no stack.
        cod (Ob): The codomain.

    Example
    -------
    >>> X, Y, Z = map(Ob, "XYZ")
    >>> f, g = Box("f", X, Y), Box("g", Y, Z)
    >>> term = (f >> g).to_term()
    >>> print(term)
    X(lambda x0: g(f(x0)))
    >>> assert term.eval() == f >> g
    """
    freevars: list["Variable"]
    stack: Any
    offset: int | None
    cod: Any
    serialised_attrs: ClassVar[tuple[str, ...]]
    Variable: ClassVar[type[Variable]]
    Constant: ClassVar[type[Constant]]
    Application: ClassVar[type[Application]]
    Kappa: ClassVar[type[Kappa]]
    arrow: ClassVar[type] = Arrow
    functor = classproperty(lambda cls: cls.arrow.Functor.id(cls.arrow))
    ar = classproperty(lambda cls: next(
        level for level in cls.__mro__ if "arrow" in vars(level)))
    Tuple: ClassVar[Any] = None

    strategy = classmethod(AlphaEquivalence.strategy.__func__)

    @property
    def parts(self) -> tuple:
        """ What the term is built from, in the order of its arguments. """
        return tuple(getattr(self, attr) for attr in self.serialised_attrs)

    def setoid(self):
        """
        Terms are equal when they are built alike from equal parts, at
        whichever level of the hierarchy: the level of a term is that of
        the boxes of its constants, and a type applied to a Python function
        is a kappa of the module of the type, see :meth:`Ob.__call__`.
        """
        return (type(self).__name__, ) + self.parts

    def __eq__(self, other):
        return isinstance(other, TermBase) and self.setoid() == other.setoid()

    def __hash__(self):
        return hash(self.setoid())

    def __repr__(self):
        return factory_name(type(self))\
            + f"({', '.join(map(repr, self.parts))})"

    def to_tree(self) -> dict:
        """ The tree of a term: its factory and the trees of its parts. """
        return {"factory": factory_name(type(self)), **{
            attr: [x.to_tree() for x in part] if isinstance(part, tuple)
            else part.to_tree() if hasattr(part, "to_tree") else part
            for attr, part in zip(self.serialised_attrs, self.parts)}}

    @classmethod
    def from_tree(cls, tree: dict) -> Self:
        """ The term of a tree, see :meth:`to_tree`. """
        return cls(*(
            tuple(map(from_tree, part)) if isinstance(part, list)
            else from_tree(part) if isinstance(part, dict) else part
            for part in (tree[attr] for attr in cls.serialised_attrs)))

    @staticmethod
    def wires(typ) -> list:
        """ The types of one wire a type is made of: itself, if any. """
        return [typ] if typ else []

    def types(self, variables: Sequence["Variable"]):
        """ The type of some variables: that of the one of a category. """
        variable, = variables
        return variable.cod

    @property
    def dom(self):
        """ The domain: the stack, or else the type of the variable. """
        return self.stack or self.types(self.freevars)

    @property
    def constants(self) -> list["Constant"]:
        """ The constants of the term, in order of occurrence. """
        return []

    @property
    def category(self) -> type[Arrow]:
        """
        The category of the boxes of the term, where it evaluates by
        default: that of its module when it has no constant.

        >>> from discopy import monoidal
        >>> f = monoidal.Box("f", monoidal.Ty("X"), monoidal.Ty("Y"))
        >>> assert Constant(f).category is monoidal.Diagram
        """
        return next((
            constant.box.ar for constant in self.constants), self.functor.cod)

    @abstractmethod
    def eval(self, functor=None):
        """
        The image of the term under a functor, the identity of its
        :attr:`category` by default, i.e. its arrow from :attr:`dom` to
        :attr:`cod`: a variable is an identity, a constant its box, an
        application composes its argument then its function, and a kappa
        does nothing.

        Parameters:
            functor : The functor to evaluate the types and the boxes.

        Example
        -------
        >>> X, Y = map(Ob, "XY")
        >>> f, g = Box("f", X, Y), Box("g", Y, X)
        >>> term = X(lambda a: Constant(g)(Constant(f)(a)))
        >>> assert term.eval() == f >> g
        >>> F = Functor({X: Y, Y: X}, {f: g, g: f})
        >>> assert term.eval(F) == g >> f
        """

    @classmethod
    def from_python(cls, body: TermBase | tuple) -> TermBase:
        """
        The term a Python function returns, which is itself, or the
        :class:`~discopy.feedback.monoidal.Tuple` of a tuple of terms side by
        side, from :mod:`~discopy.feedback` up.

        >>> X = Ob("X")
        >>> X(lambda a: (a, a))
        Traceback (most recent call last):
            ...
        TypeError: Expected a term, got a tuple: terms are side by side \
only from feedback up.
        """
        if not isinstance(body, tuple):
            return body
        if cls.Tuple is None:
            raise TypeError(messages.NO_TUPLE)
        return cls.Tuple.of(*body)

    def identity(self, functor):
        """ The identity functor of the :attr:`category` by default. """
        return functor or self.category.Functor.id(self.category)

    def draw(self, **params):
        """ Draw the diagram of the term, see :meth:`eval`. """
        return self.eval().draw(**params)

    def nested(self) -> Self:
        """
        The term as it is inside another one: itself below ``closed``, see
        :meth:`~discopy.closed.monoidal.TermBase.nested`. A functor that
        sends a box to a term evaluates the term as it is there when the box
        has no input, and as it is otherwise.

        >>> X = Ob("X")
        >>> f, g = Box("f", X, X), Box("g", X, X)
        >>> term = X(lambda a: Constant(g)(Constant(g)(a)))
        >>> assert term.nested() is term
        >>> F, G = Functor({X: X}, {f: term}), Functor({X: X}, {g: f})
        >>> assert F(f) == g >> g and (F >> G)(f) == f >> f
        """
        return self

    def __call__(self, *arguments: TermBase) -> TermBase:
        """ The term applied to each of the arguments in turn. """
        return reduce(
            lambda func, arg: utils.highest(
                func.Application, arg.Application)(func, arg),
            arguments, self)

    def substitute(
            self, substitution: dict["Variable", TermBase]) -> TermBase:
        """
        The term with terms of no stack substituted for free variables,
        each in place and renaming the bound variables it would capture.

        Parameters:
            substitution : The term to substitute for each variable.

        Example
        -------
        >>> X = Ob("X")
        >>> f, a, b = Constant(Box("f", X, X)), Variable("a", X), \\
        ...     Variable("b", X)
        >>> assert f(a).substitute({a: f(b)}) == f(f(b))
        """
        # pylint: disable=unused-argument  # a constant has no variable
        return self

    def count(self, variable: "Variable") -> int:
        """
        The number of free occurrences of a variable: at most one in a
        linear term, any number where variables are copied and discarded,
        see :class:`~discopy.copydiscard.TermBase`.

        Example
        -------
        >>> X = Ob("X")
        >>> f, a = Constant(Box("f", X, X)), Variable("a", X)
        >>> assert f(a).count(a) == 1 and X(lambda a: f(a)).count(a) == 0
        """
        # pylint: disable=unused-argument  # a constant has no variable
        return 0

    def scan_constants(self, *parts: TermBase) -> None:
        """
        Raise unless the constants of the parts a term is built from are
        boxes of the category of its level, see :attr:`functor`, where it
        evaluates: e.g. a symmetric kappa binds its variables in any order,
        which a monoidal box has no permutation for. A part of this level
        or of one above it was scanned when it was built.

        Example
        -------
        >>> from discopy import monoidal, symmetric
        >>> X = monoidal.Ty("X")
        >>> f = monoidal.Constant(monoidal.Box("f", X, X))
        >>> f(symmetric.Variable("a", symmetric.Ty("X")))
        Traceback (most recent call last):
            ...
        TypeError: Expected symmetric.Diagram, got monoidal.Box instead.
        """
        C = self.functor.cod
        for part in parts:
            if issubclass(part.functor.cod, C):
                continue
            for constant in part.constants:
                assert_isinstance(constant.box, C)

    @property
    def context(self) -> tuple:
        """
        What a term is evaluated on: its free variables left of the stack,
        the stack and those right of it, all of them left when the term
        has no place for a stack, see :attr:`offset`.
        """
        offset = len(self.freevars) if self.offset is None else self.offset
        return self.freevars[:offset], self.stack, self.freevars[offset:]

    @classmethod
    def bind(cls, variables: Sequence["Variable"], body: TermBase,
             offset: int = 0) -> TermBase:
        """
        The kappa of some variables in a body, at the ``offset`` only when
        nothing else says where it stands, see :meth:`Kappa.place`.

        Example
        -------
        >>> X = Ob("X")
        >>> a = Variable("a", X)
        >>> assert TermBase.bind([a], a) == X(lambda a: a)
        """
        factory, variables = cls.Kappa, tuple(variables)
        if factory.place(variables, body) is not None:
            return factory(variables, body)
        rest = set(body.freevars).difference(variables)
        return factory(variables, body, min(offset, len(rest)))

    def normal_form(self) -> TermBase:
        """
        The beta normal form of the term: the term itself in a category,
        whose terms have no statement, every statement inlined where it can
        be from :mod:`~discopy.monoidal` up, see
        :meth:`~discopy.monoidal.Let.normal_form`.

        Example
        -------
        >>> X = Ob("X")
        >>> f, a = Constant(Box("f", X, X)), Variable("a", X)
        >>> assert f(f(a)).normal_form() == f(f(a))
        """
        return self

    def canonical_form(self) -> TermBase:
        """
        The form a term reads back as from its diagram, see :meth:`reading`:
        the term itself in a category, whose terms have no statement, every
        tree of statements inlined and the others nested on the right from
        :mod:`~discopy.monoidal` up, see
        :meth:`~discopy.monoidal.Let.canonical_form`. It never reduces a
        lambda, so that it terminates where :meth:`normal_form` need not.

        Example
        -------
        >>> X = Ob("X")
        >>> f, a = Constant(Box("f", X, X)), Variable("a", X)
        >>> assert f(f(a)).canonical_form() == f(f(a))
        """
        return self

    def closure(self) -> TermBase:
        """
        The eta expansion of a term, see :meth:`expand`, with its free
        variables bound too: the term its diagram reads back as, up to
        :meth:`canonical_form`, see :meth:`reading`.

        Example
        -------
        >>> X = Ob("X")
        >>> f, a = Constant(Box("f", X, X)), Variable("a", X)
        >>> print(f(a).closure())
        X(lambda a: f(a))
        >>> print(f.closure())
        X(lambda x: f(x))
        """
        long = self.expand()
        body, inputs = (long.body, long.variables)\
            if isinstance(long, Kappa) else (long, ())
        offset = len(long.freevars) if long.offset is None else long.offset
        variables = (*long.freevars[:offset], *inputs,
                     *long.freevars[offset:])
        return self.bind(variables, body) if variables else body

    def expand(self) -> TermBase:
        """
        The eta expansion of a term: its application to a fresh variable
        for each input of its stack, under their kappa, and itself when it
        has no stack, see :meth:`eta`.

        Example
        -------
        >>> X = Ob("X")
        >>> f = Constant(Box("f", X, X))
        >>> assert f.expand() == X(lambda x: f(x))
        """
        variables: list["Variable"] = []
        for typ in self.wires(self.stack):
            variables.append(self.Variable.fresh(
                "x", typ, self, *variables))
        return self.Kappa(
            tuple(variables), self(*variables), self.offset)\
            if variables else self

    @classmethod
    def from_diagram(cls, diagram: Arrow) -> TermBase:
        """
        The term of an arrow, see :meth:`Arrow.to_term`.

        Parameters:
            diagram : The arrow to read.
        """
        variable = cls.Variable(
            diagram.dom.variable or "x0", diagram.dom)
        body = reduce(
            lambda term, box: cls.Constant(box)(term),
            diagram.inside, variable)
        return cls.Kappa((variable, ), body)

    @classmethod
    def generate(cls, cod: Ob, choices: Sequence[int], types: Sequence[Ob],
                 letters: Sequence[str | None]) -> TermBase:
        """
        Build a term of codomain ``cod`` from a sequence of ``choices``, one
        per node and leaves once it runs out: a variable, free and named
        ``v0`` or bound by a kappa, under fresh constants ``c0, c1, ...``
        applied in turn. The variable bound is named by the letter of the
        first level, so that one sequence of choices under two namings gives
        alpha-equivalent terms, see :meth:`bound_name`.

        Parameters:
            cod : The codomain of the term.
            choices : The choices, consumed one per node.
            types : The types the variables are drawn from.
            letters : The letters naming the bound variables, see
                :meth:`bound_name`.

        Example
        -------
        >>> X, Y = map(Ob, "XY")
        >>> choices = [0, 0, 1, 0, 1, 0]
        >>> print(TermBase.generate(Y, choices, [X, Y], "ab"))
        X(lambda a0: c0(c1(a0)))
        >>> print(TermBase.generate(Y, [0, 1, 1], [X, Y], "ab"))
        c0(v0)
        >>> print(TermBase.generate(Y, choices, [X, Y], [None]))
        X(lambda x0: c0(c1(x0)))
        """
        left, fresh = iter(choices), count()

        def choose(options):
            return options[next(left, 0) % len(options)]

        def constant(dom, cod):
            return cls.Constant(Box(f"c{next(fresh)}", dom, cod))

        def state(variable, cod):
            if choose(("leaf", "apply")) == "leaf":
                return variable if variable.cod == cod\
                    else constant(variable.cod, cod)(variable)
            typ = choose(types)
            return constant(typ, cod)(state(variable, typ))

        dom = choose(types)
        if choose((True, False)):
            variable = cls.Variable(cls.bound_name(letters, 0), dom)
            return cls.Kappa((variable, ), state(variable, cod))
        return state(cls.Variable("v0", dom), cod)

    @staticmethod
    def bound_name(letters: Sequence[str | None], level: int,
                   shadowed: "Variable | None" = None) -> str:
        """
        The name of the variable bound at a level: its letter and the level,
        or the name of the variable it ``shadowed`` when the letter is
        ``None``, i.e. one the expression of its
        :func:`~discopy.monoidal.let` uses up, which the body cannot see, so
        that the term is alpha-equivalent to the one of any other letter.

        Example
        -------
        >>> x = Variable("x0", Ob("X"))
        >>> assert TermBase.bound_name("ab", 1, x) == "b1"
        >>> assert TermBase.bound_name([None], 1, x) == "x0"
        >>> assert TermBase.bound_name([None], 1) == "x1"
        """
        letter = letters[level % len(letters)]
        if letter is None and shadowed is not None:
            return shadowed.name
        return f"{'x' if letter is None else letter}{level}"

    @classmethod
    def namings(cls) -> st.SearchStrategy[list[str | None]]:
        """
        Generate the letters naming the bound variables, one per level, or
        ``None`` to shadow a variable, see :meth:`bound_name`: as often as
        not, every variable that can shadow one does.
        """
        from hypothesis import strategies as st

        return st.just([None]) | st.lists(
            st.sampled_from(("x", "y", "z", None)), min_size=1, max_size=3)

    @classmethod
    def shapes(cls, *, types=None, cod=None) -> st.SearchStrategy[tuple]:
        """
        Generate the arguments of :meth:`generate` but its letters.
        """
        from hypothesis import strategies as st

        types = Ob.strategy() if types is None else types
        return st.tuples(
            types if cod is None else st.just(cod), cls.choices(),
            st.lists(types, min_size=1, max_size=3))

    @axiom
    def eta(cls, term: Self) -> AbstractEquation:
        """
        Eta expansion on the nose: a term and its :meth:`expand` evaluate
        to the same arrow.
        """
        return AbstractEquation(term.expand().eval(), term.eval())

    @axiom
    def normal_form_soundness(cls, term: Self) -> AbstractEquation:
        """
        Beta reduction is sound: a term and its normal form evaluate to
        the same arrow, on the nose in a category, where nothing commutes.
        """
        return AbstractEquation(term.eval(), term.normal_form().eval())

    @axiom
    def normal_form_idempotence(cls, term: Self) -> AbstractEquation:
        """ A normal form is its own normal form. """
        normal_form = term.normal_form()
        return AbstractEquation(normal_form.normal_form(), normal_form)

    @axiom
    def normal_form_completeness(cls, term: Self) -> AbstractEquation:
        """
        The terms of a category are its arrows, i.e. sequences of boxes:
        the reading of the arrow of a term is the normal form of its
        :meth:`expand` with its variable bound, up to the name of that
        variable, so that two terms are equal up to alpha, beta and eta
        exactly when their arrows are equal.
        """
        return cls.Equation(
            term.eval().to_term(), term.closure().normal_form())

    @axiom
    def reading(cls, term: Self) -> AbstractEquation:
        """
        The diagram of the :meth:`closure` of a term reads back as its
        :meth:`canonical_form` on the nose, the wires of the diagram
        carrying the names of the variables, see :meth:`Ob.named`: reading
        is a section of evaluation, and two terms with the same diagram
        have the same canonical form.
        """
        closure = term.closure()
        return AbstractEquation(
            closure.eval().to_term(), closure.canonical_form())


@TermBase.factory
class Variable(TermBase):
    """
    A variable with a name and a type, an identity arrow.

    Parameters:
        name : The name of the variable.
        cod : The type of the variable.

    Example
    -------
    >>> a = Variable("a", Ob("X"))
    >>> assert a.eval() == Arrow.id(Ob("X")) and a.freevars == [a]
    """
    serialised_attrs = ("name", "cod")

    def __init__(self, name: str, cod: Ob):
        self.name, self.cod, self.stack, self.offset = name, cod, None, None
        self.freevars = [self]

    def __str__(self):
        return self.name

    def atoms(self) -> list:
        """ A variable prints as its bare name, it is its own atom. """
        return [self]

    def eval(self, functor=None):
        functor = self.identity(functor)
        return functor.cod.id(functor(self.cod))

    def substitute(self, substitution):
        return substitution.get(self, self)

    def count(self, variable):
        return int(self == variable)

    def alpha_eq_under(  # pylint: disable=unused-argument  # depth: binders
            self, scopes, others, depth=0):
        """ Variables alike by the level of their binder, by name if free. """
        if not self.alike(others):
            return False
        images = [scope.get(term, term)
                  for scope, term in zip(scopes, (self, *others))]
        return all(image == images[0] for image in images[1:])

    @classmethod
    def fresh(cls, name, cod, *terms):
        """
        A variable of a given type whose name is not free in any of the terms,
        underscores being appended to the name until it is not.

        Parameters:
            name : The name to start from.
            cod : The type of the variable.
            terms : The terms in which the variable must not be free.

        Example
        -------
        >>> X = Ob("X")
        >>> assert Variable.fresh("v", X, Variable("v", X))\\
        ...     == Variable("v_", X)
        """
        names = {
            variable.name for term in terms for variable in term.freevars}
        while name in names:
            name += "_"
        return cls(name, cod)


@TermBase.factory
class Constant(TermBase):
    """
    A box as a term, with its domain as stack. It prints as the name of the
    box, so that a term reads as a program calling its boxes.

    Parameters:
        box : The box.

    Example
    -------
    >>> X, Y = map(Ob, "XY")
    >>> f = Constant(Box("f", X, Y))
    >>> assert f.stack == X and f.cod == Y and not f.freevars
    >>> print(f(Variable("a", X)))
    f(a)
    """
    serialised_attrs = ("box", )

    def __init__(self, box: Box):
        assert_isinstance(box, Box)
        assert_isinstance(box, self.functor.cod)
        self.box, self.freevars = box, []
        self.stack, self.cod = box.dom, box.cod
        self.offset = 0 if box.dom else None

    def __str__(self):
        return self.box.name

    def atoms(self) -> list:
        """ A constant prints as the name of its box, it is its own atom. """
        return [self]

    @property
    def constants(self):
        return [self]

    def eval(self, functor=None):
        return self.identity(functor)(self.box)


@TermBase.factory
class Application(TermBase):
    """
    The application of a term to an argument with no stack, of the type of
    its own stack: the composition of the argument then the term.

    Parameters:
        func : The term that is applied.
        arg : The argument, a term with no stack.

    Example
    -------
    >>> X, Y = map(Ob, "XY")
    >>> f, g = Constant(Box("f", X, Y)), Constant(Box("g", Y, X))
    >>> a = Variable("a", X)
    >>> assert g(f(a)).eval() == f.box >> g.box
    >>> assert g(f(a)).freevars == [a] and g(f(a)).stack is None
    >>> f(f(a))
    Traceback (most recent call last):
        ...
    ValueError: f of stack X does not apply to f(a) of stack None and \
type Y.
    """
    serialised_attrs = ("func", "arg")
    statement: ClassVar[bool] = False

    def __init__(self, func: TermBase, arg: TermBase):
        assert_isinstance(func, TermBase)
        assert_isinstance(arg, TermBase)
        self.scan_constants(func, arg)
        self.outermost(func, arg)
        if arg.stack or func.stack != arg.cod:
            raise ValueError(messages.NOT_APPLICABLE.format(
                func, func.stack, arg, arg.stack, arg.cod))
        self.func, self.arg, self.freevars = func, arg, arg.freevars
        self.stack, self.cod, self.offset = None, func.cod, None

    @property
    def spine(self) -> tuple[TermBase, list[TermBase]]:
        """ The term applied first and its arguments, in order. """
        head, arguments = self.func, [self.arg]
        while isinstance(head, Application):
            head, arguments = head.func, [head.arg] + arguments
        return head, arguments

    def __str__(self):
        head, arguments = self.spine
        return f"{head}({', '.join(map(str, arguments))})"

    def atoms(self) -> list:
        """ The atoms of an application: those of its function and arg. """
        return self.func.atoms() + self.arg.atoms()

    @property
    def constants(self):
        return self.func.constants + self.arg.constants

    def eval(self, functor=None):
        functor = self.identity(functor)
        return self.eval_arg(functor) >> self.func.eval(functor)

    def eval_arg(self, functor):
        """
        The image of the argument under a functor, see :meth:`eval`: the
        outputs of a :class:`~discopy.monoidal.Let` carry the names of its
        variables.

        >>> X = Ob("X")
        >>> f, a = Constant(Box("f", X, X)), Variable("a", X)
        >>> assert f(a).eval_arg(f.identity(None)) == Arrow.id(X)
        """
        return self.arg.eval(functor)

    def substitute(self, substitution):
        return type(self)(self.func.substitute(substitution),
                          self.arg.substitute(substitution))

    def count(self, variable):
        return self.func.count(variable) + self.arg.count(variable)

    def normal_form(self):
        return type(self)(self.func.normal_form(), self.arg.normal_form())

    def outermost(self, func: TermBase, arg: TermBase) -> None:
        """
        Raise unless the function and the argument are not kappas, but for
        the function of a :attr:`statement`: a kappa is the outermost
        abstraction of a term, or the head of a ``let``, see
        :class:`~discopy.monoidal.Let`.

        Example
        -------
        >>> X = Ob("X")
        >>> f, a = Constant(Box("f", X, X)), Variable("a", X)
        >>> X(lambda b: f(b))(a)
        Traceback (most recent call last):
            ...
        ValueError: Expected a kappa outermost or bound by a let, got \
X(lambda b: f(b)): below closed, there is no exponential to type an \
abstraction anywhere else.
        """
        for term in ((arg, ) if self.statement else (func, arg)):
            if isinstance(term, Kappa):
                raise ValueError(messages.NOT_OUTERMOST.format(term))

    def alpha_eq_under(self, scopes, others, depth=0):
        """ Applications with functions and arguments alike. """
        if not self.alike(others):
            return False
        return self.func.alpha_eq_under(
            scopes, [other.func for other in others], depth)\
            and self.arg.alpha_eq_under(
                scopes, [other.arg for other in others], depth)


@TermBase.factory
class Kappa(TermBase):
    """
    The abstraction of the variable of a ``body`` with no stack: it becomes
    the stack, so that the kappa of a term is the same arrow.

    Parameters:
        variables : The variables to bind, the one of the body.
        body : The term in which they are bound.
        offset : The number of free variables left of the stack, none in a
            category, see :class:`~discopy.monoidal.Kappa`.

    Note
    ----
    Applying a type to a Python function names the variable after its
    parameter, see :meth:`Ob.__call__`.

    Example
    -------
    >>> X, Y = map(Ob, "XY")
    >>> f, a = Constant(Box("f", X, Y)), Variable("a", X)
    >>> term = Kappa((a, ), f(a))
    >>> assert term == X(lambda a: f(a)) and term.eval() == f.box
    >>> assert term.stack == X and not term.freevars
    >>> Kappa((Variable("b", X), ), f(a))
    Traceback (most recent call last):
        ...
    ValueError: Expected the free variable of f(a), with no stack, got b.
    """
    serialised_attrs = ("variables", "body", "offset")
    offset: int

    def __init__(self, variables: tuple[Variable, ...], body: TermBase,
                 offset: int | None = None):
        assert_isinstance(body, TermBase)
        self.scan_constants(body)
        variables = tuple(variables)
        if body.stack or list(variables) != body.freevars or offset:
            raise ValueError(messages.NOT_THE_VARIABLE.format(
                body, ", ".join(x.name for x in variables)))
        self.variables, self.body, self.offset = variables, body, 0
        self.freevars, self.cod = [], body.cod
        self.stack = body.types(variables)

    @staticmethod
    def place(variables: tuple[Variable, ...], body: TermBase) -> int | None:
        """
        The number of free variables left of the stack, as the variables or
        the stack of the body say, ``None`` when neither does: none in a
        category, where a term has one variable.
        """
        # pylint: disable=unused-argument  # a list of variables up from here
        return 0

    @property
    def head(self) -> Variable | None:
        """ The variable the first input of the stack binds, if any. """
        return self.variables[0] if self.variables else None

    @property
    def function(self) -> str:
        """ The Python function of the body, as printed. """
        names = "".join(f" {x.name}," for x in self.variables).rstrip(",")
        placed = self.place(self.variables, self.body) is not None
        offset = "" if placed else f", offset={self.offset}"
        return f"lambda{names}: {self.body}{offset}"

    def __str__(self):
        dom = self.body.types(self.variables)
        dom = f"({dom})" if len(self.variables) > 1 else str(dom)
        return f"{dom}({self.function})"

    def atoms(self) -> list:
        """
        The atoms of a kappa: those of the types of its variables and of
        its body but the variables, which the lambda it prints binds.
        """
        return self.body.types(self.variables).atoms() + [
            atom for atom in self.body.atoms() if atom not in self.variables]

    @property
    def constants(self):
        return self.body.constants

    def eval(self, functor=None):
        return self.name_inputs(self.body.eval(self.identity(functor)))

    def name_inputs(self, diagram):
        """
        The diagram of the kappa with each input wire carrying the name of
        its variable, free or bound, see :meth:`Ob.named`, so that the
        diagram reads back with the same names, see :meth:`reading`: when
        it is a diagram of wires, i.e. its functor is not one into another
        category, else the diagram itself.

        Parameters:
            diagram : The image of the kappa.

        Example
        -------
        >>> X = Ob("X")
        >>> term = X(lambda a: Constant(Box("f", X, X))(a))
        >>> assert term.eval().dom.variable == "a"
        """
        offset = self.offset or 0
        names = [x.name for x in self.freevars[:offset]]\
            + [x.name for x in self.variables]\
            + [None] * len(self.wires(self.body.stack))\
            + [x.name for x in self.freevars[offset:]]
        dom = getattr(diagram, "dom", None)
        wires = getattr(dom, "inside", [dom])
        if not isinstance(diagram, Arrow) or len(names) != len(wires)\
                or not all(isinstance(wire, Ob) for wire in wires):
            return diagram
        return diagram.name_wires(dom=names)

    def substitute(self, substitution):
        inside = {x: term for x, term in substitution.items()
                  if x in self.freevars}
        captured = {x for term in inside.values() for x in term.freevars}
        variables, body = list(self.variables), self.body
        for i, variable in enumerate(variables):
            if variable in captured:
                variables[i] = self.Variable.fresh(
                    variable.name, variable.cod, body, *inside.values())
                body = body.substitute({variable: variables[i]})
        left = dict.fromkeys(
            y for x in self.freevars[:self.offset]
            for y in inside.get(x, x).freevars)
        return self.bind(variables, body.substitute(inside), len(left))

    def count(self, variable):
        return 0 if variable in self.variables else self.body.count(variable)

    def expand(self):
        """
        The eta expansion of a kappa: itself when its body has no stack,
        which binds every input already, else the kappa of fresh variables
        too, which the body is applied to, see :meth:`TermBase.expand`.

        Example
        -------
        >>> X = Ob("X")
        >>> f = Constant(Box("f", X, X))
        >>> assert X(lambda a: f(a)).expand() == X(lambda a: f(a))
        """
        if not self.body.stack:
            return self
        variables: list[Variable] = []
        for typ in self.wires(self.body.stack):
            variables.append(self.Variable.fresh(
                "x", typ, self.body, *variables))
        return self.Kappa(
            self.variables + tuple(variables), self.body(*variables))

    def normal_form(self):
        return type(self)(
            self.variables, self.body.normal_form(), self.offset)

    def alpha_eq_under(self, scopes, others, depth=0):
        """ Kappas of variables of the same types, with bodies alike. """
        if not self.alike(others) or any(
                other.offset != self.offset
                or [x.cod for x in other.variables]
                != [x.cod for x in self.variables] for other in others):
            return False
        terms = (self, *others)
        return self.alpha_eq_bound(
            scopes, [term.body for term in terms],
            [term.variables for term in terms], depth)

    @classmethod
    def from_callable(cls, dom, offset: int | None = None
                      ) -> Callable[[Callable], Kappa]:
        """
        The kappa of a Python function from a variable for each wire of
        ``dom``, named after its parameters, to the body.

        Parameters:
            dom : The types of the variables.
            offset : Passed to :class:`Kappa`.

        Example
        -------
        >>> X = Ob("X")
        >>> f = Constant(Box("f", X, X))
        >>> @Kappa.from_callable(X)
        ... def term(a):
        ...     return f(f(a))
        >>> assert term == X(lambda a: f(f(a)))
        """
        def decorator(function):
            names, wires = list(signature(function).parameters), cls.wires(dom)
            if len(names) != len(wires):
                raise ValueError(
                    f"Expected {len(wires)} variables, got {len(names)}")
            variables = tuple(map(cls.Variable, names, wires))
            return cls(variables, cls.from_python(function(*variables)),
                       offset)

        return decorator


type Term = Variable | Constant | Application | Kappa


def kappa_calculus(diagram: type) -> type:
    """
    The :class:`TermBase` of a level of the hierarchy above
    :mod:`~discopy.monoidal` that adds no way to bind a variable, generated
    rather than written by hand: it subclasses the one of every level
    ``diagram`` subclasses, lives in its module and builds its
    :class:`Variable`, :class:`Constant`, :class:`Application`,
    :class:`Kappa` and :class:`~discopy.monoidal.Let` as any factory does,
    see :class:`~discopy.testable.Factory`. The terms evaluate in
    ``diagram`` by default, are generated with its boxes and read its
    structural boxes, e.g. a braid, as constants like any other.

    This is for the levels below :mod:`~discopy.closed.monoidal`: from there up
    a type applied to a Python function is a lambda abstraction, see
    :class:`~discopy.closed.monoidal.Ty`, and a diagram reads with the kappa
    terms of the level it subclasses, e.g. a compact one with those of
    :mod:`~discopy.symmetric`.

    Parameters:
        diagram : The diagram class of the level.

    Example
    -------
    >>> from discopy.braided import Ty, Box, Braid, Diagram, Kappa, Let
    >>> X, Y = map(Ty, "XY")
    >>> f = Box("f", Y @ X, X)
    >>> term = (Braid(X, Y) >> f).to_term()
    >>> print(term)
    (X @ Y)(lambda x0, x1: let(Braid(X, Y)(x0, x1), lambda x2, x3: f(x2, x3)))
    >>> assert isinstance(term, Kappa) and term.eval() == Braid(X, Y) >> f
    >>> assert isinstance(term.body, Let)
    >>> assert Kappa is Diagram.TermBase.Kappa
    """
    parents: list = list(dict.fromkeys(
        base.TermBase for base in diagram.__bases__
        if hasattr(base, "TermBase")))
    module = diagram.__module__
    base = subclass("TermBase", parents, module, (
        f"A term of the kappa calculus of :mod:`~{module}`."))
    base.strategy = classmethod(TermBase.strategy.__func__)
    base.arrow, diagram.TermBase = diagram, base
    diagram.ob.TermBase = base
    return base


class AlphaEquation(AbstractEquation):
    """
    An equation between terms which holds when they are alpha-equivalent,
    see :meth:`AlphaEquivalence.alpha_eq`.

    Example
    -------
    >>> X, Y = map(Ob, "XY")
    >>> f = Constant(Box("f", X, Y))
    >>> assert AlphaEquation(X(lambda a: f(a)), X(lambda b: f(b)))
    >>> assert not AlphaEquation(f(Variable("a", X)), f(Variable("b", X)))
    """
    def __bool__(self):
        term, *others = self.terms
        return term.alpha_eq(*others)


Arrow.TermBase = Ob.TermBase = TermBase
TermBase.Equation = AlphaEquation


# pylint: disable-next=wrong-import-position,cyclic-import  # it imports cat
from discopy import rewrite  # noqa: E402

Rewrite = rewrite.Rewrite[Arrow]
Arrow.Rewrite = classproperty(lambda cls: rewrite.Rewrite[cls.ar])
Arrow.factory(rewrite.Inequation)
termwise = rewrite.termwise


@Arrow.factory
class Equation(rewrite.Equation):
    """
    An equation between parallel arrows, a step of their rewrites, see
    :class:`rewrite.Equation <discopy.rewrite.Equation>` for the parameters and
    :meth:`.testable.Inequation.modulo` for quotients. It is the
    ``Equation`` of :class:`Arrow`, a factory which each category of
    diagrams extends, e.g. :class:`symmetric.Equation
    <discopy.symmetric.Equation>`, compared up to hypergraph isomorphism.
    It compares formal sums up to the order of their terms, see
    :func:`~discopy.rewrite.termwise`, so that the sum of a free category is
    commutative.

    Example
    -------
    >>> X = Ob("X")
    >>> f, g = Box("f", X, X), Box("g", X, X)
    >>> parity = lambda term: len(term.inside) % 2
    >>> assert not Equation(f, f >> g >> g)
    >>> assert Equation(f, f >> g >> g, up_to=parity)
    >>> assert Equation(f + g, g + f) and f + g != g + f
    """

    def to_tree(self) -> dict:
        """
        Serialise an equation by its terms and symbols, which are strings,
        and its name unless it is ``None``, unless it compares its terms up to
        a function given to it, which has no tree.

        Example
        -------
        >>> from discopy.utils import dumps, loads
        >>> X = Ob("X")
        >>> equation = loads(dumps(Equation(Box("f", X, X), Id(X))))
        >>> assert equation.terms == (Box("f", X, X), Id(X))
        >>> named = Equation(Box("f", X, X), Id(X), name="unit")
        >>> assert loads(dumps(named)) == named != equation
        >>> dumps(Equation(Id(X), up_to=len))
        Traceback (most recent call last):
        ...
        TypeError: An equation has no tree: its up_to is a Python callable, \
which JSON cannot hold.
        >>> dumps(Equation(Id(X), Id(X), symbols=[1]))
        Traceback (most recent call last):
        ...
        TypeError: Expected str, got int instead.
        """
        if "up_to" in vars(self):
            raise TypeError(messages.NO_TREE_CALLABLE.format(
                "An equation", "up_to"))
        for symbol in self.symbols:
            assert_isinstance(symbol, str)
        origin = vars(type(self)).get("__origin__", type(self))
        return {"factory": factory_name(origin),
                "terms": [term.to_tree() for term in self.terms],
                "symbols": list(self.symbols)} | (
                    {} if self.name is None else {"name": self.name}) | (
                    {"is_dagger": True} if self.is_dagger else {})

    @classmethod
    def from_tree(cls, tree: dict) -> Equation:
        """ Decode a serialised equation, see :meth:`to_tree`. """
        for symbol in tree["symbols"]:
            assert_isinstance(symbol, str)
        return cls(*map(from_tree, tree["terms"]), symbols=tree["symbols"],
                   name=tree.get("name"),
                   is_dagger=tree.get("is_dagger", False))
