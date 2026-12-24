# -*- coding: utf-8 -*-

"""
The free `(pre)monoidal category
<https://ncatlab.org/nlab/show/premonoidal+category>`_, i.e. planar diagrams.

Summary
-------

.. autosummary::
    :template: class.rst
    :nosignatures:
    :toctree:

    Colour
    Wire
    List
    Ty
    Nat
    Dim
    Layer
    Diagram
    Box
    Sum
    Functor
    Match
    Interchanging
    Equation
    TermBase
    Variable
    Constant
    Application
    Kappa
    Let
    InterchangeEquation
    Sampler

.. admonition:: Functions

    .. autosummary::
        :template: function.rst
        :nosignatures:
        :toctree:

        uncolour_state
        let

Terms
-----

A diagram also reads as a term of the planar linear kappa calculus, see
:class:`TermBase`: the terms of :mod:`~discopy.cat` with a list of variables
as context, each used once and in order.

A term has exactly one output, and the translation between diagrams and
terms is faithful for the diagrams that have exactly one too:
:meth:`Diagram.to_term` reads one variable for each wire
and a ``let`` for each box, inlined where the box has one output used once:
the term is in :meth:`~discopy.cat.TermBase.canonical_form`, and
:meth:`TermBase.eval` gives the diagram back up to interchange, see
:class:`InterchangeEquation`. A
diagram with any other number of outputs is refused rather than read as the
term of a different diagram.

>>> X, Y, Z = map(Ty, "XYZ")
>>> f, g, h = Box("f", X, Y), Box("g", X, Z), Box("h", Y @ Z, X)
>>> diagram = f @ X >> Y @ g >> h
>>> print(diagram.to_term())
(X @ X)(lambda x0, x1: h(f(x0), g(x1)))
>>> assert InterchangeEquation(diagram.to_term().eval(), diagram)
>>> (f @ g).to_term()
Traceback (most recent call last):
    ...
ValueError: Expected exactly one output, got Y @ Z: a term has one.

This loses no diagram where the category has products: a
:class:`~discopy.closed.copydiscard.Pack` box turns any closed diagram into one
with exactly one output, of :class:`~discopy.closed.copydiscard.Product` type.
A closed diagram reads as a lambda term by default, see
:meth:`~discopy.closed.copydiscard.Diagram.to_term`, and as a kappa term with
:meth:`TermBase.from_diagram`.

>>> from discopy import closed
>>> X1, Y1, Z1 = map(closed.copydiscard.Ty, "XYZ")
>>> f1 = closed.copydiscard.Box("f", X1, Y1)
>>> g1 = closed.copydiscard.Box("g", X1, Z1)
>>> packed = f1 @ g1 >> closed.copydiscard.Pack(Y1 * Z1)
>>> assert len(packed.cod) == 1
>>> print(TermBase.from_diagram(packed).normal_form())
(X @ X)(lambda x0, x1: Pack((Y * Z))(f(x0), g(x1)))
>>> assert InterchangeEquation(TermBase.from_diagram(packed).eval(), packed)

Beta reduction :math:`(\\kappa x. e)(c) = e[c / x]` inlines the ``let`` of a
box with one output, and :meth:`TermBase.normal_form` inlines them all. It is
sound up to interchange: the two orders of ``f @ g`` have one normal form.

>>> print(diagram.to_term().normal_form())
(X @ X)(lambda x0, x1: h(f(x0), g(x1)))
>>> other = X @ g >> f @ Z >> h
>>> assert other != diagram and InterchangeEquation(other, diagram)
>>> assert other.to_term().normal_form() == diagram.to_term().normal_form()

When every box has one output the normal form is a tree, and two diagrams
with one output are equal up to interchange exactly when their normal forms
are. A box with several outputs keeps its ``let``, which binds them all at
once, and two such statements do not commute: there the normal form is
sound, not complete.

>>> copy = Box("copy", X, X @ X)
>>> print((copy >> f @ g >> h).to_term().normal_form())
X(lambda x0: let(copy(x0), lambda x1, x2: h(f(x1), g(x2))))
>>> k = Box("k", X @ X @ X @ X, X)
>>> first = copy @ X >> X @ X @ copy >> k
>>> second = X @ copy >> copy @ X @ X >> k
>>> assert first.to_hypergraph() == second.to_hypergraph()
>>> assert first.to_term().normal_form() != second.to_term().normal_form()

Eta expansion :math:`\\kappa x. e(x) = e` holds on the nose.

>>> term = Constant(h)
>>> assert (Y @ Z)(lambda a, b: term(a, b)).eval() == term.eval() == h

A term is drawn as its diagram:

>>> diagram.to_term().draw(doctest="docs/_static/monoidal/let.svg")

.. image:: /_static/monoidal/let.svg
    :align: center

The modules above have terms of their own, down to
:mod:`~discopy.closed.monoidal` where they are lambda terms: a
:class:`symmetric.Kappa <discopy.symmetric.Kappa>` binds its variables in any
order, a :class:`copydiscard.Kappa <discopy.copydiscard.Kappa>` need not use
them and a
:class:`~discopy.copydiscard.Application` may use one twice.
"""

from __future__ import annotations

import itertools
from contextvars import ContextVar
import pickle
from copy import copy, deepcopy
from itertools import count
from dataclasses import dataclass, field
from functools import cached_property, cmp_to_key, partial
from operator import index
from types import NoneType
from typing import (
    Iterable, Iterator, Callable, ClassVar, Mapping, Self, Sequence,
    TYPE_CHECKING, cast)
from warnings import warn

from discopy import (
    abc, cat, drawing, combinatorial, messages, rewrite, testable)
from discopy import cospan
from discopy.rig import CMonMonoidalCategory
from discopy.abc import (
    ColouredMonoid, Monoid, MonoidalCategory)
from discopy.testable import (
    GENERATORS, Equation as AbstractEquation, Generated, Hom, Obj, Tensor,
    TestableGeneric, Factory, Var, axiom)
from discopy.drawing import string, math_label
from discopy.config import (
    BOX_DRAWING_ATTRIBUTES, WIRE_DRAWING_ATTRIBUTES, WIRE_DRAWING_FLAGS,
    COLOUR_DRAWING_ATTRIBUTES, DRAWING_DEFAULT, TRANSPARENT)
from discopy.utils import (
    category,
    factory_key,
    factory_name,
    highest,
    is_level,
    from_tree,
    assert_isinstance,
    assert_iscomposable,
    AxiomError,
    classproperty,
    deprecated_alias,
    dumps,
    field_repr,
    field_tree,
    loads,
    MappingOrCallable,
    RichDisplay,
    latex_factor,
    latex_name,
    latex_power,
    same,
    text_width,
    unbiased,
)

if TYPE_CHECKING:
    import sympy
    from hypothesis import strategies as st


@dataclass(frozen=True)
class Colour(cat.Ob):
    """
    A 0-cell, drawn using its matplotlib-compatible ``name``. A region with
    no colour is ``None``, drawn as the page.

    An optional ``label`` gives the region a human-readable name for the
    drawing legend (e.g. a category) while still filling with ``name``. It
    is ignored for equality and hashing, so two regions with the same fill
    colour still merge.
    """

    name: str
    label: "str | None" = field(default=None, compare=False)
    serialised_attrs = ("name", "label")

    @classmethod
    def strategy(cls):
        """ Generate the colours of a few regions, by their names. """
        from hypothesis import strategies as st

        return st.sampled_from(("red", "green", "blue")).map(cls)

    def __post_init__(self):
        assert_isinstance(self.name, str)
        if self.label is not None:
            assert_isinstance(self.label, str)

    @property
    def legend_label(self) -> str:
        """ The name shown for this colour in a drawing legend. """
        return self.name if self.label is None else self.label

    def __repr__(self):
        label = "" if self.label is None else f", label={self.label!r}"
        return f"{factory_name(type(self))}({self.name!r}{label})"

    def to_tree(self):
        tree = super().to_tree()
        if self.label is not None:
            tree["label"] = self.label
        return tree

    @classmethod
    def from_tree(cls, tree):
        return cls(tree["name"], label=tree.get("label"))


def uncolour_state(state: dict) -> dict:
    """
    The pickled ``state`` of a wire or a type, with no colour as ``None``:
    a pickle from before ``None`` stood for no colour holds a
    plain :class:`Colour` named :data:`~discopy.config.TRANSPARENT` instead.
    A transparent :class:`~discopy.balanced.Ribbon` still has a width.
    """
    for key in ("dom", "cod"):
        colour = state.get(key)
        if type(colour) is Colour and colour.name == TRANSPARENT:
            state[key] = None
        state.setdefault(key, None)
    return state


class Wire(cat.Ob):
    """
    A generating 1-cell with a colour on either side.

    Its :meth:`dagger` is a generator of its own, the colours swapped and
    printed with ``[::-1]``, as a daggered box is: equality and hashing count
    ``is_dagger``, so that a functor, which sends the dagger of a wire to the
    dagger of its image, sends equal wires to equal images.

    >>> red, green = Colour("red"), Colour("green")
    >>> X = Wire("X", red, green)
    >>> assert X.dagger() != Wire("X", green, red) and X.dagger().dagger() == X
    >>> assert str(X.dagger()) == "X[::-1]" and str(X) == "X"
    """
    serialised_attrs = ("name", "dom", "cod", "is_dagger")

    def __init__(self, name: str, dom: Colour | None = None,
                 cod: Colour | None = None, is_dagger: bool = False,
                 **drawing):
        assert_isinstance(dom, (Colour, type(None)))
        assert_isinstance(cod, (Colour, type(None)))
        self.is_dagger = is_dagger
        self.dom, self.cod = dom, cod
        super().__init__(name)
        for attr, value in drawing.items():
            if attr not in WIRE_DRAWING_FLAGS + tuple(
                    WIRE_DRAWING_ATTRIBUTES | COLOUR_DRAWING_ATTRIBUTES):
                raise TypeError(
                    f"Wire got an unexpected keyword argument {attr!r}")
            setattr(self, attr, value)

    def drawing_attributes(self) -> dict:
        """
        The drawing attributes the wire carries that differ from their
        default, e.g. that it is the side of a frame: they belong to the
        wire of a drawing, so its :meth:`__repr__` carries them, while
        equality ignores them.

        >>> X = Wire("X", frame_boundary=True)
        >>> X.drawing_attributes()
        {'frame_boundary': True}
        >>> from discopy import monoidal
        >>> assert eval(repr(X)).frame_boundary and eval(repr(X)) == Wire("X")
        """
        result = {}
        for attr in WIRE_DRAWING_FLAGS:
            if vars(self).get(attr, False) is not False:
                result[attr] = vars(self)[attr]
        for attr, default in (
                WIRE_DRAWING_ATTRIBUTES | COLOUR_DRAWING_ATTRIBUTES).items():
            if attr not in vars(self):
                continue
            try:
                expected = default(self)
            except TypeError:  # e.g. the width of a symbolic name
                expected = None
            if not same(expected, vars(self)[attr]):
                result[attr] = vars(self)[attr]
        return result

    def __setstate__(self, state):
        uncolour_state(state)
        state.setdefault("is_dagger", False)
        super().__setstate__(state)

    def dagger(self):
        return type(self)(
            self.name, self.cod, self.dom, is_dagger=not self.is_dagger)

    def __getitem__(self, key):
        """
        The dagger of a wire, written ``x[::-1]`` as for a box, so that the
        string of a daggered wire reads back.

        >>> X = Wire("X")
        >>> assert eval(str(X.dagger())) == X.dagger() == X[::-1]
        """
        if key != slice(None, None, -1):
            raise TypeError(messages.ONLY_REVERSED.format(
                factory_name(type(self))))
        return self.dagger()

    def atoms(self) -> list[Wire]:
        """
        The wire, undaggered if its string reverses it with ``[::-1]``.

        >>> X = Wire("X", Colour("red"), Colour("green"))
        >>> assert X.dagger().atoms() == X.atoms() == [X]
        """
        return [self.dagger() if self.is_dagger else self]

    def __eq__(self, other):
        return type(self) is type(other) and (
            self.name, self.dom, self.cod, self.is_dagger) == (
                other.name, other.dom, other.cod, other.is_dagger)

    def __hash__(self):
        return hash(
            (factory_key(type(self)),
             self.name, self.dom, self.cod, self.is_dagger))

    def __repr__(self):
        colours = "" if self.dom is None and self.cod is None\
            else f", dom={self.dom!r}, cod={self.cod!r}"
        dagger = ", is_dagger=True" if self.is_dagger else ""
        drawing = "".join(
            f", {attr}={field_repr(value)}"
            for attr, value in self.drawing_attributes().items())
        return f"{factory_name(type(self))}("\
               f"{self.name!r}{colours}{dagger}{drawing})"

    def __str__(self):
        return str(self.name) + ("[::-1]" if self.is_dagger else "")

    def to_latex(self) -> str:
        """
        The wire as LaTeX mathematics, with a dagger above if it is one.

        >>> print(Wire("X").to_latex(), Wire("X").dagger().to_latex())
        X X^{\\dagger}
        """
        return latex_power(
            super().to_latex(), r"\dagger" if self.is_dagger else "")

    def to_tree(self):
        tree = super().to_tree()
        tree["factory"] = factory_name(type(self))
        if self.dom is not None:
            tree["dom"] = self.dom.to_tree()
        if self.cod is not None:
            tree["cod"] = self.cod.to_tree()
        if self.is_dagger:
            tree["is_dagger"] = True
        return tree

    @classmethod
    def from_tree(cls, tree):
        dom = from_tree(tree["dom"]) if "dom" in tree else None
        cod = from_tree(tree["cod"]) if "cod" in tree else None
        return cls(tree["name"], dom, cod,
                   is_dagger=tree.get("is_dagger", False))


class List[Atom](Monoid["List"], TestableGeneric):
    """
    The free monoid on a ``Atom``, i.e. lists of its instances
    with concatenation as :meth:`tensor` and the empty list as unit.

    ``List[X]`` is the free monoid on ``X`` the way ``Hypergraph[C]`` is the
    hypergraph category over a category ``C``, e.g. ``python.Function.ob``
    is ``List[type]``, the free monoid on Python's ``type``. It has a single,
    trivial colour: :class:`Ty` is the free *coloured* monoid, with
    :class:`Colour` boundaries on its :class:`Wire` generators, and
    :class:`Nat` the free monoid on a single generator.

    >>> assert List[int](2, 3) @ List[int](4) == List[int](2, 3, 4)
    >>> assert List[int](2, 3) ** 2 == List[int](2, 3, 2, 3)
    >>> assert List[int](2, 3)[1:] == List[int](3) and not List[int]()

    Note
    ----
    A list is a sequence of its length-one sublists, e.g.
    ``List[int](2, 3)[0] == List[int](2)``; the atoms themselves are its
    :attr:`inside`, e.g. ``List[int](2, 3).inside[0] == 2``.

    Note
    ----
    A ``List[X]`` is transparent, i.e. ``eval(repr(x)) == x``, exactly when
    the representation of an atom of ``X`` is an expression that evaluates
    back to it. :meth:`generator_repr` is what secures that for every
    generator the library uses: ``repr`` is such an expression for an
    ``int``, and for a class it is not — ``repr(int)`` is ``<class 'int'>``
    where the name ``int`` is what reads back — so the free monoid on
    Python's ``type``, i.e. :obj:`~discopy.python.Ty`, prints its atoms with
    :func:`.factory_name` instead. A generator with no such representation
    at all, e.g. ``object()``, has no transparent list until it overrides the
    hook.

    >>> from discopy import monoidal
    >>> x = List[type](int, str)
    >>> assert repr(x) == "monoidal.List[type](int, str)"
    >>> assert eval(repr(x)) == x
    """
    @classmethod
    def checked_params(cls) -> tuple:
        """
        Python types, the only generators :meth:`generator_strategy` draws.
        """
        return (type, )

    def __init__(self, *inside):
        self.inside = inside

    def tensor(self, *others: "List") -> Self:
        for other in others:
            assert_isinstance(other, type(self))
        return type(self)(
            *self.inside, *(x for other in others for x in other.inside))

    def __matmul__(self, other):
        if not isinstance(other, type(self)):
            return NotImplemented  # This allows whiskering on the left.
        return self.tensor(other)

    def __len__(self) -> int:
        return len(self.inside)

    def unwind(self) -> Self:
        """
        The identity: a list has no winding, see :meth:`Ty.unwind`, so that
        a :class:`hypergraph.Hypergraph` over any free monoid labels its
        spiders the same way.

        >>> assert List[int](2).unwind() == List[int](2)
        """
        return self

    def __getitem__(self, key: int | slice) -> Self:
        if isinstance(key, slice):
            return type(self)(*self.inside[key])
        return type(self)(self.inside[key])

    def __iter__(self):
        for i in range(len(self)):
            yield self[i:i + 1]

    def __pow__(self, n_times: int) -> Self:
        n_times = index(n_times)
        return self.tensor(*(n_times - 1) * [self]) if n_times > 0\
            else type(self)()

    def __eq__(self, other):
        return type(self) is type(other) and self.inside == other.inside

    def __hash__(self):
        """
        A list's generators can themselves be classes, `python.Ty` being
        `List[type]`, and a class hashes as its address: those take their
        :func:`~discopy.utils.factory_key` here, as a setoid's leading
        component does.
        """
        return hash((factory_key(type(self)), tuple(
            factory_key(x) if isinstance(x, type) else x
            for x in self.inside)))

    @classmethod
    def generator_repr(cls, generator) -> str:
        """
        The representation of one atom, which :meth:`__repr__` joins.

        It is the ``repr`` of a generator whose own representation is an
        expression, e.g. an ``int``, and :func:`.factory_name` for a class,
        whose is not: ``repr(int)`` is ``<class 'int'>`` where ``int`` is
        the name that evaluates back to it. A generator with neither — one
        printing its address, say — overrides this to say what reads back
        to it, since nothing can be inferred from such a ``repr``.

        Example
        -------
        >>> assert List[int].generator_repr(2) == "2"
        >>> assert List[type].generator_repr(int) == "int"
        >>> assert List[type].generator_repr(cat.Ob) == "cat.Ob"
        """
        return factory_name(generator) if isinstance(generator, type)\
            else repr(generator)

    def __repr__(self):
        return factory_name(type(self))\
            + f"({', '.join(map(self.generator_repr, self.inside))})"

    @classmethod
    def generator_strategy(cls):
        """
        Generate the lists of one Python type, one of those
        :func:`testable.values` samples, the free monoid on any other
        generator having no strategy yet.

        >>> from discopy.python import Ty
        >>> generator = Ty.generator_strategy().example()
        >>> assert generator in map(Ty, testable.VALUES)
        """
        from hypothesis import strategies as st
        if cls.Atom is not type:
            raise NotImplementedError
        return st.sampled_from(tuple(testable.VALUES)).map(cls)

    @classmethod
    def strategy(cls, dom=None, cod=None):
        """
        Generate lists of at most three generators, each from the only
        object :obj:`None` to itself.
        """
        from hypothesis import strategies as st
        if (dom, cod) != (None, None):
            raise ValueError("A list has a single object, None.")
        return st.lists(cls.generator_strategy(), max_size=3).map(
            lambda xs: cls().tensor(*xs))


@category
class Ty(cat.Ob, cat.FreeCategory, ColouredMonoid):
    """
    A type is a sequence of composable wires at the input or output of a
    diagram. The tensor product :meth:`Ty.tensor` concatenates two sequences.

    Parameters:
        inside : The objects inside the type (or their names).

    Tip
    ---
    Types can be instantiated with a name rather than object.

    >>> assert Ty("X") == Ty(cat.Ob("X"))

    Tip
    ---
    A type can be exponentiated by a natural number.

    >>> assert Ty("X") ** 3 == Ty("X", "X", "X")

    Tip
    ---
    Types can also be instantiated by keyword, passing the path of
    generators as ``inside=``; this is what the free-category machinery
    uses internally, while the variadic form above is the user-friendly
    ``Ty('x', 'y')`` API.

    >>> assert Ty(inside=(Wire("X"), Wire("Y"))) == Ty("X", "Y")

    Note
    ----
    Types can be indexed and sliced using square brackets. Indexing behaves
    like that of strings, i.e. when we index a type we get a type back.
    The objects inside the type are still accessible using ``.inside``.

    >>> t = Ty(*"XYZ")
    >>> assert t[0] == t[:1] == Ty("X")
    >>> assert t[0] != t.inside[0] == Wire("X")
    >>> assert t[1:] == t[-2:] == Ty("Y", "Z")

    Note
    ----
    The ``name`` of a type is that of its class: its objects are printed by
    ``str``.

    >>> assert t.name == "Ty" and str(t) == "X @ Y @ Z"
    """
    serialised_attrs = ("*inside", "dom", "cod")
    ob = Colour
    Atom = Factory(Wire)
    Box = classproperty(lambda cls: cls.Atom)
    """
    The generators of a type as a free category, i.e. its wires, a
    :class:`cat.Ob` that :meth:`cast` embeds as a type of length one.
    """
    Nat: ClassVar[type["Nat"]]
    """ The natural numbers of the level, i.e. the :class:`Nat` of its
    module, that of another level being read as one, see :meth:`cast`. """

    @classmethod
    def typeparams(cls) -> tuple[type, type]:
        """
        The objects of types as a category are their colours, which a law
        quantifies over as ``None``, the colour of every type generated:
        no coloured type is generated yet.

        >>> assert Ty.typeparams() == (NoneType, Ty)
        """
        return NoneType, cls

    @classmethod
    def strategy(cls, **params):
        """
        Generate types by the :meth:`search` of the free monoid, i.e. from
        the identity and the composition of its rules with a wire as the
        generator, with less fuel than a diagram since its types are the
        boundaries of one.

        Parameters are those of :meth:`search`.

        >>> from hypothesis import find
        >>> assert len(find(Ty.strategy(), lambda x: len(x) > 1)) == 2
        """
        return cls.search(**{"fuel": 1, **params})

    @classmethod
    def generator_strategy(cls, *, dom=None, cod=None):
        """
        Generate the types of one wire, with no colour, as those of
        :meth:`typeparams` are: a coloured type is not generated yet, so
        the boundary is not read.
        """
        # pylint: disable=unused-argument  # no type generated is coloured
        return cls.Atom.strategy().map(cls)

    def cast_wire(self, x: str | cat.Ob) -> cat.Ob:
        """
        Turn a constructor argument into a ``self.Atom``.

        Old dumps and pickles used a plain ``cat.Ob``, with no colour, as
        the generators: upgrade it to ``Wire(x.name)`` for subclasses whose
        generators are plain ``Wire``.
        """
        if isinstance(x, self.Atom):
            return x
        if isinstance(x, str):
            return self.Atom(x)
        if issubclass(self.Atom, Wire) and type(x) is cat.Ob:
            return self.Atom(x.name)
        raise TypeError(messages.TYPE_ERROR.format(
            factory_name(self.Atom), factory_name(type(x))))

    def __init__(self, *inside: str | cat.Ob,
                 dom: Colour | None = None, cod: Colour | None = None,
                 _scan: bool = True, **kwargs):
        inside = tuple(kwargs.pop("inside", inside))
        if kwargs:
            raise TypeError(f"Unexpected keyword arguments: {list(kwargs)}.")
        if _scan:
            for obj in inside:
                assert_isinstance(obj, (str, self.Atom) + (
                    (cat.Ob, ) if issubclass(self.Atom, Wire) else ()))
            inside = tuple(map(self.cast_wire, inside))
        if dom is None and inside:
            dom = inside[0].dom
        if cod is None and inside:
            cod = inside[-1].cod
        cat.FreeCategory.__init__(self, inside, dom, cod, _scan)
        cat.Ob.__init__(self, type(self).__name__)

    @classmethod
    def cast_ob(cls, x: Colour | str | None) -> Colour | None:
        """ No colour is ``None``, any other boundary a :class:`Colour`. """
        return None if x is None else super().cast_ob(x)

    @classmethod
    def id(cls, dom: Colour | None = None) -> Ty:
        """ The empty type on a colour, with no colour by default. """
        return cls.ar(inside=(), dom=dom, cod=dom, _scan=False)

    @classproperty
    # pylint: disable-next=no-self-argument  # a property of the class
    def level(cls) -> type[Ty]:
        """
        The level of the hierarchy a type is of: the first level among the
        classes of its type that is no natural number, so that the natural
        numbers of a level are of it, e.g. those of :class:`Ty` itself.

        >>> from discopy import braided, symmetric
        >>> assert Nat.level is Ty and braided.Ty.Nat.level is braided.Ty
        >>> assert symmetric.Ty.level is not braided.Ty
        """
        return next(klass for klass in cls.__mro__ if is_level(klass)
                    and issubclass(klass, Ty) and not issubclass(klass, Nat))

    @classmethod
    def cast(cls, atoms) -> Self:
        """
        The type of a tuple of wires or of a single one. A type is of its own
        level already, and one of another level raises: types of two levels
        never mix, a functor moves them from one level to the other.

        Example
        -------
        >>> from discopy import braided, symmetric
        >>> assert braided.Ty.cast("X") == braided.Ty("X")
        >>> assert braided.Ty.cast(braided.Ty.Nat(2)) == braided.Ty.Nat(2)
        >>> braided.Ty.cast(Ty("X"))
        Traceback (most recent call last):
        ...
        TypeError: Expected a type of braided.Ty, got one of monoidal.Ty \
instead.
        >>> braided.Ty.cast(symmetric.Ty("X"))
        Traceback (most recent call last):
        ...
        TypeError: Expected a type of braided.Ty, got one of symmetric.Ty \
instead.
        >>> Nat.cast(Ty("X"))
        Traceback (most recent call last):
        ...
        TypeError: Expected monoidal.Nat, got monoidal.Ty instead.
        """
        if not isinstance(atoms, Ty):
            return super().cast(atoms)
        if atoms.level is not cls.level:
            raise TypeError(messages.MIXED_LEVELS.format(
                factory_name(cls.level), factory_name(atoms.level)))
        if not isinstance(atoms, cls):
            raise TypeError(messages.TYPE_ERROR.format(
                factory_name(cls), factory_name(type(atoms))))
        return atoms

    def tensor(self, *others: "Ty") -> Self:
        """
        The tensor of types of one level, of the natural numbers of the level
        too. Types of two levels raise, see :meth:`cast`.

        Example
        -------
        >>> from discopy import braided
        >>> X = braided.Ty("X")
        >>> assert X @ braided.Ty("Y") == braided.Ty("X", "Y")
        >>> Ty("X") @ X
        Traceback (most recent call last):
        ...
        TypeError: Expected a type of monoidal.Ty, got one of braided.Ty \
instead.
        """
        if all(type(other) is type(self) for other in others):
            return cat.FreeCategory.then(self, *others)
        if any(not isinstance(other, Ty) for other in others):
            return NotImplemented  # This allows whiskering on the left.
        for other in others:
            self.level.cast(other)
        return cat.FreeCategory.then(self, *others)

    then = tensor

    def __pow__(self, n_times: int) -> Self:
        n_times = index(n_times)
        if n_times <= 0:
            assert self.dom == self.cod
            return self.ar.id(self.dom)
        return self.tensor(*(n_times - 1) * [self])

    __iter__ = List.__iter__

    def __eq__(self, other):
        return type(self) is type(other) and self.inside == other.inside\
            and (self.dom, self.cod) == (other.dom, other.cod)

    def __hash__(self):
        return hash((factory_key(type(self)), self.inside, self.dom, self.cod))

    def __repr__(self):
        if not self.inside and self.dom is not None:
            return f"{factory_name(type(self))}.id({self.dom!r})"
        return factory_name(type(self))\
            + f"({', '.join(map(repr, self.inside))})"

    @property
    def is_generator(self) -> bool:
        """ Whether a type is a single generating object. """
        return len(self.inside) == 1

    @property
    def generator(self) -> Wire | None:
        """ The single object inside a generator type. """
        return self.inside[0] if self.is_generator else None

    def count(self, obj: cat.Ob) -> int:
        """
        Counts the occurrence of a given object (or a type of length 1).

        Parameters:
            obj : The object to count.

        Example
        -------

        >>> X = Ty("X")
        >>> xs = X ** 5
        >>> assert xs.count(X) == xs.inside.count(X.inside[0])
        """
        obj, = obj.inside if isinstance(obj, Ty) else (obj, )
        return self.inside.count(obj)

    def unwind(self) -> "Ty":
        """
        Rotate an atomic type to winding number zero.

        This is the identity for monoidal types, which have no winding. It is
        overridden by :class:`rigid.Ty` to give a canonical representative for
        the compact quotient, i.e. the base type on which spiders are labelled.
        """
        return self

    def __str__(self):
        name = type(self).__name__ if "<locals>" in type(self).__qualname__\
            else type(self).__qualname__
        if not self.inside:
            if self.dom is None:
                return f"{name}()"
            return f"{name}.id({self.dom})"
        parts = []
        for ob in self.inside:
            s = str(ob)
            parts.append(f'{name}("")' if s == "" else s)
        return " @ ".join(parts)

    def to_latex(self) -> str:
        """
        The type as LaTeX mathematics: the tensor of its atoms, the unit
        ``I`` when it has none, an atom in brackets when it is not a whole,
        e.g. an exponential, see :func:`~discopy.utils.latex_factor`.

        >>> print(Ty("X", "Y").to_latex(), Ty().to_latex())
        X \\otimes Y I
        """
        if not self.inside:
            return "I"
        atoms = [getattr(x, "latex", None) or (
            x.to_latex() if hasattr(x, "to_latex") else latex_name(x))
            for x in self.inside]
        return atoms[0] if len(atoms) == 1\
            else r" \otimes ".join(map(latex_factor, atoms))

    def atoms(self) -> list[Ty]:
        """
        The atoms of a type: those of its objects, each one with no adjoint
        nor delay as a type of its own, i.e. the generators its string names.

        >>> X, Y = map(Ty, "XY")
        >>> assert (X @ Y @ X).atoms() == [X, Y, X]
        """
        return [
            atom if isinstance(atom, Ty) else self.ar(atom)
            for ob in self.inside if isinstance(ob, cat.Ob)
            for atom in ob.atoms()]

    def __setstate__(self, state):
        if "inside" not in state and "_objects" in state:
            state["inside"] = state["_objects"]
            del state["_objects"]
        state = uncolour_state(state)
        if "inside" in state:  # a wire of another level raises
            state["inside"] = tuple(map(self.cast_wire, state["inside"]))
        cat.Ob.__setstate__(self, state)

    def to_tree(self):
        tree = {
            "factory": factory_name(type(self)),
            "inside": [x.to_tree() for x in self.inside]}
        if not self.inside and self.dom is not None:
            tree["dom"] = self.dom.to_tree()
            tree["cod"] = self.cod.to_tree()
        return tree

    @classmethod
    def from_tree(cls, tree):
        if "inside" not in tree:
            warn("Outdated dumps", DeprecationWarning)
            return cls(*map(from_tree, tree["objects"]))
        inside = tuple(map(from_tree, tree["inside"]))
        # Old dumps used cat.Ob as the generators of monoidal.Ty.
        inside = tuple(
            cls.Atom(x.name) if type(x) is cat.Ob else x
            for x in inside)
        if inside:
            return cls(*inside)
        if "dom" in tree:
            return cls(dom=from_tree(tree["dom"]), cod=from_tree(tree["cod"]))
        return cls()

    def to_drawing(self) -> "Ty":
        """
        The type of a drawing: a wire for each object, labelled by its
        ``drawing_name`` when it has one, e.g. ``4`` for ``Dim(4)``, else by
        its string, after the name of its variable if it carries one, see
        :meth:`~discopy.cat.Ob.named`. Its ``latex`` is the label as LaTeX,
        see :meth:`to_latex`.

        >>> x = Ty("x")
        >>> assert x.name_wires(["a"]).to_drawing().inside[0].variable == "a"
        >>> print(Ty("x1").to_drawing().inside[0].latex)
        x_{1}
        """
        if not self.inside:
            return Ty.id(self.dom)
        result = Ty(*(
            Wire(getattr(x, "drawing_name", None) or str(x),
                 getattr(x, "dom", None), getattr(x, "cod", None))
            .named(getattr(x, "variable", None))
            for x in self.inside))
        for i, (new, old) in enumerate(zip(result.inside, self.inside)):
            new.latex = self[i:i + 1].to_latex()
            for flag in ("frame_boundary", "always_draw_label", "skip_label",
                         "dotted"):
                if getattr(old, flag, False):
                    setattr(new, flag, True)
            if hasattr(old, "bubble_colour"):
                new.bubble_colour = old.bubble_colour
            for attr, default in (
                    WIRE_DRAWING_ATTRIBUTES | COLOUR_DRAWING_ATTRIBUTES
            ).items():
                setattr(new, attr, getattr(old, attr, default(new)))
        return result

    def name_wires(self, names: Sequence[str | None]) -> Ty:
        """
        The type with each wire carrying the name of a variable, or none
        when its name is ``None``, see :meth:`~discopy.cat.Ob.named`.

        Parameters:
            names : The name of each wire.

        Example
        -------
        >>> x, y = Ty("x"), Ty("y")
        >>> typ = (x @ y).name_wires(["a", None])
        >>> assert typ == x @ y and typ.inside[0].variable == "a"
        """
        names = list(names) + [None] * (len(self.inside) - len(names))
        return self.ar(*(
            wire if name is None else wire.named(name)
            for wire, name in zip(self.inside, names)))

    def wire_offsets(self) -> list:
        """
        The x-position of each wire of the type relative to the first, i.e. the
        sum of the cell widths ``max(1, right_margin)`` of the objects before
        it: each wire takes up at least a unit, more if its label is longer.
        A wire followed by a region carrying a ``width`` (e.g. the inside of
        a :class:`~discopy.balanced.Ribbon`) is only that width away from the
        next wire, i.e. the region carries the width.

        >>> assert Ty("X", "Y").to_drawing().wire_offsets() == [0, 1]
        """
        offsets, total = [], 0
        for ob in self.inside:
            offsets.append(total)
            ribbon = getattr(ob, "ribbon", None)
            if ribbon is not None:
                total += ribbon.width
                continue
            cell_width = max(1, ob.right_margin)
            total += max(cell_width, 1 + getattr(ob, "min_right_margin", 0))
        return offsets


@Ty.factory
@category
class Nat(abc.Nat, Ty):  # ty: ignore[invalid-generic-class]
    """
    ``Nat`` is a natural number ``n`` seen as a type with addition as
    tensor, i.e. the free monoid on one generator.

    Parameters
    ----------
    inside : int | tuple
        The natural number, or a tuple of generators whose length is taken.

    Example
    -------
    >>> assert Nat(1) @ Nat(2) == Nat(3)

    ``Nat`` is also a sequence over its unary encoding, so slicing, iterating
    and taking its length reads it the same way as any other :class:`Ty`.

    >>> assert len(Nat(3)) == 3 and list(Nat(3)) == 3 * [Nat(1)]
    >>> assert Nat(3)[:1] == Nat(1) == Nat(3)[0]

    Note
    ----
    If ``ob`` is ``Nat`` then :class:`Diagram` will automatically turn
    any ``n: int`` into ``Nat(n)``. Thus ``Nat`` never needs to be called,
    and the resulting diagrams live in a :class:`~discopy.abc.PRO`.

    >>> @category
    ... class Circuit(abc.PRO, Diagram):
    ...     ob = Nat
    >>> class Gate(Box, Circuit): ...
    >>> CX = Gate("CX", 2, 2)

    >>> assert CX @ 2 >> 2 @ CX == CX @ CX
    """
    serialised_attrs = ("inside", "dom", "cod")
    ob = Colour
    Atom = int
    Box = None
    """ No generator of one colour is named, so there is no canonical
    instance of a law, see :meth:`~discopy.testable.Axiom.canonical`. """

    @classmethod
    def generator_strategy(cls, *, dom=None, cod=None):
        """ Generate the one generator of the free monoid, ``Nat(1)``. """
        # pylint: disable=unused-argument  # a Nat has no colour
        from hypothesis import strategies as st

        return st.just(cls(1))

    def __init__(self, inside: int | tuple = 0, dom: Colour | None = None,
                 cod: Colour | None = None, _scan: bool = True):
        # pylint: disable=unused-argument  # a Nat has no colour
        abc.Nat.__init__(
            self, inside if isinstance(inside, int) else len(inside))
        self.dom = self.cod = None
        cat.Ob.__init__(self, type(self).__name__)

    def __setstate__(self, state: dict):
        if "n" not in state:
            state = {"n": len(state["_objects"])}
        uncolour_state(state)
        state.setdefault("name", type(self).__name__)
        cat.Ob.__setstate__(self, state)

    @property
    def inside(self):
        return self.n * (1, )

    def tensor(self, *others: "Nat") -> "Nat":
        """
        The sum of natural numbers of one level, as the tensor of types is,
        see :meth:`Ty.tensor`.

        Example
        -------
        >>> from discopy import braided
        >>> assert braided.Nat(1) @ braided.Nat(2) == braided.Nat(3)
        >>> Nat(1) @ braided.Nat(2)
        Traceback (most recent call last):
        ...
        TypeError: Expected a type of monoidal.Ty, got one of braided.Ty \
instead.
        """
        if any(not isinstance(other, Ty) for other in others):
            return NotImplemented  # This allows whiskering on the left.
        numbers = (self, *map(self.ar.cast, others))
        return self.ar(sum(number.n for number in numbers))

    then = tensor

    def __repr__(self):
        return factory_name(type(self)) + f"({self.n})"

    def __str__(self):
        name = type(self).__qualname__
        if "<locals>" in name:
            name = type(self).__name__
        return f"{name}({self.n})"

    def __eq__(self, other):
        return isinstance(other, self.ar) and self.n == other.n

    def __hash__(self):
        return hash(repr(self))

    def __pow__(self, n_times):
        return self.ar(index(n_times) * self.n)

    def delay(self, n_steps: int = 1) -> Self:
        """
        The identity: a type whose atoms are not wires has no time step, see
        :class:`~discopy.feedback.monoidal.Ty`.

        Parameters:
            n_steps : The number of time steps to delay.

        Example
        -------
        >>> assert Nat(2).delay() == Nat(2)
        """
        del n_steps
        return self

    def to_tree(self):
        return {"factory": factory_name(type(self)), "n": self.n}

    @classmethod
    def from_tree(cls, tree):
        return cls(tree["n"])


@category
class Dim(Ty):
    """
    A dimension is a tuple of natural numbers
    with product ``@`` and unit ``Dim(1)``: ``Dim(0)`` is the empty set,
    a tensor on it has no entry.

    Example
    -------
    >>> Dim(1) @ Dim(2) @ Dim(3)
    Dim(2, 3)
    >>> from discopy.utils import dumps, loads
    >>> assert loads(dumps(Dim(2, 3))) == Dim(2, 3)
    """
    Atom, Nat = int, Nat
    Box = None
    """ No generator of one colour is named, so there is no canonical
    instance of a law, see :meth:`~discopy.testable.Axiom.canonical`. """

    @classmethod
    def generator_strategy(cls, *, dom=None, cod=None):
        """ Generate the dimensions of one wire, two or three. """
        # pylint: disable=unused-argument  # a Dim has one colour
        from hypothesis import strategies as st

        return st.integers(2, 3).map(cls)

    def __init__(self, *inside: int, dom=None, cod=None, _scan=True, **kwargs):
        inside = tuple(kwargs.pop("inside", inside))
        if kwargs:
            raise TypeError(f"Unexpected keyword arguments: {list(kwargs)}.")
        for dim in inside:
            assert_isinstance(dim, int)
            if dim < 0:
                raise ValueError(
                    f"Expected a non-negative dimension, got {dim}.")
        inside = tuple(dim for dim in inside if dim != 1)
        cat.FreeCategory.__init__(self, inside, dom, cod, _scan=False)
        cat.Ob.__init__(self, type(self).__name__)

    def __getitem__(self, key: int | slice) -> Self:
        if isinstance(key, slice):
            return self.ar(*self.inside[key])
        return self.ar(self.inside[key])

    def __repr__(self):
        return f"Dim({', '.join(map(repr, self.inside)) or '1'})"

    __str__ = __repr__

    @property
    def drawing_name(self) -> str:
        """
        The label of a wire of this dimension in a drawing: its numbers,
        without the ``Dim`` that :meth:`__repr__` prints.

        >>> Dim(4).drawing_name, Dim(4, 4).drawing_name, Dim(1).drawing_name
        ('4', '4, 4', '1')
        """
        return ", ".join(map(str, self.inside)) or "1"

    delay = Nat.delay

    def to_tree(self) -> dict:
        return {"factory": factory_name(type(self)),
                "inside": list(self.inside)}

    @classmethod
    def from_tree(cls, tree: dict) -> "Dim":
        return cls(*tree["inside"])


class Layer(cat.Box, ColouredMonoid):
    """
    A layer is a tensor product of boxes and plumbing, i.e. non-empty types.

    Parameters:
        inside : Boxes and plumbing, with at least one box.
        normalise : Whether to type check the components and normalise them,
            i.e. remove empty plumbing and tensor consecutive types. The
            methods below build layers that satisfy this by construction and
            pass ``False``, which skips every pass over ``inside`` so that
            tensoring ``n`` layers takes linear rather than quadratic time.
    """
    @property
    def has_dagger(self) -> bool:
        """
        Whether each box of the layer has a dagger.

        >>> from discopy.closed.monoidal import Box, Ty
        >>> f = Box("f", Ty("x"), Ty("y"))
        >>> assert f.inside[0].has_dagger
        >>> assert not f.curry().inside[0].has_dagger
        """
        return all(box.has_dagger for box in self.boxes)

    ob = Ty
    then_is_tensor = ColouredMonoid.then_is_tensor.inapplicable(
        messages.LAYERS_DO_NOT_MONOID)

    def __setstate__(self, state):
        if "boxes_or_types" not in state:
            state["boxes_or_types"] = tuple(
                state[key] for key in ["_left", "_box", "_right"])
            del state["_left"], state["_box"], state["_right"]
        state["boxes_or_types"] = type(self).normalise(
            state["boxes_or_types"])
        super().__setstate__(state)
        for key in [key for key in vars(self) if isinstance(
                getattr(type(self), key, None), cached_property)]:
            delattr(self, key)

    def __init__(self, *inside: "Ty | Box", normalise: bool = True):
        if normalise:
            type(self).check(inside)
            inside = type(self).normalise(inside)
        self.boxes_or_types = tuple(inside)
        if normalise and not self.boxes:
            raise ValueError(messages.LAYERS_MUST_HAVE_A_BOX)

    data, is_dagger = None, False

    @classmethod
    def id(cls, dom: Ty | None = None) -> "Layer":
        """
        There is no identity layer: a layer has at least one box, and a
        layer of empty plumbing would denote the identity diagram, which is
        the empty sequence of layers rather than a one-element one.

        Whiskering merges a type into the boundary instead, see
        :meth:`tensor`.
        """
        raise ValueError(messages.LAYERS_MUST_HAVE_A_BOX)

    def then(self, *others: cat.Arrow) -> cat.Arrow:
        """
        Layers do not compose with layers: a diagram is the sequence of its
        layers, so it is diagrams that compose, e.g. ``f >> g`` and not
        ``Layer(f) >> Layer(g)``. Identities compose as in :mod:`cat`.

        Parameters:
            others : The arrows to compose.

        Raises:
            AxiomError : When the composite would hold two layers, saying to
                compose diagrams instead.

        Example
        -------
        >>> X = Ty("X")
        >>> f = Box("f", X, X)
        >>> Layer(f) >> Layer(f)
        Traceback (most recent call last):
        ...
        discopy.utils.AxiomError: Compose diagrams, not layers: f >> f.
        >>> assert (Layer(f) >> cat.Arrow.id(X)).inside == (Layer(f), )
        """
        result = cat.Arrow.then(self, *others)
        if sum(isinstance(box, Layer) for box in result.inside) > 1:
            raise AxiomError(messages.LAYERS_DO_NOT_COMPOSE.format(
                " >> ".join(map(str, result.inside))))
        return result

    def __rrshift__(self, other: cat.Arrow) -> cat.Arrow:
        """
        The composite ``other >> self``, called before ``other``'s own for an
        arrow of :mod:`cat`, so that it cannot hold another layer either.

        Example
        -------
        >>> X = Ty("X")
        >>> f = Box("f", X, X)
        >>> cat.Arrow.id(X) >> Layer(f) >> Layer(f)
        Traceback (most recent call last):
        ...
        discopy.utils.AxiomError: Compose diagrams, not layers: f >> f.
        """
        return Layer.then(other, self) if isinstance(other, cat.Arrow)\
            else NotImplemented

    __lshift__ = __rrshift__

    @classmethod
    def unit(cls, colour: Colour | None = None) -> Ty:
        """
        The unit of the layer product, i.e. the empty type on a colour.

        A layer has at least one box, so the unit is not one: it lands in the
        types rather than in the layers, which :meth:`tensor` accepts.

        Example
        -------
        >>> X = Ty("X")
        >>> f = Box("f", X, X)
        >>> unit, layer = Layer.unit(), Layer(f)
        >>> assert unit @ layer == layer == layer @ unit
        """
        return cls.ob.unit(colour)

    @cached_property
    def inside(self):
        return (self, )

    @cached_property
    def name(self):
        return " @ ".join(map(str, self.boxes_or_types))

    @cached_property
    def dom(self):
        pieces = [x if isinstance(x, Ty) else x.dom
                  for x in self.boxes_or_types]
        return pieces[0][:0].tensor(*pieces)

    @cached_property
    def cod(self):
        pieces = [x if isinstance(x, Ty) else x.cod
                  for x in self.boxes_or_types]
        return pieces[0][:0].tensor(*pieces)

    plumbing: type | tuple[type, ...] = Ty

    @staticmethod
    def check(inside):
        """
        Check that the components are types and boxes whose domains and
        codomains tensor, and whose :attr:`~Diagram.locations` are pairwise
        disjoint: one linear pass comparing the colours of each adjacent pair
        on both rows and accumulating the locations of its boxes.
        """
        seen: set[str] = set()
        for value in inside:
            assert_isinstance(value, (Ty, Box))
            if isinstance(value, Box):
                shared = seen & value.locations
                if shared:
                    raise AxiomError(messages.LAYERS_SHARED_LOCATIONS.format(
                        ", ".join(sorted(shared))))
                seen |= value.locations
        rows = [(x, x) if isinstance(x, Ty) else (x.dom, x.cod)
                for x in inside]
        for (dom, cod), (dom_, cod_) in zip(rows, rows[1:]):
            if dom.cod != dom_.dom:
                raise AxiomError(messages.NOT_COMPOSABLE.format(
                    dom, dom_, dom.cod, dom_.dom))
            if cod.cod != cod_.dom:
                raise AxiomError(messages.NOT_COMPOSABLE.format(
                    cod, cod_, cod.cod, cod_.dom))

    @classmethod
    def is_plumbing_box(cls, value: Ty | Box) -> bool:
        """
        Whether a component of a layer is plumbing other than a type, e.g. a
        :class:`~discopy.symmetric.Permutation` in a symmetric layer, none in
        a monoidal one.

        Parameters:
            value : The component of a layer.
        """
        return isinstance(value, cls.plumbing) and not isinstance(value, Ty)

    @classmethod
    def is_plumbing_component(cls, value: Ty | Box) -> bool:
        """
        Whether a component of a layer is plumbing, i.e. a type or a box of
        plumbing, see :meth:`is_plumbing_box`.

        Parameters:
            value : The component of a layer.
        """
        return isinstance(value, Ty) or cls.is_plumbing_box(value)

    @classmethod
    def normalise(cls, inside):
        """
        The canonical word of boxes and non-empty plumbing: either we append or
        we tensor with the last element. Identity plumbing is read as its type,
        so a layer whose only component is an identity permutation raises the
        same :class:`ValueError` as a layer without a box; a box being
        unpickled has no data yet, hence is not an identity. Plumbing that
        tensors into an identity, e.g. a spider with one leg on each side,
        leaves its type behind, and any other diagram leaves the two apart. A
        type of another level than the boxes raises, see :meth:`Ty.cast`.
        """
        result, inside = [], tuple(
            value.dom if cls.is_plumbing_box(value)
            and getattr(value, "is_identity", False) else value
            for value in inside)
        ob = next((x.ob for x in inside if isinstance(x, Box)), None)
        for x in inside:
            if ob is not None and isinstance(x, Ty):
                ob.cast(x)
        for value in (x for x in inside if not isinstance(x, Ty) or x):
            if not result or not cls.is_plumbing_component(value)\
                    or not cls.is_plumbing_component(result[-1]):
                result.append(value)
                continue
            merged = result[-1] @ value
            if isinstance(merged, (Ty, Box)):
                result[-1] = merged
            elif not merged.inside:
                result[-1] = merged.dom
            else:
                result.append(value)
        return tuple(result)

    def __iter__(self):
        for box_or_typ in self.boxes_or_types:
            yield box_or_typ

    @property
    def boxes(self):
        return [
            box_or_typ for box_or_typ in self.boxes_or_types
            if isinstance(box_or_typ, Box)]

    @property
    def locations(self) -> frozenset[str]:
        """
        The locations of a layer, i.e. the union of those of its boxes,
        which are pairwise disjoint.

        >>> X = Ty("X")
        >>> f = Box("f", X, X, locations={"io"})
        >>> g = Box("g", X, X, locations={"mem"})
        >>> assert Layer(Ty(), f, X, g, Ty()).locations == {"io", "mem"}
        >>> Layer(Ty(), f, X, f, Ty())
        Traceback (most recent call last):
            ...
        discopy.utils.AxiomError: Boxes in the same layer must have \
disjoint locations, got shared locations: io.
        """
        return frozenset().union(*(box.locations for box in self.boxes))

    def atoms(self) -> list:
        """ The atoms of a layer: those of its boxes and types. """
        return [atom for box_or_typ in self.boxes_or_types
                for atom in box_or_typ.atoms()]

    @property
    def size(self):
        return sum(box.size for box in self.boxes)

    def __getitem__(self, key):
        return self.boxes_or_types[key]

    def __eq__(self, other):
        return isinstance(other, type(self)) and tuple(self) == tuple(other)

    def __hash__(self):
        return hash(tuple(self))

    def __repr__(self):
        return factory_name(type(self))\
            + f"({', '.join(map(repr, self))})"

    def tensor(self, *others: "Ty | Box | Layer") -> "Layer":
        """
        Tensor more layers on the right, normalising each common boundary.

        A type is merged into the boundary rather than embedded as a layer,
        so that whiskering never builds one out of empty plumbing.

        Parameters:
            others : The types, boxes or layers to tensor on the right.

        Example
        -------
        >>> X = Ty("X")
        >>> f, g, h = (Box(name, X, X) for name in "fgh")
        >>> assert Layer(f).tensor(Layer(g), Layer(h)) == Layer(f, g, h)
        >>> assert Layer(f).tensor(X, Layer(g)) == Layer(f, X, g)
        """
        factory = type(self)
        inside = list(self.boxes_or_types)
        seen = set(self.locations)
        for other in others:
            if not isinstance(other, (factory, self.ob)):
                other = factory(other, normalise=False)
            if isinstance(other, factory):
                shared = seen & other.locations
                if shared:
                    raise AxiomError(messages.LAYERS_SHARED_LOCATIONS.format(
                        ", ".join(sorted(shared))))
                seen |= other.locations
            pieces = (other, ) if isinstance(other, self.ob)\
                else other.boxes_or_types
            factory.check((inside[-1], pieces[0]))
            inside[-1:] = [
                *factory.normalise((inside[-1], pieces[0])), *pieces[1:]]
        return factory(*inside, normalise=False)

    def __rmatmul__(self, other):
        if not isinstance(other, (type(self), self.ob)):
            other = type(self)(other, normalise=False)
        if isinstance(other, self.ob):
            type(self).check((other, self[0]))
            return type(self)(
                *type(self).normalise((other, self[0])), *self[1:],
                normalise=False)
        return other.tensor(self)  # ty: ignore[invalid-argument-type]

    @property
    def free_symbols(self) -> "set[sympy.Symbol]":
        return {x for box in self.boxes for x in box.free_symbols}

    def subs(self, *args) -> "Layer":
        return type(self)(*(
            x if self.is_plumbing_component(x) else x.subs(*args)
            for x in self),
            normalise=False)

    @property
    def is_generator(self):
        return len(self.boxes_or_types) == 1\
            and isinstance(self.boxes_or_types[0], Box)

    @property
    def is_plumbing(self) -> bool:
        """
        Whether the layer plumbs its wires non-trivially, i.e. one of its
        plumbing components is a box rather than a type, see
        :meth:`is_plumbing_box`.

        >>> from discopy.symmetric import Ty, Box, Layer, Permutation
        >>> X, Y = map(Ty, "XY")
        >>> assert Layer(Permutation(X @ Y, [1, 0])).is_plumbing
        >>> assert not Layer(X, Box("f", X, Y), Y).is_plumbing
        """
        return any(map(self.is_plumbing_box, self))

    @property
    def generator(self):
        return self.boxes_or_types[0] if self.is_generator else None

    def dagger(self) -> "Layer":
        return type(self)(*(
            x if isinstance(x, Ty) else x.dagger() for x in self),
            normalise=False)

    @property
    def boxes_and_offsets(self) -> "list[tuple[Box, int]]":
        """
        The offsets of each box inside the layer.

        Example
        -------
        >>> A, B, C, D, E = map(Ty, "ABCDE")
        >>> f, g = Box("f", A, B), Box("g", C, D)
        >>> assert Layer(E, f, E, g, E).boxes_and_offsets == [(f, 1), (g, 3)]
        """
        result, offset = [], 0
        for box_or_typ in self.boxes_or_types:
            if isinstance(box_or_typ, Ty):
                offset += len(box_or_typ)
            else:
                result.append((box_or_typ, offset))
                offset += len(box_or_typ.cod)
        return result

    def fuse(self, other: "Layer") -> "Diagram | None":
        """
        The composite of two layers of plumbing alone as a diagram of at most
        one layer, ``None`` when either has a generator.

        The :attr:`~Diagram.Plumbing` of their diagrams, when it is
        not ``None``, reads each layer with ``from_layer``, which gives
        ``None`` on a layer with a generator, composes them with
        ``compose``, and the composite stays one generator when it unfolds
        into one layer with ``to_generators``. Otherwise each layer is one
        piece of plumbing, which fuses with its own ``fuse``, e.g.
        :meth:`~discopy.symmetric.Permutation.fuse`.

        Parameters:
            other : The layer below.

        Example
        -------
        >>> from discopy.braided import Ty, Layer, Braid, BraidWord
        >>> X, Y, Z = map(Ty, "XYZ")
        >>> layer0, layer1 = Layer(Braid(X, Y), Z), Layer(Y, Braid(X, Z))
        >>> assert layer0.fuse(layer1) == BraidWord(X @ Y @ Z, [1, 2])
        >>> assert not layer0.fuse(Layer(Braid(X, Y)[::-1], Z)).inside
        """
        assert_iscomposable(self, other)
        ar = (self.boxes + other.boxes)[0].ar
        factory = ar.Plumbing
        if factory is None:
            if len(self.boxes_or_types) == 1 == len(other.boxes_or_types)\
                    and self.is_plumbing and other.is_plumbing:
                return self.boxes_or_types[0].fuse(other.boxes_or_types[0])
            return None
        first, second = factory.from_layer(self), factory.from_layer(other)
        if first is None or second is None:
            return None
        value = first.compose(second)
        if value.is_identity:
            return ar.id(value.dom)
        unfolded = value.to_generators()
        return unfolded if len(unfolded.inside) == 1 else value

    def merge(self, other: "Layer", fuse: bool = True) -> "Layer":
        """
        Merge two layers into one or raise :class:`AxiomError`,
        used by :meth:`Diagram.foliation`: two layers merge when their
        composite is one layer up to interchangers alone, whatever rewrites
        the level of the diagram adds, e.g. a snake is never yanked.

        Parameters:
            other : The other layer with which to merge.
            fuse : Whether to fuse plumbing, see :meth:`fuse`.

        Example
        -------
        >>> A, B, C, D, E = map(Ty, "ABCDE")
        >>> f, g = Box("f", A, B), Box("g", C, D)
        >>> layer0 = Layer(E,  f,  E @ C @ E)
        >>> layer1 = Layer(E @ B @ E,  g,  E)
        >>> assert layer0.merge(layer1) == Layer(E, f, E, g, E)

        Two layers of plumbing alone merge by fusing it, see :meth:`fuse`,
        e.g. two permutations into one, and raise when they fuse to the
        identity, which is no layer.

        >>> from discopy.symmetric import Layer, Permutation, Ty
        >>> X, Y, Z = map(Ty, "XYZ")
        >>> layer0 = Layer(Permutation(X @ Y @ Z, [1, 0, 2]))
        >>> layer1 = Layer(Permutation(Y @ X @ Z, [0, 2, 1]))
        >>> assert layer0.merge(layer1) == Layer(
        ...     Permutation(X @ Y @ Z, [1, 2, 0]))
        """
        fused = self.fuse(other) if fuse else None
        if fused is not None:
            if len(fused.inside) != 1:
                raise AxiomError(messages.NOT_MERGEABLE.format(self, other))
            return type(self)(*fused.inside[0])
        if self.locations & other.locations:
            raise AxiomError(messages.NOT_MERGEABLE.format(self, other))
        staircases = self.boxes[0].ar(
            (self, other), self.dom, other.cod).to_staircases()
        try:
            diagram = Diagram.normal_form(
                staircases, normalize=Diagram.normalize)
        except NotImplementedError as exception:  # Eckmann-Hilton argument.
            diagram = exception.last_step
        boxes_or_types, offset = [self.dom[:0]], 0
        for layer, box, box_offset in zip(
                diagram.inside, diagram.boxes, diagram.offsets):
            if box_offset < offset:
                raise AxiomError(
                    messages.NOT_MERGEABLE.format(self, other))
            boxes_or_types[-1] @= layer.dom[offset:box_offset]
            boxes_or_types += [box, box.cod[len(box.cod):]]
            offset = box_offset + len(box.cod)
        boxes_or_types[-1] @= diagram.cod[offset:]
        return type(self)(*boxes_or_types)

    def lambdify(self, *symbols, **kwargs):
        return lambda *xs: type(self)(*(
            x if self.is_plumbing_component(x)
            else x.lambdify(*symbols, **kwargs)(*xs) for x in self),
            normalise=False)

    def to_tree(self) -> dict:
        return dict(factory=factory_name(type(self)),
                    inside=[x.to_tree() for x in self])

    @classmethod
    def from_tree(cls, tree: dict) -> "Layer":
        return cls(*(map(from_tree, tree["inside"])))


@category
class Diagram(cat.Arrow, CMonMonoidalCategory, RichDisplay):
    """
    A diagram is a tuple of composable layers :code:`inside` with a pair of
    types :code:`dom` and :code:`cod` as domain and codomain.

    Parameters:
        inside : The layers of the diagram.
        dom : The domain of the diagram, i.e. its input.
        cod : The codomain of the diagram, i.e. its output.

    Attributes:
        draw_left_to_right : Whether the diagrams of the class are drawn left
            to right rather than top to bottom, a property of the category
            rather than of any diagram: see :class:`Box` for diagrams of
            one direction drawn as the args of a box of another.

    .. admonition:: Summary

        .. autosummary::

            tensor
            boxes
            offsets
            draw
            interchange
            normalize
            normal_form
    """
    interchanging = MonoidalCategory.interchanging.failing(
        messages.NO_PLANAR_NORMAL_FORM)
    dagger_monoidality = MonoidalCategory.dagger_monoidality.failing(
        messages.NO_PLANAR_NORMAL_FORM)

    Box: ClassVar[type["Box"]]
    Sum: ClassVar[type["Sum"]]
    Functor: ClassVar[type["Functor"]]
    draw_left_to_right: ClassVar[bool] = False
    ob = Factory(Ty)
    Layer = Factory(Layer)

    def __setstate__(self, state):
        if "inside" not in state:  # Backward compatibility
            state |= {
                "dom": state["_dom"], "cod": state["_cod"],
                "inside": tuple(state["_layers"])}
        for key in ("dom", "cod"):
            if key in state:
                self.ob.cast(state[key])  # raises on another level
        factory = type(self).Layer
        for layer in state.get("inside", ()):
            if type(layer) is not factory and issubclass(factory, type(layer)):
                # pickled before its level had a layer, which it may still be
                # unpickling, i.e. a box is in its own layer: only its class
                layer.__class__ = factory
        super().__setstate__(state)

    def __init__(
            self, inside: tuple[Layer, ...],  # ty: ignore[invalid-type-form]
            dom: Ty, cod: Ty, _scan=True):
        inside = tuple(inside)
        if _scan:
            for layer in inside:
                assert_isinstance(layer, Layer)
                if not layer.boxes:
                    raise ValueError(messages.LAYERS_MUST_HAVE_A_BOX)
        super().__init__(inside, dom, cod, _scan=_scan)

    @classmethod
    def cast_ob(cls, x):
        """
        Turn a boundary argument into a type of ``cls.ob``: a type of
        another level raises, see :meth:`Ty.cast`.

        Example
        -------
        >>> from discopy import braided
        >>> X = braided.Ty("X")
        >>> assert braided.Braid(X, X).dom == X @ X
        >>> braided.Braid(Ty("X"), Ty("X"))
        Traceback (most recent call last):
        ...
        TypeError: Expected a type of braided.Ty, got one of monoidal.Ty \
instead.
        """
        if not isinstance(x, Ty):
            return super().cast_ob(x)
        return cls.ob.cast(x)

    @classproperty
    # pylint: disable-next=no-self-argument  # a property of the class
    def structural_boxes(cls) -> tuple[type["Box"], ...]:
        """
        The structural boxes of the free category, i.e. the box classes
        among its factories that draw themselves with a ``strategy`` of
        their own rather than that of its :attr:`Box` or of a base of it,
        e.g.
        :class:`~discopy.braided.Braid` for
        :attr:`Diagram.Braid <discopy.braided.Diagram.Braid>`. A box class of
        another category, e.g. the braid a symmetric diagram inherits from
        a balanced one, and a factory that is a method rather than a class
        are left out. The laws :meth:`generation` and
        :meth:`box_transparency` check each of them.

        Example
        -------
        >>> assert Diagram.structural_boxes == ()
        >>> from discopy import braided, symmetric
        >>> assert braided.Diagram.structural_boxes == (braided.Braid, )
        >>> assert braided.Braid not in symmetric.Diagram.structural_boxes
        """
        names = {
            name: None
            # pylint: disable-next=no-member  # a class has a __mro__
            for base in reversed(cls.__mro__)
            for name, value in vars(base).items()
            if name[:1].isupper() and isinstance(value, (type, Factory))}
        free = {
            vars(base)["strategy"].__func__ for base in cls.Box.__mro__
            if isinstance(vars(base).get("strategy"), classmethod)}
        return tuple(dict.fromkeys(
            factory for factory in map(partial(getattr, cls), names)
            if isinstance(factory, type) and issubclass(factory, cls)
            and factory.strategy.__func__ not in free))

    @axiom
    def generation(cls, box: Generated[Self]) -> AbstractEquation[Self]:
        """
        A box that a generator builds is the conclusion of its rule on its
        premises, up to the laws of the category, see
        :class:`~discopy.testable.Generator`: it has the boundary the rule
        concludes, e.g. the braid of ``x`` and ``y`` goes from ``x @ y`` to
        ``y @ x``. A daggered box is the dagger of the conclusion, e.g. the
        inverse twist, and a box that concludes no rule is its own.
        """
        rule = getattr(box, "rule", None)
        if rule is None:
            return cls.Equation(box, box)
        if box.is_dagger:
            return cls.Equation(rule(**box.dagger().premises).dagger(), box)
        return cls.Equation(rule(**box.premises), box)

    @axiom
    def box_transparency(
            cls, box: Generated[Self]
    ) -> AbstractEquation[tuple[type[Self], Self]]:
        """
        A box that a factory builds, of the same class, reads back from its
        representation, its pickle, its deep copy, its tree and the JSON of
        its tree, whatever the laws of the diagrams of its category, e.g.
        the string of a copy-discard diagram splitting its layers, say of them.
        """
        environment = type(box).environment()
        return AbstractEquation(*((type(term), term) for term in (
            box, eval(repr(box), environment),  # pylint: disable=eval-used
            pickle.loads(pickle.dumps(box)), deepcopy(box),
            from_tree(box.to_tree()), loads(dumps(box)))))

    @property
    def size(self):
        return sum(box.size for box in self.inside)

    @property
    def is_plumbing(self) -> bool:
        """
        Whether one of the layers plumbs its wires non-trivially, see
        :meth:`Layer.is_plumbing`.

        >>> from discopy.symmetric import Ty, Box, Swap
        >>> X = Ty("X")
        >>> assert (Box("f", X, X) @ X >> Swap(X, X)).is_plumbing
        >>> assert not (Box("f", X, X) @ X).is_plumbing
        """
        return any(layer.is_plumbing for layer in self.inside)

    @property
    def is_generator(self):
        """ Whether a `Diagram` is a generator, i.e. a single box. """
        return len(self) == 1 and self.inside[0].is_generator

    @property
    def generator(self):
        """ The single box in a generator `Diagram`. """
        return self.inside[0].generator if self.is_generator else None

    @classmethod
    def from_callable(
            cls, dom: Ty, cod: Ty) -> "Callable[[Callable], Diagram]":
        """
        Define a diagram using the standard syntax for Python functions.

        Note that we can specify the offset as argument.

        Example
        -------
        >>> X = Ty("X")
        >>> cup, cap = Box("cup", X @ X, Ty()), Box("cap", Ty(), X @ X)
        >>> @Diagram.from_callable(X, X)
        ... def snake(left):
        ...     middle, right = cap(offset=1)
        ...     cup(left, middle)
        ...     return right
        >>> snake.draw(doctest="docs/_static/monoidal/diagramize.svg")

        .. image:: /_static/monoidal/diagramize.svg
            :align: center
        """
        def decorator(func):
            graph = cospan.hypergraph.Hypergraph[
                cls.ar].from_callable(dom, cod)(func)
            return graph.to_diagram()

        return decorator

    def tensor(self, *others: "Diagram") -> "Diagram":
        """
        Parallel composition, called using :code:`@`.

        Parameters:
            others : The other diagrams to tensor.

        Important
        ---------
        The definition of tensor is biased to the left, i.e.::

            self @ other == self @ other.dom >> self.cod @ other

        Each layer of the ``i``-th diagram is whiskered by the codomains of
        the diagrams before it and the domains of those after it. A layer
        whose plumbing whiskers into the identity, e.g. a hypergraph spider
        with one leg on each side, has no box left and is dropped, since the
        identity is the empty sequence of layers.

        Example
        -------
        >>> X, Y, Z, W = map(Ty, "XYZW")
        >>> f0, f1 = Box("f0", X, Y), Box("f1", Z, W)
        >>> assert f0 @ f1 == f0.tensor(f1) == f0 @ Id(Z) >> Id(Y) @ f1
        >>> assert f0 @ f1 @ f0 == f0.tensor(f1, f0)

        >>> (f0 @ f1).draw(
        ...     doctest="docs/_static/monoidal/tensor-example.svg")

        .. image:: /_static/monoidal/tensor-example.svg
            :align: center
        """
        if not others:
            return self
        for other in others:
            if isinstance(other, Sum):
                return self.Sum((self, )).tensor(*others)
            assert_isinstance(other, self.ar)
            assert_isinstance(self, other.ar)
        suffixes = [others[-1].dom]
        for other in reversed(others[:-1]):
            suffixes.append(other.dom @ suffixes[-1])
        dom, prefix, inside = self.dom @ suffixes[-1], None, []
        for diagram in (self, ) + others:
            suffix = suffixes.pop() if suffixes else None
            if prefix and suffix:
                whiskered = (
                    prefix @ layer @ suffix for layer in diagram.inside)
            elif prefix:
                whiskered = (prefix @ layer for layer in diagram.inside)
            elif suffix:
                whiskered = (layer @ suffix for layer in diagram.inside)
            else:
                whiskered = diagram.inside
            inside += [layer for layer in whiskered if layer.boxes]
            prefix = diagram.cod if prefix is None else prefix @ diagram.cod
        return self.ar(tuple(inside), dom, prefix, _scan=False)

    @property
    def boxes(self) -> "list[Box]":
        """ The boxes in each layer of the diagram. """
        return [box for layer in self.inside for box in layer.boxes]

    @property
    def locations(self) -> frozenset[str]:
        """
        The locations of a diagram, i.e. the union of those of its boxes:
        the names of the effects it has. A diagram is graded by the powerset
        of the names, as in the monoidal categories graded by a partial
        commutative monoid of :cite:t:`EarnshawNesterRoman26`: two boxes
        interchange when their locations are disjoint, and a box with none
        is central, see :attr:`is_central`. With one location for every
        effectful box, this is the free effectful category of
        :cite:t:`RomanSobocinski25`, each location a runtime wire.

        Example
        -------
        >>> X = Ty("X")
        >>> f, g = Box("f", X, X, locations={"io"}), Box("g", X, X)
        >>> assert (f @ g).locations == {"io"} and not g.locations
        """
        return frozenset().union(*(
            getattr(box, "locations", ()) for box in self.boxes))

    @property
    def is_central(self) -> bool:
        """
        Whether the diagram has no location, so that it interchanges with
        every diagram. This is sound but not complete: a diagram with
        locations may still be central, e.g. an effect followed by its
        inverse.

        >>> X = Ty("X")
        >>> assert Box("f", X, X).is_central
        >>> assert not Box("f", X, X, locations={"io"}).is_central
        """
        return not self.locations

    @property
    def offsets(self) -> list[int]:
        """ The offset of a box is the length of the type on its left. """
        return [
            offset
            for layer in self.inside
            for _, offset in layer.boxes_and_offsets]

    @property
    def width(self):
        """
        The width of a diagram, i.e. the maximum number of parallel wires.

        Example
        -------
        >>> X = Ty("X")
        >>> f = Box("f", X, X ** 4)
        >>> diagram = f @ X ** 2 >> X ** 2 @ f.dagger()
        >>> assert diagram.width == 6 and Diagram.id(X ** 2).width == 2
        """
        return max(
            len(self.dom),
            max((len(layer.cod) for layer in self), default=0))

    def encode(self) -> "tuple[Ty, list[list[tuple[Box, int]]]]":
        """
        Compact encoding of a diagram as its domain and its layers, each the
        list of its boxes with their offsets, see
        :attr:`Layer.boxes_and_offsets`: the offset of a box is the length of
        the type on its left, the boxes on its left counted by their
        codomain, so that flattening the layers gives the offsets of
        :meth:`to_staircases`.

        Example
        -------
        >>> X, Y, Z, W = map(Ty, "XYZW")
        >>> f0, f1, g = Box("f0", X, Y), Box("f1", Z, W), Box("g", Y @ W, Y)
        >>> diagram = f0 @ f1 >> g
        >>> dom, layers = diagram.encode()
        >>> assert dom == X @ Z
        >>> assert layers == [[(f0, 0)], [(f1, 1)], [(g, 0)]]
        >>> assert diagram == Diagram.decode(*diagram.encode())
        >>> diagram.draw(doctest="docs/_static/monoidal/arrow-example.svg")

        .. image:: /_static/monoidal/arrow-example.svg
            :align: center

        A layer with several boxes, as :meth:`foliation` makes, is one list:

        >>> foliated = diagram.foliation()
        >>> assert foliated.encode()[1] == [[(f0, 0), (f1, 1)], [(g, 0)]]
        >>> assert foliated == Diagram.decode(*foliated.encode())
        """
        return self.dom, [layer.boxes_and_offsets for layer in self.inside]

    @classmethod
    def decode(
            cls,
            dom: Ty,
            boxes_and_offsets: Iterable[
                "tuple[Box, int] | list[tuple[Box, int]]"] | None = None,
            boxes: "list[Box] | None" = None,
            offsets: list[int] | None = None,
            cod: Ty | None = None) -> "Diagram":
        """
        Turn a domain and layers of boxes and offsets into a diagram, the
        inverse of :meth:`encode`.

        Parameters:
            dom : The domain of the diagram.
            cod : The codomain of the diagram.
            boxes_and_offsets : The layers of the diagram, each a list of
                ``(box, offset)`` as :meth:`encode` writes them, or a single
                ``(box, offset)`` for a layer with one box.
            boxes : The list of boxes, one per layer.
            offsets : The list of offsets, one per layer.

        Example
        -------
        >>> X, Y, Z, W = map(Ty, "XYZW")
        >>> f, g = Box("f", X, Y), Box("g", Z, W)
        >>> assert f @ Z >> Y @ g == Diagram.decode(
        ...     dom=X @ Z, cod=Y @ W, boxes=[f, g], offsets=[0, 1])
        >>> assert f @ Z >> Y @ g == Diagram.decode(X @ Z, [(f, 0), (g, 1)])
        >>> assert (f @ g).foliation() == Diagram.decode(
        ...     X @ Z, [[(f, 0), (g, 1)]])

        Note
        ----
        If ``boxes_and_offsets is None``
        then we set it to ``zip(boxes, offsets)``.
        """
        if boxes_and_offsets is None:
            if boxes is None or offsets is None:
                raise ValueError(messages.MISSING_BOXES_AND_OFFSETS)
            boxes_and_offsets = zip(boxes, offsets)
        diagram = cls.id(dom)
        for layer in boxes_and_offsets:
            is_pair = layer and not isinstance(layer[0], tuple | list)
            pairs = cast(
                "list[tuple[Box, int]]", [layer] if is_pair else layer)
            diagram = diagram >> cls.decode_layer(diagram.cod, pairs)
        if cod is not None:
            assert_iscomposable(diagram, cls.id(cod))
        return diagram

    @classmethod
    def decode_layer(
            cls, dom: Ty, boxes_and_offsets: "list[tuple[Box, int]]"
    ) -> "Diagram":
        """
        The diagram of one layer, given its domain and its boxes with their
        offsets as :attr:`Layer.boxes_and_offsets` writes them.

        Parameters:
            dom : The domain of the layer.
            boxes_and_offsets : The boxes of the layer, left to right.

        Example
        -------
        >>> X, Y = map(Ty, "XY")
        >>> f, g = Box("f", X, Y), Box("g", X, Y)
        >>> layer = Diagram.decode_layer(X @ X @ X, [(f, 0), (g, 2)])
        >>> assert layer.inside == (Layer(f, X, g), )
        >>> assert Diagram.decode_layer(X @ X, [(g, 1)]) == X @ g
        """
        if len(boxes_and_offsets) == 1:
            (box, offset), = boxes_and_offsets
            return dom[:offset] @ box @ dom[offset + len(box.dom):]
        inside, position, end = [], 0, 0
        for box, offset in boxes_and_offsets:
            if offset < end:
                raise ValueError(messages.OVERLAPPING_BOXES.format(
                    box, offset, end))
            inside += [dom[position:position + offset - end], box]
            position += offset - end + len(box.dom)
            end = offset + len(box.cod)
        layer = cls.Layer(*inside, dom[position:])
        return cls((layer, ), layer.dom, layer.cod)

    def unfold(self) -> Diagram:
        """
        The diagram with each :class:`~discopy.cat.FunctorBox` replaced by
        the image of its arg, see :meth:`~discopy.cat.Arrow.unfold`, one box
        a layer, the diagram itself when it has none.

        >>> X = Ty("X")
        >>> f = Box("f", X, X)
        >>> F = Functor(lambda x: x @ x, {f: f @ f})
        >>> assert (X @ F[f] >> f @ X @ X).unfold()\\
        ...     == X @ f @ X >> X @ X @ f >> f @ X @ X
        >>> G = Functor(lambda x: x @ x, {f: (f @ f).foliation()})
        >>> assert all(
        ...     len(layer.boxes) == 1 for layer in (X @ G[f]).unfold().inside)
        >>> assert f.unfold() is f
        """
        dom, layers = self.encode()
        unfolded = [[(box.unfold(), offset) for box, offset in layer]
                    for layer in layers]
        if all(new is old for layer, new_layer in zip(layers, unfolded)
               for (old, _), (new, _) in zip(layer, new_layer)):
            return self
        result = self.id(dom)
        for layer in unfolded:
            for box, offset in layer:
                cod = result.cod
                result = result >> cod[:offset] @ box.to_staircases()\
                    @ cod[offset + len(box.dom):]
        return result

    def to_drawing(self, functor=None, functor_factory=None) -> string.Diagram:
        """
        Called before :meth:`Diagram.draw`, with the class of the
        ``functor`` that draws it, which code written before
        :class:`~discopy.testable.Factory` passed as ``functor_factory``.
        """
        if functor_factory is not None:
            warn("functor_factory is deprecated, pass functor instead.",
                 DeprecationWarning, stacklevel=2)
            functor = functor or functor_factory
        ob = ar = lambda x: x.to_drawing()
        dom = self.ar
        cod = string.Diagram
        return (functor or Functor).below(cod)(ob, ar, dom, cod)(self)

    def to_typst(self, **params):
        """
        Return a Typst Document AST for this diagram.

        Parameters
        ----------
        params : Passed to :class:`Typst`.

        Returns
        -------
        doc : Document
            A Typst Document AST with imports and a ``cetz.canvas`` block.

        Example
        -------
        >>> from discopy.monoidal import Ty, Box
        >>> f = Box("f", Ty("X"), Ty("Y"))
        >>> doc = f.to_typst()
        >>> source = doc.render()
        >>> "cetz" in source and "canvas" in source
        True
        """
        from discopy.drawing import to_typst
        return to_typst(self, **params)

    def to_map(self) -> "Map":
        """
        Translate a diagram into a combinatorial map.

        A map does not say in which face a closed component lies, so it
        identifies diagrams up to moving a scalar across a wire, as
        :meth:`to_hypergraph` does. From braided categories on, a scalar
        slides past a wire anyway, by naturality of the braiding; below, the
        map presents the free spacial category, see :mod:`~discopy.spacial`
        and :meth:`~discopy.combinatorial.Map.match`, rather than the free
        category.

        >>> X, c = Ty("X"), Box("c", Ty(), Ty())
        >>> assert c @ X != X @ c and (c @ X).to_map() == (X @ c).to_map()
        """
        return combinatorial.Map[self.ar].from_diagram(self)

    def name_wires(self, dom: Sequence[str | None] = (),
                   cod: Sequence[str | None] = ()) -> Diagram:
        """
        The diagram with the wires of its domain and its codomain carrying
        the names of variables, see :meth:`Ty.name_wires`: a wire of the
        codomain is named on the output of the box it comes from, or on the
        domain when it comes from no box, so that reading the diagram back
        gives each wire its name, see :meth:`to_term`. A wire with a name
        keeps it.

        Parameters:
            dom : The name of each wire of the domain, or ``None``.
            cod : The name of each wire of the codomain, or ``None``.

        Example
        -------
        >>> x, y = Ty("x"), Ty("y")
        >>> f, g = Box("f", x, y @ y), Box("g", y, x)
        >>> d = (f >> y @ g).name_wires(dom=["a"], cod=["b", "c"])
        >>> assert d == f >> y @ g
        >>> print([wire.variable for wire in d.cod.inside])
        ['b', 'c']
        >>> print((d >> Box("h", y @ x, x)).to_term())
        x(lambda a: let(f(a), lambda b, x0: h(b, g(x0))))
        """
        if isinstance(self, Box):
            return self.name_box(self, dom, cod)
        named = dict(enumerate(cod))
        inside = list(self.inside)
        for i in reversed(range(len(inside))):
            pieces, above, below, top = [], {}, 0, 0
            for piece in inside[i].boxes_or_types:
                if isinstance(piece, Ty):
                    above.update({top + j: named[below + j]
                                  for j in range(len(piece))
                                  if named.get(below + j) is not None})
                    width = len(piece)
                    below, top = below + width, top + width
                else:
                    piece = self.name_box(piece, cod=[
                        named.get(below + j) for j in range(len(piece.cod))])
                    below, top = below + len(piece.cod), top + len(piece.dom)
                pieces.append(piece)
            inside[i] = type(inside[i])(*pieces, normalise=False)
            named = above
        names = [d if d is not None else named.get(j)
                 for j, d in enumerate(list(dom) + [None] * (
                     len(self.dom) - len(dom)))]
        keep = [None if wire.variable else name
                for wire, name in zip(self.dom.inside, names)]
        named = {j: wire.variable for j, wire in enumerate(
            self.dom.name_wires(keep).inside) if wire.variable}
        for i, layer in enumerate(inside):
            pieces, below, top = [], {}, 0
            for piece in layer.boxes_or_types:
                width = len(piece) if isinstance(piece, Ty) else len(
                    piece.dom)
                names = [named.get(top + j) for j in range(width)]
                if isinstance(piece, Ty):
                    piece = piece.name_wires([
                        None if wire.variable else name
                        for wire, name in zip(piece.inside, names)])
                    outputs = [wire.variable for wire in piece.inside]
                else:
                    piece = self.name_box(piece, dom=names)
                    outputs = [wire.variable for wire in piece.cod.inside]
                start = len(pieces) and sum(
                    len(p) if isinstance(p, Ty) else len(p.cod)
                    for p in pieces)
                below.update({start + j: name for j, name in enumerate(
                    outputs) if name is not None})
                pieces.append(piece)
                top += width
            inside[i] = type(layer)(*pieces, normalise=False)
            named = below
        return type(self)(
            tuple(inside), self.dom.name_wires(keep),
            self.cod.name_wires([
                None if wire.variable else name
                for wire, name in zip(self.cod.inside, cod)]),
            _scan=False)

    @staticmethod
    def name_box(box: Box, dom: Sequence[str | None] = (),
                 cod: Sequence[str | None] = ()) -> Box:
        """
        The box with the wires of its domain and its codomain carrying the
        names of variables, but those that carry one already, see
        :meth:`Ty.name_wires`: the same box, drawn with its wires named.

        >>> x = Ty("x")
        >>> f = Diagram.name_box(Box("f", x, x), dom=["a"])
        >>> assert f == Box("f", x, x) and f.dom.inside[0].variable == "a"
        """
        def missing(typ, names):
            return [None if wire.variable else name
                    for wire, name in zip(typ.inside, names)]
        dom, cod = missing(box.dom, dom), missing(box.cod, cod)
        if all(name is None for name in dom + cod):
            return box
        result = copy(box)
        result.dom = box.dom.name_wires(dom + [None] * len(box.dom))
        result.cod = box.cod.name_wires(cod + [None] * len(box.cod))
        if result.inside:
            result.inside = (result.Layer(result, normalise=False), )
        return result

    def to_term(self):
        """
        Read a diagram with exactly one output as a term of the planar
        linear kappa calculus, see :class:`TermBase`: a variable for each
        wire, ``x0, ..., x{n - 1}`` for the inputs, and a ``let`` for each
        box in the order of the layers, in its
        :meth:`~discopy.cat.TermBase.canonical_form`: a box with one output
        used once is inlined as the argument of another, so that
        :meth:`TermBase.eval` gives the diagram back up to interchange.

        A term has one output: a diagram with any other number of them is
        refused. Every box is a constant, structural ones included, e.g. a
        swap, and no wire is ever copied, discarded or crossed. Closed
        copy-discard diagrams read as lambda terms instead, see
        :meth:`~discopy.closed.copydiscard.Diagram.to_term`.

        Example
        -------
        >>> X, Y = map(Ty, "XY")
        >>> f, g = Box("f", X, Y @ Y), Box("g", Y @ Y, X)
        >>> print((f >> g).to_term())
        X(lambda x0: let(f(x0), lambda x1, x2: g(x1, x2)))
        >>> e = Box("e", Y, Ty())
        >>> print((f >> Y @ e >> Box("h", Y, X)).to_term())
        X(lambda x0: let(f(x0), lambda x1, x2: \
let(e(x2), lambda: h(x1), offset=1)))
        >>> assert (f >> g).to_term().eval() == f >> g
        >>> k = Box("k", X, Y)
        >>> print((k @ k >> g).to_term())
        (X @ X)(lambda x0, x1: g(k(x0), k(x1)))
        """
        return self.TermBase.from_diagram(self)

    def to_staircases(self):
        """
        Splits layers with more than one box into staircases, i.e. flattens
        the layers of :meth:`encode` and decodes each box as its own layer.

        Example
        -------
        >>> X, Y = map(Ty, "XY")
        >>> f0, f1 = Box("f0", X, Y), Box("f1", Y, X)
        >>> diagram = f0 @ Y >> Y @ f1
        >>> print(diagram.foliation())
        f0 @ f1
        >>> print(diagram.foliation().to_staircases())
        f0 @ Y >> Y @ f1
        """
        dom, layers = self.encode()
        return self.ar.decode(dom, [
            pair for layer in layers for pair in layer])

    @classmethod
    def generator_strategy(  # pylint: disable=arguments-differ
            # terminal strategy: declares its own keyword-only bounds
            cls, *, dom=None, cod=None, locations=None):
        """
        Generate the boxes of the category, see :meth:`Box.strategy`: from
        :class:`~discopy.abc.SymmetricCategory` up, boxes carry no
        :attr:`locations` yet, so ``locations=False`` is a no-op and
        ``locations=True`` is refused.

        Example
        -------
        >>> from hypothesis import find
        >>> assert find(Diagram.generator_strategy(locations=False),
        ...             lambda box: True).is_central
        """
        if issubclass(cls, abc.SymmetricCategory):
            if locations:
                raise NotImplementedError(messages.SYMMETRIC_INTERCHANGE)
            return super().generator_strategy(dom=dom, cod=cod)
        return super().generator_strategy(
            dom=dom, cod=cod, locations=locations)

    @axiom
    def hypergraph_identity[X: Obj[Ty]](
            cls, x: Var[Ty, X]
    ) -> testable.Equation[cospan.hypergraph.Hypergraph]:
        """ The hypergraph of an identity is the identity hypergraph. """
        return testable.Equation(
            cls.id(x).to_hypergraph(), cospan.hypergraph.Hypergraph[cls].id(x))

    @axiom
    def hypergraph_composition[A: Obj[Ty], B: Obj[Ty], C: Obj[Ty]](
            cls, f: Hom[Self, A, B], g: Hom[Self, B, C]
    ) -> testable.Equation[cospan.hypergraph.Hypergraph]:
        """ The hypergraph of a composite composes the hypergraphs. """
        return testable.Equation(
            (f >> g).to_hypergraph(), f.to_hypergraph() >> g.to_hypergraph())

    @axiom
    def hypergraph_tensor[A: Obj[Ty], B: Obj[Ty], C: Obj[Ty], D: Obj[Ty]](
            cls, f: Hom[Self, A, B], g: Hom[Self, C, D]
    ) -> testable.Equation[cospan.hypergraph.Hypergraph]:
        """ The hypergraph of a tensor tensors the hypergraphs. """
        return testable.Equation(
            (f @ g).to_hypergraph(), f.to_hypergraph() @ g.to_hypergraph())

    @axiom
    def hypergraph_section[A: Obj[Ty], B: Obj[Ty]](
            cls, f: Hom[Self, A, B]
    ) -> testable.Equation[cospan.hypergraph.Hypergraph]:
        """ Decoding a hypergraph gives a diagram that encodes back to it. """
        graph = f.to_hypergraph()
        return testable.Equation(graph.to_diagram().to_hypergraph(), graph)

    @axiom
    def map_agreement[A: Obj[Ty], B: Obj[Ty]](
            cls, f: Hom[Self, A, B]
    ) -> testable.Equation[cospan.hypergraph.Hypergraph]:
        """ Encoding through a map or directly gives the same hypergraph. """
        return testable.Equation(f.to_map().to_hypergraph(), f.to_hypergraph())

    @axiom
    def disjoint_interchange[
            A: Obj[Ty], B: Obj[Ty], C: Obj[Ty], D: Obj[Ty]](
            cls, f: Hom[Self, A, B], g: Hom[Self, C, D]
    ) -> testable.Equation[tuple[Hom[Self, Tensor[A, C], Tensor[B, D]], ...]]:
        """
        Two diagrams interchange iff their :attr:`locations` are disjoint:
        sliding the boxes of ``g`` past those of ``f`` yields
        ``f.dom @ g >> f @ g.cod`` when they are disjoint, and raises
        :class:`~discopy.utils.AxiomError` when they share a location.
        """
        moved, n = (f @ g).to_staircases(), len(f.boxes)
        try:
            for i in range(n, len(moved)):
                moved = moved.interchange(i, i - n, left=True)
            result: tuple = (moved, )
        except AxiomError:
            result = ()
        expected = ((f.dom @ g >> f @ g.cod).to_staircases(), )\
            if f.locations.isdisjoint(g.locations) else ()
        return testable.Equation(result, expected)

    @axiom
    def drawing_dagger_involution[A: Obj[Ty], B: Obj[Ty]](
            cls, f: Hom[Self, A, B]) -> testable.Equation[string.Diagram]:
        """ Reflecting the drawing of a diagram twice gives it back. """
        drawing = f.to_drawing()
        return testable.Equation(drawing.dagger().dagger(), drawing)

    @axiom
    def foliation_idempotence[A: Obj[Ty], B: Obj[Ty]](
            cls, f: Hom[Self, A, B]) -> testable.Equation[Hom[Self, A, B]]:
        """ A foliation is its own foliation, on the nose. """
        foliated = f.foliation()
        return cat.Equation(foliated.foliation(), foliated)

    def to_hypergraph(self) -> "Hypergraph":
        """
        Translate a planar diagram into a hypergraph.

        The offset of each *state* (a box with an empty domain) is recorded on
        the hypergraph, so
        :meth:`~discopy.cospan.hypergraph.Hypergraph.to_diagram`
        can place it back without a swap when its wiring does not say where:
        below symmetric categories, a state that reaches the boundary goes
        where its wiring puts it, and only a scalar, which does not, is placed
        by its offset.
        The offsets are recorded for the states before the first box that
        the functor into the hypergraph turns into wiring, e.g. a swap, a cup
        or a copy: up to there the boxes of the hypergraph are those of the
        diagram, in order, and so are the open wires, while after it an
        offset counts wires the hypergraph no longer has, so the states that
        follow are left to the decoder.

        Like :meth:`to_map`, it identifies diagrams up to moving a closed
        component, i.e. a scalar, across a wire, which below braided
        categories presents the free spacial category, see
        :mod:`~discopy.spacial`. Decoding gives back a diagram with the same
        hypergraph, i.e. ``d.to_hypergraph().to_diagram().to_hypergraph()``
        is ``d.to_hypergraph()``, and that diagram is ``d`` up to the axioms
        and, below braided, up to where its scalars lie.

        Example
        -------
        >>> X, Y = map(Ty, "XY")
        >>> f0, f1 = Box("f0", X, Y), Box("f1", Y, X)
        >>> diagram = f0 @ f1.dagger() >> f0.dagger() @ f1
        >>> assert diagram.to_hypergraph().to_diagram() == diagram.foliation()

        >>> c = Box("c", Ty(), Ty())
        >>> assert c @ X != X @ c
        >>> assert (c @ X).to_hypergraph() == (X @ c).to_hypergraph()
        """
        graph = getattr(self, "Hypergraph", cospan.hypergraph.Hypergraph)[
            type(self).ar].from_diagram(self)
        if all(box.dom for box in self.boxes):
            return graph
        offsets = []
        for box, offset, image in zip(self.boxes, self.offsets, graph.boxes):
            if image != box:
                break
            offsets.append(None if box.dom else offset)
        offsets += (len(graph.boxes) - len(offsets)) * [None]
        return type(graph)(
            graph.dom, graph.cod, graph.boxes, graph.wires,
            graph.spider_types, tuple(offsets), graph.phases)

    def foliation(self):
        """
        Merges layers together to reduce the length of a diagram.

        Example
        -------
        >>> from discopy.monoidal import *
        >>> X, Y = map(Ty, "XY")
        >>> f0, f1 = Box("f0", X, Y), Box("f1", Y, X)
        >>> diagram = f0 @ f1.dagger() >> f0.dagger() @ f1
        >>> print(diagram)
        f0 @ X >> Y @ f1[::-1] >> f0[::-1] @ Y >> X @ f1
        >>> diagram.foliation().draw(
        ...     doctest="docs/_static/monoidal/foliation-example.svg")

        .. image:: /_static/monoidal/foliation-example.svg
            :align: center

        Note
        ----
        If one defines a foliation as a sequence of unmergeable layers,
        there may exist many distinct foliations for the same diagram. When the
        diagram lives in a symmetric category with self-dual objects and its
        hypergraph is monogamous, acyclic and boundary-connected, the
        foliation is read off the hypergraph in one pass over the boundary,
        its boxes sorted topologically (see
        :meth:`~discopy.cospan.hypergraph.Hypergraph.to_diagram`). The
        self-duality is
        needed because that pass reconstructs the diagram with swaps, which
        would not be faithful in a rigid category such as pregroup, where the
        left and right adjoints of an object differ. Otherwise this scans top
        to bottom and merges layers eagerly, which fuses adjacent plumbing,
        see :meth:`Layer.fuse`. A diagram with plumbing, e.g. a
        :class:`~discopy.symmetric.Permutation`, merges its layers alone, as a
        hypergraph forgets that plumbing is native.

        >>> from discopy.braided import Ty, Braid, Id
        >>> X, Y = map(Ty, "XY")
        >>> assert (Braid(X, Y) >> Braid(X, Y)[::-1]).foliation() == Id(X @ Y)
        """
        if self.is_plumbing or self.Plumbing is not None\
                or not isinstance(self, abc.SymmetricCategory):
            return self.merge_layers()
        try:
            graph = self.to_hypergraph()
        except AxiomError:  # a coloured diagram has no hypergraph
            return self.merge_layers()
        if graph.is_monogamous and graph.is_acyclic\
                and graph.is_boundary_connected and all(
                    not isinstance(obj, abc.Pregroup) or obj.l == obj.r
                    for obj in graph.spider_types):
            if not graph.is_topologically_ordered:
                graph = graph.topological_order()
            if graph.is_topologically_ordered:
                return graph.to_diagram().merge_layers()
        return self.merge_layers()

    Plumbing: ClassVar[type | None] = None

    def merge_layers(self, fuse: bool = True):
        """
        Merge adjacent layers eagerly, see :meth:`Layer.merge`, dropping two
        layers of plumbing alone that fuse to the identity, which is the
        empty diagram rather than a layer.

        >>> from discopy.symmetric import Ty, Permutation
        >>> X, Y, Z = map(Ty, "XYZ")
        >>> perm = Permutation(X @ Y @ Z, [1, 2, 0])
        >>> assert (perm >> perm[::-1] >> perm).merge_layers() == perm

        Parameters:
            fuse : Whether to fuse plumbing, see :meth:`Layer.fuse`, which
                ``to_generators`` turns off to stay in generators.
        """
        diagram, i = self, 0
        while i < len(diagram.inside) - 1:
            first, second = diagram.inside[i:i + 2]
            try:
                merged = (first.merge(second, fuse), )
            except AxiomError:
                fused = first.fuse(second) if fuse else None
                if fused is None or fused.inside:
                    i += 1
                    continue
                merged = ()
            inside = diagram.inside[:i] + merged + diagram.inside[i + 2:]
            diagram = diagram.ar(inside, diagram.dom, diagram.cod)
            i = max(i - 1, 0)
        return diagram

    def dependencies(self) -> "tuple[tuple[int, ...], ...]":
        """
        The boxes each box of a staircase diagram must stay below: no
        interchange moves it above them. These are

        * the boxes whose outputs it takes as inputs,
        * for a box with no inputs, the boxes whose outputs enclose the gap it
          sits in, with the boxes above them: a box with no outputs joins two
          gaps, enclosed by the boxes that enclose both,
        * the boxes with no outputs that joined a gap between its inputs,
        * the boxes before it that share one of its :attr:`locations`.

        Example
        -------
        >>> X = Ty("X")
        >>> f, g, h = Box("f", X, X), Box("g", X, X), Box("h", X @ X, X)
        >>> cup, s = Box("cup", Ty(), X @ X), Box("s", Ty(), X)
        >>> e = Box("e", X, Ty())
        >>> (f @ g >> h).to_staircases().dependencies()
        ((), (), (0, 1))
        >>> (cup >> f @ X >> X @ s @ X).dependencies()
        ((), (0,), (0,))
        >>> (X @ e @ X >> h).dependencies()
        ((), (0,))
        """
        wires: "list[int | None]" = len(self.dom) * [None]
        gaps: "list[tuple[frozenset[int], frozenset[int]]]" = (
            len(self.dom) + 1) * [(frozenset(), frozenset())]
        above: "list[frozenset[int]]" = []
        result: "list[tuple[int, ...]]" = []
        boxes = self.boxes
        for box, offset in zip(boxes, self.offsets):
            n, m, j = len(box.dom), len(box.cod), len(result)
            inputs = {i for i in wires[offset:offset + n] if i is not None}\
                .union(*(gap[1] for gap in gaps[offset + 1:offset + n]))\
                if n else set(gaps[offset][0])
            inputs |= {i for i, other in enumerate(boxes[:j])
                       if other.locations & box.locations}
            above.append(frozenset(inputs).union(*(above[i] for i in inputs)))
            left, right = gaps[offset], gaps[offset + n]
            if not n:
                left, right = (left[0], frozenset()), (right[0], frozenset())
            wires[offset:offset + n] = m * [j]
            gaps[offset:offset + n + 1] = [left] + (m - 1) * [
                (above[j] | {j}, frozenset())] + [right] if m else [
                    (left[0] & right[0], left[1] | right[1] | {j})]
            result.append(tuple(sorted(inputs)))
        return tuple(result)

    @staticmethod
    def layerings(
            dependencies: "tuple[tuple[int, ...], ...]"
    ) -> "Iterator[tuple[tuple[int, ...], ...]]":
        """
        The ways to split boxes into layers that respect their dependencies,
        each layer depending on the one above it, i.e. no two adjacent layers
        could be merged, the largest layers first.

        Parameters:
            dependencies : As given by :meth:`dependencies`.

        Example
        -------
        >>> list(Diagram.layerings(((), (), (0, ))))
        [((0, 1), (2,)), ((0,), (1, 2))]
        """
        def layers(placed, previous):
            free = [i for i, before in enumerate(dependencies)
                    if i not in placed and set(before) <= placed]
            if previous and not any(
                    set(dependencies[i]) & set(previous) for i in free):
                return iter(())
            return (layer for size in range(len(free), 0, -1)
                    for layer in itertools.combinations(free, size)
                    if not previous or any(
                        set(dependencies[i]) & set(previous) for i in layer))
        if not dependencies:
            yield ()
            return
        stack: "list[tuple[tuple, frozenset[int], Iterator]]" = [
            ((), frozenset(), layers(frozenset(), ()))]
        while stack:
            layering, placed, candidates = stack[-1]
            layer = next(candidates, None)
            if layer is None:
                stack.pop()
                continue
            layering, placed = layering + (layer, ), placed | set(layer)
            if len(placed) == len(dependencies):
                yield layering
                continue
            stack.append((layering, placed, layers(placed, layer)))

    def foliate(
            self, layering: "tuple[tuple[int, ...], ...]", left=False
    ) -> "Diagram":
        """
        The foliation of a staircase diagram with the given layers: each box
        is interchanged up to its place, then each layer is merged.

        Parameters:
            layering : The indices of the boxes in each layer, as given by
                :meth:`layerings`.
            left : Passed to :meth:`interchange`, which side a box with no
                inputs takes of a box with no outputs it moves above.

        Raises:
            AxiomError : When a layer does not merge, e.g. a box with no
                inputs moved between the outputs of a box in its layer.

        Example
        -------
        >>> X = Ty("X")
        >>> f, g, h = Box("f", X, X), Box("g", X, X), Box("h", X @ X, X)
        >>> print((f @ g >> h).to_staircases().foliate(((1, ), (0, ), (2, ))))
        X @ g >> f @ X >> h
        """
        diagram, order = self, list(range(len(self)))
        for position, i in enumerate(i for layer in layering for i in layer):
            diagram = diagram.interchange(
                order.index(i), position, left=left)
            order.insert(position, order.pop(order.index(i)))
        inside, start = [], 0
        for layer in layering:
            merged = diagram.inside[start]
            for other in diagram.inside[start + 1:start + len(layer)]:
                merged = merged.merge(other)
            inside.append(merged)
            start += len(layer)
        return self.ar(tuple(inside), self.dom, self.cod)

    def foliations(self, limit: int | None = None) -> "list[Diagram]":
        """
        Foliations of a diagram, i.e. diagrams equal to it up to interchange
        whose adjacent layers cannot be merged, the largest layers first, from
        the top: :meth:`foliation` merges layers top-down instead, so it may
        come later, e.g. ``(f >> g) @ h``. Each layering of
        :meth:`dependencies` is foliated, then merged by the level's own
        :meth:`Layer.merge`, e.g. two permutations fuse in
        :mod:`~discopy.symmetric`.

        Parameters:
            limit : The maximum number of foliations to return.

        Example
        -------
        >>> X = Ty("X")
        >>> f, g, h = Box("f", X, X), Box("g", X, X), Box("h", X @ X, X)
        >>> for foliation in (f @ g @ f >> h @ X).foliations():
        ...     print(foliation)
        f @ g @ f >> h @ X
        f @ g @ X >> h @ f
        >>> assert len((f @ f @ f @ f).foliations()) == 1
        >>> assert len((f @ f @ f >> f @ f @ f).foliations(limit=2)) == 2

        A box with no inputs can go either side of a box with no outputs:

        >>> s, e = Box("s", Ty(), X), Box("e", X @ X, Ty())
        >>> for foliation in (e >> s >> f).foliations(): print(foliation)
        s @ e >> f
        s @ X @ X >> f @ e
        X @ X @ s >> e @ f

        Note
        ----
        Each layering is built with right interchangers, then with left ones:
        a foliation that needs both, e.g. a box with no inputs moved left of
        one box and right of another, is missed, and so is the order of a
        box with no inputs and one with no outputs inside a layer that
        :meth:`Layer.merge` does not choose, e.g. ``e @ s >> f`` beside
        ``s @ e >> f``: see `#576
        <https://github.com/rel-int/discopy-next/issues/576>`_.
        """
        staircase, result = self.to_staircases(), []
        candidates = (
            (layering, left) for layering in self.layerings(
                staircase.dependencies()) for left in (False, True))
        for layering, left in candidates:
            if limit is not None and len(result) >= limit:
                break
            try:
                foliation = staircase.foliate(layering, left).merge_layers()
            except AxiomError:
                continue
            if foliation not in result:
                result.append(foliation)
        return result

    def depth(self):
        """
        Computes (an upper bound to) the depth of a diagram by foliating it.

        Example
        -------
        >>> X, Y = map(Ty, "XY")
        >>> f, g = Box("f", X, Y), Box("g", Y, X)
        >>> assert Id(X @ Y).depth() == 0
        >>> assert f.depth() == 1
        >>> assert (f @ g).depth() == 1
        >>> assert (f >> g).depth() == 2

        Note
        ----
        The depth of a diagram is the minimum length over all its foliations,
        this method just returns the length of :meth:`Diagram.foliation`.
        """
        return len(self.foliation())

    def interchange(self, i: int, j: int, left=False) -> "Diagram":
        """
        Interchanging a box from layer ``i`` to layer ``j``, a planar rewrite:
        see :meth:`normalize` for its scope.

        Parameters:
            i : Index of the box to interchange.
            j : Index of the new position for the box.
            left : Whether to apply left interchangers.

        Raises:
            IndexError : If ``i`` or ``j`` is not the index of a layer.
            NotImplementedError : If some layer has more than one box.

        Note
        ----
        By default, we apply right interchangers::

            top >> left @ box1.dom @ mid @ box0     @ right\\
                >> left @ box1     @ mid @ box0.cod @ right >> bottom

        gets rewritten to::

            top >> left @ box1     @ mid @ box0.dom @ right\\
                >> left @ box1.cod @ mid @ box0     @ right >> bottom

        Example
        -------
        >>> X, Y, Z, W = map(Ty, "XYZW")
        >>> f0, f1 = Box("f0", X, Y), Box("f1", Z, W)
        >>> d = Id(X) @ f1 >> f0 @ Id(W)
        >>> assert d == (f0 @ f1).interchange(0, 1)
        >>> assert f0 @ f1 == d.interchange(0, 1)

        The dagger is monoidal up to interchanger:

        >>> assert (f0 @ f1)[::-1].interchange(0, 1) == f0[::-1] @ f1[::-1]

        Two scalars commute, the Eckmann-Hilton argument, animated in
        :mod:`~discopy.rewrite`:

        >>> s0, s1 = Box("s0", Ty(), Ty()), Box("s1", Ty(), Ty())
        >>> assert s0 @ s1 == s0 >> s1 == (s1 @ s0).interchange(0, 1)
        >>> assert s1 @ s0 == s1 >> s0 == (s0 @ s1).interchange(0, 1)
        """
        if not 0 <= i < len(self) or not 0 <= j < len(self):
            raise IndexError
        if any(len(layer.boxes) != 1 for layer in self.inside):
            raise NotImplementedError
        if i == j:
            return self
        if j < i - 1:
            result = self
            for k in range(i - j):
                result = result.interchange(i - k, i - k - 1, left=left)
            return result
        if j > i + 1:
            result = self
            for k in range(j - i):
                result = result.interchange(i + k, i + k + 1, left=left)
            return result
        if j < i:
            i, j = j, i
        box0, box1 = self.boxes[i], self.boxes[j]
        if box0.locations & box1.locations:
            raise AxiomError(messages.INTERCHANGER_ERROR.format(box0, box1))
        off0, off1 = self.offsets[i], self.offsets[j]
        box0_left_of_box1 = off1 >= off0 + len(box0.cod)
        box0_right_of_box1 = off0 >= off1 + len(box1.dom)
        # By default, we check if box0 is to the right first, then to the left.
        if box0_left_of_box1 and (left or not box0_right_of_box1):
            off1 += len(box0.dom) - len(box0.cod)
        elif box0_right_of_box1:
            off0 += len(box1.cod) - len(box1.dom)
        else:
            raise AxiomError(messages.INTERCHANGER_ERROR.format(box0, box1))
        interchanged = self.ar.decode(
            self.inside[i].dom, [(box1, off1), (box0, off0)])
        return self[:i] >> interchanged >> self[i + 2:]

    def substitute(self, i: int, other: "Diagram") -> "Diagram":
        """
        Implements operadic composition of nested diagrams,
        replacing box :code:`i` with diagram :code:`other`.
        See Patterson et al :cite:t:`Patterson21`.

        Parameters:
            i : Index of the box to substitute.
            other : The diagram to substitute with.

        A diagram with more than one box in a layer is split into staircases
        first, see :meth:`to_staircases`, so that box ``i`` is layer ``i``.

        Example
        -------
        >>> X = Ty("X")
        >>> f, g = Box("f", X, X), Box("g", X, X)
        >>> assert (f @ f).foliation().substitute(1, g >> g)\\
        ...     == f @ X >> X @ g >> X @ g
        """
        if any(len(layer.boxes) > 1 for layer in self.inside):
            return self.to_staircases().substitute(i, other)
        box, offset = self.boxes[i], self.offsets[i]
        dom = self.inside[i].dom
        outside = Match(
            self[:i], self[i + 1:], dom[:offset], dom[offset + len(box.dom):])
        return outside.substitute(other)

    def normalize(self, left=False) -> "Iterator[Diagram]":
        """
        Implements normalisation of boundary-connected diagrams,
        see Delpeuch and Vicary :cite:t:`DelpeuchVicary22`.

        Parameters:
            left : Passed to :meth:`Diagram.interchange`.

        Example
        -------
        >>> from discopy.monoidal import *
        >>> s0, s1 = Box("s0", Ty(), Ty()), Box("s1", Ty(), Ty())
        >>> gen = (s0 @ s1).normalize()
        >>> for _ in range(3): print(next(gen))
        s1 >> s0
        s0 >> s1
        s1 >> s0

        A diagram with more than one box in a layer is split into staircases
        first, see :meth:`to_staircases`, and that is the first step.

        >>> X = Ty("X")
        >>> f, g = Box("f", X, X), Box("g", X, X)
        >>> for step in (f @ g).foliation().normalize(left=True): print(step)
        f @ X >> X @ g
        X @ g >> f @ X

        Note
        ----
        This is a planar rewrite, as are :meth:`interchange` and
        :meth:`~discopy.rigid.Diagram.snake_removal`, which yanks snakes
        before it interchanges boxes: their scope is the planar levels, from
        :mod:`~discopy.monoidal` to :mod:`~discopy.rigid`. Above them, a braid,
        a swap or a trace is just one more box, so they do not compute a
        normal form for the axioms of the level, e.g. in
        :mod:`~discopy.symmetric` the diagrams
        ``Swap(x, y) >> y @ f >> Swap(y, x)`` and ``f @ y`` have the same
        hypergraph and neither is rewritten into the other. From
        :mod:`~discopy.symmetric` up, the ``Equation`` of the level compares
        diagrams up to their hypergraph instead.
        """
        diagram = self
        if any(len(layer.boxes) > 1 for layer in self.inside):
            diagram = self.to_staircases()
            yield diagram
        if diagram.locations:
            yield from diagram.place(left=left)
            return
        while True:
            no_more_moves = True
            boxes, offsets = diagram.boxes, diagram.offsets
            for i in range(len(diagram) - 1):
                box0, box1 = boxes[i], boxes[i + 1]
                off0, off1 = offsets[i], offsets[i + 1]
                if left and off1 >= off0 + len(box0.cod)\
                        or not left and off0 >= off1 + len(box1.dom):
                    diagram = diagram.interchange(i, i + 1, left=left)
                    boxes, offsets = diagram.boxes, diagram.offsets
                    yield diagram
                    no_more_moves = False
            if no_more_moves:
                break

    def place(self, left=False) -> "Iterator[Diagram]":
        """
        The interchanges of a staircase diagram that place its boxes one at a
        time, each the leftmost that can go next, i.e. whose
        :meth:`dependencies` are placed, or the rightmost when ``left``.

        Rewriting by interchangers is not confluent once two boxes share a
        location: with ``b`` and ``d`` on ``io`` and ``a`` central, on three
        wires, ``b, d, a`` and ``a, b, d`` are equal up to interchange and
        :meth:`normalize` would move neither. Placing gives both the same
        normal form, and that of :cite:t:`DelpeuchVicary22` when every box is
        central and the diagram is boundary-connected: a box left of the one
        above it, and that does not depend on it, could go first, so it
        would have been placed first.

        Parameters:
            left : Passed to :meth:`interchange`, and whether to place the
                rightmost box rather than the leftmost.

        Example
        -------
        >>> X = Ty("X")
        >>> a = Box("a", X, X)
        >>> b, d = (Box(name, X, X, locations={"io"}) for name in "bd")
        >>> one = X @ X @ b >> d @ X @ X >> X @ a @ X
        >>> two = X @ a @ X >> X @ X @ b >> d @ X @ X
        >>> for step in one.place(): print(step)
        X @ X @ b >> X @ a @ X >> d @ X @ X
        X @ a @ X >> X @ X @ b >> d @ X @ X
        >>> assert one.normal_form() == two.normal_form() == two
        """
        diagram, dependencies = self, self.dependencies()
        order, sign = list(range(len(self))), -1 if left else 1

        def compare_at(pos):
            def compare(item_a, item_b):
                ja, off_a = item_a
                jb, off_b = item_b
                if off_a != off_b:
                    return (-1 if off_a < off_b else 1) * sign
                box_a, box_b = diagram.boxes[ja], diagram.boxes[jb]
                if bool(box_a.dom) != bool(box_b.dom):
                    return (1 if box_a.dom else -1) * sign
                if not box_a.cod or not box_b.cod:
                    key_a = (len(box_a.cod), box_a.order_key(), repr(box_a))
                    key_b = (len(box_b.cod), box_b.order_key(), repr(box_b))
                    return -1 if key_a < key_b else (
                        1 if key_a > key_b else 0)
                moved = diagram.interchange(ja, pos, left=left).interchange(
                    jb + (1 if jb < ja else 0), pos + 1, left=left)
                a_left = moved.offsets[pos + 1] >= (
                    moved.offsets[pos] + len(box_a.cod))
                return (-1 if a_left else 1) * sign
            return compare

        for k in range(len(self)):
            candidates = []
            for j in range(k, len(diagram)):
                if set(dependencies[order[j]]) <= set(order[:k]):
                    try:
                        offset = diagram.interchange(
                            j, k, left=left).offsets[k]
                    except AxiomError:
                        continue
                    candidates.append((j, offset))
            j, _ = min(candidates, key=cmp_to_key(compare_at(k)))
            for i in range(j, k, -1):
                diagram = diagram.interchange(i, i - 1, left=left)
                yield diagram
            order.insert(k, order.pop(j))

    def normal_form(
            self, normalize: Callable | None = None, **params) -> "Diagram":
        """
        Returns the normal form of a diagram, up to the planar rewrites of
        :meth:`normalize`, whose note says where they apply.

        Parameters:
            normalize : The rewriting to normalise with, the diagram's own
                :meth:`normalize` by default, which from :mod:`rigid` up
                yanks snakes before it interchanges boxes:
                :meth:`Layer.merge` passes :meth:`Diagram.normalize`
                to interchange alone.
            params : Passed to ``normalize``.

        Raises
        ------
        NotImplementedError
            Whenever ``normalize`` yields the same rewrite steps twice, e.g.
            the diagram is not boundary-connected.
        """
        normalize = type(self).normalize if normalize is None else normalize
        cache = set()
        for diagram in itertools.chain([self], normalize(self, **params)):
            if str(diagram) in cache:
                exception = NotImplementedError(
                    messages.NOT_CONNECTED.format(self))
                exception.last_step = diagram
                raise exception
            cache.add(str(diagram))
        return diagram

    def normalization(
            self, normalize: Callable | None = None, **params
            ) -> rewrite.Rewrite:
        """
        The rewrite from the diagram to its :meth:`normal_form`, of its
        :attr:`Rewrite`, with the same parameters and exceptions:
        each step that keeps the number of layers is an interchanger, see
        :meth:`Interchanging.at`, any other a :class:`~discopy.rewrite.Step`
        named after ``normalize``, e.g. a snake removal.

        Example
        -------
        >>> X = Ty("X")
        >>> f, g = Box("f", X, X), Box("g", X, X)
        >>> rewrite = (f @ X >> X @ g >> f @ X).normalization()
        >>> print(rewrite)
        f @ X >> Interchanging(g, f)
        >>> assert rewrite.cod == f @ X >> f @ X >> X @ g
        """
        normalize = type(self).normalize if normalize is None else normalize
        steps = []

        def recorded(diagram, **params):
            for step in normalize(diagram, **params):
                steps.append(step)
                yield step
        self.normal_form(normalize=recorded, **params)
        result = self.Rewrite.id(self)
        for diagram in steps:
            try:
                step = result.cod.rewrite_to(
                    diagram, params.get("left", False))
            except AxiomError:
                step = self.Rewrite.Box(getattr(
                    normalize, "__name__", type(normalize).__name__),
                    result.cod, diagram)
            result = result >> step
        return result

    def successors(self) -> list[list[int | None]]:
        """
        For each box of a diagram with one box in each layer and each of its
        outputs, the box that reads it, through permutations, or None when it
        reaches the codomain. A permutation reads nothing of its own: its
        list is empty.

        Example
        -------
        >>> X = Ty("X")
        >>> f, g = Box("f", X, X @ X), Box("g", X, X)
        >>> (f >> g @ X).successors()
        [[1, None], [None]]
        """
        def reader(m, wire):
            for k in range(m + 1, len(self)):
                other, start = self.boxes[k], self.offsets[k]
                inside = start <= wire < start + len(other.dom)
                if inside and not hasattr(other, "perm"):
                    return k
                if inside:
                    wire = start + list(other.perm).index(wire - start)
                elif wire >= start + len(other.dom):
                    wire += len(other.cod) - len(other.dom)
            return None
        return [[] if hasattr(box, "perm") else [
            reader(m, wire) for wire in range(offset, offset + len(box.cod))]
            for m, (box, offset) in enumerate(zip(self.boxes, self.offsets))]

    def trim(self) -> tuple[Ty, Diagram, Ty]:
        """
        The wires on either side that no box of the diagram touches and the
        diagram without them, i.e. the longest types ``x`` and ``y`` with
        ``self == x @ core @ y``. The core of a diagram of one box with no
        plumbing beside it is that box.

        Example
        -------
        >>> X, Y = Ty("X"), Ty("Y")
        >>> f, g = Box("f", X, Y), Box("g", X, Y)
        >>> x, core, y = (X @ f @ X @ X >> X @ Y @ g @ X).trim()
        >>> print(x, "|", core, "|", y)
        X | f @ X >> Y @ g | X
        >>> assert (X @ f @ X).trim() == (X, f, X)
        """
        if not self.inside:
            return self.dom, self.id(self.dom[:0]), self.dom[:0]
        ends = [(layer.boxes_and_offsets[0], layer.boxes_and_offsets[-1],
                 len(layer.cod)) for layer in self.inside]
        lo = min(start for (_, start), _, _ in ends)
        hi = min(width - end - len(box.cod) for _, (box, end), width in ends)
        layers = []
        for layer in self.inside:
            types = list(layer.boxes_or_types)
            types[0] = types[0][lo:] if lo else types[0]
            types[-1] = types[-1][:len(types[-1]) - hi] if hi else types[-1]
            layers.append(type(layer)(*types))
        core = self.ar(
            inside=tuple(layers), dom=self.dom[lo:len(self.dom) - hi],
            cod=self.cod[lo:len(self.cod) - hi])
        if len(layers) == 1 and len(layers[0].boxes_or_types) == 1:
            core = self.boxes[0]
        return self.dom[:lo], core, self.dom[len(self.dom) - hi:]

    def reaches(self, boxes: Iterable[int], up=False) -> set[int]:
        """
        The boxes of a diagram with one box in each layer that a path from
        one of ``boxes`` reaches, those included, down through the outputs
        of each box, see :meth:`successors`, or up through its inputs.

        Parameters:
            boxes : The indices of the boxes to start from.
            up : Whether to go up through the inputs instead.

        Example
        -------
        >>> X = Ty("X")
        >>> f, g, h = Box("f", X, X), Box("g", X, X), Box("h", X, X)
        >>> diagram = f @ X >> X @ h >> g @ X
        >>> assert diagram.reaches([0]) == {0, 2}
        >>> assert diagram.reaches([2], up=True) == {0, 2}
        """
        below = [{k for k in wires if k is not None}
                 for wires in self.successors()]
        edges = [{m for m, ks in enumerate(below) if k in ks}
                 for k in range(len(self))] if up else below
        seen, todo = set(boxes), list(boxes)
        while todo:
            todo += [k for k in edges[todo.pop()] if k not in seen]
            seen |= set(todo)
        return seen

    def passing(self, i: int, j: int) -> tuple[rewrite.Rewrite, bool] | None:
        """
        A rewrite by exact moves that brings box ``i`` and box ``j`` of a
        diagram with one box in each layer, with only plumbing between them,
        closer to passing each other, with whether they passed, or None if
        there is none: the interchanger of two boxes in consecutive layers,
        see :class:`Interchanging`.

        Parameters:
            i : The upper box.
            j : The lower box.

        Example
        -------
        >>> X = Ty("X")
        >>> f, g = Box("f", X, X), Box("g", X, X)
        >>> step, passed = (f @ X >> X @ g).passing(0, 1)
        >>> assert passed and step.cod == X @ g >> f @ X
        >>> assert (f >> g).passing(0, 1) is None
        """
        if j != i + 1:
            return None
        try:
            return Interchanging.at(self, i), True
        except AxiomError:
            return None

    def gather(self, boxes: Iterable[int]
               ) -> tuple[rewrite.Rewrite, int, int]:
        """
        The rewrite by interchangers that brings some boxes of a diagram with
        one box in each layer into consecutive layers, i.e. a block, so that
        its codomain reads ``A >> x @ L @ y >> B`` with ``L`` the block. With
        them come the boxes on a path from one of them to another, the least
        set that holds them and is convex, i.e. no path leaves it and comes
        back, see :cite:t:`BonchiEtAl22b`, Definition 25: the boxes that
        reach it move above it, those it reaches below, and the others above
        if they start above its last box, else below, or the other way when
        the wires around them hold them back. The block keeps its order.

        Parameters:
            boxes : The indices of the boxes to gather.

        Returns:
            The rewrite, and the first layer of the block in its codomain
            and the one after its last.

        A box passes another by :meth:`passing`, e.g. through a permutation
        in a symmetric diagram, which may stay in the block.

        Raises:
            AxiomError : When ``boxes`` is empty or not of the diagram, a
                layer has more than one box, or two boxes cannot pass each
                other.

        Example
        -------
        >>> X = Ty("X")
        >>> f, g, h = Box("f", X, X), Box("g", X, X), Box("h", X, X)
        >>> diagram = f @ X >> X @ h >> g @ X
        >>> rewrite, start, stop = diagram.gather([0, 2])
        >>> print(rewrite)
        Interchanging(f, h, left=True) >> g @ X
        >>> assert rewrite.cod[start:stop] == f @ X >> g @ X
        >>> _, start, stop = (f >> h >> g).gather([0, 2])
        >>> assert (start, stop) == (0, 3)
        >>> diagram.gather([3])
        Traceback (most recent call last):
        ...
        discopy.utils.AxiomError: Expected some indices of boxes of \
f @ X >> X @ h >> g @ X, got [3].
        """
        boxes = set(boxes)
        if not boxes or not boxes <= set(range(len(self))):
            raise AxiomError(messages.NOT_BOXES.format(self, sorted(boxes)))
        if any(len(layer.boxes) != 1 for layer in self.inside):
            raise AxiomError(messages.NOT_ONE_BOX_EACH.format(self))
        through = [hasattr(box, "perm") for box in self.boxes]
        hull = self.reaches(boxes) & self.reaches(boxes, up=True)
        down, up = self.reaches(hull), self.reaches(hull, up=True)
        free = {m for m in range(len(self))
                if not through[m] and m not in up | down}
        rank = {m: 1 if m in hull else 0 if m in up or m in free and m < max(
            hull) else 2 for m in range(len(self)) if not through[m]}
        order: list[int | None] = list(range(len(self)))
        result = self.Rewrite.id(self)
        while True:
            ranked = [
                i for i, m in enumerate(order) if rank.get(m) is not None]
            pair = next(((i, j) for i, j in zip(ranked, ranked[1:])
                         if rank[order[i]] > rank[order[j]]), None)
            if pair is None:
                break
            i, j = pair
            upper, lower = i, j
            while upper and rank.get(order[upper - 1]) == rank[order[i]]:
                upper -= 1
            while lower + 1 < len(order)\
                    and rank.get(order[lower + 1]) == rank[order[j]]:
                lower += 1
            try:
                block = Interchanging.at(result.cod, upper, blocks=(
                    i + 1 - upper, lower + 1 - j)) if j == i + 1 else None
            except AxiomError:
                block = None
            if block is not None:
                result >>= block
                order[upper:lower + 1] = order[j:lower + 1] + order[upper:j]
                continue
            stuck = next((m for m in (order[j], order[i]) if m in free),
                         None)
            move = result.cod.passing(i, j) if stuck is None\
                or j != i + 1 else None
            if move is None:
                if stuck is None:
                    raise AxiomError(messages.NOT_CONVEX.format(
                        self.boxes[order[i]], self.boxes[order[j]]))
                free.remove(stuck)
                rank[stuck] = 2 - rank[stuck]
                continue
            step, passed = move
            result >>= step
            ends = [order[j], order[i]] if passed else [order[i], order[j]]
            end = j + 1 + len(step.cod) - len(step.dom)
            order[i:j + 1] = [None if hasattr(box, "perm") else ends.pop(0)
                              for box in result.cod.boxes[i:end]]
        positions = [i for i, m in enumerate(order) if m in hull]
        return result, min(positions), max(positions) + 1

    def interchanges_to(self, other: Diagram, left=False) -> rewrite.Rewrite:
        """
        A rewrite by interchangers from the diagram to ``other``, equal to it
        up to interchange: down to their normal form and back up, without
        the loops, i.e. no diagram is passed twice. It is not the shortest.

        This is the witness of a planar match, see
        :meth:`~discopy.combinatorial.Map.match`: from a diagram to the one
        where the
        left side of the rule is a subdiagram, the match with the left side
        substituted. Finding the match does not build it.

        Parameters:
            other : The diagram to rewrite into.
            left : Passed to :meth:`normalization`.

        Raises:
            NotImplementedError : When either diagram is not
                boundary-connected, see :meth:`normal_form`.
            AxiomError : When the two are not equal up to interchange.

        Example
        -------
        The caps of the spiral look nested, but two of them can be pulled
        side by side, once the spiral is partly unrolled.

        >>> from discopy.drawing import spiral
        >>> diagram = spiral(3)
        >>> cap = diagram.boxes[1]
        >>> match = list(diagram.to_map().match((cap @ cap).to_map()))[1]
        >>> target = match.substitute(cap @ cap)
        >>> rewrite = diagram.interchanges_to(target)
        >>> assert (rewrite.dom, rewrite.cod) == (diagram, target)
        >>> len(rewrite.inside)
        28
        >>> X = Ty("X")
        >>> Box("f", X, X).interchanges_to(Box("g", X, X))
        Traceback (most recent call last):
        ...
        discopy.utils.AxiomError: f and g are not equal up to interchange.

        From :mod:`~discopy.rigid` up it still only interchanges: a snake
        is not equal to a wire up to interchange.

        >>> from discopy import rigid
        >>> snake = rigid.Diagram.id(rigid.Ty("X")).transpose()
        >>> snake.interchanges_to(rigid.Diagram.id(rigid.Ty("X")))
        Traceback (most recent call last):
        ...
        discopy.utils.AxiomError: ... are not equal up to interchange.
        """
        down = self.normalization(normalize=Diagram.normalize, left=left)
        up = other.normalization(
            normalize=Diagram.normalize, left=left).dagger()
        if down.cod != up.dom:
            raise AxiomError(messages.NOT_INTERCHANGED.format(self, other))
        layers, seen = [], {self: 0}
        for layer in (down >> up).inside:
            if layer.cod in seen:
                del layers[seen[layer.cod]:]
                seen = {
                    diagram: i for diagram, i in seen.items()
                    if i <= len(layers)}
            else:
                layers.append(layer)
                seen[layer.cod] = len(layers)
        return self.Rewrite(tuple(layers), self, other)

    def rewrite_to(self, other: Diagram, left=False) -> rewrite.Rewrite:
        """
        The rewrite of one step from the diagram to ``other``, one move
        apart: here an interchanger, see :meth:`Interchanging.at`, and from
        :mod:`~discopy.rigid` up the dagger of :class:`~discopy.rigid.Snaking`
        too, see
        :meth:`~discopy.rigid.Diagram.rewrite_to`.

        Parameters:
            other : The diagram to rewrite into.
            left : Whether the box above passes on the left when it can go
                either side, as for two scalars.

        Raises:
            AxiomError : When the diagrams are not one move apart.

        Example
        -------
        >>> X = Ty("X")
        >>> f, g = Box("f", X, X), Box("g", X, X)
        >>> print((f @ X >> X @ g).rewrite_to(X @ g >> f @ X))
        Interchanging(f, g, left=True)

        When the two boxes are equal, only the lower layer changes:

        >>> s = Box("s", Ty(), X)
        >>> print((s >> s @ X).rewrite_to(s >> X @ s))
        Interchanging(s, s)
        """
        if len(self) == len(other) and self.inside != other.inside:
            i = next(i for i, (layer, that) in enumerate(
                zip(self.inside, other.inside)) if layer != that)
            for j, side in itertools.product((i, i - 1), (left, not left)):
                if not 0 <= j < len(self) - 1:
                    continue
                try:
                    step = Interchanging.at(self, j, side)
                except AxiomError:
                    continue
                if step.cod == other:
                    return step
        raise AxiomError(messages.NOT_ONE_MOVE.format(self, other))

    @classmethod
    def from_tree(cls, tree):
        if "inside" not in tree:
            warn("Outdated dumps", DeprecationWarning)
            boxes, offsets = map(from_tree, tree["boxes"]), tree["offsets"]
            return cls.decode(from_tree(tree["dom"]), zip(boxes, offsets))
        result, factory = super().from_tree(tree), cls.Layer
        if all(type(layer) is factory for layer in result.inside):
            return result
        return cls(tuple(  # layers dumped before their level had one
            factory(*layer, normalise=False) if issubclass(
                factory, type(layer)) else layer for layer in result.inside),
            result.dom, result.cod, _scan=False)


@Diagram.extend
class Box(cat.Box, Diagram):
    """
    A box is a diagram with a :code:`name` and the layer of just itself inside.

    Parameters:
        name : The name of the box.
        dom : The domain of the box, i.e. the input.
        cod : The codomain of the box, i.e. the output.
        data (any) : Extra data in the box, default is :code:`None`.
        is_dagger (bool, optional) : Whether the box is dagger.
        locations (Iterable[str], optional) : The names of the effects the
            box has, none by default, see :attr:`Diagram.locations`.

    Other parameters
    ----------------

    draw_as_spider : bool, optional
        Whether to draw the box as a spider.
    draw_as_wires : bool, optional
        Whether to draw the box as wires, e.g.
        :class:`~discopy.symmetric.Swap`.
    draw_as_braid : bool, optional
        Whether to draw the box as a a braid, e.g. :class:`braided.Braid`.
    draw_as_crossing : bool, optional
        Whether to draw a box on two wires as the wires of a swap with a
        circle around where they meet, e.g. the crossing of the ZW calculus,
        see :meth:`~discopy.drawing.backend.Backend.draw_crossing`.
    drawing_name : str, optional
        The name to use when drawing the box.
    latex : str, optional
        The LaTeX of the label of the box, by default its ``drawing_name``
        as :func:`~discopy.utils.latex_name` writes it, see :meth:`to_latex`.
    tikzstyle_name : str, optional
        The name a spider's TikZ style starts with, followed by its colour and
        shape, e.g. :code:`"Z_green_circle"` for a green circle named "Z".
    color : str, optional
        The color to use when drawing the box, one of
        :code:`"transparent", "red", "green", "blue", "yellow", "black"` or any
        other matplotlib colour, e.g. :data:`~discopy.config.TRANSPARENT`
        for a spider drawn unfilled.
        Default is :code:`"black" if draw_as_spider else "transparent"`.
    shape : str, optional
        The shape to use when drawing a spider,
        one of :code:`"circle", "rectangle"`.

    Examples
    --------
    >>> f = Box("f", Ty("X", "Y"), Ty("Z"))
    >>> assert Id(Ty("X", "Y")) >> f == f == f >> Id(Ty("Z"))
    >>> assert Id(Ty()) @ f == f == f @ Id(Ty())
    >>> assert f == f[::-1][::-1]

    Coloured wires separate matplotlib regions.

    >>> red, green, blue = map(Colour, ("red", "green", "blue"))
    >>> X = Ty(Wire("X", red, green))
    >>> Y = Ty(Wire("Y", green, blue))
    >>> Z = Ty(Wire("Z", red, blue))
    >>> coloured = Box("coloured", X @ Y, Z)
    >>> coloured.draw(doctest="docs/_static/monoidal/coloured-box.svg")

    .. image:: /_static/monoidal/coloured-box.svg
        :align: center

    A box with args, i.e. a bubble, is drawn around its arg, as a square
    when their boundaries differ in length, or as a frame with a slot for
    each of its args, side by side or vertically.

    >>> X, Y = map(Ty, "XY")
    >>> f, g, h = Box("f", X, Y ** 3), Box("g", Y, Y @ Y), Box("h", X, Y)
    >>> d = (f.bubble(dom=X ** 3, cod=Y, draw_as_square=True) >> g).bubble()
    >>> d.draw(doctest="docs/_static/monoidal/bubble-example.svg")

    .. image:: /_static/monoidal/bubble-example.svg
        :align: center

    >>> b = f.bubble(g, h >> h[::-1], dom=X, cod=Y @ Y)
    >>> b.draw(doctest="docs/_static/monoidal/bubble-multiple-args.svg")

    .. image:: /_static/monoidal/bubble-multiple-args.svg
        :align: center

    >>> b = f.bubble(g, h, dom=X, cod=Y @ Y, draw_vertically=True)
    >>> b.draw(doctest="docs/_static/monoidal/frame-vertical-args.svg")

    .. image:: /_static/monoidal/frame-vertical-args.svg
        :align: center

    Coloured frames distinguish their outside, frame and slot regions.

    >>> red, blue = map(Colour, ("red", "blue"))
    >>> X = Ty(Wire("X", red, blue))
    >>> f = Box("f", X, X)
    >>> frame = f.bubble(
    ...     dom=Ty(Wire("boundary", blue, red)),
    ...     cod=Ty(Wire("boundary", blue, red)),
    ...     draw_as_frame=True)
    >>> frame.draw(doctest="docs/_static/monoidal/coloured-frame.svg")

    .. image:: /_static/monoidal/coloured-frame.svg
        :align: center

    The diagrams of a category with ``draw_left_to_right`` are drawn left to
    right, and a box whose args are drawn in another direction than its
    own category is drawn as one box with its args across it, on a
    background of its ``frame_colour``. This is how to draw "Very big car" in
    higher-order DisCoCat :cite:p:`ToumiDeFelice25`: each word is a lambda
    term, drawn top to bottom, whose body is a diagram, drawn left to right:

    >>> @category
    ... class Body(Diagram):
    ...     ob, draw_left_to_right = Ty, True
    >>> class Primitive(Box, Body):
    ...     pass
    >>> n, n_n = Ty("n"), Ty("n ← n")
    >>> x, B = Primitive("x", Ty(), n), Primitive("B", n, n)
    >>> C = Primitive("C", Ty(), n)
    >>> style = dict(color="green", frame_colour="red")
    >>> very = Box("λfx · ffx", Ty(), Ty("(n ← n) ← (n ← n)"),
    ...            color="green", height=2)
    >>> big = Box.from_args(
    ...     x >> B, dom=Ty(), cod=n_n, drawing_name="λx ·", **style)
    >>> car = Box.from_args(C, dom=Ty(), cod=n, **style)
    >>> very_big = Box.from_args(
    ...     x >> B >> B, dom=very.cod @ n_n, cod=n_n, drawing_name="λx ·",
    ...     **style)
    >>> very_big_car = Box.from_args(C >> B >> B, dom=n_n @ n, cod=n, **style)
    >>> diagram = (very @ big @ car).foliation()\\
    ...     >> very_big @ n >> very_big_car
    >>> diagram.draw(doctest="docs/_static/monoidal/very-big-car.svg")

    .. image:: /_static/monoidal/very-big-car.svg
        :align: center

    A box with args drawn in its own direction is a box with holes, e.g.
    "with" as a frame with a hole on either side, named in its top left:

    >>> A, y = Primitive("A", Ty(), n), Primitive("y", Ty(), n)
    >>> W = lambda *args: Primitive(
    ...     "W", Ty(), n, args=args, drawing_name="W",
    ...     draw_as_frame=True, draw_vertically=True)
    >>> with_ = Box.from_args(
    ...     W(y, x), dom=Ty(), cod=Ty("(n → n) ← n"), drawing_name="λxy ·",
    ...     **style)
    >>> with_attitude = Box.from_args(
    ...     W(y, A), dom=with_.cod @ n, cod=Ty("n → n"), drawing_name="λy ·",
    ...     **style)
    >>> diagram = (Box.from_args(C, dom=Ty(), cod=n, **style) @ with_
    ...            @ Box.from_args(A, dom=Ty(), cod=n, **style)).foliation()\\
    ...     >> n @ with_attitude\\
    ...     >> Box.from_args(
    ...         W(C, A), dom=n @ with_attitude.cod, cod=n, **style)
    >>> diagram.draw(
    ...     doctest="docs/_static/monoidal/concepts-with-attitude.svg")

    .. image:: /_static/monoidal/concepts-with-attitude.svg
        :align: center

    A tree writes the locations of a box sorted, and reads them back:

    >>> f = Box("f", Ty("X"), Ty("X"), locations={"mem", "io"})
    >>> f.to_tree()["locations"]
    ['io', 'mem']
    >>> assert Box.from_tree(f.to_tree()) == f
    """

    serialised_attrs = (*cat.Box.serialised_attrs, "locations")

    def __init__(self, name: str, dom: Ty, cod: Ty, *,
                 locations: Iterable[str] = frozenset(), **params):
        if isinstance(locations, str):
            raise TypeError(messages.LOCATIONS_NOT_A_STRING.format(
                locations, locations))
        locations = frozenset(locations)
        for location in locations:
            assert_isinstance(location, str)
        vars(self)["locations"] = locations
        draw_as_frame, draw_as_square, draw_vertically = (
            params.pop("draw_as_frame", None),
            params.pop("draw_as_square", None),
            params.pop("draw_vertically", False))
        dom, cod = map(self.cast_ob, (dom, cod))
        if (dom.dom, dom.cod) != (cod.dom, cod.cod):
            raise AxiomError(messages.NOT_GLOBULAR.format(
                dom.dom, dom.cod, cod.dom, cod.cod))
        if params.get("args") and params.get("drawing_name") is None\
                and "drawing_name" not in vars(self):
            params["drawing_name"] = ""
        for attr in BOX_DRAWING_ATTRIBUTES:
            if attr in params:
                setattr(self, attr, params.pop(attr))
        cat.Box.__init__(self, name, dom, cod, **params)
        if self.args:
            self.bubble_drawing(draw_as_frame, draw_as_square, draw_vertically)
        inside = () if self.is_identity\
            else (self.Layer(self, normalise=False), )
        Diagram.__init__(self, inside, dom, cod)

    def bubble_drawing(
            self, draw_as_frame: bool | None, draw_as_square: bool | None,
            draw_vertically: bool):
        """
        Set how a box with args is drawn: as a bubble around its one arg
        when their boundaries have as many wires, else as a square, or as a
        frame with a slot for each arg, side by side or vertically.

        Parameters:
            draw_as_frame : Whether to draw the box as a frame.
            draw_as_square : Whether to draw the box as a square.
            draw_vertically : Whether to draw the frame slots vertically.
        """
        self.draw_vertically = draw_vertically
        if len(self.args) == 1:
            can_draw_as_bubble = self.arg_wire_map is not None or (
                len(self.dom), len(self.cod)) == (
                len(self.arg.dom), len(self.arg.cod))
            self.draw_as_square = draw_as_square or not can_draw_as_bubble
            self.draw_as_frame = draw_as_frame or (
                not can_draw_as_bubble and not self.draw_as_square)
        else:
            self.draw_as_frame = True
            self.draw_as_square = False

    @property
    def frame_colour(self):
        """ The colour of the frame, the default of
        :data:`~discopy.config.BOX_DRAWING_ATTRIBUTES` unless given. """
        return vars(self).get(
            "frame_colour", BOX_DRAWING_ATTRIBUTES["frame_colour"](self))

    @frame_colour.setter
    def frame_colour(self, colour):
        vars(self)["frame_colour"] = colour

    @property
    def arg_wire_map(self) -> tuple[tuple[int | None, ...], ...] | None:
        """
        For the wires coming in and out of a bubble, the index of the wire of
        its arg each one goes straight through as, or ``None`` for a wire
        that ends at the bubble, the default of
        :data:`~discopy.config.BOX_DRAWING_ATTRIBUTES` unless given.

        A bubble with a wire map is drawn rounded even when it has more or
        fewer wires than its arg.

        >>> X, Y = map(Ty, "XY")
        >>> f = Box("f", X, X)
        >>> g = f.bubble(dom=Y @ X, cod=X, arg_wire_map=((None, 0), (0, )))
        >>> assert g.arg_wire_map == ((None, 0), (0, ))
        >>> assert not g.draw_as_square
        >>> F = Functor({X: X, Y: Y}, {f: f})
        >>> assert F(g).arg_wire_map == g.arg_wire_map
        >>> assert not F(g).draw_as_square
        >>> G = Functor({X: X @ X, Y: Ty()}, {f: f @ f})
        >>> assert G(g).arg_wire_map == ((0, 1), (0, 1))
        >>> g.draw(doctest="docs/_static/monoidal/bubble-wire-map.svg")

        .. image:: /_static/monoidal/bubble-wire-map.svg
            :align: center

        It has an entry for each wire coming in and coming out.

        >>> f.bubble(dom=Y @ X, cod=X, arg_wire_map=((0, ), (0, ))).draw()
        Traceback (most recent call last):
        ...
        ValueError: A wire map has an entry for each of the 2 wires coming \
in and the 1 coming out, got ((0,), (0,)).
        """
        return vars(self).get(
            "arg_wire_map", BOX_DRAWING_ATTRIBUTES["arg_wire_map"](self))

    @arg_wire_map.setter
    def arg_wire_map(self, arg_wire_map):
        vars(self)["arg_wire_map"] = arg_wire_map

    def dagger(self) -> Box:
        """
        The dagger reverses :attr:`arg_wire_map` when given, as the wires
        coming out of the bubble now come in.

        >>> X, Y = map(Ty, "XY")
        >>> g = Box("f", X, X).bubble(
        ...     dom=Y @ X, cod=X, arg_wire_map=((None, 0), (0, )))
        >>> assert g[::-1].arg_wire_map == ((0, ), (None, 0))
        >>> assert not g[::-1].draw_as_square
        >>> assert g[::-1][::-1].arg_wire_map == g.arg_wire_map
        """
        result = cast(Box, super().dagger())
        arg_wire_map = vars(self).get("arg_wire_map")
        if arg_wire_map is not None:
            result.arg_wire_map = arg_wire_map[::-1]
        return result

    def default_wire_map(self) -> tuple[tuple[int | None, ...], ...] | None:
        """
        The :attr:`arg_wire_map` of the box unless given, none by default.

        >>> f = Box("f", Ty("X"), Ty("X"))
        >>> assert f.bubble().default_wire_map() is None
        """

    def aligned_wire_map(
            self, at_end: bool = True) -> tuple[tuple[int | None, ...], ...]:
        """
        The :attr:`arg_wire_map` of a bubble whose wires go straight through as
        those of its arg aligned at their end, or at their start, the others
        ending at the bubble, e.g. the agent of a modality.

        Parameters:
            at_end : Whether to align the wires at their end.

        >>> X, Y = map(Ty, "XY")
        >>> f = Box("f", X, X)
        >>> f.bubble(dom=Y @ X, cod=X).aligned_wire_map()
        ((None, 0), (0,))
        >>> f.bubble(dom=X @ Y, cod=X).aligned_wire_map(at_end=False)
        ((0, None), (0,))
        """
        def side(outside, inside):
            common = min(outside, inside)
            shift = (outside - common, inside - common) if at_end else (0, 0)
            return tuple(
                i - shift[0] + shift[1]
                if shift[0] <= i < shift[0] + common else None
                for i in range(outside))
        return (side(len(self.dom), len(self.arg.dom)),
                side(len(self.cod), len(self.arg.cod)))

    @property
    def locations(self) -> frozenset[str]:
        """
        The locations of a box, i.e. those it was given and those of its
        args: a bubble has the effects of the diagrams inside it. The
        :meth:`fields` of a box hold only those it was given, so that a box
        rebuilt on other args, e.g. by a functor, has theirs.

        >>> X = Ty("X")
        >>> f, g = Box("f", X, X, locations={"io"}), Box("g", X, X)
        >>> assert f.bubble().locations == {"io"} and not f.bubble().is_central
        >>> F = Functor(lambda x: x, {f: g})
        >>> assert F(f.bubble()).is_central
        """
        return vars(self).get("locations", frozenset()).union(*(
            getattr(arg, "locations", ()) for arg in self.args))

    @locations.setter
    def locations(self, locations: frozenset[str]):
        vars(self)["locations"] = locations

    def fields(self, **changes) -> dict:
        """
        Those of :class:`cat.Box`, with the :attr:`locations` the box was
        given rather than those of its args.

        >>> X = Ty("X")
        >>> f = Box("f", X, X, locations={"io"})
        >>> assert f.bubble().fields()["locations"] == frozenset()
        """
        own = {"locations": vars(self).get("locations", frozenset())}\
            if "locations" in self.serialised_attrs else {}
        return super().fields(**own | changes)

    @classmethod
    def construct(cls, fields: dict):
        """
        That of :class:`cat.Box`, with the layer of the box built again on
        the boundary its fields give it, as a constructor that does not take
        them builds the layer on a boundary of its own.

        >>> class Unit(Box):
        ...     def __init__(self):
        ...         super().__init__("u", Ty(), Ty("x"))
        >>> box = Unit.construct(Unit().fields(cod=Ty("y")))
        >>> assert box.inside[0].cod == box.cod == Ty("y")
        """
        box = super().construct(fields)
        if box.inside:
            box.inside = (box.Layer(box, normalise=False), )
        return box

    def rebuild(self, **changes):
        """
        Rebuild a box, keeping the drawing attributes it was given that its
        constructor does not set, e.g. so that a dagger keeps its shape.

        >>> X = Ty("X")
        >>> merge = Box("t", X @ X, X, shape="triangle", color="red")
        >>> assert merge.dagger().shape == "triangle"
        >>> assert merge.dagger().dagger().color == "red"
        """
        box = super().rebuild(**changes)
        for attr in BOX_DRAWING_ATTRIBUTES:
            # A box with args is given an empty name unless told otherwise.
            given = attr not in vars(box) or (
                attr == "drawing_name" and box.args and not box.drawing_name
                and attr not in changes)
            if attr in vars(self) and given:
                setattr(box, attr, getattr(self, attr))
        if self.args and box.args:
            box.bubble_drawing(
                self.draw_as_frame, self.draw_as_square, self.draw_vertically)
        return box

    def to_latex(self) -> str:
        """
        The box as LaTeX mathematics, its label in a drawing: its ``latex``
        and a dagger if it is one, e.g. ``f^\\dagger``.

        >>> f = Box("f", Ty("X"), Ty("Y"))
        >>> print(f.to_latex(), f.dagger().to_latex())
        f f^{\\dagger}
        >>> print(Box("f", Ty(), Ty(), latex=r"\\phi").to_latex())
        \\phi
        """
        latex = getattr(self, "latex", None)
        latex = BOX_DRAWING_ATTRIBUTES["latex"](self) if latex is None\
            else latex
        dagger = r"\dagger" if self.is_dagger and latex else ""
        return latex_power(latex, dagger)

    def drawing_attributes(self) -> dict:
        """
        The drawing attributes the box was given that differ from those its
        constructor gives it, or else from their default in
        :data:`~discopy.config.BOX_DRAWING_ATTRIBUTES`, e.g. a colour: they
        belong to the box, so its :meth:`__repr__` and :meth:`to_tree` carry
        them, while equality ignores them.

        >>> f = Box("f", Ty("X"), Ty("Y"), color="red", height=1)
        >>> f.drawing_attributes()
        {'color': 'red'}
        >>> print(repr(f))
        monoidal.Box('f', monoidal.Ty(monoidal.Wire('X')), \
monoidal.Ty(monoidal.Wire('Y')), color='red')
        >>> g, h = eval(repr(f), Box.environment()), from_tree(f.to_tree())
        >>> assert g == h == f and g.color == h.color == "red"
        """
        if not any(attr in vars(self) for attr in BOX_DRAWING_ATTRIBUTES):
            return {}
        box, result = type(self).construct(self.fields()), {}
        for attr, default in BOX_DRAWING_ATTRIBUTES.items():
            if attr in vars(box):
                expected = vars(box)[attr]
            else:
                try:
                    expected = default(box)
                except TypeError:  # e.g. the width of a symbolic name
                    expected = None
            value = vars(self).get(attr, expected)
            if attr in vars(self) and not same(expected, value):
                result[attr] = value
            vars(box)[attr] = value
        for attr in ("draw_as_frame", "draw_as_square", "draw_vertically")\
                if self.args else ():
            if not same(getattr(box, attr), getattr(self, attr)):
                result[attr] = getattr(self, attr)
        return result

    def __repr__(self):
        result = super().__repr__()
        attributes = self.drawing_attributes()
        if not attributes or self.is_dagger and result.endswith(".dagger()"):
            return result
        written = ", ".join(
            f"{attr}={field_repr(value)}"
            for attr, value in attributes.items())
        if any(param.kind == param.VAR_KEYWORD for param in cat.code_signature(
                type(self).__init__).parameters.values()):
            return f"{result[:-1]}, {written})"
        return f"{result}.rebuild({written})"

    def to_tree(self) -> dict:
        """
        That of :class:`cat.Box`, with the :meth:`drawing_attributes`.

        >>> f = Box("f", Ty("X"), Ty("Y"), shape="triangle")
        >>> f.to_tree()["shape"]
        'triangle'
        """
        return super().to_tree() | {
            attr: field_tree(value)
            for attr, value in self.drawing_attributes().items()}

    def setoid(self):
        """
        That of :class:`cat.Box`, with the :attr:`locations` when there are
        some: two boxes with different effects are different boxes.

        >>> X = Ty("X")
        >>> assert Box("f", X, X, locations={"io"}) != Box("f", X, X)
        """
        locations = tuple(sorted(vars(self).get("locations", ())))
        return super().setoid() + ((locations, ) if locations else ())

    is_identity = False

    @classmethod
    def strategy(
            cls, *, types=None, dom=None, cod=None, locations=None):
        """
        Generate fresh free boxes, with :attr:`locations` drawn sometimes at
        the planar levels (never from :class:`~discopy.abc.SymmetricCategory`
        up unless asked explicitly), so the property matrix exercises
        located boxes without breaking the laws above them that interchange
        any two boxes, e.g. interchanging.

        Example
        -------
        >>> from hypothesis import find
        >>> assert find(Box.strategy(), lambda box: box.is_central).is_central
        >>> assert find(Box.strategy(), lambda box: box.locations).locations
        """
        from hypothesis import strategies as st

        if locations is None:
            locations = not issubclass(cls, abc.SymmetricCategory)
        if not locations:
            return super().strategy(types=types, dom=dom, cod=cod)
        types = cls.ob.strategy() if types is None else types
        doms = types if dom is None else st.just(dom)
        cods = types if cod is None else st.just(cod)
        effect_sets = st.sampled_from(
            ((), ("a", ), ("b", ), ("c", ), ("a", "b")))
        return st.tuples(st.uuids(), doms, cods, effect_sets).map(
            lambda args: cls(
                f"f_{args[0].hex}", args[1], args[2], locations=args[3]))

    @classmethod
    def atomic_strategy(cls, types=None):
        """
        Generate the atomic types a structural box is built on, those of
        one wire, drawn from ``types`` if given: a structural box of a
        composite type is a diagram of those of its atoms.

        Parameters:
            types : The strategy to draw the types from, e.g.
                :meth:`Ty.strategy`, the one wire types otherwise.

        Example
        -------
        >>> from hypothesis import find
        >>> assert find(Box.atomic_strategy(), lambda _: True) == Ty("a")
        """
        # pylint: disable-next=no-member  # the ob of a Box is a Ty
        return cls.ob.generator_strategy() if types is None\
            else types.filter(lambda typ: len(typ) == 1)

    @property
    def size(self):
        """ The number of boxes in a box, counting its arguments. """
        return 1 + sum(arg.size for arg in self.args)

    def to_drawing(
            self, args: list[string.Diagram] | None = None
            ) -> string.Diagram:
        """
        The drawing of the box around the drawings ``args`` of its args,
        theirs by default, e.g. the frames of a rewrite inside a bubble, see
        :meth:`~discopy.rewrite.Layer.frame`.

        Parameters:
            args : The drawings of its args, if not theirs.

        >>> X = Ty("X")
        >>> f = Box("f", X, X)
        >>> bubble = f.bubble()
        >>> assert bubble.to_drawing([f.to_drawing()]) == bubble.to_drawing()
        """
        if not self.args:
            result = string.Diagram.from_box(self)
            if not type(self).draw_left_to_right or "height" in vars(self)\
                    or result.box.no_label:
                return result
            # The height of a box drawn left to right is its width on the page.
            box = copy(self)
            box.height = max(1, text_width(math_label(self.to_latex())) + 1)
            if "min_width" not in vars(self):
                box.min_width = 0
            return string.Diagram.from_box(box)
        given = args
        args = [arg.to_drawing() for arg in self.args]\
            if given is None else list(given)
        directions = {type(arg).draw_left_to_right for arg in self.args}
        if len(directions) > 1:
            raise ValueError(messages.MIXED_DIRECTIONS.format(self))
        if directions != {self.draw_left_to_right}:
            # The dagger of a box daggers its args, which its drawing does as
            # it reflects them with the box: draw them as they were.
            framed = [(drawing if not self.is_dagger
                       else arg[::-1].to_drawing() if given is None
                       else drawing.dagger()).framed()
                      for arg, drawing in zip(self.args, args)]
            height = max(arg.height for arg in framed)
            nested = tuple(
                arg.stretch(height - arg.height) for arg in framed)
            width = sum(arg.width for arg in nested)\
                + DRAWING_DEFAULT["nested_margin"] * (len(nested) - 1)
            # As wide a margin around the args as above and below them, and
            # room for the label in its corner.
            latex = getattr(self, "latex", None)\
                or latex_name(self.drawing_name)
            label = text_width(math_label(latex_power(
                latex, r"\dagger" if self.is_dagger else ""))) + .25\
                if self.drawing_name else 0
            box = Box(
                self.drawing_name, self.dom.to_drawing(),
                self.cod.to_drawing(), nested=nested, latex=latex,
                color=getattr(self, "color", "white"),
                frame_colour=self.frame_colour,
                min_width=max(height + 1, label,
                              getattr(self, "min_width", 0)),
                height=max(width + 1, getattr(self, "height", 0)))
            # The box has a corner cut as its own variant, its args as theirs.
            box.is_dagger = self.is_dagger
            for attr in ("is_transpose", "is_conjugate"):
                setattr(box, attr, bool(getattr(self, attr, False)))
            return box.to_drawing()
        kwargs = dict(
            dom=self.dom.to_drawing(),
            cod=self.cod.to_drawing(),
            name="" if self.draw_as_frame else self.drawing_name)
        if not self.draw_as_frame:
            kwargs["draw_as_square"] = self.draw_as_square
            kwargs["arg_wire_map"] = self.arg_wire_map
            kwargs["colour"] = vars(self).get(
                "bubble_colour", BOX_DRAWING_ATTRIBUTES["bubble_colour"](self))
            if self.drawing_name:  # As a frame, with no dagger.
                kwargs["name"] = math_label(getattr(self, "latex", None)
                                            or latex_name(self.drawing_name))
            return string.Diagram.bubble(*args, **kwargs)
        label = text_width(math_label(latex_name(self.drawing_name)))
        result = string.Diagram.frame(
            *args, draw_vertically=self.draw_vertically,
            frame_colour=self.frame_colour,
            min_width=label + .5 if self.drawing_name else 0, **kwargs)
        # Its top and bottom edges draw the corner cut off as for a box, and
        # its label in the corner opposite, see Backend.draw_frame_corner.
        corner = (0 if getattr(self, "is_conjugate", False) else
                  1 if getattr(self, "is_transpose", False) else
                  2 if self.is_dagger else 3)
        for edge in (result.boxes[0], result.boxes[-1]):
            edge.frame_corner, edge.frame_name = corner, self.drawing_name
        return result


@Diagram.extend
class Sum(cat.Sum, Box):
    """
    A sum is a tuple of diagrams :code:`terms`
    with the same domain and codomain.

    Parameters:
        terms (tuple[Diagram, ...]) : The terms of the formal sum.
        dom (Ty) : The domain of the formal sum.
        cod (Ty) : The codomain of the formal sum.

    Example
    -------
    >>> f = Box("f", "x", "x")
    >>> print(f @ (f + f))
    (f @ x >> x @ f) + (f @ x >> x @ f)
    """
    @property
    def locations(self) -> frozenset[str]:
        """
        The locations of a sum, i.e. the union of those of its terms.

        >>> X = Ty("X")
        >>> f, g = Box("f", X, X, locations={"io"}), Box("g", X, X)
        >>> assert (f + g).locations == {"io"} and (g + g).is_central
        """
        return frozenset().union(*(term.locations for term in self.terms))

    def tensor(self, *others):
        """
        The tensor of sums distributes over the sum, i.e. its terms are the
        ``n``-ary tensors of one term from each factor.

        >>> f = Box("f", "x", "x")
        >>> assert (f + f) @ (f + f) == sum(4 * [f @ f])
        """
        if not others:
            return self
        sums = [
            other if isinstance(other, Sum) else self.Sum((other, ))
            for other in others]
        dom = self.dom.tensor(*(other.dom for other in sums))
        cod = self.cod.tensor(*(other.cod for other in sums))
        terms = tuple(
            term.tensor(*rest) for term in self.terms
            for rest in itertools.product(
                *(other.terms for other in sums)))
        return self.Sum(terms, dom, cod)

    to_drawing = Diagram.to_drawing


# The type a wire is read in while its type is mapped: the type itself when
# it is of the level of the domain or above, so that a functor reads a type
# of a higher level as that type (next#703). A context variable, not an
# attribute of the functor, so that concurrent calls do not share it, and
# paired with the functor that set it, so that another functor called from
# an object map reads its own domain's level.
_WIRE_LEVEL: ContextVar[tuple[object, type] | None] = ContextVar(
    "WIRE_LEVEL", default=None)


@Diagram.extend
class Functor(cat.Functor):
    """
    A monoidal functor is a functor that preserves the tensor product.

    Parameters:
        ob_map (Mapping[Ty, Ty]) :
            Map from atomic :class:`Ty` to :code:`cod.ob`.
        ar_map (Mapping[Box, Diagram]) : Map from :class:`Box` to :code:`cod`.
        cod (~discopy.abc.Category) : The codomain of the functor.
        colour_map (Mapping[Colour, Colour]) :
            Map from region :class:`Colour` to :code:`cod` colour.

    Important
    ---------
    The keys of the objects mapping must be atomic types, i.e. of length 1.

    Note
    ----
    Colour maps are expected to send colours to colours, so the image of an
    empty coloured identity ``Ty.id(c)`` keeps its (mapped) colour whenever
    ``cod.ob`` has an ``id`` method, e.g. ``F(Ty.id(c)) == Ty.id(F(c))``.

    Note
    ----
    A :class:`Layer` maps to the tensor of its images: the first two are
    tensored with ``@`` as in a fold, e.g. so that a type next to a
    :class:`~discopy.symmetric.Permutation` gives a wider permutation, and the
    others are whiskered and tensored in one ``n``-ary call.

    Example
    -------
    >>> X, Y, Z, W = map(Ty, "XYZW")
    >>> f0, f1 = Box("f0", X, Y, data=0.1), Box("f1", Z, W, data=1.1)
    >>> F = Functor({X: Z, Y: W, Z: X, W: Y}, {f0: f1, f1: f0})
    >>> assert F(f0) == f1 and F(f1) == f0
    >>> assert F(F(f0)) == f0
    >>> assert F(f0 @ f1) == f1 @ f0
    >>> assert F(f0 >> f0[::-1]) == f1 >> f1[::-1]
    >>> source = f0 >> f0[::-1]
    >>> Equation(F[source], F(source)).draw(
    ...     doctest="docs/_static/monoidal/functor-example.svg")

    .. image:: /_static/monoidal/functor-example.svg
        :align: center
    """

    dom = cod = Diagram
    requires = MonoidalCategory

    def __init__(
            self, ob_map=None, ar_map=None,
            dom=None, cod=None, colour_map=None):
        super().__init__(ob_map, ar_map, dom=dom, cod=cod)
        self.colour_map = MappingOrCallable(colour_map or {})

    @unbiased
    def then(self, other):
        assert_isinstance(other, Functor)
        result = super().then(other)
        if result is self or result is other:
            return result
        result.colour_map = MappingOrCallable(
            self.colour_map.then(other) if self.colour_map
            else other.colour_map)
        return result

    def __eq__(self, other):
        return super().__eq__(other) and self.colour_map == other.colour_map

    def __repr__(self):
        result = super().__repr__()
        if not self.colour_map:
            return result
        suffix = ")" if result.endswith(")") else ""
        return result[:-len(suffix) if suffix else None] + (
            f", colour_map={self.colour_map!r}{suffix}")

    def named_image(self, wire):
        """
        The image of a wire, carrying the name of its variable when it has
        one and its image is one wire, see :meth:`~discopy.cat.Ob.named`.

        >>> x = Ty("x")
        >>> F = Functor(lambda typ: Ty("y"), cod=Diagram)
        >>> assert F(x.name_wires(["a"])).inside[0].variable == "a"
        """
        result = self(wire)
        variable = getattr(wire, "variable", None)
        inside = getattr(result, "inside", ())
        if variable is None or len(inside) != 1\
                or not isinstance(inside[0], cat.Ob):
            return result
        return result.ar(inside[0].named(variable))

    def to_tree(self) -> dict:
        """
        Serialise a functor whose maps are dictionaries, its colour map
        included, see :meth:`~discopy.cat.Functor.to_tree`.

        >>> from discopy.utils import dumps, loads
        >>> X, Y, red, blue = Ty("X"), Ty("Y"), Colour("red"), Colour("blue")
        >>> F = Functor({X: Y @ Y}, {}, colour_map={red: blue})
        >>> assert loads(dumps(F)) == F
        """
        tree, colour_map = super().to_tree(), self.colour_map.mapping
        if not isinstance(colour_map, Mapping):
            raise TypeError(messages.NO_TREE_CALLABLE.format(
                "A functor", "colour_map"))
        return tree | ({"colour_map": [
            [key.to_tree(), value.to_tree()]
            for key, value in colour_map.items()]} if colour_map else {})

    @classmethod
    def from_tree(cls, tree: dict) -> Functor:
        functor = super().from_tree(tree)
        functor.colour_map = MappingOrCallable({
            from_tree(key): from_tree(value)
            for key, value in tree.get("colour_map", [])})
        return functor

    def default(self, generator: Ty | Box):
        """
        The image of a generator missing from the dictionary of a functor,
        see :meth:`cat.Functor.default`: a wire goes to the wire of the
        codomain with the same name and the image of its colours, unless
        the type of the codomain names no wire, e.g. a
        :class:`~discopy.quantum.circuit.Ty`.

        Example
        -------
        >>> red, blue = Colour("red"), Colour("blue")
        >>> X, Y = Ty(Wire("X", red, red)), Ty(Wire("Y", blue, blue))
        >>> F = Functor({X: Y}, {}, colour_map={red: blue})
        >>> Z = Ty(Wire("Z", red, red))
        >>> assert F(Box("f", X, Z)) == Box("f", Y, Ty(Wire("Z", blue, blue)))

        A natural number names no wire, so it is missing:

        >>> Functor({}, {})(Nat(1))
        Traceback (most recent call last):
        ...
        KeyError: monoidal.Nat(1)
        """
        if isinstance(generator, Box) or not isinstance(self.cod.ob, type)\
                or not issubclass(self.cod.ob, Ty):
            return super().default(generator)
        wire, = generator.inside
        if not isinstance(wire, cat.Ob)\
                or not isinstance(self.cod.ob.Box, type):
            raise KeyError(generator)
        return self.cod.ob(self.cod.ob.Box(
            wire.name, dom=self(wire.dom), cod=self(wire.cod)))

    def __call__(self, other):
        if other is None or isinstance(other, Colour):
            if not self.colour_map or (
                    other is None and other not in self.colour_map):
                return other
            return self.colour_map[other]
        if isinstance(other, Dim) and isinstance(
                other, self.dom.ob.Atom):
            return self.cod.ob.cast(self.ob_map[self.dom.ob(other)])
        if isinstance(other, Dim):
            return self.cod.ob().tensor(*(  # ty: ignore[invalid-argument-type]
                self.ob_map[x] for x in other))
        if isinstance(other, Nat):
            image = super().__call__(other.ar(1))
            return image[:0].tensor(*other.n * [image])
        if isinstance(other, Ty):
            if not other.inside:
                if not issubclass(self.cod.ob, abc.Category):
                    return self.cod.ob()
                return self.cod.ob.id(self(other.dom))
            level = other.ar if isinstance(other, self.dom.ob)\
                else self.dom.ob
            token = _WIRE_LEVEL.set((self, level))
            try:
                head, *tail = map(self.named_image, other.inside)
            finally:
                _WIRE_LEVEL.reset(token)
            return head.tensor(*tail)
        if isinstance(other, self.dom.ob.Atom):
            if isinstance(other, Wire) and other.is_dagger:
                # Map a daggered coloured generator functorially: its image is
                # the dagger of the image of the underlying generator.
                return self(other.dagger()).dagger()
            owner, level = _WIRE_LEVEL.get() or (self, self.dom.ob)
            level = level if owner is self else self.dom.ob
            result = super().__call__(level(other))
            if isinstance(other, Wire) and isinstance(result, Ty):
                expected = self(other.dom), self(other.cod)
                if (result.dom, result.cod) != expected:
                    raise AxiomError(messages.NOT_GLOBULAR.format(
                        result.dom, result.cod, *expected))
            return result
        if isinstance(other, Layer):
            images = list(map(self, other))
            head = images[0] if len(images) == 1 else images[0] @ images[1]
            return head.tensor(*(
                image if isinstance(image, abc.MonoidalCategory)
                else self.cod.ar.id(image) for image in images[2:]))
        if isinstance(other, Box) and other.args\
                and self.cod is string.Diagram:
            return other.to_drawing() if isinstance(
                self.ar_map.mapping, Mapping)\
                and other not in self.ar_map.mapping else self.ar_map[other]
        if isinstance(other, Box) and other.args\
                and not isinstance(other, cat.FunctorBox)\
                and other.method == "bubble" and issubclass(self.cod, Diagram):
            fields = other.fields()
            kept = {
                attr: fields[attr] for attr in other.serialised_attrs
                if attr in getattr(
                    self.cod, "Elementwise", self.cod.Box
                ).serialised_attrs
                and attr not in (
                    "*", "*args", "args", "dom", "cod", "method")} | {
                attr: getattr(other, attr) for attr in (
                    "drawing_name", "draw_as_frame", "draw_as_square",
                    "draw_vertically")}
            if other.arg_wire_map is not None:
                def image(outside, inside, indices):
                    widths = [len(self(X)) for X in inside]
                    starts = list(itertools.accumulate(widths, initial=0))
                    return tuple(
                        starts[k] + i if k is not None and i < widths[k]
                        else None
                        for X, k in zip(outside, indices, strict=True)
                        for i in range(len(self(X))))

                dom, cod = other.arg_wire_map
                kept["arg_wire_map"] = (
                    image(other.dom, other.arg.dom, dom),
                    image(other.cod, other.arg.cod, cod))
            return self.cod.bubble(*map(self, other.args), dom=self(other.dom),
                                   cod=self(other.cod), **kept)
        return super().__call__(other)


@dataclass
class Match:
    """ A match is a diagram with a hole, given by:

    Parameters:
        above : The diagram above the hole.
        below : The diagram below the hole.
        left : The wires left of the hole.
        right : The wires right of the hole.
    """

    above: Diagram
    below: Diagram
    left: Ty
    right: Ty

    def substitute(self, target: Diagram) -> Diagram:
        """
        Substitute a diagram inside the hole.

        Parameters:
            target : The diagram to substitute inside the hole.
        """
        return self.above >> self.left @ target @ self.right >> self.below


Map = combinatorial.Map[Diagram]


@Diagram.extend
class Equation(cat.Equation, RichDisplay):
    """
    An :class:`.cat.Equation` of diagrams, i.e. with a :meth:`draw` method,
    the ``Equation`` of :class:`Diagram`, compared on the nose. A hypergraph
    is faithful only from :class:`symmetric.Diagram
    <discopy.symmetric.Diagram>` on, whose
    ``Equation`` compares up to it: below, it is a quotient that forgets the
    regions of a planar diagram and the side of its scalars, identifies a
    braid with its inverse, a twist with the identity and the adjoints of a
    type, so a planar law is compared syntactically until each doctrine has
    a normal form of its own.

    Parameters:
        terms : The terms of the equation.
        symbol : The symbol between each pair of terms, ``"="`` by default.
        symbols : The symbols between each pair of consecutive terms, one
            fewer than the terms, overriding ``symbol``.
        space : The space between the terms when drawing the equation.
        up_to : The function up to which ``bool(equation)`` compares its terms,
            overriding the subclass' :attr:`up_to` if given.
        name : The name of the equation, ``None`` by default.

    Example
    -------
    >>> X = Ty("X")
    >>> f, g = Box("f", X, X), Box("g", X, X)
    >>> print(Equation(f, g))
    Equation(f, g)
    >>> print(Equation(f, g, name="e"))
    Equation(f, g, name='e')
    """
    space = 1

    # pylint: disable-next=too-many-arguments
    def __init__(self, *terms: Diagram, symbol=None, symbols=None, space=1,
                 up_to=None, name: str | None = None, is_dagger=False):
        super().__init__(
            *terms, symbol=symbol, symbols=symbols, up_to=up_to, name=name,
            is_dagger=is_dagger)
        self.space = space

    def dagger(self) -> Equation:
        """
        The equation read backwards, drawn with the same space.

        >>> X = Ty("X")
        >>> f, g = Box("f", X, X), Box("g", X, X)
        >>> equation = Equation(f, g, space=2)
        >>> assert equation.dagger().space == 2
        >>> assert equation.dagger().dagger() == equation
        """
        result = super().dagger()
        result.space = self.space
        return result

    def equality(self, other):
        """
        Two equations of diagrams are equal when they are equal as
        :class:`.cat.Equation` and have the same space between their terms.

        >>> X = Ty("X")
        >>> f = Box("f", X, X)
        >>> assert Equation(f, f) == Equation(f, f) != Equation(f, f, space=2)
        """
        return super().equality(other) and self.space == other.space

    __hash__ = cat.Equation.__hash__

    def __repr__(self):
        """
        The representation of a :class:`.cat.Equation`, then the space
        unless it is ``1``, after the terms if there are any.

        >>> Equation(Box("s", Ty(), Ty()), space=2)
        monoidal.Equation(monoidal.Box('s', monoidal.Ty(), monoidal.Ty()), \
space=2)
        """
        if self.space == 1:
            return super().__repr__()
        return f"{super().__repr__()[:-1]}, space={self.space!r})"

    def to_tree(self) -> dict:
        """
        Serialise an equation of diagrams, with the space between its terms,
        see :meth:`~discopy.cat.Equation.to_tree`.

        >>> from discopy.utils import dumps, loads
        >>> X = Ty("X")
        >>> equation = Equation(Box("f", X, X), Id(X), symbol="->", space=2)
        >>> loaded = loads(dumps(equation))
        >>> assert (loaded.terms, loaded.symbols, loaded.space)\\
        ...     == ((Box("f", X, X), Id(X)), ("->", ), 2)
        >>> dumps(Equation(Id(X), Id(X), space="2"))
        Traceback (most recent call last):
        ...
        TypeError: Expected int | float, got str instead.
        """
        assert_isinstance(self.space, (int, float))
        return super().to_tree() | ({} if self.space == 1 else {
            "space": self.space})

    @classmethod
    def from_tree(cls, tree: dict) -> Equation:
        equation = super().from_tree(tree)
        equation.space = tree.get("space", 1)
        assert_isinstance(equation.space, (int, float))
        return equation

    def to_drawing(self):
        return drawing.side_by_side(
            *self.terms, symbols=self.symbols, space=self.space)

    def draw(self, path=None, **params):
        """
        Drawing an equation.

        Parameters:
            path : Where to save the drawing.
            params : Passed to :meth:`Diagram.draw`.
        """
        return self.to_drawing().draw(path=path, **params)


Diagram.draw = drawing.draw
Diagram.to_gif = drawing.to_gif

Hypergraph = cospan.hypergraph.Hypergraph[Diagram]
Rewrite = rewrite.Rewrite[Diagram]


class Interchanging[category](rewrite.Equation):
    """
    The interchanger of a box ``top`` with a box ``bottom`` under it, which
    moves ``bottom`` above ``top``: the instance of ``interchanging`` with
    identities that :class:`Diagram` breaks, see
    :class:`~discopy.rewrite.Equation`, a step of the rewrites of the
    ``category``, that of ``top`` when not given.

    Parameters:
        top : The box above, i.e. before.
        bottom : The box below, i.e. after, with the wires between them.
        left : Whether ``top`` is on the left of ``bottom``, else right.

    When ``top`` has no output and ``bottom`` no input, e.g. two scalars,
    both sides give the same domain and codomain and ``left`` is the side
    ``top`` passes on: the two wind in opposite directions.

    Raises:
        AxiomError : When ``top`` and ``bottom`` share a location, see
            :attr:`Diagram.locations`.

    Example
    -------
    >>> X = Ty("X")
    >>> f, g = Box("f", X, X), Box("g", X, X)
    >>> step = Interchanging(f, g, left=True)
    >>> assert type(step) is Interchanging[Diagram]
    >>> print(step.dom, "|", step.cod)
    f @ X >> X @ g | X @ g >> f @ X
    >>> assert step.dagger() == Interchanging(g, f)
    >>> assert isinstance(step, Diagram.Equation)
    >>> assert step.terms == Diagram.interchanging.instance(
    ...     Diagram.id(X), g, f, Diagram.id(X)).terms[::-1]
    """
    serialised_attrs = ("top", "bottom", "left")
    __str__, to_tree = rewrite.Step.__str__, rewrite.Step.to_tree
    from_tree = classmethod(rewrite.Step.from_tree.__func__)

    @classmethod
    def levels(cls, C) -> tuple[type, ...]:
        """
        The equations of the category, of which an interchanger is one.

        >>> assert Interchanging.levels(Diagram)\\
        ...     == (Diagram.Equation[Diagram], )
        """
        return (C.Equation[C], )

    @staticmethod
    def category_of(*args, **kwargs) -> type:
        """ The category of the box ``top``, the first argument. """
        return (args[0] if args else kwargs["top"]).ar

    def __init__(self, top: Diagram, bottom: Diagram,
                 left=False):
        if top.locations & bottom.locations:
            raise AxiomError(
                messages.INTERCHANGER_ERROR.format(top, bottom))
        self.top, self.bottom, self.left = top, bottom, left
        first, second = (top.dom, bottom) if left else (bottom.dom, top)
        third, fourth = (top, bottom.cod) if left else (bottom, top.cod)
        terms = top.ar.interchanging.instance(*(
            x if isinstance(x, Diagram) else top.ar.id(x)
            for x in (first, second, third, fourth))).terms
        rewrite.Equation.__init__(
            self, *(terms[::-1] if left else terms),
            name=f"Interchanging({top}, {bottom}"
            + (", left=True)" if left else ")"))

    def __repr__(self):
        return f"monoidal.Interchanging({self.top!r}, {self.bottom!r}"\
            + (", left=True)" if self.left else ")")

    def dagger(self) -> Interchanging:
        return type(self)(self.bottom, self.top, not self.left)

    def frame(self, t: float) -> string.Diagram:
        """
        The two boxes, or blocks, move apart, swap their rows and move back,
        see :func:`~discopy.drawing.monoidal.interchanging`.

        Parameters:
            t : The fraction of the way, from ``0`` to ``1``.
        """
        from discopy.drawing.monoidal import interchanging
        return interchanging(self, t)

    @classmethod
    def at(cls, diagram: Diagram, i: int, left=False,
           blocks: tuple[int, int] = (1, 1)) -> rewrite.Rewrite:
        """
        The interchanger of layers ``i`` and ``i + 1`` of a diagram with one
        box in each layer, whiskered by the rest: its codomain is
        ``diagram.interchange(i, i + 1, left)``, see
        :meth:`Diagram.interchange`. With ``blocks``, the interchanger of
        two blocks of consecutive layers, each moving as one box does: the
        upper and the lower block, each trimmed of the wires it does not
        touch, see :meth:`Diagram.trim`, are ``top`` and ``bottom``.

        Parameters:
            diagram : The diagram to rewrite.
            i : The layer of the box above, or the first of the upper block.
            left : Whether the box above is on the left when it can be
                either, as for two scalars.
            blocks : The numbers of layers of the upper and the lower block.

        Raises:
            AxiomError : When the two boxes are connected or share a
                location, or either layer has more than one box.

        Example
        -------
        >>> X = Ty("X")
        >>> f, g = Box("f", X, X), Box("g", X, X)
        >>> diagram = f @ X @ X >> X @ X @ g >> f @ X @ X
        >>> step = Interchanging.at(diagram, 0)
        >>> print(step)
        Interchanging(f, X @ g, left=True) >> f @ X @ X
        >>> assert step.cod == diagram.interchange(0, 1)
        >>> Interchanging.at(f >> g, 0)
        Traceback (most recent call last):
        ...
        discopy.utils.AxiomError: Boxes f and g do not commute.
        >>> Interchanging.at((f @ g).foliation() >> f @ X, 0)
        Traceback (most recent call last):
        ...
        discopy.utils.AxiomError: Layers 0 and 1 of f @ g >> f @ X \
do not have one box each.

        Two blocks interchange in one step:

        >>> diagram = f @ X >> f @ X >> X @ g
        >>> step = Interchanging.at(diagram, 0, blocks=(2, 1))
        >>> print(step)
        Interchanging(f >> f, g, left=True)
        >>> assert step.cod == X @ g >> f @ X >> f @ X
        """
        n, m = blocks
        if any(len(diagram.inside[j].boxes) != 1
               for j in range(i, i + n + m)):
            raise AxiomError(messages.NOT_ONE_BOX.format(i, i + 1, diagram)
                             if n + m == 2 else messages.NOT_ONE_BOX_EACH
                             .format(diagram[i:i + n + m]))
        (above, top, _), (beside, bottom, _) = (
            diagram[i:i + n].trim(), diagram[i + n:i + n + m].trim())
        off0, off1 = len(above), len(beside)
        wires = diagram.inside[i + n].dom
        is_left = off1 >= off0 + len(top.cod)
        is_right = off0 >= off1 + len(bottom.dom)
        if is_left and (left or not is_right):
            start, end = off0, off1 + len(bottom.dom)
            step = cls(top, wires[off0 + len(top.cod):off1] @ bottom, True)
        elif is_right:
            start, end = off1, off0 + len(top.cod)
            step = cls(top, bottom @ wires[off1 + len(bottom.dom):off0])
        else:
            raise AxiomError(messages.INTERCHANGER_ERROR.format(top, bottom))
        return step.whisker(left=wires[:start], right=wires[end:]).whisker(
            left=diagram[:i], right=diagram[i + n + m:])


string.Diagram.ob = Ty
Id = Diagram.id


class TermBase(cat.TermBase):
    """
    A term of a monoidal category, i.e. of the planar linear kappa calculus:
    a :class:`~discopy.cat.TermBase` with a list of variables as context,
    each one wire, and a type as stack. A term in a context
    :math:`\\Gamma` with a stack :math:`A` of inputs still to be applied
    and one output :math:`b`

    .. math::

        \\Gamma_1, \\Gamma_2 \\vdash e : A \\to b
        \\qquad \\text{denotes} \\qquad
        \\Gamma_1 \\otimes A \\otimes \\Gamma_2 \\to b

    - an :class:`Application` :math:`e(c)` feeds a term :math:`c` with no
      stack to the first inputs of the stack of :math:`e`, putting the
      context of :math:`c` where they were
    - a :class:`Kappa` :math:`\\kappa x. e` moves a block of variables from
      the context to the stack, where they stand

    Terms are linear, each variable occurs once, and planar, the context is
    in the order of the occurrences and nothing ever crosses, so that they
    evaluate with composition and whiskering alone.

    Attributes:
        freevars (list[Variable]): The context, in the order of the domain.
        stack (Ty): The inputs still to be applied.
        offset (int | None): The number of free variables left of the stack,
            ``None`` when the term has no place for one: a term with no
            stack that is not a :class:`Kappa`.
        cod (Ty): The codomain, one wire unless the term is the expression
            of a :func:`let` binding several variables, or none.

    Example
    -------
    >>> X, Y = map(Ty, "XY")
    >>> f, a, b = Constant(Box("f", X @ Y, X)), Variable("a", X), \\
    ...     Variable("b", Y)
    >>> term = f(a)
    >>> assert term.freevars == [a] and term.offset == 1
    >>> assert term.stack == Y and term.dom == X @ Y and term.cod == X
    >>> assert term(b).dom == X @ Y and term(b).offset is None
    >>> g, h = Box("g", X, Y), Box("h", X @ Y @ X, Y)
    >>> term = (X @ X @ X)(
    ...     lambda a, b, c: Constant(h)(a, Constant(g)(b), c))
    >>> assert term.eval() == X @ g @ X >> h
    """
    stack: Ty
    cod: Ty
    Sampler: ClassVar[type[Sampler]]

    Let: ClassVar[type[Let]]
    arrow = Diagram
    strategy = classmethod(cat.TermBase.strategy.__func__)

    @classmethod
    def environment(cls) -> dict:
        """
        The :func:`let` a statement prints as, in any module of terms.

        >>> X = Ty("X")
        >>> term = let(Variable("a", X), lambda b: b)
        >>> assert eval(str(term), {**TermBase.environment(), "a": term.arg})\\
        ...     == term
        """
        return {**super().environment(), "let": let}

    @staticmethod
    def wires(typ: Ty) -> list[Ty]:
        """ The types of one wire a type is made of. """
        return [typ[i:i + 1] for i in range(len(typ))]

    def types(self, variables: Sequence[cat.Variable]) -> Ty:
        """ The tensor of the types of some variables. """
        return self.cod[:0].tensor(*(x.cod for x in variables))

    @property
    def dom(self) -> Ty:
        """ The domain: the stack between the two halves of the context. """
        offset = len(self.freevars) if self.offset is None else self.offset
        return self.types(self.freevars[:offset]) @ self.stack\
            @ self.types(self.freevars[offset:])

    @property
    def locations(self) -> frozenset[str]:
        """
        The locations of the boxes in the term.

        >>> X = Ty("X")
        >>> io = Constant(Box("io", X, X, locations={"io"}))
        >>> h = Constant(Box("h", X @ X, X))
        >>> u, b = Variable("u", X), Variable("b", X)
        >>> assert h(u, io(b)).locations == {"io"} and not h(u, b).locations
        """
        return frozenset().union(*(
            getattr(constant.box, "locations", ())
            for constant in self.constants))

    def before(self, variable: Variable) -> frozenset[str]:
        """
        The locations of the subterms evaluated before ``variable`` in
        :meth:`eval`, empty on a leaf: an expression substituted for the
        variable crosses them, see :meth:`Let.contractible`.

        >>> X = Ty("X")
        >>> io = Constant(Box("io", X, X, locations={"io"}))
        >>> u = Variable("u", X)
        >>> assert not u.before(u) and not io.before(u)
        """
        # pylint: disable=unused-argument  # a leaf has no subterms
        return frozenset()

    @classmethod
    def from_diagram(cls, diagram: Diagram) -> cat.TermBase:
        """
        The term of a diagram with one output, see
        :meth:`Diagram.to_term`: a variable for each wire that needs one,
        named after the variable its wire carries, see
        :meth:`Diagram.name_wires`, with underscores appended while a
        variable of that name is live, as :meth:`~discopy.cat.Variable.fresh`
        does, and ``x0, x1, ...`` for a wire that carries none, or of
        several outputs from :mod:`~discopy.feedback` up, where terms side by
        side are a :class:`~discopy.feedback.monoidal.Tuple`, see
        :meth:`side_by_side`.

        Parameters:
            diagram : The diagram to read.
        """
        if len(diagram.cod) != 1 and cls.Tuple is None:
            raise ValueError(messages.NOT_ONE_OUTPUT.format(diagram.cod))
        taken = {wire.variable for typ in [diagram.dom] + [
            box.cod for box in diagram.boxes] for wire in typ.inside}
        fresh = (name for name in map("x{}".format, count())
                 if name not in taken)

        def name(typ, live):
            result: list = []
            for wire in cls.wires(typ):
                variable = wire.inside[0].variable
                names = {x.name for x in live + result}
                if variable is None:
                    variable = next(fresh)
                while variable in names:
                    variable += "_"
                result.append(cls.Variable(variable, wire))
            return result

        inputs = name(diagram.dom, [])
        wires, steps = list(inputs), []
        for layer in diagram.inside:
            for box, offset in layer.boxes_and_offsets:
                arguments = wires[offset:offset + len(box.dom)]
                outputs = cls.rewire(box, arguments)
                if outputs is None:
                    outputs = name(box.cod, wires[:offset] + wires[
                        offset + len(box.dom):])
                    steps.append((cls.read(box, arguments), outputs, offset))
                wires[offset:offset + len(box.dom)] = outputs
        for expression, outputs, offset in reversed(steps):
            wires = [expression] if outputs == wires else [cls.Let(
                cls.bind(outputs, cls.side_by_side(wires), offset),
                expression)]
        result = cls.side_by_side(wires)
        return (cls.bind(inputs, result) if inputs else result)\
            .canonical_form()

    @classmethod
    def side_by_side(cls, terms: list) -> cat.TermBase:
        """
        The one term of a list, or the terms side by side from
        :mod:`~discopy.feedback` up, see
        :meth:`~discopy.cat.TermBase.from_python`.

        >>> a = Variable("a", Ty("X"))
        >>> assert TermBase.side_by_side([a]) == a
        """
        return terms[0] if len(terms) == 1 else cls.from_python(tuple(terms))

    @classmethod
    def read(cls, box: Box, arguments: Sequence = ()) -> cat.TermBase:
        """
        The term a box applied to the variables on its inputs reads as in
        :meth:`from_diagram`: its constant applied to them, but for a
        :class:`~discopy.feedback.monoidal.Feedback`, which reads as the
        :class:`~discopy.feedback.monoidal.FeedbackTerm` of its argument, and a
        :class:`~discopy.feedback.monoidal.Trace`, as its
        :class:`~discopy.traced.monoidal.TraceTerm`.

        >>> X = Ty("X")
        >>> f, a = Box("f", X, Ty("Y")), Variable("a", X)
        >>> assert TermBase.read(f, [a]) == Constant(f)(a)
        """
        return cls.Constant(box)(*arguments)

    @classmethod
    def rewire(cls, box: Box, arguments: list) -> list | None:
        """
        The variables on the outputs of a box that a term reads as wiring
        rather than as a constant, given those on its inputs: ``None`` in a
        monoidal category, where every box is a constant, a permutation of
        them in a symmetric one.
        """
        # pylint: disable=unused-argument  # every box is a constant here
        return None

    @classmethod
    # pylint: disable-next=too-many-arguments,too-many-positional-arguments
    def generate(cls, cod: Ty, choices: Sequence[int], types: Sequence[Ty],
                 letters: Sequence[str | None]) -> cat.TermBase:
        """
        Build a term of codomain ``cod`` from a sequence of ``choices``, as
        :meth:`~discopy.closed.monoidal.TermBase.generate` does: its inputs are
        bound by a kappa or left free, named ``v0, v1, ...``, and the
        variable bound at each level is named by the letter at that level,
        see :class:`Sampler`.

        Example
        -------
        >>> X, Y = map(Ty, "XY")
        >>> print(TermBase.generate(Y, [1, 0, 0, 2, 2, 1, 2], [X], "ab"))
        X(lambda a0: let(c0(a0), lambda b1, a2: c1(b1, a2)))
        >>> print(TermBase.generate(Y, [1, 2, 1, 2, 2, 0, 2], [X], "ab"))
        let(c0, lambda a0, b1: c1(a0, b1, v0))
        """
        sampler = cls.Sampler(cls, iter(choices), types, letters)
        dom = [sampler.choose(types) for _ in range(sampler.choose(range(3)))]
        if sampler.choose((False, True)):
            return sampler.state(cod, tuple(
                cls.Variable(f"v{i}", typ)
                for i, typ in enumerate(dom)))
        variables = tuple(
            sampler.bound(i, typ) for i, typ in enumerate(dom))
        body = sampler.state(cod, variables, len(dom))
        return cls.bind(variables, body) if variables else body

    @classmethod
    def shapes(cls, *, types=None, cod=None) -> st.SearchStrategy[tuple]:
        """
        Generate the arguments of :meth:`generate` but its letters, with
        types of one wire each.
        """
        from hypothesis import strategies as st

        types = st.sampled_from(GENERATORS).map(cls.functor.cod.ob)\
            if types is None else types
        return st.tuples(
            types if cod is None else st.just(cod), cls.choices(),
            st.lists(types, min_size=1, max_size=3))

    @axiom
    def normal_form_soundness(cls, term: Self) -> AbstractEquation:
        """
        Beta reduction is sound up to interchange, see
        :class:`InterchangeEquation`: a term, its normal form and that of
        the reading of its foliation evaluate to diagrams of one orbit. The
        reading is there for beta reduction to change the order of its
        boxes, those of a layer left to right: a generated term already
        evaluates its arguments in the order its normal form does.
        """
        diagram = term.eval()
        reading = diagram.foliation().to_term()
        return InterchangeEquation(
            diagram, term.normal_form().eval(), reading.normal_form().eval())

    normal_form_completeness = cat.TermBase.normal_form_completeness\
        .failing(messages.STATEMENTS_DO_NOT_COMMUTE)


@TermBase.extend
class Variable(TermBase, cat.Variable):
    """
    A variable with a name and a type of one wire, an identity diagram.

    Parameters:
        name : The name of the variable.
        cod : The type of the variable.

    Example
    -------
    >>> X = Ty("X")
    >>> assert Variable("a", X).eval() == Diagram.id(X)
    >>> Variable("a", X @ X)
    Traceback (most recent call last):
        ...
    ValueError: Expected exactly one output, got X @ X: a term has one.

    Its type is of the level of its terms or of one below, so that one of a
    level neither above nor below raises, and so does a kappa binding it:

    >>> from discopy import balanced, feedback
    >>> balanced.Variable("a", feedback.monoidal.Ty("X"))
    Traceback (most recent call last):
        ...
    TypeError: Expected a type of balanced.Ty, got one of \
feedback.monoidal.Ty instead.
    """

    def __init__(self, name: str, cod: Ty):
        ob = self.functor.cod.ob
        if isinstance(cod, Ty) and not isinstance(cod, ob):
            raise TypeError(messages.MIXED_LEVELS.format(
                factory_name(ob.level), factory_name(cod.level)))
        if len(cod) != 1:
            raise ValueError(messages.NOT_ONE_OUTPUT.format(cod))
        super().__init__(name, cod)
        self.stack = cod[:0]


@TermBase.extend
class Constant(TermBase, cat.Constant):
    """
    A box as a term, with its domain as stack. It prints as the name of the
    box, so that a term reads as a program calling its boxes.

    Parameters:
        box : The box.

    Example
    -------
    >>> X, Y = map(Ty, "XY")
    >>> f = Box("f", X, Y)
    >>> assert Constant(f).stack == X and Constant(f).eval() == f
    >>> print(Constant(f)(Variable("a", X)))
    f(a)
    """


@TermBase.extend
class Application(TermBase, cat.Application):
    """
    The application of a term to an argument with no stack, which takes the
    first inputs of the stack: the context of the argument goes where they
    were, so that nothing crosses.

    Parameters:
        func : The term that is applied.
        arg : The argument, a term with no stack.

    Example
    -------
    >>> X, Y = map(Ty, "XY")
    >>> g, a, b = Constant(Box("g", X @ Y, X)), Variable("a", X), \\
    ...     Variable("b", Y)
    >>> assert g(a, b) == Application(Application(g, a), b)
    >>> assert g(a, b).freevars == [a, b]
    >>> g(b)
    Traceback (most recent call last):
        ...
    ValueError: g of stack X @ Y does not apply to b of stack Ty() and \
type Y.
    """

    def __init__(self, func: TermBase, arg: TermBase):
        # pylint: disable=super-init-not-called  # a context is a list here
        assert_isinstance(func, TermBase)
        assert_isinstance(arg, TermBase)
        self.scan_constants(func, arg)
        self.outermost(func, arg)
        if arg.stack or func.offset is None\
                or func.stack[:len(arg.cod)] != arg.cod:
            raise ValueError(messages.NOT_APPLICABLE.format(
                func, func.stack, arg, arg.stack, arg.cod))
        self.func, self.arg = func, arg
        before = self.share(func.freevars[:func.offset], arg.freevars)
        self.freevars = self.share(before, func.freevars[func.offset:])
        self.stack, self.cod = func.stack[len(arg.cod):], func.cod
        self.offset = len(before) if self.stack else None

    @staticmethod
    def share(*contexts: list) -> list:
        """
        The context of terms side by side: their free variables in turn,
        which have to be disjoint where nothing is copied.
        """
        result = [x for context in contexts for x in context]
        if len(set(result)) < len(result):
            raise ValueError("Expected disjoint free variables.")
        return result

    def eval(self, functor=None):
        functor = self.identity(functor)
        func, identity = self.func, functor.cod.id
        left = identity(functor(self.types(func.freevars[:func.offset])))
        right = identity(functor(
            self.stack @ self.types(func.freevars[func.offset:])))
        return left @ self.eval_arg(functor) @ right >> func.eval(functor)

    def before(self, variable: Variable) -> frozenset[str]:
        """
        The locations of the subterms evaluated before ``variable``, see
        :meth:`TermBase.before`: those of the argument and of what runs
        before it in the term applied, when ``variable`` is free there, and
        none of the term applied when it is free in the argument, which
        runs first.

        >>> X = Ty("X")
        >>> io = Constant(Box("io", X, X, locations={"io"}))
        >>> h = Constant(Box("h", X @ X, X))
        >>> u, b = Variable("u", X), Variable("b", X)
        >>> assert h(u, io(b)).before(u) == {"io"}
        >>> assert not h(u, io(b)).before(b)
        """
        if variable in self.arg.freevars:
            return self.arg.before(variable)
        if variable in self.func.freevars:
            return self.arg.locations | self.func.before(variable)
        return frozenset()

    def canonical_form(self):
        """
        The canonical form of an application, see
        :meth:`~discopy.cat.TermBase.canonical_form`: a statement that is
        the argument of a term is lifted out of it, so that the term is
        applied in its body, unless doing so crosses a subterm with
        overlapping :attr:`~TermBase.locations`.

        Example
        -------
        >>> X, Y = map(Ty, "XY")
        >>> k = Constant(Box("k", X, Y @ Y))
        >>> h, g = Constant(Box("h", Y @ Y, X)), Constant(Box("g", X, Y))
        >>> term = g(let(k(Variable("a", X)), lambda b, c: h(b, c)))
        >>> print(term.canonical_form())
        let(k(a), lambda b, c: g(h(b, c)))
        """
        result = self.func.canonical_form()(self.arg.canonical_form())
        if result.stack:
            return result
        head, arguments = result.spine
        after: frozenset[str] = frozenset()
        for i in reversed(range(len(arguments))):
            statement = arguments[i]
            if isinstance(statement, Let)\
                    and statement.arg.locations.isdisjoint(after):
                others = arguments[:i] + arguments[i + 1:]
                variables, body = statement.func.rename(head, *others)
                before = head(*arguments[:i])
                return statement.Let(statement.bind(
                    variables, before(body, *arguments[i + 1:]),
                    before.offset + statement.func.offset),
                    statement.arg).canonical_form()
            after |= statement.locations
        return result


@TermBase.extend
class Kappa(TermBase, cat.Kappa):
    """
    The abstraction of a block of ``variables`` of the ``body``, contiguous
    in its context and left of its stack if it has one: they join the stack
    at its front, so that the kappa of a term is the same diagram. A kappa
    is the outermost abstraction of a term or the head of a :class:`Let`,
    see :meth:`~discopy.cat.Application.outermost`, and one of no variable
    has a body with no stack.

    Parameters:
        variables : The variables to bind, in the order of the context.
        body : The term in which they are bound.
        offset : The number of free variables left of the stack, needed
            when nothing says where it is, no variable and no stack in the
            body: the place for a box with no output.

    Note
    ----
    Applying a type to a Python function names the variables after the
    parameters, one for each wire, see :meth:`Ty.__call__`.

    Example
    -------
    >>> X, Y = map(Ty, "XY")
    >>> f, a, b = Constant(Box("f", X @ Y, X)), Variable("a", X), \\
    ...     Variable("b", Y)
    >>> term = Kappa((b, ), f(a, b))
    >>> assert term.freevars == [a] and term.stack == Y
    >>> assert term == Y(lambda b: f(a, b)) and term.eval() == f.box
    >>> assert Kappa((a, ), f(a)).stack == X @ Y
    >>> Kappa((a, ), term)
    Traceback (most recent call last):
        ...
    ValueError: Expected a kappa outermost or bound by a let, got \
Y(lambda b: f(a, b)): below closed, there is no exponential to type an \
abstraction anywhere else.
    >>> Kappa((), f(a), 1)
    Traceback (most recent call last):
        ...
    ValueError: Expected a variable to bind over the stack of f(a): a kappa \
of no variable has nothing to join it.
    >>> Kappa((b, a), f(a, b))
    Traceback (most recent call last):
        ...
    ValueError: Expected a block of variables next to the stack of f(a, b), \
got b, a.

    A box with no output is put between two wires by an ``offset``:

    >>> e, c = Constant(Box("e", X, Ty())), Variable("c", X)
    >>> term = let(e(a), lambda: f(c, b), offset=1)
    >>> assert term.freevars == [c, a, b]
    >>> assert term.eval() == X @ e.box @ Y >> f.box
    >>> let(e(a), lambda: f(c, b))
    Traceback (most recent call last):
        ...
    ValueError: Expected an offset for the abstraction of no variable in \
f(c, b), which has no stack to say where it stands.
    >>> Y(lambda b: f(c, b), offset=0)
    Traceback (most recent call last):
        ...
    ValueError: Expected offset 1 for the abstraction of b in f(c, b), got 0.
    """
    offset: int
    unbound: ClassVar[str] = messages.NOT_A_BLOCK

    @staticmethod
    def place(variables, body):
        """
        The number of free variables left of the stack: where the first of
        the variables stands in the context of the body, or else where its
        stack does, ``None`` when it has none.
        """
        return body.freevars.index(variables[0]) if variables\
            else body.offset

    def __init__(self, variables: tuple[Variable, ...], body: cat.TermBase,
                 offset: int | None = None):
        # pylint: disable=super-init-not-called  # a context is a list here
        assert_isinstance(body, cat.TermBase)
        self.scan_constants(body)
        variables = tuple(variables)
        start = self.start(variables, body, offset)
        stop = start + len(variables)
        if tuple(body.freevars[start:stop]) != variables\
                or body.offset not in (None, stop):
            raise ValueError(self.unbound.format(
                body, ", ".join(x.name for x in variables)))
        self.variables, self.body, self.offset = variables, body, start
        self.freevars = body.freevars[:start] + body.freevars[stop:]
        self.cod = body.cod
        self.stack = body.types(variables) @ body.stack

    @staticmethod
    def binds(variables: tuple, body: cat.TermBase) -> bool:
        """
        Whether a body has the variables to bind: distinct ones, free in
        it, each used exactly once where nothing is copied or discarded.
        """
        return len(set(variables)) == len(variables)\
            and set(variables) <= set(body.freevars)

    @classmethod
    def start(cls, variables: tuple, body: cat.TermBase,
              offset: int | None) -> int:
        """
        The number of free variables left of the stack: where the
        variables or the stack of the body :meth:`place` it, or else the
        ``offset``, which is refused when it says otherwise.
        """
        names = ", ".join(x.name for x in variables) or "no variable"
        if isinstance(body, cat.Kappa):
            raise ValueError(messages.NOT_OUTERMOST.format(body))
        if not variables and body.stack:
            raise ValueError(messages.NOTHING_TO_BIND.format(body))
        if not cls.binds(variables, body):
            raise ValueError(cls.unbound.format(body, names))
        expected = cls.place(variables, body)
        start = expected if offset is None else offset
        if start is None:
            raise ValueError(messages.NO_OFFSET.format(body))
        rest = len(set(body.freevars).difference(variables))
        wanted = f"from 0 to {rest}" if expected is None else expected
        valid = expected is not None or 0 <= start <= rest
        if not valid or expected not in (None, start):
            raise ValueError(
                messages.WRONG_OFFSET.format(wanted, names, body, start))
        return start

    def before(self, variable: Variable) -> frozenset[str]:
        """
        The locations of the subterms evaluated before a free ``variable``
        in the body, see :meth:`TermBase.before`, none for a bound one.

        >>> X = Ty("X")
        >>> io = Constant(Box("io", X, X, locations={"io"}))
        >>> h = Constant(Box("h", X @ X, X))
        >>> u, b = Variable("u", X), Variable("b", X)
        >>> assert Kappa((b, ), h(u, io(b))).before(u) == {"io"}
        >>> assert not Kappa((u, ), h(u, io(b))).before(u)
        """
        if variable in self.variables:
            return frozenset()
        return self.body.before(variable)

    def canonical_form(self):
        """
        The kappa of the canonical form of its body, see
        :meth:`~discopy.cat.TermBase.canonical_form`.

        >>> X, Y = map(Ty, "XY")
        >>> f, g = Constant(Box("f", X, Y)), Constant(Box("g", Y, X))
        >>> print(X(lambda a: let(f(a), lambda b: g(b))).canonical_form())
        X(lambda a: g(f(a)))
        """
        return type(self)(
            self.variables, self.body.canonical_form(), self.offset)

    def rename(self, *terms: cat.TermBase) -> tuple[tuple, cat.TermBase]:
        """
        The variables and the body of a kappa, its variables renamed when
        they are free in one of the terms, so that a term it is moved into
        captures none of them.

        Parameters:
            terms : The terms in whose scope the body is moved.

        Example
        -------
        >>> X = Ty("X")
        >>> f, a = Constant(Box("f", X, X)), Variable("a", X)
        >>> variables, body = X(lambda a: f(a)).rename(a)
        >>> print(variables, body)
        (monoidal.Variable('a_', monoidal.Ty(monoidal.Wire('X'))),) f(a_)
        """
        variables, body = list(self.variables), self.body
        free = {x for term in terms for x in term.freevars}
        for i, variable in enumerate(variables):
            if variable in free:
                variables[i] = self.Variable.fresh(
                    variable.name, variable.cod, body, *terms)
                body = body.substitute({variable: variables[i]})
        return tuple(variables), body


@TermBase.factory
class Let(Application):
    """
    The statement ``let x = c in e``: a :class:`Kappa` of the variables
    ``x``, over a body ``e`` with no stack, applied to an expression ``c``
    of their types, with no stack either. It binds as many variables as
    the expression has outputs, so that it names the outputs of a box with
    several, and it evaluates as the application it is: the expression,
    then the body.

    Beta reduction is the inlining of a statement, see :meth:`normal_form`:
    a term of :mod:`~discopy.cat` has none, since a sequence of boxes needs
    no name for the output of one.

    Parameters:
        func : The kappa of the variables over the body.
        arg : The expression.

    Example
    -------
    >>> X, Y = map(Ty, "XY")
    >>> f, g = Constant(Box("f", X, Y)), Constant(Box("g", Y, X))
    >>> a = Variable("a", X)
    >>> term = let(f(a), lambda b: g(b))
    >>> assert term == Let(Y(lambda b: g(b)), f(a))
    >>> print(term)
    let(f(a), lambda b: g(b))
    >>> assert term.eval() == f.box >> g.box
    >>> assert term.normal_form() == g(f(a))
    >>> Let(Constant(Box("k", Y @ Y, X)), f(a))
    Traceback (most recent call last):
        ...
    ValueError: Expected the kappa of a body with no stack, of the type of \
f(a), got k.
    """
    func: Kappa
    statement = True

    def __init__(self, func: Kappa, arg: cat.TermBase):
        if not isinstance(func, cat.Kappa) or func.body.stack\
                or func.stack != arg.cod:
            raise ValueError(messages.NOT_A_LET.format(arg, func))
        super().__init__(func, arg)

    def __str__(self):
        return f"let({self.arg}, {self.func.function})"

    def eval_arg(self, functor):
        """
        The image of the expression, its outputs carrying the names of the
        variables of the statement, see :meth:`Diagram.name_wires`. A
        variable introduces no output of its own: its wire takes its name
        from the enclosing binder, and so does an output that comes from
        no box, e.g. that of a statement whose expression is a variable.

        >>> x, y = Ty("x"), Ty("y")
        >>> f = Constant(Box("f", x, y))
        >>> term = let(f(Variable("a", x)), lambda b: b)
        >>> image = term.eval_arg(term.identity(None))
        >>> assert image.cod.inside[0].variable == "b"
        >>> assert TermBase.reading(x(lambda a: let(a, lambda b: b)))
        """
        result = self.arg.eval(functor)
        if isinstance(self.arg, cat.Variable):
            return result
        if not isinstance(result, Diagram) or len(result.cod) != len(
                self.func.variables) or not all(isinstance(
                    wire, cat.Ob) for wire in result.cod.inside):
            return result
        names = [x.name for x in self.func.variables]
        probe = result.name_wires(cod=names)
        passed = {
            getattr(new, "variable", None) for new, old in zip(
                probe.dom.inside, result.dom.inside)
            if getattr(new, "variable", None)
            and not getattr(old, "variable", None)}
        return result.name_wires(
            cod=[None if name in passed else name for name in names])

    @staticmethod
    def contractible(func: Kappa, arg: cat.TermBase) -> bool:
        """
        Whether a statement is a redex to contract: it binds one variable,
        which may be free in the expression, which it shadows, e.g. in
        ``let(f(a), lambda a: g(a))``, and its :attr:`~TermBase.locations`
        are disjoint from every subterm evaluated before that variable.
        """
        return len(func.variables) == 1 and arg.locations.isdisjoint(
            func.body.before(func.head))

    def normal_form(self):
        """
        Inline the expression of the statement in place of its variable,
        when it binds one, see :meth:`contractible`: the substitution is
        kept only when it keeps the context of the term, so that nothing
        crosses.
        """
        func, arg = self.func.normal_form(), self.arg.normal_form()
        redex = type(self)(func, arg)
        if not self.contractible(func, arg):
            return redex
        result = func.body.substitute({func.head: arg})
        return result if result.context == redex.context else redex

    def canonical_form(self):
        """
        Rewrite the statements of a term, and never a lambda: inline one
        whose expression has one output used once, see :meth:`normal_form`,
        and move one nested on the left of another to the right, the
        commuting conversion ``let(let(e, lambda y: f), lambda u: h) ==
        let(e, lambda y: let(f, lambda u: h))``.

        Example
        -------
        >>> X, Y = map(Ty, "XY")
        >>> k, h = Constant(Box("k", X, Y @ Y)), Constant(Box("h", Y @ Y, X))
        >>> a = Variable("a", X)
        >>> term = let(let(k(a), lambda b, c: k(h(b, c))),
        ...            lambda d, e: h(d, e))
        >>> print(term.canonical_form())
        let(k(a), lambda b, c: let(k(h(b, c)), lambda d, e: h(d, e)))
        >>> print(let(k(a), lambda b, c: h(b, c)).canonical_form())
        let(k(a), lambda b, c: h(b, c))
        >>> f, g = Constant(Box("f", X, Y)), Constant(Box("g", Y, X))
        >>> assert let(f(a), lambda b: g(b)).canonical_form() == g(f(a))
        """
        func, arg = self.func.canonical_form(), self.arg.canonical_form()
        if isinstance(arg, Let):
            variables, expression = arg.func.rename(func)
            return type(self)(self.bind(
                variables, type(self)(func, expression),
                func.offset + arg.func.offset), arg.arg).canonical_form()
        redex = type(self)(func, arg)
        if not self.contractible(func, arg):
            return redex
        result = func.body.substitute({func.head: arg})
        return result.canonical_form()\
            if result.context == redex.context else redex


type Term = Variable | Constant | Application | Kappa | Let


def let(expression: cat.TermBase, body: Callable,
        offset: int | None = None) -> Let:
    """
    Bind the outputs of an ``expression`` in the ``body`` of a Python
    function, a variable for each output named after its parameters, see
    :class:`Let`.

    Parameters:
        expression : The term that is evaluated, with no stack.
        body : A function from a variable for each output to a term.
        offset : Passed to :class:`Kappa`, for an expression of no output.

    Example
    -------
    >>> X, Y = map(Ty, "XY")
    >>> k, h = Constant(Box("k", X, Y @ Y)), Constant(Box("h", Y @ Y, X))
    >>> term = let(k(Variable("a", X)), lambda b, c: h(b, c))
    >>> print(term)
    let(k(a), lambda b, c: h(b, c))
    >>> assert term.eval() == k.box >> h.box
    """
    kappa = expression.Kappa.from_callable(
        expression.cod, offset)(body)
    return highest(
        kappa.Let, expression.Let)(kappa, expression)


class InterchangeEquation(Equation):
    """
    An :class:`Equation` between diagrams which holds when
    they are equal up to interchange, i.e. as morphisms of the free monoidal
    category rather than of the premonoidal one: when the others are in the
    :meth:`orbit` of the first under interchangers.

    The hypergraphs of such diagrams are equal, and the converse fails: a
    hypergraph forgets on which side of a wire a box with no wire sits. No
    interchanger moves it across a wire that runs from the domain to the
    codomain, only round the end of one: above a state or below an effect.

    Example
    -------
    >>> X, Y = map(Ty, "XY")
    >>> f, s = Box("f", X, Y), Box("s", Ty(), Ty())
    >>> assert InterchangeEquation(s @ X >> f, f >> s @ Y, s @ f)
    >>> assert not InterchangeEquation(s @ X, X @ s)
    >>> assert (s @ X).to_hypergraph() == (X @ s).to_hypergraph()
    >>> cap, cup = Box("cap", Ty(), X), Box("cup", X @ X, Ty())
    >>> assert InterchangeEquation(
    ...     X @ s >> X @ cap >> cup, s @ X >> X @ cap >> cup)

    Note
    ----
    The search is exhaustive and an orbit grows as the factorial of the
    number of boxes that commute: this is for small diagrams, such as a law
    draws. A boundary-connected diagram has a normal form instead, see
    :cite:t:`DelpeuchVicary22` and :meth:`Diagram.normal_form`.
    """
    def __bool__(self):
        first, *others = (term.to_staircases() for term in self.terms)
        orbit = self.orbit(first, *others)
        return all(other in orbit for other in others)

    @staticmethod
    def swaps(diagram: Diagram, i: int) -> list[Diagram]:
        """
        The interchanges of layer ``i`` with the one above it: none when
        the two boxes do not commute, two when a box with no input goes
        either side of a box with no output, one otherwise.

        Example
        -------
        >>> X = Ty("X")
        >>> e, s = Box("e", X, Ty()), Box("s", Ty(), X)
        >>> for diagram in InterchangeEquation.swaps(e >> s, 1):
        ...     print(diagram)
        s @ X >> X @ e
        X @ s >> e @ X
        >>> assert not InterchangeEquation.swaps(s >> e, 1)
        """
        result = []
        for left in (False, True):
            try:
                swapped = diagram.interchange(i, i - 1, left=left)
            except AxiomError:
                continue
            result += [swapped] if swapped not in result else []
        return result

    @classmethod
    def orbit(cls, diagram: Diagram, *until: Diagram) -> list[Diagram]:
        """
        The diagrams that a diagram with one box in each layer rewrites
        into by interchangers, itself first, breadth first: all of them,
        or as many as it takes to find every diagram of ``until``.

        Example
        -------
        >>> X = Ty("X")
        >>> f, g = Box("f", X, X), Box("g", X, X)
        >>> for diagram in InterchangeEquation.orbit(f @ X >> X @ g):
        ...     print(diagram)
        f @ X >> X @ g
        X @ g >> f @ X
        >>> assert len(InterchangeEquation.orbit(f @ g @ f @ g)) == 24
        >>> assert len(InterchangeEquation.orbit(f >> g)) == 1
        """
        result, seen, missing = [diagram], {diagram}, set(until) - {diagram}
        position = 0
        while position < len(result) and (missing or not until):
            current, position = result[position], position + 1
            found = dict.fromkeys(
                swapped for i in range(1, len(current))
                for swapped in cls.swaps(current, i) if swapped not in seen)
            result += found
            seen.update(found)
            missing.difference_update(found)
        return result


@TermBase.factory
@dataclass
class Sampler:
    """
    Samples a term with no stack from a sequence of choices, one per node,
    taking leaves once it runs out, see :meth:`TermBase.generate`.

    The term is planar and linear: each subterm is given the variables it
    uses, in order, and a node :meth:`split` them between its subterms. It
    is a leaf, a fresh constant applied to subterms, or a statement binding
    up to two outputs between the variables left for its body.

    Parameters:
        terms : The terms to sample, i.e. their factories.
        choices : The choices left, consumed one per node.
        types : The types of one wire the variables are drawn from.
        letters : The letters naming the bound variables, one per level.
        counter : The numbers of the constants built.

    Example
    -------
    >>> X, Y = map(Ty, "XY")
    >>> sampler = Sampler(TermBase, iter([2, 0, 1, 1, 0, 0, 0]), [X], "a")
    >>> print(sampler.state(Y, (Variable("v", X), Variable("w", X))))
    let(c0(v), lambda: c1(w), offset=0)
    """
    terms: type[TermBase]
    choices: Iterator[int]
    types: Sequence[Ty]
    letters: Sequence[str | None]
    counter: Iterator[int] = field(default_factory=count)

    def choose(self, options: Sequence):
        """ Pick an option by the next choice, the first when they ran out. """
        return options[next(self.choices, 0) % len(options)]

    def constant(
            self, dom: Sequence[Ty], cod: Sequence[Ty]) -> cat.Constant:
        """ A fresh constant between the tensors of two lists of types. """
        C = self.terms.functor.cod
        return self.terms.Constant(C.Box(
            f"c{next(self.counter)}", C.ob().tensor(*dom),
            C.ob().tensor(*cod)))

    def bound(self, level: int, cod: Ty,
              shadowed: cat.Variable | None = None) -> cat.Variable:
        """
        The variable bound at a given level, named by its letter or after
        the variable it shadows, see :meth:`~discopy.cat.TermBase.bound_name`.
        """
        return self.terms.Variable(
            self.terms.bound_name(self.letters, level, shadowed), cod)

    def shuffle(self, bound: tuple) -> tuple:
        """
        The bound variables in the order a term uses them: their own in a
        monoidal category, picked by a choice where there is exchange.
        """
        return bound

    def spine(
            self, cod: Sequence[Ty], bound: tuple[cat.Variable, ...]
            ) -> cat.TermBase:
        """ A fresh constant applied to the bound variables in order. """
        return self.constant([x.cod for x in bound], cod)(*bound)

    def split(self, bound: tuple, n: int) -> list[tuple]:
        """ The bound variables cut into ``n`` contiguous blocks. """
        cuts = sorted(
            self.choose(range(len(bound) + 1)) for _ in range(n - 1))
        return [bound[i:j] for i, j in zip([0] + cuts, cuts + [len(bound)])]

    def state(self, cod: Ty, bound: tuple[cat.Variable, ...] = (),
              level: int = 0) -> cat.TermBase:
        """
        A term of a given type with no stack and the bound variables as
        context: a leaf when the choices ran out, else what the next
        choice picks.
        """
        kind, bound = next(self.choices, 0) % 3, self.shuffle(bound)
        if kind == 0:
            return bound[0] if [x.cod for x in bound] == [cod]\
                else self.spine([cod], bound)
        if kind == 1:
            dom = [self.choose(self.types)
                   for _ in range(1 + self.choose(range(2)))]
            return self.constant(dom, [cod])(*(
                self.state(typ, block, level)
                for typ, block in zip(dom, self.split(bound, len(dom)))))
        left, middle, right = self.split(bound, 3)
        types = [
            self.choose(self.types) for _ in range(self.choose((1, 0, 2)))]
        used_up = [x for x in dict.fromkeys(middle) if x not in left + right]
        variables = tuple(
            self.bound(level + i, typ, next(iter(used_up[i:]), None))
            for i, typ in enumerate(types))
        inside = self.shuffle(left + variables + right)
        expression = self.state(types[0], middle, level) if len(types) == 1\
            else self.spine(types, middle)
        body = self.state(cod, inside, level + len(types))
        return self.terms.Let(
            self.terms.bind(variables, body, len(left)), expression)


Diagram.TermBase = Ty.TermBase = TermBase

__getattr__ = deprecated_alias(__name__, {"PRO": "Nat"})


Bubble = Box.from_args
