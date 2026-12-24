"""
:meth:`~discopy.cat.Arrow.__str__` prints the image of an arrow under the
functor :func:`TEXT` into :class:`Text`. Like :func:`~discopy.tree.TREE`,
it acts on layers, whereas :func:`~discopy.lean.to_lean` acts on boxes.

A layer is a generator rather than the tensor of its boxes, so that a layer
of several boxes, e.g. one made by
:meth:`~discopy.monoidal.Diagram.foliation`, prints as one. The tensor of
:class:`Text` is that of diagrams, so on the layers of one box the functor
is a monoidal one:

>>> from discopy.monoidal import Box, Diagram, Ty
>>> F = TEXT(Diagram)
>>> X, Y, Z = map(Ty, "XYZ")
>>> f, g = Box("f", X, Y), Box("g", Z, X)
>>> assert F(f @ g) == F(f) @ F(g)
>>> print(F(f @ g))
f @ Z >> Y @ g

Summary
-------

.. autosummary::
    :template: class.rst
    :nosignatures:
    :toctree:

    Label
    Text

.. admonition:: Functions

    .. autosummary::
        :template: function.rst
        :nosignatures:
        :toctree:

        TEXT
        summands
        same_terms
        compose

"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cache
from itertools import product
from typing import Any

from discopy import abc, cat
from discopy.testable import TestableGeneric
from discopy.utils import assert_iscomposable, assert_isparallel


@dataclass(frozen=True)
class Label:
    """
    An object of :class:`Text`: the string of a type, and whether it is the
    unit, which whiskering leaves out.

    Parameters:
        text : The string of the type.
        is_unit : Whether it is the unit.
        source : The original object, to print a typed zero.

    >>> print(Label("X") @ Label("Ty()", True) @ Label("Y"))
    X @ Y
    """
    text: str
    is_unit: bool = False
    source: Any = field(default=None, compare=False, repr=False)

    @classmethod
    def of(cls, x) -> Label:
        """
        The label of an object, the unit when it is a type with no wire.

        >>> from discopy.monoidal import Ty
        >>> assert Label.of(Ty()) == Label("Ty()", True)
        """
        return cls(str(x), isinstance(x, cat.Ob) and not getattr(
            x, "inside", True), x)

    def tensor(self, *others: Label) -> Label:
        """ The tensor of labels, their strings joined by ``@``. """
        labels = (self, *others)
        sources = [x.source for x in labels if x.text]
        if sources and all(x is not None for x in sources):
            return Label.of(sources[0].tensor(*sources[1:]))
        parts = [x.text for x in labels if not x.is_unit]
        if parts:
            return Label(" @ ".join(parts))
        return next((x for x in labels if x.text), self)

    __matmul__ = tensor

    def __str__(self):
        return self.text


def summands(f):
    """ An ordinary arrow contributes one term, a zero none.

    >>> X = Label("X")
    >>> assert summands(Text.id(X)) == (Text.id(X), )
    """
    return (f, ) if f.terms is None else f.terms


def same_terms(f, g):
    """ A singleton sum equals its term, as for :class:`~discopy.cat.Sum`.

    >>> X = Label("X")
    >>> assert same_terms(Text.zero(X, X) + Text.id(X), Text.id(X))
    """
    return type(f) is type(g) and f.is_parallel(g) and tuple(
        t.inside for t in summands(f)) == tuple(t.inside for t in summands(g))


def compose(f, *others):
    """ Concatenate layers, distributing over ordered sums in both exports.

    >>> X = Label("X")
    >>> assert compose(Text.id(X), Text.id(X)) == Text.id(X)
    """
    if not others:
        return f
    arrows = (f, *others)
    for left, right in zip(arrows, others):
        assert_iscomposable(left, right)
    if any(a.terms is not None for a in arrows):
        terms = tuple(compose(*choice) for choice in product(
            *map(summands, arrows)))
        return type(f)((), f.dom, others[-1].cod, terms)
    return type(f)(tuple(x for a in arrows for x in a.inside),
                   f.dom, others[-1].cod)


@dataclass(frozen=True, eq=False)
class Text[category](abc.MonoidalCategory[Any, "Text"], TestableGeneric):
    """
    A morphism of the category of printed arrows: the string of each layer,
    from a :class:`Label` to a :class:`Label`. Composition concatenates the
    layers and the tensor is that of diagrams, the first whiskered by the
    domain of the second, then the second by the codomain of the first.

    Parameters:
        inside : The string of each layer.
        dom : The domain.
        cod : The codomain.
        terms : The terms of a formal sum, or ``None`` for a list of layers.

    >>> X, Y = Label("X"), Label("Y")
    >>> f = Text(("f", ), X, Y)
    >>> print(f @ f, "|", Text.id(X))
    f @ X >> Y @ f | Id(X)
    """
    inside: tuple[str, ...]
    dom: Label
    cod: Label
    terms: tuple[Text, ...] | None = None

    ob = Label

    @classmethod
    def checked_params(cls) -> tuple:
        """ None, printed layers are generated in the source category. """
        return ()

    @classmethod
    def id(cls, dom: Label) -> Text:
        return cls((), dom, dom)

    @classmethod
    def zero(cls, dom: Label, cod: Label) -> Text:
        return cls((), dom, cod, ())

    def __add__(self, other):
        assert_isparallel(self, other)
        return type(self)((), self.dom, self.cod,
                          summands(self) + summands(other))

    __eq__ = same_terms
    then = compose

    def whisker(self, *, left: Label | None = None,
                right: Label | None = None) -> Text:
        """ Each layer with ``left`` and ``right`` on either side. """
        left, right = left or Label("", True), right or Label("", True)
        terms = None if self.terms is None else tuple(
            t.whisker(left=left, right=right) for t in self.terms)
        return type(self)(tuple(
            str(left @ Label(layer) @ right) for layer in self.inside),
            left @ self.dom @ right, left @ self.cod @ right, terms)

    def tensor(self, *others: Text) -> Text:
        result = self
        for other in others:
            result = result.whisker(right=other.dom).then(
                other.whisker(left=result.cod))
        return result

    def __str__(self):
        if self.terms == ():
            dom, cod = self.dom, self.cod
            return str(self.category.zero(
                dom.text if dom.source is None else dom.source,
                cod.text if cod.source is None else cod.source))
        if self.terms:
            return " + ".join(f"({term})" for term in self.terms)
        return " >> ".join(self.inside) or f"Id({self.dom})"


@cache
def TEXT(category: type) -> cat.Functor:
    """ The functor printing the layers of arrows of ``category``.

    >>> F = TEXT(cat.Arrow)
    >>> print(F(cat.Arrow.zero(cat.Ob("X"), cat.Ob("Y"))))
    cat.Sum((), X, Y)
    """
    cod = Text[category]  # ty: ignore[invalid-type-form]

    def ob_map(x):
        return Label.of(x)

    def image(f):
        return cod(tuple(map(str, f.inside)), ob_map(f.dom), ob_map(f.cod))

    return cat.Functor(ob_map, image, dom=abc.Category, cod=cod)
