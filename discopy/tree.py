"""
:meth:`~discopy.cat.Arrow.to_tree` reads the image of :func:`TREE`
in :class:`Tree`. Each layer contributes one tree,
even when it contains several boxes. :func:`~discopy.utils.loads` reads
the resulting JSON.

Summary
-------

.. autosummary::
    :template: class.rst
    :nosignatures:
    :toctree:

    Tree

.. admonition:: Functions

    .. autosummary::
        :template: function.rst
        :nosignatures:
        :toctree:

        merge
        TREE
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cache
from typing import Any

from discopy import abc, cat
from discopy.testable import TestableGeneric
from discopy.text import compose, same_terms, summands
from discopy.utils import assert_isparallel, factory_name, from_tree


def merge(left: dict, right: dict) -> dict:
    """
    The tensor of the trees of two types, the unit being one with no wire.

    >>> from discopy.monoidal import Ty
    >>> X, Y = Ty("X"), Ty("Y")
    >>> assert merge(X.to_tree(), Y.to_tree()) == (X @ Y).to_tree()
    >>> assert merge(Ty().to_tree(), X.to_tree()) == X.to_tree()
    """
    if not left:
        return right
    if not right:
        return left
    if not left.get("inside", left.get("n")):
        return right
    if not right.get("inside", right.get("n")):
        return left
    if "n" in left and "n" in right:
        return {"factory": left["factory"], "n": left["n"] + right["n"]}
    return {"factory": left["factory"],
            "inside": left["inside"] + right["inside"]}


@dataclass(frozen=True, eq=False)
class Tree[category](abc.MonoidalCategory[Any, "Tree"], TestableGeneric):
    """
    A morphism of the category of serialised arrows: the tree of each layer,
    from the tree of a type to that of a type. A box retains its own
    factory when serialised as a term of a sum. Composition concatenates
    the layers. The tensor whiskers each diagram by the opposite boundary
    of the other, merging adjacent types as
    :meth:`~discopy.monoidal.Layer.normalise` does.
    Plumbing that merges with a type, e.g. a
    :class:`~discopy.symmetric.Permutation`, is whiskered beside it, so the
    tensor is that of diagrams where types are the only plumbing. Plain
    arrows of :mod:`~discopy.cat` compose but have no tensor.

    Parameters:
        inside : The tree of each layer.
        dom : The tree of the domain.
        cod : The tree of the codomain.
        terms : The terms of a sum, or ``None`` for a list of layers.
        factory : The original class, before composition.
        box : A generator's own tree, distinct from its enclosing layer.

    >>> from discopy.monoidal import Box, Diagram, Ty
    >>> X, Y = Ty("X"), Ty("Y")
    >>> f, g = Box("f", X, Y), Box("g", Y, X)
    >>> F = TREE(Diagram)
    >>> assert F(f) @ F(g) == F(f @ g)
    >>> assert F(f) >> F(g) == F(f >> g)
    >>> assert F(f + f).to_tree() == (f + f).to_tree()
    """
    inside: tuple[dict, ...]
    dom: dict
    cod: dict
    terms: tuple[Tree, ...] | None = None
    factory: type | None = field(default=None, compare=False)
    box: dict | None = field(default=None, compare=False)

    ob = dict

    @classmethod
    def checked_params(cls) -> tuple:
        """ None, layer trees are generated in the source category. """
        return ()

    @classmethod
    def id(cls, dom: dict) -> Tree:
        return cls((), dom, dom)

    @classmethod
    def zero(cls, dom: dict, cod: dict) -> Tree:
        return cls((), dom, cod, ())

    def __add__(self, other):
        assert_isparallel(self, other)
        return type(self)((), self.dom, self.cod,
                          summands(self) + summands(other))

    __eq__ = same_terms
    then = compose

    def to_tree(self) -> dict:
        """ The JSON tree, including the factory of a sum and of each term. """
        if self.terms is not None:
            zero = self.category.zero(from_tree(self.dom), from_tree(self.cod))
            tree = zero.to_tree()
            if self.terms:
                tree["terms"] = [term.to_tree() for term in self.terms]
            return tree
        if self.box is not None:
            return self.box
        return {"factory": factory_name(self.factory or self.category),
                "inside": list(self.inside), "dom": self.dom, "cod": self.cod}

    def whisker(self, *, left: dict | None = None,
                right: dict | None = None) -> Tree:
        """ Each layer with the type ``left`` and ``right`` on either side. """
        left, right = left or {}, right or {}

        def whiskered(layer):
            if "inside" not in layer:
                raise TypeError("Only layer trees can be whiskered.")
            inside = list(layer["inside"])
            for side, index in ((left, 0), (right, -1)):
                if not side.get("inside", side.get("n")):
                    continue
                if inside[index].get("factory") == side["factory"]:
                    inside[index] = merge(side, inside[index]) if index == 0\
                        else merge(inside[index], side)
                else:
                    inside.insert(len(inside) if index else 0, side)
            return {**layer, "inside": inside}
        terms = None if self.terms is None else tuple(
            t.whisker(left=left, right=right) for t in self.terms)
        return type(self)(tuple(map(whiskered, self.inside)),
                          merge(merge(left, self.dom), right),
                          merge(merge(left, self.cod), right), terms)

    def tensor(self, *others: Tree) -> Tree:
        result = self
        for other in others:
            result = result.whisker(right=other.dom).then(
                other.whisker(left=result.cod))
        return result


@cache
def TREE(category: type) -> cat.Functor:
    """ The functor serialising the layers of arrows of ``category``.

    >>> F = TREE(cat.Arrow)
    >>> X = cat.Ob("X")
    >>> zero = cat.Arrow.zero(X, X)
    >>> assert F(zero).to_tree() == zero.to_tree()
    """
    cod = Tree[category]  # ty: ignore[invalid-type-form]

    def ob_map(x):
        return x.to_tree()

    def image(f):
        return cod(tuple(layer.to_tree() for layer in f.inside),
                   ob_map(f.dom), ob_map(f.cod), factory=type(f),
                   box=f.to_tree() if isinstance(f, cat.Box) else None)

    return cat.Functor(ob_map, image, dom=abc.Category, cod=cod)
