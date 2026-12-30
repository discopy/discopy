# -*- coding: utf-8 -*-

"""
The free `braided category
<https://ncatlab.org/nlab/show/braided+monoidal+category>`_, i.e. diagrams with
braids.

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
    BraidWord
    Braid
    BraidSliding
    DoubleBraiding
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

        hexagon
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Sequence
from functools import cached_property
from itertools import groupby
from typing import ClassVar

from discopy import cat, config, monoidal, messages, rewrite
from discopy.abc import BraidedCategory, SpacialCategory
from discopy.cat import category, kappa_calculus, Structural
from discopy.drawing import string
from discopy.drawing.backend import Backend, bezier_subcurve
from discopy.drawing.string import between
from discopy.python import finset
from discopy.utils import (
    export,
    assert_isatomic, assert_iscomposable, AxiomError, BinaryBoxConstructor,
    classproperty, deprecated_alias, factory_key, factory_name, from_tree,
    Point)


class Wire(monoidal.Wire):
    """
    A braided object is a self-dagger :class:`monoidal.Wire`. From braided
    categories onwards colours stop making sense, i.e. we cannot add colours to
    braids or swaps in any meaningful way, so it defaults to no colour.
    """
    def dagger(self) -> Wire:
        return self


class Layer(monoidal.Layer):
    """
    A braided layer is a monoidal layer whose plumbing is a
    :class:`BraidWord` when it braids its wires, and a type otherwise.

    Example
    -------
    >>> X, Y, Z = map(Ty, "XYZ")
    >>> layer = Layer(BraidWord(X @ Y, [1]), Z)
    >>> assert layer == Layer(BraidWord(X @ Y @ Z, [1]))
    """


@category
class Diagram(monoidal.Diagram, BraidedCategory):
    """
    A braided diagram is a monoidal diagram with :class:`Braid` boxes.

    Parameters:
        inside(Layer) : The layers inside the diagram.
        dom (monoidal.Ty) : The domain of the diagram, i.e. its input.
        cod (monoidal.Ty) : The codomain of the diagram, i.e. its output.
    """
    braid_sliding = BraidedCategory.braid_sliding.failing(
        messages.NO_BRAID_GROUP)

    Box: ClassVar[type["monoidal.Box"]]
    Braid: ClassVar[type["Braid"]]
    Functor: ClassVar[type["Functor"]]
    Sum: ClassVar[type["monoidal.Sum"]]
    BraidWord: ClassVar[type["BraidWord"]]
    Plumbing = classproperty(lambda cls: cls.BraidWord)
    Layer = Layer
    scalar_sliding = SpacialCategory.scalar_sliding.failing(
        messages.FREE_SCALAR)

    @classmethod
    def braid(cls, left: monoidal.Ty, right: monoidal.Ty) -> Diagram:
        """
        The diagram braiding :code:`left` over :code:`right`.

        Parameters:
            left : The type on the top left and bottom right.
            right : The type on the top right and bottom left.

        Note
        ----
        This calls :func:`hexagon` and :attr:`Braid`.
        """
        return hexagon(cls, cls.Braid)(left, right)

    def simplify(self) -> Diagram:
        """
        Remove braids followed by their dagger, splitting the layers of more
        than one box into staircases first, see :meth:`to_staircases`.

        Example
        -------
        >>> X, Y = map(Ty, "XY")
        >>> f, g = Box("f", X, X), Box("g", Y, Y)
        >>> diagram = (f @ g >> Braid(X, Y) >> Braid(X, Y)[::-1]).foliation()
        >>> assert diagram.simplify() == f @ Y >> X @ g
        """
        if any(len(layer.boxes) > 1 for layer in self.inside):
            return self.to_staircases().simplify()
        boxes, offsets = self.boxes, self.offsets
        for i, (f, g) in enumerate(zip(boxes, boxes[1:])):
            if offsets[i] == offsets[i + 1]\
                    and isinstance(f, Braid) and f == g[::-1]:
                inside = self.inside[:i] + self.inside[i + 2:]
                return self.ar(
                    inside, self.dom, self.cod, _scan=False).simplify()
        return self

    def rewrite_to(self, other: Diagram, left=False) -> rewrite.Rewrite:
        """
        The rewrite of one step from the diagram to ``other``: an
        interchanger, see :meth:`~discopy.monoidal.Diagram.rewrite_to`, or
        the dagger of :class:`DoubleBraiding` when :meth:`simplify` removes
        a braid and its inverse.

        Parameters:
            other : The diagram to rewrite into.
            left : Passed to :meth:`~discopy.monoidal.Diagram.rewrite_to`.

        Example
        -------
        >>> X, Y = map(Ty, "XY")
        >>> diagram = Braid(X, Y) >> Braid(X, Y)[::-1]
        >>> print(diagram.rewrite_to(diagram.simplify()))
        DoubleBraiding(X, Y)[::-1]
        """
        if len(self) == len(other) + 2:
            i = next((i for i, (layer, that) in enumerate(
                zip(self.inside, other.inside)) if layer != that),
                len(other))
            try:
                step = DoubleBraiding.at(self, i)
            except AxiomError:
                step = None
            if step is not None and step.cod == other:
                return step
        return super().rewrite_to(other, left)

    def naturality(self, i: int, left=True, down=True, braid=None) -> Diagram:
        """
        Slide a box through a braid.

        Parameters:
            i : The index of the box to slide.
            left : Whether to slide left or right.
            down : Whether to slide down or up.
            braid : The braiding method to be used.

        A diagram with more than one box in a layer is split into staircases
        first, see :meth:`to_staircases`, so that box ``i`` is layer ``i``.

        Examples
        --------
        >>> X, Y, Z = map(Ty, "XYZ")
        >>> f = Box("f", X, Y)
        >>> top_left = f @ Z >> Braid(Y, Z)
        >>> top_right = Z @ f >> Braid(Z, Y)
        >>> bot_left = Braid(Z, X) >> f @ Z
        >>> bot_right = Braid(X, Z) >> Z @ f
        >>> assert top_right.naturality(0) == bot_left
        >>> assert top_left.naturality(0, left=False) == bot_right
        >>> assert bot_right.naturality(1, down=False) == top_left
        >>> assert bot_left.naturality(1, left=False, down=False) == top_right

        This is the codomain of the rewrite
        :meth:`BraidSliding.at`, which a gif draws as the box
        sliding through the braids:

        >>> g, W = Box("g", X, Y @ Z, draw_as_spider=True), Ty("W")
        >>> slide = BraidSliding.at(W @ g >> Diagram.braid(W, Y @ Z), 0)
        >>> _ = slide.to_gif(tween=12, timestep=80, loop=True,
        ...     doctest="docs/_static/braided/naturality.gif")

        .. image:: /_static/braided/naturality.gif
            :align: center
        """
        if any(len(layer.boxes) > 1 for layer in self.inside):
            return self.to_staircases().naturality(i, left, down, braid)
        return BraidSliding.at(self, i, left=left, down=down, braid=braid).cod


@Diagram.factory
class BraidWord(Diagram.Box):
    """
    A braid of typed wires, i.e. a morphism of the free braided category on
    no boxes, stored as its Garside left normal form: a power ``k`` of the
    half twist ``Δ``, then simple braids ``s_1 ... s_r``, see
    :meth:`normal_form`. Two braid words are equal if and only if they are
    the same braid, i.e. iff their domains and normal forms are equal.

    A simple braid is the positive braid in which each pair of wires crosses
    at most once, given by its permutation of the wires, with the
    convention of :class:`~discopy.symmetric.Permutation`: output
    wire ``i`` comes from input wire ``perm[i]``. ``Δ`` is the simple braid
    of the reversal.

    A :class:`Layer` stores a braid word as plumbing, and the identity braid
    is the identity diagram.

    Parameters:
        dom : The domain, i.e. the wires to braid.
        word : The braid as a word in the Artin generators: ``i`` is the
            crossing of wires ``i - 1`` and ``i``, counting from zero, with
            the left one over, and ``-i`` its inverse.

    Example
    -------
    >>> X, Y, Z = map(Ty, "XYZ")
    >>> left, right = BraidWord(X @ Y @ Z, [1, 2, 1]), BraidWord(
    ...     X @ Y @ Z, [2, 1, 2])
    >>> assert left == right and left.cod == Z @ Y @ X
    >>> assert left.power == 1 and not left.factors
    >>> assert BraidWord(X @ Y, [1, -1]) == Id(X @ Y)

    A braid word draws as the crossings of its :attr:`word`.

    >>> BraidWord(X @ Y @ Z, [1, -2, 1]).draw(
    ...     doctest="docs/_static/braided/braid-word.svg", figsize=(2, 3))

    .. image:: /_static/braided/braid-word.svg
        :align: center
    """
    serialised_attrs = ("dom", "word")

    def __new__(cls, dom=None, word=None, *_, **__):
        if not isinstance(dom, monoidal.Ty) or word is None\
                or isinstance(word, monoidal.Ty):
            return super().__new__(cls)
        power, factors = cls.normal_form(len(dom), word)
        result = super().__new__(cls)
        result.power, result.factors = power, factors
        return result

    def __init__(self, dom: monoidal.Ty, word: Iterable[int]):
        del word  # read by __new__ into the normal form
        self.dom = dom
        cod = dom[:0].tensor(*(dom[i] for i in self.permutation))
        name = f"BraidWord({list(self.word)})"
        super().__init__(name, dom, cod, draw_as_wires=True)

    @staticmethod
    def descents(perm: Sequence[int], left=False) -> set[int]:
        """
        The right descents of a permutation, i.e. the ``i`` such that the
        simple braid ends with a crossing of wires ``i`` and ``i + 1``, or
        its left descents, those it starts with.

        Parameters:
            perm : The permutation of a simple braid.
            left : Whether to take the left descents.

        >>> assert BraidWord.descents([1, 2, 0]) == {1}
        >>> assert BraidWord.descents([1, 2, 0], left=True) == {0}
        """
        if left:
            perm = [perm.index(i) for i in range(len(perm))]
        return {i for i in range(len(perm) - 1) if perm[i] > perm[i + 1]}

    @staticmethod
    def flip(perm: Sequence[int]) -> tuple[int, ...]:
        """
        Conjugation by ``Δ``, i.e. the simple braid turned upside left.

        >>> assert BraidWord.flip([1, 0, 2]) == (0, 2, 1)
        """
        n = len(perm)
        return tuple(n - 1 - perm[n - 1 - i] for i in range(n))

    @classmethod
    def left_weighted(cls, factors: Iterable[Sequence[int]]
                      ) -> list[tuple[int, ...]]:
        """
        Make each pair of consecutive simple braids ``a, b`` left-weighted,
        i.e. every crossing ``b`` can start with is one ``a`` ends with, by
        moving the crossings of ``b`` that ``a`` does not end with into
        ``a``. This keeps the product, moves the half twists to the front
        and the identities to the end, see Elrifai and Morton
        :cite:p:`ElrifaiMorton94`.

        Parameters:
            factors : The permutations of the simple braids.

        >>> assert BraidWord.left_weighted([[0, 1, 2], [1, 0, 2]])\\
        ...     == [(1, 0, 2), (0, 1, 2)]
        """
        factors, changed = [list(factor) for factor in factors], True
        while changed:
            changed = False
            for a, b in zip(factors, factors[1:]):
                for i in cls.descents(b, left=True) - cls.descents(a):
                    a[i], a[i + 1] = a[i + 1], a[i]
                    j, k = b.index(i), b.index(i + 1)
                    b[j], b[k], changed = i + 1, i, True
                    break
        return list(map(tuple, factors))

    @classmethod
    def multiply(cls, *normal_forms: tuple[int, tuple]) -> tuple[int, tuple]:
        """
        The normal form of the product of braids in normal form, using that
        ``x Δ = Δ flip(x)``.

        Parameters:
            normal_forms : Pairs of a power of ``Δ`` and simple braids.

        >>> assert BraidWord.multiply((0, ((1, 0), )), (0, ((1, 0), )))\\
        ...     == (2, ())
        """
        power, factors = 0, []
        for other_power, other_factors in normal_forms:
            if other_power % 2:
                factors = list(map(cls.flip, factors))
            power += other_power
            factors += other_factors
        factors = cls.left_weighted(factors)
        while factors and list(factors[0]) == sorted(factors[0])[::-1]:
            power, factors = power + 1, factors[1:]
        while factors and list(factors[-1]) == sorted(factors[-1]):
            factors = factors[:-1]
        return power, tuple(finset.Permutation(f) for f in factors)

    @classmethod
    def normal_form(cls, n: int, word: Iterable[int], symmetric=False
                    ) -> tuple[int, tuple] | tuple[list, list]:
        """
        The Garside left normal form ``Δ^k s_1 ... s_r`` of a braid on ``n``
        wires given as a word, see :cite:t:`ElrifaiMorton94`: the inverse of
        a crossing is ``Δ^-1`` times the simple braid of ``Δ`` without it.
        When ``symmetric``, its symmetric normal form ``N^-1 P`` instead,
        the pair of positive braids :meth:`fraction` reads from it, which
        decides equality as well and is what :attr:`word` crosses.

        Parameters:
            n : The number of wires.
            word : The braid as a word in the Artin generators.
            symmetric : Whether to return ``N`` and ``P`` as lists of simple
                braids rather than ``k`` and ``s_1 ... s_r``.

        >>> assert BraidWord.normal_form(3, [1, -1]) == (0, ())
        >>> BraidWord.normal_form(3, [-1])
        (-1, (python.finset.Permutation((1, 2, 0)),))
        >>> assert BraidWord.normal_form(3, [1, -2], symmetric=True)\\
        ...     == ([(1, 2, 0)], [(2, 0, 1)])
        >>> assert BraidWord.normal_form(3, [-1, 1], symmetric=True)\\
        ...     == ([], [])
        """
        if symmetric:
            return cls.fraction(n, *cls.normal_form(n, word))

        def letter(i):
            perm = list(range(n))
            j = abs(i) - 1
            if not 0 <= j < n - 1:
                raise ValueError(messages.NOT_A_CROSSING.format(n, i))
            perm[j], perm[j + 1] = j + 1, j
            return (0, (perm, )) if i > 0\
                else (-1, ([n - 1 - k for k in perm], ))
        return cls.multiply((0, ()), *map(letter, word))

    @classmethod
    def from_diagram(cls, diagram: Diagram) -> Diagram:
        """
        The diagram with each maximal run of layers made only of braids, and
        of twists when the diagram has them, read as a word and folded into
        one braid word in normal form, followed by the twists of each wire,
        which commute with every braid and which each crossing exchanges. It
        decides when two runs are the same braid, Yang-Baxter included, and
        is what :class:`Equation` compares: it is not meant to be drawn,
        since its braid words may cross more than the diagram did. A braid
        does not slide past a box, so a run stops at the first layer with a
        box.

        Parameters:
            diagram : The diagram to read.

        Example
        -------
        >>> X, Y, Z = map(Ty, "XYZ")
        >>> left = Braid(X, Y) @ Z >> Y @ Braid(X, Z) >> Braid(Y, Z) @ X
        >>> right = X @ Braid(Y, Z) >> Braid(X, Z) @ Y >> Z @ Braid(X, Y)
        >>> assert left != right and Equation(left, right)
        >>> assert BraidWord.from_diagram(left)\\
        ...     == BraidWord(X @ Y @ Z, [1, 2, 1])
        >>> f = Box("f", X @ Y, X @ Y)
        >>> assert Equation(Braid(X, Y) >> Braid(X, Y)[::-1] >> f, f)
        >>> assert not Equation(Braid(X, Y) >> Braid(Y, X), Id(X @ Y))
        """
        twist = getattr(type(diagram), "Twist", None)
        braiding = (monoidal.Ty, BraidWord, Braid) + (
            (twist, ) if twist else ())

        def read(layer, word, turns):
            offset = 0
            for value in layer:
                letters = [] if isinstance(value, monoidal.Ty)\
                    else [offset + 1] if isinstance(value, Braid)\
                    else [i + offset if i > 0 else i - offset
                          for i in value.word]\
                    if isinstance(value, BraidWord) else None
                if letters is None:
                    turns[offset] += -1 if value.is_dagger else 1
                for i in letters or ():
                    i = -i if isinstance(value, Braid) and value.is_dagger\
                        else i
                    j = abs(i) - 1
                    turns[j], turns[j + 1] = turns[j + 1], turns[j]
                    word.append(i)
                offset += len(value if isinstance(value, monoidal.Ty)
                              else value.dom)

        result = diagram.id(diagram.dom)
        for is_braid, group in groupby(diagram.inside, key=lambda layer: all(
                isinstance(value, braiding) for value in layer)):
            group = list(group)
            if not is_braid:
                result >>= diagram.ar(
                    tuple(group), group[0].dom, group[-1].cod, _scan=False)
                continue
            word, turns = [], [0] * len(group[0].dom)
            for layer in group:
                read(layer, word, turns)
            braid = diagram.BraidWord(group[0].dom, word)
            result = result if braid.is_identity else result >> braid
            for i, n in enumerate(turns):
                cod = result.cod
                result = result if not n\
                    else result >> cod[:i] @ diagram.twists(cod[i:i + 1], n)\
                    @ cod[i + 1:]
        return result

    @property
    def permutation(self) -> finset.Permutation:
        """
        The permutation of the wires, i.e. the braid forgetting its crossings.

        >>> X, Y, Z = map(Ty, "XYZ")
        >>> braid = BraidWord(X @ Y @ Z, [1, -2])
        >>> assert braid.permutation == finset.Permutation([1, 2, 0])
        """
        n = len(self.dom)
        result = list(range(n)[::-1] if self.power % 2 else range(n))
        for factor in self.factors:
            result = [result[i] for i in factor]
        return finset.Permutation(result)

    @classmethod
    def fraction(cls, n: int, power: int, factors: Iterable[Sequence[int]]
                 ) -> tuple[list, list]:
        """
        The braid ``Δ^power`` times ``factors`` on ``n`` wires as a reduced
        fraction ``a^-1 b`` of positive braids, each
        a list of simple braids in left normal form, from which :attr:`word`
        reads its crossings: ``Δ^k s_1 ... s_r`` is ``(Δ^-k)^-1 s_1 ... s_r``
        when ``k`` is negative, and ``a`` and ``b`` lose the crossings they
        both start with, i.e. the common left descents of their first simple
        braids, until they have none, see :cite:t:`ElrifaiMorton94`.

        Parameters:
            n : The number of wires.
            power : The power of ``Δ``.
            factors : The simple braids, in left normal form.

        >>> assert BraidWord.fraction(2, -1, ()) == ([(1, 0)], [])
        >>> assert BraidWord.fraction(3, *BraidWord.normal_form(3, [1, -2]))\\
        ...     == ([(1, 2, 0)], [(2, 0, 1)])
        """
        delta = tuple(range(n)[::-1])
        factors = [tuple(f) for f in factors]
        if power >= 0:
            return [], power * [delta] + factors
        denominator, numerator = -power * [delta], factors
        while denominator and numerator and (common := cls.descents(
                denominator[0], left=True) & cls.descents(
                    numerator[0], left=True)):
            i = min(common)
            for braid in (denominator, numerator):
                head = list(braid[0])
                j, k = head.index(i), head.index(i + 1)
                head[j], head[k] = i + 1, i
                braid[:] = [f for f in cls.left_weighted(
                    [head] + braid[1:]) if list(f) != sorted(f)]
        return denominator, numerator

    @staticmethod
    def crossings(perm: Sequence[int]) -> list[int]:
        """
        A shortest word of Artin generators for a simple braid.

        >>> assert BraidWord.crossings([2, 1, 0]) == [1, 2, 1]
        """
        perm, word = list(perm), []
        while (i := next((i for i in range(len(perm) - 1)
                          if perm[i] > perm[i + 1]), None)) is not None:
            perm[i], perm[i + 1] = perm[i + 1], perm[i]
            word.append(i + 1)
        return word[::-1]

    @property
    def word(self) -> tuple[int, ...]:
        """
        A word for the braid in the Artin generators, read from a
        :meth:`fraction`: the inverse crossings of the denominator, then the
        crossings of the numerator. Of the left fraction ``a^-1 b`` and the
        right one ``b a^-1``, read off the word reversed, the shorter.

        >>> X, Y, Z = map(Ty, "XYZ")
        >>> assert BraidWord(X @ Y @ Z, [1, -2, 2, -1]).word == ()
        >>> assert BraidWord(X @ Y @ Z, [1, -2]).word == (1, -2)
        """
        n = len(self.dom)

        def read(power, factors):
            denominator, numerator = self.fraction(n, power, factors)
            return tuple(-i for factor in denominator[::-1]
                         for i in self.crossings(factor)[::-1]) + tuple(
                             i for factor in numerator
                             for i in self.crossings(factor))
        left = read(self.power, self.factors)
        right = read(*self.normal_form(n, left[::-1]))[::-1]
        return min(left, right, key=len)

    @property
    def is_identity(self) -> bool:
        """
        Whether the braid is the identity.

        >>> assert BraidWord(Ty("X", "Y"), [1, -1]).is_identity
        """
        return not self.power and not self.factors

    def setoid(self):
        if self.is_identity:
            return (), self.dom, self.cod
        return factory_key(type(self)), self.dom, self.power, self.factors

    def __getnewargs__(self):
        return self.dom, list(self.word)

    def __repr__(self):
        return f"{factory_name(type(self))}({self.dom!r}, {list(self.word)})"

    def __str__(self):
        return f"BraidWord({self.dom}, {list(self.word)})"

    def to_generators(self) -> Diagram:
        """
        The same braid as a composition of :class:`Braid` boxes, one for
        each letter of its :attr:`word`.

        >>> X, Y, Z = map(Ty, "XYZ")
        >>> braid = BraidWord(X @ Y @ Z, [1, -1, 2])
        >>> assert braid.to_generators() == X @ Braid(Y, Z)
        """
        result = self.id(self.dom)
        for i in self.word:
            cod, j = result.cod, abs(i) - 1
            left, right = cod[j:j + 1], cod[j + 1:j + 2]
            braid = self.Braid(left, right) if i > 0\
                else self.Braid(right, left).dagger()
            result >>= cod[:j] @ braid @ cod[j + 2:]
        return result

    def to_drawing(self):
        """ Draw as the crossings of :meth:`to_generators`. """
        return string.Diagram.id(self.dom.to_drawing()) if self.is_identity\
            else self.to_generators().to_drawing()

    def to_tree(self) -> dict:
        """
        Serialise a braid word, see :func:`~discopy.utils.dumps`.

        >>> from discopy.utils import dumps, loads
        >>> braid = BraidWord(Ty("X", "Y", "Z"), [1, -2])
        >>> assert loads(dumps(braid)) == braid
        """
        return dict(factory=factory_name(type(self)),
                    dom=self.dom.to_tree(), word=list(self.word))

    @classmethod
    def from_tree(cls, tree: dict) -> BraidWord:
        return cls(from_tree(tree["dom"]), tree["word"])

    def dagger(self) -> BraidWord:
        return self.BraidWord(
            self.cod, [-i for i in self.word[::-1]])

    @classmethod
    def from_layer(cls, layer: monoidal.Layer) -> BraidWord | None:
        """
        The braid word of a layer of types, braids and braid words, ``None``
        when it has any other box.

        Parameters:
            layer : The layer.

        >>> X, Y, Z = map(Ty, "XYZ")
        >>> assert BraidWord.from_layer(Layer(X, Braid(Y, Z)))\\
        ...     == BraidWord(X @ Y @ Z, [2])
        """
        word, offset = [], 0
        for value in layer:
            if isinstance(value, BraidWord):
                word += [i + offset if i > 0 else i - offset
                         for i in value.word]
            elif isinstance(value, Braid):
                word.append(-offset - 1 if value.is_dagger else offset + 1)
            elif not isinstance(value, monoidal.Ty):
                return None
            offset += len(value if isinstance(value, monoidal.Ty)
                          else value.dom)
        return cls(layer.dom, word)

    def compose(self, other: BraidWord) -> BraidWord:
        """
        The braid word of ``self`` then ``other``.

        Parameters:
            other : The braid below.

        >>> X, Y = map(Ty, "XY")
        >>> assert BraidWord(X @ Y, [1]).compose(BraidWord(Y @ X, [-1]))\\
        ...     .is_identity
        """
        assert_iscomposable(self, other)
        return type(self)(self.dom, self.word + other.word)

    def fuse(self, other: BraidWord) -> Diagram:
        """
        The composite with another braid as one braid word, i.e. the identity
        diagram when they are inverse.

        Parameters:
            other : The braid to compose with.

        >>> X, Y = map(Ty, "XY")
        >>> braid = BraidWord(X @ Y, [1])
        >>> assert braid.fuse(braid[::-1]) == Id(X @ Y)
        """
        result = self.compose(other)
        return self.id(self.dom) if result.is_identity else result

    def tensor(self, *others):
        """
        Tensoring a braid with braids and types gives one wider braid word,
        the generators of each shifted by the wires on its left. A generator
        interrupts the run, from which point the layers are those of an
        ordinary :meth:`.monoidal.Diagram.tensor`.

        >>> X = Ty("X")
        >>> braid = BraidWord(X @ X, [1])
        >>> assert braid.tensor(X, braid) == BraidWord(X ** 5, [1, 4])
        """
        word, dom, i = list(self.word), self.dom, 0
        while i < len(others) and (
                isinstance(others[i], (BraidWord, monoidal.Ty))
                or isinstance(others[i], Diagram) and not others[i].inside):
            other, i = others[i], i + 1
            if isinstance(other, BraidWord):
                word += [j + len(dom) if j > 0 else j - len(dom)
                         for j in other.word]
            dom @= other if isinstance(other, monoidal.Ty) else other.dom
        result = self if i == 0 else self.BraidWord(dom, word)
        rest = others[i:]
        return result if not rest\
            else super(BraidWord, result).tensor(*rest)

    def __rmatmul__(self, other):
        if not isinstance(other, monoidal.Ty):
            return super().__rmatmul__(other)
        n = len(other)
        return self.BraidWord(
            other @ self.dom, [i + n if i > 0 else i - n for i in self.word])


@Diagram.factory(BraidedCategory.atomic_braid)
class Braid(Structural, BinaryBoxConstructor, Diagram.Box):
    """
    The braiding of atomic types :code:`left` and :code:`right`.

    Parameters:
        left : The type on the top left and bottom right.
        right : The type on the top right and bottom left.
        is_dagger : Braiding over or under.

    Important
    ---------
    :class:`Braid` is only defined for atomic types (i.e. of length 1).
    For complex types, use :meth:`Diagram.braid` instead.
    """
    serialised_attrs = ("left", "right", "is_dagger")

    def __init__(self, left: monoidal.Ty, right: monoidal.Ty, is_dagger=False):
        assert_isatomic(left, monoidal.Ty)
        assert_isatomic(right, monoidal.Ty)
        name = type(self).__name__\
            + (f"({right}, {left})" if is_dagger else f"({left}, {right})")
        dom, cod = left @ right, right @ left
        Diagram.Box.__init__(
            self, name, dom, cod, is_dagger=is_dagger, draw_as_braid=True)
        BinaryBoxConstructor.__init__(self, left, right)

    @property
    def premises(self) -> dict[str, monoidal.Ty]:
        """
        The atoms the braid is the :meth:`rule` of.

        Example
        -------
        >>> X, Y = map(Ty, "XY")
        >>> braid = Braid(X, Y)
        >>> assert braid.rule(**braid.premises) == braid
        """
        return {"x": self.left, "y": self.right}

    def __repr__(self):
        str_is_dagger = ", is_dagger=True" if self.is_dagger else ""
        return factory_name(type(self)) + \
            f"({repr(self.left)}, {repr(self.right)}{str_is_dagger})"

    @classmethod
    # pylint: disable-next=arguments-differ  # drawn with no boundary
    def strategy(cls, *, types=None):
        """
        Generate the braid of two atomic types, over or under.

        Parameters:
            types : The strategy to draw the types from, see
                :meth:`atomic_strategy`.
        """
        from hypothesis import strategies as st

        atoms = cls.atomic_strategy(types)
        return st.builds(cls, atoms, atoms, st.booleans())

    def dagger(self):
        return type(self)(self.right, self.left, not self.is_dagger)


def hexagon(cls: type, factory: Callable
            ) -> Callable[[monoidal.Ty, monoidal.Ty], Diagram]:
    """
    Take a ``factory`` for braids of atomic types and extend it recursively.

    Parameters:
        cls : A diagram factory, e.g. :class:`Diagram`.
        factory : A factory for braids of atomic types, e.g. :class:`Braid`.
    """
    def method(left: monoidal.Ty, right: monoidal.Ty) -> Diagram:
        if len(left) == 0:
            return cls.id(right)
        if len(right) == 0:
            return cls.id(left)
        if len(left) == len(right) == 1:
            return factory(left[0], right[0])
        if len(left) == 1:
            return method(left, right[:1]) @ right[1:]\
                >> right[:1] @ method(left, right[1:])
        return left[:1] @ method(left[1:], right)\
            >> method(left[:1], right) @ left[1:]

    return method


@Diagram.extend
class Functor(monoidal.Functor):
    """
    A braided functor is a monoidal functor that preserves braids.

    Parameters:
        ob_map (Mapping[monoidal.Ty, monoidal.Ty]) :
            Map from :class:`monoidal.Ty` to :code:`cod.ob`.
        ar_map (Mapping[Box, Diagram]) : Map from :class:`Box` to :code:`cod`.
        cod (~discopy.abc.Category) :
            The codomain, :code:`Diagram` by default.
    """
    dom = cod = Diagram
    requires = BraidedCategory

    def __call__(self, other):
        if isinstance(other, BraidWord):
            result = self(other.to_generators())
            return result.merge_layers()\
                if isinstance(result, monoidal.Diagram) else result
        return super().__call__(other)


Layer.plumbing = (monoidal.Ty, BraidWord)
Rewrite = rewrite.Rewrite[Diagram]


class BraidSliding[category](rewrite.Equation):
    """
    A diagram slides through the braid with a wire next to it: the instance of
    ``braid_sliding`` with an identity, see
    :class:`~discopy.rewrite.Equation` and :meth:`Diagram.naturality`,
    a step of the rewrites of the ``category``, that of ``box`` when not
    given, with the braid given if any instead of that of the category.

    Parameters:
        box : The diagram that slides.
        wire : The bundle of wires it slides through.
        left : Whether the wire is on the left of the box, else right.
        down : Whether the box slides down, else up.
        braid : The braid, the :meth:`Diagram.braid` of the
            box's diagram by default.

    Example
    -------
    >>> X, Y, Z = map(Ty, "XYZ")
    >>> f = Box("f", X, Y)
    >>> step = BraidSliding(f, Z)
    >>> assert type(step).ar is Rewrite
    >>> print(step.dom, "|", step.cod)
    Z @ f >> Braid(Z, Y) | Braid(Z, X) >> f @ Z
    >>> assert step.terms == Diagram.braid_sliding.instance(
    ...     Diagram.id(Z), f).terms
    >>> assert step.dagger() == BraidSliding(f, Z, left=False, down=False)
    """
    serialised_attrs = ("box", "wire", "*", "left", "down", "braid")
    __str__, to_tree = rewrite.Step.__str__, rewrite.Step.to_tree
    from_tree = classmethod(rewrite.Step.from_tree.__func__)

    @classmethod
    def levels(cls, C) -> tuple[type, ...]:
        """
        The equations of the category, of which a slide is one.

        >>> assert BraidSliding.levels(Diagram) == (Diagram.Equation[Diagram],)
        """
        return (C.Equation[C], )

    @staticmethod
    def category_of(*args, **kwargs) -> type:
        """ The category of the box that slides, the first argument. """
        return (args[0] if args else kwargs["box"]).ar

    # pylint: disable-next=too-many-arguments  # naturality's arguments
    def __init__(self, box: monoidal.Diagram, wire: monoidal.Ty, *, left=True,
                 down=True, braid=None):
        self.box, self.wire, self.left, self.down = box, wire, left, down
        self.braid = braid
        identity = box.ar.id(wire)
        f, g = (identity, box) if left == down else (box, identity)
        terms = box.ar.braid_sliding.instance(f, g).terms if braid is None\
            else (f @ g >> braid(f.cod, g.cod), braid(f.dom, g.dom) >> g @ f)
        rewrite.Equation.__init__(
            self, *(terms if down else terms[::-1]),
            name=f"BraidSliding({box}, {wire}{self.flags})")

    @property
    def flags(self) -> str:
        """ The arguments ``left`` and ``down`` that are not the default. """
        return (", left=False" if not self.left else "")\
            + (", down=False" if not self.down else "")

    def __repr__(self):
        braid = "" if self.braid is None else f", braid={self.braid!r}"
        return f"braided.BraidSliding({self.box!r}, {self.wire!r}"\
            + f"{self.flags}{braid})"

    def dagger(self) -> BraidSliding:
        return type(self)(self.box, self.wire, left=not self.left,
                          down=not self.down, braid=self.braid)

    @cached_property
    def simulation(self) -> Callable[[float], string.Diagram]:
        """
        The spring simulation of a box crossing a fixed wire, see
        :func:`~discopy.drawing.optimiser.simulate`.
        """
        # pylint: disable-next=import-outside-toplevel  # it needs osqp
        from discopy.drawing.optimiser import simulate
        return simulate(self)

    def frame(  # pylint: disable=too-many-locals  # Reidemeister III
            self, t: float) -> string.Diagram:
        """
        Slide a diagram through a bundle of wires. Its input-to-output axis
        turns towards the line joining its two centres. A moving crossing
        turns halfway to limit the sideways sweep of its diagonals.
        The clearance to the nearest edge limits the turn so the frame
        need not grow and shift the surrounding wires.
        Each passing wire settles into one curve above or below the
        diagram before the moving block reaches it, for the
        ordinary braiding or its inverse. For a moving braid this
        is the third Reidemeister move, the Yang-Baxter equation.
        See also :attr:`simulation` for a spring model of a single box.

        Parameters:
            t : The fraction of the way, from ``0`` to ``1``.

        Example
        -------
        >>> X, Y, Z = map(Ty, "XYZ")
        >>> step = BraidSliding(Braid(Y, Z), X)
        >>> print(step.dom)
        X @ Braid(Y, Z) >> Braid(X, Z) @ Y >> Z @ Braid(X, Y)
        >>> print(step.cod)
        Braid(X, Y) @ Z >> Y @ Braid(X, Z) >> Braid(Y, Z) @ X
        >>> assert step.frame(0) == step.dom.to_drawing()
        >>> assert step.frame(1) == step.cod.to_drawing()
        >>> middle = step.frame(.5)
        >>> print(middle.positions[middle.box_nodes[-1]])
        Point(x=1.5, y=1.5)
        >>> _ = step.to_gif(tween=12, timestep=80, loop=True,
        ...     doctest="docs/_static/braided/reidemeister-3.gif")

        .. image:: /_static/braided/reidemeister-3.gif
            :align: center
        """
        if not self.down:
            return self.dagger().frame(1 - t)
        source, target = self.dom.to_drawing(), self.cod.to_drawing()
        if t in (0, 1):
            return target if t else source
        if self.dom == self.cod:
            return source
        if not self.box.dom and not self.box.cod:
            return source.interpolate(target, t)
        k = int(bool(self.box.dom) and (t >= .5 or not self.box.cod))
        drawing = (source, target)[k]
        block = self.box.to_drawing()
        n = len(drawing.boxes) - len(block.boxes)
        start = n if k else 0
        moving = range(start, start + len(block.boxes))
        crossings = [p for p in drawing.box_nodes if p.j not in moving]
        if n != len(self.wire) * len(self.box.dom if k else self.box.cod) \
                or not all(p.box.draw_as_braid for p in crossings):
            try:
                return source.slide(target, t)
            except ValueError:
                return source.morph(target, t)
        w, h = block.width / 2, block.height / 2
        centres = [Point(d.width - w if self.left != i else w,
                         h if i else d.height - h)
                   for i, d in enumerate((source, target))]
        centre = between(centres[0], centres[1], t)
        dx, dy = centres[1].x - centres[0].x, centres[0].y - centres[1].y
        turn = 4 * t * (1 - t) if self.box.dom and self.box.cod else 0
        angle = min(config.BRAID_TILT, math.atan2(abs(dx), dy)) * turn
        if any(box.draw_as_braid for box in block.boxes):
            angle /= 2
        margin = min(t, 1 - t)
        angle = math.copysign(min(angle, math.atan2(margin * abs(dx), h),
                                  math.atan2(margin * dy, w)), dx)
        axis = Point(math.sin(angle), -math.cos(angle))

        def turned(p):
            x, y = p.x - centres[k].x, p.y - centres[k].y
            return centre.shift(-x * axis.y - y * axis.x,
                                x * axis.x - y * axis.y)

        drawing.add_box_corners()
        positions = {node: turned(p) for node, p in drawing.positions.items()
                     if node.data.get("j") in moving}
        for a, b in zip(source.dom_nodes + source.cod_nodes,
                        target.dom_nodes + target.cod_nodes):
            positions[a] = between(source.positions[a], target.positions[b], t)
        u = min(1., 3 * abs(t - k))
        blend = u * u * (3 - 2 * u)
        for node in drawing.box_dom_nodes + drawing.box_cod_nodes:
            drawing.graph.nodes[node]["halo"] = 7 - 3.5 * blend
            drawing.graph.nodes[node]["reach"] = 1 / (2 + blend)
            if node.j in moving:
                drawing.graph.nodes[node]["axis"] = axis
        self.turn_ports(drawing, positions, moving, blend)
        self.straighten(drawing, positions, crossings, k, blend)
        result = drawing.relabel_nodes(positions=positions)
        result.height = positions[drawing.dom_nodes[0]].y
        result.width = source.width + t * (target.width - source.width)
        return result

    @staticmethod
    def turn_ports(drawing, positions, moving, blend):
        """
        Turn the tangents of moving crossings towards their chords. A
        strand must not start by travelling away from its other port.

        >>> d = Braid(Ty('X'), Ty('Y')).to_drawing()
        >>> BraidSliding.turn_ports(d, d.positions, [0], 1)
        >>> span = d.graph.nodes[d.box_nodes[0]]['span']
        >>> assert span == d.boxes[0].height / 2
        """
        for j in moving:
            node = drawing.box_nodes[j]
            drawing.graph.nodes[node]["span"] = node.box.height * (
                1 - .5 * blend)
            if not node.box.draw_as_braid:
                continue
            for i, (start, stop) in enumerate(Backend.crossing_wires(node)):
                p, q = positions[start], positions[stop]
                chord = Point(q.x - p.x, q.y - p.y)
                for port in (start, stop):
                    data = drawing.graph.nodes[port]
                    data["over"] = i == node.box.is_dagger
                    axis = data.get("axis", Point(0, -1))
                    tangent = between(axis, chord, blend)
                    data["axis"] = tangent if axis.x * chord.x > 0 else \
                        Point(0, tangent.y)

    def straighten(self, drawing, positions, crossings, k, blend):
        """
        Trace the passing wires and the ports they cross from the source
        (``k=0``) or target (``k=1``) of the slide.

        >>> X = Ty('X')
        >>> step = BraidSliding(Box('f', X, X), X)
        >>> d = step.dom.to_drawing()
        >>> step.straighten(d, d.positions.copy(), d.box_nodes[1:], 0, 1)
        >>> assert d.graph.nodes[d.box_nodes[1]]['passing']
        """
        strands, roots = drawing.strands(), {}
        paths = {node.i: [] for node in drawing.dom_nodes}
        for box in crossings[::-1] if k else crossings:
            right, left = Backend.crossing_wires(box)
            wires, legs = (left, right) if self.left else (right, left)
            neighbour, = (drawing.graph.successors(legs[1]) if k
                          else drawing.graph.predecessors(legs[0]))
            root = roots[legs[1 - k]] = roots.get(neighbour, neighbour)
            paths[strands[wires[0]]].append((box, wires, legs, root))
        for node in drawing.cod_nodes:
            if not (path := paths.get(strands.get(node))):
                continue
            a = positions[drawing.dom_nodes[strands[node]]]
            b = positions[node]
            curve = Backend.braid_strand(a, b, a.y / 2)
            self.strand(drawing, positions, path[::-1] if k else path,
                        curve, k, blend)

    def strand(self, drawing, positions, path, curve, k, blend):
        """
        Move each crossing on a path onto one piece of a cubic, retracting
        its other leg to the port it connects to. The passing strand stops
        when the legs are halfway retracted. The sideways offset shrinks
        with the length, then flattens out at the port. A turning leg
        follows the first third of its tangent to avoid overshooting, while
        a vertical one bends into the join rather than doubling back.
        This updates ``positions`` and
        the drawing's control points in place. See :meth:`straighten`.

        >>> X = Ty('X')
        >>> d = BraidSliding(Box('f', X, X), X).frame(.4)
        >>> assert sum('handle' in d.graph.nodes[n] for n in d.graph) == 2
        """
        height = curve[0].y
        settle = 1 - max(0., 1 - math.sqrt(2 * blend)) ** 2
        for i, (box, wires, legs, neighbour) in enumerate(path):
            part = bezier_subcurve(curve, i / len(path), (i + 1) / len(path))
            drawing.graph.nodes[box]["passing"] = self.left
            origin, end = drawing.positions[neighbour], positions[neighbour]
            scale = (height - end.y) / (drawing.height - origin.y) if k \
                else end.y / origin.y
            root = drawing.graph.nodes[neighbour]
            axis = root.get("axis", Point(0, -1))
            tangent = between(Point(0, -1), axis, blend)
            lateral = (1 - blend) * (1 - blend ** 2)
            for wire, leg in zip(wires, legs):
                p, q = (part if wire == wires[0] else part[::-1])[:2]
                old = drawing.positions[wire]
                ratio = height / drawing.height
                positions[wire] = between(
                    Point(old.x, old.y * ratio), Point(*p), settle)
                control = Point(old.x, drawing.positions[box].y * ratio)
                handle = between(control, Point(*q), settle)
                drawing.graph.nodes[wire]["handle"] = (
                    handle.x - positions[wire].x, handle.y - positions[wire].y)
                point = drawing.positions[leg]
                offset = 0 if point.x == origin.x else point.x - end.x
                drawing.graph.nodes[leg]["over"] = root.get("over", False)
                bend = 3 * blend * (1 - blend) * (-offset if k else offset)
                drawing.graph.nodes[leg]["axis"] = tangent if axis.x else \
                    Point(bend, -1)
                length = (origin.y - point.y) * (1 - blend) * scale
                positions[leg] = end.shift(
                    offset * lateral + tangent.x * length / 3,
                    tangent.y * length)
            positions[box] = between(drawing.positions[box], end, blend)

    @classmethod
    # pylint: disable-next=too-many-arguments  # naturality's arguments
    def at(cls, diagram: Diagram, i: int, *, left=True, down=True,
           braid=None) -> rewrite.Rewrite:
        """
        The slide of box ``i`` of a diagram with one box in each layer,
        whiskered by the rest, see
        :meth:`Diagram.naturality`, which is its codomain.

        Parameters:
            diagram : The diagram to rewrite.
            i : The index of the box to slide.
            left : Whether to slide left or right.
            down : Whether to slide down or up.
            braid : The braiding method to be used.

        Raises:
            AxiomError : When there is no braid to slide through.
        """
        box, offset = diagram.boxes[i], diagram.offsets[i]
        dom = diagram.inside[i].dom
        left_wires, right_wires = dom[:offset], dom[offset + len(box.dom):]
        if not (left_wires if left else right_wires):
            raise AxiomError(messages.NO_BRAID_TO_SLIDE.format(box, i))
        wire = left_wires[-1:] if left else right_wires[:1]
        step = cls(
            box, wire,
            left=left, down=down, braid=braid)
        start = i if down else i - len(step.dom) + 1
        outside = (left_wires[:-1], right_wires) if left\
            else (left_wires, right_wires[1:])
        if start < 0 or diagram[start:start + len(step.dom)]\
                != outside[0] @ step.dom @ outside[1]:
            raise AxiomError(messages.NO_BRAID_TO_SLIDE.format(box, i))
        return step.whisker(left=outside[0], right=outside[1]).whisker(
            left=diagram[:start], right=diagram[start + len(step.dom):])


class DoubleBraiding[category](rewrite.Step):
    """
    Introduce a braid and its inverse on parallel wires: the
    instance of either side of ``braiding`` of
    :class:`~discopy.abc.BraidedCategory`, the second Reidemeister move, a
    step of the rewrites of the ``category``, :class:`Diagram` when not
    given.

    Parameters:
        x : The type that starts on the left.
        y : The type that starts on the right.
        inverse : Whether the inverse comes first, from ``y @ x``.
        is_dagger : Whether to cancel the pair instead.

    Example
    -------
    >>> X, Y = map(Ty, "XY")
    >>> step = DoubleBraiding(X, Y)
    >>> print(step.dom, "|", step.cod)
    Id(X @ Y) | Braid(X, Y) >> Braid(X, Y)[::-1]
    >>> print(DoubleBraiding(X, Y, inverse=True).cod)
    Braid(X, Y)[::-1] >> Braid(X, Y)
    >>> _ = step.dagger().to_gif(
    ...     tween=12, timestep=60, loop=True,
    ...     doctest="docs/_static/braided/unbraid.gif")

    .. image:: /_static/braided/unbraid.gif
        :align: center
    """
    serialised_attrs = ("x", "y", "*", "inverse", "is_dagger")

    @classmethod
    def levels(cls, C) -> tuple[type, ...]:
        """
        The steps of the category, of which a double braiding is one.

        >>> assert DoubleBraiding.levels(Diagram) == (rewrite.Step[Diagram], )
        """
        return (rewrite.Step[C], )

    @staticmethod
    def category_of(*args, **kwargs) -> type:
        """ Braided diagrams, unless the class is given a category. """
        return Diagram

    def __init__(self, x: monoidal.Ty, y: monoidal.Ty, *, inverse=False,
                 is_dagger=False):
        self.x, self.y, self.inverse = x, y, inverse
        braid = self.category.braid(x, y)
        braids = braid[::-1] >> braid if inverse else braid >> braid[::-1]
        wires = self.category.id(braids.dom)
        rewrite.Step.__init__(
            self, f"DoubleBraiding({x}, {y}"
            + (", inverse=True)" if inverse else ")"),
            *((braids, wires) if is_dagger else (wires, braids)),
            is_dagger=is_dagger)

    def __repr__(self):
        if self.is_dagger:
            return repr(self.dagger()) + ".dagger()"
        return f"braided.DoubleBraiding({self.x!r}, {self.y!r}"\
            + (", inverse=True)" if self.inverse else ")")

    def dagger(self) -> DoubleBraiding:
        return type(self)(self.x, self.y, inverse=self.inverse,
                          is_dagger=not self.is_dagger)

    def frame(self, t: float) -> string.Diagram:
        """
        The strands cross twice. In the dagger they pull apart and shrink:
        each node of a strand, see
        :meth:`~discopy.drawing.string.Diagram.strands`, moves in a straight
        line to the bottom of its wire and each crossing to the middle of its
        strands, while the height goes to zero, that of wires composed with
        other drawings, as for :meth:`~discopy.rigid.Snaking.frame`.

        Parameters:
            t : The fraction of the way, from ``0`` to ``1``.

        Example
        -------
        >>> X, Y = map(Ty, "XY")
        >>> step = DoubleBraiding(X, Y)
        >>> assert step.frame(0) == step.dom.to_drawing()
        >>> assert step.frame(1) == step.cod.to_drawing()
        >>> step.frame(.5).height
        1.0
        """
        if not self.is_dagger:
            return self.dagger().frame(1 - t)
        braids, wires = self.dom.to_drawing(), self.cod.to_drawing()
        if t == 1:
            return wires
        strands = braids.strands()
        bottoms = {node.i: Point(p.x, 0) for node, p in wires.positions.items()
                   if node.kind == "dom"}
        target = {node: bottoms[k] for node, k in strands.items()}
        for node in braids.nodes:
            if node.kind == "box":
                ports = [p for port, p in target.items()
                         if port.kind == "box_dom" and port.j == node.j]
                target[node] = between(ports[0], ports[1], .5)
        result = braids.relabel_nodes(positions={
            node: between(p, target[node], t)
            for node, p in braids.positions.items()}).resized(
                braids, wires, t)
        result.height = (1 - t) * braids.height
        return result

    @classmethod
    def at(cls, diagram: Diagram, i: int) -> rewrite.Rewrite:
        """
        Cancel the braid at layer ``i`` and its inverse at layer
        ``i + 1`` of a diagram with one box in each layer, whiskered by the
        rest: the diagram without them is its codomain.

        Parameters:
            diagram : The diagram to rewrite.
            i : The layer of the first braid.

        Raises:
            AxiomError : When the two layers are not a braid and its inverse.

        Example
        -------
        >>> X, Y, Z = map(Ty, "XYZ")
        >>> diagram = Z @ Braid(X, Y) >> Z @ Braid(X, Y)[::-1]
        >>> print(DoubleBraiding.at(diagram, 0))
        Z @ DoubleBraiding(X, Y)[::-1]
        >>> print(DoubleBraiding.at(diagram[::-1] >> diagram, 1))
        Z @ Braid(X, Y) >> Z @ DoubleBraiding(X, Y, inverse=True)[::-1] \
>> Z @ Braid(X, Y)[::-1]
        >>> DoubleBraiding.at(Braid(X, Y) >> Braid(Y, X), 0)
        Traceback (most recent call last):
        ...
        discopy.utils.AxiomError: Layers 0 and 1 are not a braid and its \
inverse.
        """
        factory_ = cls if cls.category is not None else cls[diagram.ar]
        first, second = diagram.boxes[i:i + 2] if i + 1 < len(diagram)\
            else (None, None)
        if isinstance(first, Braid) and first[::-1] == second\
                and diagram.offsets[i] == diagram.offsets[i + 1]:
            x, y = (first.cod if first.is_dagger else first.dom)
            step = factory_(x, y, inverse=first.is_dagger).dagger()
            offset, wires = diagram.offsets[i], diagram.inside[i].dom
            outside = wires[:offset], wires[offset + 2:]
            return step.whisker(left=outside[0], right=outside[1]).whisker(
                left=diagram[:i], right=diagram[i + 2:])
        raise AxiomError(messages.NOT_A_BRAID_PAIR.format(i, i + 1))


Id = Diagram.id


@Diagram.extend
class Equation(monoidal.Equation):
    """
    The :class:`monoidal.Equation` of braided diagrams, compared up to the
    relations of braid groups in each run of braids, see
    :meth:`BraidWord.from_diagram`: a braid and its inverse, i.e. its
    dagger, cancel, and so do a twist and its inverse, which is the axiom
    up to which braids and twists are unitary.

    >>> X, Y = map(Ty, "XY")
    >>> assert Equation(Braid(X, Y) >> Braid(X, Y).dagger(), Id(X @ Y))
    """
    up_to = staticmethod(cat.termwise(BraidWord.from_diagram))


__getattr__ = deprecated_alias(__name__, {"Ob": "Wire"})

TermBase = kappa_calculus(Diagram)
Term = TermBase.Variable | TermBase.Constant | TermBase.Application\
    | TermBase.Kappa | TermBase.Let


Bubble = Diagram.Box.from_args

export(__name__)
