# -*- coding: utf-8 -*-

"""
A pregroup grammar is a free rigid category with words as boxes.

Summary
-------

.. autosummary::
    :template: class.rst
    :nosignatures:
    :toctree:

    Ty
    Diagram
    Box
    Cup
    Cap
    Permutation
    Swap
    Spider
    Word
    Functor

.. admonition:: Functions

    .. autosummary::
        :template: function.rst
        :nosignatures:
        :toctree:

        eager_parse
        brute_force
"""

from typing import ClassVar

from discopy import rigid, hypergraph, messages
from discopy.abc import (
    RigidCategory, DelayCategory, FeedbackCategory, HypergraphCategory)
from discopy.testable import no_strategy
from discopy.cat import category
from discopy.utils import export, AxiomError, deprecated_alias
from discopy.lambek import thue
from discopy.rigid import Wire  # noqa: F401  pylint: disable=unused-import


@category
class Ty(rigid.Ty):
    """
    A pregroup type is a rigid type.

    Parameters:
        inside (tuple[Wire, ...]) : The objects inside the type.

    Note
    ----
    In order to define more general DisCoCat diagrams, pregroup types accept
    cups and caps with the adjoint on the wrong side, but still raise an
    ``AxiomError`` for types that are not adjoints at all.

    Example
    -------
    >>> n = Ty("n")
    >>> n.assert_isadjoint(n.l)
    >>> n.assert_isadjoint(n.r)
    >>> assert Cup(n, n.l).dom == n @ n.l
    >>> Cup(n, n)
    Traceback (most recent call last):
    ...
    discopy.utils.AxiomError: n and n are not adjoints.
    """
    def assert_isadjoint(self, other):
        """
        Raise ``AxiomError`` if two pregroup types are not adjoints.

        Parameters:
            other : The alleged right adjoint.
        """
        if self.r != other and self != other.r:
            raise AxiomError(messages.NOT_ADJOINT.format(self, other))


@category
class Diagram(hypergraph.Diagram):
    """
    A pregroup diagram is a rigid diagram with :class:`Word` boxes.

    Parameters:
        inside (tuple[hypergraph.Layer, ...]) : The layers of the diagram.
        dom (rigid.Ty) : The domain of the diagram, i.e. its input.
        cod (rigid.Ty) : The codomain of the diagram, i.e. its output.

    Note
    ----
    In order to define more general DisCoCat diagrams, pregroup diagrams
    subclass hypergraph rather than rigid. Have fun with swaps and spiders!

    Example
    -------
    >>> s, n = Ty("s"), Ty("n")
    >>> Alice, Bob = Word("Alice", n), Word("Bob", n)
    >>> loves = Word("loves", n.r @ s @ n.l)
    >>> grammar = Cup(n, n.r) @ Id(s) @ Cup(n.l, n)
    >>> sentence = grammar << Alice @ loves @ Bob
    >>> print(sentence[:4])
    Alice >> n @ loves >> n @ n.r @ s @ n.l @ Bob >> Cup(n, n.r) @ s @ n.l @ n
    >>> from discopy import tensor
    >>> ob = {s: 1, n: 2}
    >>> ar = {Alice: [1, 0], loves: [0, 1, 1, 0], Bob: [0, 1]}
    >>> F = tensor.Functor(ob, ar, dom=Diagram, dtype=bool)
    >>> assert F(sentence)
    """
    Swap: ClassVar[type["Swap"]]
    Permutation: ClassVar[type["hypergraph.Permutation"]]
    Cup: ClassVar[type["hypergraph.Cup"]]
    Cap: ClassVar[type["hypergraph.Cap"]]
    Spider: ClassVar[type["Spider"]]
    ob = Ty
    waiting = DelayCategory.waiting.inapplicable(messages.NO_DELAY)
    delaying = DelayCategory.delaying.inapplicable(messages.NO_DELAY)
    feedback_right = FeedbackCategory.feedback_right.inapplicable(
        messages.NO_DELAY)
    delay_unit = DelayCategory.delay_unit.inapplicable(messages.NO_DELAY)
    delay_composition = DelayCategory.delay_composition.inapplicable(
        messages.NO_DELAY)
    delay_feedback = FeedbackCategory.delay_feedback.inapplicable(
        messages.NO_DELAY)
    joining = FeedbackCategory.joining.inapplicable(messages.NO_DELAY)
    spider_delay = HypergraphCategory.spider_delay.inapplicable(
        messages.NO_DELAY)

    @classmethod
    def wait(cls, dom: Ty) -> "Diagram":
        """
        A pregroup type has no delay, so there is no wait on it.

        Example
        -------
        >>> Diagram.wait(Ty("n"))
        Traceback (most recent call last):
        ...
        discopy.utils.AxiomError: A pregroup type has no delay: ...
        """
        raise AxiomError(messages.NO_DELAY)

    def delay(self, n_steps=1) -> "Diagram":
        """
        A pregroup type has no delay, so a diagram has none.

        Example
        -------
        >>> Word("Alice", Ty("n")).delay()
        Traceback (most recent call last):
        ...
        discopy.utils.AxiomError: A pregroup type has no delay: ...
        """
        raise AxiomError(messages.NO_DELAY)

    def normal_form(self, **params):
        """
        Applies normal form to a pregroup diagram of the form
        ``word @ ... @ word >> wires`` by normalising words and wires
        seperately before combining them, so it can be drawn with :meth:`draw`.

        A foliated diagram is split into staircases first.

        Example
        -------
        >>> s, n = Ty("s"), Ty("n")
        >>> Alice, Bob = Word("Alice", n), Word("Bob", n)
        >>> loves = Word("loves", n.r @ s @ n.l)
        >>> sentence = Alice @ loves @ Bob >> Cup(n, n.r) @ s @ Cup(n.l, n)
        >>> assert sentence.foliation().normal_form() == sentence.normal_form()
        """
        if any(len(layer.boxes) > 1 for layer in self.inside):
            return self.to_staircases().normal_form(**params)
        words, is_pregroup = self.id(), True
        for layer in self.inside:
            (box, offset), = layer.boxes_and_offsets
            left, right = layer.dom[:offset], layer.dom[offset + len(box.dom):]
            if isinstance(box, Word):
                if left != words.cod or right:
                    is_pregroup = False
                    break
                words = words @ box
            else:
                break

        wires = self[len(words):]
        is_pregroup = is_pregroup and all(
            isinstance(box, (Diagram.Cup, Diagram.Cap, Swap))
            for box in wires.boxes)
        if not is_pregroup or not words.cod:
            return rigid.Diagram.normal_form(self, **params)
        return rigid.Diagram.normal_form(words, **params)\
            >> rigid.Diagram.normal_form(wires, **params)

    @classmethod
    def fa(cls, left, right):
        return left @ cls.cups(right.l, right)

    @classmethod
    def ba(cls, left, right):
        return cls.cups(left, left.r) @ right

    @classmethod
    def fc(cls, left, middle, right):
        return left @ cls.cups(middle.l, middle) @ right.l

    @classmethod
    def bc(cls, left, middle, right):
        return left.r @ cls.cups(middle, middle.r) @ right

    @classmethod
    def fx(cls, left, middle, right):
        return left @ cls.swap(middle.l, right.r) @ middle >>\
            cls.swap(left, right.r) @ cls.cups(middle.l, middle)

    @classmethod
    def bx(cls, left, middle, right):
        return middle @ cls.swap(left.l, middle.r) @ right >>\
            cls.cups(middle, middle.r) @ cls.swap(left.l, right)

    __eq__, __hash__ = rigid.Diagram.__eq__, rigid.Diagram.__hash__
    cups = classmethod(rigid.Diagram.cups.__func__)
    caps = classmethod(rigid.Diagram.caps.__func__)

    # A pregroup diagram is a hypergraph diagram over rigid wires, which wind
    # where a hypergraph wire is self-dual, so that the hypergraph its
    # equations are compared by refuses even a single cap: it stays out of
    # the matrix.
    strategy = no_strategy


@Diagram.extend
class Box(hypergraph.Box, Diagram):
    """
    A pregroup box is a hypergraph box in a pregroup diagram.
    """
    def __init__(self, *args, is_deterministic=True, is_affine=True,
                 **params):
        super().__init__(*args, is_deterministic=is_deterministic,
                         is_affine=is_affine, **params)

    def rotate(self, left=False):
        return self.flagged(rigid.Box.rotate(self, left))

    delay = Diagram.delay


@Diagram.extend
class Swap(Diagram.Permutation, hypergraph.Swap, Box):
    """
    A pregroup swap is a hypergraph swap in a pregroup diagram.
    """
    def rotate(self, left=False):
        return (type(self)(self.left.l, self.right.l) if left else
                type(self)(self.left.r, self.right.r))


@Diagram.extend
class Spider(hypergraph.Spider, Box):
    """
    A pregroup spider is a hypergraph spider in a pregroup diagram.
    """
    def rotate(self, left=False):
        typ = self.typ.l if left else self.typ.r
        return type(self)(len(self.cod), len(self.dom), typ, self.phase,
                          is_dagger=self.is_dagger)


class Word(thue.Word, Box):
    """
    A word is a rigid box with a ``name``, a grammatical type as ``cod`` and
    an optional domain ``dom``.
    """
    serialised_attrs = thue.Word.serialised_attrs + (
        "z", "time_step", "is_deterministic", "is_affine")

    def __init__(self, name: str, cod: rigid.Ty, dom: rigid.Ty = Ty(),
                 **params):
        Box.__init__(self, name, dom, cod, **params)

    dagger = Box.dagger


class Functor(hypergraph.Functor):
    """ A pregroup functor is a hypergraph functor with a pregroup domain. """
    dom = cod = Diagram
    requires = RigidCategory


def eager_parse(*words, target=Ty("s")):
    """
    Tries to parse a given list of words in an eager fashion.
    """
    result = Id(Ty()).tensor(*words)
    scan = result.cod
    while True:
        fail = True
        for i in range(len(scan) - 1):
            if scan[i: i + 1].r != scan[i + 1: i + 2]:
                continue
            cup = Diagram.Cup(scan[i: i + 1], scan[i + 1: i + 2])
            result = result >> Id(scan[: i]) @ cup @ Id(scan[i + 2:])
            scan, fail = result.cod, False
            break
        if result.cod == target:
            return result
        if fail:
            raise NotImplementedError


def brute_force(*vocab, target=Ty("s")):
    """
    Given a vocabulary, search for grammatical sentences.
    """
    test = [()]
    for words in test:
        for word in vocab:
            try:
                yield eager_parse(*(words + (word, )), target=target)
            except NotImplementedError:
                pass
            test.append(words + (word, ))


Id = Diagram.id


__getattr__ = deprecated_alias(__name__, {"Ob": "Wire"})


Bubble = Box.from_args


export(__name__)
