# -*- coding: utf-8 -*-

"""
A context free grammar is a formal grammar where the rules all have a codomain
of length 1.

Summary
-------

.. autosummary::
    :template: class.rst
    :nosignatures:
    :toctree:

    Tree
    Rule
    Word
    Id
    Operad
    Algebra
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from discopy import messages, monoidal
from discopy.abc import Category
from discopy.cat import category, Functor
from discopy.config import BOX_DRAWING_ATTRIBUTES
from discopy.lambek import thue
from discopy.monoidal import Ty
from discopy.utils import (
    assert_isinstance, factory_name, assert_isatomic, AxiomError, from_tree)

if TYPE_CHECKING:
    import nltk


@category
class Tree:
    """
    A tree is a rule for the ``root`` and a list of trees called ``branches``,
    its ``dom`` is the tensor of theirs, as composition in the free operad.

    Example
    -------

    We build a syntax tree from a context-free grammar.

    >>> n, d, v = Ty("N"), Ty("D"), Ty("V")
    >>> vp, np, s = Ty("VP"), Ty("NP"), Ty("S")
    >>> Caesar, crossed = Word("Caesar", n), Word("crossed", v)
    >>> the, Rubicon = Word("the", d), Word("Rubicon", n)
    >>> VP, NP = Rule(n @ v, vp), Rule(d @ n, np)
    >>> S = Rule(vp @ np, s)
    >>> sentence = S(VP(Caesar, crossed), NP(the, Rubicon))
    """
    ob = Ty

    def __init__(self, root: Rule, *branches: Tree):
        assert_isinstance(root, Rule)
        self.cod, self.root, self.branches = root.cod, root, branches
        if isinstance(self, Rule):
            return
        root.assert_iscomposable(*branches)
        self.dom = Ty().tensor(*[branch.dom for branch in branches])

    def __repr__(self):
        return factory_name(type(self))\
            + f"({', '.join(map(repr, (self.root, ) + self.branches))})"

    def __str__(self):
        return f"{self.root}({', '.join(map(str, self.branches))})"

    def assert_iscomposable(self, *others: Tree):
        """
        Raise :class:`TypeError` unless ``others`` are trees and
        :class:`AxiomError` unless their codomains tensor to the domain of the
        tree, i.e. unless the tree can be called on them.
        """
        for other in others:
            assert_isinstance(other, Tree)
        cods = Ty().tensor(*[other.cod for other in others])
        if self.dom != cods:
            show = str if str(self.dom) != str(cods) else repr
            raise AxiomError(messages.NOT_COMPOSABLE.format(
                self, f"({', '.join(map(str, others))})",
                show(self.dom), show(cods)))

    def __call__(self, *others):
        if not others:
            return self
        self.assert_iscomposable(*others)
        if all([isinstance(other, Id) for other in others]):
            return self
        if isinstance(self, Id):
            return others[0]
        if isinstance(self, Rule):
            return Tree(self, *others)
        if isinstance(self, Tree):
            lengths = [len(branch.dom) for branch in self.branches]
            ranges = [0] + [sum(lengths[:i + 1]) for i in range(len(lengths))]
            branches = [self.branches[i](*others[ranges[i]:ranges[i + 1]])
                        for i in range(len(self.branches))]
            return Tree(self.root, *branches)
        raise NotImplementedError()

    @staticmethod
    def id(dom):
        return Id(dom)

    def __eq__(self, other):
        return isinstance(other, Tree)\
            and (self.root, self.branches) == (other.root, other.branches)

    def __hash__(self):
        return hash((self.root, self.branches)) if self.branches\
            else hash(self.root)

    def to_tree(self) -> dict:
        """
        Serialise a tree as its ``root`` and its ``branches``, see
        :func:`~discopy.utils.dumps`, while a rule is serialised as a box.

        Example
        -------
        >>> from discopy.utils import dumps, loads
        >>> x = Ty("x")
        >>> f, a = Rule(x @ x, x, name="f"), Word("a", x)
        >>> assert loads(dumps(f(f(a, a), a))) == f(f(a, a), a)
        """
        return {"factory": factory_name(type(self)),
                "root": self.root.to_tree(),
                "branches": [branch.to_tree() for branch in self.branches]}

    @classmethod
    def from_tree(cls, tree: dict) -> Tree:
        """ Decode a serialised tree, see :meth:`to_tree`. """
        return cls(*map(from_tree, [tree["root"]] + tree["branches"]))

    def to_diagram(self) -> monoidal.Diagram:
        """
        Interface between Tree and monoidal.Diagram.

        >>> x = Ty("x")
        >>> f = Rule(x @ x, x, name="f")
        >>> tree = f(f(f, f), f)
        >>> tree.to_diagram().foliation().draw(
        ...     doctest="docs/_static/lambek/tree-to-diagram.svg")

        .. image:: /_static/lambek/tree-to-diagram.svg
            :align: center
        """
        return self.root.to_diagram()\
            << monoidal.Id().tensor(*[t.to_diagram() for t in self.branches])

    @staticmethod
    def from_nltk(tree: nltk.Tree) -> Tree:
        """
        Interface with NLTK

        >>> import nltk  # doctest: +EXTRA
        >>> t = nltk.Tree.fromstring("(S (NP I) (VP (V saw) (NP him)))")
        >>> print(Tree.from_nltk(t))
        S(I, VP(saw, him))
        >>> Tree.from_nltk(t).branches[0]
        lambek.cfg.Word('I', monoidal.Ty(monoidal.Wire('NP')))

        A word is typed by the label of the tree it sits in.

        >>> print(Tree.from_nltk(nltk.Tree.fromstring("(NP the big dog)")))
        NP(the, big, dog)
        """
        label = tree.label()
        if len(tree) == 1 and isinstance(tree[0], str):
            return Word(tree[0], Ty(label))
        branches = [
            Word(branch, Ty(label)) if isinstance(branch, str)
            else Tree.from_nltk(branch) for branch in tree]
        dom = Ty().tensor(*[branch.cod for branch in branches])
        return Rule(dom, Ty(label), name=label)(*branches)


class Rule(Tree, thue.Rule):
    """
    A rule is a generator of free operads, given by a type ``dom`` of
    arbitrary length, an atomic type ``cod`` and an optional ``name``.

    Its dagger is a rule with an atomic ``dom`` instead.

    Parameters:
        dom : The domain of the rule, i.e. its input.
        cod : The codomain of the rule, i.e. its output.
        name : The name of the rule.

    Example
    -------
    >>> x, y = Ty("x"), Ty("y")
    >>> f = Rule(x @ y, x, name="f")
    >>> assert (f[::-1].dom, f[::-1].cod) == (x, x @ y)
    >>> assert f[::-1][::-1] == f != f[::-1]
    """
    def __init__(
            self, dom: monoidal.Ty, cod: monoidal.Ty, name: str | None = None,
            **params):
        assert_isinstance(dom, Ty)
        assert_isatomic(dom if params.get("is_dagger", False) else cod, Ty)
        thue.Rule.__init__(self, dom=dom, cod=cod, name=name, **params)
        Tree.__init__(self, root=self)

    def __eq__(self, other):
        if isinstance(other, Rule):
            return thue.Rule.__eq__(self, other)
        return isinstance(other, Tree)\
            and other.root == self and not other.branches

    __hash__, __str__ = thue.Rule.__hash__, thue.Rule.__str__
    __repr__ = thue.Rule.__repr__
    to_tree = thue.Rule.to_tree
    from_tree = classmethod(thue.Rule.from_tree.__func__)

    def to_diagram(self) -> monoidal.Box:
        drawing = {attr: getattr(self, attr)
                   for attr in BOX_DRAWING_ATTRIBUTES if hasattr(self, attr)}
        return monoidal.Box(self.name, self.dom, self.cod, data=self.data,
                            is_dagger=self.is_dagger, **drawing)


class Word(thue.Word, Rule):
    """
    A word is a leaf in a context-free tree.

    Parameters:
        name : The name of the word.
        cod : The grammatical type of the word.
        dom : An optional domain for the word, empty by default.
    """
    def __init__(self, name: str, cod: monoidal.Ty, dom: monoidal.Ty = Ty(),
                 **params):
        thue.Word.__init__(self, name=name, dom=dom, cod=cod, **params)
        Rule.__init__(self, dom=dom, cod=cod, name=name, **params)


class Id(Rule):
    """ The identity is a rule that does nothing. """
    serialised_attrs = ("dom", )

    def __init__(self, dom):
        Rule.__init__(self, dom, dom, name=f"Id({dom})")

    @classmethod
    def from_tree(cls, tree: dict) -> Id:
        return cls(from_tree(tree["dom"]))

    def dagger(self) -> Id:
        return self

    def to_diagram(self) -> monoidal.Diagram:
        return monoidal.Id(self.dom)


class Operad(Category):
    """
    An operad is a category with a method ``__call__`` which constructs a tree
    from a root and a list of branches.

    Parameters:
        ob : The colours of the operad.
        ar : The operations of the operad.

    Example
    -------
    The composition of trees is associative and unital on the nose, as in
    any operad, also called a multicategory.

    >>> x, y = Ty("x"), Ty("y")
    >>> f, g = Rule(x @ x, x, name="f"), Rule(x @ y, x, name="g")
    >>> h = Rule(y @ x, x, name="h")
    >>> assert f(g, h) == Tree(f, *[g, h])

    >>> assert Id(x)(f) == f == f(Id(x), Id(x))
    >>> left = f(Id(x), h)(g, Id(y), Id(x))
    >>> right = f(g, Id(x))(Id(x), Id(y), h)
    >>> assert f(g, h) == left == right
    """
    ob = Ty
    ar = Tree


class Algebra(Functor):
    """
    An algebra is a functor with the free operad as domain and a given operad
    as codomain.

    Parameters:
        ob_map (dict[monoidal.Ty, cod.ob]) :
            The mapping from domain to codomain colours.
        ar_map (dict[Rule, cod]):
            The mapping from domain to codomain operations.
        cod (Operad) : The codomain of the algebra.
    """
    dom = cod = Operad
    requires = Operad

    def __call__(self, other):
        if isinstance(other, Id):
            return self.cod.ar.id(self.ob_map[other.dom])
        if isinstance(other, Rule):
            return self.ar_map[other]
        if isinstance(other, Tree):
            return self(other.root)(*map(self, other.branches))
        raise TypeError
