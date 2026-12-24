# -*- coding: utf-8 -*-

"""
E-graphs of diagrams with sharing: an e-hypergraph is a monoidal e-graph.

An e-graph gathers equal terms in e-classes :cite:`WillseyEtAl21`, a term
with sharing being a cartesian diagram, i.e. one whose boxes are total
functions with one output each. An :class:`EGraph` over a copy-discard
category is the same data structure with boxes of any arity that need not be
cartesian: a diagram with sharing, i.e. a left-monogamous acyclic
:class:`~discopy.cospan.hypergraph.Hypergraph` whose boxes are the e-nodes,
with an
equivalence on its spiders whose classes are the e-classes. We call it an
e-graph, a monoidal e-graph or an e-hypergraph alike, egg's e-graphs being
those over cartesian diagrams. A **section** chooses a producer for each
class it needs. Two samples are independent and every section keeps a
condition: equations are between cartesian diagrams, effects being context.

Tiurin, Barrett, Ghica and Hu :cite:`TiurinEtAl24` give e-graphs their
semantics in the free semilattice-enriched Cartesian category, where an
e-class is the :class:`Join` of its e-nodes, drawn as an e-box, and
composition and tensor distribute over joins. :meth:`EGraph.to_diagram`
is their translation, and distributing its joins gives the sections, one
choice per class as the copy after an e-box says, see the law
:meth:`EGraph.translation`. Their e-hypergraphs are hierarchical, with
nested e-boxes of any arity, so as to represent any symmetric monoidal
theory, where these are flat with one output per e-box, the image of
e-graphs: an equation with several outputs is entered as its projections,
which is sound for cartesian diagrams only. Unlike the paper's, a class may
depend on itself, as in egg, which :meth:`EGraph.to_diagram` refuses, as
drawing it would need a trace.

Summary
-------

.. autosummary::
    :template: class.rst
    :nosignatures:
    :toctree:

    EGraph
    Builder
    History
    Join

.. admonition:: Functions

    .. autosummary::
        :template: function.rst
        :nosignatures:
        :toctree:

        partition
        relabel
        is_pattern
        pattern
        rewire
        ast_size
        distribute

Example
-------
``Markov`` is ``EGraph[copydiscard.Diagram]``, the e-graphs over
copy-discard diagrams. Egg's example, ``(a * 2) / 2`` with ``a`` an input and
each constant a box with no input, the two ``2`` one class from the start as
egg hash-conses them, saturates in three rounds with egg's classes and extracts
``a``:

>>> from discopy.copydiscard import Ty, Box, Diagram
>>> x = Ty("x")
>>> one, two = Box("1", Ty(), x), Box("2", Ty(), x)
>>> times, divide, shift = (Box(op, x @ x, x) for op in ("*", "/", "<<"))
>>> rules = [(x @ two >> times, x @ one >> shift),
...          (times @ x >> divide, x @ divide >> times),
...          (Diagram.copy(x) >> divide, Diagram.discard(x) >> one),
...          (x @ one >> times, Diagram.id(x))]
>>> graph = Markov.from_diagram(x @ two @ two >> times @ x >> divide)
>>> rounds = list(graph.saturate(*rules))
>>> [len(set(rewritten.classes)) for rewritten in [graph] + rounds]
[4, 6, 5, 4]
>>> print(rounds[-1].extract().to_diagram())
Id(x)

Egg's e-graph is the cartesian case, fed one e-node at a time: adding ``2``
again gives the e-node there is, and ``(a * 2) / 2`` ends up in the class of
the input ``a``, with the same classes in each round:

>>> graph, (b, ) = Markov.id(x).add(two, ())
>>> assert graph.add(two, ()) == (graph, (b, ))
>>> graph, (c, ) = graph.add(times, (0, b))
>>> graph, (d, ) = graph.add(divide, (c, b))
>>> rounds = list(graph.saturate(*rules))
>>> [len(set(rewritten.classes)) for rewritten in [graph] + rounds]
[4, 6, 5, 4]
>>> assert rounds[-1].classes[d] == rounds[-1].classes[0]

A ``sample`` is not deterministic and a ``condition`` not affine: under
``x - x = 0``, two independent samples of ``p`` stay apart, while one sample
shared cancels, then is discarded with ``p`` unless a condition reads it:

>>> zero, minus = Box("0", Ty(), x), Box("-", x @ x, x)
>>> sample = Box("sample", x, x, is_deterministic=False)
>>> condition = Box("condition", x, Ty(), is_affine=False)
>>> cancel = (Diagram.copy(x) >> minus, Diagram.discard(x) >> zero)
>>> for program in (Diagram.copy(x) >> sample @ sample >> minus,
...                 sample >> Diagram.copy(x) >> minus,
...                 sample >> Diagram.copy(x, 3) >> condition @ minus):
...     graph = Markov.from_diagram(program)
...     *_, last = graph, *graph.saturate(cancel)
...     print(last.extract().to_diagram())
Copy(x) >> sample @ sample >> -
Discard(x) @ 0
sample >> 0 @ condition

Rebuilding relates the outputs of two equal cartesian boxes on one input,
never those of two samples:

>>> for box in (Box("f", x, x), sample):
...     graph = Markov((Diagram.copy(x) >> box @ box).to_hypergraph())
...     print(len(set(graph.classes)), len(set(graph.rebuild().classes)))
3 2
3 3
"""

from collections import Counter, defaultdict
from collections.abc import Callable, Iterator
from functools import cached_property, reduce
from itertools import pairwise
from math import inf
from operator import add, index, itemgetter
from typing import TYPE_CHECKING, Self, SupportsIndex

from networkx import DiGraph
from networkx.algorithms.isomorphism import is_isomorphic

from discopy import copydiscard, messages, monoidal
from discopy.abc import HypergraphCategory, MonoidalCategory, Nat
from discopy.testable import (
    GENERATORS, Equation, Hom, Obj, Serialisable, TestableGeneric, Var,
    axiom)
from discopy.drawing import Node
from discopy.cospan.hypergraph import Hypergraph
from discopy.monoidal import Ty
from discopy.utils import (
    AxiomError, assert_isparallel, classproperty, factory_name,
    from_tree, pushout, resolve_factory, unbiased)

if TYPE_CHECKING:
    from hypothesis import strategies as st


def partition(n: int, pairs) -> tuple[int, ...]:
    """
    The finest partition of ``range(n)`` relating each pair, as the least
    element of the class of each element.

    >>> partition(4, [(3, 1), (1, 2)])
    (0, 1, 1, 1)
    """
    label = list(range(n))

    def find(i):
        while label[i] != i:
            label[i] = label[label[i]]
            i = label[i]
        return i

    for i, j in pairs:
        i, j = find(i), find(j)
        label[max(i, j)] = min(i, j)
    return tuple(map(find, range(n)))


def relabel(wires, label: Callable):
    """ Relabel the spiders of a :class:`hypergraph.Wiring`. """
    dom_wires, box_wires, cod_wires = wires
    return tuple(map(label, dom_wires)), tuple(
        (tuple(map(label, src)), tuple(map(label, tgt)))
        for src, tgt in box_wires), tuple(map(label, cod_wires))


def is_pattern(graph: Hypergraph) -> bool:
    """ Whether a hypergraph is a pattern, see :meth:`EGraph.matches`. """
    return all(box.is_cartesian for box in graph.boxes)\
        and graph.is_left_monogamous and graph.is_acyclic\
        and not set(graph.dom_wires) & set(graph.cod_wires)


def pattern(graph: Hypergraph) -> Hypergraph:
    """ A hypergraph without its wires from the domain to the codomain. """
    dom_wires, box_wires, cod_wires = graph.wires
    kept = [k for k, s in enumerate(cod_wires) if s not in dom_wires]
    return type(graph)(
        graph.dom, type(graph.cod)().tensor(*(graph.cod[k] for k in kept)),
        graph.boxes, (dom_wires, box_wires, tuple(cod_wires[k] for k in kept)))


def rewire(
        graph: Hypergraph, i: SupportsIndex, j: SupportsIndex) -> Hypergraph:
    """
    A hypergraph in a topological order with the ``i``-th input of its boxes
    read from the ``j``-th other spider of its type before it, which a matcher
    missing a constraint finds where the original is, for the laws.
    """
    graph = graph.topological_order()
    wires, types = list(graph.flat_wires), graph.spider_types
    inputs = [p for p, node in enumerate(graph.ports) if node.kind == "dom"]
    port = inputs[index(i) % len(inputs)] if inputs else 0
    others = [s for s in dict.fromkeys(wires[:port])
              if s != wires[port] and types[s] == types[wires[port]]]
    if not others:
        return graph
    wires[port] = others[index(j) % len(others)]
    return type(graph)(
        graph.dom, graph.cod, graph.boxes, graph.rebracket(wires))


def ast_size(_box) -> int:
    """ The cost of a box in egg's ``AstSize``: one, whatever the box. """
    return 1


class Join(copydiscard.Box):
    """
    The join of parallel diagrams, an e-box of the string diagrams of a
    semilattice-enriched category :cite:`TiurinEtAl24`, drawn as a frame with
    a slot for each term. It is deterministic when it has one term, which is,
    and affine when every term is, discarding being idempotent.

    Parameters:
        terms : The diagrams joined, with the same domain and codomain.
        params : Passed to :meth:`copydiscard.Box.from_args`, e.g. by
            :meth:`dagger`.

    Example
    -------
    >>> from discopy.copydiscard import Ty, Box
    >>> x = Ty("x")
    >>> f, g = Box("f", x, x), Box("g", x, x)
    >>> join = Join(f, g)
    >>> assert join.is_affine and not join.is_deterministic
    >>> print(join)
    Join(f, g)
    >>> print(distribute(x @ join >> Box("h", x @ x, x)))
    (x @ f >> h) + (x @ g >> h)
    """
    is_id_on_objects = True
    serialised_attrs = (
        "*args", "dom", "cod", "name", "is_dagger", "data")

    def __init__(self, *terms, dom=None, cod=None, name="", **params):
        terms = tuple(params.pop("args", ())) or terms
        dom, cod = (
            given if given is not None else self.common(terms, attr)
            for attr, given in [("dom", dom), ("cod", cod)])
        params.pop("method", None)
        copydiscard.Box.__init__(
            self, name, dom, cod, args=terms, method="join", **params)
        for term in terms:
            assert_isparallel(self, term)
        self.deterministic = len(terms) == 1 and terms[0].is_deterministic
        self.affine = all(term.is_affine for term in terms)

    def __str__(self):
        return f"Join({', '.join(map(str, self.args))})"


def distribute(diagram: monoidal.Diagram) -> copydiscard.Sum:
    """
    The formal sum of the terms of a diagram with joins, composition and
    tensor distributing over each of them :cite:`TiurinEtAl24` (Fig. 4), see
    :class:`Join`.
    """
    functor = copydiscard.Functor(lambda ob: ob, lambda box: reduce(
        add, map(functor, box.args)) if isinstance(box, Join) else box)
    result = functor(diagram)
    return result if isinstance(result, copydiscard.Sum)\
        else copydiscard.Sum((result, ))


class Builder:  # pylint: disable=too-many-instance-attributes  # egg's tables
    """
    A mutable e-graph, built as egg does :cite:`WillseyEtAl21`: a union-find
    over the spiders, a hash-cons from each deterministic box up to the
    classes it reads to its first occurrence, the parents of each class, i.e.
    the occurrences reading it, and a worklist of the pairs found congruent.
    Adding a box takes amortised constant time, where :meth:`EGraph.add` scans
    every box, and :meth:`rebuild` repairs only what read a class related
    since the last one, where :meth:`EGraph.rebuild` goes over the lot.

    It is the one mutable object of the module, egg's runner rather than a
    diagram: it only changes between :meth:`EGraph.builder` and
    :meth:`freeze`, composition and tensor staying on :class:`EGraph`, and it
    freezes into what the same operations give on its e-graph, see the law
    :meth:`EGraph.building`. A box is checked against the spiders it reads
    when it freezes, not as it is added: only a spider that is not there
    raises at once, as a deterministic box looks up its class.

    Parameters:
        graph : The e-graph to start from.

    Example
    -------
    Egg's example fed one e-node at a time: ``2`` is added once, and stating
    ``(a * 2) / 2 = a * (2 / 2)``, ``2 / 2 = 1`` and ``a * 1 = a`` relates
    the term to ``a`` once rebuilt, the two products being congruent:

    >>> from discopy.copydiscard import Ty, Box
    >>> x = Ty("x")
    >>> one, two = Box("1", Ty(), x), Box("2", Ty(), x)
    >>> times, divide = Box("*", x @ x, x), Box("/", x @ x, x)
    >>> builder = Markov.id(x).builder()
    >>> (b, ), (c, ) = builder.add(two, ()), builder.add(one, ())
    >>> assert builder.add(two, ()) == (b, )
    >>> (d, ) = builder.add(times, (0, b))
    >>> (e, ) = builder.add(divide, (d, b))
    >>> (f, ) = builder.add(divide, (b, b))
    >>> (g, ), (h, ) = builder.add(times, (0, f)), builder.add(times, (0, c))
    >>> for equation in ((e, g), (f, c), (h, 0)):
    ...     builder.merge(*equation)
    >>> assert builder.find(e) != builder.find(0)
    >>> builder.rebuild()
    >>> assert builder.find(e) == builder.find(0) == 0
    >>> builder.freeze().classes
    (0, 1, 2, 3, 0, 2, 0, 0)
    """
    def __init__(self, graph: "EGraph"):
        self.ar, self.start = type(graph), graph.graph
        self.label, self.least = list(graph.classes), {}
        self.boxes: list = []
        self.box_wires: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
        self.heads: dict = {}
        self.known: dict[int, tuple] = {}
        self.keys: list[tuple[int, ...]] = []
        self.hashcons: dict[tuple[int, ...], int] = {}
        self.parents: defaultdict[int, list[int]] = defaultdict(list)
        self.worklist: list[tuple[int, int]] = []
        self.rows: defaultdict[int, list[int]] = defaultdict(list)
        self.indexed = 0
        for box, wires in zip(self.start.boxes, self.start.box_wires):
            _, number, _ = self.head(box)
            self.place(box, wires, () if number is None else (
                number, *map(self.root, wires[0])))

    def root(self, spider: int) -> int:
        """ The root of the class of a spider in the union-find, halving the
        path there. """
        label = self.label
        while label[spider] != spider:
            label[spider] = spider = label[label[spider]]
        return spider

    def find(self, spider: int) -> int:
        """ The class of a spider, the least spider related to it: its root
        unless :attr:`least` says otherwise. """
        root = self.root(spider)
        return self.least.get(root, root)

    def head(self, box) -> tuple:
        """ What the builder keeps of a box, :attr:`known` by its identity so
        that it is hashed once: the box, its number among the :attr:`heads`
        if it is deterministic, and how many outputs it has. """
        number = self.heads.setdefault(box, len(self.heads))\
            if box.is_deterministic else None
        self.known[id(box)] = box, number, len(box.cod)
        return self.known[id(box)]

    def cons(self, box: int):
        """ Enter a box, given by its index, in the hash-cons under its key:
        the least box of a key stays, any other is congruent to it, their
        pair put on the worklist. """
        key = self.keys[box]
        first = self.hashcons.setdefault(key, box)
        if first != box:
            self.hashcons[key] = min(first, box)
            self.worklist.append((first, box))

    def place(self, box, wires: tuple[tuple[int, ...], tuple[int, ...]],
              key: tuple[int, ...]):
        """ Append a box on its wires with its key, i.e. the number of its
        head then the roots of its inputs, a deterministic box up to the
        classes it reads, hash-consed and a parent of each, and nothing for
        a sample, which the hash-cons leaves alone. """
        self.boxes.append(box)
        self.box_wires.append(wires)
        self.keys.append(key)
        if key:
            self.cons(len(self.boxes) - 1)
            for root in key[1:]:
                self.parents[root].append(len(self.boxes) - 1)

    def add(self, box, inputs: tuple[int, ...]) -> tuple[int, ...]:
        """ Add a box reading some spiders, egg's add, and give its outputs:
        the next spiders, or those of the first equal deterministic box on
        their classes, as :meth:`EGraph.add` does. """
        _, number, arity = self.known.get(id(box)) or self.head(box)
        label, key = self.label, ()
        if number is not None:
            key = (number, *inputs)
            for spider in inputs:
                if label[spider] != spider:
                    key = (number, *map(self.root, inputs))
                    break
            first = self.hashcons.get(key)
            if first is not None:
                return self.box_wires[first][1]
        outputs = tuple(range(len(label), len(label) + arity))
        label.extend(outputs)
        self.place(box, (tuple(inputs), outputs), key)
        return outputs

    def union(self, left: int, right: int):
        """ Relate two spiders, egg's union: the class with fewer parents
        joins the other, the greater root if they have as many, and each of
        its parents moves to its new key in the hash-cons, where it may meet
        a box now congruent to it. """
        label, parents = self.label, self.parents
        left = left if label[left] == left else self.root(left)
        right = right if label[right] == right else self.root(right)
        if left == right:
            return
        if left > right:
            left, right = right, left
        if right not in parents:
            label[right] = left
            return
        if len(parents.get(left, ())) < len(parents[right]):
            left, right = right, left
        moved, least = parents.pop(right, []), self.least.pop(right, right)
        for box in moved:
            self.hashcons.pop(self.keys[box], None)
        label[right] = left
        if least < self.least.get(left, left):
            self.least[left] = least
        for box in moved:
            number, *inputs = self.keys[box]
            self.keys[box] = (number, *map(self.root, inputs))
            self.cons(box)
        if moved:
            parents[left].extend(moved)

    def merge(self, *spiders: int):
        """ Relate spiders, i.e. state that they are equal, without closing
        under congruence, as :meth:`EGraph.merge` does. """
        for left, right in pairwise(spiders):
            self.union(left, right)

    def rebuild(self):
        """ The congruence closure, egg's rebuild: relate the outputs of each
        pair of boxes found congruent, until none is left to find. """
        while self.worklist:
            first, second = self.worklist.pop()
            for left, right in zip(
                    self.box_wires[first][1], self.box_wires[second][1]):
                self.union(left, right)

    def freeze(self) -> "EGraph":
        """ The e-graph built so far, as it is: not rebuilt. """
        start = self.start
        graph = type(start)(start.dom, start.cod, tuple(self.boxes), (
            start.dom_wires, tuple(self.box_wires), start.cod_wires))
        return self.ar(
            graph, tuple(map(self.find, range(len(self.label)))))

    def relations(self) -> defaultdict[int, list[int]]:
        """ The rows of each head, i.e. the deterministic boxes of each number
        among the :attr:`heads`, as :attr:`rows`: the boxes added since the
        last call are indexed as it asks, so that :meth:`add` pays nothing. """
        for box in range(self.indexed, len(self.keys)):
            if self.keys[box]:
                self.rows[self.keys[box][0]].append(box)
        self.indexed = len(self.keys)
        return self.rows

    def lookup(self, number: int) -> tuple[dict, dict]:
        """ The rows of a head as they stand, each the classes of its inputs
        then of its outputs, with their hash index from an output position
        and the class there to the boxes with that output. """
        rows: dict[int, tuple[int, ...]] = {}
        result: defaultdict[tuple[int, int], list[int]] = defaultdict(list)
        for box in self.relations()[number]:
            _, *inputs = self.keys[box]
            rows[box] = tuple(map(self.find, (
                *inputs, *self.box_wires[box][1])))
            for k, spider in enumerate(rows[box][len(inputs):]):
                result[k, spider].append(box)
        return rows, result

    def matches(self, lhs: Hypergraph) -> list[tuple[tuple, tuple, tuple]]:
        """
        The matches of a pattern, those :meth:`EGraph.matches` gives on what
        the builder freezes into, see the law
        :meth:`EGraph.matching_agreement`,
        found as relational e-matching does `(Zhang et al., 2022)
        <https://arxiv.org/abs/2108.02290>`_: the pattern is a conjunctive
        query, one atom for each box over the relation of its head and one
        variable for each spider, and a match is a row of the join of its
        atoms, taken from the codomain up as :meth:`EGraph.bind` does.

        >>> from discopy.copydiscard import Ty, Box, Diagram
        >>> x = Ty("x")
        >>> f, g = Box("f", x, x), Box("g", x @ x, x)
        >>> builder = Markov.from_diagram(f @ f >> g).builder()
        >>> builder.merge(0, 1)
        >>> builder.matches((Diagram.copy(x) >> f @ f >> g).to_hypergraph())
        [((0, 1, 2), (0,), (4,))]
        """
        if not is_pattern(lhs):
            raise AxiomError(messages.NOT_A_PATTERN.format(lhs))
        lhs, partial, bound, tables = lhs.topological_order(), [((), ())], [
            ], {}
        for box, wires in reversed(list(zip(lhs.boxes, lhs.box_wires))):
            if (number := self.heads.get(box)) is None:
                return []
            if number not in tables:
                tables[number] = self.lookup(number)
            partial = list(self.join(tables[number], wires, bound, partial))
        position = {s: n for n, s in enumerate(bound)}
        dom, cod = ([position.get(s, -1) for s in wires]
                    for wires in (lhs.dom_wires, lhs.cod_wires))
        return list(dict.fromkeys((
            tuple(sorted(set(region))),
            tuple(map((values + (None, )).__getitem__, dom)),
            tuple(map((values + (None, )).__getitem__, cod)))
            for values, region in partial))

    def rewrite(  # pylint: disable=unused-argument  # a match has a region
            self, region: tuple[int, ...], dom: tuple, cod: tuple,
            rhs: Hypergraph):
        """
        State that a match of a rule equals its right-hand side, as
        :meth:`EGraph.rewrite` does: :meth:`add` each box of ``rhs`` on
        ``dom``, then relate ``cod`` to its outputs. It checks nothing, the
        region included, which it does not read: :meth:`EGraph.saturate`
        checks each rule once, and a match of :meth:`matches` fires. The
        boxes of ``rhs`` go in turn, in a causal order as
        :meth:`Hypergraph.topological_order` gives, which :meth:`step` puts
        each rule in once: a box before what it reads raises :class:`KeyError`.

        >>> from discopy.copydiscard import Ty, Box
        >>> x = Ty("x")
        >>> f, g = Box("f", x, x), Box("g", x, x)
        >>> builder = Markov.from_diagram(f).builder()
        >>> builder.rewrite((0, ), (0, ), (1, ), g.to_hypergraph())
        >>> assert builder.freeze() == Markov.from_diagram(f).rewrite(
        ...     (0, ), (0, ), (1, ), g.to_hypergraph())
        """
        image = dict(zip(rhs.dom_wires, dom))
        for box, (src, tgt) in zip(rhs.boxes, rhs.box_wires):
            image.update(zip(tgt, self.add(box, tuple(map(
                image.__getitem__, src)))))
        for spider, target in zip(cod, rhs.cod_wires):
            self.union(spider, image[target])

    def step(self, rules: list[tuple[Hypergraph, Hypergraph]]):
        """ A round of egg's schedule, as :meth:`EGraph.step`: the matches of
        each rule as it begins, rewritten, then rebuilt, see the law
        :meth:`EGraph.stepping`. """
        rules = [(lhs, rhs.topological_order()) for lhs, rhs in rules]
        for match, rhs in [(match, rhs) for lhs, rhs in rules
                           for match in self.matches(lhs)]:
            self.rewrite(*match, rhs)
        self.rebuild()

    def size(self) -> tuple[int, int]:
        """ How many boxes and classes the builder has. """
        return len(self.boxes), sum(
            s == root for s, root in enumerate(self.label))

    @staticmethod
    def plan(ports: tuple[int, ...], bound: list[int]
             ) -> tuple[list[tuple[int, int]], tuple[int, ...]]:
        """ What joining a box on some ports to matches binding some spiders
        compares, each position in a row with one in a match extended by the
        row, and the positions in a row that extend it, putting the spiders
        it binds on ``bound``: the same for every match, as a pattern goes
        in one order. """
        position = {s: n for n, s in enumerate(bound)}
        first = {s: ports.index(s) for s in ports if s not in position}
        position.update((s, len(bound) + n) for n, s in enumerate(first))
        bound.extend(first)
        return [(a, position[s]) for a, s in enumerate(ports)
                if first.get(s) != a], tuple(first.values())

    def join(self, table: tuple[dict, dict], wires: tuple, bound: list[int],
             partial: list[tuple[tuple, tuple]]
             ) -> Iterator[tuple[tuple, tuple]]:
        """
        The join of partial matches with a box of a pattern on some wires,
        each match a region and the classes of the spiders ``bound`` so far:
        the rows of the :meth:`lookup` of its head that agree with them, by
        its :meth:`plan`, those with the class an output is bound to if any,
        else every row.
        """
        rows, outputs = table
        probe = next(((k, bound.index(s)) for k, s in enumerate(wires[1])
                      if s in bound), None)
        checks, picks = self.plan(sum(wires, ()), bound)
        for values, region in partial:
            for h in rows if probe is None else outputs.get(
                    (probe[0], values[probe[1]]), ()):
                row = rows[h]
                new = values + tuple(row[a] for a in picks)
                if all(row[a] == new[n] for a, n in checks):
                    yield new, region + (h, )


class History[category](TestableGeneric, tuple):
    """
    An e-graph of the ``category`` and operations on it, each the name of a
    method among ``add``, ``merge`` and ``rebuild`` followed by its arguments:
    what a search growing an e-graph does to it, without its values, see the
    law :meth:`EGraph.building`.

    Parameters:
        graph : The e-graph to start from.
        operations : The operations in turn.

    Example
    -------
    >>> from discopy.copydiscard import Ty, Box
    >>> x = Ty("x")
    >>> f = Box("f", x, x)
    >>> history = History[Markov](Markov.id(x @ x), (
    ...     ("add", f, (0, )), ("add", f, (1, )), ("merge", 0, 1),
    ...     ("rebuild", )))
    >>> assert history.build() == history.fold()
    >>> history.fold().classes
    (0, 0, 2, 2)
    >>> history.run(builder=True)[1]
    ((2,), (3,))
    """
    def __new__(cls, graph, operations):
        return super().__new__(cls, (graph, tuple(operations)))

    graph, operations = property(itemgetter(0)), property(itemgetter(1))

    @classmethod
    def checked_params(cls) -> tuple:
        """ None, a sort of premises being drawn over a category. """
        return ()

    def fold(self) -> "EGraph":
        """ The e-graph after each operation in turn. """
        return self.run()[0]

    def build(self) -> "EGraph":
        """ What a :class:`Builder` freezes into after the operations. """
        return self.run(builder=True)[0]

    def run(self, builder: bool = False) -> tuple["EGraph", tuple]:
        """ The e-graph after the operations with the outputs each ``add``
        gave, on the e-graph itself, each operation giving the next one, or
        on its :class:`Builder`, frozen at the end. """
        graph, outputs = self.graph.builder() if builder else self.graph, []
        for name, *args in self.operations:
            result = getattr(graph, name)(*args)
            if name == "add":
                outputs.append(result if builder else result[1])
            if not builder:
                graph = result[0] if name == "add" else result
        return graph.freeze() if builder else graph, tuple(outputs)

    @classmethod
    def twice(cls, graph: "EGraph") -> Self:
        """ An e-graph beside its domain, then each of its boxes added again
        on that copy of its inputs, in a causal order. """
        start = result = graph @ type(graph).id(graph.dom)
        dom, n = start.graph.dom_wires, len(graph.dom)
        image, operations = dict(zip(dom[:n], dom[n:])), []
        todo = list(zip(start.graph.boxes, start.graph.box_wires))
        while todo:
            box, (src, tgt) = todo.pop(next(
                i for i, (_, (src, _)) in enumerate(todo)
                if set(src) <= set(image)))
            operations.append(("add", box, tuple(map(image.get, src))))
            result, outputs = result.add(*operations[-1][1:])
            image.update(zip(tgt, outputs))
        return cls(start, operations)

    @classmethod
    def strategy(cls, effects: bool = True, max_operations: int = 4, **params
                 ) -> "st.SearchStrategy[History]":
        """ The :meth:`twice` of an e-graph, ``effects`` and ``params`` going
        to its strategy, then each input merged with its copy in some order,
        so that rebuilding relates what the two copies determine, among up to
        ``max_operations`` others at each step: a rebuild, two spiders of one
        type merged, or a new box named after a generator added on up to two
        spiders, not deterministic one time in three if ``effects``. """
        from hypothesis import strategies as st

        category, number = cls.category.category, st.integers(0, 9)
        kinds = st.sampled_from(("rebuild", "merge", "add"))
        names = st.sampled_from(GENERATORS[:2])
        sample = st.sampled_from((False, False, effects))

        def operation(draw, graph):
            kind, types = draw(kinds), graph.graph.spider_types
            if kind == "merge":
                return kind, *graph.pair(draw(number), draw(number))
            if kind == "rebuild":
                return (kind, )
            inputs = tuple(i % len(types) for i in draw(st.lists(
                number, max_size=2 if types else 0)))
            name = draw(names)
            return kind, category.Box(name, category.ob().tensor(*map(
                types.__getitem__, inputs)), category.ob(name),
                is_deterministic=not draw(sample)), inputs

        @st.composite
        def histories(draw):
            start, operations = cls.twice(
                draw(cls.category.strategy(effects, **params)))
            dom = start.graph.dom_wires
            pairs = list(zip(dom[:len(dom) // 2], dom[len(dom) // 2:]))
            graph = cls(start, operations).fold()
            for pair in [()] + draw(st.permutations(pairs)):
                steps = [("merge", *pair)] if pair else []
                graph = cls(graph, steps).fold()
                for _ in range(draw(st.integers(0, max_operations))):
                    steps.append(operation(draw, graph))
                    graph = cls(graph, steps[-1:]).fold()
                operations += tuple(steps)
            return cls(start, operations)

        return histories()


class EGraph[category](
        MonoidalCategory, TestableGeneric, Serialisable):
    """
    An e-graph over a copy-discard ``category``, i.e. a monoidal e-graph or
    e-hypergraph, equal to another up to renaming its spiders, see
    :mod:`~discopy.egraph`.

    Parameters:
        graph : A left-monogamous acyclic hypergraph, its boxes the e-nodes.
        classes : The least spider related to each spider, the e-classes,
            the identity relation by default.

    Example
    -------
    Rewriting ``f``, the box 0 from the spider 0 to 1, into ``g`` gives two
    sections, ``f`` extracted first unless it costs more:

    >>> from discopy.copydiscard import Ty, Box
    >>> x = Ty("x")
    >>> f, g = Box("f", x, x), Box("g", x, x)
    >>> graph = Markov.from_diagram(f).rewrite(
    ...     (0, ), (0, ), (1, ), g.to_hypergraph())
    >>> assert graph.sections() == [f.to_hypergraph(), g.to_hypergraph()]
    >>> print(graph.extract(), graph.extract(lambda box: 1 + (box == f)))
    f g
    """
    ob = classproperty(lambda cls: cls.category.ob)

    @classmethod
    def checked_params(cls) -> tuple:
        """ The free copy-discard category, whose diagrams it shares. """
        return (copydiscard.Diagram, )

    def __init__(
            self, graph: Hypergraph, classes: tuple[int, ...] | None = None):
        if not issubclass(self.category or type, copydiscard.Diagram):
            raise AxiomError(messages.NOT_MARKOV.format(factory_name(
                type(self))))
        if not graph.is_left_monogamous or not graph.is_acyclic:
            raise AxiomError(messages.NOT_SHARING.format(repr(graph)))
        n = graph.n_spiders
        classes = tuple(range(n) if classes is None else classes)
        if len(classes) != n or any(
                graph.spider_types[s] != graph.spider_types[c]
                for s, c in enumerate(classes)):
            raise AxiomError(messages.TYPE_ERROR.format(
                f"a class of one type for each of {n} spiders", classes))
        self.graph, self.classes = graph, partition(n, enumerate(classes))

    dom = property(lambda self: self.graph.dom)
    cod = property(lambda self: self.graph.cod)

    @classmethod
    def from_diagram(cls, diagram) -> Self:
        """ The e-hypergraph of a diagram, rebuilt as egg hash-conses. """
        return cls(Hypergraph[cls.category].from_diagram(diagram)).rebuild()

    @classmethod
    def id(cls, dom=None) -> Self:
        return cls(Hypergraph[cls.category].id(dom))

    def carry(self, other: Self, graph: Hypergraph, wires, labels) -> Self:
        """ The relations of two e-hypergraphs, their spiders labelled by a
        pair of functions, on a hypergraph built from the wires labelled. """
        dom_wires, box_wires, cod_wires = wires
        label = dict(zip(dom_wires + sum((
            src + tgt for src, tgt in box_wires), ()) + cod_wires,
            graph.flat_wires))
        return type(self)(graph, partition(graph.n_spiders, (
            (label[f(s)], label[f(c)]) for f, part in zip(labels, (
                self, other)) for s, c in enumerate(part.classes))))

    @unbiased
    def then(self, other: Self) -> Self:
        """ Composition, the relations carried along the pushout. """
        left, right = pushout(
            self.graph.n_spiders, other.graph.n_spiders,
            self.graph.cod_wires, other.graph.dom_wires)
        (dom_wires, box_wires, _), (_, others, cod_wires) = relabel(
            self.graph.wires, left.get), relabel(other.graph.wires, right.get)
        return self.carry(other, self.graph >> other.graph, (
            dom_wires, box_wires + others, cod_wires), (left.get, right.get))

    @unbiased
    def tensor(self, other: Self) -> Self:
        """ Tensor, the disjoint union of the hypergraphs and relations. """
        n = self.graph.n_spiders
        return self.carry(other, self.graph @ other.graph, tuple(map(
            tuple.__add__, self.graph.wires, relabel(
                other.graph.wires, n.__add__))), ((0).__add__, n.__add__))

    def merge(self, *spiders: int) -> Self:
        """ Relate spiders of one type, i.e. state that they are equal. """
        pairs = list(enumerate(self.classes)) + list(zip(spiders, spiders[1:]))
        return type(self)(self.graph, partition(self.graph.n_spiders, pairs))

    def pair(self, i: SupportsIndex, j: SupportsIndex) -> tuple[int, ...]:
        """ The ``i``-th spider and the ``j``-th of its type, for the laws. """
        types, i = self.graph.spider_types, index(i)
        if not types:
            return ()
        same = [s for s, t in enumerate(types) if t == types[i % len(types)]]
        return i % len(types), same[index(j) % len(same)]

    def twice(self) -> Self:
        """ Two copies side by side on related inputs, rebuilt. """
        result, n = self @ self, len(self.dom)
        for k in range(n):
            result = result.merge(*result.graph.dom_wires[k::n])
        return result.rebuild()

    def inputs(self, box: int) -> tuple[int, ...]:
        """ The classes a box reads, given by its index. """
        return tuple(self.classes[s] for s in self.graph.box_wires[box][0])

    def box_of(self, port: int) -> int | None:
        """ The box of an output port, :obj:`None` for a domain position. """
        node = self.graph.ports[port]
        return node.depth if node.kind == "cod" else None

    def reads(self, port: int) -> tuple[int, ...]:
        """ The classes the producer at a port reads, none for an input. """
        return () if (box := self.box_of(port)) is None else self.inputs(box)

    def rebuild(self) -> Self:
        """ The congruence closure, egg's rebuild, relating the outputs of
        equal deterministic boxes on related inputs, not of two samples. """
        graph, classes = self.graph, self.classes
        while True:
            first, pairs = {}, list(enumerate(classes))
            for box, (src, tgt) in zip(graph.boxes, graph.box_wires):
                if box.is_deterministic:
                    key = box, tuple(classes[s] for s in src)
                    pairs += zip(first.setdefault(key, tgt), tgt)
            if partition(graph.n_spiders, pairs) == classes:
                return type(self)(graph, classes)
            classes = partition(graph.n_spiders, pairs)

    def add(self, box, inputs: tuple[int, ...]) -> tuple[Self, tuple]:
        """ Add a box reading some spiders, egg's add, its outputs the next
        spiders, or those of an equal deterministic box on their classes. """
        key = tuple(self.classes[s] for s in inputs)
        for j, other in enumerate(self.graph.boxes):
            if box.is_deterministic and other == box and self.inputs(j) == key:
                return self, self.graph.box_wires[j][1]
        graph, n = self.graph, self.graph.n_spiders
        outputs = tuple(range(n, n + len(box.cod)))
        wires = graph.dom_wires, graph.box_wires + (
            (tuple(inputs), outputs), ), graph.cod_wires
        return type(self)(type(graph)(
            graph.dom, graph.cod, graph.boxes + (box, ), wires),
            self.classes + outputs), outputs

    def builder(self) -> Builder:
        """ A :class:`Builder` starting from the e-graph, to grow it fast. """
        return Builder(self)

    def assert_equation(self, region: tuple[int, ...], dom: tuple, cod: tuple,
                        rhs: Hypergraph):
        """ Raise unless :meth:`rewrite` can enter an equation, see there. """
        graph, classes = self.graph, self.classes
        if any(index(j) not in range(len(graph.boxes)) for j in region):
            raise AxiomError(messages.NOT_A_REGION.format(region, dom, cod))
        if any(index(s) not in range(graph.n_spiders)
               for s in tuple(dom) + tuple(cod) if s is not None):
            raise AxiomError(messages.NOT_A_BOUNDARY.format(rhs, dom, cod))
        for box in tuple(graph.boxes[j] for j in region) + rhs.boxes:
            if not box.is_cartesian:
                raise AxiomError(messages.NOT_CARTESIAN.format(box))
        if not rhs.is_left_monogamous or not rhs.is_acyclic:
            raise AxiomError(messages.NOT_SHARING.format(repr(rhs)))
        if (len(dom), len(cod)) != (len(rhs.dom), len(rhs.cod)) or not all(
                not rhs.spider_wires[t][1] if s is None
                else graph.spider_types[s] == rhs.spider_types[t]
                for s, t in zip(dom + cod, rhs.dom_wires + rhs.cod_wires)):
            raise AxiomError(messages.NOT_A_BOUNDARY.format(rhs, dom, cod))
        reached, todo = {classes[s] for s in dom if s is not None}, set(region)
        while fired := {j for j in todo if set(self.inputs(j)) <= reached}:
            todo -= fired
            reached |= {
                classes[s] for j in fired for s in graph.box_wires[j][1]}
        if todo or any(classes[s] not in reached for s in cod):
            raise AxiomError(messages.NOT_A_REGION.format(region, dom, cod))

    def rewrite(self, region: tuple[int, ...], dom: tuple, cod: tuple,
                rhs: Hypergraph) -> Self:
        """
        State that the boxes of a region from ``dom`` to ``cod``, :obj:`None`
        where ``rhs`` does not read, equal ``rhs``: glue it onto ``dom`` with
        :meth:`add` and relate ``cod`` to its outputs, keeping the region, or
        raise :class:`AxiomError` on a box or a spider that the graph does not
        have, on a box that is not cartesian, on other types, on ``rhs``
        without sharing or on a region that cannot fire.
        """
        dom, cod = tuple(dom), tuple(cod)
        self.assert_equation(region, dom, cod, rhs)
        rhs, result = rhs.topological_order(), self
        image = dict(zip(rhs.dom_wires, dom))
        for box, (src, tgt) in zip(rhs.boxes, rhs.box_wires):
            result, outputs = result.add(box, tuple(image[s] for s in src))
            image.update(zip(tgt, outputs))
        for spider, target in zip(cod, rhs.cod_wires):
            result = result.merge(spider, image[target])
        return result

    def matches(self, lhs: Hypergraph) -> list[tuple[tuple, tuple, tuple]]:
        """
        The matches modulo the classes of a pattern, a cartesian diagram with
        sharing whose boxes produce its codomain: egg's e-matching, binding
        each box from the codomain up to an equal box, flags included, with
        :meth:`bind`. A match is ``(region, dom, cod)``, :obj:`None` where the
        pattern does not read, so that ``rewrite(*match, rhs)`` applies a rule.

        >>> from discopy.copydiscard import Ty, Box, Diagram
        >>> x = Ty("x")
        >>> f, g = Box("f", x, x), Box("g", x @ x, x)
        >>> graph = Markov.from_diagram(Diagram.copy(x) >> f @ f >> g)
        >>> graph.matches((Diagram.copy(x) >> g).to_hypergraph())
        [((2,), (1,), (3,))]
        """
        if not is_pattern(lhs):
            raise AxiomError(messages.NOT_A_PATTERN.format(lhs))
        lhs, partial = lhs.topological_order(), [({}, ())]
        for j in reversed(range(len(lhs.boxes))):
            partial = [(new, region + (h, )) for env, region in partial
                       for h, new in self.bind(lhs, j, env)]
        return list(dict.fromkeys((
            tuple(sorted(set(region))), tuple(map(env.get, lhs.dom_wires)),
            tuple(map(env.get, lhs.cod_wires))) for env, region in partial))

    def bind(self, lhs: Hypergraph, j: int, env: dict) -> Iterator[tuple]:
        """ The boxes equal to the ``j``-th box of a pattern on the classes a
        binding gives its spiders, among the producers of the class of one of
        its outputs if any, each with the binding it extends to. """
        (src, tgt), classes = lhs.box_wires[j], self.classes
        k = next((k for k, s in enumerate(tgt) if s in env), None)
        hosts = range(len(self.graph.boxes)) if k is None else [
            node.depth for node in map(
                self.graph.ports.__getitem__, self.producers[env[tgt[k]]])
            if node.kind == "cod" and node.i == k]
        for h in hosts:
            new = dict(env)
            if self.graph.boxes[h] == lhs.boxes[j] and all(
                    new.setdefault(p, classes[s]) == classes[s] for p, s in
                    zip(src + tgt, sum(self.graph.box_wires[h], ()))):
                yield h, new

    def step(self, rules: list[tuple[Hypergraph, Hypergraph]]) -> Self:
        """ A round of egg's schedule: the matches as it begins, rewritten. """
        result = self
        for match, rhs in [(match, rhs) for lhs, rhs in rules
                           for match in self.matches(lhs)]:
            result = result.rewrite(*match, rhs)
        return result.rebuild()

    def saturate(self, *rules) -> Iterator[Self]:
        """
        Each :meth:`step` that adds a box or relates two classes, until one
        does neither, if ever, each a :meth:`Builder.step` on one builder,
        frozen: the e-nodes and classes of a pure step, see the law
        :meth:`stepping`. A rule is a pair ``(lhs, rhs)`` of cartesian
        diagrams of one type, ``lhs`` a pattern and ``rhs`` reading only what
        ``lhs`` reads, as in egg, else it raises :class:`AxiomError`.
        """
        def reads(graph):
            return {k for k, s in enumerate(graph.dom_wires)
                    if graph.spider_wires[s][1]}

        def rounds(builder):
            builder.rebuild()
            before = builder.size()
            while True:
                builder.step(pairs)
                if builder.size() == before:
                    return
                before = builder.size()
                yield builder.freeze()

        pairs = []
        for lhs, rhs in rules:
            left, right = lhs.to_hypergraph(), rhs.to_hypergraph()
            if (lhs.dom, lhs.cod) != (rhs.dom, rhs.cod) or not is_pattern(
                    left) or not all(box.is_cartesian for box in right.boxes)\
                    or not reads(right) <= reads(left):
                raise AxiomError(messages.NOT_A_RULE.format(lhs, rhs))
            pairs.append((left, right))
        return rounds(self.builder())

    @cached_property
    def producers(self) -> dict[int, tuple[int, ...]]:
        """ The producer ports of each class, domain positions first. """
        result: dict[int, list[int]] = {}
        for spider, (ports, _) in enumerate(self.graph.spider_wires):
            result.setdefault(self.classes[spider], []).extend(ports)
        return {q: tuple(sorted(ports)) for q, ports in result.items()}

    def occurrence(self, box: int):
        """ A box up to the classes it reads if it is deterministic, else its
        index, i.e. its e-node up to the output, as :meth:`key` and
        :meth:`roots` read it. """
        return (self.graph.boxes[box], self.inputs(box))\
            if self.graph.boxes[box].is_deterministic else box

    def key(self, port: int):
        """ The e-node of a producer port: its :meth:`occurrence` and output
        for a deterministic box, else the port itself. """
        box = self.box_of(port)
        if box is None or not self.graph.boxes[box].is_deterministic:
            return port
        return self.occurrence(box) + (self.graph.ports[port].i, )

    @cached_property
    def nodes(self) -> dict[int, tuple[int, ...]]:
        """ The e-nodes of each class, as their least producer port: equal
        deterministic boxes on related inputs are one, egg's hashcons
        invariant :cite:`WillseyEtAl21`. """
        return {q: tuple(sorted({self.key(port): port for port in reversed(
            ports)}.values())) for q, ports in self.producers.items()}

    def reduced(self) -> Hypergraph:
        """
        The e-graph as egg's tables: a spider for each class, and a box for
        each e-node, i.e. of the deterministic boxes on related inputs the
        least, on the classes of its inputs and outputs, and every sample.
        Two rebuilt e-graphs reduce to the same hypergraph, up to renaming,
        exactly when they have the same e-nodes on the same classes, whatever
        duplicates of a box each keeps. It need not be left-monogamous, so
        it is no morphism of the category and skips
        :meth:`~discopy.cospan.hypergraph.Hypergraph.scan_level`.

        >>> from discopy.copydiscard import Ty, Box, Diagram
        >>> x = Ty("x")
        >>> f = Box("f", x, x)
        >>> graph = Markov((Diagram.copy(x) >> f @ f).to_hypergraph())
        >>> assert graph.rebuild().reduced() == (
        ...     f >> Diagram.copy(x)).to_hypergraph()
        """
        graph, classes, found = self.graph, self.classes, {}
        for j in range(len(graph.boxes)):
            found.setdefault(self.occurrence(j), j)
        number = {q: n for n, q in enumerate(dict.fromkeys(classes))}

        def spiders(wires):
            return tuple(number[classes[s]] for s in wires)

        return type(graph)(
            graph.dom, graph.cod,
            tuple(graph.boxes[j] for j in found.values()),
            (spiders(graph.dom_wires), tuple(tuple(map(
                spiders, graph.box_wires[j])) for j in found.values()),
             spiders(graph.cod_wires)),
            [graph.spider_types[q] for q in number], _scan=False)

    def roots(self) -> tuple[int, ...]:
        """ The boxes every section keeps, not affine, once for equal
        deterministic ones on related inputs: a constraint holds once. """
        found = {}
        for j, box in enumerate(self.graph.boxes):
            if not box.is_affine:
                found.setdefault(self.occurrence(j), j)
        return tuple(found.values())

    def needs(self) -> tuple[int, ...]:
        """ The classes every section needs, of the codomain and roots. """
        return tuple(self.classes[s] for s in self.graph.cod_wires) + tuple(
            q for j in self.roots() for q in self.inputs(j))

    def section(self, choice: dict[int, int]) -> Hypergraph:
        """ The section of a choice of a producer for the classes it needs, the
        roots and chosen boxes in a causal order on a spider per class and
        fresh ones for the others, or :class:`AxiomError` if it is cyclic. """
        graph, classes, needed, todo = self.graph, self.classes, set(), list(
            self.needs())
        while todo:
            if (q := todo.pop()) not in needed:
                needed.add(q)
                todo += self.reads(choice[q])
        kept = sorted(set(self.roots()).union(
            j for q in needed if (j := self.box_of(choice[q])) is not None))
        ports = [min(producers) for producers, _ in graph.spider_wires]

        def produce(wires):
            return tuple(classes[s] if classes[s] in needed and choice[classes[
                s]] == ports[s] else graph.n_spiders + s for s in wires)

        result = type(graph)(graph.dom, graph.cod, tuple(
            graph.boxes[j] for j in kept), (produce(graph.dom_wires), tuple(
                (self.inputs(j), produce(graph.box_wires[j][1])) for j in kept
            ), tuple(classes[s] for s in graph.cod_wires)))
        if not result.is_acyclic:
            raise AxiomError(messages.NOT_ACYCLIC.format(result))
        return result.topological_order()

    def sections(self) -> list[Hypergraph]:
        """ The section of every acyclic choice of an e-node per class, where
        the terms of an e-graph choose per occurrence, so that relating
        classes removes some. """
        producers, result = self.nodes, []

        def extend(choice, todo):
            if not todo:
                try:
                    result.append(self.section(choice))
                except AxiomError:
                    pass
                return
            q, rest = todo[0], todo[1:]
            for port in (choice[q], ) if q in choice else producers[q]:
                reads = () if q in choice else self.reads(port)
                extend({**choice, q: port}, rest + reads)

        extend({}, self.needs())
        return result

    def tree_cost(self, box: int, costs: dict[int, float],
                  box_cost: Callable = ast_size) -> float:
        """ The tree cost of a box, given those of the classes it reads. """
        return box_cost(self.graph.boxes[box]) + sum(
            costs[q] for q in self.inputs(box))

    def relax(self, box_cost: Callable = ast_size, input_cost: float = 1
              ) -> tuple[dict[int, float], dict[int, int]]:
        """ The least tree cost of each class and its least producer of that
        cost, a box costing ``box_cost(box)`` and an input ``input_cost``, by
        Bellman-Ford relaxation, exact when every box costs at least one. """
        costs = dict.fromkeys(self.producers, inf)

        def weight(port):
            box = self.box_of(port)
            return input_cost if box is None\
                else self.tree_cost(box, costs, box_cost)

        while lower := {q: min(map(weight, ports)) for q, ports in
                        self.producers.items()
                        if min(map(weight, ports)) < costs[q]}:
            costs.update(lower)
        return costs, {q: next(p for p in ports if weight(p) == costs[q])
                       for q, ports in self.producers.items()}

    def cost(self, box_cost: Callable = ast_size, input_cost: float = 1
             ) -> float:
        """ The least tree cost of a section, of its codomain and roots. """
        costs, _ = self.relax(box_cost, input_cost)
        return sum(costs[self.classes[s]] for s in self.graph.cod_wires) + sum(
            self.tree_cost(j, costs, box_cost) for j in self.roots())

    def extract(self, box_cost: Callable = ast_size, input_cost: float = 1
                ) -> Hypergraph:
        """ A section of least tree cost, egg's extraction. """
        return self.section(self.relax(box_cost, input_cost)[1])

    def dag_cost(self, section: Hypergraph | None = None,
                 box_cost: Callable = ast_size, input_cost: float = 1
                 ) -> float:
        """
        The DAG cost of a section, the one extracted by default: each of its
        boxes and each input it reads counted once, however often it is read,
        i.e. its size as a diagram with sharing, where the tree cost counts a
        class once per use.

        >>> from discopy.copydiscard import Ty, Box, Diagram
        >>> x = Ty("x")
        >>> f, g = Box("f", x, x), Box("g", x @ x, x)
        >>> graph = Markov.from_diagram(Diagram.copy(x) >> f @ f >> g)
        >>> graph.cost(), graph.dag_cost()
        (5, 3)
        """
        section = self.extract(box_cost, input_cost)\
            if section is None else section
        dom_wires, box_wires, cod_wires = section.wires
        read = set(cod_wires).union(*(src for src, _ in box_wires))
        return sum(map(box_cost, section.boxes)) + input_cost * len(
            read.intersection(dom_wires))

    def dag_bound(self, box_cost: Callable = ast_size, input_cost: float = 1
                  ) -> dict[int, float]:
        """ A bound on the least DAG cost of each class, which is hard to
        find: that of its section of least tree cost, i.e. the producers
        :meth:`relax` chooses below it, each box and input counted once. """
        costs, choice = self.relax(box_cost, input_cost)
        below: dict[int, frozenset[int]] = {}
        started: set[int] = set()

        def visit(root):
            todo = [root]
            while todo:
                q, reads = todo[-1], self.reads(choice[todo[-1]])
                waiting = [r for r in reads if r not in below]
                if started.intersection(waiting):
                    raise AxiomError(messages.NOT_ACYCLIC.format(self))
                if waiting:
                    started.add(q)
                    todo.extend(waiting)
                else:
                    below[q] = frozenset({choice[q]}).union(
                        *(below[r] for r in reads))
                    todo.pop()
            return below[root]

        def weight(ports):
            boxes = set(map(self.box_of, ports))
            return input_cost * sum(
                self.box_of(port) is None for port in ports) + sum(
                box_cost(self.graph.boxes[j]) for j in boxes if j is not None)

        return {q: weight(visit(q)) if cost < inf else inf
                for q, cost in costs.items()}

    def is_inside(self, box: int) -> bool:
        """ Whether a box is an e-node inside an e-box, being cartesian with
        one output, rather than context, see :meth:`to_diagram`. """
        return self.graph.boxes[box].is_cartesian and len(
            self.graph.boxes[box].cod) == 1

    def to_diagram(self) -> monoidal.Diagram:
        """
        The string diagram of the e-hypergraph, the translation of e-graphs
        :cite:`TiurinEtAl24` (Fig. 3 and Algorithm 1): a class of several
        e-nodes is their :class:`Join`, each reading the inputs of the class
        it needs and discarding the others, a class of one e-node is that
        e-node, and a class read twice is copied. A box that is not cartesian
        with one output stays outside the joins, once per e-node, as context,
        an output of it being an input of the joins that may choose it.
        :class:`AxiomError` if a class depends on itself, as the paper only
        translates acyclic e-graphs.
        """
        graph, category = self.graph, Hypergraph[self.category]
        types, placed, done, context = dict(enumerate(graph.dom)), [], {}, {}
        for j in range(len(graph.boxes)):
            if not self.is_inside(j):
                context.setdefault(self.occurrence(j), j)

        def place(box, inputs):
            outputs = tuple(range(len(types), len(types) + len(box.cod)))
            types.update(zip(outputs, box.cod))
            placed.append((box, (inputs, outputs)))
            return outputs

        def enode(port):
            node = graph.ports[port]
            if node.kind == "input":
                return (node.i, ), None
            if not self.is_inside(node.depth):
                box = self.occurrence(node.depth)
                return (emit("box", box)[node.i], ), None
            return tuple(emit("class", q) for q in self.inputs(
                node.depth)), graph.boxes[node.depth]

        def term(inputs, reads, box):
            dom, n = type(graph.dom)().tensor(*map(
                types.__getitem__, inputs)), len(inputs)
            wires = tuple(map(inputs.index, reads))
            if box is None:
                return category(dom, types[reads[0]], (), (
                    tuple(range(n)), (), wires)).to_diagram()
            return category(dom, box.cod, (box, ), (
                tuple(range(n)), ((wires, (n, )), ), (n, ))).to_diagram()

        def join(q):
            enodes = list(map(enode, self.nodes[q]))
            if len(enodes) == 1:
                (reads, box), = enodes
                return reads[0] if box is None else place(box, reads)[0]
            inputs = tuple(dict.fromkeys(
                spider for reads, _ in enodes for spider in reads))
            return place(Join(*(
                term(inputs, *enode) for enode in enodes)), inputs)[0]

        def emit(kind, key):
            if (kind, key) in done and done[kind, key] is None:
                raise AxiomError(messages.NOT_ACYCLIC.format(self))
            if (kind, key) not in done:
                done[kind, key] = None
                done[kind, key] = join(key) if kind == "class" else place(
                    graph.boxes[context[key]], tuple(
                        emit("class", q) for q in self.inputs(context[key])))
            return done[kind, key]

        cod_wires = tuple(
            emit("class", self.classes[s]) for s in graph.cod_wires)
        for item in [("box", key) for key in context] + [
                ("class", q) for q in sorted(set(self.classes))]:
            emit(*item)
        boxes, box_wires = zip(*placed) if placed else ((), ())
        return category(graph.dom, graph.cod, boxes, (
            tuple(range(len(graph.dom))), box_wires, cod_wires)).to_diagram()

    def to_graph(self) -> DiGraph:
        """ The labelled graph of the hypergraph, with a node per class. """
        graph = self.graph.to_graph()
        for spider, (label, obj) in enumerate(zip(
                self.classes, self.graph.spider_types)):
            graph.add_node(("class", label), box="class")
            graph.add_edge(("class", label), Node("spider", i=spider, obj=obj))
        return graph

    def __eq__(self, other) -> bool:
        return isinstance(other, EGraph) and self.graph == other.graph\
            and is_isomorphic(self.to_graph(), other.to_graph(), dict.__eq__)

    def __hash__(self) -> int:
        return hash((self.graph, *sorted(Counter(self.classes).values())))

    def __repr__(self) -> str:
        return factory_name(type(self))\
            + f"(graph={self.graph!r}, classes={self.classes!r})"

    def to_tree(self) -> dict:
        """ Serialise the e-hypergraph, with the name of its category. """
        return {"factory": factory_name(EGraph),
                "category": factory_name(self.category),
                "graph": self.graph.to_tree(), "classes": list(self.classes)}

    @classmethod
    def from_tree(cls, tree: dict) -> Self:
        """ Decode a serialised e-hypergraph, see :meth:`to_tree`. """
        factory = cls[resolve_factory(tree["category"])]
        return factory(from_tree(tree["graph"]), tuple(tree["classes"]))

    @classmethod
    def strategy(cls, effects: bool = True, max_merges: int = 3, **params
                 ) -> "st.SearchStrategy[EGraph]":
        """ An acyclic hypergraph, its types and boxes named after two
        generators, some not deterministic or not affine if ``effects``, then
        up to ``max_merges`` merges, ``params`` going to the hypergraph. """
        from hypothesis import strategies as st

        category = cls.category
        if not issubclass(category or type, copydiscard.Diagram)\
                or issubclass(category, HypergraphCategory):
            raise NotImplementedError(
                f"No strategy implemented for {factory_name(cls)}.")
        words = st.lists(st.sampled_from(GENERATORS[:2]), max_size=2)
        graphs = Hypergraph[category].strategy(**{
            "types": words.map(lambda word: category.ob(*word)),
            "acyclic": True, "max_scalars": 0, **params})
        effect = st.booleans() if effects else st.just(False)

        @st.composite
        def egraphs(draw):
            graph = draw(graphs)
            boxes = tuple(category.Box(
                draw(st.sampled_from(GENERATORS[:2])), box.dom, box.cod,
                is_deterministic=not draw(effect), is_affine=not draw(effect))
                for box in graph.boxes)
            result = cls(type(graph)(graph.dom, graph.cod, boxes, graph.wires))
            for _ in range(draw(st.integers(0, max_merges))):
                result = result.merge(*result.pair(
                    draw(st.integers(0, 9)), draw(st.integers(0, 9))))
            return result

        return egraphs()

    @axiom
    def graph_functoriality[
            A: Obj[Ty], B: Obj[Ty], C: Obj[Ty], D: Obj[Ty], E: Obj[Ty]](
            cls, f: Hom[Self, A, B], g: Hom[Self, B, C], h: Hom[Self, D, E]
    ) -> Equation[Hypergraph]:
        """ The hypergraph of an e-hypergraph is a strict monoidal functor. """
        return Equation(((f >> g) @ h).graph, (f.graph >> g.graph) @ h.graph)

    @axiom
    def merge_equivalence[I: Nat, J: Nat, K: Nat](
            cls, graph: Self, i: Var[Nat, I], j: Var[Nat, J],
            k: Var[Nat, K]) -> Equation[tuple[Self, ...]]:
        """ Merging is reflexive, symmetric and transitive. """
        if not graph.graph.n_spiders:
            return Equation((), ())
        (s, t), (_, u) = graph.pair(i, j), graph.pair(i, k)
        chained = graph.merge(s, t).merge(t, u)
        return Equation(
            (graph.merge(s, s), graph.merge(s, t), chained.merge(s, u)),
            (graph, graph.merge(t, s), chained))

    @axiom
    def rebuild_closure[I: Nat, J: Nat](
            cls, graph: Self, i: Var[Nat, I], j: Var[Nat, J]
    ) -> Equation[Self]:
        """ Rebuilding is idempotent, extensive and confluent. """
        pair = graph.pair(i, j)
        closed = graph.merge(*pair).rebuild()
        return Equation(closed, closed.rebuild(), closed.merge(*pair),
                        graph.rebuild().merge(*pair).rebuild())

    @axiom
    def rebuild_minimality(cls, graph: Self) -> Equation[tuple[int, ...]]:
        """ A closure is generated by the relation and congruent outputs. """
        closed, first, pairs = graph.rebuild(), {}, list(enumerate(
            graph.classes))
        for spider, (ports, _) in enumerate(closed.graph.spider_wires):
            node, j = closed.graph.ports[min(ports)], closed.box_of(min(ports))
            if j is not None and closed.graph.boxes[j].is_deterministic:
                key = closed.classes[spider], closed.graph.boxes[j], node.i
                pairs.append((first.setdefault(key, spider), spider))
        return Equation(partition(len(closed.classes), pairs), closed.classes)

    @axiom
    def congruence[A: Obj[Ty], B: Obj[Ty], C: Obj[Ty]](
            cls, f: Hom[Self, A, B], g: Hom[Self, B, C]
    ) -> Equation[tuple[bool, ...]]:
        """ Relating the inputs of two copies relates two outputs exactly when
        every box they depend on is deterministic. """
        composite, m = f >> g, len(g.cod)
        graph, twice = composite.graph, type(f)(composite.graph).twice()
        cod, classes = twice.graph.cod_wires, twice.classes

        def determined(spider):
            box = composite.box_of(min(graph.spider_wires[spider][0]))
            return box is None or graph.boxes[box].is_deterministic and all(
                map(determined, graph.box_wires[box][0]))

        return Equation(
            tuple(classes[cod[k]] == classes[cod[m + k]] for k in range(m)),
            tuple(map(determined, graph.cod_wires)))

    @axiom
    def extraction_soundness(cls, graph: Self) -> Equation[tuple]:
        """ What is extracted is a section, decodes to a diagram encoding back
        to it, and is what its own e-hypergraph extracts. """
        extracted = graph.extract()
        return Equation((extracted in graph.sections(), extracted), (
            True, extracted.to_diagram().to_hypergraph()), (
            True, type(graph)(extracted).extract()))

    @axiom
    def extraction_optimality(cls, graph: Self) -> Equation[int]:
        """ What is extracted costs :meth:`cost`, no section costs less. """
        return Equation(type(graph)(graph.extract()).cost(), graph.cost(), min(
            type(graph)(section).cost() for section in graph.sections()))

    @axiom
    def sharing(cls, graph: Self) -> Equation[bool]:
        """ Sharing costs no more: the DAG cost of a section is at most its
        tree cost, and that of the one extracted at most the bounds of the
        classes it needs with the cost of its roots. """
        bound, boxes = graph.dag_bound(), graph.graph.boxes
        return Equation(all(
            graph.dag_cost(section) <= type(graph)(section).cost()
            for section in graph.sections()), graph.dag_cost() <= sum(
            bound[q] for q in graph.needs()) + sum(
            ast_size(boxes[j]) for j in graph.roots()), True)

    @axiom
    def translation(cls, graph: Self) -> Equation[frozenset]:
        """ Distributing the joins of the translation of an e-hypergraph
        whose classes do not depend on themselves gives its sections, modulo
        the naturality of copy and discard, i.e. one choice per class. """
        try:
            terms = distribute(graph.to_diagram()).terms
        except AxiomError:
            return Equation(frozenset(), frozenset())

        def normal(section: Hypergraph) -> Hypergraph:
            return type(graph)(section).rebuild().extract()

        return Equation(
            frozenset(normal(term.to_hypergraph()) for term in terms),
            frozenset(map(normal, graph.sections())))

    @axiom
    def effects_kept(cls, graph: Self) -> Equation[bool]:
        """ Every section of two copies keeps every box that is not affine,
        once for equal deterministic ones on related inputs. """
        def effects(boxes, inputs):
            pairs = [(box, src) for box, src in zip(boxes, inputs)
                     if not box.is_affine]
            hard = {pair for pair in pairs if pair[0].is_deterministic}
            return len(hard), Counter(
                box for box, _ in pairs if not box.is_deterministic)

        twice = graph @ graph
        expected = effects(twice.graph.boxes, map(
            twice.inputs, range(len(twice.graph.boxes))))
        return Equation(all(expected == effects(
            section.boxes, (src for src, _ in section.box_wires))
            for section in twice.sections()), True)

    @axiom
    def rewrite_identity(cls, graph: Self) -> Equation[Self]:
        """ Rewriting a rebuilt e-hypergraph into itself changes nothing. """
        rebuilt, (dom_wires, _, cod_wires) = graph.rebuild(), graph.graph.wires
        return Equation(rebuilt.rewrite(
            tuple(range(len(graph.graph.boxes))),
            tuple(rebuilt.classes[s] for s in dom_wires), cod_wires,
            graph.graph), rebuilt)

    @axiom
    def extraction_rewrite[A: Obj[Ty], B: Obj[Ty]](
            cls, f: Hom[Self, A, B], g: Hom[Self, A, B]) -> Equation[bool]:
        """ Rewriting ``f`` into what ``g`` extracts costs no more. """
        rewritten = f.rewrite(
            tuple(range(len(f.graph.boxes))), f.graph.dom_wires,
            f.graph.cod_wires, g.extract())
        return Equation(type(f)(rewritten.extract()).cost() <= min(
            f.cost(), g.cost()), True)

    @axiom
    def matching_completeness[A: Obj[Ty], B: Obj[Ty], C: Obj[Ty]](
            cls, f: Hom[Self, A, B], g: Hom[Self, B, C]) -> Equation[bool]:
        """ Binding the boxes of ``g`` to two copies of ``f >> g`` in turn is
        a match of its pattern: matching is complete modulo the classes. """
        composite, lhs = f >> g, pattern(g.graph)
        n, m, twice = len(composite.graph.boxes), len(f.graph.boxes), \
            composite.twice()
        region = [m + j + n * (j % 2) for j in range(len(lhs.boxes))]
        image = {s: twice.classes[t] for j, (src, tgt) in zip(
            region, lhs.box_wires) for s, t in zip(
            src + tgt, sum(twice.graph.box_wires[j], ()))}
        match = tuple(sorted(region)), tuple(map(
            image.get, lhs.dom_wires)), tuple(map(image.get, lhs.cod_wires))
        return Equation(match in twice.matches(lhs), True)

    @axiom
    def matching_soundness[A: Obj[Ty], B: Obj[Ty], C: Obj[Ty], I: Nat,
                           J: Nat](
            cls, f: Hom[Self, A, B], g: Hom[Self, B, C], i: Var[Nat, I],
            j: Var[Nat, J]) -> Equation[bool]:
        """ Matching is sound, flags included: in ``(f >> c) @ g``, ``c`` the
        boxes of ``g`` made cartesian, rewriting a match into its pattern
        changes nothing, for the pattern of ``c`` and for it rewired. """
        graph, factory = g.graph, cls.category.Box
        graph = type(graph)(graph.dom, graph.cod, tuple(factory(
            box.name, box.dom, box.cod) for box in graph.boxes), graph.wires)
        composite = ((f >> type(g)(graph)) @ g).rebuild()
        lhs = pattern(graph)
        return Equation(all(
            composite.rewrite(*match, lhs) == composite
            for lhs in (lhs, rewire(lhs, i, j))
            for match in composite.matches(lhs)), True)

    @axiom
    def saturation(cls, graph: Self) -> Equation[bool]:
        """ A round after saturation changes nothing, under the rules equating
        the boxes of a type, then also each box with a fresh one. """
        boxes, fresh = dict.fromkeys(graph.graph.boxes), GENERATORS[2]
        same = [(b, c) for b in boxes for c in boxes
                if (b.dom, b.cod) == (c.dom, c.cod)]
        renamed = [(b, cls.category.Box(fresh, b.dom, b.cod))
                   for b in boxes]

        def saturated(rules):
            *_, last = graph.rebuild(), *graph.saturate(*rules)
            return last == last.rebuild() and all(
                last.rewrite(*match, rhs.to_hypergraph()) == last
                for lhs, rhs in rules
                for match in last.matches(lhs.to_hypergraph()))

        return Equation(saturated(same), saturated(same + renamed), True)

    @axiom
    def building(cls, history: History[Self]
                 ) -> Equation[tuple[Self, tuple]]:
        """ A builder freezes into what its operations give in turn, each
        ``add`` giving the same outputs on both. """
        return Equation(history.run(builder=True), history.run())

    @axiom
    def matching_agreement[I: Nat, J: Nat](
            cls, history: History[Self], i: Var[Nat, I], j: Var[Nat, J]
    ) -> Equation[tuple[frozenset, ...]]:
        """ A builder matches what the e-graph of its operations does, rebuilt
        or not: the pattern of the boxes of that e-graph made cartesian, it
        rewired, and its ``i``-th box alone, then on one copied input if
        it reads one type. """
        graph, builder = history.fold(), history.graph.builder()
        for operation in history.operations:
            getattr(builder, operation[0])(*operation[1:])
        hypergraph = graph.graph
        boxes = tuple(cls.category.Box(box.name, box.dom, box.cod)
                      for box in hypergraph.boxes)
        lhs = pattern(type(hypergraph)(
            hypergraph.dom, hypergraph.cod, boxes, hypergraph.wires))
        patterns = [lhs, rewire(lhs, i, j)]
        if boxes:
            box = boxes[index(i) % len(boxes)]
            copy = cls.category.copy(box.dom[:1], len(box.dom))
            patterns += [box.to_hypergraph()] + (
                [(copy >> box).to_hypergraph()] if copy.cod == box.dom else [])
        return Equation(
            tuple(frozenset(builder.matches(lhs)) for lhs in patterns),
            tuple(frozenset(graph.matches(lhs)) for lhs in patterns))

    @axiom
    def stepping(cls, graph: Self) -> Equation[Hypergraph]:
        """ A round on a builder gives the e-nodes and classes a pure
        :meth:`step` does, under the rules of :meth:`saturation`: the same
        hypergraph once reduced, the two firing matches in other orders. The
        rules of the last box go first, so that a rewrite relates what a box
        before reads, which only the rebuild closes. """
        rules, fresh = [], GENERATORS[2]
        for b in dict.fromkeys(graph.graph.boxes[::-1]):
            rules += [(b.to_hypergraph(), c.to_hypergraph()) for c in (
                *dict.fromkeys(graph.graph.boxes), cls.category.Box(
                    fresh, b.dom, b.cod)) if (b.dom, b.cod) == (c.dom, c.cod)]
        builder = graph.builder()
        builder.step(rules)
        return Equation(
            builder.freeze().reduced(), graph.step(rules).reduced())

    rewrite_identity = rewrite_identity.weaken(effects=False)
    extraction_rewrite = extraction_rewrite.weaken(effects=False)
    matching_completeness = matching_completeness.weaken(effects=False)
    saturation = saturation.weaken(effects=False)
    stepping = stepping.weaken(effects=False)


Markov = EGraph[copydiscard.Diagram]
