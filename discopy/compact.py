# -*- coding: utf-8 -*-

"""
The free `compact category
<https://ncatlab.org/nlab/show/compact+closed+category>`_, i.e. diagrams with
swaps, cups and caps.

A compact diagram is a symmetric closed diagram, see
:mod:`~discopy.closed.symmetric`, with internal hom ``x ⊸ y = x* @ y``: its
evaluation and currying are the cups and caps of :mod:`~discopy.rigid`.

>>> from discopy import closed
>>> X, Y, Z = map(Ty, "XYZ")
>>> f = Box("f", X @ Y, Z)
>>> assert isinstance(f, closed.symmetric.Diagram)
>>> assert f.curry() == X @ Cap(Y, Y.l) >> f @ Y.l
>>> assert Diagram.ev(Z, Y) == Z @ Cup(Y.l, Y)

Summary
-------

.. autosummary::
    :template: class.rst
    :nosignatures:
    :toctree:

    Ty
    Nat
    Layer
    Diagram
    Box
    Cup
    Cap
    Brauer
    Swap
    Permutation
    Feedback
    Feedforward
    Trace
    Wait
    Sum
    Functor
    Equation
    Twisting
"""

from __future__ import annotations

from typing import ClassVar

# pylint: disable=inconsistent-mro  # astroid misreads the MRO, C3 does not

from discopy import (
    balanced, cat, symmetric, ribbon, pivotal, feedback, combinatorial,
    messages, monoidal, rewrite, rigid)
from discopy import cospan
from discopy.abc import (
    BalancedTracedCategory, CompactCategory, TracedCategory)
from discopy.cat import category, Structural
from discopy.feedback.closed import symmetric as traced
from discopy.utils import (
    AxiomError, export, classproperty, deprecated_alias, from_tree)


@category
class Ty(ribbon.Ty, traced.Ty):  # ty: ignore[inconsistent-mro]
    """
    A compact type is a pivotal type and a symmetric closed feedback type,
    as a compact diagram is a pivotal diagram and a traced one.

    >>> from discopy import closed
    >>> X = Ty("X")
    >>> assert isinstance(X, closed.symmetric.Ty)
    >>> assert isinstance(Diagram.id(X), closed.symmetric.Diagram)

    Its terms are those of a biclosed type, applied to a name or a function.
    """
    __call__ = pivotal.Ty.__call__


class Layer(feedback.symmetric.Layer, pivotal.Layer):
    """ A compact layer with permutation plumbing and rigid rotation. """


@category
# pylint: disable-next=inconsistent-mro  # astroid's, not Python's
class Diagram(ribbon.Diagram, traced.Diagram, CompactCategory):
    """
    A compact diagram is a ribbon diagram and a symmetric closed feedback
    diagram.

    Parameters:
        inside(Layer) : The layers of the diagram.
        dom (Ty) : The domain of the diagram, i.e. its input.
        cod (Ty) : The codomain of the diagram, i.e. its output.
    """
    # A hypergraph is faithful from symmetric categories on.
    snaking = CompactCategory.snaking
    cap_sliding = CompactCategory.cap_sliding
    cup_sliding = CompactCategory.cup_sliding
    transpose_contravariance = CompactCategory.transpose_contravariance
    pivoting = CompactCategory.pivoting
    currying_symmetry = CompactCategory.currying_symmetry
    currying_left = CompactCategory.currying_left
    currying_right = CompactCategory.currying_right
    currying_eta_left = CompactCategory.currying_eta_left
    currying_eta_right = CompactCategory.currying_eta_right
    currying_naturality_left = CompactCategory.currying_naturality_left
    currying_naturality_right = CompactCategory.currying_naturality_right
    curling_cap = CompactCategory.curling_cap
    curling_cup = CompactCategory.curling_cup
    tightening_left = TracedCategory.tightening_left
    tightening_right = TracedCategory.tightening_right
    looping_left = TracedCategory.looping_left
    looping_right = TracedCategory.looping_right
    trace_superposing_left = TracedCategory.trace_superposing_left
    trace_superposing_right = TracedCategory.trace_superposing_right

    def strand(self, i: int, port: int = 0, down: bool = True) -> list[int]:
        """
        The layers of a diagram with one box in each layer that a wire passes
        from output ``port`` of box ``i``, or from its input ``port`` up if
        not ``down``, through permutations, cups, caps and the structural
        boxes of one wire, e.g. twists: the last one is the box at its other
        end.

        Parameters:
            i : The index of the box.
            port : The output, or the input, the wire starts from.
            down : Whether to start down from an output, else up from an
                input.

        Raises:
            AxiomError : When the wire ends on the boundary, or is a closed
                loop.

        Example
        -------
        >>> A = Ty("A")
        >>> f, g = Box("f", A @ A, A), Box("g", A, A @ A)
        >>> diagram = f @ Diagram.caps(A.r, A) >> Diagram.cups(A, A.r) @ A\\
        ...     >> g
        >>> diagram.strand(0)
        [2, 1, 3]
        >>> diagram.strand(3, down=False)
        [1, 2, 0]
        """
        port, start, result, seen = self.offsets[i] + port, i, [], set()
        while True:
            k = i
            for k in (range(i + 1, len(self)) if down
                      else range(i - 1, -1, -1)):
                box, offset = self.boxes[k], self.offsets[k]
                ends = len(box.dom if down else box.cod)
                if offset <= port < offset + ends:
                    break
                if port >= offset + ends:
                    port += len(box.cod) - len(box.dom) if down\
                        else len(box.dom) - len(box.cod)
            else:
                raise AxiomError(messages.NO_END.format(
                    self.boxes[start], start))
            if (k, port, down) in seen:
                raise AxiomError(messages.CLOSED_LOOP.format(
                    self.boxes[start], start))
            seen.add((k, port, down))
            result.append(i := k)
            port -= offset
            if isinstance(box, (rigid.Cup, rigid.Cap)):
                port, down = offset + 1 - port, not down
            elif isinstance(box, symmetric.Permutation):
                port = offset + (list(box.perm).index(port) if down
                                 else box.perm[port])
            elif not isinstance(box, Structural) or len(box.dom) != 1\
                    or len(box.cod) != 1:
                return result

    def unsnake(self, cap: int, cup: int) -> rewrite.Rewrite:
        """
        The rewrite of a diagram with one box in each layer that yanks the
        snake of the cap at layer ``cap`` and the cup at layer ``cup``,
        joined by a wire through permutations alone, into a wire, by exact
        moves: the boxes in the way move out of it
        (:meth:`~discopy.monoidal.Diagram.gather`), the permutations between
        are fused into one, that one is written as three, one the cap slides
        down through, one the cup slides up through
        (:class:`~discopy.symmetric.SwapSliding`) and at most a swap of the
        two wires of the cup, which it absorbs (the dagger of
        :class:`Twisting`), and the snake is yanked (the dagger of
        :class:`~discopy.rigid.Snaking`). Fusing and splitting permutations
        are :class:`~discopy.rewrite.Substitution` steps, both sides drawn
        as crossings: inserting a double swap before sliding through it.

        Parameters:
            cap : The layer of the cap.
            cup : The layer of the cup.

        Raises:
            AxiomError : When a box is on a path from the cap to the cup,
                so that they cannot be brought together, see
                :cite:t:`BonchiEtAl22b`, Definition 25.

        Example
        -------
        A snake whose wire crosses another one:

        >>> x = Ty("x")
        >>> diagram = x @ Diagram.caps(x.r, x) >> Diagram.swap(x, x.r) @ x\\
        ...     >> Diagram.cups(x.r, x) @ x
        >>> for layer in diagram.unsnake(0, 2).inside:
        ...     print(*layer.steps)
        Substitution()
        Twisting(x, x.r)[::-1]
        Snaking(x)[::-1]
        >>> assert diagram.unsnake(0, 2).cod == Diagram.id(x)

        A box on the wire of the snake is in the way:

        >>> h = Box("h", x.r, x.r)
        >>> diagram = x @ Diagram.caps(x.r, x) >> x @ h @ x\\
        ...     >> Diagram.cups(x, x.r) @ x
        >>> diagram.unsnake(0, 2)
        Traceback (most recent call last):
        ...
        discopy.utils.AxiomError: Boxes Cap(x.r, x) and Cup(x, x.r) cannot \
pass each other.
        """
        result, start, stop = self.gather([cap, cup])
        d = result.cod
        if sum(not isinstance(box, symmetric.Permutation)
               for box in d.boxes[start:stop]) > 2:
            raise AxiomError(messages.NOT_CONVEX.format(
                self.boxes[cap], self.boxes[cup]))
        cap, cup = start, stop - 1
        if cup > cap + 2:
            fused = d[cap + 1:cup].to_permutation()
            result >>= rewrite.Substitution(d[cap + 1:cup], fused).whisker(
                left=d[:cap + 1], right=d[cup:])
            d, cup = result.cod, cap + 1 + len(fused)
        if cup == cap + 2:
            dom = d.inside[cap + 1].dom
            xs = list(d[cap + 1:cup].to_permutation().perm)
            o, q = d.offsets[cap], d.offsets[cup]
            legs = (xs[q], xs[q + 1])
            inner = next((leg for leg in legs if leg in (o, o + 1)), None)
            if inner is None or set(legs) == {o, o + 1}:
                raise AxiomError(messages.NOT_A_SNAKE.format(cap, cup))
            outer, other = 2 * o + 1 - inner, legs[legs[0] == inner]
            first = (outer, inner, other) if inner == o + 1\
                else (other, inner, outer)
            second = first if legs in zip(first, first[1:]) else (
                (outer, other, inner) if inner == o + 1
                else (inner, other, outer))
            rest = [w for w in xs if w not in first]
            k = sum(w not in first for w in xs[:q])
            middle = [rest[:k] + list(window) + rest[k:]
                      for window in (first, second)]
            upper = d.ar.Permutation(dom, middle[0])
            swap = d.ar.Permutation(upper.cod, [
                middle[0].index(w) for w in middle[1]])
            lower = d.ar.Permutation(swap.cod, [
                middle[1].index(w) for w in xs])
            result >>= rewrite.Substitution(
                d[cap + 1:cup], upper >> swap >> lower)\
                .whisker(left=d[:cap + 1], right=d[cup:])
            if len(upper):
                step = symmetric.SwapSliding.at(result.cod, cap)
                cap += 1 + len(step.cod) - len(step.dom)
                result >>= step
            if len(lower):
                result >>= symmetric.SwapSliding.at(
                    result.cod, cap + 1 + len(swap) + len(lower), down=False)
            if len(swap):
                result >>= Twisting.at(result.cod, cap + 1)
        return result >> rigid.Snaking.at(result.cod, cap)

    def tighten(self, i: int) -> tuple[rewrite.Rewrite, int]:
        """
        The rewrite of a diagram with one box in each layer whose codomain is
        the diagram with the first output wire of box ``i`` pulled taut, i.e.
        through permutations alone, by exact moves: each snake on it yanked
        in turn, see :meth:`unsnake`, and an output that feeds back into box
        ``i`` bent out of the way, see :meth:`~discopy.rigid.Diagram.bend`.
        With the index of box ``i`` in its codomain.

        Parameters:
            i : The index of a box with an output.

        Raises:
            AxiomError : When the wire ends on the boundary, see
                :meth:`strand`, or on an output, i.e. turns round once more
                than it turns back, or a snake on it cannot be yanked, see
                :meth:`unsnake`.

        Example
        -------
        The application of ``λf. f c`` to ``λy. y`` after its first
        interaction, whose abstraction meets its application round a cup and
        a cap:

        >>> from discopy import hypergraph
        >>> x = Ty(hypergraph.Wire("x"))
        >>> lam, app = Box("λ", x @ x, x), Box("@", x @ x, x)
        >>> c = Box("c", Ty(), x)
        >>> diagram = (Diagram.caps(x, x) >> app[::-1] @ x >> x @ x @ c @ x
        ...     >> x @ Diagram.cups(x, x) @ x >> x @ x @ Diagram.caps(x, x)
        ...     >> x @ x @ lam >> x @ Diagram.cups(x, x))
        >>> tightened, k = diagram.tighten(5)
        >>> print(tightened.cod.boxes[k], tightened.cod.strand(k))
        λ [3]
        >>> assert tightened.cod.to_hypergraph() == diagram.to_hypergraph()
        """
        def boxes(diagram):
            return [k for k, box in enumerate(diagram.boxes)
                    if not isinstance(box, Structural)]

        def moved(rank, layer):
            r = 0
            for box in layer.context.boxes:
                step = box.data if isinstance(box.data, rewrite.Step) else None
                agents = len(boxes(step.dom)) if step else int(
                    not isinstance(box, Structural))
                if isinstance(step, monoidal.Interchanging):
                    a, b = len(boxes(step.top)), len(boxes(step.bottom))
                    rank = rank + b if r <= rank < r + a else rank - a\
                        if r + a <= rank < r + a + b else rank
                r += agents
            return rank
        rank, result = boxes(self).index(i), self.Rewrite.id(self)
        while True:
            d = result.cod
            i = boxes(d)[rank]
            wire = d.strand(i)
            turns = [k for k in wire
                     if isinstance(d.boxes[k], (rigid.Cup, rigid.Cap))]
            if not turns:
                return result, i
            if (bend := d.bend(wire[-1], i)) is not None:
                result >>= bend
                continue
            if len(turns) == 1:
                raise AxiomError(messages.NOT_TAUT.format(d.boxes[i], i))
            step = d.unsnake(turns[1], turns[0])
            for layer in step.inside:
                rank = moved(rank, layer)
            result >>= step

    Sum: ClassVar[type["symmetric.Sum"]]
    Cup: ClassVar[type["ribbon.Cup"]]
    Cap: ClassVar[type["ribbon.Cap"]]
    Box: ClassVar[type["symmetric.Box"]]
    Swap: ClassVar[type["symmetric.Swap"]]
    Functor: ClassVar[type["Functor"]]
    Permutation: ClassVar[type["Permutation"]]
    ob = Ty
    Layer = Layer
    Brauer: ClassVar[type["Brauer"]]
    Plumbing = classproperty(lambda cls: cls.Brauer)


for name in ("Braid", "Twist", "TermBase", "dagger_monoidality"):
    setattr(Diagram, name, vars(symmetric.Diagram)[name])
Ty.TermBase = Diagram.TermBase


@Diagram.extend
class Permutation(traced.Permutation, Diagram.Box):
    """
    A compact permutation is a symmetric permutation in a compact category.

    Parameters:
        dom (Ty) : The domain, i.e. the wires to permute.
        perm : The permutation as a :class:`finset.Permutation` or a list.
    """
    def rotate(self, left=False):
        dom = self.cod.l if left else self.cod.r
        return type(self)(dom, self.perm.rotate())

    l = property(lambda self: self.rotate(left=True))
    r = property(lambda self: self.rotate(left=False))


@Diagram.factory
class Brauer(Diagram.TemperleyLieb):
    """
    An oriented Brauer diagram, i.e. a morphism of the free compact category
    on no boxes: a matching of the boundary points of a rectangle as for a
    :class:`~discopy.pivotal.TemperleyLieb`, where strands may cross. The
    twist is trivial and a crossing is a swap, so over and under are
    forgotten.

    A closed loop is a scalar, which the free compact category does not
    delete: it is kept as data and never evaluated. As the category is
    symmetric, a loop is only its atomic type, whatever its orientation
    and wherever it is, so the loops are a multiset of atomic types. Two
    Brauer diagrams are equal if and only if their pairs and their loops
    are.

    A :class:`Layer` stores a Brauer diagram as plumbing, beside a
    :class:`Permutation`, and :meth:`~discopy.monoidal.Diagram.foliation`
    fuses runs of permutations, cups, caps, crossings, twists, tangles and
    matchings into one, or into a permutation when it is one.

    Parameters:
        dom : The domain, its points numbered ``0`` to ``len(dom) - 1``.
        cod : The codomain, its points numbered from ``len(dom)`` on.
        pairs : The strands, as pairs of points.
        loops : The atomic type of each loop.

    Example
    -------
    >>> X, Y = map(Ty, "XY")
    >>> crossed = Cup(X, X.r) @ Y >> Cap(X, X.r) @ Y >> X @ Swap(X.r, Y)
    >>> assert crossed.foliation() == Brauer(
    ...     X @ X.r @ Y, X @ Y @ X.r, [(0, 1), (2, 4), (3, 5)])
    >>> assert (Swap(X, Y) >> Swap(Y, X)).foliation() == Id(X @ Y)
    >>> loop = Cap(X.r, X) >> Swap(X.r, X) >> Cup(X, X.r)
    >>> assert loop.foliation() == Brauer(Ty(), Ty(), [], [X])

    A Brauer diagram draws as a permutation, cups, caps and a permutation,
    see :meth:`to_generators`.

    >>> crossed.foliation().draw(
    ...     doctest="docs/_static/compact/brauer.svg", figsize=(3, 3))

    .. image:: /_static/compact/brauer.svg
        :align: center
    """
    planar = False

    def normal_loops(self, loops) -> tuple:
        """
        The atomic type of each loop, sorted.

        Parameters:
            loops : The type of each loop, in either orientation.

        >>> X = Ty("X")
        >>> assert Brauer(X, X, [(0, 1)]).normal_loops([X.r, X]) == (X, X)
        """
        atoms = (label.r if label.z else label for label in loops)
        return tuple(sorted(atoms, key=repr))

    def moved_loops(self, top, bottom) -> tuple:
        """
        The loops, which go nowhere as their position does not matter.

        >>> X = Ty("X")
        >>> loop = Brauer(Ty(), Ty(), [], [X])
        >>> assert loop.moved_loops(None, None) == (X, )
        """
        del top, bottom
        return self.loops

    def composite_loops(self, other, new) -> tuple:
        """
        The loops of both and the new ones, see
        :meth:`~discopy.pivotal.TemperleyLieb.composite_loops`.

        >>> X = Ty("X")
        >>> cap = Brauer(Ty(), X @ X.r, [(0, 1)])
        >>> assert cap.composite_loops(cap.dagger(), [(0, X)]) == (X, )
        """
        return self.loops + other.loops + tuple(label for _, label in new)

    @property
    def labels(self) -> tuple:
        """
        The atomic type of each loop.

        >>> X = Ty("X")
        >>> assert Brauer(Ty(), Ty(), [], [X.r]).labels == (X, )
        """
        return self.loops

    def loops_repr(self, show) -> str:
        """
        The loops as a list, with ``show`` applied to each.

        >>> Brauer(Ty(), Ty(), [], [Ty("X")]).loops_repr(str)
        '[X]'
        """
        return "[" + ", ".join(map(show, self.loops)) + "]"

    def loops_to_tree(self) -> list:
        """
        The loops as a list of trees, see :meth:`to_tree`.

        >>> loop = Brauer(Ty(), Ty(), [], [Ty("X")])
        >>> assert Brauer.loops_from_tree(loop.loops_to_tree()) == [Ty("X")]
        """
        return [label.to_tree() for label in self.loops]

    @classmethod
    def loops_from_tree(cls, tree: list) -> list:
        """
        The loops of :meth:`loops_to_tree`, see its example.

        >>> assert Brauer.loops_from_tree([]) == []
        """
        return list(map(from_tree, tree))

    @classmethod
    def from_layer(cls, layer) -> Brauer | None:
        """
        The Brauer diagram of a layer of types and plumbing, ``None`` when
        it has a generator other than a permutation, a cup, a cap, a
        crossing or a twist.

        Parameters:
            layer : The layer.

        >>> X, Y = map(Ty, "XY")
        >>> assert Brauer.from_layer(Layer(X, Swap(X, Y)))\\
        ...     == Brauer(X @ X @ Y, X @ Y @ X, [(0, 3), (1, 5), (2, 4)])
        """
        result = None
        for value in layer:
            part = cls.from_component(value)
            if part is None:
                return None
            result = part if result is None else result.juxtapose(part)
        return result

    @classmethod
    def from_component(cls, value) -> Brauer | None:
        """
        The Brauer diagram of a type or a box of plumbing, see
        :meth:`from_layer`.

        Parameters:
            value : The type or the box.
        """
        n = len(value if isinstance(value, monoidal.Ty) else value.dom)
        if isinstance(value, (monoidal.Ty, balanced.Twist)):
            dom = value if isinstance(value, monoidal.Ty) else value.dom
            return cls(dom, dom, [(i, n + i) for i in range(n)])
        if isinstance(value, symmetric.Permutation):
            return cls(value.dom, value.cod, [
                (j, n + i) for i, j in enumerate(value.perm)])
        if isinstance(value, balanced.Braid):
            return cls(value.dom, value.cod, [(0, 3), (1, 2)])
        if isinstance(value, (rigid.Cup, rigid.Cap)):
            return cls(value.dom, value.cod, [(0, 1)])
        if isinstance(value, pivotal.TemperleyLieb):
            return cls(value.dom, value.cod, value.pairs, value.labels)
        if not hasattr(value, "to_generators"):
            return None
        generators = value.to_generators()
        result = cls(generators.dom, generators.dom, [
            (i, n + i) for i in range(n)])
        for layer in generators.inside:
            this = cls.from_layer(layer)
            result = None if this is None or result is None\
                else result.compose(this)
        return result

    def to_generators(self) -> Diagram:
        """
        The Brauer diagram as a permutation bringing the two ends of each
        cup together, its cups, its caps and a permutation taking the ends
        of each cap where they go, or one permutation when it has neither.

        >>> X, Y = map(Ty, "XY")
        >>> brauer = Brauer(X @ X.r @ Y, X @ Y @ X.r, [(0, 1), (2, 4), (3, 5)])
        >>> print(brauer.to_generators())
        Cup(X, X.r) @ Y @ Cap(X, X.r) >> Permutation(Y @ X @ X.r, [1, 0, 2])

        A planar one is the cups and caps of a matching, see
        :meth:`~discopy.pivotal.TemperleyLieb.to_generators`.

        >>> print(Brauer(X @ X.r @ Y, Y, [(0, 1), (2, 3)]).to_generators())
        Cup(X, X.r) @ Y
        """
        if self.loops:
            result = type(self)(self.dom, self.cod, self.pairs).to_generators()
            for label in self.loops:
                cod = result.cod
                result = result >> self.Cap(label, label.r) @ cod\
                    >> self.Cup(label, label.r) @ cod
            return result.merge_layers(fuse=False)
        if self.is_planar:
            return super().to_generators().merge_layers(fuse=False)
        n, dom, cod = len(self.dom), self.dom, self.cod
        cups = [pair for pair in self.pairs if pair[1] < n]
        caps = [(i - n, j - n) for i, j in self.pairs if i >= n]
        through = sorted(((j - n, i) for i, j in self.pairs
                          if i < n <= j))
        top = [i for pair in cups for i in pair] + [i for _, i in through]
        bottom = [j for j, _ in through] + [i for pair in caps for i in pair]
        middle = dom[:0].tensor(*(cod[j:j + 1] for j, _ in through))
        result = self.ar.from_permutation(top, dom)
        if cups:
            result = result >> self.id(dom[:0]).tensor(*(
                self.Cup(dom[i:i + 1], dom[j:j + 1])
                for i, j in cups)) @ middle
        if caps:
            result = result >> middle @ self.id(dom[:0]).tensor(*(
                self.Cap(cod[i:i + 1], cod[j:j + 1])
                for i, j in caps))
        inverse = [bottom.index(j) for j in range(len(cod))]
        result = result >> self.ar.from_permutation(inverse, result.cod)
        return result.merge_layers(fuse=False)


@Diagram.extend
class Functor(traced.Functor, ribbon.Functor):
    """
    A compact functor is both a symmetric functor and a ribbon functor.

    Parameters:
        ob_map (Mapping[Ty, Ty]) :
            Map from atomic :class:`Ty` to :code:`cod.ob`.
        ar_map (Mapping[Box, Diagram]) : Map from :class:`Box` to :code:`cod`.
        cod (~discopy.abc.Category) : The codomain of the functor.
    """
    dom = cod = Diagram
    requires = CompactCategory

    def __call__(self, other):
        if isinstance(other, (symmetric.Swap, symmetric.Permutation)):
            return symmetric.Functor.__call__(self, other)
        return ribbon.Functor.__call__(self, other)


Map = combinatorial.Map[Diagram]

Id = Diagram.id

Layer.plumbing = (monoidal.Ty, Permutation, Brauer)
Hypergraph = cospan.hypergraph.Hypergraph[Diagram]
Diagram.yanking = BalancedTracedCategory.yanking.modulo(Diagram.to_hypergraph)


class Twisting[category](rewrite.Step):
    """
    A swap introduced over a cup, or under a cap, and its dagger the swap
    absorbed: the cups and caps of a compact category are symmetric, its twist
    being trivial, a step of the rewrites of the ``category``,
    :class:`Diagram` when not given.

    Parameters:
        x : The type on the left of the swap.
        y : The type on the right of the swap.
        cap : Whether the swap is under a cap, else over a cup.
        is_dagger : Whether the step goes the other way, the swap absorbed
            into the cup or the cap.

    Example
    -------
    >>> X = Ty("X")
    >>> step = Twisting(X, X.r)
    >>> print(step.dom, "|", step.cod)
    Cup(X, X.r) | Swap(X, X.r) >> Cup(X.r, X)
    >>> print(Twisting(X, X.r, cap=True).cod)
    Cap(X, X.r) >> Swap(X, X.r)
    >>> assert Equation(step.dom, step.cod)
    >>> assert step.dagger().dagger() == step
    >>> from discopy import compact
    >>> back = Twisting(X, X.r, cap=True, is_dagger=True)
    >>> assert eval(repr(back)) == back
    >>> assert back.frame(0) == back.dom.to_drawing()
    """
    serialised_attrs = ("x", "y", "*", "cap", "is_dagger")

    @classmethod
    def levels(cls, C) -> tuple[type, ...]:
        """
        The steps of the category, of which a twisting is one.

        >>> assert Twisting.levels(Diagram) == (rewrite.Step[Diagram], )
        """
        return (rewrite.Step[C], )

    @staticmethod
    def category_of(*args, **kwargs) -> type:
        """ Compact diagrams, unless the class is given a category. """
        return Diagram

    def __init__(self, x: Ty, y: Ty, *, cap=False, is_dagger=False):
        self.x, self.y, self.cap = x, y, cap
        C = self.category
        if cap:
            twisted, plain = C.caps(x, y) >> C.swap(x, y), C.caps(y, x)
        else:
            twisted, plain = C.swap(x, y) >> C.cups(y, x), C.cups(x, y)
        rewrite.Step.__init__(
            self, f"Twisting({x}, {y}" + (", cap=True)" if cap else ")"),
            *((twisted, plain) if is_dagger else (plain, twisted)),
            is_dagger=is_dagger)

    def __repr__(self):
        return f"compact.Twisting({self.x!r}, {self.y!r}"\
            + (", cap=True" if self.cap else "")\
            + (", is_dagger=True)" if self.is_dagger else ")")

    def dagger(self) -> Twisting:
        return type(self)(self.x, self.y, cap=self.cap,
                          is_dagger=not self.is_dagger)

    def frame(self, t: float):
        """
        The swap grows out of the cup or the cap, or shrinks into it, see
        :meth:`~discopy.rewrite.Substitution.frame`.

        Parameters:
            t : The fraction of the way, from ``0`` to ``1``.
        """
        return rewrite.Substitution(self.dom, self.cod).frame(t)

    @classmethod
    def at(cls, diagram: Diagram, i: int) -> rewrite.Rewrite:
        """
        The dagger of a twisting, which absorbs the swap at layer ``i`` into
        the cup at layer ``i + 1``, or the swap at ``i + 1`` into the cap at
        layer ``i``, of a diagram with one box in each layer, whiskered by
        the rest.

        Parameters:
            diagram : The diagram to rewrite.
            i : The upper of the two layers.

        Raises:
            AxiomError : When the two layers are not a swap of the two wires
                of the cup or the cap.

        Example
        -------
        >>> X, Y = map(Ty, "XY")
        >>> diagram = Y @ Diagram.swap(X, X.r) >> Y @ Diagram.cups(X.r, X)
        >>> print(Twisting.at(diagram, 0))
        Y @ Twisting(X, X.r)[::-1]
        >>> Twisting.at(diagram >> diagram[::-1], 1)
        Traceback (most recent call last):
        ...
        discopy.utils.AxiomError: Layers 1 and 2 are not a swap and its cup \
or cap.
        """
        factory_ = cls if cls.category is not None else cls[diagram.ar]
        upper, lower = diagram.boxes[i:i + 2] if 0 <= i < len(diagram) - 1\
            else (None, None)
        cap = isinstance(upper, rigid.Cap)
        turn, k = (upper, i) if cap else (lower, i + 1)
        if isinstance(turn, (rigid.Cup, rigid.Cap)) and isinstance(
                lower if cap else upper, symmetric.Permutation):
            offset, wires = diagram.offsets[k], diagram.inside[i].dom
            ends = turn.cod if cap else turn.dom
            x, y = (ends[:1], ends[1:]) if cap else (ends[1:], ends[:1])
            outside = (wires[:offset], (diagram.inside[i + 1].dom if cap
                                        else wires)[offset + 2:])
            try:
                step = factory_(x, y, cap=cap).dagger()
            except AxiomError:
                step = None
            if step is not None and diagram[i:i + 2]\
                    == outside[0] @ step.dom @ outside[1]:
                return step.whisker(left=outside[0], right=outside[1])\
                    .whisker(left=diagram[:i], right=diagram[i + 2:])
        raise AxiomError(messages.NOT_A_TWIST.format(i, i + 1))


@Diagram.extend
class Equation(symmetric.Equation):
    """ The :class:`symmetric.Equation` of compact diagrams. """
    up_to = staticmethod(cat.termwise(Diagram.to_hypergraph))


__getattr__ = deprecated_alias(__name__, {"Ob": "Wire"})


Bubble = Diagram.Box.from_args

export(__name__)
