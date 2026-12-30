# -*- coding: utf-8 -*-

"""
Monads as monoids in the category of Python endofunctors.

A monad is an :class:`~discopy.python.function.EndoFunctor` ``M`` together
with a ``unit`` and a ``mult`` natural :class:`~discopy.cat.Transformation`

.. math::
    \\eta : \\mathrm{Id} \\Rightarrow M
    \\qquad\\qquad
    \\mu : M \\circ M \\Rightarrow M

satisfying the unit and associativity laws of a monoid, i.e. for every type
``X``

.. math::
    \\mu_X \\circ \\eta_{M(X)} = \\mathrm{id}_{M(X)} = \\mu_X \\circ M(\\eta_X)
    \\qquad\\qquad
    \\mu_X \\circ \\mu_{M(X)} = \\mu_X \\circ M(\\mu_X)

A monad may also come with an :attr:`Monad.iterate` operator, i.e. the
extra structure of an `Elgot monad
<https://ncatlab.org/nlab/show/Elgot+monad>`_ needed to trace the Kleisli
category, see :mod:`~discopy.kleisli.additive`.

Summary
-------

.. autosummary::
    :template: class.rst
    :nosignatures:
    :toctree:

    Monad

.. admonition:: Data

    .. autosummary::
        :template: data.rst
        :nosignatures:
        :toctree:

        Maybe
        List
        Powerset
        Subdistribution
        Seed

.. admonition:: Functions

    .. autosummary::
        :template: function.rst
        :nosignatures:
        :toctree:

        make_state
        iterate_maybe
        iterate_powerset
        iterate_subdistribution
        merge
        dist
        state_map
        state_join
        uniform
        canonical
        sample
"""
from __future__ import annotations

import random
from collections.abc import Callable, Iterable, Mapping, Set

from discopy.testable import values
from discopy.cat import Transformation
from discopy.python.function import EndoFunctor, Function, Ty
from discopy.utils import (
    assert_isinstance, assert_iscomposable, factory_name, identity, unbiased)


class Monad(EndoFunctor):
    """
    A monad is a monoid in the category of Python endofunctors, i.e. an
    :class:`EndoFunctor` together with a ``unit`` and a ``mult`` natural
    transformation satisfying the laws of a monoid.

    Parameters:
        name : The name of the monad, used e.g. by :class:`Channel[M]
            <discopy.kleisli.channel.Channel>` to name the Kleisli category.
        ob_map : Mapping from a type ``X`` to the type ``M(X)``.
        lift : Mapping from a function ``f : X -> Y`` to ``M(f) : M(X)
            -> M(Y)``, i.e. the functorial action on functions.
        unit_map : Mapping from a type ``X`` to the function ``eta_X : X
            -> M(X)``.
        mult_map : Mapping from a type ``X`` to the function
            ``mu_X : M(M(X)) -> M(X)``.
        iterate : The optional iteration operator, see :attr:`iterate`.
        generate : Mapping from a tuple of outcomes to a Hypothesis
            strategy for the monadic values over them.
        observe : Mapping from a monadic value to what two of them are
            compared by, the value itself by default.

    Example
    -------
    The left and right unit laws hold for the :attr:`Maybe` monad on the
    type ``int``:

    >>> unit, mult = Maybe.unit, Maybe.mult
    >>> Mx = Maybe(int)
    >>> assert mult(int)(unit(Mx)(5)) == 5 == mult(int)(Maybe(unit(int))(5))

    The associativity law holds for the :attr:`Powerset` monad on ``int``:

    >>> mx = frozenset({frozenset({1, 2}), frozenset({3})})
    >>> lhs = Powerset.mult(int)(Powerset.mult(Powerset(int))(
    ...     frozenset({mx})))
    >>> rhs = Powerset.mult(int)(Powerset(Powerset.mult(int))(
    ...     frozenset({mx})))
    >>> assert lhs == rhs == frozenset({1, 2, 3})
    """
    iterate: Callable | None = None
    """
    The iteration operator, i.e. the extra structure of an `Elgot monad
    <https://ncatlab.org/nlab/show/Elgot+monad>`_, or ``None`` when the
    monad does not come with one.

    It takes a loop body ``step : Z -> M(Z)`` together with a predicate
    ``exits`` telling whether an outcome has left the loop, and returns the
    function sending a monadic value to the one where every looping outcome
    has been fed back into ``step`` until it exits. Writing ``Z = Y + U``
    with ``exits`` the characteristic function of ``Y``, this is the
    iteration operator

    .. math::
        (-)^\\dagger : (U \\to M(Y + U)) \\to (U \\to M(Y))

    which does not follow from ``(functor, unit, mult)``: a monadic value
    holds both exiting and looping outcomes at once and the monoid
    structure alone cannot tell them apart. This is what makes
    :meth:`~discopy.kleisli.additive.Channel.trace` defined exactly for the
    monads that supply one, see :func:`iterate_maybe`,
    :func:`iterate_powerset` and :func:`iterate_subdistribution`.

    See Adámek, Milius & Velebil, `Elgot theories: a new perspective of the
    equational properties of iteration <https://arxiv.org/abs/1006.0918>`_
    (2010).
    """

    # pylint: disable-next=too-many-arguments,too-many-positional-arguments
    def __init__(  # a monad is a name and five maps
            self, name: str, ob_map: Callable, lift: Callable,
            unit_map: Callable, mult_map: Callable,
            iterate: Callable | None = None,
            generate: Callable | None = None,
            observe: Callable = lambda value: value):
        def unwrap(X):
            return Ty.cast(X).inside[0]

        def mapped(X):
            return Ty(ob_map(unwrap(X)))
        super().__init__(mapped, lift)
        self.__name__ = self.name = name
        self.unit = Transformation(
            lambda X: unit_map(unwrap(X)), EndoFunctor.id(), self)
        self.mult = Transformation(
            lambda X: mult_map(unwrap(X)), self.then(self), self)
        self.iterate, self.observe = iterate, observe
        self.generate = generate

    @unbiased
    def then(self, other: EndoFunctor) -> EndoFunctor:
        """
        The composition of the monad's underlying endofunctor with another,
        i.e. plain functor composition: the composite is not itself
        required to be a monad, so it is an :class:`EndoFunctor` rather
        than a :class:`Monad`, except with the identity, which is dropped.

        Parameters:
            other : The other endofunctor to compose with.
        """
        assert_isinstance(other, EndoFunctor)
        assert_iscomposable(self, other)
        if other.ob_map.mapping is other.ar_map.mapping is identity\
                and other == other.id(other.dom):
            return self
        return EndoFunctor(
            self.ob_map.then(other), self.ar_map.then(other),
            dom=self.dom, cod=other.cod)

    def __eq__(self, other):
        return isinstance(other, Monad) and self.name == other.name

    def __hash__(self):
        return hash(self.name)

    def __repr__(self):
        return f"Monad({self.name!r})"

    def __str__(self):
        return self.name


def iterate_maybe(step: Callable, exits: Callable) -> Callable:
    """
    The iteration operator of the :attr:`Maybe` monad, i.e. a ``while``
    loop: there is at most one outcome, so it either exits, fails or
    diverges.

    Parameters:
        step : The loop body, from an outcome to a maybe-outcome.
        exits : The predicate telling whether an outcome has left the loop.

    Example
    -------
    >>> step, exits = lambda x: x + 1, lambda x: x >= 3
    >>> assert iterate_maybe(step, exits)(0) == 3
    >>> assert iterate_maybe(step, exits)(4) == 4
    >>> assert iterate_maybe(lambda x: None, exits)(0) is None
    """
    def inside(m):
        while m is not None and not exits(m):
            m = step(m)
        return m
    return inside


def iterate_powerset[T](
        step: Callable[[T], frozenset[T]], exits: Callable[[T], bool]
        ) -> Callable[[frozenset[T]], frozenset[T]]:
    """
    The iteration operator of the :attr:`Powerset` monad, i.e. the set of
    outcomes reachable in finitely many steps, computed breadth-first.

    An outcome that has already been stepped is never stepped again, so a
    loop that cycles back to a state it has visited contributes nothing
    rather than diverging, i.e. this is the least fixed point.

    Parameters:
        step : The loop body, from an outcome to a set of outcomes.
        exits : The predicate telling whether an outcome has left the loop.

    Example
    -------
    A walk on the integers that exits as soon as it is out of ``range(3)``:

    >>> step = lambda x: frozenset({x - 1, x + 1})
    >>> exits = lambda x: x not in range(3)
    >>> assert iterate_powerset(step, exits)(
    ...     frozenset({1})) == frozenset({-1, 3})

    A cycle never exits, so it contributes nothing:

    >>> assert iterate_powerset(lambda x: frozenset({1 - x}), exits)(
    ...     frozenset({0})) == frozenset()
    """
    def inside(m):
        done = frozenset(x for x in m if exits(x))
        pending = seen = frozenset(m) - done
        while pending:
            outcomes = frozenset().union(*map(step, pending))
            done |= frozenset(x for x in outcomes if exits(x))
            pending = frozenset(
                x for x in outcomes if not exits(x)) - seen
            seen |= pending
        return done
    return inside


def generate_maybe(outcomes: tuple):
    """
    The values of the :attr:`Maybe` monad over some ``outcomes``: one of
    them or ``None``.

    Parameters:
        outcomes : The outcomes to draw from.
    """
    from hypothesis import strategies as st
    return st.none() | st.sampled_from(outcomes) if outcomes else st.none()


def generate_powerset(outcomes: tuple):
    """
    The values of the :attr:`Powerset` monad over some ``outcomes``: a set
    of at most three of them.

    Parameters:
        outcomes : The outcomes to draw from.
    """
    from hypothesis import strategies as st
    return st.frozensets(st.sampled_from(outcomes), max_size=3) if outcomes\
        else st.just(frozenset())


Maybe = Monad(
    "Maybe",
    ob_map=lambda X: X | None,
    lift=lambda f: Function(
        lambda x: None if x is None else f(x),
        f.dom.inside[0] | None, f.cod.inside[0] | None),
    unit_map=lambda X: Function(lambda x: x, X, X | None),
    mult_map=lambda X: Function(lambda x: x, (X | None) | None, X | None),
    iterate=iterate_maybe,
    generate=generate_maybe)
"""
The maybe monad, sending a type ``X`` to ``X | None``.

Its unit and multiplication are both the identity, since Python's native
optional type does not distinguish ``None`` from a doubly-wrapped ``None``.
Channels over this monad reserve ``None`` for failure. Passing it as an
ordinary input on any wire raises ``TypeError``, even on an ``object`` wire.
``False`` and ``()`` are ordinary values.
"""


def generate_list(outcomes: tuple):
    """
    The values of the :attr:`List` monad over some ``outcomes``: a list of at
    most three of them.

    Parameters:
        outcomes : The outcomes to draw from.
    """
    from hypothesis import strategies as st
    return st.lists(st.sampled_from(outcomes), max_size=3) if outcomes\
        else st.just([])


List = Monad(
    "List",
    ob_map=lambda X: list[X],
    lift=lambda f: Function(
        lambda xs: list(map(f, xs)),
        list[f.dom.inside[0]], list[f.cod.inside[0]]),
    unit_map=lambda X: Function(lambda x: [x], X, list[X]),
    mult_map=lambda X: Function(
        lambda xss: [x for xs in xss for x in xs], list[list[X]], list[X]),
    generate=generate_list)
"""
The list monad, sending a type ``X`` to ``list[X]``, i.e. the free monoid
monad: its unit takes a singleton and its multiplication concatenates.

Its algebras are the monoids, the structure sending a list to its product,
e.g. the sum of a list of arrows, see :meth:`~discopy.cat.Arrow.algebra`. It
is not commutative and comes with no :attr:`Monad.iterate`.

>>> assert List.mult(int)([[1, 2], [], [3]]) == [1, 2, 3]
>>> assert List(Function(lambda x: x + 1, int, int))([1, 2]) == [2, 3]
"""

Powerset = Monad(
    "Powerset",
    ob_map=lambda X: frozenset[X],
    lift=lambda f: Function(
        lambda xs: frozenset(map(f, xs)),
        frozenset[f.dom.inside[0]], frozenset[f.cod.inside[0]]),
    unit_map=lambda X: Function(
        lambda x: frozenset({x}), X, frozenset[X]),
    mult_map=lambda X: Function(
        lambda xss: frozenset().union(*xss),
        frozenset[frozenset[X]], frozenset[X]),
    iterate=iterate_powerset,
    generate=generate_powerset)
"""
The powerset monad, sending a type ``X`` to ``frozenset[X]``.

Its unit takes a singleton and its multiplication takes a union.
"""


def merge(pairs: Iterable) -> frozenset:
    """
    Sum the weights of duplicate outcomes in an iterator of pairs, used to
    build the :attr:`Subdistribution` monad's functor and multiplication.

    Parameters:
        pairs : An iterator of pairs of an outcome and its weight.
    """
    weights = {}
    for outcome, weight in pairs:
        weights[outcome] = weights.get(outcome, 0.) + weight
    return frozenset(weights.items())


def dist(X: type) -> type:
    """
    The representation type for subdistributions over ``X``, i.e. finite
    sets of pairs of an outcome in ``X`` and a weight.

    Parameters:
        X : The type of outcomes.

    Note
    ----
    This stays a plain function rather than a PEP 695 ``type Dist[X] = ...``
    alias: subscripting such an alias does not eagerly resolve to a
    ``frozenset`` origin, so :func:`~discopy.utils.get_origin` cannot see
    through it and the ``isinstance`` checks in :class:`~discopy.python
    .function.Function.__call__` break on every subdistribution channel.
    """
    return frozenset[tuple[X, float]]  # ty: ignore[invalid-type-form]


def iterate_subdistribution[T](
        step: Callable[[T], frozenset[tuple[T, float]]],
        exits: Callable[[T], bool], tolerance: float = 1e-12
        ) -> Callable[
            [frozenset[tuple[T, float]]], frozenset[tuple[T, float]]]:
    """
    The iteration operator of the :attr:`Subdistribution` monad, i.e. the
    execution formula: push the mass that is still looping through ``step``
    and accumulate the mass that exits, until what is left is below
    ``tolerance``.

    The looping mass goes to zero, and the iteration stops, exactly when
    the loop halts almost surely or loses its mass: this is what it means
    for the monad to be sub-additive, and the result is then within
    ``tolerance`` of the limit. A loop that goes around forever with
    positive probability keeps its mass and the iteration does not
    terminate, just like the ``while`` loop it generalises.

    Parameters:
        step : The loop body, from an outcome to a subdistribution.
        exits : The predicate telling whether an outcome has left the loop.
        tolerance : The mass below which the iteration stops.

    Example
    -------
    A fair coin flipped until it comes up heads, giving up after two flips:

    >>> flip = lambda x: frozenset({
    ...     (("heads", x[1]), .5), (("tails", x[1] + 1), .5)})
    >>> exits = lambda x: x[0] == "heads" or x[1] > 1
    >>> assert iterate_subdistribution(flip, exits)(
    ...     frozenset({(("tails", 0), 1.)})) == frozenset({
    ...         (("heads", 0), .5), (("heads", 1), .25), (("tails", 2), .25)})

    A loop that never exits keeps none of the mass it loses:

    >>> assert iterate_subdistribution(
    ...     lambda x: frozenset({(x + 1, .5)}), lambda x: False)(
    ...         frozenset({(0, 1.)})) == frozenset()
    """
    def inside(m):
        done = merge((x, p) for x, p in m if exits(x))
        pending = frozenset((x, p) for x, p in m if not exits(x))
        while sum(p for _, p in pending) > tolerance:
            outcomes = merge(
                (y, p * q) for x, p in pending for y, q in step(x))
            done = merge(tuple(done) + tuple(
                (y, q) for y, q in outcomes if exits(y)))
            pending = frozenset(
                (y, q) for y, q in outcomes if not exits(y))
        return done
    return inside


def generate_subdistribution(outcomes: tuple):
    """
    The values of the :attr:`Subdistribution` monad over some ``outcomes``:
    at most three of them, with a mass of at most ``.9``, so that a loop
    loses mass at every step and its trace terminates.

    Parameters:
        outcomes : The outcomes to draw from.
    """
    from hypothesis import strategies as st
    weights = st.dictionaries(
        st.sampled_from(outcomes), st.floats(.1, 1.), max_size=3)\
        if outcomes else st.just({})
    return weights.map(lambda ws: frozenset(
        (x, .9 * p / max(1., sum(ws.values()))) for x, p in ws.items()))


def observe_subdistribution(d: frozenset) -> frozenset:
    """
    A subdistribution up to the rounding of its weights, as the order in
    which they are multiplied and summed moves their last digits.

    Parameters:
        d : The subdistribution to observe.
    """
    return frozenset((x, round(p, 6)) for x, p in d if round(p, 6))


Subdistribution = Monad(
    "Subdistribution",
    ob_map=dist,
    lift=lambda f: Function(
        lambda d: merge((f(x), p) for x, p in d),
        dist(f.dom.inside[0]), dist(f.cod.inside[0])),
    unit_map=lambda X: Function(
        lambda x: frozenset({(x, 1.)}), X, dist(X)),
    mult_map=lambda X: Function(
        lambda dd: merge(
            (x, p_out * p_in) for d, p_out in dd for x, p_in in d),
        dist(dist(X)), dist(X)),
    iterate=iterate_subdistribution,
    generate=generate_subdistribution,
    observe=observe_subdistribution)
"""
The subdistribution monad, sending a type ``X`` to finite subprobability
distributions over ``X``: the unit is the Dirac distribution and the
multiplication averages a distribution over distributions, allowing some
probability mass to be lost, e.g. to represent failure or divergence.
"""


def state_map(f: Callable, m: Callable) -> Callable:
    """
    The functorial action of a state monad, i.e. apply ``f`` to the value
    returned by the computation ``m`` and thread the state through.

    Parameters:
        f : The function to apply to the value.
        m : The computation from a state to a value and the next state.
    """
    def inside(state):
        value, next_state = m(state)
        return f(value), next_state
    return inside


def state_join(mm: Callable) -> Callable:
    """
    The multiplication of a state monad, i.e. run the outer computation
    ``mm`` then the inner one it returns on the state it left.

    Parameters:
        mm : The computation returning a computation.
    """
    def inside(state):
        m, next_state = mm(state)
        return m(next_state)
    return inside


def make_state(S: type) -> Monad:
    """
    The state monad for a type ``S`` of states, sending a type ``X`` to the
    type ``S -> (X, S)`` of computations reading a state and returning a
    value together with the next state. Two computations are compared by
    what they do on the states :func:`~discopy.testable.values` samples.

    Parameters:
        S : The type of states.

    Note
    ----
    The state monad is not commutative: two channels tensored in its Kleisli
    category run their effects in a given order, so the two biased tensors
    differ, see :mod:`~discopy.kleisli.multiplicative`. It comes with no
    :attr:`Monad.iterate`, so tracing one of its channels raises rather
    than guessing at the semantics, see
    :meth:`~discopy.kleisli.additive.Channel.trace`.

    Example
    -------
    >>> State = make_state(int)
    >>> assert State(str) == Ty(Callable[[int], tuple[str, int]])

    The unit leaves the state untouched and the multiplication runs the
    outer computation before the inner one:

    >>> tick = lambda x: lambda s: (x, s + 1)
    >>> assert State.unit(str)("egg")(0) == ("egg", 0)
    >>> assert State.mult(str)(lambda s: (tick("egg"), s + 1))(0) == ("egg", 2)
    """
    def ob_map(X):
        return Callable[[S], tuple[X, S]]  # ty: ignore[invalid-type-form]

    def generate(outcomes):
        from hypothesis import strategies as st
        if not outcomes:
            return st.nothing()
        return st.fixed_dictionaries({
            state: st.tuples(
                st.sampled_from(outcomes), st.sampled_from(values(S)))
            for state in values(S)}).map(lambda table: table.__getitem__)
    return Monad(
        f"State[{factory_name(S)}]",
        ob_map=ob_map,
        lift=lambda f: Function(
            lambda m: state_map(f, m),
            ob_map(f.dom.inside[0]), ob_map(f.cod.inside[0])),
        unit_map=lambda X: Function(
            lambda x: lambda state: (x, state), X, ob_map(X)),
        mult_map=lambda X: Function(
            state_join, ob_map(ob_map(X)), ob_map(X)),
        generate=generate,
        observe=lambda m: tuple(m(state) for state in values(S)))


Seed = make_state(int)
"""
The state monad on integer seeds, i.e. the monad of seeded randomness.

A random computation is the pure function sending a seed to a sample and the
seed for the next sample, see :func:`uniform` and :func:`sample`.
"""


def uniform(seed: int) -> tuple[float, int]:
    """
    A sample from the uniform distribution on the unit interval together
    with the seed for the next sample, i.e. a computation in the
    :attr:`Seed` monad.

    Parameters:
        seed : The seed for this sample.

    Example
    -------
    >>> assert uniform(420) == uniform(420) != uniform(1337)
    >>> assert 0 <= uniform(420)[0] < 1
    """
    generator = random.Random(seed)
    return generator.random(), generator.getrandbits(64)


def canonical(x: object) -> str:
    """
    A representation of ``x`` that does not depend on hashing, as long as
    the :func:`repr` of every value in it that is not a tuple, a set or a
    mapping does not: the elements of a set and the items of a mapping are
    sorted by their own canonical representation, the elements of a tuple
    are kept in order, a named tuple being read as a plain tuple, and every
    other value is represented by its :func:`repr`.

    Parameters:
        x : The value to represent.

    Example
    -------
    >>> canonical(frozenset({"z", "a"}))
    "frozenset({'a', 'z'})"
    >>> canonical((frozenset({2, 1}), {"y": 0, "x": 1}))
    "(frozenset({1, 2}), dict({'x': 1, 'y': 0}))"
    >>> assert canonical(("egg", )) == repr(("egg", ))

    A value of any other type is its :func:`repr`, sets inside it included,
    e.g. a :class:`~discopy.kleisli.multiplicative.Row`:

    >>> from discopy.kleisli.multiplicative import Row
    >>> row = Row(frozenset({"m"}))
    >>> assert canonical(row) == repr(row)
    """
    if isinstance(x, tuple):
        comma = "," if len(x) == 1 else ""
        return f"({', '.join(map(canonical, x))}{comma})"
    if isinstance(x, Mapping):
        inside = (f"{canonical(k)}: {canonical(v)}" for k, v in x.items())
    elif isinstance(x, Set):
        inside = map(canonical, x)
    else:
        return repr(x)
    return f"{type(x).__name__}({{{', '.join(sorted(inside))}}})"


def sample(d: frozenset) -> Callable:
    """
    Draw an outcome from a subdistribution ``d`` by `inverse transform
    sampling <https://en.wikipedia.org/wiki/Inverse_transform_sampling>`_,
    i.e. a computation in the :attr:`Seed` monad.

    The outcomes are ordered by their :func:`canonical` representation,
    which sorts the elements of sets first, so that the sample depends on
    the seed only, never on the iteration order of a :class:`frozenset`
    nor on ``PYTHONHASHSEED``. This holds as long as every value in an
    outcome that is not a tuple, a set or a mapping has a :func:`repr` that
    tells unequal values apart and does not depend on hashing, unlike a
    :class:`~discopy.kleisli.multiplicative.Row` holding a set of several
    strings: unequal outcomes with one canonical representation are drawn in
    the order the subdistribution iterates over them. The missing mass of a
    subdistribution is drawn as ``None``, i.e. sampling lands in
    :attr:`Maybe` composed with :attr:`Seed`.

    Parameters:
        d : The subdistribution to sample from, i.e. a finite set of pairs
            of an outcome and its weight.

    Example
    -------
    >>> coin = frozenset({("heads", .5), ("tails", .5)})
    >>> assert sample(coin)(420)[0] in ("heads", "tails")
    >>> assert sample(frozenset({("heads", .5)}))(420)[0] in ("heads", None)
    """
    outcomes = sorted(d, key=lambda pair: canonical(pair[0]))

    def inside(seed):
        draw, next_seed = uniform(seed)
        for outcome, weight in outcomes:
            draw -= weight
            if draw < 0:
                return outcome, next_seed
        return None, next_seed
    return inside
