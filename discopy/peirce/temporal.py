# pylint: disable=too-many-lines  # the brief #1135, its laws as methods
"""
Temporal graphs: the gamma graphs of :mod:`~discopy.peirce.gamma` read over
time rather than over worlds, with the bubble :class:`Next`, a cut that
commutes with negation. ``Next(d)`` holds at a time point when ``d`` holds at
the next one.

A :class:`Model` is a lasso, an ultimately periodic stream of truth values:
a prefix of time points then a cycle, the successor of the last time point
the first of the cycle, so that laws are decided on finite data. Its
:meth:`Diagram.to_beta` threads a line of identity for the current time
point, the wire ``T``, through every box, and sends ``Next(d)`` to the beta
diagram ``~(Next @ x >> ~d)``, the box ``Next`` from ``T`` to ``T`` the
successor, see :func:`lasso`. As the successor is a function, ``Next`` is
both ``Necessary`` and ``Possible`` over it: it commutes with the cut and
distributes over ``&`` and ``|``, each a law of :class:`Model`.

The loops :class:`Least` and :class:`Greatest` are coloured traces: a
:class:`Line` starts at their border and ends wherever the loop stands for
itself inside, a variable with no name, and they are the least (μ) and
greatest (ν) fixed points of their body, read by iteration on a lasso. A
loop is built from a function of its variable. Strong and weak until are the
two loops of one body, which differ when ``p`` holds forever and ``q`` never
does:

>>> p, q = Box("p", Ty(), Ty()), Box("q", Ty(), Ty())
>>> M = Model(ob={"T": 3}, ar={
...     "p": [1, 1, 1], "q": [0, 0, 0], "Next": lasso(1, 2)})
>>> for loop in (Least, Greatest):
...     until = loop(lambda Z: q | (p & Next(Z)))
...     print(M(until).array.astype(int).tolist())
[0, 0, 0]
[1, 1, 1]

Their laws, unfolding, rolling, the diagonal identity and μ ≤ ν, are those
of the iteration operators of Bloom and Ésik, stated on :class:`Model`.

:func:`Forever`, :func:`Eventually`, :func:`Until` and :func:`WeakUntil`
are loops, not cuts of their own: ``Until(p, q)`` is ``Least(lambda Z: q |
(p & Next(Z)))``, its two arguments two regions of one loop. Each agrees with
its beta formula over the order of the time points, see :func:`standard`,
and one colour of loop is enough with cuts, ``Greatest(d)`` meaning
``~Least(~d[~Z / Z])``, see :meth:`Loop.dual`:

>>> print(Forever(p).dual())
~(Least(lambda Z: ~(p >> Next(~Z))))

A loop is drawn in its colour, red for :class:`Least` and blue for
:class:`Greatest`, its border and its line, which ends at a dot:

>>> from discopy.monoidal import Equation
>>> least, greatest = (loop(lambda Z: q | (p & Next(Z)))
...                    for loop in (Least, Greatest))
>>> Equation(least, greatest, symbol="≤").draw(
...     figsize=(7, 6), doctest="docs/_static/peirce/temporal/loops.svg")

.. image:: /_static/peirce/temporal/loops.svg
    :align: center

Unfolding ``p U q`` puts the loop, with its line, one :class:`Next`
deeper each time:

>>> frames = [Until(p, q).unfold(times) for times in range(3)]
>>> _ = frames[0].to_gif(*frames[1:], timestep=1500, figsize=(5, 9),
...     doctest="docs/_static/peirce/temporal/until-unfolding.gif")

.. image:: /_static/peirce/temporal/until-unfolding.gif
    :align: center

Summary
-------

.. autosummary::
    :template: class.rst
    :nosignatures:
    :toctree:

    Diagram
    Box
    Next
    Line
    Variable
    Occurrence
    Loop
    Least
    Greatest
    Necessary
    Possible
    Model
    Branching

.. autosummary::
    :template: function.rst
    :nosignatures:
    :toctree:

    lasso
    occurrences
    substitute
    bind
    bound
    follow
    free
    drop
    boundary_of
    advance
    box_names
    lambda_form
    Forever
    Eventually
    Until
    WeakUntil
    SomeNext
    standard
    closure

Example
-------
It rains at the second time point and every other one after it, a prefix of
one time point then a cycle of two. It will rain next at the first time point
and every other one after it:

>>> rain = Box("rain", Ty(), Ty())
>>> M = Model(ob={"T": 3}, ar={"rain": [0, 1, 0], "Next": lasso(1, 2)})
>>> for d in (rain, Next(rain), Next(Next(rain)), ~Next(rain)):
...     print(M(d).array.astype(int).tolist())
[0, 1, 0]
[1, 0, 1]
[0, 1, 0]
[0, 1, 0]
>>> print(Next(rain).to_beta())
~(Next >> ~rain)
"""

from __future__ import annotations

from collections.abc import Callable
from contextvars import ContextVar
from itertools import count
from typing import Self

import numpy
from matplotlib.colors import to_hex

from discopy import hypergraph, symmetric
from discopy.peirce import alpha, beta, gamma
# pylint: disable-next=unused-import  # the region a string names
from discopy.peirce.alpha import black, white  # noqa: F401
from discopy.tensor import Tensor
from discopy.testable import Equation, Inequation, axiom, factories
from discopy.utils import AxiomError, category, classproperty, export

TIME = "T"
""" The name of the wire of the time points in the beta diagram of a
temporal one, see :meth:`Diagram.to_beta`. """


@category
class Diagram(gamma.Diagram):
    """
    A temporal diagram is a gamma diagram read over time points, with the
    bubble :class:`Next`.

    >>> p = Box("p", Ty(), Ty())
    >>> assert Next(p).negative() == Next(p.negative())
    """
    @classmethod
    def generator_strategy(cls, *, dom=None, cod=None, **params):
        """
        Generate the boxes of a region, their cuts and their :class:`Next`,
        nested at most twice.

        >>> from hypothesis import find
        >>> bubble = find(Assertion.generator_strategy(),
        ...               lambda f: isinstance(f.boxes[0], Next))
        >>> assert bubble.colour == bubble.boxes[0].arg.colour
        """
        from hypothesis import strategies as st
        return st.recursive(
            super(gamma.Diagram, cls).generator_strategy(
                dom=dom, cod=cod, **params),
            lambda inner: st.builds(Next, inner), max_leaves=2)

    def to_beta(self: alpha.Diagram, world: str = TIME,
                **params) -> beta.Diagram:
        """
        The standard translation of a diagram into beta, as that of
        :meth:`gamma.Diagram.to_beta <discopy.peirce.gamma.Diagram.to_beta>`
        with the wire ``T`` of the time points for that of the worlds, the
        ``params`` passed to the translation of each bubble.

        >>> x = Ty("x")
        >>> print((Box("R", x, x) >> Next(Box("S", x, x))).to_beta())
        Spider(1, 2, T) @ x >> T @ R >> ~(Next @ x >> ~S)
        """
        return gamma.Diagram.to_beta(self, world, **params)


@Diagram.extend
class Box(gamma.Diagram.Box, Diagram):
    """
    A temporal box is a relation symbol, whose relation depends on the time
    point.

    >>> x = Ty("x")
    >>> assert Box("R", x, x).to_beta().dom == beta.Ty(TIME, "x")
    """


@category
class Assertion(gamma.Assertion, Diagram):
    """
    The sheet of assertion of temporal graphs, see :class:`gamma.Assertion
    <discopy.peirce.gamma.Assertion>`.

    >>> assert Next(Box("p", Ty(), Ty())).region is Assertion
    """
    @category
    class Ty(Diagram.ob):
        """
        The types of the sheet of assertion, their wires white.

        >>> assert Assertion.Ty("x").inside[0].dom == white
        """
        colour = white
        Nat = Diagram.ob.Nat  # pylint: disable=no-member  # @category sets it

    ob = Ty


@category
class Denial(gamma.Denial, Diagram):
    """
    The region inside an odd number of cuts of temporal graphs, see
    :class:`gamma.Denial <discopy.peirce.gamma.Denial>`.

    >>> p = Box("p", Ty(), Ty())
    >>> assert Next(p).negative() == Denial.Next(p.negative())
    """
    @category
    class Ty(Diagram.ob):
        """
        The types of the region inside an odd number of cuts, their wires
        black.

        >>> assert Denial.Ty("x").inside[0].dom == black
        """
        colour, region = black, alpha.BlackRegion

    ob = Ty


Diagram.Assertion, Diagram.Denial = Assertion, Denial
Assertion.Ty.opposite, Denial.Ty.opposite = Denial.Ty, Assertion.Ty


@Diagram.factory
# pylint: disable-next=too-few-public-methods  # a bubble, as gamma's
class Next(Diagram.Modality):
    """
    Next, a bubble of no agent: ``Next(d)`` holds at a time point when ``d``
    holds at the next one, the box ``Next`` from ``T`` to ``T`` the
    successor, see :func:`lasso`.

    >>> p = Box("p", Ty(), Ty())
    >>> M = Model(ob={"T": 2}, ar={"p": [0, 1], "Next": lasso(0, 2)})
    >>> M(Next(p)).array.astype(int).tolist()
    [1, 0]
    """
    mode, agents = "Next", 0


Necessary, Possible = Diagram.Necessary, Diagram.Possible


class Line(beta.Wire):
    """
    The wire of the variable of a loop, which lives only inside it: it starts
    at the border of the loop and ends at each :class:`Occurrence` of the
    variable, branching as a line of identity does, and the border closes it
    as a trace closes its feedback. It is named after its loop, whose colour
    it is drawn in.

    >>> assert Line("Least").bubble_colour == "red"
    """
    skip_label = True

    @property
    def bubble_colour(self) -> str:
        """ The colour of its loop, see :class:`Least` and :class:`Greatest`.
        """
        return {loop.mode: loop.bubble_colour for loop in (Least, Greatest)}\
            .get(self.name, "black")


@Diagram.factory
class Variable(Box):
    """
    The variable of a loop while its body is built, the argument of the
    function a :class:`Loop` is given: a box of the boundary of the body, at
    the ``nesting`` of its loop, which the loop replaces by an
    :class:`Occurrence` at the end of its :class:`Line`, so that the loop
    keeps no name.

    >>> p = Box("p", Ty(), Ty())
    >>> body = Least(lambda Z: p | Next(Z)).arg
    >>> assert not any(isinstance(box, Variable) for box in body.boxes)
    """
    serialised_attrs = classproperty(
        lambda cls: cls.ar.Box.serialised_attrs + ("nesting", ))

    def __new__(cls, name=None, dom=None, *args, **params):
        """ The variable of the region of its domain, as a :class:`Loop`
        is of its body, or of ``cls`` with a domain of neither region or none,
        as :mod:`pickle` builds it.

        >>> assert Variable("Z", Denial.Ty(), Denial.Ty()).region is Denial
        """
        del name, args, params
        region = next((getattr(region, cls.__name__) for region in (
            Assertion, Denial) if isinstance(dom, region.Ty)), cls)
        return object.__new__(region if issubclass(region, cls) else cls)

    def __init__(self, name: str, dom, cod, nesting: int = 0, **params):
        self.nesting = nesting
        super().__init__(name, dom, cod, **params)


@Diagram.factory
class Occurrence(Box):
    """
    An occurrence of the variable of a loop, the end of its :class:`Line`:
    from the line and the boundary of the body of the loop to its codomain,
    the loop itself, drawn as a dot in the colour of the line.

    >>> p = Box("p", Ty(), Ty())
    >>> occurrence, = occurrences(Least(lambda Z: p | Next(Z)).arg)
    >>> print(occurrence[2].dom)
    Least
    """
    draw_as_spider, drawing_name = True, ""

    @property
    def color(self) -> str:
        """
        The colour its line is stroked in, as a hexcode, so that the dot is
        not the paler shade a box of that name is filled with.

        >>> occurrence, = occurrences(Least(lambda Z: Next(Z)).arg)
        >>> occurrence[2].color
        '#ff0000'
        """
        return to_hex(self.dom.inside[0].bubble_colour)


NESTING = ContextVar("NESTING", default=0)
""" The number of loops whose body is being built, the ``nesting`` of the
:class:`Variable` of the next. """


class Loop(Diagram.Modality):
    """
    A loop is a bubble around a body with a :class:`Line` of its own, which
    starts at its border and ends at each :class:`Occurrence` of the loop
    itself inside: ``Least(lambda Z: d)`` is the least fixed point ``μZ. d``
    and ``Greatest(lambda Z: d)`` the greatest ``νZ. d``. The function is
    called once, on a :class:`Variable` of the boundary ``dom`` to ``cod``,
    the unit by default, and the loop keeps the diagram it returns with a
    line from its border to each place the variable was, so that it binds
    no name and captures no box. The bubble is a coloured trace, an
    iteration operator in the sense of Bloom and Ésik.

    The line passes through a :class:`Next` on its way to each occurrence,
    it is guarded, and crosses an even number of cuts and no telling, it is
    positive, so that the body is monotone in the loop and the fixed points
    exist. A model reads a loop by fixed-point iteration, from the empty
    relation for :class:`Least` and from the full one for :class:`Greatest`,
    see :meth:`Model.fixed_point`.

    Parameters:
        arg : A function from the variable to the body, or the body with its
            line as its first wire.
        dom : The domain of the variable, of the body and of the loop.
        cod : The codomain, ``dom`` by default.

    >>> p, q = Box("p", Ty(), Ty()), Box("q", Ty(), Ty())
    >>> print(Least(lambda Z: q | (p & Next(Z))))
    Least(lambda Z: ~(~q >> ~(p >> Next(Z))))
    >>> Least(lambda Z: p | Z)
    Traceback (most recent call last):
    ...
    discopy.utils.AxiomError: The line of a loop passes through a Next, \
got Least(lambda Z: ~(~p >> ~Z)).
    >>> Least(lambda Z: ~Next(Z))
    Traceback (most recent call last):
    ...
    discopy.utils.AxiomError: The line of a loop crosses an even number of \
cuts, got Least(lambda Z: ~Next(Z)).
    >>> Least(lambda Z: Assertion.Tell(Next(Z), agent=Ty()))
    Traceback (most recent call last):
    ...
    discopy.utils.AxiomError: The line of a loop enters no bubble its body \
is not monotone in, got Tell(Next(Least), agent=Assertion.Ty.id(white)).
    """
    agents = 0
    serialised_attrs = classproperty(lambda cls: ("arg", ) + tuple(
        attr for attr in cls.ar.Box.serialised_attrs
        if attr not in ("name", "*", "args", "method")))

    def __new__(cls, arg=None, *args, **params):
        """ The loop of the region of its body, as a modality, see
        :meth:`gamma.Modality.__new__ <discopy.peirce.gamma.Modality>`: when
        ``arg`` is a function, that of the domain of its variable, of
        :attr:`ar` by default. """
        if arg is None or isinstance(arg, alpha.Diagram):
            return super().__new__(cls, arg, *args, **params)
        dom = args[0] if args else params.get("dom")
        region = getattr(Denial if isinstance(dom, Denial.Ty) or dom is None
                         and issubclass(cls.ar, Denial) else Assertion,
                         cls.__name__)
        return object.__new__(region) if issubclass(region, cls)\
            else region(arg, *args, **params)

    def __init__(self, arg, dom=None, cod=None, **params):
        if not isinstance(arg, alpha.Diagram):
            dom = self.ar.ob() if dom is None else dom
            cod, nesting = dom if cod is None else cod, NESTING.get() + 1
            token = NESTING.set(nesting)
            try:
                body = arg(Variable("Z", dom, cod, nesting=nesting))
            finally:
                NESTING.reset(token)
            arg, dom, cod = bind(body, nesting, self.mode), None, None
        line = arg.dom.inside[0] if arg.dom.inside else None
        if not isinstance(line, Line) or line.name != self.mode:
            raise AxiomError(
                f"The body of a loop starts with its line, got {arg.dom}.")
        boundary = (arg.dom[1:], arg.cod)[::-1 if params.get(
            "is_dagger") else 1]
        dom, cod = boundary[0] if dom is None else dom, \
            boundary[1] if cod is None else cod
        for key in ("method", "name", "agent"):
            params.pop(key, None)
        params.setdefault("drawing_name", self.mode)
        # pylint: disable-next=non-parent-init-called  # no agent to check
        gamma.Diagram.Box.__init__(
            self, self.mode, dom, cod, args=(arg, ), **params)
        dom, cod = boundary_of(arg)
        for cuts, guarded, box in occurrences(arg):
            if (gamma.names(box.dom[1:]), gamma.names(box.cod)) != (
                    gamma.names(dom), gamma.names(cod)):
                raise AxiomError(
                    f"An occurrence of a loop has its boundary {dom} -> "
                    f"{cod}, got {box.dom[1:]} -> {box.cod}.")
            if not guarded:
                raise AxiomError(
                    "The line of a loop passes through a Next, got "
                    f"{lambda_form(self.mode, arg)}.")
            if cuts % 2:
                raise AxiomError(
                    "The line of a loop crosses an even number of cuts, "
                    f"got {lambda_form(self.mode, arg)}.")

    def bubble_drawing(  # pylint: disable=unused-argument  # always a bubble
            self, draw_as_frame, draw_as_square, draw_vertically):
        """
        A loop is drawn as a rounded bubble, like every region of
        :mod:`~discopy.peirce`, though its body has one more wire than its
        boundary: its line, which starts at the border.

        >>> loop = Least(lambda Z: Next(Z))
        >>> assert not loop.draw_as_square and not loop[::-1].draw_as_frame
        """
        vars(self).update(draw_as_frame=False, draw_as_square=False,
                          draw_vertically=draw_vertically)

    def default_wire_map(self) -> tuple[tuple[int | None, ...], ...]:
        """
        The line of a loop starts at the bubble, its other wires go straight
        through.

        >>> x = Ty("x")
        >>> loop = Least(lambda Z: Box("p", x, x) >> Next(Z), dom=x, cod=x)
        >>> assert loop.arg_wire_map == ((1, ), (0, ))
        """
        return self.aligned_wire_map()

    @property
    def agent(self) -> Ty:
        """
        A loop has no agent.

        >>> assert Least(lambda Z: Next(Z)).agent == Ty()
        """
        return self.dom[:0]

    def keywords(self) -> dict:
        """
        The fields of the loop that differ from those of the loop around its
        body by default, and its colour when it is given one.

        >>> Z = Least(lambda Z: Next(Z))
        >>> assert Least(Z.arg, data=42).keywords() == {"data": 42}
        """
        default = type(self)(self.arg, is_dagger=self.is_dagger)
        colour = {key: vars(self)[key] for key in ["bubble_colour"]
                  if key in vars(self)}
        return colour | {
            key: value for key, value in self.fields().items()
            if default.fields().get(key) != value}

    def __str__(self):
        keywords = "".join(
            f", {key}={value!r}" for key, value in self.keywords().items())
        dagger = "[::-1]" if self.is_dagger else ""
        return lambda_form(self.mode, self.arg, keywords) + dagger

    def unfold(self, times: int = 1) -> Diagram:
        """
        The body of the loop with the loop at the end of its line, ``d[μZ. d
        / Z]``, which has the same meaning in every model, and that unfolded
        again ``times - 1`` times, the loop itself when ``times`` is zero.

        >>> p = Box("p", Ty(), Ty())
        >>> print(Greatest(lambda Z: p & Next(Z)).unfold())
        p >> Next(Greatest(lambda Z: p >> Next(Z)))
        >>> print(Greatest(lambda Z: p & Next(Z)).unfold(2))
        p >> Next(p >> Next(Greatest(lambda Z: p >> Next(Z))))

        A loop the other way round unfolds as the converse of the unfolding
        of its converse, ``d[μZ. d / Z]†``:

        >>> c = Box("c", Ty("x"), Ty("y"))
        >>> loop = Least(lambda Z: c | Next(Z), Ty("x"), Ty("y"))[::-1]
        >>> unfolded = loop.unfold()
        >>> assert (unfolded.dom, unfolded.cod) == (loop.dom, loop.cod)
        """
        if self.is_dagger:
            return self.dagger().unfold(times).dagger()
        result = self
        for _ in range(times):
            result = substitute(self.arg, result)
        return result

    def dual(self) -> Diagram:
        """
        The loop of the other colour that means the same, by De Morgan:
        ``νZ. d == ~μZ. ~d[~Z / Z]`` and ``μZ. d == ~νZ. ~d[~Z / Z]``, one
        colour of loop and cuts for the other, as a universal is a cut
        around an existential and a cut, see :meth:`Model.greatest_duality`.

        >>> p = Box("p", Ty(), Ty())
        >>> print(Greatest(lambda Z: p & Next(Z)).dual())
        ~(Least(lambda Z: ~(p >> Next(~Z))))
        """
        other = Least if isinstance(self, Greatest) else Greatest
        return ~other(
            lambda Z: ~substitute(self.arg, ~Z), *boundary_of(self.arg),
            is_dagger=self.is_dagger)

    # pylint: disable-next=unused-argument  # the model reads the body
    def translate(self, world: beta.Ty, **params) -> beta.Diagram:
        """
        The box of the loop in a beta diagram, from the wire of the time
        points ``world`` and the domain of the loop to its codomain, which
        carries the loop as its ``data`` for :meth:`Model.fixed_point` to
        read.

        >>> loop = Least(lambda Z: Next(Z))
        >>> assert loop.to_beta().boxes[0].data == loop
        """
        return gamma.region(world.dom).Box(
            self.mode, world @ gamma.cast(self.dom), gamma.cast(self.cod),
            data=self)


@Diagram.factory
# pylint: disable-next=too-few-public-methods  # a loop, as Next
class Least(Loop):
    """
    The least fixed point ``μZ. d``, a loop that holds only where unfolding
    it finitely many times shows it does: ``Least(lambda Z: q | (p &
    Next(Z)))`` is ``p`` until ``q``, which needs ``q`` to come.

    >>> p, q = Box("p", Ty(), Ty()), Box("q", Ty(), Ty())
    >>> M = Model(ob={"T": 2}, ar={
    ...     "p": [1, 1], "q": [0, 0], "Next": lasso(0, 2)})
    >>> M(Least(lambda Z: q | (p & Next(Z)))).array.astype(int).tolist()
    [0, 0]
    """
    mode, bubble_colour = "Least", "red"


@Diagram.factory
# pylint: disable-next=too-few-public-methods  # a loop, as Next
class Greatest(Loop):
    """
    The greatest fixed point ``νZ. d``, a loop that holds wherever no finite
    unfolding shows it fails: ``Greatest(lambda Z: q | (p & Next(Z)))`` is
    ``p`` weak until ``q``, which also holds when ``p`` holds forever.

    >>> p, q = Box("p", Ty(), Ty()), Box("q", Ty(), Ty())
    >>> M = Model(ob={"T": 2}, ar={
    ...     "p": [1, 1], "q": [0, 0], "Next": lasso(0, 2)})
    >>> M(Greatest(lambda Z: q | (p & Next(Z)))).array.astype(int).tolist()
    [1, 1]
    """
    mode, bubble_colour = "Greatest", "blue"


@Diagram.extend
# pylint: disable-next=no-member,too-few-public-methods  # built by extend
class Functor(gamma.Functor):
    """
    A temporal functor is a gamma functor that sends the :class:`Line` of a
    loop and each :class:`Occurrence` at its end to themselves, around the
    image of their boundary, and a cut it is not given to the cut of the
    image of its arg, so that it sends a loop to the same loop around the
    image of its body.

    >>> p, q = Box("p", Ty(), Ty()), Box("q", Ty(), Ty())
    >>> F = Functor({}, {p: q}, dom=Assertion, cod=Assertion)
    >>> print(F(Greatest(lambda Z: p & Next(Z))))
    Greatest(lambda Z: q >> Next(Z))
    >>> print(F(Least(lambda Z: p | Next(Z))))
    Least(lambda Z: ~(~q >> ~Next(Z)))
    """
    def default(self, generator):
        if not issubclass(self.cod, Diagram):
            return super().default(generator)
        if isinstance(generator, Occurrence):
            return generator.ar.Occurrence(
                generator.name, self(generator.dom), self(generator.cod))
        if isinstance(generator, alpha.Diagram.Cut):
            inside = self(generator.arg.negative()).negative()
            return inside.bubble(
                dom=self(generator.dom), cod=self(generator.cod))
        wires = getattr(generator, "inside", ())
        if len(wires) == 1 and isinstance(wires[0], Line):
            return self.cod.ob(Line(wires[0].name, dom=self(wires[0].dom)))
        return super().default(generator)


def lambda_form(mode: str, arg: alpha.Diagram, keywords: str = "") -> str:
    """
    The string of a loop of some mode around a body with its line, as the
    function of a variable it is built from: ``Z``, or ``Z1``, ``Z2``... when
    a box of the body has that name.

    >>> print(lambda_form("Least", Least(lambda Z: Next(Z)).arg))
    Least(lambda Z: Next(Z))
    """
    names = set(box_names(arg))
    name = next(name for name in (
        "Z", *(f"Z{i}" for i in range(1, len(names) + 1)))
        if name not in names)
    dom, cod = boundary_of(arg)
    body = substitute(arg, Variable(name, dom, cod))
    boundary = f", {dom}, {cod}" if dom.inside or cod.inside else ""
    return f"{mode}(lambda {name}: {body}{boundary}{keywords})"


def boundary_of(arg: alpha.Diagram) -> tuple[Ty, Ty]:
    """
    The boundary of the variable of a loop around a body with its line: that
    of the body without the lines, its own and those of the loops around it
    that pass through.

    >>> loop = Least(lambda Z: Next(Z))
    >>> assert boundary_of(loop.arg) == (Ty(), Ty())
    """
    lines = {i for i, wire in enumerate(arg.dom.inside)
             if isinstance(wire, Line)}
    return drop(arg.dom, lines), arg.cod


def box_names(diagram: alpha.Diagram):
    """
    The names of the boxes of a diagram, inside its bubbles too.

    >>> p = Box("p", Ty(), Ty())
    >>> assert list(box_names(~p)) == ["p"]
    """
    for box in diagram.boxes:
        if box.args:
            yield from (name for arg in box.args for name in box_names(arg))
        else:
            yield box.name


def follow(box: alpha.Diagram, inside: set[int]) -> tuple[set[int], int]:
    """
    Where the wires ``inside`` the domain of a box go: to every output of a
    spider, to where a permutation sends them, and into the body of a
    bubble at the positions it returns with the shift from the domain of the
    bubble to that of its body, ``None`` when the box ends them, as an
    :class:`Occurrence` does its line. A telling, a cut for a liar and none
    for a truthful speaker, and a question, which has no truth value, are
    not monotone in their arg: no line enters them.

    >>> x = Ty("x")
    >>> follow(Assertion.swap(x, x).boxes[0], {0})
    ({1}, None)
    """
    if isinstance(box, hypergraph.Spider):
        return set(range(len(box.cod))), None
    if isinstance(box, symmetric.Permutation):
        return {list(box.perm).index(i) for i in inside}, None
    if isinstance(box, Occurrence) and inside == {0}:
        return set(), None
    if isinstance(box, (gamma.Tell, gamma.Ask)):
        raise AxiomError(
            f"The line of a loop enters no bubble its body is not monotone "
            f"in, got {box}.")
    if isinstance(box, (alpha.Diagram.Cut, gamma.Modality))\
            and not box.is_dagger\
            and min(inside) + len(box.arg.dom) - len(box.dom) >= 0:
        return set(), len(box.arg.dom) - len(box.dom)
    raise AxiomError(
        f"The line of a loop ends in an occurrence of it, got {box}.")


def occurrences(diagram: alpha.Diagram, line: frozenset = frozenset({0}),
                cuts: int = 0, guarded: bool = False):
    """
    The occurrences at the end of the line at the positions ``line`` of
    the domain of a diagram, the first wire by default, each with the number
    of cuts the line crosses to reach it and whether it passes through a
    :class:`Next`.

    >>> p = Box("p", Ty(), Ty())
    >>> body = Least(lambda Z: Next(Z) & ~~Next(Z)).arg
    >>> [(cuts, guarded) for cuts, guarded, _ in occurrences(body)]
    [(0, True), (2, True)]
    """
    tracked = set(line)
    for box, offset in zip(diagram.boxes, diagram.offsets):
        inside = {i - offset for i in tracked
                  if offset <= i < offset + len(box.dom)}
        out = set()
        if inside:
            out, shift = follow(box, inside)
            if isinstance(box, Occurrence):
                yield cuts, guarded, box
            elif shift is not None:
                yield from occurrences(
                    box.arg, frozenset(i + shift for i in inside),
                    cuts + isinstance(box, alpha.Diagram.Cut),
                    guarded or isinstance(box, Next))
        tracked = advance(tracked, box, offset, out)


def advance(tracked: set[int], box: alpha.Diagram, offset: int,
            out: set[int]) -> set[int]:
    """
    The positions of the wires ``tracked`` after a box at some offset, the
    outputs ``out`` of the box among them, see :func:`follow`.

    >>> x = Ty("x")
    >>> spider = Assertion.spiders(1, 2, x).boxes[0]
    >>> assert advance({0, 2}, spider, 0, {0, 1}) == {0, 1, 3}
    """
    return {i for i in tracked if i < offset} | {
        i + len(box.cod) - len(box.dom) for i in tracked
        if i >= offset + len(box.dom)} | {offset + j for j in out}


def drop(typ: Ty, positions) -> Ty:
    """
    The type without the wires at some positions, in its region.

    >>> x, y = Ty("x"), Ty("y")
    >>> assert drop(x @ y, {0}) == y and drop(x, {0}) == Ty()
    """
    result = typ[:0]
    for i in range(len(typ)):
        result = result if i in positions else result @ typ[i:i + 1]
    return result


# pylint: disable-next=too-many-locals  # one walk of the layers
def substitute(diagram: alpha.Diagram, value: alpha.Diagram,
               line: frozenset = frozenset({0})) -> Diagram:
    """
    The diagram without the line at the positions ``line`` of its domain,
    the first wire by default, each occurrence at its end replaced by
    ``value``, or by its :meth:`~discopy.peirce.alpha.Diagram.negative` in
    the other region.

    >>> p, q = Box("p", Ty(), Ty()), Box("q", Ty(), Ty())
    >>> print(substitute(Least(lambda Z: p | Next(Z)).arg, q))
    ~(~p >> ~Next(q))
    """
    tracked, typ = set(line), drop(diagram.dom, line)
    result = diagram.id(typ)
    for box, offset in zip(diagram.boxes, diagram.offsets):
        inside = {i - offset for i in tracked
                  if offset <= i < offset + len(box.dom)}
        new, out = box, set()
        if inside:
            out, shift = follow(box, inside)
            dom = drop(box.dom, inside)
            if isinstance(box, Occurrence):
                new = value if box.colour == value.colour\
                    else value.negative()
            elif shift is not None:
                new = box.rebuild(arg=substitute(
                    box.arg, value, frozenset(i + shift for i in inside)),
                    dom=dom, cod=box.cod)
            elif isinstance(box, symmetric.Permutation):
                kept = [i for i in range(len(box.dom)) if i not in inside]
                perm = [kept.index(j) for j in box.perm if j in kept]
                new = diagram.permutation(perm, dom)
            else:
                new = diagram.id(dom)
        start = offset - len({i for i in tracked if i < offset})
        left, right = typ[:start], typ[start + len(new.dom):]
        result, typ = result >> left @ new @ right, left @ new.cod @ right
        tracked = advance(tracked, box, offset, out)
    return result


def free(diagram: alpha.Diagram, nesting: int) -> bool:
    """
    Whether a diagram has a :class:`Variable` at some nesting, inside its
    bubbles too.

    >>> Z = Variable("Z", Ty(), Ty(), nesting=1)
    >>> assert free(~Next(Z), 1) and not free(~Next(Z), 2)
    """
    return any(
        isinstance(box, Variable) and box.nesting == nesting
        or any(free(arg, nesting) for arg in box.args)
        for box in diagram.boxes)


def bind(diagram: alpha.Diagram, nesting: int, mode: str) -> Diagram:
    """
    The diagram with a :class:`Line` named ``mode`` as its first wire, which
    ends at each :class:`Variable` of some nesting, now an
    :class:`Occurrence`, branching as a line of identity: copied before each
    box that needs it but the last, and moved past the wires on its left.

    >>> Z = Variable("Z", Ty(), Ty(), nesting=1)
    >>> print(bind(Next(Z) & Next(Z), 1, "Least"))
    Spider(1, 2, Least) >> Least @ Next(Least) >> Next(Least)
    """
    line = diagram.ar.ob(Line(mode, dom=diagram.colour))
    uses = [i for i, box in enumerate(diagram.boxes) if free(box, nesting)]
    if not uses:
        return diagram.spiders(1, 0, line) @ diagram
    result, typ = diagram.id(line @ diagram.dom), diagram.dom
    for i, (box, offset) in enumerate(zip(diagram.boxes, diagram.offsets)):
        left, right = typ[:offset], typ[offset + len(box.dom):]
        keep = line if i < uses[-1] else line[:0]
        if i in uses:
            if i < uses[-1]:
                result = result >> diagram.spiders(1, 2, line) @ typ
            result = result\
                >> keep @ diagram.swap(line, left) @ box.dom @ right\
                >> keep @ left @ bound(box, nesting, line) @ right
        else:
            result = result >> keep @ left @ box @ right
        typ = left @ box.cod @ right
    return result


def bound(box: alpha.Diagram, nesting: int, line: Ty) -> Diagram:
    """
    A box that needs the line of :func:`bind`, from the line and its
    domain: the :class:`Occurrence` of a :class:`Variable`, or a bubble with
    the line threaded through its border into its body, after the line of a
    loop. A bubble the other way round is the bubble of its body the other way
    round, as the converse of a relation commutes with its complement and
    with every step in time; a variable the other way round or rotated, its
    converse, is itself when it has no wires, and a loop the other way round
    is refused.

    >>> Z = Variable("Z", Ty(), Ty(), nesting=1)
    >>> print(bound(Next(Z), 1, Ty(Line("Least"))))
    Next(Least)
    >>> print(bound(Next(Z).dagger(), 1, Ty(Line("Least"))))
    Next(Least)
    """
    if isinstance(box, Variable) and (box.is_dagger or getattr(box, "z", 0))\
            and box.dom @ box.cod:
        raise ValueError(
            f"A loop has no converse of a variable with wires, got {box}.")
    if isinstance(box, Variable):
        return box.ar.Occurrence(
            line.inside[0].name, line @ box.dom, box.cod)
    if box.is_dagger and not isinstance(box, Loop):
        box = box.rebuild(
            arg=box.arg.dagger(), is_dagger=False, dom=box.dom, cod=box.cod)
    shift = len(box.arg.dom) - len(box.dom)
    if box.is_dagger or shift not in (0, isinstance(box, Loop)):
        raise ValueError(
            f"A loop threads its line into a bubble with no agent, got {box}.")
    arg = bind(box.arg, nesting, line.inside[0].name)
    if isinstance(box, Loop):
        own, rest = box.arg.dom[:1], box.arg.dom[1:]
        arg = box.arg.swap(own, arg.dom[:1]) @ rest >> arg
    return box.rebuild(arg=arg, dom=line @ box.dom, cod=box.cod)


def Forever(  # pylint: disable=invalid-name
        diagram: Diagram, step: Callable = Next) -> Greatest:
    """
    ``G d``, that ``d`` holds now and at every time point after:
    ``νZ. d & Next(Z)``, or ``νZ. d & step(Z)``, e.g. ``E G d`` on a
    :class:`Branching` model with ``step=SomeNext``.

    >>> p = Box("p", Ty(), Ty())
    >>> M = Model(ob={"T": 3}, ar={"p": [0, 1, 1], "Next": lasso(1, 2)})
    >>> M(Forever(p)).array.astype(int).tolist()
    [0, 1, 1]
    """
    return Greatest(lambda Z: diagram & step(Z), diagram.dom, diagram.cod)


def Eventually(  # pylint: disable=invalid-name
        diagram: Diagram, step: Callable = Next) -> Least:
    """
    ``F d``, that ``d`` holds now or at some time point after:
    ``μZ. d | Next(Z)``, or ``μZ. d | step(Z)``, e.g. ``E F d`` on a
    :class:`Branching` model with ``step=SomeNext``.

    >>> p = Box("p", Ty(), Ty())
    >>> M = Model(ob={"T": 3}, ar={"p": [1, 0, 0], "Next": lasso(1, 2)})
    >>> M(Eventually(p)).array.astype(int).tolist()
    [1, 0, 0]
    """
    return Least(lambda Z: diagram | step(Z), diagram.dom, diagram.cod)


def Until(diagram: Diagram, other: Diagram,  # noqa: N802
          step: Callable = Next) -> Least:
    """
    ``d U e``, that ``e`` holds at some time point and ``d`` at every one
    before it: ``μZ. e | (d & Next(Z))``, or with ``step`` for ``Next``.
    Its two arguments are two regions of one loop.

    >>> p, q = Box("p", Ty(), Ty()), Box("q", Ty(), Ty())
    >>> print(Until(p, q))
    Least(lambda Z: ~(~q >> ~(p >> Next(Z))))
    """
    return Least(lambda Z: other | (diagram & step(Z)),
                 diagram.dom, diagram.cod)


def WeakUntil(diagram: Diagram, other: Diagram,  # noqa: N802
              step: Callable = Next) -> Greatest:
    """
    ``d W e``, that ``d`` holds until ``e`` does, or forever: ``νZ. e | (d &
    Next(Z))``, the greatest loop of the body of :func:`Until`, or with
    ``step`` for ``Next``.

    >>> p, q = Box("p", Ty(), Ty()), Box("q", Ty(), Ty())
    >>> M = Model(ob={"T": 1}, ar={"p": [1], "q": [0], "Next": lasso(0, 1)})
    >>> [M(f(p, q)).array.tolist() for f in (Until, WeakUntil)]
    [False, True]
    """
    return Greatest(lambda Z: other | (diagram & step(Z)),
                    diagram.dom, diagram.cod)


def SomeNext(diagram: Diagram) -> Diagram:  # pylint: disable=invalid-name
    """
    ``E X d``, that ``d`` holds at some next time point: ``~Next(~d)``, one
    more cut, ``Next`` on a lasso and not on a :class:`Branching` model.

    >>> p = Box("p", Ty(), Ty())
    >>> M = Branching(ob={"T": 2}, ar={"p": [0, 1], "Next": [[1, 1], [0, 1]]})
    >>> [M(f(p)).array.tolist() for f in (Next, SomeNext)]
    [[False, True], [True, True]]
    """
    return ~Next(~diagram)


def standard(operator: str, left: str = "a", right: str = "b") -> beta.Formula:
    """
    The beta formula of a derived operator on the relations ``left`` and
    ``right`` of the sort ``x`` at each time point, the time point ``t`` and
    two elements of ``x`` as its context: ``G p`` is ``∀s ≥ t. p(s)``, ``F
    p`` is ``∃s ≥ t. p(s)``, ``p U q`` is ``∃s ≥ t. q(s) ∧ ∀u ∈ [t, s).
    p(u)`` and ``p W q`` is ``p U q ∨ G p``. On a lasso, ``Reach(t, s)`` is
    that ``s`` comes at or after ``t`` and ``Between(t, s, u)`` that ``u``
    comes from ``t`` before ``s`` first does, see :meth:`Model.to_beta`.

    >>> print(standard("Eventually"))
    T(lambda t: x(lambda i: x(lambda j: T.exists(lambda s: Reach(t, s) & \
a(s, i, j)))))
    """
    T, X = beta.Sort(TIME), beta.Sort("x")
    relation = T >> (X >> (X >> beta.Prop))
    p, q = relation(left), relation(right)
    reach = (T >> (T >> beta.Prop))("Reach")
    between = (T >> (T >> (T >> beta.Prop)))("Between")

    def body(t, i, j):
        def forever():
            return T.forall(lambda s: reach(t, s) <= p(s, i, j))

        def until():
            return T.exists(lambda s: reach(t, s) & q(s, i, j) & T.forall(
                lambda u: between(t, s, u) <= p(u, i, j)))
        return {
            "Forever": forever,
            "Eventually": lambda: T.exists(
                lambda s: reach(t, s) & p(s, i, j)),
            "Until": until,
            "WeakUntil": lambda: until() | forever()}[operator]()
    return T(lambda t: X(lambda i: X(lambda j: body(t, i, j))))


Ty, Box, Spider, Cut, Swap, Id = (  # ty: ignore[invalid-assignment]
    Assertion.Ty, Assertion.Box, Assertion.Spider, Assertion.Cut,
    Assertion.Swap, Assertion.id)

x = Ty("x")
""" The sort the laws are stated on. """

a, b = (Box(name, x, x) for name in "ab")
""" The boxes the laws are stated on. """


def lasso(prefix: int, cycle: int) -> list[list[bool]]:
    """
    The successor of a lasso of ``prefix`` time points then a ``cycle`` of
    at least one, as a relation from ``T`` to ``T``: each time point is
    followed by the next, the last by the first of the cycle.

    >>> import numpy
    >>> numpy.array(lasso(1, 2)).astype(int).tolist()
    [[0, 1, 0], [0, 0, 1], [0, 1, 0]]
    """
    if prefix < 0 or cycle < 1:
        raise ValueError(
            "A lasso has a prefix of time points and a cycle of at least "
            f"one, got {prefix} and {cycle}.")
    size = prefix + cycle
    return [[v == (t + 1 if t + 1 < size else prefix) for v in range(size)]
            for t in range(size)]


# pylint: disable-next=too-many-public-methods  # a law is a method
class Model(beta.Model):
    """
    A temporal model is a lasso: a set of time points, the size of the wire
    ``T``, a beta model at each one, each box a relation with the time point
    as its first wire, and the successor ``Next`` from ``T`` to ``T``, a
    prefix then a cycle, see :func:`lasso`. A diagram is read as its beta
    diagram, see :meth:`Diagram.to_beta`, from ``T`` and its domain to its
    codomain.

    >>> M = Model(ob={"T": 1, "x": 1}, ar={
    ...     "a": [1], "b": [0], "Next": lasso(0, 1)})
    >>> assert Model.next_negation(M)
    >>> from discopy import peirce
    >>> assert eval(repr(M)) == M
    """
    # pylint: disable=unused-argument  # a law quantifies over models
    diagram = beta.Diagram
    """ The category the functor of the model reads, the beta diagrams a
    temporal diagram translates to. """

    def __call__(self, diagram: alpha.Diagram) -> Tensor:
        """
        The image of the beta diagram of a diagram, see
        :meth:`Diagram.to_beta`, under :meth:`functor`.

        >>> p = Box("p", Ty(), Ty())
        >>> M = Model(ob={"T": 2}, ar={"p": [0, 1], "Next": lasso(1, 1)})
        >>> assert M(Next(p)) == M.functor()(Next(p).to_beta())
        """
        return super().__call__(Diagram.to_beta(diagram))

    def array(self, box: alpha.Diagram) -> list | numpy.ndarray:
        """
        The truth values of a box, by name, see
        :meth:`beta.Model.array <discopy.peirce.beta.Model.array>`, or the
        :meth:`fixed_point` of the loop it translates.

        >>> M = Model(ob={"T": 1}, ar={"Next": lasso(0, 1)})
        >>> loop = Greatest(lambda Z: Next(Z))
        >>> M.array(loop.to_beta().boxes[0]).tolist()
        [True]
        """
        if isinstance(box.data, Loop):
            return self.fixed_point(box.data)
        return super().array(box)

    def fixed_point(self, loop: Loop) -> numpy.ndarray:
        """
        The relation of a loop at each time point, by iteration: from the
        empty relation for :class:`Least` and the full one for
        :class:`Greatest`, the body is read with the relation so far at the
        end of its line until the relation stays the same. As the body is
        monotone in its line, see :class:`Loop`, the iteration is monotone on a
        finite lattice and stops at the fixed point it starts from.

        >>> p = Box("p", Ty(), Ty())
        >>> M = Model(ob={"T": 3}, ar={"p": [1, 1, 0], "Next": lasso(1, 2)})
        >>> M.fixed_point(Least(lambda Z: p | Next(Z))).astype(int).tolist()
        [1, 1, 1]
        >>> M.fixed_point(Greatest(lambda Z: p & Next(Z))).astype(int)\\
        ...     .tolist()
        [0, 0, 0]
        >>> q = Box("q", Ty(), Ty())
        >>> M = Model(ob={"T": 2}, ar={"Next": lasso(0, 2)}, seed=0)
        >>> assert M(Least(lambda Z: q | Next(Z))).array.shape == (2, )
        """
        name = next(name for i in count(len(self.ar))
                    if (name := f"{loop.mode} {i}") not in self.ar)
        value = loop.arg.ar.Box(name, *boundary_of(loop.arg))
        body = substitute(loop.arg, value)
        body = body if loop.colour == white else body.negative()
        shape = [self.dim(TIME)] + [self.dim(name) for name in gamma.names(
            loop.dom) + gamma.names(loop.cod)]
        relation = numpy.full(shape, isinstance(loop, Greatest))
        while True:
            model = type(self)(
                self.ob, self.ar | {value.name: relation}, seed=self.seed)
            update = model(body).array.reshape(shape)
            if (update == relation).all():
                return relation
            relation = update

    def to_beta(self) -> beta.Model:
        """
        The beta model of the lasso, its boxes and the relations of its
        time points: ``Reach`` from ``T @ T``, that the second comes at or
        after the first, and ``Between`` from ``T @ T @ T``, that the third
        comes from the first before the second first does, see
        :func:`standard`.

        >>> M = Model(ob={"T": 3}, ar={"Next": lasso(1, 2)})
        >>> numpy.array(M.to_beta().ar["Reach"]).astype(int).tolist()
        [[1, 1, 1], [0, 1, 1], [0, 1, 1]]
        """
        size = self.dim(TIME)
        successor = [list(row).index(True) for row in numpy.asarray(
            self.ar["Next"], dtype=bool)]
        reach = numpy.zeros((size, size), dtype=bool)
        between = numpy.zeros((size, size, size), dtype=bool)
        for t in range(size):
            path, s = [], t
            while s not in path:
                reach[t, s], between[t, s, path] = True, True
                path.append(s)
                s = successor[s]
        return beta.Model(self.ob, self.ar | {
            "Reach": reach, "Between": between})

    def standard(self, operator: str) -> Tensor:
        """
        The tensor of the beta formula of a derived operator on ``a`` and
        ``b``, see :func:`standard`, from ``T @ x`` to ``x`` as the operator
        itself is.

        >>> M = Model(ob={"T": 1, "x": 1}, ar={
        ...     "a": [1], "b": [0], "Next": lasso(0, 1)})
        >>> assert M.standard("Forever") == M(Forever(a))
        """
        dom, cod = (Diagram.to_beta(a).dom, Diagram.to_beta(a).cod)
        functor = self.functor()
        return Tensor[bool](standard(operator).eval(self.to_beta()).array,
                            functor(dom), functor(cod))

    @classmethod
    def strategy(cls, sizes: tuple[int, ...] = (1, 2),
                 prefixes: tuple[int, ...] = (0, 1, 2),
                 cycles: tuple[int, ...] = (1, 2, 3)):
        """
        Generate a lasso of a prefix in ``prefixes`` and a cycle in
        ``cycles``, with the sort ``x`` of a size in ``sizes``, the boxes
        ``a`` and ``b`` of the laws of temporal relations of ``x`` at each
        time point and those of the laws of beta drawn by a seed.

        >>> from hypothesis import find
        >>> M = find(Model.strategy(sizes=(2, ), prefixes=(1, ), cycles=(2, )),
        ...          lambda _: True)
        >>> assert M.ob == {"T": 3, "x": 2} and M.ar["Next"] == lasso(1, 2)
        >>> assert sorted(M.ar) == ["Next", "a", "b"]
        """
        from hypothesis import strategies as st

        def models(drawn):
            n, prefix, cycle, seed = drawn
            size = (prefix + cycle) * n * n
            relation = st.lists(st.booleans(), min_size=size, max_size=size)
            return st.fixed_dictionaries(dict.fromkeys("ab", relation)).map(
                lambda ar: cls(ob={TIME: prefix + cycle, "x": n},
                               ar=ar | {"Next": lasso(prefix, cycle)},
                               seed=seed))
        return st.tuples(*map(st.sampled_from, (
            sizes, prefixes, cycles)), st.integers(0, 2 ** 32 - 1)
        ).flatmap(models)

    @axiom
    def next_negation(cls, model: Self) -> Equation[Tensor]:
        """
        ``Next`` commutes with the cut, ``Next(~a) == ~Next(a)``, as the
        successor is a function.
        """
        return Equation(model(Next(~a)), model(~Next(a)))

    @axiom
    def next_conjunction(cls, model: Self) -> Equation[Tensor]:
        """
        ``Next`` distributes over conjunction, ``Next(a & b) == Next(a) &
        Next(b)``.
        """
        return Equation(model(Next(a & b)), model(Next(a) & Next(b)))

    @axiom
    def next_disjunction(cls, model: Self) -> Equation[Tensor]:
        """
        ``Next`` distributes over disjunction, ``Next(a | b) == Next(a) |
        Next(b)``, as the successor is total.
        """
        return Equation(model(Next(a | b)), model(Next(a) | Next(b)))

    @axiom
    def least_unfolding(cls, model: Self) -> Equation[Tensor]:
        """
        A least loop is its unfolding, ``μZ. d == d[μZ. d / Z]``, here ``b``
        until ``a``.
        """
        loop = Least(lambda z: a | (b & Next(z)), x, x)
        return Equation(model(loop), model(loop.unfold()))

    @axiom
    def greatest_unfolding(cls, model: Self) -> Equation[Tensor]:
        """
        A greatest loop is its unfolding, ``νZ. d == d[νZ. d / Z]``, here
        ``b`` weak until ``a``.
        """
        loop = Greatest(lambda z: a | (b & Next(z)), x, x)
        return Equation(model(loop), model(loop.unfold()))

    @axiom
    def least_rolling(cls, model: Self) -> Equation[Tensor]:
        """
        A box slides around a least loop, ``μZ. φ(ψ(Z)) == φ(μZ. ψ(φ(Z)))``,
        here with ``φ(Y) = a | Y`` and ``ψ(Y) = b & Next(Y)``: the move of a
        trace that slides a box from one end of its loop to the other.
        """
        return Equation(
            model(Least(lambda z: a | (b & Next(z)), x, x)),
            model(a | Least(lambda z: b & Next(a | z), x, x)))

    @axiom
    def greatest_rolling(cls, model: Self) -> Equation[Tensor]:
        """
        A box slides around a greatest loop, ``νZ. φ(ψ(Z)) == φ(νZ.
        ψ(φ(Z)))``, with the ``φ`` and ``ψ`` of :meth:`least_rolling`.
        """
        return Equation(
            model(Greatest(lambda z: a | (b & Next(z)), x, x)),
            model(a | Greatest(lambda z: b & Next(a | z), x, x)))

    @axiom
    def least_diagonal(cls, model: Self) -> Equation[Tensor]:
        """
        Two nested loops over one line are one loop, the diagonal identity
        of Bloom and Ésik, ``μX. μY. φ(X, Y) == μX. φ(X, X)``, here with
        ``φ(X, Y) = a | (b & Next(X)) | Next(Y)``.
        """
        return Equation(
            model(Least(lambda X: Least(
                lambda Y: a | (b & Next(X)) | Next(Y), x, x), x, x)),
            model(Least(lambda X: a | (b & Next(X)) | Next(X), x, x)))

    @axiom
    def greatest_diagonal(cls, model: Self) -> Equation[Tensor]:
        """
        The diagonal identity of :meth:`least_diagonal` for greatest loops,
        ``νX. νY. φ(X, Y) == νX. φ(X, X)``.
        """
        return Equation(
            model(Greatest(lambda X: Greatest(
                lambda Y: a | (b & Next(X)) | Next(Y), x, x), x, x)),
            model(Greatest(lambda X: a | (b & Next(X)) | Next(X), x, x)))

    @axiom
    def least_below_greatest(cls, model: Self) -> Inequation[Tensor]:
        """
        The least fixed point is below the greatest, ``μZ. d ⊸ νZ. d``, here
        until below weak until.
        """
        return Inequation(
            model(Least(lambda z: a | (b & Next(z)), x, x)),
            model(Greatest(lambda z: a | (b & Next(z)), x, x)))

    # Derived operators against their beta formulas.
    @axiom
    def forever_standard(cls, model: Self) -> Equation[Tensor]:
        """ ``Forever`` is ``∀s ≥ t``, see :func:`standard`. """
        return Equation(model(Forever(a)), model.standard("Forever"))

    @axiom
    def eventually_standard(cls, model: Self) -> Equation[Tensor]:
        """ ``Eventually`` is ``∃s ≥ t``, see :func:`standard`. """
        return Equation(model(Eventually(a)), model.standard("Eventually"))

    @axiom
    def until_standard(cls, model: Self) -> Equation[Tensor]:
        """ ``Until`` is ``∃s ≥ t ∀u ∈ [t, s)``, see :func:`standard`. """
        return Equation(model(Until(a, b)), model.standard("Until"))

    @axiom
    def weak_until_standard(cls, model: Self) -> Equation[Tensor]:
        """
        ``WeakUntil`` is ``Until`` or ``Forever``, see :func:`standard`.
        """
        return Equation(model(WeakUntil(a, b)), model.standard("WeakUntil"))

    # Expansions and how the operators relate.
    @axiom
    def until_expansion(cls, model: Self) -> Equation[Tensor]:
        """ ``p U q == q | (p & Next(p U q))``. """
        return Equation(model(Until(a, b)), model(b | (a & Next(Until(a, b)))))

    @axiom
    def weak_until_expansion(cls, model: Self) -> Equation[Tensor]:
        """ ``p W q == q | (p & Next(p W q))``. """
        return Equation(
            model(WeakUntil(a, b)), model(b | (a & Next(WeakUntil(a, b)))))

    @axiom
    def weak_until_by_until(cls, model: Self) -> Equation[Tensor]:
        """ ``p W q == (p U q) | Forever(p)``. """
        return Equation(
            model(WeakUntil(a, b)), model(Until(a, b) | Forever(a)))

    @axiom
    def until_by_weak_until(cls, model: Self) -> Equation[Tensor]:
        """ ``p U q == (p W q) & Eventually(q)``. """
        return Equation(
            model(Until(a, b)), model(WeakUntil(a, b) & Eventually(b)))

    @axiom
    def until_negation(cls, model: Self) -> Equation[Tensor]:
        """ ``~(p U q) == ~q W (~p & ~q)``. """
        return Equation(
            model(~Until(a, b)), model(WeakUntil(~b, ~a & ~b)))

    # One colour of loop and cuts.
    @axiom
    def greatest_duality(cls, model: Self) -> Equation[Tensor]:
        """ ``νZ. φ(Z) == ~μZ. ~φ(~Z)``, see :meth:`Loop.dual`. """
        loop = Greatest(lambda z: a | (b & Next(z)), x, x)
        return Equation(model(loop), model(loop.dual()))

    @axiom
    def least_duality(cls, model: Self) -> Equation[Tensor]:
        """ ``μZ. φ(Z) == ~νZ. ~φ(~Z)``, see :meth:`Loop.dual`. """
        loop = Least(lambda z: a | (b & Next(z)), x, x)
        return Equation(model(loop), model(loop.dual()))

    @axiom
    def forever_duality(cls, model: Self) -> Equation[Tensor]:
        """
        ``Forever`` is a double cut around a least loop, ``νZ. a & Next(Z)
        == ~μZ. ~(a & Next(~Z))``.
        """
        return Equation(model(Forever(a)), model(Forever(a).dual()))


for law in ("denial_identity", "denial_composition"):
    setattr(Model, law, getattr(beta.Model, law).inapplicable(
        "a law of the relations of x alone: a lasso reads every diagram "
        "from the time point T too"))


globals().update({
    name: getattr(Assertion, name) for name in factories(Assertion)
    if name not in globals() and isinstance(getattr(Assertion, name), type)})


def closure(relation: list[list[bool]]) -> numpy.ndarray:
    """
    The reflexive-transitive closure of a relation from ``T`` to ``T``, the
    time points a path of it reaches from each, ``Necessary`` on a
    :class:`Branching` model.

    >>> closure(lasso(1, 2)).astype(int).tolist()
    [[1, 1, 1], [0, 1, 1], [0, 1, 1]]
    """
    successor = numpy.asarray(relation, dtype=bool)
    reach = numpy.eye(len(successor), dtype=bool) | successor
    while not numpy.array_equal(reach, update := reach | reach @ successor):
        reach = update
    return reach


class Branching(Model):
    """
    A branching model, Prior's Peircean time: the successor ``Next`` is any
    serial relation, each time point with at least one next, and the
    relation ``Necessary`` its reflexive-transitive closure, see
    :func:`closure`. ``Next(d)`` holds when ``d`` holds at every next time
    point, ``A X d``, and :func:`SomeNext` when it holds at some, ``E X d``:
    each derived operator is the ``A`` form of CTL, and its ``E`` form with
    ``step=SomeNext``, both loops.

    >>> p = Box("p", Ty(), Ty())
    >>> successor = [[0, 1, 1], [0, 1, 0], [0, 0, 1]]
    >>> M = Branching(ob={"T": 3}, ar={"p": [0, 1, 0], "Next": successor})
    >>> for d in (Eventually(p), Eventually(p, step=SomeNext), Possible(p)):
    ...     print(M(d).array.astype(int).tolist())
    [0, 1, 0]
    [1, 1, 0]
    [1, 1, 0]
    >>> from discopy import peirce
    >>> assert eval(repr(M)) == M
    """
    next_negation = Model.next_negation.failing(
        "Next is A X and its cut E X, see SomeNext.")
    next_disjunction = Model.next_disjunction.failing(
        "A X does not distribute over |, a in one future, b in another.")
    eventually_standard = Model.eventually_standard.failing(
        "Eventually is A F, the formula over Reach E F.")
    until_standard = Model.until_standard.inapplicable(
        "Between is the order of one path, a branching model has many.")
    weak_until_standard = Model.weak_until_standard.inapplicable(
        "Between is the order of one path, a branching model has many.")
    weak_until_by_until = Model.weak_until_by_until.failing(
        "Each path can take its own disjunct of (p U q) | Forever(p).")

    def __init__(self, ob: dict | None = None, ar: dict | None = None,
                 seed: int | None = None):
        super().__init__(ob, ar, seed)
        if not all(map(any, numpy.asarray(self.ar["Next"]))):
            raise ValueError("A branching model has a next to each point.")
        self.ar["Necessary"] = closure(self.ar["Next"]).tolist()

    def to_beta(self) -> beta.Model:
        """
        The beta model of its boxes with ``Reach`` the closure of ``Next``,
        see :func:`standard`; a branching model has no ``Between``, which
        reads one path.

        >>> M = Branching(ob={"T": 2}, ar={"Next": [[1, 1], [0, 1]]})
        >>> M.to_beta().ar["Reach"].astype(int).tolist()
        [[1, 1], [0, 1]]
        """
        return beta.Model(
            self.ob, self.ar | {"Reach": closure(self.ar["Next"])})

    @classmethod  # pylint: disable-next=arguments-differ  # no lasso
    def strategy(cls, sizes: tuple[int, ...] = (1, 2),
                 times: tuple[int, ...] = (1, 2, 3)):
        """
        Generate a branching model of a number of time points in ``times``,
        a serial successor and its closure, with the sort ``x`` of a size in
        ``sizes``, the boxes of the temporal laws and those of the laws of
        beta drawn by a seed.

        >>> from hypothesis import find
        >>> M = find(Branching.strategy(), lambda M: M.dim("T") == 3)
        >>> assert M.ar["Necessary"] == closure(M.ar["Next"]).tolist()
        """
        from hypothesis import strategies as st

        def models(drawn):
            n, size, seed = drawn
            relation = st.lists(
                st.booleans(), min_size=size * n * n, max_size=size * n * n)
            row = st.lists(
                st.booleans(), min_size=size, max_size=size).filter(any)
            successor = st.lists(row, min_size=size, max_size=size)
            return st.tuples(
                st.fixed_dictionaries(dict.fromkeys("ab", relation)),
                successor).map(lambda drawn: cls(
                    ob={TIME: size, "x": n}, ar=drawn[0] | {"Next": drawn[1]},
                    seed=seed))
        return st.tuples(*map(st.sampled_from, (sizes, times)), st.integers(
            0, 2 ** 32 - 1)).flatmap(models)

    @axiom
    def forever_necessary(cls, model: Self) -> Equation[Tensor]:
        """
        ``A G`` is necessity over the closure of ``Next``, ``Forever(a) ==
        Necessary(a)``.
        """
        return Equation(model(Forever(a)), model(Necessary(a)))

    @axiom
    def eventually_possible(cls, model: Self) -> Equation[Tensor]:
        """
        ``E F`` is possibility over the closure of ``Next``,
        ``Eventually(a, step=SomeNext) == Possible(a)``.
        """
        return Equation(
            model(Eventually(a, step=SomeNext)), model(Possible(a)))

    @axiom
    def until_negation(cls, model: Self) -> Equation[Tensor]:
        """
        The cut of ``A (p U q)`` is ``E (~q W (~p & ~q))``, the negation
        duality of a lasso with ``SomeNext`` for ``Next`` in the weak until.
        """
        return Equation(model(~Until(a, b)), model(
            WeakUntil(~b, ~a & ~b, step=SomeNext)))


export(__name__)
