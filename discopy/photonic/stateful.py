"""
Stateful diagrams: the feedback loops that photonic diagrams, in
:mod:`~discopy.photonic.core.diagram`, and channel diagrams, in
:mod:`~discopy.photonic.channel`, share, written once.

Each class here is inherited before the class of the level it extends, so
that a loop of either category is built, printed, serialised, delayed,
daggered, unrolled and mapped by a functor the same way.

.. autosummary::
    :template: class.rst
    :nosignatures:
    :toctree:

    Diagram
    Feedback
    Feedforward
    Functor
"""

from __future__ import annotations

from discopy import hypergraph, messages, monoidal, tensor
from discopy.abc import FeedbackCategory
from discopy import stream as monoidal_stream
from discopy.utils import (
    AxiomError, assert_istraceable, factory_name, from_tree)


class Diagram:
    """
    A stateful diagram: a :mod:`~discopy.hypergraph` diagram with
    :class:`Feedback` loops, each with a state and an effect, unrolled as a
    :class:`~discopy.stream.Stream`.

    Example
    -------
    >>> from discopy.photonic.core import diagram
    >>> from discopy.photonic import channel
    >>> assert issubclass(diagram.Diagram, Diagram)
    >>> assert issubclass(channel.Diagram, Diagram)
    >>> assert issubclass(channel.Feedback, Feedback)
    """
    grad = tensor.Diagram.grad
    __pow__ = monoidal.Ty.__pow__
    Trace = classmethod(hypergraph.Diagram.dual_trace.__func__)

    def trace(self, n=1, left=False):
        """
        The trace of the last ``n`` wires, the first when ``left``, bent with
        the cups and caps of the category, see
        :meth:`~discopy.pivotal.Diagram.dual_trace`: its
        :meth:`feedback` is a delayed loop of its own.

        Parameters:
            n : The number of wires to trace.
            left : Whether to trace on the left rather than the right.

        It takes the keyword form of a feedback too, as any trace does:

        >>> from discopy.photonic.core.diagram import Diagram, mode
        >>> swap = Diagram.swap(mode, mode)
        >>> assert swap.trace(mem=mode) == swap.trace()
        """
        assert_istraceable(self, n, left)
        result = self
        for _ in range(n):
            result = self.Trace(result, left)
        return result

    trace = FeedbackCategory.keyword_form(trace)

    @classmethod
    def Cup(cls, left, right):
        """
        The cup of a type is its spider with two legs in, as in any
        hypergraph category, and its cap the spider with two legs out:
        :meth:`trace` bends its wires with both.

        >>> from discopy.photonic.core.diagram import (
        ...     Diagram, Spider, mode, bit)
        >>> assert Diagram.cups(mode, mode) == Spider(2, 0, mode)
        >>> assert Diagram.caps(bit, bit) == Spider(0, 2, bit)
        """
        left.assert_isadjoint(right)
        return cls.Spider(2, 0, left)

    @classmethod
    def Cap(cls, left, right):
        """
        The cap of a type, the dagger of its cup.

        Example
        -------
        >>> from discopy.photonic.channel import Diagram, qmode
        >>> cup = Diagram.Cup(qmode, qmode)
        >>> assert Diagram.Cap(qmode, qmode) == cup.dagger()
        """
        left.assert_isadjoint(right)
        return cls.Spider(0, 2, left)

    def feedback(self, dom=None, cod=None, mem=None,
                 state=None, effect=None):
        """
        Feed the last `mem` outputs of a diagram from `dom @ mem`
        to `cod @ mem` back into its last `mem` inputs,
        one time step later.

        Parameters:
            dom : The domain of the result, `arg.dom[:-len(mem)]` by default.
            cod : The codomain of the result, `arg.cod[:-len(mem)]`
                by default.
            mem : The memory type fed back, `arg.cod[-1:]` by default.
            state : The boundary plugged in the input memory before the first
                time step of :meth:`unroll`, a diagram with `cod == mem`.
                `None` gives :meth:`Feedback.default_state`, the identity on
                `mem`, which leaves the wire open.
            effect : The boundary plugged in the output memory after the last
                time step, a diagram with `dom == mem`. `None` gives
                :meth:`Feedback.default_effect`, the identity on `mem` for a
                photonic diagram and
                :class:`~discopy.photonic.channel.Discard` for a channel
                diagram, the unique causal effect.

        The boundaries are set here and read back by :meth:`boundary`:
        :meth:`unroll` plugs them by default and can override them per
        call, since they are extracted either way.

        >>> from discopy.photonic.core.diagram import Diagram, mode
        >>> wait = Diagram.swap(mode, mode).feedback()
        >>> assert wait.dom == wait.cod == wait.mem == mode
        >>> assert wait.state == wait.effect == Diagram.id(mode)

        Left as the identity, the memory stays open, so unrolling puts it
        at the end of the domain and of the codomain — two time steps of one
        mode each, plus the memory:

        >>> assert wait.unroll(1).dom == wait.unroll(1).cod == mode ** 3

        Give it a state and an effect and unrolling plugs them, closing the
        memory: the loop becomes a delay line emitting `Create(1)` first.

        >>> from discopy.photonic.core.zw import Create, Select
        >>> delay = Diagram.swap(mode, mode).feedback(
        ...     state=Create(1), effect=Select(0))
        >>> assert delay.unroll(1).dom == delay.unroll(1).cod == mode ** 2

        To unroll the same loop against other boundaries, override them at
        :meth:`unroll` — `False` opens the memory again:

        >>> assert delay.unroll(1, state=False, effect=False) \\
        ...     == wait.unroll(1)
        """
        return self.Feedback(
            self, dom=dom, cod=cod, mem=mem, state=state, effect=effect)

    def boundary(self):
        """
        The initial state and final effect of a stateful diagram: the pair
        of tensors of each feedback loop's :attr:`Feedback.state` and
        :attr:`Feedback.effect`, in memory order — a loop's own memory
        before its nested loops', layers left to right. A diagram with no
        loop has the empty boundary.

        >>> from discopy.photonic.core.diagram import Diagram, Ty, mode
        >>> from discopy.photonic.core.zw import Create, Select
        >>> delay = Diagram.swap(mode, mode).feedback(
        ...     state=Create(1), effect=Select(0))
        >>> assert delay.boundary() == (Create(1), Select(0))
        >>> assert Diagram.id(mode).boundary() \\
        ...     == (Diagram.id(Ty()), Diagram.id(Ty()))
        """
        def loops(inside):
            for box in inside.boxes:
                if isinstance(box, self.Feedback):
                    yield box
                    yield from loops(box.arg)

        collected = tuple(loops(self))
        empty = self.id(type(self.dom)())
        return tuple(
            empty.tensor(*(getattr(loop, attr) for loop in collected))
            for attr in ("state", "effect"))

    def unroll(self, n_steps: int = 1, state=None, effect=None):
        """
        Unroll the feedback loops of a diagram `n_steps` times, by
        interpreting it as a :class:`~discopy.stream.Stream`: every box maps
        to the constant stream and every :class:`Feedback` loop moves its
        memory from the wires to the memory of the stream.

        As in :meth:`~discopy.stream.Stream.unroll`, `n_steps` counts
        unrollings rather than time steps, so `unroll(0)` is one time step
        and `unroll(n)` is `n + 1` of them.

        Each loop's :attr:`Feedback.state` is plugged in its input memory
        before the first time step and its :attr:`Feedback.effect` in its
        output memory after the last one, read off by :meth:`boundary` —
        and, since they are extracted anyway, overridable per call at no
        cost. A memory whose boundary is the identity stays open, at the
        end of the domain and of the codomain.

        Parameters:
            n_steps : The number of unrollings, one fewer than the number of
                time steps.
            state : The initial state plugged in the input memory. `None`
                uses the loops' own from :meth:`boundary`, `False` the
                identity, which leaves the memory open, and a diagram with
                `cod == mem` replaces it, over the whole memory.
            effect : The final effect plugged in the output memory the same
                way, a diagram with `dom == mem`.

        A feedback loop over a swap acts as a delay line: it outputs its
        `state` at the first time step, then its previous input.

        >>> import numpy as np
        >>> from discopy.photonic.core.diagram import Diagram, mode
        >>> from discopy.photonic.core.zw import Create, Select
        >>> wait = Diagram.swap(mode, mode).feedback(
        ...     state=Create(1), effect=Select(0))
        >>> assert wait.unroll(1).dom == wait.unroll(1).cod == mode ** 2
        >>> amplitude = (Create(0, 0) >> wait.unroll(1) >> Select(1, 0)\\
        ...     ).to_tensor().eval().array
        >>> assert np.isclose(amplitude, 1)
        """
        if n_steps < 0:
            raise ValueError("n_steps must be at least 0.")
        stream_factory = monoidal_stream.Stream[self.ar]
        ty_factory = stream_factory.ob

        def to_stream(inside):
            def ar_map(box):
                if not isinstance(box, self.Feedback):
                    return box
                inner = to_stream(box.arg)
                return stream_factory(
                    inner.now, dom=ty_factory(box.dom),
                    cod=ty_factory(box.cod),
                    mem=ty_factory(box.mem) @ inner.mem)
            return monoidal.Functor(
                ob_map=lambda x: x, ar_map=ar_map,
                dom=self.ar, cod=stream_factory)(inside)

        stream = to_stream(self)
        unrolled = stream.unroll(n_steps).now
        mem = stream.mem.now
        dom = unrolled.dom[:len(unrolled.dom) - len(mem)]
        cod = unrolled.cod[:len(unrolled.cod) - len(mem)]
        initial, final = self.boundary()
        if state is not None:
            initial = self.id(mem) if state is False else state
        if effect is not None:
            final = self.id(mem) if effect is False else effect
        return self.id(dom) @ initial >> unrolled >> self.id(cod) @ final

    def one_step(self):
        """
        The feedback normal form: one time step with every loop opened, from
        `dom @ mem` to `cod @ mem`, with no :class:`Feedback` box left and
        the memory at the boundary.

        It is `unroll(0, state=False, effect=False)`: zero unrollings is
        one time step, and `False` opens both boundaries, leaving the
        memory on the wires rather than plugging it.

        >>> from discopy.photonic.core.diagram import Diagram, mode
        >>> from discopy.photonic.core.zw import Create
        >>> step = Diagram.swap(mode, mode)
        >>> assert step.feedback().one_step() == step
        >>> assert step.feedback(state=Create(1)).one_step() == step
        """
        return self.unroll(0, state=False, effect=False)


class Feedback(hypergraph.Box):
    """
    A feedback loop connecting the last `mem` outputs of `arg` back to its
    last `mem` inputs, one time step later, with a `state` plugged in its
    input memory before the first step and an `effect` in its output memory
    after the last, see :meth:`Diagram.unroll`.

    Both boundaries are always defined: `None` is an input spelling, not a
    stored value, resolved by :meth:`default_state` and :meth:`default_effect`.

    Example
    -------
    >>> from discopy.photonic.core.diagram import Diagram, mode
    >>> from discopy.photonic.core.zw import Create
    >>> loop = Diagram.swap(mode, mode).feedback(state=Create(1))
    >>> assert eval(repr(loop), Diagram.environment()) == loop
    >>> assert loop.delay().delay(-1) == loop
    """
    @property
    def has_dagger(self) -> bool:
        """
        Whether the feedback has the default state and effect, see
        :meth:`dagger`.

        >>> from discopy.photonic.core.diagram import Diagram, mode
        >>> from discopy.photonic.core.zw import Create
        >>> assert Diagram.swap(mode, mode).feedback().has_dagger
        >>> assert not Diagram.swap(mode, mode).feedback(
        ...     state=Create(1)).has_dagger
        """
        return self.is_default()

    serialised_attrs = (
        "*args", "dom", "cod", "mem", "state", "effect", "left")

    @classmethod
    def default_state(cls, mem):
        """ The identity on `mem`, i.e. an open input memory wire. """
        return cls.ar.id(mem)

    @classmethod
    def default_effect(cls, mem):
        """ The identity on `mem`, i.e. an open output memory wire. """
        return cls.ar.id(mem)

    def __init__(self, arg, dom=None, cod=None, mem=None,
                 state=None, effect=None, left=False):
        if left:
            raise AxiomError(messages.WRONG_SIDE.format(
                False, factory_name(type(self)), left))
        mem = arg.cod[-1:] if mem is None else mem
        dom = arg.dom[:len(arg.dom) - len(mem)] if dom is None else dom
        cod = arg.cod[:len(arg.cod) - len(mem)] if cod is None else cod
        if (arg.dom, arg.cod) != (dom @ mem, cod @ mem):
            raise AxiomError(
                f"{arg} is not a diagram from {dom @ mem} to {cod @ mem}")
        self.mem, self.left = mem, left
        self.state = self.default_state(mem) if state is None else state
        self.effect = self.default_effect(mem) if effect is None else effect
        if self.state.cod != mem:
            raise AxiomError(
                f"{self.state} is not a state on the memory {mem}")
        if self.effect.dom != mem:
            raise AxiomError(
                f"{self.effect} is not an effect on the memory {mem}")
        self.args = (arg, )
        super().__init__(str(self), dom, cod, args=(arg, ),
                         method="feedback_operator")

    def is_default(self) -> bool:
        """
        Whether the state and the effect are the defaults of the memory.

        >>> from discopy.photonic.core.diagram import Diagram, mode
        >>> from discopy.photonic.core.zw import Create
        >>> assert Diagram.swap(mode, mode).feedback().is_default()
        >>> assert not Diagram.swap(mode, mode).feedback(
        ...     state=Create(1)).is_default()
        """
        return (self.state, self.effect) == (
            self.default_state(self.mem), self.default_effect(self.mem))

    def setoid(self):
        """
        A loop is decided by its memory, its state and its effect too, not
        by their strings in its name: two loops whose states have one name
        and unroll to different diagrams are different.

        >>> from discopy.photonic.core.diagram import Box, Diagram, Ty, mode
        >>> swap = Diagram.swap(mode, mode)
        >>> s, t = Box("s", Ty(), mode), Box("s", Ty(), mode, data=1)
        >>> assert swap.feedback(state=s) != swap.feedback(state=t)
        """
        return super().setoid() + (
            self.mem, self.state.setoid(), self.effect.setoid())

    def __str__(self):
        args = "" if self.mem == self.arg.cod[-1:] else f"mem={self.mem}"
        for attr in ("state", "effect"):
            boundary = getattr(self, attr)
            if boundary != getattr(self, f"default_{attr}")(self.mem):
                prefix = ", " if args else ""
                args += f"{prefix}{attr}={boundary}"
        return f"({self.arg}).feedback({args})"

    def __repr__(self):
        args = f"{repr(self.arg)}, mem={repr(self.mem)}"
        for attr in ("state", "effect"):
            boundary = getattr(self, attr)
            if boundary != getattr(self, f"default_{attr}")(self.mem):
                args += f", {attr}={repr(boundary)}"
        return f"{type(self).__name__}({args})"

    def to_tree(self) -> dict:
        """ The tree of a feedback: its arg, boundary, memory and ends. """
        return {"factory": factory_name(type(self)), **{
            attr: getattr(self, attr).to_tree() for attr in (
                "arg", "dom", "cod", "mem", "state", "effect")}}

    @classmethod
    def from_tree(cls, tree: dict):
        """ The feedback read back from :meth:`to_tree`. """
        arg, dom, cod, mem, state, effect = (
            from_tree(tree[attr]) for attr in (
                "arg", "dom", "cod", "mem", "state", "effect"))
        return cls(arg, dom=dom, cod=cod, mem=mem, state=state, effect=effect)

    def dagger(self):
        """
        The :class:`Feedforward` of the dagger of `arg`, for a feedback with
        the default state and effect, since a feedforward has neither.

        >>> from discopy.photonic.core.diagram import Box, bit, mode
        >>> f = Box("f", bit @ mode, mode @ mode)
        >>> assert f.feedback().dagger() == f.ar.Feedforward(f.dagger())
        >>> assert f.feedback().dagger().dagger() == f.feedback()
        """
        if not self.is_default():
            raise NotImplementedError(
                "The dagger of a feedback loop with a state or an effect "
                "is not defined.")
        return self.ar.Feedforward(self.arg.dagger(), mem=self.mem)

    def delay(self, n_steps=1):
        """
        The feedback of the delayed diagram, its memory, state and effect
        delayed with it (next#747).

        >>> from discopy.photonic.core.diagram import Diagram, Spider, bit
        >>> X = bit
        >>> loop = (Spider(1, 1, X) @ X >> Diagram.swap(X, X)).feedback()
        >>> assert loop.delay().dom == X.delay()
        >>> assert loop.delay().arg == loop.arg.delay()
        >>> assert loop.delay(2).delay(-2) == loop
        """
        return type(self)(*(x.delay(n_steps) for x in (
            self.arg, self.dom, self.cod, self.mem, self.state, self.effect)))

    def to_drawing(self):
        """
        The drawing of `arg` with its memory traced, with the `state` drawn
        as a box at the start of the memory wire and the `effect` as a box at
        its end, each where it is not the default, so that loops which unroll
        differently draw differently. Each is labelled by its name, as a box
        is, or by its string when it is a composite.

        >>> from discopy.photonic.core.diagram import Diagram, mode
        >>> from discopy.photonic.core.zw import Create
        >>> loop = lambda state: Diagram.swap(mode, mode).feedback(state=state)
        >>> assert loop(Create(1)).to_drawing() != loop(None).to_drawing()
        """
        factory, mem = type(self.arg), self.mem
        start, end = (
            factory.id(mem)
            if boundary == getattr(self, f"default_{attr}")(mem)
            else factory.Box(
                getattr(boundary, "name", str(boundary)), mem, mem)
            for attr, boundary in (("state", self.state),
                                   ("effect", self.effect)))
        body = factory.id(self.dom) @ start >> self.arg\
            >> factory.id(self.cod) @ end
        return body.to_drawing().trace(len(mem))


class Feedforward:
    """
    A feedforward of stateful diagrams, the dagger of a :class:`Feedback`,
    with its memory on the right, the one side a stateful loop has.

    Example
    -------
    >>> from hypothesis import find
    >>> from discopy.photonic.core.diagram import Diagram
    >>> ff = find(Diagram.Feedforward.strategy(), lambda box: True)
    >>> assert not ff.left and ff.arg.dom == ff.dom @ ff.mem
    """
    fed_back = staticmethod(hypergraph.Trace.fed_back)

    def __init__(self, arg, dom=None, cod=None, mem=None, left=False):
        if left:
            raise AxiomError(messages.WRONG_SIDE.format(
                False, factory_name(type(self)), left))
        hypergraph.Feedforward.__init__(self, arg, dom, cod, mem)

    @classmethod
    # pylint: disable-next=arguments-differ  # drawn with no boundary
    def strategy(cls, *, types=None):
        """
        Generate the feedforward of a free box over an atomic memory, on
        the right.
        """
        from hypothesis import strategies as st

        types = cls.ob.strategy() if types is None else types

        def feedforwards(args):
            mem, dom, cod = args
            arg_dom, arg_cod = cls.arg_boundary(dom, cod, mem, False)
            return cls.ar.Box.strategy(
                types=types, dom=arg_dom, cod=arg_cod).map(
                    lambda arg: cls(arg, mem=mem))

        return st.tuples(
            cls.atomic_strategy(types), types, types).flatmap(feedforwards)


class Functor:
    """
    A functor of stateful diagrams, which maps a :class:`Feedback` into a
    stateful codomain to the feedback of the image of its argument, with the
    images of its boundaries.

    Example
    -------
    >>> from discopy.photonic.core.diagram import Diagram, Functor, mode
    >>> from discopy.photonic.core.zw import Create
    >>> loop = Diagram.swap(mode, mode).feedback(state=Create(1))
    >>> assert Functor(lambda x: x, lambda f: f)(loop) == loop
    """
    def __call__(self, other):
        if isinstance(other, Feedback) and isinstance(self.cod, type)\
                and issubclass(self.cod, Diagram):
            return self(other.arg).feedback(
                dom=self(other.dom), cod=self(other.cod), mem=self(other.mem),
                state=self(other.state), effect=self(other.effect))
        return super().__call__(other)
