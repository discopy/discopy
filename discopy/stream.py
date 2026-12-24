"""
The feedback category of monoidal streams over a symmetric monoidal category.

We adapted the definition of intensional streams from :cite:t:`DiLavoreEtAl22`.

Summary
-------

.. autosummary::
    :template: class.rst
    :nosignatures:
    :toctree:

    Ty
    Stream

Feedback
--------

Monoidal streams form a feedback category as follows:

>>> from discopy import feedback
>>> from discopy.monoidal import Equation
>>> X, Y, M = map(feedback.monoidal.Ty, "XYM")
>>> f = feedback.monoidal.Box("f", X @ M.delay(), Y @ M)
>>> fb = f.feedback()

>>> FX, FY, FM = [Ty.sequence(symmetric.Ty(name)) for name in "XYM"]
>>> Ff = Stream.sequence("f", FX @ FM.delay(), FY @ FM)

>>> F = feedback.monoidal.Functor(ob_map={X: FX, Y: FY, M: FM}, ar_map={f: Ff},
...                      cod=Stream)

>>> from discopy.drawing import side_by_side
>>> side_by_side(fb, F(fb).unroll(2).now, symbol="$\\\\mapsto$").draw(
...     doctest="docs/_static/stream/feedback-to-stream.svg")

.. image:: /_static/stream/feedback-to-stream.svg
    :align: center

Dataflow
--------

The diagrams of :mod:`~discopy.dataflow`, e.g. the Fibonacci sequence and a
random walk, are interpreted as streams, their head and tail those of
:class:`Ty` and their followed-by the identity.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import cache

from discopy import messages, monoidal, symmetric, testable
from discopy.abc import (
    ComarkovCategory, DataflowCategory, DelayCategory, FeedbackCategory,
    MarkovCategory, Monoid, SymmetricCategory)
from discopy.testable import TestableGeneric
from discopy.python import finset
from discopy.utils import (
    AxiomError,
    Subscript, assert_isinstance, unbiased, inductive, classproperty,
    factory_name, rebuild_named_generic)


@dataclass
class Ty[base](Monoid, TestableGeneric):
    """
    A stream of types from some underlying class `base`.

    Parameters:
        now (base) : The value of the stream at time step zero.
        _later (Optional[Callable[[], Ty[base]]]) :
            A thunk for the tail of the stream, constant by default.

    Note
    ----
    Equality on a stream is **intensional**: a stream is a coinductive type,
    equality on one is undecidable in general, so `==` compares `now` and
    the thunk :attr:`_later`, and two thunks are equal only where Python
    says so — two lambdas never are, however alike their code, while a
    class and a bound method of one function are the same callable every
    time. Two streams are equal when they hold equal tails, not when they
    unfold to the same types, so a factory that closes a fresh lambda over
    its arguments gives a stream equal to itself and to nothing built
    beside it:

    >>> X = symmetric.Ty("X")
    >>> assert Ty(X) == Ty(X)
    >>> assert Ty.singleton(X) == Ty.singleton(X)
    >>> assert Ty.sequence(X) != Ty.sequence(X)
    >>> assert Ty(X).delay() != Ty(X).delay()

    The two that are equal are so for a reason each: a constant stream has
    no thunk at all, and :meth:`singleton` passes the class itself rather
    than a lambda wrapping it. A caller who passes one thunk to two streams
    gets the same, which is the only way to build an equal pair by hand. It
    is also why :meth:`__repr__` carries the address of a lambda, which is
    the same non-determinism that the determinism of `STYLE.md` rules out.

    To compare two streams built independently, :meth:`unroll` as far as
    you mean to look and compare the `now` of the result, which is what the
    `eq_up_to_n` of the module docstring does:

    >>> assert Ty.sequence(X).unroll(3).now == Ty.sequence(X).unroll(3).now
    """
    base = symmetric.Ty  # The underlying class of types.

    now: base
    _later: Callable[[], Ty[base]] | None = None

    @classmethod
    def checked_params(cls) -> tuple:
        """
        The underlying class of types, so that the property matrix checks
        the monoid of streams of them.

        >>> from discopy import symmetric
        >>> assert Ty.checked_params() == (symmetric.Ty, )
        """
        return (cls.base, )

    @classmethod
    def Equation(cls, *terms: Ty, **params) -> testable.Equation:
        """
        The equation of a law of the monoid of stream types, compared up to
        :data:`STEPS` steps, see :func:`up_to_steps`, as
        :meth:`Stream.Equation` is.

        >>> X = Ty.sequence("X")
        >>> assert Ty.Equation(X @ Ty(), X) and not Ty.Equation(X, X @ X)
        """
        return testable.Equation(*terms, **params, up_to=up_to_steps)

    def __init__(
            self, now: base | None = None,
            _later: Callable[[], Ty[base]] | None = None):
        self.now = self.base() if now is None else self.base.cast(now)
        self._later = _later

    def __repr__(self):
        _later = "" if self.is_constant else f", _later={repr(self._later)}"
        return factory_name(type(self)) + f"({repr(self.now)}{_later})"

    @property
    def later(self):
        """ The tail of a stream, or `self` if :meth:`is_constant`. """
        return self if self._later is None else self._later()

    @property
    def head(self) -> Ty:
        """ The :meth:`singleton` over the first time step. """
        return self.singleton(self.now)

    tail = later

    @property
    def is_constant(self) -> bool:
        """ Whether a stream of type is constant. """
        return self._later is None

    @property
    def is_atomic(self) -> bool:
        """
        Whether a stream of types is a generator, i.e. constant and atomic.

        >>> X = symmetric.Ty("X")
        >>> assert Ty(X).is_atomic and not Ty(X @ X).is_atomic
        >>> assert not Ty.sequence(X).is_atomic
        """
        return self.is_constant and self.now.is_atomic

    @classmethod
    def singleton(cls, x: base) -> Ty:
        """
        Constructs the stream with `x` now and the empty stream later.

        >>> XY = Ty.singleton(symmetric.Ty("X", "Y"))
        >>> for x in [XY.now, XY.later.now, XY.later.later.now]: print(x)
        X @ Y
        Ty()
        Ty()
        """
        return cls(now=x, _later=cls)

    @inductive
    def delay(self) -> Ty:
        """
        Delays a stream of types by pre-pending with the unit.

        >>> XY = Ty(symmetric.Ty("X", "Y")).delay()
        >>> for x in [XY.now, XY.later.now, XY.later.later.now]: print(x)
        Ty()
        X @ Y
        X @ Y
        """
        return type(self)(self.base(), lambda: self)

    d = property(lambda self: self.delay())

    @classmethod
    def sequence(cls, x: base, n_steps: int = 0) -> Ty:
        """
        Constructs the stream `x0`, `x1`, etc.

        >>> XY = Ty.sequence(symmetric.Ty("X", "Y"))
        >>> for x in [XY.now, XY.later.now, XY.later.later.now]: print(x)
        X0 @ Y0
        X1 @ Y1
        X2 @ Y2
        """
        x = cls.base.cast(x)
        now = cls.base().tensor(*(cls.base(f"{obj}{n_steps}") for obj in x))
        return cls(now, _later=lambda: cls.sequence(x, n_steps + 1))

    @inductive
    def unroll(self) -> Ty:
        """
        Unroll a stream `x0, x1, x2, x3, ...` to `x0 @ x1, x2, x3, ...`.

        >>> U = Ty.sequence("X").unroll()
        >>> for x in [U.now, U.later.now, U.later.later.now]: print(x)
        X0 @ X1
        X2
        X3
        """
        return type(self)(self.now @ self.later.now, lambda: self.later.later)

    @unbiased
    def tensor(self, other: Ty) -> Ty:
        """
        The tensor of streams of types is computed pointwise.

        >>> X, Y = map(Ty.sequence, "XY")
        >>> XY = X @ Y
        >>> for x in [XY.now, XY.later.now, XY.later.later.now]: print(x)
        X0 @ Y0
        X1 @ Y1
        X2 @ Y2
        """
        if not isinstance(other, Ty):
            return NotImplemented
        _later = None if self.is_constant and other.is_constant else (
            lambda: self.later.tensor(other.later))
        return type(self)(self.now @ other.now, _later)

    def last(self, n: int) -> Ty:
        """
        The last ``n`` objects of a stream of types, at every time step.

        >>> XY = Ty.sequence(symmetric.Ty("X", "Y")).last(1)
        >>> for x in [XY.now, XY.later.now]: print(x)
        Y0
        Y1
        """
        if not 0 <= n <= len(self.now):
            raise ValueError(messages.NOT_SPLITTABLE.format(n, self.now))
        if not n:
            return type(self)()
        now = self.now[len(self.now) - n:]
        return type(self)(now, None if self.is_constant else (
            lambda: self.later.last(n)))

    def without(self, suffix: Ty) -> Ty:
        """
        A stream of types less a suffix, at every time step.

        >>> X, Y = map(Ty.sequence, "XY")
        >>> X_ = (X @ Y.delay()).without(Y.delay())
        >>> for x in [X_.now, X_.later.now]: print(x)
        X0
        X1
        """
        if self.now[len(self.now) - len(suffix.now):] != suffix.now:
            raise ValueError(messages.NOT_SPLITTABLE.format(suffix, self))
        now = self.now[:len(self.now) - len(suffix.now)]
        return type(self)(now, None if self.is_constant and suffix.is_constant
                          else lambda: self.later.without(suffix.later))

    @classmethod
    def generator_strategy(cls):
        """
        Generate the sequence of one named object: one object per time step
        is what an atom of a stream of types is, there being no object that
        stands still.

        >>> atom = Ty.generator_strategy().example()
        >>> assert len(atom.now) == 1 and not atom.is_constant
        """
        from hypothesis import strategies as st

        return st.sampled_from(testable.GENERATORS).map(
            lambda name: cls.sequence(cls.base(name)))

    @classmethod
    # pylint: disable-next=unused-argument  # a monoid has no boundary
    def strategy(cls, dom=None, cod=None):
        """
        Generate a stream of types of at most three wires per step, built
        one of the four ways that differ in their tail: constant, a
        :meth:`singleton`, a :meth:`sequence`, and the :meth:`delay` of a
        constant one.

        >>> assert Ty.strategy().example().unroll(2) is not None
        """
        from hypothesis import strategies as st

        types = st.lists(st.sampled_from(testable.GENERATORS), max_size=3).map(
            lambda names: cls.base().tensor(*map(cls.base, names)))
        return st.one_of(
            types.map(cls),
            types.map(cls.singleton),
            types.map(cls.sequence),
            types.map(lambda x: cls(x).delay()))

    __matmul__ = symmetric.Ty.__matmul__
    __pow__ = monoidal.List.__pow__


NO_TREE = messages.NO_TREE_STREAM

STEPS = 3
""" How many steps of a stream :func:`up_to_steps` compares. """


def up_to_steps(term: "Ty | Stream | tuple"):
    """
    The first :data:`STEPS` steps of a stream, as one arrow of the
    underlying category when it has one, else as one type: the stream
    unrolled that far, its `now` taken and quotiented by the equation of
    the underlying category. A tuple of them is read each, as a law of
    :class:`~discopy.abc.DataflowCategory` states an object and a morphism
    at once.

    This is the relation a law of streams is read with, see
    :meth:`Stream.Equation`. Equality on a stream is intensional,
    see :class:`Ty`, so a law stated with `==` would be false of any two
    terms built separately and say nothing about the law. It is what the
    module docstring states by hand with its own ``eq_up_to_n``, with the
    quotient of the underlying category on top, which is what makes
    associativity of composition hold: it holds up to the axioms of
    symmetric categories, i.e. up to the isomorphism of hypergraphs.

    >>> X, Y = map(Ty.sequence, "XY")
    >>> f = Stream.sequence("f", X, Y)
    >>> assert up_to_steps(Stream.id(X) >> f) == up_to_steps(f)
    >>> assert up_to_steps(Stream.id(X)) != up_to_steps(f)
    >>> assert up_to_steps((X, f)) == (up_to_steps(X), up_to_steps(f))
    """
    if isinstance(term, tuple):
        return tuple(map(up_to_steps, term))
    unrolled = term.unroll(STEPS).now
    category = getattr(type(term), "category", None)
    return unrolled if category is None\
        else testable.quotient(category, unrolled)


def steps(typ: Ty) -> tuple:
    """
    The first :data:`STEPS` steps of a stream of types after the one now,
    as a tuple of types of the underlying class: how
    :meth:`Stream.ob_equation` compares objects, the same steps
    :func:`up_to_steps` compares arrows over, one type a step.

    >>> X = symmetric.Ty("X")
    >>> assert Ty.sequence(X) != Ty.sequence(X)
    >>> assert steps(Ty.sequence(X)) == steps(Ty.sequence(X))
    >>> assert steps(Ty(X).delay()) != steps(Ty(X))
    """
    result = [typ.now]
    for _ in range(STEPS):
        typ = typ.later
        result.append(typ.now)
    return tuple(result)


MEMORY = "memory"
""" The name of the boxes :func:`up_to_memory` closes the memory with. """


class Memory:  # pylint: disable=too-few-public-methods  # a subscript only
    """
    The boxes :func:`up_to_memory` closes the memory with: ``Memory[B]`` is
    a subclass of the boxes ``B`` of the underlying category, built once and
    pickled by its subscript, as a :class:`~discopy.utils.NamedGeneric` is. A
    box compares its class, so no box a user builds is read as one of them.

    >>> import pickle
    >>> from discopy import monoidal, stream
    >>> box = Memory[symmetric.Box](MEMORY, *2 * [symmetric.Ty("X")])
    >>> assert box != symmetric.Box(MEMORY, *2 * [symmetric.Ty("X")])
    >>> assert eval(repr(box)) == box == pickle.loads(pickle.dumps(box))
    """
    def __class_getitem__(cls, box_factory: type | tuple) -> type:
        box_factory, = box_factory if isinstance(box_factory, tuple)\
            else (box_factory, )
        return subclass(cls, box_factory)


@cache
def subclass(memory: type, box_factory: type) -> type:
    """ The class ``Memory[box_factory]``, see :class:`Memory`. """
    def __reduce__(self):
        func, args, *rest = super(result, self).__reduce__()
        return (func, args, *rest) if not args or args[0] is not result\
            else (rebuild_named_generic, (func, memory, (
                Subscript.encode(box_factory), ), args[1:]), *rest)

    name = f"{memory.__name__}[{factory_name(box_factory)}]"
    result = type(name, (box_factory, ), {
        "__module__": __name__, "__qualname__": name,
        "__reduce__": __reduce__})
    return result


def up_to_memory(term: Stream):
    """
    The first :data:`STEPS` steps of a stream up to a permutation of its
    memory wires, in and out: what a law of streams whose two sides feed
    back the same memory in another order is read with, e.g. the
    interchanger of the module docstring, which :func:`up_to_steps` tells
    apart.

    It is :func:`up_to_steps` with each memory wire of the unrolled `now`
    closed by a :class:`Memory` box, a state in and an effect out: the
    isomorphism of hypergraphs forgets the order of boxes, so two terms are
    equal when a permutation of the memory of one gives the other. Over a
    category with no boxes, e.g. :class:`~discopy.python.Function`, it is
    :func:`up_to_steps`, the memory in order.

    >>> X, Y, M, N = map(Ty.sequence, "XYMN")
    >>> f, g = Stream.sequence("f", X, X, M), Stream.sequence("g", Y, Y, N)
    >>> h, k = Stream.sequence("h", X, X, N), Stream.sequence("k", Y, Y, M)
    >>> LHS, RHS = f @ g >> h @ k, (f >> h) @ (g >> k)
    >>> assert up_to_steps(LHS) != up_to_steps(RHS)
    >>> assert up_to_memory(LHS) == up_to_memory(RHS)
    >>> assert up_to_memory(f @ h) != up_to_memory(h @ f)
    """
    category = type(term).category
    if getattr(category, "Box", None) is None:
        return up_to_steps(term)
    box = Memory[category.Box]
    unrolled = term.unroll(STEPS)
    now, unit = unrolled.now, category.ob()
    n_dom = len(now.dom) - len(unrolled.mem_dom)
    n_cod = len(now.cod) - len(unrolled.mem_cod)
    states = [box(MEMORY, unit, now.dom[i:i + 1])
              for i in range(n_dom, len(now.dom))]
    effects = [box(MEMORY, now.cod[i:i + 1], unit)
               for i in range(n_cod, len(now.cod))]
    closed = category.id(now.dom[:n_dom]).tensor(*states) >> now\
        >> category.id(now.cod[:n_cod]).tensor(*effects)
    return testable.quotient(category, closed)


@dataclass
class Stream[category](SymmetricCategory, DataflowCategory, TestableGeneric):
    """
    Monoidal streams over an underlying `category`.

    Parameters:
        now (category) : The value of the stream at time step zero.
        dom (Optional[Ty[category.ob]]) :
            The domain of the stream, the constant `now.dom` when not given.
        cod (Optional[Ty[category.ob]]) :
            The codomain of the stream, the constant `now.cod` when not given.
        mem (Optional[Ty[category.ob]]) :
            The memory of the stream, the constant empty type by default.
        _later (Optional[Callable[[], Stream[category]]]) :
            A thunk for the tail of the stream, constant by default.

    Example
    -------
    >>> from discopy import python
    >>> T, S = Ty[python.Ty], Stream[python.Function]
    >>> x, y, m = int, bool, str
    >>> now = python.Function(lambda n: (bool(n % 2), str(n)), x, (y, m))
    >>> dom, cod, mem = T(x), T(y), T(m).delay()
    >>> later = S(lambda n, s: (bool(n % 2), f"{s} {n}"), dom, cod, mem.later)
    >>> f = S(now, dom, cod, mem, lambda: later)
    >>> f.unroll(2).now(1, 2, 3)
    (True, False, True, '1 2 3')
    >>> assert (S(now).dom, S(now).cod) == (T(now.dom), T(now.cod))

    Note
    ----
    The parameters should satisfy the following conditions:

    >>> assert now.dom == dom.now @ mem.now
    >>> assert now.cod == cod.now @ mem.later.now

    >>> assert dom.later.now == later.dom.now
    >>> assert cod.later.now == later.cod.now
    >>> assert mem.later.now == later.mem.now

    Equality on a stream of arrows is intensional for the same reason as on
    a stream of types, see :class:`Ty`, with :meth:`singleton` passing
    :meth:`id` — a bound method, so a fresh object each time but an equal
    one — where :meth:`Ty.singleton` passes the class:

    >>> f = symmetric.Box("f", symmetric.Ty("X"), symmetric.Ty("X"))
    >>> X, Y = Ty.sequence(symmetric.Ty("X")), Ty.sequence(symmetric.Ty("Y"))
    >>> assert Stream(f) == Stream(f)
    >>> assert Stream.singleton(f) == Stream.singleton(f)
    >>> assert Stream.id(X) != Stream.id(X)
    >>> assert Stream.sequence("f", X, Y) != Stream.sequence("f", X, Y)

    So a law of a feedback category is read on streams up to a finite number
    of steps, which is what :func:`up_to_steps` computes and
    :meth:`Equation` compares.

    .. rubric:: Interchange permutes the memories

    The two sides of an interchange keep the same memories in a different
    order:

    >>> from discopy.drawing import side_by_side
    >>> X, Y, Z, M, N = map(Ty.sequence, "XYZMN")
    >>> f = Stream.sequence("f", X, Y, M)
    >>> g = Stream.sequence("g", Y, Z, N)
    >>> x_, y_, z_, m_, n_ = [
    ...     Ty.sequence(symmetric.Ty(name + "'")) for name in "xyzmn"]
    >>> f_ = Stream.sequence("f'", x_, y_, m_)
    >>> g_ = Stream.sequence("g'", y_, z_, n_)

    >>> LHS, RHS = f @ f_ >> g @ g_, (f >> g) @ (f_ >> g_)
    >>> side_by_side(LHS.now, RHS.now, symbol="$\\\\sim$").draw(figsize=(8, 6),
    ...     doctest="docs/_static/stream/feedback-interchanger.svg")

    .. image:: /_static/stream/feedback-interchanger.svg
        :align: center

    >>> pi, id_dom = (0, 1, 2, 4, 3, 5), symmetric.Id(LHS.now.dom)
    >>> assert symmetric.Equation(
    ...     LHS.now, id_dom.permute(*pi) >> RHS.now.permute(*pi))
    """
    @classmethod
    def checked_params(cls) -> tuple:
        """
        The underlying category, so that the property matrix checks streams
        over it: a law is read up to :data:`STEPS` steps, see
        :meth:`Equation`, a boundary too, see :meth:`ob_equation`,
        and the five laws whose sides feed back the same memory in another
        order up to a permutation of it, see :func:`up_to_memory`
        (`#533 <https://github.com/rel-int/discopy-next/issues/533>`_).
        """
        return (cls.category, )

    @classmethod
    def levels(cls, category=None) -> tuple[type, ...]:
        """
        The levels of ``category`` that streams over it are a category of,
        i.e. those below Markov and comarkov categories that streams
        implement, swapping and copying step by step: not its trace, since
        the feedback of a stream delays.

        >>> from discopy import abc, copydiscard, python
        >>> assert issubclass(Stream[copydiscard.Diagram], abc.MarkovCategory)
        >>> assert not issubclass(
        ...     Stream[python.Function], abc.ComarkovCategory)
        """
        levels = [level for level in getattr(category, "__mro__", ())
                  if level.__module__ == "discopy.abc"
                  and (issubclass(MarkovCategory, level)
                       or issubclass(ComarkovCategory, level))
                  and not issubclass(cls, level)
                  and all(hasattr(cls, method)
                          for method in level.__abstractmethods__)]
        return tuple(level for level in levels if not any(
            other is not level and issubclass(other, level)
            for other in levels))

    category = symmetric.Diagram
    ob = classproperty(lambda cls: Ty[cls.category.ob])

    now: category
    dom: Ty
    cod: Ty
    mem: Ty
    _later: Callable[[], Stream[category]] | None = None

    later, is_constant = Ty.later, Ty.is_constant
    tail = Ty.tail

    @property
    def head(self) -> Stream:
        """
        The :meth:`singleton` over the first time step, where the memory it
        writes is discarded, so that the head is a functor: it raises in a
        category with no discard, e.g. symmetric, when that memory is not
        the unit, as in Di Lavore et al. (2022), where dataflow is Markov.

        Example
        -------
        >>> from discopy import copydiscard
        >>> S = Stream[copydiscard.Diagram]
        >>> x, m = [S.ob.sequence(copydiscard.Ty(n)) for n in "xm"]
        >>> f = S.sequence("f", x, x, m.delay())
        >>> print(f.head.now)
        f0 >> Cofunction(x0 @ m0, [0])
        >>> assert (f.head.dom, f.head.cod) == (x.head, x.head)
        >>> x, m = [Ty.sequence(symmetric.Ty(n)) for n in "xm"]
        >>> Stream.sequence("g", x, x, m.delay()).head
        Traceback (most recent call last):
        ...
        discopy.utils.AxiomError: A stream whose first step g0 writes the \
memory m0 has no head: symmetric.Diagram cannot discard it.

        A stream whose first step reads a memory has no head either, since
        nothing before it writes that memory:

        >>> Stream.sequence("h", x, x, m).head
        Traceback (most recent call last):
        ...
        discopy.utils.AxiomError: A stream whose first step h0 reads the \
memory m0 has no head: no step before it writes that memory.
        """
        now, mem = self.now, self.mem.later.now
        if self.mem.now:
            raise AxiomError(
                messages.STREAM_HEAD_MEMORY.format(now, self.mem.now))
        if mem:
            if not issubclass(self.category, MarkovCategory):
                raise AxiomError(messages.STREAM_HEAD.format(
                    now, mem, factory_name(self.category)))
            now = now >> self.cod.now @ self.category.discard(mem)
        return self.singleton(now)

    looping = FeedbackCategory.looping.failing(messages.STREAM_SLIDING)
    interchanging = FeedbackCategory.interchanging.modulo(up_to_memory)
    scalar_sliding = SymmetricCategory.scalar_sliding.modulo(up_to_memory)
    braid_sliding = SymmetricCategory.braid_sliding.modulo(
        up_to_memory)
    strength = FeedbackCategory.strength.modulo(up_to_memory)
    tightening = FeedbackCategory.tightening.modulo(up_to_memory)
    wait_naturality = DelayCategory.wait_naturality.failing(
        messages.STREAM_WAIT)

    @classmethod
    def wait(cls, dom: Ty) -> Stream:
        """
        The wait on a stream of types, the feedback of its swap with its
        delay, as in :class:`~discopy.abc.SymmetricFeedbackCategory`.

        Parameters:
            dom : The stream of types to wait on.
        """
        return cls.swap(dom, dom.delay()).feedback(
            dom=dom, cod=dom.delay(), mem=dom)

    @classmethod
    def ob_equation(cls, *objects: Ty) -> testable.Equation:
        """
        The equation of objects, compared over their first :data:`STEPS`
        steps after now, see :func:`steps`: `==` on a stream of types is
        intensional, so the boundary of a term would be equal to no object
        built beside it.

        >>> X = symmetric.Ty("X")
        >>> assert Stream.ob_equation(Ty.sequence(X), Ty.sequence(X))
        >>> assert not Stream.ob_equation(Ty.sequence(X), Ty(X))
        """
        return testable.Equation(*objects, up_to=steps)

    @classmethod
    def Equation(cls, *terms: Stream, **params) -> testable.Equation:
        """
        The equation of a law, compared up to :data:`STEPS` steps of each
        term, see :func:`up_to_steps`: `==` on a stream is intensional, so
        a law compared on the nose would be false of any two terms built
        separately.

        >>> X, Y = map(Ty.sequence, "XY")
        >>> f = Stream.sequence("f", X, Y)
        >>> assert Stream.Equation(f @ Stream.id(), f)
        >>> assert not Stream.Equation(f, Stream.id(X))
        """
        return testable.Equation(*terms, **params, up_to=up_to_steps)

    @classmethod
    # pylint: disable-next=arguments-differ  # the three it implements
    def strategy(cls, *, dom=None, cod=None, mem=None):
        """
        Generate a stream of boxes over a drawn memory, see
        :meth:`sequence`: one box per time step is the free feedback
        category the laws quantify over, and the memory is what makes a
        stream more than a stream of arrows.

        Parameters:
            dom : The domain of the stream, drawn when not given.
            cod : The codomain of the stream, drawn when not given.
            mem : The memory of the stream, drawn when not given.

        >>> f = Stream.strategy().example()
        >>> assert f.check_later() is None and f.unroll(STEPS) is not None
        """
        from hypothesis import strategies as st

        @st.composite
        def streams(draw):
            source = draw(cls.ob.strategy()) if dom is None else dom
            target = draw(cls.ob.strategy()) if cod is None else cod
            memory = draw(cls.ob.strategy()) if mem is None else mem
            name = draw(st.sampled_from(testable.GENERATORS))
            return cls.sequence(name, source, target, memory)
        return streams()

    def __init__(
            self, now: category,
            dom: Ty | None = None,
            cod: Ty | None = None,
            mem: Ty | None = None,
            _later: Callable[[], Stream[category]] | None = None):
        if dom is None or cod is None:
            if mem is not None or _later is not None:
                raise ValueError(
                    "Cannot have mem or _later if dom or cod is None.")
        dom = self.ob(now.dom) if dom is None else dom
        cod = self.ob(now.cod) if cod is None else cod
        mem = self.ob() if mem is None else mem
        for typ in (dom, cod, mem):
            assert_isinstance(typ, Ty)
        if not isinstance(now, self.category):
            now = self.category(
                now,  # ty: ignore[invalid-argument-type]
                dom.now @ mem.now, cod.now @ mem.later.now)
        if now.dom != dom.now @ mem.now:
            raise AxiomError(f"{dom.now @ mem.now} != {now.dom}")
        if now.cod != cod.now @ mem.later.now:
            raise AxiomError(f"{cod.now @ mem.later.now} != {now.cod}")
        if _later is None:
            if not all(x.is_constant for x in [dom, cod, mem]):
                raise ValueError(
                    "Constant streams should have constant dom, cod and mem")
        self.dom, self.cod, self.mem = dom, cod, mem
        self.now, self._later = now, _later

    def to_tree(self) -> dict:
        """
        A stream has no tree, see :func:`~discopy.utils.dumps`.

        >>> from discopy.utils import dumps
        >>> dumps(Stream.sequence("f", Ty("X"), Ty("X")))
        Traceback (most recent call last):
        ...
        TypeError: A stream has no tree: its later is what a Python \
callable returns or, for a constant stream, itself, which JSON cannot hold.
        """
        raise TypeError(NO_TREE)

    def check_later(self):
        """ Check that later has consistent domain, codomain and memory. """
        later = self.later
        assert_isinstance(later, type(self))
        assert self.dom.later.now == later.dom.now
        assert self.cod.later.now == later.cod.now
        assert self.mem.later.now == later.mem.now

    mem_dom = property(lambda self: self.mem.now)
    mem_cod = property(lambda self: self.mem.later.now)

    @classmethod
    def singleton(cls, arg: category) -> Stream:
        """
        Construct the stream with a given arrow now and the empty stream later.
        """
        dom, cod = map(cls.ob.singleton, (arg.dom, arg.cod))
        return cls(arg, dom, cod, _later=cls.id)

    @classmethod
    def sequence(
            cls, name: str, dom: Ty, cod: Ty, mem: Ty | None = None,
            n_steps: int = 0,
            box_factory=None) -> Stream:
        """
        Produce a stream of boxes indexed by a time step.

        Example
        -------
        >>> x, y, m = [Ty.sequence(symmetric.Ty(n)) for n in "xym"]
        >>> f = Stream.sequence("f", x @ m.delay(), y @ m)
        >>> for fi in [f.now, f.later.now, f.later.later.now]:
        ...     print(fi, ":", fi.dom, "->", fi.cod)
        f0 : x0 -> y0 @ m0
        f1 : x1 @ m0 -> y1 @ m1
        f2 : x2 @ m1 -> y2 @ m2
        """
        if mem is None:
            mem = Ty[cls.category.ob]()  # ty: ignore[invalid-type-form]
        if box_factory is None:
            box_factory = cls.category.Box
        now = box_factory(
            f"{name}{n_steps}", dom.now @ mem.now, cod.now @ mem.later.now)
        return cls(now, dom, cod, mem, _later=lambda: cls.sequence(
            name, dom.later, cod.later, mem.later, n_steps + 1, box_factory))

    @inductive
    def delay(self) -> Stream:
        """ Delay a stream by one time step, shortened to `self.d`. """
        dom, cod = self.dom.delay(), self.cod.delay()
        mem = self.ob(self.mem.now, lambda: self.mem)
        now, _later = self.category.id(self.mem.now), lambda: self
        return type(self)(now, dom, cod, mem, _later)

    d = property(lambda self: self.delay())

    @inductive
    def unroll(self) -> Stream:
        """
        Unrolling a stream for `n_steps`.

        Example
        -------

        >>> from discopy.monoidal import Equation
        >>> f = Stream.sequence("f", *map(Ty.sequence, "XYM"))
        >>> from discopy.drawing import side_by_side
        >>> side_by_side(
        ...     f.now, f.unroll().now, f.unroll(2).now, symbol=",").draw(
        ...     figsize=(8, 4), doctest="docs/_static/stream/unroll.svg")

        .. image:: /_static/stream/unroll.svg
            :align: center
        """
        later = self.later
        dom, cod = self.dom.unroll(), self.cod.unroll()
        mem = self.ob(self.mem.now, lambda: self.mem.later.later)
        now = self.dom.now @ self.category.swap(later.dom.now, self.mem_dom)
        now >>= self.now @ later.dom.now
        now >>= self.cod.now @ self.category.swap(
            self.mem_cod, later.dom.now) >> self.cod.now @ later.now
        return type(self)(now, dom, cod, mem, _later=lambda: later.later)

    @classmethod
    def id(cls, x: Ty | None = None) -> Stream:
        """
        Construct a stream of identity arrows.

        Example
        -------
        >>> id_x = Stream.id(Ty.sequence("X"))
        >>> print(id_x.now, id_x.later.now, id_x.later.later.now)
        Id(X0) Id(X1) Id(X2)
        """
        x = cls.ob() if x is None else x
        assert_isinstance(x, Ty)
        now, dom, cod = cls.category.id(x.now), x, x
        _later = None if x.is_constant else lambda: cls.id(x.later)
        return cls(now, dom, cod, _later=_later)

    @unbiased
    def then(self, other: Stream) -> Stream:
        """
        Composition of streams is given by swapping the memories as follows:

        Example
        -------
        >>> X, Y, Z, M, N = map(Ty.sequence, "XYZMN")
        >>> f = Stream.sequence("f", X, Y, M)
        >>> g = Stream.sequence("g", Y, Z, N)
        >>> (f >> g).now.draw(doctest="docs/_static/stream/stream-then.svg")

        .. image:: /_static/stream/stream-then.svg
            :align: center
        """
        swap = self.category.swap
        now = self.now @ other.mem_dom
        now >>= self.cod.now @ swap(self.mem_cod, other.mem_dom)
        now >>= other.now @ self.mem_cod
        now >>= other.cod.now @ swap(other.mem_cod, self.mem_cod)
        dom, cod, mem = self.dom, other.cod, self.mem @ other.mem
        _later = None if self.is_constant and other.is_constant else (
            lambda: self.later >> other.later)
        return type(self)(now, dom, cod, mem, _later)

    @unbiased
    def tensor(self, other: Stream) -> Stream:
        """
        Tensor of streams is given by swapping the memories as follows:

        Example
        -------
        >>> X, Y, Z, W, M, N = map(Ty.sequence, "XYZWMN")
        >>> f = Stream.sequence("f", X, Y, M)
        >>> g = Stream.sequence("g", Z, W, N)
        >>> (f @ g).now.draw(doctest="docs/_static/stream/stream-tensor.svg")

        .. image:: /_static/stream/stream-tensor.svg
            :align: center
        """
        assert_isinstance(other, Stream)
        swap = self.category.swap
        now = self.dom.now @ swap(other.dom.now, self.mem_dom) @ other.mem_dom
        now >>= self.now @ other.now
        now >>= self.cod.now @ swap(
            self.mem_cod, other.cod.now) @ other.mem_cod
        dom = self.dom @ other.dom
        cod = self.cod @ other.cod
        mem = self.mem @ other.mem
        _later = None if self.is_constant and other.is_constant else (
            lambda: self.later.tensor(other.later))
        return type(self)(now, dom, cod, mem, _later)

    @classmethod
    def swap(cls, left: Ty, right: Ty) -> Stream:
        """ Construct a stream of swaps. """
        now = cls.category.swap(left.now, right.now)
        dom, cod = left @ right, right @ left
        _later = None if left.is_constant and right.is_constant else (
            lambda: cls.swap(left.later, right.later))
        return cls(now, dom, cod, _later=_later)

    @classmethod
    def permutation(cls, xs: Sequence[int], doms: Sequence[Ty]) -> Stream:
        """ Construct a stream of permutations. """
        doms = list(doms)
        xs = finset.Permutation(xs, len(doms))
        dom = cls.ob().tensor(*doms)
        if xs.is_identity:
            return cls.id(dom)
        now = cls.category.ar.permutation(xs, [dom.now for dom in doms])
        _later = None if all(dom.is_constant for dom in doms) else (
            lambda: cls.permutation(xs, [dom.later for dom in doms]))
        cod = cls.ob().tensor(*(doms[i] for i in xs))
        return cls(now, dom, cod, _later=_later)

    @classmethod
    def copy(cls, dom: Ty, n: int = 2) -> Stream:
        """
        Construct a stream of diagonal morphisms, a discard when ``n == 0``.

        >>> from discopy.copydiscard import Diagram
        >>> x = Stream[Diagram].ob.sequence("x")
        >>> assert steps(Stream[Diagram].copy(x, 0).cod) == steps(type(x)())
        """
        now = cls.category.copy(dom.now, n)
        cod = dom ** n
        _later = None if dom.is_constant else lambda: cls.copy(dom.later, n)
        return cls(now, dom, cod,
                   _later=_later)

    def split_memory(
            self, n: int | None = None, left: bool = False, *,
            dom: Ty | None = None, cod: Ty | None = None, mem: Ty | None = None
            ) -> tuple[Ty, Ty, Ty]:
        """
        The domain, codomain and memory of a feedback of a stream, at every
        time step: the memory is ``mem``, or the last ``n`` objects of the
        codomain, one by default; the codomain defaults to what the memory
        leaves of it, the domain to what its delay leaves.
        """
        if n is not None and (dom, cod, mem) != (None, None, None):
            raise TypeError(messages.FEEDBACK_FORMS)
        if left or (mem is None and cod is not None):
            raise NotImplementedError
        mem = self.cod.last(1 if n is None else n) if mem is None else mem
        dom = self.dom.without(mem.delay()) if dom is None else dom
        cod = self.cod.without(mem) if cod is None else cod
        return dom, cod, mem

    def feedback(
            self, n: int | None = None, left: bool = False, *,
            dom: Ty | None = None, cod: Ty | None = None,
            mem: Ty | None = None) -> Stream:
        """
        The delayed feedback of a monoidal stream, in either form of
        :meth:`~discopy.abc.FeedbackCategory.feedback`, on the right only.

        Parameters:
            n : The number of objects to feed back.
            left : Feeding back on the left, which is not implemented.
            dom (Ty) : The domain of the result.
            cod (Ty) : The codomain of the result.
            mem (Ty) : The memory over which we are taking a feedback.

        Example
        -------
        >>> x, y, m = [Ty.sequence(symmetric.Ty(n)) for n in "xym"]
        >>> f = Stream.sequence("f", x @ m.delay(), y @ m)
        >>> fb = f.feedback(dom=x, cod=y, mem=m)
        >>> assert fb.unroll(2).now == f.feedback().unroll(2).now

        >>> from discopy.monoidal import Equation
        >>> from discopy.drawing import side_by_side
        >>> side_by_side(
        ...     f.unroll(2).now, fb.unroll(2).now, symbol="$\\\\mapsto$"
        ...     ).draw(doctest="docs/_static/stream/feedback-unrolling.svg")

        .. image:: /_static/stream/feedback-unrolling.svg
            :align: center
        """
        dom, cod, mem = self.split_memory(n, left, dom=dom, cod=cod, mem=mem)
        if mem.is_constant and not mem.now:
            self.assert_feeds_back(dom, cod, mem)
            return self
        return self.feed_back(dom, cod, mem)

    def assert_feeds_back(
            self, dom: Ty, cod: Ty, mem: Ty, is_first: bool = True) -> None:
        """
        Check that a stream feeds back ``mem`` from ``dom`` to ``cod`` at its
        first time step, where the memory fed back is the empty delay of
        ``mem``, or at a later one, where ``mem`` has already been delayed.

        Parameters:
            dom (Ty) : The domain of the feedback.
            cod (Ty) : The codomain of the feedback.
            mem (Ty) : The memory over which we are taking a feedback.
            is_first : Whether this is the first time step.

        Raises:
            AxiomError : If the boundary of the stream is not that of the
                feedback at this time step.
        """
        fed = (dom.now, cod.now @ mem.now) if is_first\
            else (dom.now @ mem.now, cod.now @ mem.later.now)
        if (self.dom.now, self.cod.now) != fed:
            raise AxiomError(messages.TYPE_ERROR.format(
                " -> ".join(map(str, fed)),
                f"{self.dom.now} -> {self.cod.now}"))

    def feed_back(
            self, dom: Ty, cod: Ty, mem: Ty, is_first: bool = True) -> Stream:
        """
        The delayed feedback of a stream from its first time step, or from a
        later one, where the memory has already been delayed.

        Parameters:
            dom (Ty) : The domain of the result.
            cod (Ty) : The codomain of the result.
            mem (Ty) : The memory over which we are taking a feedback.
            is_first : Whether this is the first time step.
        """
        self.assert_feeds_back(dom, cod, mem, is_first)

        def _later():
            return self.later.feed_back(dom.later, cod.later, mem.later, False)
        mem = mem.delay() if is_first else mem
        return type(self)(self.now, dom, cod, mem @ self.mem, _later)

    followed_by = id


for law in ("head_monoidality", "head_idempotence", "tail_of_head",
            "head_of_delay", "followed_by_naturality"):
    setattr(Stream, law, getattr(DataflowCategory, law).failing(
        messages.STREAM_HEAD_PARTIAL))
