# -*- coding: utf-8 -*-

"""
The compact semicategory of the free symmetric feedback category: the
geometry of delayed interaction, see :class:`~discopy.interaction.Semicompact`,
over the diagrams of :mod:`~discopy.feedback.symmetric`.

A compact semicategory has a positive and a negative feedback category, a
half-delay from each to the other with either composite the delay, a cup for
each positive object and a cap for each negative one. A feedback category
embeds in the free one it generates, fully and faithfully:
``discolean/DisCoLean/Statements/Feedback.lean`` proves it of terms up to
equations. A :class:`Diagram` is the Python reading of a term, a forward leg
and a backward leg, and no theorem says the diagrams are the free compact
semicategory: they are tested, not proved.

Summary
-------

.. autosummary::
    :template: class.rst
    :nosignatures:
    :toctree:

    Functor

Example
-------
A morphism is a process that goes both ways. Its forward leg ``f`` reads an
input ``x`` and the memory ``m`` of the time step before, and writes an
output ``y`` and a residual ``r``; its backward leg reads the residual and
what comes back, ``y'``, and writes what it sends back, ``x'``, and the
memory.

>>> from discopy.feedback.symmetric import Ty as T, Box
>>> x, x_, y, y_, r, m = map(T, ["x", "x'", "y", "y'", "r", "m"])
>>> f = Diagram(Ty(x, x_), Ty(y, y_),
...     Box("f", x @ m.delay(), y @ r), Box("f'", r @ y_, x_ @ m), r, m)

A morphism to the unit is one of the feedback category, here an environment
``e`` that answers ``y`` with ``y'``, bent by a cup. Composing with it runs
the process on the environment:

>>> e = Box("e", y, y_)
>>> run = f >> Diagram.positive(e) @ Id(Ty(T(), y_)) >> Diagram.cup(y_)
>>> assert run.cod == Ty() and run.memory == m
>>> assert run.comb().dom == x and run.comb().cod == x_

A feedback functor into streams unrolls it in time. Each time step goes
forward, through the environment, then backward, and the backward leg of a
step writes the memory that the forward leg of the next one reads:

>>> from discopy import feedback, stream
>>> F0 = feedback.symmetric.Functor(
...     lambda x: stream.Ty.sequence(x.generator.name), cod=stream.Stream)
>>> F = feedback.symmetric.Functor(
...     F0, lambda f: stream.Stream.sequence(f.name, F0(f.dom), F0(f.cod)),
...     cod=stream.Stream)
>>> steps = Functor(F)(run).comb()
>>> for step in (steps.now, steps.later.now, steps.later.later.now):
...     print(step.dom, "->", step.cod, ":", step)
x0 -> x'0 @ m0 : f0 >> e0 @ r0 >> Swap(y'0, r0) >> f'0
x1 @ m0 -> x'1 @ m1 : f1 >> e1 @ r1 >> Swap(y'1, r1) >> f'1
x2 @ m1 -> x'2 @ m2 : f2 >> e2 @ r2 >> Swap(y'2, r2) >> f'2
>>> steps.unroll(2).now.draw(
...     doctest="docs/_static/int/semicompact-stream.svg")

.. image:: /_static/int/semicompact-stream.svg
    :align: center

Over streams of Python functions the same shape computes. The forward leg
sends out its input plus what came back a time step ago, the backward leg
sends back what comes back and remembers it, and the environment answers
``y`` with ``10 * y``: fed a one at each of four steps, it sends out 1, 11,
111 and 1111.

>>> from discopy import python
>>> T, S = stream.Ty[python.Ty], stream.Stream[python.Function]
>>> C, X, dom = Semicompact[S], T(int), T(int) @ T(int).delay()
>>> later = S(
...     python.Function(lambda a, m: a + m, (int, int), int), dom.later, X)
>>> forward = S(
...     python.Function(lambda a: a, int, int), dom, X, _later=lambda: later)
>>> backward = S(python.Function(lambda b: (b, b), int, (int, int)))
>>> g = C(C.ob(X, X), C.ob(X, X), forward, backward, memory=X)
>>> answer = C.positive(S(python.Function(lambda y: 10 * y, int, int)))
>>> run = (g >> answer @ C.id(C.ob(T(), X)) >> C.cup(X)).comb()
>>> run.unroll(3).now(1, 1, 1, 1)
(10, 110, 1110, 11110, 11110)

Note
----
The two directions are not symmetric. Within a time step the forward leg
comes first: what comes back at a step cannot change what goes out at that
step, only at the next, through the memory. So the cap, which turns a wire
forward again, delays it, and an object has no dual.
"""

from __future__ import annotations

from discopy import cat, messages
from discopy.feedback import symmetric
from discopy.interaction import Pair, Semicompact
from discopy.utils import assert_isinstance, factory_name

Ty = Pair[symmetric.Ty]
Diagram = Semicompact[symmetric.Diagram]
Id = Diagram.id


class Functor(cat.Functor):
    """
    The action of the geometry of delayed interaction on a feedback functor
    ``F : C -> D`` between symmetric feedback categories, i.e. the functor
    of compact semicategories applying ``F`` to both halves of a pair and to
    both legs of a morphism, its residual and its memory.

    Parameters:
        functor : The feedback functor ``F``.

    Example
    -------
    >>> from discopy.feedback.symmetric import Ty as T, Box
    >>> x, y, m = map(T, "xym")
    >>> f, g = Box("f", x @ m.delay(), y @ m), Box("g", y @ m.delay(), x @ m)
    >>> F = Functor(symmetric.Functor({x: y, y: x, m: m}, {f: g}))
    >>> assert F(Ty(x, y)) == Ty(y, x)
    >>> assert F(Diagram.cap(m)) == Diagram.cap(m)
    >>> assert F(Diagram.positive(f)).comb() == g
    """
    def __init__(self, functor: cat.Functor):
        assert_isinstance(functor, cat.Functor)
        self.functor = functor
        super().__init__(self, self, dom=Semicompact[functor.dom],
                         cod=Semicompact[functor.cod])

    def __call__(self, other):
        if isinstance(other, self.dom.ob):
            return self.cod.ob(*map(self.functor, other))
        if isinstance(other, self.dom):
            return self.cod(self(other.dom), self(other.cod), *map(
                self.functor, (other.forward, other.backward,
                               other.residual, other.memory)))
        raise TypeError(messages.TYPE_ERROR.format(
            factory_name(self.dom), factory_name(type(other))))

    def __repr__(self):
        return f"{factory_name(type(self))}({self.functor!r})"
