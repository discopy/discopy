# -*- coding: utf-8 -*-

"""
The free copy-discard dataflow category, i.e. copy-discard feedback diagrams
whose wires carry streams with a head and a tail, see :mod:`~discopy.dataflow`.

Summary
-------

.. autosummary::
    :template: class.rst
    :nosignatures:
    :toctree:

    Ty
    Diagram
    Box
    Cofunction
    Permutation
    Swap
    Copy
    Discard
    Feedback
    Feedforward
    Trace
    Wait
    Head
    Tail
    FollowedBy
    Sum
    Functor

Random walk
-----------
A random walk is a feedback loop: start at ``0`` and then add a random step.

>>> X = Ty("X")
>>> zero = Box("0", Ty(), X.head)
>>> rand = Box("rand", Ty(), X)
>>> plus = Box("+", X @ X, X)
>>> walk = (rand.delay() @ X.delay() >> zero @ plus.delay()
...         >> FollowedBy(X) >> Copy(X)).feedback()
>>> walk.draw(doctest="docs/_static/dataflow/feedback-random-walk.svg")

.. image:: /_static/dataflow/feedback-random-walk.svg
    :align: center

Fibonacci
---------
We can define the Fibonacci sequence as a dataflow diagram, interpreted in
the category of streams of python types and functions.

>>> from discopy import python, stream
>>> from discopy.copydiscard import Equation

>>> X = Ty("X")
>>> fby, wait = FollowedBy(X), Swap(X, X.d).feedback()
>>> zero, one = Box("zero", Ty(), X.head), Box("one", Ty(), X.head)
>>> copy, plus = Copy(X), Box("plus", X @ X, X)

>>> @Diagram.feedback
... @Diagram.from_callable(X.d, X @ X)
... def fib(x):
...     y = fby(zero(), plus.d(fby.d(one.d(), wait.d(x)), x))
...     return (y, y)

>>> fib_ = (copy.d >> one.d @ wait.d @ X.d
...                >> fby.d @ X.d
...                >> plus.d
...                >> zero @ X.d
...                >> fby >> copy).feedback()
>>> assert Equation(fib.arg, fib_.arg)
>>> fib_.draw(wire_labels=False, figsize=(5, 5),
...           doctest="docs/_static/dataflow/fibonacci-feedback.svg")

.. image:: /_static/dataflow/fibonacci-feedback.svg
    :align: center

>>> cod = stream.Stream[python.Function]
>>> F = Functor(
...     ob_map={X: int},
...     ar_map={zero: cod.singleton(python.Function(lambda: 0, (), int)),
...         one: cod.singleton(python.Function(lambda: 1, (), int)),
...         plus: lambda x, y: x + y}, cod=cod)
>>> assert F(fib).unroll(9).now()[:10] == (0, 1, 1, 2, 3, 5, 8, 13, 21, 34)

The same in the category of streams of python types and probabilistic
functions gives the random walk:

>>> from random import choice, seed; seed(420)
>>> rand = Box("rand", Ty(), X)
>>> F.ar_map[rand] = lambda: choice([-1, +1])

>>> @Diagram.feedback
... @Diagram.from_callable(X.d, X @ X)
... def walk(x):
...     x = plus.d(rand.d(), x)
...     x = fby(zero(), x)
...     return (x, x)

>>> walk.draw(wire_labels=False, figsize=(5, 5),
...           doctest="docs/_static/dataflow/random-walk-feedback.svg")

.. image:: /_static/dataflow/random-walk-feedback.svg
    :align: center

>>> assert F(walk).unroll(9).now()[:10] == (0, -1, 0, 1, 2, 1, 0, -1, 0, 1)
>>> assert F(walk).unroll(9).now()[:10] == (0, -1, -2, -1, 0, 1, 0, 1, 2, 1)
>>> assert F(walk).unroll(9).now()[:10] == (0, -1, 0, 1, 0, 1, 0, -1, 0, -1)

Fibonacci as a term
-------------------
The terms of dataflow diagrams write the Lucid program
``fib = 0 fby (fib + (1 fby fib))`` as it reads: ``X.gfix(lambda x: e)``,
the guarded fixpoint, defines a stream by its next value ``e``, from
``x : X.d``, its values so far,
:func:`~discopy.dataflow.symmetric.fby` is followed-by and
:func:`~discopy.feedback.monoidal.wait` delays a term, see
:class:`~discopy.feedback.monoidal.FeedbackTerm`.

>>> from discopy.dataflow.copydiscard import fby, wait
>>> zero, one = (Constant(Box(n, Ty(), X.head)) for n in ("zero", "one"))
>>> plus = Constant(Box("plus", X @ X, X))
>>> fib = X.gfix(lambda x: fby(zero, plus.d(fby(one.d, wait(x)), x)))
>>> print(fib)
X.gfix(lambda x: fby(zero, plus.d(fby(one.d, wait(x)), x)))

It evaluates to the feedback of a diagram, whose wires that need a binding
carry the names of their variables, ``x: X.d`` and ``y: X``, so that it
reads back as the term itself:

>>> fib.eval().draw(figsize=(5, 6),
...     doctest="docs/_static/dataflow/fibonacci-term.svg")

.. image:: /_static/dataflow/fibonacci-term.svg
    :align: center

>>> assert fib.eval().to_term() == fib

and its stream of Python functions gives the Fibonacci numbers:

>>> G = Functor(
...     ob_map={X: int},
...     ar_map={zero.box: cod.singleton(python.Function(lambda: 0, (), int)),
...         one.box: cod.singleton(python.Function(lambda: 1, (), int)),
...         plus.box: lambda x, y: x + y}, cod=cod)
>>> G(fib.eval()).unroll(9).now()[:10]
(0, 1, 1, 2, 3, 5, 8, 13, 21, 34)

The traced fixpoint ``X.fix(lambda x: e)`` binds ``x : X`` undelayed, the
trace of the copy of ``e``: it has a diagram and no stream, as no trace has
one.

>>> loop = X.fix(lambda x: plus(x, x))
>>> print(loop)
X.fix(lambda x: plus(x, x))
>>> assert loop.eval().to_term() == loop
>>> G(loop.eval())
Traceback (most recent call last):
    ...
discopy.utils.AxiomError: ... has no trace, ...
"""

from __future__ import annotations

from discopy import messages, stream
from discopy.abc import (
    DataflowCategory, MarkovCategory, SymmetricCategory,
    SymmetricFeedbackCategory)
from discopy.cat import category, kappa_calculus
from discopy.dataflow import symmetric
# pylint: disable-next=unused-import
from discopy.dataflow.symmetric import (  # noqa: F401
    Wire, HeadOb, TailOb, fby)
# pylint: disable-next=unused-import
from discopy.feedback.monoidal import (  # noqa: F401
    Tuple, let, wait)
from discopy.feedback import copydiscard
from discopy.copydiscard import (  # noqa: F401  pylint: disable=unused-import
    Diagram as CopyDiscardDiagram, Equation)
from discopy.utils import export


@category
class Diagram(copydiscard.Diagram, symmetric.Diagram):
    """
    A copy-discard dataflow diagram is a copy-discard feedback diagram and a
    symmetric dataflow diagram, whose stream is one of copy-discard diagrams.
    Its first step can discard the memory it writes, so the laws of
    :class:`~discopy.abc.DataflowCategory` hold of its streams on delayed
    feedbacks too, rather than on the diagrams of the symmetric rules only.
    The followed-by is natural on the diagrams with no memory, those of the
    copy-discard rules: the head of ``Wait(X) >> g`` discards the memory its
    tail takes as a fresh input, as ``fby`` is natural for pointwise functions
    only, see rel-int/discopy-next#909.
    An undelayed trace has no stream, see :meth:`symmetric.Diagram.to_stream
    <discopy.dataflow.symmetric.Diagram.to_stream>`. A copy has no dagger, so
    the head and the tail commute with the dagger on the diagrams of the
    symmetric rules.

    Parameters:
        inside(Layer) : The layers inside the diagram.
        dom (Ty) : The domain of the diagram, i.e. its input.
        cod (Ty) : The codomain of the diagram, i.e. its output.
    """
    stream_factory = stream.Stream[CopyDiscardDiagram]
    (head_monoidality, tail_monoidality, head_idempotence, tail_of_head,
     head_of_delay, tail_of_delay) = (
            law.modulo(symmetric.up_to_streams).weaken(
                within=SymmetricFeedbackCategory)
            for law in (
                DataflowCategory.head_monoidality,
                DataflowCategory.tail_monoidality,
                DataflowCategory.head_idempotence,
                DataflowCategory.tail_of_head,
                DataflowCategory.head_of_delay,
                DataflowCategory.tail_of_delay))
    followed_by_naturality = DataflowCategory.followed_by_naturality.modulo(
        symmetric.up_to_streams).weaken(within=MarkovCategory)
    head_dagger, tail_dagger = (
        law.weaken(within=SymmetricCategory) for law in (
            DataflowCategory.head_dagger,
            DataflowCategory.tail_dagger))


Diagram.Cofunction.register(Diagram.Permutation)


Hypergraph = symmetric.Hypergraph[Diagram]
for law in (
        "dagger_involution", "dagger_contravariance", "dagger_monoidality"):
    setattr(Hypergraph, law, getattr(Hypergraph, law).inapplicable(
        messages.HYPERGRAPH_MARKOV_HAS_NO_DAGGER))
Id = Diagram.id

TermBase = kappa_calculus(Diagram)
Term = TermBase.Variable | TermBase.Constant | TermBase.Application\
    | TermBase.Kappa | TermBase.Let

export(__name__)
