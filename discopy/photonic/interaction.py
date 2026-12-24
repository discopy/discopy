"""
Overview
--------

Combinatorial maps of recurrent channels.

A :class:`Map` is a map of :mod:`~discopy.combinatorial` whose boxes are
channels,
read as the cells of a network that all update at every time step: a wire
from an output of a box to an input of a box, the same box included, carries
its message to the next step. Its semantics is the recurrent protocol
:attr:`Map.protocol`, a :class:`~discopy.photonic.channel.Diagram` with a
feedback loop on those wires. It has finite stream semantics through
:meth:`Map.unroll` and stationary semantics through :meth:`Map.fix`.

This is the Int (geometry of interaction) construction of Joyal, Street
and Verity applied to the feedback category of channels:
:meth:`~discopy.photonic.channel.Diagram.feedback` plays the role of a delayed
trace. A port read and written at every step, i.e. a message passed both
ways along an edge, is an input and an output of the box, wired to an output
and an input of its partner.

A box wired to itself keeps a memory, and an output wired to the codomain of
the map is a prediction, written to the environment at every step. A box
that copies its memory predicts it without consuming it:

>>> from discopy.photonic.channel import Ty, qubit
>>> from discopy.photonic.qubits import Z, X, Scalar
>>> readout = Map.from_wires([Z(1, 2)], [((0, 0), (0, 0))], outputs=[(0, 1)])
>>> assert readout.dom == Ty() and readout.cod == readout.memory == qubit

Two cells passing a message both ways, each with a port to the environment:

>>> cnot = Z(1, 2) @ qubit >> qubit @ X(2, 1) @ Scalar(2 ** 0.5)
>>> pair = Map.from_wires([cnot, cnot], [((0, 1), (1, 0)), ((1, 0), (0, 1))],
...     inputs=[(0, 0), (1, 1)], outputs=[(0, 0), (1, 1)])
>>> assert pair.dom == pair.cod == pair.memory == qubit ** 2
>>> assert pair.unroll(1).dom == pair.dom ** 2 @ pair.memory

Recurrent tensor networks
-------------------------

A :class:`Map` turns into a tensor network in two orthogonal directions:
*space* — its boxes and wires — and *time* — the unrolled ticks. Each stage
of the construction is a diagram the user can inspect and draw.

The running example is the smallest map that is purely quantum and uses
every kind of wire: three cells connected in a triangle, each keeping a
memory and writing a prediction. A cell is a single Z spider, the channel
that constrains all its wires to agree in the computational basis: at every
tick it reads a message from each neighbour and its memory, and writes a
message to each neighbour, its memory and its prediction.

>>> triangle = Map.from_wires([Z(3, 4)] * 3, [
...     wire for a, b in [(0, 1), (1, 2), (2, 0)]
...     for wire in [((a, 1), (b, 0)), ((b, 0), (a, 1))]
... ] + [((i, 2), (i, 2)) for i in range(3)],
...     outputs=[(i, 3) for i in range(3)])
>>> assert triangle.dom == Ty() and triangle.cod == qubit ** 3
>>> assert triangle.memory == qubit ** 9

**One tick is a channel diagram.** :attr:`Map.step` is a permutation
routing :code:`dom @ memory` onto the inputs of the boxes, then the tensor of
the boxes, then a permutation routing their outputs to :code:`cod @ memory`.
The permutations carry no data: all the computation sits in the boxes, as in
a premonoidal normal form.

>>> triangle.step.draw(figsize=(8, 5), wire_labels=False,
...     doctest="docs/_static/photonic/interaction_step.png")

.. image:: /_static/photonic/interaction_step.png
    :align: center

**Feedback closes the time loop.** :attr:`Map.protocol` applies
:meth:`~discopy.photonic.channel.Diagram.feedback` to the step, closing
:attr:`Map.memory` onto itself with a one-tick delay. The memory is a
*delay*, which makes the protocol the feedback of a monoidal stream (Di
Lavore, de Felice and Román, LICS 2022) rather than a trace: nothing is
computed yet, the loop is syntax.

>>> triangle.protocol.draw(figsize=(8, 5), wire_labels=False,
...     doctest="docs/_static/photonic/interaction_protocol.png")

.. image:: /_static/photonic/interaction_protocol.png
    :align: center

**Unrolling gives a finite diagram.** :meth:`Map.unroll` composes
:code:`n_steps + 1` copies of the step, threading the memory from each
tick to the next — below, two ticks of the triangle with the memory left
open; :meth:`Map.unroll` itself also prepares the initial memory and
discards the final one. The result is an ordinary
:class:`~discopy.photonic.channel.Diagram` whose width is the memory cut and
whose depth is the number of ticks.

>>> from discopy.photonic.channel import Diagram
>>> two_ticks = triangle.step >> Diagram.id(triangle.cod) @ triangle.step
>>> assert two_ticks.cod == triangle.unroll(1).cod @ triangle.memory
>>> two_ticks.draw(figsize=(8, 10), wire_labels=False,
...     doctest="docs/_static/photonic/interaction_unroll.png")

.. image:: /_static/photonic/interaction_unroll.png
    :align: center

**Doubling gives the tensors.** From here the standard photonic pipeline
applies. :meth:`~discopy.photonic.channel.Diagram.double` maps the unrolled
channel diagram to its Kraus map beside the conjugate, and
:code:`to_tensor()` translates it to a :class:`~discopy.tensor.Diagram` whose
wires carry dimensions and whose boxes carry arrays — the recurrent tensor
network. DisCoPy contracts it: exactly with :code:`eval`, or through Quimb
with :code:`to_quimb`. The cost is controlled by the number of ticks, the
local dimension of the wires and the width of the memory cut.

>>> import numpy as np
>>> from discopy.photonic.qubits import Ket
>>> network = (Ket(1) >> readout.unroll(1)).double().to_tensor()
>>> expected = (Ket(1) @ Ket(1)).double().to_tensor()
>>> assert np.allclose(network.eval().array.flatten(),
...     expected.eval().array.flatten())

**The fixpoint is computed through contraction.** :meth:`Map.fix`
closes the time direction the other way: following
:meth:`~discopy.photonic.channel.Diagram.fix`, it contracts ever longer
unrollings of the doubled network until the output stops changing — see
:doc:`/notebooks/photonic/fixpoints` for the certificates behind it. For the
triangle, spider fusion makes every memory agree with its neighbours:
started from uniform superpositions, the cells synchronise and the
stationary prediction is the GHZ mixture, perfectly correlated and
uniform.

>>> from discopy.photonic.qubits import H
>>> plus = Ket(0) >> H()
>>> fixed = triangle.fix(
...     initial_state=Diagram.id().tensor(*[plus] * 9),
...     max_steps=4, max_chi=None)
>>> assert np.allclose(fixed.density_matrix.reshape(8, 8),
...     np.diag([.5, 0, 0, 0, 0, 0, 0, .5]))

Types and diagrams
------------------

.. autosummary::
    :template: class.rst
    :nosignatures:
    :toctree:

    Map
"""

from __future__ import annotations

from itertools import accumulate
from numbers import Integral

from discopy import combinatorial
from discopy.combinatorial import PortKind
from discopy.python.finset import Permutation
from discopy.utils import AxiomError

from discopy.photonic.channel import Diagram, Ty

__all__ = ["Map", "Ty"]


class Map(combinatorial.Map[Diagram]):
    """
    A combinatorial map of channels, its boxes updated at every time step
    and its wires between boxes delayed by one step, see :attr:`protocol`.

    A wire must go from an output to an input, so that it has a direction:
    the cups, caps and loops of a compact map have no protocol.

    >>> from discopy.photonic.channel import qubit
    >>> Map.cups(qubit, qubit).protocol
    Traceback (most recent call last):
    ...
    discopy.utils.AxiomError: A wire of the map has no direction.
    """

    @classmethod
    def from_wires(cls, boxes, wires, inputs=(), outputs=()) -> Map:
        """
        The map of boxes with the given wires, a port being a pair
        :code:`(box, i)` of indices.

        Parameters:
            boxes : The channels of the map.
            wires : Pairs of the output :code:`i` of a box and the input
                :code:`j` of a box it is wired to.
            inputs : The box inputs the domain of the map is wired to.
            outputs : The box outputs wired to the codomain of the map.

        >>> from discopy.photonic.channel import qmode
        >>> from discopy.photonic.qubits import Z
        >>> Map.from_wires([Z(1, 1), Diagram.id(qmode)],
        ...     [((0, 0), (1, 0)), ((1, 0), (0, 0))])
        Traceback (most recent call last):
        ...
        discopy.utils.AxiomError: qmode and qubit are not adjoints.
        >>> Map.from_wires([Z(1, 1)], [((0, 1), (0, 0))])
        Traceback (most recent call last):
        ...
        ValueError: Box 0 has no output 1.
        >>> Map.from_wires([Z(1, 1)], [], inputs=[(1, 0)])
        Traceback (most recent call last):
        ...
        ValueError: There is no box 1.
        """
        boxes, inputs, outputs = tuple(boxes), tuple(inputs), tuple(outputs)

        def obj(wire, side):
            box, i = wire
            if not isinstance(box, Integral) or not 0 <= box < len(boxes):
                raise ValueError(f"There is no box {box}.")
            if not isinstance(i, Integral)\
                    or not 0 <= i < len(getattr(boxes[box], side)):
                kind = "input" if side == "dom" else "output"
                raise ValueError(f"Box {box} has no {kind} {i}.")
            return getattr(boxes[box], side)[i]

        dom = Ty().tensor(*(obj(wire, "dom") for wire in inputs))
        cod = Ty().tensor(*(obj(wire, "cod") for wire in outputs))
        starts = list(accumulate(
            [len(dom)] + [len(box.dom) + len(box.cod) for box in boxes]))

        def port(wire, side):
            obj(wire, side)
            box, i = wire
            return starts[box] + i if side == "dom"\
                else starts[box + 1] - 1 - i

        edges = Permutation.from_transpositions([
            (k, port(target, "dom")) for k, target in enumerate(inputs)
        ] + [
            (port(source, "cod"), port(target, "dom"))
            for source, target in wires
        ] + [
            (port(source, "cod"), starts[-1] + k)
            for k, source in enumerate(outputs)
        ], starts[-1] + len(cod))
        return cls(dom, cod, boxes, edges)

    @property
    def delayed(self) -> list[tuple[int, int]]:
        """
        The wires from an output of a box to an input of a box, as pairs of
        port indices, in the order of their targets.

        >>> from discopy.photonic.qubits import Z
        >>> readout = Map.from_wires(
        ...     [Z(1, 2)], [((0, 0), (0, 0))], outputs=[(0, 1)])
        >>> readout.delayed
        [(2, 0)]
        """
        if not self.is_monogamous or self.loops:
            raise AxiomError("A wire of the map has no direction.")
        return sorted(self.box_edges, key=lambda wire: wire[1])

    @property
    def memory(self) -> Ty:
        """The type fed back: one wire per :attr:`delayed` wire."""
        return Ty().tensor(*(
            self.ports[source].obj for source, _ in self.delayed))

    @property
    def step(self) -> Diagram:
        """
        One tick before the memory is fed back, from :code:`dom @ memory` to
        :code:`cod @ memory`: the boxes in parallel between two permutations,
        beside the wires from the domain straight to the codomain.
        """
        ports, delayed, edges = self.ports, self.delayed, self.edges
        n_inputs, first_output = len(self.dom), self.n_ports - len(self.cod)
        inputs = [
            i for i, port in enumerate(ports) if port.kind == PortKind.DOM]
        outputs = sorted(
            (i for i, port in enumerate(ports) if port.kind == PortKind.COD),
            key=lambda i: (ports[i].depth, ports[i].i))
        through = [i for i in range(n_inputs) if edges[i] >= first_output]
        through_type = Ty().tensor(*(ports[i].obj for i in through))

        def permutation(sources, targets, dom):
            return Diagram.permutation(
                [sources.index(wire) for wire in targets], dom)

        read = permutation(
            list(range(n_inputs)) + [target for _, target in delayed],
            [edges[i] if edges[i] < n_inputs else i for i in inputs]
            + through, self.dom @ self.memory)
        write = permutation(
            outputs + through,
            [edges[i] for i in range(first_output, self.n_ports)]
            + [source for source, _ in delayed],
            Ty().tensor(*(ports[i].obj for i in outputs)) @ through_type)
        return read >> Diagram.id().tensor(*self.boxes) @ through_type\
            >> write

    @property
    def protocol(self) -> Diagram:
        """
        The recurrent protocol of the map: the :attr:`step` fed back on the
        :attr:`memory`.

        >>> from discopy.photonic.channel import qubit
        >>> swap = Diagram.swap(qubit, qubit)
        >>> wait = Map.from_wires(
        ...     [swap], [((0, 0), (0, 0)), ((0, 1), (0, 1))])
        >>> assert wait.protocol == swap.feedback(
        ...     dom=Ty(), cod=Ty(), mem=qubit ** 2)
        """
        return self.step.feedback(
            dom=self.dom, cod=self.cod, mem=self.memory)

    def unroll(self, n_steps: int = 1) -> Diagram:
        """
        The protocol unrolled over :code:`n_steps + 1` time steps, as in
        :meth:`~discopy.photonic.channel.Diagram.unroll`: the memory starts
        open at the end of the domain and is discarded after the last step,
        the default boundaries of
        :meth:`~discopy.photonic.channel.Diagram.feedback`; :meth:`fix` is
        where other boundaries are chosen.

        >>> from discopy.photonic.channel import qubit
        >>> from discopy.photonic.qubits import Z
        >>> readout = Map.from_box(Z(1, 2)).trace(left=True)
        >>> assert readout.unroll(2).dom == readout.memory == qubit
        >>> assert readout.unroll(2).cod == qubit ** 3
        """
        return self.protocol.unroll(n_steps)

    def fix(self, input_state=None, initial_state=None, **params):
        """
        Approximate the stationary output of the recurrent protocol.

        ``input_state`` prepares the domain afresh at every time step,
        inside the loop so that the stationary certificates of
        :meth:`~discopy.photonic.channel.Diagram.fix` can apply. It is
        required when the map has a domain. ``initial_state`` prepares the
        :attr:`memory` before the first time step. Remaining parameters are
        those of :meth:`~discopy.photonic.channel.Diagram.fix`.

        A box that swaps its output with its memory is a delay line: fed a
        photon at every step, its stationary output is that photon.

        >>> import numpy as np
        >>> from discopy.photonic.channel import qmode
        >>> from discopy.photonic.modes import Create
        >>> wait = Map.from_wires([Diagram.swap(qmode, qmode)],
        ...     [((0, 1), (0, 1))], inputs=[(0, 0)], outputs=[(0, 0)])
        >>> fixed = wait.fix(Create(1), Create(0), max_chi=None)
        >>> assert np.allclose(fixed.density_matrix, [[0, 0], [0, 1]])
        """
        if input_state is None:
            if self.dom:
                raise ValueError(
                    "input_state is required for a map with a domain.")
            input_state = Diagram.id()
        if (input_state.dom, input_state.cod) != (Ty(), self.dom):
            raise AxiomError(
                f"input_state must be a state of type {self.dom}.")
        step = input_state @ Diagram.id(self.memory) >> self.step
        return step.feedback(
            dom=Ty(), cod=self.cod, mem=self.memory,
            state=initial_state).fix(**params)
