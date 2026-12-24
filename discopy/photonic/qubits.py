"""
Overview
--------

Operators on qubits. Intented to be defined
via ZX-calculus or using tket or discopy circuits.


Circuits (from tket, discopy, or PyZX)
---------------------------------------

.. autosummary::
    :template: class.rst
    :nosignatures:
    :toctree:


    Circuit
    QubitChannel


Classical-quantum
------------------------

.. autosummary::
    :template: class.rst
    :nosignatures:
    :toctree:


    Encode
    Measure
    Discard

ZX
------------------------

.. autosummary::
    :template: class.rst
    :nosignatures:
    :toctree:


    Z
    X
    H
    Scalar
    Ket
    Bra

Errors
------------------------

.. autosummary::
    :template: class.rst
    :nosignatures:
    :toctree:


    BitFlipError
    DephasingError


Examples of usage
------------------

**Pure ZX diagrams**

The main way of defining qubit maps in :mod:`~discopy.photonic` is using ZX diagrams.
In particular, in the setting of photonic quantum computing, we are interested
in using them to represent graph states for MBQC or fusion-based computing.
The table below pairs common **single- and two-qubit gates** with a ZX
diagrams. For example we have the following translation from common
quantum gates to ZX diagrams:

======================  ===========================================
Gate                    ZX diagram
======================  ===========================================
Identity ``I``          ``Id(1)``
Phase gate ``Rz(a)``    ``Z(1, 1, a)``
Phase gate ``Rx(b)``    ``X(1, 1, b)``
Hadamard ``H``          ``H()``
CNOT (CX)               ``(Id(1) @ Z(1, 2)) >> (X(2, 1) @ Id(1))``
Controlled-Z (CZ)       ``(Id(1) @ Z(1, 2)) >> Id(1) @ H() @ Id(1) >> (Z(2, 1) @ Id(1))``
SWAP                    ``(X(1, 2) @ Id(1)) >> (Id(1) @ Z(2, 1)) >> (X(1, 2) @ Id(1))``
======================  ===========================================


A single-qubit phase gate:

>>> rz = Z(1, 1, 0.5)      # Rz(pi)
>>> rz.draw(doctest="docs/_static/photonic/rz.svg")

.. image:: /_static/photonic/rz.svg
   :align: center


CNOT expressed in ZX:

>>> cnot_zx = (Id(1) @ Z(1, 2)) >> (X(2, 1) @ Id(1))
>>> cnot_zx.draw(doctest="docs/_static/photonic/cnot_zx.svg", figsize=(4, 2))

.. image:: /_static/photonic/cnot_zx.svg
   :align: center

CZ gate expressed in ZX:

>>> cz_zx = (Id(1) @ Z(1, 2)) >> Id(1) @ H() @ Id(1) >> (Z(2, 1) @ Id(1))
>>> cz_zx.draw(doctest="docs/_static/photonic/cz_zx.svg", figsize=(4, 2))

.. image:: /_static/photonic/cz_zx.svg
    :align: center

**Classical-quantum ZX diagrams**

We now add new generators to the ZX-calculus to represent
mixed channels with classical data:

* :code:`Encode` (:code:`bit` -> :code:`qubit`) for encoding classical bits into qubits
* :code:`Measure` (:code:`qubit` -> :code:`bit`) for measuring qubits and obtaining classical bits
* :code:`Discard` (:code:`qubit` -> :code:`0`) for discarding qubits

We can therefore measure a quantum register and perform classical
operations on the results, such as copying or discarding bits.

>>> from discopy.photonic.classical import (
...    X as XClassical
... )
>>> quantum_state = Ket(0) >> H() >> Z(1, 1, 0.5)
>>> classical_state = quantum_state >> Measure(1)
>>> classical_state_operation = classical_state >> XClassical(1, 1, 0.5)

:code:`XClassical(1, 1, 0.5)` acts as a NOT gate on the classical bit result.

>>> classical_state_operation.draw(doctest="docs/_static/photonic/classical_state.svg",
... figsize=(3, 5))

.. image:: /_static/photonic/classical_state.svg
    :align: center

**Quantum teleportation**

Quantum teleportation is the canonical example of
a ZX diagram that uses classical data. In :mod:`~discopy.photonic`,
we can make use of controlled boxes from :code:`discopy.photonic.classical`
to correct the state of the qubit depending on the measurement result.

>>> from discopy.photonic.classical import (
...    BitControlledGate, Id as IdClassical
... )
>>> from discopy.photonic import bit
>>> teleportation = (
...     Id(1) @ Z(0, 2) @ Scalar(2**-0.5) >>
...     Z(1, 2) @ Id(2) >>
...     Id(1) @ X(2, 1) @ Id(1) @ Scalar(2**0.5) >>
...     H() @ Id(2) >>
...     Measure(1)**2 @ Id(1) >>
...     IdClassical(bit) @ BitControlledGate(X(1, 1, 0.5)) >>
...     BitControlledGate(Z(1, 1, 0.5))
... )

>>> teleportation.draw(doctest="docs/_static/photonic/teleportation_qubit.svg",
... figsize=(4, 6))

.. image:: /_static/photonic/teleportation_qubit.svg
    :align: center

This produces the same protocol as an identity operation:

>>> assert np.allclose(
...     (teleportation.double().to_tensor().to_quimb()^...).data,
...     (Id(1).double().to_tensor().to_quimb()^...).data
... )

**Interfacing with external tools**

In :mod:`~discopy.photonic`, we can convert circuits from
:code:`tket`, :code:`discopy`, or :code:`pyzx` to ZX diagrams.

Let us consider a simple :code:`tket` circuit that creates a
GHZ state:

>>> #import pytket
>>> #import matplotlib.pyplot as plt
>>> #from pytket.extensions.qiskit import tk_to_qiskit
>>> #from qiskit.visualization import circuit_drawer
>>> #ghz_circ = pytket.Circuit(3).H(0).CX(0, 1).CX(1, 2).measure_all()
>>> #fig = circuit_drawer(tk_to_qiskit(ghz_circ), output="mpl",
>>>   #interactive=False)
>>> #fig.savefig("docs/_static/photonic/ghz_circuit_qiskit.png")
>>> #plt.close(fig)

.. image:: /_static/photonic/ghz_circuit_qiskit.png
    :align: center

We can explicitly convert it to a channel. The resulting circuit involves
explicit manipulation of classical data.

>>> #Circuit(ghz_circ).draw(doctest="docs/_static/photonic/ghz_circuit_exp.svg",
>>> #figsize=(6, 9))

.. image:: /_static/photonic/ghz_circuit_exp.svg
    :align: center

We can evaluate these two curcuits.
First, let's evaluate with tket:

>>> #from pytket.extensions.qiskit import AerBackend
>>> #from pytket.utils import probs_from_counts
>>> #backend = AerBackend()
>>> #compiled_circ = backend.get_compiled_circuit(ghz_circ)
>>> #handle = backend.process_circuit(compiled_circ, n_shots=200000)
>>> #counts = backend.get_result(handle).get_counts()
>>> #tket_probs = probs_from_counts({key: np.round(v, 2) \\
>>> #for key, v in probs_from_counts(counts).items()})

Then, let us evaluate it as a channel:

>>> #from discopy.photonic import classical
>>> #circ = Circuit(ghz_circ)
>>> #circ = Ket(0)**3 @ classical.Bit(0)**3 >> circ >> Discard(3) @ bit**3
>>> #res = (circ.double().to_tensor().to_quimb()^...).data
>>> #rounded_result = np.round(res, 6)
>>> #non_zero_dict = {idx: val for idx, val
>>>   #in np.ndenumerate(rounded_result) if val != 0}

They agree:

>>> #assert tket_probs == non_zero_dict

**Interaction with photonic components**

We can use a circuit from an external package to define a
graph state, which can then be used for photonic quantum computing.
Let us use the GHZ state from the example above.

>>> #from discopy.photonic.classical import DiscardBit, Z as ZClassical
>>> #circ = Circuit(ghz_circ)
>>> #circ = Ket(0)**3 @ classical.Bit(0)**3 >> circ >> qubit**3 @ ZClassical(1, 0)**3

>>> #from discopy.photonic.modes import DualRail, HadamardBS, XMeasurementDR
>>> #circ_photonic = circ >> DualRail(3) >> HadamardBS() @ XMeasurementDR(0.5)**2
>>> #circ_photonic.draw(doctest="docs/_static/photonic/ghz_circ_photonic.svg",
>>> #figsize=(6, 12))

.. image:: /_static/photonic/ghz_circ_photonic.svg
    :align: center

**Direct convertion to dual-rail encoding**

We can create a graph state as follows
(where we omit the labels):

>>> from discopy.symmetric import Equation
>>> from discopy.photonic.modes import DualRail
>>> graph = (Z(0, 2) >> Id(1) @ H() >> Id(1) @ Z(1, 2) >> \\
... Id(2) @ H() >> Id(2) @ Z(1, 2))
>>> Equation(graph >> DualRail(4), graph.to_dual_rail(), \\
... symbol="$\\\\mapsto$").draw(figsize=(15, 20), \\
... doctest="docs/_static/photonic/graph_dr_qubit.svg", draw_type_labels=False, \\
... draw_box_labels=False)

.. image:: /_static/photonic/graph_dr_qubit.svg
    :align: center

We can map ZX diagrams to dual-rail encoding.
For example, we can create a GHZ state:

>>> from discopy.symmetric import Equation
>>> from discopy.photonic.modes import DualRail
>>> from discopy.photonic.core.diagram import embedding_tensor
>>> ghz = Z(0, 3)
>>> ghz_decom = ghz.decomp()
>>> ghz_path = ghz_decom.to_dual_rail()
>>> Equation(ghz >> DualRail(3), ghz_path, \\
... symbol="$\\\\mapsto$").draw(figsize=(10, 10), \\
... doctest="docs/_static/photonic/ghz_dr.svg")

.. image:: /_static/photonic/ghz_dr.svg
    :align: center

We can also create a graph state as follows
(where we omit the labels):

>>> graph = (Z(0, 2) >> Id(1) @ H() >> Id(1) @ X(1, 2, 0.5) >> \\
... Id(2) @ H() >> Id(2) @ Z(1, 2))
>>> graph_decom = graph.decomp()
>>> graph_path = graph_decom.to_dual_rail()
>>> Equation(graph >> DualRail(4), graph_path, \\
... symbol="$\\\\mapsto$").draw(figsize=(10, 14), \\
... doctest="docs/_static/photonic/graph_dr.svg", draw_type_labels=False, \\
... draw_box_labels=False)

.. image:: /_static/photonic/graph_dr.svg
    :align: center

"""  # noqa E501

from typing import Literal
from enum import Enum
from fractions import Fraction
import numpy as np
from discopy import quantum as quantum_discopy
from discopy import symmetric
from discopy.quantum import zx as quantum_zx
from discopy.quantum.gates import Controlled, GATES, Ry
from sympy import I, exp, lambdify, pi
from discopy.photonic import channel, classical, modes
from discopy.photonic.core import diagram, zw, zx
from discopy.photonic.channel import (
    bit,
    qmode,
    qubit,
    Measure as MeasureChannel,
    Discard as DiscardChannel,
    Encode as EncodeChannel,
    Channel,
    Diagram
)


class ImportObjectType(Enum):
    """
    Type of object that can be imported.
    """
    ZX = "zx"
    PYZX = "pyzx"
    TKET = "tket"
    DISCOPY = "discopy"
    GRAPHIX = "graphix"


class Circuit(Diagram):
    """
    A circuit that operates on qubits.
    It can be initialised from a ZX diagram, PyZX diagram,
    a tket circuit, or a discopy circuit. This is black box circuit
    until evaluated.
    """

    def __new__(cls, circuit):
        return cls._to_optyx(circuit)

    @classmethod
    def _detect_type(cls, underlying_circuit):
        """
        Detect the type of the underlying circuit.
        """
        # pylint: disable=import-outside-toplevel
        if isinstance(underlying_circuit,
                      quantum_discopy.circuit.Circuit):
            return ImportObjectType.DISCOPY
        if isinstance(underlying_circuit, Diagram):
            return ImportObjectType.ZX
        from pyzx.graph.base import BaseGraph
        if isinstance(underlying_circuit, BaseGraph):
            return ImportObjectType.PYZX
        from pytket.circuit import Circuit as TketCircuit
        if isinstance(underlying_circuit, TketCircuit):
            return ImportObjectType.TKET
        from graphix.pattern import Pattern
        if isinstance(underlying_circuit, Pattern):
            return ImportObjectType.GRAPHIX
        raise TypeError("Unsupported circuit type")  # pragma: no cover

    @classmethod
    def _to_optyx(cls, underlying_circuit):
        """
        Convert the circuit to a photonic channel diagram.
        """
        type_ = cls._detect_type(underlying_circuit)
        if type_ == ImportObjectType.DISCOPY:
            return cls._to_optyx_from_discopy(underlying_circuit)
        if type_ == ImportObjectType.PYZX:
            return cls._to_optyx_from_pyzx(underlying_circuit)
        if type_ == ImportObjectType.TKET:
            return cls._to_optyx_from_tket(underlying_circuit)
        if type_ == ImportObjectType.ZX:
            return cls._to_optyx_from_zx(underlying_circuit)
        if type_ == ImportObjectType.GRAPHIX:
            return cls._to_optyx_from_graphix(underlying_circuit)
        raise TypeError("Unsupported circuit type")  # pragma: no cover

    @staticmethod
    def _discopy_gate_from_tket(tk_gate):
        """Convert a single unitary tket command to a discopy quantum gate."""
        name = tk_gate.op.type.name
        phases = [param / 2 for param in tk_gate.op.params]
        if name == "CRy":
            return Controlled(Ry(*phases))
        if name in GATES and phases:
            return GATES[name](*phases)
        if name in GATES:
            return GATES[name]
        if name.removesuffix("dg") in GATES:
            gate = GATES[name.removesuffix("dg")]
            return gate.dagger()  # ty: ignore[missing-argument]
        raise NotImplementedError(f"Unsupported tket operation: {name}")

    @classmethod
    def _to_optyx_from_tket(cls, underlying_circuit):
        """
        Convert a tket circuit to a photonic channel diagram.
        """
        # pylint: disable=import-outside-toplevel,too-many-locals
        if getattr(underlying_circuit, "post_selection", None):
            raise NotImplementedError(
                "Post-selection in tket circuits is not supported.")
        if getattr(underlying_circuit, "post_processing", None):
            raise NotImplementedError(
                "Classical post-processing in tket circuits is not supported.")
        if getattr(underlying_circuit, "scalar", 1) != 1:
            raise NotImplementedError(
                "Mixed scalar scaling in tket circuits is not supported.")

        permutation = underlying_circuit.implicit_qubit_permutation()
        if any(key != value for key, value in permutation.items()):
            # the commands omit implicit wire swaps, so make them explicit
            underlying_circuit = underlying_circuit.copy()
            underlying_circuit.replace_implicit_wire_swaps()
        tk_qubits = list(underlying_circuit.qubits)
        tk_bits = list(underlying_circuit.bits)
        n_qubits = len(tk_qubits)
        dom = qubit ** n_qubits @ bit ** len(tk_bits)
        result = Diagram.id(dom)
        phase = underlying_circuit.phase

        for tk_gate in underlying_circuit.get_commands():
            name = tk_gate.op.type.name
            if name in ("Barrier", "noop"):
                continue
            if name == "Measure":
                if (tk_gate.op.params or len(tk_gate.qubits) != 1
                        or len(tk_gate.bits) != 1):
                    raise NotImplementedError(
                        f"Unsupported tket operation: {name}")
                box = QubitChannel.from_discopy(quantum_discopy.Measure(
                    destructive=False, override_bits=True))
                targets = [
                    tk_qubits.index(tk_gate.qubits[0]),
                    n_qubits + tk_bits.index(tk_gate.bits[0]),
                ]
            else:
                if tk_gate.bits:
                    raise NotImplementedError(
                        f"Unsupported tket operation: {name}")
                box = QubitChannel.from_discopy(
                    cls._discopy_gate_from_tket(tk_gate))
                targets = [tk_qubits.index(q) for q in tk_gate.qubits]
            offset = min(targets)
            before = [i for i in range(offset) if i not in targets]
            after = [i for i in range(offset, len(dom)) if i not in targets]
            perm = Diagram.permutation(before + targets + after, dom)
            left = perm.cod[:len(before)]
            right = perm.cod[len(before) + len(targets):]
            result >>= perm >> left @ box @ right >> perm.dagger()

        if getattr(phase, "free_symbols", None):
            result @= Scalar(exp(I * pi * phase))
        elif not np.isclose(float(phase) % 2, 0) and not np.isclose(
                float(phase) % 2, 2):
            result @= Scalar(complex(np.exp(1j * np.pi * float(phase))))
        return result

    @classmethod
    def _to_optyx_from_pyzx(cls, underlying_circuit):
        """
        Convert a PyZX circuit to a photonic channel diagram.
        """
        return zx2qubits(quantum_zx.Diagram.from_pyzx(underlying_circuit))

    @classmethod
    def _to_optyx_from_discopy(cls, underlying_circuit):
        """
        Convert a discopy circuit to a photonic channel diagram.
        """

        # pylint: disable=invalid-name
        def ob(o):
            name = o.inside[0].name
            if name == "qubit":
                return qubit**len(o)
            if name == "bit":
                return bit**len(o)
            raise TypeError(f"Unsupported object type: {name}")

        return symmetric.Functor(
            ob_map=ob,
            ar_map=QubitChannel.from_discopy,
            dom=quantum_discopy.circuit.Circuit,
            cod=Diagram,
        )(underlying_circuit)

    @classmethod
    def _to_optyx_from_zx(cls, underlying_circuit):
        return underlying_circuit

    @classmethod
    def _to_optyx_from_graphix(cls, underlying_circuit):
        """
        Convert a Graphix measurement pattern to a photonic ZX diagram,
        through the pyzx graph of its open graph.
        """
        open_graph = underlying_circuit.to_opengraph().to_bloch()
        if open_graph.output_cliffords:
            raise NotImplementedError(
                "A pattern with Clifford commands on its outputs.")
        return cls._to_optyx_from_pyzx(cls._to_pyzx_from_graphix(open_graph))

    @staticmethod
    def _to_pyzx_from_graphix(open_graph):
        """
        The pyzx graph of a graphix open graph with Bloch measurements:
        a Z spider per node, a Hadamard edge per edge, the angle of an XY
        measurement as the phase of its node and a YZ measurement as a
        phase gadget. Adapted from ``to_pyzx_graph`` in graphix 0.2's
        ``graphix.pyzx``, which graphix 0.4 dropped (Apache-2.0,
        https://github.com/TeamGraphix/graphix).
        """
        # pylint: disable=import-outside-toplevel
        from graphix.fundamentals import Plane
        from pyzx import Graph, VertexType, EdgeType

        graph = Graph()

        def add_vertices(number, vertex_type):
            vertices = graph.add_vertices(number)
            for vertex in vertices:
                graph.set_type(vertex, vertex_type)
            return vertices

        inputs = add_vertices(
            len(open_graph.input_nodes), VertexType.BOUNDARY)
        graph.set_inputs(tuple(inputs))
        body = add_vertices(len(open_graph.graph), VertexType.Z)
        gadgets = [node for node, measurement
                   in open_graph.measurements.items()
                   if measurement.plane == Plane.YZ]
        gadget_vertices = add_vertices(len(gadgets), VertexType.Z)
        outputs = add_vertices(
            len(open_graph.output_nodes), VertexType.BOUNDARY)
        graph.set_outputs(tuple(outputs))

        to_pyzx = dict(zip(open_graph.graph.nodes(), body))
        for vertex, node in zip(inputs, open_graph.input_nodes):
            graph.add_edge((vertex, to_pyzx[node]))
        for vertex, node in zip(outputs, open_graph.output_nodes):
            graph.add_edge((vertex, to_pyzx[node]))
        graph.add_edges(
            ((to_pyzx[a], to_pyzx[b]) for a, b in open_graph.graph.edges()),
            EdgeType.HADAMARD)
        for node, measurement in open_graph.measurements.items():
            if measurement.plane == Plane.XY:
                graph.set_phase(to_pyzx[node], Fraction(measurement.angle))
        for node, vertex in zip(gadgets, gadget_vertices):
            graph.add_edge((to_pyzx[node], vertex), EdgeType.HADAMARD)
            graph.set_phase(
                vertex, Fraction(open_graph.measurements[node].angle))
        return graph


class QubitChannel(Channel):
    """Qubit channel."""

    @classmethod
    def from_discopy(cls, discopy_circuit):
        """
        Turns a box of a discopy circuit into a channel: a measurement, a
        discard or an encoding here, any other gate through
        :data:`~discopy.quantum.zx.circuit2zx` and :data:`zx2qubits`.

        >>> from discopy.quantum import gates
        >>> assert QubitChannel.from_discopy(gates.CX) == Z(1, 2) @ Id(1)\\
        ...     >> Id(1) @ X(2, 1) @ Scalar(2 ** .5)
        """
        if isinstance(discopy_circuit, quantum_discopy.Discard):
            q = quantum_discopy.circuit.qubit
            if all(i == q for i in discopy_circuit.dom):
                return Discard(len(discopy_circuit.dom))
            return DiscardChannel(channel.Ty().tensor(*(
                qubit if i == q else bit for i in discopy_circuit.dom)))
        if isinstance(discopy_circuit, quantum_discopy.Measure):
            n = discopy_circuit.n_qubits
            dgrm = Measure(n)
            if discopy_circuit.override_bits:
                dgrm @= DiscardChannel(bit ** n)
            if discopy_circuit.destructive:
                return dgrm
            perm = [2 * i + j for j in (0, 1) for i in range(n)]
            return (
                dgrm
                >> Diagram.id(bit ** 0).tensor(*([classical.CopyBit(2)] * n))
                >> Diagram.permutation(perm, bit ** (2 * n))
                >> Encode(n) @ Diagram.id(bit ** n)
            )
        if isinstance(discopy_circuit, quantum_discopy.Encode):
            raise NotImplementedError(
                "Converting Encode to QubitChannel is not implemented."
            )
        return zx2qubits(quantum_zx.circuit2zx(discopy_circuit))


class Measure(MeasureChannel):
    """
    Ideal qubit measurement (in computational basis)
    from qubit to bit.
    """

    serialised_attrs = ("n", "dom", "cod", "is_dagger", "time_step")

    def __init__(self, n):
        self.n = n
        super().__init__(
            qubit**n
        )


class Discard(DiscardChannel):
    """
    Discard :math:`n` qubits.
    """

    serialised_attrs = ("n", "dom", "cod", "is_dagger", "time_step")

    def __init__(self, n):
        self.n = n
        super().__init__(
            qubit**n
        )


class Encode(EncodeChannel):
    """
    Encode :math:`n` bits into :math:`n` qubits.
    """

    serialised_attrs = ("n", "dom", "cod", "is_dagger", "time_step")

    def __init__(self, n):
        self.n = n
        super().__init__(
            bit**n
        )

# pylint: disable=invalid-name


class Z(Channel):
    """Z spider."""

    tikzstyle_name = "Z"
    color = "green"
    draw_as_spider = True

    serialised_attrs = (
        "n_legs_in", "n_legs_out", "phase", "dom", "cod", "is_dagger",
        "time_step")

    def __init__(self, n_legs_in, n_legs_out, phase=0):
        self.n_legs_in, self.n_legs_out = n_legs_in, n_legs_out
        kraus = zx.Z(n_legs_in, n_legs_out, phase)
        super().__init__(
            f"Z({phase})",
            kraus,
            qubit**n_legs_in,
            qubit**n_legs_out,
        )
        self.data = phase
        self.phase = phase

    def lambdify(self, *symbols, **kwargs):
        return lambda *xs: type(self)(
            len(self.dom),
            len(self.cod),
            lambdify(symbols, self.phase, **kwargs)(*xs)
        )

    def decomp(self):
        """Decompose the spider into elementary ZX generators.

        >>> assert Z(0, 0).decomp().dom == Z(0, 0).decomp().cod == qubit ** 0
        """
        n, m = len(self.dom), len(self.cod)
        phase = self.phase
        rot = Id(1) if phase == 0 else Z(1, 1, phase)
        legs_in = X(0, 1) >> H() if n == 0 \
            else self._make_spiders(n).dagger()
        legs_out = H() >> X(1, 0) if m == 0 else self._make_spiders(m)
        return legs_in >> rot >> legs_out

    @staticmethod
    def _make_spiders(n):
        """Constructs the Z spider 1 -> n from spiders 1 -> 2.

        >>> assert len(Z._make_spiders(6)) == 5
        """
        spider = Id(1)
        for k in range(n - 1):
            spider = spider >> Z(1, 2) @ Id(k)
        return spider

    def dual_rail(self):
        """Convert to dual-rail encoding."""

        create = modes.Create(1)
        annil = modes.Select(1)
        comonoid = Channel("Split", zw.Split(2))
        monoid = Channel("Merge", zw.Merge(2))
        BS = modes.BS

        n, m = len(self.dom), len(self.cod)
        phase = self.phase
        if (n, m) == (0, 1):
            return create >> comonoid
        if (n, m) == (1, 1):
            return qmode @ modes.Phase(phase)
        if (n, m, phase) == (2, 1, 0):
            return (
                qmode @
                (monoid >> annil) @
                qmode
                )
        if (n, m, phase) == (1, 2, 0):
            plus = create >> comonoid
            bot = (
                (plus >> qmode @ plus @ qmode) @
                (qmode @ plus @ qmode)
            )
            mid = qmode**2 @ BS.dagger() @ BS @ qmode**2
            fusion = (
                qmode @ plus.dagger() @
                qmode >> plus.dagger()
            )
            return (
                bot >> mid >> (qmode**2 @
                               fusion @ qmode**2)
                )
        raise NotImplementedError(f"No translation of {self} in QPath.")

    def dagger(self):
        return type(self)(
            len(self.cod),
            len(self.dom),
            -self.phase
        ).delay(self.time_step or 0)


# pylint: disable=invalid-name
class X(Channel):
    """X spider."""

    tikzstyle_name = "X"
    color = "red"
    draw_as_spider = True

    serialised_attrs = (
        "n_legs_in", "n_legs_out", "phase", "dom", "cod", "is_dagger",
        "time_step")

    def __init__(self, n_legs_in, n_legs_out, phase=0):
        self.n_legs_in, self.n_legs_out = n_legs_in, n_legs_out
        kraus = zx.X(n_legs_in, n_legs_out, phase)
        super().__init__(
            f"X({phase})",
            kraus,
            qubit**n_legs_in,
            qubit**n_legs_out,
        )
        self.data = phase
        self.phase = phase

    def lambdify(self, *symbols, **kwargs):
        return lambda *xs: type(self)(
            len(self.dom),
            len(self.cod),
            lambdify(symbols, self.phase, **kwargs)(*xs),
        )

    def decomp(self):
        """Decompose the spider into elementary ZX generators."""
        n, m = len(self.dom), len(self.cod)
        phase = self.phase
        if (n, m) in ((1, 0), (0, 1)):
            return self
        box = (
            Id(0).tensor(*[H()] * n) >>
            Z(n, m, phase) >>
            Id(0).tensor(*[H()] * m)
        )
        return box.decomp()

    def dual_rail(self):
        """Convert to dual-rail encoding."""
        root2 = modes.Scalar(2**0.5)
        unit = modes.Create(0)
        counit = modes.Select(0)
        create = modes.Create(1)
        annil = modes.Select(1)
        BS = modes.BS
        n, m = len(self.dom), len(self.cod)
        phase = 1 + self.phase if self.phase < 0 else self.phase
        if (n, m, phase) == (0, 1, 0):
            return create @ unit @ root2
        if (n, m, phase) == (0, 1, 0.5):
            return unit @ create @ root2
        if (n, m, phase) == (1, 0, 0):
            return annil @ counit @ root2
        if (n, m, phase) == (1, 0, 0.5):
            return counit @ annil @ root2
        if (n, m, phase) == (1, 1, 0.25):
            return BS @ modes.Scalar(np.exp(-1j * np.pi / 4))
        if (n, m, phase) == (1, 1, 0.75):
            return BS.dagger() @ modes.Scalar(np.exp(1j * np.pi / 4))
        raise NotImplementedError(f"No translation of {self} in QPath.")

    def dagger(self):
        return type(self)(
            len(self.cod),
            len(self.dom),
            -self.phase
        ).delay(self.time_step or 0)


# pylint: disable=invalid-name
class H(Channel):
    """Hadamard gate."""

    tikzstyle_name = "H"
    color = "yellow"

    serialised_attrs = ("dom", "cod", "is_dagger", "time_step")

    def __init__(self):
        super().__init__(
            "H",
            zx.H,
            qubit,
            qubit,
        )

    def decomp(self):
        """Hadamard is already an elementary generator."""
        return H()

    def dual_rail(self):
        """Convert to dual-rail encoding."""
        return modes.HadamardBS()

    def dagger(self):
        return self


class Scalar(Channel):
    """
    Scalar.
    """

    serialised_attrs = ("value", "dom", "cod", "is_dagger", "time_step")

    def __init__(self, value: float):
        value = value + 0
        self.value = value
        super().__init__(
            f"Scalar({value})",
            zx.scalar(value),
            qubit**0,
            qubit**0,
        )
        self.data = value

    def lambdify(self, *symbols, **kwargs):
        return lambda *xs: self.rebuild(
            value=lambdify(symbols, self.data, **kwargs)(*xs))

    def decomp(self):
        """A scalar is already an elementary generator."""
        return Scalar(self.data)

    def dual_rail(self):
        """Convert to dual-rail encoding."""
        return modes.Scalar(self.data)

    def dagger(self):
        return type(self)(np.conj(self.data)).delay(self.time_step or 0)


class BitFlipError(Channel):
    """
    The bit-flip error channel :math:`p \\rho + (1 - p) X \\rho X`.

    Its environment bit carries the weight
    :math:`\\mathrm{diag}(\\sqrt{2p}, \\sqrt{2(1 - p)})`, built from two
    :class:`~discopy.photonic.core.zx.ZBox` and two NOT so that nothing divides
    by :math:`p`.

    >>> rho = BitFlipError(0).double().to_tensor().eval().array
    >>> assert np.allclose(rho.reshape(4, 4), np.kron(
    ...     [[0, 1], [1, 0]], [[0, 1], [1, 0]]))
    """

    serialised_attrs = ("prob", "dom", "cod", "is_dagger", "time_step")

    def __init__(self, prob):
        self.prob = prob
        x_error = zx.X(1, 2) >> zx.Id(1) @ (
            zx.X(1, 1, .5) >> zx.ZBox(1, 1, np.sqrt(2 * prob))
            >> zx.X(1, 1, .5) >> zx.ZBox(1, 1, np.sqrt(2 * (1 - prob))))
        super().__init__(
            name=f"BitFlipError({prob})",
            kraus=x_error,
            dom=qubit,
            cod=qubit,
            env=diagram.Bit(1),
        )

    def dagger(self):
        return self


class DephasingError(Channel):
    """
    The dephasing error channel :math:`p \\rho + (1 - p) Z \\rho Z`,
    the :class:`BitFlipError` conjugated by a Hadamard.

    >>> rho = DephasingError(0).double().to_tensor().eval().array
    >>> assert np.allclose(rho.reshape(4, 4), np.kron(
    ...     [[1, 0], [0, -1]], [[1, 0], [0, -1]]))
    """
    serialised_attrs = ("prob", "dom", "cod", "is_dagger", "time_step")

    def __init__(self, prob):
        self.prob = prob
        z_error = zx.H >> BitFlipError(prob).kraus >> zx.H @ zx.Id(1)
        super().__init__(
            name=f"DephasingError({prob})",
            kraus=z_error,
            dom=qubit,
            cod=qubit,
            env=diagram.Bit(1),
        )

    def dagger(self):
        return self


def basis_value(
    value: Literal[0, 1, "+", "-"]
) -> Literal[0, 1, "+", "-"]:
    """
    Read ``"0"``/``"1"`` (the natural string spelling next to ``"+"``/
    ``"-"``) as the integers ``0``/``1``, and reject anything else.

    >>> assert basis_value("1") == basis_value(1) == 1
    >>> assert basis_value("+") == "+"
    """
    if value in ("0", "1"):
        return int(value)
    if value not in (0, 1, "+", "-"):
        raise ValueError(
            f"Invalid basis state {value!r}, expected one of 0, 1, '+', '-'")
    return value


class Ket(Channel):
    """Computational basis state for qubits"""

    def __init__(
        self, value: Literal[0, 1, "+", "-"], cod: channel.Ty = qubit
    ) -> None:
        value = basis_value(value)
        self.value = value
        spider = zx.X if value in (0, 1) else zx.Z
        phase = 0 if value in (0, "+") else 0.5
        kraus = spider(0, 1, phase) @ diagram.Scalar(1 / np.sqrt(2))
        super().__init__(f"|{value}>", kraus, cod=cod)

    def rotate(self, left=False):
        """
        The transpose of a ket is the bra of the same value, delayed as the
        ket is (next#410).

        >>> assert Ket("+").rotate() == Bra("+")
        >>> assert Ket(1).delay().rotate().rotate() == Ket(1).delay()
        """
        del left
        step = self.time_step or 0
        return Bra(self.value, self.cod.delay(-step)).delay(step)


class Bra(Channel):
    """Post-selected measurement for qubits"""

    def __init__(
        self, value: Literal[0, 1, "+", "-"], dom: channel.Ty = qubit
    ) -> None:
        value = basis_value(value)
        self.value = value
        spider = zx.X if value in (0, 1) else zx.Z
        phase = 0 if value in (0, "+") else 0.5
        kraus = spider(1, 0, phase) @ diagram.Scalar(1 / np.sqrt(2))
        super().__init__(f"<{value}|", kraus, dom=dom)

    def rotate(self, left=False):
        """
        The transpose of a bra is the ket of the same value, see
        :meth:`Ket.rotate`.

        >>> assert Bra(0).rotate() == Ket(0)
        """
        del left
        step = self.time_step or 0
        return Ket(self.value, self.dom.delay(-step)).delay(step)


def Id(n):
    """
    Qubit identity wire.
    """
    return Diagram.id(n) if \
        isinstance(n, channel.Ty) else Diagram.id(qubit**n)


def box2qubits(box: quantum_zx.Box) -> Diagram:
    """
    The qubit channel of a box of :mod:`~discopy.quantum.zx`: a spider is
    :class:`Z` or :class:`X`, a :class:`~discopy.quantum.zx.Y` spider that of
    its :meth:`~discopy.quantum.zx.Y.to_x`, a Z box the channel of a
    :class:`~discopy.photonic.core.zx.ZBox`, the Hadamard :class:`H` and a
    scalar :class:`Scalar`.

    >>> assert box2qubits(quantum_zx.X(2, 1, .5)) == X(2, 1, .5)
    >>> assert box2qubits(quantum_zx.ZBox(1, 1, 2)).kraus == zx.ZBox(1, 1, 2)
    """
    n_legs_in, n_legs_out = len(box.dom), len(box.cod)
    if isinstance(box, quantum_zx.Y):
        return zx2qubits(box.to_x())
    if isinstance(box, quantum_zx.ZBox):
        kraus = zx.ZBox(n_legs_in, n_legs_out, box.data)
        return Channel(kraus.name, kraus)
    if isinstance(box, (quantum_zx.Z, quantum_zx.X)):
        spider = Z if isinstance(box, quantum_zx.Z) else X
        return spider(n_legs_in, n_legs_out, box.phase)
    if box == quantum_zx.H:
        return H()
    if isinstance(box, quantum_zx.Scalar):
        return Scalar(box.data)
    raise NotImplementedError(f"{box} has no qubit channel.")


zx2qubits = symmetric.Functor(
    ob_map=lambda typ: qubit ** len(typ), ar_map=box2qubits,
    dom=quantum_zx.Diagram, cod=Diagram)
