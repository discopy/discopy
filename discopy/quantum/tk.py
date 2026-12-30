# -*- coding: utf-8 -*-

"""
Interface with pytket.

Summary
-------

.. autosummary::
    :template: class.rst
    :nosignatures:
    :toctree:

    Circuit

.. admonition:: Functions

    .. autosummary::
        :template: function.rst
        :nosignatures:
        :toctree:

        to_tk
        from_tk
"""

from unittest.mock import Mock

import pytket as tk
from pytket.circuit import Bit, Op, OpType, Qubit
from pytket.utils import probs_from_counts

from discopy.quantum.circuit import (
    Functor, Id, Permutation, bit, qubit, Circuit as Diagram)
from discopy.quantum.gates import (
    ClassicalGate, Controlled, QuantumGate, Bits, Bra, Digits, Ket,
    Scalar, MixedScalar, GATES, X, Ry, Rotation,
    format_number, Discard, Measure)
from discopy.utils import assert_isinstance

OPTYPE_MAP = {"H": OpType.H,
              "X": OpType.X,
              "Y": OpType.Y,
              "Z": OpType.Z,
              "S": OpType.S,
              "T": OpType.T,
              "Rx": OpType.Rx,
              "Ry": OpType.Ry,
              "Rz": OpType.Rz,
              "U1": OpType.U1,
              "CX": OpType.CX,
              "CY": OpType.CY,
              "CZ": OpType.CZ,
              "CCX": OpType.CCX,
              "CRx": OpType.CRx,
              "CRy": OpType.CRy,
              "CRz": OpType.CRz,
              "CU1": OpType.CU1,
              "SWAP": OpType.SWAP,
              }


class Circuit(tk.Circuit):
    """
    Extend pytket.Circuit with counts post-processing.
    """
    @staticmethod
    def upgrade(tk_circuit):
        """ Takes a :class:`pytket.Circuit`, returns a :class:`Circuit`. """
        result = Circuit(tk_circuit.n_qubits, len(tk_circuit.bits))
        for gate in tk_circuit:
            name, inputs = gate.op.type.name, gate.op.params + [
                x.index[0] for x in gate.qubits + gate.bits]
            result.__getattribute__(name)(*inputs)
        return result

    def __init__(self, n_qubits=0, n_bits=0,
                 post_selection=None, scalar=None, post_processing=None):
        self.post_selection = post_selection or {}
        self.scalar = scalar or 1
        self.post_processing = post_processing\
            or Id(bit ** (n_bits - len(self.post_selection)))
        super().__init__(n_qubits, n_bits)

    def __repr__(self):
        def repr_gate(gate):
            name, inputs = gate.op.type.name, gate.op.params + [
                x.index[0] for x in gate.qubits + gate.bits]
            return f"{name}({', '.join(map(str, inputs))})"
        str_bits = f", {len(self.bits)}" if self.bits else ""
        init = [f"tk.Circuit({self.n_qubits}{str_bits})"]
        gates = list(map(repr_gate, list(self)))
        post_select = [f"post_select({self.post_selection})"]\
            if self.post_selection else []
        scalar = [f"scale({format_number(x)})"
                  for x in [self.scalar] if x != 1]
        post_process = [f"post_process({repr(d)})"
                        for d in [self.post_processing] if d]
        return ".".join(init + gates + post_select + scalar + post_process)

    def __getstate__(self):
        state = super().__getstate__()
        state[0].update(self.__dict__)
        return state

    def __setstate__(self, state):
        for attr in ["scalar", "post_selection", "post_processing"]:
            setattr(self, attr, state[0].pop(attr))
        super().__setstate__(state)

    @property
    def n_bits(self):
        """ Number of bits in a circuit. """
        return len(self.bits)

    def add_bit(self, unit, offset=None):
        """ Add a bit, update post_processing. """
        if offset is not None:
            self.post_processing @= Id(bit)
            self.post_processing >>= Id(bit ** offset)\
                @ Diagram.swap(self.post_processing.cod[offset:-1], bit)
        super().add_bit(unit)

    def rename_units(self, renaming):
        """ Rename units in a circuit. """
        bits_to_rename = [
            old for old in renaming.keys()
            if isinstance(old, Bit) and old.index[0] in self.post_selection]
        post_selection_renaming = {
            renaming[old].index[0]: self.post_selection[old.index[0]]
            for old in bits_to_rename}
        for old in bits_to_rename:
            del self.post_selection[old.index[0]]
        self.post_selection.update(post_selection_renaming)
        super().rename_units(renaming)

    def scale(self, number):
        """ Scale a circuit by a given number. """
        self.scalar *= number
        return self

    def post_select(self, post_selection):
        """ Post-select bits on a a given value. """
        self.post_selection.update(post_selection)
        return self

    def post_process(self, process):
        """ Classical post-processing. """
        self.post_processing >>= process
        return self

    def get_counts(self, *others, backend=None, **params):
        """ Runs a circuit on a backend and returns the counts. """
        n_shots = params.get("n_shots", 2**10)
        scale = params.get("scale", True)
        post_select = params.get("post_select", True)
        compilation = params.get("compilation")
        normalize = params.get("normalize", True)
        measure_all = params.get("measure_all", False)
        seed = params.get("seed")
        if measure_all:
            for circuit in (self, ) + others:
                circuit.measure_all()
        if compilation is not None:
            for circuit in (self, ) + others:
                compilation.apply(circuit)
        handles = backend.process_circuits(
            (self, ) + others, n_shots=n_shots, seed=seed)
        counts = [backend.get_result(h).get_counts() for h in handles]
        if normalize:
            counts = list(map(probs_from_counts, counts))
        if post_select:
            for i, circuit in enumerate((self, ) + others):
                post_selected = dict()
                for bitstring, count in counts[i].items():
                    if all(bitstring[index] == value
                           for index, value in circuit.post_selection.items()):
                        key = tuple(
                            value for index, value in enumerate(bitstring)
                            if index not in circuit.post_selection)
                        post_selected.update({key: count})
                counts[i] = post_selected
        if scale:
            for i, circuit in enumerate((self, ) + others):
                for bitstring in counts[i]:
                    counts[i][bitstring] *= circuit.scalar
        return counts


def to_tk(circuit):
    """
    Takes a :class:`quantum.Circuit <discopy.quantum.Circuit>`, returns a
    :class:`Circuit`.
    """
    # bits and qubits are lists of register indices, at layer i we want
    # len(bits) == circuit[:i].cod.count(bit) and same for qubits
    tk_circ, bits, qubits = Circuit(), [], []
    circuit = circuit.to_gates().init_and_discard()
    if any(x.time_step for box in circuit.boxes
           for x in (box.dom @ box.cod).inside):
        raise NotImplementedError

    def remove_ket1(box):
        if not isinstance(box, Ket):
            return box
        x_gates = Id().tensor(*(X if x else Id(qubit) for x in box.bitstring))
        return Ket(*(len(box.bitstring) * (0, ))) >> x_gates

    def prepare_qubits(qubits, box, offset):
        renaming = dict()
        start = tk_circ.n_qubits if not qubits else 0\
            if not offset else qubits[offset - 1] + 1
        for i in range(start, tk_circ.n_qubits):
            old = Qubit("q", i)
            new = Qubit("q", i + len(box.cod))
            renaming.update({old: new})
        tk_circ.rename_units(renaming)
        tk_circ.add_blank_wires(len(box.cod))
        return qubits[:offset] + list(range(start, start + len(box.cod)))\
            + [i + len(box.cod) for i in qubits[offset:]]

    def prepare_bits(bits, box, offset):
        if tk_circ.post_processing or offset == len(bits):
            start = tk_circ.n_bits
            for i in range(len(box.cod)):
                tk_circ.add_bit(Bit(start + i), offset=offset + i)
        else:
            start = bits[offset]
            tk_circ.rename_units({
                Bit(i): Bit(i + len(box.cod))
                for i in range(start, tk_circ.n_bits)})
            tk_circ.post_processing @= Id(box.cod)
            for i in range(start, start + len(box.cod)):
                tk_circ.add_bit(Bit(i))
        return bits[:offset] + list(range(start, start + len(box.cod)))\
            + [i + len(box.cod) if i >= start else i for i in bits[offset:]]

    def discard_bits(bits, offset, n_bits):
        right = Id(tk_circ.post_processing.cod[offset + n_bits:])
        tk_circ.post_process(
            Id(bit ** offset) @ Discard(bit ** n_bits) @ right)
        return bits[:offset] + bits[offset + n_bits:]

    def measure_qubits(qubits, bits, box, bit_offset, qubit_offset):
        if isinstance(box, Measure) and box.override_bits\
                and tk_circ.post_processing:
            bits = discard_bits(bits, bit_offset, box.n_qubits)
            box = Measure(box.n_qubits, box.destructive)
        if isinstance(box, Measure) and box.override_bits:
            for j in range(box.n_qubits):
                i_bit = bits[bit_offset + j]
                i_qubit = qubits[qubit_offset + j]
                tk_circ.Measure(i_qubit, i_bit)
        else:
            for j, _ in enumerate(box.dom):
                i_bit, i_qubit = len(tk_circ.bits), qubits[qubit_offset + j]
                offset = bit_offset + j if isinstance(box, Measure) else None
                tk_circ.add_bit(Bit(i_bit), offset=offset)
                tk_circ.Measure(i_qubit, i_bit)
                if isinstance(box, Bra):
                    tk_circ.post_select({i_bit: box.bitstring[j]})
                if isinstance(box, Measure):
                    bits = (bits[:bit_offset + j] + [i_bit]
                            + bits[bit_offset + j:])
        if isinstance(box, Bra)\
                or isinstance(box, Measure) and box.destructive:
            n_qubits = box.dom.count(qubit)
            qubits = qubits[:qubit_offset] + qubits[qubit_offset + n_qubits:]
        return bits, qubits

    def swap(i, j, unit_factory=Qubit):
        old, new = unit_factory(i), unit_factory(j)
        tk_circ.rename_units({old: new, new: old})

    def permute(box, left, typ):
        positions = [i for i, x in enumerate(box.dom) if x == typ]
        perm = [positions.index(i) for i in box.perm if box.dom[i] == typ]
        offset = left.count(typ)
        if perm == sorted(perm):
            return
        if typ == bit and tk_circ.post_processing:
            right = Id(tk_circ.post_processing.cod[offset + len(perm):])
            tk_circ.post_process(
                Id(bit ** offset)
                @ Diagram.permutation(perm, bit ** len(perm)) @ right)
            return
        units, unit_factory = (qubits, Qubit) if typ == qubit else (bits, Bit)
        current, position = list(range(len(perm))), list(range(len(perm)))
        for i, source in enumerate(perm):
            j = position[source]
            if i != j:
                swap(units[offset + i], units[offset + j],
                     unit_factory=unit_factory)
                current[i], current[j] = current[j], current[i]
                position[current[j]], position[source] = j, i

    def add_gate(qubits, box, offset):
        controls = []
        while isinstance(box, Controlled):
            width, distance = len(box.controlled.dom), box.distance
            controls.append(qubits[
                offset if distance > 0 else offset + width - distance - 1])
            offset, box = offset + max(distance, 0), box.controlled
        name = len(controls) * "C"\
            + (type(box).__name__ if isinstance(box, Rotation) else box.name)
        if name not in OPTYPE_MAP:
            raise NotImplementedError
        params = [2 * box.phase] if isinstance(box, Rotation) else []
        op = Op.create(OPTYPE_MAP[name], params)
        if box.is_dagger:
            op = op.dagger
        tk_circ.add_gate(op, controls + [
            qubits[offset + j] for j in range(len(box.dom))])
        if box.z and box.name == "Y" and controls:
            tk_circ.Z(*controls)
        elif box.z and box.name == "Y":
            tk_circ.add_phase(1)

    circuit = Functor(ob_map=lambda x: x, ar_map=remove_ket1)(circuit)
    for layer in circuit.inside:
        (box, offset), = layer.boxes_and_offsets
        left = layer.dom[:offset]
        if isinstance(box, Ket):
            qubits = prepare_qubits(qubits, box, left.count(qubit))
        elif isinstance(box, Digits) and box._dim == 2 and not box.is_dagger:
            if 1 in box.bitstring:
                raise NotImplementedError
            bits = prepare_bits(bits, box, left.count(bit))
        elif isinstance(box, (Measure, Bra)):
            bits, qubits = measure_qubits(
                qubits, bits, box, left.count(bit), left.count(qubit))
        elif isinstance(box, Discard):
            if box.dom.count(bit):
                bits = discard_bits(bits, left.count(bit), box.dom.count(bit))
            qubits = qubits[:left.count(qubit)]\
                + qubits[left.count(qubit) + box.dom.count(qubit):]
        elif isinstance(box, Permutation):
            permute(box, left, qubit)
            permute(box, left, bit)
        elif isinstance(box, Scalar):
            tk_circ.scale(
                box.array if box.is_mixed else abs(box.array) ** 2)
        elif isinstance(box, ClassicalGate)\
                or isinstance(box, Digits) and box._dim == 2\
                and box.is_dagger:
            off = left.count(bit)
            right = Id(tk_circ.post_processing.cod[off + len(box.dom):])
            tk_circ.post_process(Id(bit ** off) @ box @ right)
        elif isinstance(box, QuantumGate):
            add_gate(qubits, box, left.count(qubit))
        else:  # pragma: no cover
            raise NotImplementedError
    return tk_circ


def from_tk(tk_circuit):
    """
    Translates from tket to discopy.
    """
    assert_isinstance(tk_circuit, tk.Circuit)
    if not isinstance(tk_circuit, Circuit):
        tk_circuit = Circuit.upgrade(tk_circuit)
    n_bits = tk_circuit.n_bits - len(tk_circuit.post_selection)
    n_qubits = tk_circuit.n_qubits

    def box_from_tk(tk_gate):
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
        raise NotImplementedError

    def make_units_adjacent(tk_gate):
        indices = list(range(n_qubits))
        offset = tk_gate.qubits[0].index[0]
        swaps = Id(qubit ** n_qubits @ bit ** n_bits)
        for i, tk_qubit in enumerate(tk_gate.qubits[1:]):
            source = indices.index(tk_qubit.index[0])
            target = offset + i + 1
            if source < target:
                left, right = swaps.cod[:source], swaps.cod[target:]
                swap = Diagram.swap(
                    swaps.cod[source:source + 1], swaps.cod[source + 1:target])
                offset, target = offset - 1, target - 1
            elif source > target:
                left, right = swaps.cod[:target], swaps.cod[source + 1:]
                swap = Diagram.swap(
                    swaps.cod[target:source], swaps.cod[source:source + 1])
            else:  # pragma: no cover
                continue  # units are adjacent already
            swaps = swaps >> Id(left) @ swap @ Id(right)
            indices.insert(target, indices.pop(source))
        return offset, swaps
    circuit = Id().tensor(*(n_qubits * [Ket(0)] + n_bits * [Bits(0)]))
    bras = {}
    for tk_gate in tk_circuit.get_commands():
        if tk_gate.op.type.name == "Measure":
            offset = tk_gate.qubits[0].index[0]
            bit_index = tk_gate.bits[0].index[0]
            if bit_index in tk_circuit.post_selection:
                bras[offset] = tk_circuit.post_selection[bit_index]
                continue  # post selection happens at the end
            bit_index -= sum(i < bit_index for i in tk_circuit.post_selection)
            box = Measure(destructive=False, override_bits=True)
            swaps = Id(circuit.cod[:offset + 1])
            swaps = swaps @ Diagram.swap(
                circuit.cod[offset + 1:n_qubits + bit_index],
                circuit.cod[n_qubits:][bit_index: bit_index + 1])\
                @ Id(circuit.cod[n_qubits + bit_index + 1:])
        else:
            box = box_from_tk(tk_gate)
            offset, swaps = make_units_adjacent(tk_gate)
        left, right = swaps.cod[:offset], swaps.cod[offset + len(box.dom):]
        circuit = circuit >> swaps >> Id(left) @ box @ Id(right) >> swaps[::-1]
    circuit = circuit >> Id().tensor(*(
        Bra(bras[i]) if i in bras
        else Discard() if x == qubit else Id(bit)
        for i, x in enumerate(circuit.cod)))
    if tk_circuit.scalar != 1:
        circuit = circuit @ MixedScalar(tk_circuit.scalar)
    return circuit >> tk_circuit.post_processing


def mockBackend(*counts):
    """ Takes a list of counts, returns a mock backend that outputs them. """
    def get_result(i):
        result = Mock()
        result.get_counts.return_value = counts[i]
        return result
    mock = Mock()
    mock.process_circuits.return_value = list(range(len(counts)))
    mock.get_result = get_result
    return mock
