import numpy as np
import pytest

import discopy
from discopy import photonic
from discopy.photonic import modes, qubits
from discopy.photonic.channel import bit, mode, qubit
from discopy.photonic.classical import *
from discopy.photonic.classical import (
    Bit, BitControlledGate, Id, PostselectBit, PostselectDigit)
from discopy.photonic.core.truncation import compare_arrays_of_different_sizes

def test_addn():
    d_1 = Digit(2, 3) >> Add(2)
    d_2 = Digit(5)

    assert compare_arrays_of_different_sizes(d_1.double().to_tensor().eval().array,
                       d_2.double().to_tensor().eval().array)

def test_sub_subtracts_the_first_number_from_the_second():
    for x, y in [(2, 5), (0, 4), (3, 3), (5, 2), (4, 0)]:
        array = (Digit(x, y) >> Sub()).double().to_tensor().eval().array
        support = np.flatnonzero(array)
        assert support.tolist() == ([y - x] if y >= x else [])
        assert np.allclose(array.flat[support], 1)

def test_multiplyn():
    d_1 = Digit(2, 3) >> Multiply()
    d_2 = Digit(6)

    assert compare_arrays_of_different_sizes(d_1.double().to_tensor().eval().array,
                          d_2.double().to_tensor().eval().array)

def test_dividen():
    d_1 = Digit(6, 2) >> Divide()
    d_2 = Digit(3)

    assert compare_arrays_of_different_sizes(d_1.double().to_tensor().eval().array,
                          d_2.double().to_tensor().eval().array)

def test_mod2():
    d_1 = Digit(5) >> Mod2()
    d_3 = Bit(1)

    assert compare_arrays_of_different_sizes(d_1.double().to_tensor().eval().array,
                            d_3.double().to_tensor().eval().array)

def test_copyn():
    d_1 = Digit(2) >> CopyN(3)
    d_2 = Digit(2, 2, 2)

    assert compare_arrays_of_different_sizes(d_1.double().to_tensor().eval().array,
                            d_2.double().to_tensor().eval().array)

def test_swapn():
    d_1 = Digit(2, 3) >> SwapN()
    d_2 = Digit(3, 2)

    assert compare_arrays_of_different_sizes(d_1.double().to_tensor().eval().array,
                            d_2.double().to_tensor().eval().array)

def test_postselectbit():
    d_1 = Bit(1, 0) >> PostselectBit(1, 0)
    d_2 = Scalar(1)

    assert compare_arrays_of_different_sizes(d_1.double().to_tensor().eval().array,
                            d_2.double().to_tensor().eval().array)

def test_postselectdigit():
    d_1 = Digit(2, 3, 4) >> PostselectDigit(2, 3, 4)
    d_2 = Scalar(1)

    assert compare_arrays_of_different_sizes(d_1.double().to_tensor().eval().array,
                            d_2.double().to_tensor().eval().array)

def test_notbit():
    d_1 = Bit(1) >> Not()
    d_2 = Bit(0)

    assert compare_arrays_of_different_sizes(d_1.double().to_tensor().eval().array,
                            d_2.double().to_tensor().eval().array)

def test_xorbit():
    d_1 = Bit(1, 0) >> Xor()
    d_2 = Bit(1)

    assert compare_arrays_of_different_sizes(d_1.double().to_tensor().eval().array,
                            d_2.double().to_tensor().eval().array)

def test_andbit():
    d_1 = Bit(1, 0) >> And()
    d_2 = Bit(0)

    assert compare_arrays_of_different_sizes(d_1.double().to_tensor().eval().array,
                            d_2.double().to_tensor().eval().array)

@pytest.mark.parametrize("bits", [(1, 1, 1), (1, 0, 1), (0, 0, 0)])
def test_and_n(bits):
    d_1 = Bit(*bits) >> And(3)
    d_2 = Bit(int(all(bits)))
    assert compare_arrays_of_different_sizes(d_1.double().to_tensor().eval().array,
                            d_2.double().to_tensor().eval().array)

def test_copybit():
    d_1 = Bit(1) >> CopyBit(3)
    d_2 = Bit(1, 1, 1)

    assert compare_arrays_of_different_sizes(d_1.double().to_tensor().eval().array,
                            d_2.double().to_tensor().eval().array)

def test_swapbit():
    d_1 = Bit(1, 0) >> SwapBit()
    d_2 = Bit(0, 1)

    assert compare_arrays_of_different_sizes(d_1.double().to_tensor().eval().array,
                            d_2.double().to_tensor().eval().array)

def test_orbit():
    d_1 = Bit(1, 0) >> Or()
    d_2 = Bit(1)

    assert compare_arrays_of_different_sizes(d_1.double().to_tensor().eval().array,
                            d_2.double().to_tensor().eval().array)

def test_zxh():
    d_1 = X(0, 1) >> H()
    d_2 = Z(0, 1)

    assert compare_arrays_of_different_sizes(d_1.double().to_tensor().eval().array,
                            d_2.double().to_tensor().eval().array)


def test_bit_controlled_diagram():
    """Copying and merging the target are applied whatever the bit, the
    phase between them only when the bit is one."""
    phase = qubits.Z(1, 2) >> qubits.Z(1, 1, .25) @ qubit >> qubits.Z(2, 1)
    controlled = BitControlledGate(phase)
    for value, expected in [(0, qubits.Z(1, 1)), (1, qubits.Z(1, 1, .25))]:
        assert np.allclose(
            (Bit(value) @ qubits.Ket("+") >> controlled).double()
            .to_tensor().eval().array,
            (qubits.Ket("+") >> expected).double().to_tensor().eval().array)
    assert BitControlledGate(phase, is_dagger=True) == controlled.dagger()



@pytest.mark.parametrize("n", [1, 2, 3, 4])
def test_xor_n_is_a_parity(n):
    """The truth table of `Xor(n)` sends each input to the parity of its
    bits, with probability one."""
    array = Xor(n).double().to_tensor().eval().array
    parity = [[int(bin(i).count("1") % 2 == out) for out in (0, 1)]
              for i in range(2 ** n)]
    assert np.allclose(array.reshape(2 ** n, 2), parity)


def test_bit_controlled_identity_discards_the_bit():
    controlled = BitControlledGate(qubits.Id(qubit))
    assert (controlled.dom, controlled.cod) == (bit @ qubit, qubit)
    for value in (0, 1):
        assert np.allclose(
            (Bit(value) @ qubits.Ket("+") >> controlled).double()
            .to_tensor().eval().array,
            qubits.Ket("+").double().to_tensor().eval().array)


BIT_CONTROLLED_GATES = [
    BitControlledGate(qubits.X(1, 1, .5), qubits.Id(1)),
    BitControlledGate(qubits.X(1, 1, .5), qubits.Z(1, 1, .25), is_dagger=True),
    BitControlledGate(qubits.X(1, 1, .5), qubits.Id(1), classical=True),
    BitControlledGate(modes.BS, modes.BS.dagger()),
    BitControlledGate(modes.PhaseShiftDR(.5)),
    BitControlledGate(modes.PhaseShiftDR(.5), is_dagger=True),
]


@pytest.mark.parametrize("term", BIT_CONTROLLED_GATES)
def test_bit_controlled_gate_is_transparent(term):
    namespace = {name: value for name, value in vars(discopy).items()
                 if not name.startswith("_")}
    assert "_BitControlledSingleBox" not in repr(term)
    assert eval(repr(term), {**namespace, "photonic": photonic}) == term


def test_bit_controlled_gate_equality_reads_its_gates():
    x, z = qubits.X(1, 1, .5), qubits.Z(1, 1, .5)
    controlled = BitControlledGate(x, qubits.Id(1))
    assert controlled.data == (x, qubits.Id(1))
    assert controlled != BitControlledGate(z, qubits.Id(1))
    assert controlled != BitControlledGate(x, z)
    assert controlled.dagger() == BitControlledGate(
        x, qubits.Id(1), is_dagger=True)


def test_classical_guards():
    with pytest.raises(ValueError, match="0s and 1s"):
        PostselectBit(2)
    with pytest.raises(ValueError, match="integers"):
        PostselectDigit(1.5)
    with pytest.raises(TypeError, match="channel.Ty"):
        Id(2)
    assert Bit(1) >> Id(bit) == Bit(1)


def test_bit_controlled_phase_shift_keeps_its_modes_quantum():
    from discopy.photonic.channel import qmode
    from discopy.photonic.modes import Phase
    gate = BitControlledPhaseShift(lambda bits: [0.5 * bits[0]])
    assert gate.cod == qmode
    assert (gate >> Phase(0.25)).cod == qmode


def test_bit_controlled_phase_shift_is_controlled_by_its_classical_mode():
    """The control is the `mode` declared after the `qmode`, so the photons
    on the `qmode` stay there, and half a turn on one arm of a Mach-Zehnder
    swaps its outputs."""
    from discopy.photonic.channel import Measure, qmode
    from discopy.photonic.modes import BS, Create
    gate = BitControlledPhaseShift(lambda control: [0.25 * control[0]])
    for photons, control in [(1, 2), (2, 1), (0, 3)]:
        kept = Create(photons) @ Digit(control) >> gate >> Measure(qmode)
        assert kept.eval().prob_dist()[photons, ] == pytest.approx(1)
    for control, outcome in [(0, (0, 1)), (2, (1, 0))]:
        mzi = Create(1, 0) @ Digit(control) >> BS @ mode >> qmode @ gate
        mzi >>= BS >> Measure(qmode ** 2)
        assert mzi.eval().prob_dist()[outcome] == pytest.approx(1)


def test_classical_diagram_eval():
    diagram = Digit(2) >> Mod2()
    assert not diagram.is_pure
    assert diagram.eval().prob_dist() == {(0, ): 1.0}


def test_classical_box_in_parallel_layer_is_not_pure():
    layer = (qubits.H() @ Digit(2)).foliation()
    assert len(layer.inside) == 1
    assert not layer.is_pure


def test_constructors_with_no_argument_are_rejected():
    """#387: a digit of no digits is ``Id()`` already, so the empty case is
    rejected rather than read as one mode or as the scalar one. This undoes
    #419's reading, on toumix's call of 11-09."""
    for constructor in (Digit, PostselectDigit, PostselectBit, Bit):
        with pytest.raises(ValueError):
            constructor()
    assert PostselectDigit(1).digits == Digit(1).photons == (1,)
    assert PostselectDigit(1).dom == Digit(1).cod == mode
    assert (Digit(1) >> PostselectDigit(1)).eval().prob_dist() == {(): 1.}
    assert np.isclose(
        (Bit(0) >> PostselectBit(0)).double().to_tensor().eval().array, 1)


def _classical_tree_terms():
    from sympy.abc import phi
    from discopy.photonic import classical
    from discopy.photonic.core import diagram, zx
    return [
        classical.Add(3),
        classical.And(),
        classical.And(3),
        classical.BinaryMatrix([[1, 0], [0, 1]]),
        classical.BinaryMatrix([1, 1]),
        BitControlledGate(modes.Phase(0.5)),
        BitControlledGate(modes.Phase(0.5), modes.Phase(0.25)),
        BitControlledGate(modes.Phase(0.5), modes.Phase(0.25)).dagger(),
        BitControlledGate(zx.X(1, 1, 0.5), zx.Id(1), classical=True),
        BitControlledGate(zx.X(1, 1, 0.5), zx.Id(1), classical=True).dagger(),
        classical.ClassicalBox("cb", diagram.Id(diagram.bit), bit, bit),
        classical.ControlChannel("cc", diagram.Id(diagram.bit), bit, bit),
        classical.CopyBit(),
        classical.CopyBit(3),
        classical.CopyN(3),
        classical.Digit(1, 2),
        classical.DiscardBit(2),
        classical.DiscardMode(2),
        classical.Divide(),
        classical.H(),
        classical.Mod2(),
        classical.Multiply(),
        classical.Not(),
        classical.Or(),
        classical.Or(3),
        PostselectBit(0, 1),
        PostselectDigit(1, 2),
        classical.Scalar(0.5),
        classical.Scalar(phi),
        classical.Sub(),
        classical.SwapBit(),
        classical.SwapN(),
        classical.X(1, 2, 0.5),
        classical.X(1, 2, phi),
        classical.Xor(),
        classical.Xor(3),
        classical.Z(1, 2, 0.25),
        classical.Z(1, 2, phi),
    ]


@pytest.mark.parametrize("term", _classical_tree_terms(), ids=repr)
def test_a_classical_box_loads_its_own_tree(term):
    from discopy.utils import dumps, loads
    loaded = loads(dumps(term))
    assert loaded == term
    assert loaded.to_tree() == term.to_tree()
    assert loads(dumps(term @ term)) == term @ term


def test_a_binary_matrix_copies_its_matrix():
    from discopy.photonic import classical
    matrix = np.array([[1, 0], [1, 1]])
    box = classical.BinaryMatrix(matrix)
    matrix[0, 0] = 0
    assert box == classical.BinaryMatrix([[1, 0], [1, 1]])
    assert eval(repr(box), type(box).environment()) == box


def test_callable_classical_boxes_have_no_tree():
    from discopy.photonic import classical
    from discopy.utils import dumps
    boxes = [
        classical.ClassicalFunction(lambda b: [b[0] ^ b[1]], bit ** 2, bit),
        classical.BitControlledPhaseShift(lambda bits: [0.5 * bits[0]]),
    ]
    for box in boxes:
        with pytest.raises(TypeError, match="has no tree"):
            dumps(box)


def test_delayed_bit_controlled_gate_keeps_its_delay():
    from discopy.utils import dumps, loads
    gate = BitControlledGate(modes.Phase(0.3), modes.Phase(0.1)).delay()
    assert gate.dagger().dom == gate.cod
    assert gate.dagger().cod == gate.dom
    assert gate.dagger().dagger() == gate
    assert eval(repr(gate)) == gate
    assert loads(dumps(gate)) == gate
