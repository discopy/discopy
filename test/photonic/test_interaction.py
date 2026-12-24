import numpy as np
import pytest

from discopy import photonic
from discopy.utils import AxiomError

from discopy.photonic.channel import Diagram, Ty, qubit, qmode
from discopy.matrix import NumPy
from discopy.photonic.interaction import Map
from discopy.photonic.modes import Create
from discopy.photonic.qubits import Ket, Scalar, X, Z


def cnot():
    return Z(1, 2) @ qubit >> qubit @ X(2, 1) @ Scalar(2 ** 0.5)


def pair():
    """Two cells passing a message both ways, each with a boundary port."""
    return Map.from_wires(
        [cnot(), cnot()], [((0, 1), (1, 0)), ((1, 0), (0, 1))],
        inputs=[(0, 0), (1, 1)], outputs=[(0, 0), (1, 1)])


def readout():
    """A cell that keeps a memory and predicts it."""
    return Map.from_wires([Z(1, 2)], [((0, 0), (0, 0))], outputs=[(0, 1)])


def cup():
    """A cell whose two ports pass a message to each other."""
    return Map.from_wires([cnot()], [((0, 0), (0, 1)), ((0, 1), (0, 0))])


def delay(typ=qubit):
    """A swap with one wire fed back: a delay line from dom to cod."""
    return Map.from_wires([Diagram.swap(typ, typ)], [((0, 1), (0, 1))],
                           inputs=[(0, 0)], outputs=[(0, 0)])


def test_wire_axioms():
    with pytest.raises(ValueError, match="no output"):
        Map.from_wires([cnot()], [((0, 5), (0, 0))])
    for box in (-1, 1):
        with pytest.raises(ValueError, match=f"no box {box}"):
            Map.from_wires([cnot()], [((box, 0), (0, 0))])
        with pytest.raises(ValueError, match=f"no box {box}"):
            Map.from_wires([cnot()], [], inputs=[(box, 0)])
        with pytest.raises(ValueError, match=f"no box {box}"):
            Map.from_wires([cnot()], [], outputs=[(box, 0)])
    with pytest.raises(ValueError, match="no input -1"):
        Map.from_wires([cnot()], [], inputs=[(0, -1)])
    with pytest.raises(ValueError):
        Map.from_wires([cnot()], [((0, 0), (0, 0)), ((0, 0), (0, 1))])
    with pytest.raises(AxiomError):
        Map.from_wires([Z(1, 1), Diagram.id(qmode)],
                        [((0, 0), (1, 0)), ((1, 0), (0, 0))])


def test_boundary_wires_can_be_generators():
    cmap = Map.from_wires(
        [Z(1, 2)], [((0, 0), (0, 0))], outputs=(wire for wire in [(0, 1)]))
    assert cmap == readout()


def test_repr_is_transparent():
    cmap = delay(qmode) @ readout()
    assert eval(repr(cmap), {"photonic": photonic}) == cmap


def test_wires_without_direction_have_no_protocol():
    with pytest.raises(AxiomError, match="no direction"):
        Map.cups(qubit, qubit).protocol
    with pytest.raises(AxiomError, match="no direction"):
        (cup() @ Map.cups(qubit, qubit)).memory


def test_types():
    assert pair().dom == pair().cod == pair().memory == qubit ** 2
    assert readout().dom == Ty() and readout().cod == readout().memory == qubit
    assert cup().dom == cup().cod == Ty() and cup().memory == qubit ** 2
    no_wires = Map.from_box(cnot())
    assert no_wires.memory == Ty() and no_wires.step == cnot()


def test_step_and_protocol_types():
    for cmap in (pair(), readout(), cup(), pair() @ readout()):
        assert cmap.step.dom == cmap.dom @ cmap.memory
        assert cmap.step.cod == cmap.cod @ cmap.memory
        assert (cmap.protocol.dom, cmap.protocol.cod, cmap.protocol.mem) \
            == (cmap.dom, cmap.cod, cmap.memory)


def test_protocol_against_hand_built():
    swap = Diagram.swap(qubit, qubit)
    wait = Map.from_wires([swap], [((0, 0), (0, 0)), ((0, 1), (0, 1))])
    assert wait.protocol == swap.feedback(dom=Ty(), cod=Ty(), mem=qubit ** 2)


def test_unroll_types():
    for cmap in (pair(), readout()):
        for n_steps in (0, 1, 2):
            unrolled = cmap.unroll(n_steps)
            assert unrolled == cmap.protocol.unroll(n_steps)
            assert unrolled.dom == cmap.dom ** (n_steps + 1) @ cmap.memory
            assert unrolled.cod == cmap.cod ** (n_steps + 1)


def test_tensor_is_disjoint_union():
    both = cup() @ readout()
    assert both.boxes == cup().boxes + readout().boxes
    assert both.memory == qubit ** 3
    assert both.cod == qubit


def test_readout_predicts_its_memory():
    unrolled = Ket(1) >> readout().unroll(1)
    array = unrolled.double().to_tensor().eval().array
    expected = (Ket(1) @ Ket(1)).double().to_tensor().eval().array
    assert np.allclose(
        np.asarray(array).flatten(), np.asarray(expected).flatten())


@pytest.mark.parametrize("n_steps", (1, 2))
def test_memory_is_a_delay_line(n_steps):
    inputs = [Ket(1)] + [Ket(0)] * n_steps + [Ket(0)]
    unrolled = Diagram.id().tensor(*inputs) >> delay().unroll(n_steps)
    array = unrolled.double().to_tensor().eval().array
    outputs = [Ket(0)] + [Ket(1)] + [Ket(0)] * (n_steps - 1)
    expected = Diagram.id().tensor(*outputs).double().to_tensor()
    assert np.allclose(
        np.asarray(array).flatten(),
        np.asarray(expected.eval().array).flatten())


def without_certificate(call):
    """`fix` warns that it falls back on `power_fix` when no certificate
    applies."""
    with pytest.warns(UserWarning, match="falling back on power_fix"):
        return call()


def fixed_wire():
    """The domain goes straight through, beside two wires in a loop."""
    return Map.from_wires(
        [Diagram.id(qubit ** 3)], [((0, 1), (0, 2)), ((0, 2), (0, 1))],
        inputs=[(0, 0)], outputs=[(0, 0)])


def test_fix_requires_input_state():
    with pytest.raises(ValueError, match="input_state"):
        fixed_wire().fix(
            initial_state=Ket(0) @ Ket(0), max_steps=2,
            contractor=NumPy())
    with pytest.raises(AxiomError, match="state of type"):
        fixed_wire().fix(
            Ket(0) @ Ket(0), Ket(0) @ Ket(0), max_steps=2,
            contractor=NumPy())


def test_fix_reuses_protocol_fixed_point():
    result = without_certificate(lambda: fixed_wire().fix(
        Ket(1), Ket(0) @ Ket(0), max_steps=2, contractor=NumPy()))
    assert np.allclose(result.density_matrix, [[0, 0], [0, 1]])


def test_fix_certifies_an_optical_delay():
    fixed = delay(qmode).fix(Create(1), Create(0), max_chi=None)
    assert np.allclose(fixed.density_matrix, [[0, 0], [0, 1]])


def test_fix_with_internal_memory():
    result = without_certificate(lambda: readout().fix(
        initial_state=Ket(1), max_steps=2, contractor=NumPy()))
    assert np.allclose(result.density_matrix, [[0, 0], [0, 1]])


def test_closed_fix_needs_no_input_state():
    swap = Diagram.swap(qubit, qubit)
    wait = Map.from_wires([swap], [((0, 0), (0, 0)), ((0, 1), (0, 1))])
    result = without_certificate(lambda: wait.fix(
        initial_state=Ket(0) @ Ket(0), max_steps=2,
        contractor=NumPy()))
    assert np.allclose(result.density_matrix, 1)


def test_gradient_through_the_memory_wire():
    torch = pytest.importorskip("torch")
    from discopy import tensor
    from discopy.photonic.channel import Channel
    from discopy.photonic.core.diagram import Box as CoreBox, bit as core_bit
    from discopy.photonic.qubits import Bra

    theta = torch.tensor(0.3, dtype=torch.float64, requires_grad=True)
    array = torch.stack((
        torch.stack((torch.cos(theta), -torch.sin(theta))),
        torch.stack((torch.sin(theta), torch.cos(theta))),
    )).to(torch.float64)
    rotation = Channel(
        "R", CoreBox("R", core_bit, core_bit, array=array), qubit, qubit)
    step = Map.from_wires(
        [rotation >> Z(1, 2)], [((0, 0), (0, 0))], outputs=[(0, 1)]).step
    network = Ket(0) >> step >> Diagram.id(qubit) @ step \
        >> Bra(1) @ Bra(1) @ Bra(1)

    def to_torch(box):
        """Spiders keep numpy arrays under the pytorch backend, see
        https://github.com/discopy/discopy/issues/582 — materialise them."""
        array = tensor.Tensor.Spider(
            len(box.dom), len(box.cod), box.typ, box.phase).array \
            if isinstance(box, tensor.Spider) else box.array
        return tensor.Box(box.name, box.dom, box.cod, torch.as_tensor(
            np.asarray(array).real if not torch.is_tensor(array) else array,
            dtype=torch.float64))

    with tensor.backend("pytorch"):
        diagram = network.get_kraus().to_tensor()
        diagram = tensor.Diagram.decode(
            diagram.dom, cod=diagram.cod, offsets=diagram.offsets, boxes=[
                box if isinstance(box, tensor.Permutation) else to_torch(box)
                for box in diagram.boxes])
        result = diagram.eval(dtype=float)
    probability = result.array ** 2
    probability.backward()
    assert torch.allclose(probability, torch.sin(2 * theta) ** 2 / 4)
    assert torch.allclose(theta.grad, torch.sin(4 * theta) / 2)
