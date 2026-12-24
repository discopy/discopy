import pytest

from discopy.photonic.channel import *
from sympy.abc import x, y
from discopy.photonic.channel import (
    CQMap, Channel, Diagram, Encode, Measure, Observable, Permutation,
    bit, mode, qmode, qubit)
from discopy import photonic
from discopy.photonic import modes, qubits
from discopy.photonic.core import control, diagram, zw, zx
from discopy import tensor
import numpy as np

bell_density_re = np.array([
    [0.012, 0.014, 0.014, 0.000],
    [0.014, 0.508, 0.475, 0.008],
    [0.014, 0.475, 0.479, 0.009],
    [0.000, 0.008, 0.009, 0.000]
])
bell_density_im = np.exp(1j * np.pi * np.array([
    [0.000, -1.850, -1.825, -0.985],
    [1.850, 0.000, -0.002, -0.902],
    [1.825, 0.002, 0.000, -0.931],
    [0.985, 0.902, 0.931, 0.000]
]))
bell_density = np.multiply(bell_density_re, bell_density_im)


def test_box_conjugate_preserves_shape():
    array = np.random.default_rng(0).normal(size=(4, 8))
    box = diagram.Box("f", diagram.bit ** 2, diagram.bit ** 3, array=array)

    conjugated = box.conjugate()

    assert (conjugated.dom, conjugated.cod) == (box.dom, box.cod)
    assert np.allclose(conjugated.array, array.conjugate())


def test_channel_double_non_square_kraus():
    # Box.conjugate() used to swap dom and cod, so this raised AxiomError
    # when composing self.kraus @ self.kraus.conjugate(), see optyx#51.
    array = np.random.default_rng(0).normal(size=(4, 8))
    kraus = diagram.Box("f", diagram.bit ** 2, diagram.bit ** 3, array=array)

    Channel("f", kraus, bit ** 2, bit ** 3).double()


def test_channel_double_non_square_kraus_evaluates():
    # Box.determine_output_dimensions returned len(dom) dimensions instead
    # of len(cod), desyncing to_tensor's wire-count bookkeeping for any
    # array box with dom != cod; raised AxiomError on eval, see optyx#51.
    array = np.random.default_rng(0).normal(size=(4, 8))
    kraus = diagram.Box("f", diagram.bit ** 2, diagram.bit ** 3, array=array)

    value = Channel("f", kraus, bit ** 2, bit ** 3).double().to_tensor().eval()

    assert np.allclose(np.asarray(value.array).reshape(4, 8), array ** 2)


def test_box_to_tensor_non_square_array():
    # Same determine_output_dimensions bug as above, surfacing outside
    # Channel.double() entirely: a non-square array box followed by an
    # idle parallel wire desyncs layer_dims for every box downstream,
    # since it's a plain python list, not just the wire *count* tracked
    # separately. See optyx#51.
    f_array = np.random.default_rng(0).normal(size=(4, 8))
    h_array = np.random.default_rng(1).normal(size=(4, 2))
    f = diagram.Box("f", diagram.bit ** 2, diagram.bit ** 3, array=f_array)
    h = diagram.Box("h", diagram.bit ** 2, diagram.bit, array=h_array)
    d = ((f @ diagram.Id(diagram.bit))
         >> (diagram.Id(diagram.bit) @ h @ diagram.Id(diagram.bit)))

    value = d.to_tensor().eval()

    assert value.dom == tensor.Dim(2, 2, 2)
    assert value.cod == tensor.Dim(2, 2, 2)


def test_CQMap():
    X = Channel("X", zx.X(1, 1, 0.5))
    bell = diagram.Box(name="Bell", dom=diagram.bit ** 2, cod=diagram.bit ** 2, array=bell_density)
    bell = diagram.Spider(0, 2, typ=diagram.bit) >> diagram.Id(diagram.bit) @ diagram.Spider(0, 2, typ=diagram.bit) @ diagram.Id(diagram.bit) >> diagram.Diagram.permutation([0,1,3,2], diagram.bit**4) >> diagram.Id(diagram.bit ** 2) @ bell >> diagram.Diagram.permutation([0,2,1,3], diagram.bit**4)

    Noisy_bell = CQMap("Physical Bell", bell @ diagram.Scalar(1/0.999), dom=Ty(), cod=qubit ** 2)
    Perfect_Bell_Effect = Channel("Perfect Bell Effect", diagram.Spider(2,0,typ=diagram.bit) @ diagram.Scalar(1 / np.sqrt(2)))

    CALCULATED_FIDELITY = (Noisy_bell >> Diagram.id(qubit) @ X >> Perfect_Bell_Effect).double().to_tensor().eval().array.real
    REAL_FIDELITY = .96898
    print(CALCULATED_FIDELITY)
    print(REAL_FIDELITY)
    assert np.isclose(CALCULATED_FIDELITY, REAL_FIDELITY, rtol=1e-3)


def test_from_bosonic_op():
    from discopy.photonic.channel import Diagram

    matrix = [
        [0, 1],
        [1, 0]
    ]

    n = len(matrix)
    assert len(matrix[0]) == n

    terms = []

    for i in range(n):
        for j in range(n):
            term = modes.from_bosonic_operator(
                n_modes=n,
                operators=[(i, False), (j, True)],
                scalar=matrix[i][j]
            )
            terms.append(term)

    hamiltonian = Diagram.Sum(terms)

    sum_1 = np.sign(hamiltonian.get_kraus().to_tensor().eval().array)
    sum_2 = np.sign(hamiltonian.eval().tensor.array) # bug in discopy.tensor.Tensor.eval() for Sums (?)

    assert np.allclose(sum_2, sum_1)


def test_observables_agree_with_their_samples():
    from discopy.photonic.channel import Observable, Discard, Diagram, qmode, qubit
    from discopy.photonic import modes, qubits
    hom = modes.Create(1, 1) >> modes.BS
    number = Observable(modes.from_bosonic_operator(
        2, ((0, False), (0, True))))
    counted = Observable(function=lambda n: n[0], dom=qmode @ qmode)
    assert np.isclose(number.expectation(hom), counted.expectation(hom))
    assert np.isclose(number.expectation(hom), 1)
    samples = (hom >> modes.NumberResolvingMeasurement(2)).sample(
        burn_in=0, shots=500, seed=0)
    assert abs(np.mean([counted.function(list(sample[0]))
                        for sample in samples]) - 1) < .15
    trace = Observable(function=lambda n: 1, dom=qmode @ qmode)
    assert np.isclose(trace.expectation(hom), (hom >> Discard(
        qmode @ qmode)).double().to_tensor().eval().array)
    rotated = qubits.Ket("+") >> qubits.Z(1, 1, .1)
    pauli_x = Observable(qubits.X(1, 1, .5))
    assert np.isclose(pauli_x.expectation(rotated), np.cos(.2 * np.pi))


def test_observable_errors():
    from discopy.photonic.channel import Observable, Diagram, qmode, bit
    from discopy.photonic import modes
    with pytest.raises(ValueError):
        Observable()
    with pytest.raises(ValueError):
        Observable(modes.Create(1))
    with pytest.raises(ValueError):
        Observable(Diagram.id(bit))
    with pytest.raises(ValueError):
        Observable(function=lambda n: n[0], dom=qmode).expectation(
            modes.Create(1, 1))


def test_bosonic_operator_indices_are_modes():
    for index in (-1, 2):
        with pytest.raises(ValueError, match="out of bounds"):
            modes.from_bosonic_operator(2, [(index, True)])


def test_decomposition_is_for_zx_channels():
    with pytest.raises(NotImplementedError, match="ZX channels"):
        Channel("create", zw.Create(1)).decomp()
    with pytest.raises(TypeError, match="ZX channels"):
        modes.TBS(.25).to_dual_rail()


def test_sums_double_coherently_and_differentiate_term_by_term():
    dims = [2] * 4
    assert np.allclose(
        (modes.BS + modes.BS).double().to_tensor(dims).eval().array,
        4 * modes.BS.double().to_tensor(dims).eval().array)
    phases = modes.Phase(x) + modes.Phase(2 * x)
    assert phases.grad(y) == Diagram.Sum((), qmode, qmode)
    one_photon = phases.grad(x).subs((x, .1)).eval().tensor.array[1, 1]
    assert np.isclose(one_photon, 2j * np.pi * (
        np.exp(.2j * np.pi) + 2 * np.exp(.4j * np.pi)))


def test_a_sum_doubles_to_the_density_matrix_of_its_kraus_map():
    """next#252: the doubled Bell sum keeps its cross terms."""
    bell = (modes.Create(1, 0, 1, 0) + modes.Create(0, 1, 0, 1)
            ) @ modes.Scalar(2 ** -.5)
    psi = bell.get_kraus().to_tensor().eval().array
    rho = bell.double().to_tensor().eval().array
    assert np.allclose(
        rho, np.einsum("abcd,efgh->aebfcgdh", psi, psi.conjugate()))
    assert np.isclose(rho[1, 0, 0, 1, 1, 0, 0, 1], .5)
    with pytest.raises(AssertionError, match="non-pure"):
        (modes.PhotonLoss(.5) + modes.PhotonLoss(.5)).double()


def test_a_box_without_a_gradient_refuses_to_differentiate():
    from discopy.photonic import qubits
    loop = (modes.Create(1) @ qmode >> modes.BS
            >> qmode @ modes.Phase(x)).feedback(
        mem=qmode, state=modes.Create(0))
    for box in (qubits.Z(1, 1, x), qubits.Scalar(x), modes.BBS(x),
                qubits.Ket(0) >> qubits.X(1, 1, x), loop):
        assert box.grad(y) == Diagram.Sum((), box.dom, box.cod)
        with pytest.raises(NotImplementedError, match="does not support"):
            box.grad(x)


def test_a_box_depends_on_the_symbols_of_its_kraus_map():
    channel = Channel("z", zx.Z(1, 1, x))
    cq_map = CQMap("z", channel.double(), qubit, qubit)
    for box in (channel, cq_map, channel >> cq_map):
        assert box.free_symbols == {x}
        assert box.grad(y) == Diagram.Sum((), box.dom, box.cod)
        with pytest.raises(NotImplementedError, match="does not support"):
            box.grad(x)


def test_subs_substitutes_the_parameter_of_every_symbolic_box():
    import sympy as sp
    from discopy.photonic import classical, qubits
    gate = modes.Gate(sp.Matrix([[sp.cos(x), sp.sin(x)], [
        -sp.sin(x), sp.cos(x)]]), 2, 2, "R", data=x)
    for box in (qubits.Scalar(x), modes.PhaseShiftDR(x),
                modes.PhotonLoss(x), classical.Z(1, 1, x),
                classical.X(1, 1, x), gate, gate.dagger(), gate.conjugate(),
                modes.Gate(gate.array, 2, 2, "R")):
        assert box.free_symbols == {x}
        assert not box.subs((x, .25)).double().free_symbols
        with pytest.raises(NotImplementedError, match="does not support"):
            box.grad(x)
    assert modes.PhotonLoss(x).subs((x, .25)) == modes.PhotonLoss(.25)
    assert classical.Z(1, 1, x).subs((x, .25)) == classical.Z(1, 1, .25)


def test_classical_spiders_substitute_their_phase():
    from discopy.photonic import classical
    for spider in (classical.Z, classical.X):
        assert spider(1, 2, x + 1).subs(x + 1, y) == spider(1, 2, y)
        assert spider(1, 2, x).subs({x: .25}) == spider(1, 2, .25)


def test_cq_map_power_is_a_tensor_power():
    measure = CQMap("measure", diagram.Spider(2, 1, diagram.bit), qubit, bit)
    assert measure ** 1 == measure
    assert measure ** 3 == measure @ measure @ measure


def test_permutation_dagger_is_its_inverse():
    perm = Permutation(qmode ** 3, [1, 2, 0])
    assert (perm.dagger().dom, perm.dagger().cod) == (perm.cod, perm.dom)
    assert np.allclose((perm >> perm.dagger()).to_path().array, np.eye(3))


def test_permutation_from_iterator():
    namespace = {"photonic": photonic}
    for dom, perm in [(qubit @ bit, [1, 0]), (qubit @ bit @ mode, [1, 2, 0])]:
        listed = Permutation(dom, perm)
        for once in (iter(perm), (i for i in perm)):
            result = Permutation(dom, once)
            assert type(result) is type(listed) and result == listed
            assert hash(result) == hash(listed)
            assert eval(repr(result), namespace) == result


def test_inflation_only_touches_optical_wires():
    assert Measure(qubit).inflate(2) == Measure(qubit)
    assert Encode(bit).inflate(2) == Encode(bit)
    assert Encode(mode, internal_states=[1, 0]).internal_states == ([1, 0], )


def test_measure_inflate_mixed_types():
    dom = qubit @ bit @ qmode @ mode
    assert Measure(dom).inflate(2).dom == dom.inflate(2)


def test_encode_inflate_mixed_types():
    dom = qubit @ bit @ qmode @ mode
    encode = Encode(dom, internal_states=([1, 0],))
    assert encode.inflate(2).dom == dom.inflate(2)


def test_encoding_classical_types_is_not_pure():
    for dom in (bit, mode, bit @ qmode):
        assert not Encode(dom).is_pure
    assert Encode(qubit @ qmode).is_pure


def test_dual_rail_only_for_zx_channels():
    with pytest.raises(TypeError, match="Only ZX channels"):
        Channel("id", diagram.Id(diagram.mode)).dual_rail()


def test_to_braided_keeps_its_own_dual_rail():
    rails = Diagram.DualRail()
    diagram = qubits.Z(1, 2) >> Swap(qubit, qubit)
    assert diagram.to_braided() == rails(qubits.Z(1, 2))\
        >> Diagram.DualRailBraid(rails(qubit), rails(qubit))


def test_swap_dagger_swaps_back():
    swap = Swap(qmode, qubit)
    assert swap.dagger() == Swap(qubit, qmode)
    assert swap.dagger().kraus == swap.kraus.dagger()


def test_empty_sum_keeps_its_types():
    zero = modes.Phase(x).grad(y)
    assert zero == Diagram.Sum((), qmode, qmode)
    kraus, double = zero.get_kraus(), zero.double()
    assert (kraus.dom, kraus.cod) == (diagram.mode, diagram.mode)
    assert (double.dom, double.cod) == (diagram.mode @ diagram.mode, ) * 2
    assert not double.terms
    assert not np.any(zero.eval().tensor.array)
    assert not np.any(double.to_tensor().eval().array)
    with pytest.raises(AssertionError):
        zero.get_kraus().to_tensor([2, 3])


def test_inflate_keeps_the_environment():
    lossy = (modes.Create(1, 1, internal_states=([1, 0], [0, 1]))
             >> modes.BS >> qmode @ modes.PhotonLoss(.5)
             >> modes.NumberResolvingMeasurement(2))
    assert modes.PhotonLoss(.5).inflate(2).env == diagram.mode ** 2
    # distinguishable photons: each one exits on the left with probability
    # 1/2, on the right 1/4 and is lost 1/4, independently of the other
    expected = {(2, 0): 1 / 4, (1, 1): 1 / 4, (1, 0): 1 / 4,
                (0, 2): 1 / 16, (0, 1): 1 / 8, (0, 0): 1 / 16}
    distribution = lossy.inflate(2).eval().prob_dist()
    for key, value in expected.items():
        assert np.isclose(distribution[key], value)


def test_cq_map_inflates_as_the_channel_of_its_density_matrix():
    from discopy.photonic import qubits
    create = qubits.Ket(0) @ modes.Create(
        1, 1, internal_states=([1, 0], [0, 1]))
    circuit = qubits.H() @ (modes.Phase(.2) @ qmode >> modes.BS)
    measure = qubits.Measure(1) @ modes.NumberResolvingMeasurement(2)
    cq_map = CQMap("cq", circuit.double(), circuit.dom, circuit.cod)
    expected = (create >> circuit >> measure).inflate(2).eval().prob_dist()
    actual = (create >> cq_map >> measure).inflate(2).eval().prob_dist()
    for key in expected.keys() | actual.keys():
        assert np.isclose(actual.get(key, 0), expected.get(key, 0)), key
    hom = modes.Create(
        1, 1, internal_states=([1, 0], [1, 0])) >> modes.BS
    trace = Observable(function=lambda n: 1, dom=qmode @ qmode)
    assert np.isclose(
        (hom >> trace).inflate(2).double().to_tensor().eval().array, 1)


def test_from_callable_calls_a_channel_diagram():
    from discopy.photonic.qubits import Z, Scalar
    bell = Scalar(.5 ** .5) @ Z(0, 2)

    @Channel.from_callable(dom=qubit, cod=qubit @ bit @ qubit)
    def measure_beside_bell(c):
        a, b = bell()
        return a, Measure(qubit)(c), b

    assert measure_beside_bell == (
        bell @ Measure(qubit) >> qubit @ Diagram.swap(qubit, bit))


def test_readings_do_not_depend_on_foliation():
    from discopy.photonic import classical, qubits
    state = modes.Create(0) @ modes.Create(1)
    step = (modes.Create(1) @ qmode @ qmode >> modes.BS @ qmode
            >> modes.NumberResolvingMeasurement(1) @ qmode @ qmode
            >> classical.CopyN(1) @ modes.BS)

    def sample(state):
        return step.feedback(mem=qmode @ qmode, state=state).sample(
            3, burn_in=0, seed=0)

    for reading, term in [
            (Diagram.dilate, state), (sample, state),
            (Diagram.get_kraus, qubits.Z(1, 1, .2) @ qubits.X(1, 1, .3)),
            (classical.BitControlledGate,
             modes.Phase(.3) @ modes.Phase(.4))]:
        assert reading(term.foliation()) == reading(term), reading


def test_semantic_attrs():
    """
    A channel is equal to another when they compute the same thing, see #386:
    what a gate computes is in its array, what a creation computes in the
    internal states of its photons, what a `CQMap` computes in its density
    matrix, and none of those were in any component `cat.Box.setoid` compares.
    """
    from discopy.photonic import classical
    pairs = [
        (modes.BBS(0.5), modes.BBS(0.5, is_conj=True)),
        (modes.TBS(0.25), modes.TBS(0.25, is_gate_dagger=True)),
        (modes.MZI(0.25, 0.5), modes.MZI(0.25, 0.5, is_conj=True)),
        (modes.Gate(np.eye(2), 2, 2, "G"),
         modes.Gate(np.array([[0, 1], [1, 0]]), 2, 2, "G")),
        (modes.Create(1, 1),
         modes.Create(1, 1, internal_states=([1, 0], [0, 1]))),
        (modes.DualRail(1),
         modes.DualRail(1, internal_states=([1, 0], ))),
        (zw.Create(1, 1),
         zw.Create(1, 1, internal_states=([1, 0], [0, 1]))),
        (zw.Select(1, 1),
         zw.Select(1, 1, internal_states=([1, 0], [0, 1]))),
        (control.DualRail(), control.DualRail(internal_state=[1, 0])),
        (classical.BinaryMatrix([[1, 0], [0, 1]]),
         classical.BinaryMatrix([[0, 1], [1, 0]])),
    ]
    for one, other in pairs:
        assert one != other, type(one).__name__
        assert one == one and hash(one) == hash(one)
    for one, other in pairs[:4]:
        assert not np.allclose(one.array, other.array)


@pytest.mark.parametrize("box", [
    modes.PhotonLoss(.3), Discard(qmode), Discard(qubit)])
def test_dagger_of_a_channel_with_an_environment(box):
    """next#314: the dagger of a channel is the dagger of its double."""
    assert box.dagger().env == box.env
    assert np.allclose(
        box.dagger().double().to_tensor().eval().array,
        box.double().dagger().to_tensor().eval().array)


def test_subs_reaches_the_kraus_map_of_a_channel():
    """#445: a channel built from a symbolic Kraus map, e.g. an inflated
    phase, substitutes in it rather than returning itself."""
    channel, expected = (
        modes.Phase(value).inflate(2) for value in (x, .25))
    assert type(channel) is Channel and channel.free_symbols == {x}
    for result in (channel.subs((x, .25)), channel.lambdify(x)(.25)):
        assert not result.free_symbols
        assert np.allclose(
            result.double().to_tensor().eval().array,
            expected.double().to_tensor().eval().array)


def test_a_channel_traces_through_its_own_cup():
    """`trace` bends a wire, so it needs the cup and the cap of the channel
    category rather than hypergraph's, which is not a channel (next#661).
    The partial traces of CNOT are read off its matrix."""
    cnot = (qubits.Z(1, 2) @ qubit
            >> qubit @ qubits.X(2, 1) @ qubits.Scalar(2 ** 0.5))
    assert np.allclose(np.asarray(
        cnot.trace().eval().tensor.array).reshape(2, 2), [[2, 0], [0, 0]])
    assert np.allclose(np.asarray(
        cnot.trace(left=True).eval().tensor.array).reshape(2, 2), np.ones(
            (2, 2)))
    with pytest.raises(ValueError):
        cnot.trace(-1)
    snake = (Diagram.caps(qubit, qubit) @ qubit
             >> qubit @ Diagram.cups(qubit, qubit))
    assert np.allclose(np.asarray(
        snake.eval().tensor.array).reshape(2, 2), np.eye(2))


@pytest.mark.parametrize("box", [
    Measure(qubit @ qmode), Encode(bit @ mode, internal_states=([1, 0], )),
    photonic.channel.Discard(qmode), modes.Discard(2), modes.Encode(1),
    modes.NumberResolvingMeasurement(2), qubits.Measure(2),
    qubits.Discard(1), qubits.Encode(2), modes.Phase(.2),
    modes.BBS(.1, is_conj=True), modes.TBS(.3, is_gate_dagger=True),
    modes.MZI(.1, .2, is_conj=True)])
def test_a_box_loads_its_own_tree(box):
    """A box whose constructor takes none of the fields of `cat.Box.to_tree`
    reads its own arguments back from its tree (next#731), in a diagram too."""
    from discopy.utils import dumps, loads
    loaded = loads(dumps(box))
    assert loaded == box and loaded.to_tree() == box.to_tree()
    assert loads(dumps(box @ box)) == box @ box


def test_a_free_box_keeps_its_fields():
    """A free channel box keeps the args of a bubble in its tree and the
    time step of a delay in its representation."""
    from discopy.utils import dumps, loads
    f = photonic.channel.Box("f", qubit, qubit)
    for box in (f.bubble(name="g"), f.delay(),
                photonic.channel.Box("h", qubit, qubit, env=diagram.mode)):
        assert loads(dumps(box)) == box
        assert eval(repr(box), {"photonic": photonic}) == box


def test_a_core_diagram_traces_through_its_own_cup():
    """`trace` of a photonic core diagram bends a wire with its own cup and
    cap rather than calling its delayed `feedback` (next#744)."""
    from discopy.photonic.core import diagram as core
    mode, D = core.mode, core.Diagram
    assert D.id(mode @ mode).trace()\
        == mode @ D.caps(mode, mode) >> mode @ D.cups(mode, mode)


def test_a_channel_on_a_free_kraus_map_has_a_dagger():
    f = diagram.Box("f", diagram.bit, diagram.mode)
    assert f.dagger().is_dagger and f.dagger().name == "f"
    assert f.dagger().dagger() == f and f.dagger().dom == diagram.mode
    assert Channel("f", f).dagger().kraus == f.dagger()


@pytest.mark.parametrize("circuit", [
    modes.BS >> qmode @ modes.Phase(0.15) >> modes.BS,
    modes.BBS(.3), modes.TBS(.3), modes.MZI(.3, .1)])
def test_conjugate_of_a_linear_optical_circuit(circuit):
    """The conjugate of a circuit of gates whose constructors take their
    own parameters rebuilds them, and taking it twice gives the circuit
    back (next#410)."""
    conjugated = circuit.conjugate()
    assert conjugated != circuit and conjugated.conjugate() == circuit


@pytest.mark.parametrize("box", [
    modes.BS, Measure(qubit), Encode(bit), Discard(qmode),
    qubits.Z(1, 2), qubits.H(), photonic.classical.Not(),
    Channel("f", dom=qubit, cod=bit),
    CQMap("f", diagram.Spider(1, 1, diagram.bit), bit, bit),
    qubits.Ket(0), qubits.Bra("+"), modes.Create(1),
    photonic.classical.ClassicalFunction(lambda x: [1 - x[0]], bit, bit),
    zx.X(2, 1), zx.Z(1, 1, .25), zw.W(2), zw.ZBox(1, 2, [1, 2]),
    (qubits.H() @ qubit >> Diagram.swap(qubit, qubit)).feedback(mem=qubit)])
def test_the_delay_of_a_photonic_box(box):
    """The delay of a photonic box is a box of the same class on the delayed
    boundary, and delaying back gives the box (next#666, #747, #804)."""
    delayed = box.delay()
    assert type(delayed) is type(box)
    assert (delayed.dom, delayed.cod) == (box.dom.delay(), box.cod.delay())
    assert delayed.delay(-1) == box and box.delay(2) == delayed.delay()


@pytest.mark.parametrize("box", [
    photonic.classical.Not(), modes.DualRail(1), qubits.Measure(1),
    Measure(qubit), Discard(qmode), qubits.H(), modes.BS,
    modes.BBS(.3), modes.TBS(.3), modes.MZI(.3, .1),
    modes.PhotonLoss(.5), qubits.Z(1, 2), zx.X(2, 1), zw.W(2),
    Channel("f", dom=qubit, cod=bit), qubits.Ket(0), qubits.Bra(1),
    modes.Create(1), modes.Create(1).delay(), Measure(qubit).delay(),
    CQMap("f", diagram.Spider(1, 1, diagram.bit), bit, bit)])
def test_the_dagger_of_a_channel_is_an_involution(box):
    """The dagger of a channel keeps its class, its layer has its boundary,
    so that a diagram through it foliates, and taking it twice gives the
    channel back (next#810)."""
    dagger = box.dagger()
    assert type(dagger) is type(box)
    assert (dagger.dom, dagger.cod) == (box.cod, box.dom)
    assert (box >> dagger).foliation().cod == box.dom
    assert dagger.dagger() == box


@pytest.mark.parametrize("box", [
    zw.W(2), zw.W(3, True), zw.Create(1, 2), zw.Select(1),
    zw.Select(1, 0, internal_states=([1, 0], )), zw.Endo(.5), zw.Add(2),
    zw.Multiply(), zw.Divide(), control.Mod2(), zw.ZBox(1, 2, [1, 2]),
    zw.ZBox(1, 1, [1, 2]).delay(), zx.X(2, 1).delay(),
    CQMap("f", diagram.Spider(1, 2, diagram.bit), bit, bit @ bit),
    photonic.classical.Not(), photonic.classical.Not().dagger(),
    modes.BS.dagger(), modes.Create(1).delay().dagger(),
    Measure(qubit).delay().dagger(), qubits.Ket(0).delay().dagger(),
    qubits.Bra(1).dagger(),
    photonic.classical.Not().delay().dagger()])
def test_zw_and_cq_maps_load_their_own_tree(box):
    """The boxes of `zw` and the maps given by a density matrix load their
    own tree (next#731)."""
    from discopy.utils import dumps, loads
    assert loads(dumps(box)) == box


@pytest.mark.parametrize("box", [
    qubits.Z(1, 2, .25), qubits.X(1, 1, .5), qubits.Scalar(2), qubits.Ket(0),
    qubits.Bra(1), modes.BBS(.25), modes.TBS(.25), modes.MZI(.25, .5),
    modes.Phase(.25), modes.Create(1), Measure(qmode), Encode(mode),
    photonic.classical.Not(), photonic.classical.Add(2), photonic.classical.Scalar(2),
    Scalar(2), Channel("f", zx.Z(1, 1, .25), qubit, qubit),
    zx.And(), zx.Or(), zw.W(2), zw.Create(1), zw.Select(1), zw.Endo(.5j),
    zw.Add(2), zw.Multiply(), zw.Divide(), control.Mod2(), zw.ZBox(1, 2, [1, 2]),
    diagram.Scalar(2), control.DualRail(), control.PhotonThresholdDetector()])
def test_delay_and_dagger_commute(box):
    """The dagger of a delayed box is the delay of its dagger, and the
    representation of a delayed channel reads back (next#666, #804)."""
    delayed = box.delay()
    assert delayed.dagger() == box.dagger().delay()
    if isinstance(box, Diagram):
        assert delayed.double() == box.double().delay()
        env = Diagram.environment()
        assert eval(repr(delayed), env) == delayed
        assert eval(repr(delayed.dagger()), env) == delayed.dagger()


def test_the_delay_of_an_operator_observable():
    observable = Observable(operator=qubits.Z(1, 1, .25))
    delayed = observable.delay()
    assert delayed.dom == observable.dom.delay()
    assert delayed.density_matrix == observable.density_matrix.delay()
    assert (qubits.Ket("+") >> observable).delay()\
        == qubits.Ket("+").delay() >> delayed
    assert delayed.delay(-1) == observable


def test_subs_commutes_with_the_dagger_and_the_delay_of_a_scalar():
    for variant in (lambda box: box.dagger(), lambda box: box.delay()):
        assert variant(modes.Scalar(x)).subs((x, 1j))\
            == variant(modes.Scalar(1j))
        assert variant(modes.Scalar(x)).lambdify(x)(1j)\
            == variant(modes.Scalar(1j))


def test_lambdify_keeps_the_delay_of_a_qubits_scalar():
    assert qubits.Scalar(x).delay().lambdify(x)(1) == qubits.Scalar(1).delay()
