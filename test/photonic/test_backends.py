import pytest
from discopy.photonic import modes, qubits, classical, mode, qubit, qmode, bit
from cotengra import ReusableHyperCompressedOptimizer, ReusableHyperOptimizer
from discopy.photonic.backends import (
    EvalResult,
    StateType,
    PermanentBackend,
)
from discopy.photonic.perceval import PercevalBackend, PercevalEvalConfig
import numpy as np
import cmath
import math
from itertools import chain
import perceval as pcvl
import discopy.tensor as discopy_tensor
from discopy.matrix import OptEinsum, Quimb

unitary_circuit = modes.BS
non_unitary_circuit = (
    modes.MZI(0.23, 0.51) >>
    modes.NumOp() @ modes.NumOp()
)

bs_state = lambda nmodes: tuple(1 for _ in range(nmodes))

def _compare_prob_for_outcome(diagram, outcome):
    res_q = diagram.eval()
    d = res_q.prob_dist()
    return float(d.get(outcome, 0.0))

@pytest.mark.skip(reason="Helper function for testing")
def chip_mzi(w, l, seed=0):
    ansatz = modes.ansatz(w, l)
    # sorted() makes the parameter order reproducible: free_symbols is a
    # set, whose iteration order depends on sympy Symbol hashing, which in
    # turn depends on PYTHONHASHSEED.
    symbs = sorted(ansatz.free_symbols, key=str)
    rng = np.random.default_rng(seed)
    s = [(i, rng.uniform(0, 1)) for i in symbs]
    return ansatz.subs(*s)

# Compression error between the exact and compressed Quimb contraction, e.g. in
# TestQuimbContraction below, can reach ~1e-3 relative / ~1e-6 absolute on some
# ansatz draws, see #17. Every other comparison in this module is exact vs
# exact and keeps dict_allclose's tight default tolerance.
COMPRESSION_TOL = dict(rel_tol=1e-3, abs_tol=1e-6)

PURE_CIRCUITS_TO_TEST = [
    modes.BS,
    modes.Phase(0.2) @ modes.Phase(0.3) >> modes.TBS(0.3),
    modes.MZI(0.2, 0.8),
    chip_mzi(4, 4, seed=0)
]

MIXED_CIRCUITS_TO_TEST = [
    modes.BS >> modes.Discard(1) @ modes.qmode,
    (
        qubits.Id(1) @ qubits.Z(0, 2) @ qubits.Scalar(2**0.5) >>
        qubits.Z(1, 2) @ qubits.Id(2) >>
        qubits.Id(1) @ qubits.Z(2, 1) @ qubits.Id(1) >>
        qubits.Id(1) @ qubits.H() @ qubits.Id(1) >>
        qubits.Measure(1)**2 @ qubits.Id(1) >>
        classical.Id(qubits.bit) @ classical.BitControlledGate(qubits.X(1, 1, 0.5)) >>
        classical.BitControlledGate(qubits.Z(1, 1, 0.5))
    ),
]

CIRCUITS_WITH_DISCARDS_TO_TEST = [
    modes.BS @ modes.BS >> modes.Discard(1) @ modes.qmode**3,
    chip_mzi(4, 4, seed=1) >> modes.Discard(1) @ modes.qmode**3
]

@pytest.mark.skip(reason="Helper function for testing")
def get_state(circuit):
    if circuit.dom[0] == modes.qmode:
        return (1,)*len(circuit.dom)
    elif circuit.dom[0] == qubits.qubit:
        return qubits.X(0, 1, 0.3)

@pytest.mark.skip(reason="Helper function for testing")
def dict_allclose(d1: dict, d2: dict, *, rel_tol=1e-05, abs_tol=1e-10) -> bool:
    for key in set(chain(d1, d2)):
        v1 = d1.get(key, 0.0)
        v2 = d2.get(key, 0.0)
        if not cmath.isclose(v1, v2, rel_tol=rel_tol, abs_tol=abs_tol):
            return False
    return True


def test_dict_allclose_compares_complex_amplitudes():
    assert dict_allclose({(1, 0): .5j}, {(1, 0): .5j})
    assert not dict_allclose({(1, 0): np.complex128(.5j)}, {(1, 0): -.5j})


def test_compressed_contraction_is_deterministic():
    # Regression test for #232 (optyx#19): the compressed contraction used
    # to perturb rank-deficient tensors with noise from the global unseeded
    # RNG, so two calls on the same rank-deficient tensor could return
    # different, non-reproducible data. A channel diagram contracts through
    # discopy's Quimb engine, so the term goes through the call it makes.
    rank_deficient = np.array([[1.0, 2.0], [2.0, 4.0]])
    term = discopy_tensor.Box(
        "A", discopy_tensor.Dim(2), discopy_tensor.Dim(2), rank_deficient)
    optimize = ReusableHyperCompressedOptimizer(max_repeats=32)

    assert np.array_equal(
        term.eval(contractor=Quimb(), optimize=optimize).array,
        term.eval(contractor=Quimb(), optimize=optimize).array)

class TestQuimbContraction:
    # compare exact and approx backends
    @pytest.mark.parametrize("circuit", PURE_CIRCUITS_TO_TEST)
    def test_pure_circuit(self, circuit):
        state = modes.Create(*get_state(circuit))
        diagram = state >> circuit
        result_exact = diagram.eval()
        opt = ReusableHyperCompressedOptimizer(max_repeats=32)
        result_approx = diagram.eval(optimize=opt)

        assert dict_allclose(
            result_exact.prob_dist(),
            result_approx.prob_dist(),
            **COMPRESSION_TOL,
        )

        assert dict_allclose(
            result_exact.amplitudes(),
            result_approx.amplitudes(),
            **COMPRESSION_TOL,
        )

        assert np.allclose(
            result_exact.tensor.array,
            result_approx.tensor.array,
            rtol=COMPRESSION_TOL["rel_tol"],
            atol=COMPRESSION_TOL["abs_tol"],
        )

    @pytest.mark.slow
    @pytest.mark.parametrize("circuit", MIXED_CIRCUITS_TO_TEST)
    def test_mixed_circuit(self, circuit):
        s = get_state(circuit)
        state = modes.Create(*s) if isinstance(s, tuple) else s
        cod_len = len(circuit.cod)
        measure = modes.NumberResolvingMeasurement(cod_len) if circuit.cod[0] == modes.qmode else qubits.Measure(cod_len)
        diagram = state >> circuit >> measure
        result_exact = diagram.eval()
        opt = ReusableHyperCompressedOptimizer(max_repeats=32)
        result_approx = diagram.eval(optimize=opt)

        assert dict_allclose(
            result_exact.prob_dist(),
            result_approx.prob_dist(),
        )

        assert np.allclose(
            result_exact.tensor.array,
            result_approx.tensor.array,
        )

        assert np.allclose(
            result_exact.density_matrix,
            result_approx.density_matrix,
        )

class TestPercevalBackend:
    # compare with matrix.probs
    @pytest.mark.parametrize("circuit", PURE_CIRCUITS_TO_TEST)
    def test_pure_circuit(self, circuit):
        backend = PercevalBackend()
        perceval_state = pcvl.BasicState(get_state(circuit))
        config = PercevalEvalConfig(state=perceval_state)
        result_perceval = circuit.eval(backend, config=config)

        state = modes.Create(*get_state(circuit))
        diagram = state >> circuit
        result_quimb = diagram.eval()

        assert dict_allclose(
            result_quimb.prob_dist(),
            result_perceval.prob_dist(),
        )

        config = PercevalEvalConfig(state=perceval_state, task="amps")
        result_perceval = circuit.eval(backend, config=config)

        assert dict_allclose(
            result_quimb.amplitudes(),
            result_perceval.amplitudes(),
        )

class TestOptEinsumContraction:
    # compare with matrix.probs
    @pytest.mark.parametrize("circuit", PURE_CIRCUITS_TO_TEST)
    def test_pure_circuit(self, circuit):
        state = modes.Create(*get_state(circuit))
        diagram = state >> circuit

        result_discopy = diagram.eval(contractor=OptEinsum())

        result_quimb = diagram.eval()

        assert dict_allclose(
            result_quimb.prob_dist(),
            result_discopy.prob_dist(),
        )

    @pytest.mark.parametrize("circuit", MIXED_CIRCUITS_TO_TEST)
    def test_mixed_circuit(self, circuit):
        s = get_state(circuit)
        state = modes.Create(*s) if isinstance(s, tuple) else s
        cod_len = len(circuit.cod)
        measure = modes.NumberResolvingMeasurement(cod_len) if circuit.cod[0] == modes.qmode else qubits.Measure(cod_len)
        diagram = state >> circuit >> measure
        result_exact = diagram.eval()
        result_discopy = diagram.eval(contractor=OptEinsum())

        assert dict_allclose(
            result_exact.prob_dist(),
            result_discopy.prob_dist(),
        )

        assert np.allclose(
            result_exact.tensor.array,
            result_discopy.tensor.array,
        )

        assert np.allclose(
            result_exact.density_matrix,
            result_discopy.density_matrix,
        )

class TestEvalResult:
    # compare circuits with measurements and dangling wires with
    # circuits without measurements and discards
    # for mixed (Discopy + Quimb)
        # discopy and quimb
    @pytest.mark.parametrize("circuit", CIRCUITS_WITH_DISCARDS_TO_TEST)
    def test_circuits_with_discards(self, circuit):
        s = get_state(circuit)
        state = modes.Create(*s)
        measure = modes.NumberResolvingMeasurement(1)
        diagram = state >> circuit >> measure @ modes.qmode**2

        result_standard = diagram.eval()

        diagram_with_discards = state >> circuit >> measure @ modes.Discard(2)
        result_with_discards = diagram_with_discards.eval()

        assert dict_allclose(
            result_with_discards.prob_dist(),
            result_standard.prob_dist(),
        )

    # check if prob_dist is square of amps for pure circuits
    @pytest.mark.parametrize("circuit", PURE_CIRCUITS_TO_TEST)
    def test_pure_prob_dist_amp(self, circuit):
        state = modes.Create(*get_state(circuit))
        diagram = state >> circuit
        result = diagram.eval()

        prob_dist = result.prob_dist()
        amps = result.amplitudes()

        for key, amp in amps.items():
            assert math.isclose(prob_dist.get(key, 0.0), abs(amp)**2)

    @pytest.mark.parametrize(
            "circuit",
            CIRCUITS_WITH_DISCARDS_TO_TEST + PURE_CIRCUITS_TO_TEST + MIXED_CIRCUITS_TO_TEST
    )
    def test_probs_sum_to_one(self, circuit):
        s = get_state(circuit)
        state = modes.Create(*s) if isinstance(s, tuple) else s
        cod_len = len(circuit.cod)
        if circuit.cod[0] != modes.qmode:
            return
        measure = modes.NumberResolvingMeasurement(cod_len)
        diagram = state >> circuit >> measure
        result = diagram.eval()

        prob_dist = result.prob_dist()
        total_prob = sum(prob_dist.values())
        assert math.isclose(total_prob, 1.0)

    def test_prob_lookup_and_missing_key(self):
        v = np.array([1/np.sqrt(2), 1j/np.sqrt(2)], dtype=complex)
        box = discopy_tensor.Tensor(v, discopy_tensor.Dim(1), discopy_tensor.Dim(2))
        ev = EvalResult(_tensor=box, output_types=(mode,), state_type=StateType.AMP)

        p = ev.prob_dist()
        assert ev.single_prob((0,)) == pytest.approx(p[(0,)], rel=1e-12)
        assert ev.single_prob((1,)) == pytest.approx(p[(1,)], rel=1e-12)
        assert ev.single_prob((2,)) == 0.0

    def test_density_matrix_from_amp_is_outer_product(self):
        v = np.array([1/np.sqrt(3), np.sqrt(2/3)], dtype=complex)
        box = discopy_tensor.Tensor(v, discopy_tensor.Dim(1), discopy_tensor.Dim(2))
        ev = EvalResult(_tensor=box, output_types=(mode,), state_type=StateType.AMP)
        dm = ev.density_matrix
        assert dm.shape == (2, 2)
        assert np.allclose(dm, np.outer(v, v.conj()), atol=1e-12)

    def test_mixed_interleaved_partial_trace_numeric_hygiene(self):
        dm = np.zeros((2, 2, 2), dtype=complex)
        dm[0, 0, 0] = 0.499999999999   + 1e-14j
        dm[0, 1, 1] = 0.100000000001   - 1e-14j
        dm[1, 0, 0] = 0.2000000000005  + 1e-14j
        dm[1, 1, 1] = 0.2000000000005  - 1e-14j
        #off-diagonals that should be ignored by the diagonal check
        dm[0, 0, 1] = -1e-13
        dm[1, 1, 0] = -1e-13

        box = discopy_tensor.Tensor(dm, discopy_tensor.Dim(1), discopy_tensor.Dim(*dm.shape))
        #1st axis measured (mode), 2ns is quantum (unmeasured, bra/ket)
        ev = EvalResult(_tensor=box, output_types=(mode, object()), state_type=StateType.DM)
        probs = ev.prob_dist()

        assert pytest.approx(probs[(0,)], rel=1e-12) == 0.6
        assert pytest.approx(probs[(1,)], rel=1e-12) == 0.4
        assert pytest.approx(sum(probs.values()), rel=1e-6) == 1.0

    def test_prob_branch_rounding_and_sum(self):
        P = np.array([[1/3, 1/6],
                      [1/6, 1/3]], dtype=float)
        box = discopy_tensor.Tensor(P, discopy_tensor.Dim(1), discopy_tensor.Dim(*P.shape))
        ev = EvalResult(_tensor=box, output_types=(mode, mode), state_type=StateType.PROB)

        d = ev.prob_dist(round_digits=4)
        assert pytest.approx(sum(d.values()), rel=1e-12) == 1.0
        print(d)
        assert d[(0, 0)] == round(float(P[0, 0]), 4)
        assert d[(1, 1)] == round(float(P[1, 1]), 4)

    def test_density_matrix_from_amp_complex_phase(self):
        v = np.array([np.exp(1j*0.2)/np.sqrt(3),
                      np.exp(-1j*0.3)*np.sqrt(2/3)], dtype=complex)
        box = discopy_tensor.Tensor(v, discopy_tensor.Dim(1), discopy_tensor.Dim(2))
        ev = EvalResult(_tensor=box, output_types=(mode,), state_type=StateType.AMP)
        dm = ev.density_matrix
        assert dm.shape == (2, 2)
        assert np.allclose(dm, dm.conj().T, atol=1e-12)
        assert np.allclose(dm, np.outer(v, v.conj()), atol=1e-12)
        eig = np.linalg.eigvalsh(dm)
        assert np.all(eig >= -1e-12)

    def test_density_matrix_passthrough_for_DM(self):
        dm = np.array([[0.7, 0.1j],
                       [-0.1j, 0.3]], dtype=complex)
        box = discopy_tensor.Tensor(dm, discopy_tensor.Dim(1), discopy_tensor.Dim(*dm.shape))
        ev = EvalResult(_tensor=box, output_types=(mode,), state_type=StateType.DM)
        out = ev.density_matrix
        assert out.shape == (2, 2)
        assert np.allclose(out, dm, atol=1e-12)

    def test_mixed_simple_single_measured_single_unmeasured(self):
        dm = np.zeros((2, 2, 2), dtype=complex)
        dm[0, 0, 0] = 0.6 + 1e-14j
        dm[1, 1, 1] = 0.4 - 1e-14j
        dm[0, 1, 0] = -1e-13
        dm[1, 0, 1] = -1e-13

        box = discopy_tensor.Tensor(dm, discopy_tensor.Dim(1), discopy_tensor.Dim(*dm.shape))
        ev = EvalResult(_tensor=box, output_types=(mode, qubit), state_type=StateType.DM)
        probs = ev.prob_dist()
        assert pytest.approx(probs[(0,)], rel=1e-12) == 0.6
        assert pytest.approx(probs[(1,)], rel=1e-12) == 0.4
        assert pytest.approx(sum(probs.values()), rel=1e-12) == 1.0

    def test_mixed_two_measured_one_unmeasured_matches_manual_trace(self):
        P = np.array([[0.1, 0.2],
                      [0.3, 0.4]], dtype=float)
        W = np.array([0.6, 0.4], dtype=float)
        dm = np.zeros((2, 2, 2, 2), dtype=complex)

        for k in range(2):
            for l in range(2):
                dm[k, l, 0, 0] = P[k, l] * W[0]
                dm[k, l, 1, 1] = P[k, l] * W[1]
        dm[0, 0, 0, 1] = 1e-13
        dm[1, 1, 1, 0] = -1e-13

        box = discopy_tensor.Tensor(dm, discopy_tensor.Dim(1), discopy_tensor.Dim(*dm.shape))
        ev = EvalResult(_tensor=box, output_types=(mode, bit, qubit), state_type=StateType.DM)

        probs = ev.prob_dist()
        manual = {(k, l): (dm[k, l, 0, 0].real + dm[k, l, 1, 1].real) for k in range(2) for l in range(2)}
        Z = sum(manual.values())
        manual = {k: v / Z for k, v in manual.items()}

        for k in range(2):
            for l in range(2):
                assert pytest.approx(probs[(k, l)], rel=1e-12) == manual[(k, l)]
        assert pytest.approx(sum(probs.values()), rel=1e-12) == 1.0

    def test_mixed_round_digits_applied_before_normalization(self):
        dm = np.zeros((2, 2, 2), dtype=complex)
        dm[0, 0, 0] = 0.333333333333
        dm[1, 1, 1] = 0.666666666667
        box = discopy_tensor.Tensor(dm, discopy_tensor.Dim(1), discopy_tensor.Dim(*dm.shape))
        ev = EvalResult(_tensor=box, output_types=(mode, qubit), state_type=StateType.DM)
        d = ev.prob_dist(round_digits=6)
        assert pytest.approx(sum(d.values()), rel=1e-12) == 1.0
        assert d[(0,)] == pytest.approx(round(0.333333333333, 6) / (round(0.333333333333, 6) + round(0.666666666667, 6)), rel=1e-12)
        assert d[(1,)] == pytest.approx(round(0.666666666667, 6) / (round(0.333333333333, 6) + round(0.666666666667, 6)), rel=1e-12)

    def test_mixed_requires_at_least_one_measured_type(self):
        dm = np.eye(4, dtype=complex).reshape(2, 2, 2, 2) / 4.0
        box = discopy_tensor.Tensor(dm, discopy_tensor.Dim(1), discopy_tensor.Dim(*dm.shape))
        ev = EvalResult(_tensor=box, output_types=(qubit, qmode), state_type=StateType.DM)
        with pytest.raises(ValueError):
            _ = ev.prob_dist()

    def test_mixed_two_unmeasured_pairs_partial_trace(self):

        dm = np.zeros((2, 2, 2, 2, 2), dtype=float)

        w_m = {0: 0.55, 1: 0.45}
        w_u1 = np.array([0.6, 0.4])
        w_u2 = np.array([0.7, 0.3])

        for m in (0, 1):
            for r1 in (0, 1):
                for r2 in (0, 1):
                    dm[m, r1, r1, r2, r2] = w_m[m] * w_u1[r1] * w_u2[r2]

        dm[0, 0, 1, 0, 0] = 1e-13
        dm[1, 1, 0, 1, 0] = -1e-13

        box = discopy_tensor.Tensor(dm, discopy_tensor.Dim(1), discopy_tensor.Dim(*dm.shape))
        ev = EvalResult(_tensor=box, output_types=(mode, object(), object()), state_type=StateType.DM)
        probs = ev.prob_dist()

        assert pytest.approx(sum(probs.values()), rel=1e-12) == 1.0
        assert pytest.approx(probs[(0,)], rel=1e-12) == 0.55
        assert pytest.approx(probs[(1,)], rel=1e-12) == 0.45


class TestExceptions:
    # EvalResult
    # density matrix/amps/prob from not a state
    @pytest.mark.parametrize("circuit", MIXED_CIRCUITS_TO_TEST)
    def test_eval_result_not_state(self, circuit):
        with pytest.raises(ValueError):
            result = circuit.eval()
            prob_dist = result.prob_dist()

        with pytest.raises(ValueError):
            result = circuit.eval()
            density_matrix = result.density_matrix

    # density matrix from perceval eval
    @pytest.mark.parametrize("circuit", PURE_CIRCUITS_TO_TEST)
    def test_eval_result_not_density_matrix(self, circuit):
        with pytest.raises(TypeError):
            backend = PercevalBackend()
            perceval_state = pcvl.BasicState(get_state(circuit))
            config = PercevalEvalConfig(state=perceval_state)
            result_perceval = circuit.eval(backend, config=config)

            dm = result_perceval.density_matrix

        # amps from mixed circuits and prob dist
    @pytest.mark.parametrize("circuit", MIXED_CIRCUITS_TO_TEST)
    def test_eval_result_not_amps(self, circuit):
        with pytest.raises(TypeError):
            s = get_state(circuit)
            state = modes.Create(*s) if isinstance(s, tuple) else s
            cod_len = len(circuit.cod)
            measure = modes.NumberResolvingMeasurement(cod_len) if circuit.cod[0] == modes.qmode else qubits.Measure(cod_len)

            diagram = state >> circuit >> measure
            result = diagram.eval()

            amps = result.amplitudes()

    # AbstractBackend
        # not a LO trying to get matrix
    @pytest.mark.parametrize("circuit", CIRCUITS_WITH_DISCARDS_TO_TEST)
    def test_abstract_backend_not_lo(self, circuit):
        with pytest.raises(AssertionError):
            backend = PercevalBackend()
            perceval_state = pcvl.BasicState(get_state(circuit))
            config = PercevalEvalConfig(state=perceval_state)
            result_perceval = circuit.eval(backend, config=config)

    def test_mixed_all_off_diagonal_mass_raises_zero_total(self):
        dm = np.zeros((2, 2, 2), dtype=float)
        dm[0, 0, 1] = 0.6
        dm[1, 1, 0] = 0.4

        box = discopy_tensor.Tensor(dm, discopy_tensor.Dim(1), discopy_tensor.Dim(*dm.shape))
        ev = EvalResult(_tensor=box, output_types=(mode, object()), state_type=StateType.DM)

        with pytest.raises(ValueError):
            _ = ev.prob_dist()

    @pytest.mark.parametrize(
        "circuit",
        MIXED_CIRCUITS_TO_TEST + CIRCUITS_WITH_DISCARDS_TO_TEST,
    )
    def test_non_lo_circuits_raise_notimplemented(self, circuit):
        backend = PermanentBackend()
        with pytest.raises(AssertionError):
            _ = circuit.eval(backend)

    @pytest.mark.parametrize("circuit", PURE_CIRCUITS_TO_TEST)
    def test_zero_photons_no_creations_raises_valueerror(self, circuit):
        backend = PermanentBackend()
        with pytest.raises(ValueError):
            _ = circuit.eval(backend, n_photons=0)

class TestPermanentBackendVsQuimb:
    @pytest.mark.parametrize("circuit", PURE_CIRCUITS_TO_TEST)
    def test_permanent_amp_matches_quimb_with_create(self, circuit):
        state_occ = get_state(circuit)
        state = modes.Create(*state_occ)
        diagram = state >> circuit

        result_quimb = diagram.eval()

        backend = PermanentBackend()
        result_perm = diagram.eval(backend)

        assert dict_allclose(result_perm.amplitudes(), result_quimb.amplitudes())
        assert dict_allclose(result_perm.prob_dist(), result_quimb.prob_dist())
        assert np.allclose(result_perm.tensor.array, result_quimb.tensor.array, atol=1e-12)

    @pytest.mark.parametrize("circuit", PURE_CIRCUITS_TO_TEST)
    def test_permanent_prob_matches_quimb_with_create(self, circuit):
        state_occ = get_state(circuit)
        state = modes.Create(*state_occ)
        diagram = state >> circuit

        result_quimb = diagram.eval()

        backend = PermanentBackend()
        result_perm = diagram.eval(backend, return_kind="prob")

        assert dict_allclose(result_perm.prob_dist(), result_quimb.prob_dist())

@pytest.mark.parametrize("circuit", [unitary_circuit, non_unitary_circuit])
def test_prob_nothing_raises_no_state(circuit):
    backend = PercevalBackend()
    with pytest.raises(ValueError):
        _ = circuit.eval(backend, task="probs")

@pytest.mark.parametrize("circuit", [unitary_circuit, non_unitary_circuit])
def test_prob_state_compare_with_quimb(circuit):
    print(circuit)
    nmodes = len(circuit.dom)
    perceval_state = pcvl.BasicState(bs_state(nmodes))
    backend = PercevalBackend()
    config = PercevalEvalConfig(state=perceval_state)
    res_pcvl = circuit.eval(backend, config=config)

    ref = modes.Create(*bs_state(nmodes)) >> circuit
    d_ref = ref.eval().prob_dist()
    d_pcvl = res_pcvl.prob_dist()

    keys = set(d_ref) | set(d_pcvl)
    for k in keys:
        assert math.isclose(d_ref.get(k, 0.0), d_pcvl.get(k, 0.0), rel_tol=1e-9, abs_tol=1e-12)

@pytest.mark.parametrize("circuit", [unitary_circuit, non_unitary_circuit])
def test_prob_effect_only_errors_no_state(circuit):
    nmodes = len(circuit.dom)
    backend = PercevalBackend()
    config = PercevalEvalConfig(effect=pcvl.BasicState([2] + [0]*(nmodes-1)))
    with pytest.raises(ValueError):
        _ = circuit.eval(
            backend,
            config=config
        )

@pytest.mark.parametrize("circuit", [unitary_circuit, non_unitary_circuit])
def test_prob_diagram_only_effect_errors_no_state(circuit):
    nmodes = len(circuit.cod)
    diagram = circuit >> modes.Select(*([0]*(nmodes-1) + [2]))
    backend = PercevalBackend()
    with pytest.raises(ValueError):
        _ = diagram.eval(backend)

@pytest.mark.parametrize("circuit", [unitary_circuit, non_unitary_circuit])
def test_single_prob_errors_without_state_and_effect(circuit):
    backend = PercevalBackend()
    config = PercevalEvalConfig(task="single_prob")
    with pytest.raises(ValueError):
        _ = circuit.eval(backend, config=config)

@pytest.mark.parametrize("circuit", [unitary_circuit, non_unitary_circuit])
def test_single_prob_errors_with_state_only(circuit):
    backend = PercevalBackend()
    nmodes = len(circuit.dom)
    config = PercevalEvalConfig(state=pcvl.BasicState(bs_state(nmodes)), task="single_prob")
    with pytest.raises(ValueError):
        _ = circuit.eval(backend, config=config)


@pytest.mark.parametrize("circuit", [unitary_circuit, non_unitary_circuit])
def test_single_prob_errors_with_effect_only(circuit):
    backend = PercevalBackend()
    nmodes = len(circuit.dom)
    config = PercevalEvalConfig(effect=pcvl.BasicState([2] + [0]*(nmodes-1)), task="single_prob")
    with pytest.raises(ValueError):
        _ = circuit.eval(backend, config=config)

    backend = PercevalBackend()
    nmodes = len(circuit.dom)
    config = PercevalEvalConfig(effect=pcvl.BasicState([2] + [0]*(nmodes-1)), task="single_prob")
    with pytest.raises(ValueError):
        _ = circuit.eval(backend, config=config
        )

@pytest.mark.parametrize("circuit", [unitary_circuit, non_unitary_circuit])
def test_single_prob_matches_quimb_selected_outcome(circuit):
    nmodes = len(circuit.dom)
    state_occ = bs_state(nmodes)
    outcome = (2,) + (0,)*(nmodes-1) if nmodes >= 1 else tuple()

    backend = PercevalBackend()
    config = PercevalEvalConfig(
        state=pcvl.BasicState(state_occ),
        effect=pcvl.BasicState(outcome),
        task="single_prob"
    )
    res = circuit.eval(backend, config=config)

    assert res.state_type is StateType.SINGLE_PROB
    p_pcvl = float(res.single_prob(outcome))

    ref = modes.Create(*state_occ) >> circuit
    p_ref = _compare_prob_for_outcome(ref, outcome)
    assert math.isclose(p_pcvl, p_ref, rel_tol=1e-9, abs_tol=1e-12)

@pytest.mark.parametrize("circuit", [unitary_circuit, non_unitary_circuit])
def test_amp_nothing_raises_no_state(circuit):
    backend = PercevalBackend()
    config = PercevalEvalConfig(task="amps")
    with pytest.raises(ValueError):
        _ = circuit.eval(backend, config=config)

@pytest.mark.parametrize("circuit", [unitary_circuit, non_unitary_circuit])
def test_amp_state_compare_with_quimb(circuit):

    nmodes = len(circuit.dom)
    state_occ = bs_state(nmodes)

    backend = PercevalBackend()
    config = PercevalEvalConfig(
        state=pcvl.BasicState(state_occ),
        task="amps"
    )
    res_pcvl = circuit.eval(
        backend,
        config=config
    )

    # reference
    ref = modes.Create(*state_occ) >> circuit
    d_ref = ref.eval().amplitudes()
    d_pcvl = res_pcvl.amplitudes()

    keys = set(d_ref) | set(d_pcvl)
    for k in keys:
        assert complex(d_ref.get(k, 0.0)) == pytest.approx(d_pcvl.get(k, 0.0), rel=1e-9, abs=1e-12)

@pytest.mark.parametrize("circuit", [unitary_circuit, non_unitary_circuit])
def test_amp_effect_only_errors_no_state(circuit):
    backend = PercevalBackend()
    nmodes = len(circuit.dom)
    config = PercevalEvalConfig(
        effect=pcvl.BasicState([2] + [0]*(nmodes-1)),
        task="amps"
    )
    with pytest.raises(ValueError):
        _ = circuit.eval(
            backend,
            config=config
        )

@pytest.mark.parametrize("circuit", [unitary_circuit, non_unitary_circuit])
def test_single_amp_errors_without_state_and_effect(circuit):
    backend = PercevalBackend()
    config = PercevalEvalConfig(task="single_amp")
    with pytest.raises(ValueError):
        _ = circuit.eval(backend, config=config)

@pytest.mark.parametrize("circuit", [unitary_circuit, non_unitary_circuit])
def test_single_amp_errors_with_state_only(circuit):
    backend = PercevalBackend()
    nmodes = len(circuit.dom)
    config = PercevalEvalConfig(
        state=pcvl.BasicState(bs_state(nmodes)),
        task="single_amp"
    )
    with pytest.raises(ValueError):
        _ = circuit.eval(backend, config=config)


@pytest.mark.parametrize("circuit", [unitary_circuit, non_unitary_circuit])
def test_single_amp_errors_with_effect_only(circuit):
    backend = PercevalBackend()
    nmodes = len(circuit.dom)
    config = PercevalEvalConfig(
        effect=pcvl.BasicState([2] + [0]*(nmodes-1)),
        task="single_amp"
    )
    with pytest.raises(ValueError):
        _ = circuit.eval(backend, config=config
        )

@pytest.mark.parametrize("circuit", [unitary_circuit, non_unitary_circuit])
def test_single_amp_matches_quimb_selected_outcome(circuit):

    nmodes = len(circuit.dom)
    state_occ = bs_state(nmodes)
    outcome = (2,) + (0,)*(nmodes-1) if nmodes >= 1 else tuple()

    backend = PercevalBackend()
    config = PercevalEvalConfig(
        state=pcvl.BasicState(state_occ),
        effect=pcvl.BasicState(outcome),
        task="single_amp"
    )
    res = circuit.eval(
        backend,
        config=config
    )
    assert res.state_type is StateType.SINGLE_AMP
    a_pcvl = res.single_amplitude(outcome)

    ref = modes.Create(*state_occ) >> circuit
    a_ref = ref.eval().amplitudes().get(outcome, 0.0)
    assert a_pcvl == pytest.approx(a_ref, rel=1e-9, abs=1e-12)

def test_sums():
    diagram = (
        modes.Create(1, 1, 1, 1) >>
        modes.MZI(0.5, 0.5) @ modes.MZI(0.5, 0.5) >>
        modes.qmode @ modes.MZI(0.5, 0.5) @ modes.qmode
    ) + (
        modes.Create(0, 2, 0, 2) >>
        modes.MZI(0.5, 0.5) @ modes.MZI(0.5, 0.5) >>
        modes.qmode @ modes.MZI(0.5, 0.5) @ modes.qmode
    )

    res_perceval = diagram.eval(PercevalBackend()).prob_dist()
    res_permanent = diagram.eval(PermanentBackend()).prob_dist()
    res_quimb = diagram.eval().prob_dist()
    print(res_perceval)
    print(res_quimb)
    keys = set(res_perceval) | set(res_quimb)
    for k in keys:
        assert math.isclose(
            res_perceval.get(k, 0.0),
            res_quimb.get(k, 0.0),
            rel_tol=1e-9,
            abs_tol=1e-12
        )

    keys = set(res_permanent) | set(res_quimb)
    for k in keys:
        assert math.isclose(
            res_permanent.get(k, 0.0),
            res_quimb.get(k, 0.0),
            rel_tol=1e-9,
            abs_tol=1e-12
        )


def test_eval_result_guards_and_raw_amplitudes():
    result = (modes.Create(1, 0) >> modes.BS).eval()
    raw = result.amplitudes(normalise=False)
    assert np.isclose(sum(abs(value) ** 2 for value in raw.values()), 1)
    assert result.single_amplitude((1, 0)) == raw[(1, 0)]
    assert result.single_amplitude((2, 0)) == 0
    with pytest.raises(ValueError, match="no inputs"):
        modes.BS.eval().amplitudes()
    dim = discopy_tensor.Dim
    single = EvalResult(discopy_tensor.Box("r", dim(1), dim(1), [.5]),
                        None, StateType.SINGLE_PROB)
    with pytest.raises(ValueError, match="Unsupported state_type"):
        single.prob_dist()
    zero = EvalResult(discopy_tensor.Box("r", dim(1), dim(2), [0, 0]),
                      None, StateType.PROB)
    with pytest.raises(ValueError, match="sums to zero"):
        zero.prob_dist()


@pytest.mark.parametrize("backend", [PercevalBackend, PermanentBackend])
def test_matrix_backends_need_linear_optics(backend):
    with pytest.raises(NotImplementedError, match="not linear optical"):
        (qubits.Ket(0) >> qubits.H()).eval(backend())


def test_perceval_backend_takes_occupation_lists():
    """A state or an effect can be a list of occupation numbers, and any
    perceval backend can run them."""
    expected = modes.BS.eval(PercevalBackend(), config=PercevalEvalConfig(
        state=pcvl.BasicState([1, 1]))).prob_dist()
    naive = PercevalBackend(pcvl.BackendFactory.get_backend("Naive"))
    assert dict_allclose(modes.BS.eval(naive, config=PercevalEvalConfig(
        state=[1, 1])).prob_dist(), expected)
    single = modes.BS.eval(PercevalBackend(), config=PercevalEvalConfig(
        state=[1, 1], effect=[2, 0], task="single_prob"))
    assert np.isclose(single.single_prob((2, 0)), expected[(2, 0)])


@pytest.mark.parametrize("config, error", [
    (PercevalEvalConfig(state=[1, -1]), TypeError),
    (PercevalEvalConfig(state=[1, 1, 0]), ValueError),
    (PercevalEvalConfig(
        state=[1, 1], effect=[2, 0, 0], task="single_prob"), ValueError),
    (PercevalEvalConfig(state=[1, 1], effect=[2, 0]), ValueError),
    (PercevalEvalConfig(state=[1, 1], task="all"), ValueError),
])
def test_perceval_backend_validates_its_config(config, error):
    with pytest.raises(error):
        modes.BS.eval(PercevalBackend(), config=config)


@pytest.mark.parametrize("task", ["probs", "amps", "single_prob", "single_amp"])
def test_perceval_backend_closed_diagram(task):
    """A closed diagram evaluates to the amplitude of its selected outcome,
    or its probability, as the default backend says."""
    hom = modes.Create(1, 1) >> modes.BS >> modes.Select(2, 0)
    amp = complex(hom.eval().tensor.array)
    expected = amp if "amp" in task else abs(amp) ** 2
    result = hom.eval(PercevalBackend(), config=PercevalEvalConfig(task=task))
    assert np.isclose(np.ravel(result.tensor.array)[0], expected)


@pytest.mark.parametrize("scalar", [1j, 2, -1])
def test_perceval_backend_carries_the_scalar(scalar):
    """A `path.Matrix` keeps a global scalar outside its array, where the
    circuit the simulator is given cannot carry it."""
    state = modes.Create(1) @ modes.Scalar(scalar)
    result = state.eval(
        PercevalBackend(), config=PercevalEvalConfig(task="amps"))
    for oracle in (state.eval(), state.eval(PermanentBackend())):
        assert np.allclose(
            np.ravel(result.tensor.array), np.ravel(oracle.tensor.array))
    assert np.isclose(np.ravel(result.tensor.array)[1], scalar)


@pytest.mark.parametrize("n_photons", [1, 2, 3])
def test_perceval_backend_carries_the_dilation_normalisation(n_photons):
    """`path.Matrix.dilate` divides a non-unitary matrix by its largest
    singular value and keeps the factor in `normalisation`, so the number
    operator on `n` photons is `n` and not the unit the simulator returns."""
    diagram = modes.Create(n_photons) >> modes.NumOp()
    result = diagram.eval(
        PercevalBackend(), config=PercevalEvalConfig(task="amps"))
    assert np.allclose(
        np.ravel(result.tensor.array), np.ravel(diagram.eval().tensor.array))
    for oracle in (diagram.eval(), diagram.eval(PermanentBackend())):
        assert np.isclose(
            np.ravel(oracle.tensor.array)[n_photons], n_photons)
    assert np.isclose(np.ravel(result.tensor.array)[n_photons], n_photons)


@pytest.mark.parametrize("task", ["amps", "probs"])
def test_perceval_backend_sums_amplitudes_not_probabilities(task):
    """A sum of diagrams is a sum of amplitudes, so two terms that cancel
    have probability zero where summing their probabilities gives two."""
    cancels = modes.Create(1) + modes.Create(1) @ modes.Scalar(-1)
    adds = modes.Create(1) + modes.Create(1)
    for diagram in (cancels, adds):
        expected = np.ravel(diagram.eval().tensor.array)
        if task == "probs":
            expected = np.abs(expected) ** 2
        result = diagram.eval(
            PercevalBackend(), config=PercevalEvalConfig(task=task))
        assert np.allclose(np.ravel(result.tensor.array), expected)
    assert np.allclose(
        np.ravel(cancels.eval(PermanentBackend()).tensor.array), 0)
    assert np.allclose(np.ravel(cancels.eval(PercevalBackend()).tensor.array), 0)
    assert np.isclose(
        np.ravel(adds.eval(PercevalBackend()).tensor.array)[1], 4)


@pytest.mark.parametrize("task", ["probs", "amps", "single_prob", "single_amp"])
@pytest.mark.parametrize("diagram", [
    modes.Create(1) >> modes.Select(2),
    modes.Create(1, 0) >> modes.BS >> modes.Select(2, 0)])
def test_perceval_backend_impossible_selection(diagram, task):
    """A selection no photon number can satisfy is an amplitude of zero, and
    not an effect outside the Fock space the SLOS backend enumerates: that
    index used to raise, and the probability tasks used to report the
    conditional probability of a postselection that never succeeds."""
    assert np.isclose(complex(diagram.eval().tensor.array), 0)
    result = diagram.eval(
        PercevalBackend(), config=PercevalEvalConfig(task=task))
    assert np.allclose(np.ravel(result.tensor.array), 0)


@pytest.mark.parametrize("task", ["amps", "probs"])
@pytest.mark.parametrize("diagram", [
    modes.Create(1, 1, 0) >> modes.BS @ qmode >> qmode @ modes.BS
    >> qmode @ modes.Select(0) @ qmode,
    modes.Create(1, 1, 1) >> modes.BS @ qmode >> qmode @ modes.BS
    >> qmode @ modes.Select(1) @ qmode,
    modes.Create(2, 0) >> modes.BS >> modes.NumOp() @ qmode])
def test_perceval_backend_labels_outcomes_by_output_modes(diagram, task):
    """Perceval's outcomes list the selected modes and the ancillas of a
    dilation after the outputs: with more than one outcome, reading them
    as outputs moves amplitudes onto the wrong labels."""
    expected = np.ravel(diagram.eval().tensor.array)
    if task == "probs":
        expected = np.abs(expected) ** 2
    result = diagram.eval(
        PercevalBackend(), config=PercevalEvalConfig(task=task))
    assert np.allclose(np.ravel(result.tensor.array), expected)


@pytest.mark.parametrize("optimiser", [
    ReusableHyperOptimizer, ReusableHyperCompressedOptimizer])
def test_quimb_hyperoptimiser_keeps_the_wire_order(optimiser):
    """The axes of a result follow its wires, even past the tenth one,
    whose index name sorts before the third's as a string."""
    diagram = modes.Create(0, 0, 1, *8 * [0])
    assert np.allclose(
        diagram.eval(optimize=optimiser(max_repeats=4)).tensor.array, diagram.eval().tensor.array)


@pytest.mark.parametrize("diagram", [
    modes.Create(1) + modes.Create(0),
    modes.Create(2, 0) + modes.Create(1, 0),
    (modes.Create(1, 0) >> modes.BS)
    + (modes.Create(2, 0) >> modes.BS)])
def test_permanent_backend_sums_terms_of_different_photon_numbers(diagram):
    """Each term's amplitudes live on its own photon numbers, so a sum pads
    them with zeros to the largest before adding them."""
    result = diagram.eval(PermanentBackend())
    assert dict_allclose(result.amplitudes(normalise=False),
                         diagram.eval().amplitudes(normalise=False))


@pytest.mark.parametrize("evaluate", [
    lambda diagram: diagram.eval(),
    lambda diagram: diagram.eval(PermanentBackend()),
    lambda diagram: diagram.eval(
        PercevalBackend(), config=PercevalEvalConfig(task="amps"))])
def test_density_matrix_of_a_pure_state(evaluate):
    """A pure state's density matrix is that of its doubled diagram, each
    wire's ket axis followed by its bra axis, from any backend: it used to
    raise for the backends that return a box. A single photon across two modes
    is not symmetric under exchanging ket and bra, nor the two modes."""
    state = modes.Create(1, 0) >> modes.BS >> modes.Phase(.1) @ qmode
    doubled = state.double().to_tensor().eval().array
    assert np.allclose(evaluate(state).density_matrix, doubled)
