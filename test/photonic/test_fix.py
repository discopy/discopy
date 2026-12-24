import warnings

import numpy as np
import pytest
from cotengra import HyperCompressedOptimizer

from discopy.photonic import channel, classical, modes, qubits
from discopy.photonic.channel import (
    Diagram, Discard, Scalar, Ty, bit, qmode, qubit,
)
from discopy.photonic.core import diagram as core, zw
from discopy.matrix import NumPy, OptEinsum, Quimb


def source(photons=1, effect=None):
    """Reprepares the zero state at every time step, forgetting the memory."""
    return (Discard(qubit) @ qubits.Ket(0) @ qubits.Ket(0)).feedback(
        mem=qubit, state=qubits.Ket(photons), effect=effect)


def rotation(phase, photons=0):
    """Rotates the memory then copies it, one copy out and one back in."""
    return (qubits.X(1, 1, phase) >> qubits.Z(1, 2)).feedback(
        mem=qubit, state=qubits.Ket(photons))


def delay():
    """Outputs the previous memory and stores a fresh photon."""
    return (modes.Create(1) @ qmode >> Diagram.swap(qmode, qmode)).feedback(
        mem=qmode, state=modes.Create(0))


def sampler(reflectivity=.06, loss=0):
    """A feedback boson sampler: one fresh photon per tick into an MZI,
    optionally with loss on the memory wire — loss is part of the diagram,
    never a solver input."""
    step = modes.Create(1) @ qmode >> modes.MZI(reflectivity, 0)
    if loss:
        step = step >> qmode @ modes.PhotonLoss(1 - loss)
    return step.feedback(mem=qmode, state=modes.Create(0))


def lossy_delay(loss=.5):
    """The delay line with a loss channel on its memory wire."""
    return (modes.Create(1) @ qmode >> Diagram.swap(qmode, qmode)
            >> qmode @ modes.PhotonLoss(1 - loss)).feedback(
        mem=qmode, state=modes.Create(0))


def asymmetric_sampler():
    """A two-mode memory with nilpotent, non-symmetric loop block."""
    unitary = np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]])
    step = modes.Create(1) @ modes.Id(2) \
        >> modes.Gate(unitary, 3, 3, "cycle")
    return step.feedback(mem=qmode ** 2, state=modes.Create(0, 0))


def identity():
    """Copy the memory out without changing the memory."""
    return classical.CopyBit(2).feedback(
        mem=bit, state=classical.Bit(0))


def flip():
    """Flip the memory, copy it out, and feed one copy back."""
    return (classical.Not() >> classical.CopyBit(2)).feedback(
        mem=bit, state=classical.Bit(0))


def record_contractions(monkeypatch):
    """The parameters of each contraction, which returns a fixed state."""
    calls, result = [], source().at_time(2).eval(contractor=NumPy())

    def spy(diagram_, backend=None, **params):
        assert isinstance(diagram_, Diagram) and backend is None
        calls.append(params)
        return result

    monkeypatch.setattr(Diagram, "eval", spy)
    return calls


def test_one_step():
    assert source().one_step() == (
        Discard(qubit) @ qubits.Ket(0) @ qubits.Ket(0))
    assert delay().one_step() == (
        modes.Create(1) @ qmode >> Diagram.swap(qmode, qmode))


def test_at_time_types():
    for n_steps in range(4):
        assert source().at_time(n_steps).dom == Ty()
        assert source().at_time(n_steps).cod == qubit


def test_at_time_needs_a_state():
    loop = (Discard(qubit) @ qubits.Ket(0) @ qubits.Ket(0)).feedback(
        mem=qubit)
    with pytest.raises(ValueError, match="needs a state"):
        loop.at_time(2)


def test_at_time_validates_its_arguments():
    with pytest.raises(ValueError, match="empty domain"):
        (Diagram.id(qubit) @ source()).at_time(1)
    for n_steps in (-1, True, 1.5):
        with pytest.raises(ValueError, match="non-negative integer"):
            source().at_time(n_steps)


def test_dilate_needs_the_loop_opened():
    """A feedback loop has no Kraus map until it is opened into one step,
    whose dilation is its Kraus map since it discards nothing."""
    with pytest.raises(NotImplementedError, match="one_step"):
        delay().dilate()
    step = delay().one_step()
    assert step.dilate() == step.get_kraus()


def test_unroll_boundary_overrides_serve_the_solvers():
    """`boundary` reads each loop's state and effect back, so `unroll` can
    override them per call: `one_step` opens both with `False`, and
    `at_time` plugs its read-out as the final effect."""
    assert source().boundary() == (qubits.Ket(1), Discard(qubit))
    assert source().one_step() == source().unroll(
        0, state=False, effect=False)


@pytest.mark.parametrize("solver", ["fix", "eigen_fix"])
def test_fix_guards(solver):
    with pytest.raises(ValueError, match="domain"):
        getattr(Diagram.id(qubit) @ source(), solver)()
    with pytest.raises(ValueError, match="no feedback loop"):
        getattr(qubits.Ket(0), solver)()


@pytest.mark.parametrize(("solver", "bound"), [
    ("fix", "max_chi"), ("power_fix", "max_chi"),
    ("eigen_fix", "max_truncation")])
@pytest.mark.parametrize("wrong", [-1, True, 1.5])
def test_fix_validates_the_truncation_bound(solver, bound, wrong):
    with pytest.raises(ValueError):
        getattr(source(), solver)(**{bound: wrong})


@pytest.mark.parametrize("solver", ["fix", "eigen_fix", "power_fix"])
@pytest.mark.parametrize("tol", [0, np.inf, np.nan])
def test_fix_validates_the_tolerance(solver, tol):
    with pytest.raises(ValueError):
        getattr(source(), solver)(tol=tol)


@pytest.mark.parametrize("kwargs", [
    {"n_steps": 0}, {"n_steps": 1.5}, {"max_steps": 0}, {"tol": 0},
    {"n_steps": 3, "max_steps": 2},
])
def test_power_fix_validates_parameters(kwargs):
    with pytest.raises(ValueError):
        source().power_fix(**kwargs)


def test_loss_is_not_a_solver_input():
    for solver in ("fix", "eigen_fix", "power_fix"):
        with pytest.raises(TypeError):
            getattr(source(), solver)(loss=.5)


@pytest.mark.parametrize("max_steps", [0, 1, -1, 1.5, True])
def test_fix_validates_max_steps(max_steps):
    with pytest.raises(ValueError, match="max_steps"):
        source().fix(max_steps=max_steps)


def test_source_forgets_its_initial_state():
    expected = np.array([[1, 0], [0, 0]])
    assert np.allclose(
        source(photons=1).eigen_fix().density_matrix, expected, atol=1e-6)
    assert np.allclose(
        source(photons=1).fix(tol=1e-2).density_matrix,
        expected, atol=1e-6)


def test_the_effect_does_not_change_the_stationary_state():
    conditioned, plain = source(effect=qubits.Bra(1)), source()
    assert conditioned.at_time(2) == plain.at_time(2)
    for solve in (lambda loop: loop.eigen_fix(),
                  lambda loop: loop.fix(tol=1e-2)):
        assert np.allclose(
            solve(conditioned).density_matrix, solve(plain).density_matrix)


def test_eigen_against_at_time():
    """The eigensolve agrees with the state after enough time steps."""
    stationary = rotation(0.25).eigen_fix().density_matrix
    late = rotation(0.25).at_time(12).eval().density_matrix
    assert np.linalg.norm(stationary - late) < 1e-2


def test_fix_converges_to_eigen():
    """The certified contraction agrees with the eigensolve, with or
    without a loss channel in the loop. The nilpotent delay needs one
    burn-in step before its readout."""
    for diagram_ in (delay(), lossy_delay(.5)):
        certified = diagram_.fix(
            tol=1e-6, max_chi=None,
            contractor=NumPy()).density_matrix
        exact = diagram_.eigen_fix().density_matrix
        assert np.allclose(certified, exact, atol=1e-6)


def test_fix_is_a_state():
    """The stationary state is a normalised density matrix."""
    density_matrix = rotation(0.25).eigen_fix().density_matrix
    assert np.isclose(np.trace(density_matrix), 1)
    assert np.allclose(density_matrix, density_matrix.conjugate().T)
    assert min(np.linalg.eigvalsh(density_matrix)) > -1e-6


def test_power_fix_normalises_the_contracted_state():
    """A scalar in the diagram scales every contracted state; the returned
    density matrix is normalised regardless, with no contractor to
    inject."""
    result = (Scalar(2) @ source()).power_fix(tol=1e-2)
    assert np.allclose(result.density_matrix, [[1, 0], [0, 0]])
    with pytest.raises(TypeError):
        source().power_fix(tol=1e-2, contractor=NumPy())


def test_power_fix_contracts_each_depth_with_a_fresh_optimiser(
        monkeypatch):
    """Each depth is a bigger network, so it gets its own optimiser: one
    reused across depths loses the trace once `max_chi` truncates (#289).
    The warning comes once, from the first depth that truncates, here the
    second of three."""
    optimisers, contract = [], Diagram.eval

    def spy(diagram_, **params):
        optimisers.append(params["optimize"])
        return contract(diagram_, **params)

    monkeypatch.setattr(Diagram, "eval", spy)
    loop = (modes.Create(1) @ qmode >> modes.MZI(.06, 0)
            >> qmode @ modes.PhotonLoss(.1)).feedback(
        mem=qmode, state=modes.Create(0))
    with pytest.warns(UserWarning) as record:
        density_matrix = loop.power_fix(
            tol=1e-9, max_chi=2, n_steps=1, max_steps=2).density_matrix
    truncations = [str(warning.message) for warning in record
                   if "needs dimension" in str(warning.message)]
    assert len(truncations) == 1 and "dimension 3" in truncations[0]
    assert np.isclose(np.trace(density_matrix), 1)
    assert len(optimisers) == 3
    assert len({id(optimiser) for optimiser in optimisers}) \
        == len(optimisers)


def test_power_fix_truncates_the_same_way_every_time():
    """Under `max_chi` the truncation depends on the contraction path, so
    the path search is seeded and serial: an unseeded one gave a different
    state on each run, sometimes a zero one (#1237)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        first, second = (sampler(loss=.9).power_fix(
            tol=1e-9, max_chi=2, n_steps=1, max_steps=1).density_matrix
            for _ in range(2))
    assert np.array_equal(first, second)


def test_solvers_refuse_a_zero_state():
    """A loop scaled to zero has no state to normalise: both contractions
    raise rather than divide by a vanishing trace."""
    with pytest.raises(ValueError, match="zero or non-finite trace"):
        (Scalar(0) @ delay()).fix(tol=1e-2)
    with pytest.raises(ValueError, match="zero or non-finite trace"):
        (Scalar(0) @ source()).power_fix(tol=1e-2)


def test_power_fix_compares_states_of_growing_support():
    """Every step of a sampler can add a photon, so successive states have
    growing shapes and are padded to be compared; the iteration still
    agrees with the eigensolve on their common support."""
    power = sampler(loss=.5).power_fix(tol=1e-3, max_chi=None).density_matrix
    exact = sampler(loss=.5).eigen_fix().density_matrix
    assert len(power) < len(exact)
    support = slice(0, len(power))
    assert np.allclose(power, exact[support, support], atol=1e-2)


def test_eigen_fix_refuses_what_it_cannot_justify():
    """A cutoff too small for the photons the loop holds loses trace, and a
    loop that is not trace preserving has no stationary state."""
    with pytest.raises(ValueError, match="No cutoff below 2"):
        sampler().eigen_fix(max_truncation=2)
    with pytest.raises(ValueError, match="no stationary state"):
        (Scalar(.5) @ source()).eigen_fix(tol=2)


def test_power_iteration_warns_on_a_periodic_loop():
    """A period-two loop has a stationary state its iterates never reach:
    `fix` falls back on `power_fix`, which returns the state at `max_steps`
    and warns that the distance never fell below the tolerance."""
    with pytest.warns(UserWarning, match="did not converge"):
        result = flip().fix(max_steps=8)
    expected = flip().at_time(8).eval().density_matrix
    assert np.allclose(result.density_matrix, expected)


def test_power_fix_converges_to_eigen():
    """The fallback iteration agrees with the eigensolve on a mixing
    qubit loop, and `fix` warns with the obstruction when it falls back,
    so an uncertified result is never silent."""
    exact = rotation(0.25).eigen_fix().density_matrix
    assert np.linalg.norm(
        rotation(0.25).power_fix(1e-3).density_matrix - exact) < 1e-2
    with pytest.warns(UserWarning, match="falling back on power_fix"):
        by_fix = rotation(0.25).fix(tol=1e-3).density_matrix
    assert np.linalg.norm(by_fix - exact) < 1e-2


def test_fixpoint_of_a_closed_loop():
    """A loop with nothing outside must still be solved or refused, never
    silently wrong. Feeding the identity back closes everything and keeps
    every memory state stationary: `eigen_fix` refuses the arbitrary
    choice, `fix` iterates from the loop's own state and returns the
    scalar one — the trace of the fixpoint over the empty codomain — and
    without a state there is nothing to iterate from, so `fix` raises. A
    closed loop that resets its memory has a unique fixpoint, and both
    solvers return the same scalar."""
    closed = Diagram.id(qmode).feedback(state=modes.Create(0))
    assert closed.dom == closed.cod == Ty()
    assert closed.one_step() == Diagram.id(qmode)
    with pytest.raises(ValueError, match="not unique"):
        closed.eigen_fix()
    with pytest.raises(ValueError, match="rho"):
        closed.unroll_certificate()
    result = closed.power_fix(tol=1e-2, max_steps=3)
    assert result.density_matrix.shape == ()
    assert np.isclose(result.density_matrix, 1)

    with pytest.raises(ValueError, match="needs a state"):
        Diagram.id(qmode).feedback().fix(max_steps=3)

    reset = (Discard(qubit) @ qubits.Ket(0)).feedback(
        mem=qubit, state=qubits.Ket(1))
    assert reset.dom == reset.cod == Ty()
    assert np.isclose(reset.eigen_fix().density_matrix, 1)
    assert np.isclose(reset.fix(tol=1e-2, max_steps=3).density_matrix, 1)


def test_both_solvers_return_the_same_kind_of_result():
    """`fix` and `eigen_fix` produce interchangeable `EvalResult`s: a
    density matrix over the codomain, real when the state is, read the
    same way whichever solver produced it."""
    from discopy.photonic.backends import StateType
    eigen = source().eigen_fix()
    power = source().fix(tol=1e-2)
    for result in (eigen, power):
        assert result.state_type is StateType.DM
        assert result.output_types == source().cod
    assert eigen.density_matrix.dtype == power.density_matrix.dtype


def test_a_delay_does_not_change_the_fixpoint():
    """Post-composing a delay line shifts the output by one tick, and the
    fixed point is exactly what a time shift preserves."""
    wait = Diagram.swap(qubit, qubit).feedback(state=qubits.Ket(0))
    delayed = (rotation(0.25) >> wait).eigen_fix().density_matrix
    assert np.allclose(delayed, rotation(0.25).eigen_fix().density_matrix)


def test_eigen_periodic_and_non_unique():
    assert np.allclose(flip().eigen_fix().density_matrix, [.5, .5])
    with pytest.raises(ValueError, match="not unique"):
        identity().eigen_fix()


def test_chi_bounds_the_bond_and_warns_past_the_budget(monkeypatch):
    """`chi` is the bond dimension of the one certified contraction and
    warns only when the photon budget outgrows it, which is when the state
    itself no longer fits."""
    calls = record_contractions(monkeypatch)
    lossy_delay().fix(tol=1e-2, max_chi=8)
    assert [params["max_bond"] for params in calls] == [8]

    calls.clear()
    lossy_delay().fix(tol=1e-2, max_chi=None)
    assert calls and all("max_bond" not in params for params in calls)

    calls.clear()
    with pytest.warns(UserWarning, match="needs dimension 3 but max_chi=2"):
        sampler(loss=.9).fix(tol=.5, max_chi=2)
    assert [params["max_bond"] for params in calls] == [2]


def test_compressed_solvers_refuse_chi_one():
    """Quimb's compressed QR divides by zero at `max_chi=1` once a bond
    exceeds one, so `fix` and `power_fix` refuse it and name `max_chi >= 2`."""
    for call in (
            lambda: sampler().fix(tol=.5, max_chi=1),
            lambda: lossy_delay().fix(tol=1e-2, max_chi=1),
            lambda: sampler().power_fix(tol=.5, max_steps=2, max_chi=1)):
        with pytest.raises(ValueError, match="max_chi >= 2") as caught:
            call()
        assert caught.value.__class__ is ValueError
    reset = (Discard(qubit) @ qubits.Ket(0)).feedback(
        mem=qubit, state=qubits.Ket(1))
    assert np.isclose(
        reset.power_fix(tol=1e-2, max_steps=3, max_chi=1).density_matrix, 1)


def test_fix_truncates_a_growing_photon_budget():
    """A loop which accumulates photons outgrows a small `chi`: at the
    certified depth of a ninety-percent loss this one needs three
    dimensions, so `max_chi=2` warns that the result is truncated while
    `max_chi=4` holds the budget and stays silent."""
    assert [sampler().at_time(n).truncation_dimensions()[0]
            for n in range(4)] == [2, 3, 4, 5]
    with pytest.warns(UserWarning, match="truncated down to max_chi"):
        truncated = sampler(loss=.9).fix(tol=.5, max_chi=2)
    assert np.isclose(np.trace(truncated.density_matrix), 1)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        sampler(loss=.9).fix(tol=.5, max_chi=4)


def test_only_a_compressing_contraction_warns_of_truncation():
    """A contraction that is exact ignores `max_chi` and returns the exact
    state, so it has no truncation to warn about."""
    exact = sampler(loss=.5).fix(tol=1e-3, max_chi=None).density_matrix
    for contractor in (OptEinsum(), Quimb()):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result = sampler(loss=.5).fix(
                tol=1e-3, max_chi=2, contractor=contractor)
        assert np.allclose(result.density_matrix, exact)


def test_chi_defaults_to_a_laptop_sized_budget(monkeypatch):
    """`fix` truncates bonds past `MAX_BOND_DIMENSION` unless told
    otherwise, so a deep unrolling cannot exhaust memory by default; `None`
    is the explicit exact mode."""
    assert channel.MAX_BOND_DIMENSION == 8
    calls = record_contractions(monkeypatch)
    lossy_delay().fix(tol=1e-2)
    assert [params["max_bond"] for params in calls] == [8]


def test_certification_and_truncation_warn_separately():
    """Stopping short of the certified depth and truncating below the
    budget are different failures with different fixes, so each has its
    own warning and both can fire on one call."""
    with pytest.warns(UserWarning) as caught:
        sampler(loss=.9).fix(tol=1e-4, max_chi=2, max_steps=2)
    messages = [str(warning.message) for warning in caught]
    assert len(messages) == 2
    assert any("not certified within max_steps=2" in message
               for message in messages)
    assert any(message.startswith("the contraction needs")
               for message in messages)


def test_the_certificate_reads_the_depth_off_the_diagram():
    """The path normal form puts open memory inputs before creations. A
    non-symmetric loop block catches the tempting trailing-block mistake."""
    loop = asymmetric_sampler() >> modes.NumberResolvingMeasurement(1)
    assert loop.unroll_certificate(1e-6) == 3
    assert sampler(.25).unroll_certificate(1e-2) == 13


def test_unroll_certificate_reports_both_resource_errors():
    """The best depth is returned even when its certified tolerance misses
    the request; the warning reports both contributions and their sum."""
    with pytest.warns(UserWarning) as caught:
        assert sampler(loss=.9).unroll_certificate(
            .1, max_steps=2, max_truncation=100) == 2
    message = str(caught[0].message)
    assert "depth error is 0.125541" in message
    assert "truncation error 0 for a photon support of 1" in message
    assert "certified tolerance is 0.125541" in message

    assert sampler(loss=.9).unroll_certificate(
        .001, max_steps=3, max_truncation=1) == 3
    with pytest.warns(UserWarning) as caught:
        assert sampler(loss=.9).unroll_certificate(
            .0005, max_steps=3, max_truncation=1) == 3
    message = str(caught[0].message)
    assert "truncation error 0.000130757 for a photon support of 2" \
        in message
    assert "certified tolerance is 0.00057104" in message


def test_unroll_certificate_returns_best_depth_without_cutoff():
    """A finite depth budget returns what it evaluated even when Gamma
    misses the request; the warning states the tolerance actually proved."""
    with pytest.warns(UserWarning) as caught:
        assert sampler(loss=.9).unroll_certificate(
            1e-4, max_steps=2) == 2
    message = str(caught[0].message)
    assert "not certified within max_steps=2" in message
    assert "certified tolerance is 0.125541" in message


def test_unroll_certificate_compares_errors_before_clipping():
    """Every early burn-in of a lossless loop has an error past the trace
    distance's maximum of two, so the best depth is chosen before that
    clip: otherwise the first step ties with the deepest one and wins."""
    step = modes.Create(1) @ qmode >> modes.BS
    loop = step.feedback(mem=qmode, state=modes.Create(0))
    with pytest.warns(UserWarning, match="best burn-in k=4"):
        assert loop.unroll_certificate(1e-2, max_steps=5) == 5


def test_unroll_certificate_stops_when_the_truncation_alone_misses():
    """Once the truncation error passes `tol` no depth can recover, so the
    search stops rather than running to `max_steps`."""
    with pytest.warns(UserWarning, match="max_truncation=0"):
        assert sampler(.25).unroll_certificate(
            1e-6, max_truncation=0) == 2


@pytest.mark.parametrize("max_steps", [1, True, 1.5])
def test_unroll_certificate_validates_max_steps(max_steps):
    with pytest.raises(ValueError, match="max_steps"):
        sampler(.25).unroll_certificate(max_steps=max_steps)


@pytest.mark.parametrize("max_truncation", [-1, 1.5, True])
def test_unroll_certificate_validates_max_truncation(max_truncation):
    """Zero is a valid cutoff on the photons in the loop, unlike a bond
    dimension; anything that is not a natural number is not."""
    with pytest.raises(ValueError, match="max_truncation"):
        sampler(.25).unroll_certificate(max_truncation=max_truncation)


def test_loss_in_the_diagram_shortens_the_certificate():
    """A loss channel in the loop enters the one-step matrix through
    `dilate`, so the same call certifies a shorter depth — no loss
    parameter anywhere."""
    lossless = sampler(.25).unroll_certificate(1e-2)
    lossy = sampler(.25, loss=.5).unroll_certificate(1e-2)
    assert lossy < lossless == 13

    dilation = lossy_delay(.5).arg.dilate().to_path()
    isometry = np.asarray(dilation.array, dtype=complex)
    assert np.allclose(
        isometry @ isometry.conjugate().T, np.eye(len(isometry)))


def test_certificate_refuses_what_it_cannot_certify():
    """Each obstruction is pinned down and named: qubit memories, nested
    loops and undamped loop blocks raise `ValueError` with the reason,
    the same message `fix` warns with before falling back on
    `power_fix`."""
    with pytest.raises(ValueError, match="optical modes"):
        source().unroll_certificate()
    with pytest.raises(ValueError, match="rho"):
        Diagram.id(qmode).feedback(
            state=modes.Create(0)).unroll_certificate()
    inner = Diagram.swap(qmode, qmode).feedback(state=modes.Create(0))
    outer = ((modes.Create(1) >> inner) @ qmode).feedback(
        mem=qmode, state=modes.Create(0))
    assert outer.certificate_obstruction() \
        == "the loop contains a nested feedback loop"


@pytest.mark.parametrize(("step", "obstruction"), [
    (modes.Create(1) @ qmode >> qmode @ channel.CQMap(
        "cq", core.Id(core.mode ** 2), qmode, qmode), "has no Kraus map"),
    (modes.Create(1) @ qmode >> qmode @ channel.Channel(
        "Z", zw.ZBox(1, 1, [1, 2])), "has no path matrix"),
    (modes.Create(1, 1) @ qmode >> modes.Select(1) @ qmode ** 2,
     "does not split"),
    (modes.Create(1) @ qmode >> modes.Gate(
        np.array([[1, 1], [0, 1]]), 2, 2, "U"), "not an isometry"),
])
def test_certificate_names_the_box_it_cannot_read(step, obstruction):
    """The bound reads the loop's optical matrix: a box with no Kraus map
    or path matrix, a postselection or a non-isometry each obstruct it."""
    loop = step.feedback(mem=qmode, state=modes.Create(0))
    assert obstruction in loop.certificate_obstruction()


def test_fix_compresses_with_a_given_optimiser(monkeypatch):
    """A compressed optimiser given to `fix` compresses to `max_chi`."""
    calls = record_contractions(monkeypatch)
    optimize = HyperCompressedOptimizer()
    lossy_delay().fix(tol=1e-2, max_chi=4, optimize=optimize)
    assert [(params["optimize"], params["max_bond"]) for params in calls] \
        == [(optimize, 4)]


def test_fix_supports_numpy_tensor_functor():
    result = lossy_delay().fix(tol=1e-2, contractor=NumPy())
    assert np.allclose(result.density_matrix, [[.5, 0], [0, .5]])


def test_fix_supports_exact_quimb():
    result = lossy_delay().fix(
        tol=1e-2, max_chi=None, contractor=Quimb())
    assert np.allclose(result.density_matrix, [[.5, 0], [0, .5]])


def test_photonic_delay_line():
    """A delay line fed one photon per step stabilises on a single photon."""
    density_matrix = delay().eigen_fix().density_matrix
    assert np.allclose(density_matrix, [[0, 0], [0, 1]], atol=1e-6)


def test_eigen_solves_a_lossy_loop():
    """Half the memory lost per round trip halves the delay line's photon:
    it stores a fresh photon each tick, which survives with probability a
    half, so the stationary memory is an even mixture of zero and one.
    The loss is a channel in the diagram, not a solver input."""
    assert np.allclose(
        lossy_delay(.5).eigen_fix().density_matrix,
        np.diag([.5, .5]), atol=1e-6)


def test_eigen_finds_its_own_cutoff():
    """Regression for the bug reported on PR #15: the cutoff search checked
    causality of the raw, unprojected transfer map, which is causal at every
    dimension whenever the step creates photons, so it always returned two
    and `eigen_fix` failed with no explicit `chi`. The search now measures
    the projected operator, and starts from the photon budget rather than
    from two."""
    loop = sampler()
    step = loop.one_step()
    transfer = step >> Discard(loop.cod) @ Diagram.id(
        step.cod[len(loop.cod):])
    assert transfer.truncation_dimensions() == [3, 3]
    density_matrix = loop.eigen_fix().density_matrix
    assert density_matrix.shape[0] > 3
    assert np.isclose(np.trace(density_matrix), 1)


def test_eigen_boson_sampler_truncates_memory_output():
    """Fresh photons can increase the untruncated output dimension."""
    reflectivity = .01
    unitary = np.array([
        [np.sqrt(reflectivity), np.sqrt(1 - reflectivity)],
        [np.sqrt(1 - reflectivity), -np.sqrt(reflectivity)],
    ])
    loop = (
        modes.Create(1) @ qmode
        >> modes.Gate(unitary, 2, 2, "U")
    ).feedback(mem=qmode, state=modes.Create(0))
    density_matrix = loop.eigen_fix(max_truncation=5).density_matrix
    assert density_matrix.shape[0] > 2
    assert np.isclose(np.trace(density_matrix), 1)


def test_normalisation_is_the_trace_of_a_state():
    assert np.isclose(qubits.Ket(0).normalisation(), 1)
    assert np.isclose((Scalar(.5) @ qubits.Ket(0)).normalisation(), .25)
    with pytest.raises(ValueError, match="provide a state over it"):
        Diagram.id(qubit).normalisation()
    assert np.isclose(
        (qubits.Ket(0) >> Diagram.id(qubit)).normalisation(), 1)


def test_truncation_dimensions_are_the_photon_budget():
    """A photon only reaches the wires downstream of where it enters, so the
    budget differs per wire even when every wire is beam-split."""
    chain = modes.Create(1) @ modes.Create(0) >> modes.BS
    for _ in range(3):
        tail = modes.Id(1) @ modes.Create(1) >> modes.BS
        chain = chain >> modes.Id(len(chain.cod) - 1) @ tail
    assert chain.truncation_dimensions() == [2, 2, 3, 3, 4, 4, 5, 5, 5, 5]
    assert qubits.Z(1, 2).truncation_dimensions() == [2, 2, 2, 2]


def test_fix_of_a_loop_that_does_not_start_in_the_vacuum():
    step = modes.Create(0) @ qmode >> modes.BS
    loop = step.feedback(mem=qmode, state=modes.Create(3))
    assert "vacuum" in loop.certificate_obstruction()
    with pytest.raises(ValueError, match="vacuum"):
        loop.unroll_certificate(1e-6)
    with pytest.warns(UserWarning, match="vacuum"):
        fixed = np.real(np.diag(
            loop.fix(tol=1e-6, max_chi=None).density_matrix))
    stationary = np.real(np.diag(loop.eigen_fix().density_matrix))
    size = min(len(fixed), len(stationary))
    assert np.allclose(fixed[:size], stationary[:size], atol=1e-4)
