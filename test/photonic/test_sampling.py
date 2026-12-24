from collections import Counter
from itertools import permutations
from math import comb, factorial, prod

import numpy as np
import pytest
from scipy.stats import unitary_group

from discopy.photonic.sampling import (
    Interferometer, FockState, Sweep, Unravelling, Fock, Coherent, Thermal,
    Source, levels, sector, position, givens, interfere, Kernel, twomode,
    binomials, rank, twomodes, turn)

try:
    import jax
except ImportError:  # pragma: no cover
    jax = None

requires_jax = pytest.mark.skipif(jax is None, reason="JAX is not installed")


@pytest.fixture(autouse=True, scope="module")
def double_precision():
    """ JAX in double precision for the tests of this module only: the rest
    of the suite shares the process and expects JAX's single precision. """
    if jax is None:  # pragma: no cover
        yield
        return
    previous = jax.config.read("jax_enable_x64")
    jax.config.update("jax_enable_x64", True)
    yield
    jax.config.update("jax_enable_x64", previous)


def permanent(matrix):
    size = len(matrix)
    return sum(prod(matrix[i, sigma[i]] for i in range(size))
               for sigma in permutations(range(size)))


def unrolled(network, ticks):
    """
    The unitary of the interferometer unrolled over `ticks` ticks, on the
    loop, then the external modes of each tick, then the environment of
    the loop at each tick.
    """
    loop, external = network.loop, len(network.inputs)
    size = loop + ticks * (external + loop)
    total = np.eye(size, dtype=complex)
    gamma = network.transmissivity
    for time in range(ticks):
        fresh = loop + time * external
        environment = loop + ticks * external + time * loop
        step = np.eye(size, dtype=complex)
        modes = list(range(loop)) + list(range(fresh, fresh + external))
        step[np.ix_(modes, modes)] = network.unitary
        loss = np.eye(size, dtype=complex)
        for mode in range(loop):
            pair = [mode, environment + mode]
            loss[np.ix_(pair, pair)] = [
                [np.sqrt(gamma), -np.sqrt(1 - gamma)],
                [np.sqrt(1 - gamma), np.sqrt(gamma)]]
        total = loss @ step @ total
    return total


def brute_force(network, ticks):
    """
    The joint distribution of the detected patterns from the permanents of
    the unrolled interferometer, with perfect detectors.
    """
    loop, external = network.loop, len(network.inputs)
    matrix = unrolled(network, ticks)
    size = len(matrix)
    inputs = [mode for time in range(ticks) for k, q in enumerate(
        network.inputs) for mode in [loop + time * external + k] * q]
    photons = len(inputs)
    result = {}
    for output in sector(size, photons):
        rows = [mode for mode, n in enumerate(output) for _ in range(n)]
        amplitude = permanent(matrix[np.ix_(rows, inputs)]) / np.sqrt(
            prod(factorial(n) for n in output)
            * prod(factorial(q) for q in network.inputs) ** ticks)
        history = tuple(
            tuple(int(n) for n in output[
                loop + time * external: loop + (time + 1) * external])
            for time in range(ticks))
        result[history] = result.get(history, 0) + abs(amplitude) ** 2
    return result


def assert_close(left, right):
    for key in set(left) | set(right):
        assert np.isclose(left.get(key, 0), right.get(key, 0), atol=1e-10), key


@pytest.mark.parametrize("loop, inputs, transmissivity, ticks", [
    (1, (1, ), 1., 3),
    (1, (2, ), .7, 2),
    (2, (1, ), 1., 3),
    (2, (1, 0), .6, 2),
    (1, (1, 1), .8, 2),
    (1, (1, 0, 0), .9, 2),
    (2, (0, 1, 1), 1., 2),
])
def test_distribution_matches_permanents(loop, inputs, transmissivity, ticks):
    unitary = unitary_group.rvs(loop + len(inputs), random_state=loop + ticks)
    network = Interferometer(unitary, loop, inputs, transmissivity)
    assert_close(network.distribution(ticks), brute_force(network, ticks))


def test_distribution_is_normalised_with_inefficient_detectors():
    unitary = unitary_group.rvs(3, random_state=4)
    network = Interferometer(unitary, 2, (1, ), .9, efficiency=.5)
    distribution = network.distribution(2, burn_in=1)
    assert np.isclose(sum(distribution.values()), 1)
    perfect = Interferometer(unitary, 2, (1, ), .9).distribution(2, burn_in=1)
    assert distribution[((0, ), (0, ))] > perfect.get(((0, ), (0, )), 0)


def test_sampling_frequencies():
    unitary = unitary_group.rvs(3, random_state=7)
    network = Interferometer(unitary, 2, (1, ), .8)
    exact = network.distribution(1, burn_in=3)
    samples = [tuple(network.sample(1, burn_in=3, seed=seed))
               for seed in range(2000)]
    for history, weight in exact.items():
        assert abs(samples.count(history) / len(samples) - weight) < .04


def test_trajectory_photon_numbers():
    unitary = unitary_group.rvs(4, random_state=2)
    network = Interferometer(unitary, 3, (1, ))
    patterns, photons = network.trajectory(20, seed=1)
    injected = np.arange(20)
    detected = np.cumsum([0] + [sum(p) for p in patterns[:-1]])
    assert photons == list(injected - detected)


@pytest.mark.slow
def test_occupation_matches_mean_loop_photons():
    unitary = unitary_group.rvs(3, random_state=5)
    network = Interferometer(unitary, 2, (1, ), .7)
    depth = network.burn_in(1e-6)
    means = []
    for seed in range(600):
        _, photons = network.trajectory(depth + 1, seed=seed)
        means.append(photons[-1])
    assert abs(np.mean(means) - network.occupation()) < .1


def test_lossless_occupation_is_universal():
    for seed in range(3):
        unitary = unitary_group.rvs(6, random_state=seed)
        assert np.isclose(Interferometer(unitary, 4, (1, 1)).occupation(), 4)


def test_burn_in_bounds_the_distance_to_stationarity():
    network = Interferometer([[.6, .8], [.8, -.6]], 1, (1, ), .5)
    depth = network.burn_in(.1)
    assert depth == 4
    late = network.distribution(1, burn_in=depth + 4)
    early = network.distribution(1, burn_in=depth)
    distance = sum(abs(late.get(k, 0) - early.get(k, 0))
                   for k in set(late) | set(early)) / 2
    assert distance <= .1


def test_interfere_matches_permanents():
    unitary = unitary_group.rvs(4, random_state=9)
    occupations = sector(4, 3)
    for column, inputs in enumerate(occupations):
        vector = np.zeros(len(occupations))
        vector[column] = 1
        output = interfere(unitary, vector, 3)
        columns = [m for m, n in enumerate(inputs) for _ in range(n)]
        for row, outputs in enumerate(occupations):
            rows = [m for m, n in enumerate(outputs) for _ in range(n)]
            expected = permanent(unitary[np.ix_(rows, columns)]) / np.sqrt(
                prod(factorial(n) for n in outputs)
                * prod(factorial(n) for n in inputs))
            assert np.isclose(output[row], expected)


def test_givens_and_index():
    unitary = unitary_group.rvs(5, random_state=8)
    phases, rotations = givens(unitary)
    product = np.eye(5, dtype=complex)
    for mode, matrix in rotations:
        step = np.eye(5, dtype=complex)
        step[mode:mode + 2, mode:mode + 2] = matrix
        product = product @ step
    assert np.allclose(product @ np.diag(phases), unitary)
    assert sector(3, 0).tolist() == [[0, 0, 0]]
    assert position(sector(3, 4), 4).tolist() == list(range(len(sector(3, 4))))


@pytest.mark.parametrize("loop, inputs", [
    (2, (1, 0, 2)), (3, (0, 0, 1, 0)), (1, (2, 1)), (2, (0, 0))])
def test_detections_match_the_dense_interferometer(loop, inputs):
    modes = loop + len(inputs)
    unitary = unitary_group.rvs(modes, random_state=modes)
    network = Interferometer(unitary, loop, inputs)
    rng = np.random.default_rng(3)
    occupations = sector(loop, 2)
    state = FockState(occupations, rng.normal(size=len(occupations))
                      + 1j * rng.normal(size=len(occupations))).normalised()
    photons = 2 + sum(inputs)
    vector = np.zeros(len(sector(modes, photons)), dtype=complex)
    vector[position(np.hstack([occupations, np.tile(
        inputs, (len(occupations), 1))]), photons)] = state.amplitudes
    output, rows = interfere(unitary, vector, photons), sector(modes, photons)
    detected = list(network.detections(state))
    assert np.isclose(sum(weight for _, weight, _ in detected), 1)
    for pattern, weight, after in detected:
        mask = (rows[:, loop:] == pattern).all(axis=1)
        assert np.isclose(weight, np.sum(np.abs(output[mask]) ** 2))
        expected = FockState(rows[mask][:, :loop], output[mask]).normalised()
        assert np.allclose(np.abs(np.vdot(
            expected.amplitudes, after.amplitudes[position(
                expected.occupations, after.photons)])), 1)


def test_sweep_holds_the_loop_and_the_occupied_inputs():
    unitary = unitary_group.rvs(12, random_state=0)
    network = Interferometer(unitary, 3, (1, 0, 2, 0, 0, 0, 1, 0, 0))
    sweep = network.sweep()
    assert sweep is network.sweep() and sweep.columns == (0, 1, 2, 3, 5, 9)
    widths = sweep.widths()
    assert max(width + grows for width, grows in zip(widths, sweep.grows)) \
        == 3 + 3 + 1
    assert widths[-1] == 3
    assert Sweep.from_unitary(np.eye(2), 1, (0, )).widths() == [1, 1]


def test_equality_ignores_the_sign_of_zero():
    unitary = np.array([[1, -0j], [0j, 1]])
    assert eval(repr(Interferometer(unitary, 1, (1, )))) \
        == Interferometer(unitary, 1, (1, ))


def test_loop_state():
    state = FockState([[1, 0], [0, 1]], [3, 4])
    assert state.photons == 1
    assert np.allclose(state.normalised().amplitudes, [.6, .8])
    assert eval(repr(state)) == state


def test_errors():
    with pytest.raises(ValueError):
        Interferometer(np.eye(3), loop=1, inputs=(1, ))
    with pytest.raises(ValueError):
        Interferometer([[1, 1], [0, 1]], loop=1, inputs=(1, ))
    with pytest.raises(ValueError):
        Interferometer(np.eye(2), loop=1, inputs=(1, )).burn_in(
            1e-3, max_depth=5)
    for probability in ("transmissivity", "efficiency",
                        "indistinguishability"):
        for value in (-.1, 1.5):
            with pytest.raises(ValueError):
                Interferometer(np.eye(2), loop=1, inputs=(1, ),
                               **{probability: value})


@pytest.mark.parametrize("photons", [25, 30, 60, 200])
def test_twomode_is_unitary_beyond_twenty_photons(photons):
    matrix = unitary_group.rvs(2, random_state=0)
    block = twomode(matrix, photons)
    assert np.allclose(block.conj().T @ block, np.eye(photons + 1),
                       rtol=0, atol=1e-12)


@pytest.mark.parametrize("photons", [30, 100])
def test_twomode_is_a_representation(photons):
    first, second = unitary_group.rvs(2, size=2, random_state=1)
    assert np.allclose(twomode(first @ second, photons),
                       twomode(first, photons) @ twomode(second, photons),
                       rtol=0, atol=1e-12)


@pytest.mark.parametrize("matrix", [
    np.eye(2), -np.eye(2), np.diag([1j, -1]), [[0, 1j], [1, 0]],
    np.array([[1, 1], [1, -1]]) / np.sqrt(2)])
def test_twomode_expands_the_products(matrix):
    matrix = np.asarray(matrix, dtype=complex)
    photons = 4
    for k in range(photons + 1):
        expansion = np.convolve(
            [comb(k, a) * matrix[1, 0] ** (k - a) * matrix[0, 0] ** a
             for a in range(k + 1)],
            [comb(photons - k, b) * matrix[1, 1] ** (photons - k - b)
             * matrix[0, 1] ** b for b in range(photons - k + 1)])
        norms = np.sqrt([factorial(m) * factorial(photons - m)
                         for m in range(photons + 1)])
        assert np.allclose(twomode(matrix, photons)[:, k],
                           expansion * norms / norms[k])


def columns(unitary, loop, transmissivity, depth=100):
    """
    The probabilities q_c that a photon injected into the one external input
    is detected in the one external output a delay c later.
    """
    blocks = unitary[:loop, :loop], unitary[loop:, :loop]
    amplitudes, vector = [unitary[loop, loop]], unitary[:loop, loop]
    for _ in range(depth):
        vector = np.sqrt(transmissivity) * vector
        amplitudes.append(blocks[1][0] @ vector)
        vector = blocks[0] @ vector
    return np.abs(amplitudes) ** 2


def coefficient(series, order):
    """ The coefficient of x^order in the product of the power series. """
    result = np.eye(order + 1)[0]
    for coefficients in series:
        result = np.convolve(result, coefficients)[:order + 1]
    return result[order]


def bunching(source, overlap, q, order):
    """ The stationary factorial moments of bunching-rate.md. """
    if source is Thermal:
        return factorial(order) * q.sum() ** order
    if source is Coherent:
        return factorial(order) ** 2 * coefficient(
            [[x ** k / factorial(k) ** 2 for k in range(order + 1)]
             for x in q], order)
    gain = sum(comb(order, j) * overlap ** j * (1 - overlap) ** (order - j)
               * factorial(j) for j in range(order + 1))
    return factorial(order) * gain * coefficient([[1, x] for x in q], order)


@pytest.mark.parametrize("source, overlap", [
    (Fock, 1.), (Fock, .5), (Fock, 0.), (Coherent, 1.), (Thermal, 1.)])
def test_stationary_factorial_moments(source, overlap):
    unitary, transmissivity = unitary_group.rvs(2, random_state=1), .6
    network = Interferometer(
        unitary, loop=1, transmissivity=transmissivity,
        indistinguishability=overlap,
        source=Fock((1, )) if source is Fock else source((1., )))
    burn_in, runs = network.burn_in(1e-3), 100
    counts = np.array([[pattern[0] for pattern in network.sample(
        50, burn_in, seed)] for seed in range(runs)])
    q = columns(unitary, 1, transmissivity)
    for order in (1, 2):
        falling = prod(counts - k for k in range(order)).mean(axis=1)
        error = falling.std() / np.sqrt(runs)
        assert abs(falling.mean() - bunching(source, overlap, q, order)) \
            < 4 * error


def test_sources():
    thermal = Interferometer(np.eye(2)[::-1], loop=1, source=Thermal((1., )))
    assert eval(repr(thermal)) == thermal
    assert thermal.burn_in(1e-3) > 0 and thermal.occupation() == 1.
    assert Fock((1, )).pad(2) == Fock((1, 0, 0))
    assert Coherent((1., )).pad(1) == Coherent((1., 0.))
    assert Coherent((1., )) != Thermal((1., ))
    with pytest.raises(ValueError):
        Interferometer(np.eye(2), loop=1)
    with pytest.raises(ValueError):
        Interferometer(np.eye(2), loop=1, inputs=(1, ), source=Fock((1, )))
    with pytest.raises(NotImplementedError):
        thermal.inputs
    with pytest.raises(NotImplementedError):
        thermal.distribution(1)
    with pytest.raises(NotImplementedError):
        Source((1., )).draw(None)
    with pytest.raises(NotImplementedError):
        Kernel(thermal, cap=2)
    for photons in ((-1, ), (1.5, )):
        with pytest.raises(ValueError):
            Fock(photons)


def test_sources_on_diagrams():
    from discopy.photonic.channel import Diagram, Encode, qmode, mode
    from discopy.photonic.modes import (
        Create, NumberResolvingMeasurement, PhotonLoss, BS)
    fibre = Diagram.swap(qmode, qmode).feedback(state=Create(0))
    network, _ = fibre.sampler(source=Coherent((2., )))
    assert network.source == Coherent((2., ))
    with pytest.raises(ValueError):
        fibre.sample()
    with pytest.raises(ValueError):
        fibre.sample(source=Coherent((1., 1.)))
    with pytest.raises(ValueError):
        (Create(1) @ qmode >> Diagram.swap(qmode, qmode)).feedback(
            state=Create(0)).sample(source=Fock((1, )))
    lossy = (Create(1) @ qmode @ qmode >> BS @ qmode >> qmode @ BS
             >> qmode @ qmode @ PhotonLoss(.5)).feedback(state=Create(0))
    network, _ = lossy.sampler(source=Thermal((1., )), burn_in=0)
    assert network.source == Thermal((1., )) @ Fock((1, 0))
    assert eval(repr(network.source)) == network.source
    unravelling = Unravelling(lossy, cap=6, source=Fock((1, )))
    assert "source=Fock((1,))" in repr(unravelling)
    exact = Interferometer.from_diagram(lossy, source=Fock((1, ))) \
        .distribution(1, burn_in=3)
    counts = Counter(tuple(unravelling.sample(1, 3, seed))
                     for seed in range(1000))
    assert sum(abs(counts[key] / 1000 - exact.get(key, 0))
               for key in set(counts) | set(exact)) / 2 < .05
    with pytest.raises(ValueError):
        Unravelling(fibre, cap=1, source=Fock((2, ))).sample(1)
    recycle = (Create(1) @ qmode >> NumberResolvingMeasurement(1) @ qmode
               ).feedback(mem=qmode, state=Create(0))
    assert len(recycle.sample(burn_in=0)) == 1
    encoded = (Encode(mode) @ qmode >> Diagram.swap(qmode, qmode)
               ).feedback(mem=qmode, state=Create(0))
    assert encoded.sample(ticks=2, burn_in=0, seed=0,
                          source=Fock((1, ))) == [(0, ), (1, )]


def lossy_diagram():
    from discopy.photonic.channel import qmode, Discard
    from discopy.photonic.modes import Create, MZI, PhotonLoss
    step = (Create(1) @ Create(1) @ qmode
            >> MZI(0.3, 0.2) @ qmode >> qmode @ MZI(0.15, 0.7)
            >> qmode @ Discard(qmode) @ PhotonLoss(0.7))
    return step.feedback(mem=qmode, state=Create(0))


@pytest.mark.parametrize("unrollings", [1, 2])
def test_from_diagram_matches_the_unrolled_diagram(unrollings):
    from discopy.photonic.modes import NumberResolvingMeasurement
    diagram = lossy_diagram()
    network = Interferometer.from_diagram(diagram)
    assert (network.loop, network.inputs, network.visible) \
        == (1, (1, 1, 0), (0, ))
    exact = (diagram.unroll(unrollings) >> NumberResolvingMeasurement(
        unrollings + 1)).eval().prob_dist()
    assert_close(
        network.distribution(unrollings + 1),
        {tuple((n, ) for n in key): value for key, value in exact.items()})


def test_partially_distinguishable_photons():
    from collections import Counter
    from discopy.photonic.channel import qmode, Discard
    from discopy.photonic.modes import Create, MZI, NumberResolvingMeasurement
    p, mzi = .5, MZI(.2, .3)

    def internal(photon):
        state = np.zeros(3)
        state[0], state[photon] = np.sqrt(p), np.sqrt(1 - p)
        return state

    unrolled = (
        Create(1, internal_states=(internal(1), )) @ Create(0) >> mzi
        >> qmode @ Create(1, internal_states=(internal(2), )) @ qmode
        >> qmode @ mzi >> qmode @ qmode @ Discard(qmode)
        >> NumberResolvingMeasurement(2))
    exact = unrolled.inflate(3).eval().prob_dist()
    diagram = (Create(1) @ qmode >> mzi).feedback(
        mem=qmode, state=Create(0))
    network = Interferometer.from_diagram(diagram, indistinguishability=p)
    counts = Counter(tuple(n for (n, ) in network.sample(2, seed=seed))
                     for seed in range(4000))
    for key, value in exact.items():
        assert abs(counts[key] / 4000 - value) < .03


def test_distinguishable_photons_walk_alone():
    unitary = unitary_group.rvs(3, random_state=6)
    network = Interferometer(unitary, 2, (1, ), indistinguishability=0.)
    patterns, photons = network.trajectory(30, seed=2)
    assert photons == list(
        np.arange(30) - np.cumsum([0] + [sum(p) for p in patterns[:-1]]))
    assert network.burn_in(1e-2) >= Interferometer(unitary, 2, (1, )).burn_in(
        1e-2)
    with pytest.raises(NotImplementedError):
        network.distribution(1)


def test_sample_and_its_errors():
    from discopy.photonic.channel import Diagram, qmode
    from discopy.photonic.modes import Create, NumberResolvingMeasurement
    assert len(lossy_diagram().sample(ticks=3, tol=1e-2, seed=0)) == 3
    with pytest.raises(ValueError):
        Interferometer.from_diagram(Diagram.swap(qmode, qmode).feedback(
            state=Create(0)))
    with pytest.raises(NotImplementedError):
        Interferometer.from_diagram((
            Create(1) @ qmode >> NumberResolvingMeasurement(1) @ qmode
        ).feedback(mem=qmode, state=Create(0)))
    with pytest.raises(NotImplementedError):
        Interferometer.from_diagram((Create(1) @ qmode >> Diagram.swap(
            qmode, qmode)).feedback(state=Create(1)))


def test_complete_refuses_a_non_isometry():
    from discopy.photonic.sampling import complete
    with pytest.raises(ValueError):
        complete(np.array([[1.], [1.]]))


def exact(diagram, ticks):
    """
    The exact distribution of the outputs of `ticks` ticks of a closed
    diagram, every quantum output measured, from its unrolling.
    """
    from discopy.photonic.channel import Diagram, Measure
    measured = diagram.unroll(ticks - 1)
    for i, ob in enumerate(measured.cod.inside):
        if ob.name in ("qmode", "qubit"):
            measured = measured >> Diagram.id(measured.cod[:i]) @ Measure(
                measured.cod[i:i + 1]) @ Diagram.id(measured.cod[i + 1:])
    if levels(measured):
        measured = measured.inflate(levels(measured))
    width = len(diagram.cod)
    return {tuple(tuple(key[i * width:(i + 1) * width])
                  for i in range(ticks)): value
            for key, value in measured.eval().prob_dist().items()
            if value > 1e-12}


def feedforward():
    from discopy.photonic.channel import qmode, mode, bit
    from discopy.photonic.modes import Create, MZI, Phase, PhotonLoss
    from discopy.photonic.modes import NumberResolvingMeasurement
    from discopy.photonic import classical
    parity = classical.ClassicalFunction(lambda x: [x[0] % 2], mode, bit)
    step = (Create(1) @ qmode @ qmode >> MZI(.3, .2) @ qmode
            >> NumberResolvingMeasurement(1) @ qmode @ qmode
            >> parity @ qmode @ qmode >> classical.CopyBit(2) @ qmode @ qmode
            >> bit @ classical.BitControlledGate(Phase(.3)) @ qmode
            >> bit @ MZI(.1, .4) >> bit @ qmode @ PhotonLoss(.8))
    return step.feedback(mem=qmode @ qmode, state=Create(0) @ Create(1))


def qubit_loop():
    from discopy.photonic.channel import qubit, bit, Diagram
    from discopy.photonic import classical, qubits
    cnot = qubits.Z(1, 2) @ qubit \
        >> qubit @ qubits.X(2, 1) @ qubits.Scalar(2 ** .5)
    step = (qubit @ qubits.Ket(0) >> qubits.X(1, 1, .15) @ qubit >> cnot
            >> qubit @ qubits.Measure(1) >> Diagram.swap(qubit, bit)
            >> classical.CopyBit(2) @ qubit >> bit @ classical.CtrlZ
            >> bit @ qubits.H())
    return step.feedback(mem=qubit, state=qubits.Ket(0))


def adder():
    from discopy.photonic.channel import qmode
    from discopy.photonic.modes import Create, BS, NumberResolvingMeasurement
    from discopy.photonic import classical
    step = (Create(1) @ Create(1) @ qmode >> qmode @ BS >> BS @ qmode
            >> NumberResolvingMeasurement(2) @ qmode
            >> classical.Add(2) @ qmode)
    return step.feedback(mem=qmode, state=Create(0))


def internal_states():
    from discopy.photonic.channel import qmode
    from discopy.photonic.modes import Create, MZI, PhotonLoss
    step = Create(1, internal_states=([.3 ** .5, .7 ** .5], )) @ qmode \
        >> MZI(.2, .3) >> qmode @ PhotonLoss(.6)
    return step.feedback(
        mem=qmode, state=Create(1, internal_states=([1, 0], )))


def kerr():
    from discopy.photonic.core import zw
    from discopy.photonic.channel import Channel, qmode
    from discopy.photonic.modes import Create, BS
    nonlinear = Channel(
        "Kerr", zw.ZBox(1, 1, lambda n: 1j ** (n * n)), qmode, qmode)
    step = Create(1) @ qmode >> BS >> qmode @ nonlinear >> BS
    return step.feedback(mem=qmode, state=Create(1))


def coalesced():
    from discopy.photonic.channel import Diagram, qmode, mode
    from discopy.photonic.modes import (
        Create, BS, MZI, NumberResolvingMeasurement)
    step = (Create(1) @ qmode @ Create(1) >> BS @ qmode
            >> NumberResolvingMeasurement(1) @ qmode @ qmode
            >> mode @ Diagram.swap(qmode, qmode) >> mode @ MZI(.2, .3)
            >> Diagram.swap(mode, qmode) @ qmode)
    return step.feedback(mem=qmode, state=Create(0))


def test_swaps_and_their_wires_are_one_permutation():
    from discopy.photonic.channel import Permutation
    assert [list(box.perm) for box in coalesced().one_step().boxes
            if isinstance(box, Permutation)] == [[0, 2, 1], [1, 0, 2]]


@pytest.mark.slow
@pytest.mark.parametrize("diagram, ticks", [
    (feedforward, 2), (qubit_loop, 3), (adder, 2), (internal_states, 2),
    (kerr, 2), (lossy_diagram, 2), (coalesced, 2)])
def test_unravelling_matches_the_unrolled_diagram(diagram, ticks):
    from collections import Counter
    diagram = diagram()
    unravelling = Unravelling(diagram)
    counts = Counter(tuple(unravelling.sample(ticks, seed=seed))
                     for seed in range(1000))
    for history, probability in exact(diagram, ticks).items():
        assert abs(counts[history] / 1000 - probability) < .05, history


def test_unravelling_refuses_what_it_cannot_sample():
    from discopy.photonic.channel import qmode, Diagram
    from discopy.photonic.modes import Create, BS, Select
    from discopy.photonic import classical
    selected = (Create(1) @ qmode >> BS >> Select(1) @ qmode).feedback(
        mem=qmode, state=Create(0))
    with pytest.raises(NotImplementedError):
        Unravelling(selected).sample(2, seed=0)
    postselected = (qmode @ classical.Bit(1) >> qmode @ classical
                    .PostselectBit(0)).feedback(mem=qmode, state=Create(0))
    with pytest.raises(NotImplementedError):
        Unravelling(postselected).sample(1, seed=0)
    with pytest.raises(ValueError):
        Unravelling(lossy_diagram(), cap=1).sample(3, seed=0)
    with pytest.raises(ValueError):
        Unravelling((Create(2) @ qmode >> BS).feedback(
            mem=qmode, state=Create(0)), cap=1).sample(1, seed=0)
    assert repr(Unravelling(adder())).startswith("Unravelling(")
    with pytest.raises(ValueError):
        Unravelling(lossy_diagram(), cap=0)
    with pytest.raises(ValueError):
        Unravelling(Diagram.id(qmode))


def test_sample_dispatches_on_passivity():
    assert len(lossy_diagram().sample(ticks=2, seed=0)) == 2
    assert lossy_diagram().sample(ticks=2, seed=0) \
        == lossy_diagram().sample(ticks=2, seed=0, burn_in=Interferometer
                                  .from_diagram(lossy_diagram()).burn_in(
                                      1e-3))
    assert len(adder().sample(ticks=2, burn_in=1, seed=0)) == 2
    with pytest.raises(NotImplementedError):
        adder().sample(ticks=2)
    with pytest.raises(NotImplementedError):
        adder().sample(ticks=2, burn_in=1, indistinguishability=.5)
    with pytest.raises(NotImplementedError):
        Interferometer.from_diagram(internal_states())
    from discopy.photonic.channel import qmode, mode, bit
    from discopy.photonic.modes import Create, BS, Phase, NumberResolvingMeasurement
    from discopy.photonic import classical
    parity = classical.ClassicalFunction(lambda n: [n[0] % 2], mode, bit)
    controlled = Create(1, 1) >> BS \
        >> NumberResolvingMeasurement(1) @ qmode >> parity @ qmode \
        >> classical.BitControlledGate(Phase(.5))
    with pytest.raises(NotImplementedError):
        Interferometer.from_diagram(controlled)
    assert len(controlled.sample(burn_in=0, shots=3, seed=0)) == 3


@pytest.mark.parametrize("name", ["delay", "mzi", "two inputs"])
def test_stationary_distribution_matches_fix(name):
    from discopy.photonic.channel import Diagram, qmode
    from discopy.photonic.modes import (
        Create, MZI, BS, PhotonLoss, NumberResolvingMeasurement)
    step = {
        "delay": Create(1) @ qmode >> Diagram.swap(qmode, qmode)
        >> qmode @ PhotonLoss(.5),
        "mzi": Create(1) @ qmode >> MZI(.06, 0) >> qmode @ PhotonLoss(.7),
        "two inputs": Create(1, 1) @ qmode >> qmode @ BS
        >> MZI(.3, .2) @ qmode >> qmode @ qmode @ PhotonLoss(.5)}[name]
    loop = step.feedback(mem=qmode, state=Create(0))
    network = Interferometer.from_diagram(loop)
    burn_in = network.burn_in(1e-3)
    assert burn_in + 1 == loop.unroll_certificate(1e-3)
    exact = {history[0]: probability for history, probability
             in network.distribution(1, burn_in).items()}
    fixed = (loop >> NumberResolvingMeasurement(len(loop.cod))).fix(
        tol=1e-3, max_chi=None).prob_dist()
    for outcome in set(exact) | set(fixed):
        assert np.isclose(exact.get(outcome, 0), fixed.get(outcome, 0))


@requires_jax
@pytest.mark.parametrize("modes, photons", [(1, 3), (3, 2), (4, 3), (0, 0)])
def test_rank_is_the_position_in_the_sector(modes, photons):
    occupations = sector(modes, photons)
    assert rank(occupations, photons, binomials(modes, photons)).tolist() \
        == list(range(len(occupations)))


@requires_jax
def test_twomodes_and_turn_match_numpy():
    matrix = unitary_group.rvs(2, random_state=3)
    tensor = twomodes(matrix, 3)
    for total in range(4):
        assert np.allclose(tensor[total, :total + 1, :total + 1],
                           twomode(matrix, total))
    unitary = unitary_group.rvs(3, random_state=4)
    vector = np.random.default_rng(0).normal(size=len(sector(3, 3)))
    phases, rotations = givens(unitary)
    expected = vector * np.prod(phases ** sector(3, 3), axis=1)
    for mode, matrix in reversed(rotations):
        expected = turn(expected, sector(3, 3).astype(np.int32), 3, mode,
                        twomodes(matrix, 3), binomials(3, 3))
    assert np.allclose(expected, interfere(unitary, vector, 3))


@requires_jax
@pytest.mark.parametrize("loop, inputs, transmissivity, efficiency, ticks", [
    (1, (2, ), .7, 1., 2),
    (2, (1, 0), .6, 1., 2),
    (2, (0, 1, 1), 1., 1., 1),
    (2, (1, ), .9, .6, 2),
])
@pytest.mark.slow
def test_kernel_distribution_matches_numpy(
        loop, inputs, transmissivity, efficiency, ticks):
    unitary = unitary_group.rvs(loop + len(inputs), random_state=loop + ticks)
    network = Interferometer(
        unitary, loop, inputs, transmissivity, efficiency=efficiency)
    exact = network.distribution(ticks)
    kernel = network.kernel(cap=ticks * sum(inputs))
    assert_close({history: float(probability) for history, probability
                  in kernel.distribution(ticks).items()}, exact)


@pytest.mark.slow
@requires_jax
def test_kernel_gradients_match_finite_differences():
    from jax import numpy as jnp
    start = unitary_group.rvs(3, random_state=3)
    hermitian = np.array([[0, 1, .5j], [1, 0, .2], [-.5j, .2, 1]])

    def unitary(angle):
        return jax.scipy.linalg.expm(1j * angle * jnp.asarray(hermitian)) \
            @ start
    kernel = Interferometer(start, 2, (1, ), .8, efficiency=.7).kernel(cap=2)
    history = ((0, ), (1, ))

    def probability(angle, transmissivity, efficiency):
        return kernel.distribution(2, params=dict(
            kernel.parameters(), unitary=unitary(angle),
            transmissivity=transmissivity, efficiency=efficiency))[history]

    def numpy(angle, transmissivity, efficiency):
        return Interferometer(np.asarray(unitary(angle)), 2, (1, ),
                              transmissivity, efficiency=efficiency
                              ).distribution(2)[history]
    point, step = np.array([0., .8, .7]), 1e-5
    gradient = jax.grad(probability, argnums=(0, 1, 2))(*point)
    for i, value in enumerate(gradient):
        shift = step * np.eye(3)[i]
        assert np.isclose(value, (numpy(*(point + shift))
                                  - numpy(*(point - shift))) / 2 / step,
                          atol=1e-6)


@pytest.mark.slow
@requires_jax
def test_kernel_samples_partially_distinguishable_photons():
    from collections import Counter
    unitary = unitary_group.rvs(3, random_state=1)
    network = Interferometer(unitary, 1, (1, 1), .9,
                             indistinguishability=.5)
    kernel = network.kernel()
    result = kernel.trajectories(3, shots=500, seed=2)
    logp, possible = kernel.log_prob(result["outcomes"])
    assert np.allclose(logp, result["logp"].sum(axis=1)) and possible.all()
    counts = Counter(tuple(map(tuple, row.tolist()))
                     for row in kernel.sample(2, burn_in=1, shots=1000))
    reference = Counter(tuple(network.sample(2, burn_in=1, seed=seed))
                        for seed in range(1000))
    for history in set(counts) | set(reference):
        assert abs(counts[history] - reference[history]) / 1000 < .04


@pytest.mark.slow
@requires_jax
def test_kernel_of_a_diagram_and_its_errors():
    kernel = Interferometer.from_diagram(lossy_diagram()).kernel()
    assert kernel.sample(2, shots=3).shape == (3, 2, 1)
    assert isinstance(kernel, Kernel) and eval(repr(kernel)) == kernel
    with pytest.raises(ValueError):
        Interferometer([[0, 1], [1, 0]], 1, (1, )).kernel(cap=0).sample(3)
    with pytest.raises(ValueError):
        Interferometer([[0, 1], [1, 0]], 1, (1, )).kernel(
            cap=1).distribution(2)
    with pytest.raises(NotImplementedError):
        Interferometer([[0, 1], [1, 0]], 1, (1, ), indistinguishability=.5
                       ).kernel().distribution(1)


@pytest.mark.slow
@requires_jax
def test_kernel_at_the_endpoints_of_its_parameters():
    from jax import numpy as jnp
    beam = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
    kernel = Interferometer(beam, 1, (1, ), efficiency=.5).kernel(cap=1)
    for efficiency in (0., 1.):
        assert_close({history: float(probability) for history, probability
                      in kernel.distribution(1, params=dict(
                          kernel.parameters(), efficiency=efficiency)
                      ).items()}, Interferometer(
                          beam, 1, (1, ), efficiency=efficiency
                      ).distribution(1))
    swap = Interferometer([[0, 1], [1, 0]], 1, (1, ), .5,
                          indistinguishability=0.)
    kernel = swap.kernel(cap=1, private=1)
    outcomes = kernel.trajectories(4, shots=20, seed=3)["outcomes"]
    for name, impossible in [
            ("indistinguishability", outcomes["private"][:, :, 0]),
            ("transmissivity", ~outcomes["survive"][:, :, -1])]:
        _, possible = kernel.log_prob(
            outcomes, dict(kernel.parameters(), **{name: jnp.asarray(1.)}))
        assert np.array_equal(possible, ~np.any(impossible, axis=1))
    kernel.trajectories(4, shots=2, batch_size=1)
    assert set(kernel.compiled) == {(4, None), (4, 1)}
    vacuum = Interferometer(beam, 1, (0, )).kernel(cap=1)
    assert vacuum.sample(2).tolist() == [[[0], [0]]]


@requires_jax
def test_kernel_with_given_caps_of_a_loop_with_no_stationary_state():
    stuck = Interferometer(np.eye(2), 1, (1, ))
    with pytest.raises(np.linalg.LinAlgError):
        stuck.occupation()
    assert stuck.kernel(cap=1) == Kernel(stuck, 1)
    assert stuck.kernel(cap=1).sample(2).tolist() == [[[1], [1]]]
    mixed = Interferometer(np.eye(2), 1, (1, ), indistinguishability=.5)
    assert mixed.kernel(cap=1, private=1) == Kernel(mixed, 1, 1)
    with pytest.raises(np.linalg.LinAlgError):
        mixed.kernel(cap=1)
