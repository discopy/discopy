import pytest
import cmath
import math
from discopy.photonic.core.zw import *
from discopy.photonic.modes import (
    BS as BS_,
	BBS as BBS_,
	Phase as Phase_,
	Create as Create_,
    ansatz
)
from perceval.components.unitary_components import BS as BS_p
from discopy.photonic.core.diagram import Mode, Diagram
import numpy as np
import perceval as pcvl
from perceval import catalog
from discopy.photonic.qubits import Z, Scalar, Ket
from discopy.photonic.modes import DualRail
from discopy.photonic import Channel
from discopy.photonic.perceval import from_perceval, prob as perceval_prob
import random
from perceval.backends import SLOSBackend
from perceval.simulators import Simulator
from perceval.components import Source

BS = BS_.get_kraus()
BBS = lambda theta: BBS_(theta).get_kraus()
Phase = lambda theta: Phase_(theta).get_kraus()

unitary_circuits = [
	BS >> Phase(1 / 4) @ Id(Mode(1)) >> BS.dagger(),
	BS @ Id(1) >> Id(1) @ BS,
]
non_unitary_circuits = [
	BS >> Endo(2) @ Id(Mode(1)) >> BS.dagger(),
	Create(1) @ Id(Mode(1)),
	Id(Mode(3)) >> Id(1) @ BS,
	Id(Mode(2)) @ Create(1) @ Id(Mode(2)),
	Id(Mode(1)) @ Create(1) @ Id(Mode(2)) >> Id(2) @ BBS(0.3),
	Create(2) @ Id(Mode(1)) >> BS >> Select(2) @ Id(1),
	Id(1) @ Create(1, 1) >> BS @ Id(Mode(1)) >> Id(Mode(2)) @ Select(1),
	Create(1) @ Id(Mode(2)) >> BS @ Id(Mode(1)) >> Id(Mode(1)) @ BS ,
	Id(1) @ Create(2, 2, 1) >> BBS(0.3) @ BBS(0.3) >> Id(1) @ BBS(0.3) @ Id(1)
]

@pytest.mark.parametrize("circuit", unitary_circuits + non_unitary_circuits)
@pytest.mark.parametrize("n_photons", range(1,2))
def test_perceval_probs_equivalence(circuit: Diagram, n_photons: int):
	""":meth:`Matrix.prob` and :func:`perceval.prob` compute the same quantity, so they
	agree as they are: normalising one of them hid both the renormalisation
	perceval's post-selection applies and the dilation factor that used to be
	dropped, each of which is a global factor on a row."""
	qpath_probs = circuit.to_path().prob(n_photons)
	perceval_probs = perceval_prob(circuit.to_path(), n_photons)
	assert np.isclose(qpath_probs.array, perceval_probs.array).all()


selected_circuits = [
	(Create(1, 1) >> BBS(0) >> Select(2, 0), 0.5),
	(Create(1, 1) >> BBS(0) >> Select(0, 2), 0.5),
	(Create(1, 1) >> BBS(0) >> Select(1, 1), 0),
	(Create(1, 1) >> BBS(0.3) >> Select(2, 0), None),
	(Create(2, 0) >> BBS(0) >> Select(1, 1), 0.5),
	(Create(1) >> Endo(0.5) >> Select(1), 0.25),
]


@pytest.mark.parametrize("circuit, expected", selected_circuits)
def test_perceval_probs_are_not_conditional(circuit: Diagram, expected):
	"""A selection gets the probability of what it selects, not that
	probability given that the selection happened. Perceval's own
	post-selection renormalises over the outcomes that survive it, which reads
	right exactly when they carry all of the mass or none of it -- as both
	doctests of `perceval.prob` used to, and as the Hong-Ou-Mandel
	cell below still does."""
	qpath_probs = circuit.to_path().prob()
	perceval_probs = perceval_prob(circuit.to_path())
	assert np.isclose(qpath_probs.array, perceval_probs.array).all()
	if expected is not None:
		assert np.isclose(perceval_probs.array, expected).all()


@pytest.mark.parametrize("circuit, _", selected_circuits)
@pytest.mark.parametrize("n_photons", [0])
def test_perceval_probs_as_a_tensor_of_the_open_modes(
		circuit: Diagram, _, n_photons: int):
	"""As a tensor the two branches agree on their dimensions as well as
	their entries. The codomain is the occupations of the modes a selection
	leaves open, which is what `eval` builds: it used to be the occupations of
	every mode, one per column of a matrix that had one column per *selected*
	outcome, so every selected diagram raised `IndexError` here."""
	qpath = circuit.to_path().prob(n_photons, as_tensor=True)
	perceval = perceval_prob(circuit.to_path(), n_photons, as_tensor=True)
	assert (qpath.dom, qpath.cod) == (perceval.dom, perceval.cod)
	assert np.isclose(qpath.array, perceval.array).all()


@pytest.mark.parametrize("circuit", [
	Select(2), Select(2) @ Id(2), Select(3) @ Id(1)])
def test_both_branches_reject_an_impossible_photon_count(circuit: Diagram):
	"""Two backends for one quantity agree on what is impossible too. The
	perceval branch used to enumerate a negative photon count instead, and
	how that read depended on how many modes the selections leave open:
	`occupation_numbers(-2, 2)` is empty, so a matrix with no columns;
	`occupation_numbers(-2, 1)` is `[(-2, )]`, a negative occupation; and with
	none open it reached perceval's own "Can't put -2 photons in zero modes!"
	rather than the library's error."""
	for prob in (circuit.to_path().prob, lambda n: perceval_prob(circuit.to_path(), n)):
		with pytest.raises(ValueError, match="positive number of photons"):
			prob(1)

@pytest.mark.skip(reason="Helper function for testing")
def dict_allclose(d1: dict, d2: dict, *, rel_tol=1e-05, abs_tol=1e-10) -> bool:
    all_keys = set(d1.keys()) | set(d2.keys())
    for key in all_keys:
        v1 = d1.get(key, 0.0)
        v2 = d2.get(key, 0.0)
        if not cmath.isclose(v1, v2, rel_tol=rel_tol, abs_tol=abs_tol):
            return False
    return True

@pytest.mark.skip(reason="Helper function for testing")
def check_dict_agreement(d1, d2, rtol=1e-5, atol=1e-8):
    for key in d1.keys() - d2.keys():
        assert np.isclose(d1[key], 0, rtol=rtol, atol=atol)
    for key in d2.keys() - d1.keys():
        assert np.isclose(d2[key], 0, rtol=rtol, atol=atol)
    for key in d1.keys() & d2.keys():
        assert np.isclose(d1[key], d2[key], rtol=rtol, atol=atol)

def test_perceval_ff_teleportation():
	p = pcvl.Processor("SLOS", 6)
	p.add(0, catalog["postprocessed cnot"].build_processor())
	p.add(0, pcvl.BS.H())
	p.add(2, pcvl.Detector.pnr())
	p.add(3, pcvl.Detector.pnr())
	p.add(0, pcvl.Detector.pnr())
	p.add(1, pcvl.Detector.pnr())

	ff_X = pcvl.FFCircuitProvider(2, 0, pcvl.Circuit(2))
	ff_X.add_configuration([0, 1], pcvl.PERM([1, 0]))
	p.add(2, ff_X)
	phi = pcvl.P("phi")
	ff_Z = pcvl.FFConfigurator(2, 3, pcvl.PS(phi), {"phi": 0}).add_configuration([0, 1], {"phi": np.pi})
	p.add(0, ff_Z)

	to_transmit = (0.7071067811865476+0j)*pcvl.BasicState([1, 0]) + (-0.21850801222441052+0.6724985119639574j)*pcvl.BasicState([0, 1])
	to_transmit.normalize()

	sg = pcvl.StateGenerator(pcvl.Encoding.DUAL_RAIL)
	bell_state = sg.bell_state("phi+")

	input_state = to_transmit * bell_state
	p.min_detected_photons_filter(2)

	input_state *= pcvl.BasicState([0, 0])

	p.with_input(input_state)
	res = p.probs()

	bell_state = Z(0, 2) @ Scalar(0.5**0.5)
	transmit = Ket("+") >> Z(1, 1, 0.3)

	dist = (
		transmit @ bell_state >>
		DualRail(3) >>
		from_perceval(p)
	).eval().prob_dist()

	check_dict_agreement(
    	{tuple(k): v for k, v in dict(res["results"]).items()},
    	dist
	)


def test_timedelay():
	HOM = pcvl.Processor("SLOS", 2)

	HOM.add(0, pcvl.BS())
	HOM.add(1, pcvl.TD(1))
	HOM.add(0, pcvl.BS())

	with pytest.raises(ValueError):
		from_perceval(HOM)


def test_symbolic():
	N=5

	bs = pcvl.GenericInterferometer(N,
		lambda idx: pcvl.BS(theta=pcvl.P("theta_%d" % idx)) // (0, pcvl.PS(phi=np.pi * 2 * random.random())),
		shape=pcvl.InterferometerShape.RECTANGLE,
		depth=2 * N,
		phase_shifter_fun_gen=lambda idx: pcvl.PS(phi=np.pi*2*random.random()))

	with pytest.raises(TypeError):
		from_perceval(bs)


def test_polarisation():
	p = pcvl.Processor("SLOS", 2)

	p.add(0, pcvl.HWP(0.8))

	with pytest.raises(ValueError):
		from_perceval(p)


def test_walk():
	steps = 4
	n = 2*steps

	BS_array = [[[0]*2]*(i+1) for i in range(steps)]

	i_0 = n/2
	for s in range(steps):
		if s==0:
			BS_array[s][0] = [i_0, i_0-1]
		else:
			z = 0
			for i, j in BS_array[s-1]:
				if [i+1, i] not in BS_array[s]:
					BS_array[s][z] = [i+1, i]
					z += 1
				if [j, j-1] not in BS_array[s]:
					BS_array[s][z] = [j, j-1]
					z += 1

	circuit = pcvl.Circuit(n)
	for s in range(steps):
		for bs in BS_array[s]:
			circuit.add(int(bs[1]), BS_p())

	# define input state by inserting a photon in the first mode
	mode = 3
	in_list = [0]*n
	in_list[mode] = 1
	in_state = pcvl.BasicState(in_list)

	# select a backend and define the simulator on the circuit
	simulator = Simulator(SLOSBackend())
	simulator.set_circuit(circuit)

	#Define a source and input distribution due to source noise
	source = Source(losses=0, indistinguishability=1)
	input_distribution = source.generate_distribution(expected_input=in_state)

	prob_dist = simulator.probs_svd(input_distribution)
	p_photonic = from_perceval(circuit)

	prob_dist_photonic = (
		Create_(*in_list) >>
		p_photonic
	).eval().prob_dist()

	check_dict_agreement(
    	{tuple(k): v for k, v in dict(prob_dist["results"]).items()},
    	prob_dist_photonic
	)

	# two photons input state
	in_list = [0]*n
	in_list[3], in_list[4] = 1, 1
	in_state = pcvl.BasicState(in_list)

	# select a backend and define the simulator on the circuit
	simulator = Simulator(SLOSBackend())
	simulator.set_circuit(circuit)

	# define a source and input distribution due to source noise
	source = Source(losses=0, indistinguishability=1)
	input_distribution = source.generate_distribution(expected_input=in_state)

	prob_dist = simulator.probs_svd(input_distribution)

	photonic_res = (
		Create_(*in_list) >>
		p_photonic
	).eval().prob_dist()

	check_dict_agreement(
    	{tuple(k): v for k, v in dict(prob_dist["results"]).items()},
    	photonic_res
	)

def test_cnot():
	QPU = pcvl.Processor("SLOS", 4)
	QPU.add(0, pcvl.BS.H())
	p = pcvl.catalog["postprocessed cnot"].build_processor()
	QPU.add(0, p)

	a = pcvl.Parameter("a")
	b = pcvl.Parameter("b")

	QPU.add(0, pcvl.BS.H(theta=a))
	QPU.add(2, pcvl.BS.H(theta=b))

	a.set_value(0)
	b.set_value(0)
	QPU.min_detected_photons_filter(2)
	QPU.with_input(pcvl.BasicState([1, 0, 1, 0]))
	output_distribution=QPU.probs()["results"]
	QPU_photonic = from_perceval(QPU)
	dist_photonic = (Create_(1, 0, 1, 0) >> QPU_photonic).eval().prob_dist()

	check_dict_agreement(
    	{tuple(k): v for k, v in dict(output_distribution).items()},
    	dist_photonic
	)

def test_unitaries():
	from discopy.photonic import Diagram
	from discopy.photonic.modes import Create

	def chip_mzi(w, l):
		ansatz_ = ansatz(w, l)
		symbs = list(ansatz_.free_symbols)
		s = [(i, np.random.uniform(0, 1)) for i in symbs]
		return ansatz_.subs(*s)

	ansatz_ = chip_mzi(6, 3)
	m = ansatz_.to_path().array
	c = pcvl.Matrix(m.T)
	c = pcvl.components.Unitary(U=c)
	state = pcvl.BasicState([1, 1, 1, 1, 1, 1])
	p = pcvl.Processor("SLOS", 6)
	p.add(0, c)
	p.with_input(state)
	p_res = p.probs()["results"]
	p_res = {tuple(key): val for key, val in p_res.items()}

	o_res = (Create(1, 1, 1, 1, 1, 1) >> from_perceval(p)).eval().prob_dist()

	rounded_result_photonic = {idx: np.round(val, 6) for idx, val in o_res.items()}
	non_zero_dict_photonic = {idx: val for idx, val in rounded_result_photonic.items() if val != 0}

	rounded_result_perceval = {idx: np.round(val, 6) for idx, val in p_res.items()}
	non_zero_dict_perceval = {idx: val for idx, val in rounded_result_perceval.items() if val != 0}

	assert dict_allclose(non_zero_dict_photonic, non_zero_dict_perceval, rel_tol=1e-03)


@pytest.mark.parametrize("state", [[2, 1, 0], [0, 1, 0]])
def test_threshold_detector_feeds_forward(state):
    """A threshold detector clicks once however many photons it sees, and
    its click swaps the two modes after it, as in perceval."""
    from discopy.photonic.modes import NumberResolvingMeasurement
    p = pcvl.Processor("SLOS", 3)
    p.add(0, pcvl.Detector.threshold())
    swap = pcvl.FFCircuitProvider(1, 0, pcvl.Circuit(2))
    swap.add_configuration([1], pcvl.PERM([1, 0]))
    p.add(0, swap)
    p.with_input(pcvl.BasicState(state))
    expected = {tuple(k): v for k, v in p.probs()["results"].items()}
    circuit = from_perceval(p)
    measured = circuit >> circuit.cod[:1] @ NumberResolvingMeasurement(2)
    check_dict_agreement(
        expected, (Create_(*state) >> measured).eval().prob_dist())


def test_conversion_guards():
    from discopy.photonic.modes import Id as Id_
    from discopy.photonic.perceval import (
        detector, heralds_diagram)
    with pytest.raises(ValueError, match="detector type"):
        detector(pcvl.Detector.ppnr(2), (0, ))
    with pytest.raises(ValueError, match="in_out"):
        heralds_diagram(None, 1, Id_(1), "both")


@pytest.mark.parametrize("n, offset, state", [
    (3, -1, [1, 0, 1]), (4, -1, [1, 0, 0, 1]), (4, -2, [1, 0, 0, 1]),
    (5, -3, [1, 0, 0, 0, 1]), (4, 1, [1, 0, 1, 0])])
def test_feed_forward_offset(n, offset, state):
    """A negative offset ``k`` leaves ``-k - 1`` modes between the circuit
    and the measured mode, a non-negative one leaves ``k``, as in perceval."""
    p = pcvl.Processor("SLOS", n)
    measured = 0 if offset >= 0 else n - 1
    p.add(measured, pcvl.Detector.pnr())
    swap = pcvl.FFCircuitProvider(1, offset, pcvl.Circuit(2))
    swap.add_configuration([1], pcvl.PERM([1, 0]))
    p.add(measured, swap)
    for m in range(n):
        if p.detectors[m] is None:
            p.add(m, pcvl.Detector.pnr())
    p.with_input(pcvl.BasicState(state))
    expected = {tuple(k): v for k, v in p.probs()["results"].items()}
    check_dict_agreement(expected, (
        Create_(*state) >> from_perceval(p)).eval().prob_dist())


def test_trailing_detector():
    """A detector with nothing after it, which perceval keeps in
    ``p.detectors`` only, is converted as the others are."""
    from discopy.photonic.modes import NumberResolvingMeasurement
    p = pcvl.Processor("SLOS", 2)
    p.add(0, pcvl.BS())
    p.add(0, pcvl.Detector.threshold())
    p.with_input(pcvl.BasicState([1, 1]))
    expected = {tuple(k): v for k, v in p.probs()["results"].items()}
    circuit = from_perceval(p)
    measured = circuit >> circuit.cod[:1] @ NumberResolvingMeasurement(1)
    check_dict_agreement(
        expected, (Create_(1, 1) >> measured).eval().prob_dist())


@pytest.mark.parametrize("herald, condition", [
    (0, "[1]==1"), (0, "[2]==1"), (1, "[2]==1"), (2, "[1]==1"),
    (0, "[0,2]==1")])
def test_postselection_reads_processor_modes(herald, condition):
    """A postselection names the modes of the processor, heralded ones
    included, as in perceval."""
    p = pcvl.Processor("SLOS", 3)
    p.add(0, pcvl.BS())
    p.add(1, pcvl.BS())
    p.add_herald(herald, 0)
    p.set_postselection(pcvl.PostSelect(condition))
    p.with_input(pcvl.BasicState([1, 0]))
    expected = {tuple(k): v for k, v in p.probs()["results"].items()}
    check_dict_agreement(expected, (
        Create_(1, 0) >> from_perceval(p)).eval().prob_dist())


@pytest.mark.parametrize("location, state", [
    (pcvl.PortLocation.INPUT, [0]), (pcvl.PortLocation.OUTPUT, [1, 0]),
    (pcvl.PortLocation.IN_OUT, [0])])
def test_heralds_act_at_their_location(location, state):
    """A herald creates its photons on the input, selects them on the
    output, or both, as its location says in perceval."""
    p = pcvl.Processor("SLOS", 2)
    p.add(0, pcvl.BS())
    p.add_herald(0, 1, location=location)
    p.with_input(pcvl.BasicState(state))
    expected = {tuple(k): v for k, v in p.probs()["results"].items()}
    check_dict_agreement(expected, (
        Create_(*state) >> from_perceval(p)).eval().prob_dist())


CONFIGURATOR_VALUES = {"alpha": 0.3, "beta": 1.1}


def configurator_processor(order):
    """A processor whose measured mode feeds a configurator over the two
    modes after it, its controlled circuit depending on both symbols and
    its configuration dict built in the given order of names."""
    alpha, beta = pcvl.P("alpha"), pcvl.P("beta")
    controlled = (pcvl.Circuit(2)
                  .add(0, pcvl.BS(theta=alpha))
                  .add(0, pcvl.PS(beta))
                  .add(0, pcvl.BS()))
    p = pcvl.Processor("SLOS", 3)
    p.add(0, pcvl.Detector.pnr())
    configurator = pcvl.FFConfigurator(
        1, 0, controlled, {name: 0. for name in CONFIGURATOR_VALUES})
    configurator.add_configuration(
        [1], {name: CONFIGURATOR_VALUES[name] for name in order})
    p.add(0, configurator)
    for m in range(3):
        if p.detectors[m] is None:
            p.add(m, pcvl.Detector.pnr())
    return p


@pytest.mark.parametrize("order", [("alpha", "beta"), ("beta", "alpha")])
def test_configurator_substitutes_by_name(order):
    """A configurator gives each symbol the value its own name is given,
    so that both orders of the same configuration dict convert to the same
    diagram, as they give perceval the same circuit. Both orders are
    needed: the pairing used to come from zipping ``U.free_symbols``, a
    set, with the values of the dict, and whichever way that set happens
    to iterate under ``PYTHONHASHSEED``, exactly one of the two orders
    silently gave each symbol the other one's value."""
    state = [1, 1, 0]
    p = configurator_processor(order)
    p.with_input(pcvl.BasicState(state))
    expected = {tuple(k): v for k, v in p.probs()["results"].items()}
    check_dict_agreement(expected, (
        Create_(*state) >> from_perceval(
            configurator_processor(order))).eval().prob_dist())


def test_configurator_rejects_missing_symbol():
    """A configuration that gives no value for a symbol of the controlled
    circuit is an error, not a symbol paired with another's value."""
    p = configurator_processor(("alpha", "beta"))
    configurator, = [component for _, component in p.components
                     if isinstance(component, pcvl.FFConfigurator)]
    configurator._configs = {
        pcvl.BasicState([1]): {"alpha": CONFIGURATOR_VALUES["alpha"]}}
    with pytest.raises(ValueError, match="no value for the symbols beta"):
        from_perceval(p)


@pytest.mark.parametrize("configurations", [
    [1], [1, 2], [1, 2, 3], [2], [2, 3], [2, 3, 4]])
def test_feed_forward_default_applies_once(configurations):
    """A configuration that does not match does not act: the default
    circuit applies once, when no configuration matches, as in perceval.
    The number of configurations is what is varied because a swap default
    applied once per non-matching entry composes to the identity whenever
    the number of those entries is even, so a single configuration and
    three of them — none and two non-matching entries — both read right
    while two of them do not."""
    state = [1, 1, 0]
    p = pcvl.Processor("SLOS", 3)
    p.add(0, pcvl.Detector.pnr())
    provider = pcvl.FFCircuitProvider(1, 0, pcvl.PERM([1, 0]))
    for measured in configurations:
        provider.add_configuration([measured], pcvl.Circuit(2))
    p.add(0, provider)
    for m in range(3):
        if p.detectors[m] is None:
            p.add(m, pcvl.Detector.pnr())
    p.with_input(pcvl.BasicState(state))
    expected = {tuple(k): v for k, v in p.probs()["results"].items()}
    check_dict_agreement(expected, (
        Create_(*state) >> from_perceval(p)).eval().prob_dist())


def test_configurator_default_applies_once():
    """A configurator too applies its default values only when the measured
    state is in none of its configurations, so a second configuration that
    does not match leaves the first one's circuit as it is."""
    state = [1, 1, 0]
    p = configurator_processor(("alpha", "beta"))
    configurator, = [component for _, component in p.components
                     if isinstance(component, pcvl.FFConfigurator)]
    configurator.add_configuration([2], dict(CONFIGURATOR_VALUES))
    p.with_input(pcvl.BasicState(state))
    expected = {tuple(k): v for k, v in p.probs()["results"].items()}
    check_dict_agreement(expected, (
        Create_(*state) >> from_perceval(p)).eval().prob_dist())


@pytest.mark.parametrize("detector", [
    pcvl.Detector.pnr, pcvl.Detector.threshold])
def test_detector_on_a_heralded_mode(detector):
    p = pcvl.Processor("SLOS", 2)
    p.add(0, pcvl.BS())
    p.add_herald(1, 0)
    p.add(0, pcvl.Detector.pnr())
    p.add(1, detector())
    p.with_input(pcvl.BasicState([1]))
    expected = {tuple(k): v for k, v in p.probs()["results"].items()}
    check_dict_agreement(expected, (
        Create_(1) >> from_perceval(p)).eval().prob_dist())


@pytest.mark.parametrize("detectors", [
    (pcvl.Detector.threshold, pcvl.Detector.threshold),
    (pcvl.Detector.threshold, None)])
def test_postselection_after_threshold_detectors(detectors):
    p = pcvl.Processor("SLOS", 2)
    p.add(0, pcvl.BS())
    p.set_postselection(pcvl.PostSelect("[0]==1"))
    for m, detector in enumerate(detectors):
        if detector is not None:
            p.add(m, detector())
    p.with_input(pcvl.BasicState([1, 1]))
    expected = {tuple(k): v for k, v in p.probs()["results"].items()}
    check_dict_agreement(expected, (
        Create_(1, 1) >> from_perceval(p)).eval().prob_dist())
