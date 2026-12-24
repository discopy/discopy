"""
The interface of :mod:`~discopy.photonic` with `Perceval
<https://perceval.quandela.net>`_ [FGL+23]_, the linear optics simulator of
Quandela: the conversion of its circuits and processors to diagrams,
:func:`from_perceval`, and the simulation of linear optical diagrams by it.

Classes
-------

.. autosummary::
    :template: class.rst
    :nosignatures:
    :toctree:

    PercevalEvalConfig
    PercevalBackend

Functions
---------

.. autosummary::
    :template: function.rst
    :nosignatures:
    :toctree:

    from_perceval
    to_unitary
    prob

Example
-------
>>> from discopy.photonic.modes import Create, BS
>>> result = (Create(1, 1) >> BS).eval(PercevalBackend())
>>> np.round(result.single_prob((2, 0)), 1)
np.float64(0.5)
"""

from __future__ import annotations

from dataclasses import dataclass
from operator import index
from typing import Any, Literal, Sequence
import warnings

import numpy as np
import perceval as pcvl
from perceval.components.detector import DetectionType

from discopy import tensor as discopy_tensor
from discopy.photonic import modes
from discopy.photonic.channel import Channel, mode, qmode, bit
from discopy.photonic.classical import (
    ClassicalFunction, BitControlledGate, PostselectBit, PostselectDigit)
from discopy.photonic.channel import Spider, Diagram, Measure
from discopy.photonic.modes import Create, Select
from discopy.photonic.utils.postselect_parser import compile_postselect
from discopy.photonic.core.zw import matrix_to_zw
from discopy.photonic.core.path import (
    Matrix, Probabilities, Sum, amplitudes_2_tensor, occupation_numbers)
from discopy.photonic.backends import (
    AbstractBackend, EvalResult, StateType)


def invert_perm(p):
    """
    The inverse of a permutation given as a list of images.

    >>> invert_perm([2, 0, 1])
    [1, 2, 0]
    """
    q = [0] * len(p)
    for out, inn in enumerate(p):
        q[inn] = out
    return q


def _default_action(component):
    return matrix_to_zw(
        np.array(component.default_circuit.U.T, dtype=np.complex128)
    )


def _state_predicate(state, ty):
    """Return ClassicalFunction that outputs 1 iff input equals 'state'."""
    def f(x):
        return [1 if all(s == a for s, a in zip(state, x)) else 0]
    return ClassicalFunction(f, ty**len(state), bit)


def _default_predicate(states, ty):
    """Return ClassicalFunction that outputs 1 iff input equals no state of
    'states', which is when a feed-forward component acts by default."""
    def f(x):
        return [0 if any(
            all(s == a for s, a in zip(state, x)) for state in states
        ) else 1]
    return ClassicalFunction(f, ty**len(states[0]), bit)


def _rewire_and_context(*, component, wires, circuit,
                        n_classical, n_action, n_offset,
                        perm_dom_neg, perm_dom_pos):
    """Compute (input_perm, output_perm, left, right)
    based on component._offset sign."""
    if component._offset < 0:
        # offset and classical wires before action
        p_input = (
            list(range(n_action, n_action + n_offset + n_classical)) +
            list(range(n_action))
        )
        input_perm = Diagram.permutation(p_input, perm_dom_neg)
        output_perm = Diagram.permutation(invert_perm(p_input), input_perm.cod)
        left = circuit.cod[:min(wires) - n_offset - n_action]
        right = circuit.cod[max(wires) + 1:]
    else:
        # classical wires before offset+action
        p_input = (
            list(range(n_classical, n_classical + n_offset)) +
            list(range(n_classical)) +
            list(range(n_classical + n_offset,
                       n_classical + n_offset + n_action))
        )
        input_perm = Diagram.permutation(p_input, perm_dom_pos)
        output_perm = Diagram.permutation(invert_perm(p_input), input_perm.cod)
        left = circuit.cod[:min(wires)]
        right = circuit.cod[max(wires) + n_offset + n_action + 1:]
    return input_perm, output_perm, left, right


def _assemble_controlled_box(
        map_items, *,
        input_wires,
        default_action,):
    """
    Build the feed-forward controlled box from (state, action_box) pairs.
    action_box must already be a ZW diagram (matrix_to_zw applied).

    Exactly one action applies: the one whose configuration the control
    bits select, or the default action when they select none. Every
    configuration gets the identity for its own default, so that one
    configuration not matching does not act.
    """
    map_items = list(map_items)
    states = [state for state, _ in map_items]
    n_classical = len(states[0])
    n_action = len(default_action.dom)
    identity = modes.Id(n_action)
    q_wires = qmode**n_action

    # duplicate classical control and compute predicate
    copy = Spider(1, 2, input_wires[0])**n_classical
    permutation = Diagram.permutation(
        list(range(0, 2*n_classical, 2)) + list(range(1, 2*n_classical, 2)),
        input_wires[0]**(2*n_classical)
    )
    actions = [
        (_state_predicate(list(state), input_wires[0]), action)
        for state, action in map_items
    ] + [(_default_predicate(states, input_wires[0]), default_action)]

    box = input_wires[:n_classical] @ identity
    for func, action in actions:
        box >>= (
            copy @ q_wires >>
            permutation @ q_wires >>
            Diagram.id(input_wires[:n_classical]) @ func @ q_wires >>
            Diagram.id(input_wires[:n_classical]) @
            BitControlledGate(action, identity)
        )
    return box


def _feedforward_common(*, component, wires, circuit,
                        map_iter, action_from_item):
    """
    Shared implementation for both FFCircuitProvider and FFConfigurator.
    """
    default_action = _default_action(component)

    n_classical = len(next(iter(map_iter.keys())))
    n_action = len(default_action.dom)
    n_offset = max(component._offset, -component._offset - 1)

    # the domains of the input permutation are slices of the circuit wires
    perm_dom_neg = circuit.cod[min(wires) - n_offset -
                               n_action: max(wires) + 1]
    perm_dom_pos = circuit.cod[min(wires): max(wires) +
                               n_offset + n_action + 1]

    input_perm, output_perm, left, right = _rewire_and_context(
        component=component, wires=wires, circuit=circuit,
        n_classical=n_classical, n_action=n_action, n_offset=n_offset,
        perm_dom_neg=perm_dom_neg, perm_dom_pos=perm_dom_pos
    )

    # prepare (state, action_box) pairs
    action_pairs = []
    for state, payload in map_iter.items():
        action_pairs.append((state, action_from_item(payload)))

    # figure out the "offset wires" identity block to thread through
    if component._offset < 0:
        offset_wires = circuit.cod[
            len(left) + n_action: len(left) + n_action + n_offset
        ]
    else:
        offset_wires = circuit.cod[
            len(left) + n_classical: len(left) + n_classical + n_offset
        ]

    box = _assemble_controlled_box(
            action_pairs,
            input_wires=input_perm.cod[len(offset_wires):],
            default_action=default_action
        )

    return (input_perm >> offset_wires @ box >> output_perm), left, right


def ff_circuit_provider(component, wires, circuit):
    def action_from_item(action_circuit):
        return matrix_to_zw(np.array(action_circuit.U.T, dtype=np.complex128))

    box, left, right = _feedforward_common(
        component=component,
        wires=wires,
        circuit=circuit,
        map_iter=component._map,
        action_from_item=action_from_item,
    )
    return box, left, right


def ff_configurator(component, wires, circuit):
    free_symbols = component._controlled.U.free_symbols

    def action_from_item(symbol_values):
        missing = sorted(str(s) for s in free_symbols
                         if str(s) not in symbol_values)
        if missing:
            raise ValueError(
                f"A configuration of {component.name} gives no value for "
                f"the symbols {', '.join(missing)}.")
        action_U = np.array(
            component._controlled.U.subs(
                {s: symbol_values[str(s)] for s in free_symbols}
            ).evalf().T,
            dtype=np.complex128
        )
        return matrix_to_zw(action_U)

    box, left, right = _feedforward_common(
        component=component,
        wires=wires,
        circuit=circuit,
        map_iter=component._configs,
        action_from_item=action_from_item,
    )
    return box, left, right


def unitary(component, wires):
    if component.U.is_symbolic and not isinstance(component.U, pcvl.MatrixN):
        if len(component.U.free_symbols) != 0:
            raise TypeError("Symbolic circuits are not currently supported")
    U = np.array(component.U, dtype=np.complex128)
    if U.shape[0] != len(wires):
        raise ValueError("A component acting on polarisation modes.")
    return Channel(name=component.name, kraus=matrix_to_zw(U.T))


def heralds_diagram(heralds, n_modes, circuit, in_out):
    layer = modes.Id(0)
    create_select = (
        Create if in_out == "in" else
        Select if in_out == "out" else None
    )
    if create_select is None:
        raise ValueError("in_out must be either 'in' or 'out'")

    if heralds is not None:
        for m in range(n_modes):
            if m in heralds and in_out == "out" and circuit.cod[m] == mode:
                layer @= PostselectDigit(heralds[m])
            elif m in heralds and in_out == "out" and circuit.cod[m] == bit:
                layer @= PostselectBit(heralds[m])
            elif m in heralds:
                layer @= create_select(heralds[m])
            else:
                layer @= circuit.cod[m] if in_out == "out" else modes.Id(1)
    return layer


def detector(component, wires):
    if component.type == DetectionType.PNR:
        return modes.NumberResolvingMeasurement(len(wires))
    if component.type == DetectionType.Threshold:
        return modes.PhotonThresholdMeasurement(len(wires))
    raise ValueError(f"Unsupported perceval detector type: {component.type}")


def postselection(circuit, p):
    measure = Measure(circuit.cod)
    outputs = measure.cod
    n_post = len(outputs)

    copy = Diagram.id().tensor(*(Spider(1, 2, ty) for ty in outputs))
    permutation = Diagram.permutation(
        list(range(0, 2*n_post, 2)) + list(range(1, 2*n_post, 2)),
        copy.cod
    )
    as_counts = Diagram.id().tensor(*(
        ClassicalFunction(lambda x: x, bit, mode) if ty == bit
        else Diagram.id(ty) for ty in outputs))
    measure >>= copy >> permutation >> as_counts @ outputs

    condition = compile_postselect(str(p.post_select_fn))
    heralds = p.heralds

    def on_processor_modes(counts):
        counts = iter(counts)
        return condition([
            heralds[m] if m in heralds else next(counts)
            for m in range(p.circuit_size)])

    postselect_f = ClassicalFunction(on_processor_modes, mode**n_post, bit)
    measure >>= postselect_f @ outputs >> PostselectBit(1) @ outputs

    return measure


def from_perceval(p) -> Diagram:
    """
    The diagram of a Perceval circuit or processor.

    It cannot convert components acting on polarisation modes, time delays or
    symbols.

    >>> from discopy.photonic.modes import Create
    >>> diagram = from_perceval(pcvl.Circuit(2) // pcvl.BS())
    >>> result = (Create(1, 1) >> diagram).eval()
    >>> np.round(result.single_prob((2, 0)), 1)
    np.float64(0.5)
    """
    if isinstance(p, pcvl.Circuit):
        p_ = pcvl.Processor("SLOS", p.m)
        p_.add(0, p)

        p_new = pcvl.Processor("SLOS", p.m)
        for c in p_.flatten():
            p_new.add(c[0][0], c[1])
        p = p_new

    n_modes = p.circuit_size
    circuit = modes.Id(n_modes)

    circuit = heralds_diagram(
        p.in_heralds, n_modes, circuit, "in"
    ) >> circuit

    for wires, component in p.components:
        left = circuit.cod[:min(wires)]
        right = circuit.cod[max(wires) + 1:]

        if isinstance(component, pcvl.Detector):
            box = detector(component, wires)
        elif isinstance(
            component,
            pcvl.components.feed_forward_configurator.FFCircuitProvider
        ):
            box, left, right = ff_circuit_provider(
                component, wires, circuit
            )
        elif isinstance(
            component,
            pcvl.components.feed_forward_configurator.FFConfigurator
        ):
            box, left, right = ff_configurator(
                component, wires, circuit
            )
        elif isinstance(component, pcvl.components.Barrier):
            continue
        elif hasattr(component, "U"):
            box = unitary(component, wires)
        else:
            raise ValueError(
                f"Unsupported perceval component type: {type(component)}"
            )

        circuit >>= (left @ box @ right)

    for m, component in enumerate(p.detectors):
        if component is not None and circuit.cod[m] == qmode:
            box = detector(component, (m, ))
            circuit >>= circuit.cod[:m] @ box @ circuit.cod[m + 1:]

    circuit >>= heralds_diagram(
        p.heralds, n_modes, circuit, "out"
    )
    if p.post_select_fn.has_condition:
        circuit >>= postselection(circuit, p)
    return circuit


def to_unitary(matrix: Matrix) -> pcvl.components.Unitary:
    """
    The unitary of a :class:`~discopy.photonic.core.path.Matrix` as one
    Perceval component, simulated as it is rather than synthesised into beam
    splitters and phase shifters.

    Example
    -------
    >>> from discopy.photonic.modes import BS
    >>> unitary = to_unitary(BS.to_path())
    >>> assert np.allclose(np.array(unitary.compute_unitary()),
    ...                    BS.to_path().array.T)
    """
    # pylint: disable-next=abstract-class-instantiated  # perceval's
    return pcvl.components.Unitary(pcvl.Matrix(matrix.array.T))


def prob(matrix: Matrix, n_photons=0, simulator: str = "SLOS",
         as_tensor=False) -> Probabilities:
    """
    The Born rule of the amplitudes of a
    :class:`~discopy.photonic.core.path.Matrix`, simulated by Perceval, what
    :meth:`Matrix.prob` computes by permanents.

    Note
    ----
    If the :class:`Matrix` is non-unitary, first :meth:`Matrix.dilate` is
    called to create a unitary, whose normalisation is then put back on the
    probabilities. The selections pick out the outcomes that satisfy them
    rather than being given to perceval as a post-selection, which
    renormalises over the outcomes that survive it and so answers a
    conditional probability.

    Example
    -------
    >>> from discopy.photonic.core.zw import (
    ...   Split, Select, Create,
    ...   Merge, Id, Endo, SWAP
    ... )
    >>> theta, phi = np.pi / 4, 0
    >>> r = np.exp(1j * phi) * np.sin(theta)
    >>> t = np.cos(theta)
    >>> photonic_bs = Split(2) @ Split(2) >> Id(1) @ SWAP @ Id(1) \\
    ...            >> Endo(r) @ Endo(t) @ Endo(np.conj(t)) \\
    ...            @ Endo(-np.conj(r)) >> Merge(2) @ Merge(2)
    >>> assert prob(photonic_bs.to_path(), n_photons=1).round(1)\\
    ...     == Probabilities[complex](
    ...         [0.5+0.j, 0.5+0.j, 0.5+0.j, 0.5+0.j], dom=2, cod=2)
    >>> z_spider = photonic_bs >> Endo(2) @ Id(1) >> photonic_bs
    >>> assert prob(z_spider.to_path(), n_photons=1).round(2)\\
    ...     == Probabilities[complex](
    ...         [2.25+0.j, 0.25+0.j, 0.25+0.j, 2.25+0.j], dom=2, cod=2)

    A selection gets the probability of what it selects, not the
    probability of it given that it happened: two photons bunching into
    one arm of a balanced beam splitter is one of two equally likely
    outcomes, so it reads a half, as the Born rule on the amplitudes does.

    >>> bunching = Create(1, 1) >> photonic_bs >> Select(2, 0)
    >>> assert prob(bunching.to_path()).round(2) \\
    ...     == bunching.to_path().prob().round(2) \\
    ...     == Probabilities[complex]([0.5+0.j], dom=1, cod=1)

    Perceval simulates one unitary, which a formal sum of matrices is not:

    >>> try:
    ...     prob(bunching.to_path() + bunching.to_path())
    ... except NotImplementedError as error:
    ...     print(error)
    Perceval simulates one unitary, not a formal sum.
    """
    if isinstance(matrix, Sum):
        raise NotImplementedError(
            "Perceval simulates one unitary, not a formal sum.")
    if not matrix._umatrix_is_unitary():  # pylint: disable=protected-access
        matrix = matrix.dilate()

    processor = pcvl.Processor(simulator)
    processor.set_circuit(to_unitary(matrix))

    input_occ = occupation_numbers(n_photons, index(matrix.dom))
    n_photons_out = (
        n_photons + sum(matrix.creations) - sum(matrix.selections))
    if n_photons_out < 0:
        raise ValueError("Expected a positive number of photons out.")
    output_occ = occupation_numbers(n_photons_out, index(matrix.cod))

    states = [pcvl.BasicState(o + matrix.creations) for o in input_occ]
    selected = [
        pcvl.BasicState(o + matrix.selections) for o in output_occ]

    born = abs(
        matrix.scalar
        * matrix.normalisation ** (n_photons + sum(matrix.creations))
    ) ** 2

    result = np.zeros((len(states), len(selected)))
    for i, state in enumerate(states):
        processor.with_input(state)
        distribution = processor.probs()["results"]
        result[i] = [born * distribution[o] for o in selected]
    if as_tensor:
        return amplitudes_2_tensor(result, input_occ, output_occ)
    return Probabilities[matrix.dtype](
        result,
        dom=len(states),
        cod=len(selected),
    )


@dataclass
class PercevalEvalConfig:
    """
    Configuration for Perceval backend evaluation.
    - task: The Perceval task to perform. Allowed values are
        "probs" (default), "amps", "single_amp", "single_prob".
    - state: A `perceval.BasicState` or a sequence of
        non-negative integers (occupation numbers) on the input
        modes of the diagram, required when it has any: its
        creations (`Create(...)`) fill the modes it opens itself.
    - effect: Required if task is "single_amp" or "single_prob"
        and the diagram has output modes, a closed diagram being
        conditioned on its selections. A sequence of non-negative
        integers (occupation numbers) specifying the output
        configuration for which to compute the amplitude or probability.
    """
    task: Literal[
        "probs", "amps", "single_amp", "single_prob"
    ] = "probs"
    state: pcvl.BasicState | Sequence[int] | None = None
    effect: pcvl.BasicState | Sequence[int] | None = None


# pylint: disable=too-few-public-methods
class PercevalBackend(AbstractBackend):
    """
    Backend implementation using Perceval.
    """

    def __init__(self, perceval_backend: pcvl.ABackend = None):
        """
        Initialize the Perceval backend.

        Args:
            perceval_backend: An optional Perceval backend configuration.
        """
        if perceval_backend is None:
            self.perceval_backend = pcvl.BackendFactory.get_backend("SLOS")
        else:
            self.perceval_backend = perceval_backend

    def eval(
            self,
            diagram: Diagram,
            **extra: Any) -> EvalResult:
        """
        Evaluate the diagram using Perceval.
        Works only for unitary operations.

        A term is evaluated as amplitudes, so a sum of diagrams is a sum of
        amplitudes and a probability is the Born rule applied to it once.

        Args:
            diagram (Diagram): The diagram to evaluate.
            **extra: Additional arguments for the evaluation, such as
                ``config``, a :class:`PercevalEvalConfig`.

        Returns:
            The result of the evaluation (EvalResult).
        """

        terms = diagram.terms if hasattr(diagram, "terms") else (diagram, )

        array = 0
        for term in terms:
            arr, output_types, return_type = self.process_term(term, extra)
            array += arr

        if return_type in (StateType.PROB, StateType.SINGLE_PROB):
            array = np.abs(array) ** 2

        if array.shape == (1,):
            cod = discopy_tensor.Dim(1)
        else:
            cod = discopy_tensor.Dim(*array.shape)

        return EvalResult(
            discopy_tensor.Box(
                "Result",
                discopy_tensor.Dim(1),
                cod,
                array
            ),
            output_types=output_types,
            state_type=return_type
        )

    def _get_state_from_creations(
        self,
        creations,
        external_perceval_state
    ):
        return (
            external_perceval_state *
            pcvl.BasicState(creations)
        )

    def _process_state(self, perceval_state):
        if not isinstance(perceval_state, pcvl.BasicState):
            try:
                perceval_state = pcvl.BasicState(list(perceval_state))
            except Exception as e:
                raise TypeError(
                    "perceval_state must be a perceval.BasicState"
                    " or a sequence of non-negative " +
                    "integers (occupation numbers). " +
                    f"Got: {type(perceval_state)}"
                ) from e
        return perceval_state

    def _process_effect(self, perceval_effect):
        if perceval_effect is None:
            return None
        if not isinstance(perceval_effect, pcvl.BasicState):
            try:
                perceval_effect = pcvl.BasicState(list(perceval_effect))
            except ValueError as e:
                raise ValueError(
                    "perceval_effect must be a perceval.BasicState"
                    " or a sequence of non-negative " +
                    "integers (occupation numbers). " +
                    f"Got: {type(perceval_effect)}"
                ) from e
        return perceval_effect

    def _dilate(
        self,
        matrix,
        perceval_state
    ):
        warnings.warn(
            "The provided matrix is not unitary. "
            "PercevalBackend expects a unitary matrix. "
            "Dilation will be used. "
            "This can impact performance.",
            UserWarning,
            stacklevel=2
        )
        current_n_create = len(matrix.creations)
        matrix = matrix.dilate()
        pad_zeros = len(matrix.creations) - current_n_create

        perceval_state = perceval_state * pcvl.BasicState(
            [0] * pad_zeros
        )

        return matrix, perceval_state

    def _process_io(
            self,
            term,
            matrix,
            extra
    ):
        """
        Process the input and output states/effects for the diagram.

        Args:
            term (discopy.tensor.Diagram): The term to process.
            matrix (Matrix): The matrix representation of the diagram.
            extra (dict): Additional arguments for the evaluation.
        Returns:
            perceval_state (pcvl.BasicState): The processed input state.
            perceval_effect (pcvl.BasicState | None):
            The processed output effect.
            task (str): The Perceval task to perform.
        """

        cfg: PercevalEvalConfig = extra.get("config", PercevalEvalConfig())
        task = cfg.task
        state_provided = cfg.state is not None
        effect_provided = cfg.effect is not None
        is_dom_closed = len(term.dom) == 0

        if not state_provided and not is_dom_closed:
            raise ValueError(
                "External 'state' not provided but " +
                "the diagram has open input modes. " +
                "Provide a 'state' or close all input modes with a state. " +
                f"Open input modes: {term.dom}"
            )

        external_perceval_state = pcvl.BasicState([])
        if state_provided:
            external_perceval_state = self._process_state(cfg.state)

            if external_perceval_state.m != len(matrix.dom):
                raise ValueError(
                    "The provided 'state' does not match the " +
                    "number of input modes of the diagram. " +
                    f"Provided state has {external_perceval_state.m} " +
                    f"modes but diagram has {len(matrix.dom)} input modes."
                )

        perceval_state = self._process_state(
            self._get_state_from_creations(
                matrix.creations,
                external_perceval_state
            )
        )

        perceval_effect = None
        if effect_provided:
            perceval_effect = self._process_effect(cfg.effect)

            if perceval_effect.m != len(matrix.cod):
                raise ValueError(
                    "The provided 'effect' does not match the number " +
                    "of output modes of the diagram. " +
                    f"Provided effect has {perceval_effect.m} " +
                    f"modes but diagram has {len(matrix.cod)} output modes."
                )

        if effect_provided and task in ("amps", "probs"):
            raise ValueError(
                f"An 'effect' was provided but task='{task}'. "
                "Use task='single_amp' or task='single_prob' " +
                "when conditioning on an effect."
            )

        if len(matrix.cod) == 0:
            perceval_effect = pcvl.BasicState([])

        if task in ("single_amp", "single_prob"):
            if perceval_effect is None:
                raise ValueError(
                    "The 'perceval_effect' argument must be provided for " +
                    "task 'single_amp' or 'single_prob'."
                )

        return perceval_state, perceval_effect, task

    def _prepare_simulation(
        self,
        matrix
    ):
        """
        Prepare the Perceval simulator with the given matrix.
        """

        selections = matrix.selections

        sim = pcvl.Simulator(self.perceval_backend)
        postselect_conditions = [
            f"{str([i + len(matrix.cod)])} == {s}"
            for i, s in enumerate(selections)
        ]
        sim.set_postselection(
            pcvl.PostSelect(str.join(" & ", postselect_conditions))
        )
        perceval_circuit = to_unitary(matrix)
        sim.set_circuit(perceval_circuit)
        return sim

    def _simulate(
        self,
        sim,
        perceval_state,
        perceval_effect,
        task
    ):
        """The amplitudes of one term, as Perceval gives them.

        Perceval renormalises the state vector it evolves once a
        postselection is set, where :meth:`prob_amplitude` does not, so one
        entry of that vector recovers the factor all of them lost.
        """

        if task in ("single_amp", "single_prob"):
            return self._amplitude(sim, perceval_state, perceval_effect)

        result = {tuple(k): complex(v) for k, v in sim.evolve(perceval_state)}
        if not result:
            return result

        witness = max(result, key=lambda key: abs(result[key]))
        if not result[witness]:
            return dict.fromkeys(result, 0j)

        factor = self._amplitude(
            sim, perceval_state, pcvl.BasicState(list(witness))
        ) / result[witness]
        return {key: value * factor for key, value in result.items()}

    @staticmethod
    def _amplitude(sim, perceval_state, perceval_effect):
        """One amplitude of the simulated circuit, not renormalised.

        A circuit of linear optics conserves the number of photons, so an
        effect that counts a different number from the state has amplitude
        zero: the Fock space the backend enumerates is the state's, and
        asking it for an effect outside that space is asking for nothing.
        """
        if perceval_effect.n != perceval_state.n:
            return 0j
        return complex(sim.prob_amplitude(perceval_state, perceval_effect))

    def _get_output_params(
        self,
        term,
        task
    ):
        """
        Get the output parameters for the diagram.

        Args:
            term (discopy.tensor.Diagram): The term to process.
            task (str): The Perceval task to perform.
        Returns:
            output_shape (tuple): The shape of the output array.
            output_types (Ty | None): The output types of the diagram.
        """

        if task in ("single_amp", "single_prob"):
            return (1,), None
        network = term.get_kraus().to_tensor() if term.is_pure\
            else term.double().to_tensor()
        return network.cod.inside, term.cod

    def _get_array_from_result(
        self,
        result,
        output_shape,
        task
    ):
        """
        Get the output array from the simulation result.

        Args:
            result (dict | float | complex): The simulation result.
            output_shape (tuple): The shape of the output array.
            task (str): The Perceval task to perform.
        Returns:
            np.ndarray: The output array.
        """
        array = np.zeros(output_shape, dtype=complex)

        if task in ("probs", "amps"):
            configs = np.fromiter(
                (i for key in result for i in key),
                dtype=int,
                count=len(result) * array.ndim
            ).reshape(len(result), array.ndim)

            coeffs = np.fromiter(
                result.values(),
                dtype=complex,
                count=len(result)
            )

            array[tuple(configs.T)] = coeffs

        else:
            array[...] = result
        return array

    def process_term(
            self,
            term,
            extra
    ):
        """
        The amplitudes of one term of a sum of diagrams, whichever task is
        asked for: a probability is the Born rule applied to their sum, by
        :meth:`eval`.

        Args:
            term (discopy.tensor.Diagram): The term to process.
        """

        matrix = self._get_matrix(term)

        perceval_state, perceval_effect, task = self._process_io(
            term,
            matrix,
            extra
        )

        if task == "amps":
            return_type = StateType.AMP
        elif task == "probs":
            return_type = StateType.PROB
        elif task == "single_amp":
            return_type = StateType.SINGLE_AMP
        elif task == "single_prob":
            return_type = StateType.SINGLE_PROB
        else:
            raise ValueError(
                "Invalid task. Allowed values are" +
                " 'probs', 'amps', 'single_amp', 'single_prob'. " +
                f"Got: {task}"
            )

        # pylint: disable=protected-access
        if not matrix._umatrix_is_unitary():
            matrix, perceval_state = self._dilate(
                matrix, perceval_state
            )

        sim = self._prepare_simulation(
            matrix
        )

        if perceval_effect is not None:
            perceval_effect = perceval_effect * pcvl.BasicState(
                list(matrix.selections))

        sim_task = task if perceval_effect is None else {
            "probs": "single_prob", "amps": "single_amp"}.get(task, task)

        result = self._simulate(
            sim,
            perceval_state,
            perceval_effect,
            sim_task
        )

        if sim_task in ("probs", "amps"):
            result = {k[:len(matrix.cod)]: v for k, v in result.items()}

        output_shape, output_types = self._get_output_params(
            term,
            task
        )

        array = self._get_array_from_result(
            result,
            output_shape,
            sim_task
        )

        return (
            array * self._factor(matrix, perceval_state),
            output_types,
            return_type
        )

    def _factor(self, matrix, perceval_state):
        """The global factor a :class:`path.Matrix` keeps outside its array.

        :meth:`path.Matrix.eval` multiplies every amplitude by ``scalar`` and
        by ``normalisation`` raised to the number of photons that enter, the
        latter being what :meth:`path.Matrix.dilate` divides the unitary by.
        Neither reaches the circuit the simulator is given.
        """
        return matrix.scalar * matrix.normalisation ** perceval_state.n
