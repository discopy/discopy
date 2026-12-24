"""
The stationary semantics of a stateful channel diagram: its fixed point,
approximated by a contraction to a depth :func:`unroll_certificate`
certifies (:func:`fix`), by power iteration (:func:`power_fix`) or by the
eigenvector of the transfer map of one time step (:func:`eigen_fix`).

Each function takes a :class:`~discopy.photonic.channel.Diagram` and is a
method of it under the same name, e.g. ``diagram.fix()``.

.. autosummary::
    :template: function.rst
    :nosignatures:
    :toctree:

    normalise
    check_fixpoint
    certificate_obstruction
    unroll_certificate
    fix
    power_fix
    eigen_fix
    occupation_tail
    truncation_errors
"""

from __future__ import annotations

from itertools import count, repeat
from numbers import Integral, Real
import warnings

from cotengra import (
    HyperCompressedOptimizer,
    ReusableHyperCompressedOptimizer,
)
import numpy as np

from discopy import tensor
from discopy.matrix import Quimb
from discopy.photonic import backends, channel
from discopy.photonic.core import diagram as core
from discopy.photonic.sampling.interferometer import _starts_in_vacuum


def normalise(state, cod, tol: float | None = None):
    """
    A density matrix over the doubled ``cod`` divided by its trace, the
    scalar :class:`~discopy.photonic.channel.Discard` reads off it. A trace
    that is not finite, or at most ``tol``, raises rather than dividing by
    it: a hundred machine epsilons per entry when ``tol`` is ``None``.

    >>> from discopy.photonic.channel import qubit
    >>> assert np.allclose(normalise(np.diag([2, 2]), qubit), np.eye(2) / 2)
    >>> normalise(np.zeros((2, 2)), qubit)
    Traceback (most recent call last):
    ...
    ValueError: The state has zero or non-finite trace.
    """
    state = np.asarray(state)
    discarded = channel.Discard(cod).double().to_tensor(list(state.shape))
    trace = (tensor.Box("State", tensor.Dim(1), discarded.dom, state)
             >> discarded).eval().array
    floor = 100 * max(state.size, 1) * np.finfo(float).eps \
        if tol is None else tol
    if not np.isfinite(trace) or abs(trace) <= floor:
        raise ValueError("The state has zero or non-finite trace.")
    return state / trace


DEFAULT_MAX_STEPS = 64
MAX_TRUNCATION = 32
MAX_BOND_DIMENSION = 8


def occupation_tail(correlation, correction: float, cutoff: int) -> float:
    """
    A bound on the probability of more than `cutoff` photons in a loop
    whose one-particle correlation matrix is `correlation`: Markov's
    inequality on the mean photon number, sharpened for a positive cutoff
    by the second factorial moment, from which `correction` subtracts the
    bunching of photons injected through the same mode.

    .. math::
        p_N \\leq \\min\\left\\{1, \\frac{\\langle n \\rangle}{N + 1},
            \\frac{\\langle n (n - 1) \\rangle}{N (N + 1)}\\right\\}

    >>> assert occupation_tail(.5 * np.eye(1), 0, 0) == .5
    >>> assert occupation_tail(np.eye(1), 2, 1) == 0
    """
    mean = max(0., float(np.real(np.trace(correlation))))
    tail = min(1., mean / (cutoff + 1))
    if not cutoff:
        return tail
    moment = max(0., float(np.real(
        mean ** 2 + np.vdot(correlation, correlation) - correction)))
    return min(tail, moment / (cutoff * (cutoff + 1)))


def truncation_errors(block, injection, creations, max_truncation: int):
    """
    The error a cutoff of `max_truncation` photons in a loop adds to
    :meth:`Diagram.unroll_certificate`, at each burn-in `k = 1, 2, ...`:
    yields the photon support at `k`, i.e. the most photons the loop can
    hold then, and the error `2 Delta_N(k)`.

    `block` is the loop-to-loop block `V_ll` of the one-step optical
    matrix, `injection` its block from the fresh modes into the loop,
    and `creations` the occupations of the fresh modes. While the support
    fits below the cutoff the truncation is exact; past it, every step
    adds the :func:`occupation_tail` of the transient loop state, computed
    from one-particle matrices only.

    A delay line fed one photon per step holds at most that photon, so a
    cutoff of one is exact at every step, while a cutoff of zero loses the
    photon for sure:

    >>> def delay(cutoff):
    ...     return truncation_errors(
    ...         np.zeros((1, 1)), np.ones((1, 1)), [1], cutoff)
    >>> errors = delay(1)
    >>> assert [next(errors) for _ in range(3)] == [(1, 0.)] * 3
    >>> assert next(delay(0)) == (1, 2.)
    """
    occupations = np.asarray(creations, dtype=float)
    transfer = block.T
    pumped = (injection * occupations) @ injection.conjugate().T
    correlation = np.zeros_like(pumped)
    surviving, reachable = injection, injection != 0
    support, correction, tail = 0, 0., 0.
    while True:
        correlation = transfer @ correlation @ transfer.conjugate().T \
            + pumped
        correction += float(np.sum(
            occupations * (occupations + 1)
            * np.sum(abs(surviving) ** 2, axis=0) ** 2))
        support += int(occupations[np.any(reachable, axis=0)].sum())
        if support > max_truncation:
            tail = min(1., tail + occupation_tail(
                correlation, correction, max_truncation))
        yield support, 2 * tail
        surviving = transfer @ surviving
        reachable = (transfer != 0).astype(int) @ reachable.astype(int) > 0


def _seeded_optimiser() -> HyperCompressedOptimizer:
    """
    A compressed optimiser whose search is reproducible: its sampler and
    each of its path finders seeded, its trials run in order rather than
    reported by a pool as they finish, and fewer of them to pay for that
    (#1237). It leaves out the default's ``kahypar-agglom``, so that the
    path does not depend on whether the optional ``kahypar`` is installed.
    """
    methods = ("greedy-compressed", "greedy-span")
    return HyperCompressedOptimizer(
        methods=methods, seed=0, parallel=False, max_repeats=32,
        constants={method: {"seed": 0} for method in methods})


def refuse_chi_one(needed: int, max_chi: int) -> None:
    """
    Refuse a compressed contraction at ``max_chi=1`` once a wire of the
    codomain needs dimension ``needed > max_chi``: quimb's compressed QR
    divides by zero there.

    >>> refuse_chi_one(2, max_chi=2)
    >>> refuse_chi_one(2, max_chi=1)
    Traceback (most recent call last):
    ...
    ValueError: Compressed contraction needs max_chi >= 2 when a wire of \
the network needs dimension 2 > 1 (pass max_chi=None for exact contraction).
    """
    if max_chi == 1:
        raise ValueError(
            f"Compressed contraction needs max_chi >= 2 when "
            f"a wire of the network needs dimension {needed} > 1 "
            "(pass max_chi=None for exact contraction).")


def check_fixpoint(diagram, tol: float = 1e-6, max_chi: int = None):
    """
    The guards :meth:`fix` and :meth:`eigen_fix` share: that this
    diagram poses a fixpoint problem at all, and that the numbers asked
    of it are in range. Raises rather than returning, since every
    failure is a mistake in the call.

    >>> from discopy.photonic.qubits import Ket
    >>> try:
    ...     Ket(0).check_fixpoint()
    ... except ValueError as error:
    ...     assert "no feedback loop" in str(error)
    """
    if diagram.dom:
        raise ValueError(
            "The stationary state of a diagram with a domain is not "
            f"defined, got dom={diagram.dom}.")
    if not any(isinstance(box, channel.Feedback) for box in diagram.boxes):
        raise ValueError(
            "The diagram has no feedback loop, so it is already its own "
            "stationary state.")
    if max_chi is not None and (not isinstance(max_chi, Integral)
                                or isinstance(max_chi, bool)
                                or max_chi <= 0):
        raise ValueError(
            "The truncation bound must be a positive integer.")
    if not isinstance(tol, Real) or isinstance(tol, bool) \
            or not np.isfinite(tol) or tol <= 0:
        raise ValueError("tol must be a positive finite real number.")


def certificate_obstruction(diagram) -> str | None:
    """
    The reason the stationary boson-sampling bound of
    :meth:`unroll_certificate` does not apply to this diagram, or
    `None` when it does. Each condition is checked in turn, so the
    message names the first thing that fails rather than an exception
    caught along the way: :meth:`unroll_certificate` raises with it
    and :meth:`fix` warns with it before falling back on
    :meth:`power_fix`.

    >>> from discopy.photonic.channel import Diagram, qmode, qubit
    >>> from discopy.photonic import modes, qubits
    >>> loop = (modes.Create(1) @ qmode >> modes.BS).feedback(
    ...     mem=qmode, state=modes.Create(0))
    >>> assert loop.certificate_obstruction() is None
    >>> wait = Diagram.swap(qubit, qubit).feedback(
    ...     state=qubits.Ket(0))
    >>> print((qubits.Ket(0) >> wait).certificate_obstruction())
    the diagram is not a single feedback loop over optical modes
    """
    loops = [box for box in diagram.boxes if isinstance(box, channel.Feedback)]
    if len(loops) != 1 or loops[0].dom or any(
            ob.inside[0].name != "qmode" for ob in loops[0].mem):
        return ("the diagram is not a single feedback loop over "
                "optical modes")
    loop = loops[0]
    if any(isinstance(box, channel.Feedback) for box in loop.arg.boxes):
        return "the loop contains a nested feedback loop"
    for box in loop.arg.boxes + loop.state.boxes:
        if not isinstance(box, channel.Channel):
            return f"{box} has no Kraus map"
    for box in loop.state.dilate().boxes:
        if type(box).to_path is core.Box.to_path:
            return f"{box} has no path matrix"
    if not _starts_in_vacuum(
            loop.state.dilate().to_path(), len(loop.mem.single())):
        return ("the loop does not start in the vacuum: the bound is on "
                "the distance from the vacuum loop")
    dilation = loop.arg.dilate()
    for box in dilation.boxes:
        if type(box).to_path is core.Box.to_path:
            return f"{box} has no path matrix"
    matrix = dilation.to_path()
    isometry = np.asarray(matrix.array, dtype=complex)
    memory = len(loop.mem.single())
    visible = len(loop.cod.single())
    if len(matrix.dom) != memory \
            or len(matrix.cod) < visible + memory or matrix.selections:
        return ("the loop's optical matrix does not split into "
                "visible, memory and environment modes")
    if isometry.shape != (
            memory + len(matrix.creations), len(matrix.cod)) \
            or not np.allclose(
                isometry @ isometry.conjugate().T,
                np.eye(len(isometry))):
        return "the loop's optical matrix is not an isometry"
    block = isometry[:memory, visible:visible + memory]
    if max(abs(np.linalg.eigvals(block)), default=0) >= 1:
        return ("the loop block does not satisfy rho(V_ll) < 1: "
                "nothing ever leaves the loop, so no depth is "
                "certified")
    return None


def unroll_certificate(
        diagram, tol: float = 1e-6, max_steps: int = None,
        max_truncation: int = None) -> int:
    """
    The smallest number of time steps whose last output is certified
    within `tol`, by the stationary boson-sampling bound of Armand Le
    Douarec.

    With `tol` alone, the bound is on the depth only: the first `k`
    steps are a burn-in certified by

    .. math::
        \\Gamma(k) = 4 K(\\bar q) \\sum_r \\arcsin^2\\!\\left(
            \\sigma_r(V_{ll}^k)\\right) \\leq tol,

    and one final step reads the output after the certified memory, so
    the method returns `k + 1`. The bound is on a loop started in the
    vacuum, so a loop with any other initial state is not certified.
    Here `V_ll` is the loop-to-loop block of
    the one-step optical matrix and `qbar` the largest fresh Fock
    occupation. No photon number is truncated, so nothing else enters
    the error. The calculation is on `len(mem)` square matrices only; it
    builds no Fock-space state.

    Loss is read off the diagram, not passed in: the one-step matrix is
    the path matrix of the loop's :meth:`dilate`, so a
    :class:`~discopy.photonic.modes.PhotonLoss` or any other discarded
    environment in the loop enters `V_ll` as the isometry block it is,
    and shrinks its singular values by the amplitude it leaks.

    `max_steps` caps the depth. When it is reached before `Gamma(k)`
    falls below `tol`, the method warns with the tolerance it does
    certify and returns the best depth it evaluated.

    `max_truncation` caps the number `N` of photons the loop may hold,
    the `N_max` of a simulation that truncates the loop's Fock space.
    While every photon that can have reached the loop fits below `N`,
    the truncation is exact. Past it, the error becomes

    .. math::
        \\Gamma(k) + 2\\Delta_N(k), \\qquad
        \\Delta_N(k) = \\min\\left\\{1,
            \\sum_{j=1}^k p_N(j)\\right\\},

    with `p_N(j)` the probability of more than `N` photons in the loop
    at step `j`, bounded by :func:`truncation_errors`. When that
    combined error cannot reach `tol`, the method warns with the depth
    and truncation errors separately and returns the best depth it
    evaluated. `max_truncation` is not a bond dimension: compression
    error is outside this certificate.

    Raises `ValueError` with the :meth:`certificate_obstruction` when
    the bound does not apply — a memory that is not all optical modes,
    more than one loop, a box with no Kraus map or no path matrix, or
    a lossless loop block with spectral radius one. :meth:`fix` warns
    with the same obstruction and falls back on :meth:`power_fix`.

    >>> from discopy.photonic.channel import Diagram, qmode, qubit
    >>> from discopy.photonic import modes
    >>> loop = (modes.Create(1) @ qmode
    ...     >> Diagram.swap(qmode, qmode)).feedback(
    ...         mem=qmode, state=modes.Create(0))
    >>> assert loop.unroll_certificate(1e-6) == 2

    A loss channel in the loop enters the same matrix — no loss
    parameter anywhere — and certifies a shorter depth:

    >>> step = modes.Create(1) @ qmode >> modes.BS
    >>> lossless = step.feedback(mem=qmode, state=modes.Create(0))
    >>> lossy = (step >> qmode @ modes.PhotonLoss(.5)).feedback(
    ...     mem=qmode, state=modes.Create(0))
    >>> assert lossless.unroll_certificate(1e-2) == 13
    >>> assert lossy.unroll_certificate(1e-2) == 7

    A depth cap that stops short of `tol` warns with the tolerance it
    does certify, and returns the best depth it reached:

    >>> import warnings
    >>> with warnings.catch_warnings(record=True) as caught:
    ...     warnings.simplefilter("always")
    ...     assert lossy.unroll_certificate(1e-2, max_steps=5) == 5
    >>> assert "certified tolerance is 0.139685" in str(
    ...     caught[0].message)

    A photon cutoff costs nothing while the loop cannot hold more
    photons than it allows: eight certify the same depth as no cutoff.
    Four do not, and the warning says how much of the error is the
    truncation's:

    >>> assert lossy.unroll_certificate(1e-2, max_truncation=8) == 7
    >>> with warnings.catch_warnings(record=True) as caught:
    ...     warnings.simplefilter("always")
    ...     assert lossy.unroll_certificate(
    ...         1e-2, max_truncation=4) == 7
    >>> assert "truncation error 0.0177236 for a photon support of 6" \\
    ...     in str(caught[0].message)
    """
    check_fixpoint(diagram, tol)
    if max_steps is not None and (
            not isinstance(max_steps, Integral)
            or isinstance(max_steps, bool) or max_steps < 2):
        raise ValueError(
            "max_steps must be at least 2: one burn-in step and one "
            "readout step.")
    if max_truncation is not None and (
            not isinstance(max_truncation, Integral)
            or isinstance(max_truncation, bool) or max_truncation < 0):
        raise ValueError(
            "max_truncation must be a non-negative integer.")
    obstruction = certificate_obstruction(diagram)
    if obstruction is not None:
        raise ValueError(f"The bound does not apply: {obstruction}.")
    loop = next(
        box for box in diagram.boxes if isinstance(box, channel.Feedback))
    matrix = loop.arg.dilate().to_path()
    isometry = np.asarray(matrix.array, dtype=complex)
    memory = len(loop.mem.single())
    visible = len(loop.cod.single())
    loop_modes = slice(visible, visible + memory)
    block = isometry[:memory, loop_modes]
    qbar = max(matrix.creations, default=0)
    constant = (qbar + 1) * (
        np.sqrt(6 * qbar * (qbar + 1)) + qbar)
    tails = repeat((0, 0.)) if max_truncation is None \
        else truncation_errors(
            block, isometry[memory:, loop_modes].T, matrix.creations,
            max_truncation)
    burn_ins = count(1) if max_steps is None else range(1, max_steps)
    power, best = np.eye(memory), None
    for burn_in, (support, truncation) in zip(burn_ins, tails):
        power = block @ power
        singular = np.clip(
            np.linalg.svd(power, compute_uv=False), 0, 1)
        depth = float(4 * constant * np.sum(np.arcsin(singular) ** 2))
        if best is None or depth + truncation < sum(best[1:3]):
            best = (burn_in, depth, truncation, support)
        if depth + truncation <= tol or truncation >= tol:
            break
    burn_in, depth, truncation, support = best
    if depth + truncation > tol:
        cutoff = "" if max_truncation is None else (
            f" and the truncation error {truncation:.6g} for a photon"
            f" support of {support}")
        warnings.warn(
            f"tol={tol} is not certified within max_steps={max_steps}"
            f" and max_truncation={max_truncation}. At the best burn-in"
            f" k={burn_in}, the depth error is {depth:.6g}{cutoff}, so"
            " the certified tolerance is"
            f" {min(2., depth + truncation):.6g}.",
            UserWarning, stacklevel=3)
    return burn_in + 1


def fix(diagram, tol: float = 1e-6, max_chi: int = MAX_BOND_DIMENSION,
        max_steps: int = DEFAULT_MAX_STEPS, *, contractor=None,
        optimize=None):
    """
    Approximate the stationary state of a stateful diagram as a density
    matrix over its codomain.

    A diagram with a feedback loop has stream semantics through
    :meth:`unroll`, and approximate fixed-point semantics here. Both use
    the same open one-step process; the fixed-point semantics evolves an
    approximate stationary memory once, then discards the next memory and
    returns only the visible output.

    The depth comes from :meth:`unroll_certificate` — one contraction,
    certified within `tol` — whenever the bound applies to this diagram,
    a loop started in the vacuum.
    Loss is part of the diagram, so a lossy loop is certified through
    the same call with no extra input. Where the certificate does not
    apply, :meth:`power_fix` iterates instead, watching the distance
    between successive states, with a warning naming the
    :meth:`certificate_obstruction`. Where the transfer matrix fits in
    memory, :meth:`eigen_fix` is exact with no depth at all.

    Parameters:
        tol : The error the certified depth approximates the fixed point
            within, and the stopping distance of the fallback iteration.
        max_chi : The largest bond dimension a compressed contraction
            keeps: a bond past it is truncated down to `max_chi >= 2`,
            with a warning (`max_chi=1` raises when a wire of the codomain
            needs more than one dimension).
            The public `MAX_BOND_DIMENSION` of eight by default — what a
            laptop contracts in seconds. `None` contracts exactly,
            whatever that costs.
        max_steps : The maximum number of time steps, including the final
            readout. The public `DEFAULT_MAX_STEPS` is sixty-four.
        contractor : The contractor of the certified contraction, as
            in :meth:`~discopy.photonic.channel.Diagram.eval`. Given neither
            `contractor` nor `optimize`, Quimb with a
            ``HyperCompressedOptimizer`` compressing to `max_chi` unless
            `max_chi` is `None`; a `contractor` alone contracts exactly and
            ignores `max_chi`.
        optimize : The contraction path of the certified contraction,
            compressed to `max_chi` when it is a compressed ``cotengra``
            optimiser. The fallback iteration takes neither — see
            :func:`power_fix`.

    A delay whose loop block vanishes forgets its initial state after one
    step; the following step reads its stationary output. With loss on
    the loop, the stationary photon is lost half the time:

    >>> from discopy.photonic.channel import Diagram, qmode, qubit
    >>> from discopy.photonic import modes
    >>> delay = (modes.Create(1) @ qmode
    ...     >> Diagram.swap(qmode, qmode)
    ...     >> qmode @ modes.PhotonLoss(.5)).feedback(
    ...         mem=qmode, state=modes.Create(0))
    >>> fixed = delay.fix(tol=1e-6, max_chi=None)
    >>> assert np.allclose(fixed.density_matrix, [[.5, 0], [0, .5]])

    See :doc:`/notebooks/photonic/fixpoints` for the semantic diagram,
    agreement map and contraction planning.
    """

    check_fixpoint(diagram, tol, max_chi)
    if not isinstance(max_steps, Integral) \
            or isinstance(max_steps, bool) or max_steps < 2:
        raise ValueError(
            "max_steps must be at least 2: one burn-in step and one "
            "readout step.")
    if contractor is None and optimize is None:
        contractor = Quimb()
        optimize = None if max_chi is None else _seeded_optimiser()

    obstruction = certificate_obstruction(diagram)
    if obstruction is not None:
        warnings.warn(
            f"falling back on power_fix because {obstruction}: the "
            "stopping distance is observed rather than certified.",
            UserWarning, stacklevel=3)
        return power_fix(
            diagram, tol, max_steps=max_steps, max_chi=max_chi)
    depth = unroll_certificate(diagram, tol, max_steps)
    network = diagram.at_time(depth - 1)

    compressible = max_chi is not None and isinstance(
        optimize, (ReusableHyperCompressedOptimizer, HyperCompressedOptimizer))
    needed = max(network.truncation_dimensions(), default=1)
    if compressible and needed > max_chi:
        refuse_chi_one(needed, max_chi)
        warnings.warn(
            f"the contraction needs dimension {needed} but "
            f"max_chi={max_chi}: the result is an approximation with "
            "those bonds truncated down to max_chi.",
            UserWarning, stacklevel=3)
    result = network.eval(
        contractor=contractor,
        **({} if optimize is None else {"optimize": optimize}),
        **({"max_bond": max_chi} if compressible else {}))

    return backends.EvalResult(
        tensor.Box(
            "Result", tensor.Dim(1), result.tensor.cod, np.real_if_close(
                normalise(result.density_matrix, diagram.cod))),
        output_types=diagram.cod, state_type=backends.StateType.DM)


def power_fix(diagram, tol: float = 1e-3, n_steps: int = 1,
              max_steps: int = DEFAULT_MAX_STEPS,
              max_chi: int = MAX_BOND_DIMENSION):
    """
    The stationary state by plain power iteration: contract
    :meth:`at_time` at successive depths from `n_steps`, and stop when
    the distance between two successive density matrices falls below
    `tol` or `max_steps` is reached.

    This is the fallback of :meth:`fix` for the diagrams
    :meth:`unroll_certificate` does not cover — qubit or classical
    memories, boxes with no optical matrix. The criterion is observed
    rather than certified: a slowly mixing loop can move less than
    `tol` in one step while still far from its fixed point, and a
    periodic loop never converges at all, which is what the warning at
    `max_steps` reports.

    Parameters:
        tol : The distance between successive density matrices below
            which the iteration stops.
        n_steps : The depth the iteration starts from.
        max_steps : The depth at which it gives up and warns.
        max_chi : The largest bond dimension each contraction keeps,
            as in :meth:`fix`; a bond past it is truncated down to
            `max_chi >= 2` with a warning, once, at the first depth that
            truncates (`max_chi=1` raises when a wire of the codomain needs
            more than one dimension). Each
            depth is contracted with a fresh optimiser. `None` contracts
            exactly.
            Note a truncated contraction biases the very distances
            being watched, which is one more reason the criterion is
            not a certificate.

    There is no contractor to choose: every state is contracted with
    Quimb.

    >>> from discopy.photonic.channel import Diagram, qmode, qubit
    >>> from discopy.photonic.qubits import Ket, X, Z
    >>> loop = (X(1, 1, .25) >> Z(1, 2)).feedback(
    ...     mem=qubit, state=Ket(0))
    >>> result = loop.power_fix(1e-3)
    >>> assert np.allclose(
    ...     result.density_matrix,
    ...     loop.eigen_fix().density_matrix, atol=1e-2)
    """

    check_fixpoint(diagram, tol, max_chi)
    for name, value in {
            "n_steps": n_steps, "max_steps": max_steps}.items():
        if not isinstance(value, Integral) or isinstance(value, bool) \
                or value <= 0:
            raise ValueError(f"{name} must be a positive integer.")
    if n_steps > max_steps:
        raise ValueError(
            f"n_steps={n_steps} must not exceed max_steps={max_steps}.")
    warned = False

    def state_at(depth):
        nonlocal warned
        network = diagram.at_time(depth)
        needed = max(network.truncation_dimensions(), default=1)
        if max_chi is not None and needed > max_chi:
            refuse_chi_one(needed, max_chi)
            if not warned:
                warned = True
                warnings.warn(
                    f"the contraction needs dimension {needed} but "
                    f"max_chi={max_chi}: the result is an approximation "
                    "with those bonds truncated down to max_chi.",
                    UserWarning, stacklevel=4)
        result = network.eval(contractor=Quimb(), **(
            {} if max_chi is None else {
                "optimize": _seeded_optimiser(),
                "max_bond": max_chi}))
        return result, normalise(result.density_matrix, diagram.cod)

    def distance(left, right):
        if left.shape == right.shape:
            return np.linalg.norm(left - right)
        shape = tuple(max(*pair) for pair in zip(
            left.shape, right.shape))
        grow = [np.pad(array, [
            (0, target - dimension) for target, dimension
            in zip(shape, array.shape)]) for array in (left, right)]
        return np.linalg.norm(grow[0] - grow[1])

    _, previous = state_at(n_steps - 1)
    depth = n_steps
    result, current = state_at(depth)
    while distance(current, previous) >= tol and depth < max_steps:
        depth += 1
        previous = current
        result, current = state_at(depth)
    if distance(current, previous) >= tol:
        warnings.warn(
            f"power iteration did not converge to tol={tol} within "
            f"max_steps={max_steps}: the distance between the last two "
            f"states is {distance(current, previous):.2e}.",
            UserWarning, stacklevel=3)
    return backends.EvalResult(
        tensor.Box(
            "Result", tensor.Dim(1), result.tensor.cod,
            np.real_if_close(current)),
        output_types=diagram.cod, state_type=backends.StateType.DM)


def eigen_fix(diagram, tol: float = 1e-6,
              max_truncation: int = MAX_TRUNCATION):
    """
    The stationary state obtained by diagonalising the transfer matrix
    which one time step induces on the memory.

    This implements the method of Yu. A. Biriukov and I. V. Dyakonov,
    `Simulation of boson sampling with optical feedback
    <https://doi.org/10.48550/arXiv.2602.05566>`_, arXiv:2602.05566
    (2026): rather than iterating the loop, take the eigenvector of its
    one-step transfer channel at eigenvalue one.

    :meth:`one_step` opens the loop into a map from `memory` to
    `cod @ memory`; discarding one side or the other splits it into the
    **transfer** map on the memory and the **readout** onto `cod`. The
    eigenvector of the transfer map at eigenvalue one is the stationary
    memory, and feeding it through the readout gives the density matrix.

    Parameters:
        tol : The trace a truncation may lose before it is rejected.
        max_truncation : The cap of the cutoff search. The search starts
            at :meth:`truncation_dimensions`, the photon budget of a
            single step — a *lower* bound for a loop, since every step
            can add another photon, but a much better start than two —
            and doubles the cutoff of every optical memory wire until
            the truncation stops losing trace or the cap is reached,
            qubit and bit wires staying at two. The public
            `MAX_TRUNCATION` of thirty-two by default.

    Fresh photons enlarge the output memory, so it is projected back to
    the cutoff before diagonalising. Measuring the causality of that
    *projected* operator is the whole point: the unprojected transfer map
    only constrains its inputs, so it is causal at every cutoff and a
    search against it would always stop at the first guess.

    A truncation that still loses trace raises rather than returning a
    state it cannot justify, and so does a non-unique stationary memory
    rather than an arbitrary eigenvector.

    >>> from discopy.photonic.channel import Diagram, qmode, qubit
    >>> from discopy.photonic import modes
    >>> delay = (modes.Create(1) @ qmode
    ...     >> Diagram.swap(qmode, qmode)).feedback(
    ...         mem=qmode, state=modes.Create(0))
    >>> assert np.allclose(
    ...     delay.eigen_fix().density_matrix, [[0, 0], [0, 1]],
    ...     atol=1e-6)
    """

    check_fixpoint(diagram, tol, max_truncation)
    step = diagram.one_step()
    memory = step.cod[len(diagram.cod):]
    transfer = step >> channel.Discard(diagram.cod) @ diagram.id(memory)
    readout = step >> diagram.id(diagram.cod) @ channel.Discard(memory)

    def projected(cutoff):
        """The transfer tensor at `cutoff`, projected back down to it,
        and how much trace that projection loses."""
        dimensions = [
            cutoff if ob.inside[0].name == "mode" else 2
            for ob in memory.double()]
        truncated = transfer.double().to_tensor(dimensions)
        operator = truncated >> tensor.Diagram.tensor(*(
            core.EmbeddingTensor(source.inside[0], target)
            for source, target in zip(truncated.cod, dimensions)))
        discard = channel.Discard(transfer.dom).double().to_tensor(dimensions)
        return dimensions, operator, np.linalg.norm(
            (operator >> discard).eval().array - discard.eval().array)

    cutoff = min(
        max(transfer.truncation_dimensions()), max_truncation)
    dimensions, operator, residual = projected(cutoff)
    while residual > tol and cutoff < max_truncation:
        cutoff = min(2 * cutoff, max_truncation)
        dimensions, operator, residual = projected(cutoff)
    if residual > tol:
        raise ValueError(
            f"No cutoff below {max_truncation} truncates the transfer "
            f"map without losing trace (residual {residual} at "
            f"{cutoff}); the tail is too long for this method.")
    matrix = operator.eval().array.reshape(
        int(np.prod(dimensions, dtype=int)), -1)

    eigenvalues, eigenvectors = np.linalg.eig(matrix.T)
    precision = 100 * len(matrix) * np.finfo(float).eps \
        * max(1, np.linalg.norm(matrix))
    fixed = np.flatnonzero(abs(eigenvalues - 1) <= precision)
    if not fixed.size:
        raise ValueError(
            "The truncated transfer map has no stationary state; "
            "increase max_truncation or check that the channel is "
            "trace "
            "preserving.")
    if len(fixed) != 1:
        raise ValueError(
            "The stationary state is not unique "
            f"(fixed-space dimension {len(fixed)}).")
    state = eigenvectors[:, fixed[0]].reshape(dimensions)

    tensor_readout = readout.double().to_tensor(dimensions)
    memory_state = tensor.Box(
        "Stationary memory", tensor.Dim(1), tensor_readout.dom,
        normalise(state, transfer.cod, tol))
    return backends.EvalResult(
        tensor.Box(
            "Result", tensor.Dim(1), tensor_readout.cod, np.real_if_close(
                (memory_state >> tensor_readout).eval().array)),
        output_types=diagram.cod, state_type=backends.StateType.DM)
