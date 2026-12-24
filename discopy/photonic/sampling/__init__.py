"""
Overview
--------

Sampling the outputs of closed diagrams with feedback loops, tick after
tick: :meth:`~discopy.photonic.channel.Diagram.sample`.

Any such diagram is sampled by its :class:`Unravelling`, a quantum
trajectory: one tick runs :meth:`one_step` box by box on a :class:`CQState`,
a pure state of its quantum wires and definite values of its classical
ones. A box contracts its Kraus map into the state, linear optics through
the :func:`givens` decomposition of its mode matrix and anything else one
box of its Kraus map at a time; its environment and its classical outputs
are measured in the number basis, sampled and collapsed. Measurements,
classical boxes and classical control inside the loops, qubits and
photons with internal states are all sampled this way, at a cost
exponential in the number of quantum wires alive at once.

A passive diagram is sampled through its :class:`Interferometer`, a recurrent
linear-optical network: an interferometer on :math:`L + x` modes whose first
:math:`L` outputs are fed back into its first :math:`L` inputs one tick
later, while a product Fock state :math:`|q\\rangle` is injected into the
other :math:`x` inputs at every tick and the other :math:`x` outputs are
detected by photon-number-resolving detectors. The first :math:`L` modes are
the *loop*, the other :math:`x` are *external*. A loss channel of
transmissivity :math:`\\gamma` acts on every loop mode once per round trip,
and the detectors have efficiency :math:`\\eta`.

With the loop started in the vacuum, the state of the loop conditioned on the
detected history is pure and has a definite photon number: the input is a
product Fock state, the evolution is passive and the photons lost on the way
are sampled rather than traced out. One tick is then:

1. hold the :math:`N + |q|` photons of the loop and the injected photons in
   the modes they occupy,
2. measure the external outputs one at a time along a :class:`Sweep`: bring
   the output to a held mode by a chain of rotations, sample its photon
   number and collapse,
3. map the held modes left at the end onto the loop and sample how many
   photons each loop mode loses, collapsing again,
4. thin the detected pattern binomially, which is exact for inefficient
   detectors since loss before a number measurement is classical.

:meth:`Interferometer.sample` iterates this. With :math:`k` occupied external
inputs, a tick holds one vector of the :math:`(N + |q|)`-photon sector of at
most :math:`L + k + 1` modes, the vacuum inputs never enter and every
measured output leaves, and applies at most :math:`x (L + k)` rotations to
it, plus :math:`L (L - 1) / 2` to land on the loop. So its memory and time
are governed by the loop photon number :math:`N`, whose stationary mean is
:meth:`Interferometer.occupation`. Started from the vacuum, the loop forgets
its initial state at the rate certified by :meth:`Interferometer.burn_in`, so
the window sampled after that many ticks is within the requested total
variation distance of the stationary stream.

Partially distinguishable photons are sampled by colouring them: each
injected photon is in the internal state shared by all photons with
probability :math:`p`, the :attr:`Interferometer.indistinguishability`, and
in one of its own otherwise [RMC+18]_. Photons of different colours never
interfere, so each colour runs its own trajectory and the detectors record
the sum of their patterns. A photon of its own is a single-photon walk,
forgotten once it has left the loop.

A passive diagram, linear optics with losses and discards, is turned into
its :class:`Interferometer` by :meth:`Interferometer.from_diagram`: its
discards and losses are environment outputs, measured and forgotten.

The same trajectory step, with every outcome enumerated rather than sampled,
gives the exact joint distribution of a window in
:meth:`Interferometer.distribution`. Evolving a pure state through the part of
the circuit a measurement depends on, then measuring and collapsing, is the
progressive simulation of Novák et al. [NRM+25]_ for loop-based time-bin
interferometers; here the cut is the loop itself, whatever the
interferometer, and within a tick each external output is measured as soon
as the held modes reach it.

The same tick written with JAX is :meth:`Interferometer.kernel`, a
:class:`Kernel` with a cap on the loop photon number: it compiles, maps over
many trajectories, and differentiates in the mode matrix, the loss, the
efficiency and the indistinguishability. Every outcome it samples is
recorded, so that :meth:`Kernel.log_prob` replays a trajectory for the
score-function estimator of a gradient, and :meth:`Kernel.distribution`
replays every one of a small network for the exact gradient. JAX is an
optional dependency, outside the ``photonic`` extra: ``pip install jax``.

The code lives in four modules, each name re-exported here:
:mod:`~discopy.photonic.sampling.fock` for the Fock space, its linear optics
and its sources, :mod:`~discopy.photonic.sampling.interferometer` for
:class:`Interferometer` and :class:`Sweep`,
:mod:`~discopy.photonic.sampling.unravelling` for :class:`Unravelling` and
:class:`CQState`, and :mod:`~discopy.photonic.sampling.kernel` for
:class:`Kernel`, the only one that needs JAX.

Classes
-------

.. autosummary::
    :template: class.rst
    :nosignatures:
    :toctree:

    Interferometer
    Source
    Fock
    Coherent
    Thermal
    FockState
    Sweep
    Unravelling
    CQState
    Kernel

Functions
---------

.. autosummary::
    :template: function.rst
    :nosignatures:
    :toctree:

    complete
    observe
    levels
    sector
    position
    pairs
    twomode
    generator
    eliminate
    givens
    interfere
    rotate
    pad
    marginal
    collapse
    binomials
    rank
    expansion
    powers
    twomodes
    turn
    move
    givens_rotation
    safe_log
    choose
    choices

Example
-------

A delay line swaps the loop with the external mode, so it detects at every
tick the photon injected one tick earlier:

>>> delay = Interferometer([[0, 1], [1, 0]], loop=1, inputs=(1, ))
>>> delay.sample(ticks=3, seed=0)
[(0,), (1,), (1,)]
>>> delay.burn_in(1e-9)
1
>>> delay.occupation()
1.0

The kernel samples many trajectories at once, here two of three ticks:

>>> delay.kernel(cap=1).sample(ticks=3, shots=2).tolist()
[[[0], [1], [1]], [[0], [1], [1]]]

.. [RMC+18] J. J. Renema, A. Menssen, W. R. Clements, G. Triginer,
    W. S. Kolthammer and I. A. Walmsley, Efficient classical algorithm for
    boson sampling with partially distinguishable photons, PRL 120, 220502
    (2018).

.. [NRM+25] S. Novák, D. D. Roberts, A. Makarovskiy, R. García-Patrón and
    W. R. Clements, Boundaries for quantum advantage with single photons and
    loop-based time-bin interferometers, Quantum 9, 1915 (2025).
"""

from discopy.photonic.sampling.fock import (
    sector, encode, lookup, position, pairs, twomode, generator, eliminate,
    givens, interfere, rotate, FockState, pad, marginal, collapse, Source,
    Fock, Coherent, Thermal, Product, feeding, levels, complete, normalise)
from discopy.photonic.sampling.kernel import (
    binomials, rank, expansion, powers, twomodes, turn, move,
    givens_rotation, safe_log, Kernel, choose, choices)
from discopy.photonic.sampling.interferometer import (
    Sweep, Interferometer, merge)
from discopy.photonic.sampling.unravelling import (
    QUANTUM, CQState, observe, Unravelling)
