"""

Overview
--------

Implements classical-quantum channels.

Quantum channels are completely positive maps acting on
the doubled space :code:`H @ H` for a Hilbert space :code:`H`.
These can be initialised from the Kraus decomposition,
given as an :code:`diagram.Diagram` with domain :code:`H` and
codomain :code:`H @ E` for an auxiliary space :code:`E`,
called the environment, which is not observed.

Channels can moreover have a classical interface,
in the form of input :code:`bit` or :code:`mode` types.
The Kraus map is then given by an :class:`diagram.Diagram`
with domain :code:`H @ C` and codomain :code:`H @ C @ E`,
where the classical type :code:`C` represents
the classical inputs or outputs of the computation.
In the doubled picture, encoding or measuring a classical type
is implemented through instances of :class:`diagram.Spider`.

This module allows to build an arbitrary syntactic :class:`Diagram`
from instances of :class:`Channel`.
The :code:`Diagram.double` method returns an :class:`diagram.Diagram`,
whose tensor evaluation gives all the relevant statistics of the circuit.
A channel doubles into its Kraus map beside the conjugate, with the
environment bent round and shared:

>>> from discopy.photonic import modes
>>> double = hypergraph.Functor(lambda x: x.double(), lambda f: f.double(),
...                            dom=Diagram, cod=diagram.Diagram)
>>> loss = modes.PhotonLoss(.5)
>>> diagram.Diagram.Equation(diagram.Diagram.FunctorBox(
...     double, loss, name="double"), loss.double()
...     ).draw(figsize=(10, 4), doctest="docs/_static/photonic/doubling.png")

.. image:: /_static/photonic/doubling.png
    :align: center

Stateful channels
-----------------

A channel diagram is **stateful** when :meth:`Diagram.feedback` closes its
last outputs back into its last inputs, one time step later. The type carried
between two steps is the **memory**:

>>> loop = (modes.Create(1) @ qmode >> modes.MZI(.06, 0)).feedback(
...     mem=qmode, state=modes.Create(0))
>>> assert (loop.dom, loop.cod, loop.mem) == (Ty(), qmode, qmode)
>>> loop.draw(figsize=(4, 3), doctest="docs/_static/photonic/feedback.png")

.. image:: /_static/photonic/feedback.png
    :align: center

**Stream semantics.** :meth:`Diagram.one_step` opens the loops again into the
one-step process from :code:`dom @ mem` to :code:`cod @ mem`, and
:meth:`Diagram.unroll` plugs each loop's :attr:`Feedback.state` and
:attr:`Feedback.effect` in at the first and last time step. The boundary is
the memory wire only — the inputs and outputs of each tick stay open:

>>> assert (loop.state, loop.effect) == (modes.Create(0), Discard(qmode))
>>> assert loop.one_step() == loop.arg
>>> from discopy.drawing import side_by_side
>>> side_by_side(loop, loop.unroll(2), symbol="$\\\\mapsto$").draw(
...     figsize=(11, 4), doctest="docs/_static/photonic/unroll.png")

.. image:: /_static/photonic/unroll.png
    :align: center

The memory is a *delay*, which makes this the feedback of a monoidal stream
(Di Lavore, de Felice and Román, LICS 2022) rather than a trace (Katis,
Sabadini and Walters, 2002): the loop unrolls a step at a time instead of
being closed by a fixed point.

**Fixpoints.** That fixed point is the other semantics.
:meth:`Diagram.at_time` closes the loop for `n` steps and keeps only the last
output; :meth:`Diagram.fix` approximates the state it settles into by
contracting an unrolling, and :meth:`Diagram.eigen_fix` computes it by
diagonalising the transfer matrix of one step:

>>> import numpy as np
>>> measured = loop >> modes.NumberResolvingMeasurement(1)
>>> settled = measured.at_time(8).eval().prob_dist()
>>> fixed = measured.eigen_fix().prob_dist()
>>> assert max(abs(settled[k] - v) for k, v in fixed.items()) < 1e-6
>>> side_by_side(loop.at_time(2), symbol="").draw(
...     figsize=(6, 3), doctest="docs/_static/photonic/at_time.png")

.. image:: /_static/photonic/at_time.png
    :align: center

:meth:`Diagram.unroll_certificate` certifies a depth from the loop block of
the one-step optical matrix, loss channels included, and
:meth:`Diagram.power_fix` iterates where no bound applies.
:meth:`Diagram.truncation_dimensions` reads each wire's photon budget off the
diagram, which is where the cutoff search of :meth:`Diagram.eigen_fix` starts.

See :doc:`/notebooks/photonic/fixpoints` for what each of these returns, and
for
using them to simulate feedback boson sampling.

Types
-----

.. autosummary::
    :template: class.rst
    :nosignatures:
    :toctree:

    Ob
    Ty

Generators and diagrams
------------------------

.. autosummary::
    :template: class.rst
    :nosignatures:
    :toctree:

    Diagram
    Channel
    Doubled
    Measure
    Encode
    Discard
    Observable
    Feedback

Examples
--------

A Channel is initialised by its Kraus map from `dom` to `cod @ env`.

>>> from discopy.photonic.core import zx, zw, diagram
>>> from discopy.photonic import modes
>>> circ = (
...     modes.Phase(0.25) @
...     modes.BS @
...     modes.Phase(0.56) >>
...     modes.BS @ modes.BS
... ).get_kraus()
>>> channel = Channel(name="circuit", kraus=circ,\\
...                   dom=qmode ** 4, cod=qmode ** 4, env=diagram.Ty())

We can check that this channel is causal:

>>> import numpy as np
>>> discards = Discard(qmode ** 4)
>>> rhs = (channel >> discards).double().to_tensor().eval().array
>>> lhs = (discards).double().to_tensor().eval().array
>>> assert np.allclose(lhs, rhs)

We can calculate the probability of an input-output pair:

>>> state = Channel("state", zw.Create(1, 0, 1, 0))
>>> effect = Channel("effect", zw.Select(1, 0, 1, 0))
>>> prob = (state >> channel >> effect).double(\\
...     ).to_tensor().eval().array
>>> amp = (zw.Create(1, 0, 1, 0) >> circ >> zw.Select(1, 0, 1, 0)\\
...     ).to_tensor().eval().array
>>> assert np.allclose(prob, np.absolute(amp) ** 2)

We can check that the probabilities of a normalised state sum to 1:

>>> bell_state = Channel("Bell", diagram.Scalar(1/np.sqrt(2)) @ zx.Z(0, 2))
>>> from discopy.photonic.core.control import dual_rail
>>> dual_rail = Channel("2R", dual_rail(2))
>>> measure = Discard(qmode ** 3) @ Measure(qmode)
>>> setup = bell_state >> dual_rail >> channel >> measure
>>> assert np.isclose(sum(setup.double().to_tensor().eval().array), 1)

We can construct a lossy optical channel and compute its probabilities:

>>> eff = 0.95
>>> kraus = zw.W(2) >> zw.Endo(np.sqrt(eff)) @ zw.Endo(np.sqrt(1 - eff))
>>> loss = Channel(str(eff), kraus, dom=qmode, cod=qmode, env=diagram.mode)
>>> uniform_loss = loss.tensor(*[loss for _ in range(3)])
>>> lossy_channel = channel >> uniform_loss
>>> lossy_prob = (state >> lossy_channel >> effect).double(\\
...     ).to_tensor().eval().array
>>> assert np.allclose(lossy_prob, prob * (eff ** 2))

**Diagrams from Bosonic Operators**

:func:`~discopy.photonic.modes.from_bosonic_operator` creates
:class:`path` diagrams:

>>> from discopy.photonic.core.zw import Split, Select, Id
>>> from discopy.photonic.core.diagram import Mode
>>> from discopy.photonic.modes import Scalar, from_bosonic_operator
>>> d1 = from_bosonic_operator(
...     n_modes=2,
...     operators=((0, False), (1, False), (0, True)),
...     scalar=2.1
... )

>>> annil = Channel(
...     "annil", Split(2) >> Select(1) @ Id(Mode(1))
... )
>>> create = annil.dagger()

>>> d2 = Scalar(2.1) @ annil @ qmode >> \\
... qmode @ annil >> create @ qmode

>>> assert d1 == d2

We can map ZX diagrams to :class:`path` diagrams using
dual-rail encoding. For example, we can create a GHZ state:

>>> from discopy.symmetric import Equation
>>> from discopy.photonic.qubits import Z
>>> from discopy.photonic.modes import DualRail
>>> ghz = Z(0, 3)
>>> ghz_path = ghz.to_dual_rail()
>>> Equation(ghz >> DualRail(3), ghz_path, \\
... symbol="$\\\\mapsto$").draw(figsize=(10, 10), \\
... doctest="docs/_static/photonic/ghz_dr.svg")

.. image:: /_static/photonic/ghz_dr.svg
    :align: center

"""

from __future__ import annotations

from collections.abc import Sequence
from inspect import signature
from numbers import Integral

import numpy as np
from discopy import symmetric, hypergraph, messages
from discopy import cospan
from discopy.matrix import Quimb
from discopy.abc import (
    DelayCategory, FeedbackCategory)
from discopy.cat import Structural, category
from discopy.testable import no_strategy
from discopy.python import finset
from discopy.utils import export, factory_name
from discopy.photonic import backends, fixpoint, stateful
from discopy.photonic.fixpoint import (
    DEFAULT_MAX_STEPS, MAX_BOND_DIMENSION, MAX_TRUNCATION)
from discopy.photonic.core import diagram, control, path, zw
from discopy.photonic.core.diagram import hashable
from discopy.quantum import channel as quantum_channel
from discopy.photonic.sampling import Interferometer, Unravelling


class Ob(hypergraph.Wire):
    """Basic object: bit, mode, qubit or qmode"""

    classical = {
        "bit": "bit",
        "mode": "mode",
        "qubit": "bit",
        "qmode": "mode",
    }
    quantum = {
        "bit": "qubit",
        "mode": "qmode",
        "qubit": "qubit",
        "qmode": "qmode",
    }

    @property
    def is_classical(self):
        """Classical objects are :code:`bit` and :code:`mode`."""
        return self.name not in ["qubit", "qmode"]

    @property
    def single(self):
        """Maps :code:`qubit` to :code:`diagram.bit`
        and :code:`qmode` to :code:`diagram.mode`, keeping the delay, and
        any other object, which is classical, to itself.

        >>> assert qmode.delay().single() == diagram.Ty("mode").delay()
        >>> assert Ty("x").single() == diagram.Ty("x")
        """
        return diagram.Ty(self.classical.get(self.name, self.name)).delay(
            self.time_step)

    @property
    def double(self):
        """Maps :code:`qubit` to :code:`diagram.bit @ diagram.bit`
        and :code:`qmode` to :code:`diagram.mode @ diagram.mode`,
        keeping the delay.

        >>> assert qubit.delay().double() == diagram.Ty("bit", "bit").delay()
        """
        if self.is_classical:
            return diagram.Ty(self.name).delay(self.time_step)
        name = self.classical[self.name]
        return diagram.Ty(name, name).delay(self.time_step)


@category
class Ty(hypergraph.Ty):
    """Classical and quantum types."""

    Atom = Ob

    @classmethod
    def generator_strategy(cls, *, dom=None, cod=None):
        """
        Generate a bit, a mode, a qubit or a qmode.

        >>> from hypothesis import find
        >>> assert find(Ty.generator_strategy(), lambda x: True) == bit
        """
        # pylint: disable=unused-argument  # a channel type has one colour
        from hypothesis import strategies as st

        return st.sampled_from(("bit", "mode", "qubit", "qmode")).map(cls)

    def single(self):
        """Returns the diagram.Ty obtained by mapping
        :code:`qubit` to :code:`bit` and :code:`qmode` to :code:`mode`"""
        return diagram.Ty().tensor(*[ob.single for ob in self.inside])

    def double(self):
        """Returns the diagram.Ty obtained by mapping
        :code:`qubit` to :code:`bit @ bit`
        and :code:`qmode` to :code:`mode @ mode`"""
        return diagram.Ty().tensor(*[ob.double for ob in self.inside])

    @staticmethod
    def from_optyx(ty):
        """
        Get quantum types from core/diagram.Ty.
        """
        assert isinstance(ty, diagram.Ty)
        return Ty(*[Ob.quantum[ob.name] for ob in ty.inside])

    def needs_inflation(self) -> bool:
        """
        Diagrams with at least one :code:`qmode` need inflation.
        """
        return any(ob.name == "qmode" for ob in self.inside)

    def inflate(self, d) -> Ty:
        """
        Inflate the type.
        """
        return (mode**0).tensor(
                *(o**d if o.needs_inflation() else o for o in self)
        )


bit = Ty("bit")
mode = Ty("mode")
qubit = Ty("qubit")
qmode = Ty("qmode")


@category
class Diagram(stateful.Diagram, hypergraph.Diagram):
    """Classical-quantum circuits over qubits and optical modes"""

    ob = Ty

    waiting = DelayCategory.waiting.failing(messages.PHOTONIC_FEEDBACK)
    feedback_right = FeedbackCategory.feedback_right.failing(
        messages.PHOTONIC_FEEDBACK)

    @classmethod
    def environment(cls) -> dict:
        """
        The namespace of :class:`~discopy.testable.Serialisable` with the
        modules ``qubits``, ``modes`` and ``classical``, by which their gates
        print qualified, see :meth:`Channel.__str__`.

        The import is local because these modules import this one.

        >>> from discopy.photonic import qubits
        >>> env = Diagram.environment()
        >>> assert env["qubits"] is qubits
        >>> assert eval(str(qubits.Ket(0)), env) == qubits.Ket(0)
        """
        # pylint: disable-next=import-outside-toplevel  # they import this
        from discopy.photonic import classical, modes, qubits
        return {**super().environment(),
                "qubits": qubits, "modes": modes, "classical": classical}

    # pylint: disable=too-many-arguments
    def sample(self, ticks: int = 1, tol: float = 1e-3,
               indistinguishability: float = 1., seed=None,
               burn_in: int = None, cap: int = 4, shots: int = None,
               source=None) -> list:
        """
        Sample a diagram with feedback loops over `ticks` consecutive
        ticks, its inputs fed by `source` at every tick and its outputs
        measured: the photon numbers of its optical modes, the values of its
        qubits in the computational basis and those of its classical wires.
        The ticks are those of the stationary regime, after `burn_in` ticks
        from the initial state of the loops, unless `burn_in=0`.

        Parameters:
            ticks : The number of ticks recorded.
            tol : The total variation distance to the stationary regime
                that the certified burn-in of a passive diagram reaches.
            indistinguishability : For a passive diagram, the probability
                that a photon is in the internal state shared by all.
            seed : The seed of the random number generator.
            burn_in : The number of ticks discarded first, certified from
                `tol` for a passive diagram when not given.
            cap : The most photons an optical mode holds in an
                :class:`~discopy.photonic.sampling.Unravelling`.
            shots : The number of independent trajectories, from the same
                sampler; a list of them when given.
            source : The :class:`~discopy.photonic.sampling.Source` feeding the
                inputs, one mode per input:
                :class:`~discopy.photonic.sampling.Fock`,
                :class:`~discopy.photonic.sampling.Coherent`,
                :class:`~discopy.photonic.sampling.Thermal` or a tensor of
                them.

        **Passive diagrams** — beam splitters, phase shifters and any other
        linear optics, :class:`~discopy.photonic.modes.Create` boxes, photon
        loss and discards, on optical modes only, with loops starting in the
        vacuum — are sampled by their
        :class:`~discopy.photonic.sampling.Interferometer`: the loop is a Fock
        state evolved by the unitary of the step, each output measured as
        soon as the modes it depends on are, so a tick costs
        what the photons in the loop and the inputs cost, not what every
        mode would. Loss and discards are environment modes, measured and
        forgotten. The burn-in is certified within `tol`. Photons are
        partially distinguishable with `indistinguishability`, the model of
        Renema et al.: each photon is in a shared internal state with that
        probability and in one of its own otherwise.

        **Every other diagram** is sampled by its
        :class:`~discopy.photonic.sampling.Unravelling`, one box at a time on a
        pure state of the quantum wires and definite values of the classical
        ones:

        - linear optics is applied through the Givens decomposition of its
          mode matrix;
        - any other quantum box — a Kerr phase, ZW and ZX spiders, qubit
          gates — contracts its Kraus map, truncated to `cap` photons per
          optical mode;
        - a box with an environment, such as a loss or a discard, and a
          measurement have their environment or their classical outputs
          measured, sampled and collapsed: these are the quantum
          trajectories of the channel;
        - a classical box, a
          :class:`~discopy.photonic.classical.ClassicalFunction` or a random
          one, samples its outputs from its inputs, and a
          classically controlled box applies the box its values select;
        - photons with internal states are sampled on the diagram inflated
          to as many internal levels, the detectors adding up the counts.

        Its boundaries:

        - a postselection, or any box that is not trace preserving within
          a tick, raises, since it is not something a run can do;
        - a mode holding more than `cap` photons raises rather than
          truncate the state;
        - the burn-in is not certified and must be given;
        - `indistinguishability` is refused, give internal states instead,
          and so is a source feeding photons with internal states;
        - a tick is exponential in the number of quantum wires alive at
          once.

        A delay line detects at every tick the photon injected one tick
        earlier. From the vacuum loop the first tick detects nothing, the
        transient, and every tick of the stationary regime detects one
        photon:

        >>> from discopy.photonic.modes import Create
        >>> delay = (Create(1) @ qmode >> Diagram.swap(qmode, qmode)
        ...     ).feedback(state=Create(0))
        >>> delay.sample(ticks=3, burn_in=0, seed=0)
        [(0,), (1,), (1,)]
        >>> delay.sample(ticks=2, seed=0)
        [(1,), (1,)]

        The same delay line with its input left open, fed with coherent
        light:

        >>> from discopy.photonic.sampling import Coherent
        >>> fibre = Diagram.swap(qmode, qmode).feedback(state=Create(0))
        >>> fibre.sample(ticks=4, burn_in=0, seed=0, source=Coherent((1., )))
        [(0,), (1,), (0,), (2,)]

        A loop that measures its photon and re-injects it:

        >>> from discopy.photonic.modes import NumberResolvingMeasurement
        >>> from discopy.photonic.classical import CopyN
        >>> recycle = (NumberResolvingMeasurement(1) >> CopyN(2)
        ...     >> mode @ Encode(mode)).feedback(state=Create(1))
        >>> recycle.sample(ticks=2, burn_in=0, seed=0)
        [(1,), (1,)]
        >>> recycle.sample(ticks=1, burn_in=0, seed=0, shots=2)
        [[(1,)], [(1,)]]
        """
        sampler, burn_in = self.sampler(
            tol, indistinguishability, burn_in, cap, source)
        if shots is None:
            return sampler.sample(ticks, burn_in, seed)
        return [sampler.sample(ticks, burn_in, child)
                for child in np.random.SeedSequence(seed).spawn(shots)]

    def sampler(self, tol: float = 1e-3, indistinguishability: float = 1.,
                burn_in: int = None, cap: int = 4, source=None) -> tuple:
        """
        The sampler of :meth:`sample` and its burn-in: the
        :class:`~discopy.photonic.sampling.Interferometer` of a passive
        diagram,
        with the burn-in it certifies within `tol` unless `burn_in` is given,
        and the :class:`~discopy.photonic.sampling.Unravelling` of any other,
        with the `burn_in` given, both fed by `source`.
        """
        try:
            network = Interferometer.from_diagram(
                self, indistinguishability, source)
        except NotImplementedError as error:
            if indistinguishability != 1 or burn_in is None:
                raise NotImplementedError(
                    f"{error} Other diagrams are sampled by their "
                    "Unravelling, with an explicit burn_in and internal "
                    "states for distinguishable photons.") from error
            return Unravelling(self, cap, source), burn_in
        return network, network.burn_in(tol) if burn_in is None \
            else burn_in

    def at_time(self, n_steps: int) -> Diagram:
        """
        The process iterated with its output discarded; for a state, the
        output distribution after `n_steps + 1` ticks.

        `n_steps` counts iterations the way :meth:`unroll` counts
        unrollings, so `at_time(0)` is one tick.

        Every tick but the last is discarded *as it runs*, by unrolling
        `self >> Discard(cod)` rather than unrolling `self` and discarding
        afterwards. The network stays one memory wire wide instead of
        accumulating `n_steps` outputs to throw away, which is what
        :meth:`fix` contracts.

        The last tick is the `effect` of that unrolling, overridden at
        :meth:`unroll`: :meth:`one_step` with the memory discarded instead
        of the output, so it reads out rather than continuing.

        The diagram must be a state and so must every loop, i.e. each
        :attr:`Feedback.state` needs an empty domain rather than the open
        wire it defaults to.

        A loop that reprepares `Ket(0)` each tick reads out `Ket(0)` at
        every time, whatever its memory started as:

        >>> from discopy.photonic.qubits import Ket
        >>> source = (Discard(qubit) @ Ket(0) @ Ket(0)).feedback(
        ...     mem=qubit, state=Ket(1))
        >>> assert (source.at_time(2).dom, source.at_time(2).cod) \\
        ...     == (Ty(), qubit)
        >>> assert np.allclose(
        ...     source.at_time(2).eval().density_matrix, [[1, 0], [0, 0]])
        """
        if self.dom:
            raise ValueError(
                "at_time builds a state, so the diagram must have an empty "
                f"domain, got dom={self.dom}.")
        if not isinstance(n_steps, Integral) or isinstance(n_steps, bool) \
                or n_steps < 0:
            raise ValueError("n_steps must be a non-negative integer.")
        step = self.one_step()
        memory = step.cod[len(self.cod):]
        readout = step >> self.id(self.cod) @ Discard(memory)
        iterated = self.unroll(0, effect=Discard(memory)) if n_steps == 0 \
            else (self >> Discard(self.cod)).unroll(
                n_steps - 1, effect=readout)
        if iterated.dom:
            raise ValueError(
                "Every feedback loop needs a state, got an open memory of "
                f"type {iterated.dom}.")
        return iterated

    def check_fixpoint(self, tol: float = 1e-6, max_chi: int = None):
        """ See :func:`~discopy.photonic.fixpoint.check_fixpoint`. """
        return fixpoint.check_fixpoint(self, tol=tol, max_chi=max_chi)

    def normalisation(self):
        """
        The scalar ``self >> Discard(cod)``: run ``self`` and discard every
        output. For a state this is its trace, and it is the factor which
        rescales it to a causal one.

        >>> from discopy.photonic.qubits import Ket
        >>> assert np.isclose(Ket(0).normalisation(), 1)
        >>> assert np.isclose((Scalar(.5) @ Ket(0)).normalisation(), .25)

        There is no scalar to read off a process, only off a state, so a
        non-trivial domain is an error rather than a partial answer — plug
        it and the composite is a state again:

        >>> try:
        ...     Diagram.id(qubit).normalisation()
        ... except ValueError as error:
        ...     assert "provide a state over it" in str(error)
        >>> assert np.isclose((Ket(0) >> Diagram.id(qubit)).normalisation(), 1)
        """
        if self.dom != Ty():
            raise ValueError(
                f"normalisation is the trace of a state, but dom={self.dom};"
                " provide a state over it and take "
                "(state >> self).normalisation().")
        return (self >> Discard(self.cod)).double().to_tensor().eval().array

    def dilate(self):
        """
        The pure Kraus map of this channel diagram with every environment
        routed to the end of the codomain: a
        :class:`~discopy.photonic.core.diagram` diagram from `dom.single()` to
        `cod.single() @ env`.

        This is Stinespring dilation, layer by layer: a lossy channel is an
        isometry into system and environment followed by discarding the
        environment, and this returns the isometry with the environment
        left open. :class:`Discard` is the channel whose Kraus map is the
        identity and whose environment is everything, so discarded wires
        simply move to the end.

        The dilation of a loss channel is the beam splitter it is: one
        mode in, system and environment out, split by the transmissivity.

        >>> from discopy.photonic.modes import PhotonLoss
        >>> assert np.allclose(np.abs(np.asarray(
        ...     PhotonLoss(.8).dilate().to_path().array,
        ...     dtype=complex)) ** 2, [[.8, .2]])
        >>> assert Discard(qmode).dilate().cod == diagram.Ty("mode")

        The dilation of a pure diagram is its Kraus map:

        >>> from discopy.photonic.modes import BS
        >>> assert BS.dilate() == BS.get_kraus()
        """
        kraus, env = diagram.Id(self.dom.single()), diagram.Ty()
        for layer in self.to_staircases():
            (box, offset), = layer.inside[0].boxes_and_offsets
            left = layer.dom[:offset]
            right = layer.dom[offset + len(box.dom):]
            left, right = left.single(), right.single()
            if isinstance(box, Feedback):
                raise NotImplementedError(
                    "dilate is defined for diagrams without feedback "
                    "loops; call one_step first.")
            else:
                step, box_env = box.kraus, box.env
            kraus = kraus >> diagram.Id(left) @ step @ diagram.Id(
                right @ env)
            if box_env:
                kraus = kraus >> diagram.Id(
                    left @ box.cod.single()) @ diagram.Diagram.swap(
                        box_env, right @ env)
            env = env @ box_env
        return kraus

    def certificate_obstruction(self) -> str | None:
        """ See :func:`~discopy.photonic.fixpoint.certificate_obstruction`. """
        return fixpoint.certificate_obstruction(self)

    def unroll_certificate(
            self, tol: float = 1e-6, max_steps: int = None,
            max_truncation: int = None) -> int:
        """ See :func:`~discopy.photonic.fixpoint.unroll_certificate`. """
        return fixpoint.unroll_certificate(
            self, tol=tol, max_steps=max_steps, max_truncation=max_truncation)

    def truncation_dimensions(self) -> list[int]:
        """
        The dimension of every wire of the doubled codomain: how many
        occupations each output can carry, given the photon budget of the
        diagram.

        It is a property of the types and the light cone, not a search: the
        dimensions come from the propagation :meth:`to_tensor` already runs,
        so qubit and bit wires are always two and only optical modes cost
        anything to work out.

        The budget is *not* uniform, because a photon only reaches the wires
        downstream of where it enters:

        >>> from discopy.photonic import modes
        >>> chain = modes.Create(1) @ modes.Create(0) >> modes.BS
        >>> for _ in range(3):
        ...     tail = modes.Id(1) @ modes.Create(1) >> modes.BS
        ...     chain = chain >> modes.Id(len(chain.cod) - 1) @ tail
        >>> assert chain.truncation_dimensions() == [
        ...     2, 2, 3, 3, 4, 4, 5, 5, 5, 5]

        Every wire of that chain is beam-split to its neighbour, and still
        the last output holds four photons where the first holds one: each
        photon appears after the splitter before it, so it never reaches
        back. One cutoff for all of them over-allocates, and the eigensolve
        of :meth:`eigen_fix` is cubic in their product.
        """
        return [
            int(dimension.inside[0]) for dimension in self.double().to_tensor(
                [2] * len(self.dom.double())).cod]

    def fix(self, tol: float = 1e-6, max_chi: int = MAX_BOND_DIMENSION,
            max_steps: int = DEFAULT_MAX_STEPS, *, contractor=None,
            optimize=None):
        """ See :func:`~discopy.photonic.fixpoint.fix`. """
        return fixpoint.fix(
            self, tol=tol, max_chi=max_chi, max_steps=max_steps,
            contractor=contractor, optimize=optimize)

    def power_fix(self, tol: float = 1e-3, n_steps: int = 1,
                  max_steps: int = DEFAULT_MAX_STEPS,
                  max_chi: int = MAX_BOND_DIMENSION):
        """ See :func:`~discopy.photonic.fixpoint.power_fix`. """
        return fixpoint.power_fix(
            self, tol=tol, n_steps=n_steps, max_steps=max_steps,
            max_chi=max_chi)

    def eigen_fix(self, tol: float = 1e-6,
                  max_truncation: int = MAX_TRUNCATION):
        """ See :func:`~discopy.photonic.fixpoint.eigen_fix`. """
        return fixpoint.eigen_fix(self, tol=tol, max_truncation=max_truncation)

    def needs_inflation(self) -> bool:
        """
        If the domain or codomain need inflation,
        the diagram needs inflation.
        """
        return self.dom.needs_inflation() or self.cod.needs_inflation()

    def inflate(self, d):
        r"""Translates from an indistinguishable setting
        to a distinguishable one. For a map on :math:`F(\mathbb{C})`,
        obtain a map on :math:`F(\mathbb{C})^{\widetilde{\otimes} d}`."""
        assert isinstance(d, int), "Dimension must be an integer"
        assert d > 0, "Dimension must be positive"

        return hypergraph.Functor(
            lambda x: x.inflate(d),
            lambda f: f.inflate(d),
            dom=Diagram,
            cod=Diagram,
        )(self)

    def double(self):
        """Returns the diagram.Diagram obtained by
        doubling every quantum dimension
        and building the completely positive map."""
        return hypergraph.Functor(
            lambda x: x.double(), lambda f: f.double(),
            dom=Diagram, cod=diagram.Diagram
        )(self)

    @property
    def is_pure(self):
        """
        Check if the diagram is pure, i.e. it does not
        contain any discards or measures acting on quantum types,
        does not prepare quantum types from classical types,
        and has no :class:`CQMap`, which is given by its density matrix
        rather than a Kraus map.
        """
        are_layers_pure = []
        are_layers_classical = []
        for generator in self.boxes:
            if isinstance(generator, CQMap):
                return False

            if isinstance(generator, Feedback) and not all(
                part.is_pure for part in (
                    generator.arg, generator.state, generator.effect)
            ):
                return False

            # if we have a discard/measure
            # acting on quantum types, it's not pure
            if (
                isinstance(generator, (Discard, Measure)) and
                any(not ty.is_classical for ty in generator.dom.inside)
            ):
                return False
            if hasattr(generator, "env") and generator.env != diagram.Ty():
                return False

            # if we prepare quantum from classical types, it's not pure
            if (
                isinstance(generator, Encode) and
                any(ty.is_classical for ty in generator.dom.inside)
            ):
                return False

            # if we're mixing classical and quantum types, it's not pure
            are_layers_pure.append(
                any(ty.is_classical for ty in generator.cod.inside) or
                any(ty.is_classical for ty in generator.dom.inside) or
                isinstance(generator, Discard)
            )

            are_layers_classical.append(
                all(ty.is_classical for ty in generator.cod.inside) and
                all(ty.is_classical for ty in generator.dom.inside)
            )

        return not any(are_layers_pure) or all(are_layers_classical)

    def get_kraus(self):
        """
        Obtain the Kraus map of a pure circuit.
        """
        assert self.is_pure, "Cannot get a Kraus map of non-pure circuit"
        kraus_maps = [diagram.Id(self.dom.single())]
        for layer in self.to_staircases():
            (generator, offset), = layer.inside[0].boxes_and_offsets
            left = layer.dom[:offset]
            right = layer.dom[offset + len(generator.dom):]
            left = diagram.Ty().tensor(*[ty.single() for ty in left])
            right = diagram.Ty().tensor(*[ty.single() for ty in right])

            if isinstance(generator, Feedback):
                kraus_maps.append(
                    left @ generator.get_kraus() @ right
                )
            else:
                kraus_maps.append(
                    left @ generator.kraus @ right
                )

        if len(kraus_maps) == 1:
            return kraus_maps[0]
        return kraus_maps[0].then(
            *kraus_maps[1:]
        )

    def to_path(self, dtype: type = complex):
        """Returns the :class:`Matrix` normal form
        of a :class:`Diagram`, or a formal
        :class:`~discopy.photonic.core.path.Sum` of them for a sum of diagrams.
        In other words, it is the underlying matrix
        representation of a :class:`path` and :class:`modes` diagrams."""
        assert self.is_pure, "Diagram must be pure to convert to path."

        return hypergraph.Functor.below(path.Matrix[dtype])(
            ob_map=len,
            ar_map=lambda f: f.get_kraus().to_path(dtype),
            dom=Diagram, cod=path.Matrix[dtype],
        )(self)

    def decomp(self):
        """Decompose into the elementary generators of the ZX calculus."""
        return hypergraph.Functor(
            ob_map=lambda x: qubit**len(x),
            ar_map=lambda arr: arr.decomp(),
            cod=Diagram,
        )(self)

    def to_dual_rail(self):
        """Convert to dual-rail encoding."""

        assert self.is_pure, "Diagram must be pure to convert to dual rail."

        return hypergraph.Functor(
            ob_map=lambda x: qmode**(2*len(x)),
            ar_map=lambda arr: arr.dual_rail(),
            cod=Diagram,
        )(self.decomp())

    def to_pyzx(self):
        """Convert to PyZX circuit. The circuit must be a pure circuit."""
        assert self.is_pure, "Diagram must be pure for conversion."

        return self.get_kraus().to_pyzx()

    def eval(self, backend=None, contractor=None, **params):
        """
        Evaluate the diagram as an
        :class:`~discopy.photonic.backends.EvalResult`.

        Without a backend, contract the tensor network of the Kraus map of a
        pure diagram, or of the doubled diagram otherwise, with
        :meth:`tensor.Diagram.eval <discopy.tensor.Diagram.eval>`.

        Parameters:
            backend : An optional
                :class:`~discopy.photonic.backends.AbstractBackend`,
                e.g. :class:`~discopy.photonic.perceval.PercevalBackend`,
                which evaluates the diagram instead, given `params`.
            contractor : The contractor of the tensor network,
                :class:`~discopy.matrix.Quimb` by default.
            params : The other parameters of
                :meth:`tensor.Diagram.eval <discopy.tensor.Diagram.eval>`,
                e.g. ``optimize`` and, for a compressed contraction with
                Quimb, ``max_bond``.

        >>> from discopy.matrix import NumPy
        >>> from discopy.photonic.modes import Create, BS
        >>> result = (Create(1, 1) >> BS).eval(contractor=NumPy())
        >>> assert np.isclose(result.single_prob((2, 0)), .5)
        """
        if backend is not None:
            return backend.eval(self, **params)
        network = self.get_kraus().to_tensor() if self.is_pure\
            else self.double().to_tensor()
        return backends.EvalResult(
            network.eval(contractor=contractor or Quimb(), **params),
            output_types=self.cod, state_type=backends.StateType.AMP
            if self.is_pure else backends.StateType.DM)


@category
class Doubled(quantum_channel.Channel[diagram.Diagram]):
    """
    The classical-quantum channels of :mod:`~discopy.quantum.channel` over
    photonic diagrams, a dagger hypergraph category: what a :class:`Channel`
    doubles to, see :meth:`Channel.double`. A photonic diagram conjugates
    entrywise, its wires in the same order, so that is its
    :meth:`algebraic_conjugate`, and :meth:`double` mirrors it as every
    channel's conjugate half is.

    >>> from discopy.photonic.core.zw import Create
    >>> state = Doubled.double(Create(1))
    >>> assert state.to_tensor() == Create(1) @ Create(1).conjugate()
    >>> assert state.cod == Doubled.ob(quantum=diagram.mode)

    It draws no terms of its own: the laws of photonic channels are checked
    on :class:`Diagram`, which doubles into it.
    """
    strategy = no_strategy

    @classmethod
    def algebraic_conjugate(cls, f: diagram.Diagram) -> diagram.Diagram:
        return f.conjugate()

    @classmethod
    def double(cls, quantum: diagram.Diagram) -> Doubled:
        """
        The double of a photonic diagram, its entrywise conjugate mirrored.

        >>> from discopy.photonic.modes import BBS
        >>> f = Doubled.double(BBS(.25).get_kraus())
        >>> assert f.dom.double() == diagram.mode ** 4
        """
        return cls(quantum @ (
            cls.reverse(quantum.dom.r) >> quantum.conjugate()
            >> cls.reverse(quantum.cod)),
            cls.ob(quantum=quantum.dom), cls.ob(quantum=quantum.cod))


class Channel(Diagram, hypergraph.Box):
    """
    Channel initialised by its Kraus map, a free box of the same name when
    none is given.

    >>> f = Channel("f", dom=qubit, cod=bit @ qmode)
    >>> assert f.kraus == diagram.Box(
    ...     "f", diagram.bit, diagram.bit @ diagram.mode)
    """

    serialised_attrs = (
        "name", "kraus", "dom", "cod", "env", "is_dagger", "time_step")
    env = diagram.Ty()

    def __init__(
            self,
            name,
            kraus=None,
            dom=None,
            cod=None,
            env=diagram.Ty(),
            **params):
        if kraus is None:
            kraus = diagram.Box(name, dom.single(), cod.single() @ env)
        assert isinstance(kraus, diagram.Diagram)
        if dom is None:
            dom = Ty.from_optyx(kraus.dom)
        if cod is None:
            cod = Ty.from_optyx(kraus.cod)
        step = next(iter((dom @ cod).inside), Ob("bit")).time_step
        if step and (kraus.dom, kraus.cod) != (
                dom.single(), cod.single() @ env) and (
                kraus.dom.delay(step), kraus.cod.delay(step)) == (
                dom.single(), cod.single() @ env.delay(step)):
            kraus, env = kraus.delay(step), env.delay(step)
        assert kraus.dom == dom.single()
        assert kraus.cod == cod.single() @ env
        self.kraus = kraus
        self.env = env
        super().__init__(name, dom, cod, **params)

    semantic_attrs: tuple[str, ...] = ("kraus", )
    """
    The attributes besides :code:`name`, :code:`dom`, :code:`cod` and
    :code:`data` that decide what a channel computes, compared by
    :meth:`setoid`. A channel is initialised by its Kraus map, so that is
    every channel's; a subclass computing its own map from arguments of its
    own, e.g. a gate from its array, declares those instead.
    """

    def setoid(self):
        """
        Two channels are equal when they agree as boxes and on each of their
        :attr:`semantic_attrs`: what a channel computes is in none of
        :code:`name`, :code:`dom`, :code:`cod` or :code:`data` otherwise, so
        e.g. a conjugated gate equalled the gate it conjugates. A box built
        from the arguments of its constructor, e.g. a wait, is decided by them.

        >>> from discopy.photonic.modes import BBS
        >>> assert BBS(0.5) != BBS(0.5, is_conj=True)
        >>> assert BBS(0.5) == BBS(0.5)
        """
        if isinstance(self, Structural):
            return super().setoid()
        return super().setoid() + tuple(
            hashable(getattr(self, attr)) for attr in self.semantic_attrs)

    def __str__(self):
        """
        A gate of ``qubits``, ``modes`` or ``classical`` prints its
        constructor call qualified by its module, which
        :meth:`Diagram.environment` binds, any other channel as a box: a
        free one by its name. A drawing labels either by its name (next#809).

        >>> from discopy.photonic import qubits, modes
        >>> f = Channel("f", dom=qmode, cod=qmode)
        >>> print(qubits.Ket(0) >> qubits.H(), "|", modes.PhotonLoss(.5) >> f)
        qubits.Ket(0) >> qubits.H() | modes.PhotonLoss(0.5) >> f
        >>> assert modes.PhotonLoss(.5).name == "Loss(0.5)"
        """
        module = type(self).__module__.removeprefix("discopy.photonic.")
        return repr(self).removeprefix("photonic.")\
            if module in ("qubits", "modes", "classical")\
            else hypergraph.Box.__str__(self)

    def atoms(self) -> list:
        """
        A gate names no generator: its string is a constructor call.
        Any other channel has the atoms of a box.

        >>> from discopy.photonic import qubits
        >>> assert qubits.Ket(0).atoms() == []
        >>> f = Channel("f", dom=qmode, cod=qmode)
        >>> assert f in f.atoms()
        """
        return [] if str(self) == repr(self).removeprefix("photonic.")\
            else hypergraph.Box.atoms(self)

    def double(self):
        """
        The action of the channel as a CP map on the doubled space, an arrow
        of :class:`Doubled`, i.e. a channel of :mod:`~discopy.quantum.channel`
        over photonic diagrams: the double of its Kraus map with the
        environment discarded, between the wires of its domain, each
        classical one encoded, and those of its codomain, each classical one
        measured.

        It is built with the Kraus map beside its entrywise conjugate, in
        the same order, so that the reversal the mirror needs is fused
        into the one relabelling at each boundary, which pairs each wire
        with its conjugate, and the doubled channel costs no layer more.

        >>> from discopy.photonic.core import zx
        >>> kraus = zx.Z(1, 1, .25)
        >>> assert Channel("Z", kraus).double()\\
        ...     == Doubled.double(kraus).to_tensor()
        >>> assert Measure(qubit).double()\\
        ...     == Doubled.measure(diagram.bit).to_tensor()

        It evaluates as the doubled channel of :class:`Doubled`:

        >>> import numpy as np
        >>> from discopy.photonic.modes import MZI, PhotonLoss
        >>> for f in (MZI(.25, .5), PhotonLoss(.5), Discard(qmode @ qmode)):
        ...     cpm = Doubled.double(f.kraus) >> Doubled.id(Doubled.ob(
        ...         quantum=f.cod.single())) @ Doubled.discard(
        ...         Doubled.ob(quantum=f.env))
        ...     assert np.allclose(*(d.to_tensor().eval().array for d in (
        ...         f.double(), Channel.mirror(
        ...             f.dom.single(), diagrammatic=True)
        ...         >> cpm.to_tensor()
        ...         >> Channel.mirror(
        ...             f.cod.single(), diagrammatic=True).dagger())))
        """
        def wires(ty, decohere):
            return diagram.Id().tensor(*(
                (decohere(ob.single) if ob.is_classical else Doubled.id(
                    Doubled.ob(quantum=ob.single))).to_tensor()
                for ob in ty.inside))

        cod, env = map(quantum_channel.wires, (self.cod.single(), self.env))
        m, k = len(cod), len(env)
        pairs = [x for i in range(m) for x in (i, m + k + i)]
        envs = list(range(m, m + k)) + list(range(2 * m + k, 2 * m + 2 * k))
        bottom = diagram.Diagram.permutation(
            pairs + envs, 2 * (cod + env))\
            >> diagram.Id(diagram.Ty().tensor(*(x @ x for x in cod)))\
            @ diagram.Diagram.spiders(2, 0, self.env)
        return wires(self.dom, Doubled.encode)\
            >> self.mirror(self.dom.single())\
            >> self.kraus @ self.kraus.conjugate() >> bottom\
            >> wires(self.cod, Doubled.measure)

    @staticmethod
    def mirror(single: diagram.Ty, diagrammatic=False) -> diagram.Diagram:
        """
        The relabelling from the wires of ``single`` each beside its
        conjugate to all of them then all their conjugates, in the same
        order, or mirrored as in :meth:`Doubled.double` if
        ``diagrammatic``, as :meth:`~discopy.tensor.Tensor.conjugate` is.

        >>> x = diagram.mode
        >>> assert Channel.mirror(x @ x, diagrammatic=True).dagger()\\
        ...     == diagram.Diagram.permutation([0, 3, 1, 2], x ** 4)
        """
        n = len(single)
        conjugates = range(2 * n - 1, 0, -2) if diagrammatic\
            else range(1, 2 * n, 2)
        return diagram.Diagram.permutation(
            list(range(0, 2 * n, 2)) + list(conjugates),
            [x for x in quantum_channel.wires(single) for _ in "xx"])

    def rebuild(self, **changes):
        """
        The channel with some fields changed, its Kraus map delayed with it:
        a constructor that takes the Kraus map is given it delayed, and one
        that builds it from arguments of its own, at time step zero, has it
        delayed once built (next#747).

        >>> from discopy.photonic.qubits import Z
        >>> f = Channel("f", dom=qubit, cod=bit)
        >>> assert f.delay().kraus == f.kraus.delay()
        >>> assert Z(1, 2).delay().kraus == Z(1, 2).kraus.delay()
        """
        step = changes.get("time_step", self.time_step) - self.time_step\
            if isinstance(self.time_step, int) else 0
        if step and "kraus" in signature(type(self).__init__).parameters:
            changes = {"kraus": self.kraus.delay(step),
                       "env": self.env.delay(step)} | changes
        return super().rebuild(**changes)

    def dagger(self):
        """
        The adjoint of the channel as a CP map, :math:`\\rho \\mapsto
        \\sum_i K_i^\\dagger \\rho K_i`: its Kraus map is the dagger of
        the Kraus map with the environment bent back by a cap, so that it
        is again a map to the domain and the environment. It is the channel
        with :code:`is_dagger` flipped, so that the dagger of a dagger is the
        channel of the same class it started from, built again from its
        arguments when its constructor takes no Kraus map (next#810).

        >>> from discopy.photonic.modes import PhotonLoss
        >>> loss = PhotonLoss(.1)
        >>> assert np.allclose(
        ...     loss.dagger().double().to_tensor().eval().array,
        ...     loss.double().dagger().to_tensor().eval().array)
        >>> assert loss.dagger().dagger() == loss
        >>> assert Measure(qubit).dagger().dagger() == Measure(qubit)
        """
        if "kraus" not in signature(type(self).__init__).parameters:
            return self.rebuild(
                dom=self.cod, cod=self.dom, is_dagger=not self.is_dagger)
        return self.rebuild(
            dom=self.cod, cod=self.dom, is_dagger=not self.is_dagger,
            kraus=self.dagger_kraus(), env=self.env)

    def dagger_kraus(self) -> diagram.Diagram:
        """
        The Kraus map of the dagger, see :meth:`dagger`: the dagger of the
        Kraus map, the environment bent back by a cap.

        >>> from discopy.photonic.modes import PhotonLoss
        >>> loss = PhotonLoss(.5)
        >>> assert loss.dagger().kraus == loss.dagger_kraus()
        >>> assert loss.dagger_kraus().dom == qmode.single()

        It is taken at time step zero then delayed, as a box of the Kraus map
        may dagger to a box of time step zero, e.g. a ``zw.Create``.

        >>> from discopy.photonic.modes import Create
        >>> assert Create(1).delay().dagger() == Create(1).dagger().delay()
        """
        step = self.time_step or 0
        cod, env = self.cod.single().delay(-step), self.env.delay(-step)
        kraus = self.kraus.delay(-step).dagger()
        return (cod @ diagram.Diagram.spiders(0, 2, env)
                >> kraus @ env).delay(step)

    @classmethod
    def construct(cls, fields: dict):
        """
        The channel of some fields: one whose constructor builds its own
        Kraus map from arguments of its own is built undaggered when it is a
        dagger, and its map daggered once built, so that a dagger loads its
        tree (next#731, #810). Its Kraus map, and its environment unless it
        forwards keywords, are not passed: it derives them, e.g. a ket.

        >>> from discopy.utils import dumps, loads
        >>> assert loads(dumps(Measure(qubit).dagger())) == Measure(
        ...     qubit).dagger()
        """
        takes = signature(cls.__init__).parameters
        forwards = any(
            param.kind == param.VAR_KEYWORD for param in takes.values())
        derived = {"kraus"} if forwards else {"kraus", "env"}
        fields = {key: value for key, value in fields.items()
                  if key not in derived or key in takes}
        dagger = fields.get("is_dagger")\
            and "kraus" not in takes and "is_dagger" not in takes
        box = super().construct(fields | {
            "dom": fields["cod"], "cod": fields["dom"], "is_dagger": False}
            if dagger else fields)
        if box.time_step and "kraus" not in takes and (
                not (box.dom @ box.cod).inside
                or box.kraus.dom @ box.kraus.cod[:len(box.cod)]
                != box.dom.single() @ box.cod.single()):
            box.kraus = box.kraus.delay(box.time_step)
            box.env = box.env.delay(box.time_step)
        if dagger:
            box.kraus, box.dom, box.cod, box.is_dagger = (
                box.dagger_kraus(), box.cod, box.dom, True)
            box.inside = (box.Layer(box, normalise=False), )
        return box

    def decomp(self):
        """Image of a generator under :meth:`Diagram.decomp`."""
        raise NotImplementedError(
            "Decomposition is only implemented for ZX channels."
        )

    def dual_rail(self):
        """Image of a generator under :meth:`Diagram.to_dual_rail`."""
        raise TypeError(
            "Only ZX channels can be converted to dual rail."
            )

    def lambdify(self, *symbols, **kwargs):
        """
        The channel as a function of ``symbols``, substituted in its Kraus
        map: a channel with no free symbols is returned as it is. The result
        is a plain :class:`Channel` that keeps the name: the parametrised
        boxes, e.g. :class:`modes.Phase`, have a ``lambdify`` of their
        own.

        >>> from sympy.abc import phi
        >>> from discopy.photonic.modes import Phase
        >>> channel = Phase(phi).inflate(2)
        >>> assert not channel.lambdify(phi)(.25).free_symbols
        >>> assert not channel.subs((phi, .25)).free_symbols
        """
        if not self.kraus.free_symbols:
            return lambda *xs: self
        kraus = self.kraus.lambdify(*symbols, **kwargs)
        return lambda *xs: Channel(
            self.name, kraus(*xs), self.dom, self.cod, self.env)

    def subs(self, *args) -> Diagram:
        syms, exprs = zip(*args)
        return self.lambdify(*syms)(*exprs)

    @property
    def free_symbols(self):
        """ The symbols of the box's data and of its Kraus map. """
        return super().free_symbols | self.kraus.free_symbols

    def grad(self, var, **params):
        """
        Gradient with respect to :code:`var`, zero for a box that does not
        depend on it: a box that does needs a gradient of its own.
        """
        # pylint: disable=unused-argument  # the signature of Diagram.grad
        if var not in self.free_symbols:
            return self.Sum((), self.dom, self.cod)
        raise NotImplementedError(
            f"{type(self).__name__} does not support grad")

    def inflate(self, d):
        r"""Translates from an indistinguishable setting
        to a distinguishable one. For a map on :math:`F(\mathbb{C})`,
        obtain a map on :math:`F(\mathbb{C})^{\widetilde{\otimes} d}`."""

        kraus = self.kraus.inflate(d) if self.needs_inflation() \
            else self.kraus
        cod = self.cod.inflate(d)
        return Channel(
            name=self.name + f"^{d}",
            kraus=kraus,
            dom=self.dom.inflate(d),
            cod=cod,
            env=kraus.cod[len(cod.single()):],
        )


@Diagram.extend
class Spider(hypergraph.Spider, Channel):
    """
    Spider as a channel.
    """

    def __init__(self, n_legs_in: int, n_legs_out: int, typ: Ty, data=None,
                 is_dagger=False, **params):
        super().__init__(
            n_legs_in, n_legs_out, typ, data=data, is_dagger=is_dagger,
            **params)
        self.kraus = diagram.Spider(
            n_legs_in, n_legs_out, typ.single()
        )
        self.env = diagram.Ty()


@Diagram.extend
class Sum(symmetric.Diagram.Sum, Diagram):
    """
    Formal sum of photonic channel diagrams
    """

    def double(self):
        r"""
        The doubling of a coherent sum :math:`\sum_i f_i` is
        :math:`\sum_{i, j} f_i \otimes \overline{f_j}`, cross terms included:
        the doubling of the channel whose Kraus map is :meth:`get_kraus`,
        which reads the sum the same way. A sum with an impure term has no
        Kraus map, and refuses.

        >>> from discopy.photonic.modes import Create, Scalar
        >>> bell = (Create(1, 0, 1, 0) + Create(0, 1, 0, 1)) @ Scalar(.5 ** .5)
        >>> rho = bell.double().to_tensor().eval().array
        >>> assert np.allclose(rho[1, 1, 0, 0, 1, 1, 0, 0], .5)
        >>> assert np.allclose(rho[1, 0, 0, 1, 1, 0, 0, 1], .5)
        """
        return Channel(
            str(self), self.get_kraus(), self.dom, self.cod).double()

    def grad(self, var, **params):
        """Gradient with respect to :code:`var`."""
        if var not in self.free_symbols:
            return self.Sum((), self.dom, self.cod)
        return sum(term.grad(var, **params) for term in self.terms)

    def get_kraus(self):
        return diagram.Diagram.Sum(
            [term.get_kraus() for term in self.terms],
            self.dom.single(), self.cod.single())


class CQMap(Diagram, hypergraph.Box):
    """
    Channel initialised by its Density matrix.
    """

    serialised_attrs = (
        "name", "density_matrix", "dom", "cod", "is_dagger", "time_step")

    def __init__(self, name, density_matrix, dom, cod, **params):
        assert isinstance(density_matrix, diagram.Diagram)
        assert density_matrix.dom == dom.double()
        assert density_matrix.cod == cod.double()

        self.density_matrix = density_matrix
        super().__init__(name, dom, cod, **params)

    __str__, atoms = Channel.__str__, Channel.atoms
    semantic_attrs: tuple[str, ...] = ("density_matrix", )

    def setoid(self):
        """
        The density matrix is the whole of what a `CQMap` means and is in no
        other component, so two of them with one name, `dom` and `cod` were
        equal, e.g. every `classical.BinaryMatrix`, all named
        `"LogicalMatrix"`.

        >>> from discopy.photonic.classical import BinaryMatrix
        >>> identity, swap = ([[1, 0], [0, 1]], [[0, 1], [1, 0]])
        >>> assert BinaryMatrix(identity) != BinaryMatrix(swap)
        >>> assert BinaryMatrix(identity) == BinaryMatrix(identity)
        """
        return super().setoid() + tuple(
            hashable(getattr(self, attr)) for attr in self.semantic_attrs)

    @property
    def free_symbols(self):
        """ The symbols of the box's data and of its density matrix. """
        return super().free_symbols | self.density_matrix.free_symbols

    grad = Channel.grad

    def double(self):
        return self.density_matrix

    def rebuild(self, **changes):
        """
        The map with some fields changed, its density matrix delayed with
        it, as that of a :meth:`Channel.rebuild` is (next#747).

        >>> from discopy.photonic.classical import Not
        >>> f = CQMap("f", diagram.Spider(1, 1, diagram.bit), bit, bit)
        >>> assert f.delay().density_matrix == f.density_matrix.delay()
        >>> assert Not().delay().dom == bit.delay()
        """
        step = changes.get("time_step", self.time_step) - self.time_step\
            if isinstance(self.time_step, int) else 0
        if step and "density_matrix" in signature(
                type(self).__init__).parameters:
            changes = {
                "density_matrix": self.density_matrix.delay(step)} | changes
        return super().rebuild(**changes)

    def dagger(self):
        """
        The map with :code:`is_dagger` flipped and its density matrix
        daggered, so that the dagger of a dagger is the map it started from,
        e.g. a :class:`classical.Not` (next#810).

        >>> from discopy.photonic.classical import Not
        >>> assert isinstance(Not().dagger(), Not)
        >>> assert Not().dagger().dagger() == Not()
        """
        if "density_matrix" not in signature(type(self).__init__).parameters:
            return self.rebuild(
                dom=self.cod, cod=self.dom, is_dagger=not self.is_dagger)
        return self.rebuild(
            dom=self.cod, cod=self.dom, is_dagger=not self.is_dagger,
            density_matrix=self.dagger_density_matrix())

    def dagger_density_matrix(self) -> diagram.Diagram:
        """
        The density matrix of the dagger, taken at time step zero then
        delayed, as for :meth:`Channel.dagger_kraus`.

        >>> from discopy.photonic.classical import Not
        >>> assert Not().delay().dagger_density_matrix()\\
        ...     == Not().dagger_density_matrix().delay()
        """
        step = self.time_step or 0
        return self.density_matrix.delay(-step).dagger().delay(step)

    @classmethod
    def construct(cls, fields: dict):
        """
        The map of some fields, built undaggered and its density matrix
        daggered once built when its constructor builds that matrix itself,
        as for a :meth:`Channel.construct`.

        >>> from discopy.photonic.classical import Not
        >>> from discopy.utils import dumps, loads
        >>> assert loads(dumps(Not().dagger())) == Not().dagger()
        """
        takes = signature(cls.__init__).parameters
        if "density_matrix" not in takes:
            fields = {key: value for key, value in fields.items()
                      if key != "density_matrix"}
        dagger = fields.get("is_dagger")\
            and "density_matrix" not in takes and "is_dagger" not in takes
        box = super().construct(fields | {
            "dom": fields["cod"], "cod": fields["dom"], "is_dagger": False}
            if dagger else fields)
        if box.time_step and "density_matrix" not in takes and (
                not (box.dom @ box.cod).inside
                or box.density_matrix.dom @ box.density_matrix.cod
                != box.dom.double() @ box.cod.double()):
            box.density_matrix = box.density_matrix.delay(box.time_step)
        if dagger:
            box.density_matrix, box.dom, box.cod, box.is_dagger = (
                box.dagger_density_matrix(), box.cod, box.dom, True)
            box.inside = (box.Layer(box, normalise=False), )
        return box

    def inflate(self, d):
        r"""
        Translates from an indistinguishable setting
        to a distinguishable one. For a map on
        :math:`F(\mathbb{C}^d)`,
        obtain a map on :math:`F(\mathbb{C})^{\widetilde{\otimes} d}`.
        """
        def interleave(ty, inflated):
            perm = []
            for ob in ty:
                n = len(perm)
                perm += [n + i + j * d for i in range(d) for j in (0, 1)]\
                    if ob.needs_inflation() else range(n, n + len(ob.double()))
            return diagram.Diagram.permutation(perm, inflated)

        density_matrix = self.density_matrix.inflate(d)\
            if self.needs_inflation() else self.density_matrix
        return CQMap(
            name=self.name + f"^{d}",
            density_matrix=interleave(self.dom, density_matrix.dom).dagger()
            >> density_matrix >> interleave(self.cod, density_matrix.cod),
            dom=self.dom.inflate(d),
            cod=self.cod.inflate(d)
        )


@Diagram.extend
class Permutation(hypergraph.Permutation, Channel):
    """
    Permutation of the wires of a channel diagram: plumbing, with no Kraus
    map of its own, initialised as a box the way :class:`Swap` is.
    """

    def __init__(self, dom, perm):
        self.perm = finset.Permutation(
            perm if isinstance(perm, Sequence) else self.perm, len(dom))
        cod = dom[:0].tensor(*(dom[i] for i in self.perm))
        name = f"Permutation({list(self.perm)})"
        hypergraph.Box.__init__(
            self, name, dom, cod, drawing_name=name, draw_as_wires=True,
            draw_as_permutation=True, permutation_indices=tuple(self.perm))

    @property
    def kraus(self):
        """ The permutation of the single wires, a pure channel. """
        return diagram.Permutation(self.dom.single(), self.perm)

    def dagger(self):
        return type(self)(self.cod, self.perm.dagger())


@Diagram.extend
class Swap(Permutation, hypergraph.Swap, Channel):
    def __init__(self, left, right):
        hypergraph.Swap.__init__(self, left, right)

    dagger = hypergraph.Swap.dagger


@Diagram.extend
class Feedback(stateful.Feedback, Diagram):
    """
    A feedback loop connecting the last `mem` outputs of a channel diagram
    back to its last `mem` inputs, one time step later.

    See :class:`~discopy.photonic.core.diagram.Feedback`; doubling the loop
    gives
    the loop of the doubled diagram, so `double` and `unroll` commute.

    The one boundary with a natural default is the effect: discarding is the
    unique causal effect on a channel, so :meth:`default_effect` is
    :class:`Discard` while :meth:`default_state` stays the open wire.

    Example
    -------
    The feedback of `CNOT >> SWAP` unrolls to a ladder of CNOT gates,
    here with the plus state as initial state and the output memory
    discarded by default; doubling commutes with unrolling, up to composing
    adjacent permutations (rel-int/discopy-next#301):

    >>> from discopy.photonic.qubits import Z, X, Scalar, Ket
    >>> cnot = Z(1, 2) @ qubit >> qubit @ X(2, 1) @ Scalar(2 ** 0.5)
    >>> ladder = (cnot >> Diagram.swap(qubit, qubit)).feedback(
    ...     state=Ket("+"))
    >>> assert ladder.effect == Discard(qubit)
    >>> assert ladder.unroll(1).double().merge_layers()\\
    ...     == ladder.double().unroll(1).merge_layers()
    """
    @classmethod
    def default_effect(cls, mem) -> Diagram:
        """
        :class:`Discard` on `mem`, the unique causal effect.

        >>> from discopy.photonic.modes import Create
        >>> wait = Diagram.swap(qmode, qmode).feedback(state=Create(0))
        >>> assert wait.dom == wait.cod == wait.mem == qmode
        >>> assert wait.state == Create(0)
        >>> assert wait.effect == Discard(qmode)
        """
        return Discard(mem)

    grad = Channel.grad

    def double(self):
        """The feedback loop of the doubled diagram."""
        return Diagram.double(self.arg).feedback(
            mem=self.mem.double(), state=Diagram.double(self.state),
            effect=Diagram.double(self.effect))

    def get_kraus(self):
        """The feedback loop of the Kraus map."""
        return Diagram.get_kraus(self.arg).feedback(
            mem=self.mem.single(), state=Diagram.get_kraus(self.state),
            effect=Diagram.get_kraus(self.effect))

    def inflate(self, d):
        return Diagram.inflate(self.arg, d).feedback(
            mem=self.mem.inflate(d), state=Diagram.inflate(self.state, d),
            effect=Diagram.inflate(self.effect, d))


class Measure(Channel):
    """Measuring a qubit or qmode corresponds to
    applying a 2 -> 1 spider in the doubled picture.

    >>> dom = qubit @ bit @ qmode @ mode
    >>> print(dom.single())
    bit @ bit @ mode @ mode
    >>> assert Measure(dom).double().cod == dom.single()
    """
    draw_as_measures = True

    serialised_attrs = ("dom", "cod", "is_dagger", "time_step")

    def __init__(self, dom, cod=None, **params):
        cod = Ty(*[Ob(Ob.classical[ob.name], time_step=ob.time_step)
                   for ob in dom.inside]) if cod is None else cod
        kraus = diagram.Id(dom.single())
        super().__init__(
            name="Measure", kraus=kraus, dom=dom, cod=cod, **params)

    def inflate(self, d):
        r""" A specific choice of inflation for the Measure channel.
        The diagram discards the internal states and measures
        the number of photons in the modes. Only qmodes are inflated.
        The bit, qubit and mode are not inflated.
        """
        gather = CQMap("Gather photons", zw.Add(d), mode ** d, mode)
        return diagram.Diagram.tensor(*[
            Measure(ob ** d) >> gather if ob.needs_inflation()
            else Measure(ob) for ob in self.dom
        ])


class Encode(Channel):
    """Encoding a bit or mode corresponds to
    applying a 1 -> 2 spider in the doubled picture.

    >>> dom = qubit @ bit @ qmode @ mode
    >>> assert len(Encode(dom).double().cod) == 8
    """
    draw_as_measures = True

    serialised_attrs = (
        "dom", "internal_states", "cod", "is_dagger", "time_step")

    def __init__(self,
                 dom,
                 internal_states: tuple[list[int]] = None):
        cod = Ty(*[Ob(Ob.quantum[ob.name], time_step=ob.time_step)
                   for ob in dom.inside])
        kraus = diagram.Id(dom.single())
        if internal_states is not None:
            if not isinstance(internal_states, tuple):
                internal_states = (internal_states,)
            assert len(internal_states) == sum(
                [1 if ob.name == "mode" else 0 for ob in dom.inside]
            ), "# of internal states must match the number of modes in dom"
            assert len(set(len(i) for i in internal_states)) == 1, \
                "All internal states must be of the same length"

        super().__init__(name="Encode", kraus=kraus, dom=dom, cod=cod)
        self.internal_states = internal_states

    def inflate(self, d):
        r"""
        The internal states are used to encode the modes only.
        Bit and qubit are not encoded, qmode is inflated and
        mode is encoded.
        The diagram is a dagger of the inflation of
        the Measure channel with the difference
        that instead of discarding becoming a maximally mixed state,
        we apply the encoding of the internal states.
        The internal-state vectors are consumed in the order the
        :code:`mode` wires appear in the domain.
        """

        if any(
            ob.name == "mode" for ob in self.dom.inside
        ):
            assert self.internal_states is not None, \
                "Internal states must be provided for encoding"
            assert all(
                len(internal_state) == d for
                internal_state in self.internal_states
            ), "All internal states must have length d"

        amps = iter(self.internal_states or [])
        return diagram.Diagram.tensor(*[
            CQMap("Add†", zw.Add(d).dagger(), mode, mode ** d)
            >> Encode(mode ** d)
            >> Channel("Amplitudes", diagram.Diagram.tensor(
                *[zw.Endo(a) for a in next(amps)]))
            if ob == mode else Encode(ob ** d) if ob == qmode
            else Encode(ob) for ob in self.dom
        ])


class Discard(Channel):
    """Discarding a qubit or qmode corresponds to
    applying a 2 -> 0 spider in the doubled picture.

    >>> assert Discard(qmode).double() == diagram.Spider(2, 0, diagram.mode)
    """
    draw_as_discards = True

    serialised_attrs = ("dom", "cod", "is_dagger", "time_step")

    def __init__(self, dom):
        env = dom.single()
        kraus = diagram.Id(dom.single())
        super().__init__("Discard", kraus, dom=dom, cod=Ty(), env=env)

    def inflate(self, d):
        """
        Distinguishable setting for the Discard channel.
        """
        return Discard(self.dom.inflate(d))


class Observable(CQMap):
    """
    An observable on `dom`: the effect :math:`\\rho \\mapsto
    \\mathrm{tr}(A \\rho)` of a normal operator :math:`A` on its states, a
    map from `dom` to `Ty()`. Its value on a state is the expectation of
    :math:`A`, computed exactly by contracting the tensor network with
    :meth:`expectation`. For a `function`, the mean of its values on the
    outcomes of :meth:`Diagram.sample` estimates the same number.

    It is given either by a normal pure `operator`, a diagram from `dom` to
    itself on quantum wires, or by a classical `function` of the values of
    its wires in the number basis, the diagonal operator
    :math:`\\sum_n f(n) |n\\rangle\\langle n|`. Discards and postselections
    are observables: :class:`Discard` is the function one, whose
    expectation is the trace, and a postselection :math:`\\langle n|` is
    the projector :math:`|n\\rangle\\langle n|`, whose expectation is the
    probability of :math:`n`.

    Parameters:
        operator : A normal pure diagram from `dom` to itself.
        function : A function of the list of values of the wires of `dom`.
        dom : The domain, needed with a `function`.
        name : The name of the observable.

    The number of photons a beam splitter sends to its first output, from
    one photon in each input, is one on average:

    >>> from discopy.photonic import modes
    >>> hom = modes.Create(1, 1) >> modes.BS
    >>> number = Observable(function=lambda n: n[0], dom=qmode @ qmode)
    >>> assert np.isclose(number.expectation(hom), 1)
    >>> samples = (hom >> modes.NumberResolvingMeasurement(2)).sample(
    ...     burn_in=0, shots=8, seed=0)
    >>> assert {number.function(list(s[0])) for s in samples} <= {0, 2}

    Discards and postselections:

    >>> trace = Observable(function=lambda n: 1, dom=qmode @ qmode)
    >>> assert np.isclose(trace.expectation(hom), 1)
    >>> bunched = Observable(function=lambda n: n == [2, 0], dom=qmode ** 2)
    >>> assert np.isclose(bunched.expectation(hom), (
    ...     hom >> modes.Select(2, 0)).double().to_tensor().eval().array)
    """

    def __init__(self, operator: Diagram = None, function=None,
                 dom: Ty = None, name: str = None):
        if (operator is None) == (function is None):
            raise ValueError("Give an operator or a function.")
        if operator is not None:
            dom = operator.dom
            if operator.cod != dom or any(
                    ob.is_classical for ob in dom.inside):
                raise ValueError(
                    "An operator observable is a diagram from quantum wires "
                    "to themselves.")
            single = dom.single()
            density = diagram.Diagram.permutation(sorted(
                range(2 * len(single)), key=lambda i: i % 2), dom.double()
            ) >> operator.get_kraus() @ diagram.Id(single) \
                >> diagram.Diagram.spiders(2, 0, single)
        else:
            merge = diagram.Id().tensor(*(
                diagram.Id(ob.single) if ob.is_classical
                else diagram.Spider(2, 1, ob.single) for ob in dom.inside))
            density = merge >> control.Weight(function, dom.single())
        self.operator, self.function = operator, function
        super().__init__(name or "Observable", density, dom, Ty())

    def rebuild(self, **changes):
        """
        The observable with some fields changed, its operator delayed with
        it, as the Kraus map of a :meth:`Channel.rebuild` is (next#1507), or
        the density matrix of its function (next#1603).

        >>> from discopy.photonic.qubits import Z
        >>> observable = Observable(operator=Z(1, 1, .25))
        >>> assert observable.delay().dom == observable.dom.delay()
        >>> assert observable.delay().delay(-1) == observable
        >>> number = Observable(function=lambda n: n[0], dom=qmode)
        >>> assert number.delay().density_matrix\\
        ...     == number.density_matrix.delay()
        """
        step = changes.get("time_step", self.time_step) - self.time_step\
            if isinstance(self.time_step, int) else 0
        if step and self.operator is not None:
            changes = {"operator": self.operator.delay(step)} | changes
        result = super().rebuild(**changes)
        if step and self.function is not None:
            result.density_matrix = self.density_matrix.delay(step)
        return result

    def __repr__(self):
        """
        The call of the constructor, or that of :meth:`cat.Box.__repr__` for
        a daggered or delayed observable, which reads back.

        >>> from discopy import photonic
        >>> from discopy.photonic.qubits import Z
        >>> observable = Observable(operator=Z(1, 1, .25))
        >>> for box in (observable.dagger(), observable.delay()):
        ...     assert eval(repr(box)) == box
        """
        if self.is_dagger or self.time_step:
            return super().__repr__()
        given = f"operator={self.operator!r}" if self.function is None else \
            f"function={self.function!r}, dom={self.dom!r}"
        name = "" if self.name == "Observable" else f", name={self.name!r}"
        return f"{factory_name(type(self))}({given}{name})"

    def expectation(self, state: Diagram) -> complex:
        """
        The exact expectation of the observable on a closed `state`, by
        contracting the tensor network of `state >> self`.
        """
        if state.cod != self.dom:
            raise ValueError(
                f"Expected a state of {self.dom}, got one of {state.cod}.")
        value = complex(np.asarray(
            (state >> self).double().to_tensor().eval().array))
        return value.real if np.isclose(value.imag, 0) else value


@Diagram.extend
class Feedforward(stateful.Feedforward, hypergraph.Feedforward, Diagram):
    """
    A feedforward of channel diagrams, a channel diagram before a box as
    its :class:`Feedback` is, so that their trace has an order.

    As for a :class:`Feedback`, the delay is left unwritten and the memory is
    on the right: ``arg`` goes from ``dom @ mem`` to ``cod @ mem``, and the
    dagger is the feedback of the dagger of ``arg``.

    Example
    -------
    >>> assert Diagram.Feedforward is Feedforward
    >>> assert issubclass(Feedforward, hypergraph.Feedforward)
    >>> from discopy.photonic.qubits import qubit
    >>> f = Box("f", qubit @ bit, qubit @ bit)
    >>> assert Feedforward(f).dagger() == f.dagger().feedback()
    """


@Diagram.extend
class Functor(stateful.Functor, hypergraph.Functor):
    """
    A hypergraph functor is a compact functor that preserves spiders.

    Parameters:
        ob_map (Mapping[Ty, Ty]) :
            Map from atomic :class:`Ty` to :code:`cod.ob`.
        ar_map (Mapping[Box, Diagram]) : Map from :class:`Box` to :code:`cod`.
        cod : The codomain of the functor, a :class:`Diagram` subclass.
    """
    dom = cod = Diagram


@Diagram.factory
class Hypergraph(cospan.hypergraph.Hypergraph):
    """
    A hypergraph of channels, whose functor is that of channels, a dagger
    monoidal category as its subscript would be.
    """
    has_dagger = True
    functor = Functor

    @classmethod
    def checked_params(cls) -> tuple:
        """
        Channel diagrams only, the category this hypergraph encodes.

        >>> assert Hypergraph.checked_params() == (Diagram, )
        """
        return (Diagram, )


@Diagram.extend
class Box(Channel):
    """
    A free channel, its Kraus map a free box of the same name, built as the
    boxes of any category are, so that generic code, e.g. a bubble or an
    e-graph, can build one with :attr:`Diagram.Box`.

    >>> f = Box("f", qubit, bit @ qmode)
    >>> assert f.kraus == Channel("f", dom=qubit, cod=bit @ qmode).kraus
    >>> assert Diagram.Box("g", qubit, qubit).bubble().args == (
    ...     Box("g", qubit, qubit), )
    >>> context = {"photonic": __import__("discopy").photonic}
    >>> h = Box("h", qubit, qubit, env=diagram.mode)
    >>> for box in (f, f.bubble(name="g"), h):
    ...     assert eval(repr(box), context) == box
    """
    serialised_attrs = (
        "name", "dom", "cod", "*", "is_dagger", "data", "args", "method",
        "env", "time_step")

    def __init__(self, name, dom, cod, **params):
        super().__init__(name, dom=dom, cod=cod, **params)

    @classmethod
    # pylint: disable-next=arguments-differ  # a terminal strategy
    def strategy(cls, *, types=None, dom=None, cod=None):
        """
        Generate the boxes of a channel diagram: one of the channels of
        :mod:`~discopy.photonic.qubits`, :mod:`~discopy.photonic.modes` and
        :mod:`~discopy.photonic.classical` that has the boundary asked for, or
        a free channel named by an identifier.

        Parameters:
            types : The strategy to draw a boundary from, that of
                :class:`Ty` if ``None``.
            dom : The domain, drawn if ``None``.
            cod : The codomain, drawn if ``None``.

        Example
        -------
        >>> from hypothesis import find
        >>> from discopy.photonic.modes import BBS
        >>> assert find(Box.strategy(dom=qmode @ qmode),
        ...             lambda box: isinstance(box, BBS)) == BBS(.25)
        """
        from hypothesis import strategies as st

        # pylint: disable-next=import-outside-toplevel  # they import this
        from discopy.photonic import classical, modes, qubits

        types = Ty.strategy() if types is None else types
        sample = (
            qubits.Z(1, 2, .25), qubits.X(1, 1, .5), qubits.H(),
            qubits.Ket(0), qubits.Bra(1), qubits.BitFlipError(.25),
            qubits.Measure(1), qubits.Encode(1), qubits.Discard(1),
            modes.BBS(.25), modes.MZI(.25, .5), modes.Phase(.25),
            modes.Create(1), modes.Select(1), modes.DualRail(1),
            modes.PhotonLoss(.5), modes.NumberResolvingMeasurement(1),
            modes.PhotonThresholdMeasurement(),
            modes.Swap(1, 2),
            classical.Not(), classical.Xor(), classical.Add(2),
            classical.BinaryMatrix([[1, 0], [1, 1]]),
            Measure(qmode), Encode(mode), Discard(qubit), Scalar(2))
        gates = [box for box in sample
                 if dom in (None, box.dom) and cod in (None, box.cod)]
        doms = types if dom is None else st.just(dom)
        cods = types if cod is None else st.just(cod)
        boxes = st.tuples(st.uuids(), doms, cods).map(
            lambda args: cls(f"f_{args[0].hex}", dom=args[1], cod=args[2]))
        return st.one_of(st.sampled_from(gates), boxes) if gates else boxes


Id = Diagram.id
Scalar = lambda s: Channel(  # noqa: E731
    name=f"Scalar({s})",
    kraus=diagram.Scalar(s),
    dom=Ty(),
    cod=Ty()
)


for law in ("joining", "vanishing", "delay_feedback"):
    setattr(Diagram, law, getattr(hypergraph.Diagram, law).failing(
        messages.PHOTONIC_FEEDBACK))


export(__name__)
