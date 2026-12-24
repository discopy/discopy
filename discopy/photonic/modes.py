"""
Overview
--------

A collection of operators acting on photonic modes.
This includes: measurements, states, linear optical gates,
dual rail encoded gates, and fusion measurements.

Measurements
------------------------

.. autosummary::
    :template: class.rst
    :nosignatures:
    :toctree:


    Discard
    PhotonThresholdMeasurement
    NumberResolvingMeasurement

Linear optical gates
------------------------

.. autosummary::
    :template: class.rst
    :nosignatures:
    :toctree:


    Gate
    Phase
    BBS
    TBS
    MZI
    ansatz

Dual rail encoded operators
----------------------------

.. autosummary::
    :template: class.rst
    :nosignatures:
    :toctree:


    DualRail
    PhaseShiftDR
    ZMeasurementDR
    XMeasurementDR
    HadamardBS
    FusionTypeI
    FusionTypeII

States
------------------------

.. autosummary::
    :template: class.rst
    :nosignatures:
    :toctree:


    Encode
    Create

Other
------------------------

.. autosummary::
    :template: class.rst
    :nosignatures:
    :toctree:


    NumOp
    Scalar
    PhotonLoss
    from_bosonic_operator


Examples of usage
------------------

**Hang-Ou-Mandel effect**

We can use the linear optical generators to build photonic "chips"
to simulate quantum photonics experiments.

The Hong-Ou-Mandel (HOM) effect is a two-photon interference phenomenon:
when two perfectly indistinguishable photons enter
the two input ports of a 50:50 beam-splitter at the same time,
quantum interference forces them to exit together through
the same output port, eliminating coincident detections.
The depth of the resulting “HOM dip” is the usual test of photon
indistinguishability — crucial for reliable entangling operations
and scalable photonic circuits - so any deviation from a perfect
dip directly exposes timing, spectral or polarization mismatches
that would otherwise degrade gate fidelity.

Let's use the beam-splitter to experiment with the Hong-Ou-Mandel effect.
Beam-splitter is just a box in the diagram, which we can draw:

>>> BS = BBS(0)
>>> BS.draw(doctest="docs/_static/photonic/BS.png")

.. image:: /_static/photonic/BS.png
    :align: center

Some of the diagrams of the module can be converted to :class:`zw` diagrams.
This includes the beam splitter. The :code:`zw` diagram is used to
construct the tensor network for evaluation.

>>> from discopy.drawing import side_by_side
>>> BS = BBS(0)
>>> double_BS = BS.get_kraus()
>>> side_by_side(BS, double_BS, symbol="$\\\\mapsto$").draw(\\
... doctest="docs/_static/photonic/double_BS.png")

.. image:: /_static/photonic/double_BS.png
    :align: center

**Evaluating circuits with tensor networks**

If we want to evaluate the effect of
inputting two photons using :code:`quimb`,
we need to feed the circuit with two photons.
Finally, let's check the effect of having both
photons on two output modes using postselection.

>>> from discopy.photonic.modes import Select
>>> diagram_qpath = Create(1, 1) >> BS >> Select(1, 1)
>>> diagram_qpath.draw(
...     doctest="docs/_static/photonic/BS_hom_2.png", figsize=(3, 3))

.. image:: /_static/photonic/BS_hom_2.png
    :align: center

>>> float(np.round(diagram_qpath.double().to_tensor().to_quimb()^..., 1))
0.0

It is an impossible event for an ideal beam splitter.

**Evaluating circuits with using permanent-based methods**

We can also evaluate the same experiment using :code:`Perceval`:

>>> from discopy.photonic import perceval
>>> perceval.prob(diagram_qpath.to_path()).array[0, 0]
np.complex128(0j)

**Photon loss**

Photon loss is the disappearance of a qubit-carrying photon—through absorption,
scattering, imperfect coupling, or detector inefficiency—before it
can participate in its intended operation. Because each photonic
qubit exists in just one photon (in dual rail encoding),
losing that photon erases the quantum
state entirely, so circuit success probabilities plummet
as systems grow and errors accumulate. As photon-loss is the
leading source of error in current photonic systems, it is
important to be able model it.

With photon loss, HOM effect does not hold anymore.
We can actually observe one photon in one output mode with a non-zero
probability.

>>> diagram_qpath = (
...     Create(1, 1) >>
...     PhotonLoss(0.2) @ Id(1) >>
...     BS >>
...     Select(1, 0)
... )
>>> diagram_qpath.draw(
...     doctest="docs/_static/photonic/BS_loss.png", figsize=(3, 3))

.. image:: /_static/photonic/BS_loss.png
    :align: center

>>> float(np.round(diagram_qpath.double().to_tensor().to_quimb()^..., 1))
0.4

**Photon distinguishability**

If two photons carry subtle features which allow for telling them apart —
arriving a few nanoseconds apart, having different energies,
or differing in polarisation — their paths can be told apart.
In photonic quantum computing that is a serious
drawback, because most logic operations rely on two
or more photons behaving as
perfectly identical “bosons” that merge, overlap
and interfere. When the photons
are distinguishable that interference is weakened,
so the gates misfire more often
and the computation accumulates errors long before
it can finish. Keeping photons truly
indistinguishable therefore sits alongside low loss
and high detector efficiency as one
of the core engineering targets for scalable photonic processors.

Again, we can model photon distinguishability in :mod:`~discopy.photonic`.
Let us try the Hong-Ou-Mandel effect with distinguishable photons.

The two internal states are random:

>>> internal_state_1 = np.random.rand(2) + 1j*np.random.rand(2)
>>> internal_state_1 = internal_state_1 / np.linalg.norm(internal_state_1)
>>> internal_state_2 = np.random.rand(2) + 1j*np.random.rand(2)
>>> internal_state_2 = internal_state_2 / np.linalg.norm(internal_state_2)

:code:`Create` accepts internal states of photons as an argument:

>>> channel_HOM = (
...     Create(1, 1, internal_states=(internal_state_1,
...                                 internal_state_2)) >>
...     BS >> NumberResolvingMeasurement(2)
... )

>>> channel_HOM.draw(
...     doctest="docs/_static/photonic/BS_hom_distinguishable.png",
...     figsize=(3, 3))

.. image:: /_static/photonic/BS_hom_distinguishable.png
    :align: center

Let's evaluate the circuit with distinguishable photons.
:code:`Channel.inflate` is used to indicate
evaluation of the channel taking into account the internal states:

>>> channel_HOM = channel_HOM.inflate(len(internal_state_1))
>>> result = (
...     channel_HOM.double().to_tensor().to_quimb()^...
... ).data

Let's get the probabilities of the outcomes:

>>> rounded_result = np.round(result, 6)
>>> non_zero_dict = {idx: val for idx, val in
...     np.ndenumerate(rounded_result) if val != 0}

The probability of detecting one photon in each output mode is
:math:`\\frac{1}{2} - \\frac{1}{2} |\\langle s_1 | s_2 \\rangle|^2`.

>>> assert np.isclose(
...     non_zero_dict[(1, 1)],
...     0.5 - 0.5*np.abs(np.array(internal_state_1) \\
...         .dot(np.array(internal_state_2).conjugate()))**2, 3
... )

"""


from functools import cached_property
from abc import abstractmethod, ABC
from collections.abc import Iterable
import numpy as np
import sympy as sp
from sympy import Expr, lambdify
from discopy.cat import rsubs
from discopy.matrix import repr_nonfinite
from discopy.utils import factory_name, from_tree
from discopy.matrix import asarray, backend, is_field

from discopy.photonic import channel
from discopy.photonic.core import (
    control,
    diagram,
    zw,
    path
)

from discopy.photonic.classical import ClassicalFunction, DiscardMode
from discopy.photonic.core.zw import listed, matrix_to_zw
from discopy.photonic.core.diagram import array_backend

from discopy.photonic.channel import (
    bit,
    mode,
    qmode,
    Measure,
    Discard as DiscardChannel,
    Encode as EncodeChannel,
    Channel,
    Diagram
)


class Select(Channel):
    """
    Post-select on an occupation number.

    Example
    -------
    >>> assert Select() == Select(1)
    """
    serialised_attrs = ("*photons", "dom", "cod", "is_dagger", "time_step")

    def __init__(self, *photons: int):
        self.photons = photons or (1,)
        super().__init__(
            f"Select({self.photons})",
            zw.Select(*self.photons)
        )

    def to_path(self, dtype=complex) -> path.Matrix:
        array = np.eye(len(self.photons))
        return path.Matrix[dtype](
            array, len(self.photons), 0, selections=self.photons
        )


class Scalar(Channel):
    """
    Scalar with a complex value.
    """
    serialised_attrs = ("value", "dom", "cod", "is_dagger", "time_step")

    def __init__(self, value):
        self.value = value
        if not getattr(value, "free_symbols", None):
            value = complex(value)
        self.scalar = value
        super().__init__(
            f"{value}",
            diagram.Scalar(value)
        )
        self.data = value

    def subs(self, *args):
        return self.rebuild(value=rsubs(self.scalar, *args))

    # pylint: disable=unused-argument
    def grad(self, var, **params):
        """Gradient with respect to :code:`var`."""
        if var not in self.free_symbols:
            return self.Sum((), self.dom, self.cod)
        return Scalar(self.scalar.diff(var))

    def lambdify(self, *symbols, **kwargs):
        return lambda *xs: self.rebuild(
            value=lambdify(symbols, self.scalar, **kwargs)(*xs))


class Encode(EncodeChannel):
    """
    Encode :math:`n` modes into :math:`n` qmodes.
    """
    serialised_attrs = ("n", "dom", "cod", "is_dagger", "time_step")

    def __init__(self, n):
        self.n = n
        super().__init__(mode**n)  # pragma: no cover


class Discard(DiscardChannel):
    """
    Discard :math:`n` qmodes.
    """

    serialised_attrs = ("n", "dom", "cod", "is_dagger", "time_step")

    def __init__(self, n):
        self.n = n
        super().__init__(qmode**n)  # pragma: no cover


class PhotonThresholdMeasurement(Channel):
    """
    Ideal photon-number non-resolving detector
    from mode to bit from qmode to bit.
    Detects whether one or more photons are present.
    """

    serialised_attrs = ("n", "dom", "cod", "is_dagger", "time_step")

    def __init__(self, n=1):
        self.n = n
        click = diagram.Spider(1, 2, diagram.mode) >> (
            control.PhotonThresholdDetector() @ diagram.mode)
        kraus = click**n >> diagram.Permutation(
            (diagram.bit @ diagram.mode)**n,
            [*range(0, 2 * n, 2), *range(1, 2 * n, 2)])
        super().__init__(
            "PhotonThresholdMeasurement",
            kraus,
            dom=qmode**n,
            cod=bit**n,
            env=diagram.mode**n
        )


class NumberResolvingMeasurement(Measure):
    """
    Number-resolving measurement of :math:`n` photons.
    """

    serialised_attrs = ("n", "dom", "cod", "is_dagger", "time_step")

    def __init__(self, n):
        self.n = n
        super().__init__(qmode**n)  # pragma: no cover


class Create(Channel):
    """
    Fock basis states (occupation numbers).

    Example
    -------
    >>> assert Create() == Create(1)
    """
    serialised_attrs = (
        "*photons", "internal_states", "dom", "cod", "is_dagger", "time_step")

    def __init__(self, *photons: int,
                 internal_states: tuple[list[int]] = None):
        self.photons = photons or (1,)
        if isinstance(internal_states, tuple):
            internal_states = listed(internal_states)
        elif internal_states is not None:  # the state of a single photon
            internal_states = np.asarray(internal_states).tolist()
        self.internal_states = internal_states
        super().__init__(
            f"Create({self.photons})",
            zw.Create(*self.photons, internal_states=internal_states)
        )

    semantic_attrs = ("internal_states", )


class AbstractGate(Channel, ABC):
    """
    Abstract class for linear optical gates.
    """

    def __init__(
        self,
        dom: int | channel.Ty,
        cod: int | channel.Ty,
        name: str,
        data=None,
        **params
    ):

        self.dtype = Expr if self._contains_expr(data) else complex
        self.data = data
        dom, cod = (
            x if isinstance(x, channel.Ty) else qmode ** x for x in (dom, cod))
        super().__init__(
            name,
            self._normal_form(len(dom), len(cod)),
            dom=dom,
            cod=cod,
            **params
        )
        self.data = data

    semantic_attrs = ("array", )
    """
    A gate is its array: a flag that conjugates or daggers it, e.g.
    :code:`BBS.is_conj` or :code:`TBS.is_gate_dagger`, changes the array and
    nothing else a box compares, so the array is what
    :meth:`channel.Channel.setoid` has to read.
    """

    def _normal_form(self, dom, cod):
        return matrix_to_zw(self.array.reshape(dom, cod),
                            dense=self.backend != "numpy")

    @cached_property
    def array(self):
        """
        Array to be used for building zw diagrams.
        """
        return self.asarray(self._compute_array())

    def asarray(self, entries):
        """
        The array of nested :code:`entries`, in the :attr:`backend` of the
        gate, so that a JAX tracer or a PyTorch tensor keeps its gradient.
        """
        with backend(self.backend):
            return asarray(entries)

    def scalar(self, param):
        """
        A parameter of the gate in its :attr:`backend`, with the dtype of
        the first parameter held there when it is a floating dtype, so that
        a float beside a PyTorch tensor goes through the functions of
        PyTorch and is not truncated beside an integer one.
        """
        if self.dtype is Expr or self.backend == "numpy":
            return param
        dtype = next(x for x in self.params
                     if array_backend(x) == self.backend).dtype
        with backend(self.backend) as module:
            return module.array(
                param, dtype=dtype if is_field(dtype) else None)

    @property
    def module(self):
        """
        The module the entries of the array are computed with: SymPy for a
        symbolic gate, the module of its :attr:`backend` otherwise.
        """
        if self.dtype is Expr:
            return sp
        with backend(self.backend) as module:
            return module

    @property
    def backend(self):
        """
        The name of the :func:`~discopy.matrix.backend` the array is computed
        in: that of the first parameter held by an array, e.g. a JAX tracer
        after :meth:`lambdify`, NumPy otherwise.
        """
        return next((array_backend(param) for param in self.params
                     if array_backend(param) != "numpy"), "numpy")

    @property
    def params(self) -> tuple:
        """ The parameters of the gate, i.e. its :code:`data` as a tuple. """
        return tuple(self.data) if isinstance(self.data, (list, tuple))\
            else (self.data, )

    @abstractmethod
    def _compute_array(self):
        pass  # pragma: no cover

    def _contains_expr(self, obj):
        if isinstance(obj, Expr):
            return True
        if isinstance(obj, Iterable) and getattr(obj, "ndim", 1)\
                and not isinstance(obj, (str, bytes)):
            return any(self._contains_expr(item) for item in obj)
        return False


class Gate(AbstractGate):
    """
    Unitary LO gate in a diagram, its constructor taking its fields: its
    matrix, its domain and codomain, as numbers of modes or as types, e.g.
    delayed ones, its name and its data. Its delay is the gate on the delayed
    types, its dagger and conjugate delayed as it is (next#992).

    Parameters:
        matrix : Unitary matrix (not checked on initialisation)
        dom : int | channel.Ty
        cod : int | channel.Ty
        name : str

    Example
    -------
    >>> hbs_array = (1 / 2) ** (1 / 2) * np.array([[1, 1], [1, -1]])
    >>> HBS = Gate(hbs_array, 2, 2, "HBS")
    >>> assert np.allclose(
    ...     (HBS.dagger() >> HBS).to_path().eval(2).array,
    ...                 diagram.Id(diagram.Mode(2)).to_path().eval(2).array)
    >>> from discopy import photonic
    >>> assert HBS.delay().dom == HBS.dom.delay()
    >>> assert HBS.delay().dagger() == HBS.dagger().delay()
    >>> assert eval(repr(HBS.delay())) == HBS.delay()
    """

    # pylint: disable=too-many-positional-arguments
    def __init__(
        self,
        matrix,
        dom: int | channel.Ty,
        cod: int | channel.Ty,
        name: str,
        data=None
    ):
        self.matrix = np.asanyarray(matrix)
        super().__init__(dom, cod, name, data=data)

    def _compute_array(self):
        return self.matrix

    def __repr__(self):
        if self.time_step:
            return super().__repr__()
        dom, cod = (len(x) if x == qmode ** len(x) else repr(x)
                    for x in (self.dom, self.cod))
        data = "" if self.data is None\
            else f", data={repr_nonfinite(self.data)}"
        array = repr_nonfinite(self.array.tolist())
        return f"{factory_name(type(self))}({array}, "\
            f"{dom}, {cod}, {self.name!r}{data})"

    def to_tree(self) -> dict:
        return {**super().to_tree(), "matrix": self.array.tolist()}

    @classmethod
    def from_tree(cls, tree: dict):
        """
        The gate of a tree, its matrix under :code:`array` in a tree from
        before next#992.

        >>> from discopy.utils import dumps, loads
        >>> gate = Gate([[0, 1], [1, 0]], 2, 2, "X").delay()
        >>> assert loads(dumps(gate)) == gate
        >>> tree = gate.to_tree() | {"array": gate.to_tree().pop("matrix")}
        >>> assert Gate.from_tree(tree) == gate
        """
        tree = dict(tree)
        return super().from_tree(
            tree | {"matrix": tree.pop("array", tree.get("matrix"))})

    def lambdify(self, *symbols, **kwargs):
        if not self.free_symbols & set(symbols):
            return lambda *xs: self
        matrix = lambdify(symbols, self.array.tolist(), **kwargs)
        data = (lambda *xs: None) if self.data is None \
            else lambdify(symbols, self.data, **kwargs)
        return lambda *xs: Gate.construct(self.fields(
            matrix=matrix(*xs), data=data(*xs)))

    def dagger(self):
        return Gate.construct(self.fields(
            matrix=np.conjugate(self.array.T), dom=self.cod, cod=self.dom))

    def conjugate(self):
        """
        Conjugate defined on the underlying matrix, on the same types.

        >>> from discopy.photonic.channel import mode
        >>> gate = Gate([[0, 1j], [1, 0]], mode ** 2, mode ** 2, "G")
        >>> assert gate.conjugate().dom == gate.dagger().cod == mode ** 2
        >>> assert gate.delay().conjugate() == gate.conjugate().delay()
        """
        return Gate.construct(self.fields(matrix=np.conjugate(self.array)))


class Phase(AbstractGate):
    """
    Phase shift with angle parameter between 0 and 1

    Parameters:
        angle : Phase parameter between 0 and 1

    Example
    -------
    >>> Phase(1/2).to_path().eval(1).array.round(3)
    array([[-1.+0.j]])
    >>> from sympy.abc import psi
    >>> derivative = Phase(psi).grad(psi).subs((psi,
    ...                     0.5)).to_path().eval(2).array
    >>> assert np.allclose(derivative, 4 * np.pi * 1j)
    """

    serialised_attrs = ("angle", "dom", "cod", "is_dagger", "time_step")

    def __init__(self, angle: float):
        self.angle = angle
        super().__init__(
            1, 1,
            f"Phase({angle})",
            data=angle
        )

    def _compute_array(self):
        module = self.module
        return [module.exp(2 * np.pi * 1j * self.angle)]

    def grad(self, var):
        """Gradient with respect to :code:`var`."""
        if var not in self.free_symbols:
            return self.Sum((), self.dom, self.cod)
        s = 2j * np.pi * self.angle.diff(var)
        d = Scalar(s) @ (self >> NumOp())
        return d

    def lambdify(self, *symbols, **kwargs):
        return lambda *xs: type(self)(
            lambdify(symbols, self.angle, **kwargs)(*xs)
        )

    def dagger(self):
        return Phase(-self.angle).delay(self.time_step or 0)

    def conjugate(self):
        """
        Conjugate defined on the underlying matrix.
        """
        return Phase(-self.angle).delay(self.time_step or 0)


class NumOp(Channel):
    """
    Number operator.
    """
    serialised_attrs = ("dom", "cod", "is_dagger", "time_step")

    def __init__(self):
        super().__init__(
            "NumOp",
            (
                zw.Split(2) >>
                zw.Id(1) @ (zw.Select() >> zw.Create()) >>
                zw.Merge(2)
            )
        )


class BBS(AbstractGate):
    """
    Beam splitter with a bias.

    Corresponds to :py:class:`Matrix`
    :math:`\\begin{pmatrix}
    i \\tt{cos}((0.25 + bias)\\pi)
    & \\tt{sin}((0.25 + bias)\\pi) \\\\
    \\tt{sin}((0.25 + bias)\\pi)
    & i \\tt{cos}((0.25 + bias)\\pi) \\end{pmatrix}`.

    Parameters
    ----------
    bias : float
        Bias from standard 50/50 beam splitter, parameter between 0 and 1.

    Example
    -------
    >>> sin, cos = np.sin(.35 * np.pi), np.cos(.35 * np.pi)
    >>> assert np.allclose(BBS(.1).array, [[1j * cos, sin], [sin, 1j * cos]])

    The standard beam splitter is:

    >>> BS = BBS(0)

    We can check the Hong-Ou-Mandel effect:

    >>> from discopy.photonic.modes import Select
    >>> d = Create(1, 1) >> BS
    >>> assert np.isclose((d >> Select(0, 2)).to_path().prob().array,
    ...                                                                0.5)
    >>> assert np.isclose((d >> Select(2, 0)).to_path().prob().array,
    ...                                                                0.5)
    >>> assert np.isclose((d >> Select(1, 1)).to_path().prob().array,
    ...                                                                  0)

    Check the dagger:

    >>> y = BBS(0.4)
    >>> x = y.get_kraus()
    >>> assert np.allclose((
    ...     y >> y.dagger()).to_path().eval(2).array,
    ...             diagram.Id(diagram.Mode(2)).to_path().eval(2).array)
    >>> comp = (x @ x >> diagram.Id(diagram.Mode(1)) @ x @ \\
    ...             diagram.Id(diagram.Mode(1))) >> \\
    ...             (x @ x >> diagram.Id(diagram.Mode(1)) @ x @ \\
    ...             diagram.Id(diagram.Mode(1))).dagger()
    >>> assert np.allclose(comp.to_path().eval(2).array,
    ...           diagram.Id(diagram.Mode(4)).to_path().eval(2).array)

    """

    serialised_attrs = (
        "bias", "is_conj", "dom", "cod", "is_dagger", "time_step")

    def __init__(self, bias, is_conj=False, is_dagger=False):
        self.bias, self.is_conj, self.is_dagger = bias, is_conj, is_dagger
        super().__init__(
            2, 2,
            f"BBS({bias})",
            data=bias,
            is_dagger=is_dagger,
        )

    def _compute_array(self):
        module = self.module
        bias = 0.5 - self.bias if self.is_dagger else self.bias
        sin = module.sin((0.25 + bias) * np.pi)
        cos = module.cos((0.25 + bias) * np.pi)
        if self.is_conj:
            array = [-1j * cos, sin, sin, -1j * cos]
        else:
            array = [1j * cos, sin, sin, 1j * cos]
        return self.asarray(array).reshape(2, 2)

    def lambdify(self, *symbols, **kwargs):
        return lambda *xs: type(self)(
            lambdify(symbols, self.bias, **kwargs)(*xs), self.is_conj,
            self.is_dagger)

    def dagger(self):
        """
        The beam splitter with :code:`is_dagger` flipped, its array that of
        the bias :code:`0.5 - bias`, so that the dagger of a dagger is the
        beam splitter it started from.

        >>> BS = BBS(0)
        >>> assert BS.dagger().dagger() == BS
        >>> assert np.allclose(BS.dagger().array, BBS(0.5).array)
        >>> assert BS.delay().dagger() == BS.dagger().delay()
        """
        return self.rebuild(is_dagger=not self.is_dagger)

    def conjugate(self):
        """
        Conjugate defined on the underlying matrix, delayed as the beam
        splitter is.

        >>> assert BBS(.3).delay().conjugate() == BBS(.3).conjugate().delay()
        """
        return self.rebuild(is_conj=not self.is_conj)


class TBS(AbstractGate):
    """
    Tunable Beam Splitter.

    Corresponds to :py:class:`Matrix`
    :math:`\\begin{pmatrix}
    \\tt{sin}(\\theta \\, \\pi)
    & \\tt{cos}(\\theta \\, \\pi) \\\\
    \\tt{cos}(\\theta \\, \\pi) & - \\tt{sin}(\\theta \\, \\pi)
    \\end{pmatrix}`
    times its :code:`global_phase`.

    Parameters
    ----------
    theta : float
        TBS parameter ranging from 0 to 1.

    Example
    -------
    >>> BS = BBS(0)
    >>> tbs = lambda x: (
    ...       BS >>
    ...       Diagram.id(qmode) @ Phase(x) >>
    ...       BS
    ... )
    >>> assert np.allclose(
    ...     TBS(0.15).to_path().array, tbs(0.15).to_path().array)
    >>> assert np.allclose(
    ...     (TBS(0.25) >> TBS(0.25).dagger()).to_path().array,
    ...     Diagram.id(qmode**2).to_path().array)
    >>> assert (TBS(0.25).dagger().global_phase ==\\
    ...         np.conjugate(TBS(0.25).global_phase))

    """

    serialised_attrs = (
        "theta", "is_gate_dagger", "is_conj", "dom", "cod", "is_dagger",
        "time_step")

    def __init__(self,
                 theta,
                 is_gate_dagger=False,
                 is_conj=False):
        self.theta = theta
        self.is_gate_dagger = is_gate_dagger
        self.is_conj = is_conj
        super().__init__(
            2, 2,
            f"TBS({theta})",
            data=theta
        )

    @cached_property
    def global_phase(self):
        """
        Global phase of the TBS.
        """
        module = self.module
        return (
            -1j * module.exp(-1j * self.theta * module.pi)
            if self.is_gate_dagger != self.is_conj
            else 1j * module.exp(1j * self.theta * module.pi)
        )

    def _compute_array(self):
        module = self.module
        sin = module.sin(self.theta * module.pi)
        cos = module.cos(self.theta * module.pi)
        array = self.asarray([[sin, cos], [cos, -sin]])
        if self.is_gate_dagger:
            array = array.T.conj()
        if self.is_conj:
            array = array.conj()
        return array * self.global_phase

    def lambdify(self, *symbols, **kwargs):
        return lambda *xs: type(self)(
            lambdify(symbols, self.theta, **kwargs)(*xs),
            is_gate_dagger=self.is_gate_dagger,
            is_conj=self.is_conj
        )

    def decomp(self):
        """Decompose into beam splitters and phase shifters."""
        bs, phase = (BS, Phase(self.theta)) if not self.is_conj else (
            BS.conjugate(), Phase(self.theta).conjugate())
        d = bs >> qmode @ phase >> bs
        return d.dagger() if self.is_gate_dagger else d

    def grad(self, var):
        """Gradient with respect to :code:`var`."""
        if var not in self.free_symbols:
            return self.Sum((), self.dom, self.cod)
        return self.decomp().grad(var)

    def conjugate(self):
        """
        Conjugate defined on the underlying matrix.
        """
        return TBS(self.theta, self.is_gate_dagger, not self.is_conj).delay(
            self.time_step or 0)

    def dagger(self):
        return TBS(self.theta, is_gate_dagger=not self.is_gate_dagger,
                   is_conj=self.is_conj).delay(self.time_step or 0)


class MZI(AbstractGate):
    """
    Mach-Zender interferometer.

    Corresponds to :py:class:`Matrix`
    :math:`\\begin{pmatrix}
    e^{2\\pi i \\phi} \\tt{sin}(\\theta \\, \\pi)
    & \\tt{cos}(\\theta \\, \\pi) \\\\
    e^{2\\pi i \\phi} \\tt{cos}(\\theta \\, \\pi)
    & - \\tt{sin}(\\theta \\, \\pi) \\end{pmatrix}`
    times its :code:`global_phase`.

    Parameters
    ----------
    theta: float
        Internal phase parameter, ranging from 0 to 1.
    phi: float
        External phase parameter, ranging from 0 to 1.

    Example
    -------
    >>> assert np.allclose(
    ...     MZI(0.28, 0).to_path().array,
    ...     TBS(0.28).to_path().array)
    >>> assert np.isclose(
    ...    MZI(0.28, 0.3).global_phase,
    ...    TBS(0.28).global_phase)
    >>> assert np.isclose(
    ...     MZI(0.12, 0.3).global_phase.conjugate(),
    ...     MZI(0.12, 0.3).dagger().global_phase)
    >>> mach = lambda x, y: TBS(x) >> Phase(y) @ \\
    ...          Diagram.id(qmode)
    >>> assert np.allclose(
    ...     MZI(0.28, 0.9).to_path().array,
    ...     mach(0.28, 0.9).to_path().array)
    >>> assert np.allclose(
    ...     (MZI(0.28, 0.34) >> MZI(0.28, 0.34).dagger()).to_path().array,
    ...     Diagram.id(qmode**2).to_path().array)

    """

    serialised_attrs = (
        "theta", "phi", "is_gate_dagger", "is_conj", "dom", "cod", "is_dagger",
        "time_step")

    def __init__(self,
                 theta,
                 phi,
                 is_gate_dagger=False,
                 is_conj=False):
        self.theta, self.phi = theta, phi
        self.is_gate_dagger = is_gate_dagger
        self.is_conj = is_conj
        super().__init__(
            2, 2,
            f"MZI({theta}, {phi})",
            data=(theta, phi)
        )

    @cached_property
    def global_phase(self):
        """
        Global phase of the MZI.
        """
        module, theta = self.module, self.scalar(self.theta)
        return (
            -1j * module.exp(-1j * theta * module.pi)
            if self.is_gate_dagger != self.is_conj
            else 1j * module.exp(1j * theta * module.pi)
        )

    def _compute_array(self):
        module = self.module
        theta, phi = map(self.scalar, (self.theta, self.phi))
        cos = module.cos(module.pi * theta)
        sin = module.sin(module.pi * theta)
        exp = module.exp(1j * 2 * module.pi * phi)
        array = self.asarray([[exp * sin, cos], [exp * cos, -sin]])
        if self.is_gate_dagger:
            array = array.T.conj()
        if self.is_conj:
            array = array.conj()
        return array * self.global_phase

    def lambdify(self, *symbols, **kwargs):
        return lambda *xs: type(self)(
            *lambdify(symbols, [self.theta, self.phi], **kwargs)(*xs),
            is_gate_dagger=self.is_gate_dagger,
            is_conj=self.is_conj
        )

    def decomp(self):
        """Decompose into beam splitters and phase shifters."""
        bs, x, y = BS, Phase(self.theta), Phase(self.phi)
        if self.is_conj:
            bs, x, y = bs.conjugate(), x.conjugate(), y.conjugate()
        d = bs >> qmode @ x >> bs >> y @ qmode
        return d.dagger() if self.is_gate_dagger else d

    def grad(self, var):
        """Gradient with respect to :code:`var`."""
        if var not in self.free_symbols:
            return self.Sum((), self.dom, self.cod)
        return self.decomp().grad(var)

    def dagger(self):
        return MZI(self.theta, self.phi,
                   is_gate_dagger=not self.is_gate_dagger,
                   is_conj=self.is_conj).delay(self.time_step or 0)

    def conjugate(self):
        """
        Conjugate defined on the underlying matrix.
        """
        return MZI(
            self.theta, self.phi, self.is_gate_dagger, not self.is_conj
        ).delay(self.time_step or 0)


def ansatz(width, depth):
    """
    Returns a universal interferometer given width, depth and parameters x,
    based on https://arxiv.org/abs/1603.08788.

    Parameters
    ----------
    width: int
        Number of modes in the ansatz.
    depth: int
        Number of layers in the ansatz.

    Example
    -------
    >>> ansatz(6, 4).draw(doctest="docs/_static/photonic/ansatz6_4.png")
    >>> ansatz(5, 4).draw(doctest="docs/_static/photonic/ansatz5_4.png")

    .. image:: /_static/photonic/ansatz6_4.png
        :align: center

    .. image:: /_static/photonic/ansatz5_4.png
        :align: center
    """

    def p(i, j):
        return sp.Symbol(f"a_{i}_{j}"), sp.Symbol(f"b_{i}_{j}")

    d = Diagram.id(qmode**width)
    for i in range(depth):
        n_mzi = (width - 1) // 2 if i % 2 else width // 2
        left = qmode**(i % 2)
        right = qmode**(width - (i % 2) - 2 * n_mzi)
        wire = Diagram.id(qmode**0)
        for j in range(n_mzi):
            wire @= MZI(*p(i, j))
        d >>= left @ wire @ right

    return d


class HadamardBS(Gate):
    """
    An alternative version of the beam splitter
    which implements a Hadamard gate in dual rail
    encoding.

    >>> from discopy import photonic
    >>> bs = HadamardBS().delay()
    >>> assert bs.dagger() == HadamardBS().dagger().delay()
    >>> assert eval(repr(bs)) == bs
    """

    def __init__(self):
        matrix = np.sqrt(1 / 2) * np.array([[1, 1], [1, -1]])
        super().__init__(
            matrix, 2, 2, "HadamardBS"
        )

    def dagger(self):
        """
        The box itself, delayed or not, its matrix being real and symmetric,
        so that its dagger is an involution; so is its conjugate.

        >>> bs = HadamardBS().delay()
        >>> assert bs.dagger() == bs.conjugate() == bs
        >>> assert bs.dagger().dagger() == bs
        """
        return self

    conjugate = dagger

    def __repr__(self):
        return super().__repr__() if self.time_step\
            else f"{factory_name(type(self))}()"

    @classmethod
    def from_tree(cls, tree: dict):
        return cls().delay(tree.get("time_step", 0))


class DualRail(Channel):
    """
    Represents a dual-rail quantum channel
    encoding a specified number of qubit registers.
    """
    serialised_attrs = (
        "n_qubits", "internal_states", "dom", "cod", "is_dagger", "time_step")

    def __init__(self, n_qubits, internal_states=None):
        self.n_qubits = n_qubits
        self.internal_states = internal_states = None\
            if internal_states is None else listed(internal_states)
        super().__init__(
            f"DualRail({n_qubits})",
            control.dual_rail(n_qubits, internal_states=internal_states)
        )

    semantic_attrs = ("internal_states", )


class PhaseShiftDR(Channel):
    """
    Represents a phase shift operation in dual-rail encoding.
    """

    serialised_attrs = ("phase", "dom", "cod", "is_dagger", "time_step")

    def __init__(self, phase):
        self.phase = phase
        super().__init__(
            f"PhaseShift({phase})",
            diagram.Mode(1) @ Phase(phase).get_kraus()
        )
        self.data = phase

    def lambdify(self, *symbols, **kwargs):
        return lambda *xs: type(self)(
            lambdify(symbols, self.phase, **kwargs)(*xs))


class ZMeasurementDR(Diagram):
    """
    Measurement of a dual-rail qubit with the Z spider of phase alpha:
    a phase shift of alpha on the second rail, a :class:`HadamardBS` and
    number-resolving detection, keeping the photon count of the second rail.

    Outcome 0 projects onto :code:`|0> + exp(-2 pi i alpha) |1>` and
    outcome 1 onto :code:`|0> - exp(-2 pi i alpha) |1>`, i.e. it measures
    the X basis when alpha is 0.

    Example
    -------
    >>> from discopy.photonic import qubits
    >>> state = qubits.Ket("-") >> qubits.Z(1, 1, -.1) >> DualRail(1)
    >>> dist = (state >> ZMeasurementDR(.1)).eval().prob_dist()
    >>> assert np.isclose(dist[(1, )], 1)
    """
    def __new__(cls, alpha):
        return (
            qmode @ Phase(alpha) >>
            HadamardBS() >>
            NumberResolvingMeasurement(2) >>
            DiscardMode(1) @ mode
        )


class XMeasurementDR(Diagram):
    """
    Measurement of a dual-rail qubit with the X spider of phase alpha:
    a :class:`HadamardBS` then :class:`ZMeasurementDR` of alpha, i.e. it
    measures the Z basis when alpha is 0.
    """
    def __new__(cls, alpha):
        return (
            HadamardBS() >>
            ZMeasurementDR(alpha)
        )


class FusionTypeI(Diagram):
    r"""
    Type-I fusion measurement on two dual-rail photonic qubits.

    This probabilistic operation interferes one rail of
    each qubit on a 50/50 beam-splitter, performs
    number-resolving detection on the ancillary modes, and—conditional
    on the outcome—fuses the qubits into a *single* dual-rail qubit.

    **Domain**
        ``qmode ** 4``
        (four photonic modes encoding two qubits).

    **Codomain**
        ``qmode ** 2 @ bit ** 2``
        - the surviving dual-rail qubit followed by two classical bits
        ``[s, k]`` where

        * ``s`` is the parity (success) bit
        * ``k`` is the Pauli-correction bit for feed-forward.

    Notes
    -----
    * Succeeds with probability 0.5.
    * When ``s = 1`` the fusion succeeds; the required Pauli-Z
      correction on the output qubit is ``Z^k``.

    Examples
    --------
    >>> from discopy.photonic.modes import Create, FusionTypeI
    >>> circuit = Create(1, 0, 1, 0) >> FusionTypeI()
    >>> circuit.draw(doctest="docs/_static/photonic/fusioni.svg")

    .. image:: /_static/photonic/fusioni.svg
        :align: center
    """
    def __new__(cls):
        # pylint: disable=invalid-name
        kraus_map_fusion_I = (
            diagram.Mode(1) @ diagram.Swap(
                diagram.Mode(1),
                diagram.Mode(1)
                ) @ diagram.Mode(1) >>
            diagram.Mode(1) @ HadamardBS().get_kraus() @ diagram.Mode(1) >>
            diagram.Mode(2) @ diagram.Swap(
                diagram.Mode(1),
                diagram.Mode(1)
                ) >>
            diagram.Mode(1) @ diagram.Swap(
                diagram.Mode(1),
                diagram.Mode(1)
                ) @ diagram.Mode(1)
        )

        fusion_I = Channel(
            "Fusion I", kraus_map_fusion_I
        )

        def fusion_I_function(x):
            """
            A classical function that returns two bits based on an input x,
            based on the classical logical for the Fusion type I circuit.
            """
            a = x[0]
            b = x[1]
            s = (a % 2) ^ (b % 2)
            k = int(s*b + (1-s)*(1 - (a + b)/2)) % 2
            return [s, k]

        classical_function_I = ClassicalFunction(
            fusion_I_function,
            mode**2,
            bit**2
        )

        return (
            fusion_I >>
            qmode**2 @ NumberResolvingMeasurement(2) >>
            qmode**2 @ classical_function_I
        )


class Swap(channel.Permutation):
    """
    Swap channel of ``left`` modes past ``right`` modes, its constructor
    taking its fields: the two numbers of modes and the type ``typ`` of a
    mode, :code:`qmode` or a delay of it. Its delay is the swap of the
    delayed mode, as that of a structural box is (next#992).

    Example
    -------
    >>> assert Swap(2, 1).cod == Swap(1, 2).dom == qmode ** 3
    >>> assert Swap(2, 1) >> Swap(1, 2) == Swap(2, 1) >> Swap(2, 1).dagger()
    >>> from discopy import photonic
    >>> swap = Swap(1, 2).delay()
    >>> assert swap.dom == Swap(1, 2).dom.delay()
    >>> assert swap == Swap(1, 2, typ=qmode.delay())
    >>> assert eval(repr(swap)) == swap and swap.dagger() == Swap(2, 1).delay()
    """

    def __new__(cls, left=1, right=1, typ=qmode):
        del left, right, typ
        return super().__new__(cls)

    def __init__(self, left=1, right=1, typ=qmode):
        self.typ, self.left, self.right = typ, typ**left, typ**right
        super().__init__(self.left @ self.right, [
            *range(left, left + right), *range(left)])

    __str__ = Channel.__str__

    def __getnewargs__(self):
        return len(self.left), len(self.right), self.typ

    def to_tree(self) -> dict:
        typ = {} if self.typ == qmode else {"typ": self.typ.to_tree()}
        return {"factory": factory_name(type(self)),
                "left": len(self.left), "right": len(self.right), **typ}

    @classmethod
    def from_tree(cls, tree: dict):
        return cls(tree["left"], tree["right"],
                   from_tree(tree["typ"]) if "typ" in tree else qmode)

    def dagger(self):
        return type(self)(len(self.right), len(self.left), self.typ)

    def __repr__(self):
        typ = "" if self.typ == qmode else f", typ={self.typ!r}"
        return f"{factory_name(type(self))}"\
            f"({len(self.left)}, {len(self.right)}{typ})"


class PhotonLoss(Channel):
    """
    Photon loss channel that models the loss of a photon
    with a given survival probability.

    Examples
    -------
    >>> loss_single = PhotonLoss(0.25)
    >>> loss_double = PhotonLoss(0.5) >> PhotonLoss(0.5)
    >>> assert np.allclose(
    ...     (loss_single.double().to_tensor().to_quimb()^...).data,
    ...     (loss_double.double().to_tensor().to_quimb()^...).data
    ... )

    Survival probability of 0.0 means the photon is lost with certainty:

    >>> loss = Create(1) >> PhotonLoss(0.0)
    >>> zero_state = Create(0)
    >>> assert np.allclose(
    ...     (loss.double().to_tensor().to_quimb()^...).data,
    ...     (zero_state.double().to_tensor().to_quimb()^...).data
    ... )

    Survival probability of 1.0 means the photon is never lost:

    >>> loss = Create(1) >> PhotonLoss(1.0)
    >>> one_state = Create(1)
    >>> assert np.allclose(
    ...     (loss.double().to_tensor().to_quimb()^...).data,
    ...     (one_state.double().to_tensor().to_quimb()^...).data
    ... )
    """

    serialised_attrs = ("p_survive", "dom", "cod", "is_dagger", "time_step")

    def __init__(self, p_survive):
        self.p_survive = p_survive
        kraus = (
            zw.W(2) >>
            zw.Endo(p_survive**0.5) @ zw.Endo((1-p_survive)**0.5)
        )
        super().__init__(
            f"Loss({p_survive})",
            kraus,
            qmode,
            qmode @ channel.Ty(),
            env=qmode.single()
        )
        self.data = p_survive

    def lambdify(self, *symbols, **kwargs):
        return lambda *xs: type(self)(
            lambdify(symbols, self.p_survive, **kwargs)(*xs))


class FusionTypeII(Diagram):
    r"""
    Type-II fusion measurement for dual-rail photonic qubits.

    A scheme that **consumes both
    qubits**.  After a network of four 50/50 beam-splitters and mode
    swaps, all four output modes are measured with
    number-resolving detectors.  No photonic modes remain; the
    classical outcome determines whether an entanglement link has been
    created between the neighbouring cluster-state nodes.

    **Domain**
        ``qmode ** 4``
        (two dual-rail qubits).

    **Codomain**
        ``bit ** 2``
        containing

        * ``s`` - success / parity bit
        * ``k`` - Pauli-correction bit (applied to neighbouring nodes).

    Notes
    -----
    * Success probability is 0.5.
    * On success (``s = 1``) the measurement produces a Bell-type
      entanglement; on failure the qubits are lost.

    Examples
    --------
    >>> from discopy.photonic.modes import Create, FusionTypeII
    >>> circuit = Create(1, 0, 1, 0) >> FusionTypeII()
    >>> circuit.draw(doctest="docs/_static/photonic/fusionii.svg")

    .. image:: /_static/photonic/fusionii.svg
        :align: center
    """
    def __new__(cls):
        # pylint: disable=invalid-name
        fusion_II = Channel(
            "Fusion II",
            (
                HadamardBS().get_kraus() @ HadamardBS().get_kraus() >>
                diagram.Mode(1) @ diagram.Swap(
                    diagram.Mode(1),
                    diagram.Mode(1)
                    ) @ diagram.Mode(1) >>
                diagram.Mode(1) @ HadamardBS().get_kraus() @ diagram.Mode(1) >>
                diagram.Mode(2) @ diagram.Swap(
                    diagram.Mode(1),
                    diagram.Mode(1)
                    ) >>
                diagram.Mode(1) @ diagram.Swap(
                    diagram.Mode(1),
                    diagram.Mode(1)
                    ) @ diagram.Mode(1) >>
                HadamardBS().get_kraus() @ diagram.Mode(2)
            )
        )

        def fusion_II_function(x):
            """
            A classical function that returns two bits based on an input x,
            based on the classical logical for the Fusion type II circuit.
            """
            a = x[0]
            b = x[1]
            d = x[3]
            s = (a % 2) ^ (b % 2)
            k = int(s*(b + d) + (1-s)*(1 - (a + b)/2)) % 2
            return [s, k]

        classical_function_II = ClassicalFunction(
            fusion_II_function,
            mode**4,
            bit**2
        )

        return (
            fusion_II >>
            NumberResolvingMeasurement(4) >>
            classical_function_II
        )


BS = BBS(0)


def from_bosonic_operator(n_modes, operators, scalar=1):
    """
    The diagram on ``n_modes`` optical modes of a product of creation and
    annihilation operators, applied in the order of ``operators``, a list of
    ``(mode, dagger)`` pairs, the creation when ``dagger``, times a
    ``scalar``.

    >>> number = from_bosonic_operator(1, [(0, False), (0, True)])
    >>> assert number.dom == number.cod == qmode
    """
    d = Diagram.id(qmode ** n_modes)
    annil = Channel("annil", zw.Split(2) >> zw.Select(1) @ zw.Id(1))
    create = annil.dagger()
    for idx, dagger in operators:
        if not 0 <= idx < n_modes:
            raise ValueError(f"Index {idx} out of bounds.")
        box = create if dagger else annil
        d = d >> qmode ** idx @ box @ qmode ** (n_modes - idx - 1)
    if scalar != 1:
        d = Scalar(scalar) @ d
    return d


def Id(n):
    return Diagram.id(n) if \
          isinstance(n, channel.Ty) else Diagram.id(qmode**n)
