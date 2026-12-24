"""
Overview
--------

Controlled gates with classical inputs for feed-forward control, and the
boxes between modes and bits: the dual rail encoding, threshold detection and
parity.

This module implements classical control over quantum gates by defining boxes
that apply actions conditionally based on classical values. This includes
generic controlled boxes, controlled phase shifts.

Classes
-------

.. autosummary::
    :template: class.rst
    :nosignatures:
    :toctree:

    BitControlledBox
    ControlledPhaseShift
    Weight
    DualRail
    PhotonThresholdDetector
    Mod2

.. admonition:: Functions
    .. autosummary::
        :template: function.rst
        :nosignatures:
        :toctree:

        dual_rail


Examples
--------

We can construct a controlled gate acting on a quantum mode:

>>> f = lambda x: [x * 0.1, x * 0.2]
>>> box = ControlledPhaseShift(f, n_modes=2)
>>> box.draw(doctest="docs/_static/photonic/controlled_phase.svg")

A bit-controlled gate can be composed as:

>>> from discopy.photonic.core.zw import ZBox
>>> control = BitControlledBox(ZBox(1, 1, lambda x: x))
>>> control.draw(doctest="docs/_static/photonic/binary_control.svg")
"""

from copy import deepcopy
from functools import partial
from typing import Callable, List, Tuple, Iterable
from discopy import tensor
from discopy.hypergraph import Dim
from discopy.utils import factory_name
import numpy as np

from discopy.photonic.core import diagram, zw, zx
from discopy.photonic.core.truncation import (
    MAX_DIM, BasisTransition, is_diagram_LO, truncation_tensor)


class ControlBox(diagram.Box):
    pass


def _changes_photons(box) -> bool:
    """ Whether a creation or a selection is in `box`, or in the action or
    the default of a bit-controlled box in it. """
    return any(
        isinstance(inner, (zw.Create, zw.Select))
        or isinstance(inner, BitControlledBox) and (
            _changes_photons(inner.action_box)
            or _changes_photons(inner.default_box))
        for inner in box.boxes)


class ClassicalBox(diagram.Box):
    def conjugate(self):
        return self


class BitControlledBox(ControlBox):
    """
    A box controlled by a bit that switches between two boxes:
    - action_box: the box that is applied when the control bit is 1
    - default_box: the box that is applied when
    the control bit is 0 (default is Id)

    Example
    -------
    >>> from discopy.photonic.modes import Phase
    >>> from discopy.photonic.core.diagram import mode
    >>> from discopy.photonic.core.control import PhotonThresholdDetector
    >>> from discopy.photonic.core.zw import Create, ZBox
    >>> action = Phase(0.1).get_kraus()
    >>> default = ZBox(1, 1, lambda x: 1)
    >>> action_result = action.to_tensor().eval().array
    >>> default_result = default.to_tensor().eval().array
    >>> action_test = ((Create(1) >> PhotonThresholdDetector()) @
    ...         mode ** len(action.cod) >>
    ...         BitControlledBox(action)).to_tensor().eval().array
    >>> default_test = ((Create(0) >> PhotonThresholdDetector()) @
    ...         mode ** len(default.cod) >>
    ...         BitControlledBox(default)).to_tensor().eval().array
    >>> assert np.allclose(action_result, action_test)
    >>> assert np.allclose(default_result, default_test)
    """

    def __init__(
        self,
        action_box: diagram.Box,
        default_box: diagram.Box = None,
        is_dagger: bool = False,
    ):

        if default_box is None:
            default_box = diagram.Id(action_box.dom)

        assert (
            action_box.dom == default_box.dom
            and action_box.cod == default_box.cod
        ), "action_box and default_box must have the same domain and codomain"
        assert len(action_box.dom) == len(
            action_box.cod
        ), "action_box must have the same number of inputs and outputs"

        dom = action_box.cod if is_dagger else diagram.bit @ action_box.dom
        cod = diagram.bit @ action_box.cod if is_dagger else action_box.cod

        if hasattr(action_box, "name"):
            box_name = action_box.name + "_controlled"
        else:
            box_name = "controlled_box"

        super().__init__(box_name, dom, cod)

        self.action_box = action_box
        self.default_box = default_box
        self.is_dagger = is_dagger

    def photon_number_transform(self, dims_in, dims_out):
        """
        The control bit and the default box, when both the action and the
        default are linear optical and neither creates nor selects photons,
        and the photon budget of the box otherwise.
        """
        if not (is_diagram_LO(self.action_box)
                and is_diagram_LO(self.default_box))\
                or _changes_photons(self):
            return super().photon_number_transform(dims_in, dims_out)
        return zx.Z(1, 0) @ self.default_box if not self.is_dagger else \
            zx.Z(0, 1) @ self.default_box

    def determine_output_dimensions(self, input_dims: List[int]) -> List[int]:

        action_box_dims = (
            self.action_box.to_tensor(input_dims).cod.inside
            if self.is_dagger
            else self.action_box.to_tensor(input_dims[1:]).cod.inside
        )

        default_box_dims = (
            self.default_box.to_tensor(input_dims).cod.inside
            if self.is_dagger
            else self.default_box.to_tensor(input_dims[1:]).cod.inside
        )

        dims = [max(a, b) for a, b in zip(action_box_dims, default_box_dims)]

        if self.is_dagger:
            return [2, *dims]
        return dims

    def truncation(
        self, input_dims: list[int] = None, output_dims: list[int] = None
    ) -> tensor.Box:

        if self.is_dagger:
            input_dims, output_dims = output_dims, input_dims

        action_in_dim = input_dims[1:]

        array = np.zeros(
            (input_dims[0], *input_dims[1:], *output_dims), dtype=complex
        )

        default_box_tensor = self.default_box.to_tensor(action_in_dim)
        action_box_tensor = self.action_box.to_tensor(action_in_dim)

        array[0, :, :] = (
            (
                (
                    default_box_tensor
                    >> truncation_tensor(
                        default_box_tensor.cod.inside, output_dims
                    )
                ).to_quimb() ^ ...
            ).data.reshape(array[0, :, :].shape)
        )

        array[1, :, :] = (
            (
                (
                    action_box_tensor
                    >> truncation_tensor(
                        action_box_tensor.cod.inside, output_dims
                    )
                ).to_quimb() ^ ...
            ).data.reshape(array[1, :, :].shape)
        )

        if self.is_dagger:
            return tensor.Box(
                self.name, Dim(*input_dims), Dim(*output_dims), array
            ).dagger()
        return tensor.Box(
            self.name,
            Dim(*[int(d) for d in input_dims]),
            Dim(*[int(d) for d in output_dims]), array
        )

    def dagger(self):
        return BitControlledBox(
            self.action_box, self.default_box, not self.is_dagger
        )

    def conjugate(self):
        return BitControlledBox(
            self.action_box.conjugate(),
            self.default_box.conjugate(),
            self.is_dagger,
        )


def negate_phases(function: Callable[[List[int]], List[int]],
                  configuration: List[int]) -> List[int]:
    """
    The phases `function` gives a control `configuration`, negated: the data
    of the conjugate of a :class:`ControlledPhaseShift`. It is a function of
    the module rather than a closure so that a conjugated box pickles
    whenever the box it is the conjugate of does.

    >>> negate_phases(lambda xs: [0.25 * xs[0], 0.5], [2])
    [-0.5, -0.5]
    """
    return [-y for y in function(configuration)]


class ControlledPhaseShift(ControlBox):
    """
    A controlled phase shift on modes, where the control
    is a natural number and
    the phase applied is determined by a user-defined function.

    The function maps each control value to a list
    of real values (interpreted as 2π multiples of phase shifts).

    Example
    -------
    >>> from discopy.photonic.core.diagram import Id, Ty, mode
    >>> from discopy.photonic.core.zw import Create, ZBox
    >>> f = lambda x: [x[0]*0.1, x[0]*0.2, x[0]*0.3]
    >>> n = len(f([0]))
    >>> controlled_phase = (Create(2) @ mode ** n >>
    ...                     ControlledPhaseShift(f, n_modes=n))
    >>> zbox = Id(Ty())
    >>> for y in f([2]):
    ...     zbox @= ZBox(1, 1,
    ...         lambda i, y=y: np.exp(2 * np.pi * 1j * y) ** i)
    >>> assert np.allclose(controlled_phase.to_tensor().eval().array,
    ...                    zbox.to_tensor().eval().array)

    Conjugation negates every phase, i.e. it sends :math:`e^{2 i \\pi y}` to
    :math:`e^{-2 i \\pi y}`, so the truncation of the conjugate is the
    complex conjugate of the truncation:

    >>> box = ControlledPhaseShift(f, n_modes=n)
    >>> dims = [3] * (n + 1)
    >>> truncate = lambda b: b.truncation(
    ...     dims, b.determine_output_dimensions(dims)).array
    >>> assert np.allclose(truncate(box.conjugate()),
    ...                    np.conjugate(truncate(box)))
    """

    def __init__(
        self,
        function: Callable[[List[int]], List[int]],
        n_modes: int = 1,
        n_control_modes: int = 1,
        is_dagger: bool = False,
    ):

        dom = diagram.mode ** n_modes if is_dagger \
            else diagram.mode ** (n_modes + n_control_modes)
        cod = diagram.mode ** (n_modes + n_control_modes) if is_dagger \
            else diagram.mode ** n_modes

        super().__init__("ControlledPhase", dom, cod)
        self.n_modes = n_modes
        self.function = function
        self.is_dagger = is_dagger
        self.n_control_modes = n_control_modes

    def truncation(
        self, input_dims: list[int] = None, output_dims: list[int] = None
    ) -> tensor.Box:

        if self.is_dagger:
            input_dims, output_dims = output_dims, input_dims

        array = np.zeros((*input_dims, *output_dims), dtype=complex)

        input_combinations = np.array(
            np.meshgrid(*[range(i) for i
                          in input_dims[:self.n_control_modes]]),
        ).T.reshape(-1, len(input_dims[:self.n_control_modes]))

        for i in input_combinations:
            cell = tuple(i)
            fx = self.function(i)
            zbox = diagram.Id(diagram.Ty())
            for y in fx:
                zbox @= zw.ZBox(
                    1, 1, lambda x, y=y: np.exp(2 * np.pi * 1j * y) ** x
                )

            zbox = zbox.to_tensor(input_dims[self.n_control_modes:])
            array[cell] = (
                (zbox >> truncation_tensor(zbox.cod.inside, output_dims))
                .eval()
                .array.reshape(array[cell].shape)
            )

        if self.is_dagger:
            return tensor.Box(
                self.name, Dim(*input_dims), Dim(*output_dims), array
            ).dagger()
        return tensor.Box(
            self.name, Dim(*input_dims), Dim(*output_dims), array
        )

    def determine_output_dimensions(self, input_dims: List[int]) -> List[int]:
        if self.is_dagger:
            return [MAX_DIM]*self.n_control_modes + input_dims
        return input_dims[self.n_control_modes:]

    def dagger(self):
        return ControlledPhaseShift(
            self.function, self.n_modes,
            self.n_control_modes, not self.is_dagger
        )

    def conjugate(self):
        return ControlledPhaseShift(
            partial(negate_phases, self.function),
            self.n_modes, self.n_control_modes, self.is_dagger
        )


class ClassicalFunctionBox(ClassicalBox):

    def __init__(
        self,
        function: Callable[[List[int]], List[int]],
        dom: diagram.Ty,
        cod: diagram.Ty,
        is_dagger: bool = False,
    ):

        assert all(
            d == cod[0] for d in cod
        ), "cod must be either all modes or all bits"
        assert all(
            d == dom[0] for d in dom
        ), "dom must be either all modes or all bits"

        super().__init__("F", dom, cod)

        self.function = function
        self.output_size = len(cod)
        self.is_dagger = is_dagger

    def truncation_specification(
        self,
        inp: Tuple[int, ...] = None,
        max_output_dims: Tuple[int, ...] = None
    ) -> Iterable[BasisTransition]:
        out = self.function(inp)
        if out is None:
            return

        if isinstance(out, (list, tuple)):
            out = tuple(int(x) for x in out)
        else:
            out = (int(out),)

        if any(
            x < 0 or x >= int(max_output_dims[i])
            for i, x in enumerate(out)
        ):
            return

        yield BasisTransition(out=out, amp=1.0)

    def determine_output_dimensions(self, input_dims: List[int]) -> List[int]:
        if all(ob.is_mode for ob in self.cod.inside):
            return [MAX_DIM] * self.output_size
        if all(ob.is_bit for ob in self.cod.inside):
            return [2] * self.output_size
        return [int(max(input_dims))] * self.output_size

    def dagger(self):
        return ClassicalFunctionBox(
            self.function, self.cod, self.dom, not self.is_dagger
        )


class Weight(ClassicalBox):
    """
    The effect weighting each basis state of its wires by a `function` of
    their values, a list as for :class:`ClassicalFunctionBox`: the diagonal
    functional :math:`|n\\rangle \\mapsto f(n)`.

    >>> from discopy.photonic.core.zw import Create
    >>> parity = Weight(lambda n: (-1) ** n[0], diagram.mode)
    >>> [complex((Create(n) >> parity).to_tensor().eval().array)
    ...  for n in (1, 2)]
    [(-1+0j), (1+0j)]

    It has no dagger: on a mode, the state :math:`\\sum_n f(n) |n\\rangle`
    it would be has an infinite norm for a function such as the parity.
    """
    has_dagger = False

    def __init__(self, function: Callable[[List[int]], complex],
                 dom: diagram.Ty):
        super().__init__("Weight", dom, diagram.Ty())
        self.function = function

    def dagger(self):
        """
        A weight has no dagger, see above.

        >>> Weight(lambda n: 1, diagram.mode).dagger()
        Traceback (most recent call last):
        ...
        NotImplementedError: Weight does not support dagger
        """
        raise NotImplementedError("Weight does not support dagger")

    def truncation_specification(
        self,
        inp: Tuple[int, ...] = None,
        max_output_dims: Tuple[int, ...] = None
    ) -> Iterable[BasisTransition]:
        yield BasisTransition(
            out=(), amp=np.conj(complex(self.function(list(inp)))))

    def determine_output_dimensions(self, input_dims: List[int]) -> List[int]:
        return []


class BinaryMatrixBox(ClassicalBox):
    """
    Represents a linear transformation over
    GF(2) using matrix multiplication.

    Example
    -------
    >>> from discopy.photonic.core.zx import X
    >>> from discopy.photonic.core.diagram import Scalar
    >>> xor = X(2, 1) @ Scalar(np.sqrt(2))
    >>> matrix = [[1, 1]]
    >>> m_res = BinaryMatrixBox(matrix).to_tensor().eval().array
    >>> xor_res = xor.to_tensor().eval().array
    >>> assert np.allclose(m_res, xor_res)

    """

    def __init__(self, matrix: np.ndarray, is_dagger: bool = False):

        matrix = np.array(matrix)
        if len(matrix.shape) == 1:
            matrix = matrix.reshape(1, -1)

        cod = diagram.bit ** (len(matrix[0]) if is_dagger else len(matrix))
        dom = diagram.bit ** (len(matrix) if is_dagger else len(matrix[0]))

        super().__init__("LogicalMatrix", dom, cod)

        self.matrix = matrix
        self.is_dagger = is_dagger

    def setoid(self):
        """
        The matrix is what a logical matrix box means and is in none of its
        name, the constant :code:`"LogicalMatrix"`, its boundary or its data,
        so two of them over the same bits were equal. It is compared **modulo
        2**, the transformation being the one over GF(2): two matrices
        congruent mod 2 compute the same map.

        >>> identity, swap = [[1, 0], [0, 1]], [[0, 1], [1, 0]]
        >>> assert BinaryMatrixBox(identity) != BinaryMatrixBox(swap)
        >>> assert BinaryMatrixBox(identity) == BinaryMatrixBox(identity)
        >>> assert BinaryMatrixBox([[0]]) == BinaryMatrixBox([[2]])
        """
        return super().setoid() + (
            tuple(map(tuple, (np.asarray(self.matrix) % 2).tolist())), )

    def truncation_specification(
        self,
        inp: Tuple[int, ...] = None,
        max_output_dims: Tuple[int, ...] = None
    ) -> Iterable[BasisTransition]:
        def f(x):
            if not isinstance(x, np.ndarray):
                x = np.array(x, dtype=np.uint8)
            if len(x.shape) == 1:
                x = x.reshape(-1, 1)
            A = np.array(self.matrix, dtype=np.uint8)

            return list(((A @ x) % 2).reshape(1, -1)[0])

        yield from ClassicalFunctionBox(
            f, self.dom, self.cod
        ).truncation_specification(inp, max_output_dims)

    def determine_output_dimensions(self,
                                    input_dims: List[int]) -> List[int]:
        return ClassicalFunctionBox(
            None, self.dom, self.cod
        ).determine_output_dimensions(input_dims)

    def dagger(self):
        return BinaryMatrixBox(self.matrix, not self.is_dagger)

    def conjugate(self):
        return self


class DualRail(diagram.Box):
    """
    A map from :code:`Bit` to :code:`Mode` using the dual rail encoding.

    >>> assert DualRail().cod == diagram.mode @ diagram.mode
    >>> assert DualRail().dagger().dagger() == DualRail()
    """

    serialised_attrs = (
        "is_dagger", "internal_state", "dom", "cod", "time_step")
    __str__ = diagram.unqualified_repr

    def __init__(self,
                 is_dagger=False,
                 internal_state=None):
        dom = diagram.mode ** 2 if is_dagger else diagram.bit
        cod = diagram.bit if is_dagger else diagram.mode ** 2
        super().__init__("2R", dom, cod)
        self.internal_state = None if internal_state is None\
            else np.asarray(internal_state).tolist()
        self.is_dagger = is_dagger

    def setoid(self):
        """
        The internal state of the photon is in no other component, so two
        encodings in different states were equal.

        >>> assert DualRail() != DualRail(internal_state=[1, 0])
        >>> assert DualRail() == DualRail()
        """
        return super().setoid() + (diagram.hashable(self.internal_state), )

    def photon_number_transform(self, dims_in, dims_out):
        prev_layers = []
        prev_layers.append(zx.Z(1, 0) if not self.is_dagger else zx.Z(0, 1))
        prev_layers.append(zw.Create(1) if not self.is_dagger else zx.Z(1, 0))
        box = deepcopy(self)
        if not self.is_dagger:
            box.dom = diagram.mode
        prev_layers.append(box)
        return prev_layers if not self.is_dagger else prev_layers[::-1]

    def conjugate(self):
        return self

    def truncation_specification(
        self,
        inp: Tuple[int, ...] = None,
        max_output_dims: Tuple[int, ...] = None
    ) -> Iterable[BasisTransition]:
        out = (1, 0) if inp[0] == 0 else (0, 1)
        yield BasisTransition(
            out=out,
            amp=1.0
        )

    def determine_output_dimensions(self,
                                    input_dims: list[int]) -> list[int]:
        """Determine the output dimensions"""
        if self.is_dagger:
            return [2]
        return [2, 2]

    def inflate(self, d):
        assert self.internal_state is not None, \
            "Internal state must be provided"
        assert len(self.internal_state) == d, \
            "Internal state must be of len d"

        dgrm = DualRail() >> diagram.Diagram.tensor(
            *[
                zw.W(d) >> diagram.Diagram.tensor(
                    *[zw.Endo(d_i) for d_i in self.internal_state])
                for _ in range(2)
            ]
        )
        if self.is_dagger:
            return dgrm.dagger()
        return dgrm

    def dagger(self) -> diagram.Diagram:
        return DualRail(not self.is_dagger,
                        internal_state=self.internal_state).delay(
                            self.time_step or 0)


class PhotonThresholdDetector(diagram.Box):
    """
    Photon-number non-resolving detector from mode to bit.
    Detects whether one or more photons are present.

    >>> from discopy.photonic.core.zw import Create
    >>> array = (Create(2) >> PhotonThresholdDetector()).to_tensor().eval()
    >>> assert np.allclose(array.array, [0, 1])
    """

    serialised_attrs = ("is_dagger", "dom", "cod", "time_step")
    __str__ = diagram.unqualified_repr

    def __init__(self, is_dagger=False):
        if is_dagger:
            super().__init__("PTD dagger", diagram.bit, diagram.mode)
        else:
            super().__init__("PTD", diagram.mode, diagram.bit)
        self.is_dagger = is_dagger

    def photon_number_transform(self, dims_in, dims_out):
        prev_layers = []
        if self.is_dagger:
            prev_layers.append(zx.Z(1, 0))
            prev_layers.append(zw.Create(dims_out[0]-1))
        else:
            prev_layers.append(zw.Select(0))
            prev_layers.append(zx.Z(0, 1))
        return prev_layers

    def truncation_specification(
        self,
        inp: Tuple[int, ...] = None,
        max_output_dims: Tuple[int, ...] = None
    ) -> Iterable[BasisTransition]:
        yield BasisTransition(
            out=(0,) if inp[0] == 0 else (1,),
            amp=1.0
        )

    def determine_output_dimensions(self, input_dims):
        if self.is_dagger:
            return [MAX_DIM] * len(input_dims)
        return [2] * len(input_dims)

    def conjugate(self):
        return self

    def dagger(self):
        return PhotonThresholdDetector(not self.is_dagger).delay(
            self.time_step or 0)

    def inflate(self, d):
        dgrm = zw.Add(d) >> PhotonThresholdDetector()
        if self.is_dagger:
            return dgrm.dagger()
        return dgrm


def dual_rail(n, internal_states=None):
    """
    Encode n qubits into 2n modes via the dual-rail encoding.

    >>> assert dual_rail(2) == DualRail() @ DualRail()
    """

    if internal_states is None:
        d = DualRail()
        for _ in range(n - 1):
            d @= DualRail()
    else:
        d = DualRail(internal_state=internal_states[0])
        for state in internal_states[1:]:
            d @= DualRail(internal_state=state)
    return d


class Mod2(zw.ZWBox):
    """
    Reduces a classical mode to its parity (even/odd), i.e., modulo 2.

    Example
    -------
    >>> m2 = Mod2()
    >>> array = m2.to_tensor(input_dims=[5]).eval().array
    >>> import numpy as np
    >>> assert np.allclose([np.argmax(array[i]) for i in range(5)],
    ...    [i % 2 for i in range(5)])
    """

    def __init__(self, is_dagger: bool = False):
        dom = diagram.bit if is_dagger else diagram.mode
        cod = diagram.mode if is_dagger else diagram.bit
        super().__init__("Mod2", dom, cod)
        self.is_dagger = is_dagger

    def photon_number_transform(self, dims_in, dims_out):
        prev_layers = []
        if self.is_dagger:
            prev_layers.append(zx.Z(1, 0))
            prev_layers.append(zw.Create(dims_out[0] - 1))
        else:
            prev_layers.append(zw.Select(0))
            prev_layers.append(zx.Z(0, 1))
        return prev_layers

    def truncation_specification(
        self,
        inp: Tuple[int, ...] = None,
        max_output_dims: Tuple[int, ...] = None
    ) -> Iterable[BasisTransition]:
        yield BasisTransition(
            out=(inp[0] % 2,), amp=1.0
        )

    def determine_output_dimensions(self, input_dims: List[int]) -> List[int]:
        if self.is_dagger:
            return [MAX_DIM]
        return [2]

    def conjugate(self):
        return self

    def dagger(self):
        return Mod2(not self.is_dagger).delay(self.time_step or 0)

    def __repr__(self):
        if self.time_step:
            return diagram.Box.__repr__(self)
        dagger = "is_dagger=True" if self.is_dagger else ""
        return f"{factory_name(type(self))}({dagger})"

    __str__ = diagram.unqualified_repr
