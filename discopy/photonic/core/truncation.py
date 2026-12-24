"""
The truncation of a photonic diagram to a finite tensor network.

A mode is a wire of infinite dimension, so its tensor is cut at the number of
photons that can reach it. :func:`to_tensor` walks the boxes of a diagram in
order and, for each one:

1. :meth:`~discopy.photonic.core.diagram.Box.determine_output_dimensions`
   gives the dimensions of its outputs from those of its inputs,
2. :func:`get_max_dim_for_box` caps them by the photons in its past light
   cone,
3. :meth:`~discopy.photonic.core.diagram.Box.truncation` gives its tensor
   between those dimensions, by default by :func:`tabulate` from
   :meth:`~discopy.photonic.core.diagram.Box.truncation_specification`,
4. :meth:`~discopy.photonic.core.diagram.Box.photon_number_transform` gives
   what the light cone of a later box sees of it: by default
   :func:`photon_budget`, a box that preserves the number of photons, e.g. a
   linear optical box or a box on bits, overrides it with itself.

A box defined by an array, e.g. a box on bits, is truncated by
:func:`array_truncation`.

.. admonition:: Functions
    .. autosummary::
        :template: function.rst
        :nosignatures:
        :toctree:

        to_tensor
        sum_to_tensor
        get_max_dim_for_box
        tabulate
        photon_budget
        is_diagram_LO
        array_wire_dims
        array_truncation
        array_output_dimensions
        truncation_tensor
        embedding_tensor
"""

from __future__ import annotations

from numbers import Number
from typing import NamedTuple

import numpy as np

from discopy import tensor
from discopy.hypergraph import Dim

MAX_DIM = 10
"""
The dimension of an output wire whose number of photons a box does not
bound, e.g. the dagger of :class:`~discopy.photonic.core.zw.Divide`.
"""

UNBOUNDED = 1e20
"""
The cap of :func:`get_max_dim_for_box` for a box that does not bound the
photons it outputs, e.g. :class:`~discopy.photonic.core.zw.Multiply`.
"""


def compare_arrays_of_different_sizes(
    array_1: list | np.ndarray, array_2: list | np.ndarray, tol: float = 1e-08
) -> bool:
    """ZW diagrams which are equal in infinite dimensions
    might be intrepreted as arrays of different dimensions
    if we truncate them to a finite number of dimensions.

    The comparison is :code:`np.allclose`'s with an absolute tolerance only,
    so a NaN is unequal to everything, itself included, while two matching
    infinities are equal.

    >>> inf, nan = float("inf"), float("nan")
    >>> compare_arrays_of_different_sizes([1, 2], [1, 2, 3])
    True
    >>> compare_arrays_of_different_sizes([1, nan], [1, 2])
    False
    >>> compare_arrays_of_different_sizes([1, nan], [1, nan])
    False
    >>> compare_arrays_of_different_sizes([inf], [inf])
    True
    >>> compare_arrays_of_different_sizes([inf], [-inf])
    False
    """

    # See https://stackoverflow.com/questions/46042469/compare-two-arrays-with-different-size-python-numpy  # noqa: E501
    a, b = np.array(array_1).flatten(), np.array(array_2).flatten()
    n = min(len(a), len(b))
    return bool(np.allclose(a[:n], b[:n], rtol=0, atol=tol, equal_nan=False))


class BasisTransition(NamedTuple):
    """
    A single non-zero transition emitted by `truncation_specification`.

    For a fixed input basis index `input_index`, a box yields zero or more
    `Transition` objects, each describing one reachable output index and its
    amplitude. The caller (:func:`tabulate`) writes `amp` into the result
    tensor at index `out + input_index` (output indices first, then input).

    Attributes
    ----------
    out : Tuple[int, ...]
        Output multi-index in the box's codomain for this transition.
        Must satisfy: len(out) == len(self.cod) and
        0 <= out[i] < output_dims[i] for all i.
    amp : Union[complex, float, int, sympy.Expr]
        The complex (or symbolic) amplitude associated with this output.

    Example
    -------
    >>> assert BasisTransition(out=(1, 0), amp=1.).out == (1, 0)
    """
    out: tuple[int, ...]
    amp: Number


class EmbeddingTensor(tensor.Box):
    """
    Embedding tensor for fixing the dimensions of the output tensor.

    Example
    -------
    >>> assert (EmbeddingTensor(2, 3).array == np.eye(2, 3)).all()
    """

    serialised_attrs = (
        "input_dim", "output_dim", "dom", "cod", "is_dagger", "time_step")

    def __init__(self, input_dim: int, output_dim: int):

        embedding_array = np.zeros((output_dim, input_dim), dtype=complex)

        if input_dim < output_dim:
            embedding_array[:input_dim, :input_dim] = np.eye(input_dim)
        else:
            embedding_array[:output_dim, :output_dim] = np.eye(output_dim)

        super().__init__(
            "Embedding",
            Dim(int(input_dim)),
            Dim(int(output_dim)),
            embedding_array.T,
        )
        self.input_dim, self.output_dim = int(input_dim), int(output_dim)

    def conjugate(self):
        return self

    def dagger(self) -> EmbeddingTensor:
        """
        The dagger of the embedding of ``i`` into ``o`` dimensions, i.e. the
        embedding of ``o`` into ``i``, its array the conjugate transpose.

        >>> f = EmbeddingTensor(2, 3)
        >>> assert f.dagger() == EmbeddingTensor(3, 2)
        >>> assert (f.dagger().array == f.array.conj().T).all()
        """
        return type(self)(self.output_dim, self.input_dim)


def embedding_tensor(n, dim):
    """
    Obtain 2->dim embedding tensors on n wires.

    >>> assert embedding_tensor(2, 3).cod == Dim(3, 3)
    """
    d = EmbeddingTensor(2, dim)
    for _ in range(n - 1):
        d @= EmbeddingTensor(2, dim)
    return d


def truncation_tensor(
    input_dims: list[int], output_dims: list[int]
) -> tensor.Diagram:
    """
    The embeddings of each input dimension into its output dimension.

    >>> assert truncation_tensor([2, 4], [3, 2]).dom == Dim(2, 4)
    """
    assert len(input_dims) == len(
        output_dims
    ), "input_dims and output_dims must have the same length"

    result = EmbeddingTensor(input_dims[0], output_dims[0])
    for i, o in zip(input_dims[1:], output_dims[1:]):
        result = result @ EmbeddingTensor(i, o)
    return result


def array_wire_dims(ty, dims: list[int] = None) -> list[int]:
    """
    Per-wire dimensions of `ty` for an array-backed box: `bit` wires are
    always 2, `mode` wires take the requested dimension in `dims`
    (defaulting to 2, the only dimension a `mode` wire can have without
    one).

    >>> from discopy.photonic.core.diagram import bit, mode
    >>> assert array_wire_dims(bit @ mode, [3, 3]) == [2, 3]
    """
    if dims is None:
        dims = [2] * len(ty)
    return [
        2 if ob.is_bit else int(d)
        for ob, d in zip(ty.inside, dims)
    ]


def array_truncation(
    box, input_dims: list[int], output_dims: list[int]
) -> tensor.Box:
    """
    The truncation of a box defined by its `array`: that of a dagger is the
    dagger of the truncation of the box it daggers.

    >>> from discopy.photonic.core.diagram import Box, bit
    >>> not_ = Box("not", bit, bit, array=[[0, 1], [1, 0]])
    >>> assert array_truncation(not_, None, None).cod == Dim(2)
    """
    if output_dims is None:
        output_dims = box.determine_output_dimensions(input_dims or [])
    if box.is_dagger:
        return array_truncation(
            box.dagger(), array_wire_dims(box.cod, output_dims),
            None if input_dims is None
            else array_wire_dims(box.dom, input_dims)).dagger()
    dom_dims = array_wire_dims(box.dom, input_dims)
    cod_dims = array_wire_dims(box.cod, output_dims)
    expected_size = (
        int(np.prod(dom_dims, dtype=int))
        * int(np.prod(cod_dims, dtype=int))
    )
    size = int(np.prod(np.shape(box.array), dtype=int))
    if size != expected_size:
        raise ValueError(
            f"{box.name}: array of size {size}"
            f" does not match dom={Dim(*dom_dims)}, cod={Dim(*cod_dims)}.")
    return tensor.Box(
        box.name, dom=Dim(*dom_dims), cod=Dim(*cod_dims), data=box.array)


def array_output_dimensions(box, input_dims: list[int]) -> list[int]:
    """
    The output dimensions of a box defined by its `array`: 2 on bits, its
    input dimensions when it has as many outputs, read off its shape for a
    state, and none of these otherwise.

    >>> from discopy.photonic.core.diagram import Box, mode
    >>> state = Box("psi", mode ** 0, mode, array=[1, 0, 0])
    >>> assert array_output_dimensions(state, []) == [3]
    """
    if all(ob.is_bit for ob in box.cod.inside):
        return [2] * len(box.cod)
    if len(box.dom) == len(box.cod):
        return input_dims
    if len(box.dom) == 0:
        array = np.asarray(box.array)
        if array.ndim == len(box.cod):
            return [
                2 if ob.is_bit else int(d)
                for ob, d in zip(box.cod.inside, array.shape)
            ]
    raise NotImplementedError(
        f"{box.__class__.__name__} cannot infer output "
        "dimensions for this array-backed box from its input "
        "dimensions alone; call truncation(output_dims=...) "
        "explicitly.")


def tabulate(
    box, input_dims: list[int], output_dims: list[int]
) -> tensor.Box:
    """
    The tensor of a box between dimensions, with the amplitudes its
    :meth:`~discopy.photonic.core.diagram.Box.truncation_specification`
    gives for each input basis state.

    >>> from discopy.photonic.core.zw import Create
    >>> assert (tabulate(Create(1), [], [3]).array == [0, 1, 0]).all()
    """
    if box.is_dagger:
        input_dims, output_dims = output_dims, input_dims

    shape = (
        *[int(i) for i in output_dims],
        *[int(i) for i in input_dims]
    )
    result_matrix = np.zeros(shape, dtype=complex)

    input_ranges = [range(int(d)) for d in input_dims]
    input_combinations = np.array(
        np.meshgrid(*input_ranges)).T.reshape(-1, len(input_dims)) \
        if input_ranges else np.array([[]])

    non_zero_indices = []
    for inp in map(tuple, input_combinations):
        for trans in box.truncation_specification(inp, tuple(output_dims)):
            idx = tuple(trans.out + inp)
            non_zero_indices.append((idx, trans.amp))

    if non_zero_indices:
        configs, coeffs = map(np.array, zip(*non_zero_indices))
        idx = tuple(configs.T)
        result_matrix[idx] = coeffs

    out_dims = Dim(*[int(i) for i in output_dims])
    in_dims = Dim(*[int(i) for i in input_dims])

    if box.is_dagger:
        return tensor.Box(box.name, out_dims, in_dims, result_matrix)
    return tensor.Box(box.name, out_dims, in_dims, result_matrix).dagger()


def photon_budget(dims_in: list[int], dims_out: list[int]) -> list:
    """
    What the light cone of a later box sees of a box that does not preserve
    the number of photons: a selection of its inputs and a creation of its
    outputs, each at the largest occupation its dimension allows.

    >>> from discopy.photonic.core.zw import Create, Select
    >>> assert photon_budget([2], [3, 4]) == [Select(1), Create(2, 3)]
    """
    # pylint: disable-next=import-outside-toplevel  # zw imports this
    from discopy.photonic.core.zw import Create, Select

    result = []
    if len(dims_in) > 0:
        result.append(Select(*[int(i) - 1 for i in dims_in]))
    if len(dims_out) > 0:
        result.append(Create(*[int(i) - 1 for i in dims_out]))
    return result


def is_diagram_LO(diagram) -> bool:
    """
    Whether every box of a diagram is linear optical, i.e. preserves the
    number of photons.

    >>> from discopy.photonic.core.zw import W, ZBox
    >>> assert is_diagram_LO(W(2)) and not is_diagram_LO(ZBox(1, 1))
    """
    # pylint: disable-next=import-outside-toplevel  # zw imports this
    from discopy.photonic.core.zw import LO_ELEMENTS
    return all(isinstance(box, LO_ELEMENTS) for box in diagram.boxes)


def cone_indices(cone: list[bool], left: int, width: int) -> list[int]:
    """
    The indices, in the span of `width` wires from `left`, of the wires in
    the light cone.

    >>> cone_indices([True, False, True, True], 1, 2)
    [1]
    """
    return [i for i, wire in enumerate(cone[left:left + width]) if wire]


def get_max_dim_for_box(
    left_offset: int,
    box,
    right_offset: int,
    input_dims: list[int],
    prev_layers: list,
):
    """
    The largest dimension the outputs of `box` need: one more than the
    photons that can reach it, those of the creations in its past light cone
    and twice the dimension of each input wire of the diagram in it.

    The light cone is a mask of the mode wires of the layer, pulled back
    through `prev_layers`, the boxes before `box` with their left offsets, as
    their :meth:`~discopy.photonic.core.diagram.Box.photon_number_transform`
    gives them.

    >>> from discopy.photonic.core.zw import Create, W
    >>> merge = W(2).dagger()
    >>> assert get_max_dim_for_box(0, merge, 0, [], [(0, Create(1, 2))]) == 4
    """
    # pylint: disable=import-outside-toplevel  # they import this
    from discopy.photonic.core.diagram import Permutation
    from discopy.photonic.core.zw import Create, Endo, Divide, Multiply
    from discopy.photonic.core.control import (
        BitControlledBox, ClassicalFunctionBox, Mod2, PhotonThresholdDetector,
        _changes_photons)

    if (
        len(box.dom) == 0 or
        isinstance(box, (
            Permutation, Endo, Divide, Multiply, ClassicalFunctionBox)) or
        isinstance(box, (PhotonThresholdDetector, Mod2)) and box.is_dagger or
        isinstance(box, BitControlledBox) and _changes_photons(box)
    ):
        return UNBOUNDED

    dim_for_box = 0
    cone = (
        [False] * left_offset
        + [ob.is_mode for ob in box.dom.inside]
        + [False] * right_offset
    )

    for previous_left_offset, previous_box in prev_layers[::-1]:
        cod_len = len(previous_box.cod)
        # clamp the left offset so the span of the codomain fits the layer
        left = min(max(previous_left_offset, 0), max(0, len(cone) - cod_len))
        indices = cone_indices(cone, left, cod_len)

        if indices and isinstance(previous_box, Create):
            dim_for_box += sum(previous_box.photons[i] for i in indices)

        if isinstance(previous_box, Permutation):
            segment = cone[left:left + cod_len]
            middle = [segment[i] for i in previous_box.perm.dagger()]
        else:
            middle = [
                bool(indices) and ob.is_mode
                for ob in previous_box.dom.inside]
        cone = cone[:left] + middle + cone[left + cod_len:]

    dim_for_box += sum(
        2 * dim for wire, dim in zip(cone, input_dims) if wire) + 1
    return max(dim_for_box, 2)


def to_tensor(diagram, input_dims: list = None) -> tensor.Diagram:
    """
    The tensor network of a diagram, its input wires of `input_dims`, 2 by
    default, see the module.

    >>> from discopy.photonic.core.zw import Create, Select, W
    >>> network = to_tensor(Create(2) >> W(2) >> Select(1, 1))
    >>> assert np.isclose(network.eval().array, 2 ** .5)
    """
    # pylint: disable-next=import-outside-toplevel  # zw imports this
    from discopy.photonic.core import zw

    if input_dims is None:
        input_dims = [2 for _ in range(len(diagram.dom))]
    else:
        assert len(diagram.dom) == len(input_dims), (
            "Input dims length does not match number of input wires"
        )
    layer_dims = input_dims

    if not diagram.boxes:
        return tensor.Diagram.id(Dim(*[int(i) for i in layer_dims]))

    width = len(diagram.dom)
    prev_layers, result = [], tensor.Diagram.id(Dim(*map(int, layer_dims)))
    for box, left_offset in zip(diagram.boxes, diagram.offsets):
        right_offset = width - len(box.dom) - left_offset
        max_dim = get_max_dim_for_box(
            left_offset, box, right_offset, input_dims, prev_layers)
        dims_in = layer_dims[left_offset:left_offset + len(box.dom)]
        dims_out = [max_dim if i > max_dim else i
                    for i in box.determine_output_dimensions(dims_in)]

        prev_layers += [
            (left_offset, replacement_box) for replacement_box in
            box.photon_number_transform(dims_in, dims_out)
        ]

        left = Dim(*[int(i) for i in layer_dims[0:left_offset]])
        right = Dim(*[
            int(i) for i in layer_dims[left_offset + len(box.dom):width]])

        width += len(box.cod) - len(box.dom)
        layer = left @ box.truncation(dims_in, dims_out) @ right
        result = result >> layer
        layer_dims = (
            layer_dims[0:left_offset]
            + dims_out
            + layer_dims[left_offset + len(box.dom):]
        )

    zboxes = tensor.Id(Dim(1))
    for c in result.cod:
        zboxes @= zw.ZBox(1, 1, lambda i: 1).truncation(
            input_dims=[int(c.inside[0])], output_dims=[int(c.inside[0])]
        )
    return result >> zboxes


def sum_to_tensor(diagram, input_dims: list = None) -> tensor.Diagram:
    """
    The tensor network of a formal sum of diagrams: the sum of those of its
    terms, each embedded in the largest dimension any of them has on each
    output wire.

    >>> from discopy.photonic.core.zw import Create
    >>> network = sum_to_tensor(Create(1) + Create(2))
    >>> assert (network.eval().array == [0, 1, 1]).all()
    """
    if not diagram.terms:
        input_dims = [2] * len(diagram.dom) if input_dims is None \
            else input_dims
        assert len(diagram.dom) == len(input_dims), (
            "Input dims length does not match number of input wires"
        )
        dom = Dim(*input_dims)
        cod = Dim(*[2] * len(diagram.cod))
        return tensor.Box(
            "0", dom, cod,
            np.zeros((*dom.inside, *cod.inside), dtype=complex))

    terms = [t.to_tensor(input_dims) for t in diagram.terms]
    cods = [list(t.cod.inside) for t in terms]
    max_dims = [
        max(c[i] if len(c) > 0 else 0 for c in cods)
        for i in range(len(cods[0]))
    ]

    for i, term in enumerate(terms):
        embedding_layer = tensor.Id(1)
        for wire, d in enumerate(term.cod):
            embedding_layer = embedding_layer @ EmbeddingTensor(
                d.inside[0], max_dims[wire])
        terms[i] = terms[i] >> embedding_layer
        terms[i].cod = Dim(*max_dims)

    result = terms[0]
    for term in terms[1:]:
        result += term
    return result
