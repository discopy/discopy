"""
Overview
--------

:class:`zw` diagrams [FSP+23]_ and their
mapping to :class:`tensor.Diagram` from
DisCoPy [FTC21]_. :class:`zw` enables
us to express a wider class of linear maps
on the bosonic Fock space than by simply using
the physically motivated diagarms of
:class:`lo`. This however means that some of the
maps might not be directly physically realisable.

The calculus is encompassing both the :class:`lo`
and :class:`path` calculi.

Generators and diagrams
------------------------

.. autosummary::
    :template: class.rst
    :nosignatures:
    :toctree:

    W
    ZBox
    Create
    Select
    Endo


Examples of usage
------------------

Let's check the axioms of :class:`zw`. The examples also
showcase the option to map :class:`zw` diagrams to tensors
which can be evaluated using :code:`DisCoPy` (with :code:`tensor.eval()`)
or using :code:`quimb` (with :code:`tensor.to_quimb()`).

**W commutativity**

>>> from discopy.photonic.core.truncation import (
...     compare_arrays_of_different_sizes)
>>> from discopy.symmetric import Equation
>>> bSym_l = W(2)
>>> bSym_r = W(2) >> SWAP
>>> assert compare_arrays_of_different_sizes(\\
...             (bSym_l.to_tensor().to_quimb()^...).data,\\
...             bSym_r.to_tensor().eval().array)
>>> Equation(bSym_l, bSym_r, symbol="$=$").draw(\\
... doctest="docs/_static/photonic/zw_commutativity.svg")

.. image:: /_static/photonic/zw_commutativity.svg
    :align: center

**W associativity**

>>> bAso_l = W(2) >> W(2) @ Id(1)
>>> bAso_r = W(2) >> Id(1) @ W(2)
>>> assert compare_arrays_of_different_sizes(\\
...             bAso_l.to_tensor().eval().array,\\
...             bAso_r.to_tensor().eval().array)
>>> Equation(bAso_l, bAso_r, symbol="$=$").draw(\\
... doctest="docs/_static/photonic/zw_associativity.svg")

.. image:: /_static/photonic/zw_associativity.svg
    :align: center

**W unit**

>>> bId_l = W(2) >> Select(0) @ Id(1)
>>> bId_r = W(2) >> Id(1) @ Select(0)
>>> assert compare_arrays_of_different_sizes(\\
...             bId_l.to_tensor().eval().array,\\
...             bId_r.to_tensor().eval().array)
>>> Equation(bId_l, bId_r, symbol="$=$").draw(\\
... doctest="docs/_static/photonic/zw_unit.svg")

.. image:: /_static/photonic/zw_unit.svg
    :align: center

**W bialgebra**

>>> bBa_l = W(2) @ W(2) >>\\
...             Id(1) @ SWAP @ Id(1) >>\\
...             W(2).dagger() @ W(2).dagger()
>>> bBa_r = W(2).dagger() >> W(2)
>>> assert compare_arrays_of_different_sizes(\\
...             bBa_l.to_tensor().eval().array,\\
...             bBa_r.to_tensor().eval().array)
>>> Equation(bBa_l, bBa_r, symbol="$=$").draw(\\
... doctest="docs/_static/photonic/zw_bialgebra.svg")

.. image:: /_static/photonic/zw_bialgebra.svg
    :align: center

**ZW bialgebra**

>>> from math import factorial
>>> N = [float(np.sqrt(factorial(i))) for i in range(5)]
>>> frac_N = [float(1/np.sqrt(factorial(i))) for i in range(5)]
>>> bZBA_l = ZBox(1,2,N) @ ZBox(1, 2, N) >>\\
...             Id(1) @ SWAP @ Id(1) >>\\
...             W(2).dagger() @ W(2).dagger() >>\\
...             Id(1) @ ZBox(1, 1, frac_N)
>>> bZBA_r = W(2).dagger() >> ZBox(1,2,[1, 1, 1, 1, 1])
>>> assert compare_arrays_of_different_sizes(\\
...             bZBA_l.to_tensor().eval().array,\\
...             bZBA_r.to_tensor().eval().array)
>>> Equation(bZBA_l, bZBA_r, symbol="$=$").draw(\\
... doctest="docs/_static/photonic/zw_zw_bialgebra.svg")

.. image:: /_static/photonic/zw_zw_bialgebra.svg
    :align: center


**Z copies n-photon states**

>>> K0_infty_l = Create(4) >> ZBox(1,2,[1, 1, 1, 1, 1])
>>> K0_infty_r = Create(4) @ Create(4)
>>> assert compare_arrays_of_different_sizes(\\
...             K0_infty_l.to_tensor().eval().array,\\
...             K0_infty_r.to_tensor().eval().array)
>>> Equation(K0_infty_l, K0_infty_r, symbol="$=$").draw(\\
... doctest="docs/_static/photonic/zw_z_copies.svg")

.. image:: /_static/photonic/zw_z_copies.svg
    :align: center


**Check Lemma B7 from 2306.02114**

>>> lemma_B7_l = Id(1) @ W(2).dagger() >> \\
...             ZBox(2,0,lambda i: 1)
>>> lemma_B7_r = W(2) @ Id(2) >>\\
...             Id(1) @ Id(1) @ SWAP >>\\
...             Id(1) @ SWAP @ Id(1) >>\\
...             ZBox(2,0,lambda i: 1) @ ZBox(2,0,lambda i: 1)
>>> assert compare_arrays_of_different_sizes(\\
...             lemma_B7_l.to_tensor().eval().array,\\
...             lemma_B7_r.to_tensor().eval().array)
>>> Equation(lemma_B7_l, lemma_B7_r, symbol="$=$").draw(\\
... doctest="docs/_static/photonic/zw_lemma_B7.svg")

.. image:: /_static/photonic/zw_lemma_B7.svg
    :align: center
"""

from typing import List, Union, Tuple, Iterable
import numpy as np
from discopy.hypergraph import Dim
from discopy.matrix import backend, repr_nonfinite
from discopy import messages, tensor
from discopy.utils import factory_key, factory_name
from discopy.quantum.gates import format_number
from discopy.photonic.core import diagram
from discopy.photonic.core.diagram import hashable
from discopy.photonic.core.path import Matrix, occupation_numbers
from discopy.photonic.core.truncation import (
    MAX_DIM, BasisTransition, compare_arrays_of_different_sizes)


def listed(internal_states: tuple) -> tuple[list, ...]:
    """
    The internal states as lists of numbers, which is how a box keeps them,
    so that its representation and its tree read them back: they are
    declared as lists and used as arrays, and `STYLE.md` reads a
    representation holding an array up to elision.

    >>> listed((np.array([1, 0]), [0, 1]))
    ([1, 0], [0, 1])
    """
    return tuple(np.asarray(state).tolist() for state in internal_states)


def multinomial(lst: list) -> int:
    """
    Returns the multinomial coefficient for a given list of numbers.

    >>> multinomial([2, 1])
    3
    """
    # https://stackoverflow.com/questions/46374185/does-python-have-a-function-which-computes-multinomial-coefficients
    res, i = 1, int(sum(lst))
    i0 = lst.index(max(lst))
    for a in lst[:i0] + lst[i0 + 1:]:
        for j in range(1, a + 1):
            res *= i
            res //= j
            i -= 1
    return res


def _build_w_layer(n_nonzero_counts, dagger=False):
    layer = Id(0)
    for count in n_nonzero_counts:
        if count > 1:
            w_gate = W(count)
            layer @= w_gate.dagger() if dagger else w_gate
        elif count == 1:
            layer @= Id(1)
        else:
            layer @= Create(0) if dagger else Select(0)
    return layer


def matrix_to_zw(U, dense=False):
    """
    The ZW diagram of a matrix: a W layer, an endomorphism per entry, a
    permutation and a dual W layer. A zero entry is left out unless
    :code:`dense`, which keeps every entry, e.g. one whose value is zero at
    a point but whose derivative is not.

    >>> U = np.array([[0, 1j], [1, 0]])
    >>> assert np.allclose(matrix_to_zw(U).to_path().array, U)
    """
    nonzero = np.ones(U.shape, dtype=bool) if dense\
        else np.asarray(U != 0, dtype=bool)
    diagram = _build_w_layer(nonzero.sum(axis=1), dagger=False)

    # endomorphism layer
    endo_layer = Id(0)
    rows, cols = np.nonzero(nonzero)
    for r, c in zip(rows, cols):
        endo_layer @= Endo(U[r, c])

    diagram >>= endo_layer

    # permutation: the position of each nonzero entry, read row by row,
    # sent to its position read column by column
    sorted_indices = np.lexsort((rows, cols))
    flat = U.shape[1] * rows[sorted_indices] + cols[sorted_indices]
    nonzero_before = np.concatenate([[0], np.cumsum(nonzero.flatten())])
    permutation = [int(nonzero_before[i]) for i in flat]

    if permutation:
        diagram = diagram.permute(*permutation)

    # W-dagger layer
    diagram >>= _build_w_layer(nonzero.sum(axis=0), dagger=True)

    return diagram


class ZWBox(diagram.Box, diagram.Diagram):
    """
    Box in a :class:`Diagram`, linear optical unless it says otherwise: it
    preserves the number of photons, so the light cone of a truncation sees
    it as it is.

    >>> assert W(2).photon_number_transform([2], [2, 2]) == [W(2)]
    """

    def __init__(self, name, dom, cod, **params):
        if isinstance(dom, int):
            dom = diagram.mode ** dom
        if isinstance(cod, int):
            cod = diagram.mode ** cod
        super().__init__(name=name, dom=dom, cod=cod, **params)

    def photon_number_transform(self, dims_in, dims_out):
        """
        A linear optical box is seen as it is by the light cone.

        >>> assert Create(1).photon_number_transform([], [2]) == [Create(1)]
        """
        return [self]


class IndexableAmplitudes:
    """Since the amplitudes can be an infinite list,
    we can specify them as a function instead of an explicit list.
    The class is a wrapper for the function which allows to
    index the function as if it was a list.

    >>> f = lambda i: i
    >>> amplitudes = IndexableAmplitudes(f)
    >>> assert amplitudes[0] == 0

    Note
    ----
    Equality is **intensional**, as on a :class:`~discopy.stream.Ty`: two
    amplitudes are equal when they hold the same function, conjugated or
    not, since equality of functions is undecidable. Two lambdas are never
    equal, however alike their code, and the amplitudes are unhashable, as
    a stream is, since the only hash that agrees with identity is the
    address of the function, which the determinism of `STYLE.md` rules out.

    >>> assert IndexableAmplitudes(f) == IndexableAmplitudes(f)
    >>> assert IndexableAmplitudes(f) != IndexableAmplitudes(lambda i: i)
    >>> assert IndexableAmplitudes(f) != IndexableAmplitudes(f).conjugate()
    """

    def __init__(self, func, conj=False, name="Z(func)"):
        self.func, self.conj, self.name = func, conj, name

    def __getitem__(self, i):
        if not self.conj:
            return self.func(i)
        return np.conj(self.func(i))

    def __str__(self) -> str:
        return "function"  # pragma: no cover

    def conjugate(self):
        """
        Conjugate the amplitudes, but the :func:`occupation` numbers, which
        are real and so their own conjugate.

        >>> real = IndexableAmplitudes(occupation)
        >>> assert real.conjugate() == real
        """
        if self.func is occupation:
            return self
        return IndexableAmplitudes(
            self.func, conj=not self.conj, name=self.name
        )

    def __eq__(self, other: "IndexableAmplitudes") -> bool:
        if not isinstance(other, IndexableAmplitudes):
            return False  # pragma: no cover
        return self.func is other.func and self.conj == other.conj

    __hash__ = None


def occupation(n: int) -> int:
    """
    The default amplitudes of a :class:`ZBox`, i.e. ``n`` on ``n`` photons:
    a function of the module rather than a lambda, so that two boxes built
    with the default are equal.

    >>> assert ZBox(1, 2) == ZBox(1, 2, occupation)
    """
    return n


class W(ZWBox):
    """
    W node from the infinite ZW calculus - one input and n outputs
    """

    draw_as_spider = False
    color = "white"

    def __init__(self, n_legs: int, is_dagger: bool = False):
        dom = diagram.mode ** n_legs if is_dagger else diagram.mode
        cod = diagram.mode if is_dagger else diagram.mode ** n_legs
        super().__init__("W", dom, cod)
        self.n_legs = n_legs
        self.is_dagger = is_dagger
        self.shape = "triangle_up" if not is_dagger else "triangle_down"

    def conjugate(self):
        return self

    def truncation_specification(
        self,
        inp: Tuple[int, ...] = None,
        max_output_dims: Tuple[int, ...] = None
    ) -> Iterable[BasisTransition]:

        for config in occupation_numbers(inp[0], self.n_legs):
            if all(
                config[i] < max_output_dims[i] for i in range(self.n_legs)
            ):
                yield BasisTransition(
                    out=tuple(config),
                    amp=multinomial(config) ** 0.5
                )

    def determine_output_dimensions(self, input_dims: list[int]) -> list[int]:
        """Determine the output dimensions based on the input dimensions."""
        if self.is_dagger:
            dims_out = np.sum(np.array(input_dims) - 1) + 1
            return [dims_out]
        return [input_dims[0] for _ in range(len(self.cod))]

    def to_path(self, dtype=complex) -> Matrix:
        array = np.ones(self.n_legs)
        if self.is_dagger:
            return Matrix[dtype](array, int(self.n_legs), 1)
        return Matrix[dtype](array, 1, int(self.n_legs))

    def dagger(self) -> diagram.Diagram:
        """
        The W node the other way round, delayed as the node is.

        >>> assert W(2).delay().dagger() == W(2).dagger().delay()
        """
        return W(self.n_legs, not self.is_dagger).delay(self.time_step or 0)

    def rotate(self, left=False):
        """
        The rotation of a W node, its dagger: its amplitudes are real and
        symmetric in its legs.

        >>> assert W(2).r == W(2, is_dagger=True) == W(2).l
        >>> assert W(2, is_dagger=True).r.dom == diagram.mode
        """
        del left
        return self.dagger()

    def __repr__(self):
        if self.time_step:
            return diagram.Box.__repr__(self)
        dagger = ", is_dagger=True" if self.is_dagger else ""
        return f"{factory_name(type(self))}({self.n_legs}{dagger})"

    __str__ = diagram.unqualified_repr


class ZBox(diagram.Spider, ZWBox):
    """
    Z spider from the ZW calculus.

    A box with no legs is a scalar, and it is the **first** of its
    amplitudes: an amplitude list is read at the index its legs carry, and a
    box with no legs has no index to carry, which is how :code:`zw`'s axioms
    write a scalar — see :code:`test_scalar` and :code:`test_lemma_B6`, where
    a one-entry list is the value of a diagram fused down to a scalar. Fuse
    before you truncate: it is :code:`ZBox(0, 1, f) >> ZBox(1, 0, g)` that
    sums :code:`f(i)g(i)` over the legs it has, not the legless box. The
    reading is also the only one total on an infinite amplitude list.

    >>> ZBox(0, 0, [2]).to_tensor().eval()
    Tensor[complex]([2.+0.j], dom=Dim(1), cod=Dim(1))
    >>> ZBox(0, 0, lambda i: i + 1).to_tensor().eval()
    Tensor[complex]([1.+0.j], dom=Dim(1), cod=Dim(1))

    Its constructor takes its fields, the type of its legs last, so that it
    loads its tree and its delay is the box on the delayed type (next#731):

    >>> from discopy.utils import dumps, loads
    >>> box = ZBox(1, 2, [1, 2])
    >>> assert loads(dumps(box)) == box
    >>> assert box.delay() == ZBox(1, 2, [1, 2], diagram.mode.delay())
    """

    def __init__(
        self,
        legs_in: int = 1,
        legs_out: int = 1,
        amplitudes: Union[
            np.ndarray, list, callable, IndexableAmplitudes
        ] = occupation,
        typ: diagram.Ty | None = None,
    ):
        # if amplitudes are a function then make it indexable, "conjugable"
        if callable(amplitudes):
            self.amplitudes = IndexableAmplitudes(amplitudes)
        else:
            self.amplitudes = amplitudes
        typ = diagram.mode if typ is None else typ
        super().__init__(legs_in, legs_out, typ)
        self.legs_in = legs_in
        self.legs_out = legs_out

    photon_number_transform = diagram.Box.photon_number_transform

    @property
    def phase(self):
        """
        The amplitudes of the box, which make it a generator rather than
        the structural spider of a mode, see
        :class:`~discopy.photonic.core.diagram.Hypergraph`.

        >>> assert ZBox(1, 1, [1, 2]).phase == [1, 2]
        >>> assert ZBox(1, 1, [1, 2]).rule is None
        """
        return self.amplitudes

    def __getnewargs__(self):
        return self.legs_in, self.legs_out, self.amplitudes, self.typ

    def to_tree(self) -> dict:
        """
        The tree of a box, its amplitudes left out when they are the default
        :func:`occupation` numbers, as any field equal to its default is: a
        box with any other function as amplitudes has no tree.

        >>> from discopy.utils import dumps, loads
        >>> assert loads(dumps(ZBox(1, 2))) == ZBox(1, 2)
        >>> dumps(ZBox(1, 2, lambda i: i))
        Traceback (most recent call last):
        ...
        TypeError: A ZBox has no tree: its amplitude function is a Python ...
        """
        if not isinstance(self.amplitudes, IndexableAmplitudes):
            return super().to_tree()
        if self.amplitudes != IndexableAmplitudes(occupation):
            raise TypeError(messages.NO_TREE_CALLABLE.format(
                "A ZBox", "amplitude function"))
        return {key: value for key, value in super().to_tree().items()
                if key != "amplitudes"}

    def conjugate(self):
        return type(self)(
            self.legs_in, self.legs_out, np.conj(self.amplitudes), self.typ)

    def truncation(
        self, input_dims: list[int] = None, output_dims: list[int] = None
    ) -> tensor.Box:

        if input_dims is None:
            raise ValueError("Input dimensions must be provided.")

        # a spider with no legs is the scalar its first amplitude carries
        if self.legs_out == 0 and self.legs_in == 0:
            amplitudes = (
                self.amplitudes
                if isinstance(self.amplitudes, IndexableAmplitudes)
                else np.asarray(self.amplitudes).flatten()
            )
            return tensor.Box(
                self.name, Dim(1), Dim(1),
                np.array([amplitudes[0]], dtype=complex),
            )

        spider_dim = int(min(input_dims) if self.legs_in > 0
                         else self.determine_output_dimensions(input_dims)[0])

        # create the array
        if not isinstance(
            self.amplitudes, IndexableAmplitudes
        ) and spider_dim > len(self.amplitudes):
            diag = list(self.amplitudes) + [0] * (
                spider_dim - len(self.amplitudes)
            )
        else:
            diag = [self.amplitudes[i] for i in range(spider_dim)]
        result_matrix = np.diag(diag)

        # get the embedding layer and the leg on which to put the Z box
        embedding_layer = tensor.Id(1)
        idx_leg_zbox = 0
        for i, input_dim in enumerate(input_dims):
            embedding_layer @= (
                diagram.EmbeddingTensor(input_dim, spider_dim)
                if input_dim > spider_dim
                else tensor.Id(Dim(int(input_dim)))
            )
            if input_dim == spider_dim:
                idx_leg_zbox = i

        # put the Zbox on the leg with min dimensions
        n_legs = self.legs_in if self.legs_in > 0 else self.legs_out

        layer_zbox = (
            Dim(*[spider_dim] * idx_leg_zbox)
            @ tensor.Box(
                self.name,
                Dim(int(spider_dim)),
                Dim(int(spider_dim)),
                result_matrix,
            )
            @ Dim(*[spider_dim] * (n_legs - idx_leg_zbox - 1))
        )

        spider_layer = tensor.Spider(
            self.legs_in, self.legs_out, Dim(int(spider_dim))
        )
        full_subdiagram = (
            embedding_layer >> layer_zbox >> spider_layer
            if self.legs_in > 0
            else spider_layer >> layer_zbox
        )

        return full_subdiagram

    def determine_output_dimensions(self, input_dims: list[int]) -> list[int]:
        """Determine the output dimensions based on the input dimensions."""
        if self.legs_in > 0:
            dim = min(input_dims)
        elif isinstance(self.amplitudes, IndexableAmplitudes):
            dim = 2
        else:
            dim = max(2, np.size(self.amplitudes))
        return [dim for _ in range(len(self.cod))]

    def __repr__(self):
        """
        The representation of a box with a list of amplitudes, which reads
        back, and its string otherwise: no string of a function does.

        >>> ZBox(1, 2, [1, 1j])
        photonic.core.zw.ZBox(1, 2, [(1+0j), 1j])
        >>> print(ZBox(1, 2, [1, 1j]))
        ZBox(1, 2, [(1+0j), 1j])
        >>> print(ZBox(1, 2))
        Z(0, 1, ...)
        """
        if isinstance(self.amplitudes, IndexableAmplitudes):
            return str(self)
        amplitudes = repr_nonfinite(np.asarray(self.amplitudes).tolist())
        typ = "" if self.typ == diagram.mode else f", {self.typ!r}"
        return f"{factory_name(type(self))}"\
            f"({self.legs_in}, {self.legs_out}, {amplitudes}{typ})"

    def __str__(self):
        if not isinstance(self.amplitudes, IndexableAmplitudes):
            return diagram.unqualified_repr(self)
        amplitudes = ", ".join(str(self.amplitudes[i]) for i in range(2))
        return f"Z({amplitudes}, ...)"

    def setoid(self):
        """
        A Z box is compared exactly on its amplitudes with the trailing zeros
        dropped, so that two truncations of one amplitude list are equal and
        equality is an equivalence relation. The tolerant comparison is
        :meth:`is_close`.

        >>> assert ZBox(1, 1, [1, 2]) == ZBox(1, 1, [1, 2, 0])
        >>> assert ZBox(1, 1, [1]) != ZBox(1, 1, [1, 2])
        >>> nan = float("nan")
        >>> assert ZBox(1, 1, [nan]) == ZBox(1, 1, [nan])
        >>> assert ZBox(1, 1, [nan + 1j]) != ZBox(1, 1, [nan + 2j])
        >>> assert hash(ZBox(1, 1, [1, 2])) == hash(ZBox(1, 1, [1, 2, 0]))
        """
        amplitudes = self.amplitudes
        if not isinstance(amplitudes, IndexableAmplitudes):
            amplitudes = list(np.asarray(amplitudes, dtype=complex).flatten())
            while amplitudes and amplitudes[-1] == 0:
                amplitudes.pop()
            amplitudes = tuple(tuple(
                "nan" if np.isnan(x) else x for x in (a.real, a.imag))
                for a in amplitudes)
        return super().setoid() + (amplitudes, )

    def is_close(self, other: "ZBox") -> bool:
        """
        Whether two Z boxes agree up to rounding on their common amplitudes.

        >>> assert ZBox(1, 1, [1]).is_close(ZBox(1, 1, [1 + 1e-10, 2]))
        >>> assert not ZBox(1, 1, [1]).is_close(ZBox(1, 1, [1]).delay())
        """
        if (
            not isinstance(other, ZBox)
            or self.typ != other.typ
            or self.legs_in != other.legs_in
            or self.legs_out != other.legs_out
        ):
            return False
        if isinstance(self.amplitudes, IndexableAmplitudes):
            return self.amplitudes == other.amplitudes
        return compare_arrays_of_different_sizes(
            self.amplitudes, other.amplitudes
        )

    def dagger(self) -> diagram.Diagram:
        return type(self)(
            self.legs_out, self.legs_in, np.conj(self.amplitudes), self.typ)

    def rotate(self, left=False):
        """
        The rotation of a Z box, its legs swapped: it is diagonal in the
        basis of occupation numbers, whose spiders are the cups and caps of
        a mode.

        >>> box = ZBox(1, 2, [1, 2])
        >>> assert box.r == ZBox(2, 1, [1, 2]) == box.l
        """
        del left
        return type(self)(
            self.legs_out, self.legs_in, self.amplitudes, self.typ)


class Create(ZWBox):
    """
    Creation of photons on modes given a list of occupation numbers.

    Parameters:
        photons : Occupation numbers.

    Example
    -------
    >>> assert Create() == Create(1)
    >>> Create(1).to_path().eval()
    Amplitudes([1.+0.j], dom=Nat(1), cod=Nat(1))
    """

    draw_as_spider = True
    color = "blue"
    serialised_attrs = (
        "*photons", "internal_states", "dom", "cod", "is_dagger", "time_step")

    def __init__(self,
                 *photons: int,
                 internal_states: tuple[list[int]] = None):
        self.photons = photons or (1,)
        if isinstance(internal_states, list) and internal_states\
                and isinstance(internal_states[0], list):
            internal_states = tuple(internal_states)  # read from a tree

        if internal_states is not None:
            # we define an internal state for each photon
            if not isinstance(internal_states, tuple):
                internal_states = (internal_states,)
            assert all(p in (0, 1) for p in photons), \
                "Only 0 or 1 photons per mode are allowed for internal states"
            assert sum(photons) == len(internal_states), \
                "The number of internal states must " \
                "match the total number of photons"
            assert len(set(len(i) for i in internal_states)) == 1, \
                "All internal states must be of the same length"

        self.internal_states = internal_states
        name = "Create(1)" if self.photons == (1,) else f"Create({photons})"
        super().__init__(name, 0, len(self.photons))

    def setoid(self):
        """
        The internal states of the photons are in no other component, so two
        creations of the same photons in different states were equal, and two
        post-selections too: :class:`Select` is the dagger of a `Create` and
        carries the same states, so it compares them the same way.

        >>> states = dict(internal_states=([1, 0], [0, 1]))
        >>> assert Create(1, 1) != Create(1, 1, **states)
        >>> assert Create(1, 1) == Create(1, 1)
        >>> assert Select(1, 1) != Select(1, 1, **states)
        >>> assert Create(1, 1, **states).dagger() == Select(1, 1, **states)
        """
        return super().setoid() + (hashable(self.internal_states), )

    def __repr__(self):
        if self.time_step:
            return diagram.Box.__repr__(self)
        args = ", ".join(map(repr, self.photons))
        if self.internal_states is not None:
            args += f", internal_states={listed(self.internal_states)!r}"
        return f"{factory_name(type(self))}({args})"

    __str__ = diagram.unqualified_repr

    def conjugate(self):
        return self

    def to_path(self, dtype=complex):
        array = np.eye(len(self.photons))
        return Matrix[dtype](
            array, 0, len(self.photons), creations=self.photons
        )

    def truncation_specification(
        self,
        inp: Tuple[int, ...] = None,
        max_output_dims: Tuple[int, ...] = None
    ) -> Iterable[BasisTransition]:
        assert len(inp) == 0
        if all(
            self.photons[i] < max_output_dims[i]
            for i in range(len(self.photons))
        ):
            yield BasisTransition(out=tuple(self.photons), amp=1.0)

    def determine_output_dimensions(
        self, input_dims: list[int] = None
    ) -> list[int]:
        """Determine the output dimensions based on the input dimensions."""
        # for this class we don't need the input dimensions
        return [
            self.photons[i] + 1 if self.photons[i] != 0 else 2
            for i in range(len(self.cod))
        ]

    def dagger(self) -> diagram.Diagram:
        return Select(*self.photons, internal_states=self.internal_states
                      ).delay(self.time_step or 0)

    def inflate(self, d):

        if any(p == 1 for p in self.photons):
            assert self.internal_states is not None, \
                "Internal states in Create/Select must be " \
                "provided if there is at least one photon being created"
            assert all(len(state) == d for state in self.internal_states), \
                "All internal states must be of length d"

        dgrm = Id(0)

        photon_index = 0
        for i, n_photons in enumerate(self.photons):

            endo_layer = Id(0)
            if n_photons == 1:
                for j in self.internal_states[photon_index]:
                    endo_layer @= Endo(j)
                photon_index += 1
            else:
                endo_layer @= Id(d)

            dgrm @= (
                Create(self.photons[i]) >>
                W(d) >>
                endo_layer
            )

        return dgrm


class Select(ZWBox):
    """
    Post-selection of photons given a list of occupation numbers.

    Parameters:
        photons : Occupation numbers.

    Example
    -------
    >>> assert Select() == Select(1)
    >>> assert Select(2).dagger() == Create(2)
    """

    draw_as_spider = True
    color = "blue"
    serialised_attrs = Create.serialised_attrs

    def __init__(self,
                 *photons: int,
                 internal_states: tuple[list[int]] = None):
        if isinstance(internal_states, list) and internal_states\
                and isinstance(internal_states[0], list):
            internal_states = tuple(internal_states)  # read from a tree
        if internal_states is not None:
            # we define an internal state for each photon
            if not isinstance(internal_states, tuple):
                internal_states = (internal_states,)
            assert all(p in (0, 1) for p in photons), \
                "Only 0 or 1 photons per mode are allowed for internal states"
            assert sum(photons) == len(internal_states), \
                "The number of internal states must " \
                "match the total number of photons"
            assert len(set(len(i) for i in internal_states)) == 1, \
                "All internal states must be of the same length"

        self.internal_states = internal_states
        self.photons = photons or (1,)
        name = "Select(1)" if self.photons == (1,) else f"Select({photons})"
        super().__init__(name, len(self.photons), 0)

    __repr__, __str__ = Create.__repr__, Create.__str__

    def setoid(self):
        """ The internal states of the photons, as for a :class:`Create`. """
        return super().setoid() + (hashable(self.internal_states), )

    def inflate(self, d):

        dgrm = Create(
            *self.photons,
            internal_states=self.internal_states
        ).inflate(d).dagger()

        return dgrm

    def conjugate(self):
        return self

    def to_path(self, dtype=complex) -> Matrix:
        array = np.eye(len(self.photons))
        return Matrix[dtype](
            array, len(self.photons), 0, selections=self.photons
        )

    def truncation_specification(
        self,
        inp: Tuple[int, ...] = None,
        max_output_dims: Tuple[int, ...] = None
    ) -> Iterable[BasisTransition]:
        if tuple(inp) == tuple(self.photons):
            yield BasisTransition(out=(), amp=1.0)

    def determine_output_dimensions(self, _=None) -> list[int]:
        """Determine the output dimensions based on the input dimensions."""
        return []

    def dagger(self) -> diagram.Diagram:
        return Create(*self.photons, internal_states=self.internal_states
                      ).delay(self.time_step or 0)


class Endo(ZWBox):
    """
    Endomorphism with one input and one output.

    Parameters:
        scalar : complex

    Example
    -------
    >>> assert (Create(2) >> Split(2) >> Id(1) @ Endo(0.5)).to_path()\\
    ...     == Matrix(
    ...         [1. +0.j, 0.5+0.j], dom=0, cod=2,
    ...         creations=(2,), selections=(), normalisation=1)
    >>> from sympy import Expr
    >>> from sympy.abc import psi
    >>> import sympy as sp
    >>> assert Endo(3 * psi ** 2).to_path(Expr)\\
    ...     == Matrix[Expr]([3*psi**2], dom=1, cod=1)
    >>> phase = Endo(sp.exp(1j * psi * 2 * sp.pi))
    >>> derivative = phase.grad(psi).subs((psi, 0.5)).to_path().eval(2).array
    >>> assert np.allclose(derivative, 4 * np.pi * 1j)

    Two endomorphisms are equal when their scalars are, the name being
    derived from the scalar and printing a negative zero where the scalar
    does not have one, so that a conjugate is the scalar it conjugates to:

    >>> assert Endo(0.5).conjugate() == Endo(0.5)
    >>> assert Endo(-2j) == Endo(2j).dagger()
    """

    def __init__(self, scalar: complex):
        if diagram.array_backend(scalar) == "numpy":
            try:
                scalar = complex(scalar)
            except TypeError:
                pass
        self.scalar = scalar
        super().__init__(f"Endo({scalar})", 1, 1, data=scalar)

    def setoid(self):
        return (factory_key(type(self)), self.dom, self.cod, self.is_dagger,
                hashable(self.scalar))

    def __repr__(self):
        if self.time_step:
            return diagram.Box.__repr__(self)
        return f"{factory_name(type(self))}"\
            f"({format_number(hashable(self.scalar), exact=True)})"

    def conjugate(self):
        with backend(diagram.array_backend(self.scalar)) as module:
            return Endo(module.conj(self.scalar)).delay(self.time_step or 0)

    def to_path(self, dtype=complex) -> Matrix:
        """Returns an equivalent :class:`Matrix` object"""
        return Matrix[dtype]([self.scalar], 1, 1)

    def dagger(self) -> diagram.Diagram:
        return self.conjugate()

    def grad(self, var):
        """Compute the gradient of the scalar with respect to a variable."""
        if var not in self.free_symbols:
            return self.Sum((), self.dom, self.cod)
        s = self.scalar.diff(var) / self.scalar
        num_op = Split(2) >> Id(1) @ (Select() >> Create()) >> Merge(2)
        d = diagram.Scalar(s) @ (self >> num_op)
        return d

    def lambdify(self, *symbols, **kwargs):
        # pylint: disable=import-outside-toplevel
        from sympy import lambdify

        return lambda *xs: type(self)(
            lambdify(symbols, self.scalar, **kwargs)(*xs)
        )

    def truncation(
        self, input_dims: list[int], output_dims: list[int] = None
    ) -> tensor.Box:
        return ZBox(1, 1, lambda x: self.scalar**x).truncation(
            input_dims, output_dims
        )

    def determine_output_dimensions(self, input_dims: list[int]) -> list[int]:
        return input_dims


class Add(ZWBox):
    """
    Adds multiple classical values using a W-dagger operation.
    Acts by adding the basis vectors without the binomial coefficient.
    Takes `n` mode inputs and returns a single summed mode output
    (or vice versa if daggered).

    Example
    -------
    >>> add_box = Add(2)
    >>> tensor = add_box.to_tensor(input_dims=[2, 2]).eval().array
    >>> import numpy as np
    >>> # Expect 4 one-hot outputs for all input combinations
    >>> assert np.allclose(tensor.sum(), 4)
    """

    def __init__(self, n: int, is_dagger: bool = False):
        dom = diagram.mode if is_dagger else diagram.mode ** n
        cod = diagram.mode ** n if is_dagger else diagram.mode

        super().__init__("Add", dom, cod)
        self.n = n
        self.is_dagger = is_dagger

    def truncation_specification(
        self,
        inp: Tuple[int, ...] = None,
        max_output_dims: Tuple[int, ...] = None
    ) -> Iterable[BasisTransition]:
        n = sum(inp)
        if n < int(max_output_dims[0]):
            yield BasisTransition(out=(n,), amp=1.0)

    def determine_output_dimensions(self, input_dims: List[int]) -> List[int]:
        if self.is_dagger:
            return [int(input_dims[0])] * self.n
        return [int(sum(input_dims))]

    def dagger(self):
        return Add(self.n, not self.is_dagger).delay(self.time_step or 0)

    def __repr__(self):
        if self.time_step:
            return diagram.Box.__repr__(self)
        dagger = ", is_dagger=True" if self.is_dagger else ""
        return f"{factory_name(type(self))}({self.n}{dagger})"

    __str__ = diagram.unqualified_repr

    def conjugate(self):
        return self


class Multiply(ZWBox):
    """
    Multiplies two classical integers.

    Example
    -------
    >>> mbox = Create(3, 2) >> Multiply() >> Select(6)
    >>> mbox_dagger = mbox.dagger()
    >>> tensor = mbox.to_tensor().eval().array
    >>> assert np.allclose(tensor, 1.0)
    >>> tensor_dagger = mbox_dagger.to_tensor().eval().array
    >>> assert np.allclose(tensor_dagger, 1.0)

    """

    def __init__(self, is_dagger: bool = False):
        dom = diagram.mode if is_dagger else diagram.mode ** 2
        cod = diagram.mode ** 2 if is_dagger else diagram.mode
        super().__init__("Multiply", dom, cod)
        self.is_dagger = is_dagger

    photon_number_transform = diagram.Box.photon_number_transform

    def truncation_specification(
        self,
        inp: Tuple[int, ...] = None,
        max_output_dims: Tuple[int, ...] = None
    ) -> Iterable[BasisTransition]:
        n = np.prod(inp)
        if n < int(max_output_dims[0]):
            yield BasisTransition(out=(n,), amp=1.0)

    def determine_output_dimensions(self, input_dims: List[int]) -> List[int]:
        if self.is_dagger:
            return [int(input_dims[0]), int(input_dims[0])]
        return [int(np.prod(input_dims))]

    def conjugate(self):
        return self

    def dagger(self):
        return Multiply(not self.is_dagger).delay(self.time_step or 0)

    def __repr__(self):
        if self.time_step:
            return diagram.Box.__repr__(self)
        dagger = "is_dagger=True" if self.is_dagger else ""
        return f"{factory_name(type(self))}({dagger})"

    __str__ = diagram.unqualified_repr


class Divide(ZWBox):
    """
    Inverse of multiplication: decomposes a product into factors if possible.

    Example
    -------
    >>> dbox = Create(9, 3) >> Divide() >> Select(3)
    >>> dbox_dagger = dbox.dagger()
    >>> result = dbox.to_tensor().eval().array
    >>> assert np.allclose(result, 1.0)
    >>> result_dagger = dbox_dagger.to_tensor().eval().array
    >>> assert np.allclose(result_dagger, 1.0)
    """

    def __init__(self, is_dagger: bool = False):
        dom = diagram.mode if is_dagger else diagram.mode ** 2
        cod = diagram.mode ** 2 if is_dagger else diagram.mode
        super().__init__("Divide", dom, cod)
        self.is_dagger = is_dagger

    photon_number_transform = diagram.Box.photon_number_transform

    def truncation_specification(
        self,
        inp: Tuple[int, ...] = None,
        max_output_dims: Tuple[int, ...] = None
    ) -> Iterable[BasisTransition]:
        a, b = inp
        if b != 0:
            q, r = divmod(a, b)
            if r == 0 and q < int(max_output_dims[0]):
                yield BasisTransition(out=(int(q),), amp=1.0)

    def determine_output_dimensions(self, input_dims: List[int]) -> List[int]:
        if self.is_dagger:
            return [MAX_DIM, MAX_DIM]
        return [int(input_dims[0])]

    def conjugate(self):
        return self

    def dagger(self):
        return Divide(not self.is_dagger).delay(self.time_step or 0)

    def __repr__(self):
        if self.time_step:
            return diagram.Box.__repr__(self)
        dagger = "is_dagger=True" if self.is_dagger else ""
        return f"{factory_name(type(self))}({dagger})"

    __str__ = diagram.unqualified_repr


SWAP = diagram.Swap(diagram.mode, diagram.mode)


def Split(n):
    return W(n)


def Merge(n):
    return W(n).dagger()


def Id(n):
    return diagram.Diagram.id(n) if \
          isinstance(n, diagram.Ty) else diagram.Diagram.id(diagram.mode ** n)


LO_ELEMENTS = (
    Create,
    W,
    Select,
    Add,
    Endo,
    diagram.Permutation,
    Add
)
