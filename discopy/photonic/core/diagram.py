"""

Overview
--------

Photonic diagrams combine three diagrammatic calculi:

- :class:`zw` calculus: for infinite-dimensional systems (Mode type), \
with generators :class:`zw.Z`, :class:`zw.W`, creations and selections.
- :class:`modes` calculus: for linear optics (Mode type), with generators \
:class:`modes.BS` and :class:`modes.Phase`.
- :class:`zx` calculus: for qubit systems (Bit type), with generators \
:class:`zx.Z` and :class:`zx.X`.

Mode and Bit types can moreover be combined using
:class:`~discopy.photonic.core.control.DualRail`
or other instances of :class:`Box`.
Note that the permanent method is only defined for a subclass
of :class:`zw` diagrams, including :class:`modes` circuits.
These are also known as QPath diagrams [FC23]_,
or matrices with creations and annihilation.
They are implemented in the :class:`path.Matrix` class,
with an interface :class:`~discopy.photonic.perceval.PercevalBackend`
or the internal evaluation method :class:`eval`.
The DisCoPy class :class:`tensor.Diagram` is used as an
implementation of tensor networks,
with dimensions as types and tensors as boxes,
evaluated by the internal evaluation method :class:`eval`
with any contractor, e.g. Quimb.
Linear optical circuits, built from the generators of :class:`modes`,
can be evaluated as tensor networks,
since the Kraus map of each gate is a :class:`zw` diagram.


Types
-------------

.. autosummary::
    :template: class.rst
    :nosignatures:
    :toctree:

    Mode
    Bit
    Ty

Generators and diagrams
------------------------

.. autosummary::
    :template: class.rst
    :nosignatures:
    :toctree:

    Diagram
    Box
    Swap
    Scalar
    Feedback

Other classes
-------------
.. autosummary::
    :template: class.rst
    :nosignatures:
    :toctree:

    EmbeddingTensor

Functions
----------
.. autosummary::
    :template: function.rst
    :nosignatures:
    :toctree:

    embedding_tensor
    unqualified_repr

Examples of usage
------------------

**Creating diagrams**

We can create and draw photonic diagrams using the syntax of
the Discopy package [FTC21]_. Sequential composition of
boxes is done using the :code:`<<` operator:

>>> from discopy.photonic.core.zw import Create, W
>>> split_photon = Create(1) >> W(2)
>>> split_photon.draw(doctest="docs/_static/photonic/seq_comp_example.svg")

.. image:: /_static/photonic/seq_comp_example.svg
    :align: center

We can also compose boxes in parallel (tensor) using the :code:`@` operator :

>>> from discopy.photonic.modes import BS, Phase
>>> beam_splitter_phase = (BS @ Phase(0.5)).get_kraus()
>>> beam_splitter_phase.draw(
...     doctest="docs/_static/photonic/parallel_comp_example.svg")

.. image:: /_static/photonic/parallel_comp_example.svg
    :align: center

A beam-splitter from the :class:`modes` calculus can be
expressed using the :class:`zw` calculus:

>>> from discopy.photonic.modes import BS
>>> beam_splitter = BS.get_kraus()
>>> beam_splitter.draw(doctest="docs/_static/photonic/bs_zw.svg")

.. image:: /_static/photonic/bs_zw.svg
    :align: center

Photonic diagrams can combine the generators from
:class:`zw` (Mode type),
:class:`modes` (Mode type) and :class:`zx` calculi (Bit type).
We can check their equivalence as tensors.

**Branching Law**

Let's check the branching law from [FC23]_.

>>> from discopy.photonic.core.zw import Create, W
>>> from discopy.photonic.core.truncation import (
...     compare_arrays_of_different_sizes)
>>> branching_l = Create(1) >> W(2)
>>> branching_r = Create(1) @ Create(0) + Create(0) @ Create(1)

>>> assert compare_arrays_of_different_sizes(\\
...     branching_l.to_tensor().eval().array,\\
...     branching_r.to_tensor().eval().array,\\
... )

**Hong-Ou-Mandel Effect**

The :code:`to_tensor` method supports evaluation of
diagrams like the Hong-Ou-Mandel effect:

>>> from discopy.photonic.core.zw import ZBox, SWAP, W, Select, Id
>>> Zb_i = ZBox(1,1,np.array([1, 1j/(np.sqrt(2))]))
>>> Zb_1 = ZBox(1,1,np.array([1, 1/(np.sqrt(2))]))
>>> beam_splitter = W(2) @ W(2) >> \\
...               Zb_i @ Zb_1 @ Zb_1 @ Zb_i >> \\
...               Id(1) @ SWAP @ Id(1) >> \\
...               W(2).dagger() @ W(2).dagger()
>>> Hong_Ou_Mandel = Create(1) @ Create(1) >> \\
...                beam_splitter >> \\
...                Select(1) @ Select(1)
>>> assert compare_arrays_of_different_sizes(\\
...             Hong_Ou_Mandel.to_tensor().eval().array,\\
...             np.array([0]))

**Permanent evaluation for QPath diagrams**

The :code:`to_path` method supports evaluation by
calculating a permanent of an underlying matrix:

>>> from discopy.photonic.core.zw import Create, W
>>> counit_l = W(2) >> Select(0) @ Id(mode)
>>> counit_r = W(2) >> Id(mode) @ Select(0)
>>> assert counit_l.to_path().eval(2) == counit_r.to_path().eval(2)

References
-----------
.. [FC23] de Felice, G., & Coecke, B. (2023). Quantum Linear Optics via \
String Diagrams. In Proceedings 19th International Conference on \
Quantum Physics and Logic, Wolfson College, Oxford, UK, \
27 June - 1 July 2022 (pp. 83-100). Open Publishing Association.
.. [KW20] Kissinger, A., & Wetering, J. (2020). PyZX: Large Scale \
Automated Diagrammatic Reasoning. In  Proceedings 16th \
International Conference on Quantum Physics and Logic, \
Chapman University, Orange, CA, USA., 10-14 June 2019 \
(pp. 229-241). Open Publishing Association.
.. [Gray18] Gray, J. (2018). quimb: A python package \
for quantum information and many-body calculations. \
Journal of Open Source Software, 3(29), 819.
.. [FGL+23] Heurtel, N., Fyrillas, A., Gliniasty, G., \
Le Bihan, R., Malherbe, S., Pailhas, M., Bertasi, E., \
Bourdoncle, B., Emeriau, P.E., Mezher, R., Music, L., \
Belabas, N., Valiron, B., Senellart, P., Mansfield, S., \
& Senellart, J. (2023). Perceval: A Software Platform \
for Discrete Variable Photonic Quantum Computing. Quantum, 7, 931.
.. [FTC21] de Felice, G., Toumi, A., & Coecke, B. (2021). \
DisCoPy: Monoidal Categories in Python. In  Proceedings Z \
of the 3rd Annual International Applied Category Theory \
Conference 2020,  Cambridge, USA, 6-10th July 2020 (pp. \
183-197). Open Publishing Association.
.. [FSP+23] de Felice, G., Shaikh, R., Poór, B., Yeh, L., \
Wang, Q., & Coecke, B. (2023). Light-Matter Interaction \
in the ZXW Calculus. In  Proceedings of the Twentieth \
International Conference on Quantum Physics and Logic, \
Paris, France, 17-21st July 2023 (pp. 20-46). \
Open Publishing Association.
.. [FPY+24] de Felice, G., Poór, B., Yeh, L., & \
Cashman, W. (2024). Fusion and flow: formal protocols to \
reliably build photonic graph states. arXiv \
preprint arXiv:2409.13541.
"""

from __future__ import annotations

from typing import Tuple, Iterable

import numpy as np
from sympy import lambdify
from sympy.core import Symbol
from discopy import (
    symmetric, hypergraph, tensor, messages
)
from discopy import cospan
from discopy.abc import (
    DelayCategory, FeedbackCategory)
from discopy.cat import category, rsubs
from discopy.hypergraph import Dim
from discopy.matrix import backend, repr_nonfinite
from discopy.utils import (
    export, factory_name)
from discopy.quantum.gates import format_number
from discopy.photonic import stateful
from discopy.photonic.core import path, truncation
# pylint: disable-next=unused-import  # re-exported for qubits and the tests
from discopy.photonic.core.truncation import (  # noqa: F401
    MAX_DIM, BasisTransition, EmbeddingTensor, embedding_tensor,
    truncation_tensor)


def hashable(value):
    """
    A value as a hashable one, a list or an array as the tuple of its own
    hashable entries, so that a semantic attribute can go in a
    :meth:`setoid` without making the box unhashable, as an
    unhashable :code:`data` makes a :class:`~discopy.cat.Box`.

    Example
    -------
    >>> assert hashable([[1, 2], [3]]) == ((1, 2), (3, ))
    >>> assert hashable(np.array([1, 2])) == (1, 2)
    >>> assert hashable(np.array(1)) == 1
    >>> assert hashable("xy") == "xy"

    An array of another backend is read through its :code:`tolist`, unless
    it has no concrete value, e.g. a JAX tracer.
    """
    if not isinstance(value, (list, tuple, np.ndarray))\
            and hasattr(value, "tolist"):
        try:
            return hashable(value.tolist())
        except TypeError:
            return value
    if isinstance(value, np.ndarray) and not value.ndim:
        return value.item()
    if isinstance(value, (list, tuple, np.ndarray)):
        return tuple(map(hashable, value))
    return value


class Ob(hypergraph.Wire):
    """
    Basic object in a photonic Diagram: bit or mode, delayed as a stream is,
    with a time step.

    Its kind decides its dimension in a :meth:`Diagram.to_tensor`: a bit has
    dimension 2, a mode the one the truncation gives it.

    >>> assert mode.inside[0].is_mode and not mode.inside[0].is_bit
    >>> assert bit.delay().inside[0].is_bit
    """

    @property
    def is_mode(self) -> bool:
        """
        Whether the wire is an optical mode.

        >>> assert mode.inside[0].is_mode
        """
        return self.name == "mode"

    @property
    def is_bit(self) -> bool:
        """
        Whether the wire is a bit.

        >>> assert bit.inside[0].is_bit
        """
        return self.name == "bit"


@category
class Ty(hypergraph.Ty):
    """Optical and (qu)bit types, e.g. :code:`mode ** 2 @ bit`."""

    Atom = Ob

    @classmethod
    def generator_strategy(cls, *, dom=None, cod=None):
        """
        Generate a bit or a mode.

        >>> from hypothesis import find
        >>> assert find(Ty.generator_strategy(), lambda x: True) == bit
        """
        # pylint: disable=unused-argument  # a photonic type has one colour
        from hypothesis import strategies as st

        return st.sampled_from(("bit", "mode")).map(cls)


def Mode(n: int = 0) -> Ty:  # pylint: disable=invalid-name
    """
    The type of `n` optical modes, i.e. :code:`mode ** n`.

    >>> assert Mode(2) == mode @ mode and Mode() == Ty()
    """
    return mode ** n


def Bit(n: int = 0) -> Ty:  # pylint: disable=invalid-name
    """
    The type of `n` bits, i.e. :code:`bit ** n`.

    >>> assert Bit(2) == bit @ bit
    """
    return bit ** n


@category
class Diagram(stateful.Diagram, hypergraph.Diagram):
    """Photonic diagram combining :class:`zw`,
    :class:`zx` and
    :class:`modes` calculi."""

    waiting = DelayCategory.waiting.failing(messages.PHOTONIC_FEEDBACK)
    feedback_right = FeedbackCategory.feedback_right.failing(
        messages.PHOTONIC_FEEDBACK)

    @classmethod
    def environment(cls) -> dict:
        """
        The namespace of :class:`~discopy.testable.Testable` with the public
        names of :mod:`~discopy.photonic.core.control`,
        :mod:`~discopy.photonic.core.zx` and :mod:`~discopy.photonic.core.zw`
        under those of this module, so that the string of a diagram, which
        names its generators, reads back. The import is local because they
        import this module, as in
        :meth:`~discopy.quantum.circuit.Circuit.environment`.

        The two modules both name a class ``ZBox``, and ``ZBox`` here is
        :class:`zw.ZBox <discopy.photonic.core.zw.ZBox>`: the string of a
        diagram holding a :class:`zx.ZBox <discopy.photonic.core.zx.ZBox>`
        reads back in the namespace of :mod:`~discopy.photonic.core.zx` only.

        >>> from discopy.photonic.core.control import DualRail
        >>> from discopy.photonic.core.zw import W, ZBox
        >>> d = DualRail() >> ZBox(2, 1, [1, 1j]) >> W(2)
        >>> assert eval(str(d), Diagram.environment()) == d
        """
        # pylint: disable-next=import-outside-toplevel  # they import this
        from discopy.photonic.core import control, zw, zx
        public = lambda module: {
            name: value for name, value in vars(module).items()
            if not name.startswith("_")}
        environment = super().environment()
        return public(control) | public(zx) | public(zw) | environment

    def conjugate(self) -> Diagram:
        """Conjugates every box in the diagram"""
        return symmetric.Functor(
            ob_map=lambda x: x,
            ar_map=lambda f: f.conjugate(),
            cod=Diagram,
            dom=Diagram,
        )(self)

    def to_path(self, dtype: type = complex):
        """Returns the :class:`Matrix` normal form
        of a :class:`Diagram`, or a formal
        :class:`~discopy.photonic.core.path.Sum` of them for a sum of diagrams.
        In other words, it is the underlying matrix
        representation of a :class:`path` and :class:`modes` diagrams.

        Feedback loops have no path semantics: they raise, asking for the
        diagram to be unrolled first.
        """
        return symmetric.Functor(
            ob_map=len,
            ar_map=lambda f: f.to_path(dtype),
            cod=path.Matrix[dtype],
        )(self)

    def simplify(self) -> Diagram:
        """
        Reduce the number of swaps by translating back and forth to
        :class:`Hypergraph`, scanning once from each boundary and picking
        the diagram with the fewest swaps — the diagram itself in case of
        a tie, so simplifying never adds a crossing.

        The scan from the codomain goes through the dagger, so a diagram
        with a box that has none (e.g. a feedback loop) is only scanned
        from the domain.

        >>> swaps = Diagram.swap(bit, bit) >> Diagram.swap(bit, bit)
        >>> assert swaps.simplify() == Diagram.id(bit @ bit)
        """
        def n_swaps(diagram):
            return sum(box.crossings for box in diagram.boxes
                       if isinstance(box, Permutation))

        graph = self.Hypergraph[self.ar]
        candidates = [self, graph.from_diagram(self).to_diagram()]
        try:
            candidates.append(
                graph.from_diagram(self.dagger()).to_diagram().dagger())
        except NotImplementedError:
            pass
        return min(candidates, key=n_swaps)

    def to_tensor(self, input_dims: list = None) -> tensor.Diagram:
        """
        The tensor network of a diagram, its input wires of `input_dims`, 2
        by default, see :func:`~discopy.photonic.core.truncation.to_tensor`.
        """
        return truncation.to_tensor(self, input_dims)

    def to_pyzx(self):
        """ The pyzx graph of a diagram on bits, see :data:`zx.diagram2zx`. """
        from discopy.photonic.core import zx

        return zx.diagram2zx(self).to_pyzx()

    def inflate(self, d):
        r"""
        Translates from an indistinguishable setting
        to a distinguishable one. For a map on :math:`F(\mathbb{C})`,
        obtain a map on :math:`F(\mathbb{C})^{\widetilde{\otimes} d}`.
        """
        assert isinstance(d, int), "Dimension must be an integer"
        assert d > 0, "Dimension must be positive"

        def ob(x):
            return Ty.tensor(
                *(o**d if o.inside[0].is_mode else o for o in x)
            )

        return symmetric.Functor(
            ob_map=ob,
            ar_map=lambda f: f.inflate(d),
            cod=Diagram,
            dom=Diagram,
        )(self)


def array_backend(array) -> str:
    """The name of the :func:`~discopy.matrix.backend` an array belongs to,
    read from the module of its type.

    >>> assert array_backend(np.zeros(2)) == array_backend([0]) == "numpy"
    """
    return {"torch": "pytorch", "jax": "jax", "jaxlib": "jax",
            "tensorflow": "tensorflow"}.get(
                type(array).__module__.split(".")[0], "numpy")


def unqualified_repr(box) -> str:
    """
    The representation of a box with its class named as its own module
    binds it, which a box built from its arguments takes as its string, so
    that the string reads back after ``from <module> import *``.

    >>> from discopy.photonic.core.zw import Create
    >>> assert unqualified_repr(Create(1)) == str(Create(1)) == "Create(1)"
    """
    return repr(box).replace(factory_name(type(box)), type(box).__name__, 1)


@Diagram.extend
class Box(hypergraph.Box, Diagram):
    """A box in a photonic diagram.

    A box can be defined through an :code:`array`, which will inform
    :code:`Box.truncation()`, :code:`Box.dagger()`, :code:`Box.conjugate()`
    and :code:`Box.determine_output_dimensions()`. The box needs to have
    fixed dom and cod, and the tensor fixed dimensions. Usually used for
    zx boxes (Bit) with tensors with dims of 2.
    """

    array = None

    def __init__(self, name, dom, cod, array=None, **params):
        self.array = np.asarray(array) if isinstance(array, (list, tuple))\
            else array
        super().__init__(name, dom, cod, **params)

    @classmethod
    # pylint: disable-next=arguments-differ  # a terminal strategy
    def strategy(cls, *, types=None, dom=None, cod=None):
        """
        Generate the boxes of a photonic diagram: one of the generators of
        :mod:`~discopy.photonic.core.zx`, :mod:`~discopy.photonic.core.zw`
        and :mod:`~discopy.photonic.core.control` that has the boundary asked
        for, or a free box named by an identifier.

        Parameters:
            types : The strategy to draw a boundary from, that of
                :class:`Ty` if ``None``.
            dom : The domain, drawn if ``None``.
            cod : The codomain, drawn if ``None``.

        Example
        -------
        >>> from hypothesis import find
        >>> from discopy.photonic.core.zw import W
        >>> assert find(Box.strategy(dom=mode, cod=mode @ mode),
        ...             lambda box: isinstance(box, W)) == W(2)

        Given ``types``, every boundary is drawn from them, free boxes only:

        >>> from hypothesis import strategies as st
        >>> modes = Box.strategy(types=st.just(mode))
        >>> find(modes, lambda box: box.cod != mode)  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        ...
        hypothesis.errors.NoSuchExample: No examples found ...
        """
        from hypothesis import strategies as st

        # pylint: disable-next=import-outside-toplevel  # they import this
        from discopy.photonic.core import control, zw, zx

        given, types = types, Ty.strategy() if types is None else types
        sample = (
            zx.Z(1, 2, .25), zx.X(2, 1), zx.Z(0, 1, .5), zx.And(), zx.Or(),
            zw.W(2), zw.W(2, is_dagger=True), zw.ZBox(1, 2), zw.Create(1),
            zw.Create(2, 0), zw.Select(1), zw.Endo(.5j), zw.Add(2),
            zw.Multiply(), zw.Divide(), control.Mod2(), Scalar(2),
            control.DualRail(), control.PhotonThresholdDetector())
        gates = [] if given is not None else [
            box for box in sample
            if dom in (None, box.dom) and cod in (None, box.cod)]
        doms = types if dom is None else st.just(dom)
        cods = types if cod is None else st.just(cod)
        boxes = st.tuples(st.uuids(), doms, cods).map(
            lambda args: cls(f"f_{args[0].hex}", args[1], args[2]))
        return st.one_of(st.sampled_from(gates), boxes) if gates else boxes

    def photon_number_transform(
        self, dims_in: list[int], dims_out: list[int]
    ) -> list[Box]:
        """
        What the light cone of a later box sees of this one in a
        :meth:`Diagram.to_tensor`: by default the
        :func:`~discopy.photonic.core.truncation.photon_budget` of a box that
        does not preserve the number of photons. A box that preserves it
        overrides this with itself.

        >>> from discopy.photonic.core.zw import Create, Select
        >>> f = Box("f", mode, mode)
        >>> assert f.photon_number_transform([2], [3]) \\
        ...     == [Select(1), Create(2)]
        """
        return truncation.photon_budget(dims_in, dims_out)

    @classmethod
    def get_perm(cls, n, d):
        """Interleave :code:`n` wires into :code:`d` inflated copies."""
        return sorted(sorted(list(range(n))), key=lambda i: i % d)

    def inflate(self, d):
        r"""
        Translates from an indistinguishable setting
        to a distinguishable one. For a map on :math:`F(\mathbb{C})`,
        obtain a map on :math:`F(\mathbb{C})^{\widetilde{\otimes} d}`.
        """

        return (
            Diagram.permutation(self.get_perm(len(self.dom)*d, d),
                                self.dom**d) >>
            self**d >>
            Diagram.permutation(self.get_perm(len(self.cod)*d, d),
                                self.cod**d).dagger()
        )

    def conjugate(self) -> Box:
        """Conjugate the box.
        Inheriting boxes should implement this method.
        Otherwise it is defined by the array."""
        if self.array is not None:
            return self.rebuild(array=self.array.conjugate())
        raise NotImplementedError(
            f"{self.__class__.__name__} does not support conjugation"
        )

    def dagger(self) -> Box:
        """Return the dagger of the box.

        As for :meth:`~discopy.cat.Box.dagger`, the dagger keeps the name
        and flips :code:`is_dagger`, so the dagger of the dagger is the box
        itself. Its array is the :meth:`array_adjoint`, and its
        :meth:`truncation` the dagger of the truncation of the box. A box
        with no array is the dagger of :mod:`~discopy.cat`, e.g. a free box.

        A box declares itself self-adjoint with ``is_dagger=None``, as
        :data:`~discopy.quantum.gates.SWAP` does, and is then its own dagger.

        >>> f = Box("f", bit, bit @ bit, array=np.arange(8).reshape(2, 2, 2))
        >>> print(f[::-1])
        f[::-1]
        >>> assert f[::-1][::-1] == f and f[::-1].is_dagger
        >>> assert (f[::-1][::-1].array == f.array).all()
        >>> assert f[::-1].truncation() == f.truncation()[::-1]
        >>> g = Box("g", bit, mode)
        >>> assert g[::-1].dom == mode and g[::-1][::-1] == g
        """
        if self.is_dagger is None:
            return self
        if self.array is not None:
            return self.rebuild(
                dom=self.cod, cod=self.dom, is_dagger=not self.is_dagger,
                array=self.array_adjoint())
        return super().dagger()

    def array_adjoint(self):
        """The conjugate transpose of the array: an array with an axis per
        wire has its codomain axes moved before its domain axes, in order,
        any other is transposed as a matrix.

        It is taken by the backend of the array, whichever is active, so a
        PyTorch array keeps its gradient.

        >>> f = Box("f", bit, bit @ bit, array=np.arange(8).reshape(2, 2, 2))
        >>> assert f.array_adjoint()[1, 0, 0] == f.array[0, 1, 0]
        """
        dom, cod = len(self.dom), len(self.cod)
        with backend(array_backend(self.array)) as module:
            if self.array.ndim != dom + cod:
                return module.conj(self.array.T)
            return module.conj(module.moveaxis(
                self.array, list(range(dom + cod)),
                [*range(cod, dom + cod), *range(cod)]))

    def __repr__(self):
        result = super().__repr__()
        if self.array is None or result.endswith(".dagger()"):
            return result
        array = f"array={repr_nonfinite(self.array.tolist())}"
        if "array" in self.fields():
            return result.replace(f"array={self.array!r}", array, 1)
        return f"{result[:-1]}, {array})"

    def to_tree(self) -> dict:
        tree = super().to_tree()
        if self.array is not None:
            array = self.array
            if hasattr(array, "detach"):  # a PyTorch tensor, maybe on a GPU
                array = array.detach().cpu()
            tree["array"] = np.asarray(array).tolist()
        if self.is_dagger is None:
            tree["is_dagger"] = None
        return tree

    @classmethod
    def from_tree(cls, tree: dict) -> Box:
        box = super().from_tree(tree)
        if "array" in tree:
            box.array = np.asarray(tree["array"])
        return box

    def truncation(
        self, input_dims: list[int] = None, output_dims: list[int] = None
    ) -> tensor.Box:
        """
        The tensor of the box between dimensions, by its array if it has one
        and by tabulating :meth:`truncation_specification` otherwise, see
        :mod:`~discopy.photonic.core.truncation`. A box with neither
        overrides it.
        """
        if self.array is not None:
            return truncation.array_truncation(self, input_dims, output_dims)
        if input_dims is None:
            raise ValueError("Input dimensions must be provided.")
        if output_dims is None:
            output_dims = self.determine_output_dimensions(input_dims)
        return truncation.tabulate(self, input_dims, output_dims)

    def determine_output_dimensions(self, input_dims: list[int]) -> list[int]:
        """
        The dimensions of the outputs of the box in a truncation, given those
        of its inputs, read off its array if it has one: a box without
        overrides it.
        """
        if self.array is not None:
            return truncation.array_output_dimensions(self, input_dims)
        raise NotImplementedError(
            f"{self.__class__.__name__} does not support "
            "determine_output_dimensions"
        )

    def to_path(self, dtype=complex):
        """Convert the box to a (Q)path representation.
        It can only be defined for zw boxes which are also part of
        the QPath graphical language
        """
        raise NotImplementedError(
            f"{self.__class__.__name__} does not support to_path"
        )

    def grad(self, var):
        raise NotImplementedError(
            f"{self.__class__.__name__} does not support grad"
        )

    # pylint: disable-next=unused-argument  # a gate with no symbol
    def lambdify(self, *symbols, **kwargs):
        # Non-symbolic gates can be returned directly
        return lambda *xs: self

    def subs(self, *args) -> Diagram:
        syms, exprs = zip(*args)
        return self.lambdify(*syms)(*exprs)

    def truncation_specification(
        self,
        inp: Tuple[int, ...] = None,
        max_output_dims: Tuple[int, ...] = None
    ) -> Iterable[BasisTransition]:
        pass


@Diagram.extend
class Spider(hypergraph.Spider, Box):
    """Abstract spider (dagger-SCFA)

    No amplitudes, or no phases.
    """

    draw_as_spider = True
    color = "green"

    def conjugate(self):
        return self

    def determine_output_dimensions(self, input_dims: list[int]) -> list[int]:
        if all(ob.is_bit for ob in self.typ.inside) or len(self.dom) == 0:
            return [2] * len(self.cod)
        return [min(input_dims)] * len(self.cod)

    def truncation(
        self, input_dims: list[int] = None, output_dims: list[int] = None
    ) -> tensor.Box:
        """
        Create a tensor in the semantics of a ZW/ZX diagram depending
        on the domain and codomain type.

        The truncation is defined as a tensor.Spider with
        EmbeddingTensor layers to fix the dimensions of the spider to
        the lowest dimension of the input wires.
        """
        if all(ob.is_bit for ob in self.typ.inside):
            return tensor.Spider(len(self.dom), len(self.cod), Dim(2))

        if input_dims is None:
            raise ValueError("Input dimensions must be provided.")

        spider_dim = min(input_dims) if len(self.dom) > 0 else 2

        # get the embedding layer
        embedding_layer = tensor.Id(1)
        for input_dim in input_dims:
            embedding_layer @= (
                EmbeddingTensor(input_dim, spider_dim)
                if input_dim > spider_dim
                else tensor.Id(Dim(int(input_dim)))
            )

        return embedding_layer >> tensor.Spider(
            len(self.dom), len(self.cod), Dim(int(spider_dim))
        )


@Diagram.extend
class Sum(  # ty: ignore[inconsistent-mro]
        symmetric.Diagram.Sum, Box):
    """
    Formal sum of photonic diagrams
    """

    def conjugate(self):
        return self.Sum(
            tuple(term.conjugate() for term in self.terms),
            self.dom, self.cod)

    def to_path(self, dtype: type = complex):
        return Diagram.to_path(self, dtype)

    def inflate(self, d):
        return Diagram.inflate(self, d)

    def eval(self, n_photons=0, permanent=None, dtype=complex):
        """Evaluate the sum of diagrams on the ``n_photons`` sector."""
        permanent = path.npperm if permanent is None else permanent
        return self.to_path(dtype).eval(n_photons, permanent)

    def to_tensor(self, input_dims=None):
        """
        The tensor network of a sum, see
        :func:`~discopy.photonic.core.truncation.sum_to_tensor`.
        """
        return truncation.sum_to_tensor(self, input_dims)

    def grad(self, var, **params):
        """Gradient with respect to :code:`var`."""
        if var not in self.free_symbols:
            return self.Sum((), self.dom, self.cod)
        return sum(term.grad(var, **params) for term in self.terms)


@Diagram.extend
class Permutation(hypergraph.Permutation, Box):
    """
    Permutation of the wires of a photonic diagram, the plumbing that a layer
    makes of swaps and the identity wires around them.

    Example
    -------
    >>> perm = mode @ Swap(mode, bit)
    >>> assert isinstance(perm, Permutation) and list(perm.perm) == [0, 2, 1]
    >>> assert perm.determine_output_dimensions([2, 3, 4]) == [2, 4, 3]
    """

    @property
    def crossings(self) -> int:
        """
        The number of pairs of wires that cross, i.e. of swaps the
        permutation decomposes into.

        >>> assert Swap(bit, bit).crossings == 1
        >>> assert Permutation(bit ** 3, [2, 0, 1]).crossings == 2
        """
        size = len(self.perm)
        return sum(self.perm[i] > self.perm[j]
                   for i in range(size) for j in range(i + 1, size))

    def conjugate(self):
        return self

    def to_path(self, dtype: type = complex):
        size = len(self.dom)
        return path.Matrix[dtype]([int(self.perm[j] == i)
                                   for i in range(size) for j in range(size)],
                                  size, size)

    def determine_output_dimensions(self, input_dims: list[int]) -> list[int]:
        """Determine the output dimensions based on the input dimensions."""
        return [input_dims[i] for i in self.perm]

    def photon_number_transform(self, dims_in, dims_out):
        """
        A permutation preserves the number of photons: the light cone sees
        it as it is.

        >>> swap = Swap(mode, mode)
        >>> assert swap.photon_number_transform([2, 2], [2, 2]) == [swap]
        """
        return [self]

    def truncation(
        # pylint: disable-next=unused-argument  # overrides Box.truncation
        self, input_dims: list[int] = None, output_dims: list[int] = None
    ) -> tensor.Box:
        return tensor.Permutation(
            Dim(*[int(dim) for dim in input_dims]), self.perm)


@Diagram.extend
class Swap(Permutation, hypergraph.Swap, Box):
    """Swap in photonic diagram"""

    def __init__(self, left, right):
        hypergraph.Swap.__init__(self, left, right)

    def conjugate(self):
        return self

    def to_path(self, dtype: type = complex):
        return path.Matrix[dtype]([0, 1, 1, 0], 2, 2)

    def determine_output_dimensions(self, input_dims: list[int]) -> list[int]:
        """Determine the output dimensions based on the input dimensions."""
        return input_dims[::-1]

    def truncation(
        self, input_dims: list[int] = None, output_dims: list[int] = None
    ) -> tensor.Box:
        return tensor.Diagram.Swap(
            Dim(int(input_dims[0])), Dim(int(input_dims[1])))


class Scalar(Box):
    """
    Scalar in a diagram

    Example
    -------
    >>> from discopy.photonic.core.path import Matrix
    >>> from discopy.photonic.core.zw import Create, Select
    >>> from discopy.photonic.modes import BS
    >>> assert Scalar(0.45).to_path() == Matrix(
    ...     [], dom=0, cod=0,
    ...     creations=(), selections=(),
    ...     normalisation=1, scalar=0.45)
    >>> s = Scalar(- 1j * 2 ** (1/2)) @ Create(1, 1) >> \\
    ...     BS.get_kraus() >> Select(2, 0)
    >>> assert np.isclose(s.to_path().eval().array[0], 1)
    """

    serialised_attrs = ("scalar", "dom", "cod", "is_dagger", "time_step")

    def __init__(self, scalar: complex | Symbol):
        if getattr(scalar, "free_symbols", None):
            self.scalar = scalar
        else:
            self.scalar = complex(scalar)
        super().__init__(
            name="scalar", dom=Ty(), cod=Ty(), data=self.scalar
        )

    def photon_number_transform(self, dims_in, dims_out):
        """
        A scalar has no photons: the light cone sees it as it is.

        >>> assert Scalar(2).photon_number_transform([], []) == [Scalar(2)]
        """
        return [self]

    def conjugate(self):
        return Scalar(self.scalar.conjugate()).delay(self.time_step or 0)

    def __str__(self):
        return f"scalar({format_number(self.data)})"

    def to_path(self, dtype: type = complex):
        return path.Matrix[dtype]([], 0, 0, scalar=self.scalar)

    def dagger(self) -> Diagram:
        return Scalar(self.scalar.conjugate()).delay(self.time_step or 0)

    def inflate(self, d):
        return self

    def subs(self, *args):
        data = rsubs(self.scalar, *args)
        return Scalar(data)

    def grad(self, var, **params):
        """Gradient with respect to :code:`var`."""
        # pylint: disable=unused-argument  # the signature of Diagram.grad
        if var not in self.free_symbols:
            return Sum((), self.dom, self.cod)
        return Scalar(self.scalar.diff(var))

    def lambdify(self, *symbols, **kwargs):
        return lambda *xs: type(self)(
            lambdify(symbols, self.scalar, **kwargs)(*xs)
        )

    def truncation(
        self, input_dims: list[int] = None, output_dims: list[int] = None
    ) -> tensor.Box:
        return tensor.Box(self.name, Dim(1), Dim(1), [self.scalar])

    def determine_output_dimensions(
        self, input_dims: list[int] = None
    ) -> list[int]:
        """Determine the output dimensions"""
        return []


@Diagram.extend
class Feedback(stateful.Feedback, Box):
    """
    A feedback loop connecting the last `mem` outputs of `arg`
    back to its last `mem` inputs, one time step later.

    The delay is real but left unwritten: the memory of `arg` is not typed
    with :meth:`~discopy.feedback.monoidal.Wire.delay`, so `arg` goes from
    `dom @ mem` to `cod @ mem` and the result from `dom` to `cod`. It is
    drawn as `arg`
    with a feedback loop and composes with any other diagram; its stream
    semantics is given by :meth:`Diagram.unroll`.

    A loop is therefore a delay line rather than a trace, and yanking
    fails: the feedback of a swap waits one time step instead of being the
    identity.

    >>> wait = Diagram.swap(mode, mode).feedback()
    >>> assert wait.unroll(1) != Diagram.id(mode ** 3)

    Parameters:
        arg : The diagram from `dom @ mem` to `cod @ mem` to feed back.
        dom : The domain of the result, `arg.dom[:-len(mem)]` by default.
        cod : The codomain of the result, `arg.cod[:-len(mem)]` by default.
        mem : The memory type fed back, `arg.cod[-1:]` by default.
        state : The boundary on the input memory, see :meth:`Diagram.unroll`.
        effect : The boundary on the output memory, see
            :meth:`Diagram.unroll`.

    Both boundaries are always defined: `None` is an input spelling, not a
    stored value, resolved by :meth:`default_state` and :meth:`default_effect`
    to the identity on `mem`, which leaves the wire open.

    Example
    -------
    The feedback of `CNOT >> SWAP` unrolls to a ladder of CNOT gates,
    here with the plus state as initial state and an open output memory:

    >>> from discopy.drawing import side_by_side
    >>> from discopy.photonic.core.zx import Z, X
    >>> cnot = Z(1, 2) @ bit >> bit @ X(2, 1) @ Scalar(2 ** 0.5)
    >>> plus = Scalar(0.5 ** 0.5) @ Z(0, 1)
    >>> ladder = (cnot >> Diagram.swap(bit, bit)).feedback(state=plus)
    >>> side_by_side(ladder, ladder.unroll(2).simplify(),
    ...              symbol="$\\\\mapsto$").draw(
    ...     doctest="docs/_static/photonic/cnot_ladder.svg")

    .. image:: /_static/photonic/cnot_ladder.svg
        :align: center
    """
    def to_path(self, dtype: type = complex):
        """A feedback loop has no path matrix until unrolled."""
        raise ValueError(
            "A feedback loop has no path matrix: "
            "unroll the diagram before calling to_path.")

    def truncation(self, input_dims=None, output_dims=None):
        """A feedback loop has no truncation tensor until unrolled."""
        raise ValueError(
            "A feedback loop has no truncation tensor: "
            "unroll the diagram before calling to_tensor.")

    def determine_output_dimensions(self, input_dims=None):
        """A feedback loop has no output dimensions until unrolled."""
        raise ValueError(
            "A feedback loop has no output dimensions: "
            "unroll the diagram before propagating the photon budget.")

    def photon_number_transform(self, dims_in=None, dims_out=None):
        """A feedback loop transforms no photon numbers until unrolled."""
        raise ValueError(
            "A feedback loop transforms no photon numbers: "
            "unroll the diagram before building the tensor network.")

    def conjugate(self):
        return self.arg.conjugate().feedback(
            dom=self.dom, cod=self.cod, mem=self.mem,
            state=self.state.conjugate(), effect=self.effect.conjugate())

    def inflate(self, d):
        mem = Ty.tensor(
            *(o ** d if o.inside[0].is_mode else o for o in self.mem))
        return self.arg.inflate(d).feedback(
            mem=mem, state=self.state.inflate(d),
            effect=self.effect.inflate(d))


@Diagram.extend
class Feedforward(  # ty: ignore[inconsistent-mro]
        stateful.Feedforward, hypergraph.Feedforward, Box):
    """
    A feedforward of photonic diagrams, the dagger of a :class:`Feedback`.

    As for a :class:`Feedback`, the delay is left unwritten and the memory is
    on the right: ``arg`` goes from ``dom @ mem`` to ``cod @ mem``, and the
    dagger is the feedback of the dagger of ``arg``.

    Example
    -------
    >>> f = Box("f", bit @ mode, mode @ mode)
    >>> assert Diagram.Feedforward is Feedforward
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
    A hypergraph of photonic diagrams, whose spiders are those of the
    Frobenius structure each type names: the copy of the computational
    basis on a :class:`Bit`, that of the occupation numbers on a
    :class:`Mode`, which a :class:`Spider` with no phase is and whose
    evaluation it is. They fuse in the wiring, so that the laws of spiders,
    duals and traces hold on the nose. The other spiders of a bit, e.g.
    :class:`~discopy.photonic.core.zx.Z` and
    :class:`~discopy.photonic.core.zx.X`, and the Z boxes of
    :mod:`~discopy.photonic.core.zw` have a phase: they are boxes, equal to the
    structural spiders only once evaluated.

    >>> from discopy.photonic.core.zx import Z
    >>> swap = Diagram.swap(bit, bit)
    >>> assert Diagram.Equation(swap.trace(), Diagram.id(bit))
    >>> assert Diagram.Equation(
    ...     Spider(1, 2, bit) >> Spider(2, 1, bit), Diagram.id(bit))
    >>> assert not Diagram.Equation(Z(1, 2) >> Z(2, 1), Diagram.id(bit))

    Its functor is rigid, so that it maps a rotated box to the rotation of
    its image:

    >>> f, g = Box("f", bit, mode), Box("g", mode, bit)
    >>> assert Diagram.Equation((f >> g).r, g.r >> f.r)

    A :class:`Feedback` is a box of its own, as the functor is that of
    :mod:`~discopy.hypergraph`, not :class:`Functor`, which maps it to a
    feedback with its boundaries.
    """
    has_dagger = True
    functor = hypergraph.Functor

    @classmethod
    def checked_params(cls) -> tuple:
        """
        Photonic diagrams only, the category this hypergraph encodes.

        >>> assert Diagram.Hypergraph.checked_params() == (Diagram, )
        """
        return (Diagram, )


bit, mode = Ty("bit"), Ty("mode")

Diagram.ob = Ty
Id = Diagram.id

for reason, laws in (
        (messages.PHOTONIC_FEEDBACK,
         ("joining", "vanishing", "delay_feedback")),
        (messages.PHOTONIC_STRING, ("str_transparency", "repr_transparency"))):
    for law in laws:
        setattr(Diagram, law, getattr(hypergraph.Diagram, law).failing(reason))
Hypergraph.str_transparency = cospan.hypergraph.Hypergraph\
    .str_transparency.failing(messages.PHOTONIC_HYPERGRAPH_STRING)
Hypergraph.repr_transparency = cospan.hypergraph.Hypergraph\
    .repr_transparency.failing(messages.PHOTONIC_STRING)


export(__name__)
