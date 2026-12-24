"""
Overview
--------

ZX diagrams on bits, evaluated by the truncation of each box. They go to
:code:`pyzx` through :mod:`~discopy.quantum.zx`, with the functor
:data:`diagram2zx`.


Generators
-------------
.. autosummary::
    :template: class.rst
    :nosignatures:
    :toctree:

    ZXBox
    Spider
    Z
    X
    ZBox

Examples of usage
------------------

:data:`diagram2zx` sends each box to that of :mod:`~discopy.quantum.zx` with
the same array, see :func:`box2zx`.

>>> bialgebra = Z(1, 2) @ Z(1, 2) >> Id(1) @ SWAP @ Id(1) >> X(2, 1) @ X(2, 1)
>>> assert diagram2zx(bialgebra) == quantum_zx.Z(1, 2) @ quantum_zx.Z(1, 2)\\
...     >> quantum_zx.Id(1) @ quantum_zx.SWAP @ quantum_zx.Id(1)\\
...     >> quantum_zx.X(2, 1) @ quantum_zx.X(2, 1)

The array properties of Z and X spiders agree with PyZX.

>>> z = Z(n_legs_in = 2, n_legs_out = 2, phase = 0.5)
>>> assert np.allclose(z.to_tensor().eval().array.flatten(),
...      z.to_pyzx().to_tensor().flatten())

>>> x = X(n_legs_in = 2, n_legs_out = 2, phase = 0.5)
>>> assert np.allclose(x.to_tensor().eval().array.flatten(),
...      x.to_pyzx().to_tensor().flatten())
"""

from math import pi
from operator import index
from typing import List

import numpy as np
from discopy import cat, symmetric
from discopy.quantum import zx as quantum_zx
from discopy.feedback.monoidal import str_delayed
from discopy.utils import factory_name
from discopy.hypergraph import Dim
from discopy import tensor
from discopy.photonic.core import diagram, zw


class ZXBox(diagram.Box):
    """A box in a ZX diagram."""

    def __init__(self, name, dom, cod, **params):
        if isinstance(dom, int):
            dom = diagram.Bit(dom)
        if isinstance(cod, int):
            cod = diagram.Bit(cod)
        super().__init__(name=name, dom=dom, cod=cod, **params)

    def photon_number_transform(self, dims_in, dims_out):
        """
        A box on bits holds no photons: the light cone sees it as it is.

        >>> assert Z(1, 2).photon_number_transform([2], [2, 2]) == [Z(1, 2)]
        """
        return [self]

    def conjugate(self):
        raise NotImplementedError

    def determine_output_dimensions(self, input_dims: list[int]) -> list[int]:
        """Determine the output dimensions"""
        return [2 for _ in range(len(self.cod))]

    def inflate(self, d):
        return self


class Spider(diagram.Spider, ZXBox):
    """
    Abstract spider box, on a bit or on a bit delayed, its constructor
    taking its fields: its numbers of legs, its phase and its type. Its delay
    is the spider on the delayed type, as that of a spider is (next#804).

    >>> from discopy import photonic
    >>> spider = X(2, 1, .5).delay()
    >>> assert spider.dom == diagram.Bit(2).delay()
    >>> assert spider == X(2, 1, .5, typ=diagram.Bit(1).delay())
    >>> assert eval(repr(spider)) == spider and str(spider) == 'X(2, 1, 0.5).d'
    """

    def __init__(self, n_legs_in, n_legs_out, phase=0, typ=None):
        n_legs_in, n_legs_out = index(n_legs_in), index(n_legs_out)
        typ = diagram.Bit(1) if typ is None else typ
        super().__init__(n_legs_in, n_legs_out, typ, phase)
        factory_str = type(self).__name__
        phase_str = f", {self.phase}" if self.phase else ""
        self.name = f"{factory_str}({n_legs_in}, {n_legs_out}{phase_str})"
        self.n_legs_in, self.n_legs_out = n_legs_in, n_legs_out

    def conjugate(self):
        return type(self)(
            self.n_legs_in, self.n_legs_out, -self.phase, self.typ)

    def __str__(self):
        return self.name + str_delayed(self.typ.inside[0].time_step)

    def __repr__(self):
        typ = "" if self.typ == diagram.Bit(1) else f", typ={self.typ!r}"
        return self.name.replace(
            type(self).__name__, factory_name(type(self)))[:-1] + typ + ")"

    def __getnewargs__(self):
        return self.n_legs_in, self.n_legs_out, self.phase, self.typ

    def subs(self, *args):
        phase = cat.rsubs(self.phase, *args)
        return type(self)(len(self.dom), len(self.cod), phase, self.typ)

    def grad(self, var, **params):
        """
        The gradient of a spider is a formal sum, see arXiv:2103.07960: the
        all-zero entry of its array is constant and the derivative of the
        all-one entry is :code:`2j * pi * phase'` times itself, i.e.
        :code:`1j * pi * phase'` times the difference between the spider and
        the spider shifted by half a turn, which negates that entry and fixes
        the other. This is :code:`discopy.quantum.zx.Spider.grad`;
        :class:`ZBox`, whose parameter is an amplitude, overrides it.
        """
        # pylint: disable=unused-argument  # the signature of Diagram.grad

        if var not in self.free_symbols:
            return diagram.Sum((), self.dom, self.cod)
        gradient = self.phase.diff(var)
        gradient = complex(gradient) if not gradient.free_symbols else gradient
        n_legs_in, n_legs_out = len(self.dom), len(self.cod)
        return diagram.Scalar(1j * pi * gradient) \
            @ type(self)(n_legs_in, n_legs_out, self.phase, self.typ) \
            + diagram.Scalar(-1j * pi * gradient) \
            @ type(self)(n_legs_in, n_legs_out, self.phase + .5, self.typ)

    def dagger(self):
        return type(self)(len(self.cod), len(self.dom), -self.phase, self.typ)

    def rotate(self, left=False):
        del left
        return type(self)(len(self.cod), len(self.dom), self.phase, self.typ)

    def truncation(self, input_dims=None, output_dims=None):
        """
        All inheriting classes must implement this method.
        """
        raise NotImplementedError(
            f"Truncation not implemented for {self}."
        )

    def inflate(self, d):
        return self


class ZBox(Spider):
    """Z box.

    Its parameter is an amplitude rather than an angle, so its array is
    :math:`P_0 + w P_1` and :meth:`grad` is not :meth:`Spider.grad`. With no
    legs it is the scalar :math:`1 + w`, the sum of its amplitudes, as a
    legless :class:`Z` is.
    """

    tikzstyle_name = "ZBox"

    def conjugate(self):
        """
        The complex conjugate of the amplitude, where a phase is negated.

        >>> assert ZBox(1, 1, 3).conjugate() == ZBox(1, 1, 3)
        >>> assert ZBox(1, 1, 2 + 1j).conjugate() == ZBox(1, 1, 2 - 1j)
        """
        return type(self)(
            self.n_legs_in, self.n_legs_out, self.phase.conjugate(), self.typ)

    def dagger(self):
        """
        The adjoint swaps the legs and conjugates the amplitude, where a phase
        is negated.

        >>> assert ZBox(1, 2, 3).dagger() == ZBox(2, 1, 3)
        >>> assert ZBox(1, 2, 2 + 1j).dagger() == ZBox(2, 1, 2 - 1j)
        """
        return type(self)(
            self.n_legs_out, self.n_legs_in, self.phase.conjugate(), self.typ)

    def grad(self, var, **params):
        """
        The array is linear in the amplitude, so the gradient is
        :code:`w'` times :math:`P_1`, i.e. the difference between the box at
        one and the box at zero.
        """
        # pylint: disable=unused-argument  # the signature of Diagram.grad

        if var not in self.free_symbols:
            return diagram.Sum((), self.dom, self.cod)
        gradient = self.phase.diff(var)
        gradient = complex(gradient) if not gradient.free_symbols else gradient
        n_legs_in, n_legs_out = len(self.dom), len(self.cod)
        return diagram.Scalar(gradient) \
            @ type(self)(n_legs_in, n_legs_out, 1, self.typ) \
            + diagram.Scalar(-gradient) \
            @ type(self)(n_legs_in, n_legs_out, 0, self.typ)

    def truncation(self, input_dims=None, output_dims=None) -> tensor.Box:
        amplitudes = [1, self.phase]
        if not self.n_legs_in and not self.n_legs_out:
            return tensor.Box(
                self.name, Dim(1), Dim(1), [sum(amplitudes)])
        return zw.ZBox(
            self.n_legs_in, self.n_legs_out, amplitudes
        ).truncation([2] * self.n_legs_in)


class Z(Spider):
    """Z spider.

    A spider with no legs is the scalar :math:`1 + e^{2i\\pi\\theta}`, i.e.
    the sum of its amplitudes, which is what the spider's own definition
    gives: it has no index left to carry them. A legless :class:`zw.ZBox`
    reads its first amplitude instead, so this one is not one.

    >>> for phase in [0, .25, .5]:
    ...     assert np.allclose(
    ...         Z(0, 0, phase).to_tensor().eval().array,
    ...         Z(0, 0, phase).to_pyzx().to_tensor())
    """

    tikzstyle_name = "Z"

    def truncation(self, input_dims=None, output_dims=None) -> tensor.Box:
        return ZBox(
            self.n_legs_in, self.n_legs_out,
            np.exp(1j * self.phase * 2 * np.pi)
        ).truncation()


class X(Spider):
    """X spider."""

    tikzstyle_name = "X"
    color = "red"

    def truncation(self, input_dims=None, output_dims=None) -> tensor.Box:
        in_hadamards = tensor.Id(1)
        for _ in range(self.n_legs_in):
            in_hadamards @= H.truncation()

        out_hadamards = tensor.Id(1)
        for _ in range(self.n_legs_out):
            out_hadamards @= H.truncation()
        return (
            in_hadamards
            >> Z(self.n_legs_in, self.n_legs_out, self.phase).truncation()
            >> out_hadamards
        )


def scalar(data):
    """Returns a scalar."""
    return diagram.Scalar(data)


def Id(n):
    return diagram.Diagram.id(n) if isinstance(n, diagram.Ty) \
          else diagram.Diagram.id(diagram.Bit(n))


class _Hadamard(ZXBox):
    """
    The class of :data:`H`, so that a delayed or rotated Hadamard, which
    :meth:`rebuild` makes from its fields, keeps its array and drawing.

    >>> import pickle
    >>> assert pickle.loads(pickle.dumps(H)) == H == H.conjugate()
    >>> assert H.delay().conjugate() == H.delay()
    """

    draw_as_spider = False
    drawing_name, tikzstyle_name = "", "H"
    color, shape = "yellow", "rectangle"

    def __init__(self, name="H", dom=1, cod=1, is_dagger=None, **params):
        super().__init__(name, dom, cod, is_dagger=is_dagger, **params)
        self.array = np.array([[1, 1], [1, -1]]) / 2**0.5

    def conjugate(self):
        return self


H = _Hadamard()

SWAP = diagram.Swap(diagram.bit, diagram.bit)


def ob2zx(typ: diagram.Ty) -> quantum_zx.Nat:
    """
    A bit is a qubit of :mod:`~discopy.quantum.zx`, a mode is not.

    >>> assert ob2zx(diagram.Bit(2)) == quantum_zx.Nat(2)
    """
    if any(ob.name != "bit" for ob in typ.inside):
        raise NotImplementedError(f"{typ} has no ZX diagram.")
    return quantum_zx.Nat(len(typ))


def box2zx(box: diagram.Box) -> quantum_zx.Diagram:
    """
    The box of :mod:`~discopy.quantum.zx` with the same array: a :class:`ZBox`
    is a Z box, an :class:`X` an X spider, any other spider on bits a Z
    spider, :data:`H` the Hadamard and a scalar its number.

    >>> assert box2zx(X(1, 2, .25)) == quantum_zx.X(1, 2, .25)
    >>> assert box2zx(diagram.Spider(2, 1, diagram.bit)) == quantum_zx.Z(2, 1)
    """
    n_legs_in, n_legs_out = len(ob2zx(box.dom)), len(ob2zx(box.cod))
    if isinstance(box, ZBox):
        return quantum_zx.ZBox(n_legs_in, n_legs_out, box.phase)
    if isinstance(box, diagram.Spider):
        spider = quantum_zx.X if isinstance(box, X) else quantum_zx.Z
        return spider(n_legs_in, n_legs_out, box.phase or 0)
    if isinstance(box, _Hadamard):
        return quantum_zx.H
    if isinstance(box, diagram.Scalar):
        return quantum_zx.scalar(box.data)
    raise NotImplementedError(f"{box} has no ZX diagram.")


diagram2zx = symmetric.Functor(
    ob_map=ob2zx, ar_map=box2zx, dom=diagram.Diagram, cod=quantum_zx.Diagram)


class And(ZXBox):
    """
    Reversible classical AND gate on n bits.

    This gate acts as a classical operation that maps:
        - (1, 1) ↦ 1
        - Otherwise ↦ 0

    Example
    -------
    >>> and_box = And().to_tensor(input_dims=[2, 2]).eval().array
    >>> import numpy as np
    >>> assert np.isclose(and_box[1, 1, 1], 1.0)
    >>> for a in [0, 1]:
    ...     for b in [0, 1]:
    ...         expected = int(a & b)
    ...         assert np.isclose(and_box[a, b, expected], 1.0)
    """

    serialised_attrs = ("n", "is_dagger", "dom", "cod", "time_step")
    __str__ = diagram.unqualified_repr

    def __init__(self, n=2, is_dagger: bool = False):
        self.n = n
        dom, cod = diagram.Bit(1), diagram.Bit(n)
        if not is_dagger:
            dom, cod = cod, dom
        super().__init__("And", dom, cod)
        self.is_dagger = is_dagger

    def truncation(
        self, input_dims: List[int], output_dims: List[int]
    ) -> tensor.Box:

        if self.is_dagger:
            input_dims, output_dims = output_dims, input_dims

        array = np.zeros((*input_dims, *output_dims), dtype=complex)
        array[..., 0] = 1
        all_ones = (1,) * len(input_dims)
        array[all_ones + (0,)] = 0
        array[all_ones + (1,)] = 1

        if self.is_dagger:
            return tensor.Box(
                self.name, Dim(*input_dims), Dim(*output_dims), array
            ).dagger()
        return tensor.Box(
            self.name, Dim(*input_dims), Dim(*output_dims), array
        )

    def determine_output_dimensions(self, input_dims):
        return [2] * self.n if self.is_dagger else [2]

    def dagger(self):
        return And(n=self.n, is_dagger=not self.is_dagger).delay(
            self.time_step or 0)

    def conjugate(self):
        return self


class Or(ZXBox):
    """
    Reversible classical OR gate on *n* bits.

    This gate acts as a classical operation that maps
        - (0, 0, …, 0) ↦ 0
        - Otherwise    ↦ 1

    Example
    -------
    >>> or_box = Or().to_tensor(input_dims=[2, 2]).eval().array
    >>> import numpy as np
    >>> assert np.isclose(or_box[0, 0, 0], 1.0)   # only all-zeros→0
    >>> for a in [0, 1]:
    ...     for b in [0, 1]:
    ...         expected = int(a | b)
    ...         assert np.isclose(or_box[a, b, expected], 1.0)
    """

    serialised_attrs = ("n", "is_dagger", "dom", "cod", "time_step")
    __str__ = diagram.unqualified_repr

    def __init__(self, n: int = 2, is_dagger: bool = False):
        self.n = n
        dom, cod = diagram.Bit(1), diagram.Bit(n)
        if not is_dagger:
            dom, cod = cod, dom
        super().__init__("Or", dom, cod)
        self.is_dagger = is_dagger

    def truncation(
        self,
        input_dims: List[int],
        output_dims: List[int],
    ) -> tensor.Box:
        """
        Build the (broadcast-sized) truth-table tensor for the OR gate.
        """
        if self.is_dagger:
            input_dims, output_dims = output_dims, input_dims

        array = np.zeros((*input_dims, *output_dims), dtype=complex)

        array[..., 1] = 1

        all_zeros = (0,) * len(input_dims)
        array[all_zeros + (1,)] = 0
        array[all_zeros + (0,)] = 1

        box = tensor.Box(self.name, Dim(*input_dims), Dim(*output_dims), array)
        return box.dagger() if self.is_dagger else box

    def determine_output_dimensions(self, input_dims: List[int]) -> List[int]:
        return [2] * self.n if self.is_dagger else [2]

    def dagger(self):
        return Or(n=self.n, is_dagger=not self.is_dagger).delay(
            self.time_step or 0)

    def conjugate(self):
        return self
