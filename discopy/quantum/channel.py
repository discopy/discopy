# -*- coding: utf-8 -*-
"""
Implements classical-quantum channels.

Summary
-------

.. autosummary::
    :template: class.rst
    :nosignatures:
    :toctree:

    CQ
    Channel
    Functor


.. admonition:: Functions

    .. autosummary::
        :template: function.rst
        :nosignatures:
        :toctree:

        C
        Q
        wires
        reverse

Note
----
:class:`Channel` implements the classical-quantum processes of
Coecke and Kissinger :cite:`CoeckeKissinger17` over a dagger compact
category, complex tensors by default.
Objects are given by a quantum part :class:`Q` (a.k.a. double wires)
and a classical part :class:`C` (a.k.a. single wires).
Arrows are given by arrows of the category between their doubles, arrays of
the appropriate shape for tensors, see :class:`Channel`.
For example, states of type :class:`Q` are density matrices:

Example
-------
>>> from discopy.quantum import Ket, H
>>> (Ket(0) >> H).eval(mixed=True).round(1)
Channel([0.5+0.j, 0.5+0.j, 0.5+0.j, 0.5+0.j], dom=CQ(), cod=Q(Dim(2)))
"""

from __future__ import annotations

from collections.abc import Sequence

from discopy import cat, hypergraph, messages, tensor
from discopy.hypergraph import Box
from discopy.abc import (
    Category, ComarkovCategory, CompactCategory, HypergraphCategory, Monoid)
from discopy.matrix import Array, backend
from discopy.testable import Serialisable, TestableGeneric, no_strategy
from discopy.quantum.circuit import Wire
from discopy.quantum.gates import Discard, Measure, MixedState, Encode, Scalar
from discopy.tensor import Dim, Tensor
from discopy.utils import (
    export,
    AxiomError, assert_isinstance, assert_iscomposable,
    assert_isparallel, classproperty, factory_name, from_tree, product,
    unbiased)


def wires(x) -> list:
    """
    The wires of an object, each an object of one wire.

    >>> assert wires(Dim(2, 3)) == [Dim(2), Dim(3)]
    """
    return [x[i:i + 1] for i in range(len(x))]


def reverse(x):
    """
    An object with its wires in the reverse order, each wire the same: the
    reverse slice of a rigid type takes their adjoints as well.

    >>> from discopy import compact
    >>> x, y = compact.Ty("x"), compact.Ty("y")
    >>> assert reverse(x @ y.r) == y.r @ x != (x @ y.r)[::-1]
    """
    return type(x)().tensor(*wires(x)[::-1])


class CQ[base](Monoid, TestableGeneric):
    """
    A classical-quantum type is a pair of objects ``classical`` and
    ``quantum`` of some class ``base``, dimensions by default.

    Parameters:
        classical (base) : Classical part of the type.
        quantum (base) : Quantum part of the type.

    Example
    -------
    >>> CQ(Dim(2), Dim(3)) @ CQ(Dim(4), Dim(5))
    quantum.channel.CQ(classical=Dim(2, 4), quantum=Dim(3, 5))

    The objects of any category make one, e.g. those of
    :class:`~discopy.hypergraph.Diagram`:

    >>> x, y = hypergraph.Ty("x"), hypergraph.Ty("y")
    >>> assert C(x) @ Q(y) == CQ[hypergraph.Ty](x, y)
    """
    base = Dim

    @classmethod
    def checked_params(cls) -> tuple:
        """
        The dimensions, so that the property matrix checks the monoid of
        classical-quantum dimensions, which :meth:`strategy` draws.

        >>> assert CQ[CQ.checked_params()] is CQ
        """
        return (cls.base, )

    def __init__(self, classical=None, quantum=None):
        self.classical = self.base() if classical is None else classical
        self.quantum = self.base() if quantum is None else quantum

    @classmethod
    # pylint: disable-next=unused-argument  # a monoid has no boundary
    def strategy(cls, dom=None, cod=None):
        """
        Generate the unit, a classical bit or a qubit, so that the arrays of
        three of them stay small.

        >>> from hypothesis import find
        >>> assert find(CQ.strategy(), lambda x: x.quantum) == Q(Dim(2))

        The types over any other base than dimensions draw none:

        >>> CQ[hypergraph.Ty].strategy()
        Traceback (most recent call last):
        ...
        NotImplementedError: No strategy implemented for \
quantum.channel.CQ[hypergraph.Ty].
        """
        if cls.base is not Dim:
            return no_strategy.__get__(None, cls)()
        from hypothesis import strategies as st

        return st.sampled_from((cls(), C(Dim(2)), Q(Dim(2))))

    @classmethod
    def generator_strategy(cls):
        """
        Generate the types of one wire: a classical bit or a qubit.

        >>> from hypothesis import find
        >>> assert find(CQ.generator_strategy(), lambda _: True) == C(Dim(2))
        """
        return cls.strategy().filter(lambda x: x.is_atomic)

    @property
    def is_atomic(self) -> bool:
        """
        Whether the type is one wire, either classical or quantum.

        >>> assert C(Dim(2)).is_atomic and Q(Dim(3)).is_atomic
        >>> assert not CQ().is_atomic and not CQ(Dim(2), Dim(2)).is_atomic
        """
        return len(self.classical) + len(self.quantum) == 1

    @property
    def conjugate(self):
        """
        The conjugate of the quantum part, that of ``base``: its wires
        mirrored, each replaced by its dual, so that the double of a tensor
        is that of its parts nested.

        >>> from discopy import compact
        >>> x, y = compact.Ty("x"), compact.Ty("y")
        >>> assert Q(x @ y).conjugate == y.r @ x.r
        >>> assert Q(Dim(2, 3)).conjugate == Dim(3, 2)
        """
        return self.quantum.r

    def double(self):
        """
        The doubling of a classical-quantum type into an object of ``base``,
        i.e. its classical part tensored with its quantum part and the
        :attr:`conjugate` of it.

        Example
        -------
        >>> assert CQ(Dim(2), Dim(3, 4)).double() == Dim(2, 3, 4, 4, 3)
        """
        return self.classical @ self.quantum @ self.conjugate

    to_dim = double

    def __eq__(self, other):
        return isinstance(other, CQ)\
            and self.classical == other.classical\
            and self.quantum == other.quantum

    def __hash__(self):
        return hash(repr(self))

    def __repr__(self):
        return factory_name(type(self))\
            + f"(classical={self.classical!r}, quantum={self.quantum!r})"

    def to_tree(self) -> dict:
        """
        Serialise a classical-quantum type, and with it a channel.

        >>> from discopy.utils import dumps, loads
        >>> assert loads(dumps(C(Dim(2)) @ Q(Dim(3)))) == C(Dim(2)) @ Q(Dim(3))
        >>> channel = Channel.id(C(Dim(2)) @ Q(Dim(2)))
        >>> assert loads(dumps(channel)) == channel
        """
        return {"factory": factory_name(type(self)),
                "classical": self.classical.to_tree(),
                "quantum": self.quantum.to_tree()}

    @classmethod
    def from_tree(cls, tree: dict) -> CQ:
        """ Decode a serialised classical-quantum type. """
        classical, quantum = map(from_tree, (
            tree["classical"], tree["quantum"]))
        assert_isinstance(classical, cls.base)
        assert_isinstance(quantum, cls.base)
        return cls(classical, quantum)

    def __str__(self):
        return "CQ()" if not self.classical and not self.quantum\
            else f"Q({self.quantum})" if not self.classical\
            else f"C({self.classical})" if not self.quantum\
            else f"C({self.classical}) @ Q({self.quantum})"

    @classmethod
    def unit(cls) -> CQ:
        return cls()

    def tensor(self, *others):
        """
        The tensor of a classical-quantum type with some ``others``.

        Parameters:
            others : The other types with which to tensor.
        """
        for other in others:
            assert_isinstance(other, CQ)
        classical = self.classical.tensor(*(x.classical for x in others))
        quantum = self.quantum.tensor(*(x.quantum for x in others))
        return type(self)(classical, quantum)

    def __matmul__(self, other):
        return self.tensor(other) if isinstance(other, CQ) else NotImplemented

    def __pow__(self, n_times: int) -> CQ:
        """
        The tensor of ``n_times`` copies of a classical-quantum type.

        Parameters:
            n_times : The number of copies.

        >>> x = CQ(Dim(2), Dim(3))
        >>> assert x ** 2 == x @ x and x ** 0 == CQ()
        """
        return type(self)(self.classical ** n_times, self.quantum ** n_times)

    l = property(lambda self: type(self)(self.classical.l, self.quantum.l))
    r = property(lambda self: type(self)(self.classical.r, self.quantum.r))


def C(dim=Dim(1)) -> CQ:
    """
    Syntactic sugar for ``CQ(classical=dim)``, see :class:`CQ`.

    Parameters:
        dim : The classical part of the type.
    """
    return CQ[type(dim)](  # ty: ignore[invalid-type-form]
        classical=dim)


def Q(dim=Dim(1)) -> CQ:
    """
    Syntactic sugar for ``CQ(quantum=dim)``, see :class:`CQ`.

    Parameters:
        dim : The quantum part of the type.
    """
    return CQ[type(dim)](  # ty: ignore[invalid-type-form]
        quantum=dim)


@cat.category
class Channel[category](
        CompactCategory, ComarkovCategory, TestableGeneric, Serialisable):
    """
    A channel over a dagger compact ``category`` C, by default
    :class:`~discopy.tensor.Tensor` ``[complex]``, is an arrow of C between
    the doubles of two :class:`CQ` types, see :meth:`CQ.double`: the
    classical-quantum processes of Coecke and Kissinger
    :cite:`CoeckeKissinger17`, the CPM construction of Selinger with
    classical wires beside. Its composition, dagger, tensor, swaps, cups and
    caps are those of C, the quantum wires doubled by the conjugate of C, see
    :meth:`double`: a dagger compact category is enough for them.

    Quantum :meth:`discard` and :meth:`noise` need only cups and caps.
    Their classical parts, copying, merging, measuring and encoding need
    the spiders of a dagger hypergraph category. Even over tensors, the
    quantum operations obey neither the Markov counit law nor its dual:
    discarding a copy decoheres the wire, as does merging it with noise.

    Parameters:
        inside : The arrow of C from ``dom.double()`` to ``cod.double()``,
                 or what C is built from, e.g. an array for tensors.
        dom : The domain of the channel.
        cod : The codomain of the channel.

    Example
    -------
    The channels of free dagger hypergraph diagrams are those of
    :class:`~discopy.hypergraph.Diagram`, where measuring a pure state is
    drawn with spiders:

    >>> x = hypergraph.Ty("x")
    >>> F = Channel[hypergraph.Diagram]
    >>> state = F.double(hypergraph.Box("psi", hypergraph.Ty(), x))
    >>> measured = state >> F.measure(x)
    >>> assert (measured.dom, measured.cod) == (CQ[hypergraph.Ty](), C(x))
    >>> measured.to_tensor().draw(
    ...     figsize=(3, 3), doctest="docs/_static/channel/measure-psi.svg")

    .. image:: /_static/channel/measure-psi.svg
        :align: center

    Free compact diagrams have no spiders: their channels compose and
    tensor, but have no classical wires to measure into.

    >>> from discopy import compact
    >>> y = compact.Ty("y")
    >>> K = Channel[compact.Diagram]
    >>> f = K.double(compact.Box("f", y, y @ y))
    >>> assert (f >> f @ Q(y)).cod == Q(y @ y @ y)
    >>> K.measure(y)  # doctest: +ELLIPSIS
    Traceback (most recent call last):
        ...
    TypeError: Channel[compact.Diagram] has no classical wires: ...

    A subscript is a dagger compact category, not a ``dtype``:

    >>> Channel[float]  # doctest: +ELLIPSIS
    Traceback (most recent call last):
        ...
    TypeError: A channel is over a dagger compact category, ...

    A channel pickles by its category:

    >>> import copy, pickle
    >>> channel = Channel.measure(Dim(2), destructive=False)
    >>> assert pickle.loads(pickle.dumps(channel)) == channel
    >>> assert copy.deepcopy(channel) == channel
    >>> real = Channel[Tensor[float]].id(Q(Dim(2)))
    >>> assert pickle.loads(pickle.dumps(real)) == real
    """
    category = Tensor[complex]
    ob = classproperty(lambda cls: CQ[cls.category.ob])
    dtype = classproperty(lambda cls: getattr(cls.category, "dtype", None))

    def __class_getitem__(cls, values):
        for value in values if isinstance(values, tuple) else (values, ):
            if not (isinstance(value, type) and issubclass(
                    value, CompactCategory) and value.has_dagger is not
                    Category.has_dagger):
                raise TypeError(messages.CHANNEL_SUBSCRIPT.format(value))
        return super().__class_getitem__(values)

    @classmethod
    def checked_params(cls) -> tuple:
        """
        The category of the channels, complex tensors only: the class is its
        own subscript.

        >>> assert Channel[Channel.checked_params()] is Channel
        """
        return (cls.category, )

    @classmethod
    # pylint: disable-next=arguments-differ  # a terminal strategy
    def strategy(cls, *, dom=None, cod=None, max_entries=None):
        """
        Generate channels between the types of :meth:`CQ.strategy`, with
        entries zero or one, at most ``max_entries`` of them if given.

        Parameters:
            dom : The domain, drawn if ``None``.
            cod : The codomain, drawn if ``None``.
            max_entries : The most entries a channel has.

        >>> from hypothesis import find
        >>> channel = find(Channel.strategy(dom=Q(Dim(2))), lambda _: True)
        >>> assert channel.dom == Q(Dim(2))

        Channels over any other category than tensors draw none:

        >>> Channel[hypergraph.Diagram].strategy()
        Traceback (most recent call last):
        ...
        NotImplementedError: No strategy implemented for \
quantum.channel.Channel[hypergraph.Diagram].
        """
        if not issubclass(cls.category, Tensor):
            return no_strategy.__get__(None, cls)()
        from hypothesis import strategies as st

        @st.composite
        def channels(draw):
            x = draw(CQ.strategy()) if dom is None else dom
            y = draw(CQ.strategy()) if cod is None else cod
            size = product((x.double() @ y.double()).inside)
            array = draw(st.lists(
                st.integers(0, 1), min_size=size, max_size=size))
            return cls(array, x, y)

        return channels() if max_entries is None else channels().filter(
            lambda channel: channel.array.size <= max_entries)

    # pylint: disable-next=super-init-not-called  # the levels are abstract
    def __init__(self, inside, dom: CQ, cod: CQ):
        assert_isinstance(dom, self.ob)
        assert_isinstance(cod, self.ob)
        if isinstance(inside, Category) and not isinstance(
                inside, self.category):
            inside = self.category.id(inside.dom) >> inside
        elif not isinstance(inside, Category):
            inside = self.category(inside, dom.double(), cod.double())
        if (inside.dom, inside.cod) != (dom.double(), cod.double()):
            raise AxiomError(messages.CHANNEL_BOUNDARY.format(
                inside, dom, cod))
        self.inside, self.dom, self.cod = inside, dom, cod

    @property
    def array(self):
        """
        The array inside a channel over an array category, its axes those of
        :meth:`CQ.double`: the conjugate wires of each quantum block are
        mirrored, the last quantum wire meeting its conjugate first.

        >>> assert Channel.encode(Dim(2)).array.shape == (2, 2, 2)
        >>> rho = Channel(list(range(36)), CQ(), Q(Dim(2, 3)))
        >>> assert rho.array.shape == (2, 3, 3, 2)
        >>> assert rho.array[0, 1, 2, 1] == 11
        """
        return self.inside.array

    @classmethod
    def shape(cls, dom: CQ, cod: CQ) -> tuple:
        """
        One axis for each classical factor and two for each quantum one, of
        the domain then the codomain, see :meth:`CQ.double`.

        >>> assert Channel.shape(C(Dim(2)), Q(Dim(3, 4))) == (2, 3, 4, 4, 3)
        """
        return cls.category.shape(dom.double(), cod.double())

    repr_transparency = Array.repr_transparency

    def __eq__(self, other):
        return isinstance(other, self.ar)\
            and (self.dom, self.cod) == (other.dom, other.cod)\
            and self.inside == other.inside

    __hash__ = None

    def __repr__(self):
        if isinstance(self.inside, Array):
            return Array.__repr__(self)  # ty: ignore[invalid-argument-type]
        return f"{type(self).__name__}({self.inside!r}, "\
            f"dom={self.dom!r}, cod={self.cod!r})"

    def to_tree(self) -> dict:
        """
        Serialise a channel by the arrow of its category inside.

        >>> from discopy.utils import dumps, loads
        >>> f = Channel[hypergraph.Diagram].double(
        ...     hypergraph.Box("f", hypergraph.Ty("x"), hypergraph.Ty("y")))
        >>> assert loads(dumps(f)) == f
        """
        return {"factory": factory_name(type(self)),
                "convention": "diagrammatic",
                "inside": self.inside.to_tree(),
                "dom": self.dom.to_tree(), "cod": self.cod.to_tree()}

    @classmethod
    def from_tree(cls, tree: dict) -> Channel:
        """
        Decode a serialised channel.

        A tree without ``"convention": "diagrammatic"`` was written before
        the conjugate wires were mirrored. Whether the tree stores an
        ``"array"`` or an ``"inside"``, the conjugate wires have the same
        order as the quantum ones. Reversing each conjugate block keeps
        every entry at the same matrix element of the same channel.

        >>> import numpy as np
        >>> old = np.arange(16).reshape(2, 2, 2, 2)
        >>> tree = Channel(old, CQ(), Q(Dim(2, 2))).to_tree()
        >>> tree.pop("convention")
        'diagrammatic'
        >>> converted = Channel.from_tree(tree).array
        >>> assert (converted == old.transpose(0, 1, 3, 2)).all()
        """
        dom, cod = map(from_tree, (tree["dom"], tree["cod"]))
        inside = from_tree(tree["inside"]) if "inside" in tree\
            else tree["array"]
        if tree.get("convention") == "diagrammatic":
            return cls(inside, dom, cod)
        same_order = [x.classical @ x.quantum @ reverse(x.conjugate)
                      for x in (dom, cod)]
        if not isinstance(inside, Category):
            inside = cls.category(inside, *same_order)
        if (inside.dom, inside.cod) != tuple(same_order):
            raise AxiomError(
                messages.CHANNEL_BOUNDARY.format(inside, dom, cod))
        if isinstance(inside, Array):
            axes = [len(x.classical) + len(x.quantum) for x in (dom, cod)]
            permutation = list(range(axes[0])) + list(range(
                len(same_order[0]) - 1, axes[0] - 1, -1))
            start = len(same_order[0])
            permutation += list(range(start, start + axes[1])) + list(range(
                start + len(same_order[1]) - 1, start + axes[1] - 1, -1))
            with backend() as np:
                return cls(np.transpose(inside.array, permutation), dom, cod)
        mirror = [x.classical @ x.quantum @ cls.reverse(reverse(x.conjugate))
                  for x in (dom, cod)]
        return cls(mirror[0].dagger() >> inside >> mirror[1], dom, cod)

    def __add__(self, other):
        assert_isinstance(other, self.ar)
        assert_isparallel(self, other)
        return type(self)(self.inside + other.inside, self.dom, self.cod)

    def __radd__(self, other):
        return self if other == 0 else self.__add__(other)

    def round(self, decimals=0) -> Channel:
        """
        Round the arrow inside a channel, see :meth:`Array.round`.

        >>> f = Channel([.4, .6], CQ(), C(Dim(2)))
        >>> assert f.round() == Channel([0, 1], CQ(), C(Dim(2)))
        """
        return type(self)(self.inside.round(decimals), self.dom, self.cod)

    def is_close(self, other: Channel, **params) -> bool:
        """
        Whether the arrows inside two channels are close.

        >>> f = Channel([.5, .5], CQ(), C(Dim(2)))
        >>> assert f.is_close(Channel([.5, .5 + 1e-12], CQ(), C(Dim(2))))
        """
        assert_isinstance(other, self.ar)
        assert_isparallel(self, other)
        return self.inside.is_close(other.inside, **params)

    def to_tensor(self) -> CompactCategory:
        """
        The doubling functor from channels over C into C on arrows, as
        :meth:`CQ.double` is on objects, i.e. the arrow :attr:`inside`: a
        classical wire goes to one wire and a quantum wire to two. It is
        faithful and strict monoidal up to the interleaving of
        :meth:`tensor`, and :meth:`then` and :meth:`dagger` compute through
        it.

        >>> f = Channel.double(Tensor[complex]([0, 1, 1, 0], Dim(2), Dim(2)))
        >>> assert (f >> f).to_tensor() == f.to_tensor() >> f.to_tensor()
        >>> assert f.dagger().to_tensor() == f.to_tensor().dagger()
        """
        return self.inside

    @classmethod
    def id(cls, dom=None) -> Channel:
        dom = cls.ob() if dom is None else dom
        assert_isinstance(dom, CQ)
        return cls(cls.category.id(dom.double()), dom, dom)

    @classmethod
    def zero(cls, dom: CQ, cod: CQ) -> Channel:
        """
        The zero channel, the zero arrow of C between the doubles.

        >>> x, y = C(Dim(2)), Q(Dim(2))
        >>> f = Channel.id(x)
        >>> assert f + Channel.zero(x, x) == f
        >>> assert f >> Channel.zero(x, y) == Channel.zero(x, y)
        """
        assert_isinstance(dom, CQ)
        assert_isinstance(cod, CQ)
        return cls(cls.category.zero(dom.double(), cod.double()), dom, cod)

    @unbiased
    def then(self, other: Channel) -> Channel:
        assert_isinstance(other, type(self))
        assert_iscomposable(self, other)
        return type(self)(self.inside >> other.inside, self.dom, other.cod)

    @property
    def has_dagger(self) -> bool:
        """
        A channel has a dagger when its underlying arrow does.

        >>> assert Channel.measure(Dim(2)).has_dagger
        """
        return self.inside.has_dagger

    def dagger(self) -> Channel:
        return type(self)(self.inside.dagger(), self.cod, self.dom)

    def conjugate(self) -> Channel:
        """
        The algebraic conjugate of a channel, that of the arrow inside, see
        :meth:`algebraic_conjugate`.

        >>> f = Channel(list(range(16)), Q(Dim(2)), Q(Dim(2)))
        >>> assert f.conjugate() == f
        """
        return type(self)(
            self.algebraic_conjugate(self.inside), self.dom, self.cod)

    @classmethod
    def reverse(cls, x) -> CompactCategory:
        """
        The permutation of C that reverses the wires of an object ``x``.

        >>> assert Channel.reverse(Dim(2, 3))\\
        ...     == Tensor[complex].swap(Dim(2), Dim(3))
        """
        return cls.category.permutation(range(len(x))[::-1], wires(x))

    @classmethod
    def algebraic_conjugate(cls, f: CompactCategory) -> CompactCategory:
        """
        The conjugate of an arrow ``f`` of C on its wires in the same order,
        each replaced by its dual: the conjugate of C reverses them, as the
        transpose of the dagger does, so they are permuted back with
        :meth:`reverse`. It is the entrywise conjugate of a tensor.

        Parameters:
            f : The arrow of C to conjugate.

        >>> f = Tensor[complex]([1j, 2, 3, 4], Dim(1), Dim(2, 2))
        >>> assert Channel.algebraic_conjugate(f)\\
        ...     == Tensor[complex]([-1j, 2, 3, 4], Dim(1), Dim(2, 2))
        """
        g = f.conjugate()
        return cls.reverse(reverse(g.dom)) >> g >> cls.reverse(g.cod)

    @property
    def dims(self) -> list[int]:
        """
        The number of wires in each of the six blocks that make up the
        double of a channel, i.e. the classical then twice the quantum part of
        its domain, then the same for its codomain.

        Example
        -------
        >>> Channel.id(C(Dim(2, 2)) @ Q(Dim(2))).dims
        [2, 1, 1, 2, 1, 1]
        """
        return [len(dim) for cq in (self.dom, self.cod)
                for dim in (cq.classical, cq.quantum, cq.quantum)]

    @classmethod
    def interleave(cls, left: CQ, right: CQ) -> CompactCategory:
        """
        The permutation of C from the double of ``left`` beside that of
        ``right`` to the double of their tensor, which interleaves their
        classical wires, then their quantum wires and their conjugates.

        >>> x, y = C(Dim(2)), Q(Dim(3))
        >>> f = Channel.interleave(x, y)
        >>> assert (f.dom, f.cod) == (Dim(2, 3, 3), (x @ y).double())
        """
        blocks = [x for cq in (left, right)
                  for x in (cq.classical, cq.quantum, cq.conjugate)]
        return cls.category.permutation([0, 3, 1, 4, 5, 2], blocks)

    @unbiased
    def tensor(self, other: Channel) -> Channel:
        """
        The tensor of two channels, the tensor of their arrows inside with
        their classical and quantum wires interleaved, see
        :meth:`interleave`. Over an array category, e.g. tensors, the
        interleaving moves the axes of the array, which is the same arrow
        without contracting a permutation of the square of its size.

        >>> f, g = Channel.measure(Dim(2)), Channel.encode(Dim(3))
        >>> assert (f @ g).to_tensor()\\
        ...     == Channel.interleave(f.dom, g.dom).dagger()\\
        ...     >> f.to_tensor() @ g.to_tensor()\\
        ...     >> Channel.interleave(f.cod, g.cod)
        """
        assert_isinstance(other, type(self))
        dom, cod = self.dom @ other.dom, self.cod @ other.cod
        if not isinstance(self.inside, Array):
            inside = self.interleave(self.dom, other.dom).dagger()\
                >> self.inside @ other.inside\
                >> self.interleave(self.cod, other.cod)
            return type(self)(inside, dom, cod)
        left, right = self.dims, other.dims
        offsets, index = [], 0
        for size in left + right:
            offsets.append(index)
            index += size
        permutation = [
            axis for block in range(len(left))
            for start, size in [
                (offsets[block], left[block]),
                (offsets[len(left) + block], right[block])][
                    ::-1 if block % 3 == 2 else 1]
            for axis in range(start, start + size)]
        with backend() as np:
            array = np.moveaxis(
                np.tensordot(self.array, other.array, 0),
                permutation, range(len(permutation)))
        return type(self)(array, dom, cod)

    @classmethod
    def swap(cls, left, right) -> Channel:
        """ The swap of the classical and of the doubled quantum wires. """
        return cls.permutation([1, 0], [left, right])

    braid = swap

    @classmethod
    def permutation(cls, xs: Sequence[int], doms: Sequence[CQ]) -> Channel:
        """ The permutation of the classical and the doubled quantum wires.
        """
        dom = cls.ob().tensor(*doms)
        cod = cls.ob().tensor(*(doms[i] for i in xs))
        n, conjugates = len(xs), [x.conjugate for x in doms]
        mirrored = [n - 1 - xs[n - 1 - i] for i in range(n)]
        inside = cls.category.permutation(xs, [x.classical for x in doms])\
            @ cls.category.permutation(xs, [x.quantum for x in doms])\
            @ cls.category.permutation(mirrored, conjugates[::-1])
        return cls(inside, dom, cod)

    @classmethod
    def cups(cls, left, right):
        """ The cups of the classical and the doubled quantum wires. """
        return cls.single(cls.category.cups(left.classical, right.classical))\
            @ cls.double(cls.category.cups(left.quantum, right.quantum))

    @classmethod
    def caps(cls, left, right):
        """
        The caps, the dagger of :meth:`cups`.

        >>> x = C(Dim(2)) @ Q(Dim(2))
        >>> snake = x @ Channel.caps(x.r, x) >> Channel.cups(x, x.r) @ x
        >>> assert snake == Channel.id(x)
        """
        return cls.cups(left, right).dagger()

    @classmethod
    def spider_category(cls) -> type:
        """
        The category of the channels, which must be a dagger hypergraph
        category for its spiders to make classical wires, see
        :meth:`spiders`.

        >>> assert Channel.spider_category() is Tensor[complex]
        """
        if not issubclass(cls.category, HypergraphCategory):
            raise TypeError(messages.CHANNEL_NO_SPIDERS.format(
                cls.__name__, factory_name(cls.category)))
        return cls.category

    @classmethod
    def copy(cls, x: CQ, n: int = 2) -> Channel:
        """
        The ``n`` copies of ``x`` in the computational basis, i.e. the copy
        spider on its classical wires and the doubling of the copy spider
        on its quantum ones, with :meth:`discard` for no copy at all.

        Copying a quantum wire is an isometry, not a unitary: it does not
        clone a state, it copies its basis vectors, so that discarding a
        copy decoheres the state that is left.

        Parameters:
            x : The type to copy.
            n : The number of copies.

        Example
        -------
        >>> bit, qubit = C(Dim(2)), Q(Dim(2))
        >>> decohere = Channel.measure(Dim(2)) >> Channel.encode(Dim(2))
        >>> assert Channel.copy(qubit) >> Channel.discard(qubit) @ qubit\\
        ...     == decohere != Channel.id(qubit)
        >>> assert Channel.copy(bit) >> Channel.discard(bit) @ bit\\
        ...     == Channel.id(bit)

        So the copy of a quantum wire is counital only up to decoherence,
        and a channel is not a :class:`~discopy.abc.MarkovCategory`.
        """
        return cls.spiders(1, n, x) if n else cls.discard(x)

    @classmethod
    def twist(cls, dom: CQ) -> Channel:
        """
        The twist of a classical-quantum type, i.e. the identity, that of
        its classical part tensored with the double of that of its quantum
        one, as the twist of a tensor is.

        Parameters:
            dom : The classical-quantum type to twist.

        Example
        -------
        >>> x = CQ(Dim(2), Dim(3))
        >>> assert Channel.twist(x) == Channel.single(Tensor.id(Dim(2)))\\
        ...     @ Channel.double(Tensor.id(Dim(3)))
        """
        return cls.id(dom)

    @classmethod
    def spiders(cls, n_legs_in: int, n_legs_out: int, typ: CQ, phase=None
                ) -> Channel:
        """
        The spiders of a classical-quantum type, i.e. the spiders of C on its
        classical part tensored with the double of the spiders on its quantum
        one, and with them :meth:`copy` and :meth:`merge`.

        Parameters:
            n_legs_in : The number of legs in for each spider.
            n_legs_out : The number of legs out for each spider.
            typ : The type of the spiders.
            phase : The phase of the spiders, as for
                :meth:`~discopy.tensor.Tensor.spiders`.

        Example
        -------
        >>> x = CQ(Dim(2), Dim(3))
        >>> assert Channel.spiders(1, 2, x)\\
        ...     == Channel.single(Tensor.spiders(1, 2, Dim(2)))\\
        ...     @ Channel.double(Tensor.spiders(1, 2, Dim(3)))
        >>> bit = C(Dim(2))
        >>> assert Channel.copy(bit) >> Channel.merge(bit)\\
        ...     == Channel.single(Tensor.copy(Dim(2)) >> Tensor.merge(Dim(2)))
        """
        spiders = cls.spider_category().spiders
        return cls.single(spiders(
            n_legs_in, n_legs_out, typ.classical, phase))\
            @ cls.double(spiders(n_legs_in, n_legs_out, typ.quantum, phase))

    @classmethod
    def merge(cls, x: CQ, n: int = 2) -> Channel:
        """
        The dagger of :meth:`copy`, with :meth:`noise` for no inputs.

        >>> bit = C(Dim(2))
        >>> assert Channel.merge(bit) == Channel.copy(bit).dagger()
        """
        return cls.spiders(n, 1, x) if n else cls.noise(x)

    merge_unitality = ComarkovCategory.merge_unitality.failing(
        "Merging a quantum wire with noise decoheres it.")

    l = property(lambda self: self.transpose(left=True))
    r = property(lambda self: self.transpose(left=False))

    def trace(self, n=None, left=False, *, dom=None, cod=None, mem=None
              ) -> Channel:
        """
        The trace of a channel over a classical-quantum memory ``mem``, i.e.
        the trace of its classical part and that of both copies of its
        quantum one, made of :meth:`cups` and :meth:`caps`. A channel is
        traced in the keyword form of
        :meth:`~discopy.abc.FeedbackCategory.feedback` only: a
        :class:`CQ` has no length for ``n`` to count objects of.

        Parameters:
            n : Not taken, the memory being ``mem``.
            left : Whether to trace the first objects rather than the last.
            dom : The domain of the trace, what ``mem`` leaves by default.
            cod : The codomain of the trace, what ``mem`` leaves by default.
            mem : The memory to trace over.

        Example
        -------
        >>> x = CQ(Dim(2), Dim(3))
        >>> assert Channel.swap(x, x).trace(mem=x) == Channel.id(x)\\
        ...     == Channel.swap(x, x).trace(mem=x, left=True)
        >>> assert Channel.id(x @ x).trace(mem=x) == Channel.id(x) @ Channel(
        ...     18, CQ(), CQ())
        >>> Channel.id(x).trace()  # doctest: +ELLIPSIS
        Traceback (most recent call last):
            ...
        TypeError: A channel is traced over a memory mem, e.g. ...
        """
        if n is not None or mem is None:
            raise TypeError(messages.CQ_TRACE)
        k, m = len(mem.classical), len(mem.quantum)
        rest = [type(x)(x.classical[k:], x.quantum[m:]) if left else type(x)(
            x.classical[:len(x.classical) - k], x.quantum[:len(x.quantum) - m])
            for x in (self.dom, self.cod)]
        dom, cod = (y if x is None else x for x, y in zip((dom, cod), rest))
        if (self.dom, self.cod) != (
                (mem @ dom, mem @ cod) if left else (dom @ mem, cod @ mem)):
            raise AxiomError(messages.NOT_TRACEABLE.format(self, mem))
        cls = type(self)
        if left:
            return cls.caps(mem.r, mem) @ cls.id(dom)\
                >> cls.id(mem.r) @ self >> cls.cups(mem.r, mem) @ cls.id(cod)
        return cls.id(dom) @ cls.caps(mem, mem.r)\
            >> self @ cls.id(mem.r) >> cls.id(cod) @ cls.cups(mem, mem.r)

    @classmethod
    def measure(cls, dim, destructive=True) -> Channel:
        """
        Measure a quantum object of C into a classical one.

        Parameters:
            dim : The object of the quantum system to measure.
            destructive : Whether the measurement discards the qubits.

        Note
        ----
        Measuring in the computational basis is the spider of C with the two
        legs in given by the double wire of ``Q(dim)``, and one leg out for
        the classical wire, three when the measurement keeps the quantum one.
        """
        n_legs_out = 1 if destructive else 3
        cod = cls.ob(dim) if destructive else cls.ob(dim, dim)
        inside = cls.spider_category().spiders(2, n_legs_out, dim)
        conjugate = cls.ob(quantum=dim).conjugate
        if len(dim) > 1:
            inside = dim @ cls.reverse(conjugate) >> inside
            if not destructive:
                inside = inside >> dim @ dim @ cls.reverse(conjugate).dagger()
        return cls(inside, cls.ob(quantum=dim), cod)

    @classmethod
    def encode(cls, dim, constructive=True) -> Channel:
        """
        Encode a classical object of C into a quantum one.

        Parameters:
            dim : The object of the classical system to encode.
            constructive : Whether the encoding prepares fresh qubits.
        """
        return cls.measure(dim, destructive=constructive).dagger()

    @classmethod
    def double(cls, quantum: CompactCategory) -> Channel:
        """
        Construct a pure quantum channel by doubling an arrow of C, i.e. its
        tensor with its conjugate in C, which mirrors its wires as
        :attr:`CQ.conjugate` does.

        Parameters:
            quantum : The arrow from which to make a pure quantum channel.

        >>> f = Tensor[complex]([1j, 2, 3, 4], Dim(1), Dim(2, 2))
        >>> assert Channel.double(f).inside == f @ f.conjugate()
        """
        return cls(quantum @ quantum.conjugate(),
                   cls.ob(quantum=quantum.dom), cls.ob(quantum=quantum.cod))

    @classmethod
    def single(cls, classical: CompactCategory) -> Channel:
        """
        Construct a pure classical channel from an arrow of C.

        Parameters:
            classical : The arrow from which to make a pure classical channel.
        """
        return cls(classical, cls.ob(classical.dom), cls.ob(classical.cod))

    @classmethod
    def discard(cls, dom: CQ) -> Channel:
        """
        Trace out the quantum wires with cups and marginalise the classical
        wires with spiders. The mirrored conjugate wires enter the cups
        as they are.

        Parameters:
            dom : The classical-quantum type to discard.
        """
        D, X = cls.category, dom.quantum
        if issubclass(D, Tensor):
            n = len(X)
            with backend() as np:
                effect = D(np.transpose(D.id(X).array, list(range(n)) + list(
                    range(2 * n - 1, n - 1, -1))), X @ X.r, X[:0])
        else:
            effect = D.cups(X, X.r)
        if dom.classical:
            spiders = cls.spider_category().spiders
            effect = spiders(1, 0, dom.classical) @ effect
        return cls(effect, dom, cls.ob())

    @classmethod
    def noise(cls, x: CQ) -> Channel:
        """
        The dagger of :meth:`discard`, caps on the quantum wires and
        uniform weights on the classical ones, without normalisation.

        >>> from discopy import compact
        >>> K, X = Channel[compact.Diagram], compact.Ty("X")
        >>> assert K.noise(Q(X)).inside == compact.Diagram.caps(X, X.r)
        >>> q = Q(Dim(2))
        >>> assert Channel.noise(q) @ q >> Channel.merge(q) \\
        ...     == Channel.measure(Dim(2)) >> Channel.encode(Dim(2))
        """
        return cls.discard(x).dagger()


for law in (
        "trace_vanishing", "trace_superposing_left", "trace_superposing_right",
        "tightening_left", "tightening_right",
        "looping_left", "looping_right",
        "trace_iteration_left", "trace_iteration_right", "trace_duals",
        "vanishing", "joining", "strength", "tightening", "looping",
        "currying_left", "currying_right", "currying_eta_left",
        "currying_eta_right", "currying_naturality_left",
        "currying_naturality_right", "currying_symmetry", "trace_left",
        "trace_right", "curry_left", "curry_right", "ev_left", "ev_right"):
    setattr(Channel, law, getattr(Channel, law).inapplicable(
        messages.CQ_HAS_NO_WIRES))


class Functor(tensor.Functor):
    """
    A channel functor is a tensor functor into classical-quantum channels.

    Parameters:
        ob_map (dict[cat.Ob, CQ]) : The object mapping.
        ar_map (dict[cat.Box, array]) : The arrow mapping.
        dom : The domain of the functor.
        dtype : The datatype of the codomain ``Channel[Tensor[dtype]]``,
            ``complex`` by default, the amplitudes of a gate being complex.
    """
    dom, cod = hypergraph.Diagram, Channel
    requires = CompactCategory

    def __init__(
            self, ob_map, ar_map, dom=None, dtype=complex, *args, **params):
        super().__init__(ob_map, ar_map, dom, dtype, *args, **params)

    @classmethod
    def codomain(cls, dtype: type | None) -> type:
        """
        The channels over the tensors of a ``dtype``.

        >>> assert Functor.codomain(float) is Channel[Tensor[float]]
        >>> assert Functor({}, {}, dtype=complex).cod is Channel
        """
        return cls.cod[Tensor[dtype]]

    def __call__(self, other):
        if isinstance(other, Wire):
            return (Q if other.is_quantum else C)(Dim(other.dim))
        if isinstance(other, tensor.Permutation):
            doms = list(map(self, other.dom))
            return self.cod.permutation(other.perm, doms)
        if not isinstance(other, Box):
            return hypergraph.Functor.__call__(self, other)
        if isinstance(other, Discard):
            return self.cod.discard(self(other.dom))
        if isinstance(other, Measure):
            measure = self.cod.measure(
                self(other.dom).quantum, destructive=other.destructive)
            measure = measure @ self.cod.discard(C(self(other.dom).classical))\
                if other.override_bits else measure
            return measure
        if isinstance(other, (MixedState, Encode)):
            return self(other.dagger()).dagger()
        if isinstance(other, Scalar):
            scalar = other.array if other.is_mixed else abs(other.array) ** 2
            return self.cod(scalar, CQ(), CQ())
        if not other.is_mixed and other.is_classical:
            dom, cod = self(other.dom).classical, self(other.cod).classical
            return self.cod.single(
                Tensor[self.dtype](other.eval().array, dom, cod))
        if not other.is_mixed:
            dom, cod = self(other.dom).quantum, self(other.cod).quantum
            return self.cod.double(
                Tensor[self.dtype](other.eval().array, dom, cod))
        if isinstance(other, tensor.Box):
            if other.is_dagger:
                return self(other.dagger()).dagger()
            if other.z:
                return self(other.rotate(left=other.z > 0)).transpose()
            return self.cod(other.data, self(other.dom), self(other.cod))
        return hypergraph.Functor.__call__(self, other)


export(__name__)
