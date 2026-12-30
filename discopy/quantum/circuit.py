# -*- coding: utf-8 -*-

"""
The category of classical-quantum circuits with digits and qudits as objects.

Summary
-------

.. autosummary::
    :template: class.rst
    :nosignatures:
    :toctree:

    Wire
    Digit
    Qudit
    Ty
    Circuit
    Box
    Sum
    Elementwise
    Swap
    Feedback
    Feedforward
    Wait
    Functor

.. admonition:: Functions

    .. autosummary::
        :template: function.rst
        :nosignatures:
        :toctree:

        index2bitstring
        bitstring2index

Examples
--------
>>> from discopy.quantum.gates import (
...     Ket, CX, H, X, Rz, sqrt, Controlled, Measure, Discard)
>>> circuit = Ket(0, 0) >> CX >> Controlled(Rz(0.25)) >> Measure() @ Discard()
>>> circuit.draw(
...     figsize=(3, 6),
...     doctest="docs/_static/quantum/circuit-example.svg")

.. image:: /_static/quantum/circuit-example.svg
    :align: center

>>> from discopy.lambek import pregroup
>>> s, n = pregroup.Ty("s"), pregroup.Ty("n")
>>> Alice = pregroup.Word("Alice", n)
>>> loves = pregroup.Word("loves", n.r @ s @ n.l)
>>> Bob = pregroup.Word("Bob", n)
>>> grammar = pregroup.Cup(n, n.r) @ s @ pregroup.Cup(n.l, n)
>>> sentence = grammar << Alice @ loves @ Bob
>>> ob = {s: Ty(), n: qubit}
>>> ar = {Alice: Ket(0),
...       loves: CX << sqrt(2) @ H @ X << Ket(0, 0),
...       Bob: Ket(1)}
>>> F = pregroup.Functor(ob, ar, cod=Circuit)
>>> assert abs(F(sentence).eval().array) ** 2

>>> Circuit.Equation(F[sentence], F(sentence)).draw(
...     doctest="docs/_static/quantum/functor-example.svg")

.. image:: /_static/quantum/functor-example.svg
    :align: center
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import ClassVar

from discopy import messages, tensor, hypergraph
from discopy.cat import category
from discopy.matrix import asarray, backend
from discopy.tensor import Dim, Tensor
from discopy.utils import (
    export, assert_isinstance, deprecated_alias, factory_name, product)


class Wire(hypergraph.Wire):
    """
    A circuit object is an information unit with some dimension ``dim > 1``.

    Parameters:
        name : The name of the object, e.g. ``"bit"`` or ``"qubit"``.
        dim : The dimension of the object, e.g. ``2`` for bits and qubits.

    Note
    ----
    This class can only be instantiated via its subclasses :class:`Digit` and
    :class:`Qudit`, but feel free to open a pull-request if you discover a
    third kind of information unit.
    """
    serialised_attrs = ("name", "dim", "z", "*", "time_step")
    is_quantum: ClassVar[bool]

    def __init__(self, name: str, dim=2, z=0, **params):
        assert_isinstance(dim, int)
        assert_isinstance(self, (Digit, Qudit))
        if dim < 2:
            raise ValueError
        self.dim = dim
        super().__init__(name, z, **params)

    def __repr__(self):
        return f"{factory_name(type(self))}({self.dim}{self.repr_time_step()})"

    def atoms(self) -> list:
        """ A circuit object names no atom, its module binds it: qubit. """
        return []

    @classmethod
    def from_tree(cls, tree: dict) -> Wire:
        dim, z = tree["dim"], tree.get("z", 0)
        return cls(  # ty: ignore[missing-argument]
            dim=dim, z=z, time_step=tree.get("time_step", 0))

    def to_tree(self) -> dict:
        return dict(dim=self.dim, **super().to_tree())


class Digit(Wire):
    """
    A digit is a classical unit of information.

    Parameters:
        dim : The dimension of the digit, e.g. ``2`` for bits.

    Examples
    --------
    >>> assert bit.inside == (Digit(2),)
    """
    serialised_attrs = ("dim", "z", "*", "time_step")

    def __init__(self, dim: int, z=0, **params):
        name = "bit" if dim == 2 else f"Digit({dim})"
        super().__init__(name, dim, **params)

    is_quantum = False

    def __setstate__(self, state):
        if "_dim" in state:
            state["dim"] = state["_dim"]
            del state["_dim"]
        super(type(self), self).__setstate__(state)


class Qudit(Wire):
    """
    A qudit is a quantum unit of information, i.e. a quantum digit.

    Parameters:
        dim : The dimension of the qudit, e.g. ``2`` for qubits.

    Examples
    --------
    >>> assert qubit.inside == (Qudit(2),)
    """
    serialised_attrs = ("dim", "z", "*", "time_step")

    def __init__(self, dim, z=0, **params):
        name = "qubit" if dim == 2 else f"Qudit({dim})"
        super().__init__(name, dim, **params)

    __setstate__ = Digit.__setstate__
    is_quantum = True


@category
class Ty(hypergraph.Ty):
    """
    A circuit type is a hypergraph type with :class:`Digit` and :class:`Qudit`
    objects inside.

    Its Frobenius structure is that of the computational basis: the spiders,
    cups and caps of a circuit are structural boxes, which evaluate on a
    digit to its classical copy and on a qudit to the Z spider, doubled in a
    channel, and which :meth:`Circuit.to_gates` makes of gates. So the laws
    of spiders, duals and traces hold of circuits as circuits, e.g. yanking:

    >>> swap = Circuit.swap(bit, bit)
    >>> assert Circuit.Equation(swap.trace(), Circuit.id(bit))

    Parameters:
        inside (Digit | Qudit) : The digits and qudits inside the type.

    Examples
    --------
    >>> assert bit == Ty(Digit(2))
    >>> assert qubit == Ty(Qudit(2))
    >>> assert bit @ qubit != qubit @ bit

    You can construct :code:`n` qubits by taking powers of :code:`qubit`:

    >>> print(bit ** 2 @ qubit ** 3)
    bit @ bit @ qubit @ qubit @ qubit
    """
    Atom = Wire
    Box = None
    """ No generator of one colour is named, so there is no canonical
    instance of a law, see :meth:`~discopy.testable.Axiom.canonical`. """

    @classmethod
    def generator_strategy(cls, *, dom=None, cod=None):
        """ Generate a bit or a qubit, see :class:`hypergraph.Ty`. """
        # pylint: disable=unused-argument  # a circuit type has one colour
        from hypothesis import strategies as st

        return st.sampled_from([Digit(2), Qudit(2)]).map(cls)


@category
class Circuit(tensor.Diagram[complex]):
    """
    A circuit is a tensor diagram with bits and qubits as ``dom`` and ``cod``.

    Parameters:
        inside (tuple[Layer, ...]) : The layers inside the circuit diagram.
        dom (quantum.circuit.Ty) : The domain of the circuit diagram.
        cod (quantum.circuit.Ty) : The codomain of the circuit diagram.
    """
    Swap: ClassVar[type["Swap"]]
    Sum: ClassVar[type["Sum"]]
    Permutation: ClassVar[type["Permutation"]]
    ob = Ty

    @classmethod
    def discard(cls, x: Ty) -> Circuit:
        """
        The trace of a type: its qubits traced out and its bits
        marginalised, one :class:`~discopy.quantum.gates.Discard` per wire.
        It is not the Z spider with one leg in and none out, which
        post-selects and is ``spiders(1, 0, x)``.

        Parameters:
            x : The type to discard.

        >>> assert Circuit.discard(qubit).eval(mixed=True)\\
        ...     != Circuit.spiders(1, 0, qubit).eval(mixed=True)
        >>> from discopy.quantum.gates import H, Ket
        >>> assert (Ket(0) >> H >> Circuit.discard(qubit)).eval(mixed=True)\\
        ...     .array.round() == 1
        """
        # pylint: disable-next=import-outside-toplevel  # it imports this
        from discopy.quantum.gates import Discard
        return cls.id().tensor(*map(Discard, (
            x[i:i + 1] for i in range(len(x)))))

    @classmethod
    def noise(cls, x: Ty) -> Circuit:
        """
        The dagger of :meth:`discard`: the maximally mixed state on qubits
        and the uniform distribution on bits, without normalisation, one
        :class:`~discopy.quantum.gates.MixedState` per wire. It is not the Z
        spider with no leg in and one out, which is ``spiders(0, 1, x)``.

        Parameters:
            x : The type of the noise.

        >>> assert Circuit.noise(qubit) == Circuit.discard(qubit).dagger()
        """
        # pylint: disable-next=import-outside-toplevel  # it imports this
        from discopy.quantum.gates import MixedState
        return cls.id().tensor(*map(MixedState, (
            x[i:i + 1] for i in range(len(x)))))

    @classmethod
    def copy(cls, x: Ty, n: int = 2) -> Circuit:
        """
        The spider with one leg in and ``n`` out, :meth:`discard` for no
        copy at all. It copies the computational basis, so that discarding a
        copy of a qubit decoheres the one that is left.

        Parameters:
            x : The type to copy.
            n : The number of copies.

        >>> assert Circuit.copy(qubit, 0) == Circuit.discard(qubit)
        >>> assert Circuit.copy(qubit) == Circuit.spiders(
        ...     1, 2, qubit)
        """
        return super().copy(x, n) if n else cls.discard(x)

    @classmethod
    def merge(cls, x: Ty, n: int = 2) -> Circuit:
        """
        The spider with ``n`` legs in and one out, :meth:`noise` for no leg
        in.

        Parameters:
            x : The type to merge.
            n : The number of legs in.

        >>> assert Circuit.merge(qubit, 0) == Circuit.noise(qubit)
        >>> assert Circuit.merge(qubit) == Circuit.spiders(
        ...     2, 1, qubit)
        """
        return super().merge(x, n) if n else cls.noise(x)

    copy_counitality = tensor.Diagram.copy_counitality.failing(
        "Copying a qubit then discarding a copy decoheres it.")
    merge_unitality = tensor.Diagram.merge_unitality.failing(
        "Merging a qubit with noise decoheres it.")

    @classmethod
    def strategy(cls, **params):
        """
        Derive circuits from gates and free boxes with an array, see
        :meth:`Box.strategy`, by the rules of the category alone, see
        :meth:`~discopy.cat.Arrow.search`, its spiders, cups and caps
        among them.

        Parameters are those of :meth:`~discopy.cat.Arrow.search`.

        >>> from hypothesis import find
        >>> circuit = find(Circuit.strategy(dom=qubit, cod=bit),
        ...                lambda circuit: len(circuit) > 1)
        >>> assert (circuit.dom, circuit.cod) == (qubit, bit)
        """
        return cls.search(**params)

    @classmethod
    def environment(cls) -> dict:
        """
        The namespace of :class:`~discopy.testable.Serialisable` with the
        public names of :mod:`~discopy.quantum.gates` on top, so that the
        string of a circuit, which names its gates, reads back.

        >>> from discopy.quantum.gates import CCX, H
        >>> circuit = CCX >> H @ qubit ** 2
        >>> assert eval(str(circuit), Circuit.environment()) == circuit
        """
        # pylint: disable-next=import-outside-toplevel  # it imports this
        from discopy.quantum import gates
        return super().environment() | {
            name: value for name, value in vars(gates).items()
            if not name.startswith("_")}

    @classmethod
    def id(cls, dom: int | Ty | None = None):
        """
        The identity circuit on a given domain.

        Parameters:
            dom : The domain (and codomain) of the identity,
                  or ``qubit ** dom`` if ``dom`` is an ``int``.
        """
        dom = qubit ** dom if isinstance(dom, int) else dom
        return tensor.Diagram.id.__func__(Circuit, dom)

    @property
    def is_mixed(self):
        """
        Whether the circuit is mixed, i.e. it contains both bits and qubits
        or it discards qubits.

        Mixed circuits can be evaluated only by a
        :class:`ChannelFunctor` not a :class:`~discopy.tensor.Functor`.
        """
        def both_kinds(ty):
            return len({x.is_quantum for x in ty.inside}) == 2

        both_bits_and_qubits = both_kinds(self.dom)\
            or any(both_kinds(layer.cod) for layer in self.inside)
        return both_bits_and_qubits or any(box.is_mixed for box in self.boxes)

    def init_and_discard(self):
        """ Returns a circuit with empty domain and only bits as codomain. """
        from discopy.quantum.gates import Digits, Ket, Discard
        circuit = self
        if circuit.dom:
            init = Id().tensor(*(
                (Ket(0) if x.is_quantum else Digits(0, dim=x.dim))
                .delay(x.time_step) for x in circuit.dom.inside))
            circuit = init >> circuit
        if circuit.cod != bit ** len(circuit.cod):
            discards = Id().tensor(*(
                Discard().delay(x.time_step) if x.is_quantum
                else Id(Ty(x)) for x in circuit.cod.inside))
            circuit = circuit >> discards
        return circuit

    def eval(self, *others, backend=None, mixed=False,
             contractor=None, **params):
        """
        Evaluate a circuit on a backend, or simulate it with numpy.

        Parameters
        ----------
        others : :class:`~discopy.quantum.circuit.Circuit`
            Other circuits to process in batch.
        backend : pytket.Backend, optional
            Backend on which to run the circuit, if none then we apply
            :class:`~discopy.tensor.Functor` or :class:`ChannelFunctor`
            instead.
        mixed : bool, optional
            Whether to apply :class:`~discopy.tensor.Functor`
            or :class:`ChannelFunctor`.
        contractor : :class:`~discopy.matrix.Backend` or callable, optional
            The backend whose ``einsum`` contracts the network, e.g.
            :class:`~discopy.matrix.NumPy` or a
            :class:`~discopy.matrix.Contractor` such as
            :class:`~discopy.matrix.Quimb`, see
            :meth:`~discopy.tensor.Functor.contract`, or a
            :class:`tensornetwork` contractor. A mixed circuit without a
            tensornetwork contractor composes its channels layer by layer,
            with no network for a backend to contract.
        params : kwargs, optional
            Get passed to Circuit.get_counts.

        Returns
        -------
        tensor : Tensor[float]
            If :code:`backend is not None`.
        tensor : Tensor[complex]
            If :code:`mixed=False`.
        channel : :class:`Channel`
            Otherwise.

        Examples
        --------
        We can evaluate a pure circuit (i.e. with :code:`not circuit.is_mixed`)
        as a unitary :class:`~discopy.tensor.Tensor` or as a :class:`Channel`:

        >>> from discopy.quantum import *

        >>> H.eval().round(2)  # doctest: +ELLIPSIS
        Tensor[complex]([0.71+0.j, ..., -0.71+0.j], dom=Dim(2), cod=Dim(2))
        >>> H.eval(mixed=True).round(1)  # doctest: +ELLIPSIS
        Channel([0.5+0.j, ..., 0.5+0.j], dom=Q(Dim(2)), cod=Q(Dim(2)))

        We can evaluate a mixed circuit as a :class:`Channel`:

        >>> from discopy.quantum import Channel
        >>> assert Measure().eval()\\
        ...     == Channel([1, 0, 0, 0, 0, 0, 0, 1], Q(Dim(2)), C(Dim(2)))
        >>> circuit = Bits(1, 0) @ Ket(0) >> Discard(bit ** 2 @ qubit)
        >>> assert circuit.eval() == Channel([1], CQ(), CQ())

        We can execute any circuit on a `pytket.Backend` and get a
        :class:`~discopy.tensor.Tensor` of real-valued probabilities.

        >>> circuit = Ket(0, 0) >> sqrt(2) @ H @ X >> CX >> Measure() @ Bra(0)
        >>> from discopy.quantum.tk import mockBackend  # doctest: +EXTRA
        >>> backend = mockBackend({(0, 1): 512, (1, 0): 512})
        >>> assert circuit.eval(backend=backend, n_shots=2**10).round()\\
        ...     == Tensor[float](dom=Dim(1), cod=Dim(2), array=[0., 1.])

        Note
        ----
        Any extra parameter is passed to :meth:`Circuit.get_counts`.
        For instance, to evaluate a unitary circuit (i.e. with no measurements)
        on a ``pytket.Backend`` one should set ``measure_all=True``.
        """
        from discopy.quantum import channel
        if others and backend is None:
            return [circuit.eval(mixed=mixed, contractor=contractor, **params)
                    for circuit in (self, ) + others]
        if contractor is not None\
                and not isinstance(contractor, tensor.Backend):
            array = contractor(*self.to_tn(mixed=mixed)).tensor
            if self.is_mixed or mixed:
                f = channel.Functor({}, {}, dom=Circuit)
                return channel.Channel(array, f(self.dom), f(self.cod))
            f = tensor.Functor(
                lambda x: x.inside[0].dim, {},
                dtype=complex, dom=Circuit)
            return Tensor[complex](array, f(self.dom), f(self.cod))
        if backend is None:
            if mixed or self.is_mixed:
                return channel.Functor(
                    {}, {}, dom=Circuit, dtype=complex,
                    contractor=contractor)(self)
            return tensor.Functor(
                lambda x: x.inside[0].dim,
                lambda f: f.array,
                dom=Circuit,
                dtype=complex,
                contractor=contractor)(self)
        circuits = (self, ) + others
        if params.pop("measure_all", False):
            from discopy.quantum.gates import Measure
            circuits = tuple(circuit >> Id().tensor(*(
                Measure() if x == qubit else Id(x) for x in circuit.cod))
                for circuit in circuits)
        circuits = [circuit.to_tk() for circuit in circuits]
        results, counts = [], circuits[0].get_counts(
            *circuits[1:], backend=backend, **params)
        for i, circuit in enumerate(circuits):
            n_bits = len(circuit.post_processing.dom)
            with tensor.backend("numpy") as np:
                array = np.zeros(n_bits * (2, ), dtype=float)
            for bitstring, count in counts[i].items():
                array[bitstring] = count
            result = Tensor[float](array, Dim(1), Dim(*(n_bits * (2, ))))
            if circuit.post_processing:
                post_processing = circuit.post_processing.eval(mixed=True)
                result = result >> post_processing.to_tensor().cast(float)
            results.append(result)
        return results if len(results) > 1 else results[0]

    def get_counts(self, *others, backend=None, **params):
        """
        Get counts from a backend, or simulate them with numpy.

        Parameters
        ----------
        others : :class:`~discopy.quantum.circuit.Circuit`
            Other circuits to process in batch.
        backend : pytket.Backend, optional
            Backend on which to run the circuit, if none then `numpy`.
        n_shots : int, optional
            Number of shots, default is :code:`2**10`.
        measure_all : bool, optional
            Whether to measure all qubits, default is :code:`False`.
        normalize : bool, optional
            Whether to normalize the counts, default is :code:`True`.
        post_select : bool, optional
            Whether to perform post-selection, default is :code:`True`.
        scale : bool, optional
            Whether to scale the output, default is :code:`True`.
        seed : int, optional
            Seed to feed the backend, default is :code:`None`.
        compilation : callable, optional
            Compilation function to apply before getting counts.

        Returns
        -------
        counts : dict
            From bitstrings to counts.

        Examples
        --------
        >>> from discopy.quantum import *
        >>> circuit = H @ X >> CX >> Measure(2)
        >>> from discopy.quantum.tk import mockBackend  # doctest: +EXTRA
        >>> backend = mockBackend({(0, 1): 512, (1, 0): 512})
        >>> circuit.get_counts(backend=backend, n_shots=2**10)
        {(0, 1): 0.5, (1, 0): 0.5}
        """
        if backend is None:
            if others:
                return [circuit.get_counts(**params)
                        for circuit in (self, ) + others]
            result, counts = self.init_and_discard().eval(mixed=True), dict()
            for i in range(2 ** len(result.cod.classical)):
                bits = index2bitstring(i, len(result.cod.classical))
                if result.array[bits]:
                    counts[bits] = result.array[bits].real
            return counts
        if params.pop("measure_all", False):
            from discopy.quantum.gates import Measure
            return Circuit.get_counts(*(circuit >> Id().tensor(*(
                Measure() if x == qubit else Id(x) for x in circuit.cod))
                for circuit in (self, ) + others), backend=backend, **params)
        counts = self.to_tk().get_counts(
            *(other.to_tk() for other in others), backend=backend, **params)
        return counts if len(counts) > 1 else counts[0]

    def measure(self, mixed=False):
        """
        Measure a circuit on the computational basis using :code:`numpy`.

        Parameters
        ----------
        mixed : Whether to apply a :class:`tensor.Functor`
                or a :class:`channel.Functor`, which a mixed circuit
                or one with bits always does.

        Returns
        -------
        array : numpy.ndarray

        Example
        -------
        >>> from discopy.quantum import Copy, H, Ket
        >>> assert (Ket(0) >> H).measure().round(2).tolist() == [.5, .5]
        >>> assert Copy().measure().tolist() == [[1, 0], [0, 0]]
        """
        from discopy.quantum import gates
        if mixed or self.is_mixed or any(
                not x.is_quantum for x in (self.dom @ self.cod).inside):
            circuit = self >> Id().tensor(*(
                gates.Measure().delay(x.time_step) if x.is_quantum
                else Id(Ty(x)) for x in self.cod.inside))
            return circuit.init_and_discard().eval(mixed=True).array.real
        state = (Id().tensor(*(
            gates.Ket(0).delay(x.time_step) for x in self.dom.inside))
            >> self).eval()
        with backend() as np:
            return np.absolute(state.array) ** 2

    def to_tn(self, mixed=False):
        """
        Send a diagram to a mixed :code:`tensornetwork`.

        Parameters
        ----------
        mixed : bool, default: False
            Whether to perform mixed (also known as density matrix) evaluation
            of the circuit.

        Returns
        -------
        nodes : :class:`tensornetwork.Node`
            Nodes of the network.

        output_edge_order : list of :class:`tensornetwork.Edge`
            Output edges of the network.

        A mixed circuit with more than one box in a layer is split into
        staircases first, see :meth:`to_staircases`.
        """
        if not mixed and not self.is_mixed:
            return super().to_tn(dtype=complex)
        structural = (hypergraph.Spider, hypergraph.Cup, hypergraph.Cap)
        if any(isinstance(box, structural) for box in self.boxes):
            return self.to_gates().to_tn(mixed=mixed)
        if any(len(layer.boxes) > 1 for layer in self.inside):
            return self.to_staircases().to_tn(mixed=mixed)

        import tensornetwork as tn
        from discopy.quantum.gates import (
            Copy, Match, Discard, Measure, Encode, SWAP)
        for box in self.boxes + [self]:
            if set(box.dom @ box.cod) - set(bit @ qubit):
                raise ValueError(
                    "Only circuits with qubits and bits are supported.")

        # try to decompose some gates
        diag = Id(self.dom)
        last_i = 0
        for i, (box, offset) in enumerate(zip(self.boxes, self.offsets)):
            if hasattr(box, "_decompose"):
                decomp = box._decompose()  # ty: ignore[call-non-callable]
                diag >>= self[last_i:i]
                dom = self.inside[i].dom
                left, right = dom[:offset], dom[offset + len(box.dom):]
                diag >>= Id(left) @ decomp @ Id(right)
                last_i = i + 1
        diag >>= self[last_i:]
        self = diag

        c_nodes = [tn.CopyNode(
            2, 2, f"c_input_{i}",
            dtype=complex)  # ty: ignore[invalid-argument-type]
            for i in range(self.dom.count(bit))]
        q_nodes1 = [tn.CopyNode(
            2, 2, f"q1_input_{i}",
            dtype=complex)  # ty: ignore[invalid-argument-type]
            for i in range(self.dom.count(qubit))]
        q_nodes2 = [tn.CopyNode(
            2, 2, f"q2_input_{i}",
            dtype=complex)  # ty: ignore[invalid-argument-type]
            for i in range(self.dom.count(qubit))]

        inputs = [n[0] for n in c_nodes + q_nodes1 + q_nodes2[::-1]]
        c_scan = [n[1] for n in c_nodes]
        q_scan1 = [n[1] for n in q_nodes1]
        q_scan2 = [n[1] for n in q_nodes2]
        nodes: list[tn.AbstractNode] = [*c_nodes, *q_nodes1, *q_nodes2]
        for layer in self.inside:
            (box, offset), = layer.boxes_and_offsets
            left, right = layer.dom[:offset], layer.dom[offset + len(box.dom):]
            c_offset = left.count(bit)
            q_offset = left.count(qubit)
            if box == Circuit.swap(bit, bit):
                off = left.count(bit)
                c_scan[off], c_scan[off + 1] = c_scan[off + 1], c_scan[off]
            elif box == SWAP:
                off = left.count(qubit)
                for scan in (q_scan1, q_scan2):
                    scan[off], scan[off + 1] = scan[off + 1], scan[off]
            elif isinstance(box, Permutation):
                scan, c_index, q_index = [], 0, 0
                for typ in left @ box.dom @ right:
                    if typ == bit:
                        scan.append((c_scan[c_index], ))
                        c_index += 1
                    else:
                        scan.append((q_scan1[q_index], q_scan2[q_index]))
                        q_index += 1
                start = len(left)
                segment = scan[start:start + len(box.dom)]
                scan[start:start + len(box.dom)] = [
                    segment[i] for i in box.perm]
                cod = left @ box.cod @ right
                c_scan = [edges[0] for typ, edges in zip(cod, scan)
                          if typ == bit]
                q_scan1 = [edges[0] for typ, edges in zip(cod, scan)
                           if typ == qubit]
                q_scan2 = [edges[1] for typ, edges in zip(cod, scan)
                           if typ == qubit]
            elif isinstance(box, Discard) and box.dom == bit:
                node = tn.CopyNode(
                    1, 2, "c_discard",
                    dtype=complex)  # ty: ignore[invalid-argument-type]
                tn.connect(c_scan[c_offset], node[0])
                del c_scan[c_offset]
                nodes.append(node)
            elif isinstance(box, Discard):
                assert box.n_qubits == 1
                tn.connect(q_scan1[q_offset], q_scan2[q_offset])
                del q_scan1[q_offset]
                del q_scan2[q_offset]
            elif box.is_mixed or box.is_classical:
                c_dom = box.dom.count(bit)
                q_dom = box.dom.count(qubit)
                c_cod = box.cod.count(bit)
                q_cod = box.cod.count(qubit)
                if isinstance(box, (Copy, Match))\
                        or isinstance(box, Measure) and not box.override_bits\
                        or isinstance(box, Encode) and not box.reset_bits:
                    assert len(box.dom) == 1 or len(box.cod) == 1
                    rank = c_dom + 2 * q_dom + c_cod + 2 * q_cod
                    node = tn.CopyNode(
                        rank, 2, "cq_" + str(box),
                        dtype=complex)  # ty: ignore[invalid-argument-type]
                else:
                    array = box.eval(mixed=True).array
                    node = tn.Node(array + 0j, "cq_" + str(box))
                for i in range(c_dom):
                    tn.connect(c_scan[c_offset + i], node[i])
                for i in range(q_dom):
                    tn.connect(q_scan1[q_offset + i], node[c_dom + i])
                    tn.connect(
                        q_scan2[q_offset + i], node[c_dom + 2 * q_dom - 1 - i])
                cq_dom = c_dom + 2 * q_dom
                c_edges = node[cq_dom:cq_dom + c_cod]
                q_edges1 = node[cq_dom + c_cod:cq_dom + c_cod + q_cod]
                q_edges2 = node[cq_dom + c_cod + q_cod:][::-1]
                c_scan[c_offset:c_offset + c_dom] = c_edges
                q_scan1[q_offset:q_offset + q_dom] = q_edges1
                q_scan2[q_offset:q_offset + q_dom] = q_edges2
                nodes.append(node)
            else:
                q_offset = left.count(qubit)
                utensor = box.eval().array
                node1 = tn.Node(utensor + 0j, "q1_" + str(box))
                with backend() as np:
                    node2 = tn.Node(np.conj(utensor) + 0j, "q2_" + str(box))

                for i in range(len(box.dom)):
                    tn.connect(q_scan1[q_offset + i], node1[i])
                    tn.connect(q_scan2[q_offset + i], node2[i])

                edges1 = node1[len(box.dom):]
                edges2 = node2[len(box.dom):]
                q_scan1[q_offset:q_offset + len(box.dom)] = edges1
                q_scan2[q_offset:q_offset + len(box.dom)] = edges2
                nodes.extend([node1, node2])
        outputs = c_scan + q_scan1 + q_scan2[::-1]
        return nodes, inputs + outputs

    def to_tk(self):
        """
        Export to t|ket>.

        Returns
        -------
        tk_circuit : pytket.Circuit
            A :class:`pytket.Circuit`.

        Note
        ----
        * No measurements are performed.
        * Logical swaps, i.e. :meth:`Circuit.swap`, are compiled away by
          applying the gates to other qubits; the physical :data:`SWAP`
          gate is emitted as :code:`OpType.SWAP`.
        * If the circuit contains scalars or a :class:`Bra`,
          then :code:`tk_circuit` will hold attributes
          :code:`post_selection` and :code:`scalar`.

        Examples
        --------
        >>> from discopy.quantum import *

        >>> bell_test = H @ qubit >> CX >> Measure() @ Measure()
        >>> bell_test.to_tk()  # doctest: +EXTRA
        tk.Circuit(2, 2).H(0).CX(0, 1).Measure(0, 0).Measure(1, 1)

        >>> circuit0 = sqrt(2) @ H @ Rx(0.5) >> CX >> Measure() @ Discard()
        >>> circuit0.to_tk()
        tk.Circuit(2, 1).H(0).Rx(1.0, 1).CX(0, 1).Measure(0, 0).scale(2)

        >>> circuit1 = Ket(1, 0) >> CX >> qubit @ Ket(0) @ qubit
        >>> circuit1.to_tk()
        tk.Circuit(3).X(0).CX(0, 2)

        A logical swap is plumbing: it is compiled away by applying the gate
        to non-adjacent qubits instead.

        >>> logical = Circuit.swap(qubit, qubit)
        >>> circuit2 = X @ qubit ** 2\\
        ...     >> qubit @ logical >> CX @ qubit >> qubit @ logical
        >>> circuit2.to_tk()
        tk.Circuit(3).X(0).CX(0, 2)

        The ``SWAP`` gate is physical, so it is emitted as it is written.

        >>> circuit2 = X @ qubit ** 2\\
        ...     >> qubit @ SWAP >> CX @ qubit >> qubit @ SWAP
        >>> circuit2.to_tk()
        tk.Circuit(3).X(0).SWAP(1, 2).CX(0, 1).SWAP(1, 2)

        >>> circuit3 = Ket(0, 0)\\
        ...     >> H @ qubit\\
        ...     >> qubit @ X\\
        ...     >> CX\\
        ...     >> qubit @ Bra(0)
        >>> print(repr(circuit3.to_tk()))
        tk.Circuit(2, 1).H(0).X(1).CX(0, 1).Measure(1, 0).post_select({0: 0})
        """
        from discopy.quantum.tk import to_tk
        return to_tk(self)

    def to_pennylane(self, probabilities=False, backend_config=None,
                     diff_method="best"):
        """
        Export DisCoPy circuit to PennylaneCircuit.

        Parameters
        ----------
        probabilties : bool, default: False
            If True, the PennylaneCircuit will return the normalized
            probabilties of measuring the computational basis states
            when run. If False, it returns the unnormalized quantum
            states in the computational basis.
        backend_config : dict, default: None
            A dictionary of PennyLane backend configration options,
            including the provider (e.g. IBM or Honeywell), the device,
            the number of shots, etc. See the `PennyLane plugin
            documentation <https://pennylane.ai/plugins/>`_
            for more details.
        diff_method : str, default: "best"
            The differentiation method to use to obtain gradients for the
            PennyLane circuit. Some gradient methods are only compatible
            with simulated circuits. See the `PennyLane documentation
            <https://docs.pennylane.ai/en/stable/introduction/interfaces.html>`_
            for more details.

        Returns
        -------
        :class:`~discopy.quantum.pennylane.PennyLaneCircuit`
        """
        from discopy.quantum.pennylane import to_pennylane
        return to_pennylane(self, probabilities=probabilities,
                            backend_config=backend_config,
                            diff_method=diff_method)

    @staticmethod
    def from_tk(*tk_circuits):
        """
        Translate a :class:`pytket.Circuit` into a :class:`Circuit`, or
        a list of :class:`pytket` circuits into a :class:`Sum`.

        Parameters
        ----------
        tk_circuits : pytket.Circuit
            potentially with :code:`scalar` and
            :code:`post_selection` attributes.

        Returns
        -------
        circuit : :class:`Circuit`
            Such that :code:`Circuit.from_tk(circuit.to_tk()) == circuit`.

        Note
        ----
        * :meth:`Circuit.init_and_discard` is applied beforehand.
        * Logical swaps, i.e. plumbing, are introduced when applying gates to
          non-adjacent qubits.

        Examples
        --------
        >>> from discopy.quantum import *
        >>> import pytket as tk  # doctest: +EXTRA

        >>> c = Rz(0.5) @ qubit >> qubit @ Rx(0.25) >> CX
        >>> assert Circuit.from_tk(c.to_tk()) == c.init_and_discard()

        >>> tk_GHZ = tk.Circuit(3).H(1).CX(1, 2).CX(1, 0)
        >>> pprint = lambda c: print(str(c).replace(" >>", "\\n  >>"))
        >>> pprint(Circuit.from_tk(tk_GHZ))
        Ket(0)
          >> qubit @ Ket(0)
          >> qubit @ qubit @ Ket(0)
          >> qubit @ H @ qubit
          >> qubit @ CX
          >> Permutation(qubit @ qubit @ qubit, [1, 0, 2])
          >> CX @ qubit
          >> Permutation(qubit @ qubit @ qubit, [1, 0, 2])
          >> Discard(qubit) @ qubit @ qubit
          >> Discard(qubit) @ qubit
          >> Discard(qubit)

        The swaps introduced here are logical, i.e. plumbing rather than
        ``SWAP`` gates: they only record that the gate applies to qubits
        that are not adjacent in the diagram.

        >>> circuit = Ket(1, 0) >> CX >> qubit @ Ket(0) @ qubit
        >>> logical = Circuit.swap(qubit, qubit)
        >>> assert Circuit.from_tk(circuit.to_tk())[3:-3] == (
        ...     X @ qubit @ qubit
        ...     >> qubit @ logical
        ...     >> CX @ qubit
        ...     >> qubit @ logical)

        >>> bell_state = Circuit.caps(qubit, qubit)
        >>> bell_effect = bell_state[::-1]
        >>> circuit = bell_state @ qubit >> qubit @ bell_effect >> Bra(0)
        >>> pprint(Circuit.from_tk(circuit.to_tk())[3:])
        H @ qubit @ qubit
          >> CX @ qubit
          >> qubit @ CX
          >> qubit @ H @ qubit
          >> Bra(0) @ qubit @ qubit
          >> Bra(0) @ qubit
          >> Bra(0)
          >> scalar(4, is_mixed=True)
        """
        # pylint: disable=import-outside-toplevel
        from discopy.quantum.tk import from_tk
        if not tk_circuits:
            return Sum([], qubit ** 0, qubit ** 0)
        if len(tk_circuits) == 1:
            return from_tk(tk_circuits[0])
        return sum(Circuit.from_tk(c) for c in tk_circuits)

    def grad(self, var, **params):
        """
        Gradient with respect to :code:`var`.

        Parameters
        ----------
        var : sympy.Symbol
            Differentiated variable.

        Returns
        -------
        circuit : `discopy.quantum.circuit.Sum`

        Examples
        --------
        >>> from math import pi
        >>> from sympy.abc import phi  # doctest: +EXTRA
        >>> from discopy.quantum import *
        >>> circuit = Rz(phi / 2) @ Rz(phi + 1) >> CX
        >>> assert circuit.grad(phi, mixed=False)\\
        ...     == (scalar(pi/2) @ Rz(phi/2 + .5) @ Rz(phi + 1) >> CX)\\
        ...     + (Rz(phi / 2) @ scalar(pi) @ Rz(phi + 1.5) >> CX)
        """
        return super().grad(var, **params)

    def jacobian(self, variables, **params):
        """
        Jacobian with respect to :code:`variables`.

        Parameters
        ----------
        variables : List[sympy.Symbol]
            Differentiated variables.

        Returns
        -------
        circuit : `discopy.quantum.circuit.Sum`
            with :code:`circuit.dom == self.dom`
            and :code:`circuit.cod == Digit(len(variables)) @ self.cod`.

        Examples
        --------
        >>> from sympy.abc import x, y  # doctest: +EXTRA
        >>> from discopy.quantum.gates import Bits, Ket, Rx, Rz
        >>> circuit = Ket(0) >> Rx(x) >> Rz(y)
        >>> assert circuit.jacobian([x, y])\\
        ...     == (Bits(0) @ circuit.grad(x)) + (Bits(1) @ circuit.grad(y))
        >>> assert not circuit.jacobian([])
        >>> assert circuit.jacobian([x]) == circuit.grad(x)
        """
        if not variables:
            return Sum([], self.dom, self.cod)
        if len(variables) == 1:
            return self.grad(variables[0], **params)
        from discopy.quantum.gates import Digits
        return sum(Digits(i, dim=len(variables)) @ self.grad(x, **params)
                   for i, x in enumerate(variables))

    def draw(self, **params):
        """ We draw the labels of a circuit whenever it's mixed. """
        wire_labels = params.get("wire_labels") or self.is_mixed
        params = dict({"wire_labels": wire_labels}, **params)
        return super().draw(**params)

    @classmethod
    def permutation(cls, perm, doms=None):
        doms = qubit ** len(perm) if doms is None\
            else doms
        return super().permutation(perm, doms)

    def to_gates(self) -> Circuit:
        """
        The circuit with its spiders, cups and caps made of the gates they
        evaluate to, which a backend runs: on a bit :class:`Copy`,
        :class:`Match`, the discard of a bit and its dagger, on a qubit
        :class:`CX`, :class:`H` and the kets and bras of zero.

        The spiders of a circuit are structural: those of the computational
        basis, which both :class:`Digit` and :class:`Qudit` name, so that a
        circuit with a cup or a spider is equal as a circuit to the one its
        laws give, and to its gates only once evaluated.

        Example
        -------
        >>> from discopy.quantum.gates import (
        ...     Copy, Match, Discard, CX, H, Bra, sqrt)
        >>> assert Circuit.copy(bit).to_gates() == Copy()
        >>> assert Circuit.merge(bit).to_gates() == Match()
        >>> assert Circuit.spiders(1, 0, bit).to_gates() == Discard(bit)
        >>> assert Circuit.copy(bit.delay()).to_gates() == Copy(time_step=1)
        >>> assert Circuit.cups(qubit, qubit).to_gates()\\
        ...     == CX >> H @ sqrt(2) @ qubit >> Bra(0, 0)
        >>> assert Circuit.cups(bit, bit).to_gates() == Match() >> Discard(bit)
        >>> assert Circuit.copy(bit) != Copy()
        >>> assert Circuit.copy(bit).eval() == Copy().eval()
        """
        from discopy.quantum.gates import (
            CX, H, Bra, Ket, sqrt, Discard, Match)

        def spider(n_legs_in, n_legs_out, typ):
            if (n_legs_in, n_legs_out) not in [(0, 1), (2, 1)]:
                return spider(n_legs_out, n_legs_in, typ).dagger()
            if typ == bit:
                return Discard(bit).dagger() if n_legs_in == 0 else Match()
            if (n_legs_in, n_legs_out) == (0, 1):
                return sqrt(2) >> Ket(0) >> H
            return CX >> qubit @ Bra(0)

        def gates(box):
            typ = box.typ if isinstance(box, hypergraph.Spider)\
                else box.dom[:1] if isinstance(box, hypergraph.Cup)\
                else box.cod[:1]
            time_step = typ.inside[0].time_step
            if time_step:
                return gates(box.delay(-time_step)).delay(time_step)
            if typ not in (qubit, bit)\
                    or getattr(box, "phase", None) is not None:
                raise NotImplementedError(f"{box} has no gates.")
            if isinstance(box, hypergraph.Spider):
                return hypergraph.coherence(Circuit, spider)(
                    len(box.dom), len(box.cod), typ)
            cup = CX >> H @ sqrt(2) @ qubit >> Bra(0, 0) if typ == qubit\
                else Match() >> Discard(bit)
            return cup if isinstance(box, hypergraph.Cup) else cup.dagger()

        structural = (hypergraph.Spider, hypergraph.Cup, hypergraph.Cap)
        if not any(isinstance(box, structural) for box in self.boxes):
            return self
        result = self.id(self.dom)
        for layer in self.inside:
            result >>= self.id().tensor(*(
                gates(x) if isinstance(x, structural)
                else x if isinstance(x, Circuit) else self.id(x)
                for x in layer.boxes_or_types))
        return result

    def apply_controlled(self, gate: Circuit, *indices: int) -> Circuit:
        """
        Post-compose with a controlled ``gate`` at given ``indices``.

        Parameters:
            gates : The gate to control.
            indices : The indices on which to apply the gate.
        """
        from discopy.quantum.gates import Controlled
        if min(indices) < 0 or max(indices) >= len(self.cod):
            raise IndexError
        if len(set(indices)) != len(indices):
            raise ValueError
        head, offset = indices[-1], min(indices)
        for x in sorted(filter(lambda x: x < head, indices), reverse=True):
            gate, head = Controlled(gate, distance=head - x), x
        head = indices[-1]
        for x in sorted(filter(lambda x: x > head, indices)):
            gate, head = Controlled(gate, distance=head - x), x
        return self\
            >> self.cod[:offset] @ gate @ self.cod[offset + len(gate.dom):]


@Circuit.extend
class Box(tensor.Box[complex], Circuit):
    """
    A circuit box is a tensor box in a circuit diagram.

    Parameters:
        name : The name of the box.
        dom : The domain of the box.
        cod : The codomain of the box.
        data : The array inside the box.
        is_mixed : Whether the box is mixed.
    """
    serialised_attrs = tensor.Box.serialised_attrs + ("is_mixed", )
    eval = Circuit.eval

    def __init__(self, name: str, dom: Ty, cod: Ty,
                 data=None, is_mixed=True, **params):
        if not is_mixed and len(
                {x.is_quantum for x in (dom @ cod).inside}) == 2:
            raise ValueError(messages.BOX_IS_MIXED)
        self._is_mixed = is_mixed
        tensor.Box[complex].__init__(self, name, dom, cod, data, **params)

    _is_mixed: bool | None = None

    def __setstate__(self, state):
        if "_mixed" in state:
            state["_is_mixed"] = state.pop("_mixed")
        super().__setstate__(state)

    @property
    def array(self):
        """
        The array of a quantum box, one axis per wire. The data of a mixed
        box with qubits is that of its channel, two axes per qubit, which
        :meth:`~discopy.quantum.circuit.Circuit.eval` reads instead.
        """
        if self.data is not None:
            array = asarray(self.data, dtype=complex).reshape(tuple(
                obj.dim for obj in self.dom.inside + self.cod.inside))
            with backend() as np:
                # numpy's asarray may return a view of the data: copy it,
                # so that writing to the array leaves the box unchanged
                return array.copy() if np.__name__ == "numpy" else array

    # pylint: disable-next=unused-argument  # the signature every grad shares
    def grad(self, var, **params):
        if var not in self.free_symbols:
            return Sum((), self.dom, self.cod)
        raise NotImplementedError

    @property
    def is_mixed(self):
        """
        Whether the box is mixed: as it was built, or for a box built from
        its arguments by a factory, e.g. a wait, whether its boundary has
        both bits and qubits or one of its arguments is mixed.

        >>> assert not Circuit.Wait(qubit).is_mixed
        >>> assert Circuit.Wait(qubit @ bit).is_mixed
        """
        if self._is_mixed is not None:
            return self._is_mixed
        return len({x.is_quantum for x in (self.dom @ self.cod).inside}) == 2\
            or any(arg.is_mixed for arg in self.args)

    def setoid(self):
        """
        That of a tensor box, and whether it is mixed: the same array is
        another channel. A box with args is mixed when its args are, so its
        args are compared instead.

        >>> f = Box("f", qubit, qubit, data=[1, 0, 0, 1j], is_mixed=False)
        >>> assert f != Box("f", qubit, qubit, data=f.data, is_mixed=True)
        """
        return super().setoid() + (
            (self.args, ) if self.args else (self.is_mixed, ))

    @property
    def is_classical(self):
        """
        Whether the box is pure with only digits on its boundary, which it
        needs at least one of: a pure box with no wires is a pure scalar.
        """
        return not self.is_mixed and bool(self.dom @ self.cod) and all(
            not x.is_quantum for x in (self.dom @ self.cod).inside)

    def dagger(self):
        """
        The dagger of a box, pure when the box is, as its rotation and its
        delay are.

        >>> f = Box("f", bit, bit, data=[1, 2, 3, 4], is_mixed=False)
        >>> assert not f.dagger().is_mixed and not f.rotate().is_mixed
        >>> assert f.dagger().eval() == f.eval().dagger()
        """
        return self if self.is_dagger is None else super().dagger()

    def rotate(self, left=False):
        return self if self.z is None else super().rotate(left)

    @classmethod
    # pylint: disable-next=arguments-differ  # a terminal strategy
    def strategy(cls, *, types=None, dom=None, cod=None, max_size=16):
        """
        Generate the boxes of a circuit: one of the gates of
        :mod:`~discopy.quantum.gates` that has the boundary asked for, or a
        free box named by an identifier with an array of zeros and ones,
        unless it has more than ``max_size`` entries, mixed when its
        boundary has both bits and qubits. A mixed box has the data of its
        channel, two axes per qubit, see
        :meth:`~discopy.quantum.channel.Channel.shape`.

        Parameters:
            types : The strategy to draw a boundary from, that of
                :class:`Ty` if ``None``.
            dom : The domain, drawn if ``None``.
            cod : The codomain, drawn if ``None``.
            max_size : The most entries a box has an array of.

        Example
        -------
        >>> from hypothesis import find
        >>> from discopy.quantum.gates import QuantumGate
        >>> gate = find(Box.strategy(dom=qubit, cod=qubit),
        ...             lambda box: isinstance(box, QuantumGate))
        >>> assert gate.dom == gate.cod == qubit
        """
        from hypothesis import strategies as st

        # pylint: disable-next=import-outside-toplevel  # gates imports this
        from discopy.quantum.gates import SAMPLE

        types = Ty.strategy() if types is None else types
        gates = [gate for gate in SAMPLE
                 if dom in (None, gate.dom) and cod in (None, gate.cod)]

        @st.composite
        def boxes(draw):
            uuid = draw(st.uuids())
            x = dom if dom is not None else draw(types)
            y = cod if cod is not None else draw(types)
            is_mixed = len({obj.is_quantum for obj in (x @ y).inside}) == 2\
                or draw(st.booleans())
            size = product([obj.dim ** (2 if is_mixed and obj.is_quantum
                                        else 1) for obj in (x @ y).inside])
            data = None if size > max_size else draw(st.lists(
                st.integers(0, 1), min_size=size, max_size=size))
            return cls(f"f_{uuid.hex}", x, y, data, is_mixed=is_mixed)

        return st.one_of(st.sampled_from(gates), boxes()) if gates\
            else boxes()


@Circuit.extend
class Sum(  # ty: ignore[inconsistent-mro]
        tensor.Diagram.Sum[complex],  # ty: ignore[not-subscriptable]
        Box):
    """ Sums of circuits. """
    @property
    def is_mixed(self):
        return any(circuit.is_mixed for circuit in self.terms)

    def get_counts(self, backend=None, **params):
        if not self.terms:
            return {}
        if len(self.terms) == 1:
            return self.terms[0].get_counts(backend=backend, **params)
        counts = Circuit.get_counts(
            *self.terms,
            backend=backend, **params)
        result = {}
        for circuit_counts in counts:
            for bitstring, count in circuit_counts.items():
                result[bitstring] = result.get(bitstring, 0) + count
        return result

    def eval(self, backend=None, mixed=False, **params):
        mixed = mixed or any(t.is_mixed for t in self.terms)
        if not self.terms:
            return 0
        if len(self.terms) == 1:
            return self.terms[0].eval(backend=backend, mixed=mixed, **params)
        return sum(
            Circuit.eval(
                *self.terms,
                backend=backend, mixed=mixed, **params))

    def grad(self, var, **params):
        return sum(circuit.grad(var, **params) for circuit in self.terms)

    def to_tk(self):
        return [circuit.to_tk() for circuit in self.terms]


@Circuit.extend
class Elementwise(  # ty: ignore[inconsistent-mro]
        tensor.Elementwise[complex], Box):
    """
    A circuit elementwise box is a tensor one in a circuit, mixed when its
    boundary has both bits and qubits or its args are mixed. It
    differentiates as a circuit box does.

    >>> from discopy.quantum.gates import X, H, Measure
    >>> assert (X.bubble() >> X).eval() == X.bubble().eval() >> X.eval()
    >>> assert not X.bubble().is_mixed and (H >> Measure()).bubble().is_mixed
    >>> assert X.bubble(cod=bit).is_mixed
    """
    grad = Box.grad

    @property
    def is_mixed(self):
        boundary = self.dom @ self.cod
        return bool(boundary.count(bit) and boundary.count(qubit))\
            or any(arg.is_mixed for arg in self.args)


@Circuit.extend
class Spider(tensor.Spider[complex], Box):
    """
    A spider in a quantum circuit, classical when it is on a digit: a spider
    with no legs on a qubit is a pure scalar, whose channel is its square.

    >>> assert Circuit.spiders(0, 0, qubit).eval(mixed=True).array == 4
    >>> assert Circuit.spiders(0, 0, bit).eval(mixed=True).array == 2
    """
    @property
    def is_classical(self):
        """ Whether the spider is pure and its type has no qubit. """
        return not self.is_mixed and not any(
            x.is_quantum for x in self.typ.inside)


@Circuit.extend
class Permutation(tensor.Permutation[complex], Box):
    "A permutation in a quantum circuit."

    @property
    def is_mixed(self):
        return any(type(left.inside[0]) is not type(right.inside[0])
                   for left, right in zip(self.dom, self.cod))


@Circuit.extend
class Swap(Permutation, tensor.Diagram.Swap, Box):
    """
    The logical swap of two circuit wires, i.e. plumbing.

    This is the symmetry of the category, not the physical ``SWAP`` gate:
    a compiler is free to implement it by relabelling qubits rather than by
    applying a two-qubit unitary.
    """

    @property
    def array(self):
        left, = self.left.inside
        right, = self.right.inside
        return Tensor[complex].swap(Dim(left.dim), Dim(right.dim)).array


class Functor(hypergraph.Functor):
    """ :class:`Circuit`-valued functor. """
    dom = cod = Circuit

    def __init__(self, ob_map, ar_map, dom=None, cod=None):
        if isinstance(ob_map, Mapping):
            ob_map = {x: qubit ** y if isinstance(y, int) else y
                      for x, y in ob_map.items()}
        super().__init__(ob_map, ar_map, dom=dom, cod=cod)


def index2bitstring(i: int, length: int) -> tuple[int, ...]:
    """ Turns an index into a bitstring of a given length. """
    if i >= 2 ** length:
        raise ValueError("Index should be less than 2 ** length.")
    if not i and not length:
        return ()
    return tuple(i >> k & 1 for k in range(length - 1, -1, -1))


def bitstring2index(bitstring):
    """ Turns a bitstring into an index. """
    return sum(value * 2 ** i for i, value in enumerate(bitstring[::-1]))


bit, qubit = Ty(Digit(2)), Ty(Qudit(2))
Id = Circuit.id


__getattr__ = deprecated_alias(__name__, {"Ob": "Wire"})


Bubble = Elementwise.from_args


export(__name__)
