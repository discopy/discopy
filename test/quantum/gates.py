# -*- coding: utf-8 -*-
"""
Tests for :mod:`discopy.quantum.gates`.

Every box that narrows :code:`Box.__init__` needs a :code:`from_tree` of its
own, and where the tree does not hold what its constructor reads, a
:code:`to_tree` to put it there (discopy/discopy#780).
"""

from fractions import Fraction

import numpy
from pytest import importorskip, mark, raises

from discopy.quantum import bit, qubit
from discopy.quantum.circuit import Box, Circuit, Functor, Id
from discopy.quantum.gates import (
    CCX, CCZ, CRx, CRz, CU1, CX, CY, CZ, Bits, Bra, Controlled, Copy, Digits,
    Discard, Encode, H, Ket, Match, Measure, MixedScalar, MixedState,
    QuantumGate, Rx, Ry, Rz, S, SWAP, Scalar, Sqrt, T, U1, X, Y, Z)
from discopy.utils import from_tree


def test_gate_copy_and_discard_laws():
    assert Discard().is_cartesian and CX.is_affine
    assert Measure().is_cartesian and Encode().is_cartesian
    assert not H.is_deterministic
    assert not Encode(reset_bits=True).is_deterministic
    for gate in (CX, H, Ket(0), Rz(.3), CRz(.3), Measure(), Encode(),
                 Measure(destructive=False), Measure(override_bits=True),
                 Bra(0), MixedState(), Encode(constructive=False),
                 Encode(reset_bits=True)):
        discarded = (gate >> Discard(gate.cod)).eval(mixed=True)
        expected = Discard(gate.dom).eval(mixed=True)
        assert gate.is_affine == numpy.allclose(discarded.array, expected.array)


def test_Encode_types():
    assert Encode().dom == bit and Encode().cod == qubit
    for destructive in (True, False):
        for override_bits in (True, False):
            measure = Measure(
                destructive=destructive, override_bits=override_bits)
            assert measure.dagger().dom == measure.cod
            assert measure.dagger().cod == measure.dom
    assert (Measure(destructive=False) >> Encode(constructive=False)).cod\
        == qubit


def test_controlled_Paulis_are_exported():
    from discopy import quantum
    assert (quantum.CX, quantum.CY, quantum.CZ) == (CX, CY, CZ)


def test_Controlled_with_distance():
    assert Controlled(X, distance=-1).with_distance(1) == Controlled(X)
    assert CRz(0.25, distance=-1).with_distance(1) == CRz(0.25)
    for factory in (CRz, CRx, CU1):
        for distance in (-2, -1, 2, 3):
            assert factory(0.25, distance=distance).array is not None


def test_Sqrt():
    assert Sqrt(4).array == 2
    assert Sqrt(0).array == 0
    for data in (4, 2, -1, -2.5, 1j, 1 + 1j):
        assert numpy.isclose(
            (Sqrt(data) >> Sqrt(data).dagger()).eval().array, abs(data))
        assert Sqrt(data).dagger().dagger() == Sqrt(data)
    assert Sqrt(-1).dagger() != Sqrt(-1)
    assert numpy.isclose(Sqrt(-1).dagger().array, Sqrt(-1).array.conjugate())
    assert repr(Sqrt(-1).dagger()).endswith("[::-1]")
    root_two = Sqrt(2)
    assert root_two.dagger() is root_two
    with raises(ValueError):
        Sqrt(2, is_dagger=True)


def test_Sqrt_dagger_survives_substitution():
    phi = importorskip("sympy").Symbol("phi")
    assert Sqrt(phi).dagger().subs(phi, -1) == Sqrt(-1).dagger()
    assert Sqrt(phi).dagger().lambdify(phi)(-1) == Sqrt(-1).dagger()
    assert Sqrt(phi).dagger().subs(phi, 4) == Sqrt(4)


BOXES = [
    CCX, CCZ, CX, CY, CZ, H, S, SWAP, T, X, Y, Z,
    Rx(.25), Ry(.25), Rz(.25), U1(.25),
    CRx(.25), CRz(.25), CU1(.25), CRz(.25, distance=3),
    Controlled(X, distance=-2), Controlled(CX, distance=2),
    Scalar(.5), Scalar(.5, is_mixed=True), MixedScalar(.5), Sqrt(2),
    Sqrt(-1), Sqrt(-1).dagger(),
    Ket(1, 0), Bra(1, 0), Ket(0).dagger(), Copy(), Match(),
    Bits(1, 0), Bits(1, 0).dagger(), Digits(2, dim=4),
    Discard(), Discard(2), MixedState(), MixedState(2),
    Measure(), Measure(2, destructive=False), Measure(2, override_bits=True),
    Encode(), Encode(2, constructive=False), Encode(2, reset_bits=True),
]


@mark.parametrize("box", BOXES, ids=repr)
def test_to_from_tree(box):
    assert from_tree(box.to_tree()) == box


def test_to_from_tree_circuit():
    circuit = Ket(0, 0) >> CX >> Rz(.25) @ H >> Scalar(.5) @ Bra(0, 0)
    assert from_tree(circuit.to_tree()) == circuit


def test_Controlled_from_tree_reads_back_through_the_base():
    """
    A subclass such as :code:`CRz` takes the phase of the rotation it controls
    where :code:`Controlled` takes the gate itself, and the two are equal, so
    the tree of either reads back as a :code:`Controlled`.
    """
    assert CRz(.25) == Controlled(Rz(.25), distance=1)
    assert from_tree(CRz(.25).to_tree()) == CRz(.25)
    assert isinstance(from_tree(CRz(.25).to_tree()), Controlled)


@mark.parametrize("gate", [Rx, Ry, Rz, U1, CRx, CRz, CU1, Scalar])
def test_Parametrized_compares_its_phase_exactly(gate):
    """
    Phases that agree up to the rounding of :code:`str` give distinct gates,
    with distinct arrays, as a dictionary keyed on them tells, and their
    :code:`repr` reads each one back.
    """
    first, second = gate(.1231), gate(.1234)
    assert str(first) == str(second) and repr(first) != repr(second)
    assert all(eval(repr(g), Circuit.environment()) == g
               for g in (first, second))
    assert not numpy.allclose(first.eval().array, second.eval().array)
    assert first != second and first >> Id(first.cod) != second
    assert len({first, second}) == 2 and {first: 0}.get(second) is None
    assert first == gate(.1231) and hash(first) == hash(gate(.1231))


@mark.parametrize("gate", [
    Rz(Fraction(1, 3)), CRz(2 ** 53 + 1), Scalar(numpy.exp(1j * numpy.pi / 3)),
    MixedScalar(numpy.complex128(.5 + .5j)), Rx(numpy.float32(.1))])
def test_Parametrized_repr_reads_back_its_phase(gate):
    """
    The :code:`repr` of a gate prints the number its phase is, not the float
    nearest to it: a fraction, an integer past the precision of a float, the
    imaginary part of a numpy complex, each reads back to an equal gate, and
    a numpy scalar prints as the Python number it holds.
    """
    environment = dict(Circuit.environment(), Fraction=Fraction)
    copy = eval(repr(gate), environment)
    assert copy == gate and hash(copy) == hash(gate)


def test_Parametrized_repr_reads_back_a_sympy_float():
    """
    A substitution that goes through :code:`sympy.subs`, for a key that is
    not a symbol or a value that is a sympy number, leaves a sympy float,
    which prints as the float it equals, not as sympy's fifteen digits.
    """
    sympy = importorskip("sympy")
    theta, phi = sympy.IndexedBase("theta"), sympy.Symbol("phi")
    x = 0.6369616873214543
    for gate in (Rx(theta[0]).subs(theta[0], x), CRz(phi).subs(
            phi, sympy.Float(x)), Scalar(phi).subs(phi, sympy.Float(1 / 3))):
        assert isinstance(gate.data, sympy.Float)
        copy = eval(repr(gate), Circuit.environment())
        assert copy == gate and hash(copy) == hash(gate)


def test_Parametrized_repr_prints_a_traced_phase():
    """
    A phase that cannot be read as a number, such as a jax tracer under
    :code:`jax.grad`, prints as itself rather than raising.
    """
    jax = importorskip("jax")
    reprs = []
    jax.grad(lambda x: (reprs.append(repr(Rz(x))), x * 2.)[1])(.5)
    assert reprs[0].startswith("quantum.gates.Rz(") and "Tracer" in reprs[0]


def test_Rotation_is_given_by_its_class():
    """
    A circuit box with the name, boundary and phase of a rotation is another
    generator: a functor that maps the box does not map the rotation with
    it, but sends the rotation, missing from it, to that namesake box, see
    :meth:`cat.Functor.default`. A mixed scalar is the mixed
    :class:`Scalar` it abbreviates.
    """
    box = Box("Rz", qubit, qubit, data=.5)
    assert box != Rz(.5) and len({box, Rz(.5)}) == 2
    assert Functor({qubit: qubit}, {box: X})(Rz(.5)) == box
    assert MixedScalar(.5) == Scalar(.5, is_mixed=True)
    assert hash(MixedScalar(.5)) == hash(Scalar(.5, is_mixed=True))


def test_Controlled_rotation_hashes_as_the_gate_it_abbreviates():
    assert CRz(.1231) == Controlled(Rz(.1231)) != CRz(.1234)
    assert hash(CRz(.1231)) == hash(Controlled(Rz(.1231)))
    assert Controlled(Rz(.1231)) >> Id(qubit ** 2) == CRz(.1231)
    assert CRz(.5, distance=-1) != CRz(.5)


def test_Measure_Encode_trees_carry_their_flags():
    assert Measure(2, destructive=False).to_tree()["destructive"] is False
    assert Measure(2, override_bits=True).to_tree()["override_bits"] is True
    assert Encode(2, constructive=False).to_tree()["constructive"] is False
    assert Encode(2, reset_bits=True).to_tree()["reset_bits"] is True


def test_Scalar_tree_carries_is_mixed():
    assert Scalar(.5, is_mixed=True).to_tree()["is_mixed"] is True
    assert from_tree(Scalar(.5, is_mixed=True).to_tree()).is_mixed is True
    assert from_tree(Scalar(.5).to_tree()).is_mixed is False


def test_Scalar_takes_its_arguments_by_keyword():
    assert Scalar(.5, name="s") == Scalar(.5, "s")
    assert Scalar(data=.5, name="s", is_mixed=True, time_step=1)\
        == Scalar(.5, "s", True, 1)


def test_Scalar_grad_keeps_is_mixed():
    phi = importorskip("sympy").Symbol("phi")
    derivative = Scalar(2 * phi, is_mixed=True).grad(phi)
    assert derivative.is_mixed
    assert numpy.isclose(derivative.eval(mixed=True).array, 2)


def test_Controlled_array_reads_the_dagger_of_its_gate():
    for gate in (S, T, Y, Rx(.3), Controlled(T, distance=-1)):
        controlled = Controlled(gate)
        dim = 2 ** len(controlled.dom)
        array = controlled.eval().array.reshape(dim, dim)
        assert numpy.allclose(
            controlled.dagger().eval().array.reshape(dim, dim),
            array.conj().T)
        assert numpy.allclose(
            (controlled >> controlled.dagger()).eval().array.reshape(
                dim, dim), numpy.eye(dim))


def test_Controlled_rotation_commutes_with_evaluation():
    for gate in (CRz(.3), CRx(.3), CU1(.3, distance=-2), Controlled(S),
                 Controlled(Y, distance=2), Controlled(CRz(.4), distance=-1)):
        assert gate.l.eval().is_close(gate.eval().l)
        assert gate.r.eval().is_close(gate.eval().r)
        assert gate.l.r == gate == gate.r.l and gate.l == gate.r
    assert isinstance(CRz(.5).rotate(), Controlled)


def test_subs_and_lambdify_keep_distance_and_is_mixed():
    phi = importorskip("sympy").Symbol("phi")
    for gate, expected in [
            (CRz(phi, distance=2), CRz(.5, distance=2)),
            (CRx(phi, distance=-1).delay(), CRx(.5, distance=-1).delay()),
            (Scalar(2 * phi, is_mixed=True), Scalar(1, is_mixed=True)),
            (MixedScalar(2 * phi), MixedScalar(1)), (Sqrt(phi), Sqrt(.5))]:
        for result in (gate.subs(phi, .5), gate.lambdify(phi)(.5)):
            assert result == expected and result.is_mixed == gate.is_mixed
            assert getattr(result, "distance", None)\
                == getattr(gate, "distance", None)
    gradient = Rz(phi).grad(phi).lambdify(phi)(.3).eval(mixed=True).array
    step = 1e-6
    assert numpy.allclose(gradient, (
        Rz(.3 + step).eval(mixed=True).array
        - Rz(.3 - step).eval(mixed=True).array) / (2 * step), atol=1e-4)


def test_lambdify_evaluates_in_the_backend():
    sympy, torch = importorskip("sympy"), importorskip("torch")
    from discopy.tensor import backend
    phi = sympy.Symbol("phi")
    with backend("pytorch"):
        for gate in (Rx(sympy.sin(phi)), Scalar(sympy.exp(phi)),
                     MixedScalar(sympy.cos(phi)), Sqrt(sympy.exp(phi))):
            for kwargs in ({}, {"modules": "math"}):
                x = torch.tensor(.3, requires_grad=True)
                assert gate.lambdify(phi, **kwargs)(
                    x).eval().array.requires_grad
    circuit = Ket(0, 0) >> Rz(phi) @ qubit >> Controlled(Rx(sympy.sin(phi)))
    assert circuit.lambdify(phi, modules="sympy")(.25)\
        == circuit.lambdify(phi)(.25)


@mark.parametrize("mixed", [False, True])
@mark.parametrize("rotation", [Rx, Ry, Rz, U1])
def test_rotation_grad_is_the_finite_difference(rotation, mixed):
    phi = importorskip("sympy").Symbol("phi")
    gradient = rotation(2 * phi).grad(phi, mixed=mixed).lambdify(phi)(.3)
    step = 1e-6
    assert numpy.allclose(gradient.eval(mixed=mixed).array, (
        rotation(.6 + 2 * step).eval(mixed=mixed).array
        - rotation(.6 - 2 * step).eval(mixed=mixed).array) / (2 * step),
        atol=1e-4)


@mark.parametrize("mixed", [False, True])
def test_scalar_grad_is_the_finite_difference(mixed):
    phi = importorskip("sympy").Symbol("phi")
    step = 1e-6
    for gate in (Scalar(phi), Sqrt(phi), Sqrt(2 * phi + 1),
                 Sqrt(-phi - 1).dagger()):
        gradient = gate.grad(phi, mixed=mixed).subs(phi, .3)
        assert numpy.allclose(gradient.eval(mixed=mixed).array, (
            gate.subs(phi, .3 + step).eval(mixed=mixed).array
            - gate.subs(phi, .3 - step).eval(mixed=mixed).array) / (2 * step),
            atol=1e-4)


def test_QuantumGate_takes_what_a_circuit_box_takes():
    phi = importorskip("sympy").Symbol("phi")
    gate = QuantumGate("U", qubit, qubit, data=numpy.eye(2))
    assert numpy.allclose(gate.eval().array, numpy.eye(2))
    assert phi in QuantumGate("U", qubit, qubit, [phi, 0, 0, phi]).free_symbols


def test_QuantumGate_and_Controlled_keep_torch_grad():
    torch = importorskip("torch")
    from discopy.tensor import backend

    for factory in (CRz, CRx, CU1):
        phi = torch.tensor(0.3, requires_grad=True)
        gate = factory(phi)
        assert gate.data is phi
        with backend("pytorch"):
            assert not gate.is_deterministic
            zero = torch.tensor(0., requires_grad=True)
            assert factory(zero).is_deterministic
            out = (Ket(1, 0) >> gate).eval().array
            assert out.requires_grad
            gate.eval().array.real.sum().backward()
        assert phi.grad is not None and phi.grad.item() != 0

    eye = torch.eye(2, requires_grad=True)
    gate = QuantumGate("U", qubit, qubit, eye)
    with backend("pytorch"):
        assert gate.is_deterministic
        out = (Ket(0) >> gate).eval().array
        assert out.requires_grad
        out.real.sum().backward()
    assert numpy.allclose(eye.grad, [[1, 1], [0, 0]])

    alpha = torch.tensor(0.5, requires_grad=True)
    nested = QuantumGate("V", qubit, qubit, [[alpha, 0], [0, 1]])
    with backend("pytorch"):
        (Ket(0) >> nested >> Bra(0)).eval().array.real.backward()
    assert numpy.isclose(alpha.grad.item(), 1.0)


def test_Controlled_and_QuantumGate_jax_grad():
    jax = importorskip("jax")
    from discopy.tensor import backend

    with backend("jax"):
        for factory in (CRz, CRx, CU1):
            det = []
            grad = jax.grad(lambda x, f=factory, d=det: (
                d.append(f(x).is_deterministic),
                f(x).eval().array.real.sum())[1])(0.3)
            assert det == [False] and grad != 0
        grad_u = jax.grad(lambda x: (Ket(0) >> QuantumGate(
            "U", qubit, qubit, jax.numpy.eye(2) * x
        )).eval().array.real.sum())(0.5)
        assert numpy.isclose(grad_u, 1.0)


def test_Ket_Bra_Bits_read_booleans_as_bits():
    for bits in [(True, False), tuple(numpy.array([1, 0]) > 0)]:
        for state in (Ket, Bra, Bits):
            assert state(*bits) == state(1, 0)
            assert numpy.allclose(
                state(*bits).eval().array, state(1, 0).eval().array)
    for digits, dim in [((2.5, ), 4), ((2, ), 2)]:
        with raises(ValueError):
            Digits(*digits, dim=dim)


def test_MixedScalar_stays_mixed_scalar():
    phi = importorskip("sympy").Symbol("phi")
    gate = MixedScalar(2 * phi)
    for result in (gate.delay(), gate.subs(phi, .5), gate.lambdify(phi)(.5)):
        assert isinstance(result, MixedScalar) and result.is_mixed
    assert gate.delay().subs(phi, .5) == MixedScalar(1).delay()


@mark.parametrize("gate", [
    Ket(1, 0), Bra(0), Ket(0).dagger(), Discard(), Discard(bit @ qubit),
    MixedState(2), Measure(), Measure(2, destructive=False),
    Encode(2, reset_bits=True), Bits(1, 0), Bits(1, 0).dagger(),
    Digits(2, dim=4), Copy(), Match(), Scalar(.5), Scalar(.5, is_mixed=True),
    MixedScalar(.5), Sqrt(2), Sqrt(-1).dagger()], ids=repr)
def test_delay(gate):
    delayed = gate.delay()
    assert (delayed.dom, delayed.cod) == (gate.dom.delay(), gate.cod.delay())
    assert delayed != gate and delayed.delay(-1) == gate
    assert delayed.delay(2) == gate.delay(3)
    assert from_tree(delayed.to_tree()) == delayed
    assert delayed.dagger() == gate.dagger().delay()
    assert numpy.allclose(delayed.eval().array, gate.eval().array)
    if hasattr(gate, "_decompose"):
        assert delayed._decompose() == gate._decompose().delay()


@mark.parametrize("gate", [
    CX, CCX, CRz(.5, distance=2), Controlled(H, distance=-2), CRx(.25).delay(),
    Bits(1, 0), Bits(1, 0).dagger(), Bits(1).delay(), Digits(2, dim=4),
    Scalar(.5).delay(), Sqrt(-1).dagger().delay(), Ket(1, 0), Bra(0),
    Ket(0).delay(), Bra(1, 1).delay(2), Ket(0, 1) >> CX, Copy(),
    Match().delay(), Copy() >> Match(), MixedScalar(.5),
    MixedScalar(.5).delay(), Scalar(.5, "s"), Scalar(.5, "s", True, 1)],
    ids=str)
def test_eval_repr(gate):
    from discopy.quantum.circuit import Circuit
    assert eval(repr(gate), Circuit.environment()) == gate


def test_QuantumGate_reads_a_numpy_matrix():
    gate = QuantumGate(
        "U", qubit, qubit, numpy.matrix([[1, 0], [0, 1]]))
    assert numpy.allclose(gate.array, numpy.eye(2))


def test_Box_array_is_not_a_view_of_its_data():
    data = numpy.eye(2, dtype=complex)
    box = Box("f", qubit, qubit, data=data)
    box.array[0, 0] = 5
    assert box.data[0, 0] == 1


def test_Controlled_has_the_locations_of_its_gate():
    from discopy.quantum.circuit import qubit
    U = QuantumGate("U", qubit, qubit, locations={"a"})
    gate = Controlled(U)
    for image in (gate, gate.dagger(), gate.conjugate(), gate.rotate(),
                  gate.with_distance(2)):
        assert image.locations == {"a"}
    with raises(ValueError):
        gate.locations = {"b"}


def test_a_gate_that_loses_norm_is_not_affine():
    P = QuantumGate("P", qubit, qubit, [1, 0, 0, 0])
    assert (P >> Discard()).eval(mixed=True) != Discard().eval(mixed=True)
    assert not P.is_affine
    assert not QuantumGate("e", qubit, qubit ** 0, [1, 0]).is_affine
    assert not QuantumGate("D", qubit, qubit, [2, 0, 0, 2]).is_affine
    assert QuantumGate("U", qubit, qubit, [0, 1, 1, 0]).is_affine


def test_a_gate_that_requires_grad_reads_its_flags():
    torch = importorskip("torch")
    T = QuantumGate("T", qubit, qubit, torch.tensor(
        [[0., 1.], [1., 0.]], requires_grad=True))
    assert T.is_affine and T.is_deterministic


def test_a_qudit_permutation_is_affine_and_deterministic():
    from discopy.quantum.circuit import Qudit, Ty
    q3 = Ty(Qudit(3))
    g = QuantumGate("perm3", q3, q3, numpy.eye(3)[[1, 2, 0]])
    assert g.is_affine and g.is_deterministic
