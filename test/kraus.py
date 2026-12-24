# -*- coding: utf-8 -*-

import pickle

import numpy as np
from pytest import raises, mark

from discopy import kraus, lens
from discopy.tensor import Dim, Tensor
from discopy.utils import AxiomError, dumps, factory_name, loads, resolve_factory


@mark.parametrize('K, L', [(kraus.Symmetric, lens.Symmetric),
                           (kraus.Traced, lens.Traced),
                           (kraus.Compact, lens.Compact)])
def test_pairing(K, L):
    assert issubclass(K, L)
    C = K.category
    A, B, D, E, F = map(C.ob, 'abdef')
    f, g = C.Box('f', A, B @ E), C.Box('g', B, D @ F)
    k = K(K.ob(A), K.ob(B), f, residual=E)
    l = K(K.ob(B), K.ob(D), g, residual=F)

    def ambient(t):
        return L(L.ob(*t.dom), L.ob(*t.cod), t.forward, t.backward, t.residual)

    for result, expected in [(k >> l, ambient(k) >> ambient(l)),
                             (k @ l, ambient(k) @ ambient(l))]:
        assert type(result) is K and result.residual == E @ F
        assert result.forward == expected.forward
        assert C.Equation(result.backward, expected.backward)
        assert result.backward == C.swap(E @ F, result.cod.positive)\
            >> result.forward.dagger()
    with raises(AxiomError):
        K.ob(A, B)
    with raises(AxiomError):
        K(K.ob(A), K.ob(B), f, C.Box('wrong', E @ B, A), E)


@mark.parametrize('K', [kraus.Traced, kraus.Compact])
@mark.parametrize('left', [False, True])
def test_trace(K, left):
    C = K.category
    A, B, U, E = map(C.ob, 'abue')
    X, Y = (U @ A, U @ B) if left else (A @ U, B @ U)
    f = C.Box('f', X, Y @ E)
    k = K(K.ob(X), K.ob(Y), f, residual=E)
    t = k.trace(mem=K.ob(U), left=left)
    assert (t.dom, t.cod, t.residual) == (K.ob(A), K.ob(B), E)
    expected = f.trace(left=True) if left else (f >> B @ C.swap(U, E)).trace()
    assert C.Equation(t.forward, expected)
    back = C.swap(U, E) @ B >> k.backward if left else k.backward
    assert C.Equation(t.backward, back.trace(left=left))
    with raises(AxiomError):
        k.trace((1, 0), left=left)


def test_sliding_can_break_the_pairing():
    K, C = kraus.Symmetric, kraus.Symmetric.category
    A, B, E, F = map(C.ob, 'abef')
    f, h = C.Box('f', A, B @ E), C.Box('h', E, F)
    k = K(K.ob(A), K.ob(B), f >> B @ h, residual=F)
    slide = K.sliding((k.dom, k.cod, f, h, k.backward))
    left, right = slide.terms
    assert slide and left.forward == k.forward
    assert type(left) is type(right) is lens.Symmetric
    with raises(AxiomError):
        K(k.dom, k.cod, f, right.backward, E)


def test_compact_types():
    assert issubclass(kraus.Ty, lens.Compact.Ty)
    K = kraus.Compact
    A, B = map(K.category.ob, 'ab')
    with raises(AxiomError):
        K.Ty(A, B)
    assert K.id(K.Ty(A)).dom == K.ob(A)
    assert K[Tensor[complex]].Ty is kraus.Ty[Dim]
    for C, T in [(lens.Compact, lens.Compact.Ty), (kraus.Compact, kraus.Ty)]:
        factory = C[Tensor[complex]].ob
        assert factory is T[Dim]
        assert resolve_factory(factory_name(factory)) is factory
        X = factory(Dim(2), Dim(2))
        for Y in (loads(dumps(X)), pickle.loads(pickle.dumps(X))):
            assert type(Y) is factory and Y == X


@mark.parametrize('dtype', [complex, np.complex64])
def test_complex_pair(dtype):
    T = Tensor[dtype]
    K = kraus.Compact[T]
    A, B, E = Dim(2), Dim(3), Dim(2)
    f = T([i + 1j for i in range(12)], A, B @ E)
    k = K(K.ob(A), K.ob(B), f, residual=E)
    assert k.backward.array[1, 2, 0] == 5 - 1j
    assert K.snaking(K.ob(A @ B))

    rng = np.random.default_rng(0)
    f, g = [T(rng.normal(size=12) + 1j * rng.normal(size=12), X, Y @ E)
            for X, Y in [(A, B), (B, A)]]
    k = K(K.ob(A), K.ob(B), f, residual=E)
    l = K(K.ob(B), K.ob(A), g, residual=E)
    composite = k >> l
    expected = T.id(E) @ l.backward >> k.backward
    np.testing.assert_allclose(composite.backward.array, expected.array,
                               rtol=1e-6, atol=1e-6)
    with raises(AxiomError):
        K(k.dom, k.cod, f, k.backward + k.backward, E)
