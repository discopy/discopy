# -*- coding: utf-8 -*-

import numpy as np
import pytest
from pytest import raises

from discopy import hypergraph, compact, quantum
from discopy.quantum import Discard, Id, Ket, Measure
from discopy.quantum.reservoir import Readout, Reservoir


def test_Reservoir_errors():
    with raises(ValueError):
        Reservoir(2, 1, Id(2))
    with raises(ValueError):
        Reservoir(1, 1, Ket(0, 0))
    with raises(ValueError):
        Reservoir(-1, 2, Id(1))
    with raises(ValueError):
        Reservoir(2, -1, Id(1))
    with raises(ValueError):
        Reservoir(1, 0, Discard(1) @ Ket(0))
    with raises(ValueError):
        Reservoir(1, 0, quantum.Bra(0) >> Ket(0))
    with raises(ValueError):
        Reservoir.random(1).encode(0.1, 0.2)
    with raises(ValueError):
        Reservoir.random(1).fit([0.1, 0.2], [0.1, 0.2, 0.3])
    with raises(ValueError):
        Reservoir.random(1).fit([0.1], [0.1], regularisation=-1)
    for washout in (-1, 2, 0.5):
        with raises(ValueError):
            Reservoir.random(1).fit([0.1, 0.2], [0.1, 0.2], washout=washout)


def test_Reservoir_random_depth():
    assert Reservoir.random(memory=1, inputs=0, depth=0).unitary == Id(1)
    assert Reservoir.random(memory=2, inputs=1, depth=0).unitary == Id(3)
    with raises(ValueError):
        Reservoir.random(memory=1, inputs=0, depth=-1)
    assert len(Reservoir.random(memory=1, inputs=0, depth=3).unitary) == 9


def test_Reservoir_repr():
    """ The repr rounds the random phases, which the gates compare exactly. """
    reservoir = Reservoir.random(memory=1, inputs=1, seed=5)
    scope = {"Reservoir": Reservoir, "quantum": quantum,
             "compact": compact, "hypergraph": hypergraph,
             **vars(quantum.gates)}
    copy = eval(repr(reservoir), scope)
    assert repr(copy) == repr(reservoir)
    assert np.allclose(copy.unitary.eval().array,
                       reservoir.unitary.eval().array, atol=1e-2)
    assert reservoir == Reservoir.random(memory=1, inputs=1, seed=5)
    assert reservoir != Reservoir.random(memory=1, inputs=1, seed=6)


def test_Readout_repr():
    readout = Readout(np.array([[1.], [2.]]), np.array([3.]))
    scope = {"Readout": Readout, "array": np.array}
    assert eval(repr(readout), scope) == readout
    assert readout != Readout(np.array([[1.], [3.]]), np.array([3.]))
    assert Readout(np.array([[1.]]), np.array([3.])) != Readout(
        np.array([[1.], [1.]]), np.array([3.]))
    listed = Readout([[1.], [2.]], 0)
    assert eval(repr(listed), scope) == listed
    assert listed == Readout(np.array([[1.], [2.]]), np.zeros(()))
    assert listed != Readout([[1.]], 0)
    reservoir, sequence = Reservoir.random(memory=1, seed=1), [.1, .5, .9]
    assert reservoir.fit(sequence, 3 * [7.]) == reservoir.fit(
        sequence, 3 * [7.])


def test_Reservoir_step():
    reservoir = Reservoir.random(memory=1, inputs=1, seed=3)
    state = Ket(0).eval(mixed=True) >> reservoir.step(0.3).eval()
    assert np.allclose(
        reservoir.run([0.3])[0],
        (state >> Measure().eval()).array.real.reshape(-1))


def test_Reservoir_run():
    reservoir = Reservoir.random(memory=2, inputs=2, depth=1, seed=1)
    features = reservoir.run(2 * [(0.1, 0.2)])
    assert np.shape(features) == (2, 4)
    for feature in features:
        assert all(feature >= 0) and abs(sum(feature) - 1) < 1e-12


def test_Reservoir_fit():
    reservoir = Reservoir.random(memory=2, seed=42)
    sequence = [i / 7 % 1 for i in range(20)]
    targets = [0.] + sequence[:-1]
    readout = reservoir.fit(sequence, targets)
    predictions = reservoir.predict(sequence, readout)[:, 0]
    baseline = sum((t - np.mean(targets)) ** 2 for t in targets)
    assert sum((predictions - targets) ** 2) < baseline


def test_Reservoir_fit_washout():
    reservoir = Reservoir.random(memory=2, seed=42)
    sequence = [i / 7 % 1 for i in range(20)]
    targets = [0.] + sequence[:-1]
    assert reservoir.fit(sequence, targets, washout=0)\
        == reservoir.fit(sequence, targets)
    readout = reservoir.fit(sequence, targets, bias=False, washout=5)
    features = np.stack(reservoir.run(sequence))[5:]
    weights = np.linalg.lstsq(
        np.concatenate((features, 1e-3 * np.eye(4))),
        np.concatenate((np.array(targets[5:])[:, None], np.zeros((4, 1)))),
        rcond=None)[0]
    assert np.allclose(readout.weights, weights)
    assert not np.allclose(
        reservoir.fit(sequence, targets, bias=False).weights, weights)
    assert reservoir.fit(sequence, ["unread"] + targets[1:], washout=1)\
        == reservoir.fit(sequence, targets, washout=1)


def test_Reservoir_stream_unrolls_to_run():
    reservoir = Reservoir.random(memory=2, inputs=1, depth=1, seed=2)
    sequence = [0.2, 0.9, 0.4]
    stream = reservoir.encoding(sequence) >> reservoir.stream
    for step, feature in enumerate(reservoir.run(sequence)):
        state = stream.unroll(step).now.eval(mixed=True)
        assert np.allclose(
            feature, (state >> Measure(2).eval()).array.real.reshape(-1))


def test_Reservoir_bias():
    reservoir = Reservoir.random(memory=1, seed=4)
    sequence, targets = [0.3, 0.6, 0.1], [1., 2., 3.]
    readout = reservoir.fit(sequence, targets, bias=False)
    assert np.shape(readout.weights) == (2, 1)
    assert np.allclose(readout.intercept, 0)
    offset = [t + 100 for t in targets]
    shifted = reservoir.fit(sequence, offset, regularisation=1.)
    unshifted = reservoir.fit(sequence, targets, regularisation=1.)
    assert np.allclose(shifted.weights, unshifted.weights)
    assert np.allclose(shifted.intercept, unshifted.intercept + 100)
    assert np.allclose(reservoir.predict(sequence, shifted),
                       reservoir.predict(sequence, unshifted) + 100)


def test_Reservoir_encode():
    reservoir = Reservoir.random(memory=1)
    probabilities = [
        (reservoir.encode(x) >> Measure()).eval().array.real[1]
        for x in np.linspace(0, 1, 11)]
    assert np.all(np.diff(probabilities) > 0)


def test_Reservoir_empty_sequence():
    assert Reservoir.random(memory=1).run([]) == []


@pytest.mark.slow
def test_Reservoir_fit_on_jax():
    from discopy.matrix import backend
    pytest.importorskip("jax")
    reservoir = Reservoir.random(memory=1, seed=4)
    with backend("jax"):
        readout = reservoir.fit([0.3, 0.6, 0.1], [1., 2., 3.])
    assert np.shape(readout.weights) == (2, 1)
