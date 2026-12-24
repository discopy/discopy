"""
The transparency law of STYLE.md, i.e. :meth:`discopy.testable.transparency`,
on every box of :mod:`discopy.photonic`, the core and the tower.

``zw.ZBox`` and ``zw.IndexableAmplitudes`` are not quantified over: the
amplitudes may be lazy or infinite, so a representation cannot print what it
cannot enumerate, and which way that goes waits on
rel-int/discopy-next#472.

A cell of :func:`test_transparency` is only as strong as the equality it is
checked by, and the boxes whose semantics lived outside ``setoid`` —
``BBS``, ``TBS``, ``MZI``, ``Create``, ``DualRail`` and every ``CQMap`` —
would have passed a representation that dropped one. Since
rel-int/discopy-next#386 those attributes are in the setoid, so their cells
are as strong as the others and they are quantified over here with them;
``test/photonic/test_channel.py`` states the equalities themselves.

A box holding a Python function — ``channel.Observable`` with a
``function``, ``classical.ClassicalFunction``,
``classical.BitControlledPhaseShift`` — prints that function as Python
does, so its representation reads back only if the function's does, as for
``python.Function``. They are not quantified over here.
"""

import sys

import numpy as np
import pytest

import sympy

import discopy
from discopy import photonic
from discopy.photonic import channel, classical, modes, qubits
from discopy.photonic.channel import bit, mode, qubit, qmode
from discopy.photonic.core import control, diagram, zw, zx


def environment(module):
    """The namespace a representation of ``module`` reads back in."""
    public = lambda namespace: {
        name: value for name, value in namespace.items()
        if not name.startswith("_")}
    return {**public(vars(discopy)), "photonic": photonic, **public(vars(module))}


CHANNEL = [
    channel.Channel("f", diagram.Id(diagram.mode)),
    channel.CQMap("g", diagram.Id(mode.double()), mode, mode),
    channel.Measure(qubit @ qmode),
    channel.Encode(bit @ mode),
    channel.Encode(mode, internal_states=([1, 0],)),
    channel.Discard(qubit),
    channel.Permutation(qubit @ bit @ mode, [2, 0, 1]),
    channel.Swap(qubit, bit),
    channel.Observable(operator=qubits.Z(1, 1, 0.25)),
]

QUBITS = [
    qubits.Z(1, 2), qubits.Z(1, 1, 0.25), qubits.Z(1, 1, 0.0),
    qubits.X(2, 1), qubits.X(0, 1, 0.5), qubits.X(1, 1, 0.0),
    qubits.H(), qubits.Scalar(2), qubits.Scalar(0.5j),
    qubits.Ket(0), qubits.Ket("+"), qubits.Bra(1), qubits.Bra("-"),
    qubits.Measure(2), qubits.Encode(3), qubits.Discard(1),
    qubits.BitFlipError(0.1), qubits.DephasingError(0.2),
]

PHOTONIC = [
    modes.Create(1, 0, 2), modes.Select(1, 1),
    modes.Scalar(2), modes.Scalar(0.5),
    modes.Encode(2), modes.Discard(2),
    modes.PhotonThresholdMeasurement(2),
    modes.NumberResolvingMeasurement(2),
    modes.Gate([[0, 1], [1, 0]], 2, 2, "flip"),
    modes.Phase(0.25), modes.NumOp(), modes.HadamardBS(),
    modes.BBS(0), modes.BBS(0.5, is_conj=True),
    modes.TBS(0.25), modes.TBS(0.25, is_gate_dagger=True),
    modes.MZI(0.25, 0.5), modes.MZI(0.25, 0.5, is_conj=True),
    modes.DualRail(2), modes.PhaseShiftDR(0.25),
    modes.Swap(1, 1), modes.PhotonLoss(0.5),
]

CLASSICAL = [
    classical.Digit(1, 2), classical.PostselectDigit(1),
    classical.PostselectBit(0, 1),
    classical.Add(2), classical.CopyN(2), classical.CopyBit(3),
    classical.And(2), classical.Or(2), classical.Xor(2),
    classical.Not(), classical.Mod2(), classical.Divide(),
    classical.Multiply(), classical.Sub(), classical.H(),
    classical.SwapBit(), classical.SwapN(),
    classical.Scalar(2), classical.Z(1, 2), classical.Z(1, 1, 0.0),
    classical.X(2, 1, 0.5), classical.X(1, 1, 0.0),
    classical.BinaryMatrix([[1, 0], [0, 1]]),
]


CORE = [
    zw.W(1), zw.W(2), zw.W(2).dagger(),
    zw.Create(), zw.Create(1, 0, 2), zw.Select(), zw.Select(2),
    zw.Endo(0.5), zw.Endo(2j), zw.Endo(-2j), zw.Endo(2j).dagger(),
    zw.Add(2), zw.Add(3).dagger(), zw.Multiply(), zw.Multiply().dagger(),
    zw.Divide(), zw.Divide().dagger(), control.Mod2(), control.Mod2().dagger(),
    zx.Spider(1, 1), zx.Z(1, 2), zx.X(0, 1, 0.5), zx.ZBox(1, 1),
    zx.And(), zx.And(3), zx.And().dagger(), zx.Or(), zx.Or(3).dagger(),
    diagram.Scalar(2), diagram.Scalar(0.5j),
    control.DualRail(), control.DualRail(True),
    control.PhotonThresholdDetector(),
    control.PhotonThresholdDetector(True),
    diagram.EmbeddingTensor(1, 2), diagram.EmbeddingTensor(3, 2),
    diagram.Box("f", diagram.Mode(1), diagram.Mode(1)),
    diagram.Spider(1, 2, diagram.Mode(1)),
    diagram.Swap(diagram.Mode(1), diagram.Bit(1)),
]


SEMANTIC = [
    zw.Create(1, 1, internal_states=(np.array([1, 0]), [0, 1])),
    control.DualRail(internal_state=[1, 0]),
    modes.BBS(0.5, is_conj=True),
    modes.TBS(0.25, is_gate_dagger=True),
    modes.MZI(0.25, 0.5, is_conj=True),
    modes.Create(1, 1, internal_states=(np.array([1, 0]), [0, 1])),
    modes.DualRail(1, internal_states=([1, 0],)),
    classical.BinaryMatrix([[0, 1], [1, 0]]),
]
"""
The boxes whose semantics were outside ``setoid`` until #386: their cells
are now as strong as the rest, so they are quantified over with them.
"""


@pytest.mark.parametrize("box", CHANNEL + QUBITS + PHOTONIC + CLASSICAL + CORE
                         + SEMANTIC, ids=lambda box: type(box).__name__)
def test_transparency(box):
    module = sys.modules[type(box).__module__]
    assert eval(repr(box), environment(module)) == box


DIAGRAMS = [
    qubits.Z(1, 2) @ qubit >> qubit @ qubits.X(2, 1),
    modes.Create(1, 1) >> modes.BBS(0),
    classical.Digit(1) >> classical.Mod2(),
    channel.Discard(qmode) @ channel.Measure(bit),
]


@pytest.mark.parametrize("term", DIAGRAMS, ids=str)
def test_transparency_of_diagrams(term):
    assert eval(repr(term), environment(channel)) == term


PSI = sympy.Symbol("psi")

SYMBOLIC = [zw.Endo(PSI ** 2), diagram.Scalar(2 * PSI), zx.Z(1, 1, PSI)]


@pytest.mark.parametrize("box", SYMBOLIC, ids=lambda box: type(box).__name__)
def test_transparency_of_a_symbol(box):
    """A symbolic phase reads back where its symbol is named, as a float
    would not: the representation prints the number ``==`` compares."""
    module = sys.modules[type(box).__module__]
    assert eval(repr(box), {**environment(module), "psi": PSI}) == box


CORE_DIAGRAMS = [
    zw.Create(1) >> zw.W(2) >> zw.Endo(0.5) @ diagram.Mode(1),
    zw.Create(2) >> control.Mod2() >> zx.Z(1, 2),
    diagram.Scalar(2) @ zx.And() >> zx.Z(1, 1),
    zw.Add(2).dagger() >> control.PhotonThresholdDetector() @ zw.Select(),
]


@pytest.mark.parametrize("term", CORE_DIAGRAMS, ids=str)
def test_transparency_of_core_diagrams(term):
    assert eval(repr(term), environment(zw)) == term


NONFINITE = [
    diagram.Box("f", diagram.Bit(1), diagram.Bit(1),
                array=[[np.nan, 1], [-np.inf, np.inf]]),
    modes.Gate([[np.nan, 1], [0, np.inf]], 2, 2, "g"),
    modes.Gate([[1, 0], [0, 1]], 2, 2, "h", data=(np.nan, -np.inf)),
]


@pytest.mark.parametrize("box", NONFINITE, ids=lambda box: type(box).__name__)
def test_transparency_of_nan_and_inf(box):
    module = sys.modules[type(box).__module__]
    other = eval(repr(box), environment(module))
    assert np.array_equal(other.array, box.array, equal_nan=True)
    assert repr(other) == repr(box)


@pytest.mark.parametrize("module, box", [
    (zx, zx.And()), (zx, zx.Or(3).dagger()), (zx, zx.Z(1, 2, .25)),
    (zw, zw.W(2)), (zw, zw.Add(2)), (zw, zw.Create(2, 0)),
    (zw, zw.ZBox(1, 2, [1, 1j])), (zw, zw.Multiply().dagger()),
    (control, control.DualRail()),
    (control, control.PhotonThresholdDetector())])
def test_strings_read_back(module, box):
    namespace = {
        name: value for name, value in vars(module).items()
        if not name.startswith("_")}
    assert eval(str(box), namespace) == box
    assert eval(repr(box), environment(module)) == box


@pytest.mark.parametrize("box", QUBITS + PHOTONIC + CLASSICAL + SEMANTIC[2:],
                         ids=lambda box: type(box).__name__)
def test_gate_strings_read_back(box):
    """
    A gate prints its constructor call qualified by its module, which the
    environment of a channel diagram binds (#809).
    """
    module = type(box).__module__.removeprefix("discopy.photonic.")
    assert str(box).startswith(f"{module}.{type(box).__name__}(")
    assert eval(str(box), channel.Diagram.str_environment(box)) == box


@pytest.mark.parametrize("box", [
    zw.W(2), zw.Create(1), zw.Select(1), zw.Endo(2), zw.Add(2), zw.Multiply(),
    zw.Divide(), control.Mod2()], ids=lambda box: type(box).__name__)
def test_transparency_of_a_delayed_box(box):
    """ A delayed box reads back delayed. """
    module = sys.modules[type(box).__module__]
    delayed = box.delay()
    assert eval(repr(delayed), environment(module)) == delayed != box


def test_the_repr_of_a_delayed_bit_controlled_phase_shift_says_so():
    """ Its function is Python's, so it is not read back. """
    box = classical.BitControlledPhaseShift(lambda x: [x], 1, 1).delay()
    assert repr(box).endswith(".delay(1)")


@pytest.mark.parametrize("box", [
    channel.Observable(operator=qubits.Z(1, 1, 0.25)).dagger(),
    channel.Observable(operator=qubits.Z(1, 1, 0.25)).delay()],
    ids=["dagger", "delay"])
def test_transparency_of_a_daggered_or_delayed_observable(box):
    assert eval(repr(box), environment(channel)) == box


def test_transparency_of_the_dagger_of_an_imaginary_scalar():
    box = qubits.Scalar(0.5j).dagger()
    assert eval(repr(box), environment(qubits)) == box
    assert eval(str(box), channel.Diagram.str_environment(box)) == box
