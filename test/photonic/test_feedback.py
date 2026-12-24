import numpy as np
import pytest

from discopy.utils import AxiomError

from discopy.photonic import modes
from discopy.photonic import classical, qubits
from discopy.photonic.channel import (
    Channel, Diagram, Discard, Feedback, Functor, bit, qmode, qubit
)
from discopy.photonic.core import diagram as core, path, zw, zx


def delay(state=None, effect=None):
    return Diagram.swap(qmode, qmode).feedback(state=state, effect=effect)


def open_delay(state=None):
    return delay(state=state, effect=Diagram.id(qmode))


def test_feedback_types():
    wait = delay()
    assert wait.dom == wait.cod == qmode and wait.mem == qmode
    fb = (modes.BS @ modes.BS).feedback(mem=qmode ** 2)
    assert fb.dom == fb.cod == qmode ** 2 and fb.mem == qmode ** 2


def test_double_and_single_keep_delays():
    for ty in (qubit, qmode, bit, qubit @ qmode.delay(2)):
        for n in (1, 3):
            assert ty.delay(n).double() == ty.double().delay(n)
            assert ty.delay(n).single() == ty.single().delay(n)
    assert qmode.delay().double() != qmode.double()


def test_delay_of_types():
    for ty in (qubit, qmode, core.mode, core.bit, core.Mode(2)):
        assert ty.delay() != ty and ty.delay().delay(-1) == ty


def test_feedback_axioms():
    with pytest.raises(AxiomError):
        modes.BS.feedback(dom=qmode ** 2, cod=qmode, mem=qmode)
    with pytest.raises(AxiomError):
        modes.BS.feedback(dom=qmode, cod=qmode ** 2, mem=qmode)


def test_boundary_axioms_are_checked_at_construction():
    """A mistyped boundary raises where it is given, not later in unroll."""
    with pytest.raises(AxiomError):
        delay(state=modes.Create(0, 0))
    with pytest.raises(AxiomError):
        delay(effect=Discard(qmode ** 2))


def test_boundary_defaults():
    """`None` is an input spelling: the boundaries are always diagrams.
    A channel discards its memory, the pure layer leaves it open."""
    wait = delay()
    assert wait.state == Diagram.id(qmode)
    assert wait.effect == Discard(qmode)
    core_wait = core.Diagram.swap(core.mode, core.mode).feedback()
    assert core_wait.state == core_wait.effect == core.Diagram.id(core.mode)


def test_one_step_opens_the_loop():
    step = Diagram.swap(qmode, qmode)
    assert delay().one_step() == step
    assert delay(state=modes.Create(0)).one_step() == step
    assert modes.BS.one_step() == modes.BS
    core_step = core.Diagram.swap(core.mode, core.mode)
    assert core_step.feedback(state=zw.Create(1)).one_step() == core_step


def test_unroll_counts_unrollings_not_time_steps():
    """As in `discopy.stream`, `unroll(0)` is one time step."""
    wait = open_delay()
    for n_steps in range(3):
        assert wait.unroll(n_steps).cod == qmode ** (n_steps + 2)
    assert modes.BS.unroll(0) == modes.BS
    with pytest.raises(ValueError):
        wait.unroll(-1)


def test_unroll_is_a_delay_line():
    wait = delay(state=modes.Create(1))
    unrolled = wait.unroll(1)
    assert unrolled.dom == unrolled.cod == qmode ** 2
    probability = (
        modes.Create(0, 0) >> unrolled >> modes.Select(1, 0)
    ).double().to_tensor().eval().array
    assert np.isclose(probability, 1)


def test_unroll_overrides_the_boundary():
    """The boundaries are chosen at `feedback` and read back by
    `boundary`, so `unroll` can override them per call: `None` keeps the
    loop's own, `False` opens the memory, a diagram replaces it."""
    wait = delay(state=modes.Create(1))
    assert wait.boundary() == (modes.Create(1), Discard(qmode))
    assert wait.unroll(1).dom == qmode ** 2
    assert wait.unroll(1, state=False).dom == qmode ** 3
    assert wait.unroll(1, effect=False).cod == qmode ** 3
    replaced = wait.unroll(1, state=modes.Create(0))
    assert replaced.dom == qmode ** 2
    assert replaced != wait.unroll(1)


def test_evaluation_raises_on_feedback():
    with pytest.raises(ValueError):
        delay().eval()
    with pytest.raises(ValueError):
        delay().double().to_tensor()
    with pytest.raises(ValueError):
        core.Diagram.swap(core.mode, core.mode).feedback().to_tensor()


def test_double_unroll_commute():
    wait = delay(state=modes.Create(0))
    # equal up to composing adjacent permutations, see #301
    assert wait.unroll(1).double().merge_layers()\
        == wait.double().unroll(1).merge_layers()
    lhs = wait.unroll(1).double().to_tensor().eval().array
    rhs = wait.double().unroll(1).to_tensor().eval().array
    assert np.allclose(lhs, rhs)


def test_double_unroll_commute_on_a_daggered_box():
    """The parity loop of #236: doubling `Xor` and `CopyBit` makes a
    daggered `W`, which a functor into `Stream` used to dagger."""
    click = (modes.Create(1) @ modes.Create(0) >> modes.MZI(.15, 0)
             >> modes.NumberResolvingMeasurement(2)
             >> classical.Mod2() @ classical.DiscardMode(1))
    step = Diagram.id(bit) @ click >> classical.Xor() >> classical.CopyBit(2)
    loop = step.feedback(mem=bit, state=classical.Bit(0))
    assert {type(box).__name__ for box in loop.double().arg.boxes
            if box.is_dagger} == {"W"}
    assert loop.unroll(1).double() == loop.double().unroll(1)


def composite_loops():
    """Loops with an open memory: the default `Discard` effect would make
    them impure, and `to_path` would refuse them for that reason rather
    than for the feedback the guard is about."""
    def loop(arg, **boundary):
        return arg.feedback(effect=Diagram.id(qmode), **boundary)
    fb, inner = loop(modes.BS), loop(modes.BS)
    return {
        "single": fb,
        "composite": modes.Phase(0.3) >> fb >> modes.Phase(0.2),
        "sequence": fb >> loop(modes.BS),
        "tensor": fb @ modes.Phase(0.1),
        "nested": loop(inner @ qmode >> Diagram.swap(qmode, qmode)),
    }


@pytest.mark.parametrize("name", composite_loops().keys())
def test_to_path_raises_on_feedback(name):
    with pytest.raises(ValueError):
        composite_loops()[name].to_path()


def test_to_path_refuses_a_discarded_memory():
    """The default effect is a discard, so the loop is not pure either."""
    with pytest.raises(AssertionError):
        modes.BS.feedback().to_path()


def test_unrolled_to_path():
    unrolled = open_delay().unroll(1)
    amplitude = (
        modes.Create(1, 0, 0) >> unrolled >> modes.Select(0, 1, 0)
    ).to_path().eval().array
    assert np.isclose(amplitude, 1)
    with pytest.raises(ValueError):
        core.Diagram.swap(core.mode, core.mode).feedback().to_path()


def test_core_feedback_axioms():
    swap = core.Diagram.swap(core.mode, core.mode)
    with pytest.raises(AxiomError):
        swap.feedback(dom=core.mode ** 2, cod=core.mode, mem=core.mode)
    with pytest.raises(AxiomError):
        swap.feedback(dom=core.mode, cod=core.mode ** 2, mem=core.mode)
    with pytest.raises(AxiomError):
        swap.feedback(state=zw.Create(0, 0))
    with pytest.raises(AxiomError):
        swap.feedback(effect=zw.Select(0, 0))


def test_memory_order():
    loops = composite_loops()
    sequence, nested = loops["sequence"], loops["nested"]
    assert sequence.unroll(0).dom == sequence.dom @ qmode ** 2
    assert nested.unroll(0).dom == nested.dom @ qmode ** 2


def test_matrix_has_no_feedback():
    assert not hasattr(path.Matrix, "feedback")
    assert not hasattr(path, "Feedback")


def test_functor_maps_feedback():
    functor = Functor(ob_map=lambda x: x, ar_map=lambda f: f, cod=Diagram)
    wait = delay(state=modes.Create(0))
    image = functor(modes.Phase(0.3) >> wait)
    image_loops = [b for b in image.boxes if isinstance(b, Feedback)]
    assert image_loops[0].state == modes.Create(0)
    assert image_loops[0].effect == Discard(qmode)
    core_functor = core.Functor(
        ob_map=lambda x: x, ar_map=lambda f: f, cod=core.Diagram)
    core_wait = core.Diagram.swap(core.mode, core.mode).feedback(
        state=zw.Create(1), effect=zw.Select(0))
    core_image = core_functor(core_wait)
    assert core_image.state == zw.Create(1)
    assert core_image.effect == zw.Select(0)


def test_get_kraus_and_purity():
    """Discarding the memory is not pure, so the default effect makes a
    channel loop impure until the memory is left open."""
    fb = modes.BS.feedback(effect=Diagram.id(qmode))
    kraus = fb.get_kraus()
    assert isinstance(kraus, core.Feedback)
    assert kraus.mem == core.mode
    composite = modes.Phase(0.3) >> fb
    assert any(isinstance(box, core.Feedback)
               for box in composite.get_kraus().boxes)
    assert fb.is_pure
    assert not modes.BS.feedback().is_pure


def test_conjugate_and_inflate():
    core_wait = core.Diagram.swap(core.mode, core.mode).feedback(
        state=zw.Create(1), effect=zw.Select(0))
    conjugated = core_wait.conjugate()
    assert conjugated.state == zw.Create(1).conjugate()
    assert conjugated.effect == zw.Select(0).conjugate()
    inflated = core.Diagram.swap(core.mode, core.mode).feedback(
        state=zw.Create(0)).inflate(2)
    assert inflated.mem == core.mode ** 2
    wait = delay(state=modes.Create(0))
    assert wait.inflate(2).mem == qmode ** 2


def test_str_repr_equality():
    """Only a boundary that differs from the default is printed."""
    fb = modes.BS.feedback()
    assert str(fb) == "(modes.BBS(0)).feedback()"
    assert "Feedback" in repr(fb)
    assert fb == modes.BS.feedback()
    assert fb != modes.BS.feedback(effect=Diagram.id(qmode))
    with_state = delay(state=modes.Create(0))
    assert "state" in str(with_state)
    assert "state" in repr(with_state)


def test_dagger():
    assert delay().dagger().dagger() == delay()
    swap = Diagram.swap(qmode, qmode)
    for build in (Feedback, Diagram.Feedforward):
        with pytest.raises(AxiomError):
            build(swap, left=True)
    with pytest.raises(NotImplementedError):
        delay(effect=Diagram.id(qmode)).dagger()


def test_core_dagger():
    f = core.Box("f", core.bit @ core.mode, core.mode @ core.mode)
    assert core.Diagram.Feedforward(f).dagger() == f.dagger().feedback()
    assert f.feedback().dagger() == core.Diagram.Feedforward(f.dagger())
    assert f.feedback().dagger().dagger() == f.feedback()
    for build in (core.Feedback, core.Diagram.Feedforward):
        with pytest.raises(AxiomError):
            build(f, left=True)
    with pytest.raises(NotImplementedError):
        f.feedback(state=zw.Create(1)).dagger()


def test_to_drawing():
    assert delay().to_drawing() is not None
    core_wait = core.Diagram.swap(core.mode, core.mode).feedback()
    assert core_wait.to_drawing() is not None


def test_a_loop_draws_its_boundaries_where_not_the_default():
    cnot = qubits.Z(1, 2) @ qubit >> qubit @ qubits.X(2, 1)
    loop = lambda **params: (cnot >> Diagram.swap(qubit, qubit)).feedback(
        **params).to_drawing()
    plus, zero, default = loop(state=qubits.Ket("+")), \
        loop(state=qubits.Ket("0")), loop()
    assert plus != zero and plus != default and zero != default
    assert default == (cnot >> Diagram.swap(qubit, qubit)).to_drawing().trace()
    assert loop(effect=qubits.Bra(0)) != default
    assert loop(effect=Discard(qubit)) == default


def test_compound_memory_draws(tmp_path):
    """#239: the default effect of a loop over a compound memory is one
    multi-wire `Discard`, which the drawing backend used to refuse."""
    mem = bit @ bit
    state = classical.Bit(0) @ classical.Bit(0)
    loop = Diagram.swap(mem, mem).feedback(mem=mem, state=state)
    loop.unroll(1).draw(path=str(tmp_path / "loop.png"))
    Discard(qmode @ bit).draw(path=str(tmp_path / "discard.png"))


def test_qubit_delay_line():
    wait = Diagram.swap(qubit, qubit).feedback(state=qubits.Ket(0))
    unrolled = wait.unroll(1)
    assert unrolled.dom == unrolled.cod == qubit ** 2
    probability = (
        qubits.Ket(1) @ qubits.Ket(1) >> unrolled
        >> qubits.Bra(0) @ qubits.Bra(1)
    ).double().to_tensor().eval().array
    assert np.isclose(probability, 1)
    # equal up to composing adjacent permutations, see #301
    assert wait.unroll(1).double().merge_layers()\
        == wait.double().unroll(1).merge_layers()


def test_bit_delay_line():
    wait = Diagram.swap(bit, bit).feedback(state=classical.Bit(1))
    unrolled = wait.unroll(1)
    assert unrolled.dom == unrolled.cod == bit ** 2
    probability = (
        classical.Bit(0, 0) >> unrolled >> classical.PostselectBit(1, 0)
    ).double().to_tensor().eval().array
    assert np.isclose(probability, 1)


def test_simplify_picks_the_diagram_with_fewest_swaps():
    """The simplified unrolling has the same tensor and fewer swaps,
    and the spiders survive the round-trip instead of fusing."""
    cnot = zx.Z(1, 2) @ core.bit \
        >> core.bit @ zx.X(2, 1) @ core.Scalar(2 ** 0.5)
    plus = core.Scalar(0.5 ** 0.5) @ zx.Z(0, 1)
    ladder = (cnot >> core.Diagram.swap(core.bit, core.bit)).feedback(
        state=plus)
    unrolled = ladder.unroll(2)
    simplified = unrolled.simplify()

    def n_swaps(diagram):
        return sum(box.crossings for box in diagram.boxes
                   if isinstance(box, core.Permutation))

    assert n_swaps(simplified) < n_swaps(unrolled)
    assert sorted(
        box.name for box in simplified.boxes
        if not isinstance(box, core.Permutation)) == sorted(
        box.name for box in unrolled.boxes
        if not isinstance(box, core.Permutation))
    assert np.allclose(
        simplified.to_tensor().eval().array,
        unrolled.to_tensor().eval().array)
    assert ladder.simplify() == ladder


def test_feedback_subs():
    pytest.importorskip("sympy")
    from sympy.abc import phi

    def loop(phase):
        cnot = qubits.Z(1, 2, phase) @ qubit >> qubit @ qubits.X(2, 1)
        swap = Diagram.swap(qubit, qubit)
        return (cnot >> swap).feedback(state=qubits.Ket("+"))
    assert loop(phi).subs((phi, 0.5)) == loop(0.5)
    assert loop(phi).lambdify(phi)(0.5) == loop(0.5)


def test_feedback_tree():
    from discopy.utils import dumps, loads
    swaps = Diagram.swap(qmode ** 2, qmode ** 2)
    for fb in (open_delay(), open_delay().double(), swaps.feedback(
            mem=qmode ** 2, effect=Diagram.id(qmode ** 2))):
        assert loads(dumps(fb)) == fb


def test_feedback_loops_with_different_boundaries_are_different():
    """A loop is decided by its state and its effect, not by their names."""
    swap = Diagram.swap(qmode, qmode)
    empty, photon = (Channel("s", zw.Create(n)) for n in (0, 1))
    assert empty != photon
    a, b = swap.feedback(state=empty), swap.feedback(state=photon)
    assert a != b and len({a, b}) == 2
    keep, click = (Channel("e", zw.Select(n)) for n in (0, 1))
    assert swap.feedback(state=empty, effect=keep)\
        != swap.feedback(state=empty, effect=click)
