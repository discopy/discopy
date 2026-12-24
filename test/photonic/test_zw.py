import math

from discopy.photonic.core.zw import *
from discopy.photonic.core.zw import (
    Add, Create, Divide, Endo, Multiply, Select, W, ZBox)
from discopy.photonic.core.control import DualRail, Mod2
from discopy.photonic.core.diagram import mode, EmbeddingTensor, Swap, Diagram, Mode, Spider, Scalar, Functor
from discopy.photonic.core.truncation import compare_arrays_of_different_sizes
import discopy.photonic.core.zx as zx
from discopy.photonic import modes
import itertools
import pytest
import numpy as np
# Axioms

legs_a_in = range(1, 3)
legs_b_in = range(1, 3)
legs_a_out = range(1, 3)
legs_b_out = range(1, 3)
legs_between = range(1, 3)

# a set of arbitrary functions of i
fs = [
    lambda i: i,
    lambda i: math.factorial(i),
    lambda i: np.exp(i)
]

# get all combinations of legs etc
fs_legs_combinations = list(
    itertools.product(
        fs, legs_a_in, legs_b_in, legs_a_out, legs_b_out, legs_between
    )
)


@pytest.mark.parametrize(
    "fs, legs_a_in, legs_b_in, legs_a_out, legs_b_out, legs_between",
    fs_legs_combinations,
)
def test_spider_fusion(
    fs: int,
    legs_a_in: int,
    legs_b_in: int,
    legs_a_out: int,
    legs_b_out: int,
    legs_between: int
):

    S1_infty_l = ZBox(legs_a_in, legs_a_out + legs_between, fs) @ Id(legs_b_in)

    S1_infty_l = S1_infty_l >> Id(legs_a_out + legs_between + legs_b_in)

    S1_infty_l = S1_infty_l >> Id(legs_a_out) @ ZBox(legs_b_in + legs_between, legs_b_out, fs)

    fn_mult = lambda i: fs(i) * fs(i)

    S1_infty_r = ZBox(legs_a_in + legs_b_in, legs_a_out + legs_b_out, fn_mult)

    assert compare_arrays_of_different_sizes(
        S1_infty_l.to_tensor().eval().array,
        S1_infty_r.to_tensor().eval().array,
    )


@pytest.mark.parametrize("legs", range(1, 3))
def test_Z_conj(legs: int):
    Z_conj_l = ZBox(legs, legs, lambda i: 1j).dagger()
    Z_conj_r = ZBox(legs, legs, lambda i: -1j)

    assert compare_arrays_of_different_sizes(
        Z_conj_l.to_tensor().eval().array,
        Z_conj_r.to_tensor().eval().array,
    )


def test_IndexableAmplitudes():
    f = lambda i: 1j
    assert IndexableAmplitudes(f) == IndexableAmplitudes(f)
    assert IndexableAmplitudes(f) != IndexableAmplitudes(lambda i: 1j)
    assert IndexableAmplitudes(f) != IndexableAmplitudes(f).conjugate()
    assert ZBox(1, 1, lambda i: .5 ** i) != ZBox(1, 1, lambda i: .9 ** i)
    assert ZBox(1, 2) == ZBox(1, 2)
    with pytest.raises(TypeError):
        hash(IndexableAmplitudes(f))


def test_bSym():
    bSym_l = W(2)
    bSym_r = W(2) >> Swap(mode, mode)

    assert compare_arrays_of_different_sizes(
        bSym_l.to_tensor().eval().array,
        bSym_r.to_tensor().eval().array,
    )


def test_bSym_input_dims():
    bSym_l = W(2)
    bSym_r = W(2) >> Swap(mode, mode)

    assert compare_arrays_of_different_sizes(
        bSym_l.to_tensor([5]).eval().array,
        bSym_r.to_tensor([5]).eval().array,
    )


def test_bAso():
    bAso_l = W(2) >> W(2) @ Id(1)
    bAso_r = W(2) >> Id(1) @ W(2)

    assert compare_arrays_of_different_sizes(
        bAso_l.to_tensor().eval().array,
        bAso_r.to_tensor().eval().array,
    )


def test_doubleSWAP():
    swap_l = Swap(mode, mode) >> Swap(mode, mode)
    swap_r = Id(2)

    assert compare_arrays_of_different_sizes(
        swap_l.to_tensor().eval().array,
        swap_r.to_tensor().eval().array,
    )


def test_SWAP_dagger_SWAP():
    swap_l = Swap(mode, mode).dagger()
    swap_r = Swap(mode, mode)

    assert compare_arrays_of_different_sizes(
        swap_l.to_tensor().eval().array,
        swap_r.to_tensor().eval().array,
    )


@pytest.mark.parametrize("k", range(1, 3))
def test_Id_eq(k: int):
    id_l = Id(k)
    id_r = Id(k).dagger()

    assert id_l == id_r


def test_permutation_dagger():
    perm = Diagram.permutation([1, 0], Mode(2))

    assert compare_arrays_of_different_sizes(
        perm.to_tensor().eval().array,
        perm.dagger().to_tensor().eval().array,

    )


def test_permutation_path_dagger():
    perm = Diagram.permutation([1, 0], Mode(2))

    assert compare_arrays_of_different_sizes(
        perm.to_path().array,
        perm.dagger().to_path().array,
    )

@pytest.mark.parametrize("legs", range(1, 3))
def test_Z_eq_IndexableAmplitudes(legs: int):
    f = lambda i: 1
    assert ZBox(legs, legs, f).dagger() == ZBox(legs, legs, f).conjugate()
    assert ZBox(legs, legs, f).dagger() != ZBox(legs, legs, f)


@pytest.mark.parametrize("legs", range(1, 3))
def test_Z_eq(legs: int):
    Z_l = ZBox(legs, legs, [1, 1])
    Z_r = ZBox(legs, legs, [1, 1]).dagger()

    assert Z_l == Z_r


@pytest.mark.parametrize("k", range(1, 3))
def test_Id_dagger_Id(k: int):
    id_l = Id(k).dagger()
    id_r = Id(k)

    assert compare_arrays_of_different_sizes(
        id_l.to_tensor().eval().array,
        id_r.to_tensor().eval().array,
    )


def test_bBa():
    bBa_l = (
        W(2) @ W(2) >> Id(1) @ Swap(mode, mode) @ Id(1) >> W(2).dagger() @ W(2).dagger()
    )
    bBa_r = W(2).dagger() >> W(2)

    assert compare_arrays_of_different_sizes(
        bBa_l.to_tensor().eval().array,
        bBa_r.to_tensor().eval().array,
    )


def test_bId():
    bId_l = W(2) >> Select(0) @ Id(1)
    bId_r = Id(1)

    assert compare_arrays_of_different_sizes(
        bId_l.to_tensor().eval().array,
        bId_r.to_tensor().eval().array,
    )


def test_bZBA():
    from math import factorial

    N = [float(np.sqrt(factorial(i))) for i in range(5)]
    frac_N = [float(1 / np.sqrt(factorial(i))) for i in range(5)]

    bZBA_l = (
            ZBox(1, 2, N) @ ZBox(1, 2, N)
            >> Id(1) @ Swap(mode, mode) @ Id(1)
            >> W(2).dagger() @ W(2).dagger()
            >> Id(1) @ ZBox(1, 1, frac_N)
    )
    bZBA_r = W(2).dagger() >> ZBox(1, 2, lambda i: 1)

    assert compare_arrays_of_different_sizes(
        bZBA_l.to_tensor().eval().array,
        bZBA_r.to_tensor().eval().array,
    )

def test_bZBA_photonic_Spider():
    from math import factorial

    N = [float(np.sqrt(factorial(i))) for i in range(5)]
    frac_N = [float(1 / np.sqrt(factorial(i))) for i in range(5)]

    bZBA_l = (
            ZBox(1, 1, N) @ ZBox(1, 1, N)
            >> Spider(1, 2, Mode(1)) @ Spider(1, 2, Mode(1))
            >> Id(1) @ Swap(mode, mode) @ Id(1)
            >> W(2).dagger() @ W(2).dagger()
            >> Id(1) @ ZBox(1, 1, frac_N)
    )
    bZBA_r = W(2).dagger() >> Spider(1, 2, Mode(1))

    assert compare_arrays_of_different_sizes(
        bZBA_l.to_tensor().eval().array,
        bZBA_r.to_tensor().eval().array,
    )

def test_K0_infty():
    K0_infty_l = Create(4) >> ZBox(1, 2, lambda i: 1)
    K0_infty_r = Create(4) @ Create(4)

    assert compare_arrays_of_different_sizes(
        K0_infty_l.to_tensor().eval().array,
        K0_infty_r.to_tensor().eval().array,
    )


def test_scalar():
    scalar_l = Create(1) >> ZBox(1, 1, [1, 2]) >> Select(1)
    scalar_r = ZBox(0, 0, [2])

    assert compare_arrays_of_different_sizes(
        scalar_l.to_tensor().eval().array,
        scalar_r.to_tensor().eval().array,
    )


def test_scalar_with_IndexableAmplitudes():
    scalar_l = Create(1) >> ZBox(1, 1, lambda i: i) >> Select(1)
    scalar_r = ZBox(0, 0, lambda i: i + 1)

    assert compare_arrays_of_different_sizes(
        scalar_l.to_tensor().eval().array,
        scalar_r.to_tensor().eval().array,
    )


def test_bone():
    bone_l = Create(1) >> Select(0)
    bone_r = Create(0) >> Select(1)

    assert compare_arrays_of_different_sizes(bone_l.to_tensor().eval().array, [0])
    assert compare_arrays_of_different_sizes([0], bone_r.to_tensor().eval().array)


def test_branching():
    branching_l = Create(1) >> W(2)
    branching_r = Create(1) @ Create(0) + Create(0) @ Create(1)

    assert compare_arrays_of_different_sizes(
        branching_l.to_tensor().eval().array,
        branching_r.to_tensor().eval().array,
    )


@pytest.mark.parametrize("k", [1, 2, 3])
def test_normalisation(k: int):
    from math import factorial

    normalisation_l = Create(k) @ ZBox(0, 0, [np.sqrt(factorial(k))])

    normalisation_r = Id(0)
    for _ in range(k):
        normalisation_r = normalisation_r @ Create(1)

    normalisation_r = normalisation_r >> W(k).dagger()

    assert compare_arrays_of_different_sizes(
        normalisation_l.to_tensor().eval().array,
        normalisation_r.to_tensor().eval().array,
    )


# Some lemmas


@pytest.mark.parametrize("k", [1, 2, 3])
def test_lemma_B6(k: int):

    lemma_B6_l = Create(k) >> ZBox(1, 1, lambda i: i + 1)
    lemma_B6_r = Create(k) @ ZBox(0, 0, [k + 1])

    assert compare_arrays_of_different_sizes(
        lemma_B6_l.to_tensor().eval().array,
        lemma_B6_r.to_tensor().eval().array,
    )


def test_w_eq():
    assert W(2) == W(2).dagger().dagger()


def test_create_eq():
    assert Create(2) != Create(1)


def test_select_eq():
    assert Select(2) != Select(1)


def test_lemma_B8():
    lemma_B8_l = (
            Create(1)
            >> ZBox(1, 2, [1, 1])
            >> W(2) @ W(2)
            >> Id(1) @ ZBox(2, 0, [1, 1]) @ Id(1)
    )

    lemma_B8_r = Create(1) >> W(2) >> ZBox(1, 2, [1, 1]) @ ZBox(1, 0, [1, 1])

    assert compare_arrays_of_different_sizes(
        lemma_B8_l.to_tensor().eval().array,
        lemma_B8_r.to_tensor().eval().array,
    )


def test_lemma_B7():
    lemma_B7_l = Id(1) @ W(2).dagger() >> ZBox(2, 0, lambda i: 1)

    lemma_B7_r = (
            W(2) @ Id(2)
            >> Id(1) @ Id(1) @ Swap(mode, mode)
            >> Id(1) @ Swap(mode, mode) @ Id(1)
            >> ZBox(2, 0, lambda i: 1) @ ZBox(2, 0, lambda i: 1)
    )

    assert compare_arrays_of_different_sizes(
        lemma_B7_l.to_tensor().eval().array,
        lemma_B7_r.to_tensor().eval().array,
    )


def test_prop_54():
    prop_54_l = (
            Create(1) @ Id(1)
            >> ZBox(1, 2, lambda i: 1) @ Id(1)
            >> Id(1) @ W(2).dagger()
            >> Id(1) @ W(2)
            >> ZBox(2, 0, lambda i: 1) @ Id(1)
    )

    prop_54_r = (
            Create(1) @ Id(1)
            >> ZBox(1, 2, lambda i: 1) @ Id(1)
            >> Swap(mode, mode) @ Id(1)
            >> W(2) @ W(2) @ W(2)
            >> Id(1) @ ZBox(2, 0, lambda i: 1) @ ZBox(2, 0, lambda i: 1) @ Id(1)
            >> W(2).dagger()
    )

    assert compare_arrays_of_different_sizes(
        prop_54_l.to_tensor().eval().array,
        prop_54_r.to_tensor().eval().array,
    )


# Hong-Ou-Mandel
@pytest.mark.parametrize(
    "postselect_and_prob",
    [
        [1, 1, np.array([0])],
        [2, 0, np.array(np.sqrt(2) * 1j / 2)],
        [0, 2, np.array(np.sqrt(2) * 1j / 2)],
    ],
)
def test_hom(postselect_and_prob: list):
    select_1 = postselect_and_prob[0]
    select_2 = postselect_and_prob[1]
    prob = postselect_and_prob[2]

    Zb_i = ZBox(1, 1, lambda i: (np.sin(0.25 * np.pi) * 1j) ** i)
    Zb_1 = ZBox(1, 1, lambda i: (np.cos(0.25 * np.pi)) ** i)

    beam_splitter = (
        W(2) @ W(2)
        >> Zb_i @ Zb_1 @ Zb_1 @ Zb_i
        >> Id(1) @ Swap(mode, mode) @ Id(1)
        >> W(2).dagger() @ W(2).dagger()
    )

    Hong_Ou_Mandel = (
        Create(1) @ Create(1)
        >> beam_splitter
        >> Select(select_1) @ Select(select_2)
    )

    assert compare_arrays_of_different_sizes(
        Hong_Ou_Mandel.to_tensor().eval().array,
        prob,
    )

def test_DR_X():
    left = Create(1, 0)
    right = zx.X(0, 1) @ Scalar((1/2)**(1/2)) >> DualRail()
    assert np.allclose(right.to_tensor().eval().array, left.to_tensor().eval().array)

def test_DR_X_pi():
    left = Create(0, 1)
    right = zx.X(0, 1, phase=0.5) @ Scalar((1/2)**(1/2)) >> DualRail()
    assert np.allclose(right.to_tensor().eval().array, left.to_tensor().eval().array)

def test_DR_beamsplitter():
    beam_splitter = (
            W(2) @ W(2)
            >> ZBox(1, 1, lambda i: ((1 / 2) ** (1 / 2)) ** i) @ ZBox(1, 1, lambda i: ((1 / 2) ** (1 / 2)) ** i) @ ZBox(
        1, 1, lambda i: ((1 / 2) ** (1 / 2)) ** i) @ ZBox(1, 1, lambda i: (-(1 / 2) ** (1 / 2)) ** i)
            >> Id(1) @ SWAP @ Id(1)
            >> W(2).dagger() @ W(2).dagger()
    )


    left = DualRail() >> beam_splitter
    right = zx.H >> DualRail()
    assert compare_arrays_of_different_sizes((right.to_tensor() >>
                                            EmbeddingTensor(2, 3) @ EmbeddingTensor(2, 3)).eval().array.flatten(),
                                            left.to_tensor().eval().array.flatten())

phases = phases = [0.0, 0.3, 0.6]
@pytest.mark.parametrize("phase", phases)
def test_DR_phase_shift(phase):
    left = DualRail() >> Mode(1) @ modes.Phase(phase).get_kraus()
    right = zx.Z(1, 1, phase=phase) >> DualRail()
    assert np.allclose(right.to_tensor().eval().array, left.to_tensor().eval().array)


def test_w_dagger_to_path():
    assert W(2).dagger().to_path() == W(2).to_path().dagger()
    assert W(2) != ZBox(1, 2, [1, 1])


@pytest.mark.parametrize("amplitudes", [
    np.array([1, 1j]), lambda i: 1j ** i])
def test_zbox_conjugate(amplitudes):
    box = ZBox(1, 1, amplitudes)
    assert np.allclose(
        box.conjugate().truncation([3]).eval().array,
        box.truncation([3]).eval().array.conjugate())


def test_zbox_truncation():
    """Amplitudes past the ones given are zero, and a spider with inputs
    needs their dimensions to be truncated."""
    assert np.allclose(
        ZBox(1, 1, [1, 2]).truncation([4]).eval().array,
        np.diag([1, 2, 0, 0]))
    with pytest.raises(ValueError, match="Input dimensions"):
        ZBox(1, 1, [1, 2]).truncation()


def test_zbox_repr_and_equality():
    assert repr(ZBox(1, 1, [1, 2])) == "photonic.core.zw.ZBox(1, 1, [1, 2])"
    assert repr(ZBox(1, 1, lambda i: i + 1)) == "Z(1, 2, ...)"
    assert ZBox(1, 1, [1, 2]) != ZBox(1, 2, [1, 2])


@pytest.mark.parametrize("state, overlap", [([1, 0], 1), ([0, 1], 0)])
def test_select_a_photon_by_its_internal_state(state, overlap):
    """A single internal state needs no tuple, and selecting a photon in
    an orthogonal internal state has amplitude zero."""
    select = Select(1, internal_states=state)
    assert select.internal_states == (state, )
    created = Create(1, internal_states=[1, 0])
    assert np.isclose(
        (created.inflate(2) >> select.inflate(2)).to_tensor().eval().array,
        overlap)


def test_endo_gradient_of_a_constant():
    from sympy.abc import x
    assert Endo(2).grad(x) == Diagram.Sum((), Mode(1), Mode(1))


def test_arithmetic_boxes_are_real():
    for box in (Add(2), Multiply(), Divide(), Mod2()):
        assert box.conjugate() == box


def test_mod2_dagger_reaches_modes_of_its_parity():
    assert Mod2().dagger().dagger() == Mod2()
    array = Mod2().dagger().to_tensor(input_dims=[2]).eval().array
    assert array.any()
    for (parity, photons), value in np.ndenumerate(array):
        assert not value or photons % 2 == parity


def test_zbox_conjugate_of_a_list():
    box = ZBox(1, 0, [1, 1j])
    assert np.allclose(box.conjugate().amplitudes, [1, -1j])
    assert np.allclose(
        box.conjugate().to_tensor(input_dims=[2]).eval().array,
        box.to_tensor(input_dims=[2]).eval().array.conjugate())


def test_endo_grad_of_a_symbol():
    from sympy.abc import x
    assert Endo(x).grad(x).free_symbols == {x}


def test_zbox_equality_of_truncations_of_different_lengths():
    """Two amplitude lists are equal when they agree once their trailing
    zeros are dropped, which is the truncation case: `[1, 2]` and
    `[1, 2, 0]` are one amplitude list, `[1, 2]` and `[1, 2, 3]` are two,
    which only `is_close` compares by their common prefix (#364)."""
    assert ZBox(1, 1, [1, 2]) == ZBox(1, 1, [1, 2, 0, 0])
    assert ZBox(1, 1, [1, 2, 0]) == ZBox(1, 1, [1, 2])
    assert ZBox(1, 1, [1, 2]) != ZBox(1, 1, [1, 2, 3])
    assert ZBox(1, 1, [1, 2]).is_close(ZBox(1, 1, [1, 2, 3]))
    assert not ZBox(1, 1, [1, 2]).is_close(ZBox(1, 1, [1, 3, 3]))
    assert ZBox(1, 1, [1, 2]) != ZBox(1, 2, [1, 2])
    assert ZBox(1, 1, [1, 2]) != W(2)


def test_w_hash_agrees_with_eq():
    """`W` compares through its setoid, its legs as its boundary and its
    dagger flag, so it hashes as it compares and can be a dict key."""
    assert hash(W(2)) == hash(W(2))
    assert hash(W(2, is_dagger=True)) == hash(W(2).dagger())
    assert hash(W(2)) != hash(W(3))
    for one, other in [(W(2), W(2)), (W(2).dagger(), W(2).dagger())]:
        assert one == other and hash(one) == hash(other)
    assert {W(2), W(2), W(3)} == {W(2), W(3)}


def test_zbox_is_a_setoid():
    """`ZBox` equality is an equivalence relation, so a box hashes as its
    one-layer diagram does: `[1, 2]` used to equal both `[1, 2, 3]` and
    `[1, 2, 4]`, which are unequal, and so had no hash (#364)."""
    one, two, three = ZBox(1, 1, [1, 2]), ZBox(1, 1, [1, 2, 3]), \
        ZBox(1, 1, [1, 2, 4])
    assert one != two and one != three and two != three
    assert hash(one) == hash(ZBox(1, 1, [1, 2, 0]))
    assert one == one >> Id(mode) and hash(one) == hash(one >> Id(mode))
    assert {one: 1}[ZBox(1, 1, [1.0, 2.0])] == 1


def test_zbox_equality_is_reflexive_on_nan_amplitudes():
    """The tolerant comparison is `np.allclose`'s, under which a NaN is
    unequal to itself; the equality of a `ZBox` is exact, so a box with a
    NaN amplitude is equal to itself and to nothing else (#364)."""
    inf, nan = float("inf"), float("nan")
    assert not compare_arrays_of_different_sizes([1, nan], [1, 2])
    assert not compare_arrays_of_different_sizes([1, nan], [1, nan])
    assert ZBox(1, 1, [1, nan]) == ZBox(1, 1, [1, nan])
    assert ZBox(1, 1, [1, nan]) != ZBox(1, 1, [1, 2])
    assert ZBox(1, 1, [complex(nan, 1)]) != ZBox(1, 1, [complex(nan, 2)])
    assert ZBox(1, 1, [complex(1, nan)]) == ZBox(1, 1, [complex(1, nan)])
    assert not ZBox(1, 1, [1, nan]).is_close(ZBox(1, 1, [1, nan]))
    assert compare_arrays_of_different_sizes([1, inf], [1, inf])
    assert not compare_arrays_of_different_sizes([1, inf], [1, -inf])
    assert ZBox(1, 1, [1, inf]) == ZBox(1, 1, [1, inf])


def test_functor_with_a_dict_ar_map_on_w():
    """The `Functor` of a diagram with a `W` in a dict `ar_map` looks the box
    up by hash, so an unhashable `W` used to raise rather than map."""
    image = W(2) >> Swap(mode, mode)
    functor = Functor(ob_map={mode: mode}, ar_map={W(2): image},
                      cod=Diagram)
    assert functor(W(2)) == image
    assert functor(W(2) >> Id(2)) == image
    assert compare_arrays_of_different_sizes(
        functor(W(2)).to_tensor().eval().array,
        W(2).to_tensor().eval().array)


def test_legless_zbox_reads_its_first_amplitude():
    """A `ZBox` with no legs has no index to carry its amplitudes, so it is
    the first of them, which is how `zw`'s axioms write a scalar — see
    `test_scalar` and `test_lemma_B6` — and the only reading total on an
    infinite amplitude list. The list branch of the truncation was missing
    that index, `np.array([amplitudes])` holding one entry only when the
    amplitudes are a bare number, so `ZBox(0, 0, [1, 1])` raised `cannot
    reshape array of size 2 into shape ()`."""
    for amplitudes, value in [(5, 5), ([2], 2), ([1, 1], 1), ([0, 2], 0)]:
        array = ZBox(0, 0, amplitudes).to_tensor().eval().array
        assert array.shape == ()
        assert np.allclose(array, value)
    assert np.allclose(
        ZBox(0, 0, lambda i: i + 1).to_tensor().eval().array, 1)


def test_zbox_state_carries_every_amplitude():
    """A spider is symmetric under bending its legs, so `ZBox(0, 1, f)`
    meets an effect as its transpose `ZBox(1, 0, f)` meets a state, and
    `ZBox(0, 1, f) >> ZBox(1, 0, g)` sums `f(i)g(i)` over the whole list."""
    def value(dgrm):
        return dgrm.to_tensor().eval().array

    state, effect = ZBox(0, 1, [1, 2, 3]), ZBox(1, 0, [1, 2, 3])
    for n in range(3):
        assert np.isclose(value(state >> Select(n)), n + 1)
        assert np.isclose(value(Create(n) >> effect), n + 1)
    assert np.isclose(value(state >> ZBox(1, 0, [1, 1, 1])), 6)
    assert np.isclose(value(ZBox(0, 2, [1, 2, 3]) >> Select(2) @ Select(2)), 3)


def test_endo_keeps_a_scalar_its_backend_owns():
    """#652: `complex` reads a tensor as a scalar and detaches it, so a
    scalar the backend owns is kept as it is, and conjugated in that
    backend rather than through `complex.conjugate`."""
    torch = pytest.importorskip("torch")
    from discopy.matrix import backend
    t = torch.tensor(.5, dtype=torch.complex128, requires_grad=True)
    endo = Endo(t)
    assert endo.scalar is t
    assert endo.conjugate().scalar.requires_grad
    assert torch.equal(endo.dagger().scalar.detach(), t.conj().detach())
    with backend("pytorch"):
        array = endo.to_path().array
        assert array.requires_grad
        array.abs().sum().backward()
    assert t.grad is not None
    assert Endo(t) == Endo(t.clone()) and len({Endo(t), Endo(t.clone())}) == 1
    assert Endo(.5).scalar == .5 and Endo(.5).conjugate() == Endo(.5)


def test_zbox_fuses_merged_photons():
    # each W[::-1] outputs a numpy dimension, which the spider must accept
    merged = Create(1, 1, 1, 1) >> W(2).dagger() @ W(2).dagger()
    array = (merged >> ZBox(2, 1, lambda _: 1)).to_tensor().eval().array
    assert np.allclose(array, [0, 0, 2])


@pytest.mark.parametrize("create", [
    Create(1, 1, internal_states=([1, 0], [0, 1])), Create(2), Create()])
def test_create_loads_its_own_tree(create):
    from discopy.utils import dumps, loads
    assert loads(dumps(create)) == create


def test_zbox_tree():
    from discopy.utils import dumps, loads
    for box in (ZBox(1, 2), ZBox(1, 2).dagger(), ZBox(2, 1)):
        assert loads(dumps(box)) == box
    assert ZBox(1, 2).dagger() == ZBox(2, 1)
    with pytest.raises(TypeError, match="callable"):
        dumps(ZBox(0, 1, lambda i: i))
