# -*- coding: utf-8 -*-
from discopy.utils import AxiomError
from pytest import raises

from discopy.quantum import *
from discopy.quantum.channel import *
from discopy.quantum import circuit, gates


def test_CQ():
    assert C(Dim(2, 3)).l == C(Dim(2, 3)).r == C(Dim(3, 2))


def test_Channel():
    dim = C(Dim(2))
    assert Channel.id(C(Dim(2, 2)))\
        == Channel.id(C()).tensor(Channel.id(dim), Channel.id(dim))
    assert Channel.id(C()) + Channel.id(C()) == Channel(2, C(), C())
    with raises(AxiomError):
        Channel.id(C()) + Channel.id(dim)
    assert Channel.id(dim).then(Channel.id(dim), Channel.id(dim)) == Channel.id(dim)
    assert Channel.id(dim).dagger() == Channel.id(dim)
    assert Channel.swap(dim, C()) == Channel.id(dim)
    assert Channel.cups(C(), C()) == Channel.caps(C(), C()) == Channel.id(C())
    assert Channel.id(C()).tensor(Channel.id(C()), Channel.id(C())).array == 1


def test_Functor():
    f = circuit.Box("f", circuit.Ty(), circuit.Ty(), data=[1])
    functor = Functor({}, {}, dtype=complex)
    assert functor(f) == Channel[Tensor[complex]]([1], CQ(), CQ())
    assert functor(sqrt(4)) == Channel[Tensor[complex]]([4], CQ(), CQ())


def test_Channel_measure():
    import numpy as np
    array = np.zeros((2, 2, 2, 2, 2))
    array[0, 0, 0, 0, 0] = array[1, 1, 1, 1, 1] = 1
    assert np.all(Channel.measure(Dim(2), destructive=False).array == array)
    assert Channel.encode(Dim(1)) == Channel.measure(Dim(1)) == Channel.id(C())
    assert Channel.measure(Dim(2, 2))\
        == Channel.measure(Dim(2)) @ Channel.measure(Dim(2))
    array = np.zeros((3, 3, 3))
    for i in range(3):
        array[i, i, i] = 1
    assert np.all(Channel.measure(Dim(3)).array == array)


def test_CQ_str():
    assert str(C(Dim(2))) == "C(Dim(2))"
    assert str(Q(Dim(2))) == "Q(Dim(2))"
    assert str(C(Dim(2)) @ Q(Dim(3))) == "C(Dim(2)) @ Q(Dim(3))"
    assert str(CQ()) == "CQ()"


def test_Channel_dtype_is_preserved():
    dim = C(Dim(2))
    assert Channel[Tensor[float]].cups(dim, dim).dtype == float
    assert Channel[Tensor[float]].discard(Q(Dim(2))).dtype == float


def test_Channel_discard():
    from discopy import compact
    K, X, Y = Channel[compact.Diagram], compact.Ty("X"), compact.Ty("Y")
    effect = compact.Diagram.cups(X @ Y, (X @ Y).r)
    assert K.discard(Q(X @ Y)).inside == effect
    assert K.merge(Q(X @ Y), 0).inside == effect.dagger()
    with raises(TypeError, match="no classical wires"):
        K.noise(C(X) @ Q(Y))


def test_Channel_tensor():
    left, right = Channel.measure(Dim(2)), Channel.id(C(Dim(3)) @ Q(Dim(2)))
    result = left @ right
    assert result.dom == left.dom @ right.dom
    assert result.cod == left.cod @ right.cod
    assert result.array.shape == \
        result.dom.to_dim().inside + result.cod.to_dim().inside
    assert Channel.id(left.dom) @ Channel.id(right.dom)\
        == Channel.id(left.dom @ right.dom)
    assert (left @ right).then(
        Channel.id(left.cod) @ Channel.id(right.cod)) == left @ right


def test_Measure_override_bits_evaluates():
    import numpy as np
    from discopy.quantum import Measure
    channel = Measure(override_bits=True).eval(mixed=True)
    assert channel.dom == C(Dim(2)) @ Q(Dim(2)) and channel.cod == C(Dim(2))
    assert np.allclose(channel.array, np.tensordot(
        np.ones(2), Channel.measure(Dim(2)).array, 0))


def test_CQ_hash():
    from discopy.tensor import Dim
    assert {CQ(Dim(2)): 42}[CQ(Dim(2))] == 42


def test_Channel_then_unbiased():
    """ Composing several channels folds Channel.then, not Matrix.then. """
    channel = Channel(list(range(16)), Q(Dim(2)), Q(Dim(2)))
    assert channel.then() == channel
    with raises(TypeError):
        channel.then(None)
    assert channel.then(channel, channel) == channel >> channel >> channel
    assert Channel[Tensor[float]].ar is Channel[Tensor[float]]


def test_Channel_then_checks_classical_and_quantum():
    with raises(AxiomError):
        Channel.id(Q(Dim(2))) >> Channel.id(C(Dim(2, 2)))


def test_CQ_repr():
    import discopy
    for cq in [CQ(), C(Dim(2)), C(Dim(2)) @ Q(Dim(3, 4))]:
        assert eval(repr(cq), {"quantum": discopy.quantum, "Dim": Dim}) == cq


def test_tree():
    from discopy.utils import dumps, loads
    for term in (CQ(), C(Dim(2)) @ Q(Dim(2, 3)),
                 (Ket(0) >> H >> Measure()).eval(mixed=True),
                 Channel.id(Q(Dim(2)))):
        assert loads(dumps(term)) == term
    tree = CQ().to_tree() | {"quantum": {"factory": "cat.Ob", "name": "x"}}
    with raises(TypeError, match="Expected hypergraph.Dim"):
        CQ.from_tree(tree)


def test_Channel_CQ_structure():
    x, bit = CQ(Dim(2), Dim(3)), C(Dim(2))
    assert Channel.twist(x) == Channel.single(Tensor.id(Dim(2)))\
        @ Channel.double(Tensor.id(Dim(3)))
    spiders = Channel.spiders(1, 2, x)
    assert (spiders.dom, spiders.cod) == (x, x @ x)
    assert spiders == Channel.single(Tensor.spiders(1, 2, Dim(2)))\
        @ Channel.double(Tensor.spiders(1, 2, Dim(3)))
    copy, merge = Channel.copy(bit, 2), Channel.merge(bit, 2)
    assert (copy.dom, copy.cod, merge.dom, merge.cod) == (bit, bit @ bit, bit @ bit, bit)
    assert copy == Channel.single(Tensor.copy(Dim(2), 2))
    assert copy >> merge == Channel.single(
        Tensor.copy(Dim(2), 2) >> Tensor.merge(Dim(2), 2))
    trace = Channel.id(x @ x).trace(mem=x)
    assert (trace.dom, trace.cod) == (x, x)
    assert trace == Channel.id(x) @ Channel(2 * 3 * 3, CQ(), CQ())
    f = Channel.single(Tensor[complex](range(16), Dim(2, 2), Dim(2, 2)))
    assert f.trace(mem=bit) == Channel.single(f.to_tensor().trace())
    assert f.trace(mem=bit, left=True)\
        == Channel.single(f.to_tensor().trace(left=True))
    for positional in (lambda f: f.trace(), lambda f: f.trace(1, mem=x)):
        with raises(TypeError):
            positional(Channel.id(x @ x))
    with raises(AxiomError):
        Channel.id(x).trace(mem=Q(Dim(2)))


def test_Channel_over_hypergraph_evaluates_as_over_tensors():
    from discopy import hypergraph, tensor
    x, y = hypergraph.Ty("x"), hypergraph.Ty("y")
    f, g = hypergraph.Box("f", x, x @ x), hypergraph.Box("g", y, x @ y)
    F = tensor.Functor(
        {x: 2, y: 3}, {f: [1j, 2, 3, -1j, 0, 1, 2j, 5],
                       g: [1j * i - i % 4 for i in range(18)]},
        dtype=complex)
    D, T = Channel[hypergraph.Diagram], Channel
    double = lambda t: T(
        t @ t.conjugate(), Q(t.dom), Q(t.cod))
    for free, concrete in [
            (D.discard(C(x) @ Q(x @ y)), T.discard(C(Dim(2)) @ Q(Dim(2, 3)))),
            (D.double(f) @ D.encode(x), double(F(f)) @ T.encode(Dim(2))),
            (D.copy(D.ob(x, x)) >> D.swap(D.ob(x, x), D.ob(x, x)),
             T.copy(CQ(Dim(2), Dim(2))) >> T.swap(*2 * [CQ(Dim(2), Dim(2))])),
            (D.double(f) >> D.discard(Q(x)) @ D.measure(x),
             double(F(f)) >> T.discard(Q(Dim(2))) @ T.measure(Dim(2))),
            (D.cups(D.ob(x, x @ x), D.ob(x, x @ x)),
             T.cups(*2 * [CQ(Dim(2), Dim(2, 2))])),
            (D.measure(y) @ D.double(g) @ D.encode(x),
             T.measure(Dim(3)) @ double(F(g)) @ T.encode(Dim(2)))]:
        assert F(free.to_tensor()) == concrete.to_tensor()


def test_Channel_from_tree_converts_old_trees():
    import numpy as np
    from discopy.utils import dumps, loads
    x = Q(Dim(2, 2))
    old = np.arange(256).reshape(8 * (2, )) * (1 + 1j)
    tree = {"factory": "quantum.channel.Channel",
            "array": list(old.reshape(-1)),
            "dom": x.to_tree(), "cod": x.to_tree()}
    channel = Channel.from_tree(tree)
    assert np.all(channel.array == old.transpose(0, 1, 3, 2, 4, 5, 7, 6))
    assert channel.to_tree()["convention"] == "diagrammatic"
    assert loads(dumps(channel)) == channel


def test_load_real_channel():
    import json
    import numpy as np
    from discopy.utils import dumps, loads
    old = np.arange(36, dtype=float).reshape(2, 3, 2, 3)
    tree = {"factory": "quantum.channel.Channel[float]",
            "array": old.flatten().tolist(),
            "dom": CQ().to_tree(), "cod": Q(Dim(2, 3)).to_tree()}
    channel = loads(json.dumps(tree))
    assert type(channel) is Channel[Tensor[float]]
    assert np.array_equal(channel.array, old.transpose(0, 1, 3, 2))
    assert loads(dumps(channel)) == channel
    with raises(TypeError):
        Channel[float]


def test_load_channel_with_unmirrored_inside():
    import json
    from discopy import hypergraph
    from discopy.utils import dumps, loads
    x = hypergraph.Ty("x", "y")
    D = Channel[hypergraph.Diagram]
    wires = x @ x
    f = hypergraph.Box("f", wires, wires)
    tree = {"factory": "quantum.channel.Channel[hypergraph.Diagram]",
            "inside": f.to_tree(),
            "dom": Q(x).to_tree(), "cod": Q(x).to_tree()}
    channel = loads(json.dumps(tree))
    mirror = x @ D.reverse(x)
    assert channel.inside == mirror.dagger() >> f >> mirror
    assert loads(dumps(channel)) == channel


def test_functor_keeps_the_dagger_and_rotation_of_a_mixed_box():
    """ Both evaluated to the box, S1-b of #1072. """
    f = circuit.Box("f", bit, bit @ bit, data=list(range(1, 9)))
    entries = lambda box: box.eval(mixed=True).array.ravel().real.tolist()
    assert entries(f.dagger()) == [1, 5, 2, 6, 3, 7, 4, 8]
    assert entries(f.r) == [1, 5, 3, 7, 2, 6, 4, 8]


def test_functor_keeps_the_imaginary_part_by_default():
    """ It was cast to float, S1-e of #1072. """
    F = Functor({}, {}, dom=circuit.Circuit)
    assert F(gates.S) == gates.S.eval(mixed=True)


def test_a_mixed_box_is_not_the_pure_one():
    """ Their equality ignored it, S1-a of #1072. """
    f, g = (circuit.Box(
        "f", qubit, qubit, data=[1, 0, 0, 1j], is_mixed=is_mixed)
        for is_mixed in (False, True))
    assert f != g and len({f, g}) == 2


def test_boxes_with_args_compare_their_mixedness():
    def feedback(is_mixed):
        return circuit.Box(
            "f", qubit @ qubit.d, qubit @ qubit, data=list(range(16)),
            is_mixed=is_mixed).feedback()

    pure, mixed = feedback(False), feedback(True)
    assert pure != mixed and pure.to_hypergraph() != mixed.to_hypergraph()
    assert pure.to_hypergraph() == feedback(False).to_hypergraph()


def test_mixed_box_with_data_on_a_qubit():
    """ Its data was read as one axis per wire, not as its channel. """
    data = list(range(8))
    box = circuit.Box("M", qubit, bit, data=data, is_mixed=True)
    channel = Channel(data, Q(Dim(2)), C(Dim(2)))
    assert box.eval() == channel and box.dagger().eval() == channel.dagger()
    assert box.rotate().eval() == channel.transpose()


def test_pure_box_with_no_wires_is_squared():
    s = circuit.Box(
        "s", circuit.Ty(), circuit.Ty(), data=[1j], is_mixed=False)
    c = s @ gates.Ket(0)
    assert c.eval(mixed=True) == Channel.double(c.eval())
