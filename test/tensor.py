import pytest

pytest.importorskip("tensornetwork")

import zlib
import itertools

import numpy as np
import tensornetwork as tn
from hypothesis import find, given, settings, strategies as st
from pytest import raises

from discopy.utils import AxiomError, dumps, loads
from discopy.tensor import *
from discopy import compact, hypergraph, pivotal, rigid
from discopy.lambek import pregroup


def test_backend():
    pytest.importorskip("jax")
    pytest.importorskip("torch")
    import jax.numpy
    import torch
    assert isinstance(Tensor.id().array, np.ndarray)
    with backend("jax"):
        assert isinstance(Tensor.id().array, jax.numpy.ndarray)
        with backend("pytorch"):
            assert isinstance(Tensor.id().array, torch.Tensor)
        assert isinstance(Tensor.id().array, jax.numpy.ndarray)
    assert isinstance(Tensor.id().array, np.ndarray)


def test_Dim():
    with raises(TypeError):
        Dim("a")
    with raises(ValueError):
        Dim(-1)
    dim = Dim(2, 3)
    assert Dim(1) @ dim == dim @ Dim(1) == dim
    assert Dim(1).tensor(*(Dim(2, 3), Dim(4), Dim(1))) == Dim(2, 3, 4)
    assert dim[:1] == Dim(3, 2)[1:] == Dim(2)
    assert dim[0] == Dim(3, 2)[1]
    assert dim.inside[0] == 2
    assert repr(Dim(1, 2, 3)) == str(dim) == "Dim(2, 3)"
    assert {dim: 42}[dim] == 42
    assert Dim(2, 3, 4).r == Dim(4, 3, 2)
    assert loads(dumps(dim)) == dim and loads(dumps(Dim())) == Dim() == Dim(1)


def test_Dim_unwind():
    f = Box("f", Dim(2), Dim(2), [1, 0, 0, 1])
    assert Dim(2).unwind() == Dim(2)
    assert f.to_hypergraph().to_diagram() == f
    assert (f @ f).foliation().inside == (Diagram.Layer(f, f), )
    assert (f >> f).simplify() == f >> f


def test_Tensor():
    assert Tensor([1], Dim(1), Dim(1))
    m = Tensor([0, 1, 1, 0], Dim(2), Dim(2))
    assert repr(m) == str(m)\
        == "Tensor[int]([0, 1, 1, 0], dom=Dim(2), cod=Dim(2))"
    u = Tensor([1, 0, 0, 0], Dim(2), Dim(2))
    v = Tensor([0, 0, 0, 1], Dim(2), Dim(2))
    assert u + v == Tensor.id(Dim(2))
    with raises(TypeError):
        u + [0, 0, 0, 1]
    with raises(AxiomError):
        u + u @ Tensor([1, 0], Dim(1), Dim(2))
    with raises(TypeError):
        u >> Dim(2)
    arr = np.array([1, 0, 0, 1, 0, 1, 1, 0]).reshape((2, 2, 2))
    m = Tensor(arr, Dim(2, 2), Dim(2))
    assert m == m and np.all(m.array == arr)
    m = Tensor([0, 1, 1, 0], Dim(2), Dim(2))
    assert Tensor.id(Dim(2)).then(*(m, m)) == m >> m.dagger()


def test_Spider_array():
    d = Dim(2)
    assert (Spider(1, 2, d).array == Tensor.spiders(1, 2, d).array).all()
    with raises(NotImplementedError):
        Spider(1, 1, d, .5).eval()
    with raises(NotImplementedError):
        (Spider(1, 2, d) >> Spider(2, 1, d, .5)).to_tn()


def test_Spider_to_tn():
    d = Dim(2)
    tensor = Spider(1, 1, d) >> Spider(1, 2, d) >> Spider(2, 0, d)
    result = tn.contractors.auto(*tensor.to_tn()).tensor
    assert all(result == np.array([1, 1]))


def test_Spider_to_tn_pytorch():
    pytest.importorskip("torch")
    try:
        with backend("pytorch") as np:
            tn.set_default_backend("pytorch")
            from torch import float64

            d = Dim(2)

            alice = Box[float64]("Alice", Dim(1), d,
                        np.array([1., 2.]).requires_grad_(True))
            tensor = alice >> Spider[float64](1, 2, d) >> \
                     Spider[float64](2, 0, d)
            result = tn.contractors.auto(*tensor.to_tn()).tensor
            assert result.item() == 3
    finally:
        tn.set_default_backend("numpy")


def test_Tensor_cups():
    assert np.all(Tensor.cups(Dim(2), Dim(2)).array == np.identity(2))
    with raises(TypeError):
        Tensor.cups(Dim(2), 2)
    with raises(TypeError):
        Tensor.cups(2, Dim(2))
    with raises(AxiomError):
        Tensor.cups(Dim(3), Dim(2))


def test_Tensor_cup_factory_nests_compound_dims():
    x = Dim(2, 3)
    nested = np.einsum("ad,bc->abcd", np.identity(2), np.identity(3))
    assert np.all(Tensor.Cup(x, x.r).array == nested)
    assert Tensor.Cup(x, x.r) == Tensor.cups(x, x.r)
    assert np.all(Tensor.caps(x, x.l).array == nested)


def test_Tensor_caps():
    assert np.all(Tensor.caps(Dim(2), Dim(2)).array == np.identity(2))
    with raises(TypeError):
        Tensor.caps(Dim(2), 2)
    with raises(TypeError):
        Tensor.caps(2, Dim(2))
    with raises(AxiomError):
        Tensor.caps(Dim(3), Dim(2))


def test_Tensor_transpose():
    assert Tensor.caps(Dim(2), Dim(2)).transpose()\
        == Tensor.cups(Dim(2), Dim(2))


@pytest.mark.parametrize("name", ["pytorch", "jax"])
def test_Tensor_transpose_on_backend(name):
    pytest.importorskip({"pytorch": "torch"}.get(name, name))
    t = lambda: Tensor(list(range(12)), Dim(2, 3), Dim(2))
    run = lambda: [t().r.array.tolist(), t().l.array.tolist()]
    expected = run()
    with backend(name):
        assert run() == expected


def test_Tensor_conjugate():
    assert Tensor[complex]([1j], Dim(1), Dim(1)).conjugate().array == -1j


def test_Tensor_tensor():
    assert Tensor.tensor(Tensor.id(Dim(2))) == Tensor.id(Dim(2))

    assert Tensor.id(Dim(2)) @ Tensor.id(Dim(3)) == Tensor.id(Dim(2, 3))

    v = Tensor([1, 0], Dim(1), Dim(2))
    assert v @ v == Tensor([1, 0, 0, 0], dom=Dim(1), cod=Dim(2, 2))
    assert v @ v.dagger() == v << v.dagger()

    x, y = hypergraph.Ty("x"), hypergraph.Ty("y")
    f, g = hypergraph.Box("f", x, x), hypergraph.Box("g", y, y)
    ob, ar = {x: 2, y: 3}, {f: [1, 0, 0, 1], g: list(range(9))}
    F = Functor(ob, ar)
    assert F(f) @ F(g) == F(f @ g)


def test_tensor_swap():
    f = Tensor([1, 0, 0, 1], Dim(2), Dim(2))
    g = Tensor(list(range(9)), Dim(3), Dim(3))
    swap = Tensor.swap(Dim(2), Dim(3))
    assert f @ g >> swap == swap >> g @ f


def test_tensor_spiders():
    with raises(NotImplementedError):
        Tensor.spiders(1, 2, Dim(3), [0.5])


def test_Functor_repr():
    x = hypergraph.Ty("x")
    F = Functor({x: 2}, {}, dom=hypergraph.Diagram, dtype=bool)
    assert repr(F) ==\
        "tensor.Functor(ob_map={hypergraph.Ty(hypergraph.Wire('x')): 2}, "\
        "ar_map={}, dom=hypergraph.Diagram, dtype=bool)"


def test_Functor_call():
    x, y = hypergraph.Ty("x"), hypergraph.Ty("y")
    f, g = hypergraph.Box("f", x @ x, y), hypergraph.Box("g", y, hypergraph.Ty())
    ob = {x: 2, y: 3}
    ar = {f: list(range(2 * 2 * 3)), g: list(range(3))}
    F = Functor(ob, ar)
    assert list(F(f >> g).array.flatten()) == [5.0, 14.0, 23.0, 32.0]
    assert list(F(g.transpose(left=True)).array.flatten()) == [0.0, 1.0, 2.0]
    with raises(TypeError):
        F("Alice")
    assert Functor(ob_map={x: Dim(2, 3)}, ar_map=None)(x) == Dim(2, 3)


@pytest.mark.parametrize(
    "module", [rigid, pivotal, compact, hypergraph, pregroup],
    ids=lambda module: module.__name__)
def test_Functor_bends_a_compound_image_as_a_diagram_does(module):
    n, s = module.Ty("n"), module.Ty("s")
    Alice, Bob = module.Box("Alice", s[:0], n), module.Box("Bob", s[:0], n)
    loves = module.Box("loves", s[:0], n.r @ s @ n.l)
    F = Functor({n: Dim(2, 3), s: Dim(1)}, {
        Alice: list(range(6)), loves: list(range(36)),
        Bob: list(range(6, 0, -1))}, dom=module.Diagram, dtype=int)
    cup, cap = module.Cup(n, n.r), module.Cap(n, n.l)
    pairing = Tensor[int].spiders(2, 0, F(n)) if n.r == n\
        else Tensor[int].cups(F(n), F(n.r))
    assert F(cup) == F(module.Id(n @ n.r) >> cup) == pairing
    assert F(cap) == F(cap >> module.Id(n @ n.l))
    sentence = Alice @ loves @ Bob >> cup @ s @ module.Cup(n.l, n)
    assert F(sentence) == F(Alice) @ F(loves) @ F(Bob)\
        >> F(cup) @ F(s) @ F(module.Cup(n.l, n))


@pytest.mark.parametrize(
    "module", [rigid, pivotal, compact, hypergraph, pregroup],
    ids=lambda module: module.__name__)
@pytest.mark.parametrize("image", [Dim(2, 3), Dim(2, 2)], ids=repr)
def test_Functor_rotates_a_compound_image_as_a_diagram_does(module, image):
    n, m = module.Ty("n"), module.Ty("m")
    g = module.Box("g", n, n @ m)
    size = int(np.prod(image.inside))
    F = Functor({n: image, m: Dim(2)}, {g: list(range(2 * size * size))},
                dom=module.Diagram, dtype=int)
    for left in (False, True):
        rotation = g.l if left else g.r
        assert (F(rotation).dom, F(rotation).cod)\
            == (F(rotation.dom), F(rotation.cod))
        assert F(rotation) == F(module.Id(rotation.dom) >> rotation)\
            == F(g.transpose(left=left))


def test_Functor_maps_Dim_with_its_ob_map():
    f = Box("f", Dim(2), Dim(2), [0, 1, 1, 0])
    F = Functor({Dim(2): Dim(3)}, {f: list(range(9))}, dom=Diagram)
    assert F(Dim(2)) == Dim(3) and F(Dim(2, 2)) == Dim(3, 3)
    assert F(Dim(1)) == Dim(1)
    assert F(f) == F(f >> Diagram.id(Dim(2)))\
        == Tensor[float](list(range(9)), Dim(3), Dim(3))


def test_Functor_call_opt_einsum_missing(monkeypatch):
    """ opt_einsum is not a declared dependency: contracting past
    ``MAX_EINSUM_INDICES`` without it installed should raise a helpful
    ``ImportError`` rather than crash with no explanation. """
    import sys
    import discopy.config
    monkeypatch.setattr(discopy.config, "MAX_EINSUM_INDICES", 0)
    monkeypatch.setitem(sys.modules, "opt_einsum", None)
    x, y = hypergraph.Ty("x"), hypergraph.Ty("y")
    f, g = hypergraph.Box("f", x @ x, y), hypergraph.Box("g", y, hypergraph.Ty())
    F = Functor({x: 2, y: 3}, {f: list(range(2 * 2 * 3)), g: list(range(3))})
    with raises(ImportError, match="opt_einsum"):
        F(f >> g)


def test_Functor_call_opt_einsum_other_import_error(monkeypatch):
    """ A broken opt_einsum install failing on an unrelated import must not
    be misdiagnosed as opt_einsum being absent. """
    import builtins
    import discopy.config
    monkeypatch.setattr(discopy.config, "MAX_EINSUM_INDICES", 0)
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "opt_einsum":
            raise ImportError("broken", name="not_opt_einsum")
        return real_import(name, *args, **kwargs)
    monkeypatch.setattr(builtins, "__import__", fake_import)
    x, y = hypergraph.Ty("x"), hypergraph.Ty("y")
    f, g = hypergraph.Box("f", x @ x, y), hypergraph.Box("g", y, hypergraph.Ty())
    F = Functor({x: 2, y: 3}, {f: list(range(2 * 2 * 3)), g: list(range(3))})
    with raises(ImportError, match="broken"):
        F(f >> g)


def test_Functor_swap():
    x, y = hypergraph.Ty("x"), hypergraph.Ty("y")
    f, g = hypergraph.Box("f", x, x), hypergraph.Box("g", y, y)
    F = Functor({x: 2, y: 3}, {f: [1, 2, 3, 4], g: list(range(9))})
    assert F(f @ g >> hypergraph.Swap(x, y)) == \
           F(hypergraph.Swap(x, y) >> g @ f)


def test_AxiomError():
    m = Tensor([1, 0, 0, 1, 0, 1, 1, 0], Dim(2, 2), Dim(2))
    with raises(AxiomError) as err:
        m >> m


def test_Functor_sum():
    x, y = hypergraph.Ty("x"), hypergraph.Ty("y")
    f = hypergraph.Box("f", x, y)
    F = Functor({x: 1, y: 2}, {f: [1, 0]})
    assert F(f + f) == F(f) + F(f)


def test_Tensor_radd():
    m = Tensor([1, 0, 0, 1, 0, 1, 1, 0], Dim(2, 2), Dim(2))
    assert 0 + m == m


def test_Tensor_iter():
    v = Tensor([0, 1], Dim(1), Dim(2))
    assert list(v) == [0, 1]
    s = Tensor([1], Dim(1), Dim(1))
    with raises(TypeError):
        # how does one iterate over a scalar?
        list(s)


def test_Tensor_subs():
    import sympy
    from sympy.abc import x
    s = Tensor[sympy.Expr]([x], Dim(1), Dim(1))
    assert s.subs(x, 1).array == 1


def test_symbolic_eval_is_functorial():
    sympy = pytest.importorskip("sympy")
    from sympy.abc import x, y
    f = Box("f", Dim(2), Dim(2), [x, 0, 0, y])
    F = lambda diagram: diagram.eval(dtype=sympy.Expr)
    assert F(f >> f) == F(f) >> F(f)
    n, s = compact.Ty("n"), compact.Box("s", compact.Ty(), compact.Ty())
    G = Functor({n: Dim(2)}, {s: [x]}, dom=compact.Diagram, dtype=sympy.Expr)
    loop = compact.Cap(n, n.r) >> compact.Cup(n, n.r)
    assert G(loop @ s) == Tensor[sympy.Expr]([2 * x], Dim(1), Dim(1))


def test_Functor_pytorch_keeps_float32():
    torch = pytest.importorskip("torch")
    x = hypergraph.Ty("x")
    g = hypergraph.Box("g", x, x)
    with backend("pytorch"):
        F = Functor(
            {x: 2}, {g: torch.ones(2, 2, dtype=torch.float32)}, dtype=None)
        assert F(g >> g).array.dtype == torch.float32


def test_Diagram_cups_and_caps():
    with raises(AxiomError):
        Diagram.cups(Dim(2), Dim(3))


def test_Diagram_swap():
    x, y, z = Dim(2), Dim(3), Dim(4)
    assert Diagram.swap(x, y @ z) == \
        (Swap(x, y) @ Id(z)) >> (Id(y) @ Swap(x, z))


def test_Diagram_eval_plumbing_has_the_dtype_of_the_identity():
    x = Dim(2)
    swap, identity = Diagram.swap(x, x), Diagram.id(x @ x)
    assert identity.eval() == (swap >> swap).eval() == Tensor[float].id(x @ x)
    assert swap.eval() == (swap >> swap >> swap).eval() \
        == Tensor[float].swap(x, x)
    assert Diagram.spiders(1, 2, x).eval() == Tensor[float].spiders(1, 2, x)


@pytest.mark.parametrize("dtype", [int, bool, float, complex])
def test_subscripted_Diagram_plumbing_keeps_dtype(dtype):
    x, y = Dim(2), Dim(3)
    D, T = Diagram[dtype], Tensor[dtype]
    swap = D.swap(x, x)
    assert swap.eval() == swap.to_map().eval() == T.swap(x, x)
    assert (swap >> swap).eval() == (swap >> swap).to_map().eval()\
        == D.id(x @ x).eval() == T.id(x @ x)
    assert D.id(x @ x) >> swap == swap == swap >> D.id(x @ x)
    assert D.swap(x @ y, x).eval() == T.swap(x @ y, x)
    assert D.permutation([1, 0], [x, y]).eval()\
        == D.permutation([1, 0], [x, y]).to_map().eval()\
        == T.permutation([1, 0], [x, y])
    assert D.permutation([1, 2, 0], [x, y, x]).eval()\
        == D.permutation([1, 2, 0], [x, y, x]).to_map().eval()\
        == T.permutation([1, 2, 0], [x, y, x])
    for diagram, expected in [
            (D.spiders(1, 2, x), T.spiders(1, 2, x)),
            (D.spiders(1, 2, x @ y), T.spiders(1, 2, x @ y)),
            (D.copy(x), T.copy(x)),
            (D.merge(x), T.merge(x)),
            (D.discard(x), T.discard(x)),
            (D.noise(x), T.noise(x))]:
        assert diagram.eval() == diagram.to_map().eval() == expected
    assert D.zero(x, y).eval() == T.zero(x, y)
    assert (D.id(x) + D.zero(x, x)).eval() == T.id(x)
    assert (D.zero(x, x) + D.id(x)).eval() == T.id(x)


def test_Box():
    f = Box[int]("f", Dim(2), Dim(2), [0, 1, 1, 0])
    assert repr(f) == "tensor.Box[int]('f', Dim(2), Dim(2), data=[0, 1, 1, 0])"
    assert {f: 42}[f] == 42


def test_Box_with_array_data_compares_and_hashes():
    a = Box("h", Dim(2), Dim(2), np.array([0, 1, 1, 0]))
    b = Box("h", Dim(2), Dim(2), np.array([0, 1, 1, 1]))
    c = Box("h", Dim(2), Dim(2), [[0, 1], [1, 0]])
    assert a != b and a == c == Box("h", Dim(2), Dim(2), [0, 1, 1, 0])
    assert len({a, b, c, a @ b}) == 3


def test_Box_with_nan_equals_itself():
    import pickle
    nan = float("nan")
    for data in ([[nan, 1], [0, 1]], np.array([[nan, 1], [0, 1]])):
        f = Box("f", Dim(2), Dim(2), data)
        copy = pickle.loads(pickle.dumps(f))
        assert f == f == f.dagger().dagger() == copy
        assert hash(f) == hash(f.dagger().dagger()) == hash(copy)
        assert f != Box("f", Dim(2), Dim(2), [[1., 1], [0, 1]])
        image = Tensor[float]([[1, 0], [0, 1]], Dim(2), Dim(2))
        F = Functor({Dim(2): Dim(2)}, {f: image}, dom=Diagram, dtype=float)
        assert F(f) == image
    g, h = (Box("g", Dim(2), Dim(1), [x, 0])
            for x in (complex(nan, 1), complex(1, nan)))
    assert g == Box("g", Dim(2), Dim(1), np.array([complex(nan, 1), 0]))
    assert g != h and len({g, h}) == 2
    B = lambda data: Box[complex]("k", Dim(2), Dim(1), data)
    for x, y in [(nan, complex(nan, 0)), (np.float32(nan), float("nan")),
                 (np.complex64(complex(nan, 1)), complex(nan, 1))]:
        assert B([x, 0]) == B([y, 0]) and hash(B([x, 0])) == hash(B([y, 0]))
    assert B((nan, 0)) == B((float("nan"), 0)) != B([complex(nan, 1), 0])
    eps = np.finfo(np.longdouble).eps
    assert B(np.array([np.clongdouble(complex(1, nan)), 0]))\
        != B(np.array([np.clongdouble(complex(1, nan)) + eps, 0]))


@pytest.mark.parametrize("module", ["torch", "jax.numpy"])
def test_Box_with_backend_array_data_compares_and_hashes(module):
    array = pytest.importorskip(module).asarray
    a = Box("h", Dim(2), Dim(2), array([[0, 1], [1, 0]]))
    b = Box("h", Dim(2), Dim(2), array([[0, 1], [1, 1]]))
    assert a == Box("h", Dim(2), Dim(2), array([0, 1, 1, 0])) != b
    assert len({a, b, Box("h", Dim(2), Dim(2), array([0, 1, 1, 0]))}) == 2


def test_Spider():
    assert repr(Spider(1, 2, Dim(3))) == "tensor.Spider(1, 2, Dim(3))"
    assert Spider(1, 2, Dim(2)).dagger() == Spider(2, 1, Dim(2))
    with raises(ValueError):
        Spider(1, 2, Dim(2, 3))


def test_Swap_to_tn():
    nodes, order = Swap(Dim(2), Dim(2)).to_tn()
    assert order == [nodes[0][0], nodes[1][0], nodes[1][1], nodes[0][1]]


def test_Tensor_scalar():
    s = Tensor([1], Dim(1), Dim(1))
    for ptype in [int, float, complex]:
        assert isinstance(ptype(s), ptype)


def test_rotated_Box_eval():
    f = Box("f", Dim(2), Dim(2), [1, 2, 3, 4])
    assert f.r.eval().is_close(f.transpose().eval())
    assert f.l.eval().is_close(f.transpose(left=True).eval())


def test_Tensor_adjoint_eval():
    alice = Box("Alice", Dim(1), Dim(2), [1, 2])
    eats = Box("eats", Dim(1), Dim(2, 3, 2), [3] * 12)
    food = Box("food", Dim(1), Dim(2), [4, 5])

    diagram = alice @ eats @ food >>\
        Cup(Dim(2), Dim(2)) @ Id(Dim(3)) @ Cup(Dim(2), Dim(2))

    tensor1 = diagram.eval()
    tensor2 = diagram.transpose_box(2).transpose_box(0, left=True).eval()
    assert tensor1 == tensor2


def test_Tensor_dtype_inference():
    assert Box("F(A)", Dim(1), Dim(1), data=None).dtype is None
    assert Box("X", Dim(1), Dim(1), data=[0]) == Box[np.int64]("X", Dim(1), Dim(1), data=[0])
    assert Box("Y", Dim(1), Dim(1), data=[1.]) == Box[np.float64]("Y", Dim(1), Dim(1), data=[1.])
    assert Box("Y", Dim(1), Dim(1), data=[1]) != Box("Y", Dim(1), Dim(1), data=[1.])
    assert type(Box("Y", Dim(1), Dim(1), data=[1.])) is Box[float]
    assert Box[np.int64] is Box[int] and Spider[np.complex128] is Spider[complex]


def test_eval_infers_dtype_from_boxes():
    """ The dtype of an evaluation is promoted across the boxes, see B9 of
    #31, and a structural box takes the dtype of the others. """
    f = Box("f", Dim(2), Dim(2), [1, 0, 0, 1])
    g = Box("g", Dim(2), Dim(2), [.5, 0, 0, 1])
    h = Box("h", Dim(2), Dim(2), [True, False, False, True])
    assert (f >> f).eval().dtype == f.eval().dtype == int
    assert (f >> g).eval() == (g >> f).to_map().eval() == g.eval()
    assert (h @ h >> Swap(Dim(2), Dim(2))).eval().dtype == bool
    assert (f >> f).eval(dtype=float).dtype == float
    assert h.bubble().eval(dtype=bool) == Tensor[bool]([0, 1, 1, 0], Dim(2), Dim(2))
    assert (f >> g.bubble(func=lambda x: x)).eval() == g.eval()
    assert ((f >> f) + (f >> f)).eval() == Tensor([2, 0, 0, 2], Dim(2), Dim(2))


def test_diagram_pickled_by_0_6_mixes_levels():
    """ The tensor diagram 0.6 pickled holds dimensions of rigid wires and a
    rigid cup: types of two levels never mix (#838), so it no longer
    loads. """
    import pickle
    with open("test/fixtures/pickles/0.6/tensor.Box.pickle", "rb") as f,\
            raises(TypeError, match="got rigid.Wire"):
        pickle.load(f)


def test_non_numpy_eval():
    pytest.importorskip("torch")
    reference = Swap(Dim(2), Dim(2)).eval()
    with backend("pytorch"):
        result = Swap(Dim(2), Dim(2)).eval()
    assert np.allclose(np.asarray(result.array), reference.array)


def test_eval_over_52_indices():
    f = Box("f", Dim(2), Dim(2), [1, 0, 0, 1])
    diagram = f
    for _ in range(60):
        diagram = diagram >> f
    assert np.allclose(diagram.eval().array, np.eye(2))
    g = Box("g", Dim(2), Dim(2), [1., 0., 0., 1.])
    diagram = g
    for _ in range(60):
        diagram = diagram >> g
    pytest.importorskip("torch")
    with backend("pytorch"):
        result = diagram.eval()
    assert np.allclose(np.asarray(result.array), np.eye(2))


def test_Tensor_array():
    box = Box("box", Dim(2), Dim(2), None)
    assert box.array is None


def cmap_diagrams():
    vector = Box("vector", Dim(1), Dim(2), [0., 1.])
    f = Box("f", Dim(2), Dim(2), [0., 1., 1., 0.])
    a = Box("a", Dim(1), Dim(2), [1., 2.])
    b = Box("b", Dim(1), Dim(2), [3., 4.])
    u = Box("u", Dim(1), Dim(2, 3), list(map(float, range(6))))
    g = Box("g", Dim(2, 2), Dim(2, 2), list(map(float, range(16))))
    spider = Spider(1, 1, Dim(2)) >> Spider(1, 2, Dim(2)) \
        >> Spider(2, 0, Dim(2))
    return [
        vector >> vector[::-1],
        spider,
        f >> f,
        a @ b >> Swap(Dim(2), Dim(2)),
        u >> u[::-1],
        g.trace(),
        Id(Dim(2)),
        Cup(Dim(2), Dim(2)),
        Cap(Dim(2), Dim(2)) >> Cup(Dim(2), Dim(2))]


def test_Map_eval():
    for diagram in cmap_diagrams():
        tensor, reference = diagram.to_map().eval(), diagram.eval()
        assert (tensor.dom, tensor.cod) == (reference.dom, reference.cod)
        assert np.allclose(
            np.asarray(tensor.array, dtype=float),
            np.asarray(reference.array, dtype=float))


def test_Map_eval_keeps_dtype():
    """ A map with no box evaluates in the dtype of its category. """
    for D in (Diagram[complex], Diagram[int]):
        x = Dim(2)
        for diagram in (D.id(x), D.cups(x, x), D.caps(x, x) >> D.cups(x, x)):
            assert diagram.to_map().eval() == diagram.eval()


def test_Map_eval_jax():
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    with backend("jax"):
        b = lambda x: Box[float]("v", Dim(1), Dim(2), x * jnp.ones(2))
        f = lambda x: (b(x) >> b(x)[::-1]).to_map().eval().array
        assert jax.grad(f)(1.) == 4.
        assert float(jax.jit(f)(1.)) == 2.


def test_Functor_backend():
    pytest.importorskip("jax")
    x = hypergraph.Ty("x")
    f = hypergraph.Box("f", x, x @ x)
    diagram = f >> hypergraph.Spider(1, 1, x) @ x >> f.dagger()
    ob, ar = {x: 2}, {f: [1., 2., 3., 4., 5., 6., 7., 8.]}
    reference = Functor(ob, ar)(diagram)
    with backend("jax"):
        with_backend = Functor(ob, ar)(diagram)
    assert np.allclose(np.asarray(with_backend.array), reference.array)


def test_Functor_markov_copy():
    from discopy import copydiscard
    n = copydiscard.Ty("n")
    f = copydiscard.Box("f", n, n)
    F = Functor({n: Dim(2)}, {f: [1., 2., 3., 4.]}, dom=copydiscard.Diagram)
    reference = F(f) >> Tensor.copy(Dim(2), 2)
    assert F(f >> copydiscard.Copy(n, 2)).is_close(reference)


def test_Functor_pytorch():
    torch = pytest.importorskip("torch")
    from torch import float64
    x = hypergraph.Ty("x")
    v = hypergraph.Box("v", hypergraph.Ty(), x)
    t = torch.tensor(3.0, dtype=float64, requires_grad=True)
    F = Functor({x: 2}, {v: torch.stack([t, t])}, dtype=float64)
    with backend("pytorch"):
        result = F(v >> v.dagger()).array
    result.backward()
    assert result.item() == 18. and t.grad.item() == 12.


def test_spider_eval_pytorch():
    torch = pytest.importorskip("torch")
    with backend("pytorch"):
        result = (Spider(0, 1, Dim(2)) >> Spider(1, 0, Dim(2))).eval()
        assert isinstance(result.array, torch.Tensor)
        assert result.array.item() == 2.


def test_eval_params():
    vector = Box("vector", Dim(1), Dim(2), [1., 2.])
    diagram = vector >> vector[::-1]
    assert diagram.eval(optimize="optimal") == diagram.eval()
    assert diagram.eval(order="C") == diagram.eval()
    x = hypergraph.Ty("x")
    v = hypergraph.Box("v", hypergraph.Ty(), x)
    F = Functor({x: 2}, {v: [1., 2.]}, optimize="optimal")
    assert F(v >> v.dagger()).array == 5.
    assert Functor({x: 2}, {v: [1., 2.]}, order="C")(v >> v.dagger()) \
        == F(v >> v.dagger())
    assert repr(F) == \
        "tensor.Functor(ob_map={hypergraph.Ty(hypergraph.Wire('x')): 2}, " \
        "ar_map={hypergraph.Box('v', hypergraph.Ty(), " \
        "hypergraph.Ty(hypergraph.Wire('x'))): [1.0, 2.0]}, " \
        "dom=hypergraph.Diagram, dtype=float, optimize='optimal')"


@pytest.mark.parametrize("engine", ["numpy", "opt_einsum", "quimb"])
def test_contractors(engine):
    if engine != "numpy":
        pytest.importorskip(engine)
    contractor = {"numpy": NumPy, "opt_einsum": OptEinsum, "quimb": Quimb}[
        engine]()
    for diagram in cmap_diagrams():
        result = diagram.eval(contractor=contractor)
        reference = diagram.eval()
        assert (result.dom, result.cod) == (reference.dom, reference.cod)
        assert np.allclose(
            np.asarray(result.array, dtype=float),
            np.asarray(reference.array, dtype=float))


def test_contractor_empty_and_abstract():
    assert Id(Dim()).eval(contractor=Quimb()).array == [1]
    vector = Box("vector", Dim(1), Dim(2), [0., 1.])
    with raises(NotImplementedError):
        (vector >> vector[::-1]).eval(contractor=Contractor())


def test_contract_sum():
    pytest.importorskip("quimb")
    vector = Box("vector", Dim(1), Dim(2), [1., 2.])
    diagram = vector >> vector[::-1]
    result = (diagram + diagram).eval(contractor=Quimb())
    assert np.allclose(np.asarray(result.array), 2 * diagram.eval().array)


def test_contract_repr():
    from discopy import tensor
    F = Functor({}, {}, contractor=Quimb())
    assert repr(F) == "tensor.Functor(ob_map={}, ar_map={}, " \
        "dom=hypergraph.Diagram, dtype=float, contractor=Quimb())"
    assert Quimb() == Quimb() != OptEinsum()
    assert hash(Quimb()) == hash(Quimb())
    assert repr(eval(repr(F))) == repr(F)


def test_to_quimb():
    pytest.importorskip("quimb")
    for diagram in cmap_diagrams():
        network, reference = diagram.to_quimb(), diagram.eval()
        output_inds = [f"inp{i}" for i in range(len(diagram.dom))] \
            + [f"out{i}" for i in range(len(diagram.cod))]
        assert sorted(network.outer_inds()) == sorted(output_inds)
        result = network.contract(
            output_inds=output_inds, preserve_tensor=True)
        assert np.allclose(
            np.asarray(result.data).flatten(),
            np.asarray(reference.array, dtype=complex).flatten())


def test_to_quimb_dtype():
    pytest.importorskip("quimb")
    network = Id(Dim(2)).to_quimb(dtype=complex)
    assert all(tensor.data.dtype == complex for tensor in network.tensors)


def test_quimb_cotengra():
    pytest.importorskip("quimb")
    cotengra = pytest.importorskip("cotengra")
    u = Box("u", Dim(2), Dim(2, 2), list(range(1, 9)))
    diagram = u >> u[::-1]
    exact = diagram.eval().array
    result = diagram.eval(contractor=Quimb(), max_bond=4)
    assert np.allclose(np.asarray(result.array), exact)
    exact_optimizer = cotengra.HyperOptimizer(
        max_repeats=2, parallel=False, progbar=False)
    result = diagram.eval(contractor=Quimb(), optimize=exact_optimizer)
    assert np.allclose(np.asarray(result.array), exact)
    compressed_optimizer = cotengra.HyperCompressedOptimizer(
        chi=4, methods=["greedy-compressed"], max_repeats=2,
        parallel=False, progbar=False)
    result = diagram.eval(
        contractor=Quimb(), optimize=compressed_optimizer, max_bond=4)
    assert np.allclose(np.asarray(result.array), exact)
    reusable = cotengra.ReusableHyperCompressedOptimizer(
        chi=4, methods=["greedy-compressed"], max_repeats=2,
        parallel=False, progbar=False)
    result = diagram.eval(contractor=Quimb(), optimize=reusable)
    assert np.allclose(np.asarray(result.array), exact)


def test_quimb_pytorch_autodiff():
    pytest.importorskip("quimb")
    autoray = pytest.importorskip("autoray")
    if tuple(map(int, autoray.__version__.split(".")[:2])) < (0, 9):
        pytest.skip("autoray < 0.9 loses gradients on cached "
                    "contraction trees")
    torch = pytest.importorskip("torch")
    x = hypergraph.Ty("x")
    v = hypergraph.Box("v", hypergraph.Ty(), x)
    t = torch.tensor(3.0, dtype=torch.float64, requires_grad=True)
    F = Functor({x: 2}, {v: torch.stack([t, t])},
                dtype=torch.float64, contractor=Quimb())
    with backend("pytorch"):
        result = F(v >> v.dagger()).array
    result.backward()
    assert result.item() == 18. and t.grad.item() == 12.


def test_Functor_bubble():
    men = Box("men", Dim(1), Dim(2), [0, 1])
    mortal = Box("mortal", Dim(2), Dim(1), [1, 1])
    men_are_mortal = (men >> mortal.bubble()).bubble()
    assert men_are_mortal.eval(dtype=bool)
    F = Functor(lambda x: x, lambda box: box.array, dom=Diagram)
    assert np.allclose(
        np.asarray(F(men_are_mortal.arg).array, dtype=float),
        np.asarray(men_are_mortal.arg.eval().array, dtype=float))


def test_then_promotes_dtype():
    """ The integer structural tensors compose with floats as units. """
    g = Tensor([[.5, .5], [.25, .75]], Dim(2), Dim(2))
    assert Tensor.id(Dim(2)) >> g == g == g >> Tensor.id(Dim(2))
    assert Tensor.id(Dim(1)) @ g == g
    assert Tensor.spiders(1, 1, Dim(2)) >> g == g
    assert Tensor.swap(Dim(2), Dim(2)) >> g @ g\
        == g @ g >> Tensor.swap(Dim(2), Dim(2))
    copies = Tensor.copy(Dim(2)) >> g @ g
    assert copies.dtype == g.dtype and np.allclose(
        copies.array[0], np.outer(g.array[0], g.array[0]))
    c = Tensor([[1j, 0], [0, 1]], Dim(2), Dim(2))
    assert Tensor.id(Dim(2)) >> c == c
    assert Tensor[float].id(Dim(2)) >> Tensor.id(Dim(2))\
        == Tensor[float].id(Dim(2))


def test_Tensor_is_markov():
    """ Tensor has copy and discard, so a lens over it needs no discard. """
    from discopy import lens
    from discopy.abc import MarkovCategory
    assert issubclass(Tensor, MarkovCategory)
    g = Tensor([[.5, .5], [.25, .75]], Dim(2), Dim(2))
    lifted = lens.Markov[Tensor].lift(g)
    assert lifted.forward == Tensor.copy(Dim(2)) >> g @ Tensor.id(Dim(2))
    assert lifted.put == Tensor.discard(Dim(2)) @ Tensor.id(Dim(1))
    assert lifted.forward.dtype == g.dtype


def test_Tensor_then_unbiased():
    """ Composing several tensors folds Tensor.then, not Matrix.then. """
    t = Tensor(list(range(16)), Dim(2, 2), Dim(2, 2))
    assert t.then() == t
    with raises(TypeError):
        t.then(None)
    with raises(TypeError):
        t.then(None, t)
    assert t.then(t, t) == t >> t >> t
    u = Tensor(list(range(36)), Dim(2, 3), Dim(2, 3))
    assert u.then(u, u) == u >> u >> u


def test_Tensor_comonoid():
    """ The spiders are a commutative comonoid under the Kronecker product. """
    assert Tensor.copy(Dim(2)) == Tensor(
        [1, 0, 0, 0, 0, 0, 0, 1], Dim(2), Dim(2, 2))
    for x in (Dim(1), Dim(2), Dim(3), Dim(2, 2)):
        assert Tensor.copy_coassociativity(x)
        assert Tensor.copy_cocommutativity(x)
        assert Tensor.copy_counitality(x)
        assert Tensor.copy_coherence(x, Dim(3))


def test_Tensor_ar():
    """ A subscript of Tensor is a category of its own, so swaps keep dtype. """
    assert Tensor[complex].ar is Tensor[complex]
    assert Tensor.ar is Tensor and Box[complex].ar is Diagram
    assert Swap[complex](Dim(2), Dim(3)).eval().dtype == complex
    x, y = hypergraph.Ty("x"), hypergraph.Ty("y")
    F = Functor({x: 2, y: 3}, {}, dtype=complex)
    swap = hypergraph.Swap(x, y)
    assert F(swap).dtype == F(swap >> swap.dagger()).dtype == complex
    assert F(hypergraph.Permutation(x @ y @ x, [1, 2, 0])).dtype == complex


def test_Tensor_strategy():
    tensor = find(Tensor.strategy(), lambda t: len(t.dom) == 2 and t.cod)
    assert isinstance(tensor, Tensor[int])
    assert tensor.array.shape == tensor.dom.inside + tensor.cod.inside


def test_Tensor_transparency_up_to_elision():
    from hypothesis import settings
    from hypothesis.errors import NoSuchExample
    from discopy import config
    law = Tensor[int].repr_transparency
    assert law.params == {"max_entries": config.NUMPY_THRESHOLD}
    assert law(term=Tensor[int]([0] * 16, Dim(2, 2), Dim(2, 2)))
    assert "..." in repr(Tensor[int]([0] * 24, Dim(2, 2), Dim(2, 3)))
    with raises(NoSuchExample):
        law.falsify(settings=settings(max_examples=50, database=None))


def test_delay_is_the_identity():
    f = Box("f", Dim(2), Dim(2), [1, 0, 0, 1])
    diagram = f @ Dim(3) >> Spider(1, 2, Dim(2)) @ Dim(3)\
        >> Dim(2) @ Swap(Dim(2), Dim(3))
    assert Dim(2).delay() == Dim(2)
    for d in (f, diagram):
        assert d.delay() == d == d.delay(2) and d.delay().eval() == d.eval()


def test_feedback_is_the_trace():
    array = np.arange(36).reshape(2, 3, 2, 3)
    f = Box("f", Dim(2, 3), Dim(2, 3), array.flatten())
    right = np.einsum("aibi->ab", array)
    for traced in (f.feedback(), f.feedback(1), f.feedback(mem=Dim(3)),
                   f.feedback(dom=Dim(2), cod=Dim(2), mem=Dim(3)),
                   f.trace(), f.trace(1), f.trace(mem=Dim(3))):
        assert isinstance(traced, Diagram)
        assert np.array_equal(traced.eval().array, right)
    left = np.einsum("iaib->ab", array)
    for traced in (f.feedback(left=True), f.trace(mem=Dim(2), left=True)):
        assert np.array_equal(traced.eval().array, left)


def test_spider_with_no_legs_is_the_circle():
    for d in [Dim(2), Dim(3), Dim(2, 3)]:
        circle = Tensor.spiders(0, 1, d) >> Tensor.spiders(1, 0, d)
        assert Tensor.spiders(0, 0, d) == circle


def test_Box_dagger_is_not_the_box():
    t = Box("t", Dim(2), Dim(2), data=[1, 2, 3, 4])
    assert t.dagger() != t and t.dagger().dagger() == t
    assert hash(t.dagger()) != hash(t)


def test_Box_time_step():
    from discopy.quantum import circuit
    qubit = circuit.qubit
    f = circuit.Box("f", qubit, qubit)
    delayed, undelayed = f.delay(), circuit.Box("f", qubit.d, qubit.d)
    assert delayed.reset() == f != undelayed.reset()
    assert delayed != undelayed and len({delayed, undelayed}) == 2


def test_rotated_Box_is_not_the_box():
    f = Box("f", Dim(2), Dim(2), data=[1, 2, 3, 4])
    assert f.r != f and len({f, f.r}) == 2
    assert f.r.r == f and f.l == f.r


def test_Tensor_trace():
    f = Tensor[int](list(range(64)), Dim(2, 2, 2), Dim(2, 2, 2))
    x, y = Dim(2), Dim(2, 2)
    feedback = y @ Tensor[int].caps(x, x) >> f @ x >> y @ Tensor[int].cups(x, x)
    assert f.trace() == f.trace(mem=x) == feedback
    assert f.trace(0) == f and f.trace(3).dom == f.trace(3).cod == Dim(1)
    with raises(AxiomError):
        Tensor[int]([0, 1, 2, 3, 4, 5], Dim(2), Dim(3)).trace()
    with raises(ValueError):
        Tensor[int]([0, 1, 2, 3], Dim(2), Dim(2)).trace(2)
    g = Tensor[int](list(range(8)), Dim(2, 2), Dim(2))
    assert g.trace() == Tensor[int]([0 + 3, 4 + 7], Dim(2), Dim(1))
    assert g.trace(left=True) == Tensor[int]([0 + 5, 2 + 7], Dim(2), Dim(1))


def test_Tensor_repeat():
    swap = Tensor[bool].swap(Dim(2), Dim(2))
    assert swap.repeat() == swap + Tensor[bool].id(Dim(2, 2))
    with raises(TypeError):
        Tensor[int].swap(Dim(2), Dim(2)).repeat()
    with raises(TypeError):
        Tensor[bool]([1, 0, 0, 1, 1, 0], Dim(2), Dim(3)).repeat()


def test_spider_with_no_legs_in_every_dtype():
    for dtype, circle in [(bool, True), (int, 2), (float, 2.), (complex, 2)]:
        assert Tensor[dtype].spiders(0, 0, Dim(2)).array == circle


def test_to_tn_state_spider():
    for diagram in [Spider(0, 1, Dim(2)) @ Id(Dim(3)), Spider(0, 2, Dim(2)),
                    Spider(0, 0, Dim(3)),
                    Spider(0, 0, Dim(2)) @ Box("s", Dim(1), Dim(2), [1, 1])]:
        nodes, order = diagram.to_tn()
        array = tn.contractors.auto(nodes, output_edge_order=order).tensor
        assert array.tolist() == diagram.eval().array.tolist()


def test_Functor_no_dtype_repr_and_algebraic_conjugate():
    from discopy.quantum.channel import Channel, Q
    F = Functor({hypergraph.Ty("x"): 2}, {}, dtype=None)
    assert "dtype=None" in repr(F)
    conjugate = Channel.id(Q(Dim(2))).conjugate()
    assert isinstance(conjugate, Channel)


def test_grad_foliated():
    pytest.importorskip("sympy")
    from sympy.abc import phi
    f = Box("f", Dim(2), Dim(2), data=[phi, 0, 0, phi ** 2])
    diagram = f @ f >> f @ f
    expected = diagram.grad(phi).eval().subs(phi, 2).array
    result = diagram.foliation().grad(phi).eval().subs(phi, 2).array
    assert np.allclose(result.astype(float), expected.astype(float))


def test_Bubble_subs_lambdify():
    pytest.importorskip("sympy")
    from sympy.abc import phi
    f = Box("f", Dim(2), Dim(2), data=[phi, 0, 0, 1])
    bubble = f.bubble(func=lambda x: x ** 2)
    expected = Box("f", Dim(2), Dim(2), data=[3, 0, 0, 1]).bubble(
        func=lambda x: x ** 2).eval().array
    for result in (bubble.subs(phi, 3), bubble.lambdify(phi)(3)):
        assert result.func is bubble.func
        assert np.allclose(result.eval().array, expected)


def test_Bubble_name():
    bubble = Box("f", Dim(2), Dim(2), [1, 0, 0, 1]).bubble(name="g")
    assert bubble.dagger().dagger() == bubble
    assert hypergraph.Functor.id(Diagram)(bubble) == bubble


def test_Bubble_data():
    f = Box("f", Dim(2), Dim(2), [1, 0, 0, 1])
    array = np.array([1, 2])
    one, two = f.bubble(data=[1, 2]), f.bubble(data=[2, 1])
    assert f.bubble(data=array) == f.bubble(data=array.copy()) == one != two
    assert len({one, f.bubble(data=[1, 2]), f.bubble()}) == 2


def test_Bubble_time_step():
    from discopy.quantum.circuit import Elementwise, qubit
    from discopy.quantum.gates import X
    delayed = X.bubble().delay()
    undelayed = Elementwise(X, dom=qubit.d, cod=qubit.d)
    assert delayed.reset() == X.bubble() != undelayed.reset()
    assert delayed != undelayed and len({delayed, undelayed}) == 2


def test_Bubble_func_dagger():
    f = Box("f", Dim(2), Dim(2), [1, 2, 3, 4])
    bubble = f.bubble(func=abs, drawing_name="B")
    assert bubble.dagger().func is abs and bubble.dagger().dagger() == bubble
    assert bubble.dagger().drawing_name == "B"
    assert bubble != f.bubble() != f.bubble().dagger()
    assert repr(f.bubble().dagger()) == repr(f.bubble()) + ".dagger()"
    assert str(f.bubble().dagger()) == "(f).bubble()[::-1]"
    assert eval(str(f.bubble().dagger())) == f.bubble().dagger()
    assert eval(str(f.dagger().bubble())) == f.dagger().bubble()
    from discopy import tensor
    assert repr(bubble).endswith(", func=abs)") and eval(repr(bubble)) == bubble
    F = hypergraph.Functor.id(Diagram)
    assert F(bubble) == bubble and F(bubble).func is abs
    assert F(bubble.dagger()) == bubble.dagger()


def test_grad_equal():
    pytest.importorskip("sympy")
    from sympy.abc import x, y
    f = Box("f", Dim(2), Dim(2), [x, 0, 0, y])
    square = f.bubble(func=lambda z: z ** 2)
    for diagram in (f, square, f >> square):
        assert diagram.grad(x) == diagram.grad(x) != diagram.grad(y)
        assert len({diagram.grad(x), diagram.grad(x)}) == 1
    assert square.grad(x) != f.bubble(func=lambda z: z ** 3).grad(x)


def test_bubble_grad_is_the_chain_rule_on_any_boundary():
    sympy = pytest.importorskip("sympy")
    from sympy.abc import x
    for dom, cod in [(Dim(1), Dim(2)), (Dim(2, 2), Dim(1)),
                     (Dim(2, 3), Dim(3, 2))]:
        size = np.prod((dom @ cod).inside, dtype=int)
        data = [k * x ** k for k in range(1, size + 1)]
        bubble = Box("g", dom, cod, data).bubble(func=lambda z: z ** 2)
        result = bubble.grad(x).eval(dtype=sympy.Expr)
        assert result == Box.grad(bubble, x).eval(dtype=sympy.Expr)
        assert list(result.array.flatten()) == [
            sympy.diff(entry ** 2, x) for entry in data]


def test_grad_of_named_bubble_reads_back():
    pytest.importorskip("sympy")
    from sympy import Symbol
    from sympy.abc import x
    from discopy import tensor
    tmp = Symbol("tmp")
    bubble = Box("f", Dim(2), Dim(2), [x, 0, 0, 1]).bubble(func=abs)
    for diff in (tensor.Diff(x), tensor.Diff(tmp, abs)):
        assert eval(repr(diff)) == diff
    chain = next(box for box in bubble.grad(x).boxes
                 if isinstance(box, Elementwise) and box.func != Elementwise.func)
    assert repr(chain.func) == "tensor.Diff(tmp, abs)"


def test_Functor_tree():
    from discopy.lambek.pregroup import Cup, Functor as Pregroup, Ty, Word
    s, n = Ty("s"), Ty("n")
    Alice, loves = Word("Alice", n), Word("loves", n.r @ s)
    sentence = Alice @ loves >> Cup(n, n.r) @ s
    for F in (
            Pregroup({s: 1, n: 2}, {Alice: [1, 0], loves: [0, 1]},
                     cod=Tensor),
            Functor({n: 2, s: 1}, {Alice: np.array([1, 0]),
                                   loves: np.array([1j, 1])},
                    dom=Pregroup.dom, dtype=complex, optimize="optimal")):
        G = loads(dumps(F))
        assert type(G) is type(F) and G.cod == F.cod
        assert G(sentence) == F(sentence)
    assert G.optimize == "optimal" and G.dtype is complex
    with raises(TypeError, match="with params or a contractor has no tree"):
        dumps(Functor({n: 2}, {}, backend="os"))
    for optimize in ({"not": "a path"}, 5):
        with raises(TypeError, match=r"Expected str \| bool \| list"):
            Functor.from_tree(G.to_tree() | {"optimize": optimize})


def test_to_quimb_sum():
    pytest.importorskip("quimb")
    vector = Box("vector", Dim(1), Dim(2), [1., 2.])
    diagram = vector >> vector[::-1]
    network = (diagram + diagram).to_quimb()
    assert network.contract(preserve_tensor=True).data == 10


def test_contractor_reads_the_active_backend():
    contractor = Quimb()
    assert contractor.module is NumPy().module
    torch = pytest.importorskip("torch")
    with backend("pytorch"):
        assert contractor.module is torch
    assert eval(repr(Quimb(NumPy()))) == Quimb(NumPy()) != Quimb()


def test_Tensor_resolvent_reshapes_its_factors():
    # A tensor has one axis per factor, its resolvent that of its matrix.
    array = np.random.default_rng(0).uniform(0, .1, (2, 3, 2, 3))
    f, size = Tensor[float](array, Dim(2, 3), Dim(2, 3)), 6
    expected = np.linalg.inv(np.eye(size) - f.array.reshape(size, size))
    assert np.allclose(f.resolvent().array.reshape(size, size), expected)
    assert f.resolvent().dom == f.resolvent().cod == Dim(2, 3)
    with raises(ValueError, match="partial"):
        Tensor[float].id(Dim(2, 2)).resolvent()
    with raises(TypeError):
        Tensor[float].swap(Dim(2), Dim(3)).resolvent()


HYPERGRAPH_X, HYPERGRAPH_Y = hypergraph.Ty("x"), hypergraph.Ty("y")


def hypergraph_functor(dtype, contractor=None):
    """ A tensor functor with an array for any box on ``x`` and ``y``,
    drawn from a seed its name and its type fix. """
    ob_map = {HYPERGRAPH_X: Dim(2), HYPERGRAPH_Y: Dim(3)}

    def ar_map(box):
        dims = Dim(*(ob_map[hypergraph.Ty(obj)].inside[0]
                     for obj in (box.dom @ box.cod).inside))
        rng = np.random.default_rng(zlib.crc32(repr(box).encode()))
        array = rng.integers(0, 3, dims.inside or (1, ))
        return array.astype(dtype) if dtype is not None else array * .5
    return Functor(ob_map, ar_map, dtype=dtype, contractor=contractor)


@pytest.mark.parametrize("dtype", [bool, int, float, complex, None])
@pytest.mark.parametrize("contractor", [None, OptEinsum()], ids=repr)
@settings(max_examples=30, deadline=None)
@given(data=st.data())
def test_Functor_contracts_a_hypergraph_as_its_diagram(
        dtype, contractor, data):
    """ A hypergraph, with a boundary, boxes with a domain and
    spiders on no port, contracts to the image of its diagram. """
    x, y = HYPERGRAPH_X, HYPERGRAPH_Y
    types = st.sampled_from([hypergraph.Ty(), x, y, x @ y, x @ x])
    graph = data.draw(hypergraph.Hypergraph.strategy(
        types=types, max_leaves=3, max_scalars=1))
    F = hypergraph_functor(dtype, contractor)
    result, reference = F(graph), F(graph.to_diagram())
    assert (result.dom, result.cod) == (reference.dom, reference.cod)
    assert np.allclose(
        np.asarray(result.array, dtype=complex),
        np.asarray(reference.array, dtype=complex))


def test_Functor_counts_the_4x4_sudoku():
    """ A spider is one index: the 4x4 sudoku, a closed hypergraph of 16
    spiders and 12 boxes, counts its 288 grids, where its diagram has an
    index per leg of each spider and numpy refuses the einsum. """
    x, n = hypergraph.Ty("x"), 2
    cell = lambda row, col: (n * n) * row + col
    rows = [[cell(r, c) for c in range(n * n)] for r in range(n * n)]
    blocks = [[cell(n * i + k, n * j + m) for k in range(n) for m in range(n)]
              for i in range(n) for j in range(n)]
    scopes = rows + [list(col) for col in zip(*rows)] + blocks
    box = hypergraph.Box("AllDifferent", hypergraph.Ty(), x ** (n * n))
    graph = hypergraph.Hypergraph(
        hypergraph.Ty(), hypergraph.Ty(), len(scopes) * (box, ),
        ((), tuple(((), tuple(scope)) for scope in scopes), ()),
        spider_types=dict.fromkeys(range(n ** 4), x))
    array = [len(set(values)) == n * n
             for values in itertools.product(range(n * n), repeat=n * n)]
    F = Functor({x: n * n}, {box: array}, dtype=int)
    assert F(graph) == Tensor[int]([288], Dim(1), Dim(1))


def test_Functor_contracts_a_cmap_past_the_operand_size():
    """ Every box of the ladder on 22 vertices has size 64 and every
    pairwise step at least 256, so NumPy's default greedy bound forbids
    them all and raises ``iterator is too large`` on the 33 wires. """
    d = Dim(4)
    bits = [(7 * i + 3) % 2 for i in range(64)]
    u, v = Box[int]("u", d, d @ d, bits), Box[int]("v", d @ d, d, bits)
    rung = u @ d >> d @ v
    ladder = rung.then(*(10 * [rung])).trace(n=2)
    step = rung.eval().array.reshape(16, 16)
    expected = int(np.trace(np.linalg.matrix_power(step, 11)))
    assert int(ladder.eval()) == int(ladder.to_map().eval()) == expected


def test_Functor_contracts_another_hypergraph_through_its_diagram():
    x = compact.Ty("x")
    f = compact.Box("f", x, x)
    diagram = f @ x.r >> compact.Cup(x, x.r)
    F = Functor({x: 2}, {f: [[0, 1], [1, 1]]}, dom=compact.Diagram, dtype=int)
    assert F(diagram.to_hypergraph()) == F(diagram)


def test_Functor_keeps_a_diagonal_shared_with_another_array():
    """ A spider on two ports of one box and on the boundary is a diagonal
    that stays an index of the network, by every contractor. """
    pytest.importorskip("quimb")
    x = hypergraph.Ty("x")
    f = hypergraph.Box("f", hypergraph.Ty(), x @ x)
    graph = hypergraph.Hypergraph(
        hypergraph.Ty(), x, (f, ), ((), (((), (0, 0)), ), (0, )))
    for contractor in (None, OptEinsum(), Quimb()):
        F = Functor({x: 2}, {f: [[1, 0], [0, 2]]}, dtype=int,
                    contractor=contractor)
        assert F(graph) == Tensor[int]([1, 2], Dim(1), Dim(2))
    network = F.to_quimb(graph)
    assert network.contract(output_inds=["out0"]).data.tolist() == [1, 2]


def test_Functor_contract_takes_another_hypergraph_through_its_diagram():
    """ A hypergraph of compact cups nests a compound image as its diagram
    does, through contract as through the call. """
    y = compact.Ty("y")
    cup = compact.Cup(y, y.r)
    F = Functor({y: Dim(2, 3)}, {}, dom=compact.Diagram, dtype=int)
    graph = cup.to_hypergraph()
    assert F.contract(graph) == F(graph) == F(cup)


@pytest.mark.parametrize("name", ["pytorch", "jax"])
def test_composition_promotes_on_backend(name):
    """ A float tensor composes and tensors with the integer identity on a
    backend whose ``tensordot`` does not promote. """
    pytest.importorskip({"pytorch": "torch"}.get(name, name))
    with backend(name):
        t = Tensor([0.5, 1., 1., .25], Dim(2), Dim(2))
        unit = Tensor.id(Dim(2))
        for composite in (t >> unit, unit >> t):
            assert composite.dtype == t.dtype and composite.is_close(t)
        assert (t @ unit).dtype == (unit @ t).dtype == t.dtype
        assert (t @ unit).is_close(t @ unit.cast(t.dtype))


@pytest.mark.parametrize("data", [
    [np.nan, -np.inf, np.inf, 0.], np.array([[np.nan, 1.], [2., np.inf]]),
    np.array([complex(1, np.nan), complex(np.nan, 1), 1j, -np.inf])])
def test_box_repr_nan_inf(data):
    box = Box("f", Dim(2), Dim(2), data)
    from discopy import tensor
    assert eval(repr(box), {"tensor": tensor, "Dim": Dim}) == box
