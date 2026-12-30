from os import listdir

import os
import pickle
import re
import subprocess
import sys

import numpy as np

import pytest
from pytest import warns

from unittest.mock import MagicMock
from unittest.mock import patch

from discopy import cat, rigid
from discopy.cat import Ob
from discopy.utils import *
from discopy.tensor import Box

zip_mock = MagicMock()
zip_mock.open().__enter__().read.return_value =\
    '[{"factory": "cat.Ob", "name": "a"}]'


@patch("urllib.request.urlretrieve", return_value=(None, None))
@patch("zipfile.ZipFile", return_value=zip_mock)
def test_load_corpus(a, b):
    assert load_corpus("[fake url]") == [Ob("a")]


def test_deprecated_from_tree():
    tree = {
        "factory": "discopy.rigid.Diagram",
        "dom": {"factory": "discopy.rigid.Ty",
                "objects": [{"factory": "discopy.rigid.Ob", "name": "n"}]},
        "cod": {"factory": "discopy.rigid.Ty",
                "objects": [{"factory": "discopy.rigid.Ob", "name": "n"}]},
        "boxes": [], "offsets": []}
    with warns(DeprecationWarning):
        assert from_tree(tree) == rigid.Id(rigid.Ty("n"))


def test_named_generic_cache():
    from discopy import tensor as dt
    box, box_int, box_float = dt.Box, dt.Box[int], dt.Box[float]
    assert box_int is dt.Box[int]
    assert box is not box_int and box_float is not box_int
    diag_int = dt.Diagram[int]
    assert diag_int is dt.Diagram[int]
    assert box_int is dt.Box[int]



def _rounded_repr(obj):
    # Gate matrices such as the Hadamard's 1 / sqrt(2) entries are stored as
    # floats whose last bit depends on the numpy version that generated the
    # pickle, so exact equality across versions is not portable. Round every
    # float in the repr to 12 significant figures before comparing.
    return re.sub(
        r"\d+\.\d+", lambda m: format(float(m.group()), ".12g"), repr(obj))


@pytest.mark.parametrize("version", ["0.6", "1.2"])
@pytest.mark.parametrize("fn", listdir("test/fixtures/pickles/1.3/"))
def test_pickle_version_compatibility(fn, version):
    if fn == "quantum.Circuit.pickle":
        pytest.importorskip("pytket")
    with open(f"test/fixtures/pickles/1.3/{fn}", "rb") as f:
        new = pickle.load(f)
    with open(f"test/fixtures/pickles/{version}/{fn}", "rb") as f:
        old = pickle.load(f)
    assert old == new or _rounded_repr(old) == _rounded_repr(new)


def test_parameterised_box_pickle():
    box = Box("A", 2, 3)
    assert pickle.loads(pickle.dumps(box)) == box


def test_named_generic_pickle():
    from copy import deepcopy
    from discopy import interaction, matrix, tensor
    from discopy.combinatorial import Map
    from discopy.cospan.hypergraph import Hypergraph
    from discopy.monoidal import List
    from discopy.symmetric import Diagram, Ty
    x = Ty("x")
    for term in (interaction.Ty[int](1, 2), Hypergraph[Diagram].id(x),
                 List[int](2, 3), matrix.Matrix[int]([1, 0, 0, 1], 2, 2),
                 tensor.Tensor[complex]([1j], tensor.Dim(1), tensor.Dim(1)),
                 Map[Diagram].id(x)):
        loaded = pickle.loads(pickle.dumps(term))
        assert "__class_getitem__values__" not in vars(term)
        assert type(loaded) is type(term) and loaded == term
        copied = deepcopy(term)
        assert type(copied) is type(term) and copied == term


def test_named_generic_pickle_subscript():
    """ A class subscripted by a subscripted class pickles too. """
    from discopy import tensor
    from discopy.group import Cyclic, Product, Symmetric
    from discopy.cospan.hypergraph import Hypergraph
    G = Product[Cyclic[2], Symmetric[3]]
    for term in (G(Cyclic[2](1), Symmetric[3]((1, 2, 0))),
                 Hypergraph[tensor.Diagram[complex]].id(tensor.Dim(2))):
        loaded = pickle.loads(pickle.dumps(term))
        assert type(loaded) is type(term)
        assert vars(loaded) == vars(term)


def test_deprecated_ob():
    from discopy import (
        braided, closed, compact, feedback, hypergraph, pivotal, rigid)
    from discopy.lambek import pregroup
    from discopy.quantum import circuit
    for module in (rigid, braided, closed.monoidal, pivotal, hypergraph, feedback.monoidal,
                   circuit, pregroup, compact):
        with warns(DeprecationWarning):
            assert module.Ob is module.Wire
        with pytest.raises(AttributeError):
            module.not_an_attribute


def test_wire_tree_roundtrip():
    from discopy import closed, braided, feedback, hypergraph, pivotal, rigid
    from discopy.quantum import circuit
    for x in (rigid.Wire("x"), braided.Wire("x"), closed.monoidal.Wire("x"),
              pivotal.Wire("x"), hypergraph.Wire("x"), feedback.monoidal.Wire("x"),
              circuit.Digit(2)):
        assert from_tree(x.to_tree()) == x
    with warns(DeprecationWarning):
        assert from_tree({"factory": "discopy.hypergraph.Ob", "name": "x"})\
            == hypergraph.Wire("x")


def test_NamedGeneric_factory():
    """ A subscript of a factory is its own; the others keep ar as itself. """
    from discopy import symmetric
    from discopy.abc import Category
    from discopy.combinatorial import Map
    from discopy.cospan.hypergraph import Hypergraph
    from discopy.utils import NamedGeneric, category

    @category
    class F[dtype](Category, NamedGeneric):
        """ The arrows of a category parameterised by a dtype. """

    class G(F):
        """ A box of F, which is not a factory. """

    class H[dtype](Category, NamedGeneric):
        """ A category that is not a factory, like Hypergraph. """

    assert F[int].ar is F[int] and is_level(F[int])
    assert G[int].ar is F
    assert H[int].ar is H[int] and not is_level(H[int])
    for wiring in (Hypergraph, Map):
        assert wiring[symmetric.Diagram].ar is wiring[symmetric.Diagram]


def test_resolve_factory():
    from discopy import tensor, monoidal
    from discopy.utils import resolve_factory, factory_name
    for cls in (tensor.Diagram[complex], monoidal.List[int], rigid.Ty):
        assert resolve_factory(factory_name(cls)) is cls
    assert resolve_factory("complex") is complex
    with pytest.raises(AttributeError):
        resolve_factory("nonsense")


def test_MappingOrCallable():
    assert MappingOrCallable({0: 1})[0] == MappingOrCallable(lambda x: 1)[0]
    with pytest.raises(TypeError):
        MappingOrCallable([10, 20])


def test_value_errors_have_messages():
    from discopy import closed, lens, symmetric
    x, y = closed.copydiscard.Ty("x"), closed.copydiscard.Ty("y")
    for function, message in [
            (lambda: rigid.Box("f", "x", "y").curry(2), "split 2"),
            (lambda: closed.copydiscard.Box("f", x, y).uncurry(), "exponential"),
            (lambda: closed.copydiscard.Box("f", x, y << x @ x).uncurry(1), "uncurry 1"),
            (lambda: closed.copydiscard.Box("f", x, y << x).uncurry(-1), "split -1"),
            (lambda: lens.Symmetric[symmetric.Diagram].permutation(
                [0, 0], [x, x]), "permutation"),
            (lambda: pushout(2, 3, [1], [0, 1]), "equal length"),
            (lambda: assert_istraceable(symmetric.Box("f", "x", "x"), 2),
             "split 2"),
            (lambda: inductive(lambda n: n)(0, -1), "non-negative")]:
        with pytest.raises(ValueError, match=message):
            function()


def test_NamedGeneric_without_type_parameter():
    class X(NamedGeneric):
        """ A class that declares no type parameter. """

    with pytest.raises(TypeError):
        X[int]


def test_NamedGeneric_subclass_of_subscripted():
    from discopy.tensor import Tensor

    class Real(Tensor[float]):
        """ A subclass of a subscripted class. """

    assert Tensor[float][int] is Tensor[int]
    with pytest.raises(TypeError):
        Real[int]


def test_encode_complex():
    assert encode_complex(1 + 2j) == {
        "factory": "complex", "re": 1.0, "im": 2.0}
    assert encode_complex(complex(0)) == {
        "factory": "complex", "re": 0.0, "im": 0.0}
    with pytest.raises(TypeError) as err:
        encode_complex(Ob("x"))
    assert "Ob" in str(err.value)


def test_decode_complex():
    assert decode_complex(encode_complex(1 + 2j)) == 1 + 2j
    for tree in ({"factory": "cat.Ob", "name": "x"},
                 {"re": 1, "im": 2},
                 {"factory": "complex", "re": 1},
                 {"factory": "complex", "re": 1, "im": 2, "name": "x"}):
        assert decode_complex(tree) == tree


def test_decode_fraction():
    from fractions import Fraction
    assert decode_fraction(encode_fraction(Fraction(3, -6))) == Fraction(-1, 2)
    for tree in ({"factory": "fractions.Fraction", "numerator": 1},
                 {"factory": "fractions.Fraction",
                  "numerator": 1, "denominator": -2},
                 {"factory": "fractions.Fraction",
                  "numerator": 1.5, "denominator": 2},
                 {"factory": "fractions.Fraction",
                  "numerator": True, "denominator": 2}):
        assert decode_fraction(tree) == tree


def test_dumps_fraction_phase():
    """ A spider with a rational phase serialises (rel-int/discopy-next#376).
    """
    from fractions import Fraction
    from discopy.quantum import zx
    diagram = zx.Z(1, 1, Fraction(1, 4)) >> zx.X(1, 2, Fraction(-1, 3))
    assert loads(dumps(diagram)) == diagram
    phase = loads(dumps(diagram)).inside[0].boxes[0].phase
    assert type(phase) is Fraction


@pytest.mark.parametrize("data", [
    1j, [1, 1j], [[1j, 2], {"key": 3j}], {"re": "a", "im": "b"},
    {"factory": "cat.Ob", "name": "x"}])
def test_dumps_complex_data(data):
    """ JSON has no complex numbers, so ``dumps`` encodes them as a pair of
    reals and ``loads`` reads them back, leaving every other datum alone. """
    box = cat.Box("f", Ob("x"), Ob("y"), data=data)
    assert loads(dumps(box)) == box


def test_dumps_complex_gate():
    """ Every quantum gate carries a complex array, so none of them used to
    serialise at all (discopy/discopy#775). """
    from discopy.quantum.gates import H, X, Y, Z, S, T
    for gate in (H, X, Y, Z, S, T, H >> X, H @ X):
        assert loads(dumps(gate)) == gate


def test_trees_written_by_main_still_load():
    """ Each line is a tree as `main` wrote it before tuples, arrays, numpy
    scalars and sympy had nodes (rel-int/discopy-next#168): it loads, and
    what it loads round-trips, though a box now writes the fields it is
    rebuilt from rather than the keys `main` wrote (#763). """
    with open("test/fixtures/trees.jsonl") as file:
        for raw in file.read().splitlines():
            value = loads(raw)
            assert loads(dumps(value)) == value


def test_types_shared_between_levels():
    """ The fixtures are the diagrams below as `main` wrote them while the
    levels from `spacial` to `comarkov` shared the types of `monoidal`, and
    the modules of `feedback`, `linear` and `dataflow` those of the first of
    their package (rel-int/discopy-next#679). Their pickles name the types of
    their level and load equal to the diagrams built now, but a tree names a
    type of another level, and types of two levels never mix (#838): it
    raises, as does the tree of a hypergraph. Read the old module name of
    the monoidal level of feedback in both formats. """
    import importlib

    class Unpickler(pickle.Unpickler):
        def find_class(self, module, name):
            if module == "discopy.feedback":
                module = "discopy.feedback.monoidal"
            return super().find_class(module, name)

    with open("test/fixtures/shared_types.jsonl") as file:
        *trees, graph = re.sub(
            r'feedback\.(?=[A-Z])', 'feedback.monoidal.', file.read()).splitlines()
    with open("test/fixtures/pickles/shared_types.pickle", "rb") as file:
        pickles = Unpickler(file).load()
    assert len(trees) == len(pickles) == 13
    for raw, (level, old) in zip(trees, pickles.items()):
        module = importlib.import_module(f"discopy.{level}")
        x, y = module.Ty("x"), module.Ty("y")
        f, g = module.Box("f", x @ y, y), module.Box("g", y @ x, x)
        assert old == f @ x >> g and type(old.dom) is module.Ty
        with pytest.raises(TypeError, match="Expected a type of"):
            loads(raw)
    with pytest.raises(TypeError, match="Expected a type of symmetric.Ty"):
        loads(graph)


@pytest.mark.parametrize("data", [
    (1, 2), ((1, (2, )), [3, (4, 5j)]), {"key": (), "other": [()]},
    np.int64(3), np.int8(-1), np.bool_(True), np.float32(0.5),
    np.complex64(1j)])
def test_dumps_tuple_and_numpy_scalar_data(data):
    box = cat.Box("f", Ob("x"), Ob("y"), data=data)
    loaded = loads(dumps(box))
    assert loaded == box and repr(loaded.data) == repr(data)
    assert type(loaded.data) is type(data)


def test_dumps_numpy_float64_as_a_float():
    """ A float64 is a Python float, which JSON writes as it always has. """
    box = cat.Box("f", Ob("x"), Ob("y"), data=np.float64(0.25))
    assert dumps(box) == dumps(cat.Box("f", Ob("x"), Ob("y"), data=0.25))
    assert loads(dumps(box)) == box


@pytest.mark.parametrize("array", [
    np.eye(2), np.array([[1, 2j], [3, 4]]), np.arange(6).reshape(1, 2, 3),
    np.zeros((0, 2), dtype=bool), np.array(7), np.array([1, 2], np.uint8)])
def test_dumps_ndarray_data(array):
    loaded = loads(dumps(cat.Box("f", Ob("x"), Ob("y"), data=array))).data
    assert isinstance(loaded, np.ndarray) and loaded.dtype == array.dtype
    assert loaded.shape == array.shape and (loaded == array).all()


def test_dumps_tensor_box():
    from discopy.tensor import Dim
    f = Box("f", Dim(2), Dim(2), np.eye(2))
    assert loads(dumps(f)) == f
    assert isinstance(loads(dumps(f)).data, np.ndarray)


def test_dumps_unknown_data():
    """ What `loads` would not read back, `dumps` refuses, unless it is
    given a `default` or a `cls` of its own for it. """
    import json
    ragged = np.empty(2, dtype=object)
    ragged[:] = [[1], [2, 3]]
    for data in ({1, 2}, np.longdouble(1), np.array([1], dtype=np.longdouble),
                 np.array(["a", "bc"]), np.array([(1, 2.)], "i4, f8"),
                 np.ma.array([1, 2], mask=[0, 1]), ragged,
                 np.array([1], ">i4"), {1: "a"}, {(1, 2): 3}):
        box = cat.Box("f", Ob("x"), Ob("y"), data=data)
        with pytest.raises(TypeError, match="not JSON serialisable"):
            dumps(box)
    box = cat.Box("f", Ob("x"), Ob("y"), data={"set": {2, 1}})
    encoder = type("Encoder", (json.JSONEncoder, ), {
        "default": lambda self, obj: sorted(obj)})
    for kwargs in [{"default": sorted}, {"cls": encoder}]:
        assert loads(dumps(box, **kwargs)).data == {"set": [1, 2]}


def test_dumps_sympy_data():
    sympy = pytest.importorskip("sympy")
    from discopy.quantum import Rz, zx
    phi = sympy.Symbol("phi")
    theta = sympy.Symbol("theta", real=True, positive=True)
    for data in (
            phi, theta, phi / 2 + sympy.pi, sympy.Rational(1, 3),
            sympy.Integer(-5), sympy.Float(0.1) + sympy.Float(0.2) * phi,
            sympy.Float("1.5", precision=100), sympy.Float(0),
            sympy.Float(0, precision=200) * phi,
            sympy.exp(sympy.I * sympy.pi * phi) * sympy.sqrt(2),
            sympy.sin(theta) ** 2 + sympy.atan2(phi, theta),
            sympy.Max(phi, 1) + sympy.Abs(sympy.conjugate(phi)),
            (phi, (theta, 1)), sympy.oo, sympy.nan, sympy.E):
        box = cat.Box("f", Ob("x"), Ob("y"), data=data)
        assert loads(dumps(box)) == box
        assert hash(loads(dumps(box))) == hash(box)
        assert repr(loads(dumps(box))) == repr(box)
    for diagram in (Rz(phi), Rz(phi) >> Rz(-phi / 2),
                    zx.Z(1, 1, phi), zx.X(2, 1, theta / 4)):
        assert loads(dumps(diagram)) == diagram


def test_dumps_sympy_outside_the_whitelist():
    sympy = pytest.importorskip("sympy")
    x, y = sympy.symbols("x y")
    for data in (sympy.Dummy("x"), sympy.Matrix([[1]]),
                 sympy.Function("f")(x), sympy.Symbol("x[0]"),
                 x + sympy.Function("sin")(x),
                 x * sympy.Function("Add")(x, y)):
        with pytest.raises(TypeError, match="not JSON serialisable"):
            dumps(cat.Box("f", Ob("x"), Ob("y"), data=data))


def test_loads_runs_no_code_from_a_file():
    """ `sympify` evaluates its string with `eval`, which a file should
    never reach: a node holding a string where sympy wants an expression,
    or a list where it wants an integer, is left as it is. """
    sympy = pytest.importorskip("sympy")
    import json
    import os
    flag = "DISCOPY_LOADS_RAN_CODE"
    payload = f"__import__('os').environ.setdefault({flag!r}, '1')"
    sympy.sympify(payload)
    assert os.environ.pop(flag) == "1"
    for node in (
            {"factory": "sympy.sin", "args": [payload]},
            {"factory": "sympy.Add", "args": [payload, payload]},
            {"factory": "sympy.Rational", "p": [payload], "q": 1},
            {"factory": "sympy.Integer", "p": payload},
            {"factory": "sympy.Float", "num": [payload], "precision": 53},
            {"factory": "sympy.Symbol", "name": "x",
             "assumptions": {"real": payload}},
            {"factory": "sympy.Pi", "args": [payload]},
            {"factory": "sympy.Function", "args": [payload]},
            {"factory": "numpy.ndarray", "dtype": [payload],
             "shape": [1], "flat": [payload]},
            {"factory": "numpy.sum", "item": [payload]},
            {"factory": "numpy.void", "item": 10 ** 12},
            {"factory": "numpy.int64", "item": "42"},
            {"factory": "sympy.Float", "num": "0.1", "precision": 10 ** 12},
            {"factory": "sympy.Float", "num": "0", "precision": 10 ** 7},
            {"factory": "sympy.Symbol", "name": "x",
             "assumptions": {"name": True}},
            {"factory": "sympy.Symbol", "name": "x",
             "assumptions": {"positive": True, "negative": True}},
            {"factory": "numpy.int8", "item": 1000},
            {"factory": "numpy.ndarray", "dtype": "uint8",
             "shape": [1], "flat": [-1]},
            {"factory": "numpy.ndarray", "dtype": "int64",
             "shape": [10 ** 12], "flat": [1]},
            {"factory": "numpy.ndarray", "dtype": "int64",
             "shape": [0, 10 ** 30], "flat": []},
            {"factory": "numpy.ndarray", "dtype": "int64",
             "shape": [0, 2 ** 63], "flat": []},
            {"factory": "numpy.ndarray", "dtype": "U500000000",
             "shape": [1], "flat": ["a"]},
            {"factory": "numpy.ndarray", "dtype": "O",
             "shape": [1], "flat": [payload]},
            {"factory": "sympy.Symbol", "name": payload}):
        box = cat.Box("f", Ob("x"), Ob("y"), data=node)
        raw = json.dumps(box.to_tree())
        assert loads(raw).data == node
    assert flag not in os.environ


def test_loads_leaves_malformed_sympy_alone():
    """ A node of the right types but a shape `encode_sympy` never writes
    is left as it is, rather than read as another class or raising. """
    pytest.importorskip("sympy")
    import json
    x = {"factory": "sympy.Symbol", "name": "x"}
    for node in (
            {"factory": "sympy.sin", "args": []},
            {"factory": "sympy.sin", "args": [x, x]},
            {"factory": "sympy.Pow", "args": [x]},
            {"factory": "sympy.atan2", "args": [x, x, x]},
            {"factory": "sympy.Integer", "p": 1, "q": 2},
            {"factory": "sympy.Rational", "p": 1},
            {"factory": "sympy.Rational", "p": 1, "q": 1},
            {"factory": "sympy.Rational", "p": 1, "q": 0}):
        box = cat.Box("f", Ob("x"), Ob("y"), data=node)
        data = loads(json.dumps(box.to_tree())).data
        assert isinstance(data, dict) and data.keys() == node.keys()
        assert data["factory"] == node["factory"]


def test_resolve_factory_reads_classes_of_discopy_only():
    """ A file names classes of DisCoPy, and types of builtins and numpy as
    their parameters, never what a module of DisCoPy imports. """
    for name in ("utils.json.loads", "utils.builtins.eval", "cat",
                 "cat.Box.from_tree", "f2py", "tensor.Tensor[utils.Path]"):
        with pytest.raises(AttributeError):
            resolve_factory(name)


def test_named_generic_pickle_roundtrip():
    from discopy.hypergraph import Diagram, Ty
    from discopy.matrix import Matrix
    from discopy.monoidal import List
    from discopy.quantum import Circuit, Ket, qubit
    from discopy.tensor import Dim, Tensor
    for x in (Tensor[float]([1.0], dom=Dim(1), cod=Dim(1)),
              Matrix[float]([1.0], 1, 1),
              List[int]((1, 2)), List[type]((int, )),
              Box("f", Dim(1), Dim(1), data=[1.0]),
              Diagram.id(Ty("x")).to_hypergraph(),
              Ket(0) >> Circuit.id(qubit)):
        y = pickle.loads(pickle.dumps(x))
        assert type(y) is type(x) and y == x
        assert "__class_getitem__values__" not in y.__dict__


def test_named_generic_setstate_reads_an_old_pickle():
    from discopy.tensor import Dim
    box, state = Box.__new__(Box), {
        "z": 0, "name": "f", "data": None, "is_dagger": False,
        "dom": Dim(1), "cod": Dim(1), "inside": (),
        "__class_getitem__values__": (float, )}
    box.__setstate__(state)
    assert type(box) is Box[float] and box.dtype is float
    assert "__class_getitem__values__" not in box.__dict__

def test_resolve_factory_dtype():
    import numpy as np
    from discopy import cat, tensor
    assert resolve_factory("discopy.cat.Box") == cat.Box
    assert resolve_factory("float") == float
    assert resolve_factory("float64") == np.float64
    assert resolve_factory("tensor.Box[float]") == tensor.Box[float]
    assert resolve_factory("tensor.Box[float64]") == tensor.Box[np.float64]
    with pytest.raises(AttributeError):
        resolve_factory("tensor.Box[NotAType]")
    with pytest.raises(AttributeError):
        resolve_factory("pi")


def test_tensor_tree_roundtrip():
    # No tensor box round-tripped through its tree, see #781.
    from discopy.tensor import Dim
    box = Box("f", Dim(2), Dim(3), [[1., 2., 3.], [4., 5., 6.]])
    for x in (box, box >> box.dagger(), Box("g", Dim(1), Dim(1), [2.])):
        assert loads(dumps(x)) == x
    # A dtype asked for explicitly is not the one the array implies.
    subscripted = Box[complex]("f", Dim(1), Dim(1), [1.])
    assert loads(dumps(subscripted)) == subscripted\
        != Box("f", Dim(1), Dim(1), [1.])
def test_unbiased_keyword_operand():
    """ An operand passed by keyword is composed, not dropped. """
    from discopy.cat import Functor
    x, y, z = Ob("x"), Ob("y"), Ob("z")
    F, G = Functor({x: y}, {}), Functor({y: z}, {})
    assert F.then(other=G)(x) == F.then(G)(x) == z
    assert F.then() == F


DETERMINISTIC_HASHES = """
from discopy import (cat, monoidal, symmetric, copydiscard, comarkov,
hypergraph,
                     closed, rigid, tensor, matrix, python, testable)
x, y = monoidal.Ty('x'), monoidal.Ty('y')
f = monoidal.Box('f', x, y)
g = cat.Box('f', cat.Ob('x'), cat.Ob('y'))
print([hash(value) for value in (
    cat.Ob('x'), g, g + g, g.bubble(data=1), g >> g.dagger(),
    x, monoidal.Wire('x'), f, monoidal.Layer(f), f >> f.dagger(), f.bubble(),
    symmetric.Diagram.permutation((1, 0), symmetric.Ty('x', 'y')),
    copydiscard.Copy(copydiscard.Ty('x')), comarkov.Merge(comarkov.Ty('x')),
    hypergraph.Spider(1, 2, hypergraph.Ty('x')),
    rigid.Cup(rigid.Ty('x'), rigid.Ty('x').r),
    closed.monoidal.Ty('x') >> closed.monoidal.Ty('y'),
    closed.copydiscard.Ty('x') >> closed.copydiscard.Ty('y'), matrix.NumPy(),
    tensor.Box('g', tensor.Dim(2), tensor.Dim(2), [1, 0, 0, 1]),
    tensor.Box('g', tensor.Dim(2), tensor.Dim(2), [1, 0, 0, 1]).bubble(),
    tensor.Box('g', tensor.Dim(2), tensor.Dim(2)).bubble(func=abs).bubble(),
    tensor.Diff('x', abs), cat.Arrow.associativity,
    monoidal.List[type](int, str), python.Ty(int, str),
    testable.Equation(g, g.dagger()))])
"""


def test_deterministic_hashes():
    """
    The hash of an arrow is the hash of its :meth:`setoid`, so a setoid
    leading with the class itself leads with the address of a class object:
    `hash` then answers a fresh number in every interpreter, which the
    determinism of `STYLE.md` rules out. One value per module that leads a
    setoid or a `__hash__`, hashed in two interpreters with `PYTHONHASHSEED`
    fixed, see #479. A function is compared but not hashed, since its hash
    is an address too: the func of a `tensor.Elementwise` or a `tensor.Diff`,
    and that of a `testable.Declaration`, see #506.

    A `List` of classes, i.e. `python.Ty`, is here rather than in
    `test_setoid_holds_no_class` because a list hashes without a setoid, so
    this is its only oracle — and it is one that passes on a machine whose
    class objects happen to sit still, which is how both of this head's own
    class components got through a local run and failed on CI.
    """
    def hashes():
        return subprocess.run(
            [sys.executable, "-c", DETERMINISTIC_HASHES],
            check=True, text=True, capture_output=True,
            env=dict(os.environ, PYTHONHASHSEED="0")).stdout
    assert hashes() == hashes()


def test_setoid_holds_no_class():
    """
    A class in a setoid is an address in the hash whatever leads it: the hash
    of a class object is its identity, so `tensor.Box.setoid`'s `dtype` moved
    between interpreters whether or not the key before it did, see #479.
    """
    from discopy import monoidal, tensor
    from discopy.quantum import gates
    x, y = monoidal.Ty("x"), monoidal.Ty("y")
    f = monoidal.Box("f", x, y)
    values = (
        Box("g", tensor.Dim(2), tensor.Dim(2), [1, 0, 0, 1]),
        Box[complex]("g", tensor.Dim(1), tensor.Dim(1), [1]),
        Box("h", tensor.Dim(1), tensor.Dim(1)), gates.Rz(0.25),
        cat.Box("f", Ob("x"), Ob("y")), f, f >> f.dagger())

    def components(value, depth=0):
        if isinstance(value, tuple) and depth < 8:
            for item in value:
                yield from components(item, depth + 1)
        else:
            yield value
    for value in values:
        for component in components(value.setoid()):
            assert not isinstance(component, type), (value, component)


def test_get_origin_of_a_union_it_cannot_combine():
    from typing import Literal, Union
    union = Union[int, Literal[1]]
    assert get_origin(union) == union and isinstance(1, get_origin(union))


def test_Node_reads_back_from_its_repr():
    from discopy import monoidal
    red, green = map(monoidal.Colour, ("red", "green"))
    x, y = monoidal.Ty("x"), monoidal.Ty(monoidal.Wire("x", red, green))
    for value in (x, y, monoidal.Box("f", y, y), "x", 1.5):
        node = Node("box", box=value, j=0)
        assert eval(repr(node)) == node
    assert repr(Node("dom", x=x)) != repr(Node("dom", x=y))
    from fractions import Fraction
    assert hash(Node("box", j=Fraction(1, 1))) == hash(Node("box", j=1))


def test_Node_hash_agrees_with_equality():
    """
    Equal ``Node`` instances always share a hash, including across numerically
    equal Python types, and unhashable data values still hash safely.
    """
    from fractions import Fraction
    from discopy import monoidal

    for u, v in (
            (1, 1.0),
            (1, True),
            (1, 1 + 0j),
            (Fraction(1, 2), 0.5),
            (Fraction(1, 1), 1),
            ({1, 2}, frozenset({2, 1})),
            ([1, 2], [1.0, 2.0]),
            ({"a": 1, "b": 2}, {"b": 2.0, "a": 1})):
        a, b = Node("x", v=u), Node("x", v=v)
        assert a == b
        assert hash(a) == hash(b)
        assert len({a, b}) == 1

    x = monoidal.Ty("x")
    unhashable_box = monoidal.Box("f", x, x, data=[1, 2])
    n1 = Node("box", box=unhashable_box, j=0)
    n2 = Node("box", box=monoidal.Box("f", x, x, data=[1, 2]), j=0)
    assert n1 is not n2 and n1 == n2 and hash(n1) == hash(n2)

    class Unhashable:
        __hash__ = None

        def __eq__(self, other):
            return isinstance(other, Unhashable)

        def __str__(self):
            return str(id(self))

    a, b = Node("x", v=Unhashable()), Node("x", v=Unhashable())
    assert a == b and hash(a) == hash(b)

    cyclic_list, cyclic_dict = [1], {"a": 1}
    cyclic_list.append(cyclic_list)
    cyclic_dict["self"] = cyclic_dict
    for value in (cyclic_list, cyclic_dict):
        node = Node("x", v=value)
        assert hash(node) == hash(node)


@pytest.mark.parametrize("name", [" ", "$ $"])
def test_blank_name_draws_no_label(name):
    X = rigid.Ty(name)
    assert rigid.Box(name, X, X).to_latex() == X.to_latex() == ""


def test_crlf_label_draws_as_one_space():
    assert rigid.Ty("a\r\nb").to_latex() == r"\text{a b}"


@pytest.mark.parametrize(
    "name", [" ", "$ $", "&", '"', "`", "a\nb", "a\\b", "a\rb", "$a\nb$"])
@pytest.mark.parametrize("params", [{}, {"to_tikz": True}, {"format": "typst"}])
def test_any_name_is_a_label(name, params):
    import matplotlib
    matplotlib.use("Agg")
    from discopy.monoidal import Ty, Box
    if params.get("format") == "typst":
        pytest.importorskip("typst")
    for f in [Box(name, Ty("x"), Ty("y")), Box(name, Ty("x"), Ty("y"))[::-1],
              Box("f", Ty(name), Ty("y"))]:
        f.draw(show=False, **params)


def test_to_manim_label_with_a_space():
    pytest.importorskip("manim")
    from discopy.monoidal import Box, Ty
    x = Ty("x")
    assert Box("a b", x, x).to_manim().family_members_with_points()
    assert Box("f", Ty("a b"), x).to_manim().family_members_with_points()
