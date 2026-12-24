# -*- coding: utf-8 -*-

import itertools
from collections.abc import Callable
from typing import List
from pytest import raises

from discopy import feedback
from discopy.quantum import zx
from discopy.closed.monoidal import *
from discopy.cospan.hypergraph import Functor, Hypergraph
from discopy.python import Function, Ty, exp
from discopy.utils import Divergence
from discopy.utils import AxiomError


def test_Function():
    x, y, z = Ty(complex), Ty(bool), Ty(float)
    f = Function(dom=y, cod=exp(z, x),
                 inside=lambda y: lambda x: abs(x) ** 2 if y else 0)
    g = Function(dom=x @ y, cod=z, inside=lambda x, y: f(y)(x))

    assert f.uncurry().curry()(True)(1j) == f(True)(1j)
    assert f.uncurry(left=False).curry(left=False)(True)(1j) == f(True)(1j)
    assert g.curry().uncurry()(1j, True) == g(1j, True)
    assert g.curry(left=False).uncurry(left=False)(1j, True) == g(1j, True)


def test_curry_the_unit():
    """ Currying the unit is the identity on objects too, see #1000. """
    B = Ty(bool)
    f = Function(lambda x: not x, B, B)
    assert exp(B, Ty()) == f.curry(0).cod == B
    assert Function.currying_eta_right(B, Ty())
    assert Function.currying_symmetry(f, Ty())


def test_curry_uncurry_n():
    """ ``uncurry(n)`` takes abc's ``n``: no object is the identity, and it
    inverts ``curry(n)`` on either side, recursing on nested exponentials. """
    f = Function(lambda x, y: x - y, (int, int), (int, ))
    h = Function(lambda a, b, c: 100 * a + 10 * b + c, (int, ) * 3, (int, ))
    for left in (True, False):
        assert f.curry(0, left) == f == f.uncurry(0, left)
        g = f.curry(left=left)
        assert g.uncurry(0, left) == g
        assert g.uncurry(0, left)(3)(2) == (1 if left else -1)
        assert g.uncurry(1, left).dom == f.dom
        assert g.uncurry(1, left)(5, 2) == 3
        assert h.curry(2, left).uncurry(2, left)(1, 2, 3) == 123
        nested = h.curry(left=left).curry(left=left)
        assert nested.uncurry(2, left).dom == h.dom
        assert nested.uncurry(2, left)(1, 2, 3) == 123
        with raises(ValueError, match="Cannot uncurry 1 of the 2"):
            h.curry(2, left).uncurry(1, left)
        with raises(ValueError, match="exponential"):
            f.uncurry(1, left)
        with raises(ValueError, match="exponential"):
            Function(lambda: abs, (), (Callable[[int], int], )).uncurry()


def test_curry_out_of_range():
    f = Function(lambda a: a, (int, ), (int, ))
    for n, left in itertools.product((-1, 2), (True, False)):
        with raises(ValueError, match="Cannot split"):
            f.curry(n, left=left)


def test_tensor_unit_is_empty():
    """ The unit of `tensor` is the empty argument list, so no operand can
    swallow the ones that follow it. """
    f, g = Function.id((int, )), Function.id((bool, ))
    assert f.tensor() == f
    assert f.tensor(g).dom == Ty(int, bool)
    assert f.tensor(g, f).dom == Ty(int, bool, int)


def test_fixed_point():
    from math import sqrt
    phi = Function(lambda x: 1 + x / (1 + x), float, float).fix()
    assert phi.dom == Ty() and phi.cod == Ty(float)
    assert phi() == (1 + sqrt(5)) / 2
    pair = Function(lambda a, x, y: (a, x), (int, int, int), (int, int))
    assert pair.fix(2).dom == Ty(int) and pair.fix(2)(3) == (3, 3)
    with raises(AxiomError):
        Function(lambda x, y: x, (int, int), str).fix()
    with raises(Divergence):
        Function(lambda x: (x + 1) % 3, int, int).fix()()


def test_trace():
    f = Function(lambda x, y: (x + y, 1), (int, int), (int, int))
    assert f.trace().dom == Ty(int) == f.trace().cod and f.trace()(5) == 6
    g = Function(lambda x, y, z: (x, y, z), (int, int, int), (int, int, int))
    assert g.trace(2).dom == Ty(int) == g.trace(2).cod and g.trace(2)(7) == 7
    h = Function(lambda y, x: (1, x + y), (int, int), (int, int))
    assert h.trace(left=True)(5) == 6
    assert h.trace(left=True).dom == Ty(int) == h.trace(left=True).cod
    with raises(AxiomError):
        Function(lambda x, y: ("y", x), (int, int), (str, int)
                 ).trace(left=True)
    with raises(AxiomError):
        Function(lambda x, y: (x, "y"), (int, int), (int, str)).trace()


def test_trace_axioms():
    """ The laws of traced categories, on feedback with a unique fixed point
    so that the iteration reaches it whatever the seed. """
    X = Ty(int)
    f = Function(lambda a, x: (a + x, min(x + 1, a)), X @ X, X @ X)
    g = Function(lambda a, x, y: (a + x + y, min(x + 1, a), min(y + 1, x)),
                 X @ X @ X, X @ X @ X)
    h = Function(lambda x: x + 1, X, X)

    def eq(*fs):
        inputs = itertools.product(range(4), repeat=len(fs[0].dom))
        return all(fs[0].is_parallel(k) for k in fs) and all(
            len({k(*xs) for k in fs}) == 1 for xs in inputs)

    assert f.trace(0) == f and eq(g.trace(2), g.trace().trace())  # Vanishing
    assert eq(Function.swap(X, X).trace(), Function.id(X))  # Yanking
    assert eq((f >> X @ h).trace(), (X @ h >> f).trace())  # Sliding
    assert eq((h @ X >> f).trace(), h >> f.trace())  # Left-naturality
    assert eq((f >> h @ X).trace(), f.trace() >> h)  # Right-naturality
    assert eq((X @ f).trace(), X @ f.trace())  # Superposing


def test_list_generic_in_function():
    func = Function(sum, List[int], int)
    assert func([1, 2, 3]) == 6


def test_hash():
    f = Function(lambda x: x, int, int)
    assert hash(f) == hash(Function(f.inside, int, int)) and {f: 0}[f] == 0
    assert f != Function(f.inside, int, str)


def test_Functor_into_Function_folds_with_matmul():
    from discopy import monoidal
    from discopy.monoidal import Ty, Box, Functor

    # python.Function.ob is a free monoid List[type], so a Functor folds the
    # image of a type with the monoid product @, not tuple + (issue #728).
    assert issubclass(Function.ob, monoidal.List[type])
    x = Ty("x")
    g = Box("g", x @ x, x)
    F = Functor(ob_map={x: bool}, ar_map={g: lambda a, b: a and b}, cod=Function)
    assert F(x @ x) == F(x) @ F(x) == Function.ob(bool, bool)
    assert F(Ty()) == Function.ob()
    assert F(g)(True, True) is True and F(g)(True, False) is False


def test_type_checking():
    f = Function(lambda n: (n, n), Ty(int), Ty(int, int, int))
    with raises(ValueError):
        f(1, 2)  # Two arguments for a domain of one.
    with raises(RuntimeError):
        f(1)  # Two outputs for a codomain of three.


def test_Hypergraph_call():
    add = Function(lambda x, y: x + y, (int, int), (int, ))

    # A wire copied into both addends and the other one forwarded: the value
    # on wire 0 is read twice (by the box and by the output) and wire 1 once.
    f = Hypergraph[Function](
        dom=Ty(int, int), cod=Ty(int, int),
        boxes=(add, ),
        wires=((0, 1), (((1, 0), (2, )), ), (2, 0)))
    assert f(2, 3) == (5, 2)

    # A discarded input (wire 1 is read by nothing) and a single output.
    g = Hypergraph[Function](
        dom=Ty(int, int), cod=Ty(int),
        boxes=(), wires=((0, 1), (), (0, )))
    assert g(2, 3) == 2

    # Tensoring hypergraphs of Python functions concatenates their types.
    assert (f @ g)(1, 2, 3, 4) == (3, 1, 3)

    # A single output of type tuple is one value on one wire, not several;
    # Function's own type check splits it the same way (B80 of #31).
    pair = Function(lambda x: (x, x), int, tuple)
    h = Hypergraph[Function](
        dom=Ty(int), cod=Ty(tuple), boxes=(pair, ),
        wires=((0, ), (((0, ), (1, )), ), (1, )))
    with Function.no_type_checking:
        assert h(1) == (1, 1)

    with raises(ValueError, match="Expected 2 wires for"):
        g(2)

    # A box that returns the wrong number of values is caught by evaluation.
    wrong = Function(lambda x: (x, x, x), (int, ), (int, int))
    h = Hypergraph[Function](
        dom=Ty(int), cod=Ty(int, int), boxes=(wrong, ),
        wires=((0, ), (((0, ), (1, 2)), ), (1, 2)))
    with Function.no_type_checking:
        with raises(ValueError, match="Expected 2 wires for"):
            h(1)


def test_Hypergraph_axioms():
    swap = Function(lambda x, y: (y, x), (int, int), (int, int))
    add = Function(lambda x, y: x + y, (int, int), (int, ))

    # Not causal: the swap reads wires that only its own output produces.
    not_causal = Hypergraph[Function](
        Ty(int), Ty(int), (swap, ), ((0, ), (((0, 1), (1, 2)), ), (2, )))
    with raises(AxiomError, match="is not causal"):
        not_causal(5)

    # Not left-monogamous: wire 0 is produced by the input and the box.
    with raises(AxiomError, match="each spider needs one producer"):
        Hypergraph[Function](
            Ty(int), Ty(int), (add, ), ((0, ), (((0, 0), (0, )), ), (0, )))


def test_Hypergraph_representation():
    add = Function(lambda x, y: x + y, (int, int), (int, ))
    f, g = (Hypergraph[Function](
        dom=Ty(int, int), cod=Ty(int), boxes=(add, ),
        wires=((0, 1), (((0, 1), (2, )), ), (2, ))) for _ in range(2))
    assert f == g and hash(f) == hash(g)
    assert f != Hypergraph[Function](
        dom=Ty(int, int), cod=Ty(int), boxes=(), wires=((0, 1), (), (0, )))
    assert repr(f).startswith(
        "cospan.hypergraph.Hypergraph[python.multiplicative.Function](dom=")


def test_Functor_wraps_callables():
    from discopy.symmetric import Ty as T, Box, Layer

    # A raw callable in ar_map is wrapped into a Function whose boundaries are
    # the images of the box's, mapped atom by atom like the spider types.
    x = T("x")
    f = Box("f", x @ x, x)
    F = Functor({x: int}, {f: lambda a, b: a + b}, cod=Function)
    assert F(x @ x) == Ty(int, int) and F(T()) == Ty()
    assert F(f.to_hypergraph())(1, 2) == 3

    # An arrow that is also a coloured monoid, e.g. a layer, is left to
    # cat.Functor rather than mapped atom by atom.
    add = Function(lambda a, b: a + b, (int, int), int)
    assert Functor({x: int}, lambda _: add, cod=Function)(Layer(f)) == add


def adder_step(full_adder, adder, k):
    """ One incremental ripple-carry step: adder(k) -> adder(k + 1). """
    factory = type(full_adder)
    bit = full_adder.dom[:1]
    reorder1 = list(range(1, k + 1)) + [0, k + 1, k + 2]
    reorder2 = [k] + list(range(k)) + [k + 1]
    step = adder.tensor(factory.id(bit @ bit))
    step = step.then(factory.permutation(reorder1, step.cod))
    step = step.then(factory.id(bit ** k).tensor(full_adder))
    return step.then(factory.permutation(reorder2, step.cod))


def test_Hypergraph_adder():
    """ The carry-save adder of the #346 benchmark, evaluated directly as a
    hypergraph of Python functions rather than compiled to a diagram. """
    from discopy.symmetric import Ty, Box

    bit = Ty("bit")
    full_adder = Box("FA", bit @ bit @ bit, bit @ bit)

    def full_adder_function(a, b, carry_in):
        return a ^ b ^ carry_in, (a & b) | (carry_in & (a ^ b))

    fa = Function(full_adder_function, (int, int, int), (int, int))

    def carry_save_value(outputs):
        return outputs[0] + 2 * sum(outputs[1:])

    F = Functor({bit: int}, {full_adder: fa}, cod=Function)
    full_adder_hg = full_adder.to_hypergraph()
    adder = full_adder_hg
    for k in range(1, 5):
        compiled = F(adder)
        # The swaps of the reordering permutations are absorbed into the
        # wiring, so the only boxes left are the full adders themselves.
        assert all(box == fa for box in compiled.boxes)
        for bits in itertools.product((0, 1), repeat=len(compiled.dom)):
            assert carry_save_value(compiled(*bits)) == sum(bits)
        adder = adder_step(full_adder_hg, adder, k)


def test_fix_vanishing_and_range():
    f = Function(lambda x, y: (x + y, 1), (int, int), (int, int))
    assert f.fix(0) == f and f.trace(0) == f
    for n in (-1, 3):
        with raises(ValueError):
            f.fix(n)
        with raises(ValueError):
            f.trace(n)


def test_trace_takes_the_keyword_form():
    f = Function(lambda x, y: (x + y, 1), (int, int), (int, int))
    assert f.trace()(5) == f.trace(mem=int)(5)\
        == f.trace(dom=int, cod=int, mem=int)(5) == 6
    with raises(TypeError):
        f.trace(1, mem=int)
    with raises(AxiomError):
        f.trace(mem=str)
    with raises(AxiomError):
        f.trace(dom=str, cod=int, mem=int)


def test_tuple_valued_wire():
    pair = Function(lambda x: (x, x), int, tuple)
    assert pair(1) == (1, 1)
    assert (Function.id(Ty(int)) @ pair)(1, 2) == (1, (2, 2))
    assert (pair >> Function.id(Ty(tuple)))(3) == (3, 3)
    assert Function.swap(Ty(tuple), Ty(int))((1, 2), 3) == (3, (1, 2))
    step = Function(lambda x, t: (x, ) * 2, (int, tuple), tuple)
    assert step.fix()(1) == (1, 1)


def test_functor_casts_a_tuple_image():
    x = feedback.monoidal.Ty("x")
    F = feedback.monoidal.Functor(
        ob_map={x: (float, int)}, ar_map={}, cod=Function)
    assert F(x) == Ty(float, int) and len(F(x)) == 2
    G = feedback.monoidal.Functor(ob_map={x: (1, 1)}, ar_map={}, cod=zx.Diagram)
    assert G(x) == zx.Nat(2)


def test_subclass_as_functor_codomain():
    """ The reproducer of rel-int/discopy-next#463. """
    from discopy import copydiscard
    from discopy.utils import category

    @category
    class Sub(Function):
        """ A subclass of ``Function``, e.g. one with its own ``__call__``. """

    G = copydiscard.Ty("G")
    F = copydiscard.Functor({G: tuple}, {}, cod=Sub)
    structure = [F(box) for box in (
        copydiscard.Id(G), copydiscard.Copy(G), copydiscard.Discard(G),
        copydiscard.Swap(G, G), copydiscard.Copy(G) @ copydiscard.Copy(G))]
    assert all(isinstance(f, Sub) for f in structure)

    sort = copydiscard.Copy(G) >> copydiscard.Swap(G, G) >> copydiscard.Discard(G) @ G
    assert isinstance(F(sort), Sub) and F(sort)((1, 2)) == (1, 2)

    x = Sub.ob(int)
    assert all(isinstance(f, Sub) for f in (
        Sub.permutation((1, 0), (x, x)), Sub.braid(x, x), Sub.ev(x, x),
        Sub(lambda a, b: a + b, x @ x, x).curry(),
        Sub(lambda a, b: a + b, x @ x, x).curry().uncurry(),
        Sub(lambda a, b: a + b, x @ x, x).fix(),
        Sub(lambda a, b: (a + b, 1), x @ x, x @ x).trace()))
