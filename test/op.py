from pytest import raises

from discopy import op
from discopy.abc import Nat
from discopy.testable import Testable
from discopy.matrix import Matrix
from discopy.python.finset import Function


def test_enrolled():
    """ The opposites of integer matrices are checked by the matrix. """
    enrolled = Testable.enrolled()
    for level in (
            op.Category, op.Monoidal, op.Symmetric, op.Markov, op.Comarkov):
        assert level[Matrix[int]] in enrolled


def test_FinSet_op():
    FinSetOp, one, two = op.Markov[Function], Nat(1), Nat(2)
    assert FinSetOp.copy(one) == FinSetOp(Function([0, 0], 2, 1))
    assert FinSetOp.swap(one, two) == FinSetOp(Function.swap(two, one))
    assert FinSetOp.discard(two).dom == two
    assert FinSetOp.discard(two).cod == Nat(0)
    assert op.Comarkov.merge(one).inside == FinSetOp.copy(one)


def test_transparency():
    for arrow in (
            op.Markov[Matrix[int]].copy(Nat(1)),
            op.Markov.copy(Nat(1)), op.Comarkov.merge(Nat(1))):
        assert eval(repr(arrow), type(arrow).environment()) == arrow


def test_wrong_category():
    with raises(TypeError):
        op.Markov[Function](Matrix[int].id(1))
    with raises(TypeError):
        op.Comarkov[Matrix[int]].id(1) >> op.Markov[Matrix[int]].id(1)


def test_functor_into_matrices():
    """ The action of a functor into matrices reads its image backwards. """
    from discopy.copydiscard import Ty, Box, Diagram, Functor
    x = Ty("x")
    f = Box("f", x, x @ x)
    F = Functor({x: 1}, {f: Matrix[int]([1, 1], 1, 2)}, cod=Matrix[int])
    G = op.Op(F)
    assert G.cod is op.Markov[Matrix[int]]
    h = op.Op(Diagram)(f >> Diagram.discard(x) @ x)
    assert G(h) == G(op.Op(Diagram)(Diagram.discard(x) @ x)) >> G(
        op.Op(Diagram)(f))
    assert G(h).inside == F(f >> Diagram.discard(x) @ x)
    assert op.Op(G) == F and op.Op(op.Op(G)) == G


def test_functor_from_a_plain_opposite():
    """ The opposite of an opposite with less structure than its category
    is wrapped again, so that the opposite is involutive and the action of
    a functor from it reads its own domain. """
    from discopy import cat
    M = Matrix[int]
    for level in (op.Category, op.Monoidal, op.Symmetric, op.Comarkov):
        assert op.Op(op.Op(level[M])) is level[M]
    F = cat.Functor(
        lambda n: n, lambda f: f.inside.dagger(),
        dom=op.Category[M], cod=M)
    m = op.Op(F).dom(op.Category[M](M([1, 2], 1, 2)))
    assert op.Op(F)(m) == op.Markov[M](M([1, 2], 2, 1))
    assert op.Op(op.Op(F))(m.inside) == F(m.inside)


def test_functor_then_a_plain_functor():
    from discopy import cat
    x, y = cat.Ob("x"), cat.Ob("y")
    f = cat.Box("f", x, y)
    G = cat.Functor({x: y, y: x}, {f: f[::-1]})
    assert op.Op(G) >> cat.Functor.id(op.Category) == op.Op(G)
    unwrap = cat.Functor(lambda x: x, lambda f: f.inside[::-1],
                         dom=op.Category, cod=cat.Arrow)
    assert (op.Op(G) >> unwrap)(op.Category(f)) == f


def test_not_a_category():
    with raises(TypeError):
        op.Op(42)
    with raises(TypeError):
        op.opposite(42)


def test_equation_quotient():
    from discopy.python import Function
    OpFn = op.Category[Function]
    f = Function(lambda x: x + 1, int, int)
    g = Function(lambda x: 1 + x, int, int)
    h = Function(lambda x: x + 2, int, int)
    k = Function(lambda x: x + 1, int, object)
    assert OpFn.Equation(OpFn(f), OpFn(g))
    assert not OpFn.Equation(OpFn(f), OpFn(h))
    assert not OpFn.Equation(OpFn(f), OpFn(k))

