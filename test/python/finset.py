# -*- coding: utf-8 -*-

from pytest import raises


def test_FinSet():
    from discopy.copydiscard import Ty, Diagram, Functor
    from discopy.python import finset

    p = finset.Permutation.swap(2, 3)
    assert isinstance(p, finset.Function)
    assert isinstance(p, finset.PROP)
    assert p == (3, 4, 0, 1, 2)
    assert p[-1] == 2
    assert p >> p.dagger() == finset.Permutation.id(5)
    assert p @ finset.Permutation((1, 0)) == (3, 4, 0, 1, 2, 6, 5)
    assert finset.Function.swap(2, 3).inside == list(p)
    assert finset.Permutation((1, 0, 3, 2)).cycles() == ((0, 1), (2, 3))
    assert finset.Permutation.from_cycles([(0, 1), (2, 3)], 4)\
        == (1, 0, 3, 2)
    assert finset.Permutation((1, 0)).is_fixpoint_free_involution()
    assert finset.Permutation.is_swap([1, 0])
    assert not finset.Permutation.is_swap([0, 1])
    assert not finset.Function([1, 0, 0], 3, 2).is_swap()
    assert not finset.Permutation((0,)).is_fixpoint_free_involution()
    assert finset.Permutation.identity(2) == (0, 1)
    assert finset.Permutation((1, 0)).then((1, 0)) == (0, 1)
    assert finset.Permutation((1, 0, 2)).then((1, 2, 0)) == (2, 1, 0)
    assert finset.Permutation((1, 2, 0)).dagger() == (2, 0, 1)
    assert finset.Permutation((1, 0, 2)).rotate() == (0, 2, 1)
    assert finset.Permutation((1, 0, 2)).conjugate((2, 0, 1))\
        == (2, 1, 0)
    assert finset.Permutation((1, 2, 0)).cycle(1) == (1, 2, 0)
    assert finset.Permutation((1, 2, 0)).cycle(-1) == (2, 0, 1)
    assert finset.Permutation((1, 0, 3, 2)).coequalizer(
        finset.Permutation((0, 2, 1, 3))) == {0: 0, 1: 0, 2: 0, 3: 0}
    with raises(ValueError, match=r"permutation of range\(2\), got \(0, 0\)"):
        finset.Permutation((0, 0))
    with raises(ValueError):
        finset.Permutation((0,), size=2)
    with raises(ValueError):
        finset.Permutation.from_cycles([(0, 0)], 1)
    with raises(ValueError):
        finset.Permutation.from_cycles([(0, 2)], 2)
    with raises(ValueError):
        finset.Permutation.from_cycles([(0, 1), (1, 2)], 3)
    with raises(ValueError):
        finset.Permutation.from_transpositions([(0, 0)], 2)
    with raises(ValueError):
        finset.Permutation.from_transpositions([(0, 2)], 2)
    with raises(ValueError):
        finset.Permutation.from_transpositions([(0, 1), (1, 2)], 4)
    with raises(ValueError):
        finset.Permutation((0,)).cycle(1)
    function = finset.Function([1, 0], 2, 2)
    permutation = finset.Permutation((1, 0))
    assert list(function) == [1, 0]
    assert function.index(0) == permutation.index(0) == 1
    assert function[-1] == permutation[-1] == 0
    with raises(IndexError):
        permutation[2]
    with raises(ValueError):
        permutation.index(2)
    assert finset.Function({0: 1, 1: 0}, 2, 2) == function
    with raises(ValueError):
        finset.Function([0], 2, 1)
    assert finset.Function.permutation([1, 2, 0], [1, 1, 1]).inside\
        == [2, 0, 1]
    assert finset.Function.permutation([0, 1], [1, 1])\
        == finset.Function.id(2)
    assert permutation != [1, 0] and hash(permutation) == hash((1, 0))
    assert permutation.embed([2, 0], 3) == (2, 1, 0)

    x = Ty("x")
    copy, discard, swap = Diagram.copy(x), Diagram.copy(x, 0), Diagram.swap(x, x)
    F = Functor({x: 1}, {}, cod=finset.Cofunction)

    assert F(copy >> discard @ x) == F(Diagram.id(x)) == F(copy >> x @ discard)
    assert F(copy >> copy @ x) == F(Diagram.copy(x, 3)) == F(copy >> x @ copy)
    assert F(copy >> swap) == F(copy)


def test_gather():
    from discopy.python import finset

    assert finset.Permutation.gather([2, 0], 4, offset=1) == (1, 2, 0, 3)
    assert finset.Permutation.gather([1], 3, offset=2) == (0, 2, 1)
    assert finset.Permutation.gather([], 2) == (0, 1)
    with raises(ValueError):
        finset.Permutation.gather([0, 0], 2)
    with raises(ValueError):
        finset.Permutation.gather([1], 3, offset=3)


def test_Permutation_repr():
    from discopy import group, python  # noqa: F401, read by eval
    from discopy.python import finset

    p = finset.Permutation((2, 0, 1))
    assert repr(p) == "python.finset.Permutation((2, 0, 1))"
    assert str(p) == "(2, 0, 1)"
    assert type(eval(repr(p))) is finset.Permutation and eval(repr(p)) == p
    assert eval(repr(p)).dagger() == (1, 2, 0)
    assert p == (2, 0, 1) and hash(p) == hash((2, 0, 1))
    assert repr(group.Symmetric[3](p)) == "Symmetric[3]((2, 0, 1))"


def test_Function_swap_is_symmetric():
    from itertools import product
    from discopy.python.finset import Function
    for x, y, z in product(range(4), repeat=3):
        assert Function.swap(x, y + z) == (
            Function.swap(x, y) @ Function.id(z)
            >> Function.id(y) @ Function.swap(x, z))
        assert Function.swap(x, y) >> Function.swap(y, x)\
            == Function.id(x + y)
    f, g = Function([1, 0], 2, 3), Function([0, 0], 2, 1)
    for a, b in [(f, g), (g, f)]:
        assert a @ b >> Function.swap(a.cod, b.cod)\
            == Function.swap(a.dom, b.dom) >> b @ a


def test_Function_permutation_moves_blocks():
    from discopy.python.finset import Function, Permutation
    assert Function.permutation([1, 0], [2, 3]) == Function.swap(2, 3)
    assert Function.permutation([2, 0, 1], [1, 2, 1])\
        == Function([1, 2, 3, 0], 4, 4)
    assert Function.permutation([1, 2, 0], [1, 1, 1])\
        == Function(list(Permutation([1, 2, 0]).dagger()), 3, 3)
    assert Function.permutation([0, 1], [2, 3]) == Function.id(5)


def test_Function_then_checks_composability():
    from discopy.utils import AxiomError
    from discopy.python.finset import Function
    f, g, h = Function([0, 1], 2, 3), Function([0, 1, 0, 1, 0], 5, 2),\
        Function([1, 0], 2, 2)
    for left, right in [(f, g), (f, h)]:
        with raises(AxiomError):
            left.then(right)
    with raises(AxiomError):
        h.then(h, f, h)
    assert h.then(h, h) == h


def test_Permutation_takes_only_bijections():
    from discopy.utils import AxiomError
    from discopy.python.finset import Function, Permutation
    with raises(AxiomError):
        Permutation.id(2) >> Function([1, 0, 0], 3, 2)
    for function in [Function([], 0, 1), Function([0, 0], 2, 1)]:
        with raises(ValueError):
            Permutation.id(1) @ function
    assert Permutation.id(2) >> Function([1, 0], 2, 2) == (1, 0)
    assert Permutation.id(2).then(iter((1, 0))) == (1, 0)


def test_Function_says_what_is_wrong():
    from discopy.python.finset import Function
    with raises(ValueError, match="function of length 2, got 1"):
        Function([0], 2, 2)
    with raises(ValueError, match=r"function to range\(2\), got \[0, 2\]"):
        Function([0, 2], 2, 2)


def test_counts_take_index():
    from discopy.abc import Nat
    from discopy.python.finset import Cospan, Function
    assert Function.merge(2, Nat(3)) == Function.merge(2, 3)
    assert Cospan.spiders(Nat(2), Nat(1), 2) == Cospan.spiders(2, 1, 2)


def test_Cospan():
    from hypothesis import given
    from discopy.python.finset import Cospan
    with raises(ValueError):
        Cospan([], [], -1)

    @given(Cospan.strategy(dom=0, cod=0, max_size=0))
    def at_most_max_size(cospan):
        assert cospan == Cospan([], [], 0)
    at_most_max_size()


def test_Functor_into_Cospan_takes_its_dagger():
    """ rel-int/discopy-next#373: a cospan declares a dagger category, so a
    daggered box maps to the dagger of its image. """
    from discopy import monoidal
    from discopy.abc import Nat
    from discopy.python.finset import Cospan
    assert Cospan.has_dagger is True
    x = monoidal.Ty("x")
    f = monoidal.Box("f", x, x @ x)
    F = monoidal.Functor({x: Nat(1)}, {f: Cospan.copy(1)}, cod=Cospan)
    assert F(f.dagger()) == Cospan.copy(1).dagger() == Cospan.merge(1)


def test_otimes_is_the_product_of_pairs():
    from hypothesis import given
    from discopy.python.finset import Function

    def pairs(f, g):
        """ The product read off pairs, independently of otimes. """
        dom = [(i, j) for i in range(f.dom) for j in range(g.dom)]
        cod = [(k, l) for k in range(f.cod) for l in range(g.cod)]
        return Function(
            [cod.index((f[i], g[j])) for i, j in dom], len(dom), len(cod))

    view = Function.multiplicative()

    @given(Function.strategy(), Function.strategy())
    def check(f, g):
        assert f.otimes(g) == pairs(f, g)
        assert view.view(f) @ g == view.view(pairs(f, g))
    check()


def test_a_view_reads_back_from_its_repr():
    import discopy
    from discopy.python.finset import Permutation

    arrow = Permutation.multiplicative().view(Permutation((1, 0)))
    assert eval(repr(arrow), {"python": discopy.python}) == arrow
