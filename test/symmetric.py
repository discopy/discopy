# -*- coding: utf-8 -*-

import pickle

from pytest import raises

from discopy import monoidal, symmetric
from discopy.braided import BraidSliding
from discopy.symmetric import *
from discopy.utils import AxiomError, dumps, loads


def test_Swap():
    X, Y = map(Ty, "XY")
    assert repr(Swap(X, Y)) == "symmetric.Swap("\
        "symmetric.Ty(monoidal.Wire('X')), symmetric.Ty(monoidal.Wire('Y')))"
    assert Swap(X, Y).dagger() == Swap(Y, X)
    with raises(ValueError):
        Swap(X ** 2, Ty())


def test_Swap_says_what_is_wrong():
    X, Y, Z = map(Ty, "XYZ")
    with raises(ValueError, match="of length 1, got length 2"):
        Swap(X @ Y, Z)
    with raises(ValueError, match=r"the swap \[1, 0\], got \[0, 1\]"):
        Swap(X @ Y, [0, 1])


def test_SwapSliding():
    X, Y, Z = map(Ty, "XYZ")
    f = Box("f", X @ X, Y)
    slide = SwapSliding(f, Swap(Y, Z), 0)
    dom, cod = Diagram.swap_sliding.instance(f, Id(Z)).terms
    assert slide.dom == dom
    assert Equation(slide.cod, cod)


def test_Box_hash():
    X, Y = map(Ty, "XY")
    f = Box("f", X, Y)
    assert f == f @ Id()
    assert hash(f) == hash(f @ Id())
    assert hash(f) == hash(Id() @ f)
    assert f @ Id() in {f}
    assert {f: 42}[f @ Id()] == 42


def test_symmetric_Equation():
    """
    ``symmetric.Equation`` compares diagrams up to hypergraph isomorphism
    (e.g. swaps cancel) while ``==`` stays syntactic,
    see https://github.com/discopy/discopy/issues/382
    """
    X = Ty("X")
    a, b = Swap(X, X) >> Swap(X, X), Id(X @ X)
    assert a != b
    assert Equation(a, b)
    assert not Equation(a, Swap(X, X))


def test_Box_hash_is_syntactic_and_stable():
    """
    Equality and hashing are always syntactic, so a box and the length-one
    diagram made of it are equal and hash equally, and a box can always be
    found in a dict, see https://github.com/discopy/discopy/issues/382
    """
    X, Y = map(Ty, "XY")
    f = Box("f", X, Y)
    assert f == f @ Id() and hash(f) == hash(f @ Id())
    assert f @ Id() in {f}
    assert {f: 42}[Box("f", X, Y)] == 42


def test_Functor_keys_boxes_by_syntax():
    """
    Regression test for https://github.com/discopy/discopy/issues/382

    A ``Functor`` stores the image of each generator by hashing the boxes in
    its domain.  Now that equality and hashing are always syntactic, box
    lookups are stable and functor application never loses a box.
    """
    X, Y = map(Ty, "XY")
    f, g = Box("f", X, Y), Box("g", Y, X)
    F = Functor(ob_map={X: Y, Y: X}, ar_map={f: g, g: f})
    assert F(f) == g and F(g) == f
    assert F(f >> g) == g >> f


def test_Diagram_permutation(monkeypatch):
    x = Nat(1)
    monkeypatch.setattr(Diagram, "ob", Nat)
    assert Diagram.swap(x, x ** 2)\
        == Diagram.swap(x, x) @ Id(x) >> Id(x) @ Diagram.swap(x, x)\
        == Diagram.swaps([1, 2, 0])\
        == Diagram.swaps([2, 0, 1]).dagger()
    assert Diagram.permutation([1, 0], [x, x ** 2])\
        == Diagram.permutation([1, 2, 0])\
        == Diagram.permutation([2, 0, 1]).dagger()\
        == Permutation(x ** 3, [1, 2, 0])
    with raises(ValueError):
        Diagram.permutation([2, 0])
    with raises(ValueError):
        Diagram.permutation([2, 0, 1], x ** 2)


def test_bad_permute():
    with raises(ValueError):
        Id(Ty("N")).permute(1)
    with raises(ValueError):
        Id(Ty("N")).permute(0, 0)


def test_Permutation():
    X, Y, Z = map(Ty, "XYZ")
    perm = Permutation(X @ Y @ Z, [1, 2, 0])
    assert perm.dom == X @ Y @ Z and perm.cod == Y @ Z @ X
    assert list(perm.perm) == [1, 2, 0]
    assert perm.inside == (Layer(perm),)
    assert perm.boxes == [perm] and perm.size == 0
    assert perm.is_generator and perm.generator == perm
    assert perm.encode() == (perm.dom, [[(perm, 0)]])
    assert Diagram.decode(*perm.encode()) == perm
    identity = Permutation(X @ Y @ Z, [0, 1, 2])
    assert identity.is_identity and identity == Id(X @ Y @ Z)
    assert identity.inside == () and identity.boxes == []
    assert Permutation.id(X @ Y @ Z) == Id(X @ Y @ Z)
    assert Permutation.id(X @ Y @ Z).inside == ()
    assert Equation(perm >> perm.dagger(), Id(X @ Y @ Z))
    assert perm.dagger().dagger() == perm
    a = Permutation(X @ Y @ Z, [1, 2, 0])
    b = Permutation(a.cod, [2, 0, 1])
    c = Permutation(b.cod, [0, 2, 1])
    assert (a >> b) >> c == a >> (b >> c)
    assert Id(X @ Y @ Z) >> a == a == a >> Id(a.cod)
    assert (a >> b).dagger() == b.dagger() >> a.dagger()
    q = Permutation(Z @ Y, [1, 0])
    assert (perm @ q).dagger() == perm.dagger() @ q.dagger()
    assert (perm @ q).dom == perm.dom @ q.dom
    swap = Swap(X, Y)
    assert Permutation(X @ Y, [1, 0]) == swap
    assert isinstance(Swap(X, Y), Permutation)
    assert swap.to_swaps() is swap
    with raises(ValueError):
        Permutation(X @ Y @ Z, [2, 0])
    with raises(ValueError):
        Permutation(X @ Y @ Z, [0, 0, 1])


def test_Layer():
    X, Y, Z = map(Ty, "XYZ")
    f = Box("f", X, Y)
    swap, permutation = Swap(X, Y), Permutation(X @ Y, [1, 0])
    layer = Layer(X, f, Y)
    assert layer.boxes_or_types == (X, f, Y)
    assert not layer.is_plumbing
    assert layer.boxes == [f]
    assert Layer(f) == Layer(Ty(), f, Ty())
    assert Layer(permutation).boxes_or_types == (permutation, )
    assert Layer(X, swap, Z).boxes == [Permutation(
        X @ X @ Y @ Z, [0, 2, 1, 3])]
    assert permutation == swap
    assert layer.dagger().dagger() == layer
    assert (Z @ layer).boxes_or_types == (Z @ X, f, Y)
    assert (layer @ Z).boxes_or_types == (X, f, Y @ Z)

    plumbed = Layer(X, f, permutation)
    assert plumbed.is_plumbing
    assert plumbed.boxes_or_types == (X, f, permutation)
    assert plumbed.boxes_and_offsets == [(f, 1), (permutation, 2)]
    assert plumbed.boxes == [f, permutation]
    assert plumbed.dagger() == Layer(X, f.dagger(), permutation.dagger())
    assert Layer(X, f).boxes_or_types == (X, f)
    with raises(ValueError):
        Layer(X)


def test_Layer_serialisation():
    X, Y = map(Ty, "XY")
    f = Box("f", X, Y)
    permutation = Permutation(X @ Y, [1, 0])
    for layer in (Layer(X, f, Y), Layer(permutation), Layer(X, f, permutation)):
        for result in (
                loads(dumps(layer)), pickle.loads(pickle.dumps(layer))):
            assert result == layer
            assert result.boxes_or_types == layer.boxes_or_types
    identity = Permutation(X @ Y, [0, 1])
    assert isinstance(loads(dumps(identity)), Permutation)


def test_Layer_identity_plumbing():
    X, Y, Z = map(Ty, "XYZ")
    f = Box("f", X, Y)
    assert Layer(X, f, Permutation(Y @ Z, [0, 1])).boxes_or_types\
        == (X, f, Y @ Z)
    assert Layer(X, Permutation(Y, [0]), f, Z).boxes_or_types == (X @ Y, f, Z)
    assert Permutation(X @ Y, [0, 1]).inside == ()
    with raises(ValueError):
        Layer(Permutation(X @ Y, [0, 1]))


def test_Layer_coalesces_plumbing():
    X, Y, Z = map(Ty, "XYZ")
    f = Box("f", Z, Z)
    permutation = Permutation(X @ Y, [1, 0])
    assert Layer(X, permutation, Y) == Layer(
        Permutation(X @ X @ Y @ Y, [0, 2, 1, 3]))
    assert Layer(permutation, f, permutation).boxes_or_types == (
        permutation, f, permutation)
    assert Layer(X, f, Y, permutation, Z).boxes_or_types == (
        X, f, Permutation(Y @ X @ Y @ Z, [0, 2, 1, 3]))


def test_Layer_factory_ownership():
    from discopy import compact, copydiscard, symmetric

    for module in (compact, copydiscard):
        assert module.Diagram.Permutation is module.Permutation
        X, Y = module.Ty("X"), module.Ty("Y")
        permutation = module.Permutation(X @ Y, [1, 0])
        layer = module.Layer(permutation)
        assert type(layer.boxes[0]) is module.Swap
        assert issubclass(module.Swap, module.Permutation)
        assert type(X @ permutation) is module.Permutation
    assert issubclass(copydiscard.Layer, symmetric.Layer)
    assert not hasattr(symmetric.Layer, "Permutation")


def test_Layer_tensor():
    X, Y, Z = map(Ty, "XYZ")
    f, g = Box("f", X, Y), Box("g", Y, Z)
    left, right = Layer(X, f, Y), Layer(Z, g, X)
    result = left @ right
    assert result.boxes == [f, g]
    assert result.boxes_or_types == (X, f, Y @ Z, g, X)
    assert (left @ right).dagger() == left.dagger() @ right.dagger()
    permutation = Layer(Permutation(X @ Y, [1, 0]))
    assert (left @ right) @ permutation == left @ (right @ permutation)
    assert (Layer(f) @ Layer(g) @ permutation).boxes_or_types == (
        f, g, permutation[0])
    plumbed = Layer(f, Z) @ permutation @ Layer(X, g)
    assert plumbed.boxes_or_types == (f, Z @ permutation[0] @ X, g)
    assert isinstance(plumbed[1], Permutation)


class Reiterable:
    """ An iterable that is neither an iterator nor a sequence. """
    def __init__(self, inside):
        self.inside = inside

    def __iter__(self):
        return iter(self.inside)


class Indexable:
    """ Iterable by the sequence protocol alone, with no ``__iter__``. """
    def __init__(self, items):
        self.items = list(items)

    def __getitem__(self, i):
        return self.items[i]


def test_Permutation_from_iterable():
    X, Y, Z = map(Ty, "XYZ")
    for dom, perm in [(X @ Y, [1, 0]), (X @ Y @ Z, [1, 2, 0])]:
        listed = Permutation(dom, perm)
        for once in (iter(perm), (i for i in perm), dict.fromkeys(perm).keys(),
                     Reiterable(perm), Indexable(perm)):
            result = Permutation(dom, once)
            assert type(result) is type(listed) and result == listed
            assert hash(result) == hash(listed)
            namespace = {"monoidal": monoidal, "symmetric": symmetric}
            assert eval(repr(result), namespace) == result
    assert Swap(X @ Y, iter([1, 0])) == Swap(X, Y)


def test_noncommuting_Permutation_composition():
    X = Ty("X")
    first = Permutation(X ** 3, [1, 0, 2])
    second = Permutation(first.cod, [0, 2, 1])
    composite = first >> second
    assert Equation(composite, Permutation(X ** 3, [1, 2, 0]))
    assert not Equation(composite, Permutation(X ** 3, [2, 0, 1]))


def test_Permutation_box_setoid():
    X = Ty("X")
    p = Permutation(X ** 3, [1, 2, 0])
    q = p.dagger()
    f = Box("f", X ** 3, X ** 3)
    representatives = p, p[:], Id(p.dom) >> p, p >> Id(p.cod)
    for other in representatives:
        assert other == p and hash(other) == hash(p)
        assert other >> q == p >> q
        assert q >> other == q >> p
        assert Equation(other @ q, p @ q)
        assert other.dagger() == p.dagger()
    assert (p >> q) >> f == p >> (q >> f)
    assert Equation((p @ q) @ f, p @ (q @ f))


def test_permutation_factory():
    X, Y, Z = map(Ty, "XYZ")
    assert Diagram.Permutation is Permutation
    perm = Permutation(X @ Y @ Z, [2, 0, 1])
    functor = Functor(ob_map={X: Y, Y: Z, Z: X}, ar_map={})
    assert functor(perm) == Permutation(Y @ Z @ X, [2, 0, 1])
    assert Equation(perm, perm.to_swaps())
    assert Equation(functor(perm), functor(perm.to_swaps()))


def test_Functor_on_whiskered_Swap():
    from discopy.matrix import Matrix
    X, Y, Z = map(Ty, "XYZ")
    assert [type(box) for box in (Swap(X, Y) @ Z).to_braided().boxes]\
        == [Diagram.DualRailBraid]
    widen = Functor({Nat(1): X @ Y}, {})
    assert Equation(
        widen(Diagram.swap(Nat(1), Nat(1)) @ Nat(1)),
        Diagram.swap(X @ Y, X @ Y) @ (X @ Y))
    assert Functor({Nat(1): 2}, {}, cod=Matrix)(Permutation(
        Nat(3), [1, 0, 2])) == Matrix.permutation([1, 0, 2], [2, 2, 2])
    perm = Permutation(Nat(3), [2, 0, 1])
    assert Functor({Nat(1): Nat(1)}, {})(perm) == perm


def test_Functor_commutes_with_whiskering():
    from discopy import symmetric, copydiscard, compact, hypergraph
    for module in (symmetric, copydiscard, compact, hypergraph):
        x, y, z = map(module.Ty, "xyz")
        F = module.Functor(lambda ob: ob @ ob, lambda box: box,
                           dom=module.Diagram, cod=module.Diagram)
        assert F(module.Swap(x, y) @ z) == F(module.Swap(x, y)) @ F(z)
        assert F(module.Swap(x, y)) == module.Permutation(
            x @ x @ y @ y, [2, 3, 0, 1])
        assert module.Functor.id(module.Diagram)(module.Swap(x, y))\
            == module.Swap(x, y)


def test_Functor_id_on_Permutation():
    from discopy import symmetric, copydiscard, compact, hypergraph
    from discopy.matrix import Matrix
    for module in (symmetric, copydiscard, compact, hypergraph):
        x, y, z, w = map(module.Ty, "xyzw")
        perm = module.Permutation(x @ y @ z, [1, 2, 0])
        assert module.Functor.id(module.Diagram)(perm) == perm
        F = module.Functor({x: y @ z, y: w, z: x @ x}, {})
        staircase = module.Diagram.permutation(perm.perm, [y @ z, w, x @ x])
        assert F(perm) == module.Permutation(
            y @ z @ w @ x @ x, [2, 3, 4, 0, 1])
        assert module.Equation(F(perm), staircase)
        G = module.Functor.below(Matrix)(
            {x: 2, y: 3, z: 1, w: 2}, {}, dom=module.Diagram, cod=Matrix)
        assert G(F(perm)) == G(staircase)


def test_inherited_permutation_factory():
    from discopy import closed, copydiscard, hypergraph, tensor

    cases = [
        (closed.copydiscard, closed.copydiscard.Ty("X"), closed.copydiscard.Ty("Y")),
        (copydiscard, copydiscard.Ty("X"), copydiscard.Ty("Y")),
        (hypergraph, hypergraph.Ty("X"), hypergraph.Ty("Y")),
        (tensor, tensor.Dim(2), tensor.Dim(3))]
    for module, x, y in cases:
        perm = module.Diagram.from_permutation([1, 0], x @ y)
        assert isinstance(perm, module.Diagram)
        assert perm.ar is module.Diagram
        assert all(isinstance(box, module.Swap) for box in perm.boxes)


def test_Permutation_whiskering():
    X, Y, Z = map(Ty, "XYZ")
    perm = Permutation(X @ Y, [1, 0])
    assert perm @ Z == Permutation(X @ Y @ Z, [1, 0, 2])
    assert Z @ perm == Permutation(Z @ X @ Y, [0, 2, 1])
    assert isinstance(perm @ Z, Permutation)
    assert isinstance(Z @ perm, Permutation)
    assert perm @ Z == perm @ Id(Z)
    assert perm @ Ty() == perm == Ty() @ perm
    assert perm.tensor() == perm == perm.then()
    identity = Permutation(X, [0])
    assert isinstance(identity @ Y, Permutation)
    assert isinstance(Y @ identity, Permutation)


def test_mixed_Layer_plumbing():
    X, Y, Z = map(Ty, "XYZ")
    permutation = Permutation(X @ Y, [1, 0])
    f = Box("f", Z, Z)
    layer = Layer(permutation, f, Ty())
    diagram = Diagram((layer,), layer.dom, layer.cod)
    assert diagram.dagger().dagger() == diagram
    assert diagram.to_hypergraph().dom == diagram.dom
    assert diagram.to_drawing().dom == diagram.dom.to_drawing()
    assert loads(dumps(diagram)) == diagram
    assert pickle.loads(pickle.dumps(diagram)) == diagram
    assert layer.boxes_and_offsets == [(permutation, 0), (f, 2)]
    assert diagram.boxes == [permutation, f]
    assert diagram.offsets == [0, 2]
    assert list(diagram.normalize()) == [diagram.to_staircases()]
    # A permutation is a box, so this layer holds two and cannot interchange.
    with raises(NotImplementedError):
        diagram.interchange(0, 0)
    g = Box("g", Z, Z)
    staircase = permutation @ Z >> Y @ X @ f
    assert staircase.substitute(1, g) == permutation @ Z >> Y @ X @ g
    assert staircase.substitute(
        0, Permutation(X @ Y @ Z, [1, 0, 2])) == staircase
    assert Diagram.decode(*staircase.encode()) == staircase


def test_unequal_arity_offsets():
    X, Y, Z = map(Ty, "XYZ")
    f, g = Box("f", X, Y @ Y), Box("g", Z, Ty())
    permutation = Permutation(Z @ X, [1, 0])
    layer = Layer(Ty(), f, permutation, g, X)
    assert layer.dom == X @ Z @ X @ Z @ X
    assert layer.cod == Y @ Y @ X @ Z @ X
    assert layer.boxes_or_types == (f, permutation, g, X)
    assert layer.boxes_and_offsets == [(f, 0), (permutation, 2), (g, 4)]
    diagram = Diagram((layer,), layer.dom, layer.cod)
    assert diagram.offsets == [0, 2, 4]
    assert diagram.encode() == (
        layer.dom, [[(f, 0), (permutation, 2), (g, 4)]])
    assert Diagram.decode(*diagram.encode()) == diagram
    assert Diagram.decode(layer.dom, layer.boxes_and_offsets)\
        == diagram.to_staircases() != diagram


def test_Permutation_foliation():
    X, Y, Z, W = map(Ty, "XYZW")
    f0, f1 = Box("f0", W, X), Box("f1", Z, Y)
    g0, g1 = Box("g0", Y, Z), Box("g1", X, W)
    reverse = Permutation(X @ Y @ Z @ W, [3, 2, 1, 0])
    diagram = reverse >> f0 @ f1 @ g0 @ g1
    foliated = diagram.foliation()
    assert Equation(diagram, foliated)
    assert foliated.depth() == 1
    assert foliated.inside == (
        Layer(reverse), Layer(
            Ty(), f0, Ty(), f1, Ty(), g0, Ty(), g1, Ty()))
    assert foliated.boxes == [reverse, f0, f1, g0, g1]
    with raises(AxiomError):
        foliated.inside[0].merge(foliated.inside[1])
    inverse = reverse.dagger() >> reverse
    assert inverse.foliation() == Id(inverse.dom)
    assert (inverse >> reverse.dagger()).foliation() == reverse.dagger()
    assert (Swap(X, Y) >> Swap(Y, X)).foliation() == Id(X @ Y)
    with raises(AxiomError):
        inverse.inside[0].merge(inverse.inside[1])


def test_large_Permutation_to_hypergraph():
    X, n = Ty("X"), 1100
    perm = Permutation(X ** n, reversed(range(n)))
    graph = perm.to_hypergraph()
    assert graph.boxes == ()
    assert graph.cod_wires == tuple(reversed(range(n)))


def test_default_Permutation_to_hypergraph():
    perm = Diagram.from_permutation([2, 1, 0])
    graph = perm.to_hypergraph()
    assert graph.cod == Nat(3)
    assert graph.cod_wires == (2, 1, 0)
    assert Equation(perm, perm.to_swaps())


def test_Functor_asks_the_level_of_its_codomain():
    from discopy.abc import SymmetricCategory
    from discopy.drawing import string
    from discopy.python import Function
    from discopy.stream import Stream

    assert issubclass(string.Diagram, SymmetricCategory)
    assert issubclass(Stream, SymmetricCategory)

    X, Y = map(Ty, "XY")
    left, right = X.to_drawing(), Y.to_drawing()
    assert string.Diagram.swap(left, right).cod == (Y @ X).to_drawing()

    Z = Ty("Z")
    double = Functor(lambda ob: ob @ ob, {})
    assert double(Permutation(X @ Y @ Z, [1, 2, 0]))\
        == Permutation(X @ X @ Y @ Y @ Z @ Z, [2, 3, 4, 5, 0, 1])

    functor = Functor({X: int, Y: str}, {}, cod=Function)
    cycle = functor(Permutation(X @ Y @ X, [1, 2, 0]))
    assert cycle(0, "a", 1) == ("a", 1, 0)
    assert functor(Swap(X, Y))(0, "a") == Function.swap(int, str)(0, "a")


def test_Permutation_to_drawing():
    from discopy.drawing import string

    X, Y, Z = map(Ty, "XYZ")
    perm = Permutation(X @ Y @ Z, [1, 0, 2])
    functor = Functor(ob_map={
        X: Z.to_drawing(), Y: X.to_drawing(), Z: Y.to_drawing()},
        ar_map={}, cod=string.Diagram)
    drawing = functor(perm)
    assert drawing.dom == (Z @ X @ Y).to_drawing()
    assert drawing.cod == (X @ Z @ Y).to_drawing()


def test_coloured_Layer_merge():
    from discopy import monoidal

    red, green = map(monoidal.Colour, ("red", "green"))
    x = Ty(Wire("x", dom=red, cod=green))
    y = Ty(Wire("y", dom=green, cod=red))
    f, g = Box("f", x, x), Box("g", y, y)
    empty_red, empty_green = x[:0], x[len(x):]
    assert Layer(empty_red, f, empty_green) == Layer(f)
    assert Layer(f, y).merge(Layer(x, g)).boxes_or_types == (f, g)


def test_tensor_coalesces_plumbing():
    from functools import reduce
    X = Ty("X")
    perm = Permutation(X @ X, [1, 0])
    assert perm.tensor(X, perm) == Permutation(X ** 5, [1, 0, 2, 4, 3])
    assert perm.tensor() == perm
    f = Box("f", X, X)
    assert perm.tensor(f, perm) == reduce(
        lambda g, h: g.tensor(h), [perm, f, perm])
    assert perm.tensor(X, f) == reduce(lambda g, h: g.tensor(h), [perm, X, f])


def test_term_reads_swaps_as_the_order_of_variables():
    X, Y, Z = map(Ty, "XYZ")
    f, g = Box("f", X @ Y, Z), Box("g", X, Y)
    term = (Swap(Y, X) >> f).to_term()
    assert str(term) == "(Y @ X)(lambda x0, x1: f(x1, x0))"
    assert term.eval() == Swap(Y, X) >> f
    assert isinstance(term, Kappa) and term.category is Diagram
    diagram = Swap(X, X) >> X @ g >> Swap(X, Y) >> Swap(Y, X) >> f
    assert diagram.to_term().eval() == Swap(X, X) >> X @ g >> f
    assert Equation(diagram.to_term().eval(), diagram)
    with raises(ValueError):
        Swap(X, Y).to_term()


def test_term_kappa_permutes():
    X, Y, Z = map(Ty, "XYZ")
    k = Constant(Box("k", X @ Y @ Z, X))
    a, b, c = Variable("a", X), Variable("b", Y), Variable("c", Z)
    term = Kappa((c, a, b), k(a, b, c))
    assert term.stack == Z @ X @ Y and term.freevars == []
    assert term.eval() == Permutation(Z @ X @ Y, [1, 2, 0]) >> k.box
    same = Constant(Box("k", X @ X @ X, X))
    u, v, w = (Variable(name, X) for name in "uvw")
    cycle = Kappa((w, u, v), same(u, v, w)).eval()
    assert Equation(
        cycle, Diagram.permutation([1, 2, 0], X @ X @ X) >> same.box)
    assert not Equation(
        cycle, Diagram.permutation([2, 0, 1], X @ X @ X) >> same.box)
    planar = Kappa((a, b, c), k(a, b, c))
    assert planar.eval() == k.box
    assert planar == monoidal.Kappa((a, b, c), k(a, b, c))
    functor = Functor({X: Y, Y: Z, Z: X}, {k.box: Box("k", Y @ Z @ X, Y)})
    assert term.eval(functor) == functor(term.eval())


def test_term_kappa_around_a_stack():
    X, Y = map(Ty, "XY")
    m, n = Constant(Box("m", X @ X @ Y, X)), Constant(Box("n", X @ Y @ X, X))
    a, c, v = Variable("a", X), Variable("c", X), Variable("v", Y)
    with raises(ValueError):
        monoidal.Kappa((a, ), m(a, c))
    term = Kappa((a, ), m(a, c))
    assert term.freevars == [c] and term.offset == 1 and term.head == a
    assert term.stack == X @ Y and term.dom == X @ X @ Y
    assert term.eval() == Permutation(X @ X @ Y, [1, 0, 2]) >> m.box
    with raises(ValueError, match="outermost or bound by a let"):
        Kappa((c, ), Kappa((v, ), n(a, v, c)))


def test_term_normal_form_with_exchange():
    X, Y = map(Ty, "XY")
    f, g = Constant(Box("f", X @ Y, X)), Constant(Box("g", X, Y))
    k = Constant(Box("k", X @ X @ X, X))
    a, b, c = (Variable(name, X) for name in "abc")
    term = X(lambda a: let(g(a), lambda v: f(b, v)))
    assert isinstance(term, Kappa) and term.eval().dom == X @ X
    assert term.normal_form() == X(lambda a: f(b, g(a)))
    assert TermBase.normal_form_soundness(term)
    with raises(ValueError, match="outermost or bound by a let"):
        Kappa((c, a), k(a, b, c))(f(Variable("u", X), Variable("v", Y)))
    effect = Constant(Box("e", X, Ty()))
    scalar = let(effect(a), lambda: k(b, c, Variable("d", X)), offset=1)
    assert scalar.freevars == [b, a, c, Variable("d", X)]
    assert scalar.eval() == X @ effect.box @ X @ X >> k.box
    assert str(Kappa((c, b), scalar)) == (
        "(X @ X)(lambda c, b: let(e(a), lambda: k(b, c, d), offset=1))")


def test_term_eval_of_a_permutation():
    X, Y = map(Ty, "XY")
    f = Box("f", Y @ X @ X, X)
    diagram = Permutation(X @ X @ Y, [2, 0, 1]) >> f
    assert diagram.to_term().eval() == diagram


def test_term_errors_and_levels():
    X, Y = map(Ty, "XY")
    f = Constant(Box("f", X @ Y, X))
    a, b = Variable("a", X), Variable("b", Y)
    with raises(ValueError, match="distinct free variables of f.a, b., got"):
        Kappa((a, a), f(a, b))
    with raises(ValueError, match="distinct free variables"):
        Kappa((Variable("c", X), ), f(a, b))
    with raises(ValueError, match="offset 0 for the abstraction of b, a"):
        Kappa((b, a), f(a, b), 1)
    with raises(ValueError, match="Expected an offset"):
        Kappa((), f(a, b))
    with raises(ValueError, match="offset from 0 to 2"):
        Kappa((), f(a, b), 3)
    assert Kappa((), f(a, b), 1).freevars == [a, b]
    read = (Y @ X)(lambda b, a: f(a, b))
    assert type(read) is Kappa and read == Kappa((b, a), f(a, b))
    assert type(X(lambda a: a)) is Kappa
    assert X(lambda a: a) == Kappa((a, ), a)
    assert type(f(a)) is Application
    assert type(f(monoidal.Variable("a", X))) is Application


def test_term_refuses_a_box_of_a_lower_level_when_built():
    from discopy import compact, copydiscard
    X, Y = map(Ty, "XY")
    a, b = Variable("a", X), Variable("b", Y)
    mx, my = monoidal.Ty("X"), monoidal.Ty("Y")
    box = monoidal.Box("f", mx @ my, mx)
    low = monoidal.Constant(box)
    planar = low(monoidal.Variable("a", mx), monoidal.Variable("b", my))
    assert type(planar) is monoidal.Application
    for build in (
            lambda: Constant(box), lambda: low(a), lambda: low(a, b),
            lambda: Application(low, a), lambda: Kappa((), planar, 0),
            lambda: (Y @ X)(lambda b, a: low(a, b)),
            lambda: copydiscard.Constant(Box("f", X, X)),
            lambda: Constant(Box("f", X, X))(copydiscard.Variable("a", X))):
        with raises(TypeError, match="Expected (symmetric|copydiscard).Diagram"
                    "|Expected a type of copydiscard.Ty"):
            build()
    high = Constant(compact.Box("f", compact.Ty("X"), compact.Ty("X")))
    a = Variable("a", compact.Ty("X"))
    term = Kappa((a, ), high(a))
    assert term.category is compact.Diagram and term.eval() == high.box
    lowest = monoidal.Kappa((monoidal.Variable("a", X), ), Constant(
        Box("f", X, X))(monoidal.Variable("a", X)))
    assert type(lowest.body) is Application and lowest.eval() == Box(
        "f", X, X)


def test_term_laws():
    X, Y = map(Ty, "XY")
    laws = (
        TermBase.eta, TermBase.reading, TermBase.normal_form_soundness,
        TermBase.normal_form_idempotence, TermBase.repr_transparency,
        TermBase.str_transparency, TermBase.serialisation,
        TermBase.relational_compilation)
    shapes = [
        [2, 1, 0, 1, 1], [1, 0, 0, 2, 2, 1, 2, 1, 1], [2, 2, 1, 2, 0, 1, 1],
        [1, 1, 1, 0, 1, 2, 0, 1], [2, 1, 2, 1, 1, 0, 1, 1, 0, 2, 0, 1]]
    swapped = 0
    for shape in shapes:
        term = TermBase.generate(Y, shape, [X, Y], "ab")
        assert all(law(term) for law in laws)
        swapped += any(
            isinstance(box, Permutation) for box in term.eval().boxes)
        renamed = TermBase.generate(Y, shape, [X, Y], "c")
        assert term.alpha_eq(renamed)
        assert Equation(term.eval(), renamed.eval())
    assert swapped
    sampler = Sampler(TermBase, iter([0, 1]), [X], "a")
    v, w = Variable("v", X), Variable("w", X)
    assert str(sampler.state(Y, (v, w))) == "c0(w, v)"


def test_permutation_of_natural_numbers_at_each_level():
    from discopy import comarkov, compact, hypergraph, copydiscard
    for module in (symmetric, copydiscard, comarkov, compact, hypergraph):
        nat = module.Diagram.ob.Nat
        assert isinstance(nat(2), module.Diagram.ob)
        diagram = module.Diagram.permutation([1, 0])
        assert diagram.dom == nat(2) == diagram.cod
        assert diagram == module.Diagram.swap(nat(1), nat(1))
        assert module.Diagram.from_permutation([1, 0]).dom == nat(2)


def test_foliation_of_a_coloured_diagram():
    from discopy.monoidal import Colour
    red = Colour("red")
    x = Ty(Wire("x", dom=red, cod=red))
    f = Box("f", x, x)
    assert (f @ x >> x @ f).foliation() == (f @ x >> x @ f).merge_layers()


def test_gather_passes_a_box_nested_in_the_wires_of_another():
    X, Y = Ty("X"), Ty("Y")
    h, e, g = Box("h", X, X @ Y), Box("e", Y, Ty()), Box("g", X @ X, X)
    u, s, k = Box("u", Ty(), X @ Y), Box("s", Ty(), X), Box("k", X @ Y, X)
    for diagram in (h @ X >> X @ e @ X >> g, u >> X @ s @ Y >> X @ k):
        rewrite, start, stop = diagram.gather([0, 2])
        assert rewrite.cod.to_hypergraph() == diagram.to_hypergraph()
        block = rewrite.cod[start:stop].boxes
        assert diagram.boxes[0] in block and diagram.boxes[2] in block
        assert diagram.boxes[1] not in block
    h, s, g = Box("h", X, X @ X), Box("s", Ty(), Ty()), Box("g", X @ X, X)
    rewrite, start, stop = (h @ X >> X @ s @ X @ X >> X @ g).gather([0, 2])
    assert [box.name for box in rewrite.cod[start:stop].boxes] == ["h", "g"]


def test_gather_passes_a_scalar_nested_in_the_wires_of_both_neighbours():
    X = Ty("X")
    h, g = Box("h", Ty(), X @ X), Box("g", X @ X, Ty())
    z = Box("z", Ty(), Ty())
    diagram = h >> X @ z @ X >> g
    rewrite, start, stop = diagram.gather([0, 2])
    block = rewrite.cod[start:stop].boxes
    assert h in block and g in block and z not in block
    assert rewrite.cod.to_hypergraph() == diagram.to_hypergraph()


def test_split_when_the_permutation_above_slides_away():
    X, Y = Ty("X"), Ty("Y")
    f, g = Box("f", Ty(), X @ X), Box("g", X @ X, Y)
    diagram = X @ f @ X >> Permutation(X ** 4, [1, 0, 3, 2]) >> X @ g @ X
    rewrite = diagram.split(0, 2)
    assert rewrite.dom == diagram
    assert rewrite.cod.to_hypergraph() == diagram.to_hypergraph()
    i, j = rewrite.cod.boxes.index(f), rewrite.cod.boxes.index(g)
    assert j == i + 1


def test_braid_sliding_a_composite_has_frames():
    """ A braid naturality of two boxes draws in ``symmetric``, next#1584. """
    x = Ty("x")
    k = Box("k", x, x)
    step = BraidSliding(k >> k, x)
    assert step.frame(0) == step.dom.to_drawing()
    assert step.frame(1) == step.cod.to_drawing()
    assert step.frame(.5) not in (step.frame(0), step.frame(1))


def test_braid_sliding_beside_a_box_has_frames():
    """ A permutation drawn as one box or as its swaps, next#1585. """
    x, y, z, w = map(Ty, "xyzw")
    rewrite = BraidSliding(Box("f", x, y), z) @ Box("a", w, w)
    frames = rewrite.frames(tween=2)
    assert frames[0] == rewrite.dom.to_drawing()
    assert frames[-1] == rewrite.cod.to_drawing()
