from discopy.monoidal import Box, Diagram, Interchanging, Layer, Ty
from discopy.text import TEXT, Text
from discopy.tree import TREE, Tree
from discopy.utils import AxiomError, dumps, loads

X, Y, Z = map(Ty, "XYZ")
f, g = Box("f", X, Y), Box("g", Z, X)


def test_composition_checks_each_boundary():
    import pytest
    for F in (TEXT(Diagram), TREE(Diagram)):
        assert F(Diagram.id(X)) == F.cod.id(F(X))
        assert F(f).then() == F(f)
        assert F(g).then(F(f)) == F(g >> f)
        with pytest.raises(AxiomError):
            F(g).then(F(f), F(f))


def test_plain_arrows_have_no_tensor():
    import pytest
    from discopy import cat
    x = cat.Ob("x")
    a = cat.Box("a", x, x)
    F = TREE(cat.Arrow)
    assert F(a) >> F(a) == F(a >> a)
    with pytest.raises(TypeError, match="layer trees"):
        F(a) @ F(a)


def test_tensor_merges_types():
    "Whiskering a layer that starts or ends with a type merges them."
    from discopy.monoidal import Nat
    h = Box("h", Nat(1), Nat(2))
    F = TREE(Diagram)
    assert F(h @ Nat(2)) @ F(h) == F(h @ Nat(2) @ h)
    assert F(Diagram.id(Nat(0))) @ F(h) == F(h)
    for left, right in [(f @ X, g), (f, X @ g), (X @ f @ Y, Z @ g @ X)]:
        assert F(left) @ F(right) == F(left @ right)


def test_layer_is_a_generator():
    "A layer of two boxes is one layer, which reads back as itself."
    foliated = Diagram((Layer(f, g), ), X @ Z, Y @ X)
    F = TREE(Diagram)
    assert F(f).inside == (Layer(f).to_tree(), )
    assert F(foliated).inside == (Layer(f, g).to_tree(), )
    assert str(foliated) == "f @ g"
    assert loads(dumps(foliated)) == foliated


def test_rewrite_starts_from_a_diagram():
    "The objects of a rewrite are diagrams, serialised as such."
    step = Interchanging(f, g)
    rewrite = step.ar.id(step.dom)
    assert TREE(step.ar)(step).to_tree() == step.to_tree()
    assert TREE(step.ar)(rewrite).dom == step.dom.to_tree()
    assert str(rewrite) == f"Id({step.dom})"


def test_boundary_of_a_rewrite_of_rewrites():
    "A 4-cell keeps the tree of its own codomain, a step, not a rewrite."
    from discopy.rewrite import Step
    s0, s1 = Box("s0", Ty(), Ty()), Box("s1", Ty(), Ty())
    left = Interchanging(s0, s1, left=True)
    eh = Step("eh", left, Interchanging(s0, s1))
    tree = TREE(eh.ar)(eh >> eh.dagger())
    assert tree.dom == tree.cod == left.to_tree()


def test_typed_sums():
    "Empty sums absorb composition; the other sums distribute in order."
    import json
    from discopy import cat, symmetric
    for C in (cat.Arrow, Diagram, symmetric.Diagram):
        A, B, D = map(C.ob, "ABD")
        a, b = C.Box("a", A, B), C.Box("b", A, B)
        c, d = C.Box("c", B, D), C.Box("d", B, D)
        zero, total = C.zero(A, B), a + b
        for F, target in [(TEXT(C), Text[C]), (TREE(C), Tree[C])]:
            assert type(F) is cat.Functor and F.cod is target
            assert F(C.zero(A, A)) != F(C.id(A))
            assert F(zero) == target.zero(F(A), F(B))
            assert F(a) + F(zero) == F(a) == F(zero) + F(a)
            assert F(a) + F(b) == F(total)
            assert F(zero) >> F(c) == F(C.zero(A, D))
            assert F(a) >> F(C.zero(B, D)) == F(C.zero(A, D))
            assert F(total) >> F(c + d) == F(total >> (c + d))
            assert F(total) >> F(c) == F(a >> c) + F(b >> c)
            assert F(a) >> F(c + d) == F(a >> c) + F(a >> d)
        for value in (zero, C.id(A), total, total >> (c + d), a + zero):
            assert str(TEXT(C)(value)) == str(value)
            tree = TREE(C)(value).to_tree()
            assert tree == value.to_tree()
            assert loads(json.dumps(tree)) == value
        if C is not cat.Arrow:
            F, G = TEXT(C), TREE(C)
            assert str(F(zero) @ F(a)) == str(zero @ a)
            assert (G(total) @ G(a)).to_tree() == (total @ a).to_tree()
