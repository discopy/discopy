from pytest import raises

from discopy.compact import *


def test_Cup_Cap_dagger():
    n = Ty("n")
    assert Cap(n, n.l).dagger() == Cup(n, n.l)
    assert Cup(n, n.l).dagger() == Cap(n, n.l)


def test_Swap_is_a_ribbon_Braid():
    from discopy import ribbon
    from discopy.feedback.closed import balanced, symmetric
    X, Y = map(Ty, "XY")
    swap = Swap(X, Y)
    assert isinstance(swap, ribbon.Braid)
    assert isinstance(symmetric.Swap(*map(symmetric.Ty, "xy")), balanced.Braid)
    assert (swap.left, swap.right, swap.dom, swap.cod) == (X, Y, X @ Y, Y @ X)
    assert swap.dagger() == Swap(Y, X) == Swap.from_tree(swap.dagger().to_tree())


def test_cup_chaining():
    n, s, P = map(Ty, "NSP")
    A = Box("A", Ty(), n @ P)
    V = Box("V", Ty(), n.r @ s @ n.l)
    B = Box("B", Ty(), P.r @ n)

    diagram = (A @ V @ B).cup(1, 5).cup(0, 1).cup(1, 2)
    expected_boxes = [
        A, V, B, Swap(P, n.r), Swap(P, s), Swap(P, n.l), Cup(P, P.r),
        Cup(n, n.r), Cup(n.l, n)]
    expected_offsets = [0, 2, 5, 1, 2, 3, 4, 0, 1]
    dom, boxes_and_offsets = Ty(), tuple(zip(expected_boxes, expected_offsets))
    expected_diagram = Diagram.decode(dom, boxes_and_offsets)
    assert diagram == expected_diagram

    with raises(ValueError):
        Id(n @ n.r).cup(0, 2)


def test_Permutation():
    X, Y, Z = map(Ty, "XYZ")
    assert Diagram.Permutation is Permutation
    perm = Permutation(X @ Y @ Z, [2, 0, 1])
    assert isinstance(perm, Box) and perm.cod == Z @ X @ Y
    assert Equation(perm >> perm.dagger(), Id(X @ Y @ Z))
    assert isinstance(perm.inside[0], Layer)
    assert Box("f", X, Y).inside[0].boxes_or_types == (Box("f", X, Y), )
    assert type(perm.inside[0].boxes[0]) is Permutation
    assert Permutation(X @ Y, [1, 0]) == Swap(X, Y)
    assert issubclass(Swap, Permutation)
    assert Equation(perm, perm.to_swaps())

    perm = Permutation(X @ Y @ Z, [1, 0, 2])
    rotated = Permutation(perm.cod.r, [0, 2, 1])
    assert perm.l == perm.r == rotated
    assert perm.r.r == perm
    assert Equation(perm.r, perm.to_swaps().r)
    identity = Permutation(X @ Y, [0, 1])
    assert identity.r.is_identity and isinstance(identity.r, Permutation)


def test_mixed_Layer_rotation_and_transpose():
    X, Y, Z = map(Ty, "XYZ")
    permutation = Permutation(X @ Y, [1, 0])
    f = Box("f", Z, Z)
    layer = Layer(permutation, f, Ty())
    assert layer.r.r == layer
    assert layer.r.boxes_or_types == (f.r, permutation.r)
    assert type(layer.r.boxes_or_types[-1]) is Swap
    diagram = Diagram((layer,), layer.dom, layer.cod)
    assert diagram.transpose_box(0, 0).boxes[-1] == f
    assert f.r in diagram.transpose_box(0, 1).boxes
    assert list(diagram.snake_removal()) == [diagram.to_staircases()]


def test_Sum():
    f = Box("f", "x", "x")
    assert Sum([f]) == f
    assert isinstance(f + f, Sum) and (f + f).terms == (f, f)
    image = Functor(lambda x: x, {f: f + f})(f)
    assert isinstance(image, Sum) and image.terms == (f, f)


def test_feedback_is_the_trace():
    X = Ty("X")
    f = Box("f", X @ X, X @ X)
    for traced in (f.feedback(), f.feedback(1), f.feedback(mem=X),
                   f.trace(), f.trace(1), f.trace(mem=X)):
        assert isinstance(traced, Diagram) and traced == f.trace()
    assert f.feedback(left=True) == f.trace(left=True)
    assert Equation(f.feedback(2), f.trace(2), f.trace(mem=X @ X))


def test_Ty_is_a_closed_symmetric_type():
    from discopy import closed
    assert isinstance(Ty("X"), closed.symmetric.Ty)
    assert isinstance(Diagram.id(Ty("X")), closed.symmetric.Diagram)


def test_Brauer_against_hypergraphs():
    import random
    rng = random.Random(0)
    X, Y = map(Ty, "XY")
    atoms = [X, X.r, Y, Y.r]

    def matching(dom, cod):
        points, wire = list(range(len(dom) + len(cod))), (dom @ cod).inside
        rng.shuffle(points)
        pairs = []
        while points:
            i = points.pop()
            j = next((j for j in points if (
                (i < len(dom)) == (j < len(dom))) != (wire[i] == wire[j])
                and (wire[i] == wire[j] or Ty(wire[i]).r == Ty(wire[j]))),
                None)
            if j is None:
                return None
            points.remove(j)
            pairs.append((i, j))
        return Brauer(dom, cod, pairs, rng.choices(atoms, k=rng.randint(0, 1)))

    found = equal = 0
    for _ in range(2000):
        dom = Ty().tensor(*rng.choices(atoms, k=rng.randint(0, 3)))
        cod = Ty().tensor(*rng.choices(atoms, k=rng.randint(0, 3)))
        left, right = matching(dom, cod), matching(dom, cod)
        if left is None or right is None:
            continue
        found, equal = found + 1, equal + (left == right)
        assert (left == right) == bool(Equation(
            left.to_generators(), right.to_generators()))
        assert Equation(left.to_generators(), left.to_generators().foliation())
        assert Functor.id(Diagram)(left)\
            == left.to_generators().merge_layers()
    assert found > 100 and equal > 10


def test_Brauer_whiskered_stays_Brauer():
    A = Ty("A")
    cup = Brauer(A @ A.r, Ty(), [(0, 1)])
    assert isinstance(A @ cup, Brauer) and isinstance(cup @ A, Brauer)
    f = Box("f", A @ A @ A.r, A)
    diagram = A @ Cap(A, A.r) >> A @ A @ Cap(A.r, A) @ A.r >> f @ A @ A.r
    assert Equation(diagram.foliation(), diagram)


def test_Brauer_and_TemperleyLieb_do_not_mix():
    from discopy import pivotal
    X, px = Ty("X"), pivotal.Ty("X")
    brauer = Brauer(X @ X.r, Ty(), [(0, 1)])
    matching = pivotal.TemperleyLieb(px @ px.r, pivotal.Ty(), [(0, 1)])
    for left, right in ((brauer, matching), (matching, brauer)):
        with raises(TypeError):
            left @ right


def test_self_dual_wire_str_reads_back():
    """ The string of a diagram on a self-dual wire reads back to it: the
    atom of the wire keeps its class, a daggered or delayed one is undone
    (next#901). """
    from discopy import hypergraph
    x = Ty(hypergraph.Wire("x"))
    d = Diagram.caps(x, x) >> Diagram.cups(x, x)
    assert Diagram.str_transparency(d)
    assert x.atoms() == [x]


def test_strand_passes_twists():
    X = Ty("X")
    f, g = Box("f", X, X @ X), Box("g", X @ X, X)
    diagram = f >> X @ Twist(X) >> Swap(X, X) >> g
    assert diagram.strand(0, port=1) == [1, 2, 3]
    assert diagram.strand(3, port=0, down=False) == [2, 1, 0]
    assert diagram.strand(3, port=1, down=False) == [2, 0]


def test_strand_closed_loop():
    x = Ty("x")
    circle = Diagram.caps(x.r, x) >> Diagram.cups(x.r, x)
    with raises(AxiomError):
        circle.strand(0)
    twisted = Diagram.caps(x.r, x) >> Diagram.swap(x.r, x)\
        >> Diagram.cups(x, x.r)
    with raises(AxiomError):
        twisted.strand(0, port=1)


def test_unsnake_permutations_cancel():
    x = Ty("x")
    swap = Diagram.swap(x, x.r)
    snake = x @ Diagram.caps(x.r, x) >> swap @ x >> swap[::-1] @ x\
        >> Diagram.cups(x, x.r) @ x
    assert snake.unsnake(0, 3).cod == Diagram.id(x)
