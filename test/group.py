from dataclasses import FrozenInstanceError
import pickle
import random
from functools import reduce

from hypothesis import Phase, find, settings
from pytest import importorskip, mark, raises

from discopy.group import (
    Action, Cyclic, Product, Symmetric, Wreath, kronecker)
from discopy.python.finset import Permutation

GROUPS = (
    Cyclic[1], Cyclic[4], Symmetric[0], Symmetric[1], Symmetric[4],
    Product[Cyclic[2], Symmetric[3]],
    Wreath[Cyclic[2], Symmetric[3]],
    Wreath[Symmetric[3], Cyclic[2]],
    Wreath[Product[Cyclic[2], Cyclic[2]], Cyclic[2]])

ACTIONS = tuple(G.action() for G in GROUPS) + (
    Wreath[Symmetric[3], Cyclic[2]].action(power=True),
    Wreath[Cyclic[2], Symmetric[3]].action(power=True),
    Product[Cyclic[2], Symmetric[3]].action(
        Cyclic[2].action().tensor(Cyclic[2].action()),
        Symmetric[3].action()))


@mark.parametrize("G", GROUPS)
def test_order(G):
    elements = list(G.elements())
    assert len(elements) == len(set(elements)) == G.order()


@mark.parametrize("G", GROUPS)
def test_word(G):
    for g in G.elements():
        assert reduce(G.then, (G.generators()[i] for i in g.word()), G()) == g


@mark.parametrize("action", ACTIONS, ids=repr)
def test_functoriality(action):
    elements = list(action.group.elements())
    assert action(action.group()) == Permutation.id(action.size)
    images = {g: action(g) for g in elements}
    for g in elements:
        for h in elements:
            assert images[g >> h] == images[g] >> images[h]


@mark.parametrize("G", GROUPS)
def test_sample(G):
    rng = random.Random(42)
    assert all(isinstance(G.sample(rng), G) for _ in range(10))


@mark.parametrize("G", (
    Cyclic[1], Symmetric[0], Symmetric[1],
    Wreath[Cyclic[2], Symmetric[3]],
    Wreath[Product[Cyclic[2], Cyclic[2]], Cyclic[2]]))
def test_axioms(G):
    """ The groups of :data:`GROUPS` that the property matrix does not enrol
    hold every law that applies on one generated example: the others are
    checked there. """
    single_shot = settings(
        max_examples=1, phases=(Phase.generate, ), database=None)
    for law in G.axioms.values():
        if law.applicable and not law.broken:
            arguments = find(law.strategy(), lambda _: True,
                             settings=single_shot)
            assert law(**arguments), law


@mark.parametrize("G", GROUPS)
def test_pickle(G):
    g = list(G.elements())[-1]
    assert pickle.loads(pickle.dumps(g)) == g


def test_subscript():
    for G in (Cyclic, Symmetric):
        with raises(TypeError):
            G()
    for G in (Product, Wreath):
        with raises(TypeError):
            G()
    with raises(TypeError):
        Product[Cyclic[2], Cyclic[3]](Cyclic[3](), Cyclic[2]())
    with raises(ValueError):
        Wreath[Cyclic[2], Cyclic[3]]((Cyclic[2](), ))
    with raises(ValueError):
        Product[Cyclic[2], Cyclic[3]](Cyclic[2]())
    with raises(ValueError):
        Cyclic[0]()


def test_kronecker():
    p, q = Permutation((1, 2, 0)), Permutation((1, 0))
    assert kronecker(p, q) == (3, 2, 5, 4, 1, 0)
    assert kronecker(p, q) >> kronecker(q.dagger(), p.dagger())\
        != Permutation.id(6)
    assert kronecker(p, q) >> kronecker(p.dagger(), q.dagger())\
        == kronecker(p >> p.dagger(), q >> q.dagger()) == Permutation.id(6)


def test_action():
    action = Cyclic[3].action()
    assert eval(repr(action), Cyclic.environment()) == action
    with raises(ValueError):
        Action(Cyclic[3], 3, ())
    with raises(TypeError):
        action.tensor(Cyclic[2].action())
    with raises(TypeError):
        Product[Cyclic[3], Cyclic[2]].action(Cyclic[2].action())
    with raises(TypeError):
        Wreath[Cyclic[3], Cyclic[2]].action(Cyclic[2].action())


def test_iterated_wreath():
    """
    A wreath whose top is a wreath is as cheap as its factors: each group
    computes its action once, not again for each element it makes.
    """
    G = Wreath[Cyclic[2], Symmetric[2]]
    assert G.action() is G.action()
    with raises(FrozenInstanceError):
        G.action().images = ()
    for _ in range(4):
        G = Wreath[Cyclic[2], G]
    g = G.sample(random.Random(0))
    assert G.degree() == 32 and g >> g.dagger() == G()


def test_orbits():
    """
    The orbits of a group on pairs of points are the orbitals: for the
    symmetric group, the diagonal and the rest, so that an equivariant
    linear map is a combination of the identity and the all-ones matrix.
    """
    action = Symmetric[4].action()
    diagonal, rest = action.tensor(action).orbits()
    assert diagonal == tuple(5 * i for i in range(4))
    assert len(rest) == 12
    trivial = Action(Symmetric[1], 3, ())
    assert trivial.orbits() == ((0, ), (1, ), (2, ))
    reversal = Action(Cyclic[2], 4, ((3, 2, 1, 0), ))
    assert reversal.orbits() == ((0, 3), (1, 2))
    assert Action(Cyclic[4], 4, ((1, 3, 0, 2), )).orbits() == ((0, 1, 2, 3), )


def test_sudoku():
    """
    The sudoku group, acting on cells and digits. Two lines, rows or
    columns, are equal, in the same band or not, and the transposition
    exchanges rows and columns, so a pair of cells is in one of six
    orbits, which span the linear maps on the cells commuting with it: the
    same cell, the rest of its row or column in its box, outside its box,
    the rest of its box, the rest of its band or stack, and the rest.
    """
    lines = Wreath[Symmetric[3], Symmetric[3]]
    cells = Wreath[lines, Cyclic[2]]
    assert cells.order() == 2 * 1296 ** 2
    grid = cells.action(power=True)
    assert grid.size == 81 and len(grid.orbits()) == 1
    assert len(grid.tensor(grid).orbits()) == 6
    rng = random.Random(0)
    g = cells.sample(rng)
    assert grid(g) >> grid(g.dagger()) == Permutation.id(81)
    sudoku = Product[cells, Symmetric[9]]
    assert sudoku.order() == 1218998108160


def test_orthogonal_haar():
    import numpy
    from discopy.group import Orthogonal
    rng, d = random.Random(0), 3
    samples = [Orthogonal[d].sample(rng).matrix for _ in range(4000)]
    for q in samples[:10]:
        assert numpy.allclose(q @ q.T, numpy.eye(d))
    # Haar: the mean is zero and E[q_ij^2] = 1 / d, which plain QR misses.
    mean, square = numpy.mean(samples, 0), numpy.mean(
        numpy.square(samples), 0)
    assert numpy.abs(mean).max() < .05
    assert numpy.abs(square - 1 / d).max() < .03
    with raises(ValueError):
        Orthogonal[2](numpy.eye(3))
    with raises(ValueError):
        Orthogonal[2](2 * numpy.eye(2))


@mark.parametrize("framework", ["numpy", "torch", "jax.numpy"])
def test_gram_schmidt(framework):
    import importlib
    import numpy
    from discopy.group import gram_schmidt
    xp = importlib.import_module(framework) if framework == "numpy"\
        else importorskip(framework)
    z = numpy.random.default_rng(0).normal(size=(5, 3, 3))
    q = numpy.asarray(gram_schmidt(xp.asarray(z)))
    assert numpy.allclose(q @ q.swapaxes(-1, -2), numpy.eye(3), atol=1e-5)
    assert numpy.allclose(q, gram_schmidt(z), atol=1e-5)


@mark.parametrize("phi, n_cosets", [
    ("trivial", 24), ("rotate", 6), ("klein", 6)])
def test_homomorphism_cosets(phi, n_cosets):
    from discopy.group import Homomorphism
    S4 = Symmetric[4]
    phi = {
        "trivial": Homomorphism.trivial(S4),
        "rotate": Homomorphism(Cyclic[4], S4, (S4((1, 2, 3, 0)), )),
        "klein": Homomorphism(
            Product[Cyclic[2], Cyclic[2]], S4,
            (S4((1, 0, 3, 2)), S4((2, 3, 0, 1))))}[phi]
    assert phi.is_homomorphism()
    cosets = phi.cosets()
    assert len(cosets) == n_cosets
    members = [g for c in cosets for g in c]
    assert len(members) == len(set(members)) == S4.order()
    image = {phi(h) for h in phi.dom.elements()}
    for coset in cosets:
        assert set(coset) == {h >> coset[0] for h in image}


def test_not_a_homomorphism():
    from discopy.group import Homomorphism
    S3 = Symmetric[3]
    assert not Homomorphism(Cyclic[2], S3, (S3((1, 2, 0)), )).is_homomorphism()
    with raises(ValueError):
        Homomorphism(Cyclic[2], S3, ())


def test_linear_actions():
    import numpy
    from discopy.group import LinearAction, Orthogonal
    rng = random.Random(1)
    g, h = (Orthogonal[3].sample(rng) for _ in range(2))
    x = numpy.random.default_rng(1).normal(size=(3, 3))
    for act in (LinearAction.left, LinearAction.conjugate):
        assert numpy.allclose(act((g >> h).matrix, x),
                              act(h.matrix, act(g.matrix, x)))
        assert numpy.allclose(act.inverse(g.matrix, act(g.matrix, x)), x)
    both = LinearAction.both_sides
    assert numpy.allclose(
        both.inverse((g.matrix, h.matrix), both((g.matrix, h.matrix), x)), x)
    action = Symmetric[3].action()
    for s in Symmetric[3].elements():
        for t in Symmetric[3].elements():
            assert numpy.allclose(action.matrix(s >> t),
                                  action.matrix(t) @ action.matrix(s))
    assert repr(LinearAction.left) == "LinearAction.left"
