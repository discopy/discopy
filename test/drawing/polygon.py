import numpy as np
import pytest

from discopy.pivotal import Ty, Box, Cup
from discopy.drawing.polygon import to_polygons

X, Y = Ty("X"), Ty("Y")
f, g, u = Box("f", X, X @ Y), Box("g", X, X @ Y.r), Box("u", X, X)


def test_unit_regular_polygons():
    strand = (f >> u @ Y >> u @ Y >> g @ Y >> X @ Cup(Y.r, Y))
    polygons = to_polygons(strand.trace())
    p = polygons.positions
    for a, b in polygons.edges:
        assert np.isclose(np.linalg.norm(p[a] - p[b]), 1)
    _, *bounded = polygons.faces
    assert sorted(len(face) for face in bounded) == [2, 4]
    square, = (face for face in bounded if len(face) == 4)
    for k in range(4):
        a, b, c = (p[square[(k + i) % 4]] for i in range(3))
        assert np.isclose(np.dot(a - b, c - b), 0)


def test_open_diagram():
    with pytest.raises(NotImplementedError):
        to_polygons(f)


def hairpins(boxes, n=6):
    loop = f
    for _ in range(boxes - 2):
        loop = loop >> u @ Y
    loop = loop >> g @ Y >> X @ Cup(Y.r, Y)
    strand = loop
    for _ in range(n - 1):
        strand = strand >> loop
    return strand.trace()


def test_overlap():
    to_polygons(hairpins(8))
    with pytest.raises(ValueError):
        to_polygons(hairpins(12))


def test_disconnected():
    square = (f >> u @ Y >> u @ Y >> g @ Y >> X @ Cup(Y.r, Y)).trace()
    with pytest.raises(NotImplementedError):
        to_polygons(square @ square)


def test_box_between_two_regions():
    w = Box("w", Y, Y)
    strand = (u >> f >> f @ Y >> u @ Y @ Y >> u @ Y @ Y >> u @ Y @ Y
              >> g @ Y @ Y >> X @ Cup(Y.r, Y) @ Y >> g @ w
              >> X @ Cup(Y.r, Y) >> u)
    polygons = to_polygons(strand.trace())
    p, k = polygons.positions, polygons.labels.index("w")
    a, b = (x if y == k else y for x, y in polygons.edges if k in (x, y))
    assert np.allclose(p[k], (p[a] + p[b]) / 2)
    assert np.isclose(np.linalg.norm(p[a] - p[b]), 1)


def test_box_that_only_leads_to_a_leaf():
    X, Z = Ty("X"), Ty("Z")
    u, h = Box("u", X, X), Box("h", X, X @ Z)
    tail = h >> X @ (Box("k", Z, Z) >> Box("e", Z, Ty()))
    for ring in [u >> tail >> u >> u, tail >> u >> u >> u,
                 u >> u >> tail >> u]:
        polygons = to_polygons(ring.trace())
        lengths = [np.linalg.norm(
            polygons.positions[a] - polygons.positions[b])
            for a, b in polygons.edges]
        assert np.allclose(lengths, 1)
        assert len({tuple(p) for p in polygons.positions.round(6)})\
            == len(polygons.labels)
