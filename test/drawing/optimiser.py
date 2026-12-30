from math import pi

import numpy as np
import pytest
from hypothesis import given, settings

from discopy import monoidal, pivotal, symmetric
from discopy.monoidal import Ty, Box
from discopy.drawing.optimiser import (
    OpenQP, PlanarMap, to_drawing, to_pivotal_drawing)

pytest.importorskip("osqp")

X = Ty("X")


def assert_isotopic(drawing):
    framed = drawing.relabel_nodes()
    framed.add_box_corners()
    shape = framed.shape()
    assert not drawing.crossings()
    assert not shape["through"] and not shape["overlaps"]
    for _, order in shape["order"]:
        assert order == tuple(sorted(order))


@settings(max_examples=20, deadline=None)
@given(monoidal.Diagram.strategy())
def test_layout_is_isotopic(diagram):
    drawing = to_drawing(diagram)
    assert (drawing.dom, drawing.cod) == (diagram.dom, diagram.cod)
    assert len(drawing.boxes) == len(diagram.boxes)
    assert_isotopic(drawing)


def test_box_drawn_where_solved():
    f = Box("f" * 34, X, X @ X)
    g = Box("g" * 34, X, Ty())
    h = Box("h" * 34, Ty(), X)
    diagram = f @ X >> g @ X @ X >> h @ X @ X >> X @ g @ X >> g @ X
    assert_isotopic(to_drawing(diagram))


def test_boxes_stretch_rather_than_wires_bend():
    f, g = Box("f", X, X ** 3), Box("g", X ** 2, X)
    u, v = Box("u", Ty(), X ** 3), Box("v", X ** 6, Ty())
    diagram = u >> g @ f >> X @ f @ X @ X >> v
    drawing = to_drawing(diagram)
    assert diagram.to_drawing().width == 6.5
    assert drawing.width == 6  # the six inputs of v, a unit apart
    assert all(drawing.positions[a].x == drawing.positions[b].x
               for a, b in drawing.wires())
    assert_isotopic(drawing)


def test_width_against_straightness():
    f, g = Box("f", X, X @ X), Box("g", X @ X, X)
    diagram = f @ X >> X @ g
    straight, narrow = (
        to_drawing(diagram, width=w) for w in (1, 10))
    assert narrow.width < straight.width
    assert any(narrow.positions[a].x != narrow.positions[b].x
               for a, b in narrow.wires())
    assert_isotopic(narrow)


def test_unit_on_the_nose():
    qp = OpenQP.functor()(Box("f", X, X @ X))
    assert OpenQP.id(X) >> qp == qp == qp >> OpenQP.id(X @ X)


def test_one_box_at_a_time():
    with pytest.raises(NotImplementedError):
        OpenQP.from_drawing((Box("f", X, X) @ Box("g", X, X)).to_drawing())


def test_a_picture_has_no_dagger():
    drawing = to_drawing(Box("f", X, X @ X) >> Box("g", X @ X, X))
    assert drawing.wire_nodes
    with pytest.raises(NotImplementedError):
        drawing.dagger()


def test_waypoints_are_drawn_as_curves(tmp_path):
    drawing = to_drawing(Box("f", X, X @ X) >> Box("g", X @ X, X))
    waypoints = [(u, v) for u, v in drawing.edges
                 if "wire" in (u.kind, v.kind)
                 and drawing.positions[u] != drawing.positions[v]]
    drawing.draw(path=str(tmp_path / "out.tikz"), to_tikz=True)
    assert (tmp_path / "out.tikz").read_text().count(
        ".. controls") == len(waypoints) > 0


@pytest.mark.parametrize("params", [{}, {"format": "typst"}])
def test_every_backend_draws_waypoints(tmp_path, params):
    if params:
        pytest.importorskip("typst")
    drawing = to_drawing(Box("f", X, X @ X) >> Box("g", X @ X, X))
    path = tmp_path / ("out.svg" if params else "out.png")
    drawing.draw(path=str(path), **params)
    assert path.exists() and path.stat().st_size


def test_weights_are_not_negative():
    qp = OpenQP.functor()(Box("f", X, X))
    for weights in [dict(width=-1), dict(bend=-1), dict(square=-1)]:
        with pytest.raises(ValueError):
            qp.solve(**weights)


PX, PY = pivotal.Ty("X"), pivotal.Ty("Y")


def test_a_waypoint_on_an_end_draws_nothing(tmp_path):
    drawing = to_pivotal_drawing(
        PX @ pivotal.Cap(PX.r, PX) >> pivotal.Cup(PX, PX.r) @ PX)
    curves = [(u, v) for u, v in drawing.edges if "wire" in (u.kind, v.kind)
              and drawing.positions[u] != drawing.positions[v]]
    drawing.draw(path=str(tmp_path / "out.tikz"), to_tikz=True)
    assert (tmp_path / "out.tikz").read_text().count(
        ".. controls") == len(curves) > 0


def test_snake_is_pulled_straight():
    drawing = to_pivotal_drawing(
        PX @ pivotal.Cap(PX.r, PX) >> pivotal.Cup(PX, PX.r) @ PX)
    xs = [p.x for p in drawing.positions.values()]
    assert max(xs) - min(xs) < .05


@pytest.mark.parametrize("box", [
    pivotal.Box("f", PX, PY), pivotal.Box("g", PX @ PX, PY)])
def test_transpose_is_upside_down(box):
    drawing = to_pivotal_drawing(box.transpose())
    angle, = (b.angle for b in drawing.boxes if b.name == box.name)
    assert abs(abs(angle) - pi) < .2


def test_words_turn_to_the_verb():
    from discopy.lambek.pregroup import Ty, Word, Cup
    S, N = map(Ty, "SN")
    sentence = Word("Alice", N) @ Word("loves", N.r @ S @ N.l)\
        @ Word("Bob", N) >> Cup(N, N.r) @ S @ Cup(N.l, N)
    planar = PlanarMap.from_drawing(to_drawing(sentence))
    z = planar.solve()
    assert planar.is_valid(z) and planar.energy(z) < planar.energy(
        planar.start) / 10
    alice, loves, bob = (np.arctan2(z[4 * k + 3], z[4 * k + 2])
                         for k in range(3))
    assert alice > pi / 2 and bob < -pi / 2 and abs(loves) < .1


def test_crossing_wires_are_not_valid():
    f = pivotal.Box("f", PX @ PX, PX @ PX)
    planar = PlanarMap.from_drawing(to_drawing(f))
    assert planar.is_valid(planar.start)
    z, top = planar.start.copy(), planar.offset("top")
    z[top], z[top + 1] = z[top + 1], z[top]
    assert not planar.is_valid(z)


def test_a_wire_crossing_itself_is_not_valid():
    snake = PlanarMap.from_drawing(to_drawing(
        PX @ pivotal.Cap(PX.r, PX) >> pivotal.Cup(PX, PX.r) @ PX))
    z, points = snake.start.copy(), snake.offset("points")
    z[points: points + 2] = .3, .4
    assert not snake.is_valid(z)


def test_the_frame_holds_the_boxes():
    drawing = to_pivotal_drawing(
        pivotal.Box("f", PX @ PX @ PX, PY).transpose())
    corners = drawing.framed().positions.values()
    assert max(p.x for p in corners) <= drawing.width
    assert max(p.y for p in corners) <= drawing.height


def test_wires_alone_have_height():
    for diagram in [monoidal.Id(Ty("X", "Y")), pivotal.Id(PX)]:
        drawing = to_drawing(diagram)
        assert drawing.height == 1 == max(
            p.y for p in drawing.positions.values())
    drawing = to_pivotal_drawing(pivotal.Id(PX))
    assert drawing.height == max(p.y for p in drawing.positions.values()) > .5


def test_a_crossing_between_samples_is_seen():
    from discopy.drawing.optimiser import crosses, sample
    curve = [np.array(p, float) for p in [(0, 0), (0, 6), (1, 0), (1, 0)]]
    t = np.linspace(0, 1, 9)[:, None]
    coarse = sum(w * p for w, p in zip(
        [(1 - t) ** 3, 3 * t * (1 - t) ** 2, 3 * t ** 2 * (1 - t), t ** 3],
        curve))
    line = np.array([(-1, 2.65), (2, 2.65)])
    assert not crosses(coarse, line) and crosses(sample(curve), line)


def test_the_empty_diagram():
    drawing = to_pivotal_drawing(pivotal.Id())
    assert not drawing.boxes and not drawing.positions


def test_what_it_does_not_draw():
    A = symmetric.Ty("A")
    with pytest.raises(NotImplementedError):
        PlanarMap.from_drawing(to_drawing(symmetric.Swap(A, A)))
    with pytest.raises(NotImplementedError):
        PlanarMap.from_drawing(to_drawing(
            pivotal.Cap(PX, PX.l) >> pivotal.Cup(PX, PX.l)))


def test_halo_of_a_waypoint_takes_the_colour_of_its_region():
    from discopy import braided
    from discopy.drawing.optimiser import Matplotlib

    red = monoidal.Colour("red")
    X = braided.Ty(braided.Ty.Atom("x", dom=red, cod=red))
    step = braided.BraidSliding(braided.Box("f", X, X), X)
    backend = Matplotlib()
    backend.draw_drawing(step.simulation(.5).framed())
    assert {patch.get_edgecolor() for patch in backend.axis.patches
            if patch.get_linewidth() == 7 * backend.linewidth
            } == {patch.get_facecolor() for patch in backend.axis.patches
                  if (patch.get_gid() or "").startswith("region")}
