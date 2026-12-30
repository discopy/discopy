from discopy.monoidal import Ty, Box
from discopy.drawing.nicer import (
    WEIGHTS, features, hand_score, make_nicer, rectangles, wires)


X = Ty("X")
f, g, h = Box("f", X, X), Box("g", X, X), Box("h", X @ X, X)
s, e = Box("s", Ty(), X), Box("e", X, Ty())
diagrams = [
    f @ g, f @ X @ X >> X @ g @ X >> X @ X @ f >> h @ X >> h,
    f @ f @ f >> f @ f @ f, s @ s >> f @ X >> e @ e, Box("long_name", X, X)]


def test_features_are_finite_costs():
    for diagram in diagrams:
        costs = features(diagram.to_drawing())
        assert set(costs) == set(WEIGHTS)
        assert all(0 <= cost < float("inf") for cost in costs.values())


def test_wires_and_rectangles():
    drawing = (f @ g).foliation().to_drawing()
    assert len(wires(drawing)) == 4
    (l0, b0, r0, t0), (l1, b1, r1, t1) = rectangles(drawing)
    assert b0 == b1 and t0 == t1 and r0 <= l1
    long = Box("a" * 40, X, X, min_width=0)
    assert features((long @ long).foliation().to_drawing())[
        "label_overlap"] == 1
    assert features((f @ g).foliation().to_drawing())["label_overlap"] == 0
    assert features((Box("f", X, X, height=3) @ long).foliation(
    ).to_drawing())["label_overlap"] == 1


def test_make_nicer_keeps_the_diagram():
    interchangers = lambda d: d.to_staircases().normal_form(
        normalize=type(d).normalize)
    for diagram in diagrams[:3]:
        nicer = make_nicer(diagram)
        assert sorted(map(str, nicer.boxes))\
            == sorted(map(str, diagram.boxes))
        assert interchangers(nicer) == interchangers(diagram)
        assert hand_score(nicer.to_drawing()) >= hand_score(
            diagram.to_drawing())


def test_make_nicer_takes_a_score():
    diagram = f @ g
    assert make_nicer(diagram, score=lambda d: 0) is diagram
    assert make_nicer(f @ g, score=lambda d: d.height) == f @ g
    assert make_nicer(f @ g, score=lambda d: -d.height)\
        == (f @ g).foliation()


def test_rectangles_follow_height_and_label():
    tall = Box("f", X, X, height=3).to_drawing()
    (_, bottom, _, top), = rectangles(tall)
    assert (bottom, top) == (0.25, 2.75)
    short = Box("a" * 40, X, X, drawing_name="f").to_drawing()
    (left, _, right, _), = rectangles(short)
    assert right - left == 0.5

    latex = Box("$\\mathrm{f}$", X, X).to_drawing()
    (left, _, right, _), = rectangles(latex)
    assert right - left == 0.5


def test_wires_and_misalignment_as_drawn():
    from discopy.rigid import Ty as T, Cup
    cup = Cup(T("x"), T("x").r).to_drawing()
    assert len(wires(cup)) == 2 and features(cup)["wire_length"] > 0
    box = Box("f", X @ X, X).to_drawing()
    assert features(box)["misalignment"] == 0
    assert features(box.make_space(2, .5, .75, 1., copy=True))[
        "misalignment"] == 2


def test_wires_of_a_swap_are_its_strands():
    from discopy.symmetric import Ty as T, Swap
    swap = Swap(T("x"), T("y")).to_drawing()
    assert len(wires(swap)) == 2
    assert features(swap)["bends"] == 1


def test_wires_of_dual_rail_boxes_are_their_rails():
    from discopy.ribbon import (
        Ty as T, DualRailBraid, DualRailTwist, DualRailCup, DualRailCap)
    y, ribbon = T("x"), T("x") @ T("x")
    braid = DualRailBraid(ribbon, ribbon).to_drawing()
    assert len(wires(braid)) == 12 and features(braid)["bends"] == 1 / 3
    assert len(wires(DualRailTwist(ribbon).to_drawing())) == 6
    for box in (DualRailCup, DualRailCap):
        drawing = box(ribbon, y.r @ y.r).to_drawing()
        assert len(wires(drawing)) == 6 and features(drawing)["bends"] > 0


def test_rectangles_of_a_relaid_out_drawing():
    drawing = (f >> g).to_drawing()
    scaled = drawing.relayout([2 * v for v in drawing.layout()])
    (_, b0, _, t0), (_, b1, _, t1) = sorted(
        rectangles(scaled), key=lambda r: r[1])
    assert (t0 - b0, t1 - b1) == (1, 1) and t0 <= b1


def test_features_of_a_relayout_and_of_spiders():
    drawing = (f @ f).foliation().to_drawing()
    assert features(drawing) == features(drawing.relayout(drawing.layout()))
    from discopy.quantum.zx import Z
    from discopy.utils import text_width
    (left, _, right, _), = rectangles(Z(1, 1, 0.123456789).to_drawing())
    assert right - left >= text_width("0.123456789")


def test_stretch_and_nicer_layout():
    from pytest import raises
    from discopy.drawing.nicer import stretch, knots, clearance, nicer_layout
    drawing = (f @ X @ X >> X @ g @ X >> X @ X @ f >> h @ X >> h).foliation(
    ).to_drawing()
    xs, ys = knots(drawing)
    n = len(drawing.boxes)
    ones = [1] * (len(xs) - 1), [1] * (len(ys) - 1), [1] * n, [1] * n
    assert stretch(drawing, *ones).layout() == drawing.layout()
    with raises(ValueError):
        stretch(drawing, ones[0], ones[1], [9] * n, ones[3])
    labelled = Box("a_long_label", X, X).to_drawing()
    xs, ys = knots(labelled)
    (low, high), = stretch(labelled, [1] * (len(xs) - 1), [1] * (len(ys) - 1),
                           [.1], [1]).rectangles()
    assert high.x - low.x >= labelled.boxes[0].min_width
    with raises(ValueError, match="each gap"):
        stretch(drawing, [], [], [], [])
    off_centre = Box("e", X @ X, X) @ X >> Box("t", X @ X, X @ X)\
        >> Box("r", X, Ty()) @ X
    moved = off_centre.to_drawing()
    box = moved.box_nodes[1]
    moved = moved.relabel_nodes(
        positions={box: moved.positions[box].shift(x=-.25)})
    assert len(knots(moved)[0]) > len({p.x for p in moved.positions.values()})
    assert nicer_layout(moved).is_feasible(moved)
    nicer = nicer_layout(drawing)
    assert hand_score(nicer) > hand_score(drawing)
    assert clearance(nicer) >= clearance(drawing)
    assert nicer_layout(drawing, score=lambda d: 0) is drawing


def test_clearance_and_shape_at_the_edges():
    from discopy.drawing import string
    from discopy.drawing.nicer import clearance, shape
    state = Box("s", Ty(), X).to_drawing()
    assert clearance(state) > 0
    assert shape(string.Diagram.id(Ty())) == [0, 0, 0, 0]
