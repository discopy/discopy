from discopy.braided import *
from matplotlib.figure import Figure
import numpy as np
from pytest import importorskip, mark, param, raises
from discopy.utils import AxiomError


X, Y, Z = map(Ty, "XYZ")
A, B = map(Ty, "AB")
f = Box("f", A, B)

def test_hexagon():
    assert Diagram.braid(X, Y @ Z) == Braid(X, Y) @ Z >> Y @ Braid(X, Z)
    assert Diagram.braid(X @ Y, Z) == X @ Braid(Y, Z) >> Braid(X, Z) @ Y


def test_simplify():
    assert (Diagram.braid(X, Y @ Z) >> Diagram.braid(X, Y @ Z)[::-1]).simplify()\
        == Diagram.id(X @ Y @ Z)\
        == (Diagram.braid(Y @ Z, X)[::-1] >> Diagram.braid(Y @ Z, X)).simplify()


def test_simplify_foliated():
    g = Box("g", X, X)
    diagram = (f @ g >> Braid(B, X) >> Braid(B, X)[::-1]).foliation()
    assert len(diagram.inside[0].boxes) == 2
    assert diagram.simplify() == f @ X >> B @ g


def test_naturality_foliated():
    g = Box("g", Z, Z)
    diagram = g @ Z @ f >> Z @ Braid(Z, B)
    assert diagram.foliation().naturality(1) == diagram.naturality(1)\
        == g @ Braid(Z, A) >> Z @ f @ Z


def test_naturality_needs_a_braid():
    g, h = Box("g", X, Y), Box("h", Z @ Y, Y @ Z)
    for diagram, i, down in [
            (Z @ g >> h, 0, True),
            (Z @ g >> Braid(Y, Z).dagger(), 0, True),
            (h[::-1] >> Z @ g[::-1], 1, False),
            (Z @ g, 0, False)]:
        with raises(AxiomError, match="no braid to slide"):
            diagram.naturality(i, down=down)


def test_to_hypergraph():
    # A braid is not a swap: it stays a box of the hypergraph and of the map.
    from discopy import combinatorial
    from discopy import cospan
    for convert in (Diagram.to_hypergraph, Diagram.to_map):
        assert convert(Braid(X, Y)).boxes == (Braid(X, Y), )
        assert convert(Diagram.braid(X @ Y, Z)).boxes == (
            Braid(Y, Z), Braid(X, Z))
    for representation in (cospan.hypergraph.Hypergraph, combinatorial.Map):
        assert representation[Diagram].braid(X, Y).boxes == (Braid(X, Y), )
        with raises(AxiomError, match="not symmetric"):
            representation[Diagram].swap(X, Y)


def test_functor_factory():
    assert Diagram.Functor is Functor
    F = Diagram.Functor({X: Y, Y: X}, {})
    assert F(Braid(X, Y)) == Braid(Y, X)
    assert F(Braid(X, Y).dagger()) == Braid(Y, X).dagger()


def test_Braid_to_tree():
    from discopy.utils import dumps, loads
    for braid in (Braid(X, Y), Braid(X, Y).dagger()):
        assert loads(dumps(braid)) == braid
        assert loads(dumps(braid)).is_dagger == braid.is_dagger


def test_slide_needs_a_wire():
    from pytest import raises
    from discopy.utils import AxiomError
    f = Box("f", Ty("X"), Ty("X"))
    for left in (True, False):
        with raises(AxiomError):
            BraidSliding.at(f, 0, left=left)


def test_BraidWord_against_the_Artin_action():
    def reduce(word):
        result = []
        for letter in word:
            if result and result[-1] == -letter:
                result.pop()
            else:
                result.append(letter)
        return tuple(result)

    def act(n, word):
        images = [(k, ) for k in range(1, n + 1)]
        for i in word:
            j = abs(i) - 1
            a, b = images[j], images[j + 1]
            inverse = lambda w: tuple(-c for c in w[::-1])
            images[j], images[j + 1] = (
                reduce(a + b + inverse(a)), a) if i > 0 else (
                b, reduce(inverse(b) + a + b))
        return tuple(images)

    import random
    rng = random.Random(0)
    for _ in range(500):
        n = rng.randint(2, 5)
        words = [[rng.choice([1, -1]) * rng.randint(1, n - 1)
                  for _ in range(rng.randint(0, 8))] for _ in range(2)]
        if rng.random() < .5:
            i = rng.randint(1, n - 1)
            words[1] = words[0] + ([i, i + 1, i, -i - 1, -i, -i - 1]
                                   if i < n - 1 else [i, -i])
        left, right = (BraidWord(X ** n, word) for word in words)
        assert (left == right) == (act(n, words[0]) == act(n, words[1]))
        assert act(n, left.word) == act(n, words[0])


def test_foliation_fuses_braids():
    braid = Braid(X, Y)
    assert (braid >> braid[::-1]).foliation() == Id(X @ Y)
    assert (braid @ Z >> Y @ Braid(X, Z)).foliation()\
        == BraidWord(X @ Y @ Z, [1, 2])
    assert Functor.id(Diagram)(BraidWord(X @ Y @ Z, [1, 2]))\
        == BraidWord(X @ Y @ Z, [1, 2])
    assert Functor.id(Diagram)(BraidWord(X @ Y @ Z, [2])) == X @ Braid(Y, Z)


def test_feedback_layers_read_braid_words_as_plumbing():
    from discopy.feedback import balanced as fb
    from discopy.feedback.closed import balanced as fcb
    for module in (fb, fcb):
        X, Y = module.Ty("X"), module.Ty("Y")
        layer = module.Diagram.Layer
        assert layer.is_plumbing_box(module.BraidWord(X @ Y, [1]))
        assert layer(module.BraidWord(X @ Y, [1]), X)\
            == layer(module.BraidWord(X @ Y @ X, [1]))


@mark.parametrize("block", [Box("s", Ty(), X @ Y), Box("e", X @ Y, Ty()),
                            Braid(X, Y), Diagram.id(X), Box("a", Ty(), Ty())])
@mark.parametrize("left", [True, False])
def test_bundle_slide(block, left):
    step = BraidSliding(block, A @ B, left=left, braid=Diagram.braid)
    for t in (.125, .5, .875):
        frame = step.frame(t)
        assert all(0 <= frame.positions[p].y <= frame.height
                   for p in frame.box_dom_nodes + frame.box_cod_nodes)
        if not block.boxes or not (block.dom or block.cod):
            continue
        node, = [p for p in frame.box_nodes if p.box.name == block.name]
        start, end = (d.to_drawing() for d in (step.dom, step.cod))
        a = np.array(start.positions[start.box_nodes[0]])
        b = np.array(end.positions[end.box_nodes[-1]])
        assert np.allclose(frame.positions[node], a + (b - a) * t)


@mark.parametrize("left", [False, True])
@mark.parametrize("block", [f, Braid(X, Y), Box("g", X @ Y, X @ Y @ Z),
                            Box("h", X @ Y, X @ Y) >> Braid(X, Y),
                            Braid(X, Y) @ Z >> Y @ Braid(X, Z)])
def test_naturality_slide(block, left):
    step = BraidSliding(block, A, left=left)
    assert step.frame(0) == step.dom.to_drawing()
    assert step.frame(1) == step.cod.to_drawing()
    layer, = step.whisker(left=B, right=B).inside
    frame = layer.frame(.5)
    j = len(block.dom)
    inputs, outputs = (np.mean([frame.positions[p] for p in ports
                                if p.j == j], axis=0) for ports in
                       (frame.box_dom_nodes, frame.box_cod_nodes))
    dx, dy = outputs - inputs
    slope = min(1 / len(block.cod), np.tan(np.pi / 6))
    if any(isinstance(box, Braid) for box in block.boxes):
        slope = np.tan(np.arctan(slope) / 2)
    assert np.isclose(dx / -dy, -slope if left else slope)
    for i in (0, -1):
        assert frame.positions[frame.dom_nodes[i]].x == \
            frame.positions[frame.cod_nodes[i]].x


@mark.parametrize("left", [False, True])
def test_tall_slide_stays_in_frame(left):
    g = f >> f[::-1]
    step = BraidSliding(g >> g >> g >> g, X, left=left)
    for t in (.05, .25, .5, .75, .95):
        frame = step.frame(t)
        assert all(0 <= p.x <= frame.width and 0 <= p.y <= frame.height
                   for p in frame.positions.values())


@mark.parametrize("left", [False, True])
@mark.parametrize("inverse", [False, True])
def test_passing_strand_keeps_its_depth(left, inverse):
    from discopy.drawing.backend import Matplotlib
    braid = (lambda a, b: Diagram.braid(b, a)[::-1]) if inverse else None
    step = BraidSliding(Braid(X, Y), Z, left=left, braid=braid)
    backend, curves = Matplotlib(axis=Figure().subplots()), []
    backend.draw_bezier = lambda points, **params: curves.append(points)
    stationary = None
    for t in (.2, .375, .5, .625, .8):
        curves.clear()
        frame = step.frame(t)
        backend.draw_drawing(frame, smooth_wires=True, wire_labels=False)
        first, last = curves[:2] if left != inverse else curves[-2:]
        if stationary is None:
            stationary = first, last
        assert (first, last) == stationary
        assert first[0] == frame.positions[frame.dom_nodes[0 if left else -1]]
        assert first[-1] == last[0] == (1.5, 1.5)
        assert last[-1] == frame.positions[frame.cod_nodes[-1 if left else 0]]
        assert np.allclose(np.subtract(first[-1], first[-2]),
                           np.subtract(last[1], last[0]))


@mark.parametrize("left", [False, True])
def test_moving_crossing_keeps_its_depth_and_direction(left):
    from discopy.drawing.backend import Matplotlib
    step = BraidSliding(Braid(X, Y), Z, left=left)
    backend, layers = Matplotlib(axis=Figure().subplots()), []
    backend.draw_layer = lambda curves, **kw: layers.append(
        [points for points, _, _ in curves])
    for t in (.05, .125, .25, .35, .49, .5, .51, .65, .75, .875, .95):
        layers.clear()
        frame = step.frame(t)
        box = frame.box_nodes[0 if t < .5 else -1]
        ports = frame.box_dom_nodes + frame.box_cod_nodes
        offsets = [np.subtract(frame.positions[p], frame.positions[box])
                   for p in ports if p.j == box.j]
        assert np.allclose(np.linalg.norm(offsets, axis=1), np.sqrt(.5))
        backend.draw_drawing(frame, smooth_wires=True, wire_labels=False)
        for layer in layers[1:3]:
            chain = sorted(layer, key=lambda c: -c[0].y)
            assert all(a[-1] == b[0] for a, b in zip(chain, chain[1:]))
            if t <= .125 or t >= .875:
                arm = chain[-1][::-1] if t < .5 else chain[0]
                start, _, handle, join = arm
                assert abs(join.x - start.x) < abs(join.y - start.y)
                assert (join.x - handle.x) * (join.x - start.x) > 0
            middle, = [c for c in chain if c[0].y > frame.positions[box].y
                       > c[-1].y]
            dx = np.diff([p.x for p in middle])
            assert np.all(dx >= 0) or np.all(dx <= 0)


def test_simulation_boundaries():
    from discopy import ribbon
    from discopy.drawing.optimiser import simulate
    X, Y, U = map(ribbon.Ty, "XYU")
    box = ribbon.Box("f", X, Y)
    for states in (0, -1):
        with raises(ValueError, match="positive"):
            simulate(BraidSliding(box, U), states=states)
    with raises(NotImplementedError):
        simulate(BraidSliding(box, U @ U))


def test_braid_rewrite_round_trip():
    from discopy import braided, monoidal
    pair = DoubleBraiding(X, Y, inverse=True)
    for step in (BraidSliding(f, Z, down=False), pair):
        assert eval(repr(step)) == step
        assert eval(repr(step.dagger())) == step.dagger()
    assert pair.dagger().frame(.25) == pair.frame(.75)


@mark.parametrize("inverse", [False, True])
def test_double_braiding_in_context(inverse):
    step = DoubleBraiding(X, Y, inverse=inverse).dagger()
    assert step.dom.rewrite_to(step.cod) == step
    wires = Z @ step.dom.dom @ Z
    layer, = step.whisker(left=Z, right=Z).whisker(
        left=Box("g", Z, wires)).inside
    for t in (.25, .5, .75, .99):
        drawing = layer.frame(t)
        assert drawing == layer.dagger().frame(1 - t)
        inputs = drawing.nodes_of_kind("box_dom")
        entry, middle = inputs[1:3], inputs[3:]
        x, y = (drawing.positions[n].x for n in entry)
        assert [drawing.positions[n].x for n in drawing.cod_nodes[1:3]]\
            == [x, y]
        a, b = (drawing.positions[n].x for n in middle)
        assert (a < b, a == b) == (t < .5, t == .5)
        assert drawing.height == 1 + 2 * (1 - t)


@mark.parametrize("dom, cod", [
    (1, 1), param(2, 3, marks=mark.slow)])
@mark.parametrize("left, down", [
    (True, True), (True, False), (False, True), (False, False)])
def test_a_pulled_box_goes_through_a_fixed_wire(dom, cod, left, down):
    importorskip("osqp")
    from discopy import ribbon
    box = ribbon.Box("f", ribbon.Ty(*"ABCDE"[:dom]), ribbon.Ty(*"FGH"[:cod]))
    step = BraidSliding(box, ribbon.Ty("U"), left=left, down=down)
    simulation = step.simulation
    assert all(simulation.planar.is_valid(simulation.state(t))
               for t in np.linspace(0, 1, 41))
    frames = [simulation(t) for t in (0, .5, 1)]
    fixed = [frame.under if frame.boxes else frame for frame in frames]
    assert all(f.positions == fixed[0].positions for f in fixed)
    strands = [frame if frame.boxes else frame.under for frame in frames]
    centres = [s.positions[s.box_nodes[0]] for s in strands]
    angles = [s.boxes[0].angle for s in strands]
    middle = fixed[0].width / 2
    assert (centres[0].x > middle) == left
    assert (centres[2].x > middle) != left
    assert (centres[0].y > centres[2].y) == down
    assert abs(angles[0]) < 1e-6 and abs(angles[2]) < 1e-6
    assert abs(angles[1]) > .1
    assert bool(frames[1].boxes) == (left == down)
    assert len(step.moves()) == 1
    assert step.lengths()[0] > 1


def test_pull_movie_is_its_control_data(monkeypatch):
    """ Check the optional spring simulation against its baked movie. """
    importorskip("manim")
    importorskip("osqp")
    from fixtures.manim import assert_movie
    from discopy import ribbon
    box = ribbon.Box("f", ribbon.Ty("X"), ribbon.Ty("Y"))
    step = BraidSliding(box, ribbon.Ty("U"))
    monkeypatch.setattr(step, "frame", step.simulation)
    assert_movie(step, "pull", run_time=1)
