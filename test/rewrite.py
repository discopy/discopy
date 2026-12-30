import numpy as np
import pytest
from pytest import raises

from discopy.drawing import spiral


def test_inequation_labels():
    from discopy.monoidal import Box, Diagram, Ty
    from discopy.utils import dumps, loads
    f, g, h = (Box(name, Ty(), Ty()) for name in "fgh")
    chain = Diagram.Inequation(f, g, h, symbols=("<=", "~"))
    assert chain[-1].symbols == ("~", )
    backwards = loads(dumps(chain.dagger()))
    assert backwards.symbols == ("~", ">=")
    assert backwards.dagger() == chain


def test_foliation_of_planar_matches():
    """ Folding the interchangers that reach a planar match keeps its steps
    and its boundary, each layer composes with the next, and it is shorter:
    steps that rewrite other layers happen at once. """
    lengths = {2: [(16, 12)], 3: [(43, 26), (28, 20), (51, 31)]}
    for n_cups, expected in lengths.items():
        diagram = spiral(n_cups)
        cap = diagram.boxes[1]
        found = []
        for match in diagram.to_map().match((cap @ cap).to_map()):
            rewrite = diagram.interchanges_to(match.substitute(cap @ cap))
            folded = rewrite.foliation()
            assert (folded.dom, folded.cod) == (rewrite.dom, rewrite.cod)
            assert all(layer.cod == then.dom for layer, then
                       in zip(folded.inside, folded.inside[1:]))
            assert sorted(map(str, (
                step for layer in folded.inside for step in layer.steps)))\
                == sorted(map(str, (
                    step for layer in rewrite.inside for step in layer.steps)))
            found.append((len(rewrite.inside), len(folded.inside)))
        assert found == expected


def test_foliation_of_a_rewrite_of_rewrites():
    from discopy.monoidal import Box, Ty
    from discopy.rewrite import Step
    X = Ty("X")
    f, g, h = (Box(name, X, X) for name in "fgh")
    s, u, su = Step("s", f, g), Step("u", g, h), Step("su", f, h)
    up, down = Step("up", s >> u, su), Step("down", su, s >> u)
    rewrite = up >> down
    assert rewrite.foliation() == rewrite
    aside = Step("aside", s, s).whisker(right=u)
    foliated = (down >> aside).foliation()
    assert foliated == down >> aside


def test_eckmann_hilton_as_a_4_cell():
    """ The two interchangers of two scalars are 3-cells with the same
    boundary, and a 4-cell between them is a rewrite of rewrites, which
    composes, whiskers by cells of every lower dimension and tensors with
    the boundaries the 3-cells and the diagrams give. """
    from discopy.monoidal import Box, Interchanging, Ty
    from discopy.rewrite import Rewrite, Step
    X = Ty("X")
    s0, s1, f = Box("s0", Ty(), Ty()), Box("s1", Ty(), Ty()), Box("f", X, X)
    left, right = Interchanging(s0, s1, left=True), Interchanging(s0, s1)
    back = Interchanging(s1, s0, left=True)
    eh = Step("eh", left, right)
    assert type(eh).ar is Rewrite[type(left).ar] and eh.dom.dom == s0 >> s1
    assert Rewrite[type(left).ar].id(left) >> eh == eh
    assert (eh >> eh.dagger()).cod == left

    below, above = eh.whisker(right=back), eh.whisker(left=back)
    assert (below.dom, below.cod) == (left >> back, right >> back)
    assert (above.dom, above.cod) == (back >> left, back >> right)
    whiskered = f @ eh @ X
    assert whiskered.dom.dom == (f @ (s0 >> s1)) @ X
    assert whiskered.cod == f @ right @ X
    assert whiskered.dagger() == f @ eh.dagger() @ X
    assert eh.whisker(left=X, right=X) == X @ eh @ X
    assert (left @ eh).dom == left @ eh.dom
    assert (left @ eh).cod == left @ eh.cod
    assert (left @ eh).inside[0].context == left @ eh.inside[0].context
    with raises(TypeError):
        left.whisker(left=eh)
    assert eh.bubble().cod == right.bubble()

    long = Step("long", left, left >> left.dagger() >> left)
    both, = (eh @ long).inside
    assert len(both.steps) == 2
    assert (eh @ long).cod == right @ (left >> left.dagger() >> left)
    assert len((eh @ long).cod.inside) == 3


def test_a_5_cell_from_the_same_code():
    from discopy.monoidal import Box, Interchanging, Ty
    from discopy.rewrite import Rewrite, Step
    X = Ty("X")
    s0, s1 = Box("s0", Ty(), Ty()), Box("s1", Ty(), Ty())
    eh = Step("eh", Interchanging(s0, s1, left=True), Interchanging(s0, s1))
    loop = eh >> eh.dagger() >> eh
    up = Step("up", eh, loop)
    assert isinstance(up, Rewrite[type(eh).ar])
    whiskered = X @ up.whisker(right=eh.dagger())
    assert whiskered.cod == X @ (loop >> eh.dagger())
    assert (up @ up).dom == eh @ eh and (up @ up).cod == loop @ loop
    assert whiskered.dagger().dagger() == whiskered


def test_dict_functor_into_drawing_draws_bubbles():
    from discopy.drawing import string
    from discopy.monoidal import Box, Functor, Ty
    X = Ty("X")
    f = Box("f", X, X)
    F = Functor(ob_map={X: X.to_drawing()}, ar_map={f: f.to_drawing()},
                cod=string.Diagram)
    assert F(f.bubble()) == f.bubble().to_drawing()


def test_functor_keeps_a_layer_with_no_hole():
    """ A functor of rewrites sends a layer with no step to itself. """
    from discopy.monoidal import Box, Diagram, Ty
    from discopy.rewrite import Functor, Layer
    f = Box("f", Ty("X"), Ty("X"))
    rewrite = Diagram.Rewrite((Layer[Diagram](f), ), f, f)
    F = Functor(ar_map=lambda step: step,
                dom=Diagram.Rewrite, cod=Diagram.Rewrite)
    assert F(rewrite) == rewrite


def test_str_of_a_rewrite_reads_back():
    """ next#1047: a step is named by itself, not by its layer, and ``Id``
    is the identity of every dimension. """
    from discopy.monoidal import Box, Diagram, Ty
    from discopy.rewrite import Rewrite, Step
    x = Ty("x")
    f, g = Box("f", x, x), Box("g", x, x)
    s, t = Step("s", f, g), Step("t", g, f)
    up = Step("up", s >> t, s >> t)
    for cell in (Rewrite.id(f), Rewrite.id(Diagram.id(x)), s @ x >> t @ x,
                 s >> s[::-1], up, Rewrite[Rewrite[Diagram]].id(s)):
        assert type(cell).str_transparency(cell)


def test_trees_of_rewrites_of_every_dimension():
    """ A rewrite reads back from its tree and from JSON in every dimension:
    the step in each hole is written as its tree, see next#856. """
    from discopy.monoidal import Box, Interchanging, Ty
    from discopy.rewrite import Step
    from discopy.utils import dumps, from_tree, loads
    X = Ty("X")
    s0, s1, f = Box("s0", Ty(), Ty()), Box("s1", Ty(), Ty()), Box("f", X, X)
    left = Interchanging(s0, s1, left=True)
    eh = Step("eh", left, Interchanging(s0, s1))
    up = Step("up", eh, eh >> eh.dagger() >> eh)
    for cell in (f @ left @ X, left >> left.dagger(),
                 f @ eh @ eh, eh.bubble(), X @ up):
        for back in (from_tree(cell.to_tree()), loads(dumps(cell))):
            assert type(back) is type(cell) and back == cell


def test_functor_of_rewrites_with_a_functor_below():
    """ A functor of rewrites with a functor below as ob_map sends the
    context around each step by it, at dimension 3 and 4, and refuses a step
    image that does not go between the images of its boundary. """
    from discopy import monoidal
    from discopy.monoidal import Box, Interchanging, Ty
    from discopy.rewrite import Functor, Step
    from discopy.utils import AxiomError
    X = Ty("X")
    s0, s1, f = Box("s0", Ty(), Ty()), Box("s1", Ty(), Ty()), Box("f", X, X)
    left, right = Interchanging(s0, s1, left=True), Interchanging(s0, s1)
    back = Interchanging(s1, s0, left=True)
    G = monoidal.Functor(ar_map={s0: s0 >> s0, f: f >> f})
    H = Functor(G, {left: Interchanging(s0 >> s0, s1, left=True),
                    right: Interchanging(s0 >> s0, s1),
                    back: Interchanging(s1, s0 >> s0, left=True)})
    whiskered = (f @ left).whisker(right=f @ back.cod)
    image = H(whiskered)
    assert (image.dom, image.cod) == (G(whiskered.dom), G(whiskered.cod))
    assert image == (G(f) @ H(left)).whisker(right=G(f @ back.cod))
    assert H(left >> back) == H(left) >> H(back)

    eh = Step("eh", left, right)
    K = Functor(H, {eh: Step("eh2", H(left), H(right))})
    for cell in (eh, eh.whisker(right=back), X @ eh, eh >> eh.dagger()):
        assert (K(cell).dom, K(cell).cod) == (H(cell.dom), H(cell.cod))
    assert K(eh.whisker(right=back)) == K(eh).whisker(right=H(back))

    with raises(AxiomError):
        Functor(ar_map={left: left >> left.dagger()},
                dom=type(left).ar, cod=type(left).ar)(left)
    with raises(AxiomError):
        Functor(H, {eh: eh})(eh)


def test_to_manim_moves_one_drawing_in_place():
    """ Each frame of the animation is the drawing of the rewrite at its
    time, on the canvas of its frames, not two overlaid: the parts of the
    frame before are emptied, and the mobject keeps where it was put. """
    manim = pytest.importorskip("manim")
    from discopy.monoidal import Box, Interchanging, Ty
    X = Ty("X")
    f, g = Box("f", X, X), Box("g", X, X)
    rewrite = Interchanging(f, g)
    animation, = rewrite.to_manim().animation.animations
    mobject = animation.mobject
    mobject.scale(.5).to_corner(manim.UL)
    height, centre = mobject.height, mobject.get_center()
    stretch, params = rewrite.canvas(rewrite.frames(8), smooth_wires=True)
    move, = rewrite.moves()

    def points(mob):
        return [part.points for part in mob.family_members_with_points()]

    def expected(t):
        drawing = move(t)
        return points(drawing.stretch(stretch - drawing.height).to_manim(
            **params).match_height(mobject).move_to(mobject))

    animation.begin()
    parts = mobject.family_members_with_points()
    for t in (0, .5, 1):
        animation.interpolate(t)
        actual = points(mobject)
        assert len(actual) == len(expected(t))
        assert all(np.allclose(a, b) for a, b in zip(actual, expected(t)))
    assert all(len(part.points) == 0 for part in parts)
    assert np.isclose(mobject.height, height)
    assert np.allclose(mobject.get_center(), centre)


def test_manim_easing_cannot_overshoot_a_cancellation():
    pytest.importorskip("manim")
    from discopy.braided import DoubleBraiding, Ty
    step = DoubleBraiding(Ty("X"), Ty("Y")).dagger()
    move, = step.to_manim(easing="move").animation.animations
    move.begin()
    move.interpolate(1.)
    wires = move.mobject.get_all_points()
    move.rate_func = lambda t: np.nextafter(t, 2.)
    move.interpolate(1.)
    assert np.array_equal(move.mobject.get_all_points(), wires)


def test_substitution_preserves_the_boundary(monkeypatch):
    pytest.importorskip("manim")
    from discopy.manim import Canvas
    from discopy.monoidal import Box, Ty
    from discopy.rewrite import Layer, Step
    X, Y = Ty("X"), Ty("Y")
    step = Step("s", Box("f", X, Y), Box("g", X, X) >> Box("h", X, Y))
    layer = Layer(Y @ step.hole @ X)
    height, params = step.canvas([layer.frame(0), layer.frame(1)])
    canvas = Canvas(height, **params)
    frames, draw = [], canvas.draw

    def record(drawing):
        frames.append(drawing)
        return draw(drawing)
    monkeypatch.setattr(canvas, "draw", record)
    move = layer.to_manim(canvas)
    for t in (0, .25, .5, .75, 1):
        move(t)
        frame = frames[-1]
        assert (frame.dom, frame.cod) == (Y @ X @ X, Y @ Y @ X)
        for node in frame.dom_nodes + frame.cod_nodes:
            assert frame.positions[node] == frames[0].positions[node]
    for side, frame in enumerate((frames[0], frames[-1])):
        expected = layer.frame(side)
        expected = expected.stretch(canvas.height - expected.height)
        for node, point in expected.positions.items():
            assert frame.positions[node] == point


def test_to_manim_substitutes_a_step_with_no_move():
    """ A step with no move of its own is drawn by substitution: the context
    is laid out around a blank hole as around the step's domain and its
    codomain, so the move starts and ends where they are drawn, and the
    outline is drawn around the hole only meanwhile. """
    manim = pytest.importorskip("manim")
    from discopy.monoidal import Box, Rewrite, Ty
    from discopy.rewrite import Layer, Step
    X, Y = Ty("X"), Ty("Y")
    f, a, b = Box("f", X, X), Box("a", Ty(), X @ X), Box("b", X @ X @ X, Ty())
    step = Step("split", f, Box("g", X, X @ Y) >> Box("h", X @ Y, X))
    layer = Layer(a @ X >> X @ step.hole @ X >> b)
    assert layer.is_substitution and not Layer(a @ X).is_substitution
    rewrite = Rewrite((layer, ), layer.dom, layer.cod)
    animation, = rewrite.to_manim().animation.animations
    mobject = animation.mobject
    height = mobject.height
    animation.begin()
    for t, outlined in ((0, False), (.5, True), (1, False)):
        animation.interpolate(t)
        outline = mobject.submobjects[-1]
        assert isinstance(outline, manim.DashedVMobject) == outlined
        if outlined:  # around the hole, inside the drawing
            assert np.all(outline.get_corner(manim.DL)
                          >= mobject.get_corner(manim.DL))
            assert np.all(outline.get_corner(manim.UR)
                          <= mobject.get_corner(manim.UR))
        assert np.isclose(mobject.height, height)
    from discopy.manim import Canvas
    stretch, params = rewrite.canvas(rewrite.frames(8), smooth_wires=True)
    canvas = Canvas(stretch, **params)

    def drawn(mobject):  # its parts but the outline
        return [part for part in mobject
                if not isinstance(part, manim.DashedVMobject)]

    def b(move, t):
        return [part.points for whole in drawn(move(t))
                for part in whole.family_members_with_points()]
    for easing, still in (("steady", False), ("rewrite", True)):
        move = layer.to_manim(canvas, easing)
        assert all(np.allclose(*pair) for pair in zip(
            b(move, 0), b(move, .05))) == still
    layer = Layer(step.hole @ X >> X @ f)
    first = Rewrite((layer, ), layer.dom, layer.cod)
    both = first >> first.cod.interchanges_to(X @ f >> step.cod @ X)
    runs = both.to_manim().animation.animations
    move = layer.to_manim(canvas)
    with manim.tempconfig({"background_color": manim.WHITE}):
        mobject = move(.25)
    outline = mobject[-1]
    assert outline.get_stroke_color().to_hex() == "#000000"
    assert "#FFFFFF" not in {
        part.get_stroke_color().to_hex()
        for whole in drawn(mobject)
        for part in whole.family_members_with_points()
        if part.get_stroke_width()}
    assert [len(getattr(run, "animations", [run])) for run in runs] == [1, 2]
    assert len(both.to_manim(easing="steady").animation.animations) == 3


def test_to_manim_renders_its_scene_to_path(tmp_path):
    """ With a path, the scene is rendered there in the format of its
    extension, playing each move then waiting a second, at the frame rate
    of manim's config. """
    manim = pytest.importorskip("manim")
    image = pytest.importorskip("PIL.Image")
    from discopy.monoidal import Box, Interchanging, Ty
    X = Ty("X")
    rewrite = Interchanging(Box("f", X, X), Box("g", X, X))
    path = tmp_path / "rewrite" / "interchange.gif"
    with manim.tempconfig({"quality": "low_quality", "frame_rate": 10}):
        scene = rewrite.to_manim(run_time=.5, path=str(path))
    assert scene.renderer.time == pytest.approx(.5 + 1)
    assert image.open(path).n_frames == 15


def test_to_movie_is_its_control_data():
    """ The movie of a rewrite: a laxator from the drawing of the domain,
    then the frame of its layer, their run times in proportion to how far
    each travels, every frame checked against test/fixtures/manim. """
    pytest.importorskip("manim")
    from fixtures.manim import assert_movie
    from discopy.monoidal import Box, Interchanging, Ty
    X = Ty("X")
    e, s = Box("e", X, Ty()), Box("s", Ty(), X @ X @ X)
    m = Box("m", X @ X, X)
    rewrite = Interchanging(e, s, left=True).whisker(left=m)
    assert_movie(rewrite, "laxator-then-interchange", run_time=1)


def test_to_movie_of_a_substitution():
    """ A layer of substitutions plays as its own move, eased from rest to
    rest, then the interchanges after it as one run: every frame, the
    outline fading in and out included, is checked against the movie in
    test/fixtures/manim. """
    pytest.importorskip("manim")
    from fixtures.manim import assert_movie
    from discopy.monoidal import Box, Rewrite, Ty
    from discopy.rewrite import Layer, Step
    X, Y = Ty("X"), Ty("Y")
    f = Box("f", X, X)
    step = Step("split", f, Box("g", X, X @ Y) >> Box("h", X @ Y, X))
    layer = Layer(step.hole @ X >> X @ f)
    first = Rewrite((layer, ), layer.dom, layer.cod)
    rewrite = first >> first.cod.interchanges_to(X @ f >> step.cod @ X)
    assert_movie(rewrite, "substitution-then-interchanges")


def test_equation_of_sums_of_boxes_with_array_data():
    import numpy as np
    from discopy.monoidal import Box, Diagram, Ty
    X = Ty("X")
    f = Box("f", X, X, data=np.array([1, 2]))
    g = Box("g", X, X, data=np.array([3]))
    assert Diagram.Equation(f + g, f + g) and Diagram.Equation(f + g, g + f)
    assert not Diagram.Equation(f + g, f + f)


def test_to_manim_strokes_scale_with_the_drawing():
    """ The outlines of a video keep their width relative to the drawing,
    as in its SVG, however far it is scaled to fit the frame: a tall
    diagram has outlines as thin, for the size of its boxes, as a short
    one, rather than covering their labels. """
    pytest.importorskip("manim")
    from discopy.monoidal import Box, Interchanging, Ty
    X = Ty("X")
    f, g, h = Box("every", X, X), Box("g", X, X), Box("h", X, X)
    short = Interchanging(f, g)
    tall = Interchanging(f, g).whisker(left=Box.id(X @ X).then(
        *(h @ X for _ in range(20))))

    def widths(rewrite):
        mobject = rewrite.to_manim().animation.animations[0].mobject
        height, _ = rewrite.canvas(rewrite.frames())
        return {round(part.get_stroke_width() / 100 * height / mobject.height,
                      4) for part in mobject.family_members_with_points()
                if part.get_stroke_width()}

    assert widths(short) == widths(tall)


def test_to_manim_outline_is_twice_the_wires_beside_a_crossing():
    """ The dashed outline of a substitution is twice as thick as the
    wires, not as the halo under a braid beside it, which is wider and
    drawn with smooth wires. """
    manim = pytest.importorskip("manim")
    from discopy.manim import Canvas
    from discopy.rewrite import Layer, Step
    from discopy.braided import Box, Diagram, Ty
    X = Ty("X")
    f = Box("f", X, X)
    step = Step("split", f, Box("g", X, X) >> Box("h", X, X))
    layer = Layer(step.hole @ X >> Diagram.braid(X, X))
    rewrite = Diagram.Rewrite((layer, ), layer.dom, layer.cod)
    stretch, params = rewrite.canvas(rewrite.frames(8), smooth_wires=True)
    mobject = layer.to_manim(Canvas(stretch, **params))(.5)
    outline = mobject[-1]
    assert isinstance(outline, manim.DashedVMobject)
    widths = {part.get_stroke_width() for whole in mobject[:-1]
              for part in whole.family_members_with_points()} - {0}
    assert len(widths) > 1
    assert np.isclose(outline.get_stroke_width(), 2 * min(widths))


def test_substitution_in_a_step_in_context():
    """ A whiskered step, its boundary and a rewrite of rewrites were left
    as they were, and reading the symbols of a hole recursed for ever. """
    phi = pytest.importorskip("sympy").Symbol("phi")
    from discopy.monoidal import Box, Interchanging, Ty
    from discopy.rewrite import Layer, Step
    X = Ty("X")
    f, g = Box("f", X, X, data=phi), Box("g", X, X)
    step = Interchanging(f, g)
    one = Interchanging(Box("f", X, X, data=1), g)
    for rewrite, expected in [
            (step @ X, one @ X), (X @ step, X @ one),
            (step >> step.dagger(), one >> one.dagger())]:
        assert rewrite.free_symbols == {phi}
        assert rewrite.subs(phi, 1) == expected == rewrite.lambdify(phi)(1)
        assert rewrite.subs(phi, 1).dom == expected.dom
    layer = Layer(step.hole.bubble() >> f @ X)
    assert layer.subs(phi, phi + 1) == Layer(
        step.subs(phi, phi + 1).hole.bubble() >> f.subs(phi, phi + 1) @ X)
    up = Step("up", step, step)
    assert up.hole.free_symbols == {phi}
    assert up.hole.subs(phi, 1).data == Step("up", one, one)
    for hole, expected in [(step.hole, one.hole),
                           (step.hole.bubble(), one.hole.bubble())]:
        assert hole.free_symbols == {phi}
        assert hole.subs(phi, 1) == expected == hole.lambdify(phi)(1)


def test_merge_refuses_a_step_on_a_bubble_rewritten_inside():
    from discopy.monoidal import Box, Ty
    from discopy.rewrite import Step
    from discopy.utils import AxiomError
    X = Ty("X")
    f, g, h = (Box(name, X, X) for name in "fgh")
    inner, then = Step("s", f, g).bubble(), Step("t", g.bubble(), h)
    first, = inner.inside
    second, = then.inside
    with raises(AxiomError):
        first.merge(second)
    with raises(AxiomError):
        first.commute(second)
    rewrite = inner >> then
    assert rewrite.foliation() == rewrite


def test_merge_refuses_a_hole_beside_a_box():
    from discopy.monoidal import Box, Rewrite, Ty
    from discopy.rewrite import Layer, Step
    from discopy.utils import AxiomError
    X = Ty("X")
    f, g, h, k = (Box(name, X, X) for name in "fghk")
    s1, s2 = Step("s1", f, g), Step("s2", h, k >> k)
    first = Layer(s1.hole @ X @ X >> X @ h @ X >> X @ X @ f)
    then = Layer(g @ X @ X >> (X @ s2.hole @ X >> X @ X @ f).foliation())
    assert first.cod == then.dom
    with raises(AxiomError):
        first.merge(then)
    with raises(AxiomError):
        first.commute(then)
    rewrite = Rewrite((first, then), first.dom, then.cod)
    foliation = rewrite.foliation()
    assert (foliation.dom, foliation.cod) == (rewrite.dom, rewrite.cod)


def test_substitution_refuses_a_kept_pair_of_different_boxes():
    from discopy.monoidal import Box, Ty
    from discopy.rewrite import Substitution
    from discopy.utils import AxiomError
    x = Ty("x")
    f, g = (Box(name, x, x) for name in "fg")
    with raises(AxiomError):
        Substitution(f >> g, f >> g, ((0, 1), (1, 0)))


def test_to_manim_substitution_with_an_empty_side():
    pytest.importorskip("manim")
    from discopy.monoidal import Box, Id, Ty
    from discopy.rewrite import Step
    x = Ty("x")
    scalar = Box("s", Ty(), x) >> Box("e", x, Ty())
    for step in [Step("s", scalar, Id()), Step("s", Id(), scalar)]:
        assert len(step.to_movie(run_time=1, frame_rate=4).frames) == 5
