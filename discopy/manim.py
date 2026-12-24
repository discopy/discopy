"""
Scenes of `manim <https://www.manim.community>`_ baked into pure manim code.

:meth:`~discopy.rewrite.Rewrite.to_manim` plays a rewrite live: each frame is
drawn by DisCoPy at its own time, see :meth:`Canvas.move`. :func:`bake`
samples such a scene at the frame rate of a gif of the docs, and the
:class:`Movie` it gives prints as a module of manim alone: the style and the
points of each part of each frame, rounded to hundredths of a unit, and a
scene that plays them, with no import of DisCoPy and no call back into it.

The control data of a gif of the docs is that code, beside it with the
extension ``.py``, see :meth:`Movie.doctest`, as an SVG is the baseline of a
drawing: a change to how DisCoPy lays out, simulates or draws a rewrite
changes the code and fails the test, and the gif is rendered from the code.

Summary
-------

.. autosummary::
    :template: class.rst
    :nosignatures:
    :toctree:

    Canvas
    Movie

.. admonition:: Functions

    .. autosummary::
        :template: function.rst
        :nosignatures:
        :toctree:

        background
        scene_class
        render
        bake
"""

from __future__ import annotations

import difflib
import os
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

from discopy import config as discopy_config

if TYPE_CHECKING:
    import manim

    from discopy.drawing import string

WIDTH = 79
""" The length of a line of code, past which a list breaks. """

FRAME_RATE = 15
""" The frames per second a gif of the docs is baked and rendered at. """

QUALITY = {"pixel_height": 480, "pixel_width": 854, "frame_rate": FRAME_RATE}
""" The config of manim a gif of the docs is rendered under. """

UNIT = 100
""" The points of a movie are integers, in ``1 / UNIT`` of a unit. """


@contextmanager
def background(colour: str | None):
    """
    Set manim's ``config.background_color`` to ``colour`` while it is
    entered, so that the scene built and the frames drawn under it are drawn
    for that colour, see :meth:`~discopy.utils.RichDisplay.to_manim`, or
    leave manim's if ``None``.

    Parameters:
        colour : The colour, e.g. ``"white"``.

    Example
    -------
    >>> from manim import config  # doctest: +EXTRA
    >>> with background("white"):
    ...     print(config.background_color.to_hex())
    #FFFFFF
    """
    # pylint: disable-next=import-outside-toplevel  # it needs manim
    from manim import ManimColor, config
    if colour is None:
        yield
        return
    default, config.background_color = (
        config.background_color, ManimColor(colour))
    try:
        yield
    finally:
        config.background_color = default


class Canvas:
    """
    The canvas the frames of a rewrite are drawn on: each drawing stretched
    to ``height``, see :meth:`~discopy.drawing.string.Diagram.stretch`, and
    drawn with ``params`` for ``background_color``, see
    :meth:`~discopy.utils.RichDisplay.to_manim`.

    Parameters:
        height : The height each drawing is stretched to.
        background_color : The colour the frames are drawn for, manim's if
            ``None``.
        params : Passed to :meth:`~discopy.utils.RichDisplay.to_manim`.

    Example
    -------
    >>> canvas = Canvas(2., xlim=(0, 1), ylim=(0, 2))
    >>> print(canvas)
    Canvas(2.0, background_color='white', xlim=(0, 1), ylim=(0, 2))
    >>> assert eval(repr(canvas)) == canvas
    """
    def __init__(self, height: float, background_color: str | None = "white",
                 **params):
        self.height, self.background_color = height, background_color
        self.params = params

    def __repr__(self):
        params = "".join(
            f", {key}={value!r}" for key, value in self.params.items())
        return f"Canvas({self.height!r}, "\
            f"background_color={self.background_color!r}{params})"

    def __eq__(self, other):
        return isinstance(other, Canvas) and (
            self.height, self.background_color, self.params) == (
            other.height, other.background_color, other.params)

    def draw(self, drawing: string.Diagram) -> manim.VMobject:
        """
        The mobject of a drawing on the canvas.

        Parameters:
            drawing : The drawing.
        """
        with background(self.background_color):
            return drawing.stretch(
                self.height - drawing.height).to_manim(**self.params)

    @staticmethod
    def fit(mobject: manim.VMobject) -> manim.VMobject:
        """
        The mobject scaled to fit the frame of manim's config.

        Parameters:
            mobject : The mobject.
        """
        from manim import config  # pylint: disable=import-outside-toplevel
        return mobject.scale(min(config.frame_width / mobject.width,
                                 config.frame_height / mobject.height),
                             scale_stroke=True)

    def move(self, mobject: manim.VMobject, move, **params
             ) -> manim.Animation:
        """
        The animation of a ``move``, a function from time to drawings, see
        :meth:`~discopy.rewrite.Rewrite.moves`, or to vectorised mobjects
        already drawn on the canvas, see
        :meth:`~discopy.rewrite.Layer.to_manim`, whose strokes scale with
        them, on the
        ``mobject``: each frame is the drawing at its time, drawn on the
        canvas, with the height and the centre of the mobject, whose parts it
        replaces, since manim's renderer draws the parts a mobject had when
        the animation began.

        Parameters:
            mobject : The mobject, e.g. that of the first drawing.
            move : The function from time, from ``0`` to ``1``, to drawings
                or mobjects.
            params : Passed to manim's ``UpdateFromAlphaFunc``, e.g.
                ``run_time`` and ``rate_func``.
        """
        # pylint: disable-next=import-outside-toplevel  # it needs manim
        from manim import UpdateFromAlphaFunc, VMobject

        def update(mob, t):
            frame = move(min(1., max(0., t)))
            frame = frame if isinstance(frame, VMobject) else self.draw(frame)
            frame = frame.scale(
                mob.height / frame.height, scale_stroke=True).move_to(mob)
            for part in mob.family_members_with_points():
                part.clear_points()
            mob.submobjects = frame.submobjects
        return UpdateFromAlphaFunc(mobject, update, **params)


def scene_class(animation: manim.Animation,
                background_color: str | None = "white",
                name: str = "RewriteScene") -> type[manim.Scene]:
    """
    The class of a scene that plays an ``animation`` then waits a second, on
    ``background_color``, in one play so that the video has no seam where
    the wait begins. Its instances have the ``animation`` as attribute, the
    same for each, which plays once: build one instance of the class.

    Parameters:
        animation : The animation.
        background_color : The colour of the scene, manim's if ``None``.
        name : The name of the class.

    Example
    -------
    >>> from manim import Wait  # doctest: +EXTRA
    >>> scene = scene_class(Wait(2))()
    >>> print(type(scene).__name__, scene.animation.run_time)
    RewriteScene 2
    """
    # pylint: disable-next=import-outside-toplevel  # it needs manim
    from manim import Scene, Succession, Wait

    def __init__(self, **kwargs):
        with background(background_color):
            Scene.__init__(self, **kwargs)
        self.animation = animation

    def construct(self):
        with background(background_color):
            self.play(Succession(self.animation, Wait()))
    return type(name, (Scene, ), {
        "__init__": __init__, "construct": construct})


def render(cls: Callable[[], manim.Scene], path: str) -> manim.Scene:
    """
    Render an instance of a scene class to ``path``, in the format its
    extension names, e.g. ``gif`` or ``mp4``, under manim's ``config``, e.g.
    of a ``with tempconfig(...)`` around the call, which the scene is built
    under too.

    Parameters:
        cls : The class of the scene, see :func:`scene_class`.
        path : Where to render the scene.

    Example
    -------
    >>> from manim import Wait, tempconfig  # doctest: +EXTRA
    >>> with TemporaryDirectory() as directory, tempconfig({
    ...         "pixel_height": 32, "pixel_width": 32, "frame_rate": 5,
    ...         "verbosity": "WARNING", "progress_bar": "none"}):
    ...     path = os.path.join(directory, "wait.mp4")
    ...     scene = render(scene_class(Wait(.4)), path)
    ...     print(os.path.exists(path), scene.renderer.time)
    True 1.4
    """
    # pylint: disable-next=import-outside-toplevel  # it needs manim
    from manim import tempconfig
    path = os.path.abspath(path)
    with TemporaryDirectory() as directory, tempconfig({
            "media_dir": directory, "output_file": path,
            "format": os.path.splitext(path)[1][1:]}):
        scene = cls()
        scene.render()
    return scene


def bake(scene: manim.Scene, frame_rate: int = FRAME_RATE) -> Movie:
    """
    The movie of the ``animation`` of a scene, see :func:`scene_class`, at
    ``frame_rate``: the parts of its mobject at each frame, in the order
    manim draws them, with their style and their points in ``1 / UNIT`` of
    a unit. A frame is sampled at the time manim renders it, so that the
    movie plays the frames the scene would.

    Parameters:
        scene : The scene.
        frame_rate : The frames per second.

    Example
    -------
    >>> from discopy.monoidal import Box, Interchanging, Ty
    >>> X = Ty("X")
    >>> rewrite = Interchanging(Box("f", Ty(), X), Box("g", X, Ty()))
    >>> movie = bake(rewrite.to_manim(run_time=1))  # doctest: +EXTRA
    >>> print(len(movie.frames), movie.background_color)
    16 #FFFFFF
    >>> assert bake(movie.to_manim()) == movie
    >>> bake(movie.to_manim(), frame_rate=0)
    Traceback (most recent call last):
    ...
    ValueError: frame_rate must be a positive integer, not 0.
    """
    # pylint: disable-next=import-outside-toplevel  # it needs numpy
    import numpy as np
    if frame_rate < 1:
        raise ValueError(
            f"frame_rate must be a positive integer, not {frame_rate}.")
    animation = scene.animation
    animation._setup_scene(scene)  # pylint: disable=protected-access
    animation.begin()
    n_frames = max(1, round(animation.run_time * frame_rate))
    styles, shapes, frames = {}, {}, []
    for k in range(n_frames + 1):
        animation.interpolate(k / n_frames)
        frame = []
        for part in animation.mobject.family_members_with_points():
            style = (
                part.get_stroke_color().to_hex(),
                round(float(part.get_stroke_opacity()), 2),
                round(float(part.get_stroke_width()), 2),
                part.get_fill_color().to_hex(),
                round(float(part.get_fill_opacity()), 2), int(part.z_index))
            points = np.rint(part.points[:, :2] * UNIT).astype(int)
            shape = tuple(int(x) for x in (points - points[0]).ravel())
            frame.append((
                styles.setdefault(style, len(styles)),
                shapes.setdefault(shape, len(shapes)),
                int(points[0, 0]), int(points[0, 1])))
        frames.append(tuple(frame))
    return Movie(frame_rate, tuple(frames), tuple(styles), tuple(shapes),
                 scene.camera.background_color.to_hex())


def wrap(items: list[str], indent: int) -> list[str]:
    """
    The items, separated by commas, in lines of at most :data:`WIDTH` from
    ``indent``, each line ending with a comma.

    >>> for line in wrap(list(map(str, range(12))), 64): print(line.strip())
    0, 1, 2, 3, 4,
    5, 6, 7, 8, 9,
    10, 11,
    >>> wrap([], 8)
    []
    """
    if not items:
        return []
    lines, line = [], ""
    for item in items:
        if line and indent + len(line) + len(item) + 2 > WIDTH:
            lines.append(line)
            line = ""
        line = f"{line}, {item}" if line else item
    return [" " * indent + text + "," for text in lines + [line]]


@dataclass(frozen=True)
class Movie:
    """
    A scene of manim as its frames, see :func:`bake`, which prints as a
    module of manim alone, with no import of DisCoPy, and evaluates to the
    scene that module defines, see :meth:`to_manim`.

    Parameters:
        frame_rate : The frames per second.
        frames : The frames, each a tuple of parts: the index of its style,
            that of its shape, and the point its shape starts at.
        styles : The styles: a stroke colour, opacity and width, a fill
            colour and opacity, and a z-index.
        shapes : The shapes: the points of a path, from its first point,
            four for each cubic Bézier curve, ``x`` then ``y``.
        background_color : The colour of the scene.
        name : The name of the class of the scene.

    Example
    -------
    >>> movie = Movie(15, (((0, 0, -100, 0), ), ((0, 0, 100, 0), )),
    ...               (("#000000", 1., 4., "#FFFFFF", 0., 0), ),
    ...               ((0, 0, 50, 0, 150, 0, 200, 0), ))
    >>> print(movie.code().split("# A stroke")[0].strip())
    \"\"\"
    A scene baked by DisCoPy: the parts of each frame, with their style and
    their points in hundredths of a unit, played at its frame rate.
    \"\"\"
    <BLANKLINE>
    import numpy as np
    from manim import *
    <BLANKLINE>
    BACKGROUND = '#FFFFFF'
    FRAME_RATE = 15
    >>> assert "discopy" not in movie.code().lower().replace(
    ...     "baked by discopy", "")
    >>> print(movie.to_manim().animation.run_time)  # doctest: +EXTRA
    0.06666666666666667
    """
    frame_rate: int
    frames: tuple
    styles: tuple
    shapes: tuple
    background_color: str = "#FFFFFF"
    name: str = "RewriteScene"

    def __str__(self):
        return self.code()

    def code(self) -> str:
        """ The module of manim that plays the movie. """
        lines = [
            '"""',
            "A scene baked by DisCoPy: the parts of each frame, with their "
            "style and",
            "their points in hundredths of a unit, played at its frame rate.",
            '"""', "", "import numpy as np", "from manim import *", "",
            f"BACKGROUND = {self.background_color!r}",
            f"FRAME_RATE = {self.frame_rate}", "",
            "# A stroke colour, opacity and width, a fill colour and opacity, "
            "a z-index.",
            "STYLES = [", *(f"    {style!r}," for style in self.styles), "]",
            "", "# The points of a path from its first, x then y, four per "
            "Bezier curve.", "SHAPES = ["]
        for shape in self.shapes:
            lines += ["    [", *wrap(list(map(str, shape)), 8), "    ],"]
        lines += [
            "]", "", "# The parts of each frame: a style, a shape, "
            "where it starts.", "FRAMES = ["]
        for frame in self.frames:
            lines += ["    [", *wrap([str(part) for part in frame], 8),
                      "    ],"]
        lines += ["]", ""]
        return "\n".join(lines) + f'''

def draw(frame):
    """ The mobject of a frame, a group of its parts. """
    parts = []
    for style, shape, x, y in frame:
        stroke, stroke_opacity, width, fill, fill_opacity, z_index = (
            STYLES[style])
        points = (np.array(SHAPES[shape]).reshape(-1, 2) + (x, y)) / {UNIT}
        part = VMobject(
            stroke_color=stroke, stroke_opacity=stroke_opacity,
            stroke_width=width, fill_color=fill, fill_opacity=fill_opacity)
        part.set_points(np.column_stack([points, np.zeros(len(points))]))
        parts.append(part.set_z_index(z_index))
    return VGroup(*parts)


def update(movie, alpha):
    """ Replace the parts of the movie by those of the frame at alpha. """
    frame = draw(FRAMES[round(alpha * (len(FRAMES) - 1))])
    for part in movie.family_members_with_points():
        part.clear_points()
    movie.submobjects = frame.submobjects


class {self.name}(Scene):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.camera.background_color = ManimColor(BACKGROUND)
        self.animation = UpdateFromAlphaFunc(
            draw(FRAMES[0]), update, rate_func=linear,
            run_time=(len(FRAMES) - 1) / FRAME_RATE)

    def construct(self):
        self.play(Succession(self.animation, Wait()))
'''

    def scene_class(self) -> type[manim.Scene]:
        """ The class of the scene the code of the movie defines. """
        scope: dict = {}
        exec(self.code(), scope)  # pylint: disable=exec-used
        return scope[self.name]

    def to_manim(self) -> manim.Scene:
        """ The scene of the movie, an instance of :meth:`scene_class`. """
        return self.scene_class()()

    def render(self, path: str) -> manim.Scene:
        """
        Render the scene of the movie to ``path``, see :func:`render`.

        Parameters:
            path : Where to render the scene.
        """
        return render(self.scene_class(), path)

    def check(self, path: str) -> bool:
        """
        Check the code of the movie against the control data at ``path``:
        write it there when missing, or when
        :data:`~discopy.config.OVERRIDE_DOCTEST_IMAGES` is ``True``, and
        raise an ``AssertionError`` with the diff otherwise when it differs.

        Parameters:
            path : The file of the code, e.g. ``yanking.py``.

        Returns:
            Whether the code was written.

        Example
        -------
        >>> from tempfile import TemporaryDirectory
        >>> movie = Movie(15, (((0, 0, 0, 0), ), ), (), ((0, 0), ))
        >>> with TemporaryDirectory() as directory:
        ...     path = os.path.join(directory, "still.py")
        ...     assert movie.check(path) and not movie.check(path)
        ...     Movie(15, (((0, 0, 1, 0), ), ), (), ((0, 0), )).check(path)
        Traceback (most recent call last):
        ...
        AssertionError: ...still.py is not the code of the movie:
        ...
        -        (0, 0, 0, 0),
        +        (0, 0, 1, 0),
        ...
        """
        code = self.code()
        if os.path.exists(path) and not discopy_config.OVERRIDE_DOCTEST_IMAGES:
            control = Path(path).read_text(encoding="utf-8")
            if control == code:
                return False
            diff = "".join(difflib.unified_diff(
                control.splitlines(True), code.splitlines(True),
                str(path), "movie"))
            raise AssertionError(
                f"{path} is not the code of the movie:\n{diff}\n"
                "Delete it, or set discopy.config.OVERRIDE_DOCTEST_IMAGES "
                "= True, to write it and render what it controls again.")
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        Path(path).write_text(code, encoding="utf-8")
        return True

    def doctest(self, path: str) -> manim.Scene:
        """
        The scene of the movie, rendered to the gif at ``path`` under
        :data:`QUALITY`, at the frame rate of the movie, only when the gif
        is missing or :meth:`check` writes
        its code, beside it with the extension ``.py``: the code of the movie
        is the control data of the gif, as an SVG is that of a drawing.

        Parameters:
            path : The gif, e.g. ``docs/_static/traced/yanking.gif``.
        """
        # pylint: disable-next=import-outside-toplevel  # it needs manim
        from manim import tempconfig
        written = self.check(os.path.splitext(path)[0] + ".py")
        if written or not os.path.exists(path):
            with tempconfig(QUALITY | {
                    "frame_rate": self.frame_rate, "verbosity": "WARNING",
                    "progress_bar": "none"}):
                return self.render(path)
        return self.to_manim()
