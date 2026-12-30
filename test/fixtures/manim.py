"""
The helper of the tests of manim scenes, see :mod:`discopy.manim`.

A test checks the movie of a rewrite, its scene baked into pure manim code,
with :func:`assert_movie` against ``test/fixtures/manim/<name>.py``, written
when missing and rewritten when ``discopy.config.OVERRIDE_DOCTEST_IMAGES``
is ``True``: every frame is in the code, so a change to what DisCoPy draws
at any time of a move changes it.
"""

from pathlib import Path

CONTROL = Path(__file__).parent / "manim"
""" The control data of the movies the tests check. """


def assert_movie(rewrite, name: str, **params):
    """
    Check the movie of a rewrite, see
    :meth:`~discopy.rewrite.Rewrite.to_movie`, against its code at
    ``test/fixtures/manim/<name>.py``, see :meth:`~discopy.manim.Movie.check`.

    Parameters:
        rewrite : The rewrite, e.g. a step.
        name : The name of the control data.
        params : Passed to :meth:`~discopy.rewrite.Rewrite.to_movie`.
    """
    return rewrite.to_movie(**params).check(str(CONTROL / f"{name}.py"))
