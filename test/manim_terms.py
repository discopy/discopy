import sys

import pytest

from discopy.monoidal import Box, Interchanging, Ty


def test_movie_is_pure_manim_and_plays_its_scene(tmp_path):
    """ The code of a movie imports no DisCoPy, and the scene it defines,
    run in a process that never imports DisCoPy, bakes back to the movie:
    it plays the frames of the live scene, through a laxator and a layer. """
    pytest.importorskip("manim")
    import subprocess
    X = Ty("X")
    e, s = Box("e", X, Ty()), Box("s", Ty(), X @ X @ X)
    m = Box("m", X @ X, X)
    movie = Interchanging(e, s, left=True).whisker(left=m).to_movie(run_time=1)
    code = movie.code()
    assert "import discopy" not in code and "from discopy" not in code
    (tmp_path / "movie.py").write_text(code)
    check = ("import movie, sys; scene = movie.RewriteScene(); "
             "assert 'discopy' not in sys.modules; "
             "print(len(movie.FRAMES), scene.animation.run_time)")
    out = subprocess.run([sys.executable, "-c", check], cwd=tmp_path,
                         capture_output=True, text=True, check=True).stdout
    run_time = (len(movie.frames) - 1) / movie.frame_rate
    assert out.split() == [str(len(movie.frames)), str(run_time)]
    from discopy.manim import bake
    assert bake(movie.to_manim()) == movie
