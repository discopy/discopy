"""
The doc check of :func:`discopy.lean.to_lean`: every doctest of ``discopy/``
that prints ``to_lean()`` with no context expects a whole Lean file, which
the doctest itself checks against what ``to_lean`` returns, and which this
test checks with Lean, so that the docs, the Python and ``DisCoLean/ABC.lean``
cannot drift apart. A rewrite compiles to a term of
``DisCoLean/Monoidal/Rewrite.lean``, any other object to one over
``DisCoLean/ABC.lean``.

It is skipped when ``DisCoLean`` is not built: run ``lake build`` in
``discolean/``.
"""

import doctest
import importlib
import pathlib
import pkgutil
import subprocess

import pytest

import discopy

ROOT = pathlib.Path(__file__).parent
OLEAN = ROOT / ".lake" / "build" / "lib" / "lean" / "DisCoLean" / "Monoidal"\
    / "Rewrite.olean"


def examples() -> list[tuple[str, str]]:
    """ The name and the expected Lean file of each doctest that prints
    ``to_lean`` with no context. """
    result, finder = [], doctest.DocTestFinder()
    for info in pkgutil.walk_packages(discopy.__path__, "discopy."):
        try:
            module = importlib.import_module(info.name)
        except ImportError:
            continue
        for test in finder.find(module):
            for i, example in enumerate(test.examples):
                if "to_lean(" in example.source\
                        and example.want.startswith("import DisCoLean"):
                    want = example.want.replace("<BLANKLINE>", "")
                    result.append((f"{test.name}[{i}]", want))
    return sorted(set(result))


def exports():
    """ Check whole files for the examples documented with a context. """
    from discopy import cat
    from discopy.monoidal import Box, Rewrite, Ty
    from discopy.rewrite import Step

    X = Ty("structure")
    f, g = Box("f", X, X), Box("g", X, X)
    s = Step("s", f, g)
    a = cat.Box("a", cat.Ob("X"), cat.Ob("Y"))
    values = [("law", cat.Arrow.unitality), ("type", X), ("box", f),
              ("step", s), ("identity", Rewrite.id(f)),
              ("dagger", s >> s.dagger()), ("sum", a + a),
              ("zero", cat.Arrow.zero(a.dom, a.cod)),
              ("tensor of sums", (f + g) @ f)]
    from discopy import group, lean, rig
    return [(name, value.to_lean()) for name, value in values] + [
        ("rig", lean.to_lean(rig.Natural)),
        ("group", lean.to_lean(group.Cyclic)),
        ("ring law", rig.Integer.negation.to_lean())]


EXAMPLES = examples()
FILES = EXAMPLES + exports()


def test_some_examples():
    assert EXAMPLES


@pytest.mark.parametrize("name, file", FILES, ids=[n for n, _ in FILES])
def test_lean_checks(name, file, tmp_path):
    if not OLEAN.exists():
        pytest.skip(f"{OLEAN} is not built: run `lake build` in discolean/")
    path = tmp_path / "Example.lean"
    path.write_text(file)
    result = subprocess.run(
        ["lake", "env", "lean", str(path)], cwd=ROOT,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=False)
    assert result.returncode == 0, f"{name}:\n{file}\n{result.stdout}"
