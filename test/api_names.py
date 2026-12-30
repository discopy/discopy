"""
The API docs show short names, and a longer one only where two short names
would read the same: an autosummary entry is the name of its object in the
current module, a page is titled with ``name``, the last part of its name,
except a module's, titled with its path after ``discopy``, e.g.
``feedback.closed``, which the sidebar shows by its last part, and a
reference to a module or an object keeps its last part, or names as much of
its path as tells it apart from another reference of its paragraph,
as the bases of a class do, e.g. those of ``ribbon.Diagram`` read
``pivotal.Diagram, balanced.Diagram``. ``objname`` is the full name of a
module its package does not import, and Sphinx's default template titles a
page with ``fullname``, so a list that generates pages names its template.
"""

import importlib.util
import re
import subprocess
import sys
from pathlib import Path

import pytest

from discopy import cat, ribbon, symmetric

ROOT = Path(__file__).parent.parent
SOURCES = sorted([
    *(ROOT / "docs" / "api").glob("*.rst"),
    *(ROOT / "docs" / "_templates").glob("*.rst"),
    ROOT / "docs" / "index.rst",
    *(ROOT / "discopy").rglob("*.py")])

TITLES = {"module.rst":
          '{{ fullname | replace("discopy.", "", 1) | escape | underline}}'}

AUTOSUMMARY = re.compile(r"^( *)\.\. autosummary::\n((?:\1 +.*\n|\n)*)", re.M)
REFERENCE = re.compile(
    r":(mod|class|meth|func|obj|attr|exc):"
    r"`(?:([^`<]+?)\s*<([\w.]+)>|([~!.]?)([\w.]+))`")


def entries(text):
    """ The entries of every autosummary list in a text. """
    for match in AUTOSUMMARY.finditer(text):
        for line in match.group(2).splitlines():
            line = line.strip()
            if line and not line.startswith(":"):
                yield line


def collisions(text):
    """ The texts that two references of one paragraph read the same. """
    for paragraph in re.split(r"\n\s*\n", text):
        targets = {}
        for role, title, titled, tilde, target in REFERENCE.findall(paragraph):
            shown = title or (
                target.rsplit(".", 1)[-1] if tilde == "~" else target)
            if not title and role in ("meth", "func"):
                shown = shown.removesuffix("()") + "()"
            targets.setdefault(shown, set()).add(titled or target)
        yield from (shown for shown, found in targets.items()
                    if len(found) > 1)


@pytest.mark.parametrize(
    "path", SOURCES, ids=lambda path: str(path.relative_to(ROOT)))
def test_short_names(path):
    text = path.read_text(encoding="utf-8")
    assert [name for name in entries(text) if "." in name] == []
    assert [block.group(0) for block in AUTOSUMMARY.finditer(text)
            if ":toctree:" in block.group(2)
            and ":template:" not in block.group(2)] == []
    assert [match.group(0) for match in REFERENCE.finditer(text)
            if (match.group(5) or match.group(2) or "").startswith(
                "discopy.") and match.group(4) != "~"] == []
    assert list(collisions(text)) == []
    if path.parent.name == "_templates":
        assert text.startswith(TITLES.get(
            path.name, "{{ name | escape | underline}}"))


def bases(cls):
    """ The bases of a class as the docs extension shows them. """
    spec = importlib.util.spec_from_file_location(
        "bases", ROOT / "docs" / "_ext" / "bases.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    result = list(cls.__dict__.get("__orig_bases__", cls.__bases__))
    module.process_bases(None, cls.__name__, cls, {}, result)
    return result


def test_bases():
    assert bases(ribbon.Diagram)[:2] == [
        ":class:`pivotal.Diagram <discopy.pivotal.Diagram>`",
        ":class:`balanced.Diagram <discopy.feedback.closed.balanced.Diagram>`"]
    assert bases(symmetric.Box)[0] == (
        ":class:`balanced.Box <discopy.balanced.Box>`")
    assert bases(symmetric.Box)[1] is symmetric.Diagram
    assert bases(cat.Box) == list(cat.Box.__bases__)


def test_member_links(tmp_path):
    pytest.importorskip("sphinx")
    docs = ROOT / "docs"
    (tmp_path / "cycle.py").write_text("""
class First: pass
class Second: pass
First.Second, Second.First = Second, First
class Loop: pass
Loop.Loop = Loop

class Root:
    First: type = First
    Loop: type = Loop

class Middle(Root):
    class Inner: pass

class Leaf(Middle):
    # As when autodoc copies annotations from the bases.
    First: type
    Loop: type
""")
    (tmp_path / "conf.py").write_text(f"""
import sys
sys.path.insert(0, {str(tmp_path)!r})
sys.path.insert(0, {str(docs / '_ext')!r})
extensions = ["sphinx.ext.autosummary", "sphinx.ext.napoleon", "members"]
templates_path = [{str(docs / '_templates')!r}]
autodoc_inherit_docstrings = False
""")
    (tmp_path / "index.rst").write_text("""
.. autoclass:: cycle.Leaf
    :members:
    :undoc-members:
    :inherited-members: Root

.. autosummary::
    :template: class.rst
    :toctree: api

    discopy.abc.MonoidalCategory
    discopy.cat.FreeCategory
    discopy.cat.Arrow
    discopy.monoidal.Diagram
    discopy.symmetric.Diagram
    discopy.feedback.closed.monoidal.Diagram
    discopy.traced.closed.monoidal.Diagram
    discopy.feedback.biproduct.Ty
    discopy.traced.copydiscard.Ty
    discopy.traced.comarkov.Ty
    discopy.traced.biproduct.Ty

.. autosummary::
    :template: trace_term.rst
    :toctree: api

    discopy.traced.monoidal.TraceTerm
""")
    out = tmp_path / "html"
    subprocess.run([sys.executable, "-m", "sphinx", "-q", tmp_path, out],
                   check=True)
    index = (out / "index.html").read_text()
    assert 'id="cycle.Leaf.Inner"' in index
    assert 'id="cycle.Leaf.First"' not in index
    assert 'id="cycle.Leaf.Loop"' not in index
    row = next(row for row in index.split("</tr>")
               if "discopy.traced.biproduct.Ty.html" in row)
    assert "sequence of composable wires" in row
    bases = "feedback.biproduct", "traced.copydiscard", "traced.comarkov"
    for base in bases:
        assert f'href="api/discopy.{base}.Ty.html#discopy.{base}.Ty"' in row
        assert f">{base}.Ty<" in row

    api = out / "api"
    page = (api / "discopy.traced.closed.monoidal.Diagram.html").read_text()
    for owner, member in [("cat.FreeCategory", "id"), ("cat.Arrow", "ar"),
                          ("monoidal.Diagram", "boxes"),
                          ("feedback.closed.monoidal.Diagram", "to_drawing")]:
        target = f"discopy.{owner}.{member}"
        assert page.count(f'href="discopy.{owner}.html#{target}"') == 1
        assert f'id="{target}"' in (api / f"discopy.{owner}.html").read_text()
    assert 'id="discopy.traced.closed.monoidal.Diagram.ar"' not in page
    page = (api / "discopy.monoidal.Diagram.html").read_text()
    axioms = page.partition('rubric">Axioms<')[2]
    own, _, rest = axioms.partition('<details class="inherited">')
    inherited = rest.partition("</details>")[0]
    assert 'title="discopy.monoidal.Diagram.interchanging"' in own
    assert "discopy.abc." not in own
    assert 'title="discopy.monoidal.Diagram' not in inherited
    base, law = (
        inherited.index(f'title="discopy.abc.MonoidalCategory{name}"')
        for name in ("", ".tensor_unitality"))
    assert base < law
    page = (api / "discopy.symmetric.Diagram.html").read_text()
    restored = "discopy.abc.MonoidalCategory.interchanging"
    axioms = page.partition('rubric">Axioms<')[2]
    own, _, rest = axioms.partition('<details class="inherited">')
    assert f'title="{restored}"' not in own
    assert f'title="{restored}"' in rest.partition("</details>")[0]
    assert 'id="discopy.symmetric.Diagram.interchanging"' not in page
    trace = (api / "discopy.traced.monoidal.TraceTerm.html").read_text()
    binder = "discopy.traced.monoidal.TraceTerm.binder"
    assert trace.count(f'href="#{binder}" title="{binder}"') == 1
    assert f'id="{binder}"' in trace
