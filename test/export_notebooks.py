"""Check that docs/export_notebooks.py runs the notebooks it is asked for,
on the discopy of its own tree."""

import json
import tarfile
from pathlib import Path

import pytest

from docs import export_notebooks
from fixtures.pyproject import EXTRAS, installs

ROOT = Path(__file__).resolve().parents[1]

PROBE = """\
```python {{.marimo}}
import discopy
assert discopy.__file__.startswith({root!r}), discopy.__file__
```
"""


def test_notebook_imports_the_discopy_of_its_tree(tmp_path, monkeypatch):
    monkeypatch.delenv("PYTHONPATH", raising=False)
    notebook = tmp_path / "probe.md"
    notebook.write_text(PROBE.format(root=str(ROOT / "discopy")))

    export_notebooks.export(notebook, check=True)


LAYOUT = """\
---
title: A Layout
---

```python {.marimo}
import marimo as mo
from discopy.monoidal import Box
```

## Two boxes

```python {.marimo}
mo.vstack([Box("f", "x", "y"), Box("g", "y", "z"), [1, 2]])
```
"""


def test_a_page_is_the_notebook_with_its_outputs(tmp_path, monkeypatch):
    """The page has the notebook's title, its prose as markdown cells, and
    its outputs as images and text, even those marimo wraps in a layout."""
    notebook = tmp_path / "layout.md"
    notebook.write_text(LAYOUT)
    monkeypatch.setattr(export_notebooks, "NOTEBOOKS", tmp_path)
    monkeypatch.setattr(export_notebooks, "RENDERED_DIR", tmp_path / "out")

    export_notebooks.export(notebook, check=False)

    cells = json.loads((tmp_path / "out" / "layout.ipynb").read_text())[
        "cells"]
    assert [(cell["cell_type"], "".join(cell["source"])) for cell in cells[
        :3:2]] == [("markdown", "# A Layout"), ("markdown", "## Two boxes")]
    html = "".join(cells[3]["outputs"][0]["data"]["text/html"])
    assert "<marimo-" not in html
    assert html.count('<img src="data:image/svg+xml;base64,') == 2
    assert "<pre>[1, 2]</pre>" in html


SPAWN = """\
# A process pool — as cotengra's optimizer starts

```python {.marimo}
import marimo as mo
import multiprocessing
from concurrent.futures import ProcessPoolExecutor

with ProcessPoolExecutor(
        1, mp_context=multiprocessing.get_context("spawn")) as pool:
    assert list(pool.map(abs, [-1])) == [1]
```
"""


@pytest.mark.slow
def test_a_spawned_worker_can_import_the_notebook(tmp_path):
    """A spawned worker re-imports the notebook as its main module, which
    must be Python and not Markdown (#251)."""
    notebook = tmp_path / "spawn.md"
    notebook.write_text(SPAWN)

    export_notebooks.export(notebook, check=True)


def test_every_name_must_match_a_notebook(monkeypatch, capsys):
    monkeypatch.setattr(export_notebooks, "render", lambda *_, **__: True)
    monkeypatch.setattr("sys.argv", [
        "export_notebooks.py", "--check", "examples", "fixpoint"])

    assert export_notebooks.main() == 1
    assert "fixpoint" in capsys.readouterr().err


def setup_notebook_sources(tmp_path, monkeypatch):
    root = tmp_path / "notebooks"
    monkeypatch.setattr(export_notebooks, "NOTEBOOKS", root)
    for name in ["diagrams", "qnlp", "photonic/fixpoints",
                 "photonic/readme_example"]:
        source = root / f"{name}.md"
        source.parent.mkdir(parents=True, exist_ok=True)
        source.touch()


@pytest.mark.parametrize("names, runs", [
    ([], False), (["readme_example"], True)])
def test_an_unexecuted_notebook_runs_only_when_named(
        tmp_path, monkeypatch, names, runs):
    setup_notebook_sources(tmp_path, monkeypatch)
    rendered = []
    monkeypatch.setattr(export_notebooks, "render", lambda notebook, **_: (
        rendered.append(export_notebooks.name_of(notebook)) or True))
    monkeypatch.setattr("sys.argv", ["export_notebooks.py", "--check", *names])

    assert export_notebooks.main() == 0
    assert ("photonic/readme_example" in rendered) is runs


def test_the_docs_build_does_not_run_an_unexecuted_notebook(
        tmp_path, monkeypatch):
    setup_notebook_sources(tmp_path, monkeypatch)
    pages, exported = {}, set()
    monkeypatch.delenv(export_notebooks.SKIP, raising=False)
    monkeypatch.setattr(export_notebooks, "export", lambda nb, **_: (
        exported.add(export_notebooks.name_of(nb))))
    monkeypatch.setattr(export_notebooks, "write_page", lambda nb, **kw: (
        pages.setdefault(export_notebooks.name_of(nb), kw)))

    export_notebooks.generate()

    assert pages["photonic/readme_example"] == {"rendered": False}
    assert pages["photonic/fixpoints"] == {"rendered": True}
    assert "photonic/readme_example" not in exported
    assert "photonic/fixpoints" in exported


def test_the_docs_extra_installs_what_the_photonic_notebooks_need():
    """The docs build installs the photonic extra and joblib, so that it shows
    the notebooks of ``photonic/`` with their outputs."""
    assert installs(EXTRAS, "photonic") | {"joblib"} <= installs(EXTRAS, "docs")


@pytest.mark.parametrize("ok, code, verdict", [
    (False, 0, "known failure"),
    (True, 1, "unexpectedly passed"),
])
def test_check_requires_a_known_broken_notebook_to_fail(
        monkeypatch, capsys, ok, code, verdict):
    issue = export_notebooks.ISSUES + "435"
    monkeypatch.setattr(export_notebooks, "KNOWN_BROKEN", {"examples": issue})
    monkeypatch.setattr(export_notebooks, "render", lambda *_, **__: ok)
    monkeypatch.setattr("sys.argv", [
        "export_notebooks.py", "--check", "examples"])

    assert export_notebooks.main() == code
    err = capsys.readouterr().err
    assert f"examples: {verdict}, see {issue}" in err
    assert "failed to execute" not in err


@pytest.mark.parametrize("ok, code", [(True, 0), (False, 1)])
def test_render_without_check_ignores_known_broken(
        monkeypatch, capsys, ok, code):
    issue = export_notebooks.ISSUES + "435"
    monkeypatch.setattr(export_notebooks, "KNOWN_BROKEN", {"examples": issue})
    monkeypatch.setattr(export_notebooks, "render", lambda *_, **__: ok)
    monkeypatch.setattr("sys.argv", ["export_notebooks.py", "examples"])

    assert export_notebooks.main() == code
    err = capsys.readouterr().err
    assert issue not in err
    assert ("failed to execute: examples" in err) is (not ok)


def test_generate_ignores_known_broken(monkeypatch):
    pages = {}
    issue = export_notebooks.ISSUES + "435"
    monkeypatch.delenv(export_notebooks.SKIP, raising=False)
    monkeypatch.setattr(export_notebooks, "KNOWN_BROKEN", {"examples": issue})
    monkeypatch.setattr(export_notebooks, "export", lambda *_, **__: None)
    monkeypatch.setattr(export_notebooks, "write_page", lambda nb, **kw: (
        pages.setdefault(export_notebooks.name_of(nb), kw)))

    export_notebooks.generate()

    assert pages["examples"] == {"rendered": True}


@pytest.mark.parametrize("published", [True, False])
def test_a_build_that_runs_none_shows_what_main_rendered(
        tmp_path, monkeypatch, published):
    """Read the Docs runs no notebook: it shows the outputs the workflow
    pushed to the rendered-notebooks branch, and none for a notebook the
    branch lacks, for an unexecuted one, or for all when it is not there."""
    setup_notebook_sources(tmp_path, monkeypatch)
    branch = tmp_path / "discopy-next-rendered-notebooks"
    for name in ["diagrams", "photonic/fixpoints", "photonic/readme_example"]:
        (branch / f"{name}.ipynb").parent.mkdir(parents=True, exist_ok=True)
        (branch / f"{name}.ipynb").write_text(name)
    (branch / "COMMIT").write_text("0123456789abcdef\n")
    tarball = tmp_path / "rendered-notebooks.tar.gz"
    with tarfile.open(tarball, "w:gz") as archive:
        archive.add(branch, branch.name)
    pages = {}
    monkeypatch.setenv(export_notebooks.SKIP, "1")
    monkeypatch.setenv(export_notebooks.RENDERED, (
        tarball if published else tmp_path / "missing.tar.gz").as_uri())
    monkeypatch.setattr(export_notebooks, "RENDERED_DIR", tmp_path / "out")
    monkeypatch.setattr(export_notebooks, "export", pytest.fail)
    monkeypatch.setattr(export_notebooks, "write_page", lambda nb, **kw: (
        pages.setdefault(export_notebooks.name_of(nb), kw)))

    export_notebooks.generate()

    assert pages["diagrams"] == pages["photonic/fixpoints"]\
        == {"rendered": published}
    assert pages["qnlp"] == pages["photonic/readme_example"]\
        == {"rendered": False}
    assert (tmp_path / "out" / "photonic" / "fixpoints.ipynb").exists()\
        is published
