"""Check the GitHub button rendered by the book theme."""
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]


@pytest.mark.slow
def test_source_button(tmp_path, monkeypatch):
    pytest.importorskip("sphinx_book_theme")
    from bs4 import BeautifulSoup

    monkeypatch.setenv("READTHEDOCS_GIT_CLONE_URL", "git@github.com:a/b.git")
    monkeypatch.setenv("READTHEDOCS_GIT_COMMIT_HASH", "abc1234")
    (tmp_path / "conf.py").write_text(f"""
import sys
sys.path.insert(0, {str(ROOT / 'docs' / '_ext')!r})
extensions = ["sphinx.ext.viewcode", "source_links"]
html_theme = "sphinx_book_theme"
source_suffix = {{".rst": "restructuredtext", ".ipynb": "restructuredtext"}}
""")
    for name in ["index.rst", "_api/discopy.cat.category.rst",
                 "_api/discopy.quantum.rst",
                 "notebooks/photonic/bose_hubbard.ipynb"]:
        page = tmp_path / name
        page.parent.mkdir(parents=True, exist_ok=True)
        page.write_text(":orphan:\n\nTitle\n=====\n")
    (tmp_path / "_api/discopy.cat.Arrow.rst").write_text(
        ":orphan:\n\nArrow\n=====\n\n.. currentmodule:: discopy.cat\n\n"
        ".. py:class:: Arrow\n")
    out = tmp_path / "html"
    subprocess.run([sys.executable, "-m", "sphinx", "-q", tmp_path, out],
                   check=True)

    def links(page):
        html = BeautifulSoup((out / f"{page}.html").read_text(), "html.parser")
        buttons = html.select("a.btn-source-repository-button")
        return [a["href"] for a in buttons]

    base = "https://github.com/a/b/blob/abc1234/"
    assert links("index") == [base + "docs/index.rst"]
    assert links("_api/discopy.quantum") == [
        base + "discopy/quantum/__init__.py"]
    category, = links("_api/discopy.cat.category")
    path, line = category.split("#L")
    assert path == base + "discopy/utils.py"
    lines = (ROOT / "discopy/utils.py").read_text().splitlines()
    assert lines[int(line) - 1].startswith("def category(")
    assert links("notebooks/photonic/bose_hubbard") == [
        base + "docs/notebooks/photonic/bose_hubbard.md"]
    link, = links("_api/discopy.cat.Arrow")
    path, line = link.split("#L")
    assert path == base + "discopy/cat.py"
    lines = (ROOT / "discopy/cat.py").read_text().splitlines()
    assert lines[int(line) - 1] == "@category"
    assert lines[int(line)].startswith("class Arrow(")
    assert links("genindex") == links("search") == []
    assert links("_modules/discopy/cat") == []
