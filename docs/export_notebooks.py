#!/usr/bin/env python
"""Render the marimo notebooks in ``docs/notebooks`` as pages of the docs.

For every ``docs/notebooks/*.md`` marimo notebook, and those of
:mod:`discopy.photonic` in ``docs/notebooks/photonic``, this module writes the page
``docs/notebooks/<name>.ipynb``, a Jupyter notebook exported by ``marimo
export ipynb`` that myst-nb renders in the Sphinx theme like any other page:
its markdown cells as prose and its code cells as highlighted code, each with
its outputs below it, where ``<name>`` is the path of the notebook in
``docs/notebooks`` without its suffix, e.g. ``qnlp`` or ``photonic/bose_hubbard``.

The page is the notebook as it ran, its outputs included, which is also kept
in ``docs/_static/notebooks/<name>.ipynb``. Both are generated (they are *not*
committed): ``conf.py`` calls :func:`generate` from a ``builder-inited`` hook,
so ``sphinx-build`` runs the notebooks as part of a normal docs build. A
notebook that the build does not run, or that fails, gets a page with its
cells and no outputs. A build that runs none, as Read the Docs', shows instead
the outputs that the ``build`` workflow computed on ``main`` and pushed to the
:data:`BRANCH` branch, when it can download its tarball from
:data:`RENDERED`.

It can also be run as a script::

    python docs/export_notebooks.py            # render every notebook
    python docs/export_notebooks.py qnlp        # render a single notebook
    python docs/export_notebooks.py --check     # only check they execute
    python docs/export_notebooks.py --check --jobs 4  # four at a time

``--check`` fails when a notebook outside :data:`KNOWN_BROKEN` fails to
execute, or when one in :data:`KNOWN_BROKEN` executes. The notebooks of
:data:`UNEXECUTED` never run unless named.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from html import escape, unescape
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from urllib.request import urlopen

DOCS = Path(__file__).resolve().parent
NOTEBOOKS = DOCS / "notebooks"
RENDERED_DIR = DOCS / "_static" / "notebooks"
SUBDIRECTORIES = ("photonic", )
REPOSITORY = os.environ.get(
    "READTHEDOCS_GIT_CLONE_URL",
    "https://github.com/discopy/discopy").removesuffix(".git")
ISSUES = "https://github.com/rel-int/discopy-next/issues/"
# The environment variable that makes :func:`generate` run no notebook.
SKIP = "DISCOPY_SKIP_NOTEBOOKS"
# The branch the ``build`` workflow pushes the notebooks it rendered on
# ``main`` to, as in :data:`RENDERED_DIR`, with a ``COMMIT`` file.
BRANCH = "rendered-notebooks"
# The environment variable holding the URL of a tarball of :data:`BRANCH`,
# whose notebooks :func:`generate` shows when it runs none, as ``conf.py``
# sets on Read the Docs.
RENDERED = "DISCOPY_RENDERED_NOTEBOOKS"

# Notebooks that fail to execute on a bug an open issue tracks: ``--check``
# expects them to fail and fails if one passes, so a stale entry cannot stay;
# ``generate`` already shows any notebook that fails without its outputs.
KNOWN_BROKEN: dict[str, str] = {}

# Notebooks that neither the docs build nor ``--check`` runs, unless named on
# the command line: their page has no outputs. The old Optyx README takes
# some four minutes and what it shows the other photonic notebooks show too.
UNEXECUTED = {"photonic/readme_example"}

# How marimo wraps each output of a layout, e.g. ``mo.vstack``, in the HTML
# it exports: a custom element that only marimo's own frontend renders.
MIME_RENDERER = re.compile(
    "<marimo-mime-renderer data-mime='([^']*)' data-data='([^']*)'>"
    "</marimo-mime-renderer>")
# How it wraps a collection in a layout, as JSON that :func:`text_of` reads.
JSON_OUTPUT = re.compile(
    "<marimo-json-output data-json-data='([^']*)'[^>]*></marimo-json-output>")


def notebooks() -> list[Path]:
    """Every notebook, those of :data:`SUBDIRECTORIES` after the others."""
    return sorted(NOTEBOOKS.glob("*.md")) + [
        notebook for directory in SUBDIRECTORIES
        for notebook in sorted((NOTEBOOKS / directory).glob("*.md"))]


def name_of(notebook: Path) -> str:
    """The path of ``notebook`` in ``docs/notebooks``, without its suffix."""
    return notebook.relative_to(NOTEBOOKS).with_suffix("").as_posix()


def title_of(notebook: Path) -> str:
    """The first level-one heading of ``notebook``, outside of code cells.

    Falls back to the ``title:`` field of the YAML front-matter, which marimo
    derives from the name of the file, and then to the name of the file.
    """
    lines = notebook.read_text().splitlines()
    closing = [i for i, line in enumerate(lines) if i and line == "---"]
    end = closing[0] + 1 if lines[:1] == ["---"] and closing else 0
    front, body, fenced = lines[1:end - 1] if end else [], lines[end:], False
    for line in body:
        fenced ^= line.startswith("```")
        if not fenced and line.startswith("# "):
            return line[2:].strip()
    for line in front:
        if line.startswith("title:"):
            return line.split(":", 1)[1].strip()
    return notebook.stem


def to_ipynb(notebook: Path, output: Path, *, run: bool = False) -> None:
    """Export ``notebook`` to the Jupyter notebook ``output``, its cells in
    the order of the file, with their outputs when ``run``, and make it a
    page with :func:`tidy`.

    A notebook runs from its Python form, written by ``marimo convert``,
    since marimo makes the file it runs the ``__main__`` module, which a
    process spawned by :mod:`multiprocessing`, e.g. by cotengra's optimizer,
    imports again: as Markdown it is a syntax error (#251).
    """
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as scratch:
        source = Path(scratch) / f"{notebook.stem}.py" if run else notebook
        path = os.pathsep.join(filter(None, (
            str(DOCS.parent), os.environ.get("PYTHONPATH"))))
        marimo = partial(
            subprocess.run, cwd=notebook.parent,
            env=os.environ | {"PYTHONPATH": path}, check=True)
        if run:
            marimo([sys.executable, "-m", "marimo", "convert", notebook.name,
                    "-o", str(source)], stdout=subprocess.DEVNULL)
        marimo([sys.executable, "-m", "marimo", "export", "ipynb",
                str(source), "--sort", "top-down",
                *(["--include-outputs"] if run else []),
                "-o", str(output), "-f"])
    tidy(output, title_of(notebook))


def tidy(output: Path, title: str) -> None:
    """Put the level-one heading of the exported notebook ``output`` first,
    which Sphinx takes for the title of its page, ``title`` when it has none,
    e.g. before the cell that imports marimo, and turn
    each output that only marimo's frontend renders into one that myst-nb
    does: a ``<marimo-mime-renderer>`` into what it shows, the JSON of a
    collection, alone or in a layout, into its text.

    A notebook links to the other pages by their ``.html`` path, relative to
    its own page, which MyST keeps as they are only with
    ``all_links_external``, rather than look them up as references.
    """
    data = json.loads(output.read_text())
    data["metadata"]["myst"] = {"all_links_external": True}
    headings = [i for i, cell in enumerate(data["cells"])
                if cell["cell_type"] == "markdown"
                and "".join(cell["source"]).startswith("# ")]
    data["cells"].insert(0, data["cells"].pop(headings[0]) if headings else {
        "cell_type": "markdown", "id": "title", "metadata": {},
        "source": f"# {title}"})
    for cell in data["cells"]:
        for out in cell.get("outputs", []):
            if "application/json" in out.get("data", {}):
                value = out["data"].pop("application/json")
                out["data"]["text/plain"] = text_of(
                    json.loads(value) if isinstance(value, str) else value)
            if "text/html" in out.get("data", {}):
                html = MIME_RENDERER.sub(lambda match: html_of(*(
                    json.loads(unescape(group)) for group in match.groups())),
                    "".join(out["data"]["text/html"]))
                out["data"]["text/html"] = JSON_OUTPUT.sub(
                    lambda match: "<pre>{}</pre>".format(escape(text_of(
                        json.loads(unescape(match[1]))))), html)
    output.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n")


def html_of(mime: str, data) -> str:
    """The HTML of the output ``data`` of type ``mime`` as marimo wraps it,
    a mime bundle or a single type, with an image as an ``<img>`` that
    follows the theme of the docs, as myst-nb's do."""
    bundle = data if mime == "application/vnd.marimo+mimebundle"\
        else {mime: data}
    if "image/svg+xml" in bundle:
        svg = base64.b64encode(bundle["image/svg+xml"].encode()).decode()
        return f'<img src="data:image/svg+xml;base64,{svg}">'
    if "image/png" in bundle:
        return f'<img src="{escape(bundle["image/png"])}">'
    if "text/html" in bundle:
        return bundle["text/html"]
    text = bundle.get("text/plain", next(iter(bundle.values()), ""))
    return f"<pre>{escape(str(text))}</pre>"


def text_of(value) -> str:
    """The text of a collection as marimo outputs it in JSON, each item it
    could not encode as ``"text/plain:<text>"``, e.g. a complex number."""
    if isinstance(value, dict):
        return "{" + ", ".join(
            f"{key}: {text_of(item)}" for key, item in value.items()) + "}"
    if isinstance(value, list):
        return "[" + ", ".join(map(text_of, value)) + "]"
    if isinstance(value, str) and re.match(r"text/plain(\+\w+)?:", value):
        return value.split(":", 1)[1]
    return repr(value)


def export(notebook: Path, *, check: bool) -> None:
    """Run ``notebook`` and export it with its outputs to
    :data:`RENDERED_DIR`, or nowhere when ``check``."""
    with TemporaryDirectory() as scratch:
        output = Path(scratch) / "notebook.ipynb" if check\
            else RENDERED_DIR / f"{name_of(notebook)}.ipynb"
        to_ipynb(notebook, output, run=True)


def download(url: str) -> set[str]:
    """Extract the notebooks of the tarball of :data:`BRANCH` at ``url`` in
    :data:`RENDERED_DIR`, returning their names.

    Its files sit in one top-level directory, as in a GitHub archive.
    """
    names = set()
    with urlopen(url, timeout=60) as response, tarfile.open(
            fileobj=response, mode="r|gz") as archive:
        for member in archive:
            path = PurePosixPath(*PurePosixPath(member.name).parts[1:])
            if not member.isfile() or ".." in path.parts\
                    or path.suffix != ".ipynb":
                continue
            (RENDERED_DIR / path).parent.mkdir(parents=True, exist_ok=True)
            (RENDERED_DIR / path).write_bytes(
                archive.extractfile(member).read())
            names.add(path.with_suffix("").as_posix())
    return names


def write_page(notebook: Path, *, rendered: bool) -> None:
    """Write the page of ``notebook``: its rendering in :data:`RENDERED_DIR`
    when ``rendered``, else its cells without outputs."""
    name = name_of(notebook)
    page = NOTEBOOKS / f"{name}.ipynb"
    if rendered:
        shutil.copyfile(RENDERED_DIR / f"{name}.ipynb", page)
    else:
        to_ipynb(notebook, page)


def generate(*, strict: bool = False) -> None:
    """Run every notebook and write its page (used by ``conf.py``).

    When ``strict`` is false a notebook that fails to execute gets a page
    without outputs instead of aborting the build. When the environment sets
    :data:`SKIP` to ``1``, as CI does on a pull request, no notebook runs:
    every page shows the outputs downloaded from :data:`RENDERED`, if it is
    set and has them, or none, as does that of every notebook of
    :data:`UNEXECUTED`. A notebook that fails to execute leaves nothing in
    :data:`RENDERED_DIR`, so that the workflow does not push it to
    :data:`BRANCH`. A build that runs none writes its pages in parallel.
    """
    skip, downloaded = os.environ.get(SKIP) == "1", set()
    if skip and os.environ.get(RENDERED):
        try:
            downloaded = download(os.environ[RENDERED])
        except (OSError, tarfile.TarError) as error:
            print(f"no rendered notebooks: {error}", file=sys.stderr)

    def page(notebook: Path) -> None:
        name = name_of(notebook)
        if name in UNEXECUTED or skip:
            return write_page(
                notebook, rendered=name in downloaded - UNEXECUTED)
        try:
            export(notebook, check=False)
            write_page(notebook, rendered=True)
        except (subprocess.CalledProcessError, OSError):
            if strict:
                raise
            (RENDERED_DIR / f"{name}.ipynb").unlink(missing_ok=True)
            write_page(notebook, rendered=False)
    with ThreadPoolExecutor(os.cpu_count() if skip else 1) as pool:
        list(pool.map(page, notebooks()))


def render(notebook: Path, *, check: bool) -> bool:
    """Export ``notebook`` and write its page, saying whether it executed."""
    print(f"rendering {name_of(notebook)}.md ...", flush=True)
    try:
        export(notebook, check=check)
    except subprocess.CalledProcessError:
        return False
    if not check:
        write_page(notebook, rendered=True)
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("notebooks", nargs="*",
                        help="names or stems to render (default: all)")
    parser.add_argument("--check", action="store_true",
                        help="only check the notebooks execute, write nothing")
    parser.add_argument("--jobs", type=int, default=1,
                        help="how many notebooks to run at a time")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be at least 1")

    names = set(args.notebooks)
    selected = [nb for nb in notebooks() if {nb.stem, name_of(nb)} & names
                or not names and name_of(nb) not in UNEXECUTED]
    unmatched = names.difference(
        *({nb.stem, name_of(nb)} for nb in selected))
    if not selected or unmatched:
        print("no matching notebooks found:", *sorted(unmatched),
              file=sys.stderr)
        return 1

    with ThreadPoolExecutor(args.jobs) as pool:
        executed = list(pool.map(
            lambda notebook: render(notebook, check=args.check), selected))
    failures, unexpected = [], []
    for notebook, ok in zip(selected, executed):
        name = name_of(notebook)
        if args.check and name in KNOWN_BROKEN:
            verdict = "unexpectedly passed" if ok else "known failure"
            print(f"{name}: {verdict}, see {KNOWN_BROKEN[name]}",
                  file=sys.stderr)
            if ok:
                unexpected.append(name)
        elif not ok:
            failures.append(name)
    if failures:
        print(f"failed to execute: {', '.join(failures)}", file=sys.stderr)
    return 1 if failures or unexpected else 0


if __name__ == "__main__":
    raise SystemExit(main())
