"""Point the book theme's GitHub button at the source of each page."""
import inspect
import os
import re
import subprocess
from pathlib import Path
from pkgutil import resolve_name
from urllib.parse import quote

from sphinx.pycode import ModuleAnalyzer

ROOT = Path(__file__).resolve().parents[2]


def git(*args):
    result = subprocess.run(
        ["git", *args], cwd=ROOT, capture_output=True, text=True, check=False)
    return result.stdout.strip() if result.returncode == 0 else ""


def repository(app):
    remote = os.getenv("READTHEDOCS_GIT_CLONE_URL") or git(
        "remote", "get-url", "origin")
    repo = re.search(r"github\.com[:/]([\w.-]+/[\w.-]+)$",
                     remote.rstrip("/").removesuffix(".git"))
    revision = os.getenv("READTHEDOCS_GIT_COMMIT_HASH") or git(
        "rev-parse", "HEAD")
    if repo and revision:
        app.source_url = f"https://github.com/{repo[1]}/blob/{revision}/"
        app.source_files = set(git("ls-files", "docs", "discopy").splitlines())
        app.module_paths = {
            path[:-3].removesuffix("/__init__").replace("/", "."): path
            for path in app.source_files
            if path.startswith("discopy/") and path.endswith(".py")}


def implementation(name, modules):
    """Follow re-exports, then look up definitions in the tracked source."""
    if name in modules:
        return modules[name], ""
    try:
        obj = resolve_name(name)
    except (AttributeError, ImportError, ValueError):
        # Autodoc can mock an optional dependency, e.g. PennyLane.
        obj = None
    if inspect.isclass(obj) or inspect.isroutine(obj):
        obj = inspect.unwrap(obj)
        module = inspect.getmodule(obj)
        if module and module.__name__.startswith("discopy."):
            name = f"{module.__name__}.{obj.__qualname__}"

    module = name.rpartition(".")[0]
    while module and module not in modules:
        module = module.rpartition(".")[0]
    if not module:
        return None, ""
    path = modules[module]
    source = ModuleAnalyzer.for_file(str(ROOT / path), module)
    tag = source.find_tags().get(name.removeprefix(module + "."))
    return path, f"#L{tag[1]}" if tag else ""


def source_button(app, pagename, _templatename, context, doctree):
    if doctree is None or not hasattr(app, "source_url"):
        return
    if pagename.startswith("_api/"):
        path, anchor = implementation(
            pagename.removeprefix("_api/"), app.module_paths)
    else:
        page = Path("docs") / app.env.doc2path(pagename, base=False)
        if page.suffix == ".ipynb":
            page = page.with_suffix(".md")
        path = page.as_posix()
        anchor = ""
    if path in app.source_files:
        context["header_buttons"].insert(0, {
            "type": "link", "icon": "fab fa-github",
            "label": "source-repository-button", "tooltip": "Show source",
            "text": "Show source",
            "url": app.source_url + quote(path) + anchor})


def setup(app):
    app.connect("builder-inited", repository)
    # The book theme finishes assembling the header at priority 501.
    app.connect("html-page-context", source_button, priority=502)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
