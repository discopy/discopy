"""
The ``--skip-extra`` flag, see CONTRIBUTING.md.

Everything that can say for itself that it needs an optional backend does:
a test with ``pytest.importorskip``, a doctest with a ``+EXTRA`` directive.
What is left cannot -- a module whose import is the thing that fails -- so
it is named here.

A module of ``discopy`` is imported by its name before it is collected:
under ``--import-mode=importlib`` a module collected for its doctests while
its package is not yet imported is executed twice, once by the package's own
import and once by pytest, so a doctest of ``discopy/feedback.py`` run alone
reads a ``Ty`` that ``copydiscard`` does not know, and one of
``discopy/photonic/core/path.py`` an ``Amplitudes`` that ``eval`` does not
return.
"""

import importlib
import os
import pathlib
import subprocess
import sys

import pytest
from _pytest.doctest import DoctestItem

ROOT = pathlib.Path(__file__).resolve().parents[1]


UNIMPORTABLE = (
    "discopy/quantum/pennylane.py", "discopy/quantum/tk.py",
    "discopy/lambek/abstract/neural.py",
    "discopy/lambek/spindle.py",
    "discopy/lambek/bobcat.py",
    "discopy/drawing/widget.py",
    "discopy/drawing/vision.py")

# A package whose own import needs an extra, e.g. ``discopy.photonic``.
UNIMPORTABLE_PACKAGES = ("discopy/photonic/", "test/photonic/")


def pytest_addoption(parser):
    parser.addoption("--skip-extra", action="store_true", help=(
        "Skip what needs a dependency outside `uv sync --dev`, rather than "
        "fail, whether or not that dependency is installed."))


def needs_extra(path):
    """ Whether the file or directory ``path`` needs an extra to import. """
    posix = path.as_posix()
    return posix.endswith(UNIMPORTABLE) or any(
        package in posix + "/" for package in UNIMPORTABLE_PACKAGES)


def pytest_ignore_collect(collection_path, config):
    if not config.getoption("--skip-extra"):
        return None
    return needs_extra(collection_path) or None


class Unimportable(pytest.File):
    """ A file that needs an extra, given as an argument, so that
    ``pytest_ignore_collect`` is not asked about it. """
    def collect(self):
        pytest.skip("needs an extra")


def module_name(file_path):
    """ The dotted name of a module of ``discopy``, else ``None``. """
    path = pathlib.Path(file_path).resolve()
    if path.suffix != ".py" or not path.is_relative_to(ROOT / "discopy"):
        return None
    parts = path.relative_to(ROOT).with_suffix("").parts
    return ".".join(parts[:-1] if parts[-1] == "__init__" else parts)


@pytest.hookimpl(wrapper=True)
def pytest_collect_file(file_path, parent):
    name = module_name(file_path)
    if name is not None:
        try:
            importlib.import_module(name)
        except Exception:  # pylint: disable=broad-exception-caught
            pass  # pytest's own import of the file reports it
    collectors = yield
    skip = parent.config.getoption("--skip-extra") and needs_extra(file_path)
    if collectors and skip:
        return [Unimportable.from_parent(parent, path=file_path)]
    return collectors


def pytest_collection_modifyitems(config, items):
    """ A doctest marked ``+EXTRA`` is skipped. """
    if not config.getoption("--skip-extra"):
        return
    for item in items:
        if isinstance(item, DoctestItem) and item.dtest is not None and any(
                "+EXTRA" in e.source for e in item.dtest.examples):
            item.add_marker(pytest.mark.skip(reason="needs an extra"))


def pytest_sessionfinish(session):
    """
    An xdist worker saves its coverage when its session ends rather than
    when it exits: the controller kills a worker still alive ten seconds
    after it asked it to exit, and coverage saves at exit after every other
    exit handler, so a worker slow to shut down lost its data (#655, #799).

    With ``COVERAGE_WORKERS`` naming a file, each worker appends a line to it,
    its id, the number of workers and whether it measured anything, so that
    the Coverage step of CI names a worker whose data is empty (#799).
    """
    if not hasattr(session.config, "workerinput"):
        return
    try:
        import coverage
    except ImportError:
        return
    if (current := coverage.Coverage.current()) is not None:
        current.stop()
        current.save()
    if log := os.environ.get("COVERAGE_WORKERS"):
        worker = session.config.workerinput
        measured = current is not None and bool(
            current.get_data().measured_files())
        with open(log, "a", encoding="utf-8") as file:
            file.write(f"{worker['workerid']} {worker['workercount']} "
                       f"{'measured' if measured else 'empty'}\n")


def test_xdist_worker_saves_coverage_before_it_is_killed(tmp_path):
    """ A worker whose exit outlasts the controller's timeout keeps its
    data. The run gets an environment of its own, out of reach of the
    coverage measuring this test. """
    pytest.importorskip("xdist")
    (tmp_path / "measured.py").write_text("def f():\n    return 1\n")
    (tmp_path / "test_measured.py").write_text(
        "import measured\n\n\ndef test_f():\n    assert measured.f()\n")
    (tmp_path / "conftest.py").write_text(
        "import atexit, os, time\n"
        "from xdist.workermanage import NodeManager\n\n"
        "NodeManager.EXIT_TIMEOUT = 1\n"
        "if os.environ.get('PYTEST_XDIST_WORKER'):\n"
        "    atexit.register(time.sleep, 3)\n")
    (tmp_path / ".coveragerc").write_text(
        "[run]\npatch = subprocess\nsource = measured\n")
    workers = tmp_path / "coverage-workers"
    env = {"PYTHONPATH": str(ROOT / "test"), "COVERAGE_WORKERS": str(workers)}
    subprocess.run([
        sys.executable, "-m", "coverage", "run", "-m", "pytest", "-n", "1",
        "-p", "plugin", "-p", "no:cacheprovider", "-q", "test_measured.py"],
        cwd=tmp_path, env=env, check=True)
    assert workers.read_text() == "gw0 1 measured\n"
    subprocess.run([sys.executable, "-m", "coverage", "combine"],
                   cwd=tmp_path, check=True)
    result = subprocess.run(
        [sys.executable, "-m", "coverage", "report", "--fail-under=100"],
        cwd=tmp_path, capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stdout


def test_skip_extra_skips_unimportable_arguments():
    result = subprocess.run([
        sys.executable, "-m", "pytest", "--skip-extra",
        "-p", "no:cacheprovider", "-q", *UNIMPORTABLE],
        cwd=ROOT, capture_output=True, text=True, check=False)
    assert result.stdout.splitlines()[-1].startswith(
        f"{len(UNIMPORTABLE)} skipped"), result.stdout
