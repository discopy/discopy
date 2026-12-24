"""
Hypothesis profiles, example databases and the run's own report for the
property suite, see the documentation of :mod:`discopy.testable` and of
:mod:`proptest.report`. The profiles are selected by
``HYPOTHESIS_PROFILE``: ``dev`` by default, ``fast`` to develop with —
one cell per declaration of a law plus every cell of any module named by
``PROPTEST_CHANGED_MODULES`` or ``--proptest-changed``, replaying the local
example database with fifty examples a cell. ``full`` collects the matrix
from which CI draws a plan. ``explore`` searches deeply locally.

Under ``CI`` a registered profile inherits Hypothesis's ``ci`` defaults,
``derandomize=True`` and hence ``database=None``, so both are explicit.
"""

import json
import os
import pathlib
import re

import hypothesis
import pytest
from hypothesis import (
    HealthCheck, Phase, given, reproduce_failure, seed, settings, strategies)
from hypothesis.errors import DidNotReproduce
from hypothesis.database import (
    DirectoryBasedExampleDatabase, GitHubArtifactDatabase,
    MultiplexedDatabase, ReadOnlyDatabase)

# The matrix checks the categories of every module imported, and `import
# discopy` leaves out photonic, which needs the extra of that name, and the
# pictures of diagrams.
import discopy.photonic  # noqa: F401  # pylint: disable=unused-import
import discopy.drawing.picture  # noqa: F401  # pylint: disable=unused-import
from discopy.testable import Axiom, AxiomFailure, Rule, Testable
from discopy.utils import Divergence

from proptest.report import (
    DEFERRED, PASSED, SKIPPED, UNSETTLED, XFAILED, Cell, classify, dumps,
    loads, render)
from proptest.search import coverage, plan

LOCAL = DirectoryBasedExampleDatabase(".hypothesis/examples")
"""
The local database. Seeded plans replay explicit examples instead.
"""

COMMON = dict(
    derandomize=False, database=LOCAL, deadline=None, print_blob=True,
    suppress_health_check=[
        HealthCheck.filter_too_much, HealthCheck.function_scoped_fixture])
"""
The settings every profile shares. The function-scoped fixture Hypothesis
warns about is :func:`drawn`, which counts what a cell drew across the whole
search and is meant to outlive one example.
"""


PROFILE = os.environ.get("HYPOTHESIS_PROFILE", "dev")

settings.register_profile("full", max_examples=20, **COMMON)
settings.register_profile("explore", max_examples=1000, **COMMON)
settings.register_profile("dev", max_examples=100, **COMMON)
settings.register_profile("fast", max_examples=50, **COMMON)
if PROFILE != "shared":
    settings.load_profile(PROFILE)


def module_for_path(path):
    """
    The ``discopy`` module a repository-relative path defines, or :obj:`None`
    for anything outside ``discopy/`` or not a Python source file.

    >>> module_for_path("discopy/biproduct.py")
    'discopy.biproduct'
    >>> module_for_path("discopy/closed/monoidal.py")
    'discopy.closed.monoidal'
    >>> module_for_path("discopy/feedback/__init__.py")
    'discopy.feedback'
    >>> module_for_path("test/cat.py")
    """
    parts = pathlib.PurePosixPath(path.strip().replace("\\", "/")).parts
    if len(parts) < 2 or parts[0] != "discopy"\
            or not parts[-1].endswith(".py"):
        return None
    stem = parts[-1].removesuffix(".py")
    names = parts[:-1] if stem == "__init__" else (*parts[:-1], stem)
    return ".".join(names)


def parse_changed_modules(raw):
    """
    The ``discopy`` modules named by comma- or whitespace-separated paths or
    dotted module names, ignoring anything outside ``discopy``.

    >>> sorted(parse_changed_modules(
    ...     "discopy/biproduct.py, discopy.cat test/cat.py"))
    ['discopy.biproduct', 'discopy.cat']
    """
    if not raw:
        return frozenset()
    entries = re.split(r"[\s,]+", raw) if isinstance(raw, str) else raw
    modules = set()
    for entry in entries:
        entry = entry.strip()
        if not entry:
            continue
        if "/" in entry or "\\" in entry or entry.endswith(".py"):
            if (module := module_for_path(entry)) is not None:
                modules.add(module)
        elif (entry == "discopy" or entry.startswith("discopy."))\
                and all(part.isidentifier() for part in entry.split(".")):
            modules.add(entry)
    return frozenset(modules)


def category_modules(category):
    """
    The modules a category belongs to: its own ``__module__`` and, for a
    subscripted :class:`~discopy.utils.NamedGeneric`, the modules of its
    subscript values recursively.
    """
    modules = {category.__module__}
    for value in getattr(category, "__values__", ()):
        if isinstance(value, type):
            modules.update(category_modules(value))
        else:
            modules.add(type(value).__module__)
    return frozenset(modules)


def partition_matrix(kind=Axiom, once=False, changed=frozenset()):
    """
    Split ``Testable.axiom_matrix(once=False, kind=kind)`` into ``(selected,
    omitted)``. Without ``once`` every cell is selected. With ``once`` the
    selected cells are the one-per-declaration representatives plus every
    cell whose category belongs to a module in ``changed``.
    """
    full = Testable.axiom_matrix(once=False, kind=kind)
    if not once:
        return full, []
    representatives = {repr(law) for law in Testable.axiom_matrix(True, kind)}
    chosen, omitted = [], []
    for law in full:
        keep = repr(law) in representatives or bool(
            changed and category_modules(law.category) & changed)
        (chosen if keep else omitted).append(law)
    return chosen, omitted


def static_cell(law):
    """
    The static status of a declaration omitted from a ``fast`` run: skipped
    if inapplicable, xfailed if declared broken, deferred otherwise.
    """
    if not law.applicable:
        return Cell(repr(law), SKIPPED)
    if law.broken:
        return Cell(repr(law), XFAILED)
    return Cell(repr(law), DEFERRED)


CHANGED = set(
    parse_changed_modules(os.environ.get("PROPTEST_CHANGED_MODULES")))
""" The modules whose categories run in full under ``fast``. """


def selected(kind=Axiom):
    """
    The declarations this run checks for ``kind``: the whole matrix unless
    ``PROFILE == "fast"``, in which case one cell per declaration plus every
    cell of any category in :data:`CHANGED`.
    """
    chosen, _ = partition_matrix(
        kind, once=PROFILE == "fast", changed=frozenset(CHANGED))
    return chosen


def omitted_cells(changed=None):
    """
    The static :class:`~proptest.report.Cell` entries for every axiom and
    rule omitted under ``fast``, so ``--proptest-baseline`` still catches
    dropped, newly inapplicable and newly broken cells across the full matrix
    without flagging intentionally deferred cells as gone.
    """
    modules = frozenset(CHANGED if changed is None else changed)
    return tuple(
        static_cell(law)
        for kind in (Axiom, Rule)
        for law in partition_matrix(kind, once=True, changed=modules)[1])


def artifact():
    """
    The example database CI uploads as a workflow artifact, on the repository
    that ``HYPOTHESIS_GITHUB_REPOSITORY`` names as ``owner/name``, which is
    ``discopy/discopy`` unless it is set.
    """
    owner, _, repo = os.environ.get(
        "HYPOTHESIS_GITHUB_REPOSITORY", "discopy/discopy").partition("/")
    return GitHubArtifactDatabase(owner, repo)


def pytest_configure(config):
    """
    Register the marker the report keys on, and the ``shared`` profile on
    demand.

    ``shared`` is the ``dev`` budget over the local database backed by
    :func:`artifact`, read-only, so that a developer with a ``GITHUB_TOKEN``
    replays what CI found without recording anything. Building the artifact
    database touches storage, which Hypothesis warns against at conftest
    import, so it happens only when the profile is asked for.
    """
    config.addinivalue_line(
        "markers", f"{CELL}: a cell of the property matrix, i.e. one law of "
        "one category, whose outcome and draws the report collects")
    raw = config.getoption("--proptest-changed")
    if raw is None:
        raw = os.environ.get("PROPTEST_CHANGED_MODULES")
    CHANGED.clear()
    CHANGED.update(parse_changed_modules(raw))
    if path := config.getoption("--proptest-plan"):
        if PROFILE != "full":
            raise pytest.UsageError("A plan needs HYPOTHESIS_PROFILE=full")
        if not config.option.collectonly:
            config.pluginmanager.register(Search(pathlib.Path(path)), "search")
    if PROFILE == "shared":
        database = MultiplexedDatabase(LOCAL, ReadOnlyDatabase(artifact()))
        settings.register_profile(
            "shared", max_examples=100, **dict(COMMON, database=database))
        settings.load_profile("shared")


CELL = "cell"
"""
The marker every test of the matrix carries. The suite also holds unit tests
of its own reading of itself, and those are parametrised too, so the report
asks for the marker rather than taking any bracketed node id for a cell.
"""

CELLS = {}
"""
What this process has collected, keyed by cell. A worker under ``-n auto``
fills its own copy and the controller fills none of them, so the cells reach
the summary through the reports below rather than through this dictionary.
"""


@pytest.fixture
def drawn(request, record_property):
    """
    The distinct terms one cell draws, as a set the test adds to.

    Hypothesis sets a function-scoped fixture up once for the whole search
    rather than once per example, which is what this one wants: the count is
    over the cell, not over an example. It reaches the controller through
    ``record_property`` because a worker process is where it is collected and
    the summary is printed somewhere else.
    """
    terms = set()
    yield terms
    record_property(DISTINCT, len(terms))
    run = request.config.pluginmanager.get_plugin("search")
    record_property(BUDGET, run.plan["examples"][request.node.nodeid]
                    if run else settings().max_examples)


DISTINCT, BUDGET = "proptest-distinct", "proptest-budget"
"""The names :func:`drawn` records its two numbers under."""


def cell_name(nodeid):
    """
    The name of the cell a node id belongs to, i.e. the parameter pytest
    prints in brackets, which ``test_axioms.cells`` and ``test_rules.cells``
    build out of the category and the law. A node with no parameter is not
    a cell and has no name.

    >>> cell_name("proptest/test_axioms.py::test_axiom[cat.Arrow.unitality]")
    'cat.Arrow.unitality'
    >>> cell_name("proptest/test_report.py::test_stopped")
    """
    _, bracket, parameter = nodeid.partition("[")
    return parameter[:-1] if bracket and parameter.endswith("]") else None


def replay_name(name):
    """Translate reports from before and during #1015 by law and sheet."""
    category, _, law = name.rpartition(".")
    if category.startswith("peirce.") and category.endswith(".Diagram"):
        sheet = "Denial" if law == "insertion" else "Assertion"
        category = category.removesuffix("Diagram") + sheet
    renamed = {
        "bifunctoriality": "interchanging", "pulling": "interchanging",
        "braid_naturality": "braid_sliding", "crossing": "braid_sliding",
        "sliding_cup": "cup_sliding", "sliding_cap": "cap_sliding",
        "swap_inverse": "swapping",
        "braid_then_inverse": "braiding", "inverse_then_braid": "braiding",
        "twist_naturality": "twist_sliding", "pivotality": "pivoting",
        "balanced_twist": "balancing", "snake_equations": "snaking",
        "reidemeister_1_cap": "curling_cap", "reidemeister_1_cup": "curling_cup",
        "copy_naturality": "copying", "discard_naturality": "discarding",
        "spider_fusion": "fusing", "spider_specialness": "eye_popping",
        "spider_commutativity": "leg_crossing",
        "double_cut": "double_cutting", "double_negation": "double_cutting",
        "erasure": "erasing", "insertion": "inserting", "iteration": "iterating",
        "extension": "extending", "idempotence": "contraction",
        "braiding": "atomic_braid", "inverse_braiding": "atomic_inverse_braid",
        "twisting": "twist_sliding", "inverse_twisting": "atomic_inverse_twist",
        "sliding": "looping", "trace_dinaturality_left": "looping_left",
        "trace_dinaturality_right": "looping_right",
        "trace_naturality_left": "tightening_left",
        "trace_naturality_right": "tightening_right"}
    return f"{category}.{renamed.get(law, law)}"


def replay_targets(inventory, failures):
    """Keep both sets of counterexamples when two laws become one."""
    result = {}
    for node, examples in failures.items():
        if node not in inventory and (name := cell_name(node)):
            if "test_rules.py::" in node:
                node = node.replace(".twisting]", ".atomic_twist]")
            node = node.replace(f"[{name}]", f"[{replay_name(name)}]")
        result[node] = sorted(set(result.get(node, [])) | set(examples))
    return result


def pytest_addoption(parser):
    """ Where to write this run's report, and which one to compare against. """
    group = parser.getgroup("proptest")
    group.addoption("--proptest-plan", metavar="PATH",
                    help="freeze on serial collection, otherwise run PATH")
    group.addoption(
        "--proptest-report", metavar="PATH", default=None,
        help="write this run's cell report to PATH, as JSON")
    group.addoption(
        "--proptest-baseline", metavar="PATH", default=None,
        help="compare this run against the report at PATH, naming the cells "
             "it checked and this run did not")
    group.addoption(
        "--proptest-changed", metavar="PATHS", default=None,
        help="comma- or whitespace-separated paths or discopy modules whose "
             "categories run in full under fast "
             "(defaults to PROPTEST_CHANGED_MODULES)")


def pytest_runtest_logreport(report):
    """
    Collect each cell's outcome and the two numbers :func:`drawn` recorded.

    A cell reports up to three phases: the one that settles it is the call,
    or whichever phase did not pass — a skip at setup, for the cells the
    matrix declares inapplicable. Teardown is where the properties arrive,
    so the numbers are merged into what is already there.

    Until a phase settles it the cell is :data:`~proptest.report.UNSETTLED`,
    not passing: a run interrupted between setup and call would otherwise
    report a cell whose body never ran as one that held on a distinct term
    per example, which is the defect this suite reports on.
    """
    if CELL not in report.keywords:
        return
    if (name := cell_name(report.nodeid)) is None:
        return
    known = CELLS.get(name, Cell(name, UNSETTLED))
    settled = report.when == "call" or report.outcome != PASSED
    properties = dict(report.user_properties)
    CELLS[name] = Cell(
        name,
        classify(report.outcome, hasattr(report, "wasxfail"))
        if settled else known.outcome,
        distinct=properties.get(DISTINCT, known.distinct),
        budget=properties.get(BUDGET, known.budget))


def pytest_terminal_summary(terminalreporter, config):
    """
    Print what the matrix checked, and write the report the next run reads
    as its baseline. A baseline that cannot be read is named and skipped: it
    is an artifact of an older run and must not fail the suite reading it.

    A run that collected no cell still reports, as long as it was asked for
    a baseline or a report: a matrix that collects nothing is the largest
    loss there is, and a section that disappears rather than saying so is
    the defect :mod:`proptest.report` exists to remove. With neither option
    and no cell there is nothing to say, which is a run of the suite's own
    unit tests alone.
    """
    if hasattr(config, "workerinput"):
        return
    cells = tuple(CELLS.values())
    baseline_path = config.getoption("--proptest-baseline")
    report_path = config.getoption("--proptest-report")
    if not (cells or baseline_path or report_path):
        return
    grouped = os.environ.get("GITHUB_ACTIONS") and config.getoption(
        "--proptest-plan")
    if grouped:
        terminalreporter.write_line("::group::What the matrix checked")
    else:
        terminalreporter.section("what the matrix checked")
    baseline = None
    if baseline_path is not None:
        try:
            baseline = loads(pathlib.Path(baseline_path).read_text())
        except (OSError, ValueError) as error:
            baseline = ()
            terminalreporter.write_line(
                f"unreadable baseline {baseline_path}: {error}")
    omitted = (omitted_cells() if PROFILE == "fast" and cells
               and baseline else ())
    if run := config.pluginmanager.get_plugin("search"):
        if baseline is None:
            baseline = tuple(Cell(cell_name(n), PASSED)
                             for n in run.plan["seen"])
        omitted = tuple(Cell(cell_name(n), status)
                        for n, status in run.plan["inventory"].items()
                        if status and n not in run.plan["seeds"])
    for line in render(cells, baseline, omitted=omitted):
        terminalreporter.write_line(line)
    if grouped:
        terminalreporter.write_line("::endgroup::")
    if report_path is not None:
        destination = pathlib.Path(report_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(dumps(cells))
        terminalreporter.write_line(f"report written to {report_path}")


@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(config, items):
    path = config.getoption("--proptest-plan")
    if not path:
        return
    inventory, changed = {}, set()
    for item in items:
        node = item.nodeid
        inventory[node] = None
        if CELL in item.keywords:
            params = item.callspec.params
            law = params.get("law") or params["rule"]
            inventory[node] = static_cell(law).outcome
            modules = category_modules(law.category)
            modules |= {law.function.__module__}
            if CHANGED & modules:
                changed.add(node)
    if len(inventory) != len(items):
        raise pytest.UsageError("Duplicate property test ids")
    if config.option.collectonly:
        directory = pathlib.Path(path).parent
        directory.mkdir(parents=True, exist_ok=True)
        source = directory / "history.json"
        history = json.loads(source.read_text()) if source.exists() else {}
        history["failures"] = replay_targets(
            inventory, history.get("failures", {}))
        # Before plans, main ran twenty examples from seed zero. The old
        # database keyed inner functions, not their individual cells.
        legacy = history.get("legacy", {})
        regressions = {replay_name(name) for name, entry in legacy.items()
                       if entry["outcome"] == XFAILED}
        prior = {cell_name(n): n for n, status in inventory.items() if status}
        if missing := regressions - prior.keys():
            raise pytest.UsageError(f"Missing legacy failures: {missing}")
        for name in regressions:
            history["failures"].setdefault(prior[name], [])
        frozen = plan(os.environ["SEARCH_ROOT"], inventory, changed, history,
                      int(os.environ["SEARCH_SECONDS"]),
                      int(os.environ["SEARCH_WORKERS"]))
        for name in regressions:
            frozen["seeds"][prior[name]] = 0
        with open(path, "x") as file:
            json.dump(frozen, file, sort_keys=True)
        return
    frozen = config.pluginmanager.get_plugin("search").plan
    mandatory = {n for n, status in inventory.items()
                 if status is None} | frozen["failures"].keys()
    if frozen["inventory"] != inventory or mandatory - frozen["seeds"].keys():
        raise pytest.UsageError("Collection differs from the saved plan")
    items[:] = [item for item in items if item.nodeid in frozen["seeds"]]


def blobs(error):
    """Hypothesis attaches the final replay decorators to exception notes."""
    pattern = r"@reproduce_failure\('([^']+)', b'([^']+)'\)"
    for note in getattr(error, "__notes__", ()):
        for version, blob in re.findall(pattern, note):
            yield f"{version}:{blob}"
    if isinstance(error, BaseExceptionGroup):
        for child in error.exceptions:
            yield from blobs(child)


def replay(check, saved):
    """
    Distinguish a fixed law from an example that no longer decodes, e.g.
    once a strategy changes or Hypothesis is upgraded.
    """
    class Held(Exception):
        pass

    version, blob = saved.split(":", 1)
    if version != hypothesis.__version__:
        raise DidNotReproduce(f"{saved} was saved by Hypothesis {version}")

    @reproduce_failure(version, blob.encode())
    @given(data=strategies.data())
    def example(data):
        check(data)
        raise Held

    try:
        example()
    except Held:
        pass


@pytest.fixture
def search(request, record_property):
    run = request.config.pluginmanager.get_plugin("search")
    node = request.node.nodeid

    def execute(check, broken=False):
        phases = (Phase.explicit, Phase.reuse, Phase.generate)\
            if broken else tuple(Phase)
        test = given(data=strategies.data())(check)
        if not run:
            return settings(phases=phases)(test)()
        errors = []
        for saved in run.plan["failures"].get(node, []):
            try:
                replay(check, saved)
            except DidNotReproduce:
                # A strategy changed: the search below stands in for it.
                record_property("retired", saved)
            except Exception as error:
                errors.append(error)
        if errors:
            if len(errors) == 1 or all(
                    isinstance(e, (AxiomFailure, Divergence)) for e in errors):
                raise errors[0]
            raise ExceptionGroup("Counterexamples", errors)
        budget = run.plan["examples"][node]
        test = settings(phases=phases, max_examples=budget)(test)
        try:
            seed(run.plan["seeds"][node])(test)()
        except Exception as error:
            for saved in blobs(error):
                record_property("counterexample", saved)
            raise
    return execute


class Search:
    """The controller settles a planned item only after its teardown."""

    def __init__(self, path):
        self.path = path
        self.plan = json.loads(path.read_text())
        self.calls, self.costs, self.outcomes = {}, {}, {}
        self.failures = {n: set(v) for n, v in self.plan["failures"].items()}
        self.retired = {}

    def pytest_runtest_logreport(self, report):
        node = report.nodeid
        if report.when == "call":
            self.calls[node] = classify(
                report.outcome, hasattr(report, "wasxfail"))
            scale = 20 / self.plan["examples"][node]
            self.costs[node] = round(report.duration * scale, 4)
            for key, saved in report.user_properties:
                if key == "counterexample":
                    self.failures.setdefault(node, set()).add(saved)
                if key == "retired":
                    self.failures.get(node, set()).discard(saved)
                    self.retired.setdefault(node, set()).add(saved)
                    print(f"::warning::Retired {saved} of {node}, "
                          "which no longer decodes")
        if report.when == "teardown" and report.passed and node in self.calls:
            self.outcomes[node] = self.calls[node]

    def pytest_sessionfinish(self, session):
        if hasattr(session.config, "workerinput"):
            return
        missing = self.plan["seeds"].keys() - self.outcomes.keys()
        for node in missing:
            self.outcomes[node] = UNSETTLED
            if self.plan["inventory"][node]:
                name = cell_name(node)
                CELLS[name] = Cell(name, UNSETTLED)
        bad = [n for n, status in self.outcomes.items()
               if status in (UNSETTLED, SKIPPED)]
        if bad:
            print(f"{len(bad)} unfinished or skipped: {sorted(bad)[:5]}")
            session.exitstatus = pytest.ExitCode.TESTS_FAILED
        summary = coverage(self.plan, self.outcomes)
        print("Matrix coverage:", summary)
        for key in ("removed", "stopped"):
            for node in self.plan[key]:
                print(f"{key}: {node}")
        result = dict(
            inventory=self.plan["inventory"], outcomes=self.outcomes,
            costs=self.costs, coverage=summary,
            failures={n: sorted(v) for n, v in self.failures.items()
                      if v or n not in self.retired},
            retired={n: sorted(v) for n, v in self.retired.items()})
        self.path.with_name("result.json").write_text(
            json.dumps(result, sort_keys=True))
