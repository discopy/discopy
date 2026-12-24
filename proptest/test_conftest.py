"""
Unit tests for :mod:`proptest.conftest`: Hypothesis profiles, changed-module
selection under ``fast`` and static baseline coverage for omitted cells.
"""

import pytest
from hypothesis import Phase, given, settings
from hypothesis import strategies as st
from hypothesis.database import (
    DirectoryBasedExampleDatabase, GitHubArtifactDatabase)

from discopy import biproduct, cat, combinatorial, compact, matrix, op
from discopy import cospan
from discopy import symmetric
from discopy.kleisli import additive as kleisli_additive
from discopy.kleisli.monad import Powerset
from discopy.testable import Axiom, Rule, Testable

from proptest.conftest import (
    LOCAL, artifact, category_modules, module_for_path, omitted_cells,
    parse_changed_modules, partition_matrix, static_cell)
from proptest.report import (
    DEFERRED, GONE, PASSED, SKIPPED, UNSETTLED, XFAILED, XPASSED, Cell,
    render, stopped)


def test_shared_replays_upstream_by_default(monkeypatch):
    """ Unset, the variable leaves the file as it is upstream. """
    monkeypatch.delenv("HYPOTHESIS_GITHUB_REPOSITORY", raising=False)
    assert artifact() == GitHubArtifactDatabase("discopy", "discopy")


def test_shared_replays_the_repository_the_environment_names(monkeypatch):
    """ As this repo's CI and CONTRIBUTING.md set it. """
    monkeypatch.setenv("HYPOTHESIS_GITHUB_REPOSITORY", "rel-int/discopy-next")
    assert artifact() == GitHubArtifactDatabase("rel-int", "discopy-next")


def test_fast_profile_keeps_the_example_database():
    """
    A pull request running ``fast`` replays remembered counterexamples rather
    than disabling the database with ``derandomize=True``.
    """
    profile = settings.get_profile("fast")
    assert profile.database == LOCAL
    assert isinstance(profile.database, DirectoryBasedExampleDatabase)
    assert profile.derandomize is False


def test_fast_profile_replays_a_saved_counterexample(tmp_path):
    """
    Replaying a saved failing example works under ``fast``'s settings with
    generation turned off (``Phase.reuse`` only).
    """
    database = DirectoryBasedExampleDatabase(tmp_path / "examples")
    profile = settings.get_profile("fast")
    replayed = []

    def check(x):
        replayed.append(x)
        assert x < 0

    with pytest.raises(AssertionError):
        settings(profile, database=database, max_examples=5)(
            given(st.integers(0, 10**9))(check))()

    replayed.clear()
    with pytest.raises(AssertionError):
        settings(profile, database=database, phases=(Phase.reuse, ))(
            given(st.integers(0, 10**9))(check))()
    assert replayed


@pytest.mark.parametrize("path, expected", [
    ("discopy/biproduct.py", "discopy.biproduct"),
    ("discopy/closed/monoidal.py", "discopy.closed.monoidal"),
    ("discopy/feedback/__init__.py", "discopy.feedback"),
    ("discopy/__init__.py", "discopy"),
    ("./discopy/cat.py", "discopy.cat"),
    ("discopy\\quantum\\channel.py", "discopy.quantum.channel"),
    ("test/cat.py", None),
    ("proptest/conftest.py", None),
    ("README.md", None),
    ("discopy/photonic/LICENSE", None),
    ("discopy/py.typed", None),
    ("discopy.py", None),
    ("", None),
])
def test_module_for_path(path, expected):
    """ Only Python files inside ``discopy/`` map to dotted module names. """
    assert module_for_path(path) == expected


def test_parse_changed_modules_accepts_paths_and_module_names():
    """ Delimiters may be commas or whitespace; unrelated paths drop out. """
    raw = (
        "discopy/biproduct.py, discopy/feedback/__init__.py\n"
        "discopy.quantum.channel  test/cat.py README.md discopy/py.typed "
        "not_discopy.mod discopy.bad-name"
    )
    assert parse_changed_modules(raw) == frozenset({
        "discopy.biproduct",
        "discopy.feedback",
        "discopy.quantum.channel",
    })
    assert parse_changed_modules("") == frozenset()
    assert parse_changed_modules(None) == frozenset()


def test_category_modules_follows_generic_parameters():
    """
    A category belongs to its own module and recursively to the modules of
    its :class:`~discopy.utils.NamedGeneric` subscript values.
    """
    assert category_modules(cat.Arrow) == frozenset({"discopy.cat"})
    assert category_modules(cospan.hypergraph.Hypergraph[symmetric.Diagram]) == (
        frozenset({"discopy.cospan.hypergraph", "discopy.symmetric"}))
    assert category_modules(combinatorial.Map[compact.Diagram]) == (
        frozenset({"discopy.combinatorial", "discopy.compact"}))
    assert {"discopy.op", "discopy.matrix"} <= category_modules(
        op.Category[matrix.Matrix[int]])
    assert category_modules(kleisli_additive.Channel[Powerset]) == (
        frozenset({"discopy.kleisli.additive", "discopy.kleisli.monad"}))


@pytest.mark.parametrize("kind", [Axiom, Rule])
def test_partition_matrix_without_changed_matches_once(kind):
    """
    With no changed modules, ``fast`` selects exactly ``once=True`` and
    partitions the full matrix into disjoint selected and omitted halves.
    """
    full = Testable.axiom_matrix(once=False, kind=kind)
    once = Testable.axiom_matrix(once=True, kind=kind)
    selected, omitted = partition_matrix(kind, once=True)
    assert {repr(law) for law in selected} == {repr(law) for law in once}
    assert len(selected) + len(omitted) == len(full)
    assert not ({repr(law) for law in selected}
                & {repr(law) for law in omitted})
    assert partition_matrix(kind, once=False) == (full, [])


def test_partition_matrix_expands_touched_module_and_wrappers():
    """
    Touching a module keeps every ``once=True`` representative and adds all
    cells of categories in that module and its generic wrappers, without
    exploding unrelated subclasses.
    """
    once_names = {repr(law) for law in Testable.axiom_matrix(once=True)}
    full = Testable.axiom_matrix(once=False)

    biproduct_sel, biproduct_om = partition_matrix(
        Axiom, once=True, changed=frozenset({"discopy.biproduct"}))
    biproduct_names = {repr(law) for law in biproduct_sel}
    expected_biproduct = {
        repr(law) for law in full if law.category is biproduct.Diagram}
    assert once_names <= biproduct_names
    assert expected_biproduct <= biproduct_names
    assert len(biproduct_sel) + len(biproduct_om) == len(full)

    sym_sel, _ = partition_matrix(
        Axiom, once=True, changed=frozenset({"discopy.symmetric"}))
    sym_names = {repr(law) for law in sym_sel}
    for wrapper in (
            cospan.hypergraph.Hypergraph[symmetric.Diagram],
            combinatorial.Map[symmetric.Diagram]):
        wrapper_laws = {repr(law) for law in full if law.category is wrapper}
        assert wrapper_laws and wrapper_laws <= sym_names

    cat_sel, _ = partition_matrix(
        Axiom, once=True, changed=frozenset({"discopy.cat"}))
    assert {repr(law) for law in cat_sel} == once_names | {
        repr(law) for law in full
        if "discopy.cat" in category_modules(law.category)}


def test_omitted_cells_baseline_catches_drops_and_new_breaks():
    """
    Against a full ``main`` baseline, a clean ``fast`` run reports zero lost
    cells, while a silently dropped cell, a newly broken omitted cell, or an
    unsettled executed cell is reported immediately.
    """
    changed = frozenset({"discopy.cat"})
    selected = (
        partition_matrix(Axiom, once=True, changed=changed)[0]
        + partition_matrix(Rule, once=True, changed=changed)[0])
    omitted = omitted_cells(changed)

    def simulated_main(law):
        if not law.applicable:
            return Cell(repr(law), SKIPPED)
        if law.broken:
            return Cell(repr(law), XFAILED)
        return Cell(repr(law), PASSED, distinct=20, budget=20)

    baseline = tuple(
        simulated_main(law)
        for kind in (Axiom, Rule)
        for law in Testable.axiom_matrix(once=False, kind=kind))
    executed = tuple(simulated_main(law) for law in selected)

    assert stopped(baseline, executed, omitted) == ()
    lines = render(executed, baseline=baseline, omitted=omitted)
    assert "still checked or deferred" in lines[-1]

    deferred_cell = next(c for c in omitted if c.outcome == DEFERRED)
    dropped = tuple(c for c in omitted if c.name != deferred_cell.name)
    assert stopped(baseline, executed, dropped) == (
        Cell(deferred_cell.name, GONE), )

    newly_broken = tuple(
        Cell(c.name, XFAILED) if c.name == deferred_cell.name else c
        for c in omitted)
    assert stopped(baseline, executed, newly_broken) == (
        Cell(deferred_cell.name, XFAILED), )

    if broken := next((c for c in omitted if c.outcome == XFAILED), None):
        stale = tuple(
            Cell(c.name, XPASSED) if c.name == broken.name else c
            for c in baseline)
        assert stopped(stale, executed, omitted) == ()

    ran_passed = next(c for c in executed if c.outcome == PASSED)
    regressed = tuple(
        Cell(c.name, UNSETTLED) if c.name == ran_passed.name else c
        for c in executed)
    assert stopped(baseline, regressed, omitted) == (
        Cell(ran_passed.name, UNSETTLED), )


def test_static_cell_maps_declaration_flags():
    """ Static cells preserve inapplicable and broken declarations. """
    laws = Testable.axiom_matrix(once=False)
    applicable = next(law for law in laws if law.applicable and not law.broken)
    assert static_cell(applicable) == Cell(repr(applicable), DEFERRED)
    if skipped := next((law for law in laws if not law.applicable), None):
        assert static_cell(skipped) == Cell(repr(skipped), SKIPPED)
    if broken := next((law for law in laws if law.applicable and law.broken),
                      None):
        assert static_cell(broken) == Cell(repr(broken), XFAILED)
