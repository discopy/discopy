"""
What the property matrix actually checked, rather than that it was green.

A passing cell says the law held on the terms its strategy drew, which is
weaker than the law holding. Two things make a green matrix say less than a
reader takes it to say, and neither of them shows in a pass count:

- **a cell that stopped being checked.** A law skipped as inapplicable or
  declared broken is as green as one that held, so a change that quietly
  stops checking a law reads exactly like a change that keeps it. Learning
  that one merge had lost nothing cost two full matrix runs captured cell
  by cell and a diff of the two by hand.
- **a cell that cannot fail.** A strategy whose support is smaller than the
  budget draws the same terms however long the search runs, so the cell is
  green about those terms and silent about the law. On
  `#665 <https://github.com/discopy/discopy/pull/665>`_ ``serialisation``
  passed while ``dumps(Scalar(1j))`` raised, because the distribution held
  only ``Scalar(0.5)``.

Both are reports and neither is a gate: a law that becomes inapplicable and
a strategy with a finite support are legitimate, and failing the run for
either would only teach everyone to declare their way past it. This module
is the pure half — the outcome of a cell, the two readings and the JSON they
travel between runs in; :mod:`proptest.conftest` is the plugin that collects
one and prints the other.
"""

import json
from dataclasses import asdict, dataclass

PASSED, SKIPPED, XFAILED, XPASSED = (
    "passed", "skipped", "xfailed", "xpassed")

GONE = "gone"
"""The outcome of a cell the baseline had and the matrix no longer collects."""

DEFERRED = "deferred"
"""
The outcome of a cell that is still enrolled, applicable and not declared
broken, omitted from a ``fast`` run to keep pull requests quick and deferred
to ``main``: not checked here, and not lost coverage either.
"""

UNSETTLED = "unsettled"
"""
The outcome of a cell that started and never finished: its setup passed and
no phase settled it, because the run was interrupted, timed out, or lost the
worker it was running on. Distinct from :data:`PASSED` on purpose — a cell
whose body never ran is the one thing this module must never call checked,
and a collector seeded with ``passed`` would have called it exactly that.
"""

STOPPED = (SKIPPED, XFAILED, UNSETTLED)
"""
The outcomes of a cell that is not checking its law: skipped because the
structure does not apply, xfailed because the law is declared broken, or
unsettled because the run never reached its body.
"""

CHECKED = (PASSED, XPASSED)
"""
The outcomes of a cell that did check its law. An ``xpassed`` cell checked
it and held — pytest reports the stale declaration itself — so losing one is
lost coverage like losing a passing cell, and gaining one is not a loss.
"""


@dataclass(frozen=True)
class Cell:
    """
    One cell of the matrix: its outcome, and how many distinct terms its
    strategy drew against the budget it was given.

    A cell that never reached its body has drawn nothing, so ``distinct``
    and ``budget`` are :obj:`None` rather than zero.

    >>> Cell("cat.Arrow.unitality", PASSED, distinct=20, budget=20)
    Cell(name='cat.Arrow.unitality', outcome='passed', distinct=20, budget=20)
    """
    name: str
    outcome: str
    distinct: int | None = None
    budget: int | None = None

    @property
    def counted(self):
        """
        Whether the cell recorded both of its numbers, which a cell that
        never reached its body has not, and neither has one whose test does
        not take the ``drawn`` fixture.

        >>> Cell("a", PASSED, distinct=5, budget=100).counted
        True
        >>> Cell("b", PASSED, distinct=5).counted
        False
        """
        return self.distinct is not None and self.budget is not None

    @property
    def exhausted(self):
        """
        Whether the cell drew fewer distinct terms than its budget allowed —
        a finite support, a filter rejecting most of one, a search that
        stopped early, or duplicates drawn from a support that is large.
        This run cannot tell these apart, so it is a reason to look at the
        cell's strategy, not a proof that a larger budget buys it nothing.

        An uncounted cell is not this, and not its opposite either: nothing
        is known about how hard its law was tried, which :func:`render`
        reports rather than comparing a number against :obj:`None`.

        >>> Cell("a", PASSED, distinct=5, budget=100).exhausted
        True
        >>> Cell("b", PASSED, distinct=100, budget=100).exhausted
        False
        >>> Cell("c", SKIPPED).exhausted
        False
        >>> Cell("d", PASSED, distinct=5).exhausted
        False
        """
        if self.outcome != PASSED or not self.counted:
            return False
        return self.distinct < self.budget


def classify(status, wasxfail=False):
    """
    The outcome of a cell, from the status pytest gives one of its phases
    and whether that phase carried an expected failure.

    >>> classify("skipped"), classify("skipped", wasxfail=True)
    ('skipped', 'xfailed')
    >>> classify("passed"), classify("passed", wasxfail=True)
    ('passed', 'xpassed')
    """
    if wasxfail:
        return XPASSED if status == PASSED else XFAILED
    return status


def exhausted(cells):
    """
    The passing cells whose strategy ran out of terms, worst first, so that
    the reader sees the emptiest support before the one that missed by one.

    >>> [cell.name for cell in exhausted([
    ...     Cell("a", PASSED, distinct=100, budget=100),
    ...     Cell("b", PASSED, distinct=20, budget=100),
    ...     Cell("c", PASSED, distinct=5, budget=100)])]
    ['c', 'b']
    """
    return tuple(sorted(
        (cell for cell in cells if cell.exhausted),
        key=lambda cell: (cell.distinct, cell.name)))


def stopped(baseline, cells, omitted=()):
    """
    The cells a baseline run checked and this one did not: checked there —
    passing, or xpassed and so checked all the same — and here skipped,
    declared broken, or gone from the matrix altogether.

    A cell that fails is not one of these — a failure reports itself — and
    neither is a cell the baseline had never checked. When ``omitted`` holds
    the static status of cells a ``fast`` run intentionally left out, each
    live outcome in ``cells`` overrides it, a :data:`DEFERRED` cell is not
    lost coverage, and one statically skipped, declared broken or absent
    from both still is.

    >>> was = [Cell("a", PASSED), Cell("b", PASSED), Cell("c", SKIPPED)]
    >>> now = [Cell("a", SKIPPED), Cell("c", PASSED)]
    >>> [(cell.name, cell.outcome) for cell in stopped(was, now)]
    [('a', 'skipped'), ('b', 'gone')]
    >>> [cell.outcome for cell in stopped([Cell("d", XPASSED)], [])]
    ['gone']
    >>> stopped([Cell("a", PASSED), Cell("b", PASSED)],
    ...         [Cell("a", PASSED)], [Cell("b", DEFERRED)])
    ()
    >>> [(cell.name, cell.outcome) for cell in stopped(
    ...     [Cell("a", PASSED)], [], [Cell("a", XFAILED)])]
    [('a', 'xfailed')]

    An omitted cell declared broken that the baseline xpassed was declared
    broken there too, so it is deferred rather than newly broken:

    >>> stopped([Cell("a", XPASSED)], [], [Cell("a", XFAILED)])
    ()
    """
    checked = {
        cell.name: cell.outcome for cell in baseline
        if cell.outcome in CHECKED}
    here = {
        cell.name: Cell(cell.name, DEFERRED)
        if cell.outcome == XFAILED and checked.get(cell.name) == XPASSED
        else cell for cell in omitted}
    here.update({cell.name: cell for cell in cells})
    now = (here.get(name, Cell(name, GONE)) for name in sorted(checked))
    return tuple(cell for cell in now if cell.outcome in STOPPED + (GONE, ))


def render(cells, baseline=None, omitted=()):
    """
    The lines the run prints about itself: the cells that cannot fail, and,
    against a baseline, the cells that stopped being checked. An empty
    reading says so rather than printing nothing, since a section that
    vanishes when it is clean is indistinguishable from one nobody ran.

    ``baseline`` is :obj:`None` when the run was given no baseline and empty
    when it was given one with nothing in it, which is what an unreadable
    artifact comes to: the two read differently and only the first is the
    reader's to fix.

    >>> print("\\n".join(render([
    ...     Cell("cat.Arrow.identity_typing", PASSED, distinct=5, budget=100),
    ...     Cell("cat.Arrow.unitality", PASSED, distinct=100, budget=100)])))
    1 of 2 passing cell(s) drew fewer distinct terms than the budget allowed:
      cat.Arrow.identity_typing: 5 distinct term(s) of 100 examples
    no baseline to compare against: pass --proptest-baseline to name one
    """
    passing = [cell for cell in cells if cell.outcome == PASSED]
    lines = []
    if unsettled := tuple(
            cell for cell in cells if cell.outcome == UNSETTLED):
        lines.append(
            f"{len(unsettled)} cell(s) started and never finished, so this "
            "run says nothing about their law(s):")
        lines += [f"  {cell.name}" for cell in sorted(
            unsettled, key=lambda cell: cell.name)]
    if not cells:
        lines.append("no cell of the matrix was collected at all")
    elif not passing:
        lines.append(
            f"no cell of the matrix passed, of {len(cells)} collected")
    else:
        uncounted = tuple(sorted(
            (cell for cell in passing if not cell.counted),
            key=lambda cell: cell.name))
        out_of_terms = exhausted(cells)
        if uncounted:
            lines.append(
                f"{len(uncounted)} of {len(passing)} passing cell(s) recorded "
                "no distinct-term count, so this run does not say how hard "
                "their law(s) were tried:")
            lines += [f"  {cell.name}" for cell in uncounted]
        if out_of_terms:
            lines.append(
                f"{len(out_of_terms)} of {len(passing)} passing cell(s) drew "
                "fewer distinct terms than the budget allowed:")
            lines += [f"  {cell.name}: {cell.distinct} distinct term(s) "
                      f"of {cell.budget} examples" for cell in out_of_terms]
        elif not uncounted:
            lines.append(
                f"every one of the {len(passing)} passing cell(s) drew a "
                "distinct term for each example it was given")
    if baseline is None:
        lines.append("no baseline to compare against: "
                     "pass --proptest-baseline to name one")
    elif not baseline:
        lines.append("the baseline names no cell to compare against")
    elif not (lost := stopped(baseline, cells, omitted)):
        checked = {cell.name for cell in baseline if cell.outcome in CHECKED}
        ran = {cell.name for cell in cells}
        deferred = len(checked & (
            {cell.name for cell in omitted if cell.outcome == DEFERRED} - ran))
        compared = len(checked)
        if deferred:
            lines.append(
                "every cell the baseline checked is still checked or "
                f"deferred ({compared - deferred} checked, "
                f"{deferred} deferred)")
        else:
            lines.append(f"every cell the baseline checked is still checked "
                         f"({compared} cell(s) compared)")
    else:
        lines.append(f"{len(lost)} cell(s) the baseline checked and this run "
                     "did not:")
        lines += [f"  {cell.name}: {cell.outcome}" for cell in lost]
    return lines


def dumps(cells):
    """
    The report as JSON, sorted by cell so that two runs diff line by line.

    >>> print(dumps([Cell("a", PASSED, distinct=1, budget=2)]))
    {
      "a": {
        "budget": 2,
        "distinct": 1,
        "outcome": "passed"
      }
    }
    """
    return json.dumps(
        {cell.name: {key: value for key, value in asdict(cell).items()
                     if key != "name"} for cell in cells},
        indent=2, sort_keys=True)


def loads(source):
    """
    Read a report back, dropping a cell whose entry is not a mapping of the
    fields :class:`Cell` writes, and raising :class:`ValueError` on a
    top-level value that is not an object at all: the file is an artifact a
    previous run uploaded, so a baseline we cannot parse must be *reported*
    by the suite that reads it rather than crash it, and `json` raises
    nothing at all for a valid `[]` or `null`.

    >>> loads(dumps([Cell("a", PASSED, distinct=1, budget=2)]))
    (Cell(name='a', outcome='passed', distinct=1, budget=2),)
    >>> loads('{"a": "passed", "b": {"outcome": "passed"}}')
    (Cell(name='b', outcome='passed', distinct=None, budget=None),)
    >>> loads("[]")
    Traceback (most recent call last):
     ...
    ValueError: a report is an object keyed by cell, not a list
    """
    if not isinstance(entries := json.loads(source), dict):
        raise ValueError(f"a report is an object keyed by cell, not a "
                         f"{type(entries).__name__}")
    return tuple(
        Cell(name, entry["outcome"],
             distinct=entry.get("distinct"), budget=entry.get("budget"))
        for name, entry in sorted(entries.items())
        if isinstance(entry, dict) and "outcome" in entry)
