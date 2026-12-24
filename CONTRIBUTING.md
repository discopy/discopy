# Contributing

~~Let no one enter who does not know geometry.~~
*Let everyone enter and teach them category theory.*

Thank you for considering contributing to DisCoPy, we're so excited to have you here! If you got this far, you are already part of a new generation of engineers, scientists and mathematicians making equations and programs free of the one-dimensional cave in which they are being chained.

This is an open source project which started as part of [two PhD theses](https://docs.discopy.org/en/main/extra/papers.html#phd-theses) i.e. we come from academia and we are always enthusiastic about sharing ideas and their implementations.

Please read the [STYLE.md](STYLE.md) for guidelines which encapsulate some our coding philosophy.

## Make a first contribution

Every bit of contribution will be cherished however big or small, in particular you can:

- [Report bugs](#report-bugs)
- [Add documentation](#add-documentation)
- [Request features](#request-features)
- [Review pull requests](#review-pull-requests)

If you're unsure where to begin, we suggest you start with one of our tutorial notebooks e.g. [What is a diagram?](https://docs.discopy.org/en/main/notebooks/diagrams.html)
If you're looking for some inspiration on potential applications of string diagrams and category theory, you could try reading:

- the publications of the [Compositionality](https://compositionality.episciences.org/browse/volumes) journal
- the Applied Category Theory proceedings e.g. [dblp:eptcs429](https://dblp.org/db/series/eptcs/eptcs429.html)
- this list of papers at the intersection of [Category Theory ∩ Machine Learning](https://github.com/bgavran/Category_Theory_Machine_Learning)

If you want any guidance whatsoever, don't hesitate to reach out on [Discord](https://discopy.org/discord) or [open an issue](https://github.com/discopy/discopy/issues/new) even if it's to ask a simple question.

## Get started

DisCoPy uses [uv](https://docs.astral.sh/uv/).

The first step is to clone DisCoPy and install the default development environment:

```shell
git clone https://github.com/discopy/discopy.git
cd discopy
uv sync
```

`uv sync` installs the package with the `dev` group (testing and linting tools), the default
set in `[tool.uv]`; `uv sync --no-dev` installs the bare package. Add more groups with
`uv sync --group <name>`:
- `tensor`: the contraction engines opt_einsum, quimb and cotengra
- `quantum`: quantum computing dependencies
- `lambek`: natural language processing libraries, PyTorch included for the neural parser
- `photonic`: the dependencies of `discopy.photonic` (photonics, ZX, tensor contraction)
- `notebooks`: marimo, IPython and a Jupyter kernel to run the notebooks, with anywidget to show diagrams as widgets
- `manim`: [manim](https://www.manim.community), to animate a rewrite with `Rewrite.to_manim`,
  which builds against the cairo and pango headers (`apt install libcairo2-dev libpango1.0-dev`)
- `docs`: for generating the documentation
- `all`: every group above, which CI's test job installs

Since dependency groups are not standard, `tensor`, `quantum`, `lambek`, `photonic`, `notebooks`, `manim` and `docs`
are also optional dependencies (`pip install -e '.[quantum]'`). There is no `dev` or `all`
extra: the `test` extra bundles `quantum`, `lambek`, `photonic` and `notebooks` with the test
tools, without egglog, ruff, ty or pytest-benchmark.

## Run the unit tests

After cloning the repository, you should check you haven't broken anything by running the test suite.
`uv sync` is enough for the suite; `uv sync --group all` adds every extra dependency for the
full suite.

```shell
uv sync --group all
uv run pflake8 discopy
uv run pylint discopy  # CI runs it on main only
uv run ruff check discopy
uv run ty check --exit-zero-on-warning
uv run --with vulture==2.16 vulture
uv run coverage run -m pytest -n auto
uv run coverage combine
uv run coverage report -m
```

`-n auto` runs the suite on one [pytest-xdist](https://pytest-xdist.readthedocs.io) worker
per core, as CI does, and `patch = ["subprocess"]` in `pyproject.toml` lets coverage follow
the workers, so `coverage combine` merges their data before the report; drop `-n auto` to
debug a test serially. A test that takes four seconds or more is marked `slow`, and a pull
request runs `-m "not slow"`. CI runs the slow tests, the notebooks and Python 3.12 and 3.13
on `main`; a pull request runs unit tests on 3.14 alone. The property matrix samples laws and
categories. Put a regression that must run every time in a unit test or the corpus.

Without the extras installed, run `uv run pytest --skip-extra` to skip what needs them.
A test that needs an extra says so with `pytest.importorskip`. A doctest that needs one marks
an example `# doctest: +EXTRA`, usually its import line, e.g.
`>>> from sympy.abc import phi  # doctest: +EXTRA`, and `--skip-extra` then skips the whole
docstring. A module whose import itself needs an extra goes in `UNIMPORTABLE` in
`test/plugin.py`, and a package goes in `UNIMPORTABLE_PACKAGES`.

CI also runs every marimo notebook in `docs/notebooks/` but those of `UNEXECUTED` below on
each commit of `main`, not on a pull request, and fails if a cell errors.
The pull request preview uses the rendered notebooks from `main` when available,
unless the pull request changes `docs/notebooks/`. In that case it shows the
new sources without outputs, as `DISCOPY_SKIP_NOTEBOOKS=1` does locally. With the
`all` group synced, run `uv run python docs/export_notebooks.py --check`, adding notebook names
(e.g. `qnlp` or `photonic/bose_hubbard`) to check only those (a name that matches no notebook
fails the command) and `--jobs N` to run N at a time.
A notebook that a tracked bug breaks is listed in `KNOWN_BROKEN` in that script with its issue,
and `--check` expects it to fail: it fails when such a notebook executes, so the entry is
removed once its bug is fixed. A notebook listed in `UNEXECUTED`, e.g. the old Optyx
README `photonic/readme_example`, runs only when named: neither `--check` nor the docs build runs
it, and its page shows its cells without outputs. Each notebook runs from its own directory on the `discopy`
of the script's own tree, so a git worktree checks its own code, not the main checkout's
editable install.

`coverage report` fails below the `fail_under` of `pyproject.toml`, measured on `discopy/`
alone: without the extras the local number is lower, and CI's `Coverage` step is the gate.

A sandboxed environment can block some of the extras outright (e.g. no network access to fetch
the `torch`/`pytket` wheels, no `graphviz` binary), so `--skip-extra` may still leave a fixed set
of environment-only failures that look identical to a real regression. Diff the failure set
against the same command run on the merge base rather than guessing: what's new is a regression
candidate to investigate — your change, a flake, or the environment — and what was already failing
there is pre-existing, not introduced by your change, though whether either one's cause is the
sandbox or a latent bug is a separate question to chase down. CI on the pushed branch is the
authority on the real suite: claim local green only for the checks you actually ran locally.

`pylint` fails on any unused import, variable or argument, and on a score below the
`fail-under` of `.pylintrc`, 9: fix the finding, or disable the message on that line with the
reason. CI runs it on `main` after a merge, not on a pull request, since it takes some five
minutes and its score moves by a few hundredths with the order it reads the modules in
([#547](https://github.com/rel-int/discopy-next/issues/547)); ruff's `F` rules catch the
unused imports and variables on every pull request, but not unused arguments, which only
pylint catches. A law stated with
`@axiom` is an `Axiom`, a `classmethod`, which pylint reads as one with no plugin; `.pylintrc`
declares the `category` member a `NamedGeneric` subscript sets and lets `hypothesis.strategies`
be imported inside a method, where a strategy is built, so that the package never imports it; a
category of messages the code is not going to follow is disabled there with its reason, as
`cyclic-import` is: the package imports every module. CI lints on Python 3.14 only, and
pylint's score can differ slightly between Python versions, so measure the score against
`fail-under` on 3.14: `uv sync --group dev --python 3.14` then `uv run pylint discopy`.

`ruff check` and `ty check` gate on every rule `main` passes. The rules `main` still breaks are
listed in `pyproject.toml`, ruff's under `ignore` and ty's as `"warn"`, which ty prints without
failing under `--exit-zero-on-warning`: the pull request that fixes the last instance of one removes it from the list, so that
the list only shrinks.

`vulture` fails on code that nothing in `discopy/`, `test/`, `proptest/`, `docs/` or
`benchmark/` uses, configured in `pyproject.toml`'s `[tool.vulture]`: delete it, or use it. A
law decorated `@axiom` counts as used, since the property matrix reads it, and so does a rule
decorated `@rule`, which the strategies and `discopy.lean` read.
`.github/vulture_whitelist.py` holds what it found when it began, a mix of dead code and names
read dynamically, e.g. the `draw_*` methods of a drawing backend: an entry leaves the list with
the code it names, so that, as with ruff's `ignore`, the list only shrinks. A name read only
dynamically goes there, with a comment saying who reads it: adding one is a decision a
reviewer reads, which is why the check does not forbid it.

A change under `.github/` is checked by [actionlint](https://github.com/rhysd/actionlint),
`uv run pflake8 .github` and `uv run --with pyyaml pytest --import-mode=importlib .github/tests/*.py`.

## Run the property tests

The Hypothesis property matrix lives in `proptest/`, outside
pytest's default `testpaths`. It checks the categories of `discopy.photonic`
too, which `proptest/conftest.py` imports, so it needs the `photonic` group.
Run them explicitly:

```shell
uv sync --group photonic
uv run pytest proptest/ -n auto -p no:benchmark -v
```

The cells of the matrix are independent, so `-n auto`
([pytest-xdist](https://pytest-xdist.readthedocs.io)) runs them on all
cores (`-n logical` on every vCPU, which is what CI uses, where cores and
vCPUs differ), with `-p no:benchmark` unloading the benchmark plugin that is
incompatible with it; drop both to run serially, e.g. when debugging a
single cell.

Every cell of the matrix is one axiom of one category, named
`<module>.<Category>.<law>`, so pytest's own `-k` selects cells for
shorter, targeted tests.

```shell
uv run pytest proptest/ -k unitality -v
uv run pytest proptest/ -k 'Arrow and not dagger'
```

Each law is stated once as a sequent, e.g. `cat.Arrow.unitality`
quantifies over objects `A`, `B` and a morphism `f: Hom[C1, A, B]`, and
its cell draws those arguments from the strategy of the category and
checks the `Equation` it returns: how a law is stated, and how a category
declares one failing, inapplicable or holding modulo a quotient, is the
documentation of [`discopy.testable`](discopy/testable.py).

A cell is skipped when its axiom declares that the structure does not
apply, and xfailed when the law is declared broken, each carrying its
reason. A broken law raises only on a counterexample, so a cell whose
search finds none, e.g. once the law is fixed, passes unexpectedly: pass
`-rsxX` to list the skips, xfails and unexpected passes with their
reasons, and `-x` to stop at the first genuine failure.

`HYPOTHESIS_PROFILE` selects `dev` (100 examples), `full` (20), `explore`
(1,000) or `fast` (50, one cell per declaration plus the modules in
`--proptest-changed`). Local runs use `.hypothesis/examples`. The `shared`
profile also reads a legacy `hypothesis-example-db` artifact with `GITHUB_TOKEN`
from `HYPOTHESIS_GITHUB_REPOSITORY` (default `discopy/discopy`). For this
repository's CI use the saved plan below.

```shell
HYPOTHESIS_PROFILE=explore uv run pytest proptest/ -n auto -p no:benchmark
```

`Axiom.falsify` searches for a shrunk counterexample to a law on demand,
raising `NoSuchExample` when it finds none, which is how a failing cell
becomes a concrete term to debug in a REPL: call
`<Category>.<law>.falsify()` on the category that breaks the law, then
inspect the sides of the `Equation` the axiom returns on the arguments it
hands back.

### What the matrix checked

A green cell says the law held on the terms its strategy drew, which is
weaker than the law holding. Every run of the matrix therefore ends with a section saying
what it actually checked, and every line of it is a report rather than a
gate:

- **the cells that cannot fail**, i.e. those that drew fewer distinct terms
  than the budget allowed. `matrix.Matrix[int].copy_counitality`
  quantifies over one object and `abc.Nat.strategy` samples the numbers up
  to three, so it draws four terms under `full`'s twenty examples and the
  same four under `explore`'s thousand: it is green about copying zero to
  three wires and says nothing about the law at four. A finite support is
  not a bug — knowing which cells have one is what stops a passing cell
  being read as evidence a fix is right.
- **the cells a baseline checked and this run did not**, named with
  `--proptest-baseline`. A law skipped as inapplicable or declared broken is
  as green as one that held, so a change that stops checking a law reads
  exactly like one that keeps it. `--proptest-report` writes the report a
  later run reads:

```shell
uv run pytest proptest/ --proptest-report=report/proptest-report.json
uv run pytest proptest/ --proptest-baseline=report/proptest-report.json
```

Compare whole runs: `-k` and `-m` deselect cells, and a deselected cell is
one the baseline checked and this run did not, which is true and unhelpful.
A run that collected no cell at all still reports, as long as a baseline or a
report was asked for — a matrix that collects nothing is the largest loss
there is — and a cell that started and never finished is reported as unsettled
rather than passing, since a passing setup is not a law holding. A baseline that cannot be read is named and skipped rather than
failing the run that asked for it, since it is an artifact an older run
uploaded.

A test of the matrix carries `pytest.mark.cell`, which is what the report
keys on: `proptest/test_report.py` holds the suite's unit tests of its own
reading, and those are parametrised too.

### Replay a CI search

The `proptest` check targets five minutes per pull request, ten per `main`
push or dispatch and an hour nightly. It reserves time for collection and
shrinking, then pays for the corpus, strategy checks, all other non-matrix
tests and saved counterexamples first, which warns when they exceed the
budget. A fifth of what is left searches laws declared broken that saved
no counterexample, so that a fixed law shows up as an unexpected pass within
a few runs. A cell with no cost on record is charged the mean of its kind in
history. The plan spends the remaining worker-seconds in five turns: law first, category
first, new and changed cells, least recently checked, uniform. Each cell
gets its own seed from the PR number, commit SHA or UTC date and its pytest
id. The plan fixes the draw before workers start. A timeout fails the job:
it allows twice the budget plus a minute, since some GitHub runners are 1.8
times slower than the ones whose costs the plan reads.

`result.json` counts live cells checked even if the job later fails. It also
reports their union with coverage from the previous twelve main runs. Only
successful pushes and schedules on `main` update shared coverage and costs. The plan
lists removed cells and newly skipped or broken declarations. A deferred
cell remains in the inventory without an outcome. Even a green PR can miss
a bug that the next search finds.

Failed runs also contribute Hypothesis replay blobs. A PR reads its own
previous failure as well, but never writes shared history. A new failure
blocks the check. Keep a lasting regression in the corpus: replay blobs
depend on the Hypothesis version and strategy, and artifacts expire.
The plan drops, with a warning, the saved counterexamples of a cell that is
now skipped or gone. A blob that no longer decodes, e.g. once a pull request
changes a strategy, is retired: the run warns, searches the cell as usual
and lists the blob under `retired` in `result.json`, which takes it out of
the history of later runs.

On the same checkout with CI's Python and locked dependencies, download
the `search-plan` artifact. A GitHub retry restores it automatically. If a
run failed before archiving a plan, the retry creates the first plan. The
`search-result-<attempt>` artifact includes the shrunk examples by node id
under `failures` in `result.json`. To repeat the search without any history:

```shell
gh run download "$RUN_ID" -n search-plan -D search
PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 HYPOTHESIS_PROFILE=full \
    uv run pytest proptest/ -n logical -p no:benchmark --proptest-plan=search/plan.json
```

### The corpus

The strategies draw the terms their authors thought of. `proptest/corpus/`
holds terms they draw rarely or never, written by hand or by a language model,
e.g. boxes that share a name or carry `data`, bubbles, traces of several wires
and feedback with a memory of several wires. A module there,
one per module of `discopy`, defines `CORPUS`, mapping a category to the name
of one of its laws and that to entries keyed by what each one probes. An entry
is a thunk returning the arguments of the law by name, with the type variables
its boundaries do not show, e.g. the memory `M` of a trace; a variable of
sort `Atom` must be one wire:

```python
from discopy.symmetric import Box, Diagram, Ty

k = Box("k", Ty("x", "y", "z"), Ty("x", "y", "z"))

CORPUS = {Diagram: {
    "hypergraph_section": {
        "a trace of two wires, right": lambda: {"f": k.trace(2)},
    },
}}
```

`proptest/test_corpus.py` replays every entry, with no search and no model
call, so it runs the same on every pull request:

```shell
uv run pytest proptest/test_corpus.py -p no:benchmark
```

An entry whose arguments do not have the types the law asks for, or that the
law assumes away, e.g. a non-identifier name for `str_transparency`, fails as
a bad entry rather than a counterexample. To grow the corpus, give a model, or
an agent session that opens a pull request, the signature of a law and its
`Axiom.canonical` equation, and ask for arguments of shapes the strategy does
not draw. An entry that refutes a law is filed as an issue and the law declared
`failing`; a family of entries the strategy keeps missing becomes a rule or a
strategy, so that Hypothesis draws and shrinks it itself.

## Run the benchmarks

`benchmark/test_composition.py` reproduces the scaling experiments of
arXiv:2105.09257 for `Diagram` and `Hypergraph`, with analogous `Map` cases;
`benchmark/test_conversion.py` covers conversions between all three,
`benchmark/test_zx.py` races `quantum.zx.Hypergraph.full_reduce` against PyZX's,
skipped without PyZX: run it with `uv run --with "pyzx==0.10.7"`, as the
workflow does, and `benchmark/test_egraph.py` replays the 50 e-graphs of
`benchmark/data/egraph-traces` through `egraph.Builder` and the bookkeeping
of the search that grew them, and the small ones through the pure `EGraph`.
It also matches each trace with its two-box pattern of the most matches, on
the builder and on the pure `EGraph`, and saturates `+` under associativity
and commutativity on four to seven leaves (eight in the full tail) on the
builder, and on four and five by the pure rounds of `EGraph.step`.
They live outside `testpaths`, so run them explicitly. Results are keyed by
suite (`composition`, `conversion`, `zx` or `egraph`), family
(representation, conversion, implementation or operation), case (workload)
and size `n`. Each data point is a declarative
[`pytest-benchmark`](https://pytest-benchmark.readthedocs.io) test; the fixture
owns timing (CPU clock and GC disabled) and automatically calibrates rounds
and iterations for each workload.

```shell
mkdir -p benchmark-results
# small/medium sizes (the default); add BENCH_FLAGS=bench:full for the heavy tail
uv run --with "pyzx==0.10.7" pytest benchmark/ -v \
    --benchmark-json=benchmark-results/bench.json
# render the scaling tables + log-log plots (polars + matplotlib)
uv run python benchmark/report.py benchmark-results/bench.json
```

`report.py` writes `NAME-results.md` and `NAME-scaling.svg` for each
`benchmark/test_NAME.py`. To compare two runs made sequentially on the same
machine, pass the base run when rendering the head:

```shell
uv run python benchmark/report.py benchmark-results/head.json \
    --base benchmark-results/base.json --threshold 0.25
```

It joins the runs on `(suite, family, case, size)` and computes the raw change
`head / base - 1`. It writes `comparison.md`, listing the regressions and
speedups larger than the threshold. A regression is reported, never fatal: the
exit code is non-zero only when the comparison itself fails, e.g. when the two
runs share no measurement. Both runs must use the same benchmark sizes and
machine; there is no cross-machine normalisation. The report counts the
measurements present in only one of the two runs.

The `benchmark` GitHub workflow benchmarks two commits on the same runner and
compares them: on `main` the commit pushed against the branch as it was before
the push, on a pull request labelled `benchmark` the head commit against its
merge base with the target branch. `main` runs the full size tail, a pull
request the default sizes; a manual dispatch has nothing to compare against
and only measures its own commit. Every run uploads the report of its head commit -- the raw
`bench.json`, the Markdown tables and the SVG plots -- writes the comparison to
the job summary, and raises a warning annotation, never a failure, when a
measurement regresses. A pull request run also posts or updates a comment with
the important regressions and speedups.

## Run the Lean proofs

`discolean/` is a [Lake](https://lean-lang.org/doc/reference/latest/Build-Tools-and-Distribution/Lake/)
package built on [Mathlib](https://github.com/leanprover-community/mathlib4),
its library `DisCoLean` holding the categories of `discopy.abc` compiled to
Lean, a model of `egraph.partition`, the pure `EGraph` (`merge`, `add`,
`rebuild`) and the `Builder`, one of the diagrams of `monoidal.Diagram`, and
one of the terms of `cat` and `monoidal`, and the qubit ZW calculus over a commutative ring, with theorems proved on each, see its [README](discolean/README.md). It needs
the Lean of `discolean/lean-toolchain`, which is that of the Mathlib it
requires, and lives outside the Python package, outside the wheel and outside
`testpaths`, so run it explicitly:

```shell
cd discolean
lake exe cache get         # Mathlib's oleans, instead of building it
lake build                 # the proofs and the `oracle` executable
lake env lean Audit.lean   # no `sorry`, no axiom beyond the three standard ones
cd ..
uv run pytest discolean/test_oracle.py discolean/test_monoidal.py -s
```

`discolean/DisCoLean/ABC.lean` is generated by `python -m discopy.lean` from
the classes of `discopy.abc`: regenerate it after changing them,
`uv run python -m discopy.lean > discolean/DisCoLean/ABC.lean`, and
`test/lean.py` fails until you do. The files of `discolean/DisCoLean/` mirror
the modules of `discopy/`, e.g. `DisCoLean/Monoidal/Diagram.lean` for
`monoidal.Diagram`, and each file of `discolean/DisCoLean/Statements/` restates
the definitions and the main theorems of one of them, except `English.lean`,
which restates the English sentences of `discopy.lambek.abstract`. The last command is the differential test: Hypothesis draws cases,
the `oracle` answers them in one run and each answer is compared with the
Python's; it is skipped when the binary is not built. `ORACLE_EXAMPLES` sets
the number of cases per seed (2,000 by default) and `ORACLE_SEEDS` the seeds
(`0` by default), e.g. `ORACLE_EXAMPLES=17000 ORACLE_SEEDS=0,1,2`. The `lean`
GitHub workflow runs all four on `main` and on a pull request touching
`discolean/`, `discopy/abc.py`, `discopy/lean.py`, `discopy/testable.py`,
`discopy/lambek/abstract/`, `discopy/egraph.py`, `discopy/monoidal.py`,
`discopy/cat.py`, the traces of the benchmark with their loader
`benchmark/test_egraph.py`, which the test replays, or what installs the
environment.

## Build the docs

You can build the documentation locally with [sphinx](https://www.sphinx-doc.org/en/master/):
You'll need [graphviz](https://graphviz.org/) installed as an external dependency not managed by `uv` (e.g. `apt install graphviz`), as CI and Read the Docs install it.

```shell
uv sync --group docs
uv run sphinx-build -j auto docs docs/_build/html
```

You do not need to build them to see what a pull request changes: the `docs`
job of the `build` workflow builds them and uploads them as the `docs`
artifact, which you can download. The required check keeps its name `docs (3.14)`
but uses Python 3.12 on pull requests to match Read the Docs. Upstream, Read the Docs
also builds every pull request, the marimo notebooks included, and its check
links to the preview at
`https://discopy--<number>.org.readthedocs.build/en/<number>/`; this repo's
Read the Docs project (`discopy-next`) does not build pull requests.

## Build without uv

The project uses the `setuptools` PEP 517 build backend, with its version read from git by `setuptools-scm`, so package builds work from standard Python tooling.
If you do not use `uv`, create a virtual environment and install the relevant extras manually:

```shell
python -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[test]'
python -m pip install 'ruff == 0.14.0' 'ty == 0.0.69'
```

Then run:

```shell
pflake8 discopy
pylint discopy
ruff check discopy
ty check --exit-zero-on-warning
coverage run -m pytest
coverage report -m
```

To build distributions without uv:

```shell
python -m pip install build
python -m build
```

## Add a changelog entry

Every user-facing change adds a fragment to [`changelog.d/`](changelog.d/), one file per
entry, rather than a line of [CHANGELOG.md](CHANGELOG.md), so that two pull requests never
conflict on it. A fragment is `changelog.d/<slug>.<section>.md`: `<slug>` is the name of the
branch in lower case, `/` and `.` read as `-`, and `<section>` one of `added`, `changed`, `deprecated`, `removed`,
`fixed`, or `project` for the repo's own tooling and process (Keep a Changelog's headings). A
second entry in the same section is `<slug>.<section>.2.md`; two branches of the same name
conflict on their fragment, and the second renames its own. Its text is the bullet without
its `- `, citing the pull request as an inline link, `[next#N](https://github.com/rel-int/discopy-next/pull/N)`
for rel-int/discopy-next, `[#N](https://github.com/discopy/discopy/pull/N)` for
discopy/discopy, e.g. `changelog.d/amp-qp-layout.added.md`:

```markdown
`discopy.drawing.optimiser`, a layout by quadratic programming
([next#688](https://github.com/rel-int/discopy-next/pull/688)).
```

The `changelog` workflow fails a pull request that changes `discopy/` and adds no fragment,
and one that adds a fragment named otherwise; label the pull request `no-changelog` when
nobody using DisCoPy would notice the change.

## Record a design decision

A design decision, i.e. a ruling on how the library is shaped rather than a fix or a feature, gets
one [architecture decision record](docs/adr/index.md) in `docs/adr/`, named
`YYYY-MM-DD-<slug>.md` after the day it is accepted, in the pull request that makes the change.
The changelog says what changed; the record says why, and a decision that reverses it supersedes
it with a new one. A record has no number on this repo: it gets one when it is sliced upstream.

## Release a version

Before tagging, compile the fragments into a section of [CHANGELOG.md](CHANGELOG.md) for the
new version with [towncrier](https://towncrier.readthedocs.io), configured in
`pyproject.toml`, which deletes them, and commit both:

```shell
uvx towncrier build --version X.X.X --draft  # read it first
uvx towncrier build --version X.X.X --yes
```

New versions (tag with 'X.X.X') of the package are released on [PyPI](https://pypi.org/project/discopy/) using `uv publish`.
You should run the following commands from a clean clone of the repo:

```shell
git tag X.X.X
git push origin --tags
uv build
uv publish
```

Finally, [create a release](https://docs.github.com/en/repositories/releasing-projects-on-github/managing-releases-in-a-repository#creating-a-release) for the newly created tag, using the
matching section of [CHANGELOG.md](CHANGELOG.md) as its description.

## Report bugs

We try our best to keep DisCoPy as close as possible to the mathematics but as any Python package it mostly likely contains bugs.
If you happen to find one, please [open an issue](https://github.com/discopy/discopy/issues/new) with your best attempt at describing what the problem is and how to reproduce it.

## Add documentation

We would be thrilled to welcome contributions in the form of examples, tests, notebooks, etc.
We are also keen to hear if you spot any part of the documentation that you suspect is broken, outdated or plain wrong.

Every public function or class a pull request adds to `discopy/` shows itself in a doctest,
an example in its docstring, and so does a public method it adds to a class that was already
there; the methods of a new class are shown by the class's own doctest, and a law decorated
`@axiom` by the property matrix. The `doctests` workflow fails a pull request otherwise:
label it `no-doctest` when a name has nothing to show, e.g. a backend hook. To see how much of
a module shows itself, run `python3 .github/scripts/doctest_coverage.py --report $(git ls-files 'discopy/*.py')`,
which lists the subpackages too.

We use the following convention so that documentation images are generated and compared against a baseline when running doctests:

```
Example
-------
>>> X, Y, Z, W = Ty("X"), Ty("Y"), Ty("Z"), Ty("W")
>>> f0, f1 = Box("f0", X, Y), Box("f1", Z, W)
>>> (f0 @ f1).draw(doctest="docs/_static/monoidal/tensor-example.svg")

.. image:: /_static/monoidal/tensor-example.svg
    :align: center
```

If the image already exists, drawing the example checks it against the
committed baseline and raises an error when they differ. To update an image,
delete its baseline so the next run regenerates it, or set
`discopy.config.OVERRIDE_DOCTEST_IMAGES = True` before running the tests, in
which case `doctest=` behaves like `path=` and just overrides the images.
Commit the regenerated images just like any other test change, otherwise
the CI won't pass. A plain `draw(path=...)` just saves the drawing,
overwriting any existing file.

### Animate with manim

`Rewrite.to_manim` checks the scene code rather than the pixels of the gif.
[`discopy.manim`](discopy/manim.py) records the style and points of each part
of every frame as pure manim code that runs without DisCoPy. Commit that
code beside the gif with the extension `.py`, as the baseline for the test:

```
>>> from discopy.monoidal import Box, Interchanging, Ty
>>> s0, s1 = Box("s0", Ty(), Ty()), Box("s1", Ty(), Ty())
>>> loop = Interchanging(s0, s1, left=True)\
...     >> Interchanging(s1, s0, left=True)
>>> scene = loop.to_manim(run_time=2,  # doctest: +EXTRA
...     doctest="docs/_static/rewrite/eckmann-hilton-manim.gif")

.. image:: /_static/rewrite/eckmann-hilton-manim.gif
    :align: center
```

The example raises an error with the diff when the baked code differs from
the `.py`. It compares point coordinates rounded to hundredths of a unit
at each frame. It renders the gif from that code, at 15 frames a second and
480p, only when the gif is missing or when it writes the `.py`: when the
`.py` is missing, or when `discopy.config.OVERRIDE_DOCTEST_IMAGES` is
`True`. So to regenerate a gif, delete its `.py`, or set the flag, run the
doctest and commit both files. manim is pinned in `pyproject.toml`, so that
the same code renders the same gif; a change to manim's version or to the
gif encoder leaves the code as it was, and is followed by setting the flag.
The check needs manim, which CI's test job installs, and the example is
skipped by `--skip-extra`.

A test checks the movie of a step with `assert_movie` of
`test/fixtures/manim.py` against `test/fixtures/manim/<name>.py`, which
holds every frame, so that what DisCoPy draws between the ends of a move,
e.g. a simulation, is checked too. To regenerate it, delete it, or set
`discopy.config.OVERRIDE_DOCTEST_IMAGES = True`, run the test and commit the
`.py`.

## Request features

DisCoPy has the ambition to cover all of applied category theory.
If you are unsure what that can mean you could read [What is applied category theory?](https://www.appliedcategorytheory.org/what-is-applied-category-theory/) or [From quantum foundations via natural language meaning to a theory of everything](https://arxiv.org/abs/1602.07618).

If there's a particular feature needed for your application, we can probably guide you through how to implement it.
If your request is for some general abstract nonsense that can be used throughout many applications, we're also keen to hear about it.

## Review pull requests

We take our pull request reviews to the same level of rigour and courtesy as our academic peer reviews.
That is, we do our best to make sure that critical parts of the reasoning / implementation are correct but we also know there can be a next PR / paper fixing our mistakes.

## LLM guidelines

We accept contributions from large language models so long as they are explicitly indicated as such and authored under a GitHub handle separate from the human who prompted them, so that authorship stays traceable.
Each LLM handle is clearly linked to the one human who runs it, and that human must never publish under their own personal handle what should go through it instead: this way, a human can review their own agent's pull requests directly on GitHub without it looking like they are talking to themselves.
The resulting pull request needs to be approved by at least one human other than that prompter, in addition to any other review it requires.
The [RULES.md](RULES.md) bind every agent working on a branch or pull request in this repo; they define the checkbox mutex and append-only shared-branch protocol.
Use our [AGENTS.md](AGENTS.md) in your prompts so that the model has enough context to give quality results.

LLMs have shifted the bottleneck of software development from writing code to reviewing it, please ensure that your AI assistants save more human time than they require to supervise them.
In particular, AI contributions should be small (a thousand lines is a red line not to cross lightly) and well-planned (delegate the execution not the design).

One specific guideline for PR descriptions: it's fine to have the detailed list of changes LLM-generated but the high-level description should be either a) written by a human, b) linking to a human-written prompt or c) quoting a human's prompt verbatim.
