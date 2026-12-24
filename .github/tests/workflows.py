"""Tests for what cancels a run of a workflow, or a job of one.

A concurrency group keeps one running and one pending run, and a newly
queued run cancels the pending one whatever ``cancel-in-progress`` says: a
workflow that lets every commit on main keep its run needs a group per
commit. One level down, ``fail-fast`` cancels the siblings of a job that
failed, which on main throws away the versions that were measuring the
commit.
"""

import ast
import json
import os
import pathlib
import re
import subprocess

import pytest
import yaml

GITHUB = pathlib.Path(__file__).resolve().parent.parent


class Context(dict):
    def __getattr__(self, name):
        value = self.get(name, {})
        return Context(value) if isinstance(value, dict) else value


def evaluate(expression, github):
    def value(match):
        code = match[1].replace("&&", " and ").replace("||", " or ")
        return str(eval(code, {
            "github": Context(github), "fromJSON": json.loads}))
    return re.sub(r"\$\{\{(.*?)\}\}", value, str(expression))


def versions(job, github):
    """The Pythons a job's matrix expands to, as the runner reads it."""
    return ast.literal_eval(
        evaluate(job["strategy"]["matrix"]["python-version"], github))


def push(sha):
    return {"workflow": "w", "event_name": "push", "ref": "refs/heads/main",
            "sha": sha, "event": {}}


def pull_request(sha):
    return {"workflow": "w", "event_name": "pull_request",
            "ref": "refs/pull/1/merge", "sha": sha,
            "event": {"pull_request": {"number": 1}}}


def dispatch(sha, run_id):
    return {"workflow": "w", "event_name": "workflow_dispatch", "sha": sha,
            "ref": "refs/heads/main", "run_id": run_id, "event": {}}


@pytest.fixture(
    params=["build", "benchmark", "lean", "proptest"])
def concurrency(request):
    with open(GITHUB / "workflows" / f"{request.param}.yml") as file:
        return yaml.safe_load(file)["concurrency"]


def test_every_push_to_main_has_a_group_of_its_own(concurrency):
    group = concurrency["group"]
    assert evaluate(group, push("a")) != evaluate(group, push("b"))
    assert evaluate(concurrency["cancel-in-progress"], push("a")) == "False"


def test_a_pull_request_supersedes_its_own_runs(concurrency):
    group = concurrency["group"]
    assert evaluate(group, pull_request("a")) == evaluate(
        group, pull_request("b"))
    assert evaluate(concurrency["cancel-in-progress"], pull_request("a"))\
        == "True"


def test_a_dispatched_proptest_run_never_cancels_a_push():
    """`proptest` is the only workflow on a dispatch, which fires on the
    commit a push already ran on."""
    with open(GITHUB / "workflows" / "proptest.yml") as file:
        group = yaml.safe_load(file)["concurrency"]["group"]
    assert evaluate(group, dispatch("a", 1)) != evaluate(group, push("a"))
    assert evaluate(group, dispatch("a", 1))\
        != evaluate(group, dispatch("a", 2))


@pytest.fixture
def build_jobs():
    with open(GITHUB / "workflows" / "build.yml") as file:
        return yaml.safe_load(file)["jobs"]


@pytest.fixture
def build_test(build_jobs):
    return build_jobs["test"]


def test_a_job_that_installs_graphviz_pins_its_image(build_jobs):
    """`ubuntu-latest` resolved to two images inside one run, and graphviz is
    not in the sources the Ubuntu 26.04 one ships, so a job that asks for it
    passed or failed by the image it landed on (#595)."""
    asks = [job for job in build_jobs.values() if any(
        str(step.get("with", {}).get("graphviz")).lower() == "true"
        for step in job["steps"])]
    assert len(asks) == 3
    assert all(job["runs-on"] != "ubuntu-latest" for job in asks)


def test_a_push_to_main_measures_every_python_of_its_matrix(
        build_jobs, build_test):
    """A job cancelled because a sibling failed is a version nothing
    measured, and the notebooks run on main and on no pull request: one red
    setup then left them run on none of them (#625). It costs nothing on a
    pull request, whose matrix is one version. The notebooks have a job of
    their own, on the versions main tests (#1169)."""
    assert len(versions(build_test, push("a"))) > 1
    assert build_test["strategy"].get("fail-fast") is False
    assert versions(build_test, pull_request("a")) == ["3.14"]
    notebooks = build_jobs["test-notebooks"]
    assert notebooks["strategy"].get("fail-fast") is False
    assert versions(notebooks, push("a")) == versions(build_test, push("a"))
    runs = "${{ %s }}" % notebooks["if"]
    assert evaluate(runs, pull_request("a")) == "False"
    assert evaluate(runs, push("a")) == "True"


def test_docs_preview_matches_read_the_docs(build_jobs):
    with open(GITHUB.parent / ".readthedocs.yaml") as file:
        python = yaml.safe_load(file)["build"]["tools"]["python"]
    docs = build_jobs["docs"]
    version = docs["env"]["UV_PYTHON"]
    build = next(step for step in docs["steps"] if step.get("name") == "Build")
    preview = build["env"]["READTHEDOCS"]
    assert docs["name"] == "docs (3.14)"
    assert evaluate(version, pull_request("a")) == python
    assert evaluate(preview, pull_request("a")) == "True"
    assert evaluate(version, push("a")) == "3.14"
    assert evaluate(preview, push("a")) == ""


@pytest.fixture
def proptest_job():
    with open(GITHUB / "workflows" / "proptest.yml") as file:
        return yaml.safe_load(file)["jobs"]["proptest"]


def test_proptest_retry_uses_the_original_plan(proptest_job):
    """A retry cannot refresh history or overwrite the first draw."""
    steps = {step.get("name"): step for step in proptest_job["steps"]}
    for step in ("Read trusted main runs", "Freeze the plan before testing",
                 "Archive the plan"):
        assert steps[step]["if"] == "steps.restore.outputs.found != 'true'"
    restore = steps["Restore this run's original plan"]
    assert restore["id"] == "restore"
    assert restore["if"] == "github.run_attempt != 1"
    assert '"$GITHUB_RUN_ID" -n search-plan -D search' in restore["run"]
    assert steps["Archive the plan"]["with"]["name"] == "search-plan"
    assert steps["Archive results even on failure"]["if"] == "always()"
    assert "--proptest-plan=search/plan.json" in (
        steps["Run property tests"]["run"])
    checkout = proptest_job["steps"][0]
    assert checkout["with"]["fetch-depth"] == 0


def test_proptest_summary(proptest_job, tmp_path):
    step = next(s for s in proptest_job["steps"]
                if s.get("name") == "Summarise property tests")
    assert step["if"] == "always()"
    summary = tmp_path / "summary"
    search = tmp_path / "search"
    search.mkdir()
    outcomes = {"known": "xfailed", "fixed": "xpassed", "holds": "passed",
                "new<A>": "failed", "timeout": "unsettled"}
    (search / "result.json").write_text(json.dumps(
        {"outcomes": outcomes, "retired": {"strategy<B>": ["6.0:AA=="]}}))
    run = subprocess.run(
        ["python3", GITHUB.parent / step["run"].split()[1]], cwd=tmp_path,
        env=dict(os.environ, GITHUB_STEP_SUMMARY=str(summary)),
        check=True, capture_output=True, text=True)
    assert "`search/plan.json`" in summary.read_text()
    for text, fold, name in (
            (summary.read_text(), "<details>", "new&lt;A&gt;"),
            (run.stdout, "::group::", "new<A>")):
        assert "holds" not in text
        assert text.index("1 failed") < text.index("🔴 Unexpected failure")
        assert text.index(name) < text.index("timeout") < text.index(fold)
        assert text.index(fold) < text.index("🟠 Expected failure")
        entries = {line.removeprefix("- ") for line in
                   re.sub(r"</?code>", "", text).splitlines()}
        assert "🟠 Expected failure: known" in entries
        assert "🔵 Unexpected pass: fixed" in entries
    assert "🟡 Retired: <code>strategy&lt;B&gt;</code>" in (
        summary.read_text())
    assert "🟡 Retired: strategy<B> 6.0:AA==" in run.stdout


@pytest.mark.parametrize("names, status", [
    ("", 0), ("search-plan", 0), ("search-result-1", 1)])
def test_proptest_restore(proptest_job, tmp_path, names, status):
    script = next(step["run"] for step in proptest_job["steps"]
                  if step.get("name") == "Restore this run's original plan")
    output = tmp_path / "output"
    stub = 'gh() { [[ $1 == api ]] && echo "$NAMES" || echo "$@"; }\n'
    run = subprocess.run(
        ["bash", "-ec", stub + script], capture_output=True, text=True,
        env=dict(os.environ, GITHUB_OUTPUT=str(output), NAMES=names,
                 GITHUB_RUN_ID="42", GITHUB_REPOSITORY="a/b"))
    assert run.returncode == status
    if names == "search-plan":
        assert "run download 42 -n search-plan -D search" in run.stdout
        assert output.read_text().strip() == "found=true"
    else:
        assert "download" not in run.stdout and not output.exists()


def test_proptest_collect_changed_modules_step(proptest_job, tmp_path):
    """The `Collect changed modules` step records changed `discopy/` paths
    between base and head into `PROPTEST_CHANGED_MODULES`."""
    step = next(
        s for s in proptest_job["steps"]
        if s.get("name") == "Collect changed modules")
    assert step["shell"] == "bash"

    def git(*args):
        return subprocess.run(
            ["git", *args], cwd=tmp_path, check=True,
            capture_output=True, text=True).stdout.strip()

    git("init", "-b", "main")
    git("config", "user.email", "test@example.com")
    git("config", "user.name", "Test")
    (tmp_path / "discopy").mkdir()
    (tmp_path / "discopy" / "cat.py").write_text("x = 1\n")
    (tmp_path / "README.md").write_text("hi\n")
    git("add", ".")
    git("commit", "-m", "base")
    base = git("rev-parse", "HEAD")

    (tmp_path / "discopy" / "cat.py").write_text("x = 2\n")
    (tmp_path / "discopy" / "biproduct.py").write_text("y = 1\n")
    (tmp_path / "README.md").write_text("changed\n")
    git("add", ".")
    git("commit", "-m", "head")
    head = git("rev-parse", "HEAD")

    github_env = tmp_path / "github_env"
    github_env.write_text("")
    env = dict(os.environ, BASE_SHA=base, HEAD_SHA=head,
               GITHUB_ENV=str(github_env))
    subprocess.run(
        ["bash", "--noprofile", "--norc", "-eo", "pipefail", "-c",
         step["run"]],
        cwd=tmp_path, env=env, check=True)
    assert github_env.read_text().strip() == (
        "PROPTEST_CHANGED_MODULES=discopy/biproduct.py,discopy/cat.py")
    github_env.write_text("")
    env.update(GITHUB_EVENT_NAME="push", BASE_SHA="0" * 40)
    subprocess.run(["bash", "-eo", "pipefail", "-c", step["run"]],
                   cwd=tmp_path, env=env, check=True)
    assert github_env.read_text().strip() == "PROPTEST_CHANGED_MODULES="
