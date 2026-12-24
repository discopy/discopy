"""Tests for the steps that install packages with apt, run as GitHub runs them.

A step downloads its packages against a clock, since a mirror can hang, and
that clock once covered dpkg too: a slow download left it two seconds, it was
killed while it configured Graphviz, and the retry of the step then failed
with ``dpkg was interrupted`` (#836). Each test runs the shell of a step with
``sudo``, ``timeout`` and ``apt-get`` standing for the real ones: ``apt-get``
logs its arguments and whether a ``timeout`` runs it, and fails the calls
the test names by their rank. An input of the setup action is ``true``, the
case in which its step runs.
"""

import os
import pathlib
import subprocess

import pytest
import yaml

GITHUB = pathlib.Path(__file__).resolve().parent.parent
FAKES = {
    "sudo": 'exec "$@"',
    "timeout": 'shift\nCLOCK=clock exec "$@"',
    "apt-get": 'echo "${CLOCK:-free} $*" >> "$LOG"\n'
               'case " $FAIL " in *" $(($(wc -l < "$LOG"))) "*) exit 100\n'
               'esac'}


def apt_steps():
    """ The steps of the setup action and of the workflows that call apt. """
    paths = [GITHUB / "actions" / "setup" / "action.yml"]
    for path in [*paths, *sorted((GITHUB / "workflows").glob("*.yml"))]:
        with open(path) as file:
            config = yaml.safe_load(file)
        jobs = config["jobs"].values() if "jobs" in config else [
            config["runs"]]
        for job in jobs:
            for step in job.get("steps", []):
                if "apt-get" in step.get("run", ""):
                    yield pytest.param(step, id=step["name"])


STEPS = list(apt_steps())


def run(step, tmp_path, *fail):
    """ The exit code of the step and the calls to apt it made, each a clock
    or its absence followed by the arguments, when the calls of the given
    ranks fail. """
    fake = tmp_path / "bin"
    fake.mkdir()
    for name, script in FAKES.items():
        (fake / name).write_text(f"#!/bin/sh\n{script}\n")
        (fake / name).chmod(0o755)
    log = tmp_path / "log"
    log.touch()
    inputs = {name: "true" if "inputs." in value else value
              for name, value in step.get("env", {}).items()}
    env = dict(os.environ, **inputs, LOG=str(log),
               FAIL=" ".join(map(str, fail)),
               PATH=f"{fake}{os.pathsep}{os.environ['PATH']}")
    result = subprocess.run(
        ["bash", "--noprofile", "--norc", "-eo", "pipefail", "-c",
         step["run"]], cwd=tmp_path, env=env, capture_output=True, text=True)
    return result.returncode, [
        line.split() for line in log.read_text().splitlines()]


def test_the_setup_action_calls_apt():
    assert {step.id for step in STEPS} >= {"Install system packages"}


def test_the_setup_action_installs_graphviz_and_the_headers_of_manim(
        tmp_path):
    step, = (step for step in STEPS if step.id == "Install system packages")
    _, calls = run(step.values[0], tmp_path)
    assert calls[-1][-3:] == ["graphviz", "libcairo2-dev", "libpango1.0-dev"]


@pytest.mark.parametrize("step", STEPS)
def test_dpkg_runs_against_no_clock(step, tmp_path):
    """The last call installs, with no clock, exactly what the call before
    it downloaded against one, so that it has nothing left to download."""
    code, (*_, (clock, *download), (free, *install)) = run(step, tmp_path)
    assert (code, clock, free) == (0, "clock", "free")
    assert "install" in install and "--download-only" not in install
    assert [arg for arg in download if arg != "--download-only"] == install


@pytest.mark.parametrize("step", STEPS)
def test_a_failed_download_is_retried_after_an_update(step, tmp_path):
    code, calls = run(step, tmp_path, 1)
    assert code == 0 and [clock for clock, *_ in calls] == 3 * [
        "clock"] + ["free"]
    first, update, second, install = (args for _, *args in calls)
    assert "update" in update and first == second != install
    assert "--download-only" in first


@pytest.mark.parametrize("step", STEPS)
def test_a_slow_mirror_gets_five_tries(step, tmp_path):
    """A download keeps what it fetched when its clock stops it, so a mirror
    too slow for two tries reds no build."""
    code, calls = run(step, tmp_path, 1, 3, 4, 5)
    assert code == 0 and calls[-1][0] == "free" and len(calls) == 7


@pytest.mark.parametrize("step", STEPS)
@pytest.mark.parametrize(
    "fail", [(1, 2), (1, 3, 4, 5, 6)], ids=["update", "download"])
def test_a_failed_retry_fails_the_step_before_dpkg_runs(step, tmp_path, fail):
    code, calls = run(step, tmp_path, *fail)
    assert code != 0 and len(calls) == fail[-1]
    assert all(clock == "clock" for clock, *_ in calls)
