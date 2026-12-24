"""Extract the Python code blocks from discopy/photonic/README.md and check they
run. They need every extra discopy.photonic interfaces with: graphix, perceval and pyzx,
so ``--skip-extra`` skips this file with the rest of ``test/photonic``."""

from pathlib import Path

import matplotlib
from pytest import mark

README = Path(__file__).parent.parent.parent / "discopy" / "photonic" / "README.md"


@mark.slow
def test_readme(monkeypatch):
    from fixtures.readme import run_code_blocks
    monkeypatch.chdir(README.parent)
    matplotlib.use("Agg")
    run_code_blocks(README)
