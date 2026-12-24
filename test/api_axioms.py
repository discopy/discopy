"""Each law is drawn once, on the page of the abc class that states it."""

import importlib.util
import re
from pathlib import Path

import pytest

from discopy import abc, balanced, messages, monoidal, symmetric
from discopy.drawing import string
from discopy.quantum import channel
from discopy.testable import Axiom


@pytest.fixture
def axioms(monkeypatch):
    pytest.importorskip("sphinx")
    path = Path(__file__).parents[1] / "docs" / "_ext" / "axioms.py"
    monkeypatch.syspath_prepend(path.parent)
    spec = importlib.util.spec_from_file_location("axioms", path)
    axioms = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(axioms)
    return axioms


def test_every_law_has_terms(axioms):
    undrawn = {
        owner.__name__ for owner in vars(abc).values()
        if isinstance(owner, type) and owner.__module__ == abc.__name__
        for law in vars(owner).values()
        if isinstance(law, Axiom) and law.applicable
        and axioms.canonical(owner, law) is None}
    assert undrawn == {
        "ColouredMonoid", "Groupoid", "RigCategory", "GoISituation"}


def test_every_law_has_a_page():
    pages = re.findall(r"^    (\w+)$", abc.__doc__, re.M)
    assert not [
        owner.__name__ for owner in vars(abc).values()
        if isinstance(owner, type) and owner.__module__ == abc.__name__
        and any(isinstance(law, Axiom) for law in vars(owner).values())
        and owner.__name__ not in pages]


def test_alias_is_not_drawn_again(axioms, tmp_path):
    for owner in (abc.RibbonCategory, abc.PivotalCategory):
        law = owner.yanking
        assert not list(axioms.illustrate(owner, "yanking", law, tmp_path))
    owner = abc.BalancedTracedCategory
    lines = list(axioms.illustrate(owner, "yanking", owner.yanking, tmp_path))
    name = "discopy.abc.BalancedTracedCategory.yanking.svg"
    assert f".. image:: /_api/{name}" in lines and (tmp_path / name).exists()


def test_tuple_law(axioms, tmp_path):
    owner, name = abc.DataflowCategory, "head_monoidality"
    lines = list(axioms.illustrate(
        owner, name, owner.head_monoidality, tmp_path))
    assert sum(line.startswith("``Equation(") for line in lines) == 2
    assert len(list(tmp_path.glob("*.svg"))) == 3


def test_wide_law_is_stacked(axioms, tmp_path):
    owner, name = abc.RigidCategory, "caps_coherence"
    lines = list(axioms.illustrate(
        owner, name, owner.caps_coherence, tmp_path))
    assert lines.count(".. centered:: =") == 1
    assert len(list(tmp_path.glob("*.svg"))) == 2


def test_failing_laws(axioms):
    def titles(category):
        return [line.removeprefix(".. rubric:: ")
                for line in axioms.list_failing(category)
                if line.startswith(".. rubric:: ")]
    undecided, omitted = axioms.KINDS
    assert not titles(symmetric.Diagram)
    assert titles(monoidal.Diagram) == [undecided]
    assert titles(balanced.Diagram) == [undecided, omitted]
    assert titles(string.Diagram) == [undecided]
    assert titles(channel.Channel) == ["Axioms that fail"]
    path = "discopy.abc.MonoidalCategory"
    lines = list(axioms.list_failing(monoidal.Diagram))
    i = lines.index(f"* :meth:`interchanging <{path}.interchanging>`, "
                    f":meth:`dagger_monoidality <{path}.dagger_monoidality>`")
    assert lines[i + 2] == f"  {messages.NO_PLANAR_NORMAL_FORM}"


def test_step_of_a_law(axioms):
    assert all(isinstance(getattr(owner, name), Axiom)
               for owner, name in axioms.STEPS)
    assert "As a rewrite step: :class:`symmetric.SwapSliding "\
        "<discopy.symmetric.SwapSliding>`."\
        in axioms.link_step(abc.SymmetricCategory, "swap_sliding")
    assert not list(axioms.link_step(abc.SymmetricCategory, "swapping"))


@pytest.mark.usefixtures("axioms")
def test_restored_axiom_is_inherited():
    members = importlib.import_module("members")
    assert members.restored(symmetric.Diagram, "interchanging")\
        is abc.MonoidalCategory
    assert members.restored(symmetric.Diagram, "atomic_inverse_braid")\
        is abc.SymmetricCategory
    for cls, name in [
            (monoidal.Diagram, "interchanging"),  # failing
            (symmetric.Diagram, "disjoint_interchange"),  # inapplicable
            (symmetric.Diagram, "dagger_monoidality_symmetric"),  # weakened
            (symmetric.Diagram, "swap")]:
        assert members.restored(cls, name) is None
