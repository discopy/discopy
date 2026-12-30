"""
The rules of every enrolled category, see
:meth:`discopy.testable.Testable.axiom_matrix`.
"""

import pytest
from hypothesis import note
from hypothesis import strategies as st

from discopy.testable import AxiomFailure, Rule, inhabits

from proptest.conftest import selected


def cells():
    """
    One parameter per rule, skipped when it does not apply and a strict
    expected failure when it is declared broken.
    """
    for rule in selected(Rule):
        reason = (rule.__doc__ or "").strip()
        if not rule.applicable:
            marks = pytest.mark.skip(reason=reason)
        elif rule.broken:
            marks = pytest.mark.xfail(
                reason=reason, raises=AxiomFailure, strict=True)
        else:
            marks = ()
        yield pytest.param(rule, marks=marks, id=repr(rule))


@pytest.mark.cell
@pytest.mark.parametrize("rule", cells())
def test_rule(rule, drawn, search):
    """
    Apply a rule to the premises it draws for a goal, a broken one up to
    its first counterexample, and check its conclusion against the type its
    signature states, evaluated in the scope of the draw. Its objects are
    those of :meth:`discopy.abc.Category.typeparams`, e.g. the one object
    ``None`` of a monoid.
    """
    ob = rule.category.typeparams()[0]
    objects = st.none() if ob is type(None) else ob.strategy()

    def check(data):
        dom = data.draw(objects, label="dom")
        cod = data.draw(objects, label="cod")
        scope, premises = data.draw(
            rule.sequents(rule.given(dom, cod), **rule.params),
            label=rule.name)
        drawn.add(repr(premises))
        conclusion = rule(**premises)
        note(conclusion)
        assert inhabits(conclusion, rule.output(scope))

    search(check, rule.broken)
