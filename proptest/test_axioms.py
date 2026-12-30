"""
The property matrix: every law of every enrolled category, see
:meth:`discopy.testable.Testable.axiom_matrix`.
"""

import pytest
from hypothesis import note

from discopy.testable import AxiomFailure, Testable, inhabits, position
from discopy.utils import Divergence, factory_name

from proptest.conftest import selected


def cells():
    """
    One parameter per law, skipped when it does not apply and an expected
    failure when it is declared broken, which passes unexpectedly when the
    search finds no counterexample, e.g. once the law is fixed.
    """
    for law in selected():
        reason = (law.__doc__ or "").strip()
        if not law.applicable:
            marks = pytest.mark.skip(reason=reason)
        elif law.broken:
            marks = pytest.mark.xfail(
                reason=reason, raises=(AxiomFailure, Divergence))
        else:
            marks = ()
        yield pytest.param(law, marks=marks, id=repr(law))


@pytest.mark.cell
@pytest.mark.parametrize("law", cells())
def test_axiom(law, drawn, search):
    """
    Check a law against generated arguments, a broken one up to its first
    counterexample, which :meth:`discopy.testable.Axiom.falsify` shrinks on
    demand, and the equation it states against the type of its output,
    evaluated in the scope its arguments were drawn in.
    """
    def check(data):
        scope, arguments = data.draw(
            law.sequents(**law.params), label=law.name)
        drawn.add(repr(arguments))
        verdict = law(**arguments)
        note(verdict)
        assert inhabits(verdict, law.output(scope))
        assert verdict

    search(check, law.broken)


@pytest.mark.parametrize(
    "category", Testable.enrolled(), ids=factory_name)
def test_position(category):
    """
    Every ``C0`` and ``C1`` above an enrolled category stands for its
    objects and its arrows, as :meth:`discopy.abc.Category.typeparams` says,
    whichever class states it and however its bases pass it on, so that a
    sequent bound to the category reads as one of its own.
    """
    for klass in category.__mro__:
        for parameter in getattr(klass, "__type_params__", ()):
            if parameter.__name__ in ("C0", "C1"):
                assert position(parameter, category)\
                    == int(parameter.__name__[1]), (klass, parameter)
