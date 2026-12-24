import pickle
import subprocess
import sys

from pytest import raises, warns

from discopy import copydiscard, comarkov
from discopy.markov import *
from discopy.utils import AxiomError, dumps, loads

x, y = map(Ty, "xy")
f, g = Box("f", x, y), Box("g", y, x @ x)


def test_remove_discarded_chain():
    """ A box whose outputs are only read by a removed box goes too. """
    chain = f >> g >> Diagram.discard(x @ x)
    assert chain.remove_discarded() == Discard(x)
    assert not copydiscard.Equation(chain, Discard(x))


def test_remove_discarded_keeps_a_box_read_once():
    """ One discarded output out of two keeps the box and its discard. """
    half = f >> g >> x @ Discard(x)
    assert half.remove_discarded().boxes == half.boxes
    assert not Equation(half, f >> Box("g", y, x))


def test_remove_discarded_effects_and_states():
    """ An effect is removed with the discard of its input, a state alone
    and the outputs of a box nobody reads. """
    effect, state = Box("e", x, Ty()), Box("s", Ty(), x)
    assert Equation(effect, Discard(x))
    assert Equation(state >> effect, Id(Ty()))
    assert Equation(x @ state >> Discard(x) @ x, Discard(x) @ state)


def test_copy_is_not_natural():
    sample = Box("sample", x, y, is_deterministic=False)
    assert not Equation(sample >> Copy(y), Copy(x) >> sample @ sample)
    assert Equation(Copy(x) >> sample @ sample >> y @ Discard(y), sample)


def test_markov_boxes_are_affine():
    with raises(AxiomError, match="affine"):
        Box("condition", x, Ty(), is_affine=False)


def test_old_markov_trees_and_pickles():
    """ A diagram saved under the old ``markov``, then a copy-discard
    module, loads as a Markov diagram, the free Markov category being a
    quotient of the free copy-discard one. """
    diagram = Copy(x) >> f @ x >> Discard(y) @ x
    assert loads(dumps(diagram)) == diagram
    assert pickle.loads(pickle.dumps(diagram)) == diagram
    assert isinstance(diagram, copydiscard.Diagram)
    with warns(DeprecationWarning, match="use discopy.comarkov.Merge"):
        from discopy import markov
        assert markov.Merge is comarkov.Merge


def test_old_nested_markov_trees_load_in_a_fresh_process():
    """ The nested ``markov`` modules stay deprecated aliases, which their
    packages import so that their old trees load with nothing else. """
    code = """
import warnings
from discopy.utils import dumps, loads
from discopy.{0}copydiscard import Ty, Copy, Discard
from discopy.{0}markov import *
X = Ty("X")
tree = dumps(Copy(X) >> Discard(X) @ X).replace("copydiscard.", "markov.")
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    assert loads(tree) == Copy(X) >> Discard(X) @ X
    assert Diagram is Copy(X).ar
assert caught and all(
    w.category is DeprecationWarning for w in caught)
"""
    for level in ("closed.", "feedback.", "feedback.closed.", "dataflow.",
                  "linear."):
        subprocess.run(
            [sys.executable, "-c", code.format(level)], check=True)
