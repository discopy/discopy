from random import Random

from pytest import raises

from discopy import feedback, python, stream
from discopy.abc import DataflowCategory
from discopy.dataflow import symmetric
from discopy.dataflow.copydiscard import *
from discopy.utils import AxiomError


def test_a_dataflow_diagram_is_a_markov_feedback_diagram():
    X = Ty("X")
    f = Box("f", X @ X.delay(), X @ X)
    for box in (f.feedback(), Box("g", X @ X, X @ X).trace(), Copy(X),
                Swap(X, X), f.head, FollowedBy(X)):
        assert isinstance(box, feedback.copydiscard.Diagram)
        assert isinstance(box, symmetric.Diagram)
        assert isinstance(box, Diagram)
    assert type(f.feedback()).__module__ == "discopy.dataflow.copydiscard"
    assert Diagram.Feedback is Feedback
    assert not hasattr(feedback.copydiscard.Diagram, "followed_by")
    assert not hasattr(feedback.copydiscard.Ty("X"), "head")


def test_stream_Diagram_repr():
    X = Ty("X")
    plus = Box("plus", X @ X, X)
    zero, one = Box("zero", Ty(), X.head), Box("one", Ty(), X.head)
    fib = ((
        Copy(X) >> one @ Diagram.wait(X) @ X
        >> FollowedBy(X) @ X >> plus).delay()
        >> zero @ X.delay() >> FollowedBy(X) >> Copy(X)).feedback()
    assert eval(str(fib)) == fib
    assert eval(repr(fib), {"dataflow": __import__("discopy.dataflow").dataflow,
                            "feedback": feedback}) == fib


def test_walk():
    rng = Random(420)
    X, fby = Ty("X"), FollowedBy(Ty("X"))
    zero, rand, plus = Box("0", Ty(), X), Box("rand", Ty(), X), Box("+", X @ X, X)

    @Diagram.feedback
    @Diagram.from_callable(X.d, X @ X)
    def walk(x):
        y = fby(zero.head(), plus.d(rand.d(), x))
        return (y, y)

    F = Functor(
        ob_map={X: int},
        ar_map={zero: lambda: 0,
            rand: lambda: rng.choice([-1, +1]),
            plus: lambda x, y: x + y},
        cod=stream.Stream[python.Function])

    assert issubclass(F.cod, DataflowCategory)
    assert F(walk).unroll(9).now()[:10] == (0, -1, 0, 1, 2, 1, 0, -1, 0, 1)
    assert F(walk).unroll(9).now()[:10] == (0, -1, -2, -1, 0, 1, 0, 1, 2, 1)
    assert F(walk).unroll(9).now()[:10] == (0, -1, 0, 1, 0, 1, 0, -1, 0, -1)


def test_fibonacci():
    from discopy.copydiscard import Equation
    X = Ty("X")
    fby, wait = FollowedBy(X), Swap(X, X.d).feedback()
    zero, one = Box("0", Ty(), X), Box("1", Ty(), X)
    copy, plus = Copy(X), Box("+", X @ X, X)

    @Diagram.feedback
    @Diagram.from_callable(X.d, X @ X)
    def fib(x):
        y = fby(zero.head(), plus.d(fby.d(one.head.d(), wait.d(x)), x))
        return (y, y)

    fib_ = (
        copy.d >> one.head.d @ wait.d @ X.d
            >> fby.d @ X.d
            >> plus.d
            >> zero.head @ X.d
            >> fby >> copy).feedback()
    assert Equation(fib.arg, fib_.arg)

    F = Functor(
        ob_map={X: (int, )},
        ar_map={zero: lambda: 0,
            one: lambda: 1,
            plus: lambda x, y: x + y},
        cod=stream.Stream[python.Function])

    assert F(fib).unroll(9).now()[:10] == (0, 1, 1, 2, 3, 5, 8, 13, 21, 34)



def test_to_stream_keeps_the_flags_of_a_box():
    X = Ty(Wire("X", is_constant=False))
    f = Box("f", X, X, is_deterministic=False, is_affine=False)
    for step in (f.to_stream().now, f.to_stream().later.now):
        assert (step.is_deterministic, step.is_affine) == (False, False)
    assert symmetric.up_to_streams(f)\
        != symmetric.up_to_streams(Box("f", X, X))


def test_an_undelayed_trace_has_no_stream():
    X = Ty(Wire("X", is_constant=False))
    with raises(AxiomError, match=r"stream\.Stream\[copydiscard\.Diagram\] has no trace"):
        Box("f", X @ X, X @ X).trace().to_stream()
    feedback = Box("g", X @ X.delay(), X @ X).feedback()
    assert str(feedback.to_stream().unroll(1).now)\
        == "g0 @ X1 >> Permutation(X0 @ X0 @ X1, [0, 2, 1]) >> X0 @ g1"


def test_followed_by_naturality_holds_on_terms_with_no_memory():
    X = Ty(symmetric.Wire("X", is_constant=False))
    g = Box("g", X.delay(), X)
    law = Diagram.followed_by_naturality
    for f in (g, g.delay(), Copy(X.delay()) >> g @ g, g >> Discard(X)):
        assert law(f=f)
    assert not law(f=Diagram.wait(X) >> g)
    assert "waiting" not in law.params["within"].rules
