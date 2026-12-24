from pytest import raises

from discopy import *
from discopy.stream import *

def test_errors():
    T, S = Ty[python.Ty], Stream[python.Function]
    with raises(ValueError):
        S(lambda x: x, mem=T(int))
    dom = cod = mem = T(int)
    now = python.Function(lambda x, y: (x + y, x - y), (int, int), (int, int))
    with raises(AxiomError):
        S(now, dom, cod)
    with raises(AxiomError):
        non_constant = T(dom, _later=lambda: dom)
        S(now, non_constant, cod, mem)
    mismatched_cod = python.Function(lambda x: x, (int, ), (int, ))
    with raises(AxiomError, match=r"str.*!= .*int"):
        S(mismatched_cod, T(int), T(str))


def test_python_stream():
    T, S = Ty[python.Ty], Stream[python.Function]
    x, y, m = int, bool, str
    dom = T(x) @ T(m).delay()
    cod = T(y) @ T(m)
    now = python.Function(lambda n: (bool(n % 2), str(n)), (x, ), (y, m))
    later = python.Function(
        lambda n, s: (bool(n % 2), s + " " + str(n)), (x, m), (y, m))
    s = S(now, dom, cod, _later=lambda: S(later))
    s.check_later()
    s.unroll().check_later()
    fb = s.feedback(dom=T(x), cod=T(y), mem=T(m))
    assert fb.unroll(2).now(1, 2, 3) == (True, False, True, "1 2 3")


def test_sequence_box_of_its_category():
    """ A stream builds the boxes of the category it is over. """
    from discopy import copydiscard, tensor
    for category in (symmetric.Diagram, copydiscard.Diagram):
        x = Stream[category].ob.sequence("x")
        box = Stream[category].sequence("f", x, x).now
        assert type(box) is category.Box
    dim = Ty[tensor.Dim](tensor.Dim(2))  # A constant stream of dimensions.
    box = Stream[tensor.Diagram].sequence("f", dim, dim).now
    assert type(box) is tensor.Box is tensor.Diagram.Box


def test_sequence_of_a_name_is_one_wire():
    mem = Ty.sequence("mem")
    assert mem.now == Ty.sequence(symmetric.Ty("mem")).now
    assert mem.now @ mem.later.now == symmetric.Ty("mem0", "mem1")


def test_feedback_errors():
    X = Ty.sequence(symmetric.Ty("X"))
    with raises(ValueError):  # A constant stream needs constant types.
        Stream(symmetric.Box("g", X.now, X.now), dom=X, cod=X)
    assert Stream.permutation([0, 1], [X, X]).now\
        == symmetric.Id(X.now @ X.now)


def test_feedback_forms():
    from pytest import raises
    x, y, m = (Ty.sequence(symmetric.Ty(name)) for name in "xym")
    f = Stream.sequence("f", x @ m.delay(), y @ m)
    unrolled = f.feedback(dom=x, cod=y, mem=m).unroll(2).now
    for fb in (f.feedback(), f.feedback(1), f.feedback(mem=m)):
        assert fb.unroll(2).now == unrolled
    with raises(TypeError):
        f.feedback(1, mem=m)
    with raises(NotImplementedError):
        f.feedback(left=True)
    with raises(NotImplementedError):
        f.feedback(cod=y)
    with raises(ValueError):
        f.feedback(3)


def test_feedback_of_no_memory():
    from pytest import raises
    from discopy.utils import AxiomError
    X, Y = symmetric.Ty("X"), symmetric.Ty("Y")
    constant = Stream(symmetric.Box("f", X, X))
    assert constant.feedback(0) == constant == constant.feedback(mem=Ty())
    with raises(AxiomError):
        constant.feedback(dom=Ty(Y), cod=Ty(Y), mem=Ty())
    with raises(AxiomError):
        Stream(symmetric.Box("g", X @ Y, X @ Y)).feedback(
            dom=Ty(Y), cod=Ty(X), mem=Ty(Y))
    f = Stream.sequence("f", *map(Ty.sequence, "XY"))
    assert f.feedback(0) is f and f.feedback(mem=Ty()) is f


def test_last_and_without():
    from pytest import raises
    X, Y = map(Ty.sequence, "XY")
    XY = X @ Y
    assert [XY.last(1).later.now, XY.without(Y).later.now] == [
        symmetric.Ty("Y1"), symmetric.Ty("X1")]
    with raises(ValueError):
        XY.without(X)


def test_power_of_a_stream_type():
    X = Ty.sequence("X")
    assert X ** 0 == Ty() and (X ** 3).later.now == symmetric.Ty(*3 * ["X1"])


def test_feedback_laws():
    from pytest import raises
    from discopy.abc import FeedbackCategory
    from discopy.testable import AxiomFailure
    x, y, m, n, w, z = (Ty.sequence(symmetric.Ty(name)) for name in "xymnwz")
    f = Stream.sequence("f", x @ (m @ n).delay(), y @ m @ n)
    g, h, k, e = (Stream.sequence(name, dom, cod) for name, (dom, cod) in zip(
        "ghke", [(w, x), (y, z), (m @ n, m @ n), (w, z)]))
    up_to = lambda stream: stream.unroll(2).now.to_hypergraph()
    assert FeedbackCategory.vanishing.bind(Stream).modulo(up_to)(f=f)
    for law, arguments in (
            ("joining", dict(f=f, x=x, y=y, m=m, n=n)),
            ("strength", dict(e=e, f=f, x=x, y=y, m=m @ n)),
            ("tightening", dict(f=f, g=g, h=h, x=x, y=y, m=m @ n))):
        assert getattr(FeedbackCategory, law).bind(Stream).modulo(up_to)(
            **arguments)
    sliding = dict(f=f, k=k, x=x, y=y)
    assert not FeedbackCategory.looping.bind(Stream).modulo(up_to)(**sliding)
    with raises(AxiomFailure):
        Stream.looping(**sliding)


def test_no_tree():
    from discopy.utils import dumps
    X = Ty(symmetric.Ty("X"))
    for stream in (Stream.sequence("f", X, X),
                   Stream(symmetric.Box("f", X.now, X.now))):
        with raises(TypeError, match="A stream has no tree"):
            dumps(stream)
    assert "serialisation" not in Stream.axioms


def test_singleton_equality_compares_the_callee():
    """ The two ``singleton``s put the callee itself in `_later` rather than
    a fresh lambda: the class for ``Ty``, which is one object, and the bound
    ``Stream.id`` for ``Stream``, which is a fresh object every time but an
    equal one. Either way two built the same way compare equal, where a
    factory closing over its arguments does not. Why `_later` is compared at
    all is the intensional equality of :class:`discopy.stream.Ty`, whose
    doctests state it. """
    X, Y = symmetric.Ty("X"), symmetric.Ty("Y")
    assert Ty.singleton(X) == Ty.singleton(X)
    assert Ty.singleton(X) != Ty.singleton(Y)
    f = Stream.singleton(symmetric.Box("f", X, Y))
    assert f == Stream.singleton(symmetric.Box("f", X, Y))
    assert f.later == Stream.id() and f.now == symmetric.Box("f", X, Y)


def test_no_hash():
    """ Streams and their types stay unhashable, with the ``__hash__ = None``
    a dataclass gives whatever it compares, see
    :class:`discopy.stream.Ty` for the equality it goes with. """
    X = Ty(symmetric.Ty("X"))
    for unhashable in (Stream.sequence("f", X, X), X):
        with raises(TypeError, match="unhashable"):
            hash(unhashable)


def test_delay_passes_the_initial_memory_through():
    x, y, m = (Ty.sequence(symmetric.Ty(name)) for name in "xym")
    f = Stream.sequence("f", x @ m.delay(), y @ m)
    for stream in (Stream.sequence("g", x, y, m), f.feedback().later):
        delayed = stream.delay()
        delayed.check_later()
        assert delayed.now == symmetric.Id(stream.mem.now)
        assert delayed.later is stream
        assert delayed.unroll().now.to_hypergraph()\
            == stream.now.to_hypergraph()


def test_up_to_memory_over_functions():
    """ A category with no boxes reads the memory laws up to its steps. """
    S, T = Stream[python.Function], Ty[python.Ty]
    x = T(int)
    inc = S(python.Function(lambda n: n + 1, (int, ), (int, )), x, x)
    dbl = S(python.Function(lambda n: 2 * n, (int, ), (int, )), x, x)
    assert S.interchanging(inc, dbl, dbl, inc)
    assert up_to_memory(inc) == up_to_steps(inc)


def test_up_to_memory_is_no_box_named_memory():
    """ A user box named like the memory does not close it. """
    X, M = map(Ty.sequence, "XM")
    f = Stream.sequence("f", X, X, M)
    now = f.unroll(STEPS).now
    state = symmetric.Box(MEMORY, symmetric.Ty(), now.dom[-1:])
    effect = symmetric.Box(MEMORY, now.cod[-1:], symmetric.Ty())
    closed = now.dom[:-1] @ state >> now >> now.cod[:-1] @ effect
    assert up_to_memory(f) != closed.to_hypergraph()


def test_up_to_memory_closes_the_memory_not_an_input():
    """ The memory of an unrolled stream is the suffix of its boundary. """
    X, Y, M = map(Ty.sequence, "XYM")
    unrolled = Stream.sequence("f", X, Y, M).unroll(STEPS)
    assert unrolled.now.dom == unrolled.dom.now @ unrolled.mem_dom
    assert unrolled.now.cod == unrolled.cod.now @ unrolled.mem_cod
    closed = up_to_memory(Stream.sequence("f", X, Y, M))
    assert (closed.dom, closed.cod) == (unrolled.dom.now, unrolled.cod.now)
    memory = [box for box in closed.boxes
              if isinstance(box, Memory[symmetric.Box])]
    assert [(box.dom, box.cod) for box in memory] == [
        (symmetric.Ty(), unrolled.mem_dom), (unrolled.mem_cod, symmetric.Ty())]


def test_feedback_functor_below_stream_maps_a_loop():
    from discopy.feedback import symmetric as feedback
    X = feedback.Ty("X")
    f = feedback.Box("f", X @ X.delay(), X @ X)
    loop = f.feedback(dom=X, cod=X, mem=X)
    S = Ty.sequence("X")
    img = Stream.sequence("f", S @ S.delay(), S @ S)
    F = feedback.Functor.below(Stream)
    assert F is feedback.Functor
    image = F({X: S}, {f: img}, cod=Stream)(loop)
    assert image.dom == image.cod == S
    assert image.now == feedback.Functor(
        {X: S}, {f: img}, cod=Stream)(loop).now
