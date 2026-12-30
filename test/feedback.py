from pytest import raises, warns

from discopy.feedback.monoidal import *
from discopy.utils import AxiomError


def test_invalid_inputs():
    with raises(NotImplementedError):
        Ty("X").delay(-1)


def test_trace_is_a_feedback_diagram():
    X, Y = map(Ty, "XY")
    f = Box("f", X @ Y, X @ Y)
    for trace in (f.trace(), f.trace(left=True)):
        assert isinstance(trace, Trace) and isinstance(trace, Diagram)
        assert isinstance(trace >> trace, Diagram)
        assert trace.delay() == f.delay().trace(left=trace.left)
        assert trace.delay(2) == trace.delay().delay()
        assert trace.delay() >> trace.delay() == (trace >> trace).delay()


def test_feedback_with_a_memory_of_many_wires():
    X, Y, Z = map(Ty, "XYZ")
    f = Box("f", X @ (Y @ Z).delay(), X @ Y @ Z)
    for fb in (f.feedback(mem=Y @ Z), f.feedback(dom=X, cod=X, mem=Y @ Z)):
        assert fb == f.feedback(mem=Z).feedback(mem=Y)
        assert (fb.dom, fb.cod) == (X, X)
    assert f.feedback(mem=Ty()) == f


def test_delayed_Box_to_tree():
    from discopy.utils import dumps, loads
    X, Y = map(Ty, "XY")
    for box in (Box("f", X, Y), Box("f", X, Y, data=42).dagger()):
        for delayed in (box, box.delay(), box.delay(2)):
            assert loads(dumps(delayed)) == delayed
            assert loads(dumps(delayed)).time_step == delayed.time_step


def test_delay_keeps_the_attributes_of_a_box():
    from discopy import hypergraph
    from discopy.feedback import copydiscard
    X = copydiscard.Ty("X")
    sample = copydiscard.Box("sample", X, X, is_deterministic=False)
    F = copydiscard.Functor({X: X}, {sample: copydiscard.Box("g", X, X)})
    assert not sample.delay().is_deterministic
    assert F(sample.delay()) == F(sample).delay()
    f = hypergraph.Box("f", hypergraph.Ty("X"), hypergraph.Ty("Y"))
    assert f.r.delay() == f.delay().r
    drawn = Box("f", Ty("X"), Ty("Y"), color="red", drawing_name="F")
    assert (drawn.delay().color, drawn.delay().drawing_name) == ("red", "F")


def test_Feedback_to_tree():
    from discopy.utils import dumps, loads
    X, Y, Z = map(Ty, "XYZ")
    f = Box("f", X @ (Y @ Z).delay(), X @ Y @ Z)
    for fb in (f.feedback(mem=Z), f.feedback(mem=Y @ Z), Feedback(f, mem=Y @ Z)):
        assert loads(dumps(fb)) == fb
        assert loads(dumps(fb)).mem == fb.mem


def test_trace_repr():
    from discopy import feedback
    trace = Box("f", "x", "x").trace()
    X = "feedback.monoidal.Ty(feedback.monoidal.Wire('x'))"
    assert repr(trace) == \
        f"feedback.monoidal.Trace(feedback.monoidal.Box('f', {X}, {X}))"
    assert eval(repr(trace)) == trace
    assert repr(Box("f", "x", "x").trace(left=True)).endswith(", left=True)")


def test_trace_error():
    with raises(AxiomError):
        Box("f", "x", "y").trace()


def test_trace_out_of_range():
    from discopy import compact
    from discopy.matrix import Matrix
    from discopy.python import additive
    X = compact.Ty("X")
    f = compact.Box("f", X @ X, X @ X)
    g = additive.Function(lambda i, tag=0: (i, tag), (int, int), (int, int))
    for traced in (Box("f", "x", "x"), f, f.to_hypergraph(), f.to_drawing(),
                   Matrix[bool].swap(1, 1), g):
        for n in (3, -1):
            with raises(ValueError):
                traced.trace(n)


def test_trace_dagger():
    f = Box("f", "x", "x")
    assert f.trace().dagger() == f.dagger().trace()


def test_trace_vanishing():
    from discopy import compact, matrix, ribbon
    from discopy.python import additive, multiplicative

    X = compact.Ty("X")
    f = compact.Box("f", X @ X, X @ X)
    assert f.trace(0) == f
    assert f.to_hypergraph().trace(0) == f.to_hypergraph()
    assert f.to_map().trace(0) == f.to_map()
    assert f.to_drawing().trace(0) == f.to_drawing()

    Y = ribbon.Ty("Y")
    g = ribbon.Box("g", Y @ Y, Y @ Y)
    assert g.trace(0) == g

    assert matrix.Matrix[bool].swap(1, 1).trace(0)\
        == matrix.Matrix[bool].swap(1, 1)

    h = additive.Function(lambda i, tag=0: (i, tag), (int, int), (int, int))
    assert h.trace(0) == h

    k = multiplicative.Function(lambda i, j: (i, j), (int, int), (int, int))
    assert k.trace(0) == k


def test_Sum():
    f = Box("f", "x", "x")
    assert Sum([f]) == f
    assert isinstance(f + f, Sum) and (f + f).terms == (f, f)
    image = Functor(lambda x: x, {f: f + f})(f)
    assert isinstance(image, Sum) and image.terms == (f, f)


def test_trace_serialisation():
    from discopy.utils import dumps, loads
    from discopy.feedback import symmetric
    f = Box("f", "x", "x")
    for trace in (f.trace(), f.trace(left=True)):
        assert loads(dumps(trace)) == trace
    X = symmetric.Ty("X")
    swap = symmetric.Swap(X, X)
    assert loads(dumps(swap.trace(left=True))) == swap.trace(left=True)


def test_trace_foliation():
    X = Ty("X")
    f, g = Box("f", X @ X, X @ X), Box("g", X, X)
    beside, below = f.trace() @ g, f.trace() >> g
    assert beside.foliation().boxes == [f.trace(), g]
    assert len(beside.foliation()) == 1 and beside.depth() == 1
    assert below.foliation() == below and below.depth() == 2


def test_traced_is_feedback_with_identity_delay():
    from discopy import feedback, traced
    X = traced.monoidal.Ty("X")
    f = traced.monoidal.Box("f", X @ X, X @ X)
    assert isinstance(f, feedback.monoidal.Box)
    assert isinstance(X, feedback.monoidal.Ty)
    assert f.delay() == f and X.delay() == X
    assert f.feedback() == f.trace() == traced.monoidal.Trace(f)
    assert isinstance(f.trace(), feedback.monoidal.Trace)


def test_feedback_forms():
    X, M = map(Ty, "XM")
    f = Box("f", X @ M.delay(), X @ M)
    assert f.feedback() == f.feedback(1) == f.feedback(mem=M)\
        == f.feedback(cod=X) == f.feedback(dom=X, cod=X, mem=M)
    with raises(TypeError):
        f.feedback(1, mem=M)
    with raises(ValueError):
        f.feedback(3)


def test_trace_is_an_undelayed_feedback():
    X, M = map(Ty, "XM")
    f, g = Box("f", X @ M, X @ M), Box("g", X @ M.delay(), X @ M)
    assert isinstance(f.feedback(), Trace) and f.feedback() == f.trace()
    assert isinstance(g.feedback(), Feedback)
    assert not isinstance(g.feedback(), Trace)
    assert str(f.trace(mem=M)) == "Trace(f)"
    assert str(g.feedback()) == "Feedback(g)"
    assert f.trace(dom=X, cod=X, mem=M) == f.trace()
    with raises(AxiomError):
        g.trace()
    with raises(AxiomError):
        Feedback(f)


def test_trace_checks_the_boundary_of_its_keyword_form():
    from discopy import compact
    X, Y, Z, M = map(Ty, "XYZM")
    f, g = Box("f", X @ M, Y @ M), Box("g", M @ X, M @ Y)
    h = compact.Box("h", *2 * [compact.Ty("X", "M")])
    assert f.trace(dom=X, cod=Y, mem=M) == f.trace()
    for traced, kwargs in (
            (f.trace, dict(dom=Z, cod=Y, mem=M)),
            (f.feedback, dict(dom=X, cod=Z, mem=M)),
            (g.trace, dict(dom=Y, cod=X, mem=M, left=True)),
            (Box("f", X @ Y @ M, X @ Y @ M).trace, dict(dom=Z, mem=Y @ M)),
            (h.feedback, dict(dom=compact.Ty("Z"), mem=compact.Ty("M")))):
        with raises(AxiomError):
            traced(**kwargs)


def test_left_feedback():
    X, M = map(Ty, "XM")
    f = Box("f", M.delay() @ X, M @ X)
    assert f.feedback(left=True) == Feedback(f, left=True)
    assert f.feedback(left=True).delay() == f.delay().feedback(left=True)
    assert str(f.feedback(left=True)) == "Feedback(f, left=True)"


def test_traced_category_feedback_is_its_trace():
    from discopy import compact
    X = compact.Ty("X")
    f = compact.Box("f", X @ X, X @ X).to_map()
    assert f.feedback() == f.feedback(mem=X) == f.feedback(1) == f.trace()
    assert f.feedback(mem=X, left=True) == f.trace(left=True)
    assert f.delay() is f
    with raises(TypeError):
        f.feedback(1, mem=X)


def test_every_trace_takes_the_keyword_form():
    from inspect import signature
    from discopy import ribbon
    from discopy.abc import FeedbackCategory
    from discopy.matrix import Matrix
    from discopy.python import Function

    class Sub(Matrix[bool]):
        def trace(self, n=1, left=False):
            return super().trace(n, left)

    for trace in (Matrix.trace, Function.trace, Sub.trace,
                  ribbon.Diagram.trace, Diagram.trace):
        assert list(signature(trace).parameters)\
            == ["self", "n", "left", "dom", "cod", "mem"]
        assert FeedbackCategory.keyword_form(trace) is trace
    f = Sub([[1, 1], [0, 0]], 2, 2)
    assert f.trace(mem=1) == f.trace() == Sub([[1]], 1, 1)
    assert f.trace(mem=1, left=True) == f.trace(left=True) == Sub([[0]], 1, 1)
    X = ribbon.Ty("X")
    g = ribbon.Box("g", X @ X, X @ X)
    assert g.trace(mem=X) == g.trace()
    assert g.trace(cod=X, left=True) == g.trace(left=True)
    with raises(TypeError):
        g.trace(1, mem=X)


def test_yanking():
    from discopy import compact, lens, para, pivotal
    from discopy.feedback import balanced, symmetric
    from discopy.abc import Nat, PivotalCategory
    from discopy.matrix import Matrix
    from discopy.testable import AxiomFailure
    from discopy.drawing import string
    from discopy.python import Function, Ty as PythonTy
    from discopy.python.additive import Function as Additive
    from discopy.kleisli.additive import Channel
    from discopy.kleisli.monad import Powerset
    X, Y = symmetric.Ty("X"), compact.Ty("Y")
    assert symmetric.Diagram.yanking(X) and compact.Diagram.yanking(Y)
    assert compact.Map.yanking(Y)
    for function in (Function, Additive, Channel[Powerset]):
        left, identity, right = function.yanking(PythonTy(int)).terms
        assert left(42) == identity(42) == right(42)
    assert para.Traced[Matrix[bool]].yanking(Nat(2))
    assert lens.Traced[Matrix[bool]].yanking(lens.Ty[Nat](Nat(1), Nat(2)))
    for planar in (Diagram, pivotal.Diagram, string.Diagram, PivotalCategory):
        assert planar.yanking() is NotImplemented
        assert "planar" in planar.yanking.__doc__
    with raises(AxiomFailure):
        balanced.Diagram.yanking(balanced.Ty("X"))


def test_types_without_wires_are_their_own_delay():
    from discopy import hypergraph, monoidal, pivotal, rigid
    from discopy.feedback import symmetric
    for x in (monoidal.Nat(2), rigid.Nat(2), Nat(2), symmetric.Nat(2),
              pivotal.Nat(2), hypergraph.Nat(2), monoidal.Dim(2, 3),
              hypergraph.Dim(2, 3)):
        assert x.delay() == x.delay(2) == x
    f = hypergraph.Box("f", hypergraph.Nat(1), hypergraph.Nat(1))
    assert f.delay().dom == f.dom and f.delay().time_step == 1


def test_split_memory_bounds():
    X, Y = map(Ty, "XY")
    f = Box("f", X, X)
    with raises(ValueError):
        f.split_memory(mem=X @ Y)
    with raises(ValueError):
        f.feedback(mem=X @ Y)


def test_delayed_dagger():
    from discopy import feedback
    X, Y = map(Ty, "XY")
    f = Box("f", X, Y, data=42)
    assert f.delay().dagger() == f.dagger().delay()
    assert f.delay().dagger().time_step == 1
    assert f.delay().dagger().dagger() == f.delay()
    for box in (f.delay().dagger(), f.dagger().delay(2)):
        assert eval(repr(box)) == box
    wire = Wire("X").delay().dagger()
    assert eval(repr(wire), {"feedback": feedback}).to_tree() == wire.to_tree()


def test_monoidal_imports():
    from discopy import feedback, traced
    for package in feedback, traced:
        namespace = {}
        exec(f"from {package.__name__}.monoidal import *", namespace)
        for name in ("Wire", "Ty", "Nat", "Diagram", "Box", "Trace"):
            assert not hasattr(package, name)
            assert namespace[name] is getattr(package.monoidal, name)
            assert namespace[name].__module__ == package.monoidal.__name__
        assert ("TraceTerm" in namespace) == (package is traced)
        assert not hasattr(package, "TraceTerm")
    for name in ("monoidal", "spacial", "balanced", "symmetric",
                 "copydiscard", "comarkov", "biproduct"):
        assert not hasattr(getattr(feedback, name), "TraceTerm")
        level = getattr(traced, name)
        assert level.TraceTerm is level.TermBase.TraceTerm


def test_delayed_pivotal_diagrams():
    from discopy import pivotal
    X = pivotal.Ty("X")
    cup, cap = pivotal.Cup(X, X.r), pivotal.Cap(X.r, X)
    snake = X @ cap >> cup @ X
    assert snake.delay() == X.d @ pivotal.Cap(X.r.d, X.d)\
        >> pivotal.Cup(X.d, X.r.d) @ X.d
    assert cup.delay().dagger() == cup.dagger().delay()
    f = pivotal.Box("f", X, X @ X)
    for g in (f.delay().dagger(), f.delay().r, f.delay().l):
        assert g.time_step == 1
    assert f.delay().dagger() == f.dagger().delay()
    assert f.delay().r == f.r.delay()
    for box in (f.delay().dagger(), f.delay().r.dagger()):
        assert eval(repr(box), {"pivotal": pivotal}) == box


def test_traced_levels_with_duals():
    from discopy import compact, hypergraph, pivotal, ribbon
    for module in (pivotal, ribbon, compact, hypergraph):
        X = module.Ty("X")
        f = module.Box("f", X @ X, X @ X)
        assert X.delay() != X and X.delay().r == X.r.delay()
        assert f.trace() == f.feedback() == module.Trace(f)
        assert f.trace(left=True) == module.Trace(f, left=True)
        assert f.trace().open_traces() == X @ module.Diagram.caps(X, X.r)\
            >> f @ X.r >> X @ module.Diagram.cups(X, X.r)
        assert module.Trace(f, mem=X @ X).open_traces()\
            == f.trace(2).open_traces()
        assert f.delay().trace() == f.trace().delay()
        g = module.Box("g", X @ X.delay(), X @ X)
        assert isinstance(g.feedback(), module.Feedback)
        assert not isinstance(g.feedback(), module.Trace)
        assert g.feedback().open_traces() == g.feedback()
        k = module.Box("k", X.delay() @ X @ X, X @ X @ X)
        nested = k.trace().feedback(mem=X, left=True)
        assert isinstance(nested, module.Feedback)
        assert nested.open_traces()\
            == k.trace().open_traces().feedback(mem=X, left=True)
    spider = hypergraph.Spider(1, 2, hypergraph.Ty("X"))
    assert spider.delay() == hypergraph.Spider(1, 2, hypergraph.Ty("X").d)


def test_time_stepped_wires_below_feedback():
    from discopy import compact, hypergraph, pivotal
    from discopy.feedback import closed, copydiscard
    X = copydiscard.Ty("X")
    assert X.delay() != X and X.delay().inside[0].time_step == 1
    f = copydiscard.Box("f", X @ X.delay(), X @ X)
    assert isinstance(f.feedback(), copydiscard.Feedback)
    assert isinstance(copydiscard.Box("g", X @ X, X @ X).trace(), copydiscard.Trace)
    Y = pivotal.Ty("Y")
    assert Y.delay().l == Y.l.delay() and Y.delay().l.l == Y.delay()
    g = pivotal.Box("g", Y @ Y.delay(), Y @ Y)
    assert isinstance(g.feedback(), pivotal.Feedback)
    assert g.delay().time_step == 1
    assert hypergraph.Ty("Z").delay().r == hypergraph.Ty("Z").r.delay()
    Y = closed.monoidal.Ty("Y")
    g = closed.monoidal.Box("g", Y @ Y.delay(), Y @ Y)
    assert isinstance(g.feedback(), closed.monoidal.Feedback)
    assert g.delay().time_step == 1 and (Y << Y).delay() != Y.d << Y.d
    for level in (closed.monoidal, closed.copydiscard):
        Z = level.Ty("Z")
        F = level.Functor.below(compact.Diagram)(
            {Z: compact.Ty("Z")}, {}, dom=level.Diagram, cod=compact.Diagram)
        assert F(level.Eval(Z << Z).delay()) == F(level.Eval(Z << Z)).delay()


def test_generated_boxes_at_every_level():
    import pickle
    from discopy import compact, dataflow, hypergraph, pivotal, ribbon
    from discopy.feedback import (
        balanced, biproduct, closed, comarkov, copydiscard, symmetric)
    from discopy.utils import dumps, factory_name, loads
    for module in (balanced, symmetric, copydiscard, comarkov, biproduct,
                   pivotal, ribbon, compact, hypergraph, closed.monoidal, closed.balanced,
                   closed.symmetric, closed.copydiscard,
                   dataflow.symmetric, dataflow.copydiscard):
        diagram = module.Diagram
        for name in ("Feedback", "Trace"):
            cls = getattr(module, name)
            assert cls.__module__ == module.__name__ and cls.__doc__
            assert issubclass(cls, module.Box)
            assert issubclass(cls, globals()[name])
            assert factory_name(cls) == module.__name__.removeprefix(
                "discopy.") + "." + name
        assert diagram.Feedback is module.Feedback
    for module in (balanced, symmetric, copydiscard, comarkov, biproduct,
                   dataflow.symmetric, dataflow.copydiscard):
        X = module.Ty("X")
        f = module.Box("f", X @ X.delay(), X @ X)
        for box in (f.feedback(), module.Box("g", X @ X, X @ X).trace()):
            assert type(box).__module__ == module.__name__
            assert eval(repr(box), {module.__name__.split(".")[-1]: module,
                                    "feedback": __import__(
                                        "discopy.feedback").feedback,
                                    "dataflow": dataflow}) == box
            assert pickle.loads(pickle.dumps(box)) == box
            assert loads(dumps(box)) == box
    assert pivotal.Diagram.Trace is pivotal.Trace


def test_structural_boxes_have_no_time_step():
    from discopy.feedback import closed, copydiscard
    from discopy.quantum.gates import CX, Copy, Match
    assert Copy().delay(2).time_step == Match().delay(2).time_step == 2
    assert Copy().delay(2).reset() == Copy()
    X, Y = closed.copydiscard.Ty("X"), closed.copydiscard.Ty("Y")
    copy = closed.copydiscard.Copy(X).delay(42)
    assert copy.time_step is None and copy.dom == X.delay(42)
    assert copy.reset() == copy and str(copy) == "Copy(X.delay(42))"
    assert closed.copydiscard.Box("f", X, X).delay(42).time_step == 42
    ev = closed.copydiscard.Eval(X << Y)
    assert ev.delay(2).time_step == 2 and ev.delay(2).reset() == ev
    assert CX.delay(2).time_step == 2 and CX.delay(2).reset() == CX


def test_structural_boxes_delay_through_their_arguments():
    import pickle
    from discopy import hypergraph, pivotal
    from discopy.feedback import (
        balanced, biproduct, comarkov, copydiscard, symmetric)

    def cases(module, *builds):
        X, Y = module.Ty("X"), module.Ty("Y")
        return [(build(X, Y), build(X.d, Y.d)) for build in builds]
    for box, delayed in (
            *cases(symmetric, symmetric.Swap,
                   lambda x, y: symmetric.Permutation(x @ y @ x, [2, 0, 1])),
            *cases(copydiscard, lambda x, _: copydiscard.Copy(x, 3),
                   lambda x, _: copydiscard.Discard(x)),
            *cases(comarkov, lambda x, _: comarkov.Merge(x)),
            *cases(biproduct,
                   lambda x, _: biproduct.Matrix(x @ x, x, [[2], [1]]),
                   lambda x, _: biproduct.Noise(x)),
            *cases(balanced,
                   lambda x, y: balanced.Braid(x, y, is_dagger=True),
                   lambda x, _: balanced.Twist(x).dagger())):
        assert box.delay() == delayed and box.delay().time_step is None
        assert box.delay(2) == box.delay().delay()
        assert box.delay(2).reset() == box.delay(2)
        assert pickle.loads(pickle.dumps(box)) == box
    Z = pivotal.Ty("Z")
    for box in (pivotal.Cup(Z, Z.r), pivotal.Cap(Z.r, Z)):
        assert box.delay() == type(box)(Z.d if box.left == Z else Z.r.d,
                                        Z.r.d if box.left == Z else Z.d)
        assert pickle.loads(pickle.dumps(box)) == box
    W = hypergraph.Ty("W")
    for is_dagger in (False, True):
        spider = hypergraph.Spider(1, 2, W, .5, is_dagger=is_dagger)
        assert spider.delay() == hypergraph.Spider(
            1, 2, W.d, .5, is_dagger=is_dagger)
        assert spider.delay().delay(-1) == spider
        assert pickle.loads(pickle.dumps(spider)) == spider


def test_delayed_bubbles_are_boxes_and_delay_distributes_over_sums():
    import pickle
    from discopy import compact, feedback, hypergraph, pivotal, ribbon
    from discopy.feedback import (
        balanced, biproduct, closed, comarkov, copydiscard, symmetric)
    from discopy.utils import dumps, loads
    modules = (feedback.monoidal, balanced, symmetric, copydiscard,
               comarkov, biproduct, pivotal,
               ribbon, compact, hypergraph, closed.monoidal, closed.balanced,
               closed.symmetric, closed.copydiscard)
    namespace = {module.__name__.split(".")[-1]: module for module in modules}
    namespace["feedback"] = feedback
    for module in modules:
        X, Y = module.Ty("X"), module.Ty("Y")
        f, g = module.Box("f", X, Y), module.Box("g", X, Y)
        h = module.Box("h", Y, Y)
        F = module.Functor(lambda ob: ob, lambda box: box)
        bubble = f.bubble()
        delayed = bubble.delay()
        assert type(delayed) is type(bubble) and delayed.time_step == 1
        assert delayed.args == (f, ) and (delayed.dom, delayed.cod) == (
            X.d, Y.d)
        assert delayed.reset() == bubble and delayed != f.delay().bubble()
        assert delayed == module.Bubble(f, time_step=1) == f.bubble(time_step=1)
        assert bubble.delay(2) == delayed.delay()
        assert delayed.dagger() == bubble.dagger().delay()
        assert (bubble >> h).delay() == delayed >> h.delay()
        assert F(delayed) == F(bubble).delay()
        assert eval(repr(delayed), namespace) == delayed
        assert eval(str(delayed), dict(f=f)) == delayed
        assert loads(dumps(delayed)) == delayed
        assert pickle.loads(pickle.dumps(delayed)) == delayed
        if hasattr(bubble, "rotate"):
            assert delayed.r == bubble.r.delay() and delayed.r.l == delayed
            assert loads(dumps(delayed.r)) == delayed.r
        assert (f + g).delay() == f.delay() + g.delay()
        assert ((f + g) >> h).delay() == (f + g).delay() >> h.delay()
        assert (f + g).delay(2) == (f + g).delay().delay()
        assert F((f + g).delay()) == F(f + g).delay()
    noisy = copydiscard.Box("f", copydiscard.Ty("X"), copydiscard.Ty("X")).bubble(
        is_deterministic=False)
    assert not noisy.delay().is_deterministic


def test_Ty_has_canonical_instances():
    assert Ty.Box is Wire
    for law in Ty.axioms.values():
        if law.name != "str_transparency":  # a canonical wire is coloured
            equation = law.canonical()
            assert equation is NotImplemented or equation, law


def test_delay_types():
    from discopy.feedback.closed.copydiscard import Product, Ty, Unitype
    from discopy.utils import dumps, loads
    U = Ty(Unitype())
    X, Y = map(Ty, "XY")
    for typ in (X, X << Y, Y >> X, X ** Y, X * Y, X.product(Y, X),
                Ty(Product()), U):
        delayed = typ.delay()
        assert delayed != typ and delayed.delay(-1) == typ
        assert delayed.delay(2) == typ.delay(3) and typ.d.d == typ.delay(2)
        assert eval(repr(delayed), Ty.environment()) == delayed
        assert loads(dumps(delayed)) == delayed
        assert hash(delayed) == hash(typ.delay().delay(-1).delay())
    assert U.delay() == (U >> U).delay() != U.delay() >> U.delay()
    assert (X << Y).delay() != X.delay() << Y.delay()
    assert (Y >> X).delay() != Y.delay() >> X.delay()
    assert (X ** Y).delay() != X.delay() ** Y.delay()
    assert (X * Y).delay() != X.delay() * Y.delay()
    assert (X << Y).delay().inside[0].base == X
    assert str((X << Y).delay()) == "(Y >> X).d"
    assert str((X * Y).delay(4)) == "(X * Y).delay(4)"


def test_delay_diagrams():
    from discopy.drawing import string
    from discopy.feedback.closed.copydiscard import (
        Box, Copy, Diagram, Discard, Functor, Pack, Ty, Unpack)
    from discopy.utils import dumps, loads
    X, Y, Z = map(Ty, "XYZ")
    f = Box("f", X @ Y, Z)
    diagrams = [
        f.curry(), f.curry(left=False), Diagram.ev(Z, Y),
        Diagram.ev(Z, Y, left=False),
        Pack(X * Y), Unpack(X * Y), Copy(X) >> X @ Discard(X)]
    for diagram in diagrams:
        delayed = diagram.delay()
        assert (delayed.dom, delayed.cod) == (
            diagram.dom.delay(), diagram.cod.delay())
        assert Diagram(delayed.inside, delayed.dom, delayed.cod) == delayed
        assert delayed != diagram and delayed.delay(-1) == diagram
        assert delayed.delay(2) == diagram.delay(3)
        assert loads(dumps(delayed)) == delayed
        assert Functor.id(Diagram)(delayed) == delayed
        assert delayed.to_drawing().dom == string.Diagram.id(delayed.dom).dom
        for box in delayed.boxes:
            assert eval(repr(box), Diagram.environment()) == box
    assert f.curry().delay().cod == (Z << Y).delay() != Z.d << Y.d
    assert f.curry().delay().arg == f


def test_Curry_of_no_wire_maps_as_its_argument():
    from discopy.feedback.closed.copydiscard import Box, Curry, Diagram, Functor, Ty
    X, Y, Z = map(Ty, "XYZ")
    f = Box("f", X @ Y, Z)
    for left in (True, False):
        for curry, arg in [(Curry(f, 0, left), f),
                           (Curry(f, 0, left).delay(), f.delay())]:
            assert Functor.id(Diagram)(curry) == arg


def test_foliation_with_traces_and_permutations():
    from discopy.feedback.symmetric import (
        Box, Diagram, Equation, Permutation, Swap, Ty)
    from discopy import tensor
    X, Y = map(Ty, "XY")
    f, g, h = Box("f", X @ X, X @ X), Box("g", Y @ X @ X, X), Box("h", X, X)
    F = tensor.Functor(
        {X: 2, Y: 3},
        {f: list(range(16)), g: list(range(24)), h: [1, 2, 3, 4]},
        dom=Diagram)
    for diagram in [
            f.trace() @ h,
            h @ f.trace(left=True) >> Swap(X, X),
            Permutation(X @ Y @ X, [1, 2, 0]) >> g,
            Swap(X, Y) @ X >> Y @ f.trace() @ X >> Y @ h @ h]:
        foliated = diagram.foliation()
        assert foliated.boxes == diagram.boxes
        assert Equation(foliated, diagram)
        assert F(foliated) == F(diagram)
    assert len((f.trace() @ h).foliation()) == 1


def test_foliation_idempotence():
    """ States keep their offsets and plumbing composes, whatever the
    number of boxes in a layer. """
    from discopy.feedback.symmetric import (
        Box, Diagram, Equation, Layer, Swap, Trace, Ty)
    X, Y = map(Ty, "XY")
    s, t, u = Box("s", Ty(), X), Box("t", Ty(), Y), Box("u", Ty(), X)
    f, g = Box("f", Ty(), X @ X @ X), Box("g", X, X)
    traced = Trace(Diagram((Layer(X, f), ), X, X @ X @ X @ X), left=False)
    for diagram in (s @ t @ u, s @ g @ u, s @ t >> Swap(X, Y), traced):
        foliated = diagram.foliation()
        assert Equation(diagram, foliated)
        assert foliated.foliation() == foliated


def test_free_delay_category():
    import pickle
    from discopy.feedback import cat
    from discopy.utils import dumps, loads
    X, Y = cat.Ob("X"), cat.Ob("Y")
    f = cat.Box("f", X, Y, data=[1]).delay(2)
    for term in (X.delay(), f, f >> f[::-1], f.bubble(name="b").delay()):
        assert loads(dumps(term)) == term
        assert pickle.loads(pickle.dumps(term)) == term
    assert f.delay(-2) == cat.Box("f", X, Y, data=[1]) != f
    assert f.bubble().delay().args == (f, )
    with raises(NotImplementedError):
        f.delay(-3)
    with raises(TypeError):
        cat.Box("f", X, Y, time_step=1.5)
    g = cat.Box("g", X, Y)
    assert str(g.bubble().delay()) == "(g).bubble().d"
    assert eval(str(g.bubble().delay()), {"g": g}) == g.bubble().delay()
    assert g.bubble(time_step=1) == g.bubble().delay() != g.delay().bubble()
    for time_step, error in ((-1, NotImplementedError), (1.5, TypeError)):
        with raises(error):
            cat.Box.from_tree(dict(f.to_tree(), time_step=time_step))
    assert cat.Arrow.Atom is cat.Box


def test_draw_the_trace_of_ribbons():
    from discopy import config
    from discopy.feedback import balanced
    X = balanced.Ty("X")
    for left in (False, True):
        ribbon = balanced.Braid(X, X).trace(left=left).to_braided()
        drawing = ribbon.to_drawing()
        assert len(drawing.dom) == len(drawing.cod) == len(ribbon.dom) == 2
        braid = balanced.Braid(X, X).to_braided().to_drawing()
        assert drawing.width == braid.width + 1 + config.DRAWING_DEFAULT[
            "ribbon_width"]


def test_functor_into_a_traced_category_delays_only_unmapped_boxes():
    from discopy.python import Function
    X = Ty("X")
    f = Box("f", X, X)
    ob = {X: int, X.delay(): int}
    double = Function(lambda n: 2 * n, int, int)
    triple = Function(lambda n: 3 * n, int, int)
    assert Functor(ob, {f.delay(): double}, cod=Function)(f.delay())(1) == 2
    assert Functor(ob, {f: triple}, cod=Function)(f.delay())(1) == 3
    assert Functor({X: int}, {f: triple}, cod=Function)(
        (f >> f).delay())(1) == 9


def test_functor_into_function_resets_an_unmapped_delayed_wire():
    from discopy import python
    X = Ty("X")
    f = Box("f", X, X)
    F = Functor({X: int}, {f: lambda n: n + 1}, cod=python.Function)
    assert F(X.delay()) == F(X)
    assert F((f >> f).delay())(1) == 3


def test_functor_maps_a_delayed_wire_it_is_given():
    from discopy.python import Function
    X, Y, Z = map(Ty, "XYZ")
    assert Functor({X: Y, X.delay(): Z}, {})(X.delay()) == Z
    assert Functor({X: int, X.delay(): str}, {}, cod=Function)(X.delay())\
        == Function.ob(str)


def test_functor_keeps_the_whisker_of_a_nested_trace():
    X = Ty("X")
    f = Box("f", X @ X, X @ X)
    F = Functor(lambda ob: ob, lambda box: box)
    for d in [(f.trace() @ X).trace(), (X @ f.trace()).trace(),
              (f.trace() >> Box("g", X, X)).trace(left=True)]:
        assert F(d) == d


def test_drawing_name_of_a_delayed_exponential():
    from discopy.feedback.closed import copydiscard, monoidal, symmetric
    for level in (monoidal, symmetric, copydiscard):
        X, Y = level.Ty("X"), level.Ty("Y")
        assert (X >> Y).delay().to_drawing().inside[0].name == "(X >> Y).d"


def test_closed_markov_is_closed_symmetric():
    from discopy.feedback.closed import copydiscard, symmetric
    X, Y = copydiscard.Ty("X"), copydiscard.Ty("Y")
    swap = copydiscard.Swap(X, Y).delay()
    assert isinstance(swap, symmetric.Swap) and isinstance(X, symmetric.Ty)
    assert isinstance(copydiscard.Box("f", X, Y).curry(), symmetric.Diagram)


def test_TraceTerm():
    from discopy.traced import copydiscard
    from discopy.traced.monoidal import (
        Ty, Box, Constant, Variable, TraceTerm, Functor)
    X, U, V = map(Ty, "XUV")
    f = Box("f", X @ U @ V, X @ U @ V)
    a = Variable("a", X)
    term = (U @ V)(lambda w0, w1: Constant(f)(a, w0, w1))
    traced = TraceTerm(term.variables, term.body)
    assert traced.eval() == f.trace(2) and traced.cod == X
    with raises(ValueError):
        U.trace(lambda w: Constant(Box("g", U @ X, X @ U))(w, a))
    F = Functor({X: X @ X, U: U}, lambda box: Box(
        box.name.upper(), F(box.dom), F(box.cod)))
    h = Box("h", X @ U, X @ U)
    assert U.trace(lambda w: Constant(h)(a, w)).eval(F) == F(h.trace())
    X, U = copydiscard.Ty("X"), copydiscard.Ty("U")
    k = copydiscard.Box("k", X @ U @ U, X @ U)
    a = copydiscard.Variable("a", X)
    shared = U.trace(lambda w: copydiscard.Constant(k)(a, w, w))
    assert isinstance(shared, copydiscard.TraceTerm)
    assert shared.eval() == (
        X @ copydiscard.Diagram.copy(U) >> k).trace()


def test_FeedbackTerm():
    from discopy import stream
    from discopy.feedback import symmetric as S

    def streams(term):
        ob = S.Functor(lambda x: stream.Ty.sequence(x.generator.reset().name),
                       cod=stream.Stream)
        F = S.Functor(ob, lambda f: stream.Stream.sequence(
            f.name, ob(f.dom), ob(f.cod)), cod=stream.Stream)
        return stream.up_to_memory(F(term.eval()))

    x, s, u = map(S.Ty, "xsu")
    f = S.Constant(S.Box("f", x @ s.d, x @ s))
    g, h = S.Constant(S.Box("g", x, x)), S.Constant(S.Box("h", x @ s.d, x @ s))
    binder = s.feedback(lambda b, t: f(b, t), dom=x)
    assert binder.eval() == f.box.feedback()
    with raises(ValueError):
        S.FeedbackTerm((), (S.Variable("t", s), ), S.Variable("t", s))
    tight = (x(lambda a: binder(g(a))), x(lambda a: binder.tighten(g(a))))
    assert tight[0].eval() != tight[1].eval()
    assert streams(tight[0]) == streams(tight[1])
    strong = (x @ x)(lambda a, b: s.feedback(lambda t: (g(a), h(b, t))))
    floated = S.Kappa(strong.variables, strong.body.strengthen())
    assert str(floated) == "(x @ x)(lambda a, b: (g(a), s.feedback(lambda t: "\
        "h(b, t))))"
    assert streams(strong) == streams(floated)
    k = S.Constant(S.Box("k", x @ s.d @ u.d, x @ s @ u))
    both = x(lambda a: (s @ u).feedback(lambda b, c, d: k(b, c, d))(a))
    slid = x(lambda a: both.body.func.slide([1, 0])(a))
    assert slid != both and slid.canonical_form() == both.canonical_form()
    assert streams(slid) == streams(both) != streams(x(lambda a: g(a)))
    nested = x(lambda a: s.feedback(lambda b, c: u.feedback(
        lambda e: k(b, c, e)))(a))
    assert nested.canonical_form().alpha_eq(both.canonical_form())
    for term in (both, slid, nested, strong, tight[1]):
        closed = term.closure()
        assert closed.eval().to_term() == closed.canonical_form()


def test_open_binders_slide_on_the_nose():
    from itertools import permutations
    from discopy.feedback import symmetric as S
    from discopy.monoidal import let
    x, s, u, v = map(S.Ty, "xsuv")
    f = S.Constant(S.Box("f", s.d @ u.d @ v.d, x))
    g = S.Constant(S.Box("g", x, x @ x))
    h, k, m = (S.Constant(S.Box(n, x, o)) for n, o in zip("hkm", (s, u, v)))

    def closed(slide):
        return (x @ x)(lambda a, w: let(g(w), lambda y, z: (s @ u @ v).feedback(
            lambda c, d, e: (f(c, d, e), h(z), k(a), m(y))).slide(slide)))
    forms = {closed(list(p)).canonical_form() for p in permutations(range(3))}
    assert len(forms) == 1
    form, = forms
    assert str(form) == "(x @ x)(lambda a, w: let(g(w), lambda y, z: "\
        "(s @ u @ v).feedback(lambda a, y, z, c, d, e: "\
        "(f(c, d, e), h(z), k(a), m(y)), dom=x @ x @ x)(a, y, z)))"
    for p in permutations(range(3)):
        assert closed(list(p)).eval().to_term() == form


def test_fix_and_gfix():
    from discopy.feedback import copydiscard as M
    x = M.Ty('x')
    f, g = M.Constant(M.Box('f', x, x)), M.Constant(M.Box('g', x.d, x))
    traced, guarded = x.fix(lambda a: f(a)), x.gfix(lambda a: g(a))
    assert isinstance(traced, M.Term) and traced.cod == x
    assert isinstance(guarded, M.FeedbackTerm) and guarded.cod == x
    assert str(traced) == "x.fix(lambda a: f(a))"
    assert str(guarded) == "x.gfix(lambda a: g(a))"
    assert traced.eval() == (f.box >> M.Diagram.copy(x)).trace()
    assert guarded.eval() == (g.box >> M.Diagram.copy(x)).feedback()
    for term in (traced, guarded):
        assert term.eval().to_term() == term


def test_the_nest_of_n_wires_is_built_in_one_pass(monkeypatch):
    # next#541: the nest of n one-wire traces recursed once per wire and
    # each level rebuilt types of length n wire by wire, so it was quadratic.
    def nested(self, dom, cod, mem, left):
        """ The recursion the nest was built by, one wire split off. """
        size = len(mem)
        fed = self.dom[:size] if left else self.dom[len(self.dom) - size:]
        if size == 1:
            return self.feedback(dom=dom, cod=cod, mem=mem, left=left)
        if left:
            return nested(nested(
                self, fed[1:] @ dom, mem[1:] @ cod, mem[:1], True),
                dom, cod, mem[1:], True)
        return nested(nested(
            self, dom @ fed[:-1], cod @ mem[:-1], mem[-1:], False),
            dom, cod, mem[:-1], False)

    X, Y, Z = map(Ty, "XYZ")
    for n in range(1, 5):
        mem = (X @ Y @ Z) ** n
        for left in (False, True):
            for fed in (mem, mem.delay()):
                f = Box("f", fed @ X if left else X @ fed,
                        mem @ Y if left else Y @ mem)
                assert f.feedback(mem=mem, left=left)\
                    == nested(f, X, Y, mem, left)
    from discopy import monoidal
    cast, wires = monoidal.Ty.cast_wire, []
    monkeypatch.setattr(monoidal.Ty, "cast_wire", lambda self, obj: (
        wires.append(obj), cast(self, obj))[1])
    counts = []
    for n in (64, 512):
        f = Box("f", X ** (n + 1), X ** (n + 1))
        wires.clear()
        assert f.trace(n).dom == X
        counts.append(len(wires))
    assert counts[1] <= 8 * counts[0]


def test_feedback_into_a_codomain_without_it_raises():
    """ It was sent to a bubble, which forgets the memory. """
    from discopy import symmetric as plain
    from discopy.feedback import symmetric
    X, x = symmetric.Ty("x"), plain.Ty("x")
    h = symmetric.Box("h", X @ X.delay(), X @ X)
    F = symmetric.Functor(
        {X: x}, {h: plain.Box("h", x @ x, x @ x)}, cod=plain.Diagram)
    with raises(TypeError, match="FeedbackCategory"):
        F(h.feedback())


def test_reading_a_statement_of_a_statement_of_a_variable():
    """ The inner statement named the wire of the outer binder (#1544). """
    term = TermBase.generate(
        Ty("a"), [2, 0, 0, 0, 2, 0, 1, 0, 0, 2, 1], [Ty("a")], ["x"])
    assert TermBase.reading(term)
