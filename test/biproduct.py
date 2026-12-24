from pytest import importorskip, raises

from discopy import matrix
from discopy.biproduct import (
    Box, Copy, Diagram, Discard, Equation, Functor, Id, Matrix, Merge, Noise,
    Paths, Sum, TermBase, Ty)
from discopy.utils import AxiomError

X, Y = map(Ty, "XY")
f, g = Box("f", X, X), Box("g", X, X)


def test_Equation_counts_and_orders_paths():
    assert not Equation(Copy(X) >> Merge(X), Id(X))
    assert not Equation(Copy(X) >> f @ f >> Merge(X), f)
    assert Equation(Copy(X) >> f @ g >> Merge(X), Copy(X) >> g @ f >> Merge(X))
    assert not Equation(f >> g, g >> f)
    assert Equation(f + g + f, Copy(X, 3) >> f @ g @ f >> Merge(X, 3))
    assert Equation(Sum((), X, X), Discard(X) >> Noise(X))


def test_Equation_whatever_the_backend():
    importorskip("torch")
    with matrix.backend("pytorch"):
        assert Equation(Copy(X) >> f @ f >> Merge(X), f + f)
        assert not Equation(Copy(X) >> Merge(X), Id(X))


def test_Equation_reads_components():
    h = Box("h", X @ Y, X @ Y)
    left, right = X @ Noise(Y) >> h, Noise(X) @ Y >> h
    assert Equation(h, left @ right >> Diagram.merge(X @ Y))
    assert not Equation(h, left @ right >> Diagram.merge(X @ Y) >> h)
    assert not Equation(left >> X @ Discard(Y), Box("k", X, X))
    with raises(AxiomError, match="parallel"):
        Equation(Id(X), Id(Y))


def test_Matrix_errors():
    with raises(ValueError, match="2 rows of 1 entries"):
        Matrix(X @ X, X, [[1]])
    with raises(ValueError, match="natural number of paths"):
        Matrix(X, X, [[-1]])
    with raises(AxiomError, match="no path from Y to X"):
        Matrix(Y, X, [[1]])
    assert Matrix(Y, X, [[0]]) == (Discard(Y) >> Noise(X)).foliation()


def test_Matrix_plumbing():
    assert (X @ Copy(X)).inside[0].boxes_or_types == (
        Matrix(X @ X, X @ X @ X, [[1, 0, 0], [0, 1, 1]]), )
    assert Diagram.copy(X @ Y) == Matrix(
        X @ Y, X @ Y @ X @ Y, [[1, 0, 1, 0], [0, 1, 0, 1]])
    assert Diagram.noise(X @ Y) == Matrix(Ty(), X @ Y, [])
    assert Matrix(X @ Y, Ty(), [[], []]).dagger() == Diagram.noise(X @ Y)


def test_Functor_matrix():
    F = Functor({X: 2, Y: 1}, {f: [[1, 1], [0, 1]]}, cod=matrix.Matrix[int])
    plumbing = Matrix(X @ Y, Y @ X, [[0, 2], [3, 0]])
    assert F(plumbing) == matrix.Matrix[int](
        [[0, 2, 0], [0, 0, 2], [3, 0, 0]], 3, 3)
    assert F(Copy(X) >> f @ X >> Merge(X)) == matrix.Matrix[int](
        [[2, 1], [0, 2]], 2, 2)
    G = Functor({X: X @ Y, Y: Ty()}, {})
    assert G(plumbing) == Matrix(X @ Y, X @ Y, [[2, 0], [0, 2]])\
        == Diagram.matrix([[0, 2], [3, 0]], [X @ Y, Ty()], [Ty(), X @ Y])
    assert Functor({X: X, Y: Y}, {})(plumbing) == plumbing


def test_Functor_matrix_into_copies_and_merges():
    from discopy.cospan.hypergraph import Hypergraph
    H = Hypergraph[Diagram]
    assert Matrix(X, X @ X, [[1, 2]]).to_hypergraph()\
        == H.copy(X, 3) >> X @ H.merge(X)
    assert (Discard(X) >> Noise(X)).to_hypergraph()\
        == H.discard(X) >> H.noise(X)
    assert H.from_function([1, 1], X @ Y) == H.noise(X) @ H.merge(Y)
    assert H.merge(X).boxes == (Merge(X), )
    assert Equation((Copy(X) >> Merge(X)).simplify(), Matrix(X, X, [[2]]))


def test_discard_after_merge():
    from discopy.traced import biproduct as bp
    A = bp.Ty("a")
    h = bp.Box("h", A, A @ A)
    merged = h >> bp.Merge(A) >> bp.Discard(A)
    separate = h >> bp.Discard(A) @ bp.Discard(A)
    assert bp.Equation(merged, separate)
    assert merged.to_hypergraph() != separate.to_hypergraph()
    assert bp.Diagram.hypergraph_section(merged)
    assert bp.Diagram.hypergraph_section(separate)


def test_TermBase_reads_a_copy_as_wiring():
    """ A term that uses a variable twice evaluates to a copy, which reads
    back as wiring, so that the reading is the canonical form (next#938). """
    A = Ty("A")
    term = TermBase.generate(A, [1, 0, 0, 0, 1], [A], [None])
    assert str(term) == "A(lambda x0: c0(x0, x0))"
    assert TermBase.reading(term)
    h = Box("h", Y @ X @ X, X)
    assert str((Diagram.from_cofunction([1, 0, 0], X @ Y) >> h).to_term())\
        == "(X @ Y)(lambda x0, x1: h(x1, x0, x0))"
    assert "Merge(X)" in str((Merge(X) >> f).to_term())


def test_to_map_and_requires_biproduct_codomain():
    from discopy import comarkov, feedback, hypergraph, copydiscard, symmetric
    plumbing = Matrix(X @ Y, Y @ X, [[0, 2], [3, 0]])
    for diagram in (
            Copy(X), Merge(X), Discard(X), Noise(X),
            Matrix(X, X, [[2]]), Matrix(X, X, [[0]]), plumbing):
        mapped = diagram.to_map()
        assert (mapped.dom, mapped.cod) == (diagram.dom, diagram.cod)
    assert Copy(X).to_hypergraph().dom == X
    assert Matrix(X, X, [[2]]).to_hypergraph().dom == X
    assert (f >> Matrix(X, X, [[2]])).to_drawing().dom == f.dom.to_drawing()

    for mod in (hypergraph, copydiscard, comarkov, symmetric):
        with raises(TypeError, match="BiproductCategory"):
            Functor({X: mod.Ty("X")}, {}, cod=mod.Diagram)

    fbp = feedback.biproduct
    V = fbp.Ty("V")
    for diagram in (
            fbp.Copy(V), fbp.Merge(V), fbp.Discard(V), fbp.Noise(V),
            fbp.Matrix(V, V, [[2]])):
        mapped = diagram.to_map()
        assert (mapped.dom, mapped.cod) == (diagram.dom, diagram.cod)


def test_Paths_cast_equality_and_arithmetic():
    assert Paths.cast(0) == Paths() == 0
    assert Paths.cast(2) == Paths({(): 2}) == 2
    for invalid in (None, "", [], "foo", True, False, 1.5):
        with raises(TypeError):
            Paths.cast(invalid)
        assert Paths() != invalid and invalid != Paths()
        assert Paths({(): 1}) != invalid and invalid != Paths({(): 1})
        assert Paths.__eq__(Paths(), invalid) is NotImplemented
        assert Paths.__add__(Paths(), invalid) is NotImplemented
        assert Paths.__mul__(Paths(), invalid) is NotImplemented
        assert Paths.__rmul__(Paths(), invalid) is NotImplemented
        with raises(TypeError):
            _ = Paths() + invalid
        with raises(TypeError):
            _ = invalid + Paths()
        with raises(TypeError):
            _ = Paths() * invalid
        with raises(TypeError):
            _ = invalid * Paths()
    neg = -1
    with raises(ValueError):
        Paths.cast(neg)
    assert Paths() != neg and neg != Paths()
    for expr in (
            lambda: Paths() + (-1), lambda: (-1) + Paths(),
            lambda: Paths() * (-1), lambda: (-1) * Paths()):
        with raises(ValueError):
            expr()


def test_Equation_unhashable_data_and_to_paths_entries():
    u1 = Box("f", X, X, data=[1, 2])
    u2 = Box("f", X, X, data=[1, 2])
    u3 = Box("f", X, X, data=[1, 3])
    d1 = Box("f", X, X, data={"a": 1, "b": 2})
    d2 = Box("f", X, X, data={"b": 2, "a": 1})
    assert Equation(u1 >> Copy(X), Copy(X) >> u1 @ u1)
    assert Equation(u1, u2)
    assert not Equation(u1, u3)
    assert Equation(d1, d2)
    assert Equation(u1.dagger(), u2.dagger())
    assert u1.to_paths()[2].conjugate() == u1.dagger().to_paths()[2]
    assert "data=[1, 2]" in repr(u1.to_paths()[2])
    assert Equation(u1 + u2, Copy(X) >> u1 @ u2 >> Merge(X))
    assert Equation(u1.bubble(), u2.bubble())

    for diagram in (
            Id(X), Copy(X), Merge(X), Discard(X) >> Noise(X),
            Matrix(X, X, [[2]]), f, u1):
        _, _, paths = diagram.to_paths()
        assert all(isinstance(entry, Paths) for entry in paths.array.flat)


def test_structural_boxes():
    from hypothesis import given, settings, strategies as st
    from discopy import feedback
    fbp = feedback.biproduct
    for cls in (
            Matrix, Copy, Discard, Merge, Noise,
            fbp.Matrix, fbp.Copy, fbp.Discard, fbp.Merge, fbp.Noise):
        assert cls in cls.ar.structural_boxes

        @settings(max_examples=5, database=None, deadline=None)
        @given(st.just(cls), cls.strategy())
        def check(expected, box):
            assert isinstance(box, expected)

        check()
