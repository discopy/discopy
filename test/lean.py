from pathlib import Path

from discopy import lean

ABC = Path(__file__).parents[1] / "discolean" / "DisCoLean" / "ABC.lean"


def test_abc_is_generated():
    "discolean/DisCoLean/ABC.lean is what `python -m discopy.lean` prints."
    assert ABC.read_text(encoding="utf-8") == lean.generate()


def test_monoid_composition_is_its_tensor():
    "The laws of a coloured monoid relate its ``comp`` to its ``tensor``."
    assert "cat.comp f g = cat.tensor f g" in lean.generate()


def test_to_lean_rewrites_and_functors():
    "Parallel steps compose one after the other, a functor states its images."
    from discopy.monoidal import (
        Box, Diagram, Functor, Interchanging, Rewrite, Ty)
    from discopy.rewrite import Layer, Step
    X = Ty("X")
    f, g = Box("f", X, X), Box("g", X, X)
    a, b = Interchanging(f, g), Interchanging(g, f)
    parallel = Rewrite(
        (Layer(a.hole @ b.hole), ), a.dom @ b.dom, a.cod @ b.cod)
    context = {Diagram: "C", X: "X", f: "f", g: "g", a: "a", b: "b",
               "Signature": "S", "Step": "Step"}
    *hypotheses, term = parallel.to_lean(context).splitlines()
    assert hypotheses == ["variable (hf : S.dom f = [X] ∧ S.cod f = [X])",
                          "variable (hg : S.dom g = [X] ∧ S.cod g = [X])"]
    assert term.startswith("(Rewrite.comp (Rewrite.step")
    assert "{ right := [X, X], post := [⟨[X, X, X], g, []⟩, " in term
    assert "{ pre := [⟨[], g, [X, X, X]⟩, ⟨[X], f, [X, X]⟩], "\
        "left := [X, X] } b" in term
    assert Rewrite.id(f).to_lean(context).splitlines()[-1].startswith(
        "(Rewrite.id")
    assert Rewrite.id((f @ g).foliation()).to_lean(context)\
        == Rewrite.id(f @ g).to_lean(context)
    s = Step("s", f, g)
    assert s.to_lean(context).splitlines()[-1]\
        == "(s : Step [⟨[], f, []⟩] [⟨[], g, []⟩])"
    assert (s >> s.dagger()).to_lean(context).endswith(
        "(Rewrite.step (lv := Rewrite.layers S) {} s).dagger) : "
        "Rewrite (Rewrite.layers S) Step [⟨[], f, []⟩] [⟨[], f, []⟩])")
    assert lean.to_lean(Diagram, {Diagram: "C"})\
        == "(C : CMonMonoidalCategory Ob Hom)"
    F = Functor({X: X}, {f: g >> g})
    assert "variable (F_f : F.map f = C.comp g g)"\
        in F.to_lean({Diagram: "C", X: "X", f: "f", g: "g"})


def test_to_lean_unsupported():
    "What ``ABC.lean`` does not compile raises, with the reason."
    import pytest
    from discopy import abc, monoidal, symmetric
    from discopy.cat import Arrow, Functor
    from discopy.rewrite import Step
    X = symmetric.Ty("X")
    with pytest.raises(lean.Unsupported, match="SymmetricCategory"):
        symmetric.Box("f", X, X).to_lean()
    with pytest.raises(lean.Unsupported, match="maps are functions"):
        monoidal.Functor(lambda x: x, lambda f: f).to_lean()
    with pytest.raises(lean.Unsupported, match="same structure"):
        Functor({}, {}, dom=monoidal.Diagram, cod=Arrow).to_lean()
    with pytest.raises(lean.Unsupported, match="not bound"):
        lean.to_lean(vars(abc.Category)["associativity"])
    with pytest.raises(lean.Unsupported, match="inapplicable"):
        abc.PivotalCategory.yanking.to_lean()
    with pytest.raises(lean.Unsupported, match="cannot record wires"):
        monoidal.Rewrite.id(monoidal.Id(monoidal.Ty("X"))).to_lean()
    f = monoidal.Box("f", monoidal.Ty(), monoidal.Ty())
    s = Step("s", f, f)
    with pytest.raises(lean.Unsupported, match="rewrites of rewrites"):
        Step("t", s, s).ar.id(s).to_lean()


def test_to_lean_names():
    "A taken name is primed, inside its guillemets."
    assert lean.Scope({0: "«f g»"}).fresh("f g") == "«f g'»"
    x, y = lean.Ty("x"), lean.Ty("y")
    from discopy.monoidal import Diagram
    C = lean.Lean[Diagram]
    assert C.id(x).whisker(left=y) == C.id(y @ x)


def test_lean_sources_and_sums():
    "Free categories with sums compile them, a dagger category has none."
    import pytest
    from discopy import abc, cat, monoidal
    for C in (cat.Arrow, monoidal.Diagram):
        X = C.ob("X")
        f = C.Box("f", X, X)
        F = lean.Scope({C: "D"}).compiler(C)
        assert type(F(f >> f)) is lean.Lean[C]
        assert str(F(f >> f)) == "D.comp f f"
        assert str(F(C.zero(X, X))) == "D.zero X X"
        assert str(F(f + f)) == "D.add (D.add (D.zero X X) f) f"
    with pytest.raises(lean.Unsupported, match="no Lean sum"):
        lean.Lean[abc.Category].zero(lean.Ty("X"), lean.Ty("X"))


def test_to_lean_names_of_the_file():
    "A generator does not take the name of the types of the file."
    from discopy.monoidal import Box, Ty
    file = Box("f", Ty("Hom"), Ty("Ob")).to_lean()
    assert "«Hom»" not in file and "«Ob»" not in file
    assert "variable (Hom' Ob' : Ob)" in file
    assert lean.Scope({}).fresh("Hom") == "Hom'"


def test_to_lean_single_object():
    "A structure with one object takes the type of its morphisms alone."
    from discopy import group, rig
    assert "Rig Ob Hom" not in lean.to_lean(rig.Natural)
    assert "variable {Hom : Type} (cat : Rig Hom)" in lean.to_lean(rig.Natural)
    assert "example : Rig Hom := cat" in lean.to_lean(rig.Natural)
    assert "(A B : Unit)" in rig.Integer.negation.to_lean()
    assert "(cat : Group Hom)" in lean.to_lean(group.Cyclic)


def test_to_lean_nat():
    "A diagram on natural numbers is one on the powers of one object."
    from discopy.monoidal import Box, Diagram, Nat
    file = Box("f", Nat(1), Nat(2)).to_lean()
    assert "example : Hom := f" in file
    assert "cat.cod f = cat.tensorOb «Nat(1)» «Nat(1)»" in file
    assert Diagram.id(Nat(2)).to_lean({Diagram: "C", Nat(1): "X"})\
        == "C.id (C.tensorOb X X)"


def test_to_lean_law_binders_avoid_the_types():
    "A variable of a law does not take the name of a type of the context."
    from discopy.monoidal import Diagram
    statement = Diagram.associativity.to_lean({Diagram: ("C", "X", "f")})
    assert "(f g h : f)" not in statement
    assert "∀ (A B C' D : X) (f' g h : f), C.dom f' = A →" in statement


def test_to_lean_functor_between_two_categories():
    "A generator of the codomain is declared in the codomain."
    from discopy.monoidal import Box, Diagram, Functor, Ty

    class Other(Diagram):
        pass
    X = Ty("X")
    f = Box("f", X, X)
    file = Functor({X: X}, {f: f}, dom=Diagram, cod=Other).to_lean()
    assert "cat'.dom f =" not in file
    for line in ("variable (X : Ob)", "variable (X' : Ob')",
                 "variable (f : Hom)", "variable (f' : Hom')",
                 "variable (F_X : F.ob X = X')",
                 "variable (hf' : cat'.dom f' = X' ∧ cat'.cod f' = X')",
                 "variable (F_f : F.map f = f')"):
        assert line in file.splitlines()


def test_to_lean_law_outside_abc():
    "A law no compiled class states is unsupported, with the reason."
    import pytest
    from discopy import cat
    from discopy.monoidal import Diagram
    for law in (Diagram.generation, Diagram.serialisation,
                Diagram.str_transparency, cat.Arrow.serialisation):
        with pytest.raises(lean.Unsupported, match="is not a law"):
            law.to_lean()


def test_to_lean_law_binders_avoid_primed_types():
    "A primed variable of a law does not take a type of the context."
    from discopy.monoidal import Diagram
    statement = Diagram.associativity.to_lean({Diagram: ("C", "A", "A'")})
    assert "∀ (A'' B C' D : A) (f g h : A')" in statement
