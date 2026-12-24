import DisCoLean.Peirce.Gamma.Diagram

/-!
# Kripke models of Peirce's gamma graphs

A Kripke model, `discopy.peirce.gamma.Model`: a set of worlds, a set of
individuals, the same at every world, a relation from a world and agents,
which are individuals, to a world for each accessibility relation, and a
model of beta at each world, `Kripke.at`. Both sets may be empty.

A diagram reads as a relation at each world, `Kripke.eval`: a generator and
the two compositions and tensors as in beta at that world,
`Beta.Model.eval`, a white bubble as the diagram inside it at every world its
relation reaches from the world and the agents, its first inputs, a black one
as the complement, and the mirror image of a bubble as its converse. So
necessity reads as the diagram inside at every such world, `eval_necessary`,
and possibility at some, `eval_possible`. A cut reads as the complement,
`eval_neg`, and a diagram of beta as it does in the model of its world,
`eval_ofBeta`.

The domain is constant, so the Barcan formula and its converse hold: a bubble
of necessity goes through a universal quantifier, the black discard, both
ways, `barcan`.
-/

namespace DisCoLean.Peirce.Gamma

open Beta (Colour)

/-- A Kripke model with a constant domain: worlds, individuals, a relation
from a world and a list of agents to a world for each accessibility relation
and a relation on the individuals for each box at each world. -/
structure Kripke (S : Signature) where
  W : Type
  D : Type
  R : S.Rel → W → List D → W → Prop
  I : W → S.Box → List D → List D → Prop

namespace Kripke

variable {S : Signature} (K : Kripke S)

/-- The model of beta at a world. -/
abbrev «at» (w : K.W) : Beta.Model S.toSignature := ⟨K.D, K.I w⟩

/-- The relation a diagram reads as at a world, on lists of the lengths of
its wires. -/
def eval : {n m : ℕ} → Diagram S n m → K.W → List K.D → List K.D → Prop
  | _, _, .gen c g, w, xs, ys => c.paint ((K.at w).eval g.toBeta xs ys)
  | _, _, .comp (m := m) .white d e, w, xs, zs =>
      ∃ ys, ys.length = m ∧ eval d w xs ys ∧ eval e w ys zs
  | _, _, .comp (m := m) .black d e, w, xs, zs =>
      ∀ ys, ys.length = m → eval d w xs ys ∨ eval e w ys zs
  | _, _, .tensor (n := n) (m := m) .white d e, w, xs, ys =>
      eval d w (xs.take n) (ys.take m) ∧ eval e w (xs.drop n) (ys.drop m)
  | _, _, .tensor (n := n) (m := m) .black d e, w, xs, ys =>
      eval d w (xs.take n) (ys.take m) ∨ eval e w (xs.drop n) (ys.drop m)
  | _, _, .bubble c r d, w, xs, ys =>
      c.paint (∀ v, K.R r w (xs.take (S.agents r)) v → eval d v (xs.drop (S.agents r)) ys)
  | _, _, .bubbleOp c r d, w, ys, xs =>
      c.paint (∀ v, K.R r w (xs.take (S.agents r)) v → eval d v (xs.drop (S.agents r)) ys)

variable {K}

/-- A cut reads as the complement. -/
theorem eval_neg {n m} (d : Diagram S n m) (w : K.W) (xs ys : List K.D) :
    K.eval d.neg w xs ys ↔ ¬ K.eval d w xs ys := by
  induction d generalizing w xs ys with
  | gen c g => cases c <;> simp [Diagram.neg, eval, Colour.swap, Colour.paint]
  | comp c d e ihd ihe =>
    cases c <;> simp only [Diagram.neg, eval, Colour.swap, ihd, ihe, not_or,
      not_exists, not_forall, not_and, exists_prop]
    exact forall_congr' fun _ => forall_congr' fun _ => by tauto
  | tensor c d e ihd ihe =>
    cases c <;> simp only [Diagram.neg, eval, Colour.swap, ihd, ihe, not_or,
      not_and_or]
  | bubble c r d | bubbleOp c r d =>
    cases c <;> simp [Diagram.neg, eval, Colour.swap, Colour.paint]

/-- Necessity reads as the diagram inside at every world the relation reaches
from the world and the agents, the first inputs. -/
theorem eval_necessary {n m} (r : S.Rel) (d : Diagram S n m) (w : K.W) (xs ys : List K.D) :
    K.eval (.necessary r d) w xs ys
      ↔ ∀ v, K.R r w (xs.take (S.agents r)) v → K.eval d v (xs.drop (S.agents r)) ys :=
  Iff.rfl

/-- Possibility reads as the diagram inside at some world the relation
reaches from the world and the agents. -/
theorem eval_possible {n m} (r : S.Rel) (d : Diagram S n m) (w : K.W) (xs ys : List K.D) :
    K.eval (.possible r d) w xs ys
      ↔ ∃ v, K.R r w (xs.take (S.agents r)) v ∧ K.eval d v (xs.drop (S.agents r)) ys := by
  simp [eval, Colour.paint, eval_neg]

/-- A diagram of beta reads at a world as it does in the model of beta
there. -/
theorem eval_ofBeta {n m} (d : Beta.Diagram S.toSignature n m) (w : K.W)
    (xs ys : List K.D) : K.eval (.ofBeta d) w xs ys ↔ (K.at w).eval d xs ys := by
  induction d generalizing xs ys with
  | comp c d e ihd ihe =>
    cases c <;> simp only [Diagram.ofBeta, eval, Beta.Model.eval, ihd, ihe]
  | tensor c d e ihd ihe =>
    cases c <;> simp only [Diagram.ofBeta, eval, Beta.Model.eval, ihd, ihe]
  | _ => rfl

theorem eval_cast {n m n' m'} (h : n = n') (h' : m = m') (d : Diagram S n m) (w : K.W)
    (xs ys : List K.D) : K.eval (d.cast h h') w xs ys = K.eval d w xs ys := by
  subst h; subst h'; rfl

end Kripke

/-- Semantic inclusion: at every world of every Kripke model, the first
relation is in the second. -/
def Entails {S : Signature} {n m} (d e : Diagram S n m) : Prop :=
  ∀ (K : Kripke S) (w : K.W) (xs ys : List K.D), xs.length = n → ys.length = m →
    K.eval d w xs ys → K.eval e w xs ys

@[inherit_doc] infix:50 " ⊨ " => Entails

/-- The Barcan formula and its converse, `∀ y □ d ↔ □ ∀ y d`: the domain is
the same at every world, so a bubble of necessity goes through the universal
quantifier, the black composition with the black discard. -/
theorem barcan {S : Signature} {n} (r : S.Rel) (d : Diagram S n 1) :
    Diagram.comp .black (.necessary r d) (.gen .black .discard)
        ⊨ .necessary r (.comp .black d (.gen .black .discard))
      ∧ Diagram.necessary r (.comp .black d (.gen .black .discard))
        ⊨ .comp .black (.necessary r d) (.gen .black .discard) :=
  ⟨fun _ _ _ _ _ _ h v hv ys hy => (h ys hy).imp_left fun h => h v hv,
    fun K w xs zs _ _ h ys hy => by
      by_cases hz : K.eval (.gen .black .discard) w ys zs
      · exact .inr hz
      · refine .inl fun v hv => (h v hv ys hy).resolve_right fun h' => hz ?_
        simp only [Kripke.eval, Gen.toBeta, Beta.Model.eval] at h' ⊢
        exact h'⟩

end DisCoLean.Peirce.Gamma
