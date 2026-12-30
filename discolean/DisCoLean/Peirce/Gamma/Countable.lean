import DisCoLean.Peirce.Beta.Countable
import DisCoLean.Peirce.Gamma.Atoms

/-!
# The diagrams of a countable modal signature are countable

The saturation of `Beta/Saturation.lean` enumerates the predicates of the
boxes and the bubbles, `S.flat`, so it needs countably many bubbles: a
diagram of gamma is its shape, `Diagram.shape_inj`, as in
`Beta/Countable.lean`, with the relation of each bubble.
-/

namespace DisCoLean.Peirce.Gamma

open Beta (Colour)

/-- The shape of a diagram of gamma: its constructors, with no number of
wires. -/
inductive Shape (B R : Type) : Type
  | gen (c : Colour) (g : Beta.Shape B) : Shape B R
  | comp (c : Colour) : Shape B R → Shape B R → Shape B R
  | tensor (c : Colour) : Shape B R → Shape B R → Shape B R
  | bubble (c : Colour) (r : R) : Shape B R → Shape B R
  | bubbleOp (c : Colour) (r : R) : Shape B R → Shape B R
  deriving Countable

variable {S : Signature}

namespace Diagram

/-- The shape of a diagram. -/
def shape : {n m : ℕ} → Diagram S n m → Shape S.Box S.Rel
  | _, _, gen c g => .gen c g.toBeta.shape
  | _, _, comp c d e => .comp c d.shape e.shape
  | _, _, tensor c d e => .tensor c d.shape e.shape
  | _, _, bubble c r d => .bubble c r d.shape
  | _, _, bubbleOp c r d => .bubbleOp c r d.shape

/-- A diagram is its shape: two diagrams of one shape have the same numbers
of wires and are equal. -/
theorem shape_inj {n m} (d : Diagram S n m) : ∀ {n' m'} (d' : Diagram S n' m'),
    d.shape = d'.shape → n = n' ∧ m = m' ∧ HEq d d' := by
  induction d with
  | gen c g =>
    intro n' m' d' h
    cases d' <;> simp only [shape, reduceCtorEq, Shape.gen.injEq] at h
    rename_i g'
    obtain ⟨rfl, h⟩ := h
    cases g <;> cases g' <;> simp [Gen.toBeta, Beta.Diagram.shape] at h <;>
      first | exact ⟨rfl, rfl, HEq.rfl⟩ | (obtain rfl := h; exact ⟨rfl, rfl, HEq.rfl⟩)
  | comp c d e hd he =>
    intro n' m' d' h
    cases d' <;> simp only [shape, reduceCtorEq, Shape.comp.injEq] at h
    obtain ⟨rfl, h1, h2⟩ := h
    obtain ⟨rfl, rfl, h1⟩ := hd _ h1
    obtain ⟨_, rfl, h2⟩ := he _ h2
    cases h1; cases h2
    exact ⟨rfl, rfl, HEq.rfl⟩
  | tensor c d e hd he =>
    intro n' m' d' h
    cases d' <;> simp only [shape, reduceCtorEq, Shape.tensor.injEq] at h
    obtain ⟨rfl, h1, h2⟩ := h
    obtain ⟨rfl, rfl, h1⟩ := hd _ h1
    obtain ⟨rfl, rfl, h2⟩ := he _ h2
    cases h1; cases h2
    exact ⟨rfl, rfl, HEq.rfl⟩
  | bubble c r d hd =>
    intro n' m' d' h
    cases d' <;> simp only [shape, reduceCtorEq, Shape.bubble.injEq] at h
    obtain ⟨rfl, rfl, h1⟩ := h
    obtain ⟨rfl, rfl, h1⟩ := hd _ h1
    cases h1
    exact ⟨rfl, rfl, HEq.rfl⟩
  | bubbleOp c r d hd =>
    intro n' m' d' h
    cases d' <;> simp only [shape, reduceCtorEq, Shape.bubbleOp.injEq] at h
    obtain ⟨rfl, rfl, h1⟩ := h
    obtain ⟨rfl, rfl, h1⟩ := hd _ h1
    cases h1
    exact ⟨rfl, rfl, HEq.rfl⟩

/-- The diagrams of a countable signature are countable. -/
instance {n m} [Countable S.Box] [Countable S.Rel] : Countable (Diagram S n m) :=
  Function.Injective.countable (f := shape) fun d d' h => eq_of_heq (shape_inj d d' h).2.2

end Diagram

/-- The bubbles of a countable signature are countable. -/
instance [Countable S.Box] [Countable S.Rel] : Countable (Atom S) :=
  Function.Injective.countable
    (f := fun a : Atom S => (⟨a.r, a.n, a.m, a.d⟩ : Σ (_ : S.Rel) (n m : ℕ), Diagram S n m))
    fun a b h => by
      cases a; cases b
      simp only [Sigma.mk.injEq] at h
      obtain ⟨rfl, h⟩ := h
      simp only [heq_eq_eq, Sigma.mk.injEq] at h
      obtain ⟨rfl, h⟩ := h
      simp only [heq_eq_eq, Sigma.mk.injEq] at h
      obtain ⟨rfl, h⟩ := h
      simp only [heq_eq_eq] at h
      rw [h]

/-- The boxes and the bubbles of a countable signature are countable. -/
instance [Countable S.Box] [Countable S.Rel] : Countable S.flat.Box :=
  inferInstanceAs (Countable (S.Box ⊕ Atom S))

end DisCoLean.Peirce.Gamma
