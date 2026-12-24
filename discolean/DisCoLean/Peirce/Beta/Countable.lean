import DisCoLean.Peirce.Beta.Diagram

/-!
# The diagrams of a countable signature are countable

The Henkin construction enumerates the predicates of a signature, to decide
each one and to give each existential statement its witnesses, so it needs
countably many diagrams. A diagram is its shape, `Diagram.shape`, the tree of
its constructors with no number of wires, `Diagram.shape_inj`: the numbers of
wires of a composition or a tensor are read off its parts. Shapes are an
inductive type with no index, countable when the boxes are.
-/

namespace DisCoLean.Peirce.Beta

deriving instance Countable for Colour

/-- The shape of a diagram: its constructors, with no number of wires. -/
inductive Shape (B : Type) : Type
  | unit (c : Colour) : Shape B
  | wire (c : Colour) : Shape B
  | swap (c : Colour) : Shape B
  | copy (c : Colour) : Shape B
  | discard (c : Colour) : Shape B
  | merge (c : Colour) : Shape B
  | start (c : Colour) : Shape B
  | box (c : Colour) (R : B) : Shape B
  | converse (c : Colour) (R : B) : Shape B
  | comp (c : Colour) : Shape B → Shape B → Shape B
  | tensor (c : Colour) : Shape B → Shape B → Shape B
  deriving Countable

namespace Diagram

variable {S : Signature}

/-- The shape of a diagram. -/
def shape : {n m : ℕ} → Diagram S n m → Shape S.Box
  | _, _, unit c => .unit c
  | _, _, wire c => .wire c
  | _, _, swap c => .swap c
  | _, _, copy c => .copy c
  | _, _, discard c => .discard c
  | _, _, merge c => .merge c
  | _, _, start c => .start c
  | _, _, box c R => .box c R
  | _, _, converse c R => .converse c R
  | _, _, comp c d e => .comp c d.shape e.shape
  | _, _, tensor c d e => .tensor c d.shape e.shape

/-- A diagram is its shape: two diagrams of one shape have the same numbers
of wires and are equal. -/
theorem shape_inj {n m} (d : Diagram S n m) : ∀ {n' m'} (d' : Diagram S n' m'),
    d.shape = d'.shape → n = n' ∧ m = m' ∧ HEq d d' := by
  induction d with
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
  | _ =>
    intro n' m' d' h
    cases d' <;> simp [shape] at h
    obtain ⟨rfl, rfl⟩ := h
    exact ⟨rfl, rfl, HEq.rfl⟩

/-- The diagrams of a countable signature are countable. -/
instance {n m} [Countable S.Box] : Countable (Diagram S n m) :=
  Function.Injective.countable (f := shape) fun d d' h => eq_of_heq (shape_inj d d' h).2.2

end Diagram

end DisCoLean.Peirce.Beta
