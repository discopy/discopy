import Mathlib.Data.Nat.Notation

/-!
# The diagrams of the ZW calculus

The qubit ZW calculus of Hadzihasanovic, *The algebra of entanglement and the
geometry of composition* (arXiv:1709.08086), Chapter 5, over a commutative
ring `R`, in its presentation by finitely many generators, Definitions 5.3 to
5.9: the swap of a PROP, the cup and the cap of a self-dual wire, the
crossing `x`, the black nodes `w₂` and `w₃`, the white node `z₃` and a wire
labelled by each element of `R`.

A diagram is a term on the generators, typed by its numbers of wires, read
from its inputs to its outputs: the thesis draws them bottom to top.
-/

namespace DisCoLean.ZW

universe u v

/-- The generators of the ZW calculus over `R`, from `n` wires to `m`. -/
inductive Gen (R : Type u) : ℕ → ℕ → Type u
  /-- The swap of two wires. -/
  | swap : Gen R 2 2
  /-- The cup `η`, the state `|00⟩ + |11⟩`. -/
  | cup : Gen R 0 2
  /-- The cap `ε`, the effect `⟨00| + ⟨11|`. -/
  | cap : Gen R 2 0
  /-- The crossing `x`, the swap with a sign on `|11⟩`. -/
  | cross : Gen R 2 2
  /-- The binary black node `w₂`, the state `|01⟩ + |10⟩`. -/
  | w2 : Gen R 0 2
  /-- The ternary black node `w₃`, the state `|001⟩ + |010⟩ + |100⟩`. -/
  | w3 : Gen R 0 3
  /-- The ternary white node `z₃`, the state `|000⟩ + |111⟩`. -/
  | z3 : Gen R 0 3
  /-- The wire labelled `r`, the map `|0⟩⟨0| + r |1⟩⟨1|`. -/
  | label (r : R) : Gen R 1 1

/-- The diagrams of the ZW calculus over `R` from `n` wires to `m`. The tensor
takes the equations its numbers of wires satisfy, so that both sides of a rule
have the same type with no cast. -/
inductive Diagram (R : Type u) : ℕ → ℕ → Type u
  | id (n : ℕ) : Diagram R n n
  | gen {n m : ℕ} : Gen R n m → Diagram R n m
  | comp {n m k : ℕ} : Diagram R n m → Diagram R m k → Diagram R n k
  | tensor {n m n' m' N M : ℕ} :
      Diagram R n m → Diagram R n' m' → N = n + n' → M = m + m' → Diagram R N M

namespace Diagram

variable {R : Type u}

/-- The composition, `>>` in DisCoPy. -/
infixl:60 " ⨾ " => comp
/-- The tensor, `@` in DisCoPy. -/
notation:65 a:65 " ⊗ " b:66 => tensor a b rfl rfl

/-- The swap of two wires. -/
def swap : Diagram R 2 2 := gen .swap
/-- The cup `η`. -/
def cup : Diagram R 0 2 := gen .cup
/-- The cap `ε`. -/
def cap : Diagram R 2 0 := gen .cap
/-- The crossing `x`. -/
def cross : Diagram R 2 2 := gen .cross
/-- The binary black node `w₂`. -/
def w2 : Diagram R 0 2 := gen .w2
/-- The ternary black node `w₃`. -/
def w3 : Diagram R 0 3 := gen .w3
/-- The ternary white node `z₃`. -/
def z3 : Diagram R 0 3 := gen .z3
/-- The wire labelled `r`. -/
def label (r : R) : Diagram R 1 1 := gen (.label r)

/-- The curl `i` of the crossing to the left, the map `|0⟩⟨0| - |1⟩⟨1|`,
equation (5.3). -/
def curl : Diagram R 1 1 := (cup ⊗ id 1) ⨾ (id 1 ⊗ cross) ⨾ (cap ⊗ id 1)

/-- The curl of the crossing to the right. -/
def curlRight : Diagram R 1 1 := (id 1 ⊗ cup) ⨾ (cross ⊗ id 1) ⨾ (id 1 ⊗ cap)

/-- The binary black node `n` as a map, the negation, Definition 5.7. -/
def not : Diagram R 1 1 := (id 1 ⊗ w2) ⨾ (cap ⊗ id 1)

/-- The comultiplication `w` of the black nodes, Definition 5.7:
`|0⟩ ↦ |00⟩` and `|1⟩ ↦ |01⟩ + |10⟩`. -/
def w : Diagram R 1 2 := not ⨾ (id 1 ⊗ w3) ⨾ (cap ⊗ id 2)

/-- The counit `εw` of `w`, the effect `⟨0|`. -/
def discardW : Diagram R 1 0 := w ⨾ cap

/-- The multiplication `m`, the transpose of `w`, Definition 5.4: the mirror
image of the picture there, with the cup on the left and the caps on the
right. -/
def m : Diagram R 2 1 :=
  (cup ⊗ id 2) ⨾ (id 1 ⊗ w ⊗ id 2) ⨾ (id 2 ⊗ cap ⊗ id 1) ⨾ (id 1 ⊗ cap)

/-- The unit `mη` of `m`, the state `|0⟩`. -/
def unitW : Diagram R 0 1 := cup ⨾ m

/-- The comultiplication `c` of the white nodes, the copy, Definition 5.8. -/
def c : Diagram R 1 2 := (id 1 ⊗ z3) ⨾ (cap ⊗ id 2)

/-- The counit `εc` of `c`, the effect `⟨0| + ⟨1|`. -/
def discardZ : Diagram R 1 0 := c ⨾ cap

/-- Moving the last of `n + 1` wires to the front, the symmetry of `n` wires
and one. -/
def swaps : (n : ℕ) → Diagram R (n + 1) (1 + n)
  | 0 => id 1
  | n + 1 => (id n ⊗ swap) ⨾ (swaps n ⊗ id 1)

/-- The image of a diagram under a map of labels. -/
def map {S : Type v} (f : R → S) : {n m : ℕ} → Diagram R n m → Diagram S n m
  | _, _, id n => id n
  | _, _, gen .swap => gen .swap
  | _, _, gen .cup => gen .cup
  | _, _, gen .cap => gen .cap
  | _, _, gen .cross => gen .cross
  | _, _, gen .w2 => gen .w2
  | _, _, gen .w3 => gen .w3
  | _, _, gen .z3 => gen .z3
  | _, _, gen (.label r) => gen (.label (f r))
  | _, _, comp a b => comp (a.map f) (b.map f)
  | _, _, tensor a b hn hm => tensor (a.map f) (b.map f) hn hm

end Diagram

end DisCoLean.ZW
