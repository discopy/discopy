import DisCoLean.ZW.Cross

/-!
# The ZW calculus is complete

Theorem 5.27 of arXiv:1709.08086: two diagrams of the qubit ZW calculus over a
commutative ring with the same matrix are equal in the calculus. The states in
normal form are closed under each of the eight generators applied at any
position (`closure`), one theorem of `Closure.lean`, `States.lean`, `Cap.lean`
or `Cross.lean` for each, and `complete_of_closure` derives the theorem
(`complete`). With soundness, the rules prove two diagrams equal exactly when
they have the same matrix (`eqv_iff`), and every diagram rewrites to the normal
form of its matrix (`eqv_nf`).
-/

namespace DisCoLean.ZW

universe u

variable {R : Type u} [CommRing R] {n m k : ℕ}

/-- The states in normal form are closed under every generator. -/
theorem closure : Hom.Closure R := fun g => by
  cases g with
  | swap => exact Hom.closedUnder_swap
  | cup => exact Hom.closedUnder_cup
  | cap => exact Hom.closedUnder_cap
  | cross => exact Hom.closedUnder_cross
  | w2 => exact Hom.closedUnder_w2
  | w3 => exact Hom.closedUnder_w3
  | z3 => exact Hom.closedUnder_z3
  | label r => exact Hom.closedUnder_label r

open Diagram

/-- The ZW calculus is complete, Theorem 5.27: two diagrams with the same
matrix over `R` are equal in the calculus. -/
theorem complete {a b : Diagram R n m} (h : a.eval = b.eval) : a ≈ b :=
  complete_of_closure closure h

/-- Two diagrams are equal in the calculus exactly when they have the same
matrix. -/
theorem eqv_iff {a b : Diagram R n m} : a ≈ b ↔ a.eval = b.eval := ⟨Eqv.sound, complete⟩

/-- Every diagram rewrites to the normal form of its matrix. -/
theorem eqv_nf (a : Diagram R n m) : a ≈ nf a.eval := complete (eval_nf _).symm

/-- The identity is its normal form. -/
theorem nf_id (n : ℕ) : nf (1 : Matrix (Bits n) (Bits n) R) ≈ id n :=
  complete (by rw [eval_nf]; rfl)

/-- Each generator is its normal form. -/
theorem nf_gen (g : Gen R n m) : nf g.eval ≈ gen g := complete (by rw [eval_nf]; rfl)

/-- The composition of two normal forms rewrites to the normal form of the
product. -/
theorem nf_comp (A : Matrix (Bits m) (Bits n) R) (B : Matrix (Bits k) (Bits m) R) :
    nf A ⨾ nf B ≈ nf (B * A) :=
  complete (by rw [eval_nf, Diagram.eval, eval_nf, eval_nf])

end DisCoLean.ZW
