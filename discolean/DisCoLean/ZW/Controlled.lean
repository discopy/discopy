import DisCoLean.ZW.Rewriting

/-!
# Controlled states up to the rules

The controlled states of `DisCoLean/ZW/NormalForm.lean` as a predicate `Ctrl`
on the morphisms of `DisCoLean/ZW/Hom.lean`: a morphism from one wire is a
controlled state when it has the shape of `Diagram.ctrl`, whatever its vector.
The rewriting of a diagram to its normal form is the closure of this predicate
under the operations of the calculus, which needs no computation on vectors:
soundness says which vector it is. So far: it is closed under a label, and the
normal form of the scalar one is the empty diagram.
-/

namespace DisCoLean.ZW

universe u

open CategoryTheory

variable {R : Type u} [CommRing R]

namespace Hom

/-- `|0⟩` beside a controlled state: the first wire of the sum is `|0⟩`. -/
def zeroCons {n : ℕ} (a : Hom R 1 n) : Hom R 1 (n + 1) :=
  tensor unitW a (Nat.zero_add 1).symm (Nat.add_comm n 1)

/-- A controlled state beside a copy of its control: the first wire of the sum
is `|1⟩`. -/
def copyCons {n : ℕ} (b : Hom R 1 n) : Hom R 1 (n + 1) :=
  c ≫ tensor (idn 1) b rfl (Nat.add_comm n 1)

/-- The controlled states: the morphisms of the shape of `Diagram.ctrl`. -/
inductive Ctrl : {n : ℕ} → Hom R 1 n → Prop
  | zero (r : R) : Ctrl (label r ≫ discardZ)
  | succ {n : ℕ} {a b : Hom R 1 n} : Ctrl a → Ctrl b → Ctrl (plus (zeroCons a) (copyCons b))

/-- The controlled state of a vector on one more wire, as a morphism. -/
theorem mk_ctrl_succ {n : ℕ} (v : Bits (n + 1) → R) :
    mk (Diagram.ctrl v) = plus (zeroCons (mk (Diagram.ctrl fun x => v (Fin.cons false x))))
      (copyCons (mk (Diagram.ctrl fun x => v (Fin.cons true x)))) := by
  rw [Diagram.ctrl, mk_plus]
  rfl

/-- The controlled state of a vector is one. -/
theorem ctrl_Ctrl : {n : ℕ} → (v : Bits n → R) → Ctrl (mk (Diagram.ctrl v))
  | 0, _ => Ctrl.zero _
  | _ + 1, v => by
    rw [mk_ctrl_succ]
    exact Ctrl.succ (ctrl_Ctrl _) (ctrl_Ctrl _)

/-- A label slides into the `|0⟩` branch. -/
theorem label_zeroCons {n : ℕ} (r : R) (a : Hom R 1 n) :
    label r ≫ zeroCons a = zeroCons (label r ≫ a) := by
  unfold zeroCons
  conv_lhs => arg 1; rw [← unit_tensor (label r) (Nat.zero_add 1).symm (Nat.zero_add 1).symm]
  rw [tensor_comp, Category.id_comp]

/-- A label slides into the copy branch. -/
theorem label_copyCons {n : ℕ} (r : R) (b : Hom R 1 n) :
    label r ≫ copyCons b = copyCons (label r ≫ b) := by
  unfold copyCons
  rw [← phR'_assoc, tensor_comp, Category.id_comp]

/-- A label distributes over the sum of two controlled states. -/
theorem label_plus {n : ℕ} (r : R) (a b : Hom R 1 n) :
    label r ≫ plus a b = plus (label r ≫ a) (label r ≫ b) := by
  unfold plus
  rw [← natRC_assoc, tensor_comp_assoc]

/-- A label before a controlled state is a controlled state: the scalar
multiple. -/
theorem Ctrl.label {n : ℕ} {a : Hom R 1 n} (h : Ctrl a) (r : R) : Ctrl (label r ≫ a) := by
  induction h with
  | zero s => rw [rngMul_assoc]; exact Ctrl.zero _
  | succ _ _ iha ihb =>
    rw [label_plus, label_zeroCons, label_copyCons]
    exact Ctrl.succ iha ihb

end Hom

/-- The normal form of the scalar one is the empty diagram: `nf_id` on no
wire. -/
theorem Diagram.nf_id_zero :
    Diagram.nf (1 : Matrix (Bits 0) (Bits 0) R) ≈ Diagram.id 0 := by
  apply Hom.exact
  simp only [Diagram.nf, Diagram.state, Diagram.ctrl, zw_mk, Matrix.one_apply_eq, Hom.rng1,
    Category.id_comp, Hom.one_discardZ]

end DisCoLean.ZW
