import DisCoLean.ZW.Rules
import DisCoLean.ZW.Semantics

/-!
# The ZW calculus is sound

Two diagrams that the rules prove equal have the same matrix, over every
commutative ring: `zw_R` is well defined, arXiv:1709.08086, Section 5.2. An
axiom with no label is a pair of diagrams over the integers, where the kernel
computes the two matrices and compares them, and the map from the integers
carries the equation to any ring.
-/

namespace DisCoLean.ZW

universe u v

open Diagram

variable {R : Type u} [CommRing R] {S : Type v} [CommRing S]

/-! ## The semantics is natural in the ring -/

theorem Gen.eval_map (f : R →+* S) {n m : ℕ} (g : Gen R n m) :
    ((gen g).map f).eval = g.eval.map f := by
  cases g <;> ext o i <;> simp [Diagram.map, Diagram.eval, Gen.eval, apply_ite f]

theorem Diagram.eval_map (f : R →+* S) {n m : ℕ} (a : Diagram R n m) :
    (a.map f).eval = a.eval.map f := by
  induction a with
  | id n => simp [Diagram.map, Diagram.eval]
  | gen g => exact g.eval_map f
  | comp a b iha ihb => simp [Diagram.map, Diagram.eval, iha, ihb, Matrix.map_mul]
  | tensor a b hn hm iha ihb =>
    ext o i
    simp [Diagram.map, Diagram.eval, iha, ihb]

/-- An equation of matrices over the integers holds over every ring. -/
theorem Diagram.eval_eq_of_int {n m : ℕ} (a b : Diagram ℤ n m) (h : a.eval = b.eval) :
    (a.map (Int.castRingHom R)).eval = (b.map (Int.castRingHom R)).eval := by
  rw [Diagram.eval_map, Diagram.eval_map, h]

/-! ## The axioms with no label -/

instance {n m : ℕ} : DecidableEq (Matrix (Bits m) (Bits n) ℤ) := Fintype.decidablePiFintype

theorem Axiom.map_lhs {n m : ℕ} (v : Axiom n m) :
    (v.lhs ℤ).map (Int.castRingHom R) = v.lhs R := by cases v <;> rfl

theorem Axiom.map_rhs {n m : ℕ} (v : Axiom n m) :
    (v.rhs ℤ).map (Int.castRingHom R) = v.rhs R := by cases v <;> rfl

set_option maxRecDepth 100000 in
set_option maxHeartbeats 1000000 in
/-- Every axiom with no label holds of the matrices over the integers: the
kernel computes both. -/
theorem Axiom.sound_int {n m : ℕ} (v : Axiom n m) : (v.lhs ℤ).eval = (v.rhs ℤ).eval := by
  cases v <;> decide +kernel

/-- Every axiom with no label holds of the matrices over any ring. -/
theorem Axiom.sound {n m : ℕ} (v : Axiom n m) : (v.lhs R).eval = (v.rhs R).eval := by
  rw [← v.map_lhs, ← v.map_rhs]
  exact Diagram.eval_eq_of_int _ _ v.sound_int

/-! ## The symmetry -/

/-- A diagram that is a function on bit strings. -/
def Diagram.IsFun {n m : ℕ} (a : Diagram R n m) (f : Bits n → Bits m) : Prop :=
  ∀ o i, a.eval o i = if o = f i then 1 else 0

theorem Diagram.IsFun.id (n : ℕ) : (Diagram.id n : Diagram R n n).IsFun _root_.id :=
  fun o i => by simp [Diagram.eval, Matrix.one_apply]

theorem Diagram.IsFun.comp {n m k : ℕ} {a : Diagram R n m} {b : Diagram R m k}
    {f : Bits n → Bits m} {g : Bits m → Bits k} (ha : a.IsFun f) (hb : b.IsFun g) :
    (a ⨾ b).IsFun (g ∘ f) := fun o i => by
  simp [Diagram.eval, Matrix.mul_apply, ha _ _, hb _ _]

theorem Diagram.IsFun.tensor {n m n' m' : ℕ} {a : Diagram R n m} {b : Diagram R n' m'}
    {f : Bits n → Bits m} {g : Bits n' → Bits m'} (ha : a.IsFun f) (hb : b.IsFun g) :
    (a ⊗ b).IsFun fun i => (f (i.left rfl)).append (g (i.right rfl)) := fun o i => by
  rw [Diagram.eval_tensor, ha, hb]
  simp only [Bits.eq_append_iff]
  split_ifs <;> simp_all

theorem Diagram.IsFun.swap :
    (Diagram.swap : Diagram R 2 2).IsFun fun i j => i ⟨1 - j.val, by omega⟩ := fun o i => by
  have : (o = fun j : Fin 2 => i ⟨1 - j.val, by omega⟩) ↔ o 0 = i 1 ∧ o 1 = i 0 := by
    constructor
    · rintro rfl; exact ⟨rfl, rfl⟩
    · rintro ⟨h0, h1⟩; funext j; fin_cases j
      · exact h0
      · exact h1
  simp only [Diagram.swap, Diagram.eval, Gen.eval, Matrix.of_apply, this]

/-- The last bit moved to the front. -/
def Bits.rot {n : ℕ} (i : Bits (n + 1)) : Bits (1 + n) := (i.right rfl).append (i.left rfl)

theorem Diagram.swaps_isFun : (n : ℕ) → (swaps n : Diagram R (n + 1) (1 + n)).IsFun Bits.rot
  | 0 => fun o i => by
    have : Bits.rot (n := 0) i = i := by
      funext j
      simp only [Bits.rot, Bits.append, Bits.right, Bits.left]
      split_ifs with h
      · exact congrArg i (Fin.ext (by simp))
      · exact absurd j.isLt (by omega)
    rw [this]
    exact Diagram.IsFun.id 1 o i
  | n + 1 => fun o i => by
    have h := ((Diagram.IsFun.id (R := R) n).tensor Diagram.IsFun.swap).comp
      ((Diagram.swaps_isFun n).tensor (Diagram.IsFun.id 1))
    refine (h o i).trans ?_
    congr 2
    funext j
    simp only [Function.comp, _root_.id, Bits.rot, Bits.append, Bits.left, Bits.right,
      Fin.val_cast, Fin.val_castAdd, Fin.val_natAdd]
    split_ifs <;> first | rfl | omega | (congr 1; ext; simp; omega)

@[simp] theorem Bits.rot_append {n : ℕ} (x : Bits n) (y : Bits 1) :
    Bits.rot (x.append y) = y.append x := by simp [Bits.rot]

/-! ## The diagrams the labelled rules are stated on -/

/-- The matrix of a diagram with no label, from its matrix over the integers. -/
theorem Diagram.eval_cast {n m : ℕ} (a : Diagram ℤ n m) {z : Matrix (Bits m) (Bits n) ℤ}
    (h : a.eval = z) (o : Bits m) (i : Bits n) :
    (a.map (Int.castRingHom R)).eval o i = (z o i : R) := by
  rw [Diagram.eval_map, h]; rfl

set_option maxRecDepth 100000 in
theorem Diagram.eval_w (o : Bits 2) (i : Bits 1) : (w : Diagram R 1 2).eval o i =
    if i 0 then (if o 0 = !o 1 then 1 else 0) else (if o 0 || o 1 then 0 else 1) := by
  have h : (w : Diagram R 1 2).eval o i = _ := Diagram.eval_cast (R := R) (w : Diagram ℤ 1 2) (z := .of fun o i =>
    if i 0 then (if o 0 = !o 1 then 1 else 0) else (if o 0 || o 1 then 0 else 1))
    (by decide +kernel) o i
  simpa [apply_ite (Int.cast : ℤ → R)] using h

set_option maxRecDepth 100000 in
theorem Diagram.eval_m (o : Bits 1) (i : Bits 2) : (m : Diagram R 2 1).eval o i =
    if o 0 then (if i 0 = !i 1 then 1 else 0) else (if i 0 || i 1 then 0 else 1) := by
  have h : (m : Diagram R 2 1).eval o i = _ := Diagram.eval_cast (R := R) (m : Diagram ℤ 2 1) (z := .of fun o i =>
    if o 0 then (if i 0 = !i 1 then 1 else 0) else (if i 0 || i 1 then 0 else 1))
    (by decide +kernel) o i
  simpa [apply_ite (Int.cast : ℤ → R)] using h

set_option maxRecDepth 100000 in
theorem Diagram.eval_c (o : Bits 2) (i : Bits 1) : (c : Diagram R 1 2).eval o i =
    if o 0 = i 0 ∧ o 1 = i 0 then 1 else 0 := by
  have h : (c : Diagram R 1 2).eval o i = _ := Diagram.eval_cast (R := R) (c : Diagram ℤ 1 2) (z := .of fun o i =>
    if o 0 = i 0 ∧ o 1 = i 0 then 1 else 0) (by decide +kernel) o i
  simpa [apply_ite (Int.cast : ℤ → R)] using h

set_option maxRecDepth 100000 in
theorem Diagram.eval_discardW (o : Bits 0) (i : Bits 1) : (discardW : Diagram R 1 0).eval o i =
    if i 0 then 0 else 1 := by
  have h : (discardW : Diagram R 1 0).eval o i = _ := Diagram.eval_cast (R := R) (discardW : Diagram ℤ 1 0) (z := .of fun _ i =>
    if i 0 then 0 else 1) (by decide +kernel) o i
  simpa [apply_ite (Int.cast : ℤ → R)] using h

set_option maxRecDepth 100000 in
theorem Diagram.eval_curl (o i : Bits 1) : (curl : Diagram R 1 1).eval o i =
    if o 0 = i 0 then (if i 0 then -1 else 1) else 0 := by
  have h : (curl : Diagram R 1 1).eval o i = _ := Diagram.eval_cast (R := R) (curl : Diagram ℤ 1 1) (z := .of fun o i =>
    if o 0 = i 0 then (if i 0 then -1 else 1) else 0) (by decide +kernel) o i
  simpa [apply_ite (Int.cast : ℤ → R)] using h

theorem Diagram.eval_label (r : R) (o i : Bits 1) : (label r).eval o i =
    if o 0 = i 0 then (if i 0 then r else 1) else 0 := rfl

/-! ## Soundness -/

/-- Each rule holds of the matrices. -/
theorem Rule.sound {n m : ℕ} {a b : Diagram R n m} (h : Rule a b) : a.eval = b.eval := by
  induction h with
  | id_comp a => simp [Diagram.eval]
  | comp_id a => simp [Diagram.eval]
  | comp_assoc a b c => simp [Diagram.eval, Matrix.mul_assoc]
  | tensor_comp a b c d hn hm hk =>
    subst hn hm hk
    ext o i
    simp only [Diagram.eval, Matrix.mul_apply, Matrix.of_apply]
    rw [Bits.sum_append, Finset.sum_mul_sum]
    simp only [Bits.left_append, Bits.right_append]
    exact Finset.sum_congr rfl fun k _ => Finset.sum_congr rfl fun k' _ => by ring
  | tensor_id h =>
    subst h
    ext o i
    simp only [Diagram.eval, Matrix.of_apply, Matrix.one_apply]
    have := Bits.ext_iff' o i
    by_cases h1 : o.left rfl = i.left rfl <;> by_cases h2 : o.right rfl = i.right rfl <;>
      simp [this, h1, h2]
  | tensor_unit a =>
    ext o i
    simp only [Diagram.eval, Matrix.of_apply]
    rw [Bits.one_apply_zero, mul_one]
    rfl
  | unit_tensor a hn hm =>
    ext o i
    simp only [Diagram.eval, Matrix.of_apply]
    rw [Bits.one_apply_zero, one_mul, Bits.right_zero, Bits.right_zero]
  | tensor_assoc a b c hn₁₂ hm₁₂ hn hm hn₂₃ hm₂₃ hn' hm' =>
    ext o i
    obtain ⟨o1, o2, o3⟩ := Bits.assoc hm₁₂ hm hm₂₃ hm' o
    obtain ⟨i1, i2, i3⟩ := Bits.assoc hn₁₂ hn hn₂₃ hn' i
    simp only [Diagram.eval, Matrix.of_apply, o1, o2, o3, i1, i2, i3, mul_assoc]
  | swap_natural a =>
    ext o i
    simp only [Diagram.eval, Matrix.mul_apply, Matrix.of_apply, Diagram.swaps_isFun _ _ _]
    rw [Bits.sum_append]
    simp only [mul_ite, mul_one, mul_zero, Finset.sum_ite_eq', Finset.mem_univ, ite_true]
    simp [Bits.rot, Bits.eq_append_iff, Matrix.one_apply, ite_and]
  | ax v => exact v.sound
  | rng1 =>
    ext o i
    simp [Diagram.eval_label, Diagram.eval, Matrix.one_apply, Bits.eq_one_iff]
  | rngNeg =>
    ext o i
    rw [Diagram.eval_label, Diagram.eval_curl]
  | rngMul r s =>
    ext o i
    simp only [Diagram.eval, Matrix.mul_apply, Diagram.eval_label, Bits.sum_one]
    rcases Bool.eq_false_or_eq_true (o 0) with ho | ho <;>
      rcases Bool.eq_false_or_eq_true (i 0) with hi | hi <;> simp [ho, hi, mul_comm]
  | rngAdd r s =>
    ext o i
    simp only [Diagram.eval, Matrix.mul_apply, Matrix.of_apply, Diagram.eval_label,
      Diagram.eval_w, Diagram.eval_m, Bits.sum_two', Bits.left_two, Bits.right_two]
    rcases Bool.eq_false_or_eq_true (o 0) with ho | ho <;>
      rcases Bool.eq_false_or_eq_true (i 0) with hi | hi <;> simp [ho, hi, add_comm]
  | natRC r =>
    ext o i
    simp only [Diagram.eval, Matrix.mul_apply, Matrix.of_apply, Diagram.eval_label,
      Diagram.eval_w, Bits.sum_two', Bits.left_two, Bits.right_two, Bits.sum_one]
    rcases Bool.eq_false_or_eq_true (o 0) with ho | ho <;>
      rcases Bool.eq_false_or_eq_true (o 1) with ho' | ho' <;>
      rcases Bool.eq_false_or_eq_true (i 0) with hi | hi <;> simp [ho, ho', hi]
  | natREps r =>
    ext o i
    simp only [Diagram.eval, Matrix.mul_apply, Diagram.eval_label, Diagram.eval_discardW,
      Bits.sum_one]
    rcases Bool.eq_false_or_eq_true (i 0) with hi | hi <;> simp [hi]
  | phR r =>
    ext o i
    simp only [Diagram.eval, Matrix.mul_apply, Matrix.of_apply, Diagram.eval_label,
      Diagram.eval_c, Bits.sum_two', Bits.left_two, Bits.right_two, Bits.sum_one, Matrix.one_apply, Bits.eq_one_iff]
    rcases Bool.eq_false_or_eq_true (o 0) with ho | ho <;>
      rcases Bool.eq_false_or_eq_true (o 1) with ho' | ho' <;>
      rcases Bool.eq_false_or_eq_true (i 0) with hi | hi <;> simp [ho, ho', hi]

/-- The ZW calculus is sound: two diagrams the rules prove equal have the same
matrix over `R`, arXiv:1709.08086, Section 5.2. -/
theorem Eqv.sound {n m : ℕ} {a b : Diagram R n m} (h : a ≈ b) : a.eval = b.eval := by
  induction h with
  | rule h => exact h.sound
  | refl => rfl
  | symm _ ih => exact ih.symm
  | trans _ _ ih ih' => exact ih.trans ih'
  | comp _ _ ih ih' => simp only [Diagram.eval, ih, ih']
  | tensor hn hm _ _ ih ih' => simp only [Diagram.eval, ih, ih']

end DisCoLean.ZW
