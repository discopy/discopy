import DisCoLean.ZW.NormalForm
import DisCoLean.ZW.Soundness

/-!
# The ZW calculus is universal

Every matrix over `R` between bit strings is the matrix of a diagram, its
normal form: Theorem 5.18 of arXiv:1709.08086. The merge of two blocks of
wires has for matrix a product of entries of `m`, the sum of two controlled
states is the controlled state of their sum, and bending an input of a matrix
back gives the matrix.

Two diagrams therefore have the same matrix exactly when they have the same
normal form: completeness is that a diagram is equal in the calculus to its
normal form.
-/

namespace DisCoLean.ZW

universe u

open Diagram

variable {R : Type u} [CommRing R]

/-- The entry of the matrix of `m`. -/
def mEntry (o a b : Bool) : R :=
  if o then (if a = !b then 1 else 0) else (if a || b then 0 else 1)

theorem Diagram.eval_m' (o : Bits 1) (i : Bits 2) :
    (m : Diagram R 2 1).eval o i = mEntry (o 0) (i 0) (i 1) := Diagram.eval_m o i

theorem mEntry_congr {a a' b b' c c' : Bool} (ha : a = a') (hb : b = b') (hc : c = c') :
    (mEntry a b c : R) = mEntry a' b' c' := by subst ha hb hc; rfl

theorem Diagram.IsFun.tensor' {n m n' m' N : ℕ} {a : Diagram R n m} {b : Diagram R n' m'}
    {f : Bits n → Bits m} {g : Bits n' → Bits m'} (ha : a.IsFun f) (hb : b.IsFun g)
    (hn : N = n + n') :
    (Diagram.tensor a b hn rfl).IsFun fun i => (f (i.left hn)).append (g (i.right hn)) := by
  subst hn; exact ha.tensor hb

theorem Diagram.IsFun.eval_comp {n m k : ℕ} {a : Diagram R n m} {f : Bits n → Bits m}
    (ha : a.IsFun f) (b : Diagram R m k) (o : Bits k) (i : Bits n) :
    (a ⨾ b).eval o i = b.eval o (f i) := by
  simp [Diagram.eval, Matrix.mul_apply, ha _ _]

theorem Diagram.eval_comp_apply {n m k : ℕ} (a : Diagram R n m) (b : Diagram R m k) (o : Bits k)
    (i : Bits n) : (a ⨾ b).eval o i = ∑ s, b.eval o s * a.eval s i := Matrix.mul_apply

/-- Equalities between bits of bit strings cut and pasted. -/
macro "bits_index" : tactic => `(tactic| (
  (try simp only [Bits.append, Bits.left, Bits.right, Bits.rot, _root_.id, Fin.val_cast,
    Fin.val_castAdd, Fin.val_natAdd, Fin.val_succ, Fin.val_zero, Fin.val_one]) <;>
  (try split_ifs) <;> first | rfl | omega | (congr 1; ext; simp <;> omega)))

theorem Diagram.eval_merge : (n : ℕ) → (o : Bits n) → (i : Bits (n + n)) →
    (merge n : Diagram R (n + n) n).eval o i =
      ∏ j : Fin n, mEntry (o j) (i ⟨j, by omega⟩) (i ⟨n + j, by omega⟩)
  | 0, o, i => by
    show (1 : Matrix (Bits 0) (Bits 0) R) o i = _
    rw [Bits.one_apply_zero]; simp
  | n + 1, o, i => by
    have hP := Diagram.IsFun.tensor' ((Diagram.IsFun.id (R := R) 1).tensor (Diagram.swaps_isFun n))
      (Diagram.IsFun.id n) (by omega : n + 1 + (n + 1) = 1 + (n + 1) + n)
    rw [Diagram.merge, hP.eval_comp]
    have h1 : 1 + (1 + n) + n = 2 + (n + n) := by omega
    have h2 : n + 1 = 1 + n := by omega
    rw [show ∀ k, (Diagram.tensor m (merge n) h1 h2 : Diagram R _ _).eval o k =
      (m : Diagram R 2 1).eval (Bits.left h2 o) (Bits.left h1 k) *
        (merge n).eval (Bits.right h2 o) (Bits.right h1 k) from fun _ => rfl]
    rw [Diagram.eval_m', Diagram.eval_merge n, Fin.prod_univ_succ]
    congr 1
    · exact mEntry_congr (by bits_index) (by bits_index) (by bits_index)
    · exact Finset.prod_congr rfl fun j _ =>
        mEntry_congr (by bits_index) (by bits_index) (by bits_index)

theorem mEntry_false_right (o a : Bool) : (mEntry o a false : R) = if o = a then 1 else 0 := by
  cases o <;> cases a <;> simp [mEntry]

theorem mEntry_false_left (o b : Bool) : (mEntry o false b : R) = if o = b then 1 else 0 := by
  cases o <;> cases b <;> simp [mEntry]

theorem Bits.append_fst {n n' : ℕ} (x : Bits n) (y : Bits n') (j : Fin n) (h : j.val < n + n') :
    x.append y ⟨j, h⟩ = x j := by simp [Bits.append]

theorem Bits.append_snd {n n' : ℕ} (x : Bits n) (y : Bits n') (j : Fin n')
    (h : n + j.val < n + n') : x.append y ⟨n + j, h⟩ = y j := by simp [Bits.append]

set_option maxRecDepth 100000 in
theorem Diagram.eval_unitW (o : Bits 1) (i : Bits 0) :
    (unitW : Diagram R 0 1).eval o i = if o 0 then 0 else 1 := by
  have h : (unitW : Diagram R 0 1).eval o i = _ := Diagram.eval_cast (R := R)
    (unitW : Diagram ℤ 0 1) (z := .of fun o _ => if o 0 then 0 else 1) (by decide +kernel) o i
  simpa [apply_ite (Int.cast : ℤ → R)] using h

set_option maxRecDepth 100000 in
theorem Diagram.eval_discardZ (o : Bits 0) (i : Bits 1) :
    (discardZ : Diagram R 1 0).eval o i = 1 := by
  have h : (discardZ : Diagram R 1 0).eval o i = _ := Diagram.eval_cast (R := R)
    (discardZ : Diagram ℤ 1 0) (z := .of fun _ _ => 1) (by decide +kernel) o i
  simpa using h

set_option maxRecDepth 100000 in
theorem Diagram.eval_one (o : Bits 1) (i : Bits 0) :
    (one : Diagram R 0 1).eval o i = if o 0 then 1 else 0 := by
  have h : (one : Diagram R 0 1).eval o i = _ := Diagram.eval_cast (R := R)
    (one : Diagram ℤ 0 1) (z := .of fun o _ => if o 0 then 1 else 0) (by decide +kernel) o i
  simpa [apply_ite (Int.cast : ℤ → R)] using h

/-- A diagram is the controlled state of `u`: it sends `|0⟩` to `|0…0⟩` and
`|1⟩` to `u`. -/
def Diagram.IsCtrl {n : ℕ} (a : Diagram R 1 n) (u : Bits n → R) : Prop :=
  ∀ o i, a.eval o i = if i 0 then u o else if o = (fun _ => false) then 1 else 0

theorem Diagram.IsCtrl.plus {n : ℕ} {a b : Diagram R 1 n} {u u' : Bits n → R}
    (ha : a.IsCtrl u) (hb : b.IsCtrl u') : (Diagram.plus a b).IsCtrl (u + u') := by
  intro o i
  simp only [Diagram.plus, Diagram.eval, Matrix.mul_apply, Matrix.of_apply]
  rw [Bits.sum_append]
  simp only [Bits.left_append, Bits.right_append, Bits.sum_two', Diagram.eval_w, ha _ _, hb _ _,
    Diagram.eval_merge, Bits.left_two, Bits.right_two, Bits.append_fst, Bits.append_snd]
  have key1 : ∀ y : Bits n, (∏ j, mEntry (o j) false (y j) : R) = if o = y then 1 else 0 :=
    fun y => by simp [mEntry_false_left, Finset.prod_boole, funext_iff]
  have key2 : ∀ x : Bits n, (∏ j, mEntry (o j) (x j) false : R) = if o = x then 1 else 0 :=
    fun x => by simp [mEntry_false_right, Finset.prod_boole, funext_iff]
  rcases Bool.eq_false_or_eq_true (i 0) with hi | hi
  · simp [hi]
    simp only [mul_add, Finset.sum_add_distrib, mul_ite, mul_zero]
    rw [Finset.sum_comm]
    simp [key1, key2, add_comm]
  · simp [hi]
    exact key1 _

/-- `|0⟩` beside a controlled state. -/
theorem Diagram.IsCtrl.unitW_tensor {n : ℕ} {a : Diagram R 1 n} {u : Bits n → R}
    (ha : a.IsCtrl u) (h0 : 1 = 0 + 1) (h : n + 1 = 1 + n) :
    (Diagram.tensor unitW a h0 h).IsCtrl fun o => if o 0 then 0 else u (o.right h) := by
  intro o i
  rw [show (Diagram.tensor unitW a h0 h).eval o i =
    (unitW : Diagram R 0 1).eval (o.left h) (i.left h0) * a.eval (o.right h) (i.right h0)
    from rfl, Diagram.eval_unitW, ha, Bits.right_zero]
  have e : o.left h 0 = o 0 := rfl
  have e' : o = (fun _ => false) ↔ o 0 = false ∧ o.right h = fun _ => false := by
    constructor
    · rintro rfl; exact ⟨rfl, rfl⟩
    · rintro ⟨h0, h1⟩
      funext j
      refine Fin.cases h0 (fun k => ?_) j
      have := congrFun h1 k
      rw [← this]; bits_index
  rw [e]
  rcases Bool.eq_false_or_eq_true (o 0) with ho | ho <;> simp [ho, e']

/-- `|1⟩` beside a controlled state, its control copied. -/
theorem Diagram.IsCtrl.copy_tensor {n : ℕ} {a : Diagram R 1 n} {u : Bits n → R}
    (ha : a.IsCtrl u) (h : n + 1 = 1 + n) :
    (c ⨾ Diagram.tensor (.id 1) a rfl h).IsCtrl fun o => if o 0 then u (o.right h) else 0 := by
  intro o i
  have e' : o = (fun _ => false) ↔ o 0 = false ∧ o.right h = fun _ => false := by
    constructor
    · rintro rfl; exact ⟨rfl, rfl⟩
    · rintro ⟨h0, h1⟩
      funext j
      refine Fin.cases h0 (fun k => ?_) j
      have := congrFun h1 k
      rw [← this]; bits_index
  have e : ∀ s : Bits (1 + 1), (Diagram.tensor (.id 1) a rfl h).eval o s =
      (if o 0 = s 0 then 1 else 0) * a.eval (o.right h) (s.right rfl) := fun s => by
    rw [show (Diagram.tensor (.id 1) a rfl h).eval o s =
      (Diagram.id 1 : Diagram R 1 1).eval (o.left h) (s.left rfl) * a.eval (o.right h) (s.right rfl)
      from rfl]
    simp only [Diagram.eval, Matrix.one_apply, Bits.eq_one_iff]
    rfl
  rw [Diagram.eval_comp_apply]
  simp only [e, Bits.sum_two', Diagram.eval_c, ha _ _, Bits.right_two]
  rcases Bool.eq_false_or_eq_true (o 0) with ho | ho <;>
    rcases Bool.eq_false_or_eq_true (i 0) with hi | hi <;> simp [ho, hi, e']

theorem Bits.cons_right {n : ℕ} (h : n + 1 = 1 + n) (o : Bits (n + 1)) :
    Fin.cons (o 0) (o.right h) = o := by
  funext j
  refine Fin.cases rfl (fun k => ?_) j
  rw [Fin.cons_succ]; bits_index

/-- The matrix of a controlled state. -/
theorem Diagram.ctrl_isCtrl : {n : ℕ} → (v : Bits n → R) → (ctrl v).IsCtrl v
  | 0, v => fun o i => by
    simp only [Diagram.ctrl, Diagram.eval, Matrix.mul_apply, Bits.sum_one, Diagram.eval_discardZ,
      Diagram.eval_label, Subsingleton.elim o fun k => k.elim0]
    have e0 : (fun k : Fin 0 => k.elim0 : Bits 0) = fun _ => false := Subsingleton.elim _ _
    rcases Bool.eq_false_or_eq_true (i 0) with hi | hi <;> simp [hi, e0]
  | n + 1, v => fun o i => by
    have h : n + 1 = 1 + n := by omega
    have := ((Diagram.ctrl_isCtrl fun x => v (Fin.cons false x)).unitW_tensor (by omega) h).plus
      ((Diagram.ctrl_isCtrl fun x => v (Fin.cons true x)).copy_tensor h) o i
    rw [Diagram.ctrl, this]
    have e := Bits.cons_right h o
    rcases Bool.eq_false_or_eq_true (o 0) with ho | ho <;> rw [ho] at e <;> simp [ho, e]

/-- The matrix of the normal form of a state. -/
theorem Diagram.eval_state {n : ℕ} (v : Bits n → R) (o : Bits n) (i : Bits 0) :
    (state v).eval o i = v o := by
  rw [Diagram.state, Diagram.eval_comp_apply, Bits.sum_one]
  simp [Diagram.eval_one, Diagram.ctrl_isCtrl v _ _]

theorem Bits.append_two_left {m : ℕ} (x : Bits m) (y : Bits 2) :
    Bits.left (n := m) (n' := 1) rfl (Bits.left (n := m + 1) (n' := 1) rfl (x.append y)) = x := by
  funext j; bits_index

theorem Bits.append_two_mid {m : ℕ} (x : Bits m) (y : Bits 2) :
    Bits.right (n := m) (n' := 1) rfl (Bits.left (n := m + 1) (n' := 1) rfl (x.append y)) =
      fun _ => y 0 := by
  funext j; bits_index

theorem Bits.append_two_right {m : ℕ} (x : Bits m) (y : Bits 2) :
    Bits.right (n := m + 1) (n' := 1) rfl (x.append y) = fun _ => y 1 := by
  funext j; bits_index

/-- The matrix of the normal form of a matrix is this matrix: every matrix
over `R` is the matrix of a diagram, Theorem 5.18 of arXiv:1709.08086. -/
theorem Diagram.eval_nf : {n m : ℕ} → (A : Matrix (Bits m) (Bits n) R) → (nf A).eval = A
  | 0, m, A => by
    ext o i
    rw [Diagram.nf, Diagram.eval_state, Subsingleton.elim i fun k => k.elim0]
  | n + 1, m, A => by
    ext o i
    rw [Diagram.nf, Diagram.eval_comp_apply, Bits.sum_append (n := m) (n' := 2)]
    simp only [Diagram.eval, Matrix.of_apply, Bits.left_append, Bits.right_append,
      Diagram.eval_nf (n := n), Matrix.one_apply, Bits.append_two_left, Bits.append_two_mid,
      Bits.append_two_right, Diagram.cap, Gen.eval, Bits.sum_two]
    have ho : Bits.left (n := m) (n' := 0) rfl o = o := rfl
    obtain ⟨b, hb⟩ : ∃ b, Bits.right (n := n) (n' := 1) rfl i = fun _ => b :=
      ⟨_, (Bits.eq_one_iff _ _).2 rfl⟩
    have hi : (Bits.left (n := n) (n' := 1) rfl i).append (fun _ : Fin 1 => b) = i := by
      rw [← hb, Bits.append_left_right]
    cases b <;> simp [hb, ho, hi, Bits.eq_one_iff]

/-- The ZW calculus is universal, Theorem 5.18 of arXiv:1709.08086: every
matrix over `R` is the matrix of a diagram. -/
theorem universal {n m : ℕ} (A : Matrix (Bits m) (Bits n) R) :
    ∃ a : Diagram R n m, a.eval = A := ⟨nf A, eval_nf A⟩

/-- Normal forms are unique: two diagrams have the same matrix exactly when
they have the same normal form. -/
theorem nf_eval_eq_iff {n m : ℕ} {a b : Diagram R n m} :
    nf a.eval = nf b.eval ↔ a.eval = b.eval :=
  ⟨fun h => by rw [← eval_nf a.eval, h, eval_nf], fun h => by rw [h]⟩

end DisCoLean.ZW
