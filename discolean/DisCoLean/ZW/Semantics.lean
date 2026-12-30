import DisCoLean.ZW.Diagram
import Mathlib.Tactic

/-!
# The semantics of the ZW calculus

The interpretation `zw_R` of arXiv:1709.08086, Section 5.2: a diagram from `n`
wires to `m` is a matrix of Mathlib over `R`, its rows the `2 ^ m` bit strings
of its outputs and its columns those of its inputs, so that composition is the
product of matrices and the tensor their Kronecker product.
-/

namespace DisCoLean.ZW

universe u

/-- The basis of `n` wires: the bit strings of length `n`. -/
abbrev Bits (n : ℕ) : Type := Fin n → Bool

/-- The bits of the first `n` of `n + n'` wires. -/
def Bits.left {n n' N : ℕ} (h : N = n + n') (b : Bits N) : Bits n :=
  fun k => b (Fin.cast h.symm (Fin.castAdd n' k))

/-- The bits of the last `n'` of `n + n'` wires. -/
def Bits.right {n n' N : ℕ} (h : N = n + n') (b : Bits N) : Bits n' :=
  fun k => b (Fin.cast h.symm (Fin.natAdd n k))

/-- Two bit strings side by side. -/
def Bits.append {n n' : ℕ} (x : Bits n) (y : Bits n') : Bits (n + n') :=
  fun j => if h : j.val < n then x ⟨j, h⟩ else y ⟨j - n, by omega⟩

@[simp] theorem Bits.left_append {n n' : ℕ} (x : Bits n) (y : Bits n') :
    (x.append y).left rfl = x := by
  funext k; simp [Bits.left, Bits.append]

@[simp] theorem Bits.right_append {n n' : ℕ} (x : Bits n) (y : Bits n') :
    (x.append y).right rfl = y := by
  funext k; simp [Bits.right, Bits.append]

@[simp] theorem Bits.append_left_right {n n' : ℕ} (b : Bits (n + n')) :
    (b.left rfl).append (b.right rfl) = b := by
  funext j
  simp only [Bits.left, Bits.right, Bits.append]
  split_ifs with h
  · rfl
  · exact congrArg b (Fin.ext (by simp; omega))

/-- The bit strings of `n + n'` wires are the pairs of bit strings. -/
def Bits.appendEquiv (n n' : ℕ) : Bits n × Bits n' ≃ Bits (n + n') where
  toFun x := x.1.append x.2
  invFun b := (b.left rfl, b.right rfl)
  left_inv x := by simp
  right_inv b := by simp

theorem Bits.eq_append_iff {n n' : ℕ} (b : Bits (n + n')) (x : Bits n) (y : Bits n') :
    b = x.append y ↔ b.left rfl = x ∧ b.right rfl = y := by
  constructor
  · rintro rfl; simp
  · rintro ⟨rfl, rfl⟩; simp

theorem Bits.ext_iff' {n n' : ℕ} (b b' : Bits (n + n')) :
    b = b' ↔ b.left rfl = b'.left rfl ∧ b.right rfl = b'.right rfl := by
  rw [← Bits.eq_append_iff, Bits.append_left_right]

theorem Bits.assoc {a b c ab bc N : ℕ} (h₁ : ab = a + b) (h : N = ab + c) (h₂ : bc = b + c)
    (h' : N = a + bc) (x : Bits N) :
    (x.left h).left h₁ = x.left h' ∧ (x.left h).right h₁ = (x.right h').left h₂ ∧
      x.right h = (x.right h').right h₂ := by
  subst h₁ h₂ h
  refine ⟨rfl, rfl, ?_⟩
  funext k
  exact congrArg x (Fin.ext (by simp [Nat.add_assoc]))

theorem Bits.right_zero {n : ℕ} (h : n = 0 + n) (b : Bits n) : b.right h = b := by
  funext k
  exact congrArg b (Fin.ext (by simp))


variable {R : Type u} [CommRing R]

/-- The matrix of a generator, Section 5.2 of arXiv:1709.08086. -/
def Gen.eval : {n m : ℕ} → Gen R n m → Matrix (Bits m) (Bits n) R
  | _, _, .swap => .of fun o i => if o 0 = i 1 ∧ o 1 = i 0 then 1 else 0
  | _, _, .cup => .of fun o _ => if o 0 = o 1 then 1 else 0
  | _, _, .cap => .of fun _ i => if i 0 = i 1 then 1 else 0
  | _, _, .cross => .of fun o i =>
      if o 0 = i 1 ∧ o 1 = i 0 then (if i 0 && i 1 then -1 else 1) else 0
  | _, _, .w2 => .of fun o _ => if o 0 = !o 1 then 1 else 0
  | _, _, .w3 => .of fun o _ =>
      if (o 0 && !o 1 && !o 2) || (!o 0 && o 1 && !o 2) || (!o 0 && !o 1 && o 2) then 1 else 0
  | _, _, .z3 => .of fun o _ => if o 0 = o 1 ∧ o 1 = o 2 then 1 else 0
  | _, _, .label r => .of fun o i => if o 0 = i 0 then (if i 0 then r else 1) else 0

/-- The matrix of a diagram: the composition is the product of matrices and
the tensor their Kronecker product. -/
def Diagram.eval : {n m : ℕ} → Diagram R n m → Matrix (Bits m) (Bits n) R
  | _, _, .id _ => 1
  | _, _, .gen g => g.eval
  | _, _, .comp a b => b.eval * a.eval
  | _, _, .tensor a b hn hm => .of fun o i =>
      a.eval (o.left hm) (i.left hn) * b.eval (o.right hm) (i.right hn)

theorem Diagram.eval_tensor {n m n' m' : ℕ} (a : Diagram R n m) (b : Diagram R n' m')
    (o : Bits (m + m')) (i : Bits (n + n')) :
    (a ⊗ b).eval o i = a.eval (o.left rfl) (i.left rfl) * b.eval (o.right rfl) (i.right rfl) :=
  rfl

/-! ## Sums over bit strings -/

theorem Bits.sum_append {n n' : ℕ} (G : Bits (n + n') → R) :
    ∑ k, G k = ∑ k, ∑ k', G (Bits.append k k') := by
  rw [← Fintype.sum_prod_type']
  exact (Fintype.sum_equiv (Bits.appendEquiv n n') _ _ fun _ => rfl).symm

theorem Bits.one_apply_zero (x y : Bits 0) : (1 : Matrix (Bits 0) (Bits 0) R) x y = 1 := by
  rw [Subsingleton.elim x y, Matrix.one_apply_eq]

theorem Bits.sum_one (F : Bits 1 → R) : ∑ k, F k = F (fun _ => false) + F (fun _ => true) := by
  rw [← Fintype.sum_equiv (Equiv.funUnique (Fin 1) Bool).symm (fun b => F fun _ => b) F
    (fun _ => rfl), Fintype.sum_bool, add_comm]

theorem Bits.sum_two (F : Bits 2 → R) :
    ∑ k, F k = F (fun _ => false) + F ![false, true] + F ![true, false] + F (fun _ => true) := by
  rw [Bits.sum_append (n := 1) (n' := 1), Bits.sum_one]
  simp only [Bits.sum_one]
  have h : ∀ a b : Bool, Bits.append (fun _ : Fin 1 => a) (fun _ : Fin 1 => b) = ![a, b] := by
    intro a b; funext j; fin_cases j <;> rfl
  have h' : ∀ a : Bool, (fun _ : Fin 2 => a) = ![a, a] := by
    intro a; funext j; fin_cases j <;> rfl
  simp only [h, h']
  ring

theorem Bits.eq_one_iff (o i : Bits 1) : o = i ↔ o 0 = i 0 :=
  ⟨fun h => h ▸ rfl, fun h => funext fun j => by rwa [Subsingleton.elim j 0]⟩

theorem Bits.sum_two' (F : Bits (1 + 1) → R) :
    ∑ k, F k = F (fun _ => false) + F ![false, true] + F ![true, false] + F (fun _ => true) :=
  Bits.sum_two F

theorem Bits.left_two (b : Bits 2) : Bits.left (n := 1) (n' := 1) rfl b 0 = b 0 := rfl
theorem Bits.right_two (b : Bits 2) : Bits.right (n := 1) (n' := 1) rfl b 0 = b 1 := rfl

end DisCoLean.ZW
