import DisCoLean.Peirce.Beta.Model

/-!
# The formulae of `discopy.peirce.beta`

The first-order formulae of `beta.Formula` with one sort, written with de
Bruijn levels: a formula of `Formula S n` has the free variables `0, …, n - 1`
and a quantifier binds the variable `n`, the last one, as Mathlib's
`FirstOrder.Language.BoundedFormula` does. An atom `rel R v` is the relation
symbol `R` on the variables `v`, its inputs then its outputs, as
`beta.Formula.atom` reads a box; `eq i j` is `Eq(x_i, x_j)` and the rest are
the connectives of `alpha.CONNECTIVES`, `Forall` and `Exists`.
-/

namespace DisCoLean.Peirce.Beta

variable {S : Signature}

/-- Restrict the interpretation of a box to lists of its declared lengths. -/
def Model.rel (M : Model S) (R : S.Box) (x : Fin (S.dom R) → M.X) (y : Fin (S.cod R) → M.X) :
    Prop := M.R R (List.ofFn x) (List.ofFn y)

/-- The formulae of a signature with `n` free variables. -/
inductive Formula (S : Signature) : ℕ → Type
  | top {n : ℕ} : Formula S n
  | bottom {n : ℕ} : Formula S n
  | rel {n : ℕ} (R : S.Box) (v : Fin (S.dom R + S.cod R) → Fin n) : Formula S n
  | eq {n : ℕ} (i j : Fin n) : Formula S n
  | not {n : ℕ} : Formula S n → Formula S n
  | and {n : ℕ} : Formula S n → Formula S n → Formula S n
  | or {n : ℕ} : Formula S n → Formula S n → Formula S n
  | implies {n : ℕ} : Formula S n → Formula S n → Formula S n
  | iff {n : ℕ} : Formula S n → Formula S n → Formula S n
  | ex {n : ℕ} : Formula S (n + 1) → Formula S n
  | all {n : ℕ} : Formula S (n + 1) → Formula S n

namespace Formula

variable {X : Type} (M : Model S)

/-- The truth of a formula in a model, given the values of its free
variables: `beta.Formula.value`. -/
def realize : {n : ℕ} → Formula S n → (Fin n → M.X) → Prop
  | _, top, _ => True
  | _, bottom, _ => False
  | _, rel R v, x => M.rel R (x ∘ v ∘ Fin.castAdd _) (x ∘ v ∘ Fin.natAdd _)
  | _, eq i j, x => x i = x j
  | _, not φ, x => ¬ realize φ x
  | _, and φ ψ, x => realize φ x ∧ realize ψ x
  | _, or φ ψ, x => realize φ x ∨ realize ψ x
  | _, implies φ ψ, x => realize φ x → realize ψ x
  | _, iff φ ψ, x => (realize φ x ↔ realize ψ x)
  | _, ex φ, x => ∃ a, realize φ (Fin.snoc x a)
  | _, all φ, x => ∀ a, realize φ (Fin.snoc x a)

section
variable {n : ℕ} (x : Fin n → M.X)
@[simp] theorem realize_top : realize M (top : Formula S n) x ↔ True := Iff.rfl
@[simp] theorem realize_bottom : realize M (bottom : Formula S n) x ↔ False := Iff.rfl
@[simp] theorem realize_rel (R : S.Box) (v : Fin (S.dom R + S.cod R) → Fin n) :
    realize M (rel R v) x ↔ M.rel R (x ∘ v ∘ Fin.castAdd _) (x ∘ v ∘ Fin.natAdd _) :=
  Iff.rfl
@[simp] theorem realize_eq (i j : Fin n) : realize M (eq i j : Formula S n) x ↔ x i = x j :=
  Iff.rfl
@[simp] theorem realize_not (φ : Formula S n) : realize M (not φ) x ↔ ¬ realize M φ x :=
  Iff.rfl
@[simp] theorem realize_and (φ ψ : Formula S n) :
    realize M (and φ ψ) x ↔ realize M φ x ∧ realize M ψ x := Iff.rfl
@[simp] theorem realize_or (φ ψ : Formula S n) :
    realize M (or φ ψ) x ↔ realize M φ x ∨ realize M ψ x := Iff.rfl
@[simp] theorem realize_implies (φ ψ : Formula S n) :
    realize M (implies φ ψ) x ↔ (realize M φ x → realize M ψ x) := Iff.rfl
@[simp] theorem realize_iff (φ ψ : Formula S n) :
    realize M (iff φ ψ) x ↔ (realize M φ x ↔ realize M ψ x) := Iff.rfl
@[simp] theorem realize_ex (φ : Formula S (n + 1)) :
    realize M (ex φ) x ↔ ∃ a, realize M φ (Fin.snoc x a) := Iff.rfl
@[simp] theorem realize_all (φ : Formula S (n + 1)) :
    realize M (all φ) x ↔ ∀ a, realize M φ (Fin.snoc x a) := Iff.rfl
end

/-- A renaming of the free variables, past a binder. -/
def lift {n m : ℕ} (f : Fin n → Fin m) : Fin (n + 1) → Fin (m + 1) :=
  Fin.lastCases (Fin.last m) (fun i => (f i).castSucc)

theorem snoc_comp_lift {n m : ℕ} (f : Fin n → Fin m) (x : Fin m → X) (a : X) :
    (Fin.snoc x a : Fin (m + 1) → X) ∘ lift f = Fin.snoc (x ∘ f) a := by
  funext i
  refine Fin.lastCases ?_ (fun j => ?_) i <;> simp [lift]

/-- The formula with its free variables renamed. -/
def rename : {n m : ℕ} → (Fin n → Fin m) → Formula S n → Formula S m
  | _, _, _, top => top
  | _, _, _, bottom => bottom
  | _, _, f, rel R v => rel R (f ∘ v)
  | _, _, f, eq i j => eq (f i) (f j)
  | _, _, f, not φ => not (rename f φ)
  | _, _, f, and φ ψ => and (rename f φ) (rename f ψ)
  | _, _, f, or φ ψ => or (rename f φ) (rename f ψ)
  | _, _, f, implies φ ψ => implies (rename f φ) (rename f ψ)
  | _, _, f, iff φ ψ => iff (rename f φ) (rename f ψ)
  | _, _, f, ex φ => ex (rename (lift f) φ)
  | _, _, f, all φ => all (rename (lift f) φ)

@[simp] theorem realize_rename {n m : ℕ} (f : Fin n → Fin m) (φ : Formula S n)
    (x : Fin m → M.X) : realize M (rename f φ) x ↔ realize M φ (x ∘ f) := by
  induction φ generalizing m with
  | ex φ ih => simp [rename, ih, snoc_comp_lift]
  | all φ ih => simp [rename, ih, snoc_comp_lift]
  | _ => simp_all [rename, Function.comp_def]

/-- The existential of the last `k` variables. -/
def exs {n : ℕ} : (k : ℕ) → Formula S (n + k) → Formula S n
  | 0, φ => φ
  | k + 1, φ => exs k (ex φ)

theorem exists_snoc {k : ℕ} {P : (Fin (k + 1) → X) → Prop} :
    (∃ z, P z) ↔ ∃ z a, P (Fin.snoc z a) :=
  ⟨fun ⟨z, h⟩ => ⟨Fin.init z, z (Fin.last k), by simpa using h⟩,
   fun ⟨z, a, h⟩ => ⟨_, h⟩⟩

@[simp] theorem append_elim0' {n : ℕ} (x : Fin n → X) (z : Fin 0 → X) :
    Fin.append x z = x := by
  funext i; simp [Fin.append, Fin.addCases]; rfl

theorem realize_exs {n : ℕ} (k : ℕ) (φ : Formula S (n + k)) (x : Fin n → M.X) :
    realize M (exs k φ) x ↔ ∃ z : Fin k → M.X, realize M φ (Fin.append x z) := by
  induction k with
  | zero => simp [exs]
  | succ k ih =>
    rw [exs, ih, exists_snoc]
    simp [Fin.append_snoc]

/-- The conjunction of the equations `x (f i) = x (g i)`. -/
def eqs {n : ℕ} : {k : ℕ} → (Fin k → Fin n) → (Fin k → Fin n) → Formula S n
  | 0, _, _ => top
  | _ + 1, f, g => and (eqs (f ∘ Fin.castSucc) (g ∘ Fin.castSucc))
      (eq (f (Fin.last _)) (g (Fin.last _)))

@[simp] theorem realize_eqs {n k : ℕ} (f g : Fin k → Fin n) (x : Fin n → M.X) :
    realize M (eqs f g : Formula S n) x ↔ x ∘ f = x ∘ g := by
  induction k with
  | zero => simp only [eqs, realize_top, true_iff]; funext i; exact i.elim0
  | succ k ih =>
    simp only [eqs, realize_and, ih, realize_eq]
    constructor
    · rintro ⟨h, hl⟩
      funext i
      refine Fin.lastCases hl (fun j => ?_) i
      simpa using congrFun h j
    · intro h
      exact ⟨funext fun j => congrFun h j.castSucc,
        congrFun h (Fin.last k)⟩

end Formula

end DisCoLean.Peirce.Beta
