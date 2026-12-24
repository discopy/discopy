import DisCoLean.Peirce.Beta.Translation
import Mathlib.ModelTheory.Semantics

/-!
# The formulae of `discopy.peirce.beta` as Mathlib's

A signature is a relational first-order language of Mathlib, `language S`:
no function symbol, and a relation symbol of arity `dom R + cod R` for each
box `R`, its inputs then its outputs. A formula on `n` variables is a
`BoundedFormula Empty n`: Mathlib's bound variables are our de Bruijn levels,
both binding the last one with `Fin.snoc`. A model is a structure of the
language on the same type, and back.

`toBounded` sends each connective to Mathlib's, `ofBounded` reads Mathlib's
five constructors back. Both preserve truth, and `toBounded (ofBounded ψ) = ψ`
on the nose: Mathlib's syntax is the smaller one.
-/

namespace DisCoLean.Peirce.Beta

open FirstOrder FirstOrder.Language

variable {S : Signature}

/-- The relational language of a signature. -/
def language (S : Signature) : Language where
  Functions _ := Empty
  Relations k := {R : S.Box // S.dom R + S.cod R = k}

/-- The structure of the language a model is: a box holds of its inputs
then its outputs. -/
@[instance_reducible] def Model.structure (M : Model S) : (language S).Structure M.X where
  funMap f := Empty.elim f
  RelMap R xs := M.rel R.1 (fun i => xs (Fin.cast R.2 (Fin.castAdd _ i)))
    (fun j => xs (Fin.cast R.2 (Fin.natAdd _ j)))

/-- A structure gives a model, false on lists of the wrong lengths. -/
abbrev Model.ofStructure (X : Type) [(language S).Structure X] : Model S where
  X := X
  R R xs ys := ∃ (x : Fin (S.dom R) → X) (y : Fin (S.cod R) → X),
    List.ofFn x = xs ∧ List.ofFn y = ys ∧ Structure.RelMap (L := language S) (M := X)
      (⟨R, rfl⟩ : (language S).Relations (S.dom R + S.cod R)) (Fin.append x y)

theorem Model.rel_ofStructure {X : Type} [(language S).Structure X] (R : S.Box)
    (x : Fin (S.dom R) → X) (y : Fin (S.cod R) → X) :
    (Model.ofStructure (S := S) X).rel R x y ↔ Structure.RelMap (L := language S) (M := X)
      (⟨R, rfl⟩ : (language S).Relations (S.dom R + S.cod R)) (Fin.append x y) := by
  simp [Model.rel, Model.ofStructure, List.ofFn_injective.eq_iff]

namespace Formula

/-- The formula of Mathlib a formula is. -/
def toBounded : {n : ℕ} → Formula S n → (language S).BoundedFormula Empty n
  | _, top => ⊤
  | _, bottom => ⊥
  | _, rel R v => .rel (⟨R, rfl⟩ : (language S).Relations (S.dom R + S.cod R))
      (fun i => .var (.inr (v i)))
  | _, eq i j => .equal (.var (.inr i)) (.var (.inr j))
  | _, not φ => (toBounded φ).not
  | _, and φ ψ => toBounded φ ⊓ toBounded ψ
  | _, or φ ψ => toBounded φ ⊔ toBounded ψ
  | _, implies φ ψ => (toBounded φ).imp (toBounded ψ)
  | _, iff φ ψ => (toBounded φ).iff (toBounded ψ)
  | _, ex φ => (toBounded φ).ex
  | _, all φ => (toBounded φ).all

/-- The variable a term of the language is: it has no function symbol and
no free variable. -/
def termVar {n : ℕ} : (language S).Term (Empty ⊕ Fin n) → Fin n
  | .var (.inl e) => e.elim
  | .var (.inr i) => i
  | .func f _ => Empty.elim f

theorem term_eq_var {n : ℕ} (t : (language S).Term (Empty ⊕ Fin n)) :
    t = .var (.inr (termVar t)) := by
  rcases t with (e | i) | ⟨f, _⟩
  · exact e.elim
  · rfl
  · exact Empty.elim f

/-- The formula a formula of Mathlib is. -/
def ofBounded : {n : ℕ} → (language S).BoundedFormula Empty n → Formula S n
  | _, .falsum => bottom
  | _, .equal t₁ t₂ => eq (termVar t₁) (termVar t₂)
  | _, .rel R ts => rel R.1 (fun i => termVar (ts (Fin.cast R.2 i)))
  | _, .imp φ ψ => implies (ofBounded φ) (ofBounded ψ)
  | _, .all φ => all (ofBounded φ)

/-- Mathlib to DisCoPy to Mathlib is the identity. -/
theorem toBounded_ofBounded {n : ℕ} (ψ : (language S).BoundedFormula Empty n) :
    toBounded (ofBounded ψ) = ψ := by
  induction ψ with
  | falsum => rfl
  | equal t₁ t₂ =>
    conv_rhs => rw [term_eq_var t₁, term_eq_var t₂]
    rfl
  | rel R ts =>
    obtain ⟨R, rfl⟩ := R
    simp only [ofBounded, toBounded]
    congr
    funext i
    exact (term_eq_var _).symm
  | imp φ ψ ihφ ihψ => simp only [ofBounded, toBounded, ihφ, ihψ]
  | all φ ih => simp only [ofBounded, toBounded, ih]

variable {X : Type}

/-- A formula is true in a model when its formula of Mathlib is true in the
structure of the model. -/
theorem realize_toBounded (M : Model S) {n : ℕ} (φ : Formula S n) (x : Fin n → M.X) :
    @BoundedFormula.Realize _ _ M.structure _ _ (toBounded φ) Empty.elim x ↔ φ.realize M x := by
  let _ := M.structure
  induction φ with
  | rel R v => simp [toBounded, BoundedFormula.Realize]; rfl
  | eq i j => simp [toBounded, BoundedFormula.Realize]
  | _ => simp_all [toBounded]

/-- A formula of Mathlib is true in a structure when the formula it is read
as is true in the model of the structure. -/
theorem realize_ofBounded [(language S).Structure X] {n : ℕ}
    (ψ : (language S).BoundedFormula Empty n) (x : Fin n → X) :
    (ofBounded ψ).realize (Model.ofStructure X) x ↔ ψ.Realize Empty.elim x := by
  induction ψ with
  | falsum => simp [ofBounded, BoundedFormula.Realize]
  | equal t₁ t₂ =>
    conv_rhs => rw [term_eq_var t₁, term_eq_var t₂]
    simp [ofBounded, BoundedFormula.Realize]
  | rel R ts =>
    obtain ⟨R, rfl⟩ := R
    have h : ∀ i, (ts i).realize (Sum.elim (Empty.elim : Empty → X) x) = x (termVar (ts i)) :=
      fun i => by (conv_lhs => rw [term_eq_var (ts i)]); rfl
    simp only [ofBounded, Formula.realize_rel, Model.rel_ofStructure, BoundedFormula.Realize, h,
      Function.comp_def, Fin.cast_eq_self]
    rw [Fin.append_castAdd_natAdd (f := fun i => x (termVar (ts i)))]
  | imp φ ψ ihφ ihψ => simp [ofBounded, BoundedFormula.Realize, ihφ, ihψ]
  | all φ ih => simp [ofBounded, BoundedFormula.Realize, ih]

/-- DisCoPy to Mathlib to DisCoPy keeps the truth of a formula in every
model. -/
theorem realize_ofBounded_toBounded (M : Model S) {n : ℕ} (φ : Formula S n)
    (x : Fin n → M.X) : (ofBounded (toBounded φ)).realize M x ↔ φ.realize M x := by
  rw [← realize_toBounded M (ofBounded _), toBounded_ofBounded, realize_toBounded]

open Diagram

/-- Consequence in every structure with carrier `A : Type`, including the
empty one, is exactly derivability between the two predicates in NPR. -/
theorem consequence_iff {n} (p q : (language S).BoundedFormula Empty n) :
    (∀ (A : Type) [(language S).Structure A] (x : Fin n → A),
      p.Realize Empty.elim x → q.Realize Empty.elim x) ↔
    toDiagram (ofBounded p) ≲ toDiagram (ofBounded q) := by
  constructor
  · intro h
    apply complete
    intro M xs ys hx hy
    obtain ⟨x, rfl⟩ := exists_ofFn xs hx
    obtain rfl := List.length_eq_zero_iff.1 hy
    rw [eval_toDiagram, eval_toDiagram, ← realize_toBounded, ← realize_toBounded,
      toBounded_ofBounded, toBounded_ofBounded]
    exact @h M.X M.structure x
  · intro h A I x
    rw [← realize_ofBounded, ← realize_ofBounded, ← eval_toDiagram, ← eval_toDiagram]
    exact soundness h (Model.ofStructure A) _ _ List.length_ofFn rfl

end Formula

end DisCoLean.Peirce.Beta
