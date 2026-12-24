import DisCoLean.Peirce.Gamma.Kripke

/-!
# Bisimulations along a bijection of the individuals

A diagram reads the same at two worlds of two Kripke models that a
bisimulation relates, `Kripke.eval_bisimulation`, with the individuals of the
one renamed to those of the other by a bijection: the boxes hold of the same
individuals at related worlds, and each world that a relation reaches from
one of them is related to one that it reaches from the other.
-/

namespace DisCoLean.Peirce.Gamma

open Beta (Colour)

variable {S : Signature}

theorem map_eq_iff {α β : Type} (σ : α ≃ β) {xs : List α} {l : List β} :
    xs.map σ = l ↔ xs = l.map σ.symm := by
  constructor
  · rintro rfl; simp
  · rintro rfl; simp

theorem map_map_symm {α β : Type} (σ : α ≃ β) (l : List β) : (l.map σ.symm).map σ = l := by
  simp

namespace Kripke

variable {K K' : Kripke S} (σ : K.D ≃ K'.D)

theorem eval_gen_map {n m} (g : Gen S n m) (w : K.W) (w' : K'.W)
    (hI : ∀ B xs ys, K.I w B xs ys ↔ K'.I w' B (xs.map σ) (ys.map σ)) (xs ys : List K.D) :
    (K.at w).eval g.toBeta xs ys ↔ (K'.at w').eval g.toBeta (xs.map σ) (ys.map σ) := by
  cases g with
  | unit =>
    show xs = [] ∧ ys = [] ↔ xs.map σ = [] ∧ ys.map σ = []
    simp
  | wire =>
    show (∃ x, xs = [x] ∧ ys = [x]) ↔ ∃ x, xs.map σ = [x] ∧ ys.map σ = [x]
    exact ⟨fun ⟨x, h1, h2⟩ => ⟨σ x, by simp [h1], by simp [h2]⟩, fun ⟨x, h1, h2⟩ =>
      ⟨σ.symm x, (map_eq_iff σ).1 h1, (map_eq_iff σ).1 h2⟩⟩
  | swap =>
    show (∃ x y, xs = [x, y] ∧ ys = [y, x]) ↔ ∃ x y, xs.map σ = [x, y] ∧ ys.map σ = [y, x]
    exact ⟨fun ⟨x, y, h1, h2⟩ => ⟨σ x, σ y, by simp [h1], by simp [h2]⟩, fun ⟨x, y, h1, h2⟩ =>
      ⟨σ.symm x, σ.symm y, (map_eq_iff σ).1 h1, (map_eq_iff σ).1 h2⟩⟩
  | copy =>
    show (∃ x, xs = [x] ∧ ys = [x, x]) ↔ ∃ x, xs.map σ = [x] ∧ ys.map σ = [x, x]
    exact ⟨fun ⟨x, h1, h2⟩ => ⟨σ x, by simp [h1], by simp [h2]⟩, fun ⟨x, h1, h2⟩ =>
      ⟨σ.symm x, (map_eq_iff σ).1 h1, (map_eq_iff σ).1 h2⟩⟩
  | discard =>
    show (∃ x, xs = [x] ∧ ys = []) ↔ ∃ x, xs.map σ = [x] ∧ ys.map σ = []
    exact ⟨fun ⟨x, h1, h2⟩ => ⟨σ x, by simp [h1], by simp [h2]⟩, fun ⟨x, h1, h2⟩ =>
      ⟨σ.symm x, (map_eq_iff σ).1 h1, (map_eq_iff σ).1 h2⟩⟩
  | merge =>
    show (∃ x, xs = [x, x] ∧ ys = [x]) ↔ ∃ x, xs.map σ = [x, x] ∧ ys.map σ = [x]
    exact ⟨fun ⟨x, h1, h2⟩ => ⟨σ x, by simp [h1], by simp [h2]⟩, fun ⟨x, h1, h2⟩ =>
      ⟨σ.symm x, (map_eq_iff σ).1 h1, (map_eq_iff σ).1 h2⟩⟩
  | start =>
    show (∃ x, xs = [] ∧ ys = [x]) ↔ ∃ x, xs.map σ = [] ∧ ys.map σ = [x]
    exact ⟨fun ⟨x, h1, h2⟩ => ⟨σ x, by simp [h1], by simp [h2]⟩, fun ⟨x, h1, h2⟩ =>
      ⟨σ.symm x, (map_eq_iff σ).1 h1, (map_eq_iff σ).1 h2⟩⟩
  | box R => exact hI R xs ys
  | converse R => exact hI R ys xs

/-- A diagram reads the same at two worlds that a bisimulation relates, along
a bijection of the individuals. -/
theorem eval_bisimulation (Z : K.W → K'.W → Prop)
    (hI : ∀ w w', Z w w' → ∀ B xs ys, K.I w B xs ys ↔ K'.I w' B (xs.map σ) (ys.map σ))
    (forth : ∀ w w', Z w w' → ∀ r as v, K.R r w as v → ∃ v', K'.R r w' (as.map σ) v' ∧ Z v v')
    (back : ∀ w w', Z w w' → ∀ r as v', K'.R r w' (as.map σ) v' → ∃ v, K.R r w as v ∧ Z v v')
    {n m} (a : Diagram S n m) : ∀ w w', Z w w' → ∀ xs ys : List K.D,
      K.eval a w xs ys ↔ K'.eval a w' (xs.map σ) (ys.map σ) := by
  have bubble : ∀ {n m} (r : S.Rel) (d : Diagram S n m), (∀ w w', Z w w' → ∀ xs ys : List K.D,
      K.eval d w xs ys ↔ K'.eval d w' (xs.map σ) (ys.map σ)) → ∀ w w', Z w w' →
      ∀ xs ys : List K.D,
      (∀ v, K.R r w (xs.take (S.agents r)) v → K.eval d v (xs.drop (S.agents r)) ys) ↔
        ∀ v', K'.R r w' ((xs.map σ).take (S.agents r)) v' →
          K'.eval d v' ((xs.map σ).drop (S.agents r)) (ys.map σ) := by
    intro n m r d ih w w' hZ xs ys
    rw [← List.map_take, ← List.map_drop]
    constructor
    · intro h v' hv'
      obtain ⟨v, hv, hz⟩ := back w w' hZ r _ v' hv'
      exact (ih v v' hz _ _).1 (h v hv)
    · intro h v hv
      obtain ⟨v', hv', hz⟩ := forth w w' hZ r _ v hv
      exact (ih v v' hz _ _).2 (h v' hv')
  induction a with
  | gen c g =>
    intro w w' hZ xs ys
    have h := eval_gen_map σ g w w' (hI w w' hZ) xs ys
    cases c
    · exact h
    · exact not_congr h
  | @comp n m k c d e ihd ihe =>
    intro w w' hZ xs zs
    cases c
    · constructor
      · rintro ⟨ys, hl, h1, h2⟩
        exact ⟨ys.map σ, by simpa using hl, (ihd w w' hZ xs ys).1 h1, (ihe w w' hZ ys zs).1 h2⟩
      · rintro ⟨ys, hl, h1, h2⟩
        rw [← map_map_symm σ ys] at h1 h2
        exact ⟨ys.map σ.symm, by simpa using hl, (ihd w w' hZ xs _).2 h1,
          (ihe w w' hZ _ zs).2 h2⟩
    · constructor
      · intro h ys hl
        have h' := h (ys.map σ.symm) (by simpa using hl)
        rw [ihd w w' hZ, ihe w w' hZ, map_map_symm] at h'
        exact h'
      · intro h ys hl
        exact (h (ys.map σ) (by simpa using hl)).imp (ihd w w' hZ xs ys).2 (ihe w w' hZ ys zs).2
  | @tensor n m n' m' c d e ihd ihe =>
    intro w w' hZ xs ys
    have h1 := ihd w w' hZ (xs.take n) (ys.take m)
    have h2 := ihe w w' hZ (xs.drop n) (ys.drop m)
    rw [List.map_take, List.map_take] at h1
    rw [List.map_drop, List.map_drop] at h2
    cases c
    · exact and_congr h1 h2
    · exact or_congr h1 h2
  | bubble c r d ih =>
    intro w w' hZ xs ys
    have h := bubble r d ih w w' hZ xs ys
    cases c
    · exact h
    · exact not_congr h
  | bubbleOp c r d ih =>
    intro w w' hZ ys xs
    have h := bubble r d ih w w' hZ xs ys
    cases c
    · exact h
    · exact not_congr h

end Kripke

end DisCoLean.Peirce.Gamma
