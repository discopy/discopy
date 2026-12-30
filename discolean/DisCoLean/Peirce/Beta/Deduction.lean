import DisCoLean.Peirce.Beta.Completeness
import Mathlib.Data.Set.Finite.Lattice
import Mathlib.Order.Zorn

/-!
# Deduction from closed diagrams

A proof uses finitely many assumptions. Put their conjunction beside the
left side of an inclusion and use the existing derivations of NPR. Every
consistent set of sentences extends to one deciding each sentence, without
a countability assumption on the signature.
-/

namespace DisCoLean.Peirce.Beta.Sentences

open Diagram

variable {S : Signature} {n m : ℕ} {T : Set (Diagram S 0 0)}

/-- NPR derives the inclusion with finitely many closed assumptions from `T`
beside its left side. -/
def Under (T : Set (Diagram S 0 0)) (d e : Diagram S n m) : Prop :=
  ∃ l : List (Diagram S 0 0), {p | p ∈ l} ⊆ T ∧ d ⊗ l.foldr conj (unit .white) ≲ e

theorem eval_beside (M : Model S) (d : Diagram S n m) (p : Diagram S 0 0)
    (xs ys : List M.X) (hx : xs.length = n) (hy : ys.length = m) :
    M.eval (d ⊗ p) xs ys ↔ M.eval d xs ys ∧ M.eval p [] [] := by
  simpa using M.eval_tensor_append d p xs [] ys [] hx hy

theorem eval_assumptions (M : Model S) (l : List (Diagram S 0 0)) :
    M.eval (l.foldr conj (unit .white)) [] [] ↔ ∀ p ∈ l, M.eval p [] [] := by
  induction l with
  | nil => simp [Model.eval, Colour.paint]
  | cons p l ih =>
    rw [List.foldr_cons, M.eval_conj p _ [] [] rfl rfl, ih]
    simp

theorem under_iff (d e : Diagram S n m) : Under T d e ↔
    ∃ l : List (Diagram S 0 0), {p | p ∈ l} ⊆ T ∧ ∀ M : Model S,
      (∀ p ∈ l, M.eval p [] []) → ∀ xs ys, xs.length = n → ys.length = m →
        M.eval d xs ys → M.eval e xs ys := by
  refine exists_congr fun l => and_congr_right fun _ => ⟨?_, ?_⟩
  · intro h M hl xs ys hx hy hd
    apply soundness h M xs ys hx hy
    rw [eval_beside M _ _ _ _ hx hy, eval_assumptions]
    exact ⟨hd, hl⟩
  · intro h
    apply complete
    intro M xs ys hx hy hd
    rw [eval_beside M _ _ _ _ hx hy, eval_assumptions] at hd
    exact h M hd.2 xs ys hx hy hd.1

theorem deduction (p : Diagram S 0 0) (d e : Diagram S n m) :
    Under (insert p T) d e ↔ Under T (d ⊗ p) e := by
  classical
  rw [under_iff, under_iff]
  constructor
  · rintro ⟨l, hl, h⟩
    refine ⟨l.filter (· ≠ p), ?_, ?_⟩
    · intro q hq
      obtain ⟨hq, hn⟩ := List.mem_filter.mp hq
      exact (Set.mem_insert_iff.mp (hl hq)).resolve_left (of_decide_eq_true hn)
    · intro M hm xs ys hx hy hd
      rw [eval_beside M _ _ _ _ hx hy] at hd
      refine h M (fun q hq => ?_) xs ys hx hy hd.1
      by_cases he : q = p
      · subst q; exact hd.2
      · exact hm q (by simp [hq, he])
  · rintro ⟨l, hl, h⟩
    refine ⟨p :: l, ?_, ?_⟩
    · intro q hq
      rcases List.mem_cons.mp hq with rfl | hq
      · exact Set.mem_insert _ _
      · exact Set.mem_insert_of_mem _ (hl hq)
    · intro M hm xs ys hx hy hd
      apply h M (fun q hq => hm q (List.mem_cons_of_mem _ hq)) xs ys hx hy
      exact (eval_beside M _ _ _ _ hx hy).2 ⟨hd, hm p (by simp)⟩

/-- Under the assumptions in `T`, truth entails falsity. -/
def Contradictory (T : Set (Diagram S 0 0)) := Under T (unit .white) (unit .black)

theorem refutation (p : Diagram S 0 0) :
    Contradictory (insert p T) ↔ Under T (unit .white) p.neg := by
  rw [Contradictory, deduction, under_iff, under_iff]
  refine exists_congr fun l => and_congr_right fun _ => ?_
  simp [List.length_eq_zero_iff, Model.eval_neg, Model.eval, Colour.paint]

theorem extension (h : ¬ Contradictory T) :
    ∃ U, T ⊆ U ∧ ¬ Contradictory U ∧ ∀ p, Under U (unit .white) p ∨ Under U (unit .white) p.neg := by
  obtain ⟨U, hu, hmax⟩ := zorn_subset_nonempty {U | ¬ Contradictory U} (by
    intro C hc chain ne
    refine ⟨⋃₀ C, ?_, fun _ ht => Set.subset_sUnion_of_mem ht⟩
    rintro ⟨l, hl, hd⟩
    obtain ⟨V, hv, sub⟩ := chain.directedOn.exists_mem_subset_of_finite_of_subset_sUnion ne
      (List.finite_toSet l) hl
    exact hc hv ⟨l, sub, hd⟩) T h
  refine ⟨U, hu, hmax.prop, fun p => ?_⟩
  by_cases hp : Contradictory (insert p U)
  · exact Or.inr ((refutation p).1 hp)
  · have hm : p ∈ U := hmax.le_of_ge hp (Set.subset_insert p U) (Set.mem_insert p U)
    left
    rw [under_iff]
    refine ⟨[p], ?_, fun M hl xs ys hx hy _ => ?_⟩
    · simpa using hm
    · rw [List.length_eq_zero_iff.mp hx, List.length_eq_zero_iff.mp hy]
      exact hl p (by simp)

end DisCoLean.Peirce.Beta.Sentences
