import DisCoLean.Peirce.Beta.Completeness
import DisCoLean.Peirce.Gamma.Laws

/-!
# Telling, as the guards answer

`gamma.Tell` of rel-int/discopy-next#1134 is no modality: from a speaker, a
hearer and the inputs of a diagram `a`, `tell T a` holds exactly when the
speaker is truthful and `a` holds or the speaker lies and `a` does not,
`(T(s) ∧ a) ∨ (¬T(s) ∧ ¬a)`, the box `T` of one agent saying who is truthful.
It is a diagram of the calculus, built from `veracity`, the box of the
speaker, and `content`, the diagram with its two agents discarded, by
conjunctions and cuts, and it reads at a world as the equivalence of the
two, `Kripke.eval_tell`.

Its three laws are therefore derived, in every frame, by the completeness of
NPR on the diagrams with a bubble for a box: a truthful speaker's telling is
what it tells, `tell_truth`, a liar's is the complement, `tell_lie`, and
telling commutes with the cut, `tell_negation`, which no box modality does.

A telling as an event, `gamma.EventModel`, is a bubble of a relation of two
agents, as a request is, and its law `trusted_telling` is the law
`trusted_request` of that relation.
-/

namespace DisCoLean.Peirce.Gamma

open Beta (Colour)
open Beta.Diagram (discards starts)

variable {S : Signature}

namespace Diagram

/-- The full relation from `n` wires to `m`, `Diagram.blank` in the Python. -/
abbrev full (n m : ℕ) : Diagram S n m := unflat (discards .white n ⨾ starts .white m)

/-- Whether the speaker of a telling is truthful, its hearer discarded,
`gamma.veracity`: the box `T` of one agent beside the full relation. -/
def veracity (T : S.Box) (hd : S.dom T = 1) (hc : S.cod T = 0) (n m : ℕ) :
    Diagram S (2 + n) m :=
  (Diagram.tensor .white (.tensor .white (.gen .white (.box T)) (.gen .white .discard))
    (full n m)).cast (by omega) (by omega)

/-- What is told, its speaker and hearer discarded, `gamma.content`. -/
def content {n m} (a : Diagram S n m) : Diagram S (2 + n) m :=
  (Diagram.tensor .white (top 2) a).cast rfl (Nat.zero_add m)

/-- A telling, `gamma.Tell`: the speaker is truthful and `a` holds, or the
speaker lies and `a` does not. -/
def tell (T : S.Box) (hd : S.dom T = 1) (hc : S.cod T = 0) {n m} (a : Diagram S n m) :
    Diagram S (2 + n) m :=
  (conj (conj (veracity T hd hc n m) (content a)).neg
    (conj (veracity T hd hc n m).neg (content a).neg).neg).neg

end Diagram

/-! ## The readings -/

/-- A predicate of one wire beside a discard and the full relation reads as
the predicate of the first wire. -/
theorem Beta.Model.eval_veracity {S : Beta.Signature} (M : Beta.Model S) {d c n m k l : ℕ}
    (p : Beta.Diagram S d c) (hd : d = 1) (hc : c = 0) (h1 : d + 1 + n = k)
    (h2 : c + 0 + m = l) (xs ys : List M.X) (hx : xs.length = 2 + n) (hy : ys.length = m) :
    M.eval (((p ⊗ Beta.Diagram.discard .white) ⊗ (discards .white n ⨾ starts .white m)).cast
        h1 h2) xs ys ↔ M.eval p (xs.take 1) [] := by
  subst hd hc
  rw [Beta.Model.eval_cast]
  rcases xs with _ | ⟨x, _ | ⟨y, xs⟩⟩
  · simp at hx; omega
  · simp at hx; omega
  · have hx' : xs.length = n := by simp at hx; omega
    simp [Beta.Model.eval, Beta.Colour.paint, (Beta.Model.isFun_discards (M := M) n).2,
      Beta.Model.eval_starts, hx', hy]

variable (M : Beta.Model S.flat)

theorem eval_flat_veracity (T : S.Box) (hd : S.dom T = 1) (hc : S.cod T = 0) (n m : ℕ)
    (xs ys : List M.X) (hx : xs.length = 2 + n) (hy : ys.length = m) :
    M.eval (Diagram.veracity T hd hc n m).flat xs ys ↔ M.R (.inl T) (xs.take 1) [] := by
  rw [Diagram.veracity, Diagram.flat_cast]
  simp only [Diagram.flat, Gen.flat, Diagram.flat_unflat]
  exact Beta.Model.eval_veracity M (Beta.Diagram.box (S := S.flat) .white (.inl T)) hd hc _ _
    xs ys hx hy

theorem eval_flat_content {n m} (a : Diagram S n m) (xs ys : List M.X)
    (hx : xs.length = 2 + n) :
    M.eval (Diagram.content a).flat xs ys ↔ M.eval a.flat (xs.drop 2) ys := by
  rw [Diagram.content, Diagram.flat_cast, Beta.Model.eval_cast]
  show M.eval (discards .white 2) (xs.take 2) (ys.take 0) ∧ M.eval a.flat (xs.drop 2) (ys.drop 0)
    ↔ _
  rw [(Beta.Model.isFun_discards (M := M) 2).2]
  simp
  omega

/-- A telling reads as its two disjuncts. -/
theorem eval_flat_tell_iff (T : S.Box) (hd : S.dom T = 1) (hc : S.cod T = 0) {n m}
    (a : Diagram S n m) (xs ys : List M.X) (hx : xs.length = 2 + n) (hy : ys.length = m) :
    M.eval (Diagram.tell T hd hc a).flat xs ys
      ↔ (M.eval (Diagram.veracity T hd hc n m).flat xs ys
          ↔ M.eval (Diagram.content a).flat xs ys) := by
  simp only [Diagram.tell, Diagram.conj, Diagram.flat_neg, Diagram.flat_unflat,
    Beta.Model.eval_neg, Beta.Model.eval_conj (M := M) _ _ xs ys hx hy]
  tauto

namespace Kripke

variable {K : Kripke S}

/-- **A telling at a world**: the speaker is truthful exactly when what it
tells holds. -/
theorem eval_tell (T : S.Box) (hd : S.dom T = 1) (hc : S.cod T = 0) {n m} (a : Diagram S n m)
    (w : K.W) (xs ys : List K.D) (hx : xs.length = 2 + n) (hy : ys.length = m) :
    K.eval (.tell T hd hc a) w xs ys
      ↔ (K.I w T (xs.take 1) [] ↔ K.eval a w (xs.drop 2) ys) := by
  rw [← eval_flat, eval_flat_tell_iff (K.flat w) T hd hc a xs ys hx hy,
    eval_flat_veracity (K.flat w) T hd hc n m xs ys hx hy,
    eval_flat_content (K.flat w) a xs ys hx]
  exact iff_congr Iff.rfl (eval_flat a w _ _)

end Kripke

/-! ## The laws -/

variable (F : Frame S) (T : S.Box) (hd : S.dom T = 1) (hc : S.cod T = 0) {n m : ℕ}
  (a : Diagram S n m)

open Diagram in
/-- `tell_truth`: a truthful speaker's telling is what it tells, no cut. -/
theorem tell_truth :
    (conj (veracity T hd hc n m) (tell T hd hc a)
        ≲[F] conj (veracity T hd hc n m) (content a))
      ∧ (conj (veracity T hd hc n m) (content a)
        ≲[F] conj (veracity T hd hc n m) (tell T hd hc a)) := by
  constructor <;> refine .npr (Beta.complete _ _ fun M xs ys hx hy => ?_) <;>
    simp only [Diagram.conj, Diagram.flat_unflat, Beta.Model.eval_conj (M := M) _ _ xs ys hx hy,
      eval_flat_tell_iff M T hd hc a xs ys hx hy] <;> tauto

open Diagram in
/-- `tell_lie`: a liar's telling is the complement of what it tells, a
cut. -/
theorem tell_lie :
    (conj (veracity T hd hc n m).neg (tell T hd hc a)
        ≲[F] conj (veracity T hd hc n m).neg (content a).neg)
      ∧ (conj (veracity T hd hc n m).neg (content a).neg
        ≲[F] conj (veracity T hd hc n m).neg (tell T hd hc a)) := by
  constructor <;> refine .npr (Beta.complete _ _ fun M xs ys hx hy => ?_) <;>
    simp only [Diagram.conj, Diagram.flat_unflat, Diagram.flat_neg, Beta.Model.eval_neg,
      Beta.Model.eval_conj (M := M) _ _ xs ys hx hy,
      eval_flat_tell_iff M T hd hc a xs ys hx hy] <;> tauto

open Diagram in
/-- `tell_negation`: telling commutes with the cut, which no box modality
does. -/
theorem tell_negation :
    (tell T hd hc a.neg ≲[F] (tell T hd hc a).neg)
      ∧ ((tell T hd hc a).neg ≲[F] tell T hd hc a.neg) := by
  constructor <;> refine .npr (Beta.complete _ _ fun M xs ys hx hy => ?_) <;>
    simp only [Diagram.flat_neg, Beta.Model.eval_neg,
      eval_flat_tell_iff M T hd hc _ xs ys hx hy, eval_flat_content M _ xs ys hx] <;> tauto

end DisCoLean.Peirce.Gamma
