import DisCoLean.Peirce.Beta.TermModel
import DisCoLean.Peirce.Beta.Chain
import DisCoLean.Peirce.Beta.Restriction

/-!
# Completeness

Every semantic inclusion of diagrams is derivable, `complete`: Gödel's
completeness theorem for NPR, section 8 of Bonchi, Di Giorgio, Haydon and
Sobociński (arXiv:2505.05306), first for a countable signature,
`complete_of_countable`.

If `d` does not derive `e`, the predicate of the tuples that `d` relates and
`e` does not is consistent, `le_neg_iff`, so it holds of a tuple of variables
of a Henkin theory, `exists_henkin`. The theory gives the tuple witnesses,
and its model, by the truth lemma `Henkin.eval_iff`, relates the two tuples
by `d` and not by `e`.

For any signature, two diagrams are diagrams of their own boxes, of which
there are finitely many: what these boxes derive all the boxes do, and a
model of these boxes is a model of all of them, `Restriction.lean`.
-/

namespace DisCoLean.Peirce.Beta

open Diagram

variable {S : Signature}

/-- **Completeness** for a countable signature: every semantic inclusion of
diagrams is derivable. -/
theorem complete_of_countable [Countable S.Box] {n m} (d e : Diagram S n m) (h : d ≦ e) :
    d ≲ e := by
  by_contra hde
  have hc : Consistent (pair d e.neg ⨾ cups .white m) := fun hf =>
    hde (by simpa using le_neg_iff.2 hf)
  obtain ⟨T, x, hx⟩ := exists_henkin hc
  obtain ⟨y, hy⟩ := T.mem_ex x _
    (T.mem_mono hx ((pair_cups_eqv_dom_conj d e.neg).1.trans (exists_graph_eqv_dom _).2))
  have h2 : T.model.eval (conj d e.neg) (T.cls x) (T.cls y) := (T.eval_iff _ x y).2 hy
  have hd := soundness (conj_le_left d e.neg) T.model _ _ (T.cls_length x) (T.cls_length y) h2
  have hn := soundness (conj_le_right d e.neg) T.model _ _ (T.cls_length x) (T.cls_length y) h2
  exact (Model.eval_neg e _ _).1 hn (h T.model _ _ (T.cls_length x) (T.cls_length y) hd)

/-- Completeness for diagrams of countably many of the boxes. -/
theorem complete_of_sub (P : S.Box → Prop) [Countable {R // P R}] {n m}
    (d e : Diagram (S.sub P) n m) (h : d.incl ≦ e.incl) : d.incl ≲ e.incl :=
  Derives.incl <| complete_of_countable d e fun M xs ys hx hy hd =>
    (M.eval_incl e xs ys).1 (h M.extend xs ys hx hy ((M.eval_incl d xs ys).2 hd))

/-- **Completeness**: every semantic inclusion of diagrams is derivable. -/
theorem complete {n m} (d e : Diagram S n m) (h : d ≦ e) : d ≲ e := by
  obtain ⟨d', hd⟩ := exists_incl (P := fun R => R ∈ d.boxes ++ e.boxes) d
    fun R hR => List.mem_append_left _ hR
  obtain ⟨e', he⟩ := exists_incl (P := fun R => R ∈ d.boxes ++ e.boxes) e
    fun R hR => List.mem_append_right _ hR
  have : Countable {R // R ∈ d.boxes ++ e.boxes} :=
    (List.finite_toSet (d.boxes ++ e.boxes)).countable.to_subtype
  have key := complete_of_sub _ d' e' (by rw [hd, he]; exact h)
  rwa [hd, he] at key

end DisCoLean.Peirce.Beta
