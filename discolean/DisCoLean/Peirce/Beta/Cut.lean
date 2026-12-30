import DisCoLean.Peirce.Beta.Converse

/-!
# The cut case of the converse law

`converse_of_neg` leaves one case of the converse law open: a cut keeps it.
This file proves that case from two laws of equality, each stated with maps
and with the false predicate `(discards .white K).neg`.

* `Irreflexive S`: a predicate under which a map is in its own cut is false.
* `Decided S`: a relation that a map never meets is in the cut of the map.

A map moves from one side of a cut to the other by residuation,
`IsMap.le_comp_neg_iff`: `a` is in `k ⨾ d.neg` exactly when `a ⨾ d.op` is in
the cut of `k`. So the law of `d.neg` under a predicate `p` says that
`(guard p ⨾ l) ⨾ d.op` is in the cut of `k` exactly when `(guard p ⨾ k) ⨾ d`
is in the cut of `l`, and one half is the other for `d.op`. For that half,
`Converse.neg_le`, take the equality `q` of `(guard p ⨾ k) ⨾ d` and `l`: by
the law of `d`, `k` is in `l ⨾ d.op` under `q`, so in its own cut, and `q` is
false.

In a model the two laws say that no tuple differs from itself and that two
tuples are equal or differ: they are the two inequalities (6.2), in the proof
of Proposition 6.8 of Bonchi, Di Giorgio, Haydon and Sobociński
(arXiv:2505.05306).
-/

namespace DisCoLean.Peirce.Beta

open Diagram

variable {S : Signature}

/-- A map moves from before a cut to the other side as its own cut, the
diagram going the other way round as its mirror image. -/
theorem IsMap.le_comp_neg_iff {K n m} {k : Diagram S K n} (hk : IsMap k) {a : Diagram S K m}
    {d : Diagram S n m} : a ≲ k ⨾ d.neg ↔ a ⨾ d.op ≲ k.neg := by
  have h1 : a ≲ k ⨾ d.neg ↔ a ≲ (k ⨾ d).neg :=
    ⟨fun h => h.trans (hk.comp_neg d).2, fun h => h.trans (hk.comp_neg d).1⟩
  have h2 : a ⨾ (d.op ⨾ k.op) ≲ Diagram.ids .black K ↔ a ≲ (k ⨾ d).neg := by
    simpa [Diagram.op] using comp_le_ids_black (a := a) (b := d.op ⨾ k.op)
  have h3 : (a ⨾ d.op) ⨾ k.op ≲ Diagram.ids .black K ↔ a ⨾ d.op ≲ k.neg := by
    simpa using comp_le_ids_black (a := a ⨾ d.op) (b := k.op)
  exact h1.trans <| h2.symm.trans <| Iff.trans
    ⟨fun h => (Derives.equation (.comp_assoc ..)).trans h,
      fun h => (Derives.equation_symm (.comp_assoc ..)).trans h⟩ h3

/-- Equality is irreflexive under a cut: a predicate under which a map is in
its own cut is false. -/
def Irreflexive (S : Signature) : Prop :=
  ∀ {K m : ℕ} (q : Diagram S K 0) {k : Diagram S K m}, IsMap k →
    guard q ⨾ k ≲ k.neg → q ≲ (discards .white K).neg

/-- Equality is decided: a relation whose equality with a map is false is in
the cut of the map. -/
def Decided (S : Signature) : Prop :=
  ∀ {K m : ℕ} (r : Diagram S K m) {l : Diagram S K m}, IsMap l →
    pair r l ⨾ cups .white m ≲ (discards .white K).neg → r ≲ l.neg

/-- One half of the converse law of a cut, from the law of what is cut. -/
theorem Converse.neg_le (hi : Irreflexive S) (hd : Decided S) {n m} {d : Diagram S n m}
    (h : Converse d) {K : ℕ} (p : Diagram S K 0) {k : Diagram S K n} {l : Diagram S K m}
    (hk : IsMap k) (hl : IsMap l) (hp : guard p ⨾ l ≲ k ⨾ d.neg) :
    guard p ⨾ k ≲ l ⨾ d.neg.op := by
  have H : (guard p ⨾ l) ⨾ d.op ≲ k.neg := hk.le_comp_neg_iff.1 hp
  have goal : guard p ⨾ k ≲ l ⨾ d.op.neg ↔ (guard p ⨾ k) ⨾ d ≲ l.neg := by
    simpa using hl.le_comp_neg_iff (a := guard p ⨾ k) (d := d.op)
  rw [neg_op]
  refine goal.2 (hd _ hl (hi _ hk ?_))
  generalize hq : pair ((guard p ⨾ k) ⨾ d) l ⨾ cups .white m = q
  have h1 : guard q ⨾ l ≲ (guard p ⨾ k) ⨾ d := hq ▸ guard_pair_cups_comp_le _ hl
  have h2 : guard q ⨾ l ≲ k ⨾ d :=
    h1.trans (.comp_left .white ((Derives.comp_left .white (guard_le_ids p) k).trans
      (.equation (.id_left k))) d)
  have h3 : guard q ⨾ k ≲ l ⨾ d.op := (h.iff q hk hl).1 h2
  have h4 : q ≲ p :=
    calc q ≲ (guard q ⨾ l).dom := (hl.dom_guard_comp q).2
      _ ≲ ((guard p ⨾ k) ⨾ d).dom := Derives.dom h1
      _ ≲ guard p ⨾ ((k ⨾ d) ⨾ discards .white m) :=
        (Derives.comp_left .white (.equation (.comp_assoc ..)) _).trans
          (.equation (.comp_assoc ..))
      _ ≲ (guard p).dom := .comp_right .white _ (.inequation (.discarding _))
      _ ≲ p := (dom_guard p).1
  calc guard q ⨾ k ≲ (guard q ⨾ guard q) ⨾ k := .comp_left .white (guard_idem q).2 k
    _ ≲ guard q ⨾ (guard q ⨾ k) := .equation (.comp_assoc ..)
    _ ≲ guard p ⨾ (l ⨾ d.op) := .comp .white (Derives.guard h4) h3
    _ ≲ (guard p ⨾ l) ⨾ d.op := .equation_symm (.comp_assoc ..)
    _ ≲ k.neg := H

/-- A cut keeps the converse law, once equality is irreflexive and decided. -/
theorem Converse.neg (hi : Irreflexive S) (hd : Decided S) {n m} {d : Diagram S n m}
    (h : Converse d) : Converse d.neg :=
  ⟨fun p _ _ hk hl => ⟨h.neg_le hi hd p hk hl, fun hp => by
    simpa using h.op.neg_le hi hd p hl hk (by simpa using hp)⟩⟩

/-- Every diagram has the converse law, once equality is irreflexive and
decided. -/
theorem converse_of_equality (hi : Irreflexive S) (hd : Decided S) {n m : ℕ}
    (d : Diagram S n m) : Converse d :=
  converse_of_neg (fun _ h => h.neg hi hd) d

end DisCoLean.Peirce.Beta
