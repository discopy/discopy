import DisCoLean.Peirce.Beta.Inequality

/-!
# The cut is the complement

By `le_neg_iff`, `a ≲ b.neg` holds exactly when `pair a b ⨾ cups .white m`
is below `(discards .white n).neg`. This follows from `pair_ids_cups_le_iff`
by sliding the second relation around the cup, `slides_law`.

So the predicates of a context are a Boolean algebra, Proposition 6.8 of
Bonchi, Di Giorgio, Haydon and Sobociński (arXiv:2505.05306): the conjunction
is the meet (`le_conj`, `conj_le_left`, `conj_le_right`), and the cut the
complement, `conj_le_false_iff`: `p` and `q` are disjoint exactly when `p` is
in the cut of `q`. Non-contradiction, `conj_neg_le_false`, is the case of `p`
and its cut.

A map `l` is in the cut of a relation `a` exactly when it is not in `a`,
`pair_neg_cups`: the predicate that `l` is in `a.neg` is the cut of the
predicate that `l` is in `a`. This is what makes a cut read as a negation in
the model of a complete theory.

A map before a predicate is a substitution, and it keeps the conjunction,
`IsMap.comp_conj`, and the false predicate, `IsMap.comp_false`, as it keeps
the cut, `IsMap.comp_neg`.
-/

namespace DisCoLean.Peirce.Beta

open Diagram

variable {S : Signature}

/-! ## Disjoint relations -/

/-- The equality of two relations is the domain of their conjunction. -/
theorem pair_cups_eqv_dom_conj {n m} (a b : Diagram S n m) :
    pair a b ⨾ cups .white m ≋ (conj a b).dom :=
  (Eqv.of_equation (.comp_assoc ..)).symm

/-- A relation is in the cut of another exactly when their equality is
false. -/
theorem le_neg_iff {n m} {a b : Diagram S n m} :
    a ≲ b.neg ↔ pair a b ⨾ cups .white m ≲ (discards .white n).neg := by
  have hs : (b.op ⊗ ids .white n) ⨾ cups .white n ≋ (ids .white m ⊗ b) ⨾ cups .white m := by
    simpa [Slides] using slides_law b.op
  have he : pair (a ⨾ b.op) (ids .white n) ⨾ cups .white n ≋ pair a b ⨾ cups .white m :=
    (pair_comp_cups a (ids .white n) b.op).trans <| (Eqv.comp .white (.refl _) hs).trans <|
      (pair_comp_cups' a (ids .white n) b).symm.trans
        (Eqv.comp .white (Eqv.pair (.refl a) (Eqv.of_equation (.id_left b))) (.refl _))
  have h1 : a ⨾ b.op ≲ ids .black n ↔ a ≲ b.neg := by
    simpa using comp_le_ids_black (a := a) (b := b.op)
  exact h1.symm.trans <| pair_ids_cups_le_iff.symm.trans
    ⟨fun h => he.2.trans h, fun h => he.1.trans h⟩

/-! ## The Boolean algebra of predicates -/

/-- Two predicates are disjoint exactly when one is in the cut of the other:
the cut is the complement. -/
theorem conj_le_false_iff {n} {p q : Diagram S n 0} :
    conj p q ≲ (discards .white n).neg ↔ p ≲ q.neg := by
  have he : pair p q ⨾ cups .white 0 ≋ conj p q :=
    (pair_cups_eqv_dom_conj p q).trans (Eqv.of_equation (.id_right _))
  exact Iff.trans ⟨fun h => he.1.trans h, fun h => he.2.trans h⟩ le_neg_iff.symm

/-- Non-contradiction: a predicate and its cut are disjoint. -/
theorem conj_neg_le_false {n} (p : Diagram S n 0) :
    conj p p.neg ≲ (discards .white n).neg :=
  conj_le_false_iff.2 (by rw [neg_neg]; exact .refl p)

/-- A predicate in another and in its cut is false. -/
theorem le_false_of_le_neg {n} {s p : Diagram S n 0} (h : s ≲ p) (h' : s ≲ p.neg) :
    s ≲ (discards .white n).neg :=
  (le_conj h h').trans (conj_neg_le_false p)

/-- The false predicate is in every predicate. -/
theorem false_le {n} (p : Diagram S n 0) : (discards .white n).neg ≲ p := by
  simpa using (le_discards p.neg).negate

/-! ## A map in a cut -/

/-- A map is in the cut of a relation exactly when it is not in the
relation. -/
theorem pair_neg_cups {N m} (a : Diagram S N m) {l : Diagram S N m} (hl : IsMap l) :
    pair a.neg l ⨾ cups .white m ≋ (pair a l ⨾ cups .white m).neg := by
  constructor
  · refine conj_le_false_iff.1 ?_
    set q := conj (pair a.neg l ⨾ cups .white m) (pair a l ⨾ cups .white m)
    have h1 : guard q ⨾ l ≲ a.neg := (le_pair_cups_iff hl).1 (conj_le_left _ _)
    have h2 : guard q ⨾ l ≲ a := (le_pair_cups_iff hl).1 (conj_le_right _ _)
    calc q ≲ (guard q ⨾ l).dom := (hl.dom_guard_comp q).2
      _ ≲ pair (guard q ⨾ l) (guard q ⨾ l) ⨾ cups .white m := dom_le_pair_cups _
      _ ≲ pair (guard q ⨾ l) a ⨾ cups .white m :=
          .comp_left .white (Derives.pair (.refl _) h2) _
      _ ≲ (discards .white N).neg := le_neg_iff.1 h1
  · refine (le_pair_cups_iff hl).2 (le_neg_iff.2 ?_)
    set u := (pair a l ⨾ cups .white m).neg
    have h1 : pair (guard u ⨾ l) a ⨾ cups .white m ≲ pair a l ⨾ cups .white m :=
      (Derives.comp_left .white (Derives.pair
        ((Derives.comp_left .white (guard_le_ids u) l).trans (.equation (.id_left l)))
        (.refl a)) _).trans (pair_cups_comm l a)
    have h2 : pair (guard u ⨾ l) a ⨾ cups .white m ≲ u :=
      (pair_cups_eqv_dom_conj _ _).1.trans <|
        (Derives.dom (conj_le_left _ _)).trans (hl.dom_guard_comp u).1
    exact le_false_of_le_neg h1 h2

/-! ## Substitution -/

/-- A map before a conjunction of predicates is the conjunction of the two
after the map. -/
theorem IsMap.comp_conj {k n} {f : Diagram S k n} (hf : IsMap f) (p q : Diagram S n 0) :
    f ⨾ conj p q ≋ conj (f ⨾ p) (f ⨾ q) :=
  (Eqv.comp .white (.refl f) (conj_predicates p q)).trans <|
    (Eqv.of_equation (.comp_assoc ..)).symm.trans <|
      (Eqv.comp .white hf.comp_copies (.refl _)).trans <|
        (Eqv.of_equation (.comp_assoc ..)).trans <|
          (Eqv.comp .white (.refl _) (Eqv.of_equation (.interchange ..))).trans
            (conj_predicates _ _).symm

/-- A map before the false predicate is the false predicate. -/
theorem IsMap.comp_false {k n} {f : Diagram S k n} (hf : IsMap f) :
    f ⨾ (Diagram.discards .white n).neg ≋ (Diagram.discards .white k).neg :=
  (hf.comp_neg _).symm.trans hf.comp_discards.neg

end DisCoLean.Peirce.Beta
