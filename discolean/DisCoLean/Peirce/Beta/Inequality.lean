import DisCoLean.Peirce.Beta.Cut

/-!
# The black identity is the cut of equality

`Cut.lean` proves the converse law of every diagram from two laws of
equality, `Irreflexive S` and `Decided S`. This file proves both from one law
of the wires, `Equation.linear_frobenius_white_black` on `n` wires, so that
every diagram has the converse law, `converse_law`.

The two laws are the two halves of one, `pair_ids_cups_le_iff`: a relation of
`n` wires never relates a tuple to itself exactly when it is in the black
identity. The black identity is a black copy then a white merge,
`black_copies_merges`, Lemma D.2.(2) of Bonchi, Di Giorgio, Haydon and
Sobociński (arXiv:2505.05306), and each half is one inclusion of the linear
Frobenius law, which exchanges a black merge after a white copy for a black
copy before a white merge.

* `decided_ids`, from the black merge to the black copy: two tuples that the
  black merge relates to the first of them are different,
  `conj_fst_black_merges_le`.
* `irreflexive_ids`, from the black copy to the black merge, once a leg of the
  copy is weakened: a black copy holds the pair of a relation in the black identity
  and of any other, the full one here, since their conjunction is in the first.
  The weakening is the step (η!°) of the proof of Lemma E.10 of the conference
  version (arXiv:2401.07055), which proves the same law at the black identity,
  the second inclusion of (6.2) of the long version.

`decided` and `irreflexive` follow, a map moving to the other side by
residuation.
-/

namespace DisCoLean.Peirce.Beta

open Diagram

variable {S : Signature}

/-! ## Linear adjoints of the wires -/

theorem copies_op_neg (c : Colour) (n : ℕ) :
    ((copies c n : Diagram S n (n + n)).op).neg = merges c.swap n := by
  rw [← neg_op, copies_neg]; rfl

theorem merges_op_neg (c : Colour) (n : ℕ) :
    ((merges c n : Diagram S (n + n) n).op).neg = copies c.swap n := by
  simp [merges]

theorem discards_op_neg (c : Colour) (n : ℕ) :
    ((discards c n : Diagram S n 0).op).neg = starts c.swap n := by
  rw [← neg_op, discards_neg]; rfl

theorem starts_op_neg (c : Colour) (n : ℕ) :
    ((starts c n : Diagram S 0 n).op).neg = discards c.swap n := by
  simp [starts]

/-- The interchange law of the black composition and the black tensor. -/
theorem black_interchange {n m k n' m' k'} (a : Diagram S n m) (b : Diagram S n' m')
    (c : Diagram S m k) (d : Diagram S m' k') : (a ⅋ b) ⨟ (c ⅋ d) ≋ (a ⨟ c) ⅋ (b ⨟ d) := by
  simpa [Diagram.neg, Colour.swap] using
    (Eqv.of_equation (.interchange a.neg b.neg c.neg d.neg)).neg

/-! ## The black identity -/

/-- Copying `n` wires then merging the copies is the identity:
`eye_popping` on `n` wires. -/
theorem copies_merges (n : ℕ) :
    copies .white n ⨾ merges .white n ≋ (ids .white n : Diagram S n n) :=
  ⟨(Derives.comp_right .white _ (merges_le_fst n)).trans (copies_discards n).1,
    (IsMap.copies n).total⟩

/-- The black identity is a black copy then a white merge, Lemma D.2.(2). -/
theorem black_copies_merges (n : ℕ) :
    copies .black n ⨾ merges .white n ≋ (ids .black n : Diagram S n n) := by
  have h := ((IsMap.copies (S := S) n).comp_op_neg (copies .white n)).symm.trans
    (copies_merges n).neg
  simpa [Colour.swap, merges] using h

/-! ## Equality is decided -/

/-- One side of the linear Frobenius law is a pair: the first of two tuples,
beside their black merge. -/
theorem pair_fst_black_merges (n : ℕ) :
    pair (fst n n) (merges .black n)
      ≋ ((copies .white n ⊗ ids .white n) ⨾
        (ids .white n ⊗ merges .black n).cast (Nat.add_assoc n n n).symm rfl
          : Diagram S (n + n) (n + n)) := by
  have h1 : (fst n n ⊗ merges .black n : Diagram S ((n + n) + (n + n)) (n + n))
      ≋ (fst n n ⊗ ids .white (n + n)) ⨾ (ids .white n ⊗ merges .black n) :=
    tensor_eqv_comp _ _
  have h2 := (Eqv.comp .white (.refl (copies .white (n + n))) h1).trans <|
    (Eqv.of_equation (.comp_assoc ..)).symm.trans
      (Eqv.comp .white (copies_fst_ids n n) (.refl _))
  rw [Diagram.cast_comp] at h2
  exact h2

/-- Three tuples merged are the last two merged. -/
theorem merges_merges_le (n : ℕ) :
    (merges .white n ⊗ ids .white n).cast (Nat.add_assoc n n n) rfl ⨾ merges .white n
      ≲ (snd n (n + n) ⨾ merges .white n : Diagram S (n + (n + n)) n) := by
  have hk : IsMap ((copies .white n ⊗ ids .white n).cast rfl (Nat.add_assoc n n n)
      : Diagram S (n + n) (n + (n + n))) := ((IsMap.copies n).tensor (IsMap.ids n)).cast rfl _
  have hg := (IsMap.copies (S := S) n).comp hk
  have e : ((copies .white n ⨾ (copies .white n ⊗ ids .white n).cast rfl
        (Nat.add_assoc n n n)).op : Diagram S (n + (n + n)) n)
      = (merges .white n ⊗ ids .white n).cast (Nat.add_assoc n n n) rfl ⨾ merges .white n := by
    simp [Diagram.op, op_cast, merges]
  rw [← e]
  refine (IsMap.copies n).comp_le_iff.1 (hg.le_comp_iff.1 ?_)
  exact ((Eqv.of_equation (.id_right _)).symm.trans <|
    (Eqv.comp .white (.refl _) (assoc_snd n n).symm).trans
      (Eqv.of_equation (.comp_assoc ..)).symm).1

/-- Two tuples that the black merge relates to the first of them are
different: the linear Frobenius law, one way. -/
theorem conj_fst_black_merges_le (n : ℕ) :
    conj (fst n n) (merges .black n) ≲ (snd n n ⨾ ids .black n : Diagram S (n + n) n) :=
  calc conj (fst n n) (merges .black n)
      ≲ ((copies .white n ⊗ ids .white n) ⨾
          (ids .white n ⊗ merges .black n).cast (Nat.add_assoc n n n).symm rfl)
          ⨾ merges .white n := .comp_left .white (pair_fst_black_merges n).1 _
    _ ≲ ((ids .white n ⊗ copies .black n) ⨾
          (merges .white n ⊗ ids .white n).cast (Nat.add_assoc n n n) rfl)
          ⨾ merges .white n :=
        .comp_left .white (.equation (.linear_frobenius_white_black n)) _
    _ ≲ (ids .white n ⊗ copies .black n) ⨾
          ((merges .white n ⊗ ids .white n).cast (Nat.add_assoc n n n) rfl ⨾ merges .white n) :=
        .equation (.comp_assoc ..)
    _ ≲ (ids .white n ⊗ copies .black n) ⨾ (snd n (n + n) ⨾ merges .white n) :=
        .comp_right .white _ (merges_merges_le n)
    _ ≲ ((ids .white n ⊗ copies .black n) ⨾ snd n (n + n)) ⨾ merges .white n :=
        .equation_symm (.comp_assoc ..)
    _ ≲ (snd n n ⨾ copies .black n) ⨾ merges .white n :=
        .comp_left .white (tensor_snd_le _ _) _
    _ ≲ snd n n ⨾ (copies .black n ⨾ merges .white n) := .equation (.comp_assoc ..)
    _ ≲ snd n n ⨾ ids .black n := .comp_right .white _ (black_copies_merges n).1

/-- A relation of `n` wires that never relates a tuple to itself is in the
black identity. -/
theorem decided_ids {n} {W : Diagram S n n}
    (h : pair W (ids .white n) ⨾ cups .white n ≲ (discards .white n).neg) :
    W ≲ ids .black n := by
  have h1 : copies .white n ⨾ ((ids .white n ⊗ W) ⨾ cups .white n)
      ≲ (discards .white n).neg :=
    (Derives.equation_symm (.comp_assoc ..)).trans ((pair_cups_comm _ _).trans h)
  have h2 : (((ids .white n ⊗ W) ⨾ merges .white n) ⨾ discards .white n) ⨾ starts .white n
      ≲ merges .black n := by
    refine right_residual.2 ?_
    rw [starts_op_neg]
    have := left_residual.1 h1
    rw [copies_op_neg, discards_neg] at this
    exact (Derives.equation (.comp_assoc ..)).trans this
  have h3 : (ids .white n ⊗ W) ⨾ merges .white n ≲ merges .black n :=
    calc (ids .white n ⊗ W) ⨾ merges .white n
        ≲ ((ids .white n ⊗ W) ⨾ merges .white n) ⨾ ids .white n := .equation_symm (.id_right _)
      _ ≲ ((ids .white n ⊗ W) ⨾ merges .white n) ⨾ (discards .white n ⨾ starts .white n) :=
          .comp_right .white _ (IsMap.discards n).total
      _ ≲ (((ids .white n ⊗ W) ⨾ merges .white n) ⨾ discards .white n) ⨾ starts .white n :=
          .equation_symm (.comp_assoc ..)
      _ ≲ merges .black n := h2
  have h4 : (ids .white n ⊗ W) ⨾ merges .white n ≲ fst n n :=
    (Derives.comp_right .white _ (merges_le_fst n)).trans <|
      (tensor_fst_le _ _).trans (.equation (.id_right _))
  have h5 := (le_conj h4 h3).trans (conj_fst_black_merges_le n)
  calc W ≲ conj W W := le_conj (.refl W) (.refl W)
    _ ≲ (pair W (ids .white n) ⨾ (ids .white n ⊗ W)) ⨾ merges .white n :=
        .comp_left .white ((pair_comp_tensor ..).trans (Eqv.pair
          (Eqv.of_equation (.id_right _)) (Eqv.of_equation (.id_left _)))).2 _
    _ ≲ pair W (ids .white n) ⨾ ((ids .white n ⊗ W) ⨾ merges .white n) :=
        .equation (.comp_assoc ..)
    _ ≲ pair W (ids .white n) ⨾ (snd n n ⨾ ids .black n) := .comp_right .white _ h5
    _ ≲ (pair W (ids .white n) ⨾ snd n n) ⨾ ids .black n := .equation_symm (.comp_assoc ..)
    _ ≲ ids .white n ⨾ ids .black n := .comp_left .white (pair_snd_le _ _) _
    _ ≲ ids .black n := .equation (.id_left _)

/-- Equality is decided: a relation whose equality with a map is false is in
the cut of the map. -/
theorem decided : Decided S := by
  intro K m r l hl h
  have hs : (l.op ⊗ ids .white K) ⨾ cups .white K ≋ (ids .white m ⊗ l) ⨾ cups .white m := by
    simpa [Slides] using hl.converse.op.slides
  have hW : pair (r ⨾ l.op) (ids .white K) ⨾ cups .white K ≲ (discards .white K).neg :=
    ((pair_comp_cups r (ids .white K) l.op).trans <| (Eqv.comp .white (.refl _) hs).trans <|
      (pair_comp_cups' r (ids .white K) l).symm.trans
        (Eqv.comp .white (Eqv.pair (.refl r) (Eqv.of_equation (.id_left l))) (.refl _))).1.trans h
  simpa using comp_le_ids_black.1 (decided_ids hW)

/-! ## Equality is irreflexive -/

/-- Casts of the wires between two diagrams cancel, with a cast before. -/
theorem Diagram.cast_cast_comp_cast {n n' m m' k} (h : n = n') (h' : m = m')
    (x : Diagram S n m) (y : Diagram S m k) :
    x.cast h h' ⨾ y.cast h' rfl = (x ⨾ y).cast h rfl := by
  subst h; subst h'; rfl

/-- The second of two tuples copied, then the two tuples: the identity. -/
theorem ids_copies_fst (n : ℕ) :
    (ids .white n ⊗ copies .white n).cast rfl (Nat.add_assoc n n n).symm ⨾ fst (n + n) n
      ≋ (ids .white (n + n) : Diagram S (n + n) (n + n)) := by
  have h1 : (fst (n + n) n : Diagram S (n + n + n) (n + n))
      ≋ (ids .white n ⊗ (ids .white n ⊗ discards .white n)).cast
        (Nat.add_assoc n n n).symm (Nat.add_assoc n n 0).symm :=
    (Eqv.tensor .white (ids_tensor n n) (.refl _)).trans (Eqv.of_equation (.tensor_assoc ..))
  have h2 : (ids .white n ⊗ copies .white n) ⨾ (ids .white n ⊗ (ids .white n ⊗ discards .white n))
      ≋ (ids .white (n + n) : Diagram S (n + n) (n + n)) :=
    (Eqv.of_equation (.interchange ..)).trans <|
      (Eqv.tensor .white (Eqv.of_equation (.id_left _)) (copies_discards n)).trans
        (ids_tensor n n).symm
  have h3 := Eqv.comp .white (.refl ((ids .white n ⊗ copies .white n).cast rfl
    (Nat.add_assoc n n n).symm)) h1
  rw [Diagram.cast_comp_cast] at h3
  exact h3.trans (Eqv.cast rfl (Nat.add_assoc n n 0).symm h2)

/-- A pair beside a tuple, the tuple merged with its first part: the copy of
the second of two tuples, then the merge beside the second part. -/
theorem tensor_pair_merges {n j} (W : Diagram S n n) (T : Diagram S n j) :
    (ids .white n ⊗ pair W T) ⨾ (merges .white n ⊗ ids .white j).cast (Nat.add_assoc n n j) rfl
      ≋ (ids .white n ⊗ copies .white n).cast rfl (Nat.add_assoc n n n).symm ⨾
        (((ids .white n ⊗ W) ⨾ merges .white n) ⊗ T) := by
  have h1 : (ids .white n ⊗ pair W T : Diagram S (n + n) (n + (n + j)))
      ≋ (ids .white n ⊗ copies .white n) ⨾
        ((ids .white n ⊗ W) ⊗ T).cast (Nat.add_assoc n n n) (Nat.add_assoc n n j) :=
    (Eqv.tensor .white (Eqv.of_equation (.id_left _)).symm (.refl _)).trans <|
      (Eqv.of_equation (.interchange ..)).symm.trans
        (Eqv.comp .white (.refl _) (tensor_assoc' _ _ _).symm)
  have h2 : ((ids .white n ⊗ W) ⊗ T) ⨾ (merges .white n ⊗ ids .white j)
      ≋ ((ids .white n ⊗ W) ⨾ merges .white n) ⊗ T :=
    (Eqv.of_equation (.interchange ..)).trans
      (Eqv.tensor .white (.refl _) (Eqv.of_equation (.id_right _)))
  have h3 := (Eqv.comp .white h1 (.refl ((merges .white n ⊗ ids .white j).cast
    (Nat.add_assoc n n j) rfl))).trans (Eqv.of_equation (.comp_assoc ..))
  rw [Diagram.cast_cast_comp_cast] at h3
  have h4 := h3.trans (Eqv.comp .white (.refl _) (Eqv.cast (Nat.add_assoc n n n) rfl h2))
  rw [Diagram.cast_comp]
  exact h4

/-- A relation of `n` wires in the black identity never relates a tuple to
itself: the linear Frobenius law, the other way. -/
theorem irreflexive_ids {n} {W : Diagram S n n} (h : W ≲ ids .black n) :
    pair W (ids .white n) ⨾ cups .white n ≲ (discards .white n).neg := by
  have hk : IsMap ((ids .white n ⊗ copies .white n).cast rfl (Nat.add_assoc n n n).symm
      : Diagram S (n + n) (n + n + n)) := ((IsMap.ids n).tensor (IsMap.copies n)).cast rfl _
  have hZ : pair W (discards .white n ⨾ starts .white n) ≲ copies .black n := by
    have := comp_le_ids_black.1 ((conj_le_left W (discards .white n ⨾ starts .white n)).trans h)
    rwa [merges_op_neg] at this
  have hp : pair ((ids .white n ⊗ W) ⨾ merges .white n)
        (discards .white (n + n) ⨾ starts .white n)
      ≲ pair (fst n n) (merges .black n) :=
    calc pair ((ids .white n ⊗ W) ⨾ merges .white n) (discards .white (n + n) ⨾ starts .white n)
        ≲ (ids .white n ⊗ copies .white n).cast rfl (Nat.add_assoc n n n).symm ⨾
            (((ids .white n ⊗ W) ⨾ merges .white n) ⊗ (discards .white n ⨾ starts .white n)) :=
          ((hk.comp_tensor _ _).trans (Eqv.pair
            ((Eqv.comp .white (ids_copies_fst n) (.refl _)).trans (Eqv.of_equation (.id_left _)))
            ((Eqv.of_equation (.comp_assoc ..)).symm.trans (Eqv.comp .white
              ((hk.comp (IsMap.snd (n + n) n)).comp (IsMap.discards n)).eqv_discards
              (.refl _))))).2
      _ ≲ (ids .white n ⊗ pair W (discards .white n ⨾ starts .white n)) ⨾
            (merges .white n ⊗ ids .white n).cast (Nat.add_assoc n n n) rfl :=
          (tensor_pair_merges W _).2
      _ ≲ (ids .white n ⊗ copies .black n) ⨾
            (merges .white n ⊗ ids .white n).cast (Nat.add_assoc n n n) rfl :=
          .comp_left .white (.tensor .white (.refl _) hZ) _
      _ ≲ (copies .white n ⊗ ids .white n) ⨾
            (ids .white n ⊗ merges .black n).cast (Nat.add_assoc n n n).symm rfl :=
          .equation_symm (.linear_frobenius_white_black n)
      _ ≲ pair (fst n n) (merges .black n) := (pair_fst_black_merges n).2
  have h2 : (((ids .white n ⊗ W) ⨾ merges .white n) ⨾ discards .white n) ⨾ starts .white n
      ≲ merges .black n :=
    calc (((ids .white n ⊗ W) ⨾ merges .white n) ⨾ discards .white n) ⨾ starts .white n
        ≲ ((ids .white n ⊗ W) ⨾ merges .white n) ⨾ (discards .white n ⨾ starts .white n) :=
          .equation (.comp_assoc ..)
      _ ≲ ((ids .white n ⊗ W) ⨾ merges .white n) ⨾
            (pair (ids .white n) (discards .white n ⨾ starts .white n) ⨾ snd n n) :=
          .comp_right .white _ (pair_snd (IsMap.ids n) _).2
      _ ≲ (((ids .white n ⊗ W) ⨾ merges .white n) ⨾
            pair (ids .white n) (discards .white n ⨾ starts .white n)) ⨾ snd n n :=
          .equation_symm (.comp_assoc ..)
      _ ≲ pair ((ids .white n ⊗ W) ⨾ merges .white n)
            (discards .white (n + n) ⨾ starts .white n) ⨾ snd n n :=
          .comp_left .white ((comp_pair_le _ _ _).trans (Derives.pair (.equation (.id_right _))
            ((Derives.equation_symm (.comp_assoc ..)).trans
              (.comp_left .white (le_discards _) _)))) _
      _ ≲ pair (fst n n) (merges .black n) ⨾ snd n n := .comp_left .white hp _
      _ ≲ merges .black n := pair_snd_le _ _
  have h1 : (ids .white n ⊗ W) ⨾ cups .white n
      ≲ merges .black n ⨟ (discards .white n).neg := by
    have := right_residual.1 h2
    rw [starts_op_neg, ← discards_neg] at this
    exact (Derives.equation_symm (.comp_assoc ..)).trans this
  have h0 : copies .white n ⨾ ((ids .white n ⊗ W) ⨾ cups .white n)
      ≲ (discards .white n).neg := by
    refine left_residual.2 ?_
    rw [copies_op_neg]
    exact h1
  exact (pair_cups_comm _ _).trans ((Derives.equation (.comp_assoc ..)).trans h0)

/-- A relation of `n` wires never relates a tuple to itself exactly when it
is in the black identity. -/
theorem pair_ids_cups_le_iff {n} {W : Diagram S n n} :
    pair W (ids .white n) ⨾ cups .white n ≲ (discards .white n).neg ↔ W ≲ ids .black n :=
  ⟨decided_ids, irreflexive_ids⟩

/-- Equality is irreflexive under a cut: a predicate under which a map is in
its own cut is false. -/
theorem irreflexive : Irreflexive S := by
  intro K m q k hk h
  have hb : (guard q ⨾ k) ⨾ k.op ≲ Diagram.ids .black K :=
    comp_le_ids_black.2 (by simpa using h)
  have hg : guard q ≲ Diagram.ids .black K :=
    calc guard q ≲ guard q ⨾ Diagram.ids .white K := .equation_symm (.id_right _)
      _ ≲ guard q ⨾ (k ⨾ k.op) := .comp_right .white _ hk.total
      _ ≲ (guard q ⨾ k) ⨾ k.op := .equation_symm (.comp_assoc ..)
      _ ≲ Diagram.ids .black K := hb
  exact (le_pair_cups (IsMap.ids K) (Derives.equation (.id_right _))).trans (irreflexive_ids hg)

/-! ## The converse law -/

/-- Every diagram has the converse law. -/
theorem converse_law {n m : ℕ} (d : Diagram S n m) : Converse d :=
  converse_of_equality irreflexive decided d

/-- Every diagram slides around the cup, as `Equation.converse_cup` states it
for a box. -/
theorem slides_law {n m : ℕ} (d : Diagram S n m) : Slides d := (converse_law d).slides

end DisCoLean.Peirce.Beta
