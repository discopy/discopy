import DisCoLean.Peirce.Beta.Guards

/-!
# The cup of `n` wires is the equality of tuples

`cups n`, two copies of `n` wires merged and discarded, is a predicate of
`n + n` wires. This file derives that it is the equality of two tuples, from
the Frobenius law of one wire, `Equation.frobenius_law`, and with no swap to
move: every step goes through maps.

* `cups_le_map`: a map keeps tuples equal, by `Inequation.copying` of
  its mirror image.
* `leibniz`: under the cup the two projections agree,
  `guard (cups n) ⨾ fst n n ≲ snd n n`. It is the Frobenius law on one wire,
  `leibniz_one`, and a map carries it from `k` wires back to `n`,
  `leibniz_of_map`: by induction, through `init` and `last`.
* `twist n`, the pair of the second projection and the first, leaves the cup
  as it is, `twist_cups`: the cup is symmetric, and so is Leibniz, `leibniz'`.
* `merges_eqv_guard`: the merge of `n` wires is a projection guarded by the
  cup, and `le_cups`: a predicate under which the projections agree is in the
  cup, so that the cup is the greatest such predicate.
* `guard_comp_le_iff`: two maps agree under a predicate exactly when it is in
  their equality, `pair f g ⨾ cups n`, and they agree one way exactly when
  they do the other, `guard_comp_le_comm`.
-/

namespace DisCoLean.Peirce.Beta

open Diagram

variable {S : Signature}

/-! ## Projections of one wire -/

theorem discards_one : (discards .white 1 : Diagram S 1 0) ≋ discard .white :=
  Eqv.of_equation (.tensor_unit_left (discard .white))

/-- The first `n` of `n` wires and none are all of them. -/
theorem fst_zero (n : ℕ) : (fst n 0 : Diagram S n n) ≋ ids .white n :=
  Eqv.of_equation (.tensor_unit_right _)

theorem fst_one (n : ℕ) : (fst n 1 : Diagram S (n + 1) n) ≋ init n :=
  Eqv.tensor .white (.refl _) discards_one

theorem last_zero : (last 0 : Diagram S 1 1) ≋ ids .white 1 :=
  (Eqv.of_equation (.tensor_unit_left (wire .white))).trans ids_one.symm

theorem snd_one (n : ℕ) : (snd n 1 : Diagram S (n + 1) 1) ≋ last n :=
  (Eqv.of_equation (.id_right _)).symm.trans <|
    (Eqv.comp .white (.refl _) last_zero.symm).trans (snd_last n 0)

theorem Eqv.pair {k n m} {a a' : Diagram S k n} {b b' : Diagram S k m} (ha : a ≋ a')
    (hb : b ≋ b') : Diagram.pair a b ≋ Diagram.pair a' b' :=
  ⟨Derives.pair ha.1 hb.1, Derives.pair ha.2 hb.2⟩

theorem Eqv.guard {n} {p q : Diagram S n 0} (h : p ≋ q) : Diagram.guard p ≋ Diagram.guard q :=
  ⟨Derives.guard h.1, Derives.guard h.2⟩

/-- Two maps into `n + m` wires with the same two parts are equal. -/
theorem IsMap.ext_add {k n m} {h h' : Diagram S k (n + m)} (hh : IsMap h) (hh' : IsMap h')
    (hf : h ⨾ Diagram.fst n m ≋ h' ⨾ Diagram.fst n m)
    (hs : h ⨾ Diagram.snd n m ≋ h' ⨾ Diagram.snd n m) : h ≋ h' :=
  hh.eqv_pair_fst_snd.trans ((Eqv.pair hf hs).trans hh'.eqv_pair_fst_snd.symm)

/-- Copying one wire is the copy. -/
theorem copies_one : (copies .white 1 : Diagram S 1 2) ≋ copy .white := by
  refine (IsMap.copies 1).ext_succ (n := 1) IsMap.copy ?_ ?_
  · calc copies .white 1 ⨾ init 1 ≋ copies .white 1 ⨾ fst 1 1 :=
          Eqv.comp .white (.refl _) (fst_one 1).symm
      _ ≋ ids .white 1 := copies_discards 1
      _ ≋ wire .white := ids_one
      _ ≋ copy .white ⨾ (wire .white ⊗ discard .white) :=
          (Eqv.of_equation .copy_counitality_right).symm
      _ ≋ copy .white ⨾ init 1 :=
          Eqv.comp .white (.refl _) (Eqv.tensor .white ids_one.symm (.refl _))
  · calc copies .white 1 ⨾ last 1 ≋ copies .white 1 ⨾ snd 1 1 :=
          Eqv.comp .white (.refl _) (snd_one 1).symm
      _ ≋ ids .white 1 := copies_snd 1
      _ ≋ wire .white := ids_one
      _ ≋ copy .white ⨾ (discard .white ⊗ wire .white) :=
          (Eqv.of_equation .copy_counitality_left).symm
      _ ≋ copy .white ⨾ last 1 :=
          Eqv.comp .white (.refl _) (Eqv.tensor .white discards_one.symm (.refl _))

/-- The Frobenius law of one wire, on the copy and the merge of `1` wire. -/
theorem frobenius_one :
    ((copies .white 1 ⊗ ids .white 1) ⨾ (ids .white 1 ⊗ merges .white 1) : Diagram S 2 2)
      ≋ (ids .white 1 ⊗ copies .white 1) ⨾ (merges .white 1 ⊗ ids .white 1) :=
  have hm : (merges .white 1 : Diagram S 2 1) ≋ merge .white := copies_one.op
  have h1 : ((copies .white 1 ⊗ ids .white 1) ⨾ (ids .white 1 ⊗ merges .white 1) : Diagram S 2 2)
      ≋ (copy .white ⊗ wire .white) ⨾ (wire .white ⊗ merge .white) :=
    Eqv.comp .white (Eqv.tensor .white copies_one ids_one) (Eqv.tensor .white ids_one hm)
  have h2 : ((ids .white 1 ⊗ copies .white 1) ⨾ (merges .white 1 ⊗ ids .white 1) : Diagram S 2 2)
      ≋ (wire .white ⊗ copy .white) ⨾ (merge .white ⊗ wire .white) :=
    Eqv.comp .white (Eqv.tensor .white ids_one copies_one) (Eqv.tensor .white hm ids_one)
  h1.trans ((Eqv.of_equation .frobenius_law).trans h2.symm)

/-- Copying one wire in black is the black copy. -/
theorem black_copies_one : (copies .black 1 : Diagram S 1 2) ≋ copy .black := by
  simpa [Diagram.neg, Colour.swap] using (copies_one (S := S)).neg

/-- The linear Frobenius law of the black copy and the white merge of one
wire, `Equation.linear_frobenius_black_white` on `1` wire. -/
theorem linear_frobenius_black_white_one :
    ((copy .black ⊗ wire .white : Diagram S 2 3) ⨾ (wire .white ⊗ merge .white : Diagram S 3 2))
      ≋ (wire .white ⊗ copy .white : Diagram S 2 3) ⨾
        (merge .black ⊗ wire .white : Diagram S 3 2) :=
  have hm : (merges .white 1 : Diagram S 2 1) ≋ merge .white := copies_one.op
  have hb : (merges .black 1 : Diagram S 2 1) ≋ merge .black := black_copies_one.op
  have h1 : ((copies .black 1 ⊗ ids .white 1) ⨾ (ids .white 1 ⊗ merges .white 1) : Diagram S 2 2)
      ≋ (copy .black ⊗ wire .white) ⨾ (wire .white ⊗ merge .white) :=
    Eqv.comp .white (Eqv.tensor .white black_copies_one ids_one) (Eqv.tensor .white ids_one hm)
  have h2 : ((ids .white 1 ⊗ copies .white 1) ⨾ (merges .black 1 ⊗ ids .white 1) : Diagram S 2 2)
      ≋ (wire .white ⊗ copy .white) ⨾ (merge .black ⊗ wire .white) :=
    Eqv.comp .white (Eqv.tensor .white ids_one copies_one) (Eqv.tensor .white hb ids_one)
  h1.symm.trans ((Eqv.of_equation (.linear_frobenius_black_white 1)).trans h2)

/-- The linear Frobenius law of the white copy and the black merge of one
wire, `Equation.linear_frobenius_white_black` on `1` wire. -/
theorem linear_frobenius_white_black_one :
    ((copy .white ⊗ wire .white : Diagram S 2 3) ⨾ (wire .white ⊗ merge .black : Diagram S 3 2))
      ≋ (wire .white ⊗ copy .black : Diagram S 2 3) ⨾
        (merge .white ⊗ wire .white : Diagram S 3 2) :=
  have hm : (merges .white 1 : Diagram S 2 1) ≋ merge .white := copies_one.op
  have hb : (merges .black 1 : Diagram S 2 1) ≋ merge .black := black_copies_one.op
  have h1 : ((copies .white 1 ⊗ ids .white 1) ⨾ (ids .white 1 ⊗ merges .black 1) : Diagram S 2 2)
      ≋ (copy .white ⊗ wire .white) ⨾ (wire .white ⊗ merge .black) :=
    Eqv.comp .white (Eqv.tensor .white copies_one ids_one) (Eqv.tensor .white ids_one hb)
  have h2 : ((ids .white 1 ⊗ copies .black 1) ⨾ (merges .white 1 ⊗ ids .white 1) : Diagram S 2 2)
      ≋ (wire .white ⊗ copy .black) ⨾ (merge .white ⊗ wire .white) :=
    Eqv.comp .white (Eqv.tensor .white ids_one black_copies_one) (Eqv.tensor .white hm ids_one)
  h1.symm.trans ((Eqv.of_equation (.linear_frobenius_white_black 1)).trans h2)

theorem copies_init_one : (copies .white 1 ⨾ init 1 : Diagram S 1 1) ≋ ids .white 1 :=
  (Eqv.comp .white (.refl _) (fst_one 1).symm).trans (copies_discards 1)

/-- The Frobenius law of one wire with a discard: a copy of the first of two
wires, with the other two in a cup, is the merge. -/
theorem copies_cups_one :
    ((copies .white 1 ⊗ ids .white 1) ⨾ (ids .white 1 ⊗ cups .white 1) : Diagram S 2 1)
      ≋ merges .white 1 := by
  have h1 : (ids .white 1 ⊗ cups .white 1 : Diagram S 3 1)
      ≋ (ids .white 1 ⊗ merges .white 1) ⨾ (ids .white 1 ⊗ discards .white 1) :=
    (Eqv.tensor .white (Eqv.of_equation (.id_left _)).symm (.refl _)).trans
      (Eqv.of_equation (.interchange ..)).symm
  have h2 : ((merges .white 1 ⊗ ids .white 1) ⨾ (ids .white 1 ⊗ discards .white 1)
      : Diagram S 3 1) ≋ init 2 ⨾ merges .white 1 :=
    (Eqv.of_equation (.interchange ..)).trans <|
      (Eqv.tensor .white (Eqv.of_equation (.id_right _))
        ((Eqv.of_equation (.id_left _)).trans discards_one)).trans (init_comp _).symm
  have h3 : ((ids .white 1 ⊗ copies .white 1) ⨾ init 2 : Diagram S 2 2) ≋ ids .white 2 :=
    (Eqv.comp .white (.refl _) (init_add 1 1)).trans <|
      (Eqv.of_equation (.interchange ..)).trans <|
      (Eqv.tensor .white (Eqv.of_equation (.id_left _)) copies_init_one).trans
        (ids_tensor 1 1).symm
  exact (Eqv.comp .white (.refl _) h1).trans <|
    (Eqv.of_equation (.comp_assoc ..)).symm.trans <|
    (Eqv.comp .white frobenius_one (.refl _)).trans <|
    (Eqv.of_equation (.comp_assoc ..)).trans <|
    (Eqv.comp .white (.refl _) h2).trans <|
    (Eqv.of_equation (.comp_assoc ..)).symm.trans <|
    (Eqv.comp .white h3 (.refl _)).trans (Eqv.of_equation (.id_left _))

/-- Two wires copied, with the first of the first copy: the first wire
copied, beside the second. -/
theorem copies_fst_ids_one :
    (copies .white 2 ⨾ (fst 1 1 ⊗ ids .white 2) : Diagram S 2 3)
      ≋ copies .white 1 ⊗ ids .white 1 := by
  refine ((IsMap.copies 2).comp ((IsMap.fst 1 1).tensor (IsMap.ids 2))).ext_succ (n := 2)
    ((IsMap.copies 1).tensor (IsMap.ids 1)) ?_ ?_
  · calc (copies .white 2 ⨾ (fst 1 1 ⊗ ids .white 2)) ⨾ init 2
        ≋ copies .white 2 ⨾ ((fst 1 1 ⊗ ids .white 2) ⨾ (ids .white 1 ⊗ init 1)) :=
          (Eqv.of_equation (.comp_assoc ..)).trans
            (Eqv.comp .white (.refl _) (Eqv.comp .white (.refl _) (init_add 1 1)))
      _ ≋ copies .white 2 ⨾ (fst 1 1 ⊗ fst 1 1) :=
          Eqv.comp .white (.refl _) ((Eqv.of_equation (.interchange ..)).trans
            (Eqv.tensor .white (Eqv.of_equation (.id_right _))
              ((Eqv.of_equation (.id_left _)).trans (fst_one 1).symm)))
      _ ≋ fst 1 1 ⨾ copies .white 1 := (IsMap.fst 1 1).comp_copies.symm
      _ ≋ init 1 ⨾ copies .white 1 := Eqv.comp .white (fst_one 1) (.refl _)
      _ ≋ copies .white 1 ⊗ discard .white := init_comp _
      _ ≋ (copies .white 1 ⊗ ids .white 1) ⨾ init 2 :=
          ((Eqv.of_equation (.interchange ..)).trans (Eqv.tensor .white
            (Eqv.of_equation (.id_right _)) (Eqv.of_equation (.id_left _)))).symm
  · calc (copies .white 2 ⨾ (fst 1 1 ⊗ ids .white 2)) ⨾ last 2
        ≋ copies .white 2 ⨾ ((fst 1 1 ⊗ ids .white 2) ⨾ (discards .white 1 ⊗ last 1)) :=
          (Eqv.of_equation (.comp_assoc ..)).trans
            (Eqv.comp .white (.refl _) (Eqv.comp .white (.refl _) (last_add 1 1)))
      _ ≋ copies .white 2 ⨾ (discards .white 2 ⊗ last 1) :=
          Eqv.comp .white (.refl _) ((Eqv.of_equation (.interchange ..)).trans
            (Eqv.tensor .white (IsMap.fst 1 1).comp_discards (Eqv.of_equation (.id_left _))))
      _ ≋ last 1 := (IsMap.last 1).copies_discards_left
      _ ≋ (copies .white 1 ⊗ ids .white 1) ⨾ last 2 :=
          ((Eqv.of_equation (.interchange ..)).trans (Eqv.tensor .white
            (IsMap.copies 1).comp_discards (Eqv.of_equation (.id_left _)))).symm

/-! ## Leibniz -/

/-- A merge is in the first projection. -/
theorem merges_le_fst (n : ℕ) : (merges .white n : Diagram S (n + n) n) ≲ fst n n :=
  calc merges .white n ≲ merges .white n ⨾ ids .white n := .equation_symm (.id_right _)
    _ ≲ merges .white n ⨾ (copies .white n ⨾ fst n n) :=
      .comp_right .white _ (copies_discards n).2
    _ ≲ (merges .white n ⨾ copies .white n) ⨾ fst n n := .equation_symm (.comp_assoc ..)
    _ ≲ ids .white (n + n) ⨾ fst n n := .comp_left .white (IsMap.copies n).single_valued _
    _ ≲ fst n n := .equation (.id_left _)

/-- A merge is in the second projection. -/
theorem merges_le_snd (n : ℕ) : (merges .white n : Diagram S (n + n) n) ≲ snd n n :=
  calc merges .white n ≲ merges .white n ⨾ ids .white n := .equation_symm (.id_right _)
    _ ≲ merges .white n ⨾ (copies .white n ⨾ snd n n) := .comp_right .white _ (copies_snd n).2
    _ ≲ (merges .white n ⨾ copies .white n) ⨾ snd n n := .equation_symm (.comp_assoc ..)
    _ ≲ ids .white (n + n) ⨾ snd n n := .comp_left .white (IsMap.copies n).single_valued _
    _ ≲ snd n n := .equation (.id_left _)

/-- A map keeps tuples equal. -/
theorem cups_le_map {k n} {f : Diagram S k n} (hf : IsMap f) :
    cups .white k ≲ (f ⊗ f) ⨾ cups .white n := by
  have h : merges .white k ⨾ f ≲ (f ⊗ f) ⨾ merges .white n := by
    have := (Derives.inequation (Inequation.copying f.op)).op
    simpa [Diagram.op, merges] using this
  calc cups .white k ≲ merges .white k ⨾ (f ⨾ discards .white n) :=
        .comp_right .white _ hf.comp_discards.2
    _ ≲ (merges .white k ⨾ f) ⨾ discards .white n := .equation_symm (.comp_assoc ..)
    _ ≲ ((f ⊗ f) ⨾ merges .white n) ⨾ discards .white n := .comp_left .white h _
    _ ≲ (f ⊗ f) ⨾ cups .white n := .equation (.comp_assoc ..)

/-- Leibniz on one wire: under the cup, the first of two wires is the second.
This is where the Frobenius law is used. -/
theorem leibniz_one : (guard (cups .white 1) ⨾ fst 1 1 : Diagram S 2 1) ≲ snd 1 1 :=
  have h : (fst 1 1 ⊗ cups .white 1 : Diagram S 4 1)
      ≋ (fst 1 1 ⊗ ids .white 2) ⨾ (ids .white 1 ⊗ cups .white 1) :=
    ((Eqv.of_equation (.interchange ..)).trans
      (Eqv.tensor .white (Eqv.of_equation (.id_right _)) (Eqv.of_equation (.id_left _)))).symm
  ((guard_comp _ _).trans <| (Eqv.comp .white (.refl _) h).trans <|
    (Eqv.of_equation (.comp_assoc ..)).symm.trans <|
    (Eqv.comp .white copies_fst_ids_one (.refl _)).trans copies_cups_one).1.trans
    (merges_le_snd 1)

/-- Leibniz for two maps into `n` wires, from Leibniz on `n` wires: under the
predicate that they agree, the first is the second. -/
theorem leibniz_of_map {k n}
    (h : guard (cups .white n) ⨾ fst n n ≲ (snd n n : Diagram S (n + n) n))
    {f g : Diagram S k n} (hf : IsMap f) (hg : IsMap g) :
    guard (pair f g ⨾ cups .white n) ⨾ f ≲ g :=
  calc guard (pair f g ⨾ cups .white n) ⨾ f
      ≲ guard (pair f g ⨾ cups .white n) ⨾ (pair f g ⨾ fst n n) :=
        .comp_right .white _ (pair_fst f hg).2
    _ ≲ (guard (pair f g ⨾ cups .white n) ⨾ pair f g) ⨾ fst n n :=
        .equation_symm (.comp_assoc ..)
    _ ≲ (pair f g ⨾ guard (cups .white n)) ⨾ fst n n :=
        .comp_left .white ((hf.pair hg).comp_guard _).2 _
    _ ≲ pair f g ⨾ (guard (cups .white n) ⨾ fst n n) := .equation (.comp_assoc ..)
    _ ≲ pair f g ⨾ snd n n := .comp_right .white _ h
    _ ≲ g := (pair_snd hf g).1

/-- Leibniz on `k` wires after a map into `n` wires, from Leibniz on `n`. -/
theorem leibniz_comp {k n}
    (h : guard (cups .white n) ⨾ fst n n ≲ (snd n n : Diagram S (n + n) n))
    {f : Diagram S k n} (hf : IsMap f) :
    guard (cups .white k) ⨾ (fst k k ⨾ f) ≲ snd k k ⨾ f :=
  have hc : cups .white k ≲ pair (fst k k ⨾ f) (snd k k ⨾ f) ⨾ cups .white n :=
    (cups_le_map hf).trans (.comp_left .white (tensor_eqv_pair f f).1 _)
  (Derives.comp_left .white (Derives.guard hc) _).trans
    (leibniz_of_map h ((IsMap.fst k k).comp hf) ((IsMap.snd k k).comp hf))

/-- Leibniz: under the cup of `n` wires, the first `n` of `n + n` wires are
the last `n`. -/
theorem leibniz : ∀ n : ℕ,
    guard (cups .white n) ⨾ fst n n ≲ (snd n n : Diagram S (n + n) n)
  | 0 => (le_discards _).trans (IsMap.snd 0 0).eqv_discards.2
  | n + 1 => by
    have ih : guard (cups .white n) ⨾ fst n n ≲ (snd n n : Diagram S (n + n) n) := leibniz n
    exact (comp_le_pair _ (IsMap.fst (n + 1) (n + 1)) (leibniz_comp ih (IsMap.init n))
      (leibniz_comp leibniz_one (IsMap.last n))).trans (IsMap.snd (n + 1) (n + 1)).eqv_pair.2

/-! ## The cup is symmetric -/

/-- A pair, then its first part, is in the first relation. -/
theorem pair_fst_le {k n m} (a : Diagram S k n) (b : Diagram S k m) : pair a b ⨾ fst n m ≲ a :=
  calc pair a b ⨾ fst n m ≲ copies .white k ⨾ ((a ⊗ b) ⨾ fst n m) := .equation (.comp_assoc ..)
    _ ≲ copies .white k ⨾ (fst k k ⨾ a) := .comp_right .white _ (tensor_fst_le a b)
    _ ≲ (copies .white k ⨾ fst k k) ⨾ a := .equation_symm (.comp_assoc ..)
    _ ≲ ids .white k ⨾ a := .comp_left .white (copies_discards k).1 _
    _ ≲ a := .equation (.id_left a)

/-- A pair, then its second part, is in the second relation. -/
theorem pair_snd_le {k n m} (a : Diagram S k n) (b : Diagram S k m) : pair a b ⨾ snd n m ≲ b :=
  calc pair a b ⨾ snd n m ≲ copies .white k ⨾ ((a ⊗ b) ⨾ snd n m) := .equation (.comp_assoc ..)
    _ ≲ copies .white k ⨾ (snd k k ⨾ b) := .comp_right .white _ (tensor_snd_le a b)
    _ ≲ (copies .white k ⨾ snd k k) ⨾ b := .equation_symm (.comp_assoc ..)
    _ ≲ ids .white k ⨾ b := .comp_left .white (copies_snd k).1 _
    _ ≲ b := .equation (.id_left b)

/-- The twist of `n + n` wires: the last `n`, then the first `n`. -/
def Diagram.twist (n : ℕ) : Diagram S (n + n) (n + n) := pair (snd n n) (fst n n)

theorem IsMap.twist (n : ℕ) : IsMap (Diagram.twist n : Diagram S (n + n) (n + n)) :=
  (IsMap.snd n n).pair (IsMap.fst n n)

theorem twist_fst (n : ℕ) : (twist n ⨾ fst n n : Diagram S (n + n) n) ≋ snd n n :=
  pair_fst _ (IsMap.fst n n)

theorem twist_snd (n : ℕ) : (twist n ⨾ snd n n : Diagram S (n + n) n) ≋ fst n n :=
  pair_snd (IsMap.snd n n) _

/-- The twist is an involution. -/
theorem twist_twist (n : ℕ) :
    (twist n ⨾ twist n : Diagram S (n + n) (n + n)) ≋ ids .white (n + n) :=
  ((IsMap.twist n).comp (IsMap.twist n)).ext_add (IsMap.ids _)
    ((Eqv.of_equation (.comp_assoc ..)).trans <|
      (Eqv.comp .white (.refl _) (twist_fst n)).trans <|
      (twist_snd n).trans (Eqv.of_equation (.id_left _)).symm)
    ((Eqv.of_equation (.comp_assoc ..)).trans <|
      (Eqv.comp .white (.refl _) (twist_snd n)).trans <|
      (twist_fst n).trans (Eqv.of_equation (.id_left _)).symm)

/-- Copying is commutative: a copy, twisted, is the copy. -/
theorem copies_twist (n : ℕ) :
    (copies .white n ⨾ twist n : Diagram S n (n + n)) ≋ copies .white n :=
  ((IsMap.copies n).comp (IsMap.twist n)).ext_add (IsMap.copies n)
    ((Eqv.of_equation (.comp_assoc ..)).trans <|
      (Eqv.comp .white (.refl _) (twist_fst n)).trans <|
      (copies_snd n).trans (copies_discards n).symm)
    ((Eqv.of_equation (.comp_assoc ..)).trans <|
      (Eqv.comp .white (.refl _) (twist_snd n)).trans <|
      (copies_discards n).trans (copies_snd n).symm)

/-- The mirror image of the twist is the twist, its inverse. -/
theorem twist_op (n : ℕ) : ((twist n).op : Diagram S (n + n) (n + n)) ≋ twist n := by
  refine ⟨?_, ?_⟩
  · have h := (IsMap.twist (S := S) n).le_comp_iff.1 (twist_twist n).2
    exact (Derives.equation_symm (.id_right _)).trans h
  · calc twist n ≲ twist n ⨾ ids .white (n + n) := .equation_symm (.id_right _)
      _ ≲ twist n ⨾ (twist n ⨾ (twist n).op) := .comp_right .white _ (IsMap.twist n).total
      _ ≲ (twist n ⨾ twist n) ⨾ (twist n).op := .equation_symm (.comp_assoc ..)
      _ ≲ ids .white (n + n) ⨾ (twist n).op := .comp_left .white (twist_twist n).1 _
      _ ≲ (twist n).op := .equation (.id_left _)

/-- Merging is commutative. -/
theorem twist_merges (n : ℕ) :
    (twist n ⨾ merges .white n : Diagram S (n + n) n) ≋ merges .white n :=
  have h : (twist n).op ⨾ merges .white n ≋ (merges .white n : Diagram S (n + n) n) :=
    (copies_twist n).op
  (Eqv.comp .white (twist_op n).symm (.refl _)).trans h

/-- The cup is symmetric. -/
theorem twist_cups (n : ℕ) : (twist n ⨾ cups .white n : Diagram S (n + n) 0) ≋ cups .white n :=
  (Eqv.of_equation (.comp_assoc ..)).symm.trans (Eqv.comp .white (twist_merges n) (.refl _))

/-- Leibniz, the other way: under the cup, the last `n` wires are the first. -/
theorem leibniz' (n : ℕ) : guard (cups .white n) ⨾ snd n n ≲ (fst n n : Diagram S (n + n) n) :=
  have h : guard (cups .white n) ⨾ twist n ≋ twist n ⨾ guard (cups .white n) :=
    (Eqv.comp .white (Eqv.guard (twist_cups n)).symm (.refl _)).trans
      ((IsMap.twist n).comp_guard _).symm
  calc guard (cups .white n) ⨾ snd n n ≲ guard (cups .white n) ⨾ (twist n ⨾ fst n n) :=
        .comp_right .white _ (twist_fst n).2
    _ ≲ (guard (cups .white n) ⨾ twist n) ⨾ fst n n := .equation_symm (.comp_assoc ..)
    _ ≲ (twist n ⨾ guard (cups .white n)) ⨾ fst n n := .comp_left .white h.1 _
    _ ≲ twist n ⨾ (guard (cups .white n) ⨾ fst n n) := .equation (.comp_assoc ..)
    _ ≲ twist n ⨾ snd n n := .comp_right .white _ (leibniz n)
    _ ≲ fst n n := (twist_snd n).1

/-- The equality of two relations is symmetric. -/
theorem pair_cups_comm {k m} (a b : Diagram S k m) :
    pair a b ⨾ cups .white m ≲ pair b a ⨾ cups .white m :=
  calc pair a b ⨾ cups .white m ≲ pair a b ⨾ (twist m ⨾ cups .white m) :=
        .comp_right .white _ (twist_cups m).2
    _ ≲ (pair a b ⨾ twist m) ⨾ cups .white m := .equation_symm (.comp_assoc ..)
    _ ≲ pair b a ⨾ cups .white m := .comp_left .white
        ((comp_pair_le _ _ _).trans (Derives.pair (pair_snd_le a b) (pair_fst_le a b))) _

/-! ## The merge and the cup, by their universal properties -/

/-- The merge of `n` wires is a projection guarded by the cup: the Frobenius
law of `n` wires, with no swap. -/
theorem merges_eqv_guard (n : ℕ) :
    (merges .white n : Diagram S (n + n) n) ≋ guard (cups .white n) ⨾ fst n n := by
  refine ⟨(le_guard_comp _).trans (.comp_right .white _ (merges_le_fst n)), ?_⟩
  have h : (guard (cups .white n) ⨾ fst n n) ⨾ copies .white n
      ≲ (ids .white (n + n) : Diagram S (n + n) (n + n)) :=
    calc (guard (cups .white n) ⨾ fst n n) ⨾ copies .white n
        ≲ guard (cups .white n) ⨾ (fst n n ⨾ copies .white n) := .equation (.comp_assoc ..)
      _ ≲ guard (cups .white n) ⨾ pair (fst n n) (fst n n) :=
          .comp_right .white _ (IsMap.fst n n).comp_copies.1
      _ ≲ pair (guard (cups .white n) ⨾ fst n n) (guard (cups .white n) ⨾ fst n n) :=
          comp_pair_le _ _ _
      _ ≲ pair (fst n n) (snd n n) := Derives.pair
          ((Derives.comp_left .white (guard_le_ids _) _).trans (.equation (.id_left _)))
          (leibniz n)
      _ ≲ ids .white (n + n) := (copies_fst_snd n n).1
  exact ((IsMap.copies n).comp_le_iff.1 h).trans (.equation (.id_left _))

/-- The domain of a relation is in the equality of the relation with itself. -/
theorem dom_le_pair_cups {k m} (s : Diagram S k m) : s.dom ≲ pair s s ⨾ cups .white m :=
  calc s.dom ≲ (conj s s).dom := Derives.dom (le_conj (.refl s) (.refl s))
    _ ≲ pair s s ⨾ cups .white m := .equation (.comp_assoc ..)

/-- A predicate under which a map is in a relation is in their equality. -/
theorem le_pair_cups {k m} {p : Diagram S k 0} {r l : Diagram S k m} (hl : IsMap l)
    (h : guard p ⨾ l ≲ r) : p ≲ pair r l ⨾ cups .white m :=
  calc p ≲ (guard p ⨾ l).dom := (hl.dom_guard_comp p).2
    _ ≲ pair (guard p ⨾ l) (guard p ⨾ l) ⨾ cups .white m := dom_le_pair_cups _
    _ ≲ pair r l ⨾ cups .white m := .comp_left .white (Derives.pair h
        ((Derives.comp_left .white (guard_le_ids p) l).trans (.equation (.id_left l)))) _

/-- Two maps agree under a predicate exactly when it is in their equality. -/
theorem guard_comp_le_iff {k m} {p : Diagram S k 0} {f g : Diagram S k m} (hf : IsMap f)
    (hg : IsMap g) : guard p ⨾ g ≲ f ↔ p ≲ pair f g ⨾ cups .white m :=
  ⟨le_pair_cups hg, fun h =>
    (Derives.comp_left .white (Derives.guard (h.trans (pair_cups_comm f g))) g).trans
      (leibniz_of_map (leibniz m) hg hf)⟩

/-- Two maps agree under a predicate one way exactly when they do the other. -/
theorem guard_comp_le_comm {k m} {p : Diagram S k 0} {f g : Diagram S k m} (hf : IsMap f)
    (hg : IsMap g) : guard p ⨾ g ≲ f ↔ guard p ⨾ f ≲ g :=
  ⟨fun h => (guard_comp_le_iff hg hf).2
      (((guard_comp_le_iff hf hg).1 h).trans (pair_cups_comm f g)),
    fun h => (guard_comp_le_iff hf hg).2
      (((guard_comp_le_iff hg hf).1 h).trans (pair_cups_comm g f))⟩

/-- The cup is the greatest predicate under which the two projections agree. -/
theorem le_cups {n} {p : Diagram S (n + n) 0} (h : guard p ⨾ fst n n ≲ snd n n) :
    p ≲ cups .white n :=
  (le_pair_cups (IsMap.fst n n) h).trans (twist_cups n).1

end DisCoLean.Peirce.Beta
