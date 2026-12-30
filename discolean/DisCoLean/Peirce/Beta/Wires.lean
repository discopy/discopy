import DisCoLean.Peirce.Beta.Derived

/-!
# The cartesian structure of `n` wires

The copies, discards and swaps of `n` wires, defined by induction in
`Diagram.lean` as in Table 1 of Bonchi, Di Giorgio, Haydon and Sobociński,
*The Calculus of Neo-Peircean Relations* (arXiv:2505.05306), are maps.
The numbers below refer to the paper.

* `copies_discards`: the right counit law on `n` wires follows by induction.
* `IsMap.copies`, `IsMap.discards`, `IsMap.swaps`: the structure of a
  cartesian bicategory on `n` wires is made of maps, Definition 4.1.(2).
* `IsMap.comp_copies`, `IsMap.comp_discards`: a map is a homomorphism of
  comonoids, Proposition 4.4, where an arbitrary relation is a lax one,
  `Inequation.copying` and `Inequation.discarding`.
* `IsMap.le_comp_iff`, `IsMap.comp_le_iff`: a map is a left adjoint, so that
  it moves across an inclusion as its mirror image, and `IsMap.eqv_of_le`:
  maps are ordered discretely.
* `IsMap.comp_op_eqv`, `IsMap.comp_op_neg`: the mirror image of a map
  switches colour and goes through a cut on the right, Proposition 6.5.(2).
* `le_top` and `le_conj`: `discards n ⨾ starts m` is the greatest relation,
  and the conjunction `conj a b` is above every lower bound of `a` and `b`.

These are the maps `discopy.markov`'s `is_cartesian` picks out: total and
deterministic. The projections of a context of `n` wires are built from them.
-/

namespace DisCoLean.Peirce.Beta

open Diagram

variable {S : Signature}

/-! ## Wires of equal numbers -/

theorem Derives.cast {n m n' m'} (h : n = n') (h' : m = m') {d e : Diagram S n m}
    (hd : d ≲ e) : d.cast h h' ≲ e.cast h h' := by
  subst h; subst h'; exact hd

theorem Eqv.cast {n m n' m'} (h : n = n') (h' : m = m') {d e : Diagram S n m}
    (hd : d ≋ e) : d.cast h h' ≋ e.cast h h' := ⟨hd.1.cast h h', hd.2.cast h h'⟩

theorem Eqv.of_eq {n m} {d e : Diagram S n m} (h : d = e) : d ≋ e := h ▸ .refl d

namespace IsMap

theorem cast {n m n' m'} (h : n = n') (h' : m = m') {f : Diagram S n m} (hf : IsMap f) :
    IsMap (f.cast h h') := by
  subst h; subst h'; exact hf

/-- A diagram equal to a map is a map. -/
theorem of_eqv {n m} {f g : Diagram S n m} (h : f ≋ g) (hf : IsMap f) : IsMap g where
  total := hf.total.trans (.comp .white h.1 h.op.1)
  single_valued := (Derives.comp .white h.op.2 h.2).trans hf.single_valued

/-! ## The maps of Table 1 -/

theorem wire : IsMap (wire .white : Diagram S 1 1) := (ids 1).of_eqv ids_one

theorem swap : IsMap (swap .white : Diagram S 2 2) where
  total := ids_two.1.trans (.equation_symm .swap_involution)
  single_valued := (Derives.equation .swap_involution).trans ids_two.2

theorem copy : IsMap (copy .white : Diagram S 1 2) where
  total := ids_one.1.trans (.inequation .copy_unit)
  single_valued := (Derives.inequation .copy_counit).trans ids_two.2

theorem discard : IsMap (discard .white : Diagram S 1 0) where
  total := ids_one.1.trans (.inequation .discard_unit)
  single_valued := .inequation .discard_counit

theorem swapLast : ∀ m : ℕ, IsMap (swapLast .white m : Diagram S (m + 1) (1 + m))
  | 0 => wire
  | m + 1 => ((ids m).tensor swap).comp ((swapLast m).tensor wire)

/-- The symmetry of `n` wires and `m` wires is a map. -/
theorem swaps (n : ℕ) : ∀ m : ℕ, IsMap (swaps .white n m : Diagram S (n + m) (m + n))
  | 0 => (ids n).cast rfl _
  | m + 1 => (((swaps n m).tensor wire).comp ((ids m).tensor (swapLast n))).cast rfl _

/-- Copying `n` wires is a map. -/
theorem copies : ∀ n : ℕ, IsMap (copies .white n : Diagram S n (n + n))
  | 0 => ids 0
  | n + 1 => (((copies n).tensor copy).comp
      (((ids n).tensor (swaps n 1)).tensor wire)).cast rfl _

/-- Discarding `n` wires is a map. -/
theorem discards : ∀ n : ℕ, IsMap (discards .white n : Diagram S n 0)
  | 0 => ids 0
  | n + 1 => (discards n).tensor discard

/-! ## Maps are homomorphisms of comonoids -/

/-- A map commutes with copying, Proposition 4.4: `Inequation.copying`
is one half, for any relation. -/
theorem comp_copies {n m} {f : Diagram S n m} (hf : IsMap f) :
    f ⨾ Diagram.copies .white m ≋ Diagram.copies .white n ⨾ (f ⊗ f) := by
  refine ⟨.inequation (.copying f), ?_⟩
  calc Diagram.copies .white n ⨾ (f ⊗ f)
      ≲ Diagram.ids .white n ⨾ (Diagram.copies .white n ⨾ (f ⊗ f)) :=
        .equation_symm (.id_left _)
    _ ≲ (f ⨾ f.op) ⨾ (Diagram.copies .white n ⨾ (f ⊗ f)) := .comp_left .white hf.total _
    _ ≲ f ⨾ (f.op ⨾ (Diagram.copies .white n ⨾ (f ⊗ f))) := .equation (.comp_assoc ..)
    _ ≲ f ⨾ ((f.op ⨾ Diagram.copies .white n) ⨾ (f ⊗ f)) :=
        .comp_right .white f (.equation_symm (.comp_assoc ..))
    _ ≲ f ⨾ ((Diagram.copies .white m ⨾ (f.op ⊗ f.op)) ⨾ (f ⊗ f)) :=
        .comp_right .white f (.comp_left .white (.inequation (.copying f.op)) _)
    _ ≲ f ⨾ (Diagram.copies .white m ⨾ ((f.op ⊗ f.op) ⨾ (f ⊗ f))) :=
        .comp_right .white f (.equation (.comp_assoc ..))
    _ ≲ f ⨾ (Diagram.copies .white m ⨾ ((f.op ⨾ f) ⊗ (f.op ⨾ f))) :=
        .comp_right .white f (.comp_right .white _ (.equation (.interchange ..)))
    _ ≲ f ⨾ (Diagram.copies .white m ⨾ (Diagram.ids .white m ⊗ Diagram.ids .white m)) :=
        .comp_right .white f (.comp_right .white _
          (.tensor .white hf.single_valued hf.single_valued))
    _ ≲ f ⨾ (Diagram.copies .white m ⨾ Diagram.ids .white (m + m)) :=
        .comp_right .white f (.comp_right .white _ (ids_tensor m m).2)
    _ ≲ f ⨾ Diagram.copies .white m := .comp_right .white f (.equation (.id_right _))

/-- A map commutes with discarding, Proposition 4.4:
`Inequation.discarding` is one half, for any relation. -/
theorem comp_discards {n m} {f : Diagram S n m} (hf : IsMap f) :
    f ⨾ Diagram.discards .white m ≋ Diagram.discards .white n := by
  refine ⟨.inequation (.discarding f), ?_⟩
  calc Diagram.discards .white n
      ≲ Diagram.ids .white n ⨾ Diagram.discards .white n := .equation_symm (.id_left _)
    _ ≲ (f ⨾ f.op) ⨾ Diagram.discards .white n := .comp_left .white hf.total _
    _ ≲ f ⨾ (f.op ⨾ Diagram.discards .white n) := .equation (.comp_assoc ..)
    _ ≲ f ⨾ Diagram.discards .white m :=
        .comp_right .white f (.inequation (.discarding f.op))

/-! ## Maps are left adjoints -/

/-- A map on the left of an inclusion moves to the other side as its mirror
image. -/
theorem le_comp_iff {n m k} {f : Diagram S n m} (hf : IsMap f) {d : Diagram S n k}
    {e : Diagram S m k} : d ≲ f ⨾ e ↔ f.op ⨾ d ≲ e := by
  constructor
  · intro h
    calc f.op ⨾ d ≲ f.op ⨾ (f ⨾ e) := .comp_right .white _ h
      _ ≲ (f.op ⨾ f) ⨾ e := .equation_symm (.comp_assoc ..)
      _ ≲ Diagram.ids .white m ⨾ e := .comp_left .white hf.single_valued e
      _ ≲ e := .equation (.id_left e)
  · intro h
    calc d ≲ Diagram.ids .white n ⨾ d := .equation_symm (.id_left d)
      _ ≲ (f ⨾ f.op) ⨾ d := .comp_left .white hf.total d
      _ ≲ f ⨾ (f.op ⨾ d) := .equation (.comp_assoc ..)
      _ ≲ f ⨾ e := .comp_right .white f h

/-- A map on the right of an inclusion moves to the other side as its mirror
image. -/
theorem comp_le_iff {n m k} {f : Diagram S m k} (hf : IsMap f) {d : Diagram S n m}
    {e : Diagram S n k} : d ⨾ f ≲ e ↔ d ≲ e ⨾ f.op := by
  constructor
  · intro h
    calc d ≲ d ⨾ Diagram.ids .white m := .equation_symm (.id_right d)
      _ ≲ d ⨾ (f ⨾ f.op) := .comp_right .white d hf.total
      _ ≲ (d ⨾ f) ⨾ f.op := .equation_symm (.comp_assoc ..)
      _ ≲ e ⨾ f.op := .comp_left .white h _
  · intro h
    calc d ⨾ f ≲ (e ⨾ f.op) ⨾ f := .comp_left .white h f
      _ ≲ e ⨾ (f.op ⨾ f) := .equation (.comp_assoc ..)
      _ ≲ e ⨾ Diagram.ids .white k := .comp_right .white e hf.single_valued
      _ ≲ e := .equation (.id_right e)

/-- Maps are ordered discretely: a map included in a map is equal to it. -/
theorem eqv_of_le {n m} {f g : Diagram S n m} (hf : IsMap f) (hg : IsMap g) (h : f ≲ g) :
    f ≋ g := by
  refine ⟨h, ?_⟩
  calc g ≲ f ⨾ (f.op ⨾ g) := hf.le_comp_iff.2 (.refl _)
    _ ≲ f ⨾ (g.op ⨾ g) := .comp_right .white f (.comp_left .white h.op g)
    _ ≲ f ⨾ Diagram.ids .white m := .comp_right .white f hg.single_valued
    _ ≲ f := .equation (.id_right f)

/-! ## The mirror image of a map -/

/-- Proposition 6.5.(2): before the mirror image of a map, the white
composition is the black one before its cut. -/
theorem comp_op_eqv {n m k} {f : Diagram S n m} (hf : IsMap f) (d : Diagram S k m) :
    d ⨾ f.op ≋ d ⨟ f.op.neg := by
  simpa [Diagram.op] using (hf.comp_eqv d.op).op

/-- The mirror image of a map goes through a cut: the negation of `d ⨾ f.op`
is `d.neg ⨾ f.op`. -/
theorem comp_op_neg {n m k} {f : Diagram S n m} (hf : IsMap f) (d : Diagram S k m) :
    (d ⨾ f.op).neg ≋ d.neg ⨾ f.op := by
  simpa [Diagram.neg, Colour.swap] using (hf.comp_op_eqv d.neg).symm

end IsMap

/-! ## The greatest relation and the conjunction -/

/-- Every relation is in the greatest one: discard, then start. -/
theorem le_top {n m} (d : Diagram S n m) : d ≲ discards .white n ⨾ starts .white m :=
  calc d ≲ d ⨾ ids .white m := .equation_symm (.id_right d)
    _ ≲ d ⨾ (discards .white m ⨾ starts .white m) :=
      .comp_right .white d (IsMap.discards m).total
    _ ≲ (d ⨾ discards .white m) ⨾ starts .white m := .equation_symm (.comp_assoc ..)
    _ ≲ discards .white n ⨾ starts .white m :=
      .comp_left .white (.inequation (.discarding d)) _

/-- A relation in two relations is in their conjunction. -/
theorem le_conj {n m} {a b c : Diagram S n m} (ha : c ≲ a) (hb : c ≲ b) : c ≲ conj a b :=
  calc c ≲ c ⨾ ids .white m := .equation_symm (.id_right c)
    _ ≲ c ⨾ (copies .white m ⨾ merges .white m) :=
      .comp_right .white c (IsMap.copies m).total
    _ ≲ (c ⨾ copies .white m) ⨾ merges .white m := .equation_symm (.comp_assoc ..)
    _ ≲ (copies .white n ⨾ (c ⊗ c)) ⨾ merges .white m :=
      .comp_left .white (.inequation (.copying c)) _
    _ ≲ conj a b := .comp_left .white (.comp_right .white _ (.tensor .white ha hb)) _

/-- The conjunction is monotone. -/
theorem Derives.conj {n m} {a a' b b' : Diagram S n m} (ha : a ≲ a') (hb : b ≲ b') :
    conj a b ≲ conj a' b' :=
  .comp_left .white (.comp_right .white _ (.tensor .white ha hb)) _

/-! ## The counit of `n` wires

The first law of a comonoid on `n` wires, by induction from the law on one
wire, as in Appendix D.2: copying `n + 1` wires is copying `n` wires and one,
then moving the copy of the last wire past the second copy of the others. -/

theorem Diagram.cast_comp {n m m' k} (h : m = m') (x : Diagram S n m) (y : Diagram S m' k) :
    x.cast rfl h ⨾ y = x ⨾ y.cast h.symm rfl := by
  subst h; rfl

theorem Diagram.cast_tensor_cast {a b a' b' c d} (h : a = a') (h' : b = b')
    (z : Diagram S a b) (w : Diagram S c d) (k : a' + c = a + c) (k' : b' + d = b + d) :
    (z.cast h h' ⊗ w).cast k k' = z ⊗ w := by
  subst h; subst h'; rfl

/-- Swapping no wire with one wire is the identity. -/
theorem swaps_zero_one : (swaps .white 0 1 : Diagram S 1 1) ≋ ids .white 1 :=
  Eqv.of_equation (.id_left (ids .white 1))

/-- Discarding `n` wires then swapping: the wire left goes through. -/
theorem swaps_one_discards (n : ℕ) :
    (swaps .white n 1 ⨾ (wire .white ⊗ discards .white n) : Diagram S (n + 1) 1)
      ≋ discards .white n ⊗ wire .white :=
  ((Eqv.comp .white (.refl (swaps .white n 1))
      (.tensor .white ids_one.symm (.refl (discards .white n)))).trans
    (Eqv.of_equation (.swap_naturality (discards .white n) 1)).symm).trans
    (((Eqv.comp .white (.refl _) swaps_zero_one).trans (Eqv.of_equation (.id_right _))).trans
      (.tensor .white (.refl _) ids_one))

/-- Copying `n` wires then discarding the second copy is the identity:
`copy_counitality_right` on `n` wires. -/
theorem copies_discards : ∀ n : ℕ,
    copies .white n ⨾ (ids .white n ⊗ discards .white n) ≋ (ids .white n : Diagram S n n)
  | 0 => (Eqv.comp .white (.refl _) (Eqv.of_equation (.tensor_unit_right _))).trans
      (Eqv.of_equation (.id_left _))
  | n + 1 => by
    have ih := copies_discards n
    -- the discards of `n + 1` wires, bracketed as the copies are
    have hY : (ids .white (n + 1) ⊗ discards .white (n + 1) :
          Diagram S (n + 1 + (n + 1)) (n + 1 + 0))
        ≋ Diagram.tensor .white (n := n + 1 + n) (m := n + 1 + 0) (n' := 1) (m' := 0)
            ((ids .white n ⊗ (wire .white ⊗ discards .white n)).cast
              (Nat.add_assoc ..).symm (Nat.add_assoc ..).symm) (Diagram.discard .white) :=
      (Eqv.of_equation (.tensor_assoc (ids .white n ⊗ wire .white) (discards .white n)
        (Diagram.discard .white))).symm.trans
        (.tensor .white (Eqv.of_equation (.tensor_assoc (ids .white n) (wire .white)
          (discards .white n))) (.refl _))
    have h : n + (1 + n) + 1 = n + 1 + (n + 1) := by omega
    have hY' := (hY.cast h.symm rfl).trans (Eqv.of_eq (Diagram.cast_tensor_cast
      (Nat.add_assoc n 1 n).symm (Nat.add_assoc n 1 0).symm
      (ids .white n ⊗ (wire .white ⊗ discards .white n)) (Diagram.discard .white) h.symm rfl))
    -- copying `n + 1` wires, as `copies` defines it
    let A : Diagram S (n + (n + 1)) (n + (1 + n)) := ids .white n ⊗ swaps .white n 1
    let B : Diagram S (n + (1 + n)) (n + (1 + 0)) :=
      ids .white n ⊗ (wire .white ⊗ discards .white n)
    let C : Diagram S (n + 1) (n + n + 2) := copies .white n ⊗ Diagram.copy .white
    let M : Diagram S (n + n + 2) (n + (1 + n) + 1) :=
      Diagram.tensor .white (n := n + (n + 1)) (n' := 1) A (Diagram.wire .white)
    let N : Diagram S (n + (1 + n) + 1) (n + (1 + 0) + 0) :=
      Diagram.tensor .white (n := n + (1 + n)) (n' := 1) B (Diagram.discard .white)
    have hc : copies .white (n + 1) = (C ⨾ M).cast rfl h := rfl
    rw [hc, Diagram.cast_comp]
    have h1 : M ⨾ N ≋ ((A ⨾ B) ⊗ (Diagram.wire .white ⨾ Diagram.discard .white) :
        Diagram S (n + (n + 1) + 1) (n + (1 + 0) + 0)) :=
      Eqv.of_equation (.interchange A (Diagram.wire .white) B (Diagram.discard .white))
    have h2 : A ⨾ B ≋ ((ids .white n ⊗ discards .white n) ⊗ Diagram.wire .white :
        Diagram S (n + n + 1) (n + 0 + 1)) :=
      ((Eqv.of_equation (.interchange (ids .white n) (swaps .white n 1) (ids .white n)
        (Diagram.wire .white ⊗ discards .white n))).trans
        (.tensor .white (Eqv.of_equation (.id_left _)) (swaps_one_discards n))).trans
        (Eqv.of_equation (.tensor_assoc (ids .white n) (discards .white n)
          (Diagram.wire .white))).symm
    have h5 : (Diagram.wire .white ⨾ Diagram.discard .white : Diagram S 1 0)
        ≋ Diagram.discard .white :=
      (Eqv.comp .white ids_one.symm (.refl _)).trans (Eqv.of_equation (.id_left _))
    have h6 : (((ids .white n ⊗ discards .white n) ⊗ Diagram.wire .white)
          ⊗ Diagram.discard .white : Diagram S (n + n + 1 + 1) (n + 0 + 1 + 0))
        ≋ ((ids .white n ⊗ discards .white n) ⊗ (Diagram.wire .white ⊗ Diagram.discard .white) :
          Diagram S (n + n + (1 + 1)) (n + 0 + (1 + 0))) :=
      Eqv.of_equation (.tensor_assoc (ids .white n ⊗ discards .white n) (Diagram.wire .white)
        (Diagram.discard .white))
    have h7 : C ⨾ ((ids .white n ⊗ discards .white n)
          ⊗ (Diagram.wire .white ⊗ Diagram.discard .white) :
            Diagram S (n + n + (1 + 1)) (n + 0 + (1 + 0)))
        ≋ ((copies .white n ⨾ (ids .white n ⊗ discards .white n))
          ⊗ (Diagram.copy .white ⨾ (Diagram.wire .white ⊗ Diagram.discard .white)) :
            Diagram S (n + 1) (n + 0 + (1 + 0))) :=
      Eqv.of_equation (.interchange (copies .white n) (Diagram.copy .white)
        (ids .white n ⊗ discards .white n) (Diagram.wire .white ⊗ Diagram.discard .white))
    exact ((((Eqv.comp .white (.refl _) hY').trans (Eqv.of_equation (.comp_assoc ..))).trans
      (.comp .white (.refl C) ((h1.trans (.tensor .white h2 h5)).trans h6))).trans h7).trans
      (.tensor .white ih (Eqv.of_equation .copy_counitality_right))

end DisCoLean.Peirce.Beta
