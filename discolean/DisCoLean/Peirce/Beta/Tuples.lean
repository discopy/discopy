import DisCoLean.Peirce.Beta.Wires

/-!
# Maps into `n` wires are tuples

The maps of NPR, `IsMap`, form a cartesian category (Proposition 4.4 of
Bonchi, Di Giorgio, Haydon and Sobociński, arXiv:2505.05306): the product of
`n` wires and one wire is `n + 1` wires, with the projections `init` and
`last`, and the pair of two maps is their tensor after a copy, `pair`.

`copies_init_last` is the law of a product on `n + 1` wires, read off the
definition of `copies`. It makes a map into `n + 1` wires the pair of its two
parts, `IsMap.eqv_pair`, and a map into `n` wires the tuple of its `n`
projections `proj`: two maps with the same projections are equal,
`IsMap.ext`. An equation between maps of many wires is then checked one wire
at a time, with no swap to move.

A map to no wire is the discard, `IsMap.eqv_discards`: no wire is the
terminal object.
-/

namespace DisCoLean.Peirce.Beta

open Diagram

variable {S : Signature}

namespace Diagram

/-- All but the last of `n + 1` wires. -/
def init (n : ℕ) : Diagram S (n + 1) n := ids .white n ⊗ discard .white

/-- The last of `n + 1` wires. -/
def last (n : ℕ) : Diagram S (n + 1) 1 := discards .white n ⊗ wire .white

/-- The pair of two relations: a copy, then one beside the other. -/
def pair {k n m} (f : Diagram S k n) (g : Diagram S k m) : Diagram S k (n + m) :=
  copies .white k ⨾ (f ⊗ g)

/-- The `i`-th of `n` wires. -/
def proj : (n : ℕ) → Fin n → Diagram S n 1
  | 0, i => i.elim0
  | n + 1, i => Fin.lastCases (last n) (fun j => init n ⨾ proj n j) i

@[simp] theorem proj_last (n : ℕ) :
    (proj (n + 1) (Fin.last n) : Diagram S (n + 1) 1) = last n := by
  simp [proj]

@[simp] theorem proj_castSucc (n : ℕ) (j : Fin n) :
    (proj (n + 1) j.castSucc : Diagram S (n + 1) 1) = init n ⨾ proj n j := by
  simp [proj]

end Diagram

namespace IsMap

/-- A map to no wire is the discard. -/
theorem eqv_discards {n} {f : Diagram S n 0} (hf : IsMap f) :
    f ≋ Diagram.discards .white n :=
  (Eqv.of_equation (.id_right f)).symm.trans hf.comp_discards

theorem init (n : ℕ) : IsMap (Diagram.init n : Diagram S (n + 1) n) :=
  (ids n).tensor discard

theorem last (n : ℕ) : IsMap (Diagram.last n : Diagram S (n + 1) 1) :=
  (discards n).tensor wire

/-- The pair of two maps is a map. -/
theorem pair {k n m} {f : Diagram S k n} {g : Diagram S k m} (hf : IsMap f) (hg : IsMap g) :
    IsMap (Diagram.pair f g) :=
  (copies k).comp (hf.tensor hg)

theorem proj : ∀ (n : ℕ) (i : Fin n), IsMap (Diagram.proj n i : Diagram S n 1)
  | 0, i => i.elim0
  | n + 1, i => by
    induction i using Fin.lastCases with
    | last => rw [Diagram.proj_last]; exact last n
    | cast j => rw [Diagram.proj_castSucc]; exact (init n).comp (proj n j)

end IsMap

/-! ## The product of `n` wires and one wire -/

/-- Copying `n + 1` wires, then all but the last of the first copy and the
last of the second, is the identity: `n + 1` wires are the product of `n`
wires and one. -/
theorem copies_init_last (n : ℕ) :
    copies .white (n + 1) ⨾ (init n ⊗ last n)
      ≋ (ids .white (n + 1) : Diagram S (n + 1) (n + 1)) := by
  -- the two projections, bracketed as the copies are
  have hY : (init n ⊗ last n : Diagram S (n + 1 + (n + 1)) (n + 1))
      ≋ Diagram.tensor .white (n := n + 1 + n) (m := n + 0 + 0) (n' := 1) (m' := 1)
          ((ids .white n ⊗ (Diagram.discard .white ⊗ discards .white n)).cast
            (Nat.add_assoc ..).symm (Nat.add_assoc ..).symm) (Diagram.wire .white) :=
    (Eqv.of_equation (.tensor_assoc (ids .white n ⊗ Diagram.discard .white) (discards .white n)
      (Diagram.wire .white))).symm.trans
      (.tensor .white (Eqv.of_equation (.tensor_assoc (ids .white n) (Diagram.discard .white)
        (discards .white n))) (.refl _))
  have h : n + (1 + n) + 1 = n + 1 + (n + 1) := by omega
  have hY' := (hY.cast h.symm rfl).trans (Eqv.of_eq (Diagram.cast_tensor_cast
    (Nat.add_assoc n 1 n).symm (Nat.add_assoc n 0 0).symm
    (ids .white n ⊗ (Diagram.discard .white ⊗ discards .white n)) (Diagram.wire .white)
    h.symm rfl))
  -- copying `n + 1` wires, as `copies` defines it
  let A : Diagram S (n + (n + 1)) (n + (1 + n)) := ids .white n ⊗ swaps .white n 1
  let B : Diagram S (n + (1 + n)) (n + (0 + 0)) :=
    ids .white n ⊗ (Diagram.discard .white ⊗ discards .white n)
  let C : Diagram S (n + 1) (n + n + 2) := copies .white n ⊗ Diagram.copy .white
  let M : Diagram S (n + n + 2) (n + (1 + n) + 1) :=
    Diagram.tensor .white (n := n + (n + 1)) (n' := 1) A (Diagram.wire .white)
  let N : Diagram S (n + (1 + n) + 1) (n + (0 + 0) + 1) :=
    Diagram.tensor .white (n := n + (1 + n)) (n' := 1) B (Diagram.wire .white)
  have hc : copies .white (n + 1) = (C ⨾ M).cast rfl h := rfl
  rw [hc, Diagram.cast_comp]
  have h1 : M ⨾ N ≋ ((A ⨾ B) ⊗ (Diagram.wire .white ⨾ Diagram.wire .white) :
      Diagram S (n + (n + 1) + 1) (n + (0 + 0) + 1)) :=
    Eqv.of_equation (.interchange A (Diagram.wire .white) B (Diagram.wire .white))
  -- both discard `n + 1` wires, however the swap moves them
  have h3 : (swaps .white n 1 ⨾ (Diagram.discard .white ⊗ discards .white n) :
        Diagram S (n + 1) (0 + 0))
      ≋ discards .white n ⊗ Diagram.discard .white :=
    ((IsMap.swaps n 1).comp (IsMap.discard.tensor (IsMap.discards n))).eqv_discards
  have h2 : A ⨾ B ≋ ((ids .white n ⊗ discards .white n) ⊗ Diagram.discard .white :
      Diagram S (n + n + 1) (n + 0 + 0)) :=
    ((Eqv.of_equation (.interchange (ids .white n) (swaps .white n 1) (ids .white n)
      (Diagram.discard .white ⊗ discards .white n))).trans
      (.tensor .white (Eqv.of_equation (.id_left _)) h3)).trans
      (Eqv.of_equation (.tensor_assoc (ids .white n) (discards .white n)
        (Diagram.discard .white))).symm
  have h5 : (Diagram.wire .white ⨾ Diagram.wire .white : Diagram S 1 1)
      ≋ Diagram.wire .white :=
    (Eqv.comp .white ids_one.symm (.refl _)).trans (Eqv.of_equation (.id_left _))
  have h6 : (((ids .white n ⊗ discards .white n) ⊗ Diagram.discard .white)
        ⊗ Diagram.wire .white : Diagram S (n + n + 1 + 1) (n + 0 + 0 + 1))
      ≋ ((ids .white n ⊗ discards .white n) ⊗ (Diagram.discard .white ⊗ Diagram.wire .white) :
        Diagram S (n + n + (1 + 1)) (n + 0 + (0 + 1))) :=
    Eqv.of_equation (.tensor_assoc (ids .white n ⊗ discards .white n) (Diagram.discard .white)
      (Diagram.wire .white))
  have h7 : C ⨾ ((ids .white n ⊗ discards .white n)
        ⊗ (Diagram.discard .white ⊗ Diagram.wire .white) :
          Diagram S (n + n + (1 + 1)) (n + 0 + (0 + 1)))
      ≋ ((copies .white n ⨾ (ids .white n ⊗ discards .white n))
        ⊗ (Diagram.copy .white ⨾ (Diagram.discard .white ⊗ Diagram.wire .white)) :
          Diagram S (n + 1) (n + 0 + (0 + 1))) :=
    Eqv.of_equation (.interchange (copies .white n) (Diagram.copy .white)
      (ids .white n ⊗ discards .white n) (Diagram.discard .white ⊗ Diagram.wire .white))
  exact ((((Eqv.comp .white (.refl _) hY').trans (Eqv.of_equation (.comp_assoc ..))).trans
    (.comp .white (.refl C) ((h1.trans (.tensor .white h2 h5)).trans h6))).trans h7).trans
    (.tensor .white (copies_discards n) (Eqv.of_equation .copy_counitality_left))

/-! ## Pairs and their projections -/

/-- All but the last wire of a pair is its first part, when the second is a
map. -/
theorem pair_init {k n} (f : Diagram S k n) {g : Diagram S k 1} (hg : IsMap g) :
    pair f g ⨾ init n ≋ f :=
  (Eqv.of_equation (.comp_assoc (copies .white k) (f ⊗ g) (init n))).trans <|
  (Eqv.comp .white (.refl (copies .white k)) <|
    (Eqv.of_equation (.interchange f g (ids .white n) (Diagram.discard .white))).trans <|
    (Eqv.tensor .white
      ((Eqv.of_equation (.id_right f)).trans (Eqv.of_equation (.id_left f)).symm)
      ((hg.comp IsMap.discard).eqv_discards.trans
        (Eqv.of_equation (.id_right (discards .white k))).symm)).trans
    (Eqv.of_equation (.interchange (ids .white k) (discards .white k) f
      (Diagram.unit .white))).symm).trans <|
  (Eqv.of_equation (.comp_assoc (copies .white k) (ids .white k ⊗ discards .white k)
    (f ⊗ Diagram.unit .white))).symm.trans <|
  (Eqv.comp .white (copies_discards k) (.refl (f ⊗ Diagram.unit .white))).trans <|
  (Eqv.of_equation (.id_left (f ⊗ Diagram.unit .white))).trans
    (Eqv.of_equation (.tensor_unit_right f))

/-- The last wire of a pair of maps is its second part. -/
theorem pair_last {k n} {f : Diagram S k n} {g : Diagram S k 1} (hf : IsMap f)
    (hg : IsMap g) : pair f g ⨾ last n ≋ g :=
  (Eqv.of_equation (.comp_assoc (copies .white k) (f ⊗ g) (last n))).trans <|
  (Eqv.comp .white (.refl (copies .white k)) <|
    (Eqv.of_equation (.interchange f g (discards .white n) (Diagram.wire .white))).trans <|
    (Eqv.tensor .white
      (hf.comp_discards.trans (hg.comp (IsMap.init 0)).eqv_discards.symm)
      (Eqv.comp .white (.refl g) ids_one.symm)).trans
    (Eqv.of_equation (.interchange g g (init 0) (last 0))).symm).trans <|
  (Eqv.of_equation (.comp_assoc (copies .white k) (g ⊗ g) (init 0 ⊗ last 0))).symm.trans <|
  (Eqv.comp .white hg.comp_copies.symm (.refl (init 0 ⊗ last 0))).trans <|
  (Eqv.of_equation (.comp_assoc g (copies .white 1) (init 0 ⊗ last 0))).trans <|
  (Eqv.comp .white (.refl g) (copies_init_last 0)).trans (Eqv.of_equation (.id_right g))

namespace IsMap

/-- A map into `n + 1` wires is the pair of its two parts. -/
theorem eqv_pair {k n} {h : Diagram S k (n + 1)} (hh : IsMap h) :
    h ≋ Diagram.pair (h ⨾ Diagram.init n) (h ⨾ Diagram.last n) :=
  (Eqv.of_equation (.id_right h)).symm.trans <|
  (Eqv.comp .white (.refl h) (copies_init_last n).symm).trans <|
  (Eqv.of_equation (.comp_assoc h (Diagram.copies .white (n + 1))
    (Diagram.init n ⊗ Diagram.last n))).symm.trans <|
  (Eqv.comp .white hh.comp_copies (.refl (Diagram.init n ⊗ Diagram.last n))).trans <|
  (Eqv.of_equation (.comp_assoc (Diagram.copies .white k) (h ⊗ h)
    (Diagram.init n ⊗ Diagram.last n))).trans <|
  Eqv.comp .white (.refl (Diagram.copies .white k))
    (Eqv.of_equation (.interchange h h (Diagram.init n) (Diagram.last n)))

/-- Two maps into `n + 1` wires with the same two parts are equal. -/
theorem ext_succ {k n} {h h' : Diagram S k (n + 1)} (hh : IsMap h) (hh' : IsMap h')
    (hi : h ⨾ Diagram.init n ≋ h' ⨾ Diagram.init n)
    (hl : h ⨾ Diagram.last n ≋ h' ⨾ Diagram.last n) : h ≋ h' :=
  (hh.eqv_pair.trans (Eqv.comp .white (.refl _) (Eqv.tensor .white hi hl))).trans
    hh'.eqv_pair.symm

/-- Two maps into `n` wires with the same projections are equal. -/
theorem ext : ∀ {n k} {h h' : Diagram S k n}, IsMap h → IsMap h' →
    (∀ i, h ⨾ Diagram.proj n i ≋ h' ⨾ Diagram.proj n i) → h ≋ h'
  | 0, _, _, _, hh, hh', _ => hh.eqv_discards.trans hh'.eqv_discards.symm
  | n + 1, _, h, h', hh, hh', hp => by
    refine hh.ext_succ hh' (ext (hh.comp (init n)) (hh'.comp (init n)) fun j => ?_) ?_
    · have hj := hp j.castSucc
      rw [Diagram.proj_castSucc] at hj
      exact ((Eqv.of_equation (.comp_assoc ..)).trans hj).trans
        (Eqv.of_equation (.comp_assoc ..)).symm
    · simpa using hp (Fin.last n)

end IsMap

end DisCoLean.Peirce.Beta
