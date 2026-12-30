import DisCoLean.Peirce.Beta.Tuples

/-!
# The product of `n` wires and `m` wires

`fst n m` and `snd n m` are the first `n` and the last `m` of `n + m` wires:
an identity beside a discard. `snd` lands in `0 + m` wires, so it carries the
one cast of this file.

`copies_snd` is the left counit law of `n` wires, `copy_counitality_left` on
one: copying, then discarding the first copy, is the identity. It is a map
into `n` wires, so it is checked on its two parts, `IsMap.ext_succ`, with no
swap to move, unlike the right counit `copies_discards`.

With both counits the conjunction of two relations is below each of them,
`conj_le_left` and `conj_le_right`: with `le_conj` it is their meet.

`copies_fst_snd`: `n + m` wires are the product of `n` wires and `m`
(Proposition 4.4 of Bonchi, Di Giorgio, Haydon and Sobociński,
arXiv:2401.07055), by induction on `m` from `copies_init_last`. So a tensor
is a pair, `tensor_eqv_pair`, a pair of maps has its two parts back,
`pair_fst` and `pair_snd`, and a map into `n + m` wires is the pair of its
two parts, `IsMap.eqv_pair_fst_snd`.
-/

namespace DisCoLean.Peirce.Beta

open Diagram

variable {S : Signature}

/-! ## Casts -/

theorem Diagram.cast_cast {n m n' m' n'' m''} (h : n = n') (h' : m = m') (k : n' = n'')
    (k' : m' = m'') (d : Diagram S n m) :
    (d.cast h h').cast k k' = d.cast (h.trans k) (h'.trans k') := by
  subst h; subst h'; subst k; subst k'; rfl

theorem Diagram.comp_cast {n m k k'} (h : k = k') (x : Diagram S n m) (y : Diagram S m k) :
    x ⨾ y.cast rfl h = (x ⨾ y).cast rfl h := by
  subst h; rfl

namespace Diagram

/-- The first `n` of `n + m` wires. -/
def fst (n m : ℕ) : Diagram S (n + m) n := ids .white n ⊗ discards .white m

/-- The last `m` of `n + m` wires. -/
def snd (n m : ℕ) : Diagram S (n + m) m :=
  (discards .white n ⊗ ids .white m).cast rfl (Nat.zero_add m)

end Diagram

namespace IsMap

theorem fst (n m : ℕ) : IsMap (Diagram.fst n m : Diagram S (n + m) n) :=
  (ids n).tensor (discards m)

theorem snd (n m : ℕ) : IsMap (Diagram.snd n m : Diagram S (n + m) m) :=
  ((discards n).tensor (ids m)).cast rfl (Nat.zero_add m)

/-- Copying, then discarding the first copy before a map into one wire, is
the map. -/
theorem copies_discards_left {k} {g : Diagram S k 1} (hg : IsMap g) :
    Diagram.copies .white k ⨾ (Diagram.discards .white k ⊗ g) ≋ g :=
  (Eqv.of_equation (.id_right
    (Diagram.copies .white k ⨾ (Diagram.discards .white k ⊗ g)))).symm.trans
    (pair_last (discards k) hg)

/-- Copying, then discarding the first copy before a map, is the map after
the same on its wires. -/
theorem copies_discards_comp {j k} {g : Diagram S j k} (hg : IsMap g) :
    Diagram.copies .white j ⨾ (Diagram.discards .white j ⊗ g)
      ≋ g ⨾ (Diagram.copies .white k ⨾ (Diagram.discards .white k ⊗ Diagram.ids .white k)) :=
  (Eqv.comp .white (.refl (Diagram.copies .white j)) <|
    (Eqv.tensor .white hg.comp_discards.symm (Eqv.of_equation (.id_right g)).symm).trans
    (Eqv.of_equation (.interchange g g (Diagram.discards .white k)
      (Diagram.ids .white k))).symm).trans <|
  (Eqv.of_equation (.comp_assoc (Diagram.copies .white j) (g ⊗ g)
    (Diagram.discards .white k ⊗ Diagram.ids .white k))).symm.trans <|
  (Eqv.comp .white hg.comp_copies.symm (.refl _)).trans
    (Eqv.of_equation (.comp_assoc g (Diagram.copies .white k)
      (Diagram.discards .white k ⊗ Diagram.ids .white k)))

end IsMap

/-- The last `m` wires, then a relation: the relation beside a discard. -/
theorem snd_comp {n m j} (e : Diagram S m j) :
    snd n m ⨾ e ≋ (discards .white n ⊗ e).cast rfl (Nat.zero_add j) := by
  have h1 : (snd n m ⨾ e : Diagram S (n + m) j)
      = ((discards .white n ⊗ ids .white m)
          ⨾ e.cast (Nat.zero_add m).symm (Nat.zero_add j).symm).cast rfl (Nat.zero_add j) := by
    rw [snd, Diagram.cast_comp, ← Diagram.comp_cast, Diagram.cast_cast]
  rw [h1]
  exact Eqv.cast rfl _
    (((Eqv.comp .white (.refl _) (Eqv.of_equation (.tensor_unit_left e)).symm).trans
      (Eqv.of_equation (.interchange (discards .white n) (ids .white m)
        (Diagram.unit .white) e))).trans
      (.tensor .white (Eqv.of_equation (.id_right _)) (Eqv.of_equation (.id_left e))))

/-! ## The left counit of `n` wires -/

/-- Copying `n` wires then discarding the first copy is the identity:
`copy_counitality_left` on `n` wires. -/
theorem copies_snd : ∀ k : ℕ, copies .white k ⨾ snd k k ≋ (ids .white k : Diagram S k k)
  | 0 => ((IsMap.copies 0).comp (IsMap.snd 0 0)).eqv_discards
  | k + 1 => by
    have ih : copies .white k ⨾ snd k k ≋ (ids .white k : Diagram S k k) := copies_snd k
    refine ((IsMap.copies (k + 1)).comp (IsMap.snd (k + 1) (k + 1))).ext_succ
      (IsMap.ids (k + 1)) ?_ ?_
    · -- all but the last wire
      have h1 : (copies .white (k + 1)
            ⨾ (discards .white (k + 1) ⊗ init k).cast rfl (Nat.zero_add k) : Diagram S (k + 1) k)
          ≋ init k ⨾ (copies .white k ⨾ snd k k) := by
        rw [snd, Diagram.comp_cast, Diagram.comp_cast, Diagram.comp_cast]
        exact Eqv.cast rfl _ (IsMap.init k).copies_discards_comp
      exact (((Eqv.of_equation (.comp_assoc ..)).trans
        (Eqv.comp .white (.refl _) (snd_comp (init k)))).trans h1).trans
        (((Eqv.comp .white (.refl _) ih).trans (Eqv.of_equation (.id_right _))).trans
          (Eqv.of_equation (.id_left _)).symm)
    · -- the last wire
      exact (((Eqv.of_equation (.comp_assoc ..)).trans
        (Eqv.comp .white (.refl _) (snd_comp (last k)))).trans
        (IsMap.last k).copies_discards_left).trans (Eqv.of_equation (.id_left _)).symm

/-! ## The conjunction is a meet -/

/-- A tensor, then its first wires: at most the first relation. -/
theorem tensor_fst_le {n m n' m'} (a : Diagram S n m) (b : Diagram S n' m') :
    (a ⊗ b) ⨾ fst m m' ≲ fst n n' ⨾ a :=
  calc (a ⊗ b) ⨾ fst m m' ≲ (a ⨾ ids .white m) ⊗ (b ⨾ discards .white m') :=
        .equation (.interchange a b (ids .white m) (discards .white m'))
    _ ≲ (ids .white n ⨾ a) ⊗ (discards .white n' ⨾ Diagram.unit .white) :=
      .tensor .white ((Eqv.of_equation (.id_right a)).trans (Eqv.of_equation (.id_left a)).symm).1
        ((Derives.inequation (.discarding b)).trans
          (.equation_symm (.id_right (discards .white n'))))
    _ ≲ fst n n' ⨾ (a ⊗ Diagram.unit .white) :=
      .equation_symm (.interchange (ids .white n) (discards .white n') a (Diagram.unit .white))
    _ ≲ fst n n' ⨾ a := .comp_right .white _ (.equation (.tensor_unit_right a))

/-- A tensor, then its last wires: at most the second relation. -/
theorem tensor_snd_le {n m n' m'} (a : Diagram S n m) (b : Diagram S n' m') :
    (a ⊗ b) ⨾ snd m m' ≲ snd n n' ⨾ b := by
  have h1 : ((a ⊗ b) ⨾ snd m m' : Diagram S (n + n') m')
      = ((a ⊗ b) ⨾ (discards .white m ⊗ ids .white m')).cast rfl (Nat.zero_add m') := by
    rw [snd, Diagram.comp_cast]
  rw [h1]
  exact (Derives.cast rfl _
    ((Derives.equation (.interchange a b (discards .white m) (ids .white m'))).trans
      (.tensor .white (.inequation (.discarding a)) (.equation (.id_right b))))).trans
    (snd_comp b).2

/-- The conjunction of two relations is in the first. -/
theorem conj_le_left {n m} (a b : Diagram S n m) : conj a b ≲ a :=
  calc conj a b ≲ (copies .white n ⨾ (a ⊗ b)) ⨾ fst m m :=
        .comp_right .white _ ((Derives.equation_symm (.id_right _)).trans
          ((IsMap.copies m).le_comp_iff.1 (copies_discards m).2))
    _ ≲ copies .white n ⨾ ((a ⊗ b) ⨾ fst m m) := .equation (.comp_assoc ..)
    _ ≲ copies .white n ⨾ (fst n n ⨾ a) := .comp_right .white _ (tensor_fst_le a b)
    _ ≲ (copies .white n ⨾ fst n n) ⨾ a := .equation_symm (.comp_assoc ..)
    _ ≲ ids .white n ⨾ a := .comp_left .white (copies_discards n).1 a
    _ ≲ a := .equation (.id_left a)

/-- The conjunction of two relations is in the second. -/
theorem conj_le_right {n m} (a b : Diagram S n m) : conj a b ≲ b :=
  calc conj a b ≲ (copies .white n ⨾ (a ⊗ b)) ⨾ snd m m :=
        .comp_right .white _ ((Derives.equation_symm (.id_right _)).trans
          ((IsMap.copies m).le_comp_iff.1 (copies_snd m).2))
    _ ≲ copies .white n ⨾ ((a ⊗ b) ⨾ snd m m) := .equation (.comp_assoc ..)
    _ ≲ copies .white n ⨾ (snd n n ⨾ b) := .comp_right .white _ (tensor_snd_le a b)
    _ ≲ (copies .white n ⨾ snd n n) ⨾ b := .equation_symm (.comp_assoc ..)
    _ ≲ ids .white n ⨾ b := .comp_left .white (copies_snd n).1 b
    _ ≲ b := .equation (.id_left b)

/-! ## The product of `n` wires and `m` wires -/

/-- All but the last wire, then a relation: the relation beside a discard. -/
theorem init_comp {a b} (x : Diagram S a b) : init a ⨾ x ≋ x ⊗ Diagram.discard .white :=
  ((Eqv.comp .white (.refl (init a)) (Eqv.of_equation (.tensor_unit_right x)).symm).trans
    (Eqv.of_equation (.interchange (ids .white a) (Diagram.discard .white) x
      (Diagram.unit .white)))).trans
    (.tensor .white (Eqv.of_equation (.id_left x)) (Eqv.of_equation (.id_right _)))

/-- All but the last of `n + (m + 1)` wires. -/
theorem init_add (n m : ℕ) :
    (init (n + m) : Diagram S (n + (m + 1)) (n + m))
      ≋ Diagram.tensor .white (n := n) (n' := m + 1) (ids .white n) (init m) :=
  (Eqv.tensor .white (ids_tensor n m) (.refl (Diagram.discard .white))).trans
    (Eqv.of_equation (.tensor_assoc (ids .white n) (ids .white m) (Diagram.discard .white)))

/-- The last of `n + (m + 1)` wires. -/
theorem last_add (n m : ℕ) :
    (last (n + m) : Diagram S (n + (m + 1)) 1)
      ≋ Diagram.tensor .white (n := n) (n' := m + 1) (discards .white n) (last m) :=
  (Eqv.tensor .white ((IsMap.discards n).tensor (IsMap.discards m)).eqv_discards.symm
    (.refl (Diagram.wire .white))).trans
    (Eqv.of_equation (.tensor_assoc (discards .white n) (discards .white m)
      (Diagram.wire .white)))

/-- The first `n` of `n + (m + 1)` wires are among all but the last. -/
theorem fst_succ (n m : ℕ) :
    (fst n (m + 1) : Diagram S (n + (m + 1)) n) ≋ init (n + m) ⨾ fst n m :=
  ((init_comp (fst n m)).trans
    (Eqv.of_equation (.tensor_assoc (ids .white n) (discards .white m)
      (Diagram.discard .white)))).symm

/-- All but the last of the last `m + 1` wires. -/
theorem snd_init (n m : ℕ) :
    (snd n (m + 1) ⨾ init m : Diagram S (n + (m + 1)) m) ≋ init (n + m) ⨾ snd n m := by
  have h1 : (init (n + m) ⨾ snd n m : Diagram S (n + (m + 1)) m)
      = (init (n + m) ⨾ (discards .white n ⊗ ids .white m)).cast rfl (Nat.zero_add m) := by
    rw [snd, Diagram.comp_cast]
  rw [h1]
  exact (snd_comp (init m)).trans (Eqv.cast rfl _
    ((Eqv.of_equation (.tensor_assoc (discards .white n) (ids .white m)
      (Diagram.discard .white))).symm.trans
      (init_comp (discards .white n ⊗ ids .white m)).symm))

/-- The last of the last `m + 1` wires. -/
theorem snd_last (n m : ℕ) :
    (snd n (m + 1) ⨾ last m : Diagram S (n + (m + 1)) 1) ≋ last (n + m) :=
  (snd_comp (last m)).trans (last_add n m).symm

/-- Copying `n + m` wires, then the first `n` of the first copy and the last
`m` of the second, is the identity: `n + m` wires are the product of `n`
wires and `m`. -/
theorem copies_fst_snd (n : ℕ) : ∀ m : ℕ,
    copies .white (n + m) ⨾ (fst n m ⊗ snd n m) ≋ (ids .white (n + m) : Diagram S (n + m) (n + m))
  | 0 => by
    have h1 : (snd n 0 : Diagram S n 0) ≋ discards .white n := (IsMap.snd n 0).eqv_discards
    exact (Eqv.comp .white (.refl _) (Eqv.tensor .white
      (Eqv.of_equation (.tensor_unit_right (ids .white n))) h1)).trans (copies_discards n)
  | m + 1 => by
    have ih : copies .white (n + m) ⨾ (fst n m ⊗ snd n m)
        ≋ (ids .white (n + m) : Diagram S (n + m) (n + m)) := copies_fst_snd n m
    refine ((IsMap.copies (n + (m + 1))).comp
      ((IsMap.fst n (m + 1)).tensor (IsMap.snd n (m + 1)))).ext_succ (IsMap.ids (n + m + 1)) ?_ ?_
    · -- all but the last wire
      have h1 : ((fst n (m + 1) ⊗ snd n (m + 1)) ⨾ init (n + m) :
            Diagram S (n + (m + 1) + (n + (m + 1))) (n + m))
          ≋ (init (n + m) ⊗ init (n + m)) ⨾ (fst n m ⊗ snd n m) :=
        ((Eqv.comp .white (.refl _) (init_add n m)).trans
          (Eqv.of_equation (.interchange (fst n (m + 1)) (snd n (m + 1)) (ids .white n)
            (init m)))).trans
          ((Eqv.tensor .white ((Eqv.of_equation (.id_right _)).trans (fst_succ n m))
            (snd_init n m)).trans
            (Eqv.of_equation (.interchange (init (n + m)) (init (n + m)) (fst n m)
              (snd n m))).symm)
      exact ((Eqv.of_equation (.comp_assoc ..)).trans (Eqv.comp .white (.refl _) h1)).trans <|
        (Eqv.of_equation (.comp_assoc ..)).symm.trans <|
        (Eqv.comp .white (IsMap.init (n + m)).comp_copies.symm (.refl _)).trans <|
        (Eqv.of_equation (.comp_assoc ..)).trans <|
        (Eqv.comp .white (.refl _) ih).trans <|
        (Eqv.of_equation (.id_right _)).trans (Eqv.of_equation (.id_left _)).symm
    · -- the last wire
      have h1 : ((fst n (m + 1) ⊗ snd n (m + 1)) ⨾ last (n + m) :
            Diagram S (n + (m + 1) + (n + (m + 1))) 1)
          ≋ discards .white (n + (m + 1)) ⊗ last (n + m) :=
        ((Eqv.comp .white (.refl _) (last_add n m)).trans
          (Eqv.of_equation (.interchange (fst n (m + 1)) (snd n (m + 1)) (discards .white n)
            (last m)))).trans
          (Eqv.tensor .white ((IsMap.fst n (m + 1)).comp (IsMap.discards n)).eqv_discards
            (snd_last n m))
      exact (((Eqv.of_equation (.comp_assoc ..)).trans (Eqv.comp .white (.refl _) h1)).trans
        (IsMap.last (n + m)).copies_discards_left).trans (Eqv.of_equation (.id_left _)).symm

/-! ## Pairs and tensors -/

/-- A tensor is a pair: each relation after its own wires. -/
theorem tensor_eqv_pair {n m n' m'} (d : Diagram S n m) (e : Diagram S n' m') :
    d ⊗ e ≋ pair (fst n n' ⨾ d) (snd n n' ⨾ e) :=
  ((Eqv.of_equation (.id_left (d ⊗ e))).symm.trans
    (Eqv.comp .white (copies_fst_snd n n').symm (.refl (d ⊗ e)))).trans <|
  (Eqv.of_equation (.comp_assoc ..)).trans
    (Eqv.comp .white (.refl _) (Eqv.of_equation (.interchange (fst n n') (snd n n') d e)))

/-- The first wires of a pair are its first part, when the second is a map. -/
theorem pair_fst {k n m} (f : Diagram S k n) {g : Diagram S k m} (hg : IsMap g) :
    pair f g ⨾ fst n m ≋ f :=
  (Eqv.of_equation (.comp_assoc (copies .white k) (f ⊗ g) (fst n m))).trans <|
  (Eqv.comp .white (.refl (copies .white k)) <|
    (Eqv.of_equation (.interchange f g (ids .white n) (discards .white m))).trans <|
    (Eqv.tensor .white
      ((Eqv.of_equation (.id_right f)).trans (Eqv.of_equation (.id_left f)).symm)
      (hg.comp_discards.trans (Eqv.of_equation (.id_right (discards .white k))).symm)).trans
    (Eqv.of_equation (.interchange (ids .white k) (discards .white k) f
      (Diagram.unit .white))).symm).trans <|
  (Eqv.of_equation (.comp_assoc (copies .white k) (ids .white k ⊗ discards .white k)
    (f ⊗ Diagram.unit .white))).symm.trans <|
  (Eqv.comp .white (copies_discards k) (.refl (f ⊗ Diagram.unit .white))).trans <|
  (Eqv.of_equation (.id_left (f ⊗ Diagram.unit .white))).trans
    (Eqv.of_equation (.tensor_unit_right f))

/-- The last wires of a pair are its second part, when the first is a map. -/
theorem pair_snd {k n m} {f : Diagram S k n} (hf : IsMap f) (g : Diagram S k m) :
    pair f g ⨾ snd n m ≋ g := by
  have h1 : ((f ⊗ g) ⨾ snd n m : Diagram S (k + k) m) ≋ snd k k ⨾ g := by
    have h2 : ((f ⊗ g) ⨾ snd n m : Diagram S (k + k) m)
        = ((f ⊗ g) ⨾ (discards .white n ⊗ ids .white m)).cast rfl (Nat.zero_add m) := by
      rw [snd, Diagram.comp_cast]
    rw [h2]
    exact (Eqv.cast rfl _
      ((Eqv.of_equation (.interchange f g (discards .white n) (ids .white m))).trans
        (.tensor .white hf.comp_discards (Eqv.of_equation (.id_right g))))).trans
      (snd_comp g).symm
  exact ((Eqv.of_equation (.comp_assoc ..)).trans (Eqv.comp .white (.refl _) h1)).trans <|
    (Eqv.of_equation (.comp_assoc ..)).symm.trans <|
    (Eqv.comp .white (copies_snd k) (.refl g)).trans (Eqv.of_equation (.id_left g))

/-- A map into `n + m` wires is the pair of its first and last wires. -/
theorem IsMap.eqv_pair_fst_snd {k n m} {h : Diagram S k (n + m)} (hh : IsMap h) :
    h ≋ Diagram.pair (h ⨾ Diagram.fst n m) (h ⨾ Diagram.snd n m) :=
  (Eqv.of_equation (.id_right h)).symm.trans <|
  (Eqv.comp .white (.refl h) (copies_fst_snd n m).symm).trans <|
  (Eqv.of_equation (.comp_assoc h (Diagram.copies .white (n + m))
    (Diagram.fst n m ⊗ Diagram.snd n m))).symm.trans <|
  (Eqv.comp .white hh.comp_copies (.refl (Diagram.fst n m ⊗ Diagram.snd n m))).trans <|
  (Eqv.of_equation (.comp_assoc (Diagram.copies .white k) (h ⊗ h)
    (Diagram.fst n m ⊗ Diagram.snd n m))).trans <|
  Eqv.comp .white (.refl (Diagram.copies .white k))
    (Eqv.of_equation (.interchange h h (Diagram.fst n m) (Diagram.snd n m)))

end DisCoLean.Peirce.Beta
