import DisCoLean.Peirce.Beta.Equality

/-!
# The graph of a relation

The equality of a relation `r` and a map `l`, the predicate `pair r l ⨾ cups m`,
is the greatest predicate under which the map is in the relation: the graph
of `r` when `l` is a projection. `le_pair_cups` is one half, for any
predicate, and `guard_pair_cups_comp_le` the other.

The lax naturality of the copy, `Inequation.copying`, bounds a
relation from above only, so this half needs one fact of tensors:
`copies_fst_ids`, the copy of `b + N` wires with the first `b` of its first
copy is `copies b ⊗ ids N`, up to the associativity of the wires. A relation
beside the `b` wires kept goes through it by the interchange law,
`copies_fst_ids_comp`, and so through a guard, `guard_tensor_fst`.

So a relation below a map is the map guarded by the domain of the relation,
`eqv_guard_dom_comp`, and a coreflexive is the guard of its domain,
`eqv_guard_dom`.
-/

namespace DisCoLean.Peirce.Beta

open Diagram

variable {S : Signature}

/-! ## Casts and associativity -/

/-- Casts of the wires between two diagrams cancel. -/
theorem Diagram.cast_comp_cast {n m m' k k'} (h : m = m') (h' : k = k') (x : Diagram S n m)
    (y : Diagram S m k) : x.cast rfl h ⨾ y.cast h h' = (x ⨾ y).cast rfl h' := by
  subst h; subst h'; rfl

/-- A cast of the wires out of the left of a tensor. -/
theorem Diagram.tensor_cast_left {a b b' c d} (h : b = b') (z : Diagram S a b)
    (w : Diagram S c d) (k : b + d = b' + d) : (z ⊗ w).cast rfl k = z.cast rfl h ⊗ w := by
  subst h; rfl

/-- The associativity of the tensor, with the cast on the left. -/
theorem tensor_assoc' {n m n' m' n'' m''} (d : Diagram S n m) (e : Diagram S n' m')
    (f : Diagram S n'' m'') :
    ((d ⊗ e) ⊗ f).cast (Nat.add_assoc ..) (Nat.add_assoc ..) ≋ d ⊗ (e ⊗ f) := by
  have h := Eqv.cast (Nat.add_assoc n n' n'') (Nat.add_assoc m m' m'')
    (Eqv.of_equation (Equation.tensor_assoc d e f))
  rw [Diagram.cast_cast] at h
  exact h

/-- Discarding `m + k` wires is discarding `m` and discarding `k`. -/
theorem discards_add (m k : ℕ) :
    (discards .white (m + k) : Diagram S (m + k) 0) ≋ discards .white m ⊗ discards .white k :=
  ((IsMap.discards m).tensor (IsMap.discards k)).eqv_discards.symm

/-! ## Copying the wires that are kept -/

/-- A copy of `b` wires beside `N` wires, then the first `b` of the three
groups: the first `b` of `b + N` wires. -/
theorem assoc_fst (b N : ℕ) :
    (copies .white b ⊗ ids .white N).cast rfl (Nat.add_assoc b b N) ⨾ fst b (b + N)
      ≋ (fst b N : Diagram S (b + N) b) := by
  have h1 : (fst b (b + N) : Diagram S (b + (b + N)) b)
      ≋ ((ids .white b ⊗ discards .white b) ⊗ discards .white N).cast
        (Nat.add_assoc b b N) (Nat.add_assoc b 0 0) :=
    (Eqv.tensor .white (.refl _) (discards_add b N)).trans (tensor_assoc' _ _ _).symm
  have h2 : (copies .white b ⊗ ids .white N)
        ⨾ ((ids .white b ⊗ discards .white b) ⊗ discards .white N)
      ≋ (fst b N : Diagram S (b + N) b) :=
    (Eqv.of_equation (.interchange ..)).trans
      (Eqv.tensor .white (copies_discards b) (Eqv.of_equation (.id_left _)))
  have h3 := Eqv.comp .white (.refl ((copies .white b ⊗ ids .white N).cast rfl
    (Nat.add_assoc b b N))) h1
  rw [Diagram.cast_comp_cast] at h3
  exact h3.trans (Eqv.cast rfl (Nat.add_assoc b 0 0) h2)

/-- A copy of `b` wires beside `N` wires, then the last two of the three
groups: the `b + N` wires. -/
theorem assoc_snd (b N : ℕ) :
    (copies .white b ⊗ ids .white N).cast rfl (Nat.add_assoc b b N) ⨾ snd b (b + N)
      ≋ (ids .white (b + N) : Diagram S (b + N) (b + N)) := by
  have h1 : (discards .white b ⊗ ids .white (b + N) : Diagram S (b + (b + N)) (0 + (b + N)))
      ≋ ((discards .white b ⊗ ids .white b) ⊗ ids .white N).cast
        (Nat.add_assoc b b N) (Nat.add_assoc 0 b N) :=
    (Eqv.tensor .white (.refl _) (ids_tensor b N)).trans (tensor_assoc' _ _ _).symm
  have h2 : (snd b (b + N) : Diagram S (b + (b + N)) (b + N))
      ≋ ((discards .white b ⊗ ids .white b) ⊗ ids .white N).cast (Nat.add_assoc b b N)
        ((Nat.add_assoc 0 b N).trans (Nat.zero_add (b + N))) := by
    have := Eqv.cast rfl (Nat.zero_add (b + N)) h1
    rwa [Diagram.cast_cast] at this
  have h3 : ((copies .white b ⊗ ids .white N)
        ⨾ ((discards .white b ⊗ ids .white b) ⊗ ids .white N) : Diagram S (b + N) (0 + b + N))
      ≋ (copies .white b ⨾ (discards .white b ⊗ ids .white b)) ⊗ ids .white N :=
    (Eqv.of_equation (.interchange ..)).trans
      (Eqv.tensor .white (.refl _) (Eqv.of_equation (.id_left _)))
  have h4 : (copies .white b ⨾ (discards .white b ⊗ ids .white b)).cast rfl (Nat.zero_add b)
      ≋ (ids .white b : Diagram S b b) := by
    have := copies_snd (S := S) b
    rwa [snd, Diagram.comp_cast] at this
  have h5 := Eqv.comp .white (.refl ((copies .white b ⊗ ids .white N).cast rfl
    (Nat.add_assoc b b N))) h2
  rw [Diagram.cast_comp_cast] at h5
  have h6 := h5.trans (Eqv.cast rfl _ h3)
  rw [Diagram.tensor_cast_left (Nat.zero_add b)] at h6
  exact h6.trans ((Eqv.tensor .white h4 (.refl _)).trans (ids_tensor b N).symm)

/-- The copy of `b + N` wires with the first `b` of the first copy is the copy
of the `b` wires beside the `N` others, up to associativity. -/
theorem copies_fst_ids (b N : ℕ) :
    (copies .white (b + N) ⨾ (fst b N ⊗ ids .white (b + N)) : Diagram S (b + N) (b + (b + N)))
      ≋ (copies .white b ⊗ ids .white N).cast rfl (Nat.add_assoc b b N) :=
  ((IsMap.copies _).comp ((IsMap.fst b N).tensor (IsMap.ids _))).ext_add
    (((IsMap.copies b).tensor (IsMap.ids N)).cast rfl _)
    ((pair_fst (fst b N) (IsMap.ids _)).trans (assoc_fst b N).symm)
    ((pair_snd (IsMap.fst b N) (ids .white (b + N))).trans (assoc_snd b N).symm)

/-- A relation beside the wires that are kept goes through their copy. -/
theorem copies_fst_ids_comp {N m} (b : ℕ) (a : Diagram S N m) :
    (copies .white (b + N) ⨾ (fst b N ⊗ ids .white (b + N)))
        ⨾ (ids .white b ⊗ (ids .white b ⊗ a))
      ≋ (ids .white b ⊗ a) ⨾ (copies .white (b + m) ⨾ (fst b m ⊗ ids .white (b + m))) := by
  have hl : (copies .white b ⊗ ids .white N).cast rfl (Nat.add_assoc b b N)
        ⨾ (ids .white b ⊗ (ids .white b ⊗ a))
      ≋ (copies .white b ⊗ a).cast rfl (Nat.add_assoc b b m) := by
    have h1 : (ids .white b ⊗ (ids .white b ⊗ a) : Diagram S (b + (b + N)) (b + (b + m)))
        ≋ ((ids .white b ⊗ ids .white b) ⊗ a).cast (Nat.add_assoc b b N)
          (Nat.add_assoc b b m) := (tensor_assoc' _ _ _).symm
    have h2 : (copies .white b ⊗ ids .white N) ⨾ ((ids .white b ⊗ ids .white b) ⊗ a)
        ≋ copies .white b ⊗ a :=
      (Eqv.of_equation (.interchange ..)).trans (Eqv.tensor .white
        ((Eqv.comp .white (.refl _) (ids_tensor b b).symm).trans
          (Eqv.of_equation (.id_right _)))
        (Eqv.of_equation (.id_left _)))
    have h3 := Eqv.comp .white (.refl ((copies .white b ⊗ ids .white N).cast rfl
      (Nat.add_assoc b b N))) h1
    rw [Diagram.cast_comp_cast] at h3
    exact h3.trans (Eqv.cast rfl _ h2)
  have hr : (ids .white b ⊗ a) ⨾ (copies .white b ⊗ ids .white m).cast rfl (Nat.add_assoc b b m)
      ≋ (copies .white b ⊗ a).cast rfl (Nat.add_assoc b b m) := by
    rw [Diagram.comp_cast]
    exact Eqv.cast rfl _ ((Eqv.of_equation (.interchange ..)).trans (Eqv.tensor .white
      (Eqv.of_equation (.id_left _)) (Eqv.of_equation (.id_right _))))
  exact (Eqv.comp .white (copies_fst_ids b N) (.refl _)).trans <| hl.trans <| hr.symm.trans
    (Eqv.comp .white (.refl _) (copies_fst_ids b m).symm)

/-! ## The graph of a relation -/

/-- The guard of a predicate pulled back along a relation beside wires that
are kept, then those wires: the relation, the guard of the predicate, then
the wires. -/
theorem guard_tensor_fst {N m b} (a : Diagram S N m) (E : Diagram S (b + m) 0) :
    guard ((ids .white b ⊗ a) ⨾ E) ⨾ fst b N ≋ (ids .white b ⊗ a) ⨾ (guard E ⨾ fst b m) := by
  have key : ∀ (k : ℕ) (P : Diagram S (b + k) 0), guard P ⨾ fst b k
      ≋ (copies .white (b + k) ⨾ (fst b k ⊗ ids .white (b + k))) ⨾ (ids .white b ⊗ P) :=
    fun k P => (guard_comp P (fst b k)).trans <|
      (Eqv.comp .white (.refl _) ((Eqv.of_equation (.interchange ..)).trans
        (Eqv.tensor .white (Eqv.of_equation (.id_right _))
          (Eqv.of_equation (.id_left _)))).symm).trans
      (Eqv.of_equation (.comp_assoc ..)).symm
  have split : (ids .white b ⊗ ((ids .white b ⊗ a) ⨾ E) : Diagram S (b + (b + N)) b)
      ≋ (ids .white b ⊗ (ids .white b ⊗ a)) ⨾ (ids .white b ⊗ E) :=
    ((Eqv.of_equation (.interchange ..)).trans
      (Eqv.tensor .white (Eqv.of_equation (.id_left _)) (.refl _))).symm
  exact (key N _).trans <| (Eqv.comp .white (.refl _) split).trans <|
    (Eqv.of_equation (.comp_assoc ..)).symm.trans <|
    (Eqv.comp .white (copies_fst_ids_comp b a) (.refl _)).trans <|
    (Eqv.of_equation (.comp_assoc ..)).trans (Eqv.comp .white (.refl _) (key m E).symm)

/-- A map is in a relation under their equality. With `le_pair_cups`, the
equality `pair r l ⨾ cups m` is the greatest predicate under which it is. -/
theorem guard_pair_cups_comp_le {N m} (r : Diagram S N m) {l : Diagram S N m} (hl : IsMap l) :
    guard (pair r l ⨾ cups .white m) ⨾ l ≲ r := by
  have hu : IsMap (pair l (ids .white N)) := hl.pair (IsMap.ids N)
  have h1 : pair l r ≋ pair l (ids .white N) ⨾ (ids .white m ⊗ r) :=
    ((Eqv.of_equation (.comp_assoc ..)).trans (Eqv.comp .white (.refl _)
      ((Eqv.of_equation (.interchange ..)).trans (Eqv.tensor .white
        (Eqv.of_equation (.id_right _)) (Eqv.of_equation (.id_left _)))))).symm
  have h2 : pair r l ⨾ cups .white m
      ≲ pair l (ids .white N) ⨾ ((ids .white m ⊗ r) ⨾ cups .white m) :=
    (pair_cups_comm r l).trans <| (Derives.comp_left .white h1.1 _).trans
      (.equation (.comp_assoc ..))
  have h3 : guard ((ids .white m ⊗ r) ⨾ cups .white m) ⨾ fst m N ≲ snd m N ⨾ r :=
    (guard_tensor_fst r (cups .white m)).1.trans <|
      (Derives.comp_right .white _ (leibniz m)).trans (tensor_snd_le _ r)
  calc guard (pair r l ⨾ cups .white m) ⨾ l
      ≲ guard (pair l (ids .white N) ⨾ ((ids .white m ⊗ r) ⨾ cups .white m))
          ⨾ (pair l (ids .white N) ⨾ fst m N) :=
        .comp .white (Derives.guard h2) (pair_fst l (IsMap.ids N)).2
    _ ≲ (guard (pair l (ids .white N) ⨾ ((ids .white m ⊗ r) ⨾ cups .white m))
          ⨾ pair l (ids .white N)) ⨾ fst m N := .equation_symm (.comp_assoc ..)
    _ ≲ (pair l (ids .white N) ⨾ guard ((ids .white m ⊗ r) ⨾ cups .white m)) ⨾ fst m N :=
        .comp_left .white (hu.comp_guard _).2 _
    _ ≲ pair l (ids .white N) ⨾ (guard ((ids .white m ⊗ r) ⨾ cups .white m) ⨾ fst m N) :=
        .equation (.comp_assoc ..)
    _ ≲ pair l (ids .white N) ⨾ (snd m N ⨾ r) := .comp_right .white _ h3
    _ ≲ (pair l (ids .white N) ⨾ snd m N) ⨾ r := .equation_symm (.comp_assoc ..)
    _ ≲ ids .white N ⨾ r := .comp_left .white (pair_snd hl _).1 _
    _ ≲ r := .equation (.id_left r)

/-- A map is in a relation under a predicate exactly when the predicate is in
their equality. -/
theorem le_pair_cups_iff {N m} {p : Diagram S N 0} {r l : Diagram S N m} (hl : IsMap l) :
    p ≲ pair r l ⨾ cups .white m ↔ guard p ⨾ l ≲ r :=
  ⟨fun h => (Derives.comp_left .white (Derives.guard h) l).trans (guard_pair_cups_comp_le r hl),
    le_pair_cups hl⟩

/-- A relation below a map is the map, guarded by the domain of the relation. -/
theorem eqv_guard_dom_comp {N m} {s l : Diagram S N m} (hl : IsMap l) (h : s ≲ l) :
    s ≋ guard s.dom ⨾ l := by
  refine ⟨(le_guard_comp s).trans (.comp_right .white _ h), ?_⟩
  have h1 : s.dom ≲ pair s l ⨾ cups .white m :=
    (dom_le_pair_cups s).trans (.comp_left .white (Derives.pair (.refl s) h) _)
  exact (Derives.comp_left .white (Derives.guard h1) l).trans (guard_pair_cups_comp_le s hl)

/-- A coreflexive is the guard of its domain. -/
theorem eqv_guard_dom {n} {c : Diagram S n n} (h : c ≲ ids .white n) : c ≋ guard c.dom :=
  (eqv_guard_dom_comp (IsMap.ids n) h).trans (Eqv.of_equation (.id_right _))

end DisCoLean.Peirce.Beta
