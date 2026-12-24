import DisCoLean.Peirce.Beta.Products

/-!
# Residuals and guards

What the laws derive about a predicate of `n` wires, a diagram from them to
none, with no law of a merge on `n` wires: the Henkin construction keeps its
theory as predicates of a context and reads them as guards.

* `left_residual`, `right_residual`: the white composition has both residuals,
  the black composition with the linear adjoint, as in Lemma 6.9 of Bonchi,
  Di Giorgio, Haydon and Sobociński, *The Calculus of Neo-Peircean Relations*
  (arXiv:2505.05306). They hold for every diagram, as `linear_adjoint` does.
* `guard p`: the coreflexive of a predicate `p`, a copy with the predicate on
  one side, and `dom r`, the domain of a relation, a predicate. A guard is in
  the identity, `guard_le_ids`, its domain is its predicate, `dom_guard`, and
  every relation is itself after the guard of its domain, `le_guard_comp`, by
  `Inequation.copying`.
* So a guard is the greatest coreflexive of its domain, `le_guard`, it is
  idempotent, `guard_idem`, and the guard of a conjunction is the composite of
  the guards, `guard_conj`: the guards of the predicates of a context are a
  semilattice under composition.
* A map pulls a guard back, `IsMap.comp_guard`, and a relation before a pair
  is in the pair of its composites, `comp_pair_le`, so that an inclusion into
  `n + 1` wires is checked on its two parts, `comp_le_pair`.
-/

namespace DisCoLean.Peirce.Beta

open Diagram

variable {S : Signature}

/-! ## Residuals -/

/-- The left residual: a relation moves from the left of an inclusion to the
right as its linear adjoint, before a black composition. -/
theorem left_residual {n m k} {f : Diagram S n m} {z : Diagram S m k} {w : Diagram S n k} :
    f ⨾ z ≲ w ↔ z ≲ f.op.neg ⨟ w := by
  constructor
  · intro h
    calc z ≲ ids .white m ⨾ z := .equation_symm (.id_left z)
      _ ≲ (f.op.neg ⨟ f) ⨾ z := .comp_left .white (linear_adjoint' f) z
      _ ≲ f.op.neg ⨟ (f ⨾ z) := .inequation (.linear_distributivity_right ..)
      _ ≲ f.op.neg ⨟ w := .comp_right .black _ h
  · intro h
    calc f ⨾ z ≲ f ⨾ (f.op.neg ⨟ w) := .comp_right .white f h
      _ ≲ (f ⨾ f.op.neg) ⨟ w := .inequation (.linear_distributivity_left ..)
      _ ≲ ids .black n ⨟ w := .comp_left .black (linear_adjoint_counit' f) w
      _ ≲ w := (black_id_left w).1

/-- The right residual: a relation moves from the right of a composite to the
right of the inclusion as its linear adjoint, after a black composition. -/
theorem right_residual {n m k} {a : Diagram S n m} {b : Diagram S m k} {z : Diagram S n k} :
    a ⨾ b ≲ z ↔ a ≲ z ⨟ b.op.neg := by
  constructor
  · intro h
    calc a ≲ a ⨾ ids .white m := .equation_symm (.id_right a)
      _ ≲ a ⨾ (b ⨟ b.op.neg) := .comp_right .white a (linear_adjoint b)
      _ ≲ (a ⨾ b) ⨟ b.op.neg := .inequation (.linear_distributivity_left ..)
      _ ≲ z ⨟ b.op.neg := .comp_left .black h _
  · intro h
    calc a ⨾ b ≲ (z ⨟ b.op.neg) ⨾ b := .comp_left .white h b
      _ ≲ z ⨟ (b.op.neg ⨾ b) := .inequation (.linear_distributivity_right ..)
      _ ≲ z ⨟ ids .black k := .comp_right .black z (linear_adjoint_counit b)
      _ ≲ z := (black_id_right z).1

/-- A composite is in the black identity when one part is in the linear
adjoint of the other. -/
theorem comp_le_ids_black {n m} {a : Diagram S n m} {b : Diagram S m n} :
    a ⨾ b ≲ ids .black n ↔ a ≲ b.op.neg :=
  right_residual.trans
    ⟨fun h => h.trans (black_id_left _).1, fun h => h.trans (black_id_left _).2⟩

/-- A relation is in a cut when the cut of the relation holds what is cut. -/
theorem Derives.le_neg_comm {n m} {a b : Diagram S n m} : a ≲ b.neg ↔ b ≲ a.neg :=
  ⟨fun h => by simpa using h.negate, fun h => by simpa using h.negate⟩

/-! ## Predicates and their guards -/

namespace Diagram

/-- The guard of a predicate: the coreflexive of the wires it holds of. -/
def guard {n} (p : Diagram S n 0) : Diagram S n n := copies .white n ⨾ (ids .white n ⊗ p)

/-- The domain of a relation: the predicate of the wires it relates to some. -/
def dom {n m} (r : Diagram S n m) : Diagram S n 0 := r ⨾ discards .white m

end Diagram

/-- Every predicate is in the discard, the true one. -/
theorem le_discards {n} (p : Diagram S n 0) : p ≲ discards .white n :=
  (Derives.equation_symm (.id_right p)).trans (.inequation (.discarding p))

theorem Derives.guard {n} {p q : Diagram S n 0} (h : p ≲ q) : guard p ≲ guard q :=
  .comp_right .white _ (.tensor .white (.refl _) h)

theorem Derives.dom {n m} {r r' : Diagram S n m} (h : r ≲ r') : r.dom ≲ r'.dom :=
  .comp_left .white h _

/-- A guard is a coreflexive. -/
theorem guard_le_ids {n} (p : Diagram S n 0) : guard p ≲ ids .white n :=
  (Derives.comp_right .white _ (.tensor .white (.refl _) (le_discards p))).trans
    (copies_discards n).1

/-- A relation after a guard is a copy, with the relation on one side and the
predicate on the other. -/
theorem guard_comp {n m} (p : Diagram S n 0) (r : Diagram S n m) :
    guard p ⨾ r ≋ copies .white n ⨾ (r ⊗ p) :=
  (Eqv.of_equation (.comp_assoc (copies .white n) (ids .white n ⊗ p) r)).trans <|
  Eqv.comp .white (.refl (copies .white n)) <|
    (Eqv.comp .white (.refl (ids .white n ⊗ p))
      (Eqv.of_equation (.tensor_unit_right r)).symm).trans <|
    (Eqv.of_equation (.interchange (ids .white n) p r (Diagram.unit .white))).trans
      (Eqv.tensor .white (Eqv.of_equation (.id_left r)) (Eqv.of_equation (.id_right p)))

/-- The conjunction of two predicates is a copy before them. -/
theorem conj_predicates {n} (p q : Diagram S n 0) : conj p q ≋ copies .white n ⨾ (p ⊗ q) :=
  Eqv.of_equation (.id_right (copies .white n ⨾ (p ⊗ q)))

/-- A predicate after a guard is the conjunction of the two. -/
theorem guard_comp_predicate {n} (p q : Diagram S n 0) : guard p ⨾ q ≋ conj q p :=
  (guard_comp p q).trans (conj_predicates q p).symm

/-- The domain of a guard is its predicate. -/
theorem dom_guard {n} (p : Diagram S n 0) : (guard p).dom ≋ p :=
  (guard_comp p (discards .white n)).trans <|
  (Eqv.comp .white (.refl (copies .white n)) (snd_comp p).symm).trans <|
  (Eqv.of_equation (.comp_assoc (copies .white n) (snd n n) p)).symm.trans <|
  (Eqv.comp .white (copies_snd n) (.refl p)).trans (Eqv.of_equation (.id_left p))

/-- Every relation is itself after the guard of its domain. -/
theorem le_guard_comp {n m} (r : Diagram S n m) : r ≲ guard r.dom ⨾ r :=
  calc r ≲ r ⨾ ids .white m := .equation_symm (.id_right r)
    _ ≲ r ⨾ (copies .white m ⨾ (ids .white m ⊗ discards .white m)) :=
      .comp_right .white r (copies_discards m).2
    _ ≲ (r ⨾ copies .white m) ⨾ (ids .white m ⊗ discards .white m) :=
      .equation_symm (.comp_assoc ..)
    _ ≲ (copies .white n ⨾ (r ⊗ r)) ⨾ (ids .white m ⊗ discards .white m) :=
      .comp_left .white (.inequation (.copying r)) _
    _ ≲ copies .white n ⨾ ((r ⊗ r) ⨾ (ids .white m ⊗ discards .white m)) :=
      .equation (.comp_assoc ..)
    _ ≲ copies .white n ⨾ (r ⊗ r.dom) :=
      .comp_right .white _ ((Derives.equation (.interchange r r (ids .white m)
        (discards .white m))).trans (.tensor .white (.equation (.id_right r)) (.refl _)))
    _ ≲ guard r.dom ⨾ r := (guard_comp r.dom r).2

/-- A guard is the greatest coreflexive of its domain. -/
theorem le_guard {n} {c : Diagram S n n} {p : Diagram S n 0} (hc : c ≲ ids .white n)
    (hp : c.dom ≲ p) : c ≲ guard p :=
  ((le_guard_comp c).trans (.comp .white (Derives.guard hp) hc)).trans (.equation (.id_right _))

/-- A guard is idempotent. -/
theorem guard_idem {n} (p : Diagram S n 0) : guard p ⨾ guard p ≋ guard p :=
  ⟨(Derives.comp_right .white _ (guard_le_ids p)).trans (.equation (.id_right _)),
    (le_guard_comp (guard p)).trans (.comp_left .white (Derives.guard (dom_guard p).1) _)⟩

/-- The guard of a conjunction is the composite of the guards. -/
theorem guard_conj {n} (p q : Diagram S n 0) : guard (conj p q) ≋ guard p ⨾ guard q :=
  ⟨(guard_idem (conj p q)).2.trans
      (.comp .white (Derives.guard (conj_le_left p q)) (Derives.guard (conj_le_right p q))),
    le_guard
      ((Derives.comp .white (guard_le_ids p) (guard_le_ids q)).trans (.equation (.id_left _)))
      (((Derives.equation (.comp_assoc (guard p) (guard q) (discards .white n))).trans
        (.comp_right .white _ (dom_guard q).1)).trans <|
        (guard_comp_predicate p q).1.trans (le_conj (conj_le_right q p) (conj_le_left q p)))⟩

/-! ## Maps and guards -/

/-- A map pulls a guard back: the guard after a map is the map after the
guard of the predicate it pulls back. -/
theorem IsMap.comp_guard {k n} {f : Diagram S k n} (hf : IsMap f) (p : Diagram S n 0) :
    f ⨾ Diagram.guard p ≋ Diagram.guard (f ⨾ p) ⨾ f :=
  (Eqv.of_equation (.comp_assoc f (Diagram.copies .white n)
    (Diagram.ids .white n ⊗ p))).symm.trans <|
  (Eqv.comp .white hf.comp_copies (.refl _)).trans <|
  (Eqv.of_equation (.comp_assoc (Diagram.copies .white k) (f ⊗ f)
    (Diagram.ids .white n ⊗ p))).trans <|
  (Eqv.comp .white (.refl (Diagram.copies .white k)) <|
    (Eqv.of_equation (.interchange f f (Diagram.ids .white n) p)).trans
      (Eqv.tensor .white (Eqv.of_equation (.id_right f)) (.refl (f ⨾ p)))).trans
  (guard_comp (f ⨾ p) f).symm

/-- A map after a guard has the domain of the guard. -/
theorem IsMap.dom_guard_comp {n m} {f : Diagram S n m} (hf : IsMap f) (p : Diagram S n 0) :
    (Diagram.guard p ⨾ f).dom ≋ p :=
  (Eqv.of_equation (.comp_assoc (Diagram.guard p) f (Diagram.discards .white m))).trans <|
  (Eqv.comp .white (.refl (Diagram.guard p)) hf.comp_discards).trans (dom_guard p)

/-- A relation before a pair is in the pair of its composites. -/
theorem comp_pair_le {j k n m} (x : Diagram S j k) (a : Diagram S k n) (b : Diagram S k m) :
    x ⨾ pair a b ≲ pair (x ⨾ a) (x ⨾ b) :=
  calc x ⨾ pair a b ≲ (x ⨾ copies .white k) ⨾ (a ⊗ b) := .equation_symm (.comp_assoc ..)
    _ ≲ (copies .white j ⨾ (x ⊗ x)) ⨾ (a ⊗ b) :=
      .comp_left .white (.inequation (.copying x)) _
    _ ≲ copies .white j ⨾ ((x ⊗ x) ⨾ (a ⊗ b)) := .equation (.comp_assoc ..)
    _ ≲ pair (x ⨾ a) (x ⨾ b) := .comp_right .white _ (.equation (.interchange x x a b))

/-- A pair is monotone. -/
theorem Derives.pair {k n m} {a a' : Diagram S k n} {b b' : Diagram S k m} (ha : a ≲ a')
    (hb : b ≲ b') : pair a b ≲ pair a' b' :=
  .comp_right .white _ (.tensor .white ha hb)

/-- A relation before a map into `n + 1` wires is in a pair when its two parts
are in the parts of the pair. -/
theorem comp_le_pair {j k n} (x : Diagram S j k) {h : Diagram S k (n + 1)} (hh : IsMap h)
    {u : Diagram S j n} {w : Diagram S j 1} (hu : x ⨾ (h ⨾ init n) ≲ u)
    (hw : x ⨾ (h ⨾ last n) ≲ w) : x ⨾ h ≲ pair u w :=
  ((Derives.comp_right .white x hh.eqv_pair.1).trans (comp_pair_le x _ _)).trans
    (Derives.pair hu hw)

end DisCoLean.Peirce.Beta
