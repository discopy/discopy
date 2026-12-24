import DisCoLean.Peirce.Beta.Graphs

/-!
# The converse law of a diagram

`Equation.converse_cup` says that a box slides through a cup as its converse.
This file states the law for any diagram, in two forms, and proves it for
every white one.

* `Slides d`: the diagram slides through the cup as its mirror image,
  `(d ⊗ ids m) ⨾ cups m ≋ (ids n ⊗ d.op) ⨾ cups n`.
* `Converse d`: under a predicate of a context, a tuple `l` is in the image of
  a tuple `k` by `d` exactly when `k` is in the image of `l` by `d.op`.

The two are equivalent, `Slides.converse` and `Converse.slides`, by the graph
of a relation, `le_pair_cups_iff`. A white composition has the first by the
interchange law alone, `Slides.comp`, and a white tensor the second one part
at a time, `Converse.tensor`, so that no swap moves and no snake is needed. A
map has it, `IsMap.converse`, and so has its mirror image, `Converse.op`.

`converse_of_neg`: every diagram has the law once a cut keeps it, a black
diagram being the cut of a white one.
-/

namespace DisCoLean.Peirce.Beta

open Diagram

variable {S : Signature}

/-- The converse law of a diagram, with cups: it slides through the cup as its
mirror image. `Equation.converse_cup` is this law for a box. -/
def Slides {n m} (d : Diagram S n m) : Prop :=
  (d ⊗ ids .white m) ⨾ cups .white m ≋ (ids .white n ⊗ d.op) ⨾ cups .white n

/-- The converse law of a diagram, with maps: under a predicate of a context,
a tuple `l` is in the image of a tuple `k` by the diagram exactly when `k` is
in the image of `l` by its mirror image. -/
structure Converse {n m} (d : Diagram S n m) : Prop where
  iff : ∀ {N : ℕ} (p : Diagram S N 0) {k : Diagram S N n} {l : Diagram S N m},
    IsMap k → IsMap l → (guard p ⨾ l ≲ k ⨾ d ↔ guard p ⨾ k ≲ l ⨾ d.op)

/-! ## The two forms are equivalent -/

/-- A diagram after the first part of a pair, in a cup. -/
theorem pair_comp_cups {N n m} (k : Diagram S N n) (l : Diagram S N m) (d : Diagram S n m) :
    pair (k ⨾ d) l ⨾ cups .white m ≋ pair k l ⨾ ((d ⊗ ids .white m) ⨾ cups .white m) :=
  (Eqv.comp .white ((Eqv.comp .white (.refl _) ((Eqv.of_equation (.interchange ..)).trans
      (Eqv.tensor .white (.refl _) (Eqv.of_equation (.id_right _)))).symm).trans
    (Eqv.of_equation (.comp_assoc ..)).symm) (.refl _)).trans (Eqv.of_equation (.comp_assoc ..))

/-- A diagram after the second part of a pair, in a cup. -/
theorem pair_comp_cups' {N n m} (k : Diagram S N n) (l : Diagram S N m) (e : Diagram S m n) :
    pair k (l ⨾ e) ⨾ cups .white n ≋ pair k l ⨾ ((ids .white n ⊗ e) ⨾ cups .white n) :=
  (Eqv.comp .white ((Eqv.comp .white (.refl _) ((Eqv.of_equation (.interchange ..)).trans
      (Eqv.tensor .white (Eqv.of_equation (.id_right _)) (.refl _))).symm).trans
    (Eqv.of_equation (.comp_assoc ..)).symm) (.refl _)).trans (Eqv.of_equation (.comp_assoc ..))

/-- A diagram that slides through the cup has the converse law with maps. -/
theorem Slides.converse {n m} {d : Diagram S n m} (h : Slides d) : Converse d := by
  refine ⟨fun {N} p k l hk hl => ?_⟩
  have e : pair (k ⨾ d) l ⨾ cups .white m ≋ pair k (l ⨾ d.op) ⨾ cups .white n :=
    (pair_comp_cups k l d).trans <| (Eqv.comp .white (.refl _) h).trans
      (pair_comp_cups' k l d.op).symm
  exact (le_pair_cups_iff hl).symm.trans <| Iff.trans
    ⟨fun hp => (hp.trans e.1).trans (pair_cups_comm _ _),
      fun hp => (hp.trans (pair_cups_comm _ _)).trans e.2⟩ (le_pair_cups_iff hk)

/-- A diagram with the converse law with maps slides through the cup. -/
theorem Converse.slides {n m} {d : Diagram S n m} (h : Converse d) : Slides d := by
  have hf := IsMap.fst (S := S) n m
  have hs := IsMap.snd (S := S) n m
  have e1 : (d ⊗ ids .white m) ⨾ cups .white m
      ≋ pair (fst n m ⨾ d) (snd n m) ⨾ cups .white m :=
    Eqv.comp .white ((tensor_eqv_pair d (ids .white m)).trans
      (Eqv.pair (.refl _) (Eqv.of_equation (.id_right _)))) (.refl _)
  have e2 : (ids .white n ⊗ d.op) ⨾ cups .white n
      ≋ pair (fst n m) (snd n m ⨾ d.op) ⨾ cups .white n :=
    Eqv.comp .white ((tensor_eqv_pair (ids .white n) d.op).trans
      (Eqv.pair (Eqv.of_equation (.id_right _)) (.refl _))) (.refl _)
  have key : ∀ p : Diagram S (n + m) 0, p ≲ pair (fst n m ⨾ d) (snd n m) ⨾ cups .white m
      ↔ p ≲ pair (snd n m ⨾ d.op) (fst n m) ⨾ cups .white n := fun p =>
    (le_pair_cups_iff hs).trans ((h.iff p hf hs).trans (le_pair_cups_iff hf).symm)
  exact ⟨(e1.1.trans ((key _).1 (.refl _))).trans ((pair_cups_comm _ _).trans e2.2),
    (e2.1.trans ((pair_cups_comm _ _).trans ((key _).2 (.refl _)))).trans e1.2⟩

/-! ## The mirror image, maps and boxes -/

/-- The mirror image of a diagram with the converse law has it. -/
theorem Converse.op {n m} {d : Diagram S n m} (h : Converse d) : Converse d.op :=
  ⟨fun p _ _ hk hl => by simpa using (h.iff p hl hk).symm⟩

/-- The mirror image of a diagram that slides through the cup does. -/
theorem Slides.op {n m} {d : Diagram S n m} (h : Slides d) : Slides d.op := h.converse.op.slides

/-- A map has the converse law: two maps agree under a predicate one way
exactly when they do the other, `guard_comp_le_comm`. -/
theorem IsMap.converse {n m} {f : Diagram S n m} (hf : IsMap f) : Converse f := by
  refine ⟨fun {N} p k l hk hl => ?_⟩
  exact (guard_comp_le_comm (hk.comp hf) hl).trans <| Iff.trans
    ⟨fun h => (Derives.equation (.comp_assoc ..)).trans h,
      fun h => (Derives.equation_symm (.comp_assoc ..)).trans h⟩ hf.comp_le_iff

/-- A box slides through the cup as its converse, the axiom. -/
theorem Slides.box (R : S.Box) : Slides (box .white R : Diagram S _ _) :=
  Eqv.of_equation (.converse_cup R)

/-- The converse of a box slides through the cup as the box. -/
theorem Slides.box_converse (R : S.Box) : Slides (Diagram.converse .white R : Diagram S _ _) :=
  (Slides.box R).op

/-! ## The white composition, with cups -/

/-- Two diagrams side by side, applied one after the other. -/
theorem tensor_eqv_comp {n m n' m'} (d : Diagram S n m) (e : Diagram S n' m') :
    d ⊗ e ≋ (d ⊗ ids .white n') ⨾ (ids .white m ⊗ e) :=
  ((Eqv.of_equation (.interchange ..)).trans (Eqv.tensor .white
    (Eqv.of_equation (.id_right d)) (Eqv.of_equation (.id_left e)))).symm

/-- A diagram beside another, the other way round. -/
theorem tensor_eqv_comp' {n m n' m'} (d : Diagram S n m) (e : Diagram S n' m') :
    d ⊗ e ≋ (ids .white n ⊗ e) ⨾ (d ⊗ ids .white m') :=
  ((Eqv.of_equation (.interchange ..)).trans (Eqv.tensor .white
    (Eqv.of_equation (.id_left d)) (Eqv.of_equation (.id_right e)))).symm

/-- A white composition slides through the cup when its two parts do: the
first slides after the second has, by the interchange law. -/
theorem Slides.comp {n m k} {d : Diagram S n m} {e : Diagram S m k} (hd : Slides d)
    (he : Slides e) : Slides (d ⨾ e) := by
  have e1 : ((d ⨾ e) ⊗ ids .white k : Diagram S (n + k) (k + k))
      ≋ (d ⊗ ids .white k) ⨾ (e ⊗ ids .white k) :=
    ((Eqv.of_equation (.interchange ..)).trans (Eqv.tensor .white (.refl _)
      (Eqv.of_equation (.id_left _)))).symm
  have e2 : (ids .white n ⊗ (e.op ⨾ d.op) : Diagram S (n + k) (n + n))
      ≋ (ids .white n ⊗ e.op) ⨾ (ids .white n ⊗ d.op) :=
    ((Eqv.of_equation (.interchange ..)).trans (Eqv.tensor .white
      (Eqv.of_equation (.id_left _)) (.refl _))).symm
  show ((d ⨾ e) ⊗ ids .white k) ⨾ cups .white k ≋ (ids .white n ⊗ (e.op ⨾ d.op)) ⨾ cups .white n
  exact (Eqv.comp .white e1 (.refl _)).trans <| (Eqv.of_equation (.comp_assoc ..)).trans <|
    (Eqv.comp .white (.refl _) he).trans <| (Eqv.of_equation (.comp_assoc ..)).symm.trans <|
    (Eqv.comp .white ((tensor_eqv_comp d e.op).symm.trans (tensor_eqv_comp' d e.op))
      (.refl _)).trans <|
    (Eqv.of_equation (.comp_assoc ..)).trans <| (Eqv.comp .white (.refl _) hd).trans <|
    (Eqv.of_equation (.comp_assoc ..)).symm.trans (Eqv.comp .white e2.symm (.refl _))

/-! ## The white tensor, with maps -/

/-- A pair before a tensor is the pair of the two compositions. -/
theorem pair_comp_tensor {N n m n' m'} (a : Diagram S N n) (b : Diagram S N n')
    (d : Diagram S n m) (e : Diagram S n' m') : pair a b ⨾ (d ⊗ e) ≋ pair (a ⨾ d) (b ⨾ e) :=
  (Eqv.of_equation (.comp_assoc ..)).trans
    (Eqv.comp .white (.refl _) (Eqv.of_equation (.interchange ..)))

/-- A tensor after a map is the pair of its two parts, each after its own. -/
theorem IsMap.comp_tensor {N n m n' m'} {k : Diagram S N (n + n')} (hk : IsMap k)
    (d : Diagram S n m) (e : Diagram S n' m') :
    k ⨾ (d ⊗ e) ≋ Diagram.pair ((k ⨾ Diagram.fst n n') ⨾ d) ((k ⨾ Diagram.snd n n') ⨾ e) :=
  (Eqv.comp .white hk.eqv_pair_fst_snd (.refl _)).trans (pair_comp_tensor ..)

/-- A map is in a pair under a predicate exactly when each of its two parts
is in its own. -/
theorem guard_comp_le_pair_iff {N n m} {p : Diagram S N 0} {l : Diagram S N (n + m)}
    (hl : IsMap l) {a : Diagram S N n} {b : Diagram S N m} :
    guard p ⨾ l ≲ pair a b
      ↔ guard p ⨾ (l ⨾ fst n m) ≲ a ∧ guard p ⨾ (l ⨾ snd n m) ≲ b := by
  constructor
  · intro h
    exact ⟨(Derives.equation_symm (.comp_assoc ..)).trans
        ((Derives.comp_left .white h _).trans (pair_fst_le a b)),
      (Derives.equation_symm (.comp_assoc ..)).trans
        ((Derives.comp_left .white h _).trans (pair_snd_le a b))⟩
  · rintro ⟨ha, hb⟩
    exact ((Derives.comp_right .white _ hl.eqv_pair_fst_snd.1).trans (comp_pair_le ..)).trans
      (Derives.pair ha hb)

/-- A white tensor has the converse law when its two parts do, one part at a
time: no swap moves. -/
theorem Converse.tensor {n m n' m'} {d : Diagram S n m} {e : Diagram S n' m'} (hd : Converse d)
    (he : Converse e) : Converse (d ⊗ e) := by
  refine ⟨fun {N} p k l hk hl => ?_⟩
  have ek := hk.comp_tensor d e
  have el := hl.comp_tensor d.op e.op
  have h1 := hd.iff p (hk.comp (IsMap.fst n n')) (hl.comp (IsMap.fst m m'))
  have h2 := he.iff p (hk.comp (IsMap.snd n n')) (hl.comp (IsMap.snd m m'))
  show guard p ⨾ l ≲ k ⨾ (d ⊗ e) ↔ guard p ⨾ k ≲ l ⨾ (d.op ⊗ e.op)
  exact Iff.trans ⟨fun h => h.trans ek.1, fun h => h.trans ek.2⟩ <|
    (guard_comp_le_pair_iff hl).trans <| (and_congr h1 h2).trans <|
    (guard_comp_le_pair_iff hk).symm.trans ⟨fun h => h.trans el.2, fun h => h.trans el.1⟩

/-! ## Every diagram, once a cut keeps the law -/

/-- Every diagram has the converse law once a cut keeps it: a white generator
is a map, the mirror image of one or a box, and a black diagram is the cut of
a white one. -/
theorem converse_of_neg
    (hneg : ∀ {n m : ℕ} (d : Diagram S n m), Converse d → Converse d.neg) :
    ∀ {n m : ℕ} (d : Diagram S n m), Converse d := by
  intro n m d
  induction d with
  | unit c => cases c <;> first | exact (IsMap.ids 0).converse | exact hneg _ (IsMap.ids 0).converse
  | wire c => cases c <;> first | exact IsMap.wire.converse | exact hneg _ IsMap.wire.converse
  | swap c => cases c <;> first | exact IsMap.swap.converse | exact hneg _ IsMap.swap.converse
  | copy c => cases c <;> first | exact IsMap.copy.converse | exact hneg _ IsMap.copy.converse
  | discard c =>
    cases c <;> first | exact IsMap.discard.converse | exact hneg _ IsMap.discard.converse
  | merge c =>
    cases c <;> first | exact IsMap.copy.converse.op | exact hneg _ IsMap.copy.converse.op
  | start c =>
    cases c <;> first | exact IsMap.discard.converse.op | exact hneg _ IsMap.discard.converse.op
  | box c R =>
    cases c <;> first | exact (Slides.box R).converse | exact hneg _ (Slides.box R).converse
  | converse c R =>
    cases c <;> first
      | exact (Slides.box_converse R).converse | exact hneg _ (Slides.box_converse R).converse
  | comp c d e ihd ihe =>
    cases c
    · exact (ihd.slides.comp ihe.slides).converse
    · simpa [Diagram.neg, Colour.swap] using
        hneg _ ((hneg d ihd).slides.comp (hneg e ihe).slides).converse
  | tensor c d e ihd ihe =>
    cases c
    · exact ihd.tensor ihe
    · simpa [Diagram.neg, Colour.swap] using hneg _ ((hneg d ihd).tensor (hneg e ihe))

end DisCoLean.Peirce.Beta
