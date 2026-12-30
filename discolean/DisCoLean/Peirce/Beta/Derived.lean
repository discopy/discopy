import DisCoLean.Peirce.Beta.NPR

/-!
# Derived laws of NPR

What the laws of `NPR.lean` derive with no induction on the number of wires,
along sections 5 and 6 of Bonchi, Di Giorgio, Haydon and Sobociński, *The
Calculus of Neo-Peircean Relations* (arXiv:2505.05306, the long version of
arXiv:2401.07055), which the numbers below refer to.

* `Eqv d e`, `d ≋ e`, is derivable equality, each of two diagrams deriving
  the other, and a cut turns a white law into the black one, e.g.
  `black_comp_assoc`.
* `d.op.neg`, the mirror image inside a cut, is the linear adjoint of `d`
  on both sides (`linear_adjoint`, `linear_adjoint_counit` and their mirror
  images `linear_adjoint'` and `linear_adjoint_counit'`), for every
  diagram `d` by induction on it from the axioms of the generators, so that
  inclusion is `residuation`, Lemma 5.7, and `Derives.op`: the mirror image
  is monotone, Table 2.(a).
* `IsMap f`: a total and single-valued relation, a left adjoint for the white
  composition, Definition 4.3. A map goes through a cut, `IsMap.comp_neg`:
  the negation of `f ⨾ d` is `f ⨾ d.neg`, Proposition 6.5.
-/

namespace DisCoLean.Peirce.Beta

open Diagram

variable {S : Signature}

namespace Derives

instance {n m} : @Trans (Diagram S n m) (Diagram S n m) (Diagram S n m)
    Derives Derives Derives := ⟨Derives.trans⟩

theorem of_eq {n m} {d e : Diagram S n m} (h : d = e) : d ≲ e := h ▸ .refl d

/-- A cut turns inclusion upside down, and only that. -/
theorem neg_iff {n m} {d e : Diagram S n m} : d.neg ≲ e.neg ↔ e ≲ d :=
  ⟨fun h => by simpa using h.negate, .negate⟩

theorem comp_left {n m k} (c : Colour) {d d' : Diagram S n m} (h : d ≲ d')
    (e : Diagram S m k) : Diagram.comp c d e ≲ Diagram.comp c d' e := .comp c h (.refl e)

theorem comp_right {n m k} (c : Colour) (d : Diagram S n m) {e e' : Diagram S m k}
    (h : e ≲ e') : Diagram.comp c d e ≲ Diagram.comp c d e' := .comp c (.refl d) h

end Derives

/-- Derivable equality: each of two diagrams derives the other. -/
def Eqv {n m} (d e : Diagram S n m) : Prop := d ≲ e ∧ e ≲ d

@[inherit_doc] infix:50 " ≋ " => Eqv

namespace Eqv

theorem refl {n m} (d : Diagram S n m) : d ≋ d := ⟨.refl d, .refl d⟩

theorem symm {n m} {d e : Diagram S n m} (h : d ≋ e) : e ≋ d := ⟨h.2, h.1⟩

theorem trans {n m} {d e f : Diagram S n m} (h : d ≋ e) (h' : e ≋ f) : d ≋ f :=
  ⟨h.1.trans h'.1, h'.2.trans h.2⟩

instance {n m} : @Trans (Diagram S n m) (Diagram S n m) (Diagram S n m) Eqv Eqv Eqv :=
  ⟨Eqv.trans⟩

theorem of_equation {n m} {d e : Diagram S n m} (h : Equation d e) : d ≋ e :=
  ⟨.equation h, .equation_symm h⟩

theorem comp {n m k} (c : Colour) {d d' : Diagram S n m} {e e' : Diagram S m k}
    (h : d ≋ d') (h' : e ≋ e') : Diagram.comp c d e ≋ Diagram.comp c d' e' :=
  ⟨.comp c h.1 h'.1, .comp c h.2 h'.2⟩

theorem tensor {n m n' m'} (c : Colour) {d d' : Diagram S n m} {e e' : Diagram S n' m'}
    (h : d ≋ d') (h' : e ≋ e') : Diagram.tensor c d e ≋ Diagram.tensor c d' e' :=
  ⟨.tensor c h.1 h'.1, .tensor c h.2 h'.2⟩

/-- Equal diagrams have equal cuts. -/
theorem neg {n m} {d e : Diagram S n m} (h : d ≋ e) : d.neg ≋ e.neg :=
  ⟨h.2.negate, h.1.negate⟩

end Eqv

/-! ## The black laws, each the cut of a white one -/

theorem black_comp_assoc {n m k l} (d : Diagram S n m) (e : Diagram S m k)
    (f : Diagram S k l) : (d ⨟ e) ⨟ f ≋ d ⨟ (e ⨟ f) := by
  simpa [Diagram.neg, Colour.swap] using
    (Eqv.of_equation (.comp_assoc d.neg e.neg f.neg)).neg

theorem black_id_left {n m} (d : Diagram S n m) : ids .black n ⨟ d ≋ d := by
  simpa [Diagram.neg, Colour.swap] using (Eqv.of_equation (.id_left d.neg)).neg

theorem black_id_right {n m} (d : Diagram S n m) : d ⨟ ids .black m ≋ d := by
  simpa [Diagram.neg, Colour.swap] using (Eqv.of_equation (.id_right d.neg)).neg

/-! ## Identities -/

/-- A diagram on wires of numbers equal by definition. -/
theorem Diagram.cast_eq {n m} (h : n = n) (h' : m = m) (d : Diagram S n m) :
    d.cast h h' = d := rfl

/-- The identity of a sum of wires is the tensor of the identities. -/
theorem ids_tensor (n n' : ℕ) :
    (ids .white (n + n') : Diagram S _ _) ≋ ids .white n ⊗ ids .white n' := by
  induction n' with
  | zero => exact (Eqv.of_equation (.tensor_unit_right _)).symm
  | succ n' ih =>
    exact (Eqv.tensor .white ih (.refl (wire .white))).trans
      (Eqv.of_equation (.tensor_assoc (ids .white n) (ids .white n') (wire .white)))

/-- The identity of one wire is the wire. -/
theorem ids_one : (ids .white 1 : Diagram S 1 1) ≋ wire .white :=
  Eqv.of_equation (.tensor_unit_left (wire .white))

/-- The identity of two wires is two wires. -/
theorem ids_two : (ids .white 2 : Diagram S 2 2) ≋ wire .white ⊗ wire .white :=
  Eqv.tensor .white ids_one (.refl _)

/-! ## Linear adjoints -/

/-- `d.op.neg` is right linear adjoint to `d`, the unit, for every diagram
`d`, by induction on it: the unit of each generator is an axiom, that of a
box `Inequation.box_unit` and `Inequation.converse_unit`, the units of two
diagrams compose by linear distributivity and tensor by linear strength, as
section 6.1 has it. -/
theorem linear_adjoint {n m} (d : Diagram S n m) : ids .white n ≲ d ⨟ d.op.neg := by
  induction d with
  | unit c =>
    cases c
    · exact (black_id_right (unit .white)).2
    · exact (black_id_left (unit .white)).2
  | wire c =>
    have h : (ids .black 1 : Diagram S 1 1) ≲ wire .black := ids_one.neg.1
    cases c
    · exact ids_one.1.trans ((black_id_right _).2.trans (.comp_right .black _ h))
    · exact ids_one.1.trans ((black_id_left _).2.trans (.comp_left .black h _))
  | swap c =>
    cases c
    · exact ids_two.1.trans (.inequation .swap_white_unit)
    · exact ids_two.1.trans (.inequation .swap_black_unit)
  | copy c =>
    cases c
    · exact ids_one.1.trans (.inequation .copy_black_merge_unit)
    · exact ids_one.1.trans (.inequation .black_copy_merge_unit)
  | discard c =>
    cases c
    · exact ids_one.1.trans (.inequation .discard_black_start_unit)
    · exact ids_one.1.trans (.inequation .black_discard_start_unit)
  | merge c =>
    cases c
    · exact ids_two.1.trans (.inequation .merge_black_copy_unit)
    · exact ids_two.1.trans (.inequation .black_merge_copy_unit)
  | start c =>
    cases c
    · exact .inequation .start_black_discard_unit
    · exact .inequation .black_start_discard_unit
  | box c R => exact .inequation (.box_unit c R)
  | converse c R => exact .inequation (.converse_unit c R)
  | @comp n j m c d e hd he =>
    cases c
    · calc ids .white n ≲ d ⨟ d.op.neg := hd
        _ ≲ (d ⨾ ids .white j) ⨟ d.op.neg := .comp_left .black (.equation_symm (.id_right d)) _
        _ ≲ (d ⨾ (e ⨟ e.op.neg)) ⨟ d.op.neg := .comp_left .black (.comp_right .white d he) _
        _ ≲ ((d ⨾ e) ⨟ e.op.neg) ⨟ d.op.neg :=
          .comp_left .black (.inequation (.linear_distributivity_left ..)) _
        _ ≲ (d ⨾ e) ⨟ (e.op.neg ⨟ d.op.neg) := (black_comp_assoc ..).1
    · calc ids .white n ≲ d ⨟ d.op.neg := hd
        _ ≲ d ⨟ (ids .white j ⨾ d.op.neg) := .comp_right .black d (.equation_symm (.id_left _))
        _ ≲ d ⨟ ((e ⨟ e.op.neg) ⨾ d.op.neg) := .comp_right .black d (.comp_left .white he _)
        _ ≲ d ⨟ (e ⨟ (e.op.neg ⨾ d.op.neg)) :=
          .comp_right .black d (.inequation (.linear_distributivity_right ..))
        _ ≲ (d ⨟ e) ⨟ (e.op.neg ⨾ d.op.neg) := (black_comp_assoc ..).2
  | tensor c d e hd he =>
    cases c
    · exact (ids_tensor _ _).1.trans <| (Derives.tensor .white hd he).trans
        (.inequation (.linear_strength_left ..))
    · exact (ids_tensor _ _).1.trans <| (Derives.tensor .white hd he).trans
        (.inequation (.linear_strength_right ..))

/-- `d.op.neg` is right linear adjoint to `d`, the counit. -/
theorem linear_adjoint_counit {n m} (d : Diagram S n m) : d.op.neg ⨾ d ≲ ids .black m := by
  simpa [Diagram.neg, Colour.swap] using (linear_adjoint d.op).negate

/-- `d.op.neg` is left linear adjoint to `d`, the unit. -/
theorem linear_adjoint' {n m} (d : Diagram S n m) : ids .white m ≲ d.op.neg ⨟ d := by
  simpa using linear_adjoint d.op.neg

/-- `d.op.neg` is left linear adjoint to `d`, the counit. -/
theorem linear_adjoint_counit' {n m} (d : Diagram S n m) : d ⨾ d.op.neg ≲ ids .black n := by
  simpa using linear_adjoint_counit d.op.neg

/-- **Residuation**, Lemma 5.7: an inclusion is a unit. -/
theorem residuation {n m} {d e : Diagram S n m} :
    d ≲ e ↔ ids .white n ≲ e ⨟ d.op.neg := by
  constructor
  · exact fun h => (linear_adjoint d).trans (.comp_left .black h _)
  · intro h
    calc d ≲ ids .white n ⨾ d := .equation_symm (.id_left d)
      _ ≲ (e ⨟ d.op.neg) ⨾ d := .comp_left .white h d
      _ ≲ e ⨟ (d.op.neg ⨾ d) := .inequation (.linear_distributivity_right ..)
      _ ≲ e ⨟ ids .black m := .comp_right .black e (linear_adjoint_counit d)
      _ ≲ e := (black_id_right e).1

/-- The linear adjoint turns inclusion upside down, Table 2.(b). -/
theorem Derives.op_neg {n m} {d e : Diagram S n m} (h : d ≲ e) : e.op.neg ≲ d.op.neg :=
  calc e.op.neg ≲ e.op.neg ⨾ ids .white n := .equation_symm (.id_right _)
    _ ≲ e.op.neg ⨾ (d ⨟ d.op.neg) := .comp_right .white _ (linear_adjoint d)
    _ ≲ (e.op.neg ⨾ d) ⨟ d.op.neg := .inequation (.linear_distributivity_left ..)
    _ ≲ (e.op.neg ⨾ e) ⨟ d.op.neg := .comp_left .black (.comp_right .white _ h) _
    _ ≲ ids .black m ⨟ d.op.neg := .comp_left .black (linear_adjoint_counit e) _
    _ ≲ d.op.neg := (black_id_left _).1

/-- The mirror image is monotone, Table 2.(a). -/
theorem Derives.op {n m} {d e : Diagram S n m} (h : d ≲ e) : d.op ≲ e.op :=
  Derives.neg_iff.1 h.op_neg

theorem Derives.op_iff {n m} {d e : Diagram S n m} : d.op ≲ e.op ↔ d ≲ e :=
  ⟨fun h => by simpa using h.op, .op⟩

theorem Eqv.op {n m} {d e : Diagram S n m} (h : d ≋ e) : d.op ≋ e.op := ⟨h.1.op, h.2.op⟩

/-! ## Maps -/

/-- A map, Definition 4.3: a relation that is total and single-valued, i.e.
a left adjoint for the white composition, its right adjoint the mirror
image. -/
structure IsMap {n m} (f : Diagram S n m) : Prop where
  total : ids .white n ≲ f ⨾ f.op
  single_valued : f.op ⨾ f ≲ ids .white m

namespace IsMap

theorem ids (n : ℕ) : IsMap (ids .white n : Diagram S n n) := by
  constructor <;> rw [ids_op]
  · exact .equation_symm (.id_left _)
  · exact .equation (.id_left _)

/-- Maps compose. -/
theorem comp {n m k} {f : Diagram S n m} {g : Diagram S m k} (hf : IsMap f) (hg : IsMap g) :
    IsMap (f ⨾ g) where
  total :=
    calc Diagram.ids .white n ≲ f ⨾ f.op := hf.total
      _ ≲ (f ⨾ Diagram.ids .white m) ⨾ f.op := .comp_left .white (.equation_symm (.id_right f)) _
      _ ≲ (f ⨾ (g ⨾ g.op)) ⨾ f.op := .comp_left .white (.comp_right .white f hg.total) _
      _ ≲ ((f ⨾ g) ⨾ g.op) ⨾ f.op := .comp_left .white (.equation_symm (.comp_assoc ..)) _
      _ ≲ (f ⨾ g) ⨾ (g.op ⨾ f.op) := .equation (.comp_assoc ..)
  single_valued :=
    calc (g.op ⨾ f.op) ⨾ (f ⨾ g) ≲ g.op ⨾ (f.op ⨾ (f ⨾ g)) := .equation (.comp_assoc ..)
      _ ≲ g.op ⨾ ((f.op ⨾ f) ⨾ g) := .comp_right .white _ (.equation_symm (.comp_assoc ..))
      _ ≲ g.op ⨾ (Diagram.ids .white m ⨾ g) :=
        .comp_right .white _ (.comp_left .white hf.single_valued g)
      _ ≲ g.op ⨾ g := .comp_right .white _ (.equation (.id_left g))
      _ ≲ Diagram.ids .white k := hg.single_valued

/-- Maps tensor. -/
theorem tensor {n m n' m'} {f : Diagram S n m} {g : Diagram S n' m'} (hf : IsMap f)
    (hg : IsMap g) : IsMap (f ⊗ g) where
  total :=
    calc Diagram.ids .white (n + n') ≲ Diagram.ids .white n ⊗ Diagram.ids .white n' :=
        (ids_tensor n n').1
      _ ≲ (f ⨾ f.op) ⊗ (g ⨾ g.op) := .tensor .white hf.total hg.total
      _ ≲ (f ⊗ g) ⨾ (f.op ⊗ g.op) := .equation_symm (.interchange ..)
  single_valued :=
    calc (f.op ⊗ g.op) ⨾ (f ⊗ g) ≲ (f.op ⨾ f) ⊗ (g.op ⨾ g) := .equation (.interchange ..)
      _ ≲ Diagram.ids .white m ⊗ Diagram.ids .white m' :=
        .tensor .white hf.single_valued hg.single_valued
      _ ≲ Diagram.ids .white (m + m') := (ids_tensor m m').2

/-- Proposition 6.5.(1): after a map, the white composition is the black one
after its cut. -/
theorem comp_eqv {n m k} {f : Diagram S n m} (hf : IsMap f) (d : Diagram S m k) :
    f ⨾ d ≋ f.neg ⨟ d := by
  constructor
  · calc f ⨾ d ≲ Diagram.ids .white n ⨾ (f ⨾ d) := .equation_symm (.id_left _)
      _ ≲ (f.neg ⨟ f.op) ⨾ (f ⨾ d) := .comp_left .white (by simpa using linear_adjoint f.neg) _
      _ ≲ f.neg ⨟ (f.op ⨾ (f ⨾ d)) := .inequation (.linear_distributivity_right ..)
      _ ≲ f.neg ⨟ ((f.op ⨾ f) ⨾ d) :=
        .comp_right .black _ (.equation_symm (.comp_assoc ..))
      _ ≲ f.neg ⨟ (Diagram.ids .white m ⨾ d) :=
        .comp_right .black _ (.comp_left .white hf.single_valued d)
      _ ≲ f.neg ⨟ d := .comp_right .black _ (.equation (.id_left d))
  · calc f.neg ⨟ d ≲ Diagram.ids .white n ⨾ (f.neg ⨟ d) := .equation_symm (.id_left _)
      _ ≲ (f ⨾ f.op) ⨾ (f.neg ⨟ d) := .comp_left .white hf.total _
      _ ≲ f ⨾ (f.op ⨾ (f.neg ⨟ d)) := .equation (.comp_assoc ..)
      _ ≲ f ⨾ ((f.op ⨾ f.neg) ⨟ d) :=
        .comp_right .white f (.inequation (.linear_distributivity_left ..))
      _ ≲ f ⨾ (Diagram.ids .black m ⨟ d) :=
        .comp_right .white f (.comp_left .black (by simpa using linear_adjoint_counit f.neg) d)
      _ ≲ f ⨾ d := .comp_right .white f (black_id_left d).1

/-- A map goes through a cut: the negation of `f ⨾ d` is `f ⨾ d.neg`. -/
theorem comp_neg {n m k} {f : Diagram S n m} (hf : IsMap f) (d : Diagram S m k) :
    (f ⨾ d).neg ≋ f ⨾ d.neg := by
  simpa [Diagram.neg, Colour.swap] using (hf.comp_eqv d.neg).symm

end IsMap

end DisCoLean.Peirce.Beta
