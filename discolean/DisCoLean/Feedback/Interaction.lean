import DisCoLean.Feedback.Term

/-!
# The geometry of delayed interaction

A term `t : X ⟶ Y` of the compact semicategory a feedback category `C`
generates runs on the morphisms of `C`: it takes `ψ : P ⊗ Y⁺ ⟶ B ⊗ N ⊗ Y⁻` to
`t.run B P N ψ : P ⊗ X⁺ ⟶ B ⊗ N ⊗ X⁻`, for any objects `B`, `P` and `N` of
`C`. A positive morphism is composed before `ψ` and a negative one after it,
a cup adds a wire that `ψ` leaves alone, a cap feeds back the wire it made,
and whiskering a term runs it further from the right.

`Eqv.run_eq` says equivalent terms run the same, each law of feedback being
used by one equation: vanishing and joining by the cap of the unit and of a
tensor, sliding by its dinaturality, strength and tightening by the two loops
and by the naturality of whiskering.
-/

namespace DisCoLean.Feedback

universe u v

open Term

variable {C : StrictFeedback.{u, v}}

/-- Run a term on a morphism of the feedback category, from its codomain to
its domain, with `P` and `N` whiskered on its left and `B` the target. -/
def Term.run : Term C → C.Ob → C.Ob → C.Ob → C.Hom → C.Hom
  | pos f, _, P, _, ψ => C.comp (C.whiskerLeft P f) ψ
  | neg f, B, _, N, ψ => C.comp ψ (C.whiskerLeft (C.tensor B N) f)
  | cup X, _, _, _, ψ => C.whiskerRight ψ X
  | cap X, B, P, N, ψ => C.feedback P (C.tensor B N) X ψ
  | comp t u, B, P, N, ψ => t.run B P N (u.run B P N ψ)
  | whisk P' N' t, B, P, N, ψ => t.run B (C.tensor P P') (C.tensor N N') ψ

variable (C) in
/-- A morphism `ψ : P ⊗ X⁺ ⟶ B ⊗ N ⊗ X⁻` of the feedback category, as a term
whiskered by `(P, N)` on the left runs on. -/
structure Into (B P N : C.Ob) (X : C.Ob × C.Ob) (ψ : C.Hom) : Prop where
  dom : C.dom ψ = C.tensor P X.1
  cod : C.cod ψ = C.tensor B (C.tensor N X.2)

theorem Into.whisk {B P N P' N' : C.Ob} {X : C.Ob × C.Ob} {ψ : C.Hom}
    (into : Into C B P N (C.tensor P' X.1, C.tensor N' X.2) ψ) :
    Into C B (C.tensor P P') (C.tensor N N') X ψ :=
  ⟨by rw [into.dom, C.tensor_assoc], by rw [into.cod, C.tensor_assoc]⟩

/-- A term runs a morphism into its codomain to one into its domain. -/
theorem Term.run_into (t : Term C) (wellTyped : t.WellTyped) {B P N : C.Ob}
    {ψ : C.Hom} (into : Into C B P N t.cod ψ) :
    Into C B P N t.dom (t.run B P N ψ) := by
  induction t generalizing P N ψ with
  | pos f =>
    obtain ⟨dom_ψ, cod_ψ⟩ := into
    simp only [cod] at dom_ψ cod_ψ
    constructor <;> simp only [run, dom] <;> typing
  | neg f =>
    obtain ⟨dom_ψ, cod_ψ⟩ := into
    simp only [cod] at dom_ψ cod_ψ
    constructor <;> simp only [run, dom] <;> typing
  | cup X =>
    obtain ⟨dom_ψ, cod_ψ⟩ := into
    simp only [cod] at dom_ψ cod_ψ
    constructor <;> simp only [run, dom] <;> typing
  | cap X =>
    obtain ⟨dom_ψ, cod_ψ⟩ := into
    simp only [cod] at dom_ψ cod_ψ
    have cod_ψ' : C.cod ψ = C.tensor (C.tensor B N) X := by typing
    constructor <;> simp only [run, dom]
    · rw [C.dom_feedback _ _ _ _ dom_ψ cod_ψ', C.tensor_unit]
    · rw [C.cod_feedback _ _ _ _ dom_ψ cod_ψ', C.tensor_unit]
  | comp t u ih ih' =>
    obtain ⟨wellTyped, wellTyped', composable⟩ := wellTyped
    exact ih wellTyped (composable ▸ ih' wellTyped' into)
  | whisk P' N' t ih =>
    have into' := ih wellTyped (Into.whisk into)
    constructor <;> simp only [run, dom]
    · rw [into'.dom, C.tensor_assoc]
    · rw [into'.cod, C.tensor_assoc]

/-- Running is natural in the positive object whiskered on the left. -/
theorem Term.run_pos_comp (t : Term C) (wellTyped : t.WellTyped) (f : C.Hom)
    {B P N V : C.Ob} {ψ : C.Hom}
    (into : Into C B (C.tensor P (C.tensor (C.cod f) V)) N t.cod ψ) :
    t.run B (C.tensor P (C.tensor (C.dom f) V)) N
        (C.comp (C.whiskerLeft P (C.whiskerRight f (C.tensor V t.cod.1))) ψ)
      = C.comp (C.whiskerLeft P (C.whiskerRight f (C.tensor V t.dom.1)))
        (t.run B (C.tensor P (C.tensor (C.cod f) V)) N ψ) := by
  induction t generalizing N V ψ with
  | pos g =>
    obtain ⟨dom_ψ, cod_ψ⟩ := into
    simp only [cod] at dom_ψ cod_ψ
    have exchange := C.exchange (C.whiskerRight f V) g
    rw [C.dom_whiskerRight, C.cod_whiskerRight] at exchange
    simp only [run, dom, cod, C.tensor_whiskerLeft P, C.whiskerRight_tensor]
    refine C.comp_comp_left ψ ?_ (by typing) (by typing) (by typing) (by typing)
    rw [← C.whiskerLeft_comp _ _ _ (by typing), ← C.whiskerLeft_comp _ _ _ (by typing),
      exchange]
  | neg g =>
    obtain ⟨dom_ψ, cod_ψ⟩ := into
    simp only [cod] at dom_ψ cod_ψ
    simp only [run, dom, cod]
    exact C.assoc _ _ _ (by typing) (by typing)
  | cup X =>
    obtain ⟨dom_ψ, cod_ψ⟩ := into
    simp only [cod] at dom_ψ cod_ψ
    simp only [run, dom, cod]
    rw [C.comp_whiskerRight _ _ _ (by typing), C.whisker_assoc, ← C.whiskerRight_tensor,
      C.tensor_unit]
  | cap X =>
    obtain ⟨dom_ψ, cod_ψ⟩ := into
    simp only [cod] at dom_ψ cod_ψ
    simp only [run, dom, cod]
    have key := C.tightening_left (C.tensor P (C.tensor (C.cod f) V)) (C.tensor B N) X ψ
      (C.whiskerLeft P (C.whiskerRight f V)) dom_ψ (by typing) (by typing)
    rw [C.whisker_assoc, ← C.whiskerRight_tensor, C.dom_whiskerLeft,
      C.dom_whiskerRight] at key
    rw [C.tensor_unit]
    exact key
  | comp t u ih ih' =>
    obtain ⟨wellTyped, wellTyped', composable⟩ := wellTyped
    simp only [run, dom, cod]
    rw [ih' wellTyped' into, ← composable]
    exact ih wellTyped (composable ▸ u.run_into wellTyped' into)
  | whisk P' N' t ih =>
    have key := ih wellTyped (N := C.tensor N N') (V := C.tensor V P')
      (ψ := ψ) ⟨by rw [into.dom]; simp only [cod, C.tensor_assoc],
        by rw [into.cod]; simp only [cod, C.tensor_assoc]⟩
    simp only [run, dom, cod, C.tensor_assoc] at key ⊢
    exact key

/-- Running is natural in the negative object whiskered on the left. -/
theorem Term.run_comp_neg (t : Term C) (wellTyped : t.WellTyped) (f : C.Hom)
    {B P N V : C.Ob} {ψ : C.Hom}
    (into : Into C B P (C.tensor N (C.tensor (C.dom f) V)) t.cod ψ) :
    t.run B P (C.tensor N (C.tensor (C.cod f) V))
        (C.comp ψ (C.whiskerLeft (C.tensor B N)
          (C.whiskerRight f (C.tensor V t.cod.2))))
      = C.comp (t.run B P (C.tensor N (C.tensor (C.dom f) V)) ψ)
        (C.whiskerLeft (C.tensor B N) (C.whiskerRight f (C.tensor V t.dom.2))) := by
  induction t generalizing P V ψ with
  | pos g =>
    obtain ⟨dom_ψ, cod_ψ⟩ := into
    simp only [cod] at dom_ψ cod_ψ
    simp only [run, dom, cod]
    exact (C.assoc _ _ _ (by typing) (by typing)).symm
  | neg g =>
    obtain ⟨dom_ψ, cod_ψ⟩ := into
    simp only [cod] at dom_ψ cod_ψ
    have exchange := C.exchange (C.whiskerRight f V) g
    rw [C.dom_whiskerRight, C.cod_whiskerRight] at exchange
    simp only [run, dom, cod, C.whiskerRight_tensor]
    rw [← C.tensor_assoc B N, ← C.tensor_assoc B N, C.tensor_whiskerLeft (C.tensor B N),
      C.tensor_whiskerLeft (C.tensor B N)]
    refine C.comp_comp_right ψ ?_ (by typing) (by typing) (by typing) (by typing)
    rw [← C.whiskerLeft_comp _ _ _ (by typing), ← C.whiskerLeft_comp _ _ _ (by typing),
      exchange]
  | cup X =>
    obtain ⟨dom_ψ, cod_ψ⟩ := into
    simp only [cod] at dom_ψ cod_ψ
    simp only [run, dom, cod]
    rw [C.comp_whiskerRight _ _ _ (by typing), C.whisker_assoc, ← C.whiskerRight_tensor,
      C.tensor_unit]
  | cap X =>
    obtain ⟨dom_ψ, cod_ψ⟩ := into
    simp only [cod] at dom_ψ cod_ψ
    simp only [run, dom, cod]
    have key := C.tightening_right P (C.tensor B (C.tensor N (C.tensor (C.dom f) V))) X ψ
      (C.whiskerLeft (C.tensor B N) (C.whiskerRight f V)) dom_ψ (by typing) (by typing)
    rw [C.whisker_assoc, ← C.whiskerRight_tensor, C.cod_whiskerLeft,
      C.cod_whiskerRight, C.tensor_assoc B N] at key
    rw [C.tensor_unit]
    exact key
  | comp t u ih ih' =>
    obtain ⟨wellTyped, wellTyped', composable⟩ := wellTyped
    simp only [run, dom, cod]
    rw [ih' wellTyped' into, ← composable]
    exact ih wellTyped (composable ▸ u.run_into wellTyped' into)
  | whisk P' N' t ih =>
    have key := ih wellTyped (P := C.tensor P P') (V := C.tensor V N')
      (ψ := ψ) ⟨by rw [into.dom]; simp only [cod, C.tensor_assoc],
        by rw [into.cod]; simp only [cod, C.tensor_assoc]⟩
    simp only [run, dom, cod, C.tensor_assoc] at key ⊢
    exact key

/-- The geometry of delayed interaction is sound: equivalent terms run the
same. -/
theorem Eqv.run_eq {t u : Term C} (eqv : Eqv C t u) (wellTyped : t.WellTyped)
    {B P N : C.Ob} {ψ : C.Hom} (into : Into C B P N t.cod ψ) :
    t.run B P N ψ = u.run B P N ψ := by
  induction eqv generalizing P N ψ with
  | refl => rfl
  | symm eqv ih =>
    exact (ih (eqv.wellTyped_iff.mpr wellTyped) (by rw [eqv.cod_eq]; exact into)).symm
  | trans eqv _ ih ih' =>
    exact (ih wellTyped into).trans
      (ih' (eqv.wellTyped_iff.mp wellTyped) (by rw [← eqv.cod_eq]; exact into))
  | comp eqv eqv' ih ih' =>
    obtain ⟨wellTyped, wellTyped', composable⟩ := wellTyped
    simp only [run]
    rw [← ih' wellTyped' into]
    exact ih wellTyped (composable ▸ Term.run_into _ wellTyped' into)
  | whisk P' N' _ ih => exact ih wellTyped (Into.whisk into)
  | assoc => rfl
  | pos_comp f g composable =>
    obtain ⟨dom_ψ, cod_ψ⟩ := into
    simp only [cod] at dom_ψ cod_ψ
    simp only [run]
    rw [C.whiskerLeft_comp _ _ _ composable]
    exact C.assoc _ _ _ (by typing) (by typing)
  | neg_comp f g composable =>
    obtain ⟨dom_ψ, cod_ψ⟩ := into
    simp only [cod] at dom_ψ cod_ψ
    simp only [run]
    rw [C.whiskerLeft_comp _ _ _ composable]
    exact (C.assoc _ _ _ (by typing) (by typing)).symm
  | pos_id_comp t X dom_t =>
    have into' := Term.run_into t wellTyped.2.1 into
    simp only [run]
    rw [C.whiskerLeft_id]
    exact C.id_comp_of (by rw [into'.dom, dom_t])
  | comp_pos_id t X cod_t =>
    obtain ⟨dom_ψ, cod_ψ⟩ := into
    simp only [cod] at dom_ψ cod_ψ
    simp only [run]
    rw [C.whiskerLeft_id, C.id_comp_of (by typing)]
  | neg_id_comp t X dom_t =>
    have into' := Term.run_into t wellTyped.2.1 into
    simp only [run]
    rw [C.whiskerLeft_id]
    exact C.comp_id_of (by rw [into'.cod, dom_t, C.tensor_assoc])
  | comp_neg_id t X cod_t =>
    obtain ⟨dom_ψ, cod_ψ⟩ := into
    simp only [cod] at dom_ψ cod_ψ
    simp only [run]
    rw [C.whiskerLeft_id, C.comp_id_of (by typing)]
  | whisk_unit t => simp only [run, C.tensor_unit]
  | whisk_whisk P' N' P'' N'' t => simp only [run, C.tensor_assoc]
  | whisk_comp => rfl
  | whisk_pos P' f => simp only [run, C.tensor_whiskerLeft]
  | whisk_neg N' f =>
    simp only [run]
    rw [← C.tensor_whiskerLeft, C.tensor_assoc]
  | nat_pos f u =>
    obtain ⟨dom_ψ, cod_ψ⟩ := into
    simp only [cod] at dom_ψ cod_ψ
    have key := u.run_pos_comp wellTyped.2.1 f (B := B) (P := P) (N := N)
      (V := C.unit) (ψ := ψ) ⟨by typing, by typing⟩
    simp only [run, C.tensor_unit, C.unit_tensor] at key ⊢
    exact key.symm
  | nat_neg f u =>
    obtain ⟨dom_ψ, cod_ψ⟩ := into
    simp only [cod] at dom_ψ cod_ψ
    have key := u.run_comp_neg wellTyped.2.1 f (B := B) (P := P) (N := N)
      (V := C.unit) (ψ := ψ) ⟨by typing, by typing⟩
    simp only [run, C.tensor_unit, C.unit_tensor] at key ⊢
    exact key.symm
  | cup_nat f =>
    obtain ⟨dom_ψ, cod_ψ⟩ := into
    simp only [cod] at dom_ψ cod_ψ
    have key := C.exchange ψ f
    rw [dom_ψ, cod_ψ] at key
    simp only [run]
    exact key
  | cap_nat f =>
    obtain ⟨dom_ψ, cod_ψ⟩ := into
    simp only [cod] at dom_ψ cod_ψ
    simp only [run, C.tensor_unit]
    exact C.sliding P (C.tensor B N) (C.cod f) (C.dom f) ψ f (by typing) (by typing)
      rfl rfl
  | cup_unit =>
    obtain ⟨dom_ψ, cod_ψ⟩ := into
    simp only [cod] at dom_ψ cod_ψ
    simp only [run]
    rw [C.whiskerRight_unit, C.whiskerLeft_id, C.id_comp_of dom_ψ]
  | cap_unit =>
    obtain ⟨dom_ψ, cod_ψ⟩ := into
    simp only [cod] at dom_ψ cod_ψ
    simp only [run]
    rw [C.whiskerLeft_id, C.id_comp_of (by typing)]
    exact C.vanishing P (C.tensor B N) ψ (by typing) (by typing)
  | cup_tensor X Y => exact C.whiskerRight_tensor ψ X Y
  | cap_tensor X Y =>
    obtain ⟨dom_ψ, cod_ψ⟩ := into
    simp only [cod] at dom_ψ cod_ψ
    simp only [run]
    rw [← C.tensor_assoc B N X]
    exact C.joining P (C.tensor B N) X Y ψ dom_ψ (by typing)
  | loop_pos X Y M f dom_f cod_f =>
    obtain ⟨dom_ψ, cod_ψ⟩ := into
    simp only [cod] at dom_ψ cod_ψ
    rw [C.cod_feedback X Y M f dom_f cod_f] at dom_ψ
    have key := C.tightening_right (C.tensor P X) (C.tensor P Y) M (C.whiskerLeft P f) ψ
      (by typing) (by typing) dom_ψ
    simp only [run, C.tensor_unit] at key cod_ψ ⊢
    rw [C.strength P X Y M f dom_f cod_f, ← key, cod_ψ]
  | loop_neg X Y M f dom_f cod_f =>
    obtain ⟨dom_ψ, cod_ψ⟩ := into
    simp only [cod] at dom_ψ cod_ψ
    rw [C.dom_feedback X Y M f dom_f cod_f] at cod_ψ
    have key := C.tightening_left (C.tensor (C.tensor B N) X) (C.tensor (C.tensor B N) Y) M
      (C.whiskerLeft (C.tensor B N) f) ψ (by typing) (by typing) (by typing)
    simp only [run, C.tensor_unit] at key dom_ψ ⊢
    rw [C.strength (C.tensor B N) X Y M f dom_f cod_f, ← key, dom_ψ, C.tensor_assoc B N Y]

end DisCoLean.Feedback
