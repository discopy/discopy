import DisCoLean.Feedback.Category

/-!
# The compact semicategory a feedback category generates

A feedback category `C` generates a compact semicategory, given here by
generators and equations: `DisCoLean.Feedback.Free` makes them a
`CompactSemicategory` and proves it the free one on `C`. An object is a pair `(X⁺, X⁻)` of objects of `C`, a positive and a
negative one, read `X⁺ ⊗ X⁻`. The half-delay from positive to negative is the
identity of `C` and the one back is its delay. A morphism is a term below up
to the equations `Eqv`:

- `pos f : (dom f, I) ⟶ (cod f, I)`, a morphism of `C` as a positive one,
- `neg f : (I, cod f) ⟶ (I, dom f)`, the same as a negative one, reversed,
- `cup X : (X, X) ⟶ (I, I)` and `cap X : (I, I) ⟶ (∂X, X)`,
- `comp t u`, the term `t` then `u`,
- `whisk P N t : (P ⊗ X⁺, N ⊗ X⁻) ⟶ (P ⊗ Y⁺, N ⊗ Y⁻)` for `t : X ⟶ Y`.

Terms are untyped, as the morphisms of `C` are: `Term.WellTyped` says which
compose. Each equation holds its two sides parallel, and well typed together.
-/

namespace DisCoLean.Feedback

universe u v

/-- The terms of the compact semicategory a feedback category generates. -/
inductive Term (C : StrictFeedback.{u, v}) : Type (max u v) where
  | pos : C.Hom → Term C
  | neg : C.Hom → Term C
  | cup : C.Ob → Term C
  | cap : C.Ob → Term C
  | comp : Term C → Term C → Term C
  | whisk : C.Ob → C.Ob → Term C → Term C

namespace Term

variable {C : StrictFeedback.{u, v}}

/-- The domain of a term: a positive and a negative object. -/
def dom : Term C → C.Ob × C.Ob
  | pos f => (C.dom f, C.unit)
  | neg f => (C.unit, C.cod f)
  | cup X => (X, X)
  | cap _ => (C.unit, C.unit)
  | comp t _ => t.dom
  | whisk P N t => (C.tensor P t.dom.1, C.tensor N t.dom.2)

/-- The codomain of a term. -/
def cod : Term C → C.Ob × C.Ob
  | pos f => (C.cod f, C.unit)
  | neg f => (C.unit, C.dom f)
  | cup _ => (C.unit, C.unit)
  | cap X => (C.delayOb X, X)
  | comp _ u => u.cod
  | whisk P N t => (C.tensor P t.cod.1, C.tensor N t.cod.2)

/-- A term is well typed when the terms it composes are composable. -/
def WellTyped : Term C → Prop
  | comp t u => t.WellTyped ∧ u.WellTyped ∧ t.cod = u.dom
  | whisk _ _ t => t.WellTyped
  | _ => True

end Term

open Term in
/-- The equations of the compact semicategory a feedback category generates. -/
inductive Eqv (C : StrictFeedback.{u, v}) : Term C → Term C → Prop where
  | refl (t) : Eqv C t t
  | symm {t u} : Eqv C t u → Eqv C u t
  | trans {t u v} : Eqv C t u → Eqv C u v → Eqv C t v
  | comp {t t' u u'} : Eqv C t t' → Eqv C u u' → Eqv C (comp t u) (comp t' u')
  | whisk (P N) {t t'} : Eqv C t t' → Eqv C (whisk P N t) (whisk P N t')
  /-- Composition is associative: a semicategory. -/
  | assoc (t u v) : Eqv C (comp (comp t u) v) (comp t (comp u v))
  /-- The positive morphisms are a subcategory. -/
  | pos_comp (f g) : C.cod f = C.dom g →
      Eqv C (pos (C.comp f g)) (comp (pos f) (pos g))
  /-- The negative morphisms are a subcategory, the opposite of `C`. -/
  | neg_comp (f g) : C.cod f = C.dom g →
      Eqv C (neg (C.comp f g)) (comp (neg g) (neg f))
  /-- The identity of a positive object is one for every morphism. -/
  | pos_id_comp (t X) : t.dom = (X, C.unit) → Eqv C (comp (pos (C.id X)) t) t
  | comp_pos_id (t X) : t.cod = (X, C.unit) → Eqv C (comp t (pos (C.id X))) t
  /-- The identity of a negative object is one for every morphism. -/
  | neg_id_comp (t X) : t.dom = (C.unit, X) → Eqv C (comp (neg (C.id X)) t) t
  | comp_neg_id (t X) : t.cod = (C.unit, X) → Eqv C (comp t (neg (C.id X))) t
  /-- Whiskering is an action of the objects on the morphisms. -/
  | whisk_unit (t) : Eqv C (whisk C.unit C.unit t) t
  | whisk_whisk (P N P' N' t) :
      Eqv C (whisk P N (whisk P' N' t)) (whisk (C.tensor P P') (C.tensor N N') t)
  | whisk_comp (P N t u) : t.cod = u.dom →
      Eqv C (whisk P N (comp t u)) (comp (whisk P N t) (whisk P N u))
  /-- Whiskering a positive morphism by a positive object is that of `C`. -/
  | whisk_pos (P f) : Eqv C (whisk P C.unit (pos f)) (pos (C.whiskerLeft P f))
  /-- Whiskering a negative morphism by a negative object is that of `C`. -/
  | whisk_neg (N f) : Eqv C (whisk C.unit N (neg f)) (neg (C.whiskerLeft N f))
  /-- Whiskering by a positive object is natural in it. -/
  | nat_pos (f u) : Eqv C
      (comp (whisk C.unit u.dom.2 (pos (C.whiskerRight f u.dom.1)))
        (whisk (C.cod f) C.unit u))
      (comp (whisk (C.dom f) C.unit u)
        (whisk C.unit u.cod.2 (pos (C.whiskerRight f u.cod.1))))
  /-- Whiskering by a negative object is natural in it. -/
  | nat_neg (f u) : Eqv C
      (comp (whisk u.dom.1 C.unit (neg (C.whiskerRight f u.dom.2)))
        (whisk C.unit (C.dom f) u))
      (comp (whisk C.unit (C.cod f) u)
        (whisk u.cod.1 C.unit (neg (C.whiskerRight f u.cod.2))))
  /-- The cup is dinatural: a morphism slides from one side to the other. -/
  | cup_nat (f) : Eqv C
      (comp (whisk (C.dom f) C.unit (neg f)) (cup (C.dom f)))
      (comp (whisk C.unit (C.cod f) (pos f)) (cup (C.cod f)))
  /-- The cap is dinatural: a morphism slides from one side to the other,
  delayed on the positive one. -/
  | cap_nat (f) : Eqv C
      (comp (cap (C.cod f)) (whisk (C.delayOb (C.cod f)) C.unit (neg f)))
      (comp (cap (C.dom f)) (whisk C.unit (C.dom f) (pos (C.delay f))))
  /-- The cup and the cap are monoidal. -/
  | cup_unit : Eqv C (cup C.unit) (pos (C.id C.unit))
  | cap_unit : Eqv C (cap C.unit) (pos (C.id C.unit))
  | cup_tensor (X Y) :
      Eqv C (cup (C.tensor X Y)) (comp (whisk X X (cup Y)) (cup X))
  | cap_tensor (X Y) :
      Eqv C (cap (C.tensor X Y)) (comp (cap X) (whisk (C.delayOb X) X (cap Y)))
  /-- The feedback of the positive category is the loop of a cap and a cup. -/
  | loop_pos (X Y M f) : C.dom f = C.tensor X (C.delayOb M) →
      C.cod f = C.tensor Y M → Eqv C (pos (C.feedback X Y M f))
        (comp (comp (whisk X C.unit (cap M)) (whisk C.unit M (pos f)))
          (whisk Y C.unit (cup M)))
  /-- The feedback of the opposite of the negative category is one too. -/
  | loop_neg (X Y M f) : C.dom f = C.tensor X (C.delayOb M) →
      C.cod f = C.tensor Y M → Eqv C (neg (C.feedback X Y M f))
        (comp (comp (whisk C.unit Y (cap M)) (whisk (C.delayOb M) C.unit (neg f)))
          (whisk C.unit X (cup (C.delayOb M))))

namespace Eqv

open Term

variable {C : StrictFeedback.{u, v}}

instance : Trans (Eqv C) (Eqv C) (Eqv C) := ⟨Eqv.trans⟩

/-- Equal terms are equivalent. -/
theorem of_eq {t u : Term C} (equal : t = u) : Eqv C t u :=
  equal ▸ Eqv.refl t

/-- Equivalent terms have the same domain. -/
theorem dom_eq {t u : Term C} (eqv : Eqv C t u) : t.dom = u.dom := by
  induction eqv with
  | refl => rfl
  | symm _ ih => exact ih.symm
  | trans _ _ ih ih' => exact ih.trans ih'
  | comp _ _ ih _ => exact ih
  | whisk P N _ ih => simp only [dom, ih]
  | pos_comp f g composable => simp only [dom, C.dom_comp f g composable]
  | neg_comp f g composable => simp only [dom, C.cod_comp f g composable]
  | pos_id_comp t X dom_t => simp only [dom, dom_t, C.dom_id]
  | neg_id_comp t X dom_t => simp only [dom, dom_t, C.cod_id]
  | loop_pos X Y M f dom_f cod_f =>
    simp only [dom, C.dom_feedback X Y M f dom_f cod_f]; typing
  | loop_neg X Y M f dom_f cod_f =>
    simp only [dom, C.cod_feedback X Y M f dom_f cod_f]; typing
  | _ => simp only [dom] <;> typing

/-- Equivalent terms have the same codomain. -/
theorem cod_eq {t u : Term C} (eqv : Eqv C t u) : t.cod = u.cod := by
  induction eqv with
  | refl => rfl
  | symm _ ih => exact ih.symm
  | trans _ _ ih ih' => exact ih.trans ih'
  | comp _ _ _ ih => exact ih
  | whisk P N _ ih => simp only [cod, ih]
  | pos_comp f g composable => simp only [cod, C.cod_comp f g composable]
  | neg_comp f g composable => simp only [cod, C.dom_comp f g composable]
  | comp_pos_id t X cod_t => simp only [cod, cod_t, C.cod_id]
  | comp_neg_id t X cod_t => simp only [cod, cod_t, C.dom_id]
  | loop_pos X Y M f dom_f cod_f =>
    simp only [cod, C.cod_feedback X Y M f dom_f cod_f]; typing
  | loop_neg X Y M f dom_f cod_f =>
    simp only [cod, C.dom_feedback X Y M f dom_f cod_f]; typing
  | _ => simp only [cod] <;> typing

/-- Equivalent terms are well typed together. -/
theorem wellTyped_iff {t u : Term C} (eqv : Eqv C t u) :
    t.WellTyped ↔ u.WellTyped := by
  induction eqv with
  | refl => rfl
  | symm _ ih => exact ih.symm
  | trans _ _ ih ih' => exact ih.trans ih'
  | comp eqv eqv' ih ih' =>
    simp only [WellTyped, ih, ih', eqv.cod_eq, eqv'.dom_eq]
  | whisk P N _ ih => simpa only [WellTyped] using ih
  | assoc t u v => simp only [WellTyped, dom, cod]; constructor <;> (intro h; simp [h])
  | pos_comp f g composable => simp [WellTyped, dom, cod, composable]
  | neg_comp f g composable => simp [WellTyped, dom, cod, composable]
  | pos_id_comp t X dom_t => simp [WellTyped, cod, dom_t, C.cod_id]
  | comp_pos_id t X cod_t => simp [WellTyped, dom, cod_t, C.dom_id]
  | neg_id_comp t X dom_t => simp [WellTyped, cod, dom_t, C.dom_id]
  | comp_neg_id t X cod_t => simp [WellTyped, dom, cod_t, C.cod_id]
  | whisk_comp P N t u composable => simp [WellTyped, dom, cod, composable]
  | loop_pos X Y M f dom_f cod_f => simp only [WellTyped, dom, cod]; typing
  | loop_neg X Y M f dom_f cod_f => simp only [WellTyped, dom, cod]; typing
  | _ => simp only [WellTyped, dom, cod] <;> typing

end Eqv

end DisCoLean.Feedback
