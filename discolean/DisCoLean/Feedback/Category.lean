import DisCoLean.Monoidal.Category

/-!
# Feedback categories

A feedback category is a strict monoidal category with a strict monoidal
endofunctor, the delay, and an operator taking `f : X ⊗ ∂M ⟶ Y ⊗ M` to
`feedback X Y M f : X ⟶ Y`, the memory `M` on the right, with the five laws of
Katis, Sabadini and Walters (2002) as Di Lavore, de Felice and Román (2022)
state them with a delay: vanishing, joining, strength, tightening and sliding.
There is no symmetry. Morphisms are untyped, see `DisCoLean.Cat.Category`.

The laws are those of `discopy.abc.FeedbackCategory`, under the same
names, with strength stated for an object where the Python tensors a
morphism, which tightening makes the same. What the compiled
`DisCoLean.ABC.FeedbackCategory` leaves out is asked here: the delay is a
functor, strict monoidal, and the tensor is strictly associative and unital on
objects. No theorem links the two structures yet.

The sixth law, `delay_feedback`, is not in the papers: the delay of a
feedback is the feedback of the delay, i.e. the delay is a feedback functor. The half-delays of a compact semicategory are feedback
functors and compose to the delay, so that a feedback category embeds in one
only if it satisfies this law, see `DisCoLean.Feedback.Compact`.
-/

namespace DisCoLean.Feedback

universe u v

open DisCoLean.Cat DisCoLean.Monoidal

/-- A strict feedback category: a strict premonoidal category whose
whiskerings commute, i.e. a strict monoidal category, with a delay and a
feedback over a memory on the right. -/
structure StrictFeedback extends StrictPremonoidal.{u, v} where
  /-- The interchange law, on whiskerings. -/
  exchange : ∀ f g, comp (whiskerRight f (dom g)) (whiskerLeft (cod f) g)
    = comp (whiskerLeft (dom f) g) (whiskerRight f (cod g))
  delayOb : Ob → Ob
  delay : Hom → Hom
  delayOb_unit : delayOb unit = unit
  delayOb_tensor : ∀ X Y, delayOb (tensor X Y) = tensor (delayOb X) (delayOb Y)
  dom_delay : ∀ f, dom (delay f) = delayOb (dom f)
  cod_delay : ∀ f, cod (delay f) = delayOb (cod f)
  delay_id : ∀ X, delay (id X) = id (delayOb X)
  delay_comp : ∀ f g, cod f = dom g → delay (comp f g) = comp (delay f) (delay g)
  delay_whiskerLeft : ∀ X f,
    delay (whiskerLeft X f) = whiskerLeft (delayOb X) (delay f)
  delay_whiskerRight : ∀ f X,
    delay (whiskerRight f X) = whiskerRight (delay f) (delayOb X)
  /-- `feedback X Y M f : X ⟶ Y` for `f : X ⊗ ∂M ⟶ Y ⊗ M`. -/
  feedback : Ob → Ob → Ob → Hom → Hom
  dom_feedback : ∀ X Y M f, dom f = tensor X (delayOb M) → cod f = tensor Y M →
    dom (feedback X Y M f) = X
  cod_feedback : ∀ X Y M f, dom f = tensor X (delayOb M) → cod f = tensor Y M →
    cod (feedback X Y M f) = Y
  /-- Feeding back the unit does nothing. -/
  vanishing : ∀ X Y f, dom f = X → cod f = Y → feedback X Y unit f = f
  /-- Feeding back a tensor is feeding back its factors in turn. -/
  joining : ∀ X Y M N f, dom f = tensor X (delayOb (tensor M N)) →
    cod f = tensor Y (tensor M N) → feedback X Y (tensor M N) f
      = feedback X Y M (feedback (tensor X (delayOb M)) (tensor Y M) N f)
  /-- Feedback commutes with whiskering on the left. -/
  strength : ∀ U X Y M f, dom f = tensor X (delayOb M) → cod f = tensor Y M →
    whiskerLeft U (feedback X Y M f)
      = feedback (tensor U X) (tensor U Y) M (whiskerLeft U f)
  /-- Feedback is natural in its domain and its codomain. -/
  tightening : ∀ X Y M f g h, dom f = tensor X (delayOb M) → cod f = tensor Y M →
    cod g = X → dom h = Y →
    feedback (dom g) (cod h) M
        (comp (comp (whiskerRight g (delayOb M)) f) (whiskerRight h M))
      = comp (comp g (feedback X Y M f)) h
  /-- A morphism slides around the feedback, delayed on its way back in. -/
  sliding : ∀ X Y M N f k, dom f = tensor X (delayOb M) → cod f = tensor Y N →
    dom k = N → cod k = M → feedback X Y M (comp f (whiskerLeft Y k))
      = feedback X Y N (comp (whiskerLeft X (delay k)) f)
  /-- The delay preserves the feedback: it is a feedback functor. -/
  delay_feedback : ∀ X Y M f, dom f = tensor X (delayOb M) → cod f = tensor Y M →
    delay (feedback X Y M f)
      = feedback (delayOb X) (delayOb Y) (delayOb M) (delay f)

/-- Close a goal on the domain or the codomain of a morphism, or on objects,
with the typing rules of a feedback category and the hypotheses at hand. -/
macro "typing" : tactic => `(tactic| simp [*, Category.dom_id, Category.cod_id,
  Category.dom_comp, Category.cod_comp, StrictPremonoidal.dom_whiskerLeft,
  StrictPremonoidal.cod_whiskerLeft, StrictPremonoidal.dom_whiskerRight,
  StrictPremonoidal.cod_whiskerRight, StrictPremonoidal.unit_tensor,
  StrictPremonoidal.tensor_unit, StrictPremonoidal.tensor_assoc,
  StrictFeedback.dom_delay, StrictFeedback.cod_delay, StrictFeedback.delayOb_unit,
  StrictFeedback.delayOb_tensor, StrictFeedback.dom_feedback,
  StrictFeedback.cod_feedback])

namespace StrictFeedback

variable (C : StrictFeedback.{u, v})

/-- Composing with an identity on the left, given the domain. -/
theorem id_comp_of {X : C.Ob} {f : C.Hom} (dom_f : C.dom f = X) :
    C.comp (C.id X) f = f := by
  rw [← dom_f, C.id_comp]

/-- Composing with an identity on the right, given the codomain. -/
theorem comp_id_of {X : C.Ob} {f : C.Hom} (cod_f : C.cod f = X) :
    C.comp f (C.id X) = f := by
  rw [← cod_f, C.comp_id]

/-- Replace two morphisms composed before a third. -/
theorem comp_comp_left {a b a' b' : C.Hom} (f : C.Hom)
    (equal : C.comp a b = C.comp a' b') (composable : C.cod a = C.dom b)
    (cod_b : C.cod b = C.dom f) (composable' : C.cod a' = C.dom b')
    (cod_b' : C.cod b' = C.dom f) :
    C.comp a (C.comp b f) = C.comp a' (C.comp b' f) := by
  rw [← C.assoc _ _ _ composable cod_b, equal, C.assoc _ _ _ composable' cod_b']

/-- Replace two morphisms composed after a third. -/
theorem comp_comp_right {a b a' b' : C.Hom} (f : C.Hom)
    (equal : C.comp a b = C.comp a' b') (dom_a : C.cod f = C.dom a)
    (composable : C.cod a = C.dom b) (dom_a' : C.cod f = C.dom a')
    (composable' : C.cod a' = C.dom b') :
    C.comp (C.comp f a) b = C.comp (C.comp f a') b' := by
  rw [C.assoc _ _ _ dom_a composable, equal, ← C.assoc _ _ _ dom_a' composable']

/-- Feedback is natural in its domain. -/
theorem tightening_left (X Y M : C.Ob) (f g : C.Hom)
    (dom_f : C.dom f = C.tensor X (C.delayOb M)) (cod_f : C.cod f = C.tensor Y M)
    (cod_g : C.cod g = X) :
    C.feedback (C.dom g) Y M (C.comp (C.whiskerRight g (C.delayOb M)) f)
      = C.comp g (C.feedback X Y M f) := by
  have composable : C.cod (C.whiskerRight g (C.delayOb M)) = C.dom f := by typing
  have key := C.tightening X Y M f g (C.id Y) dom_f cod_f cod_g (C.dom_id Y)
  rw [C.id_whiskerRight, C.cod_id,
    C.comp_id_of (f := C.comp (C.whiskerRight g (C.delayOb M)) f)
      ((C.cod_comp _ _ composable).trans cod_f),
    C.comp_id_of (f := C.comp g (C.feedback X Y M f))] at key
  · exact key
  · rw [C.cod_comp _ _ (cod_g.trans (C.dom_feedback X Y M f dom_f cod_f).symm),
      C.cod_feedback X Y M f dom_f cod_f]

/-- Feedback is natural in its codomain. -/
theorem tightening_right (X Y M : C.Ob) (f h : C.Hom)
    (dom_f : C.dom f = C.tensor X (C.delayOb M)) (cod_f : C.cod f = C.tensor Y M)
    (dom_h : C.dom h = Y) :
    C.feedback X (C.cod h) M (C.comp f (C.whiskerRight h M))
      = C.comp (C.feedback X Y M f) h := by
  have key := C.tightening X Y M f (C.id X) h dom_f cod_f (C.cod_id X) dom_h
  rw [C.id_whiskerRight, C.dom_id, C.id_comp_of dom_f,
    C.id_comp_of (C.dom_feedback X Y M f dom_f cod_f)] at key
  exact key

end StrictFeedback

end DisCoLean.Feedback
