import DisCoLean.Feedback.Category
import DisCoLean.Monoidal.Functor

/-!
# Feedback functors

A feedback functor is a strict monoidal functor between feedback categories
that preserves the delay and the feedback, all on the nose. The identity and
the delay of a feedback category are feedback functors on it, the delay by
the law `StrictFeedback.delay_feedback`.
-/

namespace DisCoLean.Feedback

universe u v u' v'

namespace StrictFeedback

/-- A feedback functor: a strict monoidal functor that preserves the delay
and the feedback. -/
structure Functor (C : StrictFeedback.{u, v}) (D : StrictFeedback.{u', v'}) extends
    Monoidal.Functor C.toStrictPremonoidal D.toStrictPremonoidal where
  ob_delayOb : ∀ X, ob (C.delayOb X) = D.delayOb (ob X)
  map_delay : ∀ f, map (C.delay f) = D.delay (map f)
  map_feedback : ∀ X Y M f, C.dom f = C.tensor X (C.delayOb M) →
    C.cod f = C.tensor Y M →
    map (C.feedback X Y M f) = D.feedback (ob X) (ob Y) (ob M) (map f)

variable (C : StrictFeedback.{u, v})

/-- The identity of a feedback category, a feedback functor. -/
def idFunctor : Functor C C where
  ob X := X
  map f := f
  dom_map _ := rfl
  cod_map _ := rfl
  map_id _ := rfl
  map_comp _ _ _ := rfl
  ob_unit := rfl
  ob_tensor _ _ := rfl
  map_whiskerLeft _ _ := rfl
  map_whiskerRight _ _ := rfl
  ob_delayOb _ := rfl
  map_delay _ := rfl
  map_feedback _ _ _ _ _ _ := rfl

/-- The delay of a feedback category, a feedback functor. -/
def delayFunctor : Functor C C where
  ob := C.delayOb
  map := C.delay
  dom_map := C.dom_delay
  cod_map := C.cod_delay
  map_id := C.delay_id
  map_comp := C.delay_comp
  ob_unit := C.delayOb_unit
  ob_tensor := C.delayOb_tensor
  map_whiskerLeft := C.delay_whiskerLeft
  map_whiskerRight := C.delay_whiskerRight
  ob_delayOb _ := rfl
  map_delay _ := rfl
  map_feedback := C.delay_feedback

end StrictFeedback

end DisCoLean.Feedback
