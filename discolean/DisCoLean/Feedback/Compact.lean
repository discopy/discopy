import DisCoLean.Feedback.Functor

/-!
# Compact semicategories

A compact semicategory has two feedback categories, the positive one `pos`
and the negative one `neg`, and for objects the pairs `(X⁺, X⁻)` of an object
of each, read `X⁺ ⊗ X⁻`. Its morphisms compose, are whiskered by an object on
the left, and are compared up to `eqv`. Among them:

- `posHom f : (dom f, I) ⟶ (cod f, I)` for a morphism `f` of `pos`, and
  `negHom g : (I, cod g) ⟶ (I, dom g)` for a morphism `g` of `neg`: the
  positive morphisms are `pos` and the negative ones the opposite of `neg`,
  both subcategories, whose identities are identities for every morphism.
- The half-delays `posHalf` from `pos` to `neg` and `negHalf` back, feedback
  functors, contravariant between the positive and the negative morphisms.
  Either composite is the delay.
- `cup X : (X, posHalf X) ⟶ (I, I)` for a positive object `X`, and
  `cap Y : (I, I) ⟶ (negHalf Y, Y)` for a negative object `Y`, both monoidal
  and dinatural: a morphism slides around either, through a half-delay.
- The feedback of `pos` and that of `neg` are the loop of a cap and a cup.

There is no identity on a mixed object and no snake equation, hence a
semicategory: the snake of a cap and a cup goes from an object to its delay.
Both half-delays preserve the feedback, `posHalf_feedback` and
`negHalf_feedback`: with either composite the delay, which makes them preserve
it too, they are feedback functors, `posHalfFunctor` and `negHalfFunctor`.
Freeness uses the first, see `DisCoLean.Feedback.Free`, and the second is why
the delay of a feedback category is asked to preserve its feedback.
-/

namespace DisCoLean.Feedback

universe u v w u' v' w'

/-- A compact semicategory, with morphisms untyped and compared up to `eqv`. -/
structure CompactSemicategory where
  pos : StrictFeedback.{u, v}
  neg : StrictFeedback.{u, v}
  Hom : Type w
  eqv : Hom → Hom → Prop
  eqv_refl : ∀ f, eqv f f
  eqv_symm : ∀ {f g}, eqv f g → eqv g f
  eqv_trans : ∀ {f g h}, eqv f g → eqv g h → eqv f h
  dom : Hom → pos.Ob × neg.Ob
  cod : Hom → pos.Ob × neg.Ob
  dom_congr : ∀ {f g}, eqv f g → dom f = dom g
  cod_congr : ∀ {f g}, eqv f g → cod f = cod g
  comp : Hom → Hom → Hom
  dom_comp : ∀ f g, cod f = dom g → dom (comp f g) = dom f
  cod_comp : ∀ f g, cod f = dom g → cod (comp f g) = cod g
  comp_congr : ∀ {f f' g g'}, eqv f f' → eqv g g' → eqv (comp f g) (comp f' g')
  /-- Composition is associative: a semicategory. -/
  assoc : ∀ f g h, cod f = dom g → cod g = dom h →
    eqv (comp (comp f g) h) (comp f (comp g h))
  /-- Whiskering by a positive and a negative object on the left. -/
  whisk : pos.Ob → neg.Ob → Hom → Hom
  dom_whisk : ∀ P N f,
    dom (whisk P N f) = (pos.tensor P (dom f).1, neg.tensor N (dom f).2)
  cod_whisk : ∀ P N f,
    cod (whisk P N f) = (pos.tensor P (cod f).1, neg.tensor N (cod f).2)
  whisk_congr : ∀ P N {f g}, eqv f g → eqv (whisk P N f) (whisk P N g)
  whisk_unit : ∀ f, eqv (whisk pos.unit neg.unit f) f
  whisk_whisk : ∀ P N P' N' f, eqv (whisk P N (whisk P' N' f))
    (whisk (pos.tensor P P') (neg.tensor N N') f)
  whisk_comp : ∀ P N f g, cod f = dom g →
    eqv (whisk P N (comp f g)) (comp (whisk P N f) (whisk P N g))
  /-- The positive morphisms, a subcategory. -/
  posHom : pos.Hom → Hom
  dom_posHom : ∀ f, dom (posHom f) = (pos.dom f, neg.unit)
  cod_posHom : ∀ f, cod (posHom f) = (pos.cod f, neg.unit)
  posHom_injective : ∀ {f g}, eqv (posHom f) (posHom g) → f = g
  posHom_comp : ∀ f g, pos.cod f = pos.dom g →
    eqv (posHom (pos.comp f g)) (comp (posHom f) (posHom g))
  posHom_id_comp : ∀ f X, dom f = (X, neg.unit) → eqv (comp (posHom (pos.id X)) f) f
  comp_posHom_id : ∀ f X, cod f = (X, neg.unit) → eqv (comp f (posHom (pos.id X))) f
  whisk_posHom : ∀ P f,
    eqv (whisk P neg.unit (posHom f)) (posHom (pos.whiskerLeft P f))
  /-- The negative morphisms, a subcategory: the opposite of `neg`. -/
  negHom : neg.Hom → Hom
  dom_negHom : ∀ f, dom (negHom f) = (pos.unit, neg.cod f)
  cod_negHom : ∀ f, cod (negHom f) = (pos.unit, neg.dom f)
  negHom_injective : ∀ {f g}, eqv (negHom f) (negHom g) → f = g
  negHom_comp : ∀ f g, neg.cod f = neg.dom g →
    eqv (negHom (neg.comp f g)) (comp (negHom g) (negHom f))
  negHom_id_comp : ∀ f X, dom f = (pos.unit, X) → eqv (comp (negHom (neg.id X)) f) f
  comp_negHom_id : ∀ f X, cod f = (pos.unit, X) → eqv (comp f (negHom (neg.id X))) f
  whisk_negHom : ∀ N f,
    eqv (whisk pos.unit N (negHom f)) (negHom (neg.whiskerLeft N f))
  /-- Whiskering by a positive object is natural in it. -/
  nat_pos : ∀ f u, eqv
    (comp (whisk pos.unit (dom u).2 (posHom (pos.whiskerRight f (dom u).1)))
      (whisk (pos.cod f) neg.unit u))
    (comp (whisk (pos.dom f) neg.unit u)
      (whisk pos.unit (cod u).2 (posHom (pos.whiskerRight f (cod u).1))))
  /-- Whiskering by a negative object is natural in it. -/
  nat_neg : ∀ f u, eqv
    (comp (whisk (dom u).1 neg.unit (negHom (neg.whiskerRight f (dom u).2)))
      (whisk pos.unit (neg.dom f) u))
    (comp (whisk pos.unit (neg.cod f) u)
      (whisk (cod u).1 neg.unit (negHom (neg.whiskerRight f (cod u).2))))
  /-- The half-delay of the positive category, into the negative one. -/
  posHalf : Monoidal.Functor pos.toStrictPremonoidal neg.toStrictPremonoidal
  /-- The half-delay of the negative category, into the positive one. -/
  negHalf : Monoidal.Functor neg.toStrictPremonoidal pos.toStrictPremonoidal
  negHalf_posHalf_ob : ∀ X, negHalf.ob (posHalf.ob X) = pos.delayOb X
  negHalf_posHalf : ∀ f, negHalf.map (posHalf.map f) = pos.delay f
  posHalf_negHalf_ob : ∀ X, posHalf.ob (negHalf.ob X) = neg.delayOb X
  posHalf_negHalf : ∀ f, posHalf.map (negHalf.map f) = neg.delay f
  /-- The half-delay of the positive category preserves the feedback. -/
  posHalf_feedback : ∀ X Y M f, pos.dom f = pos.tensor X (pos.delayOb M) →
    pos.cod f = pos.tensor Y M → posHalf.map (pos.feedback X Y M f)
      = neg.feedback (posHalf.ob X) (posHalf.ob Y) (posHalf.ob M) (posHalf.map f)
  /-- The half-delay of the negative category preserves the feedback. -/
  negHalf_feedback : ∀ X Y M g, neg.dom g = neg.tensor X (neg.delayOb M) →
    neg.cod g = neg.tensor Y M → negHalf.map (neg.feedback X Y M g)
      = pos.feedback (negHalf.ob X) (negHalf.ob Y) (negHalf.ob M) (negHalf.map g)
  /-- The cup of a positive object with its half-delay. -/
  cup : pos.Ob → Hom
  dom_cup : ∀ X, dom (cup X) = (X, posHalf.ob X)
  cod_cup : ∀ X, cod (cup X) = (pos.unit, neg.unit)
  /-- The cap of a negative object with its half-delay. -/
  cap : neg.Ob → Hom
  dom_cap : ∀ Y, dom (cap Y) = (pos.unit, neg.unit)
  cod_cap : ∀ Y, cod (cap Y) = (negHalf.ob Y, Y)
  /-- The cup is dinatural: a positive morphism slides to its half-delay. -/
  cup_nat : ∀ f, eqv
    (comp (whisk (pos.dom f) neg.unit (negHom (posHalf.map f))) (cup (pos.dom f)))
    (comp (whisk pos.unit (posHalf.ob (pos.cod f)) (posHom f)) (cup (pos.cod f)))
  /-- The cap is dinatural: a negative morphism slides to its half-delay. -/
  cap_nat : ∀ g, eqv
    (comp (cap (neg.cod g)) (whisk (negHalf.ob (neg.cod g)) neg.unit (negHom g)))
    (comp (cap (neg.dom g)) (whisk pos.unit (neg.dom g) (posHom (negHalf.map g))))
  /-- The cup and the cap are monoidal. -/
  cup_unit : eqv (cup pos.unit) (posHom (pos.id pos.unit))
  cap_unit : eqv (cap neg.unit) (posHom (pos.id pos.unit))
  cup_tensor : ∀ X Y, eqv (cup (pos.tensor X Y))
    (comp (whisk X (posHalf.ob X) (cup Y)) (cup X))
  cap_tensor : ∀ X Y, eqv (cap (neg.tensor X Y))
    (comp (cap X) (whisk (negHalf.ob X) X (cap Y)))
  /-- The feedback of the positive category is the loop of a cap and a cup. -/
  loop_pos : ∀ X Y M f, pos.dom f = pos.tensor X (pos.delayOb M) →
    pos.cod f = pos.tensor Y M → eqv (posHom (pos.feedback X Y M f))
      (comp (comp (whisk X neg.unit (cap (posHalf.ob M)))
        (whisk pos.unit (posHalf.ob M) (posHom f))) (whisk Y neg.unit (cup M)))
  /-- The feedback of the negative category is one too. -/
  loop_neg : ∀ X Y M g, neg.dom g = neg.tensor X (neg.delayOb M) →
    neg.cod g = neg.tensor Y M → eqv (negHom (neg.feedback X Y M g))
      (comp (comp (whisk pos.unit Y (cap M))
        (whisk (negHalf.ob M) neg.unit (negHom g))) (whisk pos.unit X (cup (negHalf.ob M))))

namespace CompactSemicategory

variable (D : CompactSemicategory.{u, v, w})

/-- The half-delay of the positive category is a feedback functor. -/
def posHalfFunctor : StrictFeedback.Functor D.pos D.neg where
  toFunctor := D.posHalf
  ob_delayOb X := by rw [← D.negHalf_posHalf_ob, D.posHalf_negHalf_ob]
  map_delay f := by rw [← D.negHalf_posHalf, D.posHalf_negHalf]
  map_feedback := D.posHalf_feedback

/-- The half-delay of the negative category is a feedback functor. -/
def negHalfFunctor : StrictFeedback.Functor D.neg D.pos where
  toFunctor := D.negHalf
  ob_delayOb X := by rw [← D.posHalf_negHalf_ob, D.negHalf_posHalf_ob]
  map_delay f := by rw [← D.posHalf_negHalf, D.negHalf_posHalf]
  map_feedback := D.negHalf_feedback

/-- A functor of compact semicategories: a feedback functor on the positive
categories and one on the negative ones that commute with the half-delays,
and a map of morphisms that preserves everything else, up to `eqv`. -/
structure Functor (D : CompactSemicategory.{u, v, w})
    (D' : CompactSemicategory.{u', v', w'}) where
  pos : StrictFeedback.Functor D.pos D'.pos
  neg : StrictFeedback.Functor D.neg D'.neg
  map : D.Hom → D'.Hom
  map_congr : ∀ {f g}, D.eqv f g → D'.eqv (map f) (map g)
  dom_map : ∀ f, D'.dom (map f) = (pos.ob (D.dom f).1, neg.ob (D.dom f).2)
  cod_map : ∀ f, D'.cod (map f) = (pos.ob (D.cod f).1, neg.ob (D.cod f).2)
  map_comp : ∀ f g, D.cod f = D.dom g →
    D'.eqv (map (D.comp f g)) (D'.comp (map f) (map g))
  map_whisk : ∀ P N f,
    D'.eqv (map (D.whisk P N f)) (D'.whisk (pos.ob P) (neg.ob N) (map f))
  map_posHom : ∀ f, D'.eqv (map (D.posHom f)) (D'.posHom (pos.map f))
  map_negHom : ∀ f, D'.eqv (map (D.negHom f)) (D'.negHom (neg.map f))
  map_cup : ∀ X, D'.eqv (map (D.cup X)) (D'.cup (pos.ob X))
  map_cap : ∀ Y, D'.eqv (map (D.cap Y)) (D'.cap (neg.ob Y))
  ob_posHalf : ∀ X, neg.ob (D.posHalf.ob X) = D'.posHalf.ob (pos.ob X)
  map_posHalf : ∀ f, neg.map (D.posHalf.map f) = D'.posHalf.map (pos.map f)
  ob_negHalf : ∀ Y, pos.ob (D.negHalf.ob Y) = D'.negHalf.ob (neg.ob Y)
  map_negHalf : ∀ g, pos.map (D.negHalf.map g) = D'.negHalf.map (neg.map g)

end CompactSemicategory

end DisCoLean.Feedback
