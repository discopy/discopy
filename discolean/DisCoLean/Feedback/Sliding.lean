import DisCoLean.Feedback.Compact

/-!
# Sliding, from the cup and the cap

In a compact semicategory the sliding of the feedback is two slidings, one
after the other. A morphism `k : N ⟶ M` on the memory of a loop slides first
through the cup, `cup_nat`, where it becomes the negative morphism of its
half-delay, then through the cap, `cap_nat`, where it becomes the positive
morphism of the half-delay of that, its delay:

    fb M (f ≫ Y ◁ k)
      = X ◁ cap ≫ f ≫ Y ◁ k ≫ Y ◁ cup        the loop
      = X ◁ cap ≫ neg (posHalf k) ≫ f ≫ Y ◁ cup   the cup slides
      = X ◁ cap ≫ X ◁ delay k ≫ f ≫ Y ◁ cup       the cap slides
      = fb N (X ◁ delay k ≫ f)                 the loop

In between, the negative morphism passes the positive one, `nat_pos`: they
are on different wires. `sliding_of_cup_cap` is this chain, and uses neither
the sliding law of the positive category nor that its inclusion is injective;
with the latter, `sliding_pos` is the law itself.
-/

namespace DisCoLean.Feedback.CompactSemicategory

universe u v w

open DisCoLean.Cat DisCoLean.Monoidal

variable (D : CompactSemicategory.{u, v, w})

/-- Close a goal on the domain or the codomain of a morphism of a compact
semicategory with its typing rules and the hypotheses at hand. -/
scoped macro "boundary" : tactic => `(tactic| simp [*, CompactSemicategory.dom_comp,
  CompactSemicategory.cod_comp, CompactSemicategory.dom_whisk,
  CompactSemicategory.cod_whisk, CompactSemicategory.dom_posHom,
  CompactSemicategory.cod_posHom, CompactSemicategory.dom_negHom,
  CompactSemicategory.cod_negHom, CompactSemicategory.dom_cup,
  CompactSemicategory.cod_cup, CompactSemicategory.dom_cap,
  CompactSemicategory.cod_cap, CompactSemicategory.negHalf_posHalf_ob,
  Monoidal.Functor.dom_map, Monoidal.Functor.cod_map, Category.dom_comp,
  Category.cod_comp, StrictPremonoidal.dom_whiskerLeft,
  StrictPremonoidal.cod_whiskerLeft, StrictPremonoidal.unit_tensor,
  StrictPremonoidal.tensor_unit, StrictFeedback.dom_delay, StrictFeedback.cod_delay])

/-- Whiskering twice is whiskering by the tensor, given what it is. -/
theorem whisk_whisk_of {P P' P'' : D.pos.Ob} {N N' N'' : D.neg.Ob} (f : D.Hom)
    (tensor_P : D.pos.tensor P P' = P'') (tensor_N : D.neg.tensor N N' = N'') :
    D.eqv (D.whisk P N (D.whisk P' N' f)) (D.whisk P'' N'' f) := by
  subst tensor_P tensor_N
  exact D.whisk_whisk P N P' N' f

variable (X Y M N : D.pos.Ob) (f k : D.pos.Hom)

/-- The cup slides: a positive morphism on the memory, before the cup, is
the negative morphism of its half-delay on the other side. -/
theorem cup_sliding (dom_k : D.pos.dom k = N) (cod_k : D.pos.cod k = M) : D.eqv
    (D.comp (D.whisk Y (D.posHalf.ob M) (D.posHom k)) (D.whisk Y D.neg.unit (D.cup M)))
    (D.comp (D.whisk (D.pos.tensor Y N) D.neg.unit (D.negHom (D.posHalf.map k)))
      (D.whisk Y D.neg.unit (D.cup N))) := by
  have slide := D.cup_nat k
  rw [dom_k, cod_k] at slide
  refine D.eqv_trans (D.comp_congr (D.eqv_symm (D.whisk_whisk_of (D.posHom k)
    (D.pos.tensor_unit Y) (D.neg.unit_tensor _))) (D.eqv_refl _)) ?_
  refine D.eqv_trans (D.eqv_symm (D.whisk_comp Y D.neg.unit _ _ (by boundary))) ?_
  refine D.eqv_trans (D.whisk_congr Y D.neg.unit (D.eqv_symm slide)) ?_
  refine D.eqv_trans (D.whisk_comp Y D.neg.unit _ _ (by boundary)) ?_
  exact D.comp_congr (D.whisk_whisk_of _ rfl (D.neg.unit_tensor _)) (D.eqv_refl _)

/-- The cap slides: the negative morphism of a half-delay, after the cap, is
the positive morphism of the delay on the other side. -/
theorem cap_sliding (dom_k : D.pos.dom k = N) (cod_k : D.pos.cod k = M) : D.eqv
    (D.comp (D.whisk X D.neg.unit (D.cap (D.posHalf.ob M)))
      (D.whisk (D.pos.tensor X (D.pos.delayOb M)) D.neg.unit (D.negHom (D.posHalf.map k))))
    (D.comp (D.whisk X D.neg.unit (D.cap (D.posHalf.ob N)))
      (D.whisk X (D.posHalf.ob N) (D.posHom (D.pos.delay k)))) := by
  have slide := D.cap_nat (D.posHalf.map k)
  simp only [Monoidal.Functor.dom_map, Monoidal.Functor.cod_map, dom_k, cod_k,
    D.negHalf_posHalf_ob, D.negHalf_posHalf] at slide
  refine D.eqv_trans (D.comp_congr (D.eqv_refl _) (D.eqv_symm (D.whisk_whisk_of _ rfl
    (D.neg.unit_tensor _)))) ?_
  refine D.eqv_trans (D.eqv_symm (D.whisk_comp X D.neg.unit _ _ (by boundary))) ?_
  refine D.eqv_trans (D.whisk_congr X D.neg.unit slide) ?_
  refine D.eqv_trans (D.whisk_comp X D.neg.unit _ _ (by boundary)) ?_
  exact D.comp_congr (D.eqv_refl _)
    (D.whisk_whisk_of _ (D.pos.tensor_unit X) (D.neg.unit_tensor _))

/-- The sliding of the feedback is the sliding of the cup then that of the
cap, with no use of the sliding law of the positive category. -/
theorem sliding_of_cup_cap (dom_f : D.pos.dom f = D.pos.tensor X (D.pos.delayOb M))
    (cod_f : D.pos.cod f = D.pos.tensor Y N) (dom_k : D.pos.dom k = N)
    (cod_k : D.pos.cod k = M) : D.eqv
    (D.posHom (D.pos.feedback X Y M (D.pos.comp f (D.pos.whiskerLeft Y k))))
    (D.posHom (D.pos.feedback X Y N (D.pos.comp (D.pos.whiskerLeft X (D.pos.delay k)) f))) := by
  have split : D.eqv
      (D.whisk D.pos.unit (D.posHalf.ob M) (D.posHom (D.pos.comp f (D.pos.whiskerLeft Y k))))
      (D.comp (D.whisk D.pos.unit (D.posHalf.ob M) (D.posHom f))
        (D.whisk Y (D.posHalf.ob M) (D.posHom k))) := by
    refine D.eqv_trans (D.whisk_congr _ _ (D.posHom_comp f _ (by typing))) ?_
    refine D.eqv_trans (D.whisk_comp _ _ _ _ (by boundary)) ?_
    refine D.comp_congr (D.eqv_refl _) ?_
    refine D.eqv_trans (D.whisk_congr _ _ (D.eqv_symm (D.whisk_posHom Y k))) ?_
    exact D.whisk_whisk_of _ (D.pos.unit_tensor Y) (D.neg.tensor_unit _)
  have pass := D.nat_pos f (D.negHom (D.posHalf.map k))
  simp only [D.dom_negHom, D.cod_negHom, Monoidal.Functor.dom_map,
    Monoidal.Functor.cod_map, dom_k, cod_k, dom_f, cod_f,
    StrictPremonoidal.whiskerRight_unit] at pass
  have join : D.eqv
      (D.comp (D.whisk X (D.posHalf.ob N) (D.posHom (D.pos.delay k)))
        (D.whisk D.pos.unit (D.posHalf.ob N) (D.posHom f)))
      (D.whisk D.pos.unit (D.posHalf.ob N)
        (D.posHom (D.pos.comp (D.pos.whiskerLeft X (D.pos.delay k)) f))) := by
    refine D.eqv_trans (D.comp_congr (D.eqv_symm (D.whisk_whisk_of _
      (D.pos.unit_tensor X) (D.neg.tensor_unit _))) (D.eqv_refl _)) ?_
    refine D.eqv_trans (D.comp_congr (D.whisk_congr _ _ (D.whisk_posHom X _))
      (D.eqv_refl _)) ?_
    refine D.eqv_trans (D.eqv_symm (D.whisk_comp _ _ _ _ (by boundary))) ?_
    exact D.whisk_congr _ _ (D.eqv_symm (D.posHom_comp _ f (by typing)))
  refine D.eqv_trans (D.loop_pos X Y M _ (by typing) (by typing)) ?_
  refine D.eqv_trans (D.comp_congr (D.comp_congr (D.eqv_refl _) split) (D.eqv_refl _)) ?_
  refine D.eqv_trans (D.assoc _ _ _ (by boundary) (by boundary)) ?_
  refine D.eqv_trans (D.comp_congr (D.eqv_refl _)
    (D.assoc _ _ _ (by boundary) (by boundary))) ?_
  refine D.eqv_trans (D.comp_congr (D.eqv_refl _) (D.comp_congr (D.eqv_refl _)
    (D.cup_sliding Y M N k dom_k cod_k))) ?_
  refine D.eqv_trans (D.comp_congr (D.eqv_refl _)
    (D.eqv_symm (D.assoc _ _ _ (by boundary) (by boundary)))) ?_
  refine D.eqv_trans (D.comp_congr (D.eqv_refl _) (D.comp_congr pass (D.eqv_refl _))) ?_
  refine D.eqv_trans (D.comp_congr (D.eqv_refl _)
    (D.assoc _ _ _ (by boundary) (by boundary))) ?_
  refine D.eqv_trans (D.eqv_symm (D.assoc _ _ _ (by boundary) (by boundary))) ?_
  refine D.eqv_trans (D.comp_congr (D.cap_sliding X M N k dom_k cod_k) (D.eqv_refl _)) ?_
  refine D.eqv_trans (D.assoc _ _ _ (by boundary) (by boundary)) ?_
  refine D.eqv_trans (D.comp_congr (D.eqv_refl _)
    (D.eqv_symm (D.assoc _ _ _ (by boundary) (by boundary)))) ?_
  refine D.eqv_trans (D.comp_congr (D.eqv_refl _) (D.comp_congr join (D.eqv_refl _))) ?_
  refine D.eqv_trans (D.eqv_symm (D.assoc _ _ _ (by boundary) (by boundary))) ?_
  exact D.eqv_symm (D.loop_pos X Y N _ (by typing) (by typing))

/-- A check that the chain lands on the sliding law of the positive category,
`StrictFeedback.sliding`, which is already an axiom of `D.pos`. -/
theorem sliding_pos (dom_f : D.pos.dom f = D.pos.tensor X (D.pos.delayOb M))
    (cod_f : D.pos.cod f = D.pos.tensor Y N) (dom_k : D.pos.dom k = N)
    (cod_k : D.pos.cod k = M) :
    D.pos.feedback X Y M (D.pos.comp f (D.pos.whiskerLeft Y k))
      = D.pos.feedback X Y N (D.pos.comp (D.pos.whiskerLeft X (D.pos.delay k)) f) :=
  D.posHom_injective (D.sliding_of_cup_cap X Y M N f k dom_f cod_f dom_k cod_k)

end DisCoLean.Feedback.CompactSemicategory
