import DisCoLean.Feedback

/-!
# What is proved of the geometry of delayed interaction

A feedback category `C` generates a compact semicategory: its morphisms are
the terms of `DisCoLean.Feedback.Term` up to the equations `Eqv`, between
pairs of a positive and a negative object of `C`. The morphisms of `C` are
its positive morphisms and this inclusion is a fully faithful functor. The
well typed terms are a `CompactSemicategory`, the free one on `C`. Both
half-delays of a compact semicategory are feedback functors, which on the
terms is the law `StrictFeedback.delay_feedback` of `C`. The sliding of
the feedback is that of the cup then that of the cap. The
definitions are restated by `rfl`, and `Audit.lean` covers this file. The
Python counterpart is `discopy.interaction.Semicompact`, over a symmetric
feedback category, and no theorem here is about it.
-/

namespace DisCoLean.Statements.Feedback

open _root_.DisCoLean.Feedback _root_.DisCoLean.Feedback.Term

variable {C : StrictFeedback}

/-! ## Definitions -/

/-- The boundary of the generators: a positive morphism between positive
objects, a negative one between negative objects and reversed, the cup from
an object on both sides and the cap to it, delayed on the positive side. -/
theorem boundary_def (f : C.Hom) (X : C.Ob) :
    (pos f).dom = (C.dom f, C.unit) ∧ (pos f).cod = (C.cod f, C.unit)
    ∧ (neg f).dom = (C.unit, C.cod f) ∧ (neg f).cod = (C.unit, C.dom f)
    ∧ (cup X).dom = (X, X) ∧ (cup X).cod = (C.unit, C.unit)
    ∧ (cap X).dom = (C.unit, C.unit) ∧ (cap X).cod = (C.delayOb X, X) :=
  ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩

/-- The boundary of a composition and of a whiskering, by a positive and a
negative object on the left. -/
theorem boundary_comp_def (t u : Term C) (P N : C.Ob) :
    (comp t u).dom = t.dom ∧ (comp t u).cod = u.cod
    ∧ (whisk P N t).dom = (C.tensor P t.dom.1, C.tensor N t.dom.2)
    ∧ (whisk P N t).cod = (C.tensor P t.cod.1, C.tensor N t.cod.2) :=
  ⟨rfl, rfl, rfl, rfl⟩

/-- A term runs on a morphism `ψ : P ⊗ Y⁺ ⟶ B ⊗ N ⊗ Y⁻` of `C`: a positive
morphism is composed before it and a negative one after it, a cup whiskers
it and a cap feeds it back. -/
theorem run_def (f ψ : C.Hom) (X B P N : C.Ob) :
    (pos f).run B P N ψ = C.comp (C.whiskerLeft P f) ψ
    ∧ (neg f).run B P N ψ = C.comp ψ (C.whiskerLeft (C.tensor B N) f)
    ∧ (cup X).run B P N ψ = C.whiskerRight ψ X
    ∧ (cap X).run B P N ψ = C.feedback P (C.tensor B N) X ψ := ⟨rfl, rfl, rfl, rfl⟩

/-- A composition runs its second term first, and a whiskered term runs with
more whiskered on its left. -/
theorem run_comp_def (t u : Term C) (ψ : C.Hom) (B P N P' N' : C.Ob) :
    (comp t u).run B P N ψ = t.run B P N (u.run B P N ψ)
    ∧ (whisk P' N' t).run B P N ψ = t.run B (C.tensor P P') (C.tensor N N') ψ :=
  ⟨rfl, rfl⟩

/-! ## Theorems -/

/-- The equations are between parallel terms, well typed together. -/
theorem eqv_parallel {t u : Term C} (eqv : Eqv C t u) :
    t.dom = u.dom ∧ t.cod = u.cod ∧ (t.WellTyped ↔ u.WellTyped) :=
  ⟨eqv.dom_eq, eqv.cod_eq, eqv.wellTyped_iff⟩

/-- The geometry of delayed interaction is sound: equal terms run the same.
A broken model would be one where a law of feedback is not used, e.g. a cap
that does not feed back. -/
theorem interaction_sound {t u : Term C} (eqv : Eqv C t u)
    (wellTyped : t.WellTyped) {B P N : C.Ob} {ψ : C.Hom}
    (dom_ψ : C.dom ψ = C.tensor P t.cod.1)
    (cod_ψ : C.cod ψ = C.tensor B (C.tensor N t.cod.2)) :
    t.run B P N ψ = u.run B P N ψ :=
  eqv.run_eq wellTyped ⟨dom_ψ, cod_ψ⟩

/-- The inclusion is a functor, into the positive morphisms: it preserves
composition, and the identity of `C` on an object is one for every term from
or to it. -/
theorem inclusion_functor (f g : C.Hom) (composable : C.cod f = C.dom g)
    (t : Term C) (X : C.Ob) :
    Eqv C (pos (C.comp f g)) (comp (pos f) (pos g))
    ∧ (t.dom = (X, C.unit) → Eqv C (comp (pos (C.id X)) t) t)
    ∧ (t.cod = (X, C.unit) → Eqv C (comp t (pos (C.id X))) t) :=
  ⟨.pos_comp f g composable, .pos_id_comp t X, .comp_pos_id t X⟩

/-- The inclusion preserves the feedback: that of `C` is the loop of a cap
and a cup around the morphism. -/
theorem inclusion_feedback (X Y M : C.Ob) (f : C.Hom)
    (dom_f : C.dom f = C.tensor X (C.delayOb M)) (cod_f : C.cod f = C.tensor Y M) :
    Eqv C (pos (C.feedback X Y M f))
      (comp (comp (whisk X C.unit (cap M)) (whisk C.unit M (pos f)))
        (whisk Y C.unit (cup M))) :=
  .loop_pos X Y M f dom_f cod_f

/-- The inclusion is faithful: two morphisms of `C` equal as positive
morphisms are equal. The equations collapse nothing of `C`. -/
theorem inclusion_faithful {f g : C.Hom} (eqv : Eqv C (pos f) (pos g)) : f = g :=
  eqv.faithful

/-- The inclusion is full: a well typed term between positive objects, with
any caps, cups and negative morphisms inside, is a morphism of `C` between
them. -/
theorem inclusion_full (t : Term C) (wellTyped : t.WellTyped) {X Y : C.Ob}
    (dom_t : t.dom = (X, C.unit)) (cod_t : t.cod = (Y, C.unit)) :
    ∃ f, C.dom f = X ∧ C.cod f = Y ∧ Eqv C t (pos f) :=
  ⟨t.toHom, (t.toHom_into wellTyped dom_t cod_t).1,
    (t.toHom_into wellTyped dom_t cod_t).2, t.full wellTyped dom_t cod_t⟩

/-- The inclusion of the opposite of `C` as the negative morphisms is
faithful too. -/
theorem inclusion_faithful_neg {f g : C.Hom} (eqv : Eqv C (neg f) (neg g)) : f = g :=
  eqv.faithful_neg

/-! ## Freeness: definitions -/

/-- The compact semicategory of terms has `C` both positive and negative, the
half-delay from positive to negative its identity and the one back its delay,
which preserves the feedback by the law `delay_feedback` of `C`. -/
theorem compact_def (f : C.Hom) (X : C.Ob) :
    (Term.compact C).pos = C ∧ (Term.compact C).neg = C
    ∧ (Term.compact C).posHalf.ob X = X ∧ (Term.compact C).posHalf.map f = f
    ∧ (Term.compact C).negHalf.ob X = C.delayOb X
    ∧ (Term.compact C).negHalf.map f = C.delay f := ⟨rfl, rfl, rfl, rfl, rfl, rfl⟩

/-- Its morphisms are the well typed terms, compared up to `Eqv`, with the
boundary and the generators of terms. -/
theorem compact_hom_def (t u : Typed C) (f : C.Hom) (X P N : C.Ob) :
    ((Term.compact C).eqv t u ↔ Eqv C t.1 u.1)
    ∧ (Term.compact C).dom t = t.1.dom ∧ (Term.compact C).cod t = t.1.cod
    ∧ ((Term.compact C).posHom f).1 = pos f ∧ ((Term.compact C).negHom f).1 = neg f
    ∧ ((Term.compact C).cup X).1 = cup X ∧ ((Term.compact C).cap X).1 = cap X
    ∧ ((Term.compact C).whisk P N t).1 = whisk P N t.1 :=
  ⟨Iff.rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩

/-- Two well typed terms that compose have their composition for composite. -/
theorem compact_comp_def (t u : Typed C) (composable : t.1.cod = u.1.dom) :
    ((Term.compact C).comp t u).1 = comp t.1 u.1 := Typed.val_comp_of composable

/-- A feedback functor `F` into the positive category of a compact
semicategory evaluates a term there: the positive side by `F`, the negative
one by `F` then the half-delay. -/
theorem eval_def (D : CompactSemicategory) (F : StrictFeedback.Functor C D.pos)
    (f : C.Hom) (X P N : C.Ob) (t u : Term C) :
    (pos f).eval D F = D.posHom (F.map f)
    ∧ (neg f).eval D F = D.negHom (D.posHalf.map (F.map f))
    ∧ (cup X).eval D F = D.cup (F.ob X)
    ∧ (cap X).eval D F = D.cap (D.posHalf.ob (F.ob X))
    ∧ (comp t u).eval D F = D.comp (t.eval D F) (u.eval D F)
    ∧ (whisk P N t).eval D F
      = D.whisk (F.ob P) (D.posHalf.ob (F.ob N)) (t.eval D F) :=
  ⟨rfl, rfl, rfl, rfl, rfl, rfl⟩

/-! ## Freeness: theorems -/

/-- The feedback category embeds in the compact semicategory of terms as its
positive morphisms, and its opposite as the negative ones: both inclusions
reflect the equivalence of terms. A broken model would add an equation that
identifies two morphisms of `C`. -/
theorem compact_subcategories {f g : C.Hom} :
    ((Term.compact C).eqv ((Term.compact C).posHom f) ((Term.compact C).posHom g) → f = g)
    ∧ ((Term.compact C).eqv ((Term.compact C).negHom f) ((Term.compact C).negHom g)
      → f = g) :=
  ⟨(Term.compact C).posHom_injective, (Term.compact C).negHom_injective⟩

/-- Both half-delays of a compact semicategory are feedback functors: each
preserves the delay, since either composite is the delay, and the feedback,
by its law. A broken definition would let a half-delay forget a loop, e.g.
the one back, which is the delay on the terms. -/
theorem half_delays_feedback (D : CompactSemicategory) :
    (∃ F : StrictFeedback.Functor D.pos D.neg, F.toFunctor = D.posHalf)
    ∧ ∃ G : StrictFeedback.Functor D.neg D.pos, G.toFunctor = D.negHalf :=
  ⟨⟨D.posHalfFunctor, rfl⟩, ⟨D.negHalfFunctor, rfl⟩⟩

/-- Evaluation is sound: equivalent well typed terms evaluate the same in
every compact semicategory. A broken presentation would have an equation
that some compact semicategory does not satisfy. -/
theorem eval_sound (D : CompactSemicategory) (F : StrictFeedback.Functor C D.pos)
    {t u : Term C} (eqv : Eqv C t u) (wellTyped : t.WellTyped) :
    D.eqv (t.eval D F) (u.eval D F) :=
  eqv.eval_eqv D F wellTyped

/-- Freeness, existence: a feedback functor from `C` into the positive
category of a compact semicategory, whose half-delays both preserve the
feedback, extends to a functor of compact semicategories from the terms, the
evaluation. -/
theorem free_exists (D : CompactSemicategory) (F : StrictFeedback.Functor C D.pos) :
    ∃ G : CompactSemicategory.Functor (Term.compact C) D,
      G.pos = F ∧ ∀ t, G.map t = t.1.eval D F :=
  ⟨Term.evalFunctor D F, rfl, fun _ => rfl⟩

/-- Freeness, uniqueness: two functors of compact semicategories from the
terms that agree on `C` agree on the negative category, and on every term up
to the equivalence of `D`. The terms are a compact semicategory under the law
of both half-delays, so freeness is among those. -/
theorem free_unique (D : CompactSemicategory)
    (G G' : CompactSemicategory.Functor (Term.compact C) D) (equal : G.pos = G'.pos) :
    (∀ X, G.neg.ob X = G'.neg.ob X) ∧ (∀ f, G.neg.map f = G'.neg.map f)
    ∧ ∀ t, D.eqv (G.map t) (G'.map t) := by
  refine ⟨fun X => ?_, fun f => ?_, G.unique G' equal⟩
  · exact (G.ob_posHalf X).trans ((congrArg (fun F => D.posHalf.ob (F.ob X)) equal).trans
      (G'.ob_posHalf X).symm)
  · exact (G.map_posHalf f).trans ((congrArg (fun F => D.posHalf.map (F.map f)) equal).trans
      (G'.map_posHalf f).symm)

/-- The sliding of the feedback is two slidings. A morphism `k : N ⟶ M` on
the memory of a loop slides through the cup to the negative morphism of its
half-delay, then through the cap to the positive morphism of the half-delay
of that, its delay, and the two loops are equal. The proof uses neither the
sliding law of the positive category nor that its inclusion is injective. A
broken definition would have a cup or a cap that is not dinatural, where a
loop would not slide. -/
theorem sliding_from_cup_and_cap (D : CompactSemicategory) (X Y M N : D.pos.Ob)
    (f k : D.pos.Hom) (dom_f : D.pos.dom f = D.pos.tensor X (D.pos.delayOb M))
    (cod_f : D.pos.cod f = D.pos.tensor Y N) (dom_k : D.pos.dom k = N)
    (cod_k : D.pos.cod k = M) :
    D.eqv
      (D.comp (D.whisk Y (D.posHalf.ob M) (D.posHom k)) (D.whisk Y D.neg.unit (D.cup M)))
      (D.comp (D.whisk (D.pos.tensor Y N) D.neg.unit (D.negHom (D.posHalf.map k)))
        (D.whisk Y D.neg.unit (D.cup N)))
    ∧ D.eqv
      (D.comp (D.whisk X D.neg.unit (D.cap (D.posHalf.ob M)))
        (D.whisk (D.pos.tensor X (D.pos.delayOb M)) D.neg.unit
          (D.negHom (D.posHalf.map k))))
      (D.comp (D.whisk X D.neg.unit (D.cap (D.posHalf.ob N)))
        (D.whisk X (D.posHalf.ob N) (D.posHom (D.pos.delay k))))
    ∧ D.eqv
      (D.posHom (D.pos.feedback X Y M (D.pos.comp f (D.pos.whiskerLeft Y k))))
      (D.posHom (D.pos.feedback X Y N
        (D.pos.comp (D.pos.whiskerLeft X (D.pos.delay k)) f))) :=
  ⟨D.cup_sliding Y M N k dom_k cod_k, D.cap_sliding X M N k dom_k cod_k,
    D.sliding_of_cup_cap X Y M N f k dom_f cod_f dom_k cod_k⟩

end DisCoLean.Statements.Feedback
