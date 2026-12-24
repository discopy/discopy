import DisCoLean.Feedback.Interaction

/-!
# The inclusion of a feedback category is fully faithful

A morphism `f` of a feedback category `C` is the positive morphism `pos f` of
the compact semicategory `C` generates: this is a functor, `Eqv.pos_comp`, and
the semifunctor of the theorem.

- It is faithful, `Eqv.faithful`: a positive morphism runs on the identity of
  its codomain to the morphism of `C` it is.
- It is full, `Term.full`: a term `t : (X, I) ⟶ (Y, I)` between positive
  objects is the positive morphism it runs the identity of `Y` to.

Fullness is the case of `Term.whisk_bend` where nothing is whiskered: a
morphism `ψ : A ⟶ B ⊗ M` of `C` bends to the term `bend B M ψ : (A, M) ⟶ (B, I)`
with a cup on `M`, and a term followed by the bending of `ψ` is the bending of
what it runs `ψ` to, by induction on the term.
-/

namespace DisCoLean.Feedback

universe u v

variable {C : StrictFeedback.{u, v}}

namespace Term

/-- A morphism `ψ : A ⟶ B ⊗ M` of the feedback category as the term
`(A, M) ⟶ (B, I)`, its output `M` bent to a negative input by a cup. -/
abbrev bend (B M : C.Ob) (ψ : C.Hom) : Term C :=
  comp (whisk C.unit M (pos ψ)) (whisk B C.unit (cup M))

/-- Whiskering a positive morphism: the positive object goes into `C`. -/
theorem whisk_pos_eqv (P N : C.Ob) (f : C.Hom) :
    Eqv C (whisk P N (pos f)) (whisk C.unit N (pos (C.whiskerLeft P f))) := by
  have step := (Eqv.whisk_whisk C.unit N P C.unit (pos f)).symm
  simp only [C.unit_tensor, C.tensor_unit] at step
  exact step.trans (Eqv.whisk C.unit N (Eqv.whisk_pos P f))

/-- Whiskering a negative morphism: the negative object goes into `C`. -/
theorem whisk_neg_eqv (P N : C.Ob) (f : C.Hom) :
    Eqv C (whisk P N (neg f)) (whisk P C.unit (neg (C.whiskerLeft N f))) := by
  have step := (Eqv.whisk_whisk P C.unit C.unit N (neg f)).symm
  simp only [C.unit_tensor, C.tensor_unit] at step
  exact step.trans (Eqv.whisk P C.unit (Eqv.whisk_neg N f))

/-- Positive morphisms compose under a negative object. -/
theorem whisk_pos_comp (M : C.Ob) (f g : C.Hom) (composable : C.cod f = C.dom g) :
    Eqv C (whisk C.unit M (pos (C.comp f g)))
      (comp (whisk C.unit M (pos f)) (whisk C.unit M (pos g))) :=
  (Eqv.whisk _ _ (Eqv.pos_comp f g composable)).trans
    (Eqv.whisk_comp _ _ _ _ (by simp only [dom, cod, composable]))

/-- The cup of a tensor, whiskered. -/
theorem whisk_cup_tensor (B N X : C.Ob) :
    Eqv C (whisk B C.unit (cup (C.tensor N X)))
      (comp (whisk (C.tensor B N) N (cup X)) (whisk B C.unit (cup N))) := by
  have step := Eqv.whisk_whisk B C.unit N N (cup X)
  simp only [C.unit_tensor] at step
  exact ((Eqv.whisk B C.unit (Eqv.cup_tensor N X)).trans
    (Eqv.whisk_comp B C.unit _ _ (by simp only [dom, cod, C.tensor_unit]))).trans
    (Eqv.comp step (Eqv.refl _))

/-- Bending nothing is a positive morphism. -/
theorem bend_unit (B : C.Ob) (ψ : C.Hom) (cod_ψ : C.cod ψ = B) :
    Eqv C (bend B C.unit ψ) (pos ψ) := by
  have step := (Eqv.whisk B C.unit (Eqv.cup_unit (C := C))).trans
    (Eqv.whisk_pos B (C.id C.unit))
  rw [C.whiskerLeft_id, C.tensor_unit] at step
  exact (Eqv.comp (Eqv.whisk_unit (pos ψ)) step).trans
    (Eqv.comp_pos_id (pos ψ) B (by simp only [cod, cod_ψ]))

/-- A positive morphism before a bending is composed in `C`. -/
theorem bend_pos (P B M : C.Ob) (f ψ : C.Hom)
    (dom_ψ : C.dom ψ = C.tensor P (C.cod f)) :
    Eqv C (comp (whisk P M (pos f)) (bend B M ψ))
      (bend B M (C.comp (C.whiskerLeft P f) ψ)) :=
  (Eqv.assoc _ _ _).symm.trans (Eqv.comp
    ((Eqv.comp (whisk_pos_eqv P M f) (Eqv.refl _)).trans
      (whisk_pos_comp M _ _ (by rw [C.cod_whiskerLeft, dom_ψ])).symm) (Eqv.refl _))

/-- A negative morphism before a bending slides along the cup, and is
composed in `C` after it. -/
theorem bend_neg (B : C.Ob) (g ψ : C.Hom) (cod_ψ : C.cod ψ = C.tensor B (C.dom g)) :
    Eqv C (comp (whisk (C.dom ψ) C.unit (neg g)) (bend B (C.dom g) ψ))
      (bend B (C.cod g) (C.comp ψ (C.whiskerLeft B g))) := by
  have slide : Eqv C
      (comp (whisk C.unit (C.cod g) (pos (C.whiskerLeft B g)))
        (whisk B C.unit (cup (C.cod g))))
      (comp (whisk (C.cod ψ) C.unit (neg g)) (whisk B C.unit (cup (C.dom g)))) := by
    have left := Eqv.whisk_whisk B C.unit C.unit (C.cod g) (pos g)
    have right := Eqv.whisk_whisk B C.unit (C.dom g) C.unit (neg g)
    simp only [C.tensor_unit, C.unit_tensor] at left right
    rw [← cod_ψ] at right
    calc Eqv C
          (comp (whisk C.unit (C.cod g) (pos (C.whiskerLeft B g)))
            (whisk B C.unit (cup (C.cod g))))
          (comp (whisk B C.unit (whisk C.unit (C.cod g) (pos g)))
            (whisk B C.unit (cup (C.cod g)))) :=
          Eqv.comp ((whisk_pos_eqv B (C.cod g) g).symm.trans left.symm) (Eqv.refl _)
      Eqv C _ (whisk B C.unit (comp (whisk C.unit (C.cod g) (pos g)) (cup (C.cod g)))) :=
          (Eqv.whisk_comp B C.unit _ _
            (by simp only [dom, cod, C.unit_tensor, C.tensor_unit])).symm
      Eqv C _ (whisk B C.unit (comp (whisk (C.dom g) C.unit (neg g)) (cup (C.dom g)))) :=
          Eqv.whisk B C.unit (Eqv.cup_nat g).symm
      Eqv C _ (comp (whisk B C.unit (whisk (C.dom g) C.unit (neg g)))
          (whisk B C.unit (cup (C.dom g)))) :=
          Eqv.whisk_comp B C.unit _ _
            (by simp only [dom, cod, C.unit_tensor, C.tensor_unit])
      Eqv C _ (comp (whisk (C.cod ψ) C.unit (neg g)) (whisk B C.unit (cup (C.dom g)))) :=
          Eqv.comp right (Eqv.refl _)
  have nat := Eqv.nat_pos ψ (neg g)
  simp only [dom, cod, C.whiskerRight_unit] at nat
  calc Eqv C (comp (whisk (C.dom ψ) C.unit (neg g)) (bend B (C.dom g) ψ))
        (comp (comp (whisk (C.dom ψ) C.unit (neg g)) (whisk C.unit (C.dom g) (pos ψ)))
          (whisk B C.unit (cup (C.dom g)))) := (Eqv.assoc _ _ _).symm
    Eqv C _ (comp (comp (whisk C.unit (C.cod g) (pos ψ)) (whisk (C.cod ψ) C.unit (neg g)))
        (whisk B C.unit (cup (C.dom g)))) := Eqv.comp nat.symm (Eqv.refl _)
    Eqv C _ (comp (whisk C.unit (C.cod g) (pos ψ))
        (comp (whisk (C.cod ψ) C.unit (neg g)) (whisk B C.unit (cup (C.dom g))))) :=
        Eqv.assoc _ _ _
    Eqv C _ (comp (whisk C.unit (C.cod g) (pos ψ))
        (comp (whisk C.unit (C.cod g) (pos (C.whiskerLeft B g)))
          (whisk B C.unit (cup (C.cod g))))) := Eqv.comp (Eqv.refl _) slide.symm
    Eqv C _ (comp (comp (whisk C.unit (C.cod g) (pos ψ))
          (whisk C.unit (C.cod g) (pos (C.whiskerLeft B g))))
        (whisk B C.unit (cup (C.cod g)))) := (Eqv.assoc _ _ _).symm
    Eqv C _ (bend B (C.cod g) (C.comp ψ (C.whiskerLeft B g))) :=
        Eqv.comp (whisk_pos_comp _ _ _ (by rw [cod_ψ, C.dom_whiskerLeft])).symm
          (Eqv.refl _)

/-- A cup before a bending is one more wire bent. -/
theorem bend_cup (B N X : C.Ob) (ψ : C.Hom) (cod_ψ : C.cod ψ = C.tensor B N) :
    Eqv C (comp (whisk (C.dom ψ) N (cup X)) (bend B N ψ))
      (bend B (C.tensor N X) (C.whiskerRight ψ X)) := by
  have nat := Eqv.nat_pos ψ (whisk C.unit N (cup X))
  have left := Eqv.whisk_whisk (C.cod ψ) C.unit C.unit N (cup X)
  have right := Eqv.whisk_whisk (C.dom ψ) C.unit C.unit N (cup X)
  simp only [dom, cod, C.unit_tensor, C.tensor_unit, C.whiskerRight_unit]
    at nat left right
  have tensor := whisk_cup_tensor B N X
  rw [← cod_ψ] at tensor
  calc Eqv C (comp (whisk (C.dom ψ) N (cup X)) (bend B N ψ))
        (comp (comp (whisk (C.dom ψ) N (cup X)) (whisk C.unit N (pos ψ)))
          (whisk B C.unit (cup N))) := (Eqv.assoc _ _ _).symm
    Eqv C _ (comp (comp (whisk C.unit (C.tensor N X) (pos (C.whiskerRight ψ X)))
          (whisk (C.cod ψ) N (cup X))) (whisk B C.unit (cup N))) :=
        Eqv.comp (((Eqv.comp right.symm (Eqv.refl _)).trans nat.symm).trans
          (Eqv.comp (Eqv.refl _) left)) (Eqv.refl _)
    Eqv C _ (comp (whisk C.unit (C.tensor N X) (pos (C.whiskerRight ψ X)))
        (comp (whisk (C.cod ψ) N (cup X)) (whisk B C.unit (cup N)))) := Eqv.assoc _ _ _
    Eqv C _ (bend B (C.tensor N X) (C.whiskerRight ψ X)) :=
        Eqv.comp (Eqv.refl _) tensor.symm

/-- A cap before a bending is the feedback of `C`: the loop of the cap and
the cup on the wire it made. -/
theorem bend_cap (P B N X : C.Ob) (ψ : C.Hom)
    (dom_ψ : C.dom ψ = C.tensor P (C.delayOb X))
    (cod_ψ : C.cod ψ = C.tensor (C.tensor B N) X) :
    Eqv C (comp (whisk P N (cap X)) (bend B (C.tensor N X) ψ))
      (bend B N (C.feedback P (C.tensor B N) X ψ)) := by
  have loop := Eqv.whisk C.unit N (Eqv.loop_pos P (C.tensor B N) X ψ dom_ψ cod_ψ)
  have first := Eqv.whisk_whisk C.unit N P C.unit (cap X)
  have second := Eqv.whisk_whisk C.unit N C.unit X (pos ψ)
  have third := Eqv.whisk_whisk C.unit N (C.tensor B N) C.unit (cup X)
  simp only [C.unit_tensor, C.tensor_unit] at first second third
  have split : Eqv C
      (whisk C.unit N (comp (comp (whisk P C.unit (cap X)) (whisk C.unit X (pos ψ)))
        (whisk (C.tensor B N) C.unit (cup X))))
      (comp (comp (whisk P N (cap X)) (whisk C.unit (C.tensor N X) (pos ψ)))
        (whisk (C.tensor B N) N (cup X))) :=
    (Eqv.whisk_comp _ _ _ _
      (by simp only [dom, cod, cod_ψ, C.unit_tensor, C.tensor_unit])).trans
      (Eqv.comp ((Eqv.whisk_comp _ _ _ _
        (by simp only [dom, cod, dom_ψ, C.unit_tensor, C.tensor_unit])).trans
          (Eqv.comp first second)) third)
  calc Eqv C (comp (whisk P N (cap X)) (bend B (C.tensor N X) ψ))
        (comp (whisk P N (cap X)) (comp (whisk C.unit (C.tensor N X) (pos ψ))
          (comp (whisk (C.tensor B N) N (cup X)) (whisk B C.unit (cup N))))) :=
        Eqv.comp (Eqv.refl _) (Eqv.comp (Eqv.refl _) (whisk_cup_tensor B N X))
    Eqv C _ (comp (comp (comp (whisk P N (cap X))
          (whisk C.unit (C.tensor N X) (pos ψ))) (whisk (C.tensor B N) N (cup X)))
        (whisk B C.unit (cup N))) :=
        ((Eqv.assoc _ _ _).symm.trans (Eqv.assoc _ _ _).symm)
    Eqv C _ (bend B N (C.feedback P (C.tensor B N) X ψ)) :=
        Eqv.comp (split.symm.trans loop.symm) (Eqv.refl _)

/-- A term followed by the bending of a morphism of the feedback category is
the bending of what it runs that morphism to: the terms into a positive object
are the morphisms of the feedback category, bent. -/
theorem whisk_bend (t : Term C) (wellTyped : t.WellTyped) {B P N : C.Ob}
    {ψ : C.Hom} (into : Into C B P N t.cod ψ) :
    Eqv C (comp (whisk P N t) (bend B (C.tensor N t.cod.2) ψ))
      (bend B (C.tensor N t.dom.2) (t.run B P N ψ)) := by
  induction t generalizing P N ψ with
  | pos f =>
    obtain ⟨dom_ψ, cod_ψ⟩ := into
    simp only [cod] at dom_ψ cod_ψ
    simp only [dom, cod, run, C.tensor_unit]
    exact bend_pos P B N f ψ dom_ψ
  | neg f =>
    obtain ⟨dom_ψ, cod_ψ⟩ := into
    simp only [cod] at dom_ψ cod_ψ
    have key := bend_neg B (C.whiskerLeft N f) ψ (by rw [cod_ψ, C.dom_whiskerLeft])
    rw [C.dom_whiskerLeft, C.cod_whiskerLeft, ← C.tensor_whiskerLeft, dom_ψ,
      C.tensor_unit] at key
    simp only [dom, cod, run]
    exact (Eqv.comp (whisk_neg_eqv P N f) (Eqv.refl _)).trans key
  | cup X =>
    obtain ⟨dom_ψ, cod_ψ⟩ := into
    simp only [cod] at dom_ψ cod_ψ
    have key := bend_cup B N X ψ (by typing)
    rw [dom_ψ, C.tensor_unit] at key
    simp only [dom, cod, run, C.tensor_unit]
    exact key
  | cap X =>
    obtain ⟨dom_ψ, cod_ψ⟩ := into
    simp only [cod] at dom_ψ cod_ψ
    simp only [dom, cod, run, C.tensor_unit]
    exact bend_cap P B N X ψ dom_ψ (by rw [cod_ψ, C.tensor_assoc])
  | comp t u ih ih' =>
    obtain ⟨wellTyped, wellTyped', composable⟩ := wellTyped
    have first := ih' wellTyped' into
    have second := ih wellTyped (composable ▸ u.run_into wellTyped' into)
    rw [← composable] at first
    exact ((Eqv.comp (Eqv.whisk_comp P N t u composable) (Eqv.refl _)).trans
      (Eqv.assoc _ _ _)).trans ((Eqv.comp (Eqv.refl _) first).trans second)
  | whisk P' N' t ih =>
    have key := ih wellTyped (Into.whisk into)
    simp only [C.tensor_assoc] at key
    simp only [dom, cod, run]
    exact (Eqv.comp (Eqv.whisk_whisk P N P' N' t) (Eqv.refl _)).trans key

/-- The morphism of the feedback category a term between positive objects
is: what it runs the identity of its codomain to. -/
def toHom (t : Term C) : C.Hom :=
  t.run t.cod.1 C.unit C.unit (C.id t.cod.1)

/-- The morphism of a term between positive objects has its boundary. -/
theorem toHom_into (t : Term C) (wellTyped : t.WellTyped) {X Y : C.Ob}
    (dom_t : t.dom = (X, C.unit)) (cod_t : t.cod = (Y, C.unit)) :
    C.dom t.toHom = X ∧ C.cod t.toHom = Y := by
  have into := t.run_into wellTyped (B := Y) (P := C.unit) (N := C.unit)
    (ψ := C.id Y) ⟨by rw [cod_t]; typing, by rw [cod_t]; typing⟩
  obtain ⟨dom_run, cod_run⟩ := into
  rw [dom_t] at dom_run cod_run
  simp only [toHom, cod_t]
  exact ⟨by rw [dom_run]; typing, by rw [cod_run]; typing⟩

/-- The inclusion of a feedback category in the compact semicategory it
generates is full: a term between positive objects is a positive morphism. -/
theorem full (t : Term C) (wellTyped : t.WellTyped) {X Y : C.Ob}
    (dom_t : t.dom = (X, C.unit)) (cod_t : t.cod = (Y, C.unit)) :
    Eqv C t (pos t.toHom) := by
  have key := whisk_bend t wellTyped (B := Y) (P := C.unit) (N := C.unit)
    (ψ := C.id Y) ⟨by rw [cod_t]; typing, by rw [cod_t]; typing⟩
  rw [dom_t, cod_t] at key
  simp only [C.unit_tensor] at key
  have cod_hom := (t.toHom_into wellTyped dom_t cod_t).2
  simp only [toHom, cod_t] at cod_hom ⊢
  exact (((Eqv.comp_pos_id t Y cod_t).symm.trans
    (Eqv.comp (Eqv.whisk_unit t).symm (bend_unit Y (C.id Y) (C.cod_id Y)).symm)).trans
      key).trans (bend_unit Y _ cod_hom)

end Term

/-- The inclusion of a feedback category in the compact semicategory it
generates is faithful: equivalent positive morphisms are equal. -/
theorem Eqv.faithful {f g : C.Hom} (eqv : Eqv C (Term.pos f) (Term.pos g)) :
    f = g := by
  have cod_g : C.cod g = C.cod f := (congrArg Prod.fst eqv.cod_eq).symm
  have key := eqv.run_eq trivial (B := C.cod f) (P := C.unit) (N := C.unit)
    (ψ := C.id (C.cod f)) ⟨by simp only [Term.cod]; typing, by simp only [Term.cod]; typing⟩
  simp only [Term.run, C.unit_whiskerLeft] at key
  rwa [C.comp_id, C.comp_id_of cod_g] at key

/-- The negative morphisms are the opposite of the feedback category too:
equivalent negative morphisms are equal. A negative morphism runs the identity
of its domain, the bending of a cup, to the morphism it is. -/
theorem Eqv.faithful_neg {f g : C.Hom} (eqv : Eqv C (Term.neg f) (Term.neg g)) :
    f = g := by
  have dom_g : C.dom g = C.dom f := (congrArg Prod.snd eqv.cod_eq).symm
  have key := eqv.run_eq trivial (B := C.unit) (P := C.dom f) (N := C.unit)
    (ψ := C.id (C.dom f)) ⟨by simp only [Term.cod]; typing, by simp only [Term.cod]; typing⟩
  simp only [Term.run, C.unit_tensor, C.unit_whiskerLeft] at key
  rwa [C.id_comp, C.id_comp_of dom_g] at key

end DisCoLean.Feedback
