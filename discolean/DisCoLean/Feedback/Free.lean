import DisCoLean.Feedback.Compact
import DisCoLean.Feedback.Full

/-!
# The free compact semicategory on a feedback category

The well typed terms of `DisCoLean.Feedback.Term` up to `Eqv` are a compact
semicategory, `Term.compact C`, with the feedback category `C` both positive
and negative, the half-delay from positive to negative its identity and the
one back its delay, feedback functors both. That the positive and the
negative morphisms are subcategories is the faithfulness of
`DisCoLean.Feedback.Full`.

It is the free one on `C`. A feedback functor `F` from `C` to the positive
category of a compact semicategory `D` evaluates a term in `D`, `Term.eval`,
and equivalent terms evaluate the same, `Eqv.eval_eqv`. This is a functor of
compact semicategories that is `F` on the positive category,
`Term.evalFunctor`, and any two such functors agree on every term up to the
equivalence of `D`, `CompactSemicategory.Functor.unique`.
-/

namespace DisCoLean.Feedback

universe u v u' v' w'

open Term

variable {C : StrictFeedback.{u, v}}

/-- The well typed terms. -/
abbrev Typed (C : StrictFeedback.{u, v}) : Type (max u v) :=
  {t : Term C // t.WellTyped}

namespace Typed

open Classical in
/-- The composition of two well typed terms: the first one when they do not
compose, of which nothing is said. -/
noncomputable def comp (t u : Typed C) : Typed C :=
  if composable : t.1.cod = u.1.dom then ⟨.comp t.1 u.1, t.2, u.2, composable⟩ else t

open Classical in
theorem val_comp (t u : Typed C) :
    (t.comp u).1 = if t.1.cod = u.1.dom then Term.comp t.1 u.1 else t.1 := by
  unfold comp
  split <;> rfl

theorem val_comp_of {t u : Typed C} (composable : t.1.cod = u.1.dom) :
    (t.comp u).1 = Term.comp t.1 u.1 := by
  simp only [val_comp, composable, reduceIte]

def whisk (P N : C.Ob) (t : Typed C) : Typed C := ⟨.whisk P N t.1, t.2⟩

def pos (f : C.Hom) : Typed C := ⟨.pos f, trivial⟩

def neg (f : C.Hom) : Typed C := ⟨.neg f, trivial⟩

def cup (X : C.Ob) : Typed C := ⟨.cup X, trivial⟩

def cap (X : C.Ob) : Typed C := ⟨.cap X, trivial⟩

theorem comp_congr {t t' u u' : Typed C} (eqv : Eqv C t.1 t'.1) (eqv' : Eqv C u.1 u'.1) :
    Eqv C (t.comp u).1 (t'.comp u').1 := by
  rw [val_comp, val_comp, ← eqv.cod_eq, ← eqv'.dom_eq]
  split
  · exact .comp eqv eqv'
  · exact eqv

end Typed

open DisCoLean.Cat DisCoLean.Monoidal in
/-- Unfold the operations of well typed terms, composing those the typing
rules of a feedback category and the hypotheses at hand say compose. -/
macro "untype" : tactic => `(tactic| simp only [*, Typed.val_comp, Typed.whisk,
  Typed.pos, Typed.neg, Typed.cup, Typed.cap, Term.dom, Term.cod, reduceIte,
  Category.dom_id, Category.cod_id, StrictPremonoidal.dom_whiskerLeft,
  StrictPremonoidal.cod_whiskerLeft, StrictPremonoidal.dom_whiskerRight,
  StrictPremonoidal.cod_whiskerRight, StrictPremonoidal.unit_tensor,
  StrictPremonoidal.tensor_unit, StrictFeedback.dom_delay, StrictFeedback.cod_delay,
  StrictFeedback.delayOb_unit, StrictFeedback.delayOb_tensor, StrictFeedback.idFunctor,
  StrictFeedback.delayFunctor])

/-- The well typed terms up to `Eqv` are a compact semicategory, with the
feedback category both positive and negative. -/
noncomputable def Term.compact (C : StrictFeedback.{u, v}) :
    CompactSemicategory.{u, v, max u v} where
  pos := C
  neg := C
  Hom := Typed C
  eqv t u := Eqv C t.1 u.1
  eqv_refl t := .refl t.1
  eqv_symm := .symm
  eqv_trans := .trans
  dom t := t.1.dom
  cod t := t.1.cod
  dom_congr := Eqv.dom_eq
  cod_congr := Eqv.cod_eq
  comp := Typed.comp
  dom_comp t u composable := by untype
  cod_comp t u composable := by untype
  comp_congr := Typed.comp_congr
  assoc t u v composable composable' := by
    untype
    exact .assoc _ _ _
  whisk := Typed.whisk
  dom_whisk _ _ _ := rfl
  cod_whisk _ _ _ := rfl
  whisk_congr P N _ _ := .whisk P N
  whisk_unit t := .whisk_unit t.1
  whisk_whisk P N P' N' t := .whisk_whisk P N P' N' t.1
  whisk_comp P N t u composable := by
    untype
    exact .whisk_comp P N _ _ composable
  posHom := Typed.pos
  dom_posHom _ := rfl
  cod_posHom _ := rfl
  posHom_injective := Eqv.faithful
  posHom_comp f g composable := by
    untype
    exact .pos_comp f g composable
  posHom_id_comp t X dom_t := by
    untype
    exact .pos_id_comp t.1 X dom_t
  comp_posHom_id t X cod_t := by
    untype
    exact .comp_pos_id t.1 X cod_t
  whisk_posHom P f := .whisk_pos P f
  negHom := Typed.neg
  dom_negHom _ := rfl
  cod_negHom _ := rfl
  negHom_injective := Eqv.faithful_neg
  negHom_comp f g composable := by
    untype
    exact .neg_comp f g composable
  negHom_id_comp t X dom_t := by
    untype
    exact .neg_id_comp t.1 X dom_t
  comp_negHom_id t X cod_t := by
    untype
    exact .comp_neg_id t.1 X cod_t
  whisk_negHom N f := .whisk_neg N f
  nat_pos f u := by
    untype
    exact .nat_pos f u.1
  nat_neg f u := by
    untype
    exact .nat_neg f u.1
  posHalf := C.idFunctor.toFunctor
  negHalf := C.delayFunctor.toFunctor
  negHalf_posHalf_ob _ := rfl
  negHalf_posHalf _ := rfl
  posHalf_negHalf_ob _ := rfl
  posHalf_negHalf _ := rfl
  posHalf_feedback _ _ _ _ _ _ := rfl
  negHalf_feedback := C.delay_feedback
  cup := Typed.cup
  dom_cup _ := rfl
  cod_cup _ := rfl
  cap := Typed.cap
  dom_cap _ := rfl
  cod_cap _ := rfl
  cup_nat f := by
    untype
    exact .cup_nat f
  cap_nat f := by
    untype
    exact .cap_nat f
  cup_unit := .cup_unit
  cap_unit := .cap_unit
  cup_tensor X Y := by
    untype
    exact .cup_tensor X Y
  cap_tensor X Y := by
    untype
    exact .cap_tensor X Y
  loop_pos X Y M f dom_f cod_f := by
    untype
    exact .loop_pos X Y M f dom_f cod_f
  loop_neg X Y M f dom_f cod_f := by
    untype
    exact .loop_neg X Y M f dom_f cod_f

section Eval

variable (D : CompactSemicategory.{u', v', w'}) (F : StrictFeedback.Functor C D.pos)

/-- The feedback functor into the negative category that a feedback functor
into the positive one gives: its half-delay. -/
def StrictFeedback.Functor.half : StrictFeedback.Functor C D.neg where
  ob X := D.posHalf.ob (F.ob X)
  map f := D.posHalf.map (F.map f)
  dom_map f := by rw [D.posHalf.dom_map, F.dom_map]
  cod_map f := by rw [D.posHalf.cod_map, F.cod_map]
  map_id X := by rw [F.map_id, D.posHalf.map_id]
  map_comp f g composable := by
    rw [F.map_comp f g composable,
      D.posHalf.map_comp _ _ (by rw [F.cod_map, F.dom_map, composable])]
  ob_unit := by rw [F.ob_unit, D.posHalf.ob_unit]
  ob_tensor X Y := by rw [F.ob_tensor, D.posHalf.ob_tensor]
  map_whiskerLeft X f := by rw [F.map_whiskerLeft, D.posHalf.map_whiskerLeft]
  map_whiskerRight f X := by rw [F.map_whiskerRight, D.posHalf.map_whiskerRight]
  ob_delayOb X := by
    rw [F.ob_delayOb, ← D.posHalf_negHalf_ob, D.negHalf_posHalf_ob]
  map_delay f := by rw [F.map_delay, ← D.posHalf_negHalf, D.negHalf_posHalf]
  map_feedback X Y M f dom_f cod_f := by
    rw [F.map_feedback X Y M f dom_f cod_f, D.posHalf_feedback _ _ _ _
      (by rw [F.dom_map, dom_f, F.ob_tensor, F.ob_delayOb])
      (by rw [F.cod_map, cod_f, F.ob_tensor])]

/-- Evaluate a term in a compact semicategory, along a feedback functor into
its positive category: the negative side goes through the half-delay. -/
def Term.eval : Term C → D.Hom
  | .pos f => D.posHom (F.map f)
  | .neg f => D.negHom (D.posHalf.map (F.map f))
  | .cup X => D.cup (F.ob X)
  | .cap X => D.cap (D.posHalf.ob (F.ob X))
  | .comp t u => D.comp (t.eval) (u.eval)
  | .whisk P N t => D.whisk (F.ob P) (D.posHalf.ob (F.ob N)) t.eval

/-- The object a pair of objects of the feedback category goes to. -/
def Term.obs (X : C.Ob × C.Ob) : D.pos.Ob × D.neg.Ob :=
  (F.ob X.1, D.posHalf.ob (F.ob X.2))

/-- Push a feedback functor and the half-delays of a compact semicategory
through the operations of a feedback category. -/
macro "push" loc:(Lean.Parser.Tactic.location)? : tactic => `(tactic| simp only [Term.eval,
  Term.obs, Term.dom, Term.cod, Monoidal.Functor.ob_unit, Monoidal.Functor.ob_tensor,
  Monoidal.Functor.dom_map, Monoidal.Functor.cod_map, Monoidal.Functor.map_id,
  Monoidal.Functor.map_whiskerLeft, Monoidal.Functor.map_whiskerRight,
  StrictFeedback.Functor.ob_delayOb, StrictFeedback.Functor.map_delay,
  CompactSemicategory.negHalf_posHalf_ob, CompactSemicategory.negHalf_posHalf,
  CompactSemicategory.dom_posHom, CompactSemicategory.cod_posHom,
  CompactSemicategory.dom_negHom, CompactSemicategory.cod_negHom,
  CompactSemicategory.dom_cup, CompactSemicategory.cod_cup,
  CompactSemicategory.dom_cap, CompactSemicategory.cod_cap,
  CompactSemicategory.dom_whisk, CompactSemicategory.cod_whisk] $[$loc]?)

/-- A well typed term evaluates to a morphism with its boundary. -/
theorem Term.eval_boundary (t : Term C) (wellTyped : t.WellTyped) :
    D.dom (t.eval D F) = obs D F t.dom ∧ D.cod (t.eval D F) = obs D F t.cod := by
  induction t with
  | pos f => constructor <;> push
  | neg f => constructor <;> push
  | cup X => constructor <;> push
  | cap X => constructor <;> push
  | comp t u ih ih' =>
    obtain ⟨wellTyped, wellTyped', composable⟩ := wellTyped
    have composable' : D.cod (t.eval D F) = D.dom (u.eval D F) := by
      rw [(ih wellTyped).2, (ih' wellTyped').1, composable]
    exact ⟨(D.dom_comp _ _ composable').trans (ih wellTyped).1,
      (D.cod_comp _ _ composable').trans (ih' wellTyped').2⟩
  | whisk P N t ih =>
    obtain ⟨dom_t, cod_t⟩ := ih wellTyped
    constructor <;> (push; simp only [dom_t, cod_t]; push)

/-- Composable well typed terms evaluate to composable morphisms. -/
theorem Term.eval_composable {t u : Term C} (wellTyped : t.WellTyped)
    (wellTyped' : u.WellTyped) (composable : t.cod = u.dom) :
    D.cod (t.eval D F) = D.dom (u.eval D F) := by
  rw [(t.eval_boundary D F wellTyped).2, (u.eval_boundary D F wellTyped').1, composable]

/-- Evaluation is sound: equivalent terms evaluate the same, in any compact
semicategory, one of its laws for each equation. -/
theorem Eqv.eval_eqv {t u : Term C} (eqv : Eqv C t u) (wellTyped : t.WellTyped) :
    D.eqv (t.eval D F) (u.eval D F) := by
  induction eqv with
  | refl => exact D.eqv_refl _
  | symm eqv ih => exact D.eqv_symm (ih (eqv.wellTyped_iff.mpr wellTyped))
  | trans eqv _ ih ih' =>
    exact D.eqv_trans (ih wellTyped) (ih' (eqv.wellTyped_iff.mp wellTyped))
  | comp _ _ ih ih' => exact D.comp_congr (ih wellTyped.1) (ih' wellTyped.2.1)
  | whisk P N _ ih => exact D.whisk_congr _ _ (ih wellTyped)
  | assoc t u v =>
    obtain ⟨⟨wellTyped, wellTyped', composable⟩, wellTyped'', composable'⟩ := wellTyped
    exact D.assoc _ _ _ (Term.eval_composable D F wellTyped wellTyped' composable)
      (Term.eval_composable D F wellTyped' wellTyped'' composable')
  | pos_comp f g composable =>
    have key := D.posHom_comp (F.map f) (F.map g) (by rw [F.cod_map, F.dom_map, composable])
    rw [← F.map_comp f g composable] at key
    exact key
  | neg_comp f g composable =>
    have composable' : D.pos.cod (F.map f) = D.pos.dom (F.map g) := by
      rw [F.cod_map, F.dom_map, composable]
    have key := D.negHom_comp (D.posHalf.map (F.map f)) (D.posHalf.map (F.map g))
      (by rw [D.posHalf.cod_map, D.posHalf.dom_map, composable'])
    rw [← D.posHalf.map_comp _ _ composable', ← F.map_comp f g composable] at key
    exact key
  | pos_id_comp t X dom_t =>
    have key := D.posHom_id_comp (t.eval D F) (F.ob X)
      (by rw [(t.eval_boundary D F wellTyped.2.1).1, dom_t]; push)
    push
    exact key
  | comp_pos_id t X cod_t =>
    have key := D.comp_posHom_id (t.eval D F) (F.ob X)
      (by rw [(t.eval_boundary D F wellTyped.1).2, cod_t]; push)
    push
    exact key
  | neg_id_comp t X dom_t =>
    have key := D.negHom_id_comp (t.eval D F) (D.posHalf.ob (F.ob X))
      (by rw [(t.eval_boundary D F wellTyped.2.1).1, dom_t]; push)
    push
    exact key
  | comp_neg_id t X cod_t =>
    have key := D.comp_negHom_id (t.eval D F) (D.posHalf.ob (F.ob X))
      (by rw [(t.eval_boundary D F wellTyped.1).2, cod_t]; push)
    push
    exact key
  | whisk_unit t =>
    push
    exact D.whisk_unit _
  | whisk_whisk P N P' N' t =>
    push
    exact D.whisk_whisk _ _ _ _ _
  | whisk_comp P N t u composable =>
    obtain ⟨wellTyped, wellTyped', _⟩ := wellTyped
    simp only [Term.eval]
    exact D.whisk_comp _ _ _ _ (Term.eval_composable D F wellTyped wellTyped' composable)
  | whisk_pos P f =>
    push
    exact D.whisk_posHom _ _
  | whisk_neg N f =>
    push
    exact D.whisk_negHom _ _
  | nat_pos f u =>
    have key := D.nat_pos (F.map f) (u.eval D F)
    rw [(u.eval_boundary D F wellTyped.2.1).1, (u.eval_boundary D F wellTyped.2.1).2] at key
    push at key
    push
    exact key
  | nat_neg f u =>
    have key := D.nat_neg (D.posHalf.map (F.map f)) (u.eval D F)
    rw [(u.eval_boundary D F wellTyped.2.1).1, (u.eval_boundary D F wellTyped.2.1).2] at key
    push at key
    push
    exact key
  | cup_nat f =>
    have key := D.cup_nat (F.map f)
    push at key
    push
    exact key
  | cap_nat f =>
    have key := D.cap_nat (D.posHalf.map (F.map f))
    push at key
    push
    exact key
  | cup_unit =>
    push
    exact D.cup_unit
  | cap_unit =>
    push
    exact D.cap_unit
  | cup_tensor X Y =>
    push
    exact D.cup_tensor _ _
  | cap_tensor X Y =>
    have key := D.cap_tensor (D.posHalf.ob (F.ob X)) (D.posHalf.ob (F.ob Y))
    push at key
    push
    exact key
  | loop_pos X Y M f dom_f cod_f =>
    have key := D.loop_pos (F.ob X) (F.ob Y) (F.ob M) (F.map f)
      (by rw [F.dom_map, dom_f, F.ob_tensor, F.ob_delayOb]) (by rw [F.cod_map, cod_f, F.ob_tensor])
    rw [← F.map_feedback X Y M f dom_f cod_f] at key
    push
    exact key
  | loop_neg X Y M f dom_f cod_f =>
    have key := D.loop_neg ((F.half D).ob X) ((F.half D).ob Y) ((F.half D).ob M)
      ((F.half D).map f)
      (by rw [(F.half D).dom_map, dom_f, (F.half D).ob_tensor, (F.half D).ob_delayOb])
      (by rw [(F.half D).cod_map, cod_f, (F.half D).ob_tensor])
    rw [← (F.half D).map_feedback X Y M f dom_f cod_f] at key
    simp only [StrictFeedback.Functor.half] at key
    push at key
    push
    exact key

/-- Evaluation, as a functor of compact semicategories from the terms: the
feedback functor on the positive category and its half-delay on the negative
one. -/
def Term.evalFunctor : CompactSemicategory.Functor (Term.compact C) D where
  pos := F
  neg := F.half D
  map t := t.1.eval D F
  map_congr {t _} eqv := Eqv.eval_eqv D F eqv t.2
  dom_map t := (t.1.eval_boundary D F t.2).1
  cod_map t := (t.1.eval_boundary D F t.2).2
  map_comp t u composable := by
    show D.eqv ((t.comp u).1.eval D F) _
    rw [Typed.val_comp_of composable]
    exact D.eqv_refl _
  map_whisk _ _ _ := D.eqv_refl _
  map_posHom _ := D.eqv_refl _
  map_negHom _ := D.eqv_refl _
  map_cup _ := D.eqv_refl _
  map_cap _ := D.eqv_refl _
  ob_posHalf _ := rfl
  map_posHalf _ := rfl
  ob_negHalf X := (F.ob_delayOb X).trans (D.negHalf_posHalf_ob _).symm
  map_negHalf f := (F.map_delay f).trans (D.negHalf_posHalf _).symm

end Eval

namespace CompactSemicategory.Functor

variable {D : CompactSemicategory.{u', v', w'}}

/-- A functor of compact semicategories from the terms is the evaluation
along its positive part, on every term. -/
theorem eqv_eval (G : Functor (Term.compact C) D) (t : Term C) (wellTyped : t.WellTyped) :
    D.eqv (G.map ⟨t, wellTyped⟩) (t.eval D G.pos) := by
  induction t with
  | pos f => exact G.map_posHom f
  | neg f =>
    have key := G.map_negHom f
    rw [show G.neg.map f = D.posHalf.map (G.pos.map f) from G.map_posHalf f] at key
    exact key
  | cup X => exact G.map_cup X
  | cap X =>
    have key := G.map_cap X
    rw [show G.neg.ob X = D.posHalf.ob (G.pos.ob X) from G.ob_posHalf X] at key
    exact key
  | comp t u ih ih' =>
    obtain ⟨wellTyped, wellTyped', composable⟩ := wellTyped
    have key := G.map_comp ⟨t, wellTyped⟩ ⟨u, wellTyped'⟩ composable
    have equal : (Term.compact C).comp ⟨t, wellTyped⟩ ⟨u, wellTyped'⟩
        = ⟨.comp t u, wellTyped, wellTyped', composable⟩ :=
      Subtype.ext (Typed.val_comp_of composable)
    rw [equal] at key
    exact D.eqv_trans key (D.comp_congr (ih wellTyped) (ih' wellTyped'))
  | whisk P N t ih =>
    have key := D.eqv_trans (G.map_whisk P N ⟨t, wellTyped⟩)
      (D.whisk_congr _ _ (ih wellTyped))
    rw [show G.neg.ob N = D.posHalf.ob (G.pos.ob N) from G.ob_posHalf N] at key
    exact key

/-- The functor out of the terms is unique up to `eqv`: two functors of
compact semicategories that agree on the feedback category send every term to
equivalent morphisms. -/
theorem unique (G G' : Functor (Term.compact C) D) (equal : G.pos = G'.pos)
    (t : (Term.compact C).Hom) : D.eqv (G.map t) (G'.map t) := by
  have key := G'.eqv_eval t.1 t.2
  rw [← equal] at key
  exact D.eqv_trans (G.eqv_eval t.1 t.2) (D.eqv_symm key)

end CompactSemicategory.Functor

end DisCoLean.Feedback
