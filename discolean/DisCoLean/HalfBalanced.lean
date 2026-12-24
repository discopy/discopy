import Mathlib.CategoryTheory.Monoidal.Braided.Basic
import Mathlib.CategoryTheory.Monoidal.Transport
import Mathlib.CategoryTheory.Monoidal.Rigid.Basic

/-! # Half-balancing after equivalence (Enriquez, arXiv:1009.2652 §2.1)

Keep the parentheses: evaluation preserves tensor definitionally even when
the input associator is nontrivial. Reversal is covariant, unlike duality.
-/

open CategoryTheory MonoidalCategory BraidedCategory Category

namespace DisCoLean.HalfBalanced

universe v u

variable {C : Type u} [Category.{v} C] [MonoidalCategory C] [BraidedCategory C]

structure Balance (C : Type u) [Category.{v} C] [MonoidalCategory C] [BraidedCategory C] where
  twist : ∀ X : C, X ≅ X
  natural : ∀ {X Y : C} (f : X ⟶ Y), f ≫ (twist Y).hom = (twist X).hom ≫ f
  tensor : ∀ X Y, (twist (X ⊗ Y)).hom =
    (β_ X Y).hom ≫ (β_ Y X).hom ≫ ((twist X).hom ⊗ₘ (twist Y).hom)

/-- As in TauCeti's `BalancedCategory.twist_hom_app_unit`, cancel one twist
from naturality at the unitor. -/
theorem Balance.unit (b : Balance C) : (b.twist (𝟙_ C)).hom = 𝟙 _ := by
  rw [← cancel_epi (b.twist (𝟙_ C)).hom]
  simpa [b.tensor, tensorHom_def, ← unitors_equal, ← unitors_inv_equal] using
    (b.natural (λ_ (𝟙_ C)).hom).symm

inductive Word (C : Type u) where
  | one
  | pos (X : C)
  | neg (X : C)
  | pair (x y : Word C)

namespace Word

def rev : Word C → Word C
  | one => one
  | pos X => neg X
  | neg X => pos X
  | pair x y => pair y.rev x.rev

omit [Category C] [MonoidalCategory C] [BraidedCategory C] in
theorem twice (x : Word C) : x.rev.rev = x := by induction x <;> simp [rev, *]

def eval : Word C → C
  | one => 𝟙_ C
  | pos X | neg X => X
  | pair x y => x.eval ⊗ y.eval

instance : Category.{v} (Word C) where
  Hom x y := x.eval ⟶ y.eval
  id x := 𝟙 x.eval
  comp f g := f ≫ g
  id_comp f := Category.id_comp f
  comp_id f := Category.comp_id f
  assoc f g h := Category.assoc f g h

def U : Word C ⥤ C where
  obj := eval
  map f := f

instance : (U (C := C)).Faithful where map_injective h := h
instance : (U (C := C)).Full where map_surjective f := ⟨f, rfl⟩
instance : (U (C := C)).EssSurj where mem_essImage X := ⟨pos X, ⟨Iso.refl X⟩⟩

def liftIso {x y : Word C} (i : x.eval ≅ y.eval) : x ≅ y :=
  ⟨i.hom, i.inv, i.hom_inv_id, i.inv_hom_id⟩

instance structWord : MonoidalCategoryStruct (Word C) where
  tensorObj := pair
  tensorUnit := one
  whiskerLeft x {_ _} f := x.eval ◁ U.map f
  whiskerRight f x := U.map f ▷ x.eval
  tensorHom f g := U.map f ⊗ₘ U.map g
  associator x y z := liftIso (α_ x.eval y.eval z.eval)
  leftUnitor x := liftIso (λ_ x.eval)
  rightUnitor x := liftIso (ρ_ x.eval)

set_option backward.isDefEq.respectTransparency false in
def inducing : Monoidal.InducingFunctorData (U (C := C)) where
  μIso x y := Iso.refl _
  εIso := Iso.refl _
  whiskerLeft_eq := by intros; simp; exact (id_comp _).symm
  whiskerRight_eq := by intros; simp; exact (id_comp _).symm
  tensorHom_eq := by intros; simp; exact (id_comp _).symm
  associator_eq := by intros; simp; erw [id_whiskerRight, id_comp, id_comp]; rfl
  leftUnitor_eq := by intros; simp; erw [id_whiskerRight, id_comp, id_comp]; rfl
  rightUnitor_eq := by intros; simp; erw [whiskerLeft_id, id_comp, id_comp]; rfl

instance : MonoidalCategory (Word C) := Monoidal.induced U inducing
instance : (U (C := C)).Monoidal := Monoidal.fromInducedMonoidal U inducing

instance : BraidedCategory (Word C) where
  braiding x y := liftIso (β_ x.eval y.eval)
  braiding_naturality_left f z := braiding_naturality_left (U.map f) z.eval
  braiding_naturality_right x {_ _} f := braiding_naturality_right x.eval (U.map f)
  hexagon_forward x y z := hexagon_forward x.eval y.eval z.eval
  hexagon_reverse x y z := hexagon_reverse x.eval y.eval z.eval

instance : (U (C := C)).Braided where
  braided x y := (id_comp (β_ x.eval y.eval).hom).trans (comp_id _).symm

variable (b : Balance C)

def balance : Balance (Word C) where
  twist x := liftIso (b.twist x.eval)
  natural f := b.natural (U.map f)
  tensor x y := b.tensor x.eval y.eval

def half : (x : Word C) → x ≅ x.rev
  | one => Iso.refl _
  | pos X => liftIso (Iso.refl X)
  | neg X => liftIso (b.twist X)
  | pair x y => β_ x y ≪≫ (half y ⊗ᵢ half x)

def R : Word C ⥤ Word C where
  obj := rev
  map {x y} f := (half b x).inv ≫ f ≫ (half b y).hom
  map_id := by intros; simp
  map_comp := by intros; simp

def turn : 𝟭 (Word C) ≅ R b := NatIso.ofComponents (half b) (by intros; simp [R])

set_option backward.isDefEq.respectTransparency false in
theorem half_pair (x y : Word C) : half b (x ⊗ y) =
    β_ x y ≪≫ (half b y ⊗ᵢ half b x) := by change half b (pair x y) = _; rw [half]

set_option backward.isDefEq.respectTransparency false in
theorem map_tensor {x y z w : Word C} (f : x ⟶ y) (g : z ⟶ w) :
    (R b).map (f ⊗ₘ g) = (R b).map g ⊗ₘ (R b).map f := by
  simp only [R, half_pair, Iso.trans_inv, Iso.trans_hom, tensorIso_hom, tensorIso_inv,
    assoc, braiding_naturality_assoc, Iso.inv_hom_id_assoc, tensorHom_comp_tensorHom]

set_option backward.isDefEq.respectTransparency false in
theorem map_braid (x y : Word C) :
    (R b).map (β_ x y).hom = (β_ y.rev x.rev).hom := by
  simp [R, half_pair]

theorem map_half (x : Word C) : (R b).map (half b x).hom = (half b x.rev).hom := by
  simp [R]

set_option backward.isDefEq.respectTransparency false in
theorem square (x : Word C) : (half b x).hom ≫ (half b x.rev).hom ≫ eqToHom (twice x) =
    ((balance b).twist x).hom := by
  induction x with
  | one => simp [half, rev, balance, liftIso, eval]; exact b.unit.symm
  | pos X => simp [half, rev, balance, liftIso, eval]; exact id_comp _
  | neg X => simp [half, rev, balance, liftIso, eval]; exact comp_id _
  | pair x y hx hy =>
    have e : eqToHom (twice (pair x y)) = (eqToHom (twice x) ⊗ₘ eqToHom (twice y)) := by
      simp [tensorHom_def]
    rw [e]
    change (half b (x ⊗ y)).hom ≫ (half b (y.rev ⊗ x.rev)).hom ≫ _ =
      ((balance b).twist (x ⊗ y)).hom
    rw [half_pair, half_pair, (balance b).tensor, ← hx, ← hy]
    simp only [Iso.trans_hom, tensorIso_hom, assoc, braiding_naturality_assoc,
      tensorHom_comp_tensorHom]

set_option backward.isDefEq.respectTransparency false in
theorem involution : R b ⋙ R b = 𝟭 (Word C) := by
  refine Functor.ext (fun x => twice x) ?_
  intro x y f
  simp only [Functor.comp_map, Functor.id_map, R]
  rw [← cancel_epi (half b x.rev).hom, ← cancel_epi (half b x).hom,
    ← cancel_mono (eqToHom (twice y))]
  simp only [assoc, Iso.hom_inv_id_assoc, eqToHom_trans, eqToHom_refl, comp_id]
  rw [square, (balance b).natural, ← square]
  simp

set_option backward.isDefEq.respectTransparency false in
theorem map_assoc (x y z : Word C) : (R b).map (α_ x y z).hom =
    (α_ z.rev y.rev x.rev).inv := by
  rw [← cancel_epi (half b ((x ⊗ y) ⊗ z)).hom]
  simp only [R, Iso.hom_inv_id_assoc]
  simp only [half_pair, Iso.trans_hom, tensorIso_hom, assoc]
  erw [← whiskerRight_comp_tensorHom, ← whiskerLeft_comp_tensorHom, assoc,
    associator_inv_naturality]
  rw [← cancel_epi (α_ x y z).inv]
  simp only [braiding_tensor_right_hom, braiding_tensor_left_hom,
    assoc, ← yang_baxter_assoc, Iso.hom_inv_id_assoc]

theorem half_unit : half b (𝟙_ (Word C)) = Iso.refl (𝟙_ (Word C)) := by
  change half b one = Iso.refl one
  rw [half]

set_option backward.isDefEq.respectTransparency false in
theorem map_left (x : Word C) : (R b).map (λ_ x).hom = (ρ_ x.rev).hom := by
  rw [← cancel_epi (half b (𝟙_ _ ⊗ x)).hom]
  simp only [R, Iso.hom_inv_id_assoc]
  simp [half_pair, half_unit]

set_option backward.isDefEq.respectTransparency false in
theorem map_right (x : Word C) : (R b).map (ρ_ x).hom = (λ_ x.rev).hom := by
  rw [← cancel_epi (half b (x ⊗ 𝟙_ _)).hom]
  simp only [R, Iso.hom_inv_id_assoc]
  simp [half_pair, half_unit]

open MonoidalOpposite

set_option backward.isDefEq.respectTransparency false in
instance : (R b ⋙ mopFunctor (Word C)).Monoidal :=
  Functor.CoreMonoidal.toMonoidal {
    εIso := Iso.refl _
    μIso := fun _ _ => Iso.refl _
    μIso_hom_natural_left := by
      intros; apply Quiver.Hom.unmop_inj; simp [← tensorHom_id, map_tensor]; rfl
    μIso_hom_natural_right := by
      intros; apply Quiver.Hom.unmop_inj; simp [← id_tensorHom, map_tensor]; rfl
    associativity := by intros; apply Quiver.Hom.unmop_inj; simp [map_assoc]; rfl
    left_unitality := by intros; apply Quiver.Hom.unmop_inj; simp [map_left]; rfl
    right_unitality := by intros; apply Quiver.Hom.unmop_inj; simp [map_right]; rfl }

instance : (R b ⋙ mopFunctor (Word C)).Braided where
  braided x y := by
    change 𝟙 _ ≫ ((R b).map (β_ x y).hom).mop = (β_ y.rev x.rev).hom.mop ≫ 𝟙 _
    rw [map_braid, id_comp, comp_id]
    rfl

instance : (U (C := C)).IsEquivalence where
noncomputable def equivalence : Word C ≌ C := U.asEquivalence

theorem preserves_twist (x : Word C) : U.map ((balance b).twist x).hom =
    (b.twist (U.obj x)).hom := rfl

@[instance_reducible]
def pairing (x y : Word C) (p : ExactPairing x.eval y.eval) : ExactPairing x y where
  coevaluation' := p.coevaluation'
  evaluation' := p.evaluation'
  coevaluation_evaluation' := p.coevaluation_evaluation'
  evaluation_coevaluation' := p.evaluation_coevaluation'

variable [RigidCategory C]

instance : RigidCategory (Word C) where
  rightDual x := { rightDual := pos (x.evalᘁ)
                   exact := pairing x _ (HasRightDual.exact (X := x.eval)) }
  leftDual x := { leftDual := pos (ᘁx.eval)
                  exact := pairing _ x (HasLeftDual.exact (Y := x.eval)) }

theorem ribbon (dual : ∀ X : C, (b.twist (Xᘁ)).hom = (b.twist X).homᘁ) (x : Word C) :
    ((balance b).twist (xᘁ)).hom = ((balance b).twist x).homᘁ := dual x.eval

end Word
end DisCoLean.HalfBalanced
