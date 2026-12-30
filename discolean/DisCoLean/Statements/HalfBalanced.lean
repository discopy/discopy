import DisCoLean.HalfBalanced

/-! # A balanced equivalence and the laws of Enriquez §2.1 -/

open CategoryTheory MonoidalCategory DisCoLean.HalfBalanced Word

namespace DisCoLean.Statements.HalfBalanced

variable {C : Type*} [Category* C] [MonoidalCategory C] [BraidedCategory C] (b : Balance C)

theorem completion : (U (C := C)).IsEquivalence ∧ Nonempty (U (C := C)).Braided ∧
    (∀ x : Word C, U.map ((balance b).twist x).hom = (b.twist (U.obj x)).hom) ∧
    R b ⋙ R b = 𝟭 (Word C) ∧
    Nonempty (R b ⋙ mopFunctor (Word C)).Braided ∧
    (∀ x : Word C, (turn b).hom.app x = (half b x).hom) ∧
    (∀ x : Word C, (R b).map (half b x).hom = (half b x.rev).hom) ∧
    (∀ x : Word C, (half b x).hom ≫ (half b x.rev).hom ≫ eqToHom (twice x) =
      ((balance b).twist x).hom) ∧
    (∀ x y : Word C, half b (x ⊗ y) = β_ x y ≪≫ (half b y ⊗ᵢ half b x)) ∧
    (∀ {x y z w : Word C} (f : x ⟶ y) (g : z ⟶ w),
      (R b).map (f ⊗ₘ g) = (R b).map g ⊗ₘ (R b).map f) ∧
    (∀ x y : Word C, (R b).map (β_ x y).hom = (β_ y.rev x.rev).hom) ∧
    (∀ x y z : Word C, (R b).map (α_ x y z).hom = (α_ z.rev y.rev x.rev).inv) ∧
    (∀ x : Word C, (R b).map (λ_ x).hom = (ρ_ x.rev).hom) ∧
    (∀ x : Word C, (R b).map (ρ_ x).hom = (λ_ x.rev).hom) :=
  ⟨inferInstance, ⟨inferInstance⟩, preserves_twist b, involution b, ⟨inferInstance⟩, fun _ => rfl,
    map_half b, square b, half_pair b, map_tensor b, map_braid b, map_assoc b,
    map_left b, map_right b⟩

theorem ribbonCompletion [RigidCategory C]
    (dual : ∀ X : C, (b.twist (Xᘁ)).hom = (b.twist X).homᘁ) (x : Word C) :
    ((balance b).twist (xᘁ)).hom = ((balance b).twist x).homᘁ := ribbon b dual x

end DisCoLean.Statements.HalfBalanced
