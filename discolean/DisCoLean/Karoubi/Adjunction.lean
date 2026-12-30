import Mathlib.CategoryTheory.EqToHom

/-!
# The Karoubi envelope is right adjoint to forgetting identities

A semicategory is a category without identities, and every category is one,
by forgetting them: `U : Cat ⥤ SemiCat`. The Karoubi envelope `K S` of a
semicategory `S` is a category: its objects are the idempotents `e : X ⟶ X`
of `S`, its morphisms those of `S` that both idempotents absorb, and the
identity on `e` is `e` itself. It is the **right** adjoint of `U`, `U ⊣ K`:
a functor `C ⥤ K S` is a semifunctor `U C ⟶ S`, the idempotent on the image
of `A` being recovered as `F (𝟙 A)`, naturally in `C` and in `S`
(`homEquiv`). The counit `U (K S) ⟶ S` sends an idempotent to its carrier,
and the unit `C ⥤ K (U C)` an object to its identity.

The left adjoint of `U` is the free category on a semicategory, adjoining
identities. That the envelope is a left adjoint holds instead on categories,
to the inclusion of the Cauchy complete ones, and only up to equivalence:
that is not stated here.

The categories `Cat` and `SemiCat` themselves are not built: the adjunction
is stated as a natural bijection of homs and as the triangle identities, as
equalities of functors and semifunctors. The envelope of a semicategory with
objects in `Type u` and morphisms in `Type v` has objects in
`Type (max u v)`, so `K` lands in the same universe as `U` starts from when
`v ≤ u`.
-/

namespace DisCoLean.Karoubi.Adjunction

open CategoryTheory

universe v u v₁ u₁ v₂ u₂ v₃ u₃

/-- A semicategory: a category without identities. -/
structure Semicategory where
  /-- The objects. -/
  Ob : Type u
  /-- The morphisms between two objects. -/
  Hom : Ob → Ob → Type v
  /-- Composition, in diagrammatic order. -/
  comp : ∀ {X Y Z : Ob}, Hom X Y → Hom Y Z → Hom X Z
  assoc : ∀ {W X Y Z : Ob} (f : Hom W X) (g : Hom X Y) (h : Hom Y Z),
    comp (comp f g) h = comp f (comp g h)

/-- A semifunctor: it preserves composition, with no identity to preserve. -/
structure Semifunctor (S : Semicategory.{v₁, u₁}) (T : Semicategory.{v₂, u₂}) where
  /-- The image of an object. -/
  obj : S.Ob → T.Ob
  /-- The image of a morphism. -/
  map : ∀ {X Y : S.Ob}, S.Hom X Y → T.Hom (obj X) (obj Y)
  map_comp : ∀ {X Y Z : S.Ob} (f : S.Hom X Y) (g : S.Hom Y Z),
    map (S.comp f g) = T.comp (map f) (map g)

namespace Semifunctor

/-- The identity semifunctor. -/
def id (S : Semicategory.{v, u}) : Semifunctor S S where
  obj X := X
  map f := f
  map_comp _ _ := rfl

/-- The composition of semifunctors, in diagrammatic order. -/
def comp {S : Semicategory.{v₁, u₁}} {T : Semicategory.{v₂, u₂}}
    {R : Semicategory.{v₃, u₃}} (F : Semifunctor S T) (G : Semifunctor T R) :
    Semifunctor S R where
  obj X := G.obj (F.obj X)
  map f := G.map (F.map f)
  map_comp f g := by rw [F.map_comp, G.map_comp]

end Semifunctor

/-- The forgetful functor `U` on objects: a category as a semicategory. -/
abbrev forget (C : Type u) [Category.{v} C] : Semicategory.{v, u} where
  Ob := C
  Hom X Y := X ⟶ Y
  comp f g := f ≫ g
  assoc := Category.assoc

/-- The forgetful functor `U` on morphisms: a functor as a semifunctor. -/
def forgetMap {C : Type u₁} [Category.{v₁} C] {D : Type u₂} [Category.{v₂} D]
    (H : C ⥤ D) : Semifunctor (forget C) (forget D) where
  obj := H.obj
  map f := H.map f
  map_comp := H.map_comp

/-! ## The Karoubi envelope of a semicategory -/

/-- An object of the Karoubi envelope: an idempotent of `S`. -/
structure Split (S : Semicategory.{v, u}) where
  /-- The carrier of the idempotent. -/
  X : S.Ob
  /-- The idempotent. -/
  e : S.Hom X X
  idem : S.comp e e = e

namespace Split

variable {S : Semicategory.{v, u}}

/-- A morphism of the Karoubi envelope: one of `S` absorbed by both idempotents. -/
structure Hom (P Q : Split S) where
  /-- The morphism of `S`. -/
  f : S.Hom P.X Q.X
  comm : S.comp P.e (S.comp f Q.e) = f

lemma Hom.ext' {P Q : Split S} {g h : Hom P Q} (w : g.f = h.f) : g = h := by
  cases g; cases h; cases w; rfl

lemma Hom.e_comp {P Q : Split S} (g : Hom P Q) : S.comp P.e g.f = g.f :=
  calc S.comp P.e g.f = S.comp P.e (S.comp P.e (S.comp g.f Q.e)) := by rw [g.comm]
  _ = S.comp (S.comp P.e P.e) (S.comp g.f Q.e) := (S.assoc _ _ _).symm
  _ = g.f := by rw [P.idem, g.comm]

lemma Hom.comp_e {P Q : Split S} (g : Hom P Q) : S.comp g.f Q.e = g.f :=
  calc S.comp g.f Q.e = S.comp (S.comp P.e (S.comp g.f Q.e)) Q.e := by rw [g.comm]
  _ = S.comp P.e (S.comp g.f (S.comp Q.e Q.e)) := by rw [S.assoc, S.assoc]
  _ = g.f := by rw [Q.idem, g.comm]

instance : Category (Split S) where
  Hom := Hom
  id P := ⟨P.e, by rw [P.idem, P.idem]⟩
  comp g h := ⟨S.comp g.f h.f, by rw [S.assoc, h.comp_e, ← S.assoc, g.e_comp]⟩
  id_comp g := Hom.ext' g.e_comp
  comp_id g := Hom.ext' g.comp_e
  assoc _ _ _ := Hom.ext' (S.assoc _ _ _)

@[ext] lemma hom_ext {P Q : Split S} {g h : P ⟶ Q} (w : Hom.f g = Hom.f h) : g = h :=
  Hom.ext' w

/-- Two equal objects with the same carrier, the idempotents equal. -/
lemma mk_eq {P : Split S} {e : S.Hom P.X P.X} {h : S.comp e e = e} (w : e = P.e) :
    (⟨P.X, e, h⟩ : Split S) = P := by
  subst w; rfl

lemma hom_heq {P P' Q Q' : Split S} (hP : P = P') (hQ : Q = Q') {g : P ⟶ Q} {h : P' ⟶ Q'}
    (w : Hom.f g ≍ Hom.f h) : g ≍ h := by
  subst hP hQ
  exact heq_of_eq (hom_ext (eq_of_heq w))

end Split

/-- The Karoubi envelope `K` on semifunctors. -/
def map {S : Semicategory.{v₁, u₁}} {T : Semicategory.{v₂, u₂}} (Φ : Semifunctor S T) :
    Split S ⥤ Split T where
  obj P := ⟨Φ.obj P.X, Φ.map P.e, by rw [← Φ.map_comp, P.idem]⟩
  map {P Q} g := ⟨Φ.map g.f, by
    show T.comp (Φ.map P.e) (T.comp (Φ.map g.f) (Φ.map Q.e)) = Φ.map g.f
    rw [← Φ.map_comp, ← Φ.map_comp, g.comm]⟩
  map_id _ := rfl
  map_comp g h := Split.hom_ext (Φ.map_comp g.f h.f)

/-! ## The adjunction `U ⊣ K` -/

section Adjunction

variable {C : Type u₁} [Category.{v₁} C] (S : Semicategory.{v, u})

variable {S} in
/-- A semifunctor `U C ⟶ S` as a functor `C ⥤ K S`: the image of `A` is the
idempotent `F (𝟙 A)`. -/
def lift (F : Semifunctor (forget C) S) : C ⥤ Split S where
  obj A := ⟨F.obj A, F.map (𝟙 A), by
    rw [← F.map_comp]; exact congrArg F.map (Category.id_comp (𝟙 A))⟩
  map {A B} f := ⟨F.map f, by
    show S.comp (F.map (𝟙 A)) (S.comp (F.map f) (F.map (𝟙 B))) = F.map f
    rw [← F.map_comp, ← F.map_comp]
    exact congrArg F.map (show 𝟙 A ≫ f ≫ 𝟙 B = f by simp)⟩
  map_id _ := rfl
  map_comp f g := Split.hom_ext (F.map_comp f g)

/-- The counit `U (K S) ⟶ S`: an idempotent goes to its carrier. -/
def counit : Semifunctor (forget (Split S)) S where
  obj P := P.X
  map g := Split.Hom.f g
  map_comp _ _ := rfl

variable (C) in
/-- The unit `C ⥤ K (U C)`: an object goes to its identity. -/
def unit : C ⥤ Split (forget C) := lift (Semifunctor.id (forget C))

variable (C) in
/-- The adjunction `U ⊣ K` as a bijection between the semifunctors `U C ⟶ S`
and the functors `C ⥤ K S`. -/
def homEquiv : Semifunctor (forget C) S ≃ (C ⥤ Split S) where
  toFun := lift
  invFun G := (forgetMap G).comp (counit S)
  left_inv _ := rfl
  right_inv G := by
    have hobj : ∀ A, (lift ((forgetMap G).comp (counit S))).obj A = G.obj A := fun A =>
      Split.mk_eq (show Split.Hom.f (G.map (𝟙 A)) = (G.obj A).e by rw [G.map_id]; rfl)
    exact Functor.hext hobj fun _ _ _ => Split.hom_heq (hobj _) (hobj _) HEq.rfl

variable {S}

/-- The bijection is natural in `C`, from right to left. -/
theorem homEquiv_symm_naturality_left {D : Type u₂} [Category.{v₂} D] (H : D ⥤ C)
    (G : C ⥤ Split S) :
    (homEquiv D S).symm (H ⋙ G) = (forgetMap H).comp ((homEquiv C S).symm G) := rfl

/-- The bijection is natural in `S`, from right to left. -/
theorem homEquiv_symm_naturality_right {T : Semicategory.{v₂, u₂}} (G : C ⥤ Split S)
    (Φ : Semifunctor S T) :
    (homEquiv C T).symm (G ⋙ map Φ) = ((homEquiv C S).symm G).comp Φ := rfl

/-- The bijection is natural in `C`. -/
theorem homEquiv_naturality_left {D : Type u₂} [Category.{v₂} D] (H : D ⥤ C)
    (F : Semifunctor (forget C) S) :
    homEquiv D S ((forgetMap H).comp F) = H ⋙ homEquiv C S F := by
  rw [← Equiv.eq_symm_apply, homEquiv_symm_naturality_left, Equiv.symm_apply_apply]

/-- The bijection is natural in `S`. -/
theorem homEquiv_naturality_right {T : Semicategory.{v₂, u₂}} (F : Semifunctor (forget C) S)
    (Φ : Semifunctor S T) :
    homEquiv C T (F.comp Φ) = homEquiv C S F ⋙ map Φ := by
  rw [← Equiv.eq_symm_apply, homEquiv_symm_naturality_right, Equiv.symm_apply_apply]

/-- The unit is the image of the identity semifunctor, the counit the
preimage of the identity functor. -/
theorem unit_counit_homEquiv :
    unit C = homEquiv C (forget C) (Semifunctor.id _)
    ∧ counit S = (homEquiv (Split S) S).symm (𝟭 _) := ⟨rfl, rfl⟩

variable (C S)

/-- The first triangle identity: `U η ≫ ε U = 1`. -/
theorem left_triangle :
    (forgetMap (unit C)).comp (counit (forget C)) = Semifunctor.id (forget C) := rfl

/-- The second triangle identity: `η K ≫ K ε = 1`. -/
theorem right_triangle : unit (Split S) ⋙ map (counit S) = 𝟭 (Split S) := rfl

end Adjunction

end DisCoLean.Karoubi.Adjunction
