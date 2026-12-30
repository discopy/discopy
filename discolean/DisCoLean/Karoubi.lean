import Mathlib.CategoryTheory.Idempotents.Karoubi
import Mathlib.CategoryTheory.Monoidal.Closed.Basic
import Mathlib.CategoryTheory.Monoidal.Cartesian.Basic
import DisCoLean.Karoubi.Adjunction

/-!
# The retracts of a reflexive object are cartesian closed

Scott's construction: in a cartesian closed category `C`, an object `U` whose
functions `U ⟶[C] U` are a retract of it is a reflexive object, a model of the
untyped λ-calculus. The idempotents on `U` are the objects of a full
subcategory `Retracts U` of the Karoubi envelope of `C`, the types as retracts
of the untyped universe, and it is cartesian closed: its products are pairs
encoded in `U` and its exponentials functions encoded in `U`, both coerced by
the idempotents. The pairs come from the functions, by Church's encoding.
-/

namespace DisCoLean.Karoubi

open CategoryTheory MonoidalCategory CartesianMonoidalCategory MonoidalClosed
  Idempotents Limits

universe v u

variable {C : Type u} [Category.{v} C]

/-- `X` is a retract of `U`: a section `s` and a retraction `r` with `s ≫ r = 𝟙 X`. -/
structure Retraction (X U : C) where
  /-- The section, `X` into `U`. -/
  s : X ⟶ U
  /-- The retraction, `U` onto `X`. -/
  r : U ⟶ X
  s_r : s ≫ r = 𝟙 X

attribute [reassoc (attr := simp)] Retraction.s_r

/-- An idempotent on `U`, i.e. a retract of `U`. -/
abbrev Idem (U : C) := {e : U ⟶ U // e ≫ e = e}

/-- An idempotent on `U` as an object of the Karoubi envelope of `C`. -/
abbrev Idem.toKaroubi {U : C} (e : Idem U) : Karoubi C := ⟨U, e.1, e.2⟩

/-- The retracts of `U`: the full subcategory of the Karoubi envelope of `C`
on the idempotents on `U`. -/
def Retracts (U : C) := InducedCategory (Karoubi C) (Idem.toKaroubi (U := U))

instance (U : C) : Category (Retracts U) :=
  inferInstanceAs (Category (InducedCategory _ _))

namespace Retracts

variable {U : C} {a b c : Retracts U}

/-- The idempotent of a retract. -/
abbrev e (a : Retracts U) : U ⟶ U := Subtype.val (p := fun e : U ⟶ U ↦ e ≫ e = e) a

@[reassoc (attr := simp)]
lemma e_e (a : Retracts U) : a.e ≫ a.e = a.e := Subtype.prop (p := fun e : U ⟶ U ↦ e ≫ e = e) a

/-- A retract from an idempotent. -/
abbrev of (e : U ⟶ U) (h : e ≫ e = e) : Retracts U := ⟨e, h⟩

@[simp] lemma of_e (e : U ⟶ U) (h : e ≫ e = e) : (of e h).e = e := rfl

/-- The morphism of `C` underneath a morphism of retracts. -/
def f (g : a ⟶ b) : U ⟶ U := Karoubi.Hom.f (InducedCategory.Hom.hom g)

/-- A morphism of retracts: one of `C` on `U` absorbed by both idempotents. -/
def mk (g : U ⟶ U) (h : a.e ≫ g ≫ b.e = g) : a ⟶ b := InducedCategory.homMk ⟨g, h⟩

@[simp] lemma mk_f (g : U ⟶ U) (h : a.e ≫ g ≫ b.e = g) : f (mk (a := a) (b := b) g h) = g := rfl

@[ext] lemma hom_ext {g h : a ⟶ b} (w : f g = f h) : g = h :=
  InducedCategory.hom_ext (Karoubi.hom_ext _ _ w)

@[simp] lemma comp_f (g : a ⟶ b) (h : b ⟶ c) : f (g ≫ h) = f g ≫ f h := rfl

@[simp] lemma id_f (a : Retracts U) : f (𝟙 a) = a.e := rfl

@[reassoc (attr := simp)]
lemma e_comp (g : a ⟶ b) : a.e ≫ f g = f g := Karoubi.p_comp (InducedCategory.Hom.hom g)

@[reassoc (attr := simp)]
lemma comp_e (g : a ⟶ b) : f g ≫ b.e = f g := Karoubi.comp_p (InducedCategory.Hom.hom g)

end Retracts

/-! ## The untyped λ-calculus in a reflexive object -/

variable [CartesianMonoidalCategory C] [MonoidalClosed C]

/-- A reflexive object `U`: its functions `U ⟶[C] U` are a retract of it. -/
abbrev Reflexive (U : C) := Retraction (U ⟶[C] U) U

section Lambda

variable {U : C} (R : Reflexive U)

/-- Application `app (y, x)`: the function `x` applied to the argument `y`. -/
def app : U ⊗ U ⟶ U := U ◁ R.r ≫ (ihom.ev U).app U

/-- Abstraction of a morphism whose first input is the bound variable. -/
def lam {X : C} (g : U ⊗ X ⟶ U) : X ⟶ U := curry g ≫ R.s

/-- β: applying an abstraction substitutes the argument for the bound variable. -/
@[reassoc (attr := simp)]
lemma lift_lam_app {T X : C} (u : T ⟶ U) (v : T ⟶ X) (g : U ⊗ X ⟶ U) :
    lift u (v ≫ lam R g) ≫ app R = lift u v ≫ g := by
  rw [app, lam, ← lift_whiskerLeft_assoc, ← MonoidalCategory.whiskerLeft_comp_assoc,
    Category.assoc, Retraction.s_r, Category.comp_id, ← uncurry_eq, uncurry_curry]

/-- Abstraction is natural in the free variables. -/
lemma comp_lam {X Y : C} (v : X ⟶ Y) (g : U ⊗ Y ⟶ U) : v ≫ lam R g = lam R (U ◁ v ≫ g) := by
  rw [lam, lam, curry_natural_left, Category.assoc]

/-- β on whiskered abstractions. -/
@[reassoc (attr := simp)]
lemma whiskerLeft_lam_app {X : C} (g : U ⊗ X ⟶ U) : U ◁ lam R g ≫ app R = g := by
  have h := lift_lam_app R (fst U X) (snd U X) g
  rwa [← lift_whiskerLeft_assoc, lift_fst_snd, Category.id_comp, Category.id_comp] at h

/-- β with the identity on the free variables. -/
@[reassoc (attr := simp)]
lemma lift_lam_app' {X : C} (u : X ⟶ U) (g : U ⊗ X ⟶ U) :
    lift u (lam R g) ≫ app R = lift u (𝟙 X) ≫ g := by
  rw [← lift_lam_app R u (𝟙 X) g, Category.id_comp]

/-- An abstraction is a function: the idempotent `R.r ≫ R.s` leaves it alone. -/
@[reassoc (attr := simp)]
lemma lam_r_s {X : C} (g : U ⊗ X ⟶ U) : lam R g ≫ R.r ≫ R.s = lam R g := by
  simp [lam]

/-- Abstracting an application gives back the function part, `R.r ≫ R.s`. -/
lemma lam_app : lam R (app R) = R.r ≫ R.s := by
  rw [app, lam, curry_natural_left, ← uncurry_id_eq_ev, curry_uncurry, Category.comp_id]

/-- The constant function `λx.λy.x`, or `λx.λy.y` when `second`. -/
def church (second : Bool) : 𝟙_ C ⟶ U :=
  lam R (fst U (𝟙_ C) ≫ lam R (if second then fst U U else snd U U))

/-- Church's pair `λz. z x y` of `(x, y)`. -/
def pairing : U ⊗ U ⟶ U :=
  lam R (lift (snd U _ ≫ snd U U) (lift (snd U _ ≫ fst U U) (fst U _) ≫ app R) ≫ app R)

/-- The two halves of a pair, by applying it to `church`. -/
def unpairing : U ⟶ U ⊗ U :=
  lift (lift (toUnit U ≫ church R false) (𝟙 U) ≫ app R)
    (lift (toUnit U ≫ church R true) (𝟙 U) ≫ app R)

/-- Church's pairs make `U ⊗ U` a retract of `U`. -/
def pairs : Retraction (U ⊗ U) U where
  s := pairing R
  r := unpairing R
  s_r := by
    ext <;> simp [pairing, unpairing, church, comp_lift_assoc]

end Lambda

/-! ## Products -/

namespace Retracts

variable {U : C}

section Products

variable (P : Retraction (U ⊗ U) U)

/-- The product of two retracts: the pairs of their elements, in `U` by `P`. -/
def prod (a b : Retracts U) : Retracts U :=
  of (P.r ≫ (a.e ⊗ₘ b.e) ≫ P.s) (by simp)

/-- The first projection of a product. -/
def fst' (a b : Retracts U) : prod P a b ⟶ a :=
  mk (P.r ≫ fst U U ≫ a.e) (by simp [prod])

/-- The second projection of a product. -/
def snd' (a b : Retracts U) : prod P a b ⟶ b :=
  mk (P.r ≫ snd U U ≫ b.e) (by simp [prod])

/-- The pairing of two morphisms into a product. -/
def lift' {a b c : Retracts U} (g : c ⟶ a) (h : c ⟶ b) : c ⟶ prod P a b :=
  mk (lift (f g) (f h) ≫ P.s) (by simp [prod, comp_lift_assoc])

/-- A morphism into a product is the pairing of its projections. -/
lemma eq_lift' {a b c : Retracts U} (m : c ⟶ prod P a b) :
    m = lift' P (m ≫ fst' P a b) (m ≫ snd' P a b) := by
  ext
  conv_lhs => rw [← comp_e m]
  simp only [lift', fst', snd', comp_f, mk_f]
  simp only [prod, of_e, ← Category.assoc]
  congr 1
  ext <;> simp

/-- The chosen product cone of two retracts. -/
def binaryCone (a b : Retracts U) : LimitCone (Limits.pair a b) where
  cone := BinaryFan.mk (fst' P a b) (snd' P a b)
  isLimit := BinaryFan.IsLimit.mk _ (fun g h ↦ lift' P g h)
    (fun g h ↦ by ext; simp [lift', fst'])
    (fun g h ↦ by ext; simp [lift', snd'])
    (fun g h m hg hh ↦ by
      rw [eq_lift' P m]
      simp only [BinaryFan.mk_fst, BinaryFan.mk_snd] at hg hh
      rw [hg, hh])

end Products

section Terminal

variable (pt : 𝟙_ C ⟶ U)

/-- The terminal retract: the constant idempotent on a point of `U`. -/
def one : Retracts U := of (toUnit U ≫ pt) (by simp)

/-- The chosen terminal cone. -/
def terminalCone : LimitCone (Functor.empty (Retracts U)) where
  cone := asEmptyCone (one pt)
  isLimit := IsTerminal.ofUniqueHom (fun _ ↦ mk (toUnit U ≫ pt) (by simp [one]))
    (fun _ m ↦ by
      ext
      conv_lhs => rw [← comp_e m]
      simp only [mk_f]
      simp [one])

end Terminal

/-- The cartesian monoidal structure of the retracts, given pairs and a point. -/
abbrev cartesian (P : Retraction (U ⊗ U) U) (pt : 𝟙_ C ⟶ U) :
    CartesianMonoidalCategory (Retracts U) :=
  .ofChosenFiniteProducts (terminalCone pt) (binaryCone P)

/-! ## Exponentials -/

section Exponentials

variable (R : Reflexive U) (P : Retraction (U ⊗ U) U)

/-- The coercion of a function by `a` on its input and `b` on its output,
`(y, x) ↦ b (x (a y))`. -/
def coerce (a b : U ⟶ U) : U ⊗ U ⟶ U := a ▷ U ≫ app R ≫ b

/-- The exponential of two retracts: the functions encoded in `U`, coerced,
`x ↦ λy. b (x (a y))`. -/
def exp (a b : Retracts U) : Retracts U :=
  of (lam R (coerce R a.e b.e)) (by
    rw [comp_lam]
    congr 1
    rw [coerce, whisker_exchange_assoc, whiskerLeft_lam_app_assoc]
    simp [← comp_whiskerRight_assoc])

/-- A morphism into an exponential coerces what it is applied to. -/
lemma whiskerLeft_app {a b c : Retracts U} (k : c ⟶ exp R a b) :
    U ◁ f k ≫ app R = a.e ▷ U ≫ U ◁ f k ≫ app R ≫ b.e := by
  conv_lhs => rw [← comp_e k]
  simp only [exp, of_e, MonoidalCategory.whiskerLeft_comp_assoc, whiskerLeft_lam_app, coerce]
  rw [whisker_exchange_assoc]

omit R in
/-- A morphism from a product coerces the pairs it is given. -/
lemma s_comp {a b c : Retracts U} (h : prod P a c ⟶ b) :
    P.s ≫ f h = (a.e ⊗ₘ c.e) ≫ P.s ≫ f h := by
  conv_lhs => rw [← e_comp h]
  simp [prod]

/-- Currying: a morphism from a product to its abstraction. -/
def curry' {a b c : Retracts U} (h : prod P a c ⟶ b) : c ⟶ exp R a b :=
  mk (lam R (P.s ≫ f h)) (by
    simp only [exp, of_e]
    rw [comp_lam, comp_lam]
    congr 1
    conv_rhs => rw [s_comp P h]
    rw [coerce, whisker_exchange_assoc, whiskerLeft_lam_app_assoc]
    simp only [Category.assoc, comp_e]
    rw [whisker_exchange_assoc, tensorHom_def, Category.assoc])

/-- Uncurrying: a morphism to an exponential applied to the second half of a pair. -/
def uncurry' {a b c : Retracts U} (k : c ⟶ exp R a b) : prod P a c ⟶ b :=
  mk (P.r ≫ U ◁ f k ≫ app R) (by
    conv_rhs => rw [whiskerLeft_app R k]
    simp [prod, tensorHom_def, ← MonoidalCategory.whiskerLeft_comp_assoc])

/-- Currying is a bijection. -/
def curryEquiv (a b c : Retracts U) : (prod P a c ⟶ b) ≃ (c ⟶ exp R a b) where
  toFun := curry' R P
  invFun := uncurry' R P
  left_inv h := by
    ext
    simp only [uncurry', curry', mk_f]
    rw [whiskerLeft_lam_app, s_comp P h]
    conv_rhs => rw [← e_comp h]
    simp [prod]
  right_inv k := by
    ext
    simp only [uncurry', curry', mk_f]
    rw [Retraction.s_r_assoc, ← comp_lam, lam_app, ← comp_e k]
    simp only [exp, of_e, Category.assoc, lam_r_s]

end Exponentials

/-! ## Closed structure -/

section Closed

variable (R : Reflexive U) (pt : 𝟙_ C ⟶ U)

omit R in
/-- Whiskering in the products of `cartesian`, underneath. -/
lemma whiskerLeft_f {a c c' : Retracts U} (P : Retraction (U ⊗ U) U) (g : c' ⟶ c) :
    letI := cartesian P pt
    f (a ◁ g) = lift (P.r ≫ fst U U ≫ a.e) (P.r ≫ snd U U ≫ f g) ≫ P.s := by
  let _ := cartesian P pt
  have h := congrArg f (eq_lift' P (a ◁ g))
  have h1 : f (a ◁ g ≫ fst' P a c) = P.r ≫ fst U U ≫ a.e :=
    congrArg f (whiskerLeft_fst a g : a ◁ g ≫ fst' P a c = fst' P a c')
  have h2 : f (a ◁ g ≫ snd' P a c) = P.r ≫ snd U U ≫ f g :=
    (congrArg f (whiskerLeft_snd a g : a ◁ g ≫ snd' P a c = snd' P a c' ≫ g)).trans
      (by change (P.r ≫ snd U U ≫ c'.e) ≫ f g = _; simp)
  refine h.trans ?_
  change lift (f (a ◁ g ≫ fst' P a c)) (f (a ◁ g ≫ snd' P a c)) ≫ P.s = _
  rw [h1, h2]

/-- Currying is natural in the variable it abstracts over. -/
lemma curry'_natural {a b c c' : Retracts U} (g : c' ⟶ c) (h : prod (pairs R) a c ⟶ b) :
    letI := cartesian (pairs R) pt
    curry' R (pairs R) ((tensorLeft a).map g ≫ h) = g ≫ curry' R (pairs R) h := by
  let _ := cartesian (pairs R) pt
  ext
  simp only [curry', comp_f, mk_f, comp_lam]
  congr 1
  conv_rhs => rw [s_comp (pairs R) h]
  change (pairs R).s ≫ f (a ◁ g) ≫ f h = _
  rw [whiskerLeft_f pt (pairs R) g]
  simp [tensorHom_def, comp_lift_assoc]
  rw [whisker_exchange_assoc, ← MonoidalCategory.whiskerLeft_comp_assoc, comp_e]

/-- The retracts of a reflexive object are closed, with the products of Church's pairs. -/
@[instance_reducible]
def monoidalClosed : letI := cartesian (pairs R) pt; MonoidalClosed (Retracts U) :=
  letI := cartesian (pairs R) pt
  { closed a :=
    { rightAdj := Adjunction.rightAdjointOfEquiv (G_obj := exp R a)
        (fun c b ↦ curryEquiv R (pairs R) a b c)
        (fun _ _ _ g h ↦ curry'_natural R pt g h)
      adj := Adjunction.adjunctionOfEquivRight _ _ } }

end Closed

end Retracts

/-- **Scott's theorem**: the retracts of a reflexive object in a cartesian
closed category are cartesian closed, with Church's pairs as products. -/
theorem retracts_cartesianClosed {U : C} (R : Reflexive U) :
    ∃ (_ : CartesianMonoidalCategory (Retracts U)), Nonempty (MonoidalClosed (Retracts U)) :=
  ⟨Retracts.cartesian (pairs R) (church R false),
    ⟨Retracts.monoidalClosed R (church R false)⟩⟩

end DisCoLean.Karoubi
