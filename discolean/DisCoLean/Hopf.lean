/-
The R-matrix structure and cocommutative example are adapted from
TauCeti/Algebra/Bialgebra/RMatrix.lean, revision b1f62893dc0e.
Copyright (c) 2026 The Tau Ceti contributors. All rights reserved.
Released under Apache 2.0 license as described in discolean/LICENSE-TauCeti.
-/
import Mathlib.RingTheory.HopfAlgebra.TensorProduct
import Mathlib.RingTheory.HopfAlgebra.MonoidAlgebra

/-! # Exact algebraic data for `discopy.hopf`

Use Mathlib modules for representations, linear maps over H for intertwiners
and the left regular module for the reconstruction test. No choice of basis,
finite-dimensionality, field or numerical tolerance is needed here.
-/

noncomputable section
namespace DisCoLean.Hopf

open scoped TensorProduct
open Algebra.TensorProduct Bialgebra HopfAlgebra

structure RMatrix (k H : Type*) [CommSemiring k] [Semiring H] [Bialgebra k H] where
  R : (H ⊗[k] H)ˣ
  comm_comul_mul : ∀ h : H,
    Algebra.TensorProduct.comm k H H (comulAlgHom k H h) * R = R * comulAlgHom k H h
  comul_left :
    map (comulAlgHom k H) (AlgHom.id k H) (R : H ⊗[k] H) =
      map (includeLeft : H →ₐ[k] H ⊗[k] H) (AlgHom.id k H) (R : H ⊗[k] H) *
        map (includeRight : H →ₐ[k] H ⊗[k] H) (AlgHom.id k H) (R : H ⊗[k] H)
  comul_right :
    map (AlgHom.id k H) (comulAlgHom k H) (R : H ⊗[k] H) =
      map (AlgHom.id k H) (includeRight : H →ₐ[k] H ⊗[k] H) (R : H ⊗[k] H) *
        map (AlgHom.id k H) (includeLeft : H →ₐ[k] H ⊗[k] H) (R : H ⊗[k] H)

variable {k H : Type*} [CommSemiring k] [Semiring H] [HopfAlgebra k H]

def trivial [Coalgebra.IsCocomm k H] : RMatrix k H where
  R := 1
  comm_comul_mul h := by
    simp only [Units.val_one, one_mul, mul_one]
    exact Coalgebra.comm_comul k h
  comul_left := by simp
  comul_right := by simp

variable (r : RMatrix k H)

/-- The braid on two regular modules: act by R, then exchange the factors. -/
def braid (z : H ⊗[k] H) : H ⊗[k] H :=
  Algebra.TensorProduct.comm k H H ((r.R : H ⊗[k] H) * z)

theorem flip_twice (z : H ⊗[k] H) :
    Algebra.TensorProduct.comm k H H (Algebra.TensorProduct.comm k H H z) = z :=
  (Algebra.TensorProduct.comm k H H).symm_apply_apply z

theorem intertwines (a : H) (z : H ⊗[k] H) :
    braid r (comulAlgHom k H a * z) = comulAlgHom k H a * braid r z := by
  unfold braid
  rw [← mul_assoc, ← r.comm_comul_mul, mul_assoc, map_mul, flip_twice]

/-- `Algebra.drinfeld_element`: multiply the antipode of the second leg by the first. -/
def drinfeld : H := LinearMap.mul' k H ((antipode k).rTensor H
  (TensorProduct.comm k H H (r.R : H ⊗[k] H)))

/-- The three tests in `Algebra.is_ribbon` for the candidate `u S(g)`. -/
def IsRibbon (v : H) : Prop :=
  (∀ a : H, Commute v a) ∧ antipode k v = v ∧ v * v = drinfeld r * antipode k (drinfeld r)

/-- In addition to the Python tests, require the ribbon coproduct and counit explicitly. -/
structure Ribbon (r : RMatrix k H) where
  v : Hˣ
  valid : IsRibbon r v
  counit : Coalgebra.counit (R := k) (v : H) = 1
  coproduct : Algebra.TensorProduct.comm k H H (r.R : H ⊗[k] H) * r.R *
    comulAlgHom k H v = (v : H) ⊗ₜ[k] (v : H)

variable {r} (c : Ribbon r)

/-- Balancing on the regular tensor square, in the order of `Balance.tensor`. -/
theorem balance (z : H ⊗[k] H) : comulAlgHom k H (↑c.v⁻¹ : H) * z =
    ((↑c.v⁻¹ : H) ⊗ₜ[k] (↑c.v⁻¹ : H)) * braid r (braid r z) := by
  unfold braid
  rw [map_mul, flip_twice]
  have e := congrArg (fun a => ((↑c.v⁻¹ : H) ⊗ₜ[k] (↑c.v⁻¹ : H)) * a *
    comulAlgHom k H (↑c.v⁻¹ : H)) c.coproduct
  rw [mul_assoc, mul_assoc, ← map_mul, Units.mul_inv, map_one, mul_one,
    tmul_mul_tmul, Units.inv_mul, ← Algebra.TensorProduct.one_def, one_mul] at e
  simp only [← e, mul_assoc]

/-- `Intertwiner.twist` acts by the inverse ribbon element. -/
def twist (M : Type*) [AddCommMonoid M] [Module H M] : M →ₗ[H] M where
  toFun m := (↑c.v⁻¹ : H) • m
  map_add' := smul_add _
  map_smul' a m := by
    simp only [RingHom.id_apply, ← mul_smul]
    rw [(c.valid.1 a).units_inv_left.eq]

theorem natural {M N : Type*} [AddCommMonoid M] [AddCommMonoid N] [Module H M] [Module H N]
    (f : M →ₗ[H] N) (m : M) : f (twist c M m) = twist c N (f m) := map_smul f _ _

/-- Snyder–Tingley convention: the prescribed ribbon element is `t⁻²`. -/
def HalfRibbon (t : Hˣ) : Prop :=
  (↑t⁻¹ : H) * ↑t⁻¹ = c.v ∧
    ((↑t⁻¹ : H) ⊗ₜ[k] (↑t⁻¹ : H)) * comulAlgHom k H t = r.R

def trivialRibbon [Coalgebra.IsCocomm k H] : Ribbon (trivial (k := k) (H := H)) where
  v := 1
  valid := by simp [IsRibbon, drinfeld, trivial, Algebra.TensorProduct.one_def]
  counit := by simp
  coproduct := by simp [trivial, ← Algebra.TensorProduct.one_def]

theorem groupAlgebra (k G : Type*) [CommSemiring k] [Group G] :
    HalfRibbon (trivialRibbon (k := k) (H := MonoidAlgebra k G)) 1 := by
  simp [HalfRibbon, trivialRibbon, trivial, ← Algebra.TensorProduct.one_def]

/-- A half-turn on the left regular representation of `H`, with the
combined coproduct and tensor law at 1.
Deriving this law from a compatible fibre identification is separate. -/
structure HalfTurn (c : Ribbon r) where
  T : H ≃ₗ[k] H
  right : ∀ a : H, T a = T 1 * a
  delta : comulAlgHom k H (T 1) = TensorProduct.map T.toLinearMap T.toLinearMap (r.R : H ⊗[k] H)
  square : T (T 1) = (↑c.v⁻¹ : H)

namespace HalfTurn

variable {c} (s : HalfTurn c)

def element : Hˣ where
  val := s.T 1
  inv := s.T.symm 1
  val_inv := (s.right _).symm.trans (s.T.apply_symm_apply _)
  inv_val := by
    apply s.T.injective
    rw [s.right (s.T.symm 1 * _), ← mul_assoc, ← s.right, LinearEquiv.apply_symm_apply, one_mul]

theorem tensor_action (z : H ⊗[k] H) :
    TensorProduct.map s.T.toLinearMap s.T.toLinearMap z = (s.T 1 ⊗ₜ[k] s.T 1) * z := by
  induction z using TensorProduct.inductionOn with
  | add _ _ hx hy => rw [map_add, hx, hy, mul_add]
  | tmul a b =>
    simp only [TensorProduct.map_tmul, LinearEquiv.coe_coe, tmul_mul_tmul]
    rw [s.right a, s.right b]

theorem reconstruct : HalfRibbon c s.element := by
  have sq : s.element * s.element = c.v⁻¹ := by
    apply Units.ext
    exact (s.right (s.T 1)).symm.trans s.square
  constructor
  · exact congrArg Units.val (show s.element⁻¹ * s.element⁻¹ = c.v by
      rw [← mul_inv_rev, sq, inv_inv])
  · change _ * comulAlgHom k H (s.T 1) = _
    rw [s.delta, s.tensor_action, ← mul_assoc, tmul_mul_tmul]
    change ((↑s.element⁻¹ * (s.element : H)) ⊗ₜ[k] (↑s.element⁻¹ * (s.element : H))) * _ = _
    simp [← Algebra.TensorProduct.one_def]

end HalfTurn
end DisCoLean.Hopf
