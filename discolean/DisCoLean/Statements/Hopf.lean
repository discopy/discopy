import DisCoLean.Hopf

/-! # A half-turn on the regular representation gives its half-ribbon element. -/

open scoped TensorProduct
open DisCoLean.Hopf Bialgebra

namespace DisCoLean.Statements.Hopf

variable {k H : Type*} [CommSemiring k] [Semiring H] [HopfAlgebra k H] {r : RMatrix k H}

theorem regular (c : Ribbon r) (a : H) (z : H ⊗[k] H) :
    braid r (comulAlgHom k H a * z) = comulAlgHom k H a * braid r z ∧
    comulAlgHom k H (↑c.v⁻¹ : H) * z =
      ((↑c.v⁻¹ : H) ⊗ₜ[k] (↑c.v⁻¹ : H)) * braid r (braid r z) :=
  ⟨intertwines r a z, balance c z⟩

theorem reconstruction {c : Ribbon r} (s : HalfTurn c) :
    ∃ t : Hˣ, (t : H) = s.T 1 ∧ (↑t⁻¹ : H) * ↑t⁻¹ = c.v ∧
      ((↑t⁻¹ : H) ⊗ₜ[k] (↑t⁻¹ : H)) * comulAlgHom k H t = r.R :=
  ⟨s.element, rfl, s.reconstruct⟩

end DisCoLean.Statements.Hopf
