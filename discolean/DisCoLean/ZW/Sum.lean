import DisCoLean.ZW.Completeness
import DisCoLean.ZW.Merge
import DisCoLean.ZW.CopyW

/-!
# The controlled states are closed under sums

The merge of two morphisms that each have a first output wire merges the first
wires by `m` and the others among themselves, `pair_cons`. So a node of a
controlled state is a `fork` then the merge of its two branches (`plus_cons`),
the sum of two `|0⟩` branches is a `|0⟩` branch (`plus_zeroCons`) and, with the
medial law, the sum of two controlled states is one, `Ctrl.plus`.

The sum of two copy branches is a copy branch by `copyW`: a copy then `w` is
`w` then a copy of each leg with the first copies multiplied
(`DisCoLean/ZW/CopyW.lean`).
-/

namespace DisCoLean.ZW

universe u

open CategoryTheory

variable {R : Type u} [CommRing R]

namespace Hom

variable {i j k l i' j' N K I J : ℕ}

/-- A morphism to one wire moves in front of a morphism beside it. -/
theorem tensor_swaps {p q n : ℕ} (x : Hom R p n) (g : Hom R q 1) :
    (x ⊠ g) ≫ swaps n = braid p q ≫ tensor g x rfl rfl := by
  rw [← right_left x g, Category.assoc, swap_natural, ← Category.assoc, ← braid_one p,
    braid_natural_right p g, Category.assoc, tensor_comp, Category.id_comp, Category.comp_id]

/-- The merge of two morphisms that each have a first output wire: the first
wires meet in `m`, the others merge. -/
theorem pair_cons {p p' q q' n A B : ℕ} (f : Hom R p 1) (x : Hom R p' n) (g : Hom R q 1)
    (y : Hom R q' n) (hA : A = p + p') (hB : B = q + q') :
    pair (tensor f x hA (Nat.add_comm n 1)) (tensor g y hB (Nat.add_comm n 1))
      = tensor (tensor (idn p) (braid p' q) rfl rfl) (idn q') (by omega) rfl
        ≫ tensor ((f ⊠ g) ≫ m) (pair x y) (by omega : p + (q + p') + q' = p + q + (p' + q'))
            (Nat.add_comm n 1) := by
  unfold pair
  rw [merge_succ, tensor_assoc' (tensor f x hA (Nat.add_comm n 1)) g y,
    tensor_assoc_gen f x g _ _ _ _ rfl rfl,
    tensor_left_retype f (x ⊠ g) y _ _ _ _ rfl (rfl : 1 + (n + 1) = 1 + (n + 1)),
    tensor_comp_assoc (tensor f (x ⊠ g) _ _) y, tensor_comp f, tensor_swaps, Category.comp_id,
    Category.comp_id, tensor_split_right f, tensor_split_left (tensor (idn p) (braid p' q) _ _),
    Category.assoc, tensor_assoc' f g x, tensor_assoc (f ⊠ g) x y, tensor_comp (f ⊠ g)]

/-- Two units multiply to the unit. -/
theorem unitW_unitW_m : ((unitW ⊠ unitW) ≫ m : Hom R 0 1) = unitW := by
  rw [← left_right unitW unitW, tensor_unit, Category.assoc, m_unit, Category.comp_id]

/-- The merge of two morphisms that start with `|0⟩` starts with `|0⟩`. -/
theorem pair_zeroCons {n : ℕ} (x y : Hom R 1 n) :
    pair (zeroCons x) (zeroCons y)
      = tensor unitW (pair x y) (Nat.zero_add 2).symm (Nat.add_comm n 1) := by
  unfold zeroCons
  rw [pair_cons unitW x unitW y, braid_zero, tensor_cast_right, tensor_id', tensor_cast_left,
    tensor_id', cast_idn_comp, cast_tensor, unitW_unitW_m]

/-- The sum of two controlled states that start with `|0⟩` starts with `|0⟩`. -/
theorem plus_zeroCons {n : ℕ} (x y : Hom R 1 n) :
    plus (zeroCons x) (zeroCons y) = zeroCons (plus x y) := by
  rw [plus_eq_pair, pair_zeroCons, plus_eq_pair]
  unfold zeroCons
  conv_lhs => arg 1; rw [← unit_tensor w (Nat.zero_add 1).symm (Nat.zero_add 2).symm]
  rw [tensor_comp, Category.id_comp]

/-- The merge of two morphisms that start with a copy of their input: the two
copies meet in `m`. -/
theorem pair_copyCons {n : ℕ} (x y : Hom R 1 n) :
    pair (copyCons x) (copyCons y)
      = (c ⊠ c) ≫ ((idn 1 ⊠ swap) ⊠ idn 1) ≫ tensor m (pair x y) rfl (Nat.add_comm n 1) := by
  unfold copyCons
  rw [pair_precomp, pair_cons (idn 1) x (idn 1) y, braid_one, swaps_one, tensor_id,
    Category.id_comp]

/-- The merge of a morphism that starts with `|0⟩` and one that starts with a
copy of its input: the copy is the first wire. -/
theorem pair_zeroCons_copyCons {n : ℕ} (x y : Hom R 1 n) :
    pair (zeroCons x) (copyCons y)
      = (idn 1 ⊠ c) ≫ (swap ⊠ idn 1) ≫ tensor (idn 1) (pair x y) rfl (Nat.add_comm n 1) := by
  unfold copyCons zeroCons
  have h : pair (tensor unitW x (Nat.zero_add 1).symm (Nat.add_comm n 1))
        (c ≫ tensor (idn 1) y rfl (Nat.add_comm n 1))
      = (idn 1 ⊠ c) ≫ pair (tensor unitW x (Nat.zero_add 1).symm (Nat.add_comm n 1))
          (tensor (idn 1) y rfl (Nat.add_comm n 1)) := by
    rw [← pair_precomp, Category.id_comp]
  rw [h, pair_cons unitW x (idn 1) y, braid_one, swaps_one, unit_m, unit_tensor',
    tensor_cast_left]

/-- The branching of a controlled state: `|0⟩ ↦ |000⟩` and
`|1⟩ ↦ |0⟩|10⟩ + |1⟩|01⟩`, the first wire the new output and the other two the
controls of the two branches. -/
def fork : Hom R 1 3 := w ≫ (idn 1 ⊠ c) ≫ (swap ⊠ idn 1)

/-- A controlled state on one more wire is a fork then the merge of its two
branches. -/
theorem plus_cons {n : ℕ} (a b : Hom R 1 n) :
    plus (zeroCons a) (copyCons b) = fork ≫ tensor (idn 1) (pair a b) rfl (Nat.add_comm n 1) := by
  rw [plus_eq_pair, pair_zeroCons_copyCons]
  unfold fork
  simp only [Category.assoc]

/-- The sum of two controlled states that start with a copy of the control
starts with a copy of the control. -/
theorem plus_copyCons {n : ℕ} (x y : Hom R 1 n) :
    plus (copyCons x) (copyCons y) = copyCons (plus x y) := by
  have e : tensor m (pair x y) rfl (Nat.add_comm n 1)
      = (m ⊠ idn 2) ≫ tensor (idn 1) (pair x y) rfl (Nat.add_comm n 1) := by
    rw [tensor_comp, Category.id_comp, Category.comp_id]
  have hK' := congrArg (· ≫ tensor (idn 1) (pair x y) rfl (Nat.add_comm n 1))
    (copyW (R := R))
  beta_reduce at hK'
  simp only [Category.assoc] at hK'
  rw [plus_eq_pair, pair_copyCons, e, hK', plus_eq_pair]
  unfold copyCons
  rw [tensor_comp, Category.id_comp]

/-- Under `w`, the counit of `c` after `m` on copies of the two legs is the
counit on each. -/
theorem w_m_discardZ :
    (w ≫ (c ⊠ c) ≫ ((idn 1 ⊠ swap) ⊠ idn 1) ≫ ((m ≫ discardZ) ⊠ idn 2) : Hom R 1 2) = w := by
  have h := congrArg (· ≫ (discardZ ⊠ idn 2)) (copyW (R := R))
  beta_reduce at h
  simp only [Category.assoc] at h
  rw [whiskerRight_comp] at h
  have e : ((idn 1 ⊠ w) ≫ (discardZ ⊠ idn 2) : Hom R 2 2) = (discardZ ⊠ idn 1) ≫ w := by
    rw [right_left]
    exact (effect_left discardZ w).symm
  rw [h, e, ← Category.assoc, unCoZL, Category.id_comp]

/-- A swap then an effect on the second wire is the effect on the first. -/
@[reassoc] theorem swap_effect' (e : Hom R 1 0) : swap ≫ (idn 1 ⊠ e) = e ⊠ idn 1 := by
  rw [← swap_effect, ← Category.assoc, swapSwap, Category.id_comp]

/-- After a swap of the middle two of four wires, effects on the last two are
effects on the second and the fourth. -/
@[reassoc] theorem swap_mid_effects (e₁ e₂ : Hom R 1 0) :
    (((idn 1 ⊠ swap) ⊠ idn 1) ≫ (idn 2 ⊠ (e₁ ⊠ e₂)) : Hom R 4 2)
      = (idn 1 ⊠ e₁) ⊠ (idn 1 ⊠ e₂) := by
  have h1 : (idn 2 ⊠ (e₁ ⊠ e₂) : Hom R 4 2) = (idn 3 ⊠ e₂) ≫ (idn 2 ⊠ e₁) := by
    rw [← right_left e₁ e₂, tensor_unit, ← whiskerLeft_comp, tensor_assoc' (idn 2) (idn 1) e₂,
      ← id3']
  have h2 : ((idn 1 ⊠ e₁) ⊠ (idn 1 ⊠ e₂) : Hom R 4 2) = (idn 3 ⊠ e₂) ≫ (idn 1 ⊠ (e₁ ⊠ idn 1)) := by
    rw [← right_left (idn 1 ⊠ e₁) (idn 1 ⊠ e₂), tensor_assoc' (idn 2) (idn 1) e₂, ← id3',
      tensor_assoc (idn 1) e₁ (idn 1)]
  rw [h1, h2, ← Category.assoc, tensor_comp, Category.id_comp, Category.comp_id,
    ← right_left (idn 1 ⊠ swap) e₂, tensor_unit, Category.assoc, id2,
    tensor_assoc (idn 1) (idn 1) e₁, whiskerLeft_comp, swap_effect']

/-- The sum of two controlled states on no wire adds their scalars. -/
theorem plus_zero (r s : R) :
    plus (label r ≫ discardZ) (label s ≫ discardZ) = (label (r + s) ≫ discardZ : Hom R 1 0) := by
  have hc : ∀ t : R, (c ≫ (idn 1 ⊠ (label t ≫ discardZ)) : Hom R 1 1) = label t := by
    intro t
    rw [← whiskerLeft_comp, ← Category.assoc, phR', Category.assoc, unCoZR, Category.comp_id]
  have h : (w ≫ ((label r ≫ discardZ) ⊠ (label s ≫ discardZ)) : Hom R 1 0)
      = w ≫ (c ⊠ c) ≫ ((idn 1 ⊠ swap) ⊠ idn 1) ≫ ((m ≫ discardZ) ⊠ idn 2)
        ≫ ((label r ≫ discardZ) ⊠ (label s ≫ discardZ)) := by
    conv_lhs => rw [← w_m_discardZ]
    simp only [Category.assoc]
  have e3 : (((m ≫ discardZ) ⊠ idn 2) ≫ ((label r ≫ discardZ) ⊠ (label s ≫ discardZ)) : Hom R 4 0)
      = (idn 2 ⊠ ((label r ≫ discardZ) ⊠ (label s ≫ discardZ))) ≫ m ≫ discardZ := by
    rw [effect_right ((label r ≫ discardZ) ⊠ (label s ≫ discardZ)) (m ≫ discardZ)]
    exact effect_left (m ≫ discardZ) ((label r ≫ discardZ) ⊠ (label s ≫ discardZ))
  unfold plus
  rw [merge_zero, Category.comp_id, h, e3, swap_mid_effects_assoc, tensor_comp_assoc, hc, hc,
    rngAdd_assoc]

/-- The controlled states are closed under sums. -/
theorem Ctrl.plus {n : ℕ} {a b : Hom R 1 n} (ha : Ctrl a) (hb : Ctrl b) :
    Ctrl (Hom.plus a b) := by
  induction ha with
  | zero r =>
    cases hb with
    | zero s => rw [plus_zero]; exact Ctrl.zero _
  | succ _ _ ih0 ih1 =>
    cases hb with
    | succ hb0 hb1 =>
      rw [plus_medial, plus_zeroCons, plus_copyCons]
      exact Ctrl.succ (ih0 hb0) (ih1 hb1)

end Hom

end DisCoLean.ZW
