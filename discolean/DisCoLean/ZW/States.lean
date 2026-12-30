import DisCoLean.ZW.Tensor

/-!
# The generators that are states are in normal form

The cup, `w₂`, `w₃` and `z₃` are each the state of a controlled state:
`st_cup`, `st_w2`, `st_w3`, `st_z3`. A wire is the controlled state of `|1⟩`
and the reset `discardZ ≫ unitW` that of `|0⟩` (`ctrl_id`, `ctrl_zero`), so
`w` is their node (`ctrl_w`) and `w₂` its state, since `w₃` is `w` on a leg of
`w₂` (`w2_w`) and `w` on `|1⟩` is `w₂` (`one_w`). The cup is the
node of the reset and a wire: through the fork, the copy of a leg of `w₂`, the
other discarded (`cup_node`). `z₃` and `w₃` are nodes one wire up
(`z3_node`, `w3_node`). With `closedUnder_of_St`, the states in normal form
are closed under each of the four at any position.
-/

namespace DisCoLean.ZW

universe u

open CategoryTheory

variable {R : Type u} [CommRing R]

namespace Hom

variable {i j k l p q i' j' N K I J : ℕ}

/-- The wire labelled `0` is the reset to `|0⟩` by the counit of `w`: the sum of
`1` and `-1`, by the Hopf law. -/
theorem label_zero : (label 0 : Hom R 1 1) = discardW ≫ unitW := by
  have h := rngAdd (R := R) 1 (-1)
  rw [rng1, rngNeg, hopf, add_neg_cancel] at h
  exact h.symm

/-- An effect beside `|0⟩` is the effect then `|0⟩`. -/
theorem zeroCons_leaf (e : Hom R 1 0) : zeroCons e = e ≫ unitW := by
  unfold zeroCons
  rw [← cons_unit e (Nat.zero_add 1).symm]
  exact congrArg (e ≫ ·) (tensor_unit unitW)

/-- The leaf of a scalar beside a copy of its control is the label. -/
theorem copyCons_leaf (r : R) : copyCons (label r ≫ discardZ) = label r := by
  unfold copyCons
  rw [tensor_idn_comp, ← Category.assoc, phR', Category.assoc, unCoZR, Category.comp_id]

/-- The sum of two labels is the label of the sum. -/
theorem plus_label (r s : R) : plus (label r) (label s) = label (r + s) := by
  unfold plus
  rw [merge_one, rngAdd]

/-- The node of the leaves of `0` and `1` is a wire. -/
theorem node_id :
    plus (zeroCons (label 0 ≫ discardZ)) (copyCons (label 1 ≫ discardZ)) = (idn 1 : Hom R 1 1) := by
  have h0 : (label 0 ≫ discardZ) ≫ unitW = (label 0 : Hom R 1 1) := by
    rw [label_zero]
    simp only [Category.assoc]
    rw [← Category.assoc unitW discardZ, unitW_discardZ, Category.id_comp]
  rw [zeroCons_leaf, copyCons_leaf, h0, plus_label, zero_add (1 : R), rng1]

/-- A wire is a controlled state: that of `|1⟩`. -/
theorem ctrl_id : Ctrl (idn 1 : Hom R 1 1) := by
  rw [← node_id]
  exact Ctrl.succ (Ctrl.zero 0) (Ctrl.zero 1)

/-- The node of the leaves of `1` and `0` is the reset to `|0⟩`. -/
theorem node_zero :
    plus (zeroCons (label 1 ≫ discardZ)) (copyCons (label 0 ≫ discardZ))
      = (discardZ ≫ unitW : Hom R 1 1) := by
  rw [zeroCons_leaf, copyCons_leaf, rng1, Category.id_comp, label_zero]
  unfold plus
  rw [merge_one, ← tensor_comp discardZ discardW unitW unitW rfl rfl rfl, Category.assoc,
    unitW_unitW_m, ← effect_right discardW discardZ]
  simp only [Category.assoc]
  rw [← Category.assoc w (idn 1 ⊠ discardW), unCoWR, Category.id_comp]

/-- The controlled state of `|0⟩`. -/
theorem ctrl_zero : Ctrl (discardZ ≫ unitW : Hom R 1 1) := by
  rw [← node_zero]
  exact Ctrl.succ (Ctrl.zero 1) (Ctrl.zero 0)

/-- The merge of a wire and of the reset to `|0⟩` discards the second wire. -/
theorem pair_id_zero : (pair (idn 1) (discardZ ≫ unitW) : Hom R (1 + 1) 1) = idn 1 ⊠ discardZ := by
  unfold pair
  rw [merge_one, ← whiskerLeft_comp, Category.assoc, m_unit, Category.comp_id]

/-- The merge of the reset to `|0⟩` and of a wire discards the first wire. -/
theorem pair_zero_id : (pair (discardZ ≫ unitW) (idn 1) : Hom R (1 + 1) 1) = discardZ ⊠ idn 1 := by
  unfold pair
  rw [merge_one, ← whiskerRight_comp, Category.assoc, unit_m, Category.comp_id]

/-- A fork with the copy of its second leg discarded is `w`. -/
theorem fork_discardZ :
    (fork ≫ tensor (idn 1) (idn 1 ⊠ discardZ) rfl (Nat.add_comm 1 1) : Hom R 1 2) = w := by
  unfold fork
  simp only [Category.assoc]
  rw [tensor_assoc' (idn 1) (idn 1) discardZ, ← id2, effect_slide_right discardZ swap, id2,
    tensor_assoc (idn 1) (idn 1) discardZ, ← Category.assoc (idn 1 ⊠ c), whiskerLeft_comp, unCoZR,
    tensor_id, Category.id_comp, w_swap]

/-- `w` is the node of a wire and of the reset to `|0⟩`. -/
theorem w_node : plus (zeroCons (idn 1)) (copyCons (discardZ ≫ unitW)) = (w : Hom R 1 2) := by
  rw [plus_cons, pair_id_zero, fork_discardZ]

/-- `w` is a controlled state: that of `|01⟩ + |10⟩`. -/
theorem ctrl_w : Ctrl (w : Hom R 1 2) := by
  rw [← w_node]
  exact Ctrl.succ ctrl_id ctrl_zero

/-- A state on two wires with its first wire bent down then up again. -/
theorem unbend2 (s : Hom R 0 2) :
    (cup ≫ (idn 1 ⊠ ((idn 1 ⊠ s) ≫ (cap ⊠ idn 1))) : Hom R 0 2) = s := by
  rw [← whiskerLeft_comp, tensor_assoc' (idn 1) (idn 1) s, ← id2,
    tensor_assoc' (idn 1) cap (idn 1), state_right_assoc s cup, unit_tensor, id2,
    tensor_assoc' cup (idn 1) (idn 1), whiskerRight_comp, adjR, ← id2, Category.comp_id]

/-- A state on three wires with its first wire bent down then up again. -/
theorem unbend3 (s : Hom R 0 3) :
    (cup ≫ (idn 1 ⊠ ((idn 1 ⊠ s) ≫ (cap ⊠ idn 2))) : Hom R 0 3) = s := by
  rw [← whiskerLeft_comp, tensor_assoc' (idn 1) (idn 1) s, ← id2,
    tensor_assoc' (idn 1) cap (idn 2), state_right_assoc s cup, unit_tensor, id3,
    tensor_assoc' cup (idn 1) (idn 2), whiskerRight_comp, adjR, ← id3, Category.comp_id]

/-- The cup with a negation is `w₂`. -/
theorem cup_not : (cup ≫ (idn 1 ⊠ not) : Hom R 0 2) = w2 := by
  rw [not_def, unbend2]

/-- `w₂` with a negation is the cup. -/
theorem w2_not : (w2 ≫ (idn 1 ⊠ not) : Hom R 0 2) = cup := by
  rw [← cup_not, Category.assoc, whiskerLeft_comp, inv, tensor_id, Category.comp_id]

/-- `w₃` is `w` on a leg of `w₂`. -/
theorem w2_w : (w2 ≫ (idn 1 ⊠ w) : Hom R 0 3) = w3 := by
  rw [w_def, ← whiskerLeft_comp, ← Category.assoc, w2_not, unbend3]

/-- `w₃` with the counit of `w` on its last leg is `w₂`. -/
theorem w3_discardW : (w3 ≫ (idn 2 ⊠ discardW) : Hom R 0 2) = w2 := by
  rw [← w2_w, Category.assoc, id2, tensor_assoc (idn 1) (idn 1) discardW, whiskerLeft_comp, unCoWR,
    tensor_id, Category.comp_id]

/-- `w` on the state `|1⟩` is `w₂`. -/
@[reassoc] theorem one_w : ((one : Hom R 0 1) ≫ w) = w2 := by
  have h0 : ((unitW ⊠ idn 1) ≫ cap : Hom R 1 0) = discardW := by
    rw [← com, state_swap_assoc, unitW_cap]
  have h1 : ((idn 1 ⊠ swap) ≫ (idn 2 ⊠ discardW) : Hom R 3 2) = (idn 1 ⊠ discardW) ⊠ idn 1 := by
    rw [id2, tensor_assoc (idn 1) (idn 1) discardW, whiskerLeft_comp, swap_effect',
      tensor_assoc' (idn 1) discardW (idn 1)]
  have h2 : ((swap ⊠ idn 1) ≫ ((idn 1 ⊠ discardW) ⊠ idn 1) : Hom R 3 2) = discardW ⊠ idn 2 := by
    rw [whiskerRight_comp, swap_effect', tensor_assoc discardW (idn 1) (idn 1), ← id2]
  have h3 : (w3 ≫ (discardW ⊠ idn 2) : Hom R 0 2) = w3 ≫ (idn 2 ⊠ discardW) := by
    rw [← h2, sym3L_assoc, ← h1, sym3R_assoc]
  rw [one_def, w_def, Category.assoc, inv_assoc, ← Category.assoc, state_right w3 unitW,
    unit_tensor, Category.assoc, id3, tensor_assoc' unitW (idn 1) (idn 2), whiskerRight_comp, h0,
    h3, w3_discardW]

/-- `w₂` is a state in normal form. -/
theorem st_w2 : St (w2 : Hom R 0 2) := ⟨w, ctrl_w, one_w.symm⟩

/-- The counit of `c` absorbs a negation. -/
@[reassoc] theorem not_discardZ : (not ≫ discardZ : Hom R 1 0) = discardZ := by
  rw [discardZ_def, ← natNC_assoc, not_not_cap]

/-- The counit of `c` on a leg of `w₂` is the counit on a leg of the cup. -/
theorem w2_discardZ : (w2 ≫ (idn 1 ⊠ discardZ) : Hom R 0 1) = cup ≫ (idn 1 ⊠ discardZ) := by
  rw [← cup_not, Category.assoc, whiskerLeft_comp, not_discardZ]

/-- The unit of `c`, copied, is the cup. -/
theorem cup_discardZ_c : (cup ≫ (idn 1 ⊠ discardZ) ≫ c : Hom R 0 2) = cup := by
  rw [effect_right discardZ c, ← left_right c discardZ, ← Category.assoc, cup_c', ← cup_c,
    Category.assoc, id2, tensor_assoc (idn 1) (idn 1) discardZ, whiskerLeft_comp, unCoZR, tensor_id,
    Category.comp_id]

/-- Copying the second of two wires, then discarding the first, is discarding
the first, then copying the second. -/
theorem cons_discardZ :
    ((idn 1 ⊠ c) ≫ (swap ⊠ idn 1) ≫ tensor (idn 1) (discardZ ⊠ idn 1) rfl (Nat.add_comm 1 1)
      : Hom R 2 2) = (discardZ ⊠ idn 1) ≫ c := by
  have e : ((idn 1 ⊠ c) ≫ (discardZ ⊠ idn 2) : Hom R 2 2) = (discardZ ⊠ idn 1) ≫ c := by
    rw [tensor_comp, Category.id_comp, Category.comp_id]
    exact (effect_left discardZ c).symm
  rw [tensor_assoc' (idn 1) discardZ (idn 1), whiskerRight_comp, swap_effect',
    tensor_assoc discardZ (idn 1) (idn 1), ← id2, e]

/-- A fork with the copy of its second leg discarded: the copy of a leg of
`w`, the other discarded. -/
theorem fork_discardZ_left :
    (fork ≫ tensor (idn 1) (discardZ ⊠ idn 1) rfl (Nat.add_comm 1 1) : Hom R 1 2)
      = w ≫ (idn 1 ⊠ discardZ) ≫ c := by
  unfold fork
  simp only [Category.assoc]
  rw [cons_discardZ]
  conv_lhs => rw [← w_swap, Category.assoc, swap_effect_assoc]

/-- The copy of a leg of `w₂`, the other discarded, is the cup. -/
theorem one_w_discardZ_c : ((one : Hom R 0 1) ≫ w ≫ (idn 1 ⊠ discardZ) ≫ c) = cup := by
  rw [one_w_assoc, ← Category.assoc, w2_discardZ, Category.assoc, cup_discardZ_c]

/-- The cup is the state of a controlled state. -/
theorem cup_node :
    (one ≫ plus (zeroCons (discardZ ≫ unitW)) (copyCons (idn 1)) : Hom R 0 2) = cup := by
  rw [plus_cons, pair_zero_id, fork_discardZ_left, one_w_discardZ_c]

/-- The cup is a state in normal form. -/
theorem st_cup : St (cup : Hom R 0 2) := ⟨_, Ctrl.succ ctrl_zero ctrl_id, cup_node.symm⟩

/-- A controlled state beside a copy of its control is a controlled state. -/
theorem Ctrl.copyCons {n : ℕ} {b : Hom R 1 n} (hb : Ctrl b) : Ctrl (copyCons b) :=
  ctrl_id.tensor hb (Nat.add_comm n 1)

/-- A controlled state beside `|0⟩` is a controlled state. -/
theorem Ctrl.zeroCons {n : ℕ} {a : Hom R 1 n} (ha : Ctrl a) : Ctrl (zeroCons a) := by
  have h := ctrl_zero.tensor ha (Nat.add_comm n 1)
  have e : Hom.tensor (discardZ ≫ unitW) a rfl (Nat.add_comm n 1)
      = (discardZ ⊠ idn 1) ≫ Hom.tensor unitW a (Nat.zero_add 1).symm (Nat.add_comm n 1) := by
    rw [tensor_comp, Category.id_comp]
  unfold Hom.zeroCons
  rwa [e, ← Category.assoc, unCoZL, Category.id_comp] at h

/-- `z₃` is the state of a controlled state. -/
theorem z3_node :
    (one ≫ plus (zeroCons (zeroCons (discardZ ≫ unitW))) (copyCons (copyCons (idn 1))) : Hom R 0 3)
      = z3 := by
  rw [plus_cons, pair_zeroCons_copyCons, pair_zero_id, cons_discardZ, tensor_idn_comp,
    ← Category.assoc fork, fork_discardZ_left, ← Category.assoc one, one_w_discardZ_c]
  exact cup_c

/-- `z₃` is a state in normal form. -/
theorem st_z3 : St (z3 : Hom R 0 3) :=
  ⟨_, Ctrl.succ ctrl_zero.zeroCons ctrl_id.copyCons, z3_node.symm⟩

/-- Two `|0⟩` are the units of the merge of two wires. -/
theorem pair_idn_unit :
    (pair (tensor (idn 1) (idn 1) rfl (Nat.add_comm 1 1))
      (tensor unitW unitW (Nat.zero_add 0).symm (Nat.add_comm 1 1)) : Hom R (1 + 1 + 0) (1 + 1))
      = idn 2 := by
  rw [pair_cons (idn 1) (idn 1) unitW unitW, braid_zero, tensor_cast_right, tensor_id',
    tensor_cast_left, tensor_id', cast_idn_comp, cast_tensor]
  unfold pair
  rw [merge_one, m_unit]
  exact tensor_id _

/-- The reset to `|0⟩` beside `|0⟩` is the reset to `|00⟩`. -/
theorem zeroCons_zero :
    zeroCons (discardZ ≫ unitW)
      = (discardZ ≫ tensor unitW unitW (Nat.zero_add 0).symm (Nat.add_comm 1 1) : Hom R 1 2) := by
  unfold zeroCons
  rw [← cons_unit (discardZ ≫ unitW) (Nat.zero_add 1).symm, Category.assoc,
    cons_unit unitW (Nat.zero_add 0).symm]

/-- The merge of `w` and of the reset to `|00⟩` is `w`, the second wire
discarded. -/
theorem pair_w_zero : (pair w (zeroCons (discardZ ≫ unitW)) : Hom R (1 + 1) 2) = w ⊠ discardZ := by
  have h := pair_precomp w discardZ (tensor (idn 1) (idn 1) rfl (Nat.add_comm 1 1))
    (tensor (unitW : Hom R 0 1) unitW (Nat.zero_add 0).symm (Nat.add_comm 1 1))
  rw [pair_idn_unit, Category.comp_id, tensor_id, Category.comp_id] at h
  rw [zeroCons_zero]
  exact h

/-- `w₃` is the state of a controlled state. -/
theorem w3_node :
    (one ≫ plus (zeroCons w) (copyCons (zeroCons (discardZ ≫ unitW))) : Hom R 0 3) = w3 := by
  rw [plus_cons, pair_w_zero, ← effect_right discardZ w, tensor_idn_comp, ← Category.assoc fork,
    fork_discardZ, ← Category.assoc, one_w]
  exact w2_w

/-- `w₃` is a state in normal form. -/
theorem st_w3 : St (w3 : Hom R 0 3) := ⟨_, Ctrl.succ ctrl_w ctrl_zero.zeroCons, w3_node.symm⟩

/-- The states in normal form are closed under a cup at any position. -/
theorem closedUnder_cup : ClosedUnder (Gen.cup : Gen R 0 2) := closedUnder_of_St st_cup

/-- The states in normal form are closed under a `w₂` at any position. -/
theorem closedUnder_w2 : ClosedUnder (Gen.w2 : Gen R 0 2) := closedUnder_of_St st_w2

/-- The states in normal form are closed under a `w₃` at any position. -/
theorem closedUnder_w3 : ClosedUnder (Gen.w3 : Gen R 0 3) := closedUnder_of_St st_w3

/-- The states in normal form are closed under a `z₃` at any position. -/
theorem closedUnder_z3 : ClosedUnder (Gen.z3 : Gen R 0 3) := closedUnder_of_St st_z3

end Hom
end DisCoLean.ZW
