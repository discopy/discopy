import DisCoLean.ZW.Hom

/-!
# Rewriting ZW diagrams towards their normal form

The algebra of the controlled states of `DisCoLean/ZW/NormalForm.lean`, proved
from the rules: the building blocks of the argument that every diagram rewrites
to its normal form (arXiv:1709.08086, Section 5.2), which
`DisCoLean/ZW/Complete.lean` concludes.

The proofs rewrite in the category of `DisCoLean/ZW/Hom.lean`, where an
equation of the calculus is an equality; the namespace `Diagram` restates a
result on diagrams with `≈`.
-/

namespace DisCoLean.ZW

universe u

open Diagram Eqv

variable {R : Type u} [CommRing R]

namespace Diagram

/-- The pairwise merge of one wire is the multiplication `m`. -/
theorem merge_one : (merge 1 : Diagram R 2 1) ≈ m := by
  unfold Diagram.merge Diagram.swaps
  calc (((id 1 ⊗ id 1) ⊗ id 0) ⨾ (m ⊗ merge 0) : Diagram R 2 1)
      ≈ id 2 ⨾ m := by
        apply Eqv.comp
        · exact (Eqv.rule (.tensor_unit _)).trans (by zw_tid)
        · exact Eqv.rule (.tensor_unit _)
    _ ≈ m := idComp _

/-- The sum of two controlled states on one wire is `w`, the two states, then
the multiplication `m`. -/
theorem plus_one (a b : Diagram R 1 1) : plus a b ≈ w ⨾ (a ⊗ b) ⨾ m := by
  show w ⨾ (a ⊗ b) ⨾ merge 1 ≈ w ⨾ (a ⊗ b) ⨾ m
  exact compLeft _ merge_one

end Diagram

namespace Hom

open CategoryTheory

variable {i j k l : ℕ}

/-- `w` is cocommutative for the swap. -/
@[reassoc] theorem w_swap : (w : Hom R 1 2) ≫ swap = w := by
  simpa only [zw_mk] using sound (Diagram.w_swap (R := R))
/-- A swap moves from one side of a cap to the other. -/
@[reassoc] theorem cap_reroute :
    ((idn 1 ⊠ swap) ≫ (cap ⊠ idn 1) : Hom R 3 1) = (swap ⊠ idn 1) ≫ (idn 1 ⊠ cap) := by
  simpa only [zw_mk] using sound (Diagram.cap_reroute (R := R))

/-- Two caps side by side close in either order. -/
theorem caps_slide : ((idn 2 ⊠ cap) ≫ cap : Hom R 4 0) = (cap ⊠ idn 2) ≫ cap := by
  rw [effect_right, effect_left]

/-- Two nested caps join the same wires with their two right inputs swapped
as with their two left inputs swapped. -/
theorem caps_swap :
    ((idn 2 ⊠ swap) ≫ ((idn 1 ⊠ cap) ⊠ idn 1) ≫ cap : Hom R 4 0)
    = (swap ⊠ idn 2) ≫ ((idn 1 ⊠ cap) ⊠ idn 1) ≫ cap := by
  conv_lhs =>
    rw [id2, tensor_assoc, tensor_assoc, whiskerLeft_comp_assoc, cap_reroute,
      ← whiskerLeft_comp_assoc, tensor_assoc' (idn 1) (idn 1) cap, ← id2, caps_slide,
      id2, tensor_assoc' cap, tensor_assoc' (idn 1) swap, whiskerRight_comp_assoc, cap_reroute,
      ← whiskerRight_comp_assoc, tensor_assoc swap, ← id2]

/-- `caps_swap` beside a wire: the two caps that close `m`. -/
theorem tail_swap :
    ((idn 3 ⊠ swap) ≫ ((idn 2 ⊠ cap) ⊠ idn 1) ≫ (idn 1 ⊠ cap) : Hom R 5 1)
    = ((idn 1 ⊠ swap) ⊠ idn 2) ≫ ((idn 2 ⊠ cap) ⊠ idn 1) ≫ (idn 1 ⊠ cap) := by
  have hT : (((idn 2 ⊠ cap) ⊠ idn 1) : Hom R 5 3) = idn 1 ⊠ ((idn 1 ⊠ cap) ⊠ idn 1) := by
    rw [id2, tensor_assoc (idn 1) (idn 1) cap, tensor_assoc (idn 1)]
  rw [hT, id3, tensor_assoc (idn 1) (idn 2) swap, tensor_assoc (idn 1) swap (idn 2),
    whiskerLeft_comp, whiskerLeft_comp, whiskerLeft_comp, caps_swap]

/-- The multiplication `m` is commutative. -/
@[reassoc] theorem m_swap : (swap ≫ m : Hom R 2 1) = m := by
  have hw : (((idn 1 ⊠ w) ⊠ idn 2) ≫ ((idn 1 ⊠ swap) ⊠ idn 2) : Hom R 4 5)
      = (idn 1 ⊠ w) ⊠ idn 2 := by
    rw [whiskerRight_comp, whiskerLeft_comp, w_swap]
  have hc : ((idn 2 ⊠ swap) ≫ ((idn 1 ⊠ w) ⊠ idn 2) : Hom R 4 5)
      = ((idn 1 ⊠ w) ⊠ idn 2) ≫ (idn 3 ⊠ swap) := by
    rw [right_left, left_right]
  rw [m_def, state_left_assoc, reassoc_of% hc, tail_swap, reassoc_of% hw]

/-- The swap is natural in two boxes on one wire each. -/
@[reassoc] theorem swap_nat (a b : Hom R 1 1) : (a ⊠ b) ≫ swap = swap ≫ (b ⊠ a) := by
  obtain ⟨a, rfl⟩ := mk_surjective a
  obtain ⟨b, rfl⟩ := mk_surjective b
  simpa only [zw_mk] using sound (Diagram.swap_nat a b)

/-- The pairwise merge of one wire is `m`. -/
theorem merge_one : (merge 1 : Hom R 2 1) = m := by
  simpa only [zw_mk] using sound (Diagram.merge_one (R := R))

/-- The sum of two controlled states on one wire is commutative. -/
theorem plus_comm_one (a b : Hom R 1 1) : plus a b = plus b a := by
  unfold plus
  rw [merge_one]
  conv_lhs => rw [← w_swap_assoc, ← swap_nat_assoc, m_swap]

/-- Two nested caps: the cap of two wires. -/
def cap2 : Hom R 4 0 := ((idn 1 ⊠ cap) ⊠ idn 1) ≫ cap

/-- `m` is `w` with its input bent up, on the two nested caps. -/
theorem m_eq : (m : Hom R 2 1) = ((cup ≫ (idn 1 ⊠ w)) ⊠ idn 2) ≫ (idn 1 ⊠ cap2) := by
  rw [cap2, m_def, whiskerRight_comp_assoc, id2, tensor_assoc (idn 1) (idn 1) cap,
    tensor_assoc (idn 1), whiskerLeft_comp]

/-- `w` bent up then down again is `w`. -/
theorem w_bend : ((idn 1 ⊠ (cup ≫ (idn 1 ⊠ w))) ≫ (cap ⊠ idn 2) : Hom R 1 2) = w := by
  rw [← whiskerLeft_comp_assoc, tensor_assoc' (idn 1) (idn 1) w, ← id2, effect_slide_left cap w,
    adj_assoc]

/-- `m` is the transpose of `w`. -/
theorem m_cap : ((idn 1 ⊠ m) ≫ cap : Hom R 3 0) = (w ⊠ idn 2) ≫ cap2 := by
  rw [m_eq, ← whiskerLeft_comp_assoc, tensor_assoc' (idn 1) (idn 1) cap2, ← id2,
    effect_right, ← effect_left cap cap2, tensor_assoc' (idn 1) _ (idn 2), id4,
    tensor_assoc' cap (idn 2) (idn 2), whiskerRight_comp_assoc, w_bend]

/-- Bending the output of a diagram down then up again gives it back. -/
theorem unbend (f : Hom R i 1) :
    tensor cup (idn i) (Nat.zero_add i).symm rfl
      ≫ tensor (idn 1) ((idn 1 ⊠ f) ≫ cap) (by omega) rfl = f := by
  have e1 : tensor (idn 1) ((idn 1 ⊠ f) ≫ cap) (by omega : 2 + i = 1 + (1 + i)) (rfl : 1 = 1 + 0)
      = tensor (idn 2) f rfl (rfl : 2 + 1 = 2 + 1) ≫ (idn 1 ⊠ cap) := by
    rw [id2, tensor_assoc (idn 1) (idn 1) f, tensor_comp, Category.id_comp]
  have e2 : tensor cup f (Nat.zero_add i).symm (rfl : 2 + 1 = 2 + 1) = f ≫ (cup ⊠ idn 1) := by
    conv_rhs => arg 1; rw [← unit_tensor f (Nat.zero_add i).symm (Nat.zero_add 1).symm]
    rw [tensor_comp, Category.id_comp, Category.comp_id]
  rw [e1, tensor_comp_assoc, Category.comp_id, Category.id_comp, e2, Category.assoc, adjR,
    Category.comp_id]

/-- Two diagrams with one output are equal when they are once a cap is put on
their output. -/
theorem cap_cancel {f g : Hom R i 1} (h : (idn 1 ⊠ f) ≫ cap = (idn 1 ⊠ g) ≫ cap) : f = g := by
  rw [← unbend f, ← unbend g, h]

/-- A cup under two nested caps is a cap. -/
theorem cup_cap2 : ((idn 2 ⊠ cup) ≫ cap2 : Hom R 2 0) = cap := by
  rw [cap2, id2, tensor_assoc (idn 1) (idn 1) cup, tensor_assoc (idn 1) cap (idn 1),
    whiskerLeft_comp_assoc, adj, ← id2, Category.id_comp]

/-- The unit of `m` is the transpose of the counit of `w`. -/
theorem unitW_cap : ((idn 1 ⊠ unitW) ≫ cap : Hom R 1 0) = discardW := by
  rw [unitW_def, ← whiskerLeft_comp_assoc, m_cap, exchange_assoc w cup, tensor_unit, cup_cap2,
    discardW_def]

/-- The left unit law of `m`. -/
theorem unit_m : ((unitW ⊠ idn 1) ≫ m : Hom R 1 1) = idn 1 := by
  apply cap_cancel
  rw [← whiskerLeft_comp_assoc, m_cap, exchange_assoc w, cap2, id2,
    tensor_assoc (idn 1) (idn 1) (unitW ⊠ idn 1), tensor_assoc' (idn 1) unitW (idn 1),
    tensor_assoc (idn 1) cap (idn 1), whiskerLeft_comp_assoc, whiskerRight_comp, unitW_cap,
    tensor_assoc' (idn 1) discardW (idn 1), whiskerRight_comp_assoc, unCoWR]

/-- A state on one wire slides through a swap. -/
@[reassoc] theorem state_swap (s : Hom R 0 1) : (s ⊠ idn 1) ≫ swap = idn 1 ⊠ s := by
  have h := swap_natural s
  rwa [swaps_one, swaps_zero, Category.id_comp] at h

/-- An effect on one wire slides through a swap. -/
@[reassoc] theorem swap_effect (e : Hom R 1 0) : swap ≫ (e ⊠ idn 1) = idn 1 ⊠ e := by
  have h := swap_natural e
  rw [swaps_one, swaps_zero, Category.comp_id] at h
  rw [h, ← Category.assoc, swapSwap, Category.id_comp]

/-- The right unit law of `m`. -/
theorem m_unit : ((idn 1 ⊠ unitW) ≫ m : Hom R 1 1) = idn 1 := by
  rw [← state_swap, Category.assoc, m_swap, unit_m]

/-- `w` is coassociative. -/
theorem w_coassoc : ((w : Hom R 1 2) ≫ (w ⊠ idn 1)) = w ≫ (idn 1 ⊠ w) := by
  have hL : (((idn 1 ⊠ swap) ⊠ idn 1) ≫ ((idn 1 ⊠ discardW) ⊠ idn 2) : Hom R 4 3)
      = idn 2 ⊠ (discardW ⊠ idn 1) := by
    rw [id2, tensor_assoc' (idn 1 ⊠ discardW) (idn 1) (idn 1), tensor_assoc (idn 1) discardW (idn 1),
      whiskerRight_comp, whiskerLeft_comp, swap_effect, tensor_assoc' (idn 1) (idn 1) discardW,
      tensor_assoc (idn 1 ⊠ idn 1) discardW (idn 1)]
  have h := congrArg (· ≫ ((idn 1 ⊠ discardW) ⊠ idn 2)) (natWW (R := R))
  simp only [Category.assoc] at h
  rw [hL, tensor_comp, tensor_comp, Category.comp_id, unCoWL, unCoWR] at h
  exact h

/-- Three nested caps: the cap of three wires. -/
def cap3 : Hom R 6 0 := ((idn 1 ⊠ cap2) ⊠ idn 1) ≫ cap

/-- Three nested caps, the innermost first. -/
theorem cap3_eq : (cap3 : Hom R 6 0) = ((idn 2 ⊠ cap) ⊠ idn 2) ≫ cap2 := by
  conv_lhs => rw [cap3, cap2, ← whiskerLeft_comp, ← whiskerRight_comp_assoc,
    tensor_assoc' (idn 1) (idn 1 ⊠ cap) (idn 1), tensor_assoc' (idn 1) (idn 1) cap, ← id2,
    tensor_assoc (idn 2 ⊠ cap) (idn 1) (idn 1), ← id2]
  rw [cap2]

/-- A product on the second input of `m`, transposed. -/
theorem m_cap_left :
    ((idn 2 ⊠ (m ⊠ idn 1)) ≫ cap2 : Hom R 5 0) = ((idn 1 ⊠ w) ⊠ idn 3) ≫ cap3 := by
  rw [cap2, id2, tensor_assoc (idn 1) (idn 1) (m ⊠ idn 1), tensor_assoc' (idn 1) m (idn 1),
    tensor_assoc (idn 1) cap (idn 1), whiskerLeft_comp_assoc, whiskerRight_comp, m_cap,
    ← whiskerRight_comp, ← whiskerLeft_comp_assoc, tensor_assoc' (idn 1) cap2 (idn 1),
    tensor_assoc w (idn 2) (idn 1), ← id3', tensor_assoc' (idn 1) w (idn 3), cap3]

/-- A product on the first input of `m`, transposed. -/
theorem m_cap_right :
    ((idn 2 ⊠ (idn 1 ⊠ m)) ≫ cap2 : Hom R 5 0) = ((w ⊠ idn 1) ⊠ idn 3) ≫ cap3 := by
  have h : (((idn 1 ⊠ cap) ⊠ idn 2) ≫ (w ⊠ idn 2) : Hom R 5 4)
      = ((w ⊠ idn 1) ⊠ idn 3) ≫ ((idn 2 ⊠ cap) ⊠ idn 2) := by
    rw [whiskerRight_comp, ← effect_slide_right cap w, ← whiskerRight_comp,
      tensor_assoc w (idn 2) (idn 2), ← id4, tensor_assoc w (idn 1) (idn 3), ← id4']
  rw [cap3_eq, ← reassoc_of% h]
  conv_lhs => rw [cap2, tensor_assoc' (idn 2) (idn 1) m, ← id3', right_left_assoc (idn 1 ⊠ cap) m,
    ← left_right_assoc (idn 1 ⊠ cap) m, m_cap]

/-- `m` is associative. -/
theorem m_assoc : ((m ⊠ idn 1) ≫ m : Hom R 3 1) = (idn 1 ⊠ m) ≫ m := by
  apply cap_cancel
  conv_lhs => rw [← whiskerLeft_comp_assoc, m_cap, exchange_assoc w, m_cap_left,
    whiskerRight_comp_assoc]
  conv_rhs => rw [← whiskerLeft_comp_assoc, m_cap, exchange_assoc w, m_cap_right,
    whiskerRight_comp_assoc]
  rw [w_coassoc]

/-- `c` is cocommutative. -/
@[reassoc] theorem c_swap : (c : Hom R 1 2) ≫ swap = c := by
  simpa only [zw_mk] using sound (Diagram.c_swap (R := R))

/-- The left counit law of `c`. -/
@[reassoc] theorem unCoZL : ((c : Hom R 1 2) ≫ (discardZ ⊠ idn 1)) = idn 1 := by
  rw [← c_swap, Category.assoc, swap_effect, unCoZR]

/-- A label is a comodule homomorphism for `c` on the second leg too. -/
@[reassoc] theorem phR' (r : R) : (c ≫ (idn 1 ⊠ label r) : Hom R 1 2) = label r ≫ c := by
  conv_lhs => rw [← c_swap, Category.assoc, ← swap_nat, phR_assoc, c_swap]

/-- A swap of the middle two of four wires, then an effect on the second, is
the effect on the third. -/
theorem swap_mid_effect (e : Hom R 1 0) :
    (((idn 1 ⊠ swap) ⊠ idn 1) ≫ ((idn 1 ⊠ e) ⊠ idn 2) : Hom R 4 3) = idn 2 ⊠ (e ⊠ idn 1) := by
  rw [id2, tensor_assoc' (idn 1 ⊠ e) (idn 1) (idn 1), tensor_assoc (idn 1) e (idn 1),
    whiskerRight_comp, whiskerLeft_comp, swap_effect, tensor_assoc' (idn 1) (idn 1) e,
    tensor_assoc (idn 1 ⊠ idn 1) e (idn 1)]

/-- `c` is coassociative. -/
@[reassoc] theorem c_coassoc : ((c : Hom R 1 2) ≫ (c ⊠ idn 1)) = c ≫ (idn 1 ⊠ c) := by
  have h := congrArg (· ≫ ((idn 1 ⊠ discardZ) ⊠ idn 2)) (natZZ (R := R))
  simp only [Category.assoc] at h
  rw [swap_mid_effect, tensor_comp, tensor_comp, Category.comp_id, unCoZL, unCoZR] at h
  exact h

/-- The cup copied on its second leg is the white node. -/
theorem cup_c : (cup ≫ (idn 1 ⊠ c) : Hom R 0 3) = z3 := by
  rw [c_def, ← whiskerLeft_comp, tensor_assoc' (idn 1) (idn 1) z3, ← id2,
    tensor_assoc' (idn 1) cap (idn 2), state_right_assoc z3 cup, unit_tensor, id3,
    tensor_assoc' cup (idn 1) (idn 2), whiskerRight_comp, adjR, ← id3, Category.comp_id]

/-- The cup copied on its first leg is the white node. -/
theorem cup_c' : (cup ≫ (c ⊠ idn 1) : Hom R 0 3) = z3 := by
  have h : (cup ≫ (c ⊠ idn 1) ≫ swaps 2 : Hom R 0 3) = z3 := by
    rw [swap_natural, swaps_one, comCo_assoc, cup_c]
  calc (cup ≫ (c ⊠ idn 1) : Hom R 0 3)
      = (cup ≫ (c ⊠ idn 1) ≫ swaps 2) ≫ (swap ⊠ idn 1) ≫ (idn 1 ⊠ swap) := by
        simp only [Category.assoc]
        rw [swaps_two_inv, Category.comp_id]
    _ = z3 := by rw [h, symZL_assoc, symZR]

/-- The three copies of `c` are symmetric in the last two. -/
theorem c3_swap : ((c : Hom R 1 2) ≫ (c ⊠ idn 1) ≫ (idn 1 ⊠ swap)) = c ≫ (c ⊠ idn 1) := by
  rw [c_coassoc_assoc, whiskerLeft_comp, c_swap, ← c_coassoc]

/-- The white node on four wires, from the cup. -/
theorem cup_cc : (cup ≫ (c ⊠ c) : Hom R 0 4) = cup ≫ ((c ≫ (c ⊠ idn 1)) ⊠ idn 1) := by
  rw [← right_left c c, ← Category.assoc, cup_c, ← cup_c', Category.assoc, id2,
    tensor_assoc' c (idn 1) (idn 1), whiskerRight_comp]

/-- The white node on four wires is symmetric in its middle two. -/
@[reassoc] theorem cup_cc_swap :
    (cup ≫ (c ⊠ c) ≫ ((idn 1 ⊠ swap) ⊠ idn 1) : Hom R 0 4) = cup ≫ (c ⊠ c) := by
  rw [← Category.assoc, cup_cc, Category.assoc, whiskerRight_comp, Category.assoc, c3_swap]

/-- The cup with the counit of `w` on its second leg is the unit of `m`. -/
@[reassoc] theorem cup_discardW : (cup ≫ (idn 1 ⊠ discardW) : Hom R 0 1) = unitW := by
  rw [← unitW_cap, ← whiskerLeft_comp, tensor_assoc' (idn 1) (idn 1) unitW, ← id2,
    state_right_assoc unitW cup, unit_tensor, adjR, Category.comp_id]

/-- The cup with the counit of `w` on both legs is the empty diagram. -/
theorem cup_discardW2 : (cup ≫ (discardW ⊠ discardW) : Hom R 0 0) = idn 0 := by
  rw [← right_left discardW discardW, tensor_unit, cup_discardW_assoc, ← natMEtaEpsW]

/-- `c` copies the unit of `m`. -/
@[reassoc] theorem unitW_c : ((unitW : Hom R 0 1) ≫ c) = unitW ⊠ unitW := by
  conv_lhs => rw [unitW_def, Category.assoc, ← natMC, cup_cc_swap_assoc, tensor_comp, loop,
    ← tensor_comp discardW discardW unitW unitW rfl rfl rfl, ← Category.assoc, cup_discardW2,
    Category.id_comp]

/-- The counit of `c` on the unit of `m` is the empty diagram. -/
theorem unitW_discardZ : ((unitW : Hom R 0 1) ≫ discardZ) = idn 0 := by
  have h1 : ((unitW ⊠ unitW) ≫ (idn 1 ⊠ discardZ) : Hom R 0 1) = unitW := by
    rw [← unitW_c, Category.assoc, unCoZR, Category.comp_id]
  rw [tensor_comp, Category.comp_id] at h1
  have h2 := congrArg (· ≫ (discardW ⊠ idn 0)) h1
  beta_reduce at h2
  rw [tensor_comp, Category.comp_id, tensor_unit, ← natMEtaEpsW, unit_tensor] at h2
  exact h2

/-- The transpose of a symmetric state on two wires is symmetric. -/
theorem transpose_symm (s : Hom R 0 2) (hs : s ≫ swap = s) :
    (swap ≫ (idn 2 ⊠ s) ≫ cap2 : Hom R 2 0) = (idn 2 ⊠ s) ≫ cap2 := by
  have h : (swap ≫ (idn 2 ⊠ s) : Hom R 2 4) = (idn 2 ⊠ s) ≫ (swap ⊠ idn 2) := by
    conv_lhs => arg 1; rw [← tensor_unit swap]
    rw [left_right, ← right_left]
  have h' : ((idn 2 ⊠ swap) ≫ cap2 : Hom R 4 0) = (swap ⊠ idn 2) ≫ cap2 := caps_swap
  rw [reassoc_of% h, ← h', whiskerLeft_comp_assoc, hs]

/-- The negation is its own transpose. -/
theorem not_cap : ((not ⊠ idn 1) ≫ cap : Hom R 2 0) = (idn 1 ⊠ not) ≫ cap := by
  have e1 : ((idn 1 ⊠ not) ≫ cap : Hom R 2 0) = (idn 2 ⊠ w2) ≫ cap2 := by
    rw [not_def, ← whiskerLeft_comp_assoc, tensor_assoc' (idn 1) (idn 1) w2, ← id2,
      tensor_assoc' (idn 1) cap (idn 1), cap2]
  conv_lhs => rw [← com, swap_nat_assoc]
  rw [e1, transpose_symm w2 sym2]

/-- Two negations under a cap cancel. -/
theorem not_not_cap : ((not ⊠ not) ≫ cap : Hom R 2 0) = cap := by
  rw [← left_right not not, Category.assoc, ← not_cap, whiskerRight_comp_assoc, inv, tensor_id,
    Category.id_comp]

/-- `c` copies the state `|1⟩`. -/
@[reassoc] theorem one_c : ((one : Hom R 0 1) ≫ c) = one ⊠ one := by
  rw [one_def, Category.assoc, ← natNC, unitW_c_assoc, tensor_comp]

/-- The counit of `c` on the state `|1⟩` is the empty diagram. -/
theorem one_discardZ : ((one : Hom R 0 1) ≫ discardZ) = idn 0 := by
  rw [discardZ_def, one_c_assoc, one_def, ← tensor_comp unitW unitW not not rfl rfl rfl,
    Category.assoc, not_not_cap, ← left_right unitW unitW, tensor_unit, Category.assoc, unitW_cap,
    ← natMEtaEpsW]

end Hom

/-- The multiplication `m` is commutative, in the calculus. -/
theorem Diagram.m_swap : (Diagram.swap ⨾ Diagram.m : Diagram R 2 1) ≈ Diagram.m :=
  Hom.exact Hom.m_swap

end DisCoLean.ZW
