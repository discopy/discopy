import DisCoLean.ZW.Rewriting

/-!
# A copy passes through `w`

`copyW`: a copy then `w` on its second leg is `w` then a copy of each leg, with
the first copies multiplied. It is the bialgebra rule `nat^m_c` with its two
inputs bent up and one output bent down, and it is what the sum of two
controlled states needs (`DisCoLean/ZW/Sum.lean`).

The proof bends the input up, so that both sides are states on four wires
(`cup_cancel3`). `w` bent up is `m` under two nested cups (`cup2_m`, from the
snake equation of two wires, `snake2`), a copy on each leg of the nested cups
moves to the other legs because the white node is symmetric
(`cup2_cc_slide`), and `nat^m_c` applies (`copyW_state`).
-/

namespace DisCoLean.ZW

universe u

open CategoryTheory

variable {R : Type u} [CommRing R]

namespace Hom

/-- Two nested cups: the cup of two wires. -/
def cup2 : Hom R 0 4 := cup ≫ ((idn 1 ⊠ cup) ⊠ idn 1)

/-- The snake equation of two wires. -/
theorem snake2 : ((idn 2 ⊠ cup2) ≫ (cap2 ⊠ idn 2) : Hom R 2 2) = idn 2 := by
  have hP : (idn 2 ⊠ ((idn 1 ⊠ cup) ⊠ idn 1) : Hom R 4 6) = (idn 3 ⊠ cup) ⊠ idn 1 := by
    rw [tensor_assoc' (idn 2) (idn 1 ⊠ cup) (idn 1), tensor_assoc' (idn 2) (idn 1) cup, ← id3']
  have hQ : (((idn 1 ⊠ cap) ⊠ idn 1) ⊠ idn 2 : Hom R 6 4) = ((idn 1 ⊠ cap) ⊠ idn 2) ⊠ idn 1 := by
    rw [id2, tensor_assoc' ((idn 1 ⊠ cap) ⊠ idn 1) (idn 1) (idn 1),
      tensor_assoc (idn 1 ⊠ cap) (idn 1) (idn 1)]
  have hS : ((idn 3 ⊠ cup) ≫ ((idn 1 ⊠ cap) ⊠ idn 2) : Hom R 3 3)
      = (idn 1 ⊠ cap) ≫ (idn 1 ⊠ cup) := (state_right cup (idn 1 ⊠ cap)).symm
  have hA : ((idn 2 ⊠ cup) ≫ ((idn 1 ⊠ cap) ⊠ idn 1) : Hom R 2 2) = idn 2 := by
    rw [id2, tensor_assoc (idn 1) (idn 1) cup, tensor_assoc (idn 1) cap (idn 1), whiskerLeft_comp,
      adj]
  unfold cup2 cap2
  rw [← whiskerLeft_comp, ← whiskerRight_comp, hP, hQ]
  simp only [Category.assoc]
  rw [whiskerRight_comp_assoc, hS, ← whiskerRight_comp, Category.assoc, reassoc_of% hA, id2,
    tensor_assoc' cap (idn 1) (idn 1), whiskerRight_comp, adj]

/-- `w` with its input bent up is `m` with its inputs bent up. -/
theorem cup2_m : (cup2 ≫ (m ⊠ idn 2) : Hom R 0 3) = cup ≫ (idn 1 ⊠ w) := by
  have e : (cup2 ≫ ((cup ≫ (idn 1 ⊠ w)) ⊠ idn 4) : Hom R 0 7)
      = (cup ≫ (idn 1 ⊠ w)) ≫ (idn 3 ⊠ cup2) := by
    rw [state_right cup2 (cup ≫ (idn 1 ⊠ w)), unit_tensor]
  rw [m_eq, ← whiskerRight_comp, tensor_assoc (cup ≫ (idn 1 ⊠ w)) (idn 2) (idn 2), ← id4,
    reassoc_of% e, tensor_assoc (idn 1) cap2 (idn 2), id3, tensor_assoc (idn 1) (idn 2) cup2,
    whiskerLeft_comp, snake2, ← id3, Category.comp_id]

/-- A state on three wires slides past a wire, up to its last leg. -/
theorem state_slide (s : Hom R 0 3) :
    ((idn 1 ⊠ s) ≫ (((swap ⊠ idn 1) ≫ (idn 1 ⊠ swap)) ⊠ idn 1) : Hom R 1 4)
      = (s ⊠ idn 1) ≫ (idn 2 ⊠ swap) := by
  have h := swap_natural s
  rw [swaps_zero, Category.id_comp] at h
  rw [← h, Category.assoc, swaps_succ 2, Category.assoc, whiskerRight_comp, swaps_two_inv,
    tensor_id, Category.comp_id]

/-- Two nested cups with a copy on each of their last legs. -/
theorem cup2_cc_right :
    (cup2 ≫ (idn 2 ⊠ (c ⊠ c)) : Hom R 0 6) = z3 ≫ ((idn 1 ⊠ z3) ⊠ idn 2) := by
  have e1 : (idn 2 ⊠ (c ⊠ c) : Hom R 4 6) = (idn 3 ⊠ c) ≫ ((idn 2 ⊠ c) ⊠ idn 2) := by
    rw [← right_left c c, ← whiskerLeft_comp, tensor_assoc' (idn 2) (idn 1) c, ← id3',
      tensor_assoc' (idn 2) c (idn 2)]
  have e2 : (((idn 1 ⊠ cup) ⊠ idn 1) ≫ (idn 3 ⊠ c) : Hom R 2 5)
      = (idn 1 ⊠ c) ≫ ((idn 1 ⊠ cup) ⊠ idn 2) := (exchange (idn 1 ⊠ cup) c).symm
  have e3 : ((idn 1 ⊠ cup) ≫ (idn 2 ⊠ c) : Hom R 1 4) = idn 1 ⊠ z3 := by
    rw [id2, tensor_assoc (idn 1) (idn 1) c, whiskerLeft_comp, cup_c]
  unfold cup2
  rw [e1, Category.assoc, reassoc_of% e2, ← Category.assoc, cup_c, whiskerRight_comp, e3]

/-- Two nested cups with a copy on each of their first legs. -/
theorem cup2_cc_left :
    (cup2 ≫ ((c ⊠ c) ⊠ idn 2) : Hom R 0 6) = z3 ≫ (idn 2 ⊠ (z3 ⊠ idn 1)) := by
  have e1 : ((c ⊠ c) ⊠ idn 2 : Hom R 4 6) = (c ⊠ idn 3) ≫ (idn 2 ⊠ (c ⊠ idn 2)) := by
    rw [← left_right c c, ← whiskerRight_comp, tensor_assoc c (idn 1) (idn 2), ← id3,
      tensor_assoc (idn 2) c (idn 2)]
  have e2 : (((idn 1 ⊠ cup) ⊠ idn 1) ≫ (c ⊠ idn 3) : Hom R 2 5)
      = (c ⊠ idn 1) ≫ (idn 2 ⊠ (cup ⊠ idn 1)) := by
    rw [tensor_assoc (idn 1) cup (idn 1)]
    exact exchange c (cup ⊠ idn 1)
  have e3 : ((cup ⊠ idn 1) ≫ (c ⊠ idn 2) : Hom R 1 4) = z3 ⊠ idn 1 := by
    rw [id2, tensor_assoc' c (idn 1) (idn 1), whiskerRight_comp, cup_c']
  unfold cup2
  rw [e1, Category.assoc, reassoc_of% e2, ← Category.assoc, cup_c', whiskerLeft_comp, e3]

/-- Copies on the last legs of two nested cups are copies on their first legs:
the white node is symmetric in its legs. -/
theorem cup2_cc_slide :
    (cup2 ≫ (idn 2 ⊠ (c ⊠ c)) ≫ (idn 2 ⊠ ((idn 1 ⊠ swap) ⊠ idn 1)) : Hom R 0 6)
      = cup2 ≫ (((c ⊠ c) ≫ ((idn 1 ⊠ swap) ⊠ idn 1) ≫ (idn 2 ⊠ swap)) ⊠ idn 2) := by
  have hL : (((idn 1 ⊠ z3) ⊠ idn 2) ≫ (idn 2 ⊠ ((idn 1 ⊠ swap) ⊠ idn 1)) : Hom R 3 6)
      = idn 1 ⊠ (((z3 ⊠ idn 1) ≫ (idn 2 ⊠ swap)) ⊠ idn 1) := by
    rw [← whiskerRight_comp (z3 ⊠ idn 1) (idn 2 ⊠ swap), ← whiskerLeft_comp,
      tensor_assoc z3 (idn 1) (idn 1), ← id2, tensor_assoc' (idn 1) z3 (idn 2),
      tensor_assoc' (idn 1) (idn 2 ⊠ swap) (idn 1), tensor_assoc' (idn 1) (idn 2) swap, ← id3,
      tensor_assoc' (idn 2) (idn 1 ⊠ swap) (idn 1), tensor_assoc' (idn 2) (idn 1) swap, ← id3']
  have hB : (idn 1 ⊠ ((swap ⊠ idn 1) ≫ (idn 1 ⊠ swap)) : Hom R 4 4)
      = ((idn 1 ⊠ swap) ⊠ idn 1) ≫ (idn 2 ⊠ swap) := by
    rw [← whiskerLeft_comp, tensor_assoc' (idn 1) swap (idn 1), tensor_assoc' (idn 1) (idn 1) swap,
      ← id2]
  have hR : ((idn 2 ⊠ (z3 ⊠ idn 1))
        ≫ ((((idn 1 ⊠ swap) ⊠ idn 1) ≫ (idn 2 ⊠ swap)) ⊠ idn 2) : Hom R 3 6)
      = idn 1 ⊠ (((idn 1 ⊠ z3) ≫ (((swap ⊠ idn 1) ≫ (idn 1 ⊠ swap)) ⊠ idn 1)) ⊠ idn 1) := by
    rw [← whiskerRight_comp (idn 1 ⊠ z3) (((swap ⊠ idn 1) ≫ (idn 1 ⊠ swap)) ⊠ idn 1),
      ← whiskerLeft_comp, tensor_assoc (idn 1) z3 (idn 1),
      tensor_assoc' (idn 1) (idn 1) (z3 ⊠ idn 1), ← id2,
      tensor_assoc ((swap ⊠ idn 1) ≫ (idn 1 ⊠ swap)) (idn 1) (idn 1), ← id2,
      tensor_assoc' (idn 1) ((swap ⊠ idn 1) ≫ (idn 1 ⊠ swap)) (idn 2), hB]
  conv_lhs => rw [← Category.assoc, cup2_cc_right, Category.assoc, hL, ← state_slide]
  conv_rhs =>
    rw [← whiskerRight_comp (c ⊠ c) (((idn 1 ⊠ swap) ⊠ idn 1) ≫ (idn 2 ⊠ swap)), ← Category.assoc,
      cup2_cc_left, Category.assoc, hR]

/-- The left side of `copyW` with its input bent up: a white node with `w` on
its last leg. -/
theorem copyW_state :
    (cup ≫ (idn 1 ⊠ (w ≫ (c ⊠ c) ≫ ((idn 1 ⊠ swap) ⊠ idn 1) ≫ (m ⊠ idn 2))) : Hom R 0 4)
      = z3 ≫ (idn 2 ⊠ w) := by
  have hm : ((idn 2 ⊠ (m ⊠ idn 2)) ≫ (m ⊠ idn 3) : Hom R 6 4) = (m ⊠ m) ⊠ idn 2 := by
    rw [tensor_assoc' (idn 2) m (idn 2), id3, tensor_assoc' m (idn 1) (idn 2), whiskerRight_comp,
      right_left]
  have hX : (((c ⊠ c) ≫ ((idn 1 ⊠ swap) ⊠ idn 1) ≫ (idn 2 ⊠ swap)) ≫ (m ⊠ m) : Hom R 2 2)
      = m ≫ c := by
    simp only [Category.assoc]
    rw [tensor_comp, Category.id_comp, m_swap, natMC]
  rw [← whiskerLeft_comp w, ← Category.assoc, ← cup2_m, Category.assoc, ← exchange m,
    ← whiskerLeft_comp (c ⊠ c), ← whiskerLeft_comp ((idn 1 ⊠ swap) ⊠ idn 1)]
  simp only [Category.assoc]
  rw [reassoc_of% cup2_cc_slide, hm, whiskerRight_comp, hX, ← whiskerRight_comp,
    reassoc_of% cup2_m, exchange c w, ← Category.assoc, cup_c']

/-- Two diagrams from one wire to three are equal when they are once their
input is bent up. -/
theorem cup_cancel3 {f g : Hom R 1 3} (h : cup ≫ (idn 1 ⊠ f) = cup ≫ (idn 1 ⊠ g)) : f = g := by
  have key : ∀ f : Hom R 1 3, ((idn 1 ⊠ (cup ≫ (idn 1 ⊠ f))) ≫ (cap ⊠ idn 3) : Hom R 1 3) = f := by
    intro f
    rw [← whiskerLeft_comp_assoc, tensor_assoc' (idn 1) (idn 1) f, ← id2, effect_slide_left cap f,
      adj_assoc]
  rw [← key f, ← key g, h]

/-- A copy then `w` is `w` then a copy of each leg, the first copies multiplied:
`nat^m_c` with its two inputs bent up and one output bent down. -/
theorem copyW :
    (w ≫ (c ⊠ c) ≫ ((idn 1 ⊠ swap) ⊠ idn 1) ≫ (m ⊠ idn 2) : Hom R 1 3) = c ≫ (idn 1 ⊠ w) := by
  apply cup_cancel3
  rw [copyW_state, ← whiskerLeft_comp, ← Category.assoc, cup_c, tensor_assoc' (idn 1) (idn 1) w,
    ← id2]

end Hom

end DisCoLean.ZW
