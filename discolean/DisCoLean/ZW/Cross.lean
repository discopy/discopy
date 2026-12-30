import DisCoLean.ZW.Cap

/-!
# The crossing on a controlled state

The states in normal form are closed under the crossing at any position
(`closedUnder_cross`): on the first two wires of a controlled state it
exchanges the two middle branches and negates the last (`plus_cons_cons_cross`).
A wire
slides over a cap, a cup and `w` through crossings (`cross_cap`, `cup_cross`,
`cross_w`). A crossing between a copy of a leg of a `w` and its other leg is a
swap (`w_c_cross`): `unx` with a copy discarded. A crossing between the two
copies of a wire is a curl (`c_cross`), Proposition 5.17 of arXiv:1709.08086,
by `ant^n_x` and `unx`. `m` slides through a crossing (`natMX`), the transpose of
`nat^w_x`: the wire slides under the cup and `w` of `m` (`cup_w_cross`), then
over its two caps (`cross_cap2`).

A controlled state on two more wires is a fixed branching `fork2`, then the
merge of its four branches (`plus_cons_cons_eq`). The first output of `fork2`
is a copy of the second leg of a `w`, the second the `m` of a copy from each
leg. The crossing slides through `m` and splits in two: with the copy from the
first leg it is a swap (`w_w_c_cross`, from `unx`), and with the copy from the
second, which a fork of its own sibling made, it is a swap and a curl on the
control of the last branch (`c_fork_cross`). The curl is the label `-1`.
-/

namespace DisCoLean.ZW

universe u

open CategoryTheory

variable {R : Type u} [CommRing R]

namespace Hom

variable {i j k l p q i' j' N K I J : ℕ}

/-- A wire slides over a cap through a crossing on either side. -/
theorem cross_cap :
    ((cross ⊠ idn 1) ≫ (idn 1 ⊠ cap) : Hom R 3 1) = (idn 1 ⊠ cross) ≫ (cap ⊠ idn 1) := by
  rw [← natEpsX, ← Category.assoc, whiskerLeft_comp, rei2, tensor_id, Category.id_comp]

/-- A wire slides under a cup through a crossing on either side. -/
theorem cup_cross :
    ((idn 1 ⊠ cup) ≫ (cross ⊠ idn 1) : Hom R 1 3) = (cup ⊠ idn 1) ≫ (idn 1 ⊠ cross) := by
  rw [← natEtaX]
  simp only [Category.assoc]
  rw [whiskerRight_comp, rei2, tensor_id, Category.comp_id]

/-- `w` on the second wire slides through a crossing: the mirror image of
`nat^w_x`. -/
theorem cross_w :
    (cross ≫ (w ⊠ idn 1) : Hom R 2 3) = (idn 1 ⊠ w) ≫ (cross ⊠ idn 1) ≫ (idn 1 ⊠ cross) := by
  have h := congrArg (· ≫ (cross ⊠ idn 1) ≫ (idn 1 ⊠ cross)) (natWX (R := R))
  simp only [Category.assoc] at h
  rw [whiskerRight_comp_assoc, rei2, tensor_id, Category.id_comp, whiskerLeft_comp, rei2,
    tensor_id, Category.comp_id] at h
  rw [h, ← Category.assoc, rei2, Category.id_comp]

/-- The shape of `unx` with the last copy discarded. -/
theorem unx_discard (Q : Hom R 2 2) :
    ((c ⊠ c) ≫ ((idn 1 ⊠ Q) ⊠ idn 1) ≫ (idn 3 ⊠ discardZ) : Hom R 2 3)
      = (c ⊠ idn 1) ≫ (idn 1 ⊠ Q) := by
  rw [effect_slide_right discardZ (idn 1 ⊠ Q), ← Category.assoc, id3',
    tensor_assoc (idn 2) (idn 1) discardZ, tensor_comp, Category.comp_id, unCoZR]

/-- A crossing between a copy of a leg of a `w` and its other leg is a swap. -/
theorem w_c_cross :
    (w ≫ (c ⊠ idn 1) ≫ (idn 1 ⊠ cross) : Hom R 1 3) = w ≫ (c ⊠ idn 1) ≫ (idn 1 ⊠ swap) := by
  rw [← unx_discard cross, ← unx_discard swap]
  have h := congrArg (· ≫ (idn 3 ⊠ discardZ)) (unx (R := R))
  simpa only [Category.assoc] using h

/-- A copy with its second output negated is `w₂` with a leg copied, bent. -/
theorem c_not_comp (Q : Hom R 2 2) :
    (c ≫ (idn 1 ⊠ not) ≫ Q : Hom R 1 2)
      = (idn 1 ⊠ (one ≫ w ≫ (c ⊠ idn 1) ≫ (idn 1 ⊠ Q))) ≫ (cap ⊠ idn 2) := by
  have hz : (z3 ≫ (idn 2 ⊠ not) : Hom R 0 3) = one ≫ w ≫ (c ⊠ idn 1) := by
    rw [← cup_c', Category.assoc, left_right, ← Category.assoc one, one_w, ← cup_not,
      Category.assoc, right_left]
  have e : (z3 ≫ (idn 1 ⊠ ((idn 1 ⊠ not) ≫ Q)) : Hom R 0 3)
      = one ≫ w ≫ (c ⊠ idn 1) ≫ (idn 1 ⊠ Q) := by
    rw [← whiskerLeft_comp, tensor_assoc' (idn 1) (idn 1) not, tensor_id, ← Category.assoc, hz]
    simp only [Category.assoc]
  have e2 : (idn 2 ⊠ ((idn 1 ⊠ not) ≫ Q) : Hom R 4 4)
      = idn 1 ⊠ (idn 1 ⊠ ((idn 1 ⊠ not) ≫ Q)) := by
    rw [tensor_assoc' (idn 1) (idn 1) ((idn 1 ⊠ not) ≫ Q), tensor_id]
  conv_lhs =>
    rw [c_def, Category.assoc, ← effect_slide_left cap ((idn 1 ⊠ not) ≫ Q), ← Category.assoc, e2,
      whiskerLeft_comp, e]

/-- A crossing after a copy with its second output negated is a swap. -/
theorem c_not_cross :
    (c ≫ (idn 1 ⊠ not) ≫ cross : Hom R 1 2) = c ≫ (idn 1 ⊠ not) ≫ swap := by
  rw [c_not_comp cross, c_not_comp swap, w_c_cross]

/-- A crossing between the two copies of a wire is a curl, Proposition 5.17 of
arXiv:1709.08086. -/
@[reassoc] theorem c_cross : (c ≫ cross : Hom R 1 2) = curl ≫ c := by
  have h1 : (c : Hom R 1 2) = not ≫ c ≫ (not ⊠ not) := by
    rw [natNC, ← Category.assoc, inv, Category.id_comp]
  have h2 : ((not ⊠ not) ≫ cross : Hom R 2 2) = (idn 1 ⊠ not) ≫ cross ≫ (curl ⊠ not) := by
    rw [← antNX, ← Category.assoc, right_left]
  have h3 : ((idn 1 ⊠ not) ≫ (not ⊠ curl) : Hom R 2 2) = (not ⊠ not) ≫ (idn 1 ⊠ curl) := by
    rw [tensor_comp, tensor_comp, Category.id_comp, Category.comp_id]
  calc (c ≫ cross : Hom R 1 2)
      = not ≫ c ≫ (not ⊠ not) ≫ cross := by
        conv_lhs => rw [h1]
        simp only [Category.assoc]
    _ = not ≫ (c ≫ (idn 1 ⊠ not) ≫ cross) ≫ (curl ⊠ not) := by
        rw [h2]
        simp only [Category.assoc]
    _ = not ≫ (c ≫ (idn 1 ⊠ not) ≫ swap) ≫ (curl ⊠ not) := by rw [c_not_cross]
    _ = not ≫ c ≫ (not ⊠ not) ≫ (idn 1 ⊠ curl) ≫ swap := by
        simp only [Category.assoc]
        rw [← swap_nat not curl, ← Category.assoc (idn 1 ⊠ not), h3]
        simp only [Category.assoc]
    _ = c ≫ (idn 1 ⊠ curl) ≫ swap := by
        rw [natNC_assoc, ← Category.assoc, inv, Category.id_comp]
    _ = curl ≫ c := by rw [swap_nat, c_swap_assoc, ph]

/-- A wire slides under the cup with `w` on a leg, the state of `m`, through
crossings: `nat^η_x` then `nat^w_x`. -/
theorem cup_w_cross :
    ((idn 1 ⊠ (cup ≫ (idn 1 ⊠ w))) ≫ (cross ⊠ idn 2) : Hom R 1 4)
      = ((cup ≫ (idn 1 ⊠ w)) ⊠ idn 1) ≫ (idn 1 ⊠ ((idn 1 ⊠ cross) ≫ (cross ⊠ idn 1))) := by
  have hL : ((idn 1 ⊠ (cup ≫ (idn 1 ⊠ w))) ≫ (cross ⊠ idn 2) : Hom R 1 4)
      = (cup ⊠ idn 1) ≫ (idn 1 ⊠ cross) ≫ (idn 2 ⊠ w) := by
    rw [← whiskerLeft_comp, tensor_assoc' (idn 1) (idn 1) w, tensor_id, Category.assoc,
      right_left cross w, ← left_right cross w, ← Category.assoc, cup_cross, Category.assoc]
  have hw : ((idn 1 ⊠ cross) ≫ (idn 2 ⊠ w) : Hom R 3 4)
      = idn 1 ⊠ ((w ⊠ idn 1) ≫ (idn 1 ⊠ cross) ≫ (cross ⊠ idn 1)) := by
    rw [natWX, ← whiskerLeft_comp, tensor_assoc' (idn 1) (idn 1) w, tensor_id]
  rw [hL, hw, ← whiskerRight_comp, tensor_assoc (idn 1) w (idn 1), Category.assoc,
    whiskerLeft_comp]

/-- A wire slides over two nested caps through crossings. -/
theorem cross_cap2 :
    ((((idn 1 ⊠ cross) ≫ (cross ⊠ idn 1)) ⊠ idn 2) ≫ (idn 1 ⊠ cap2) : Hom R 5 1)
      = (idn 2 ⊠ ((cross ⊠ idn 1) ≫ (idn 1 ⊠ cross))) ≫ (cap2 ⊠ idn 1) := by
  have a1 : ((idn 1 ⊠ cross) ⊠ idn 2 : Hom R 5 5) = (idn 1 ⊠ (cross ⊠ idn 1)) ⊠ idn 1 := by
    rw [tensor_assoc (idn 1) (cross ⊠ idn 1) (idn 1), tensor_assoc cross (idn 1) (idn 1),
      tensor_id, tensor_assoc (idn 1) cross (idn 2)]
  have a2 : (idn 2 ⊠ (cap ⊠ idn 1) : Hom R 5 3) = (idn 1 ⊠ (idn 1 ⊠ cap)) ⊠ idn 1 := by
    rw [tensor_assoc' (idn 1) (idn 1) cap, tensor_id, tensor_assoc (idn 2) cap (idn 1)]
  have a3 : (idn 2 ⊠ (cross ⊠ idn 1) : Hom R 5 5) = (idn 1 ⊠ (idn 1 ⊠ cross)) ⊠ idn 1 := by
    rw [tensor_assoc' (idn 1) (idn 1) cross, tensor_id, tensor_assoc (idn 2) cross (idn 1)]
  have a4 : ((idn 1 ⊠ cap) ⊠ idn 2 : Hom R 5 3) = (idn 1 ⊠ (cap ⊠ idn 1)) ⊠ idn 1 := by
    rw [tensor_assoc (idn 1) (cap ⊠ idn 1) (idn 1), tensor_assoc cap (idn 1) (idn 1),
      tensor_id, tensor_assoc (idn 1) cap (idn 2)]
  have e3 : (((idn 1 ⊠ cross) ⊠ idn 2) ≫ (idn 2 ⊠ (cap ⊠ idn 1)) : Hom R 5 3)
      = (idn 2 ⊠ (cross ⊠ idn 1)) ≫ ((idn 1 ⊠ cap) ⊠ idn 2) := by
    rw [a1, a2, a3, a4, whiskerRight_comp, whiskerLeft_comp, whiskerRight_comp, whiskerLeft_comp,
      cross_cap]
  have e2 : (((cross ⊠ idn 1) ⊠ idn 2) ≫ (idn 1 ⊠ ((idn 1 ⊠ cap) ⊠ idn 1)) : Hom R 5 3)
      = (idn 2 ⊠ (cap ⊠ idn 1)) ≫ (cross ⊠ idn 1) := by
    rw [tensor_assoc cross (idn 1) (idn 2), tensor_id, tensor_assoc' (idn 1) (idn 1 ⊠ cap) (idn 1),
      tensor_assoc' (idn 1) (idn 1) cap, tensor_id, tensor_assoc (idn 2) cap (idn 1),
      left_right cross (cap ⊠ idn 1), ← right_left cross (cap ⊠ idn 1)]
  have e1 : ((idn 2 ⊠ (idn 1 ⊠ cross)) ≫ (((idn 1 ⊠ cap) ⊠ idn 1) ⊠ idn 1) : Hom R 5 3)
      = ((idn 1 ⊠ cap) ⊠ idn 2) ≫ (idn 1 ⊠ cross) := by
    rw [tensor_assoc' (idn 2) (idn 1) cross, tensor_id, tensor_assoc (idn 1 ⊠ cap) (idn 1) (idn 1),
      tensor_id, right_left (idn 1 ⊠ cap) cross, ← left_right (idn 1 ⊠ cap) cross]
  have hL : ((((idn 1 ⊠ cross) ≫ (cross ⊠ idn 1)) ⊠ idn 2) ≫ (idn 1 ⊠ cap2) : Hom R 5 1)
      = (idn 2 ⊠ (cross ⊠ idn 1)) ≫ ((idn 1 ⊠ cap) ⊠ idn 2) ≫ (idn 1 ⊠ cross) ≫ (cap ⊠ idn 1) := by
    rw [cap2, ← whiskerRight_comp, ← whiskerLeft_comp]
    simp only [Category.assoc]
    rw [reassoc_of% e2, cross_cap, reassoc_of% e3]
  have hR : ((idn 2 ⊠ ((cross ⊠ idn 1) ≫ (idn 1 ⊠ cross))) ≫ (cap2 ⊠ idn 1) : Hom R 5 1)
      = (idn 2 ⊠ (cross ⊠ idn 1)) ≫ ((idn 1 ⊠ cap) ⊠ idn 2) ≫ (idn 1 ⊠ cross) ≫ (cap ⊠ idn 1) := by
    rw [cap2, ← whiskerLeft_comp, ← whiskerRight_comp]
    simp only [Category.assoc]
    rw [reassoc_of% e1]
  rw [hL, hR]

/-- `m` slides through a crossing, `nat^m_x`: the transpose of `nat^w_x`. -/
theorem natMX :
    ((idn 1 ⊠ m) ≫ cross : Hom R 3 2) = (cross ⊠ idn 1) ≫ (idn 1 ⊠ cross) ≫ (m ⊠ idn 1) := by
  have e4 : (cross ⊠ idn 4 : Hom R 6 6) = (cross ⊠ idn 2) ⊠ idn 2 := by
    rw [tensor_assoc cross (idn 2) (idn 2), tensor_id]
  have e5 : (idn 2 ⊠ cap2 : Hom R 6 2) = idn 1 ⊠ (idn 1 ⊠ cap2) := by
    rw [tensor_assoc' (idn 1) (idn 1) cap2, tensor_id]
  have e6 : (tensor (cup ≫ (idn 1 ⊠ w)) (idn 3) (Nat.zero_add 3).symm rfl : Hom R 3 6)
      = ((cup ≫ (idn 1 ⊠ w)) ⊠ idn 2) ⊠ idn 1 := by
    rw [tensor_assoc (cup ≫ (idn 1 ⊠ w)) (idn 2) (idn 1), tensor_id]
  have g1 : ((idn 1 ⊠ m) ≫ cross : Hom R 3 2)
      = (((idn 1 ⊠ (cup ≫ (idn 1 ⊠ w))) ≫ (cross ⊠ idn 2)) ⊠ idn 2) ≫ (idn 2 ⊠ cap2) := by
    rw [m_eq, ← whiskerLeft_comp, Category.assoc, tensor_assoc' (idn 1) (idn 1) cap2, tensor_id,
      effect_right cap2 cross, ← left_right cross cap2, ← Category.assoc,
      tensor_assoc' (idn 1) (cup ≫ (idn 1 ⊠ w)) (idn 2), e4, whiskerRight_comp]
  have g3 : (((((cup ≫ (idn 1 ⊠ w)) ⊠ idn 1)
        ≫ (idn 1 ⊠ ((idn 1 ⊠ cross) ≫ (cross ⊠ idn 1)))) ⊠ idn 2) ≫ (idn 2 ⊠ cap2) : Hom R 3 2)
      = (((cup ≫ (idn 1 ⊠ w)) ⊠ idn 1) ⊠ idn 2)
        ≫ (idn 1 ⊠ ((((idn 1 ⊠ cross) ≫ (cross ⊠ idn 1)) ⊠ idn 2) ≫ (idn 1 ⊠ cap2))) := by
    rw [← whiskerRight_comp, Category.assoc,
      tensor_assoc (idn 1) ((idn 1 ⊠ cross) ≫ (cross ⊠ idn 1)) (idn 2), e5, whiskerLeft_comp]
  have g5 : ((((cup ≫ (idn 1 ⊠ w)) ⊠ idn 1) ⊠ idn 2)
        ≫ (idn 1 ⊠ ((idn 2 ⊠ ((cross ⊠ idn 1) ≫ (idn 1 ⊠ cross))) ≫ (cap2 ⊠ idn 1))) : Hom R 3 2)
      = ((cross ⊠ idn 1) ≫ (idn 1 ⊠ cross)) ≫ (m ⊠ idn 1) := by
    rw [tensor_assoc (cup ≫ (idn 1 ⊠ w)) (idn 1) (idn 2), tensor_id, ← whiskerLeft_comp,
      tensor_assoc' (idn 1) (idn 2) ((cross ⊠ idn 1) ≫ (idn 1 ⊠ cross)), tensor_id,
      ← state_left_assoc (cup ≫ (idn 1 ⊠ w)) ((cross ⊠ idn 1) ≫ (idn 1 ⊠ cross)), e6,
      tensor_assoc' (idn 1) cap2 (idn 1), whiskerRight_comp, ← m_eq]
  rw [g1, cup_w_cross, g3, cross_cap2, g5, Category.assoc]

/-- `m` on the first wire slides through a crossing: `natMX` with its two
crossings undone by `rei^x_2`. -/
theorem natMX' :
    ((m ⊠ idn 1) ≫ cross : Hom R 3 2) = (idn 1 ⊠ cross) ≫ (cross ⊠ idn 1) ≫ (idn 1 ⊠ m) := by
  have h := congrArg (fun t => (idn 1 ⊠ cross) ≫ (cross ⊠ idn 1) ≫ t ≫ cross) (natMX (R := R))
  beta_reduce at h
  simp only [Category.assoc] at h
  rw [rei2, Category.comp_id, whiskerRight_comp_assoc, rei2, tensor_id, Category.id_comp,
    whiskerLeft_comp_assoc, rei2, tensor_id, Category.id_comp] at h
  exact h.symm

/-- The curl is a comodule homomorphism for `c` on the second leg too. -/
@[reassoc] theorem ph' : (c ≫ (idn 1 ⊠ curl) : Hom R 1 2) = curl ≫ c := by
  rw [← rngNeg, phR']

/-- The branching of a controlled state, its copy the last output. -/
theorem fork_eq : (fork : Hom R 1 3) = w ≫ (idn 1 ⊠ c) ≫ swaps 2 := by
  unfold fork
  rw [swaps_two, whiskerLeft_comp_assoc, c_swap]

/-- The legs of a `w` on a leg of a `w`, with copies: the copy of the inner
second leg and that of the outer second leg are those of the legs of one `w`,
by coassociativity. -/
theorem w_w_c_mid (Q : Hom R 2 2) :
    (w ≫ ((w ≫ (idn 1 ⊠ c)) ⊠ c) ≫ ((idn 2 ⊠ Q) ⊠ idn 1) : Hom R 1 5)
      = w ≫ (idn 1 ⊠ (w ≫ (c ⊠ c) ≫ ((idn 1 ⊠ Q) ⊠ idn 1))) := by
  have e1 : ((w ≫ (idn 1 ⊠ c)) ⊠ c : Hom R 2 5) = (w ⊠ idn 1) ≫ (idn 1 ⊠ (c ⊠ c)) := by
    rw [tensor_assoc' (idn 1) c c, tensor_comp, Category.id_comp]
  have e2 : ((idn 2 ⊠ Q) ⊠ idn 1 : Hom R 5 5) = idn 1 ⊠ ((idn 1 ⊠ Q) ⊠ idn 1) := by
    rw [tensor_assoc' (idn 1) (idn 1 ⊠ Q) (idn 1), tensor_assoc' (idn 1) (idn 1) Q, tensor_id]
  rw [e1, e2]
  simp only [Category.assoc]
  rw [reassoc_of% (w_coassoc (R := R))]
  simp only [whiskerLeft_comp]

/-- A crossing between a copy of a leg of a `w` on the first leg of a `w` and a
copy of the second leg is a swap: `unx` on the outer legs. -/
theorem w_w_c_cross :
    (w ≫ ((w ≫ (idn 1 ⊠ c)) ⊠ c) ≫ ((idn 2 ⊠ cross) ⊠ idn 1) : Hom R 1 5)
      = w ≫ ((w ≫ (idn 1 ⊠ c)) ⊠ c) ≫ ((idn 2 ⊠ swap) ⊠ idn 1) := by
  rw [w_w_c_mid cross, w_w_c_mid swap, unx]

/-- A crossing between the first two of three copies of a wire is a curl on the
third. -/
theorem c3_cross :
    (c ≫ (c ⊠ idn 1) ≫ (cross ⊠ idn 1) : Hom R 1 3) = c ≫ (c ⊠ idn 1) ≫ (idn 2 ⊠ curl) := by
  rw [whiskerRight_comp, c_cross, ← whiskerRight_comp, ph_assoc, left_right c curl,
    ← right_left c curl, ph'_assoc]

/-- A copy of the first leg of a `w` beside three copies of its second leg: a
crossing between the first two of the three is a curl on the third. -/
theorem w_c_c3_cross :
    (w ≫ (c ⊠ (c ≫ (c ⊠ idn 1))) ≫ ((idn 1 ⊠ (idn 1 ⊠ cross)) ⊠ idn 1) : Hom R 1 5)
      = w ≫ (c ⊠ (c ≫ (c ⊠ idn 1))) ≫ (idn 4 ⊠ curl) := by
  have e1 : ((idn 1 ⊠ (idn 1 ⊠ cross)) ⊠ idn 1 : Hom R 5 5) = idn 2 ⊠ (cross ⊠ idn 1) := by
    rw [tensor_assoc' (idn 1) (idn 1) cross, tensor_id, tensor_assoc (idn 2) cross (idn 1)]
  have e2 : (idn 4 ⊠ curl : Hom R 5 5) = idn 2 ⊠ (idn 2 ⊠ curl) := by
    rw [tensor_assoc' (idn 2) (idn 2) curl, tensor_id]
  rw [e1, e2, tensor_comp, tensor_comp, Category.assoc, Category.assoc, c3_cross]

/-- The same copies, a morphism between the second copy of the first leg and
the first copy of the second: the shape of `unx`, then a copy. -/
theorem w_c_c3_mid (Q : Hom R 2 2) :
    (w ≫ (c ⊠ (c ≫ (c ⊠ idn 1))) ≫ ((idn 1 ⊠ (Q ⊠ idn 1)) ⊠ idn 1) : Hom R 1 5)
      = (w ≫ (c ⊠ c) ≫ ((idn 1 ⊠ Q) ⊠ idn 1)) ≫ (idn 3 ⊠ c) := by
  have e1 : (c ⊠ (c ≫ (c ⊠ idn 1)) : Hom R 2 5) = (c ⊠ c) ≫ (idn 3 ⊠ c) := by
    rw [c_coassoc, id3', tensor_assoc (idn 2) (idn 1) c, tensor_comp, Category.comp_id]
  have e2 : ((idn 1 ⊠ (Q ⊠ idn 1)) ⊠ idn 1 : Hom R 5 5) = (idn 1 ⊠ Q) ⊠ idn 2 := by
    rw [tensor_assoc' (idn 1) Q (idn 1), tensor_assoc (idn 1 ⊠ Q) (idn 1) (idn 1), tensor_id]
  have e3 : ((idn 3 ⊠ c) ≫ ((idn 1 ⊠ Q) ⊠ idn 2) : Hom R 4 5)
      = ((idn 1 ⊠ Q) ⊠ idn 1) ≫ (idn 3 ⊠ c) := by
    rw [right_left (idn 1 ⊠ Q) c, ← left_right (idn 1 ⊠ Q) c]
  rw [e1, e2]
  simp only [Category.assoc]
  rw [e3]

/-- The same copies: a crossing between a copy of the first leg and a copy of
the second is a swap, by `unx`. -/
theorem w_c_c3_unx :
    (w ≫ (c ⊠ (c ≫ (c ⊠ idn 1))) ≫ ((idn 1 ⊠ (cross ⊠ idn 1)) ⊠ idn 1) : Hom R 1 5)
      = w ≫ (c ⊠ (c ≫ (c ⊠ idn 1))) ≫ ((idn 1 ⊠ (swap ⊠ idn 1)) ⊠ idn 1) := by
  rw [w_c_c3_mid cross, w_c_c3_mid swap, unx]

/-- The copy of a wire crosses a copy of a leg of the `w` on its other copy:
with the copy written as `m` of copies of the two legs (`copyW`), the crossing
is a swap against the other leg and a curl against the same one. -/
theorem w_c_c3_m_cross :
    (w ≫ (c ⊠ (c ≫ (c ⊠ idn 1))) ≫ ((idn 1 ⊠ ((m ⊠ idn 1) ≫ cross)) ⊠ idn 1) : Hom R 1 4)
      = w ≫ (c ⊠ (c ≫ (c ⊠ idn 1))) ≫ ((idn 1 ⊠ ((swap ⊠ idn 1) ≫ (idn 1 ⊠ m))) ⊠ idn 1)
        ≫ (idn 3 ⊠ curl) := by
  rw [natMX']
  simp only [← whiskerLeft_comp, ← whiskerRight_comp, Category.assoc]
  rw [reassoc_of% (w_c_c3_cross (R := R)), exchange_assoc (idn 1 ⊠ (cross ⊠ idn 1)) curl,
    exchange (idn 1 ⊠ (idn 1 ⊠ m)) curl, reassoc_of% (w_c_c3_unx (R := R))]

/-- The same copies: `m` then a swap, in place of a swap then `m`, since the
two copies of the second leg are exchangeable. -/
theorem w_c_c3_m_swap :
    (w ≫ (c ⊠ (c ≫ (c ⊠ idn 1))) ≫ ((idn 1 ⊠ ((swap ⊠ idn 1) ≫ (idn 1 ⊠ m))) ⊠ idn 1) : Hom R 1 4)
      = w ≫ (c ⊠ (c ≫ (c ⊠ idn 1))) ≫ ((idn 1 ⊠ ((m ⊠ idn 1) ≫ swap)) ⊠ idn 1) := by
  have hs : ((m ⊠ idn 1) ≫ swap : Hom R 3 2) = (idn 1 ⊠ swap) ≫ (swap ⊠ idn 1) ≫ (idn 1 ⊠ m) := by
    have h := swap_natural (m : Hom R 2 1)
    rw [swaps_one, swaps_two, Category.assoc] at h
    exact h
  have e1 : ((idn 1 ⊠ (idn 1 ⊠ swap)) ⊠ idn 1 : Hom R 5 5) = idn 2 ⊠ (swap ⊠ idn 1) := by
    rw [tensor_assoc' (idn 1) (idn 1) swap, tensor_id, tensor_assoc (idn 2) swap (idn 1)]
  have h3 : (w ≫ (c ⊠ (c ≫ (c ⊠ idn 1))) ≫ ((idn 1 ⊠ (idn 1 ⊠ swap)) ⊠ idn 1) : Hom R 1 5)
      = w ≫ (c ⊠ (c ≫ (c ⊠ idn 1))) := by
    rw [e1, tensor_comp, Category.comp_id, Category.assoc, whiskerRight_comp, c_swap]
  rw [hs]
  simp only [← whiskerLeft_comp, ← whiskerRight_comp]
  rw [reassoc_of% h3]

/-- A copy beside a fork of the other copy, through `copyW`: `w`, then a copy
of its first leg and three of its second, the first of the first moved after
the second of the second, and `m` on the next two. -/
theorem c_fork_eq :
    (c ≫ (idn 1 ⊠ fork) : Hom R 1 4)
      = w ≫ (c ⊠ (c ≫ (c ⊠ idn 1))) ≫ (braid 1 3 ⊠ idn 1) ≫ (m ⊠ idn 3) := by
  have e1 : (c ⊠ (c ≫ (c ⊠ idn 1)) : Hom R 2 5) = (c ⊠ c) ≫ (idn 3 ⊠ c) := by
    rw [c_coassoc, id3', tensor_assoc (idn 2) (idn 1) c, tensor_comp, Category.comp_id]
  have e4 : (((idn 1 ⊠ swap) ⊠ idn 1) ≫ (idn 3 ⊠ c) : Hom R 4 5)
      = (idn 3 ⊠ c) ≫ ((idn 1 ⊠ swap) ⊠ idn 2) := by
    rw [left_right (idn 1 ⊠ swap) c, ← right_left (idn 1 ⊠ swap) c]
  have e5 : (idn 2 ⊠ ((idn 1 ⊠ c) ≫ (swap ⊠ idn 1)) : Hom R 4 5)
      = (idn 3 ⊠ c) ≫ (idn 2 ⊠ (swap ⊠ idn 1)) := by
    rw [← whiskerLeft_comp, tensor_assoc' (idn 2) (idn 1) c, tensor_id]
  have e6 : ((m ⊠ idn 2) ≫ (idn 1 ⊠ ((idn 1 ⊠ c) ≫ (swap ⊠ idn 1))) : Hom R 4 4)
      = (idn 2 ⊠ ((idn 1 ⊠ c) ≫ (swap ⊠ idn 1))) ≫ (m ⊠ idn 3) := by
    rw [left_right m ((idn 1 ⊠ c) ≫ (swap ⊠ idn 1)),
      ← right_left m ((idn 1 ⊠ c) ≫ (swap ⊠ idn 1))]
  have hb3 : (braid 1 3 : Hom R 4 4)
      = (swap ⊠ idn 2) ≫ (idn 1 ⊠ ((swap ⊠ idn 1) ≫ (idn 1 ⊠ swap))) := by
    have h3 : (braid 1 3 : Hom R 4 4) = (swaps 1 ⊠ idn 2) ≫ (idn 1 ⊠ braid 1 2) := braid_succ 1 2
    have h2 : (braid 1 2 : Hom R 3 3) = (swaps 1 ⊠ idn 1) ≫ (idn 1 ⊠ braid 1 1) := braid_succ 1 1
    rw [h3, h2, braid_one, swaps_one]
  have hπ : ((swap ⊠ idn 3) ≫ ((idn 1 ⊠ swap) ⊠ idn 2) ≫ (idn 2 ⊠ (swap ⊠ idn 1)) : Hom R 5 5)
      = braid 1 3 ⊠ idn 1 := by
    have a1 : ((swap ⊠ idn 2) ⊠ idn 1 : Hom R 5 5) = swap ⊠ idn 3 := by
      rw [tensor_assoc swap (idn 2) (idn 1), tensor_id]
    have a2 : ((idn 1 ⊠ (swap ⊠ idn 1)) ⊠ idn 1 : Hom R 5 5) = (idn 1 ⊠ swap) ⊠ idn 2 := by
      rw [tensor_assoc' (idn 1) swap (idn 1), tensor_assoc (idn 1 ⊠ swap) (idn 1) (idn 1),
        tensor_id]
    have a3 : ((idn 1 ⊠ (idn 1 ⊠ swap)) ⊠ idn 1 : Hom R 5 5) = idn 2 ⊠ (swap ⊠ idn 1) := by
      rw [tensor_assoc' (idn 1) (idn 1) swap, tensor_id, tensor_assoc (idn 2) swap (idn 1)]
    rw [hb3, ← whiskerRight_comp, ← whiskerLeft_comp, ← whiskerRight_comp, a1, a2, a3]
  have hsym : (w ≫ (c ⊠ (c ≫ (c ⊠ idn 1))) : Hom R 1 5)
      = w ≫ (c ⊠ (c ≫ (c ⊠ idn 1))) ≫ (swap ⊠ idn 3) := by
    rw [tensor_comp, Category.comp_id, c_swap]
  calc (c ≫ (idn 1 ⊠ fork) : Hom R 1 4)
      = (c ≫ (idn 1 ⊠ w)) ≫ (idn 1 ⊠ ((idn 1 ⊠ c) ≫ (swap ⊠ idn 1))) := by
        unfold fork
        rw [← whiskerLeft_comp, Category.assoc]
    _ = w ≫ (c ⊠ c) ≫ ((idn 1 ⊠ swap) ⊠ idn 1) ≫ (idn 3 ⊠ c) ≫ (idn 2 ⊠ (swap ⊠ idn 1))
          ≫ (m ⊠ idn 3) := by
        rw [← copyW]
        simp only [Category.assoc]
        rw [e6, e5]
        simp only [Category.assoc]
    _ = w ≫ (c ⊠ (c ≫ (c ⊠ idn 1))) ≫ ((idn 1 ⊠ swap) ⊠ idn 2) ≫ (idn 2 ⊠ (swap ⊠ idn 1))
          ≫ (m ⊠ idn 3) := by
        rw [reassoc_of% e4, e1]
        simp only [Category.assoc]
    _ = w ≫ (c ⊠ (c ≫ (c ⊠ idn 1))) ≫ (braid 1 3 ⊠ idn 1) ≫ (m ⊠ idn 3) := by
        rw [← hπ]
        conv_lhs => rw [← Category.assoc, hsym]
        simp only [Category.assoc]

/-- A crossing between a copy of a wire and the copy that a fork of its other
copy makes is a swap, with a curl on the control of the copy branch. -/
theorem c_fork_cross :
    (c ≫ (idn 1 ⊠ fork) ≫ (cross ⊠ idn 2) : Hom R 1 4)
      = c ≫ (idn 1 ⊠ fork) ≫ (swap ⊠ idn 2) ≫ (idn 3 ⊠ curl) := by
  have hY : ∀ Y : Hom R 3 2, ((braid 1 3 ⊠ idn 1) ≫ ((Y ⊠ idn 1) ⊠ idn 1) : Hom R 5 4)
      = ((idn 1 ⊠ Y) ⊠ idn 1) ≫ (braid 1 2 ⊠ idn 1) := by
    intro Y
    rw [whiskerRight_comp, whiskerRight_comp, braid_natural_right 1 Y]
  have hm : ∀ Q : Hom R 2 2, ((m ⊠ idn 3) ≫ (Q ⊠ idn 2) : Hom R 5 4)
      = (((m ⊠ idn 1) ≫ Q) ⊠ idn 1) ⊠ idn 1 := by
    intro Q
    rw [tensor_assoc ((m ⊠ idn 1) ≫ Q) (idn 1) (idn 1), tensor_id, ← whiskerRight_comp,
      tensor_assoc m (idn 1) (idn 2), tensor_id]
  have hG : ∀ Q : Hom R 2 2, (c ≫ (idn 1 ⊠ fork) ≫ (Q ⊠ idn 2) : Hom R 1 4)
      = w ≫ (c ⊠ (c ≫ (c ⊠ idn 1))) ≫ ((idn 1 ⊠ ((m ⊠ idn 1) ≫ Q)) ⊠ idn 1)
        ≫ (braid 1 2 ⊠ idn 1) := by
    intro Q
    rw [← Category.assoc, c_fork_eq]
    simp only [Category.assoc]
    rw [hm Q, hY]
  rw [hG cross, reassoc_of% (hG swap), reassoc_of% (w_c_c3_m_cross (R := R)),
    reassoc_of% (w_c_c3_m_swap (R := R)), exchange (braid 1 2) curl]

/-- Under a `w` on a leg of a `w`, a swap then a crossing of a copy of the
inner leg with a copy of the outer one is nothing. -/
theorem w_w_c_swap_cross :
    (w ≫ ((w ≫ (idn 1 ⊠ c)) ⊠ c) ≫ ((idn 2 ⊠ (swap ≫ cross)) ⊠ idn 1) : Hom R 1 5)
      = w ≫ ((w ≫ (idn 1 ⊠ c)) ⊠ c) := by
  have h := congrArg (· ≫ ((idn 2 ⊠ cross) ⊠ idn 1)) (w_w_c_cross (R := R))
  beta_reduce at h
  simp only [Category.assoc, whiskerRight_comp, whiskerLeft_comp] at h
  rw [rei2, tensor_id, tensor_id, Category.comp_id] at h
  exact h.symm

/-- Moving three wires in front of two: two of them, then the third. -/
theorem braid_two_three :
    (braid 2 3 : Hom R 5 5) = (braid 2 2 ⊠ idn 1) ≫ (idn 2 ⊠ braid 2 1) := by
  have h3 : (braid 2 3 : Hom R 5 5) = (swaps 2 ⊠ idn 2) ≫ (idn 1 ⊠ braid 2 2) := braid_succ 2 2
  have h2 : (braid 2 2 : Hom R 4 4) = (swaps 2 ⊠ idn 1) ≫ (idn 1 ⊠ braid 2 1) := braid_succ 2 1
  have a1 : ((swaps 2 ⊠ idn 1) ⊠ idn 1 : Hom R 5 5) = swaps 2 ⊠ idn 2 := by
    rw [tensor_assoc (swaps 2) (idn 1) (idn 1), tensor_id]
  have a2 : ((idn 1 ⊠ braid 2 1) ⊠ idn 1 : Hom R 5 5) = idn 1 ⊠ (braid 2 1 ⊠ idn 1) := by
    rw [tensor_assoc (idn 1) (braid 2 1) (idn 1)]
  have a3 : (idn 2 ⊠ braid 2 1 : Hom R 5 5) = idn 1 ⊠ (idn 1 ⊠ braid 2 1) := by
    rw [tensor_assoc' (idn 1) (idn 1) (braid 2 1), tensor_id]
  rw [h3, h2, ← whiskerRight_comp, a1, a2, a3, braid_one, Category.assoc, whiskerLeft_comp]

/-- A fork on the first control of a fork, through a `w` on a leg of a `w`:
the copy of the inner leg and that of the outer one move in front. -/
theorem fork_fork_eq :
    (fork ≫ (idn 1 ⊠ (fork ⊠ idn 1)) : Hom R 1 5)
      = w ≫ ((w ≫ (idn 1 ⊠ c)) ⊠ c) ≫ ((idn 2 ⊠ swap) ⊠ idn 1) ≫ (braid 2 2 ⊠ idn 1) := by
  have h2 : (braid 2 2 : Hom R 4 4) = (swaps 2 ⊠ idn 1) ≫ (idn 1 ⊠ braid 2 1) := braid_succ 2 1
  have hs : (swaps 3 : Hom R 4 4) = (idn 2 ⊠ swap) ≫ (swaps 2 ⊠ idn 1) := swaps_succ 2
  have hn : ((swaps 2 ⊠ idn 1) ≫ swaps 3 : Hom R 4 4) = (idn 2 ⊠ swap) ≫ braid 2 2 := by
    have h := swap_natural (swaps 2 : Hom R 3 3)
    rw [h2, braid_one, ← Category.assoc, ← hs]
    exact h
  have hf : (swap ≫ (idn 1 ⊠ fork) : Hom R 2 4)
      = ((w ≫ (idn 1 ⊠ c)) ⊠ idn 1) ≫ (idn 2 ⊠ swap) ≫ braid 2 2 := by
    have h := swap_natural (fork : Hom R 1 3)
    rw [swaps_one] at h
    rw [← h, fork_eq, ← hn, ← Category.assoc w, ← whiskerRight_comp, Category.assoc]
  have e1 : (idn 1 ⊠ (fork ⊠ idn 1) : Hom R 3 5) = (idn 1 ⊠ fork) ⊠ idn 1 := by
    rw [tensor_assoc' (idn 1) fork (idn 1)]
  have e2 : ((idn 1 ⊠ c) ≫ (((w ≫ (idn 1 ⊠ c)) ⊠ idn 1) ⊠ idn 1) : Hom R 2 5)
      = (w ≫ (idn 1 ⊠ c)) ⊠ c := by
    rw [tensor_assoc (w ≫ (idn 1 ⊠ c)) (idn 1) (idn 1), tensor_id, right_left]
  have hfk : (fork : Hom R 1 3) = w ≫ (idn 1 ⊠ c) ≫ (swap ⊠ idn 1) := rfl
  rw [e1]
  conv_lhs => arg 1; rw [hfk]
  simp only [Category.assoc]
  rw [whiskerRight_comp, hf, ← whiskerRight_comp ((w ≫ (idn 1 ⊠ c)) ⊠ idn 1) _,
    ← whiskerRight_comp (idn 2 ⊠ swap) (braid 2 2), reassoc_of% e2]

/-- The branching of a controlled state on two more wires: the two new
outputs, then the controls of its four branches. -/
def fork2 : Hom R 1 6 :=
  fork ≫ (idn 1 ⊠ ((fork ⊠ fork) ≫ ((idn 1 ⊠ braid 2 1) ⊠ idn 2) ≫ (m ⊠ idn 4)))

/-- A fork after a copy, on the last wire. -/
theorem tensor_c_fork (a : Hom R 1 3) :
    ((a ⊠ c) ≫ (idn 4 ⊠ fork) : Hom R 2 7) = a ⊠ (c ≫ (idn 1 ⊠ fork)) := by
  have e : (idn 4 ⊠ fork : Hom R 5 7) = idn 3 ⊠ (idn 1 ⊠ fork) := by
    rw [tensor_assoc' (idn 3) (idn 1) fork, tensor_id]
  rw [e, tensor_comp, Category.comp_id]

/-- The branching on two more wires, through a `w`: a `w` and a copy on its
first leg, a copy and a fork on its second, the copy of the second moved before
that of the first, `m` on the next two, and the two outputs moved in front. -/
theorem fork2_eq :
    (fork2 : Hom R 1 6)
      = w ≫ ((w ≫ (idn 1 ⊠ c)) ⊠ (c ≫ (idn 1 ⊠ fork)))
        ≫ ((idn 2 ⊠ ((swap ⊠ idn 1) ≫ (idn 1 ⊠ m))) ⊠ idn 2) ≫ (braid 2 2 ⊠ idn 2) := by
  have i1 : (idn 1 ⊠ ((fork ⊠ fork) ≫ ((idn 1 ⊠ braid 2 1) ⊠ idn 2) ≫ (m ⊠ idn 4)) : Hom R 3 6)
      = (idn 1 ⊠ (fork ⊠ idn 1)) ≫ (idn 4 ⊠ fork) ≫ ((idn 2 ⊠ braid 2 1) ⊠ idn 2)
        ≫ (((idn 1 ⊠ m) ⊠ idn 2) ⊠ idn 2) := by
    have a : (fork ⊠ fork : Hom R 2 6) = (fork ⊠ idn 1) ≫ (idn 3 ⊠ fork) :=
      (left_right fork fork).symm
    have b : (idn 1 ⊠ (idn 3 ⊠ fork) : Hom R 5 7) = idn 4 ⊠ fork := by
      rw [tensor_assoc' (idn 1) (idn 3) fork, tensor_id]
    have c' : (idn 1 ⊠ ((idn 1 ⊠ braid 2 1) ⊠ idn 2) : Hom R 7 7)
        = (idn 2 ⊠ braid 2 1) ⊠ idn 2 := by
      rw [tensor_assoc' (idn 1) (idn 1 ⊠ braid 2 1) (idn 2),
        tensor_assoc' (idn 1) (idn 1) (braid 2 1), tensor_id]
    have d : (idn 1 ⊠ (m ⊠ idn 4) : Hom R 7 6) = ((idn 1 ⊠ m) ⊠ idn 2) ⊠ idn 2 := by
      rw [tensor_assoc' (idn 1) m (idn 4), tensor_assoc (idn 1 ⊠ m) (idn 2) (idn 2), tensor_id]
    rw [a, Category.assoc, ← whiskerLeft_comp, ← whiskerLeft_comp, ← whiskerLeft_comp, b, c', d]
  have x1 : ((braid 2 2 ⊠ idn 1) ≫ (idn 4 ⊠ fork) : Hom R 5 7)
      = (idn 4 ⊠ fork) ≫ (braid 2 2 ⊠ idn 3) := (exchange (braid 2 2) fork).symm
  have x2 : (((idn 2 ⊠ swap) ⊠ idn 1) ≫ (idn 4 ⊠ fork) : Hom R 5 7)
      = (idn 4 ⊠ fork) ≫ ((idn 2 ⊠ swap) ⊠ idn 3) := (exchange (idn 2 ⊠ swap) fork).symm
  have y1 : (braid 2 2 ⊠ idn 3 : Hom R 7 7) = (braid 2 2 ⊠ idn 1) ⊠ idn 2 := by
    rw [tensor_assoc (braid 2 2) (idn 1) (idn 2), tensor_id]
  have y2 : ((idn 2 ⊠ swap) ⊠ idn 3 : Hom R 7 7) = (idn 2 ⊠ (swap ⊠ idn 1)) ⊠ idn 2 := by
    rw [tensor_assoc' (idn 2) swap (idn 1), tensor_assoc (idn 2 ⊠ swap) (idn 1) (idn 2),
      tensor_id]
  have h5 : ((braid 2 2 ⊠ idn 1) ≫ (idn 2 ⊠ braid 2 1) ≫ ((idn 1 ⊠ m) ⊠ idn 2) : Hom R 5 4)
      = (idn 2 ⊠ (idn 1 ⊠ m)) ≫ braid 2 2 := by
    rw [← Category.assoc, ← braid_two_three]
    exact (braid_natural_right 2 (idn 1 ⊠ m)).symm
  unfold fork2
  rw [i1, reassoc_of% (fork_fork_eq (R := R)), reassoc_of% x1, reassoc_of% x2,
    reassoc_of% (tensor_c_fork (R := R) (w ≫ (idn 1 ⊠ c))), y1, y2,
    whiskerRight_comp (idn 2 ⊠ braid 2 1) _, whiskerRight_comp (braid 2 2 ⊠ idn 1) _, h5,
    ← whiskerRight_comp (idn 2 ⊠ (idn 1 ⊠ m)) (braid 2 2), whiskerRight_comp_assoc,
    whiskerLeft_comp]

/-- A crossing of the two outputs of the branching on two more wires is a
swap, with a curl on the control of the last branch. -/
theorem fork2_cross :
    (fork2 ≫ (cross ⊠ idn 4) : Hom R 1 6) = fork2 ≫ (swap ⊠ idn 4) ≫ (idn 5 ⊠ curl) := by
  have hQ : ∀ Q : Hom R 2 2, (fork2 ≫ (Q ⊠ idn 4) : Hom R 1 6)
      = w ≫ ((w ≫ (idn 1 ⊠ c)) ⊠ (c ≫ (idn 1 ⊠ fork)))
        ≫ ((idn 2 ⊠ ((swap ⊠ idn 1) ≫ (idn 1 ⊠ m) ≫ Q)) ⊠ idn 2) ≫ (braid 2 2 ⊠ idn 2) := by
    intro Q
    have t : ((braid 2 2 ⊠ idn 2) ≫ (Q ⊠ idn 4) : Hom R 6 6)
        = ((idn 2 ⊠ Q) ⊠ idn 2) ≫ (braid 2 2 ⊠ idn 2) := by
      have q4 : (Q ⊠ idn 4 : Hom R 6 6) = (Q ⊠ idn 2) ⊠ idn 2 := by
        rw [tensor_assoc Q (idn 2) (idn 2), tensor_id]
      rw [q4, whiskerRight_comp, whiskerRight_comp, braid_natural_right 2 Q]
    rw [fork2_eq]
    simp only [Category.assoc]
    rw [t, whiskerRight_comp_assoc, whiskerLeft_comp, Category.assoc]
  have hc : ((swap ⊠ idn 1) ≫ (idn 1 ⊠ m) ≫ cross : Hom R 3 2)
      = ((swap ≫ cross) ⊠ idn 1) ≫ (idn 1 ⊠ cross) ≫ (m ⊠ idn 1) := by
    rw [natMX, whiskerRight_comp_assoc]
  have hs : ((swap ⊠ idn 1) ≫ (idn 1 ⊠ m) ≫ swap : Hom R 3 2)
      = (idn 1 ⊠ swap) ≫ (m ⊠ idn 1) := by
    have h := swap_natural (m : Hom R 2 1)
    rw [swaps_one, swaps_two, Category.assoc] at h
    have h' := congrArg (fun t => (idn 1 ⊠ swap) ≫ t ≫ swap) h
    beta_reduce at h'
    simp only [Category.assoc] at h'
    rw [swapSwap, Category.comp_id, whiskerLeft_comp_assoc, swapSwap, tensor_id,
      Category.id_comp] at h'
    exact h'.symm
  have fA : (w ≫ ((w ≫ (idn 1 ⊠ c)) ⊠ (c ≫ (idn 1 ⊠ fork)))
        ≫ ((idn 2 ⊠ ((swap ≫ cross) ⊠ idn 1)) ⊠ idn 2) : Hom R 1 7)
      = w ≫ ((w ≫ (idn 1 ⊠ c)) ⊠ (c ≫ (idn 1 ⊠ fork))) := by
    have p : ((idn 2 ⊠ ((swap ≫ cross) ⊠ idn 1)) ⊠ idn 2 : Hom R 7 7)
        = (idn 2 ⊠ (swap ≫ cross)) ⊠ idn 3 := by
      rw [tensor_assoc' (idn 2) (swap ≫ cross) (idn 1),
        tensor_assoc (idn 2 ⊠ (swap ≫ cross)) (idn 1) (idn 2), tensor_id]
    have r : ((idn 4 ⊠ fork) ≫ ((idn 2 ⊠ (swap ≫ cross)) ⊠ idn 3) : Hom R 5 7)
        = ((idn 2 ⊠ (swap ≫ cross)) ⊠ idn 1) ≫ (idn 4 ⊠ fork) :=
      exchange (idn 2 ⊠ (swap ≫ cross)) fork
    rw [p, ← tensor_c_fork]
    simp only [Category.assoc]
    rw [r, reassoc_of% (w_w_c_swap_cross (R := R))]
  have fB : (w ≫ ((w ≫ (idn 1 ⊠ c)) ⊠ (c ≫ (idn 1 ⊠ fork)))
        ≫ ((idn 2 ⊠ (idn 1 ⊠ cross)) ⊠ idn 2) : Hom R 1 7)
      = w ≫ ((w ≫ (idn 1 ⊠ c)) ⊠ (c ≫ (idn 1 ⊠ fork)))
        ≫ ((idn 2 ⊠ (idn 1 ⊠ swap)) ⊠ idn 2) ≫ (idn 6 ⊠ curl) := by
    have p : ∀ Q : Hom R 2 2, ((idn 2 ⊠ (idn 1 ⊠ Q)) ⊠ idn 2 : Hom R 7 7)
        = idn 3 ⊠ (Q ⊠ idn 2) := by
      intro Q
      rw [tensor_assoc' (idn 2) (idn 1) Q, tensor_id, tensor_assoc (idn 3) Q (idn 2)]
    have q : (((w ≫ (idn 1 ⊠ c)) ⊠ (c ≫ (idn 1 ⊠ fork))) ≫ (idn 3 ⊠ (cross ⊠ idn 2)) : Hom R 2 7)
        = (w ≫ (idn 1 ⊠ c)) ⊠ (c ≫ (idn 1 ⊠ fork) ≫ (cross ⊠ idn 2)) := by
      rw [tensor_comp, Category.comp_id, Category.assoc]
    have s6 : (idn 6 ⊠ curl : Hom R 7 7) = idn 3 ⊠ (idn 3 ⊠ curl) := by
      rw [tensor_assoc' (idn 3) (idn 3) curl, tensor_id]
    rw [p cross, p swap, q, c_fork_cross, s6]
    conv_rhs => rw [whiskerLeft_comp, tensor_comp, Category.comp_id, Category.assoc]
  have sp : ∀ {p q : ℕ} (a : Hom R 3 p) (b : Hom R p q),
      (idn 2 ⊠ (a ≫ b)) ⊠ idn 2 = ((idn 2 ⊠ a) ⊠ idn 2) ≫ ((idn 2 ⊠ b) ⊠ idn 2) := by
    intro p q a b
    rw [whiskerRight_comp, whiskerLeft_comp]
  have c1 : ((idn 6 ⊠ curl) ≫ ((idn 2 ⊠ (m ⊠ idn 1)) ⊠ idn 2) : Hom R 7 6)
      = ((idn 2 ⊠ (m ⊠ idn 1)) ⊠ idn 2) ≫ (idn 5 ⊠ curl) := by
    have e : ((idn 2 ⊠ (m ⊠ idn 1)) ⊠ idn 2 : Hom R 7 6)
        = ((idn 2 ⊠ (m ⊠ idn 1)) ⊠ idn 1) ⊠ idn 1 := by
      rw [tensor_assoc (idn 2 ⊠ (m ⊠ idn 1)) (idn 1) (idn 1), tensor_id]
    rw [e]
    exact exchange _ curl
  have c2 : ((idn 5 ⊠ curl) ≫ (braid 2 2 ⊠ idn 2) : Hom R 6 6)
      = (braid 2 2 ⊠ idn 2) ≫ (idn 5 ⊠ curl) := by
    have e : (braid 2 2 ⊠ idn 2 : Hom R 6 6) = (braid 2 2 ⊠ idn 1) ⊠ idn 1 := by
      rw [tensor_assoc (braid 2 2) (idn 1) (idn 1), tensor_id]
    rw [e]
    exact exchange _ curl
  rw [hQ cross, reassoc_of% (hQ swap), hc, hs, sp ((swap ≫ cross) ⊠ idn 1) _,
    sp (idn 1 ⊠ cross) (m ⊠ idn 1), sp (idn 1 ⊠ swap) (m ⊠ idn 1)]
  simp only [Category.assoc]
  rw [reassoc_of% fA, reassoc_of% fB, reassoc_of% c1, c2]

/-- A tail after two wires slides before a morphism on the two. -/
theorem tail_slide {n k : ℕ} (g : Hom R 2 2) (x : Hom R k n) (h : N = 2 + n) :
    tensor (idn 2) x rfl h ≫ tensor g (idn n) h h
      = tensor g (idn k) rfl rfl ≫ tensor (idn 2) x rfl h := by
  rw [tensor_comp, tensor_comp, Category.id_comp, Category.comp_id, Category.id_comp,
    Category.comp_id]

/-- A controlled state on two more wires is the branching on two more wires,
then the merge of its four branches. -/
theorem plus_cons_cons_eq {n : ℕ} (x00 x01 x10 x11 : Hom R 1 n) (h : n + 1 + 1 = 2 + n) :
    plus (zeroCons (plus (zeroCons x00) (copyCons x01)))
        (copyCons (plus (zeroCons x10) (copyCons x11)))
      = fork2 ≫ tensor (idn 2) (pair (pair x00 x01) (pair x10 x11)) rfl h := by
  have e : ∀ {N : ℕ} (T : Hom R (1 + 1 + (1 + 1)) n) (hN : N = 2 + (1 + 1 + (1 + 1))),
      tensor m T hN (Nat.add_comm n 1)
        = tensor m (idn (1 + 1 + (1 + 1))) hN rfl ≫ tensor (idn 1) T rfl (Nat.add_comm n 1) := by
    intro N T hN
    rw [tensor_comp, Category.id_comp, Category.comp_id]
  rw [plus_cons, plus_cons, plus_cons, pair_precomp,
    pair_cons (idn 1) (pair x00 x01) (idn 1) (pair x10 x11), tensor_id, Category.id_comp, e,
    tensor_idn_comp, tensor_idn_comp, tensor_idn_comp,
    tensor_assoc' (idn 1) (idn 1) (pair (pair x00 x01) (pair x10 x11)), tensor_id]
  unfold fork2
  rw [← whiskerLeft_comp, ← whiskerLeft_comp]
  simp only [Category.assoc]

/-- A crossing of the first two wires of a controlled state exchanges its two
middle branches and negates its last one. -/
theorem plus_cons_cons_cross {n : ℕ} (x00 x01 x10 x11 : Hom R 1 n)
    (h : n + 1 + 1 = 2 + n) :
    plus (zeroCons (plus (zeroCons x00) (copyCons x01)))
        (copyCons (plus (zeroCons x10) (copyCons x11))) ≫ tensor cross (idn n) h h
      = plus (zeroCons (plus (zeroCons x00) (copyCons x10)))
          (copyCons (plus (zeroCons x01) (copyCons (label (-1) ≫ x11)))) := by
  have hT : (idn 3 ⊠ curl : Hom R 4 4)
        ≫ (pair (pair x00 x01) (pair x10 x11) : Hom R (1 + 1 + (1 + 1)) n)
      = pair (pair x00 x01) (pair x10 (label (-1) ≫ x11)) := by
    have h1 : pair x10 (label (-1) ≫ x11) = (idn 1 ⊠ curl) ≫ pair x10 x11 := by
      rw [rngNeg, ← pair_precomp, Category.id_comp]
    have h2 : pair (pair x00 x01) ((idn 1 ⊠ curl) ≫ pair x10 x11)
        = (idn 2 ⊠ (idn 1 ⊠ curl) : Hom R 4 4)
          ≫ (pair (pair x00 x01) (pair x10 x11) : Hom R (1 + 1 + (1 + 1)) n) := by
      have h3 := pair_precomp (idn 2) (idn 1 ⊠ curl) (pair x00 x01) (pair x10 x11)
      rwa [Category.id_comp] at h3
    rw [h1, h2, tensor_assoc' (idn 2) (idn 1) curl, tensor_id]
  have sl : tensor (idn 2) (pair (pair x00 x01) (pair x10 x11)) rfl h ≫ tensor cross (idn n) h h
      = (cross ⊠ idn 4) ≫ tensor (idn 2) (pair (pair x00 x01) (pair x10 x11)) rfl h :=
    tail_slide cross _ h
  have sl' : tensor (idn 2) (pair (pair x00 x01) (pair x10 (label (-1) ≫ x11))) rfl h
        ≫ tensor swap (idn n) h h
      = (swap ⊠ idn 4)
        ≫ tensor (idn 2) (pair (pair x00 x01) (pair x10 (label (-1) ≫ x11))) rfl h :=
    tail_slide swap _ h
  have hc : (idn 5 ⊠ curl : Hom R 6 6) ≫ tensor (idn 2) (pair (pair x00 x01) (pair x10 x11)) rfl h
      = tensor (idn 2) (pair (pair x00 x01) (pair x10 (label (-1) ≫ x11))) rfl h := by
    have e5 : (idn 5 ⊠ curl : Hom R 6 6) = idn 2 ⊠ (idn 3 ⊠ curl) := by
      rw [tensor_assoc' (idn 2) (idn 3) curl, tensor_id]
    rw [← hT, e5, tensor_comp, Category.id_comp]
  rw [plus_cons_cons_eq x00 x01 x10 x11 h, Category.assoc, sl, ← Category.assoc, fork2_cross]
  simp only [Category.assoc]
  rw [hc, ← sl', ← Category.assoc, ← plus_cons_cons_eq x00 x01 x10 (label (-1) ≫ x11) h,
    plus_cons_cons_swap]

/-- The controlled states are closed under a crossing of their first two
wires. -/
theorem Ctrl.cross_head {n : ℕ} {x : Hom R 1 (n + 1 + 1)} (hx : Ctrl x)
    (h : n + 1 + 1 = 2 + n) : Ctrl (x ≫ Hom.tensor Hom.cross (idn n) h h) := by
  cases hx with
  | succ ha hb =>
    cases ha with
    | succ h00 h01 =>
      cases hb with
      | succ h10 h11 =>
        rw [plus_cons_cons_cross]
        exact Ctrl.succ (Ctrl.succ h00 h10) (Ctrl.succ h01 (h11.label (-1)))

/-- The states in normal form are closed under a crossing at any position. -/
theorem closedUnder_cross : ClosedUnder (Gen.cross : Gen R 2 2) := by
  intro N K I J a b hI hJ h1 h2 s hs
  obtain ⟨x, hx, rfl⟩ := hs
  refine ⟨_, Ctrl.layer_of_head ?_ a b hI hJ h1 h2 hx, Category.assoc _ _ _⟩
  intro b N K h1 h2 x hx
  obtain rfl : N = b + 1 + 1 := by omega
  obtain rfl : K = b + 1 + 1 := by omega
  exact hx.cross_head h1

end Hom

end DisCoLean.ZW
