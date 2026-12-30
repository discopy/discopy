import DisCoLean.ZW.States

/-!
# The states in normal form are closed under a cap

The cap is a negation, `m`, a negation and the counit of `w` (`cap_eq`):
`m` then the effect `⟨1|` is `⟨01| + ⟨10|`, the cap after a negation. Each of
the four goes through the first node of a state in normal form. `m` is a
`MergeHom` (`mergeHom_m`), so it acts branch by branch (`Ctrl.m_head`): it
removes a `|0⟩` and kills two copies, by `loop`. The counit of `w` keeps the
`|0⟩` branch of the first node (`Ctrl.discardW_head`). The negation exchanges
the two branches of the first node, on a state only, where the control is
plugged with `|1⟩` (`St.not_head`). Hence `St.cap_head` and, with
`St.layer_of_head`, the closure under a cap at any position,
`closedUnder_cap`: the trace of Lemma 5.24 of arXiv:1709.08086.
-/

namespace DisCoLean.ZW

universe u

open CategoryTheory

variable {R : Type u} [CommRing R]

namespace Hom

variable {i j k l p q i' j' N K I J : ℕ}

/-- The negation is its own transpose. -/
theorem not_mirror : ((w2 ⊠ idn 1) ≫ (idn 1 ⊠ cap) : Hom R 1 1) = not := by
  rw [← cup_not, ← whiskerRight_comp_assoc, tensor_assoc (idn 1) not (idn 1), whiskerLeft_comp,
    not_cap, ← whiskerLeft_comp, tensor_assoc' (idn 1) (idn 1) not, ← id2, left_right_assoc,
    ← right_left_assoc cup not, unit_tensor, adjR, Category.comp_id]

/-- `w₂` under two nested caps is a cap with a negation. -/
theorem w2_cap2 : ((w2 ⊠ idn 2) ≫ cap2 : Hom R 2 0) = (not ⊠ idn 1) ≫ cap := by
  rw [cap2, id2, tensor_assoc' w2 (idn 1) (idn 1), whiskerRight_comp_assoc, not_mirror]

/-- The unit of `m` on the left of a cap is the counit of `w`. -/
@[reassoc] theorem unitW_cap' : ((unitW ⊠ idn 1) ≫ cap : Hom R 1 0) = discardW := by
  rw [← com, state_swap_assoc, unitW_cap]

/-- The state `|1⟩` on the left of a cap is the effect `⟨1|`: the counit of `w`
after a negation. -/
theorem one_cap : ((one ⊠ idn 1) ≫ cap : Hom R 1 0) = not ≫ discardW := by
  rw [one_def, ← whiskerRight_comp_assoc, not_cap, ← unitW_cap', ← Category.assoc, ← Category.assoc]
  exact congrArg (· ≫ cap) (state_left (unitW : Hom R 0 1) not).symm

/-- `m` then the effect `⟨1|` is a cap with a negation: `⟨01| + ⟨10|`. -/
theorem m_not_discardW : (m ≫ not ≫ discardW : Hom R 2 0) = (not ⊠ idn 1) ≫ cap := by
  rw [← one_cap, state_left_assoc one m, m_cap, ← Category.assoc, tensor_comp, Category.comp_id,
    one_w, w2_cap2]

/-- The cap is a negation, `m`, a negation and the counit of `w`. -/
theorem cap_eq : (cap : Hom R 2 0) = (not ⊠ idn 1) ≫ m ≫ not ≫ discardW := by
  rw [m_not_discardW, whiskerRight_comp_assoc, inv, tensor_id, Category.id_comp]

/-- The counit of `w` on a copy is the reset to `|0⟩` by the counit of `w`. -/
theorem c_discardW : (c ≫ (discardW ⊠ idn 1) : Hom R 1 1) = discardW ≫ unitW := by
  have h := phR (R := R) 0
  rw [label_zero, Category.assoc, unitW_c] at h
  have h' := congrArg (· ≫ (discardW ⊠ idn 1)) h
  simp only [Category.assoc] at h'
  rw [whiskerRight_comp, Category.assoc, ← natMEtaEpsW, Category.comp_id, tensor_comp,
    ← natMEtaEpsW, Category.comp_id, unit_tensor] at h'
  exact h'

/-- A fork with its first output on the counit of `w`: its `|0⟩` branch. -/
theorem fork_discardW : (fork ≫ (discardW ⊠ idn 2) : Hom R 1 2) = idn 1 ⊠ unitW := by
  unfold fork
  simp only [Category.assoc]
  rw [id2, tensor_assoc' discardW (idn 1) (idn 1), whiskerRight_comp, swap_effect,
    tensor_assoc (idn 1) discardW (idn 1), whiskerLeft_comp, c_discardW, ← whiskerLeft_comp,
    ← Category.assoc, unCoWR, Category.id_comp]

/-- The cup with a negation on its first leg is `w₂`. -/
theorem cup_not' : (cup ≫ (not ⊠ idn 1) : Hom R 0 2) = w2 := by
  rw [← comCo, Category.assoc, ← swap_nat, ← Category.assoc, cup_not, sym2]

/-- A negation on the first output of the fork of `|1⟩` exchanges its two
controls. -/
@[reassoc] theorem one_fork_not :
    ((one : Hom R 0 1) ≫ fork ≫ (not ⊠ idn 2)) = one ≫ fork ≫ (idn 1 ⊠ swap) := by
  have hR : ((one : Hom R 0 1) ≫ fork ≫ (idn 1 ⊠ swap)) = z3 ≫ ((not ⊠ not) ⊠ idn 1) := by
    unfold fork
    simp only [Category.assoc]
    rw [swap_one_two c, w_swap_assoc, one_w_assoc, ← cup_not', Category.assoc, whiskerRight_comp,
      ← natNC, ← whiskerRight_comp, ← Category.assoc, cup_c']
  have e : ((not ⊠ idn 2) ≫ (swap ⊠ idn 1) ≫ (not ⊠ idn 2) : Hom R 3 3)
      = (swap ⊠ idn 1) ≫ ((not ⊠ not) ⊠ idn 1) := by
    rw [id2, tensor_assoc' not (idn 1) (idn 1), whiskerRight_comp, whiskerRight_comp,
      whiskerRight_comp, swap_nat_assoc, right_left]
  have hL : ((one : Hom R 0 1) ≫ fork ≫ (not ⊠ idn 2)) = z3 ≫ ((not ⊠ not) ⊠ idn 1) := by
    unfold fork
    simp only [Category.assoc]
    rw [one_w_assoc, ← cup_not', Category.assoc, left_right_assoc not c, ← right_left_assoc not c,
      ← Category.assoc, cup_c, e, symZL_assoc]
  exact hL.trans hR.symm

/-- The merge is natural in `m`: `m` is associative and commutative. -/
theorem mergeHom_m : MergeHom (m : Hom R 2 1) := by
  unfold MergeHom
  have hp : (pair (idn 1) (idn 1) : Hom R (1 + 1) 1) = m := by
    unfold pair
    rw [tensor_id, Category.id_comp, merge_one]
  have h := pair_medial (idn 1 : Hom R 1 1) (idn 1) (idn 1) (idn 1)
  rw [hp] at h
  unfold pair at h
  rw [merge_one] at h
  rw [merge_two, merge_one, Category.assoc]
  exact h.symm

/-- `m` on the first wire of a `|0⟩` branch and the wire after it removes the
`|0⟩`. -/
theorem zeroCons_m {n : ℕ} (y : Hom R 1 (n + 1)) (h : n + 1 + 1 = 2 + n) (h' : n + 1 = 1 + n) :
    zeroCons y ≫ tensor m (idn n) h h' = y := by
  have e : tensor unitW (idn (n + 1)) (Nat.zero_add (n + 1)).symm (Nat.add_comm (n + 1) 1)
      ≫ tensor m (idn n) h h' = (idn (n + 1) : Hom R (n + 1) (n + 1)) := by
    rw [tensor_congr_idn (Nat.add_comm n 1) unitW, tensor_idn_add 1 n unitW, tensor_comp, unit_m,
      Category.comp_id]
    exact tensor_id _
  unfold zeroCons
  rw [← cons_unit y (Nat.zero_add 1).symm, Category.assoc, e, Category.comp_id]

/-- A tail after two wires slides after `m` on the two. -/
theorem tail_m_slide {n k : ℕ} (x : Hom R k n) (h : N = 2 + n) (h' : K = 1 + n) :
    tensor (idn 2) x rfl h ≫ tensor m (idn n) h h' = (m ⊠ idn k) ≫ tensor (idn 1) x rfl h' := by
  rw [tensor_comp, tensor_comp, Category.id_comp, Category.comp_id, Category.id_comp,
    Category.comp_id]

/-- `m` on the first two wires of a copy branch of a `|0⟩` branch removes the
`|0⟩`. -/
theorem copyCons_zeroCons_m {n : ℕ} (x : Hom R 1 n) (h : n + 1 + 1 = 2 + n) (h' : n + 1 = 1 + n) :
    copyCons (zeroCons x) ≫ tensor m (idn n) h h' = copyCons x := by
  have e : ((c ≫ tensor (idn 1) (tensor unitW (idn 1) (Nat.zero_add 1).symm rfl) rfl rfl
      : Hom R 1 3) ≫ (m ⊠ idn 1)) = c := by
    rw [Category.assoc, tensor_assoc' (idn 1) unitW (idn 1), whiskerRight_comp, m_unit, tensor_id,
      Category.comp_id]
  rw [copyCons_zeroCons_eq x h, Category.assoc, tail_m_slide, ← Category.assoc, e]
  rfl

/-- `m` on the first two wires of two copy branches kills them, by `loop`: what
is left is a `|0⟩` branch of the tail labelled `0`. -/
theorem copyCons_copyCons_m {n : ℕ} (x : Hom R 1 n) (h : n + 1 + 1 = 2 + n) (h' : n + 1 = 1 + n) :
    copyCons (copyCons x) ≫ tensor m (idn n) h h' = zeroCons (label 0 ≫ x) := by
  have e : ((c ≫ (idn 1 ⊠ c) : Hom R 1 3) ≫ (m ⊠ idn 1))
      = label 0 ≫ tensor unitW (idn 1) (Nat.zero_add 1).symm rfl := by
    rw [← c_coassoc, Category.assoc, whiskerRight_comp, loop, ← whiskerRight_comp,
      ← Category.assoc, c_discardW, ← label_zero]
  have e2 : tensor unitW x (Nat.zero_add 1).symm (Nat.add_comm n 1)
      = tensor unitW (idn 1) (Nat.zero_add 1).symm rfl ≫ tensor (idn 1) x rfl h' := by
    rw [tensor_comp, Category.comp_id, Category.id_comp]
  rw [copyCons_copyCons_eq x h, Category.assoc, tail_m_slide, ← Category.assoc, e, Category.assoc,
    ← e2, ← label_zeroCons]
  rfl

/-- The controlled states are closed under `m` on their first two wires. -/
theorem Ctrl.m_head (b : ℕ) {N K : ℕ} (h1 : N = 2 + b) (h2 : K = 1 + b) {y : Hom R 1 N}
    (hy : Ctrl y) : Ctrl (y ≫ Hom.tensor m (idn b) h1 h2) := by
  obtain rfl : N = b + 1 + 1 := by omega
  obtain rfl : K = b + 1 := by omega
  have hM : MergeHom (Hom.tensor (m : Hom R 2 1) (idn b) h1 h2) :=
    mergeHom_m.tensor (mergeHom_idn b) h1 h2
  cases hy with
  | succ hY0 hY1 =>
    cases hY1 with
    | succ hb2 hb3 =>
      rw [hM.plus, zeroCons_m, ← plus_copyCons, hM.plus, copyCons_zeroCons_m, copyCons_copyCons_m]
      exact Ctrl.plus hY0 (Ctrl.plus hb2.copyCons (hb3.label 0).zeroCons)

/-- The controlled states are closed under the counit of `w` on their first
wire. -/
theorem Ctrl.discardW_head (b : ℕ) {N K : ℕ} (h1 : N = 1 + b) (h2 : K = 0 + b) {y : Hom R 1 N}
    (hy : Ctrl y) : Ctrl (y ≫ Hom.tensor discardW (idn b) h1 h2) := by
  obtain rfl : N = b + 1 := by omega
  obtain rfl : b = K := by omega
  cases hy with
  | @succ _ A B hA hB =>
    have e1 : Hom.tensor (idn 1) (pair A B) rfl (Nat.add_comm b 1)
          ≫ Hom.tensor discardW (idn b) h1 h2
        = (discardW ⊠ idn 2) ≫ (pair A B : Hom R (1 + 1) b) := by
      rw [tensor_comp, Category.id_comp, Category.comp_id]
      exact (effect_left discardW (pair A B)).symm
    have e2 := pair_precomp (idn 1) (unitW : Hom R 0 1) A B
    have e3 := pair_precomp (idn 1) (discardW : Hom R 1 0) A (unitW ≫ B)
    rw [Category.id_comp] at e2 e3
    have e : Hom.plus (Hom.zeroCons A) (Hom.copyCons B) ≫ Hom.tensor discardW (idn b) h1 h2
        = Hom.plus A (Hom.label 0 ≫ B) := by
      rw [plus_cons, Category.assoc, e1, ← Category.assoc, fork_discardW, plus_eq_pair, label_zero,
        Category.assoc, ← e2, e3, ← Category.assoc, unCoWR, Category.id_comp]
    rw [e]
    exact Ctrl.plus hA (hB.label 0)

/-- The states in normal form are closed under a negation of their first wire:
it exchanges the two branches of the first node. -/
theorem St.not_head (b : ℕ) {N K : ℕ} (h1 : N = 1 + b) (h2 : K = 1 + b) {s : Hom R 0 N}
    (hs : St s) : St (s ≫ Hom.tensor not (idn b) h1 h2) := by
  obtain rfl : N = b + 1 := by omega
  obtain rfl : K = b + 1 := by omega
  obtain ⟨a, ha, rfl⟩ := hs
  cases ha with
  | @succ _ A B hA hB =>
    refine ⟨plus (zeroCons B) (copyCons A), Ctrl.succ hB hA, ?_⟩
    have e : Hom.tensor (idn 1) (pair A B) rfl (Nat.add_comm b 1) ≫ Hom.tensor not (idn b) h1 h2
        = (not ⊠ idn 2) ≫ Hom.tensor (idn 1) (pair A B) rfl (Nat.add_comm b 1) := by
      rw [tensor_comp, tensor_comp, Category.id_comp, Category.comp_id, Category.id_comp,
        Category.comp_id]
    have e' : (idn 1 ⊠ swap) ≫ Hom.tensor (idn 1) (pair A B) rfl (Nat.add_comm b 1)
        = Hom.tensor (idn 1) (pair B A) rfl (Nat.add_comm b 1) := by
      rw [tensor_comp, Category.id_comp, pair_swap]
    rw [plus_cons, plus_cons]
    simp only [Category.assoc]
    rw [e, one_fork_not_assoc, e']

/-- The states in normal form are closed under a morphism the controlled
states are closed under. -/
theorem St.comp_of_ctrl {L : Hom R p q} (H : ∀ {a : Hom R 1 p}, Ctrl a → Ctrl (a ≫ L))
    {s : Hom R 0 p} (hs : St s) : St (s ≫ L) := by
  obtain ⟨a, ha, rfl⟩ := hs
  exact ⟨_, H ha, Category.assoc _ _ _⟩

/-- The states in normal form are closed under a cap on their first two wires:
a negation, `m`, a negation and the counit of `w`. -/
theorem St.cap_head (b : ℕ) {N K : ℕ} (h1 : N = 2 + b) (h2 : K = 0 + b) {s : Hom R 0 N}
    (hs : St s) : St (s ≫ Hom.tensor cap (idn b) h1 h2) := by
  rw [cap_eq, tensor_comp_idn, tensor_comp_idn, tensor_comp_idn, tensor_assoc not (idn 1) (idn b),
    tensor_id]
  simp only [← Category.assoc]
  exact St.comp_of_ctrl (fun ha => Ctrl.discardW_head b _ _ ha)
    (St.not_head b _ _ (St.comp_of_ctrl (fun ha => Ctrl.m_head b _ _ ha)
      (St.not_head (1 + b) _ _ hs)))

/-- The states in normal form are closed under a cap at any position. -/
theorem closedUnder_cap : ClosedUnder (Gen.cap : Gen R 2 0) := by
  intro N K I J a b hI hJ h1 h2 s hs
  exact St.layer_of_head (fun b _ _ h1 h2 _ hs => St.cap_head b h1 h2 hs) a b hI hJ h1 h2 hs

end Hom

end DisCoLean.ZW
