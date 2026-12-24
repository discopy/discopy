import DisCoLean.ZW.Closure

/-!
# Controlled states are additive on the legs of `w`

The closure of the normal forms under the generators that are states (the cup
and the nodes `w₂`, `w₃`, `z₃`) is the tensor of two controlled states under
one control, `c ≫ (x ⊠ y)`. Pushing `y` into the two branches of the first node
of `x` duplicates it: one copy on each leg of a `w`, merged. So what the tensor
needs is that a controlled state is `Additive`: on the legs of `w`, each with a
copy (`dbl`), the merge of two copies of `y` is `y` on a copy of the input,
`copyW` being the case of a wire.

The merge of two copies of `y` on the legs of `w` is a node, `wNode y`: `|0⟩`
then a copy of the control, or the converse, before `y` (`dbl_pair`). So `y` is
additive when this node is `w` beside `y`, `wCons y`, and the node of a sum is
the sum of the nodes by the medial law (`wNode_plus`). What is left is that `w`
beside a sum is the sum of `w` beside each, `wCons_plus`, which is the merge of
two tensors (`pair_tensor`) and the additivity of `w` itself, `pairW`. So every
controlled state is additive, `Ctrl.additive`.

`pairW` is where `nat^m_w` and `unx` meet. The merge of `w` on a copy of each
leg of a `w` is `m` then `w` by `nat^m_w`, once the swap in the merge is a
crossing. It is one between the inner legs of the two `w`, which are the legs
of one `w` by coassociativity and come with a copy each by `copyW`, so `unx`
applies (`sublegs`).
-/

namespace DisCoLean.ZW

universe u

open CategoryTheory

variable {R : Type u} [CommRing R]

namespace Hom

variable {i j k l p q i' j' N K I J : ℕ}

/-- The legs of `w`, then a copy of each: `|0⟩ ↦ |00⟩|00⟩` and
`|1⟩ ↦ |01⟩|01⟩ + |10⟩|10⟩`. -/
def dbl : Hom R 1 4 := w ≫ (c ⊠ c) ≫ ((idn 1 ⊠ swap) ⊠ idn 1)

/-- A morphism from one wire is additive on the legs of `w`: the merge of two
copies of it, one on a copy of each leg, is the morphism on a copy of the
input. -/
def Additive {n : ℕ} (y : Hom R 1 n) : Prop :=
  dbl ≫ tensor (idn 2) (pair y y) rfl rfl = c ≫ (w ⊠ y)

/-- A controlled state on no wire is additive: a label is a comonoid
homomorphism for `w`. -/
theorem additive_zero (r : R) : Additive (label r ≫ discardZ : Hom R 1 0) := by
  have hc : (c ≫ (idn 1 ⊠ (label r ≫ discardZ)) : Hom R 1 1) = label r := by
    rw [← whiskerLeft_comp, ← Category.assoc, phR', Category.assoc, unCoZR, Category.comp_id]
  unfold Additive dbl pair
  rw [merge_zero, Category.comp_id]
  simp only [Category.assoc]
  rw [swap_mid_effects, tensor_comp, hc, natRC, ← effect_right (label r ≫ discardZ) w,
    ← Category.assoc, hc]

/-- `|0⟩` beside a morphism is the morphism then `|0⟩` beside its outputs. -/
theorem cons_unit {n k : ℕ} (f : Hom R k n) (hk : k = 0 + k) :
    f ≫ tensor unitW (idn n) (Nat.zero_add n).symm (Nat.add_comm n 1)
      = tensor unitW f hk (Nat.add_comm n 1) := by
  conv_lhs => arg 1; rw [← unit_tensor f hk (Nat.zero_add n).symm]
  rw [tensor_comp, Category.id_comp, Category.comp_id]

/-- The `|0⟩` branch of an additive morphism is additive. -/
theorem Additive.zeroCons {n : ℕ} {a : Hom R 1 n} (h : Additive a) : Additive (zeroCons a) := by
  unfold Additive at h ⊢
  have e : (w ⊠ (a ≫ tensor unitW (idn n) (Nat.zero_add n).symm (Nat.add_comm n 1)))
      = (w ⊠ a) ≫ (idn 2 ⊠ tensor unitW (idn n) (Nat.zero_add n).symm (Nat.add_comm n 1)) := by
    rw [tensor_comp, Category.comp_id]
  rw [pair_zeroCons]
  unfold Hom.zeroCons
  rw [← cons_unit (pair a a), ← cons_unit a, tensor_idn_comp, e, ← Category.assoc,
    ← Category.assoc, h]

/-- The copies of two wires, then the block swap: the swap of each pair of
copies, then the copies. -/
theorem braid22 : ((idn 1 ⊠ swap) ⊠ idn 1 : Hom R 4 4) ≫ braid 2 2
    = (swap ⊠ swap) ≫ ((idn 1 ⊠ swap) ⊠ idn 1) := by
  have h1 : (swaps 2 ⊠ idn 1 : Hom R 4 4)
      = ((idn 1 ⊠ swap) ⊠ idn 1) ≫ (swap ⊠ idn 2) := by
    rw [swaps_two, ← whiskerRight_comp, id2, tensor_assoc' swap (idn 1) (idn 1)]
  have h2 : (tensor (idn 1) (swaps 2) rfl rfl : Hom R 4 4)
      = (idn 2 ⊠ swap) ≫ ((idn 1 ⊠ swap) ⊠ idn 1) := by
    rw [swaps_two, ← whiskerLeft_comp, id2, tensor_assoc (idn 1) (idn 1) swap,
      tensor_assoc (idn 1) swap (idn 1)]
  rw [braid_two, h1, h2]
  simp only [Category.assoc]
  rw [← Category.assoc, whiskerRight_comp, whiskerLeft_comp, swapSwap, tensor_id, tensor_id,
    Category.id_comp, ← Category.assoc, left_right]

/-- The mirror image of `copyW`: a copy then `w` on its first output is `w` then
a copy of each leg, the second copies multiplied. -/
theorem copyW' : (dbl ≫ (idn 2 ⊠ m) : Hom R 1 3) = c ≫ (w ⊠ idn 1) := by
  have h1 : (c ≫ (w ⊠ idn 1) : Hom R 1 3) = c ≫ (idn 1 ⊠ w) ≫ (swap ⊠ idn 1) ≫ (idn 1 ⊠ swap) := by
    have e := swap_natural (w : Hom R 1 2)
    rw [swaps_one] at e
    conv_rhs => rw [← c_swap, Category.assoc, ← Category.assoc swap, ← e]
    simp only [Category.assoc]
    rw [swaps_two_inv, Category.comp_id]
  have h3 : ((m ⊠ idn 2) ≫ (swap ⊠ idn 1) ≫ (idn 1 ⊠ swap) : Hom R 4 3)
      = braid 2 2 ≫ (idn 2 ⊠ m) := by
    have e := tensor_swaps (idn 2 : Hom R 2 2) (m : Hom R 2 1)
    have e' := congrArg (braid 2 2 ≫ ·) e
    beta_reduce at e'
    have bb := braid_braid (R := R) 2 2
    rw [reassoc_of% bb] at e'
    rw [← e']
    simp only [Category.assoc]
    rw [swaps_two_inv, Category.comp_id]
  have h2 := copyW (R := R)
  unfold dbl
  rw [h1, ← reassoc_of% h2]
  simp only [Category.assoc]
  conv_rhs => rw [h3, reassoc_of% (braid22 (R := R)), ← Category.assoc (c ⊠ c), tensor_comp,
    c_swap]


/-- Two tensors of two morphisms, then the swap of the middle blocks of their
outputs: the swap of the middle blocks of their inputs, then the tensor of the
first two and of the last two. -/
theorem tensor_tensor_perm {i₁ i₂ j₁ j₂ k k' n n' : ℕ} (a : Hom R i₁ k) (b : Hom R j₁ n)
    (a' : Hom R i₂ k') (b' : Hom R j₂ n') :
    ((a ⊠ b) ⊠ (a' ⊠ b'))
        ≫ tensor (tensor (idn k) (braid n k') rfl rfl) (idn n')
          (by omega : k + n + (k' + n') = k + (n + k') + n') rfl
      = tensor (tensor (idn i₁) (braid j₁ i₂) rfl rfl) (idn j₂)
          (by omega : i₁ + j₁ + (i₂ + j₂) = i₁ + (j₁ + i₂) + j₂) rfl
        ≫ tensor (a ⊠ a') (b ⊠ b') (by omega) (by omega) := by
  rw [tensor_assoc' (a ⊠ b) a' b', tensor_assoc a b a',
    tensor_left_retype a (b ⊠ a') b' (I'' := i₁ + (j₁ + i₂)) (J'' := k + (n + k')) _ _ _ _ rfl rfl,
    tensor_comp, tensor_comp, braid_natural_both b a', Category.comp_id, Category.comp_id]
  conv_rhs =>
    rw [tensor_assoc' (a ⊠ a') b b', tensor_assoc a a' b,
      tensor_left_retype a (a' ⊠ b) b' (I'' := i₁ + (i₂ + j₁)) (J'' := k + (k' + n)) _ _ _ _
        rfl rfl,
      tensor_comp, tensor_comp, Category.id_comp, Category.id_comp]

/-- The merge of two tensors merges the first factors and the second factors. -/
theorem pair_tensor {i₁ i₂ j₁ j₂ k n A B T : ℕ} (a : Hom R i₁ k) (b : Hom R j₁ n)
    (a' : Hom R i₂ k) (b' : Hom R j₂ n) (hA : A = i₁ + j₁) (hB : B = i₂ + j₂) (hT : T = k + n) :
    pair (tensor a b hA hT) (tensor a' b' hB hT)
      = tensor (tensor (idn i₁) (braid j₁ i₂) rfl rfl) (idn j₂) (by omega) rfl
        ≫ tensor (pair a a') (pair b b')
          (by omega : i₁ + (i₂ + j₁) + j₂ = i₁ + i₂ + (j₁ + j₂)) hT := by
  subst hA hB hT
  unfold pair
  rw [merge_add k n rfl, ← Category.assoc, tensor_tensor_perm, Category.assoc, tensor_comp]

/-- The sum of two morphisms is commutative. -/
theorem plus_comm {n : ℕ} (a b : Hom R 1 n) : plus a b = plus b a := by
  show w ≫ pair a b = w ≫ pair b a
  rw [← pair_swap a b, ← Category.assoc, w_swap]

/-- A fork, then a copy of the control of its `|0⟩` branch: the legs of `w` with
a copy of each. -/
theorem fork_copy :
    (fork ≫ (idn 1 ⊠ (swap ≫ (idn 1 ⊠ c) ≫ (swap ⊠ idn 1))) : Hom R 1 4) = dbl := by
  have e := swap_natural (c : Hom R 1 2)
  rw [swaps_one] at e
  have h1 : ((idn 1 ⊠ c) ≫ (swap ⊠ idn 1) ≫ (idn 1 ⊠ swap) : Hom R 2 3) = swap ≫ (c ⊠ idn 1) := by
    have e' := congrArg (fun t => swap ≫ t ≫ (swap ⊠ idn 1) ≫ (idn 1 ⊠ swap)) e
    beta_reduce at e'
    simp only [Category.assoc] at e'
    rw [swaps_two_inv, Category.comp_id, ← Category.assoc swap swap, swapSwap,
      Category.id_comp] at e'
    exact e'.symm
  unfold fork dbl
  rw [← whiskerLeft_comp, ← whiskerLeft_comp]
  simp only [Category.assoc]
  rw [reassoc_of% h1, ← Category.assoc w swap, w_swap, tensor_assoc' (idn 1) (idn 1) c, ← id2,
    ← Category.assoc (c ⊠ idn 1 : Hom R 2 3), left_right, tensor_assoc' (idn 1) swap (idn 1)]

/-- `w` beside a morphism, as a node: `|0⟩` on the first wire with a copy of the
control on the second, or the converse, `|1⟩ ↦ (|01⟩ + |10⟩) ⊗ y|1⟩`. -/
def wNode {n : ℕ} (y : Hom R 1 n) : Hom R 1 (n + 1 + 1) :=
  plus (zeroCons (copyCons y)) (copyCons (zeroCons y))

/-- `w` beside a morphism, on two copies of the input. -/
def wCons {n : ℕ} (y : Hom R 1 n) : Hom R 1 (n + 1 + 1) :=
  c ≫ tensor w y rfl (by omega)

/-- The merge of two copies of a morphism, one on a copy of each leg of `w`, is
the node of `w` beside it. -/
theorem dbl_pair {n : ℕ} (y : Hom R 1 n) (h : n + 1 + 1 = 2 + n) :
    dbl ≫ tensor (idn 2) (pair y y) rfl h = wNode y := by
  unfold wNode
  rw [plus_cons, ← pair_swap (copyCons y) (zeroCons y), pair_zeroCons_copyCons,
    ← fork_copy]
  have e : swap ≫ (idn 1 ⊠ c) ≫ (swap ⊠ idn 1) ≫ tensor (idn 1) (pair y y) rfl (Nat.add_comm n 1)
      = (swap ≫ (idn 1 ⊠ c) ≫ (swap ⊠ idn 1))
        ≫ tensor (idn 1) (pair y y) rfl (Nat.add_comm n 1) := by
    simp only [Category.assoc]
  conv_rhs => rw [e, tensor_idn_comp, tensor_assoc' (idn 1) (idn 1) (pair y y), ← id2]
  rw [Category.assoc]

/-- The node of `w` beside a sum is the sum of the nodes: the medial law. -/
theorem wNode_plus {n : ℕ} (u v : Hom R 1 n) : wNode (plus u v) = plus (wNode u) (wNode v) := by
  unfold wNode
  rw [← plus_copyCons, ← plus_zeroCons, ← plus_zeroCons, ← plus_copyCons, plus_medial]

/-- The node of `w` beside a copy branch is the copy branch of the node, its
first wire moved to the third place. -/
theorem wNode_copyCons {n : ℕ} (b : Hom R 1 n) (h : n + 1 + 1 + 1 = 2 + (n + 1))
    (h' : n + 1 + 1 = 2 + n) :
    copyCons (wNode b) ≫ tensor swap (idn (n + 1)) h h
        ≫ tensor (idn 1) (tensor swap (idn n) h' h') (Nat.add_comm (n + 1 + 1) 1)
          (Nat.add_comm (n + 1 + 1) 1)
      = wNode (copyCons b) := by
  unfold wNode
  rw [← plus_copyCons, ← Category.assoc,
    (mergeHom_swap.tensor (mergeHom_idn (n + 1)) h h).plus, copyCons_zeroCons_swap,
    copyCons_copyCons_swap,
    ((mergeHom_idn 1).tensor (mergeHom_swap.tensor (mergeHom_idn n) h' h')
      (Nat.add_comm (n + 1 + 1) 1) (Nat.add_comm (n + 1 + 1) 1)).plus,
    zeroCons_comp, copyCons_comp, copyCons_copyCons_swap, copyCons_zeroCons_swap]

/-- For an additive morphism, the node of `w` beside it is `w` beside it. -/
theorem Additive.wNode {n : ℕ} {y : Hom R 1 n} (H : Additive y) : wNode y = wCons y := by
  have h : n + 1 + 1 = 2 + n := by omega
  unfold Additive at H
  unfold wCons
  rw [← dbl_pair y h, ← cast_tensor (idn 2) (pair y y) rfl rfl rfl h.symm, comp_cast, H,
    ← comp_cast, cast_tensor]

/-- A morphism is additive when the node of `w` beside it is `w` beside it. -/
theorem additive_of_wNode {n : ℕ} {y : Hom R 1 n} (H : wNode y = wCons y) : Additive y := by
  have h : n + 1 + 1 = 2 + n := by omega
  unfold wCons at H
  rw [← dbl_pair y h] at H
  have H' := congrArg (cast rfl h) H
  rw [← comp_cast, ← comp_cast, cast_tensor, cast_tensor] at H'
  exact H'

/-- A morphism to two wires moves in front of a wire. -/
theorem swap_one_two (f : Hom R 1 2) :
    ((idn 1 ⊠ f) ≫ (swap ⊠ idn 1) ≫ (idn 1 ⊠ swap) : Hom R 2 3) = swap ≫ (f ⊠ idn 1) := by
  have e := swap_natural f
  rw [swaps_one] at e
  have e' := congrArg (fun t => swap ≫ t ≫ (swap ⊠ idn 1) ≫ (idn 1 ⊠ swap)) e
  beta_reduce at e'
  simp only [Category.assoc] at e'
  rw [swaps_two_inv, Category.comp_id, ← Category.assoc swap swap, swapSwap,
    Category.id_comp] at e'
  exact e'.symm

/-- `w` beside a copy branch is the copy branch of `w` beside it, its first wire
moved to the third place. -/
theorem wCons_copyCons {n : ℕ} (b : Hom R 1 n) (h : n + 1 + 1 + 1 = 2 + (n + 1))
    (h' : n + 1 + 1 = 2 + n) :
    copyCons (wCons b) ≫ tensor swap (idn (n + 1)) h h
        ≫ tensor (idn 1) (tensor swap (idn n) h' h') (Nat.add_comm (n + 1 + 1) 1)
          (Nat.add_comm (n + 1 + 1) 1)
      = wCons (copyCons b) := by
  have hs : (tensor swap (idn (n + 1)) h h : Hom R (n + 1 + 1 + 1) (n + 1 + 1 + 1))
      = tensor (swap ⊠ idn 1) (idn n) (by omega) (by omega) := by
    rw [tensor_congr_idn (Nat.add_comm n 1) (swap : Hom R 2 2),
      tensor_idn_add 1 n (swap : Hom R 2 2)]
  unfold wCons copyCons
  rw [hs, tensor_assoc' (idn 1) swap (idn n), tensor_idn_comp, tensor_assoc' (idn 1) w b,
    tensor_split_right w c]
  have h3 : (c ≫ (idn 1 ⊠ c) ≫ (swap ⊠ idn 1) : Hom R 1 3) = c ≫ (idn 1 ⊠ c) := by
    rw [← Category.assoc]
    exact c3_swap'
  simp only [Category.assoc]
  rw [tensor_comp_assoc, tensor_comp, Category.comp_id, Category.comp_id, Category.assoc,
    swap_one_two w, tensor_split_left swap, reassoc_of% h3, tensor_assoc' w (idn 1) b]

/-- The merge of `w` on a copy of each leg of a `w` is `w` on a copy of the
input. -/
def PairW (R : Type u) [CommRing R] : Prop :=
  (dbl ≫ (pair w w ⊠ idn 2) : Hom R 1 4) = c ≫ (w ⊠ w)

/-- The merge of two blocks of two wires. -/
theorem merge_two :
    (merge 2 : Hom R (2 + 2) 2) = ((idn 1 ⊠ swap) ⊠ idn 1) ≫ (m ⊠ m) := by
  rw [merge_add 1 1 rfl, merge_one, braid_one, swaps_one]

/-- The four legs of `w` then `w` on each leg: the inner two are the legs of one
`w`, by coassociativity. -/
theorem w4_mid : (w ≫ (w ⊠ w) : Hom R 1 4) = w ≫ (idn 1 ⊠ (w ≫ (w ⊠ idn 1))) := by
  rw [← left_right w w, ← Category.assoc, w_coassoc, Category.assoc, id2,
    tensor_assoc (idn 1) (idn 1) w, whiskerLeft_comp, ← w_coassoc]

/-- A copy of the first of two wires merged with the second. -/
def lam : Hom R 2 2 := (c ⊠ idn 1) ≫ (idn 1 ⊠ swap) ≫ (m ⊠ idn 1)

/-- A copy of the second of two wires merged with the first. -/
def rho : Hom R 2 2 := (idn 1 ⊠ c) ≫ (swap ⊠ idn 1) ≫ (idn 1 ⊠ m)

/-- A copy then `w` on its second output is `w` then a copy of its second leg
merged into the first: `copyW` read backwards. -/
theorem cw1 : (c ≫ (idn 1 ⊠ w) : Hom R 1 3) = w ≫ (idn 1 ⊠ c) ≫ (lam ⊠ idn 1) := by
  have hL : ((idn 1 ⊠ c) ≫ (lam ⊠ idn 1) : Hom R 2 3)
      = (c ⊠ c) ≫ ((idn 1 ⊠ swap) ⊠ idn 1) ≫ (m ⊠ idn 2) := by
    unfold lam
    rw [← whiskerRight_comp, ← whiskerRight_comp, tensor_assoc c (idn 1) (idn 1),
      tensor_assoc m (idn 1) (idn 1), ← id2, ← Category.assoc, right_left]
  rw [hL, copyW]

/-- A copy then `w` on its first output is `w` then a copy of its first leg
merged into the second: `copyW'` read backwards. -/
theorem cw2 : (c ≫ (w ⊠ idn 1) : Hom R 1 3) = w ≫ (c ⊠ idn 1) ≫ (idn 1 ⊠ rho) := by
  have hR : ((c ⊠ idn 1) ≫ (idn 1 ⊠ rho) : Hom R 2 3)
      = (c ⊠ c) ≫ ((idn 1 ⊠ swap) ⊠ idn 1) ≫ (idn 2 ⊠ m) := by
    unfold rho
    rw [← whiskerLeft_comp, ← whiskerLeft_comp, tensor_assoc' (idn 1) (idn 1) c,
      tensor_assoc' (idn 1) swap (idn 1), tensor_assoc' (idn 1) (idn 1) m, ← id2,
      ← Category.assoc, left_right]
  have h := copyW' (R := R)
  unfold dbl at h
  simp only [Category.assoc] at h
  rw [hR, h]

/-- A morphism on the middle two of six wires, bracketed in two ways. -/
theorem mid_assoc (Q : Hom R 2 2) :
    ((idn 1 ⊠ ((idn 1 ⊠ Q) ⊠ idn 1)) ⊠ idn 1 : Hom R 6 6) = (idn 2 ⊠ Q) ⊠ idn 2 := by
  rw [tensor_assoc' (idn 1) (idn 1 ⊠ Q) (idn 1), tensor_assoc' (idn 1) (idn 1) Q, ← id2,
    tensor_assoc (idn 2 ⊠ Q) (idn 1) (idn 1), ← id2]

/-- Two morphisms on the middle two of four wires, bracketed in two ways. -/
theorem outer_assoc (f g : Hom R 1 2) :
    ((idn 1 ⊠ (f ⊠ g)) ⊠ idn 1 : Hom R 4 6) = (idn 1 ⊠ f) ⊠ (g ⊠ idn 1) := by
  rw [tensor_assoc' (idn 1) f g, tensor_assoc (idn 1 ⊠ f) g (idn 1)]

/-- A morphism on the middle two of six wires commutes with morphisms on the
first two and on the last two. -/
theorem comm_mid (L P Q : Hom R 2 2) :
    ((L ⊠ idn 1) ⊠ (idn 1 ⊠ P)) ≫ ((idn 1 ⊠ ((idn 1 ⊠ Q) ⊠ idn 1)) ⊠ idn 1)
      = ((idn 1 ⊠ ((idn 1 ⊠ Q) ⊠ idn 1)) ⊠ idn 1) ≫ ((L ⊠ idn 1) ⊠ (idn 1 ⊠ P)) := by
  have e : ((L ⊠ idn 1) ⊠ (idn 1 ⊠ P) : Hom R 6 6) = (L ⊠ idn 2) ⊠ P := by
    rw [tensor_assoc' (L ⊠ idn 1) (idn 1) P, tensor_assoc L (idn 1) (idn 1), ← id2]
  rw [mid_assoc, e, tensor_comp (L ⊠ idn 2) P (idn 2 ⊠ Q) (idn 2),
    tensor_comp (idn 2 ⊠ Q) (idn 2) (L ⊠ idn 2) P, left_right, right_left, Category.comp_id,
    Category.id_comp]

/-- The legs of `w` with a copy of each, `w` on the inner copies and `Q` between
their inner legs. -/
def legs (Q : Hom R 2 2) : Hom R 1 6 :=
  w ≫ (c ⊠ c) ≫ ((idn 1 ⊠ ((w ⊠ w) ≫ ((idn 1 ⊠ Q) ⊠ idn 1))) ⊠ idn 1)

/-- The inner legs of the two `w` are the legs of one `w`, each with a copy:
the shape of `unx`. -/
theorem legs_eq (Q : Hom R 2 2) :
    legs Q = w ≫ (idn 1 ⊠ (w ≫ ((w ≫ (c ⊠ c) ≫ ((idn 1 ⊠ Q) ⊠ idn 1)) ⊠ idn 1)))
      ≫ ((lam ⊠ idn 1) ⊠ (idn 1 ⊠ rho)) := by
  have e1 : ((c ⊠ c) ≫ ((idn 1 ⊠ (w ⊠ w)) ⊠ idn 1) : Hom R 2 6)
      = (w ⊠ w) ≫ ((idn 1 ⊠ (c ⊠ c)) ⊠ idn 1) ≫ ((lam ⊠ idn 1) ⊠ (idn 1 ⊠ rho)) := by
    rw [outer_assoc w w, outer_assoc c c, tensor_comp, cw1, cw2, tensor_comp, tensor_comp]
  have e2 : ((idn 1 ⊠ (c ⊠ c)) ⊠ idn 1) ≫ ((idn 1 ⊠ ((idn 1 ⊠ Q) ⊠ idn 1)) ⊠ idn 1)
      = ((idn 1 ⊠ ((c ⊠ c) ≫ ((idn 1 ⊠ Q) ⊠ idn 1))) ⊠ idn 1 : Hom R 4 6) := by
    rw [whiskerRight_comp, whiskerLeft_comp]
  have e3 : ∀ X : Hom R 2 4, (w ≫ (w ⊠ w) ≫ ((idn 1 ⊠ X) ⊠ idn 1) : Hom R 1 6)
      = w ≫ (idn 1 ⊠ (w ≫ ((w ≫ X) ⊠ idn 1))) := by
    intro X
    rw [← Category.assoc, w4_mid, Category.assoc, tensor_assoc (idn 1) X (idn 1),
      whiskerLeft_comp, Category.assoc, whiskerRight_comp]
  unfold legs
  rw [← whiskerLeft_comp, ← whiskerRight_comp, reassoc_of% e1, comm_mid lam rho Q,
    reassoc_of% e2, reassoc_of% (e3 ((c ⊠ c) ≫ ((idn 1 ⊠ Q) ⊠ idn 1)))]

/-- A crossing between the inner legs of `w` on a copy of each leg of a `w` is a
swap: `unx` between the legs of the legs. -/
theorem sublegs : (legs cross : Hom R 1 6) = legs swap := by
  rw [legs_eq, legs_eq, unx]

/-- `copyW` with the merged copies in the middle. -/
theorem copyW_mid :
    (w ≫ (c ⊠ c) ≫ ((idn 1 ⊠ m) ⊠ idn 1) : Hom R 1 3) = c ≫ (idn 1 ⊠ w) ≫ (swap ⊠ idn 1) := by
  have hm : ((swap ⊠ idn 1) ≫ (idn 1 ⊠ m) : Hom R 3 2) = (idn 1 ⊠ swap) ≫ (m ⊠ idn 1) ≫ swap := by
    have e := swap_natural (m : Hom R 2 1)
    rw [swaps_one, swaps_two, Category.assoc] at e
    rw [e, ← Category.assoc (idn 1 ⊠ swap : Hom R 3 3), whiskerLeft_comp, swapSwap, tensor_id,
      Category.id_comp]
  have e0 : (c ⊠ c : Hom R 2 4) = (c ⊠ c) ≫ (swap ⊠ idn 2) := by
    rw [tensor_comp, c_swap, Category.comp_id]
  have e1 : ((swap ⊠ idn 2) ≫ ((idn 1 ⊠ m) ⊠ idn 1) : Hom R 4 3)
      = ((idn 1 ⊠ swap) ⊠ idn 1) ≫ (m ⊠ idn 2) ≫ (swap ⊠ idn 1) := by
    rw [id2, tensor_assoc' (swap : Hom R 2 2) (idn 1) (idn 1), tensor_assoc' m (idn 1) (idn 1),
      whiskerRight_comp, hm, ← whiskerRight_comp, ← whiskerRight_comp]
  have cW := copyW (R := R)
  conv_lhs => rw [e0]
  simp only [Category.assoc]
  rw [e1, reassoc_of% cW]

/-- The merge of `w` on the inner copies of the legs of a `w`, between the outer
copies: `nat^m_w`, its crossing a swap by `sublegs`. -/
theorem pairW_mid :
    (w ≫ (c ⊠ c) ≫ ((idn 1 ⊠ pair w w) ⊠ idn 1) : Hom R 1 4)
      = c ≫ (idn 1 ⊠ w) ≫ (swap ⊠ idn 1) ≫ ((idn 1 ⊠ w) ⊠ idn 1) := by
  have hp : (pair w w : Hom R (1 + 1) 2) = ((w ⊠ w) ≫ ((idn 1 ⊠ swap) ⊠ idn 1)) ≫ (m ⊠ m) := by
    unfold pair
    rw [merge_two, Category.assoc]
  have key : ∀ Q : Hom R 2 2,
      (w ≫ (c ⊠ c) ≫ ((idn 1 ⊠ (((w ⊠ w) ≫ ((idn 1 ⊠ Q) ⊠ idn 1)) ≫ (m ⊠ m))) ⊠ idn 1)
        : Hom R 1 4) = legs Q ≫ ((idn 1 ⊠ (m ⊠ m)) ⊠ idn 1) := by
    intro Q
    unfold legs
    conv_lhs => rw [← whiskerLeft_comp, ← whiskerRight_comp]
    simp only [Category.assoc]
  rw [hp, key swap, ← sublegs, ← key cross, Category.assoc, natMW, ← whiskerLeft_comp,
    ← whiskerRight_comp, reassoc_of% (copyW_mid (R := R))]

/-- A morphism on two wires moves in front of a wire. -/
theorem two_past_one (P : Hom R 2 2) :
    ((idn 1 ⊠ P) ≫ (swap ⊠ idn 1) ≫ (idn 1 ⊠ swap) : Hom R 3 3)
      = (swap ⊠ idn 1) ≫ (idn 1 ⊠ swap) ≫ (P ⊠ idn 1) := by
  have h := braid_natural_right 1 P
  rw [braid_two, swaps_one, Category.assoc] at h
  exact h

/-- The merge of `w` on a copy of each leg of a `w` is `w` on a copy of the
input: `w` is additive. -/
theorem pairW : PairW R := by
  have e0 : (c ⊠ c : Hom R 2 4) = (c ⊠ c) ≫ (swap ⊠ idn 2) := by
    rw [tensor_comp, c_swap, Category.comp_id]
  have e1 : ∀ P : Hom R 2 2, ((swap ⊠ idn 2) ≫ ((idn 1 ⊠ swap) ⊠ idn 1) ≫ (P ⊠ idn 2) : Hom R 4 4)
      = ((idn 1 ⊠ P) ⊠ idn 1) ≫ (((swap ⊠ idn 1) ≫ (idn 1 ⊠ swap)) ⊠ idn 1) := by
    intro P
    conv_rhs => rw [whiskerRight_comp, two_past_one]
    rw [id2, tensor_assoc' (swap : Hom R 2 2) (idn 1) (idn 1), tensor_assoc' P (idn 1) (idn 1),
      whiskerRight_comp, whiskerRight_comp]
  have e2 : ((swap ⊠ idn 1) ≫ ((idn 1 ⊠ w) ⊠ idn 1)
        ≫ (((swap ⊠ idn 1) ≫ (idn 1 ⊠ swap)) ⊠ idn 1) : Hom R 3 4) = w ⊠ idn 2 := by
    rw [whiskerRight_comp, whiskerRight_comp, swap_one_two w, ← Category.assoc, swapSwap,
      Category.id_comp, tensor_assoc w (idn 1) (idn 1), ← id2]
  unfold PairW dbl
  conv_lhs => rw [e0]
  simp only [Category.assoc]
  rw [e1, reassoc_of% (pairW_mid (R := R)), e2, right_left]

/-- `w` beside a sum is the sum of `w` beside each. -/
theorem wCons_plus {n : ℕ} (u v : Hom R 1 n) :
    plus (wCons u) (wCons v) = wCons (plus u v) := by
  have h : n + 1 + 1 = 2 + n := by omega
  have e1 : tensor (pair w w) (pair u v) (by omega : 1 + (1 + 1) + 1 = 1 + 1 + (1 + 1)) h
      = (pair w w ⊠ idn 2) ≫ tensor (idn 2) (pair u v) rfl h := by
    rw [tensor_comp, Category.comp_id, Category.id_comp]
  have e2 : (w ⊠ w) ≫ tensor (idn 2) (pair u v) rfl h = tensor w (plus u v) rfl h := by
    rw [tensor_comp, Category.comp_id]
    rfl
  unfold wCons
  have hX' : w ≫ (c ⊠ c) ≫ ((idn 1 ⊠ swap) ⊠ idn 1) ≫ (pair w w ⊠ idn 2)
      = (c ≫ (w ⊠ w) : Hom R 1 4) := by
    have := pairW (R := R)
    unfold PairW dbl at this
    simpa only [Category.assoc] using this
  rw [plus_eq_pair, pair_precomp, pair_tensor w u w v rfl rfl h, braid_one, swaps_one, e1,
    reassoc_of% hX', e2]

/-- A controlled state is additive on the legs of `w`. -/
theorem Ctrl.additive {n : ℕ} {y : Hom R 1 n} (hy : Ctrl y) : Additive y := by
  induction hy with
  | zero r => exact additive_zero r
  | @succ n a b _ _ iha ihb =>
    apply additive_of_wNode
    rw [wNode_plus, iha.zeroCons.wNode, ← wNode_copyCons b (by omega) (by omega), ihb.wNode,
      wCons_copyCons, wCons_plus]

end Hom

end DisCoLean.ZW
