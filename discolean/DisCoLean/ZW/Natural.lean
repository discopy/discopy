import DisCoLean.ZW.Sum

/-!
# The merge is natural in swaps

A morphism `L` is a `MergeHom` when merging two blocks of wires then applying
`L` is applying `L` to each block then merging. Such morphisms distribute over
the sum of two controlled states (`MergeHom.plus`), are closed under
composition and tensor (`MergeHom.tensor`, from `merge_add`), and the swap is
one (`mergeHom_swap`): so is a swap at any position (`MergeHom.layer`).

The crossing and the cap are not: a sum of controlled states is a sum only
because each branch sends `|0⟩` to `|0…0⟩`, which the merge does not see.

A swap of the first two wires of a controlled state exchanges its two middle
branches, `plus_cons_cons_swap`: the node is a sum of four terms, the swap
acts on each, and the medial law regroups them.
-/

namespace DisCoLean.ZW

universe u

open CategoryTheory

variable {R : Type u} [CommRing R]

namespace Hom

variable {i j k l i' j' N K I J : ℕ}

/-- Two blocks slide through the swap of their blocks of wires. -/
theorem braid_natural_both (a : Hom R j j') (b : Hom R i i') :
    (a ⊠ b) ≫ braid j' i' = braid j i ≫ (b ⊠ a) := by
  rw [← left_right a b, Category.assoc, braid_natural_right j' b, ← Category.assoc,
    braid_natural a i, Category.assoc, tensor_comp, Category.id_comp, Category.comp_id]

/-- A morphism the merge is natural in: merging two blocks then applying it is
applying it to each block then merging. -/
def MergeHom {n n' : ℕ} (L : Hom R n n') : Prop := merge n ≫ L = (L ⊠ L) ≫ merge n'

/-- The identity is one. -/
theorem mergeHom_idn (n : ℕ) : MergeHom (idn n : Hom R n n) := by
  unfold MergeHom
  rw [Category.comp_id, tensor_id, Category.id_comp]

/-- They compose. -/
theorem MergeHom.comp {n n' n'' : ℕ} {L : Hom R n n'} {L' : Hom R n' n''} (h : MergeHom L)
    (h' : MergeHom L') : MergeHom (L ≫ L') := by
  unfold MergeHom at *
  rw [← Category.assoc, h, Category.assoc, h', ← tensor_comp_assoc]

/-- The merge of two morphisms, then one the merge is natural in. -/
theorem MergeHom.pair {n n' : ℕ} {L : Hom R n n'} (h : MergeHom L) (a : Hom R i n) (b : Hom R j n) :
    pair a b ≫ L = pair (a ≫ L) (b ≫ L) := by
  unfold MergeHom at h
  unfold Hom.pair
  rw [Category.assoc, h, ← tensor_comp_assoc]

/-- The sum of two controlled states, then one the merge is natural in. -/
theorem MergeHom.plus {n n' : ℕ} {L : Hom R n n'} (h : MergeHom L) (a b : Hom R 1 n) :
    Hom.plus a b ≫ L = Hom.plus (a ≫ L) (b ≫ L) := by
  rw [plus_eq_pair, plus_eq_pair, Category.assoc, h.pair]

/-- The permutation of `merge_add` is natural. -/
theorem merge_add_perm {k k' n n' : ℕ} (L : Hom R k k') (L' : Hom R n n') :
    ((L ⊠ L') ⊠ (L ⊠ L'))
        ≫ tensor (tensor (idn k') (braid n' k') rfl rfl) (idn n')
          (by omega : k' + n' + (k' + n') = k' + (n' + k') + n') rfl
      = tensor (tensor (idn k) (braid n k) rfl rfl) (idn n)
          (by omega : k + n + (k + n) = k + (n + k) + n) rfl
        ≫ tensor (L ⊠ L) (L' ⊠ L') (by omega) (by omega) := by
  rw [tensor_assoc' (L ⊠ L') L L', tensor_assoc L L' L,
    tensor_left_retype L (L' ⊠ L) L' (I'' := k + (n + k)) (J'' := k' + (n' + k')) _ _ _ _ rfl rfl,
    tensor_comp, tensor_comp, braid_natural_both L' L, Category.comp_id, Category.comp_id]
  conv_rhs =>
    rw [tensor_assoc' (L ⊠ L) L' L', tensor_assoc L L L',
      tensor_left_retype L (L ⊠ L') L' (I'' := k + (k + n)) (J'' := k' + (k' + n')) _ _ _ _ rfl rfl,
      tensor_comp, tensor_comp, Category.id_comp, Category.id_comp]

/-- The merge is natural in a tensor of two morphisms it is natural in. -/
theorem MergeHom.tensor {k k' n n' : ℕ} {L : Hom R k k'} {L' : Hom R n n'} (h : MergeHom L)
    (h' : MergeHom L') (h1 : N = k + n) (h2 : K = k' + n') : MergeHom (Hom.tensor L L' h1 h2) := by
  subst h1 h2
  unfold MergeHom at *
  rw [merge_add k n rfl, merge_add k' n' rfl, Category.assoc, tensor_comp, h, h',
    ← Category.assoc, merge_add_perm L L', Category.assoc, tensor_comp]

/-- The merge is natural in a layer of a morphism it is natural in. -/
theorem MergeHom.layer {x : Hom R i j} (h : MergeHom x) (a b : ℕ) (hI : I = a + i)
    (hJ : J = a + j) (h1 : N = I + b) (h2 : K = J + b) : MergeHom (layer a x b hI hJ h1 h2) :=
  ((mergeHom_idn a).tensor h hI hJ).tensor (mergeHom_idn b) h1 h2

/-- Swapping the middle two of four wires then the two blocks of two is
swapping each block then the middle two. -/
theorem swap_mid_braid :
    (((idn 1 ⊠ swap) ⊠ idn 1) ≫ braid 2 2 : Hom R 4 4)
      = (swap ⊠ swap) ≫ ((idn 1 ⊠ swap) ⊠ idn 1) := by
  have hb : (braid 2 2 : Hom R 4 4) = ((idn 1 ⊠ swap) ⊠ idn 1) ≫ ((swap ⊠ idn 1) ⊠ idn 1)
      ≫ (idn 1 ⊠ (idn 1 ⊠ swap)) ≫ (idn 1 ⊠ (swap ⊠ idn 1)) := by
    rw [braid_two, swaps_two, tensor_comp_idn, tensor_idn_comp, Category.assoc]
  rw [hb, whiskerRight_comp_assoc, whiskerLeft_comp, swapSwap, tensor_id, tensor_id,
    Category.id_comp, tensor_assoc swap, tensor_id, tensor_assoc' (idn 1) (idn 1) swap, tensor_id,
    left_right_assoc, tensor_assoc' (idn 1) swap (idn 1)]

/-- The merge is natural in the swap. -/
theorem mergeHom_swap : MergeHom (swap : Hom R 2 2) := by
  unfold MergeHom
  have e : (merge 2 : Hom R (2 + 2) 2) = ((idn 1 ⊠ swap) ⊠ idn 1) ≫ (m ⊠ m) := by
    rw [merge_add 1 1 rfl, merge_one, braid_one, swaps_one]
  have hm : ((m ⊠ m) ≫ swap : Hom R (2 + 2) (1 + 1)) = braid 2 2 ≫ (m ⊠ m) := by
    have hb : (swap : Hom R 2 2) = braid 1 1 := by rw [braid_one, swaps_one]
    rw [hb]
    exact braid_natural_both m m
  rw [e, Category.assoc, hm, ← Category.assoc, swap_mid_braid, Category.assoc]

/-- A swap of the first two wires of two `|0⟩` branches is nothing. -/
theorem zeroCons_zeroCons_swap {n : ℕ} (x : Hom R 1 n) (h : n + 1 + 1 = 2 + n) :
    zeroCons (zeroCons x) ≫ tensor swap (idn n) h h = zeroCons (zeroCons x) := by
  unfold zeroCons
  rw [tensor_assoc' unitW unitW x, tensor_comp, natMEtaW, Category.assoc, w_swap, Category.comp_id]

/-- A tail after two wires slides before a swap of the two. -/
theorem tail_swap_slide {n k : ℕ} (x : Hom R k n) (h : N = 2 + n) :
    tensor (idn 2) x rfl h ≫ tensor swap (idn n) h h
      = tensor swap (idn k) rfl rfl ≫ tensor (idn 2) x rfl h := by
  rw [tensor_comp, tensor_comp, Category.id_comp, Category.comp_id, Category.id_comp,
    Category.comp_id]

/-- Two copy branches: the two copies, then the tail. -/
theorem copyCons_copyCons_eq {n : ℕ} (x : Hom R 1 n) (h : n + 1 + 1 = 2 + n) :
    copyCons (copyCons x) = (c ≫ (idn 1 ⊠ c) : Hom R 1 3) ≫ tensor (idn 2) x rfl h := by
  unfold copyCons
  rw [tensor_idn_comp, tensor_assoc' (idn 1) (idn 1) x, tensor_id, Category.assoc]

/-- A `|0⟩` branch of a copy branch: `|0⟩` beside the copy, then the tail. -/
theorem zeroCons_copyCons_eq {n : ℕ} (x : Hom R 1 n) (h : n + 1 + 1 = 2 + n) :
    zeroCons (copyCons x)
      = (tensor unitW c (Nat.zero_add 1).symm rfl : Hom R 1 3) ≫ tensor (idn 2) x rfl h := by
  unfold copyCons zeroCons
  have e : ∀ {K : ℕ} (t : Hom R 2 K) {K' : ℕ} (q : K' = 1 + K),
      tensor unitW (c ≫ t) (Nat.zero_add 1).symm q
        = tensor unitW c (Nat.zero_add 1).symm rfl ≫ tensor (idn 1) t rfl q := by
    intro K t K' q
    rw [tensor_comp, Category.comp_id]
  rw [e, tensor_assoc' (idn 1) (idn 1) x, tensor_id]

/-- A copy branch of a `|0⟩` branch: the copy with `|0⟩` on its second leg,
then the tail. -/
theorem copyCons_zeroCons_eq {n : ℕ} (x : Hom R 1 n) (h : n + 1 + 1 = 2 + n) :
    copyCons (zeroCons x)
      = (c ≫ tensor (idn 1) (tensor unitW (idn 1) (Nat.zero_add 1).symm rfl) rfl rfl : Hom R 1 3)
        ≫ tensor (idn 2) x rfl h := by
  unfold copyCons zeroCons
  have e : tensor unitW x (Nat.zero_add 1).symm (Nat.add_comm n 1)
      = tensor unitW (idn 1) (Nat.zero_add 1).symm rfl
        ≫ tensor (idn 1) x rfl (Nat.add_comm n 1) := by
    rw [tensor_comp, Category.comp_id, Category.id_comp]
  rw [e, tensor_idn_comp, tensor_assoc' (idn 1) (idn 1) x, tensor_id, Category.assoc]

/-- The unit of `m` slides through a swap. -/
theorem unitW_swap :
    (tensor unitW (idn 1) (Nat.zero_add 1).symm rfl ≫ swap : Hom R 1 2)
      = tensor (idn 1) unitW rfl rfl := by
  have h := swap_natural (unitW : Hom R 0 1)
  rw [swaps_one, swaps_zero, Category.id_comp] at h
  exact h

/-- The three copies of `c` are symmetric in the first two. -/
theorem c3_swap' : ((c ≫ (idn 1 ⊠ c) : Hom R 1 3) ≫ (swap ⊠ idn 1)) = c ≫ (idn 1 ⊠ c) := by
  conv_lhs => rw [Category.assoc, ← c_coassoc_assoc, whiskerRight_comp, c_swap]
  rw [c_coassoc]

/-- `|0⟩` beside a copy, swapped, is the copy with `|0⟩` on its second leg. -/
theorem unitW_c_swap :
    ((tensor unitW c (Nat.zero_add 1).symm rfl : Hom R 1 3) ≫ (swap ⊠ idn 1))
      = c ≫ tensor (idn 1) (tensor unitW (idn 1) (Nat.zero_add 1).symm rfl) rfl rfl := by
  have e : (tensor unitW c (Nat.zero_add 1).symm rfl : Hom R 1 3)
      = c ≫ tensor unitW (idn 2) (Nat.zero_add 2).symm rfl := by
    conv_rhs => arg 1; rw [← unit_tensor c (Nat.zero_add 1).symm (Nat.zero_add 2).symm]
    rw [tensor_comp, Category.id_comp, Category.comp_id]
  rw [e, id2, tensor_assoc' unitW (idn 1) (idn 1), Category.assoc, whiskerRight_comp,
    unitW_swap, tensor_assoc (idn 1) unitW (idn 1)]

/-- A swap of the first two wires of two copy branches is nothing. -/
theorem copyCons_copyCons_swap {n : ℕ} (x : Hom R 1 n) (h : n + 1 + 1 = 2 + n) :
    copyCons (copyCons x) ≫ tensor swap (idn n) h h = copyCons (copyCons x) := by
  rw [copyCons_copyCons_eq x h, Category.assoc, tail_swap_slide, ← Category.assoc, c3_swap']

/-- A swap of the first two wires of a `|0⟩` branch of a copy branch. -/
theorem zeroCons_copyCons_swap {n : ℕ} (x : Hom R 1 n) (h : n + 1 + 1 = 2 + n) :
    zeroCons (copyCons x) ≫ tensor swap (idn n) h h = copyCons (zeroCons x) := by
  rw [zeroCons_copyCons_eq x h, copyCons_zeroCons_eq x h, Category.assoc, tail_swap_slide,
    ← Category.assoc, unitW_c_swap]

/-- A swap of the first two wires of a copy branch of a `|0⟩` branch. -/
theorem copyCons_zeroCons_swap {n : ℕ} (x : Hom R 1 n) (h : n + 1 + 1 = 2 + n) :
    copyCons (zeroCons x) ≫ tensor swap (idn n) h h = zeroCons (copyCons x) := by
  rw [← zeroCons_copyCons_swap x h, Category.assoc, tensor_comp, swapSwap, Category.id_comp,
    tensor_id, Category.comp_id]

/-- A swap of the first two wires of a controlled state exchanges its two
middle branches. -/
theorem plus_cons_cons_swap {n : ℕ} (x00 x01 x10 x11 : Hom R 1 n)
    (h : n + 1 + 1 = 2 + n) :
    plus (zeroCons (plus (zeroCons x00) (copyCons x01)))
        (copyCons (plus (zeroCons x10) (copyCons x11))) ≫ tensor swap (idn n) h h
      = plus (zeroCons (plus (zeroCons x00) (copyCons x10)))
          (copyCons (plus (zeroCons x01) (copyCons x11))) := by
  have hS : MergeHom (tensor (swap : Hom R 2 2) (idn n) h h) :=
    mergeHom_swap.tensor (mergeHom_idn n) h h
  rw [← plus_zeroCons, ← plus_copyCons, hS.plus, hS.plus, hS.plus, zeroCons_zeroCons_swap,
    zeroCons_copyCons_swap, copyCons_zeroCons_swap, copyCons_copyCons_swap, plus_medial,
    plus_zeroCons, plus_copyCons]


end Hom
end DisCoLean.ZW
