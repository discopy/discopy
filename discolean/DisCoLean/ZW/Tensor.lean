import DisCoLean.ZW.Additive

/-!
# The tensor of two controlled states

The tensor of two controlled states under one control, `c ≫ (a ⊠ y)`, is a
controlled state, `Ctrl.tensor`: by induction on `a`, since the tensor with an
additive `y` distributes over the sum of the two branches of a node
(`tensor_plus`). So the tensor of two states in normal form is one,
`St.tensor`, and the states in normal form are closed under any generator that
is itself a state in normal form, applied at any position
(`closedUnder_of_St`).
-/

namespace DisCoLean.ZW

universe u

open CategoryTheory

variable {R : Type u} [CommRing R]

namespace Hom

variable {i j k l p q i' j' N K I J : ℕ}

/-- The tensor with an additive morphism distributes over a sum. -/
theorem tensor_plus {k n : ℕ} {y : Hom R 1 n} (hy : Additive y) (u v : Hom R 1 k)
    (hK : K = k + n) :
    c ≫ tensor (plus u v) y rfl hK
      = plus (c ≫ tensor u y rfl hK) (c ≫ tensor v y rfl hK) := by
  subst hK
  have e1 : tensor (pair u v) (pair y y) (by omega : 1 + (1 + 1) + 1 = 1 + 1 + (1 + 1)) rfl
      = tensor (idn 2) (pair y y) rfl rfl ≫ tensor (pair u v) (idn n) rfl rfl := by
    rw [tensor_comp, Category.comp_id, Category.id_comp]
  have e2 : (w ⊠ y) ≫ tensor (pair u v) (idn n) rfl rfl = plus u v ⊠ y := by
    rw [tensor_comp, Category.comp_id]
    rfl
  have hy' : w ≫ (c ⊠ c) ≫ ((idn 1 ⊠ swap) ⊠ idn 1) ≫ tensor (idn 2) (pair y y) rfl rfl
      = c ≫ (w ⊠ y) := by
    have := hy
    unfold Additive dbl at this
    simpa only [Category.assoc] using this
  conv_rhs =>
    rw [plus_eq_pair, pair_precomp, pair_tensor u y v y rfl rfl rfl, braid_one, swaps_one, e1,
      reassoc_of% hy', e2]

/-- A state beside a morphism is the morphism then the state beside its
outputs. -/
theorem state_cons {k n : ℕ} (s : Hom R 0 k) (f : Hom R p n) (h1 : n = 0 + n) (h2 : K = k + n)
    (hp : p = 0 + p) : f ≫ tensor s (idn n) h1 h2 = tensor s f hp h2 := by
  conv_lhs => arg 1; rw [← unit_tensor f hp h1]
  rw [tensor_comp, Category.id_comp, Category.comp_id]

/-- A controlled state on no wire beside a morphism, under one control, is its
label before the morphism. -/
theorem tensor_zero (r : R) {n : ℕ} (y : Hom R 1 n) :
    c ≫ tensor (label r ≫ discardZ) y rfl (Nat.zero_add n).symm = label r ≫ y := by
  have e : tensor (label r ≫ discardZ) y rfl (Nat.zero_add n).symm
      = (label r ⊠ idn 1) ≫ (discardZ ⊠ idn 1) ≫ y := by
    rw [effect_left discardZ y, tensor_comp, Category.id_comp]
  rw [e, ← Category.assoc c, phR, Category.assoc, ← Category.assoc c, unCoZL, Category.id_comp]

/-- A `|0⟩` branch beside a morphism, under one control. -/
theorem zeroCons_tensor {k n : ℕ} (a : Hom R 1 k) (y : Hom R 1 n) (hK : k + n + 1 = k + 1 + n) :
    c ≫ tensor (zeroCons a) y rfl hK = zeroCons (c ≫ tensor a y rfl rfl) := by
  unfold zeroCons
  rw [← cons_unit (c ≫ tensor a y rfl rfl) (Nat.zero_add 1).symm, Category.assoc,
    cons_unit (tensor a y rfl rfl) (Nat.zero_add (1 + 1)).symm,
    tensor_assoc_gen unitW a y _ _ _ _ rfl rfl]

/-- A copy branch beside a morphism, under one control. -/
theorem copyCons_tensor {k n : ℕ} (a : Hom R 1 k) (y : Hom R 1 n) (hK : k + n + 1 = k + 1 + n) :
    c ≫ tensor (copyCons a) y rfl hK = copyCons (c ≫ tensor a y rfl rfl) := by
  unfold copyCons
  rw [tensor_split_left c, tensor_assoc_gen (idn 1) a y _ _ _ _ rfl rfl, c_coassoc_assoc,
    tensor_idn_comp]

/-- The tensor of two controlled states under one control is a controlled
state. -/
theorem Ctrl.tensor {k n : ℕ} {a : Hom R 1 k} {y : Hom R 1 n} (ha : Ctrl a)
    (hy : Ctrl y) : ∀ {K : ℕ} (hK : K = k + n), Ctrl (c ≫ Hom.tensor a y rfl hK) := by
  induction ha with
  | zero r =>
    intro K hK
    obtain rfl : K = n := by omega
    rw [tensor_zero]
    exact hy.label r
  | @succ k a0 a1 _ _ ih0 ih1 =>
    intro K hK
    obtain rfl : K = k + n + 1 := by omega
    rw [tensor_plus hy.additive, zeroCons_tensor, copyCons_tensor]
    exact Ctrl.succ (ih0 rfl) (ih1 rfl)

/-- The tensor of two states in normal form is a state in normal form. -/
theorem St.tensor {s : Hom R 0 p} {t : Hom R 0 q} (hs : St s) (ht : St t)
    (hK : K = p + q) : St (Hom.tensor s t rfl hK) := by
  obtain ⟨a, ha, rfl⟩ := hs
  obtain ⟨b, hb, rfl⟩ := ht
  refine ⟨_, ha.tensor hb hK, ?_⟩
  rw [← Category.assoc, one_c, tensor_comp]

/-- The states in normal form are closed under the composites of swaps. -/
theorem St.perm {L : Hom R p q} (hL : Perm L) {s : Hom R 0 p} (hs : St s) : St (s ≫ L) := by
  obtain ⟨a, ha, rfl⟩ := hs
  exact ⟨_, ha.perm hL, Category.assoc _ _ _⟩

/-- The states in normal form are closed under a layer of a morphism once they
are closed under it on their first wires. -/
theorem St.layer_of_head {g : Hom R i j}
    (H : ∀ (b : ℕ) {N K : ℕ} (h1 : N = i + b) (h2 : K = j + b) {s : Hom R 0 N},
      St s → St (s ≫ Hom.tensor g (idn b) h1 h2))
    (a b : ℕ) {N K I J : ℕ} (hI : I = a + i) (hJ : J = a + j) (h1 : N = I + b) (h2 : K = J + b)
    {s : Hom R 0 N} (hs : St s) : St (s ≫ Hom.layer a g b hI hJ h1 h2) := by
  subst hI hJ h1 h2
  rw [layer_eq_conj, ← Category.assoc, ← Category.assoc]
  exact St.perm ((perm_braid j a).whiskerRight b _ rfl)
    (H (a + b) _ rfl (St.perm ((perm_braid a i).whiskerRight b rfl rfl) hs))

/-- The states in normal form are closed under a generator that is a state in
normal form. -/
theorem closedUnder_of_St {g : Gen R 0 j} (hg : St (mk (.gen g) : Hom R 0 j)) :
    ClosedUnder g := by
  intro N K I J a b hI hJ h1 h2 s hs
  refine St.layer_of_head ?_ a b hI hJ h1 h2 hs
  intro b N K h1 h2 s hs
  obtain rfl : N = b := by omega
  rw [state_cons (mk (.gen g)) s h1 h2 rfl]
  exact St.tensor hg hs h2

end Hom

end DisCoLean.ZW
