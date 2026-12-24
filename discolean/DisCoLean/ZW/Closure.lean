import DisCoLean.ZW.Natural

/-!
# The closure of the normal forms under the generators

What `complete_of_closure` asks for, one generator at a time: a generator
applied at any position to a state in normal form is a state in normal form.

A morphism after the first wire of a controlled state acts on the two branches
of its first node, when the merge is natural in it (`Ctrl.shift`). So the
controlled states are closed under a layer of such a morphism once they are
closed under it on their first wires (`Ctrl.layer`), by induction on the
position.

The swap is the first generator: `closedUnder_swap`, from the swap of the first
two wires (`plus_cons_cons_swap`).

The merge is not natural in the other generators, so they go to the front
instead: a layer is its morphism on the first wires between two block swaps
(`layer_eq_conj`), the controlled states are closed under the composites of
swaps (`Ctrl.perm`), hence under a layer of anything they are closed under on
their first wires (`Ctrl.layer_of_head`). The label is the second generator,
`closedUnder_label`: a label on the first wire scales the copy branch of the
first node (`plus_cons_label`).
-/

namespace DisCoLean.ZW

universe u

open CategoryTheory

variable {R : Type u} [CommRing R]

namespace Hom

variable {i j k l p q i' j' N K I J : ℕ}

/-- A morphism on the tail of a `|0⟩` branch. -/
theorem zeroCons_comp {n n' : ℕ} (a : Hom R 1 n) (L : Hom R n n') :
    zeroCons a ≫ tensor (idn 1) L (Nat.add_comm n 1) (Nat.add_comm n' 1) = zeroCons (a ≫ L) := by
  unfold zeroCons
  rw [tensor_comp, Category.comp_id]

/-- A morphism on the tail of a copy branch. -/
theorem copyCons_comp {n n' : ℕ} (b : Hom R 1 n) (L : Hom R n n') :
    copyCons b ≫ tensor (idn 1) L (Nat.add_comm n 1) (Nat.add_comm n' 1) = copyCons (b ≫ L) := by
  unfold copyCons
  rw [Category.assoc, tensor_comp, Category.comp_id]

/-- The controlled states are closed under a morphism after their first wire,
when they are closed under it and the merge is natural in it. -/
theorem Ctrl.shift {n n' : ℕ} {L : Hom R n n'} (hL : MergeHom L)
    (H : ∀ {x : Hom R 1 n}, Ctrl x → Ctrl (x ≫ L)) {x : Hom R 1 (n + 1)} (hx : Ctrl x) :
    Ctrl (x ≫ tensor (idn 1) L (Nat.add_comm n 1) (Nat.add_comm n' 1)) := by
  cases hx with
  | succ ha hb =>
    rw [((mergeHom_idn 1).tensor hL (Nat.add_comm n 1) (Nat.add_comm n' 1)).plus, zeroCons_comp,
      copyCons_comp]
    exact Ctrl.succ (H ha) (H hb)

/-- A layer with one more wire on its left is a layer beside a wire. -/
theorem layer_succ (a : ℕ) (x : Hom R i j) (b : ℕ) (hI : I = a + 1 + i) (hJ : J = a + 1 + j)
    (h1 : N = I + b) (h2 : K = J + b) :
    layer (a + 1) x b hI hJ h1 h2
      = tensor (idn 1) (layer a x b (I := a + i) (J := a + j) (N := a + i + b) (K := a + j + b)
          rfl rfl rfl rfl) (by omega) (by omega) := by
  subst hI hJ h1 h2
  unfold layer
  rw [tensor_idn_congr (Nat.add_comm a 1) x, idn_add_tensor 1 a x,
    tensor_assoc (idn 1) (tensor (idn a) x rfl rfl) (idn b)]

/-- The controlled states are closed under a swap of their first two wires. -/
theorem Ctrl.swap_head {n : ℕ} {x : Hom R 1 (n + 1 + 1)} (hx : Ctrl x)
    (h : n + 1 + 1 = 2 + n) : Ctrl (x ≫ tensor swap (idn n) h h) := by
  cases hx with
  | succ ha hb =>
    cases ha with
    | succ h00 h01 =>
      cases hb with
      | succ h10 h11 =>
        rw [plus_cons_cons_swap]
        exact Ctrl.succ (Ctrl.succ h00 h10) (Ctrl.succ h01 h11)

/-- The controlled states are closed under a layer of a morphism the merge is
natural in, when they are closed under it on their first wires. -/
theorem Ctrl.layer {g : Hom R i j} (hg : MergeHom g)
    (H : ∀ (b : ℕ) {N K : ℕ} (h1 : N = i + b) (h2 : K = j + b) {x : Hom R 1 N},
      Ctrl x → Ctrl (x ≫ tensor g (idn b) h1 h2)) :
    ∀ (a b : ℕ) {N K I J : ℕ} (hI : I = a + i) (hJ : J = a + j) (h1 : N = I + b) (h2 : K = J + b)
      {x : Hom R 1 N}, Ctrl x → Ctrl (x ≫ Hom.layer a g b hI hJ h1 h2)
  | 0, b, N, K, I, J, hI, hJ, h1, h2, x, hx => by
    obtain rfl : I = i := by omega
    obtain rfl : J = j := by omega
    unfold Hom.layer
    rw [unit_tensor]
    exact H b h1 h2 hx
  | a + 1, b, N, K, I, J, hI, hJ, h1, h2, x, hx => by
    obtain rfl : N = a + i + b + 1 := by omega
    obtain rfl : K = a + j + b + 1 := by omega
    rw [layer_succ]
    exact Ctrl.shift (hg.layer a b rfl rfl rfl rfl)
      (fun hy => Ctrl.layer hg H a b rfl rfl rfl rfl hy) hx

/-- The controlled states are closed under a swap at any position. -/
theorem Ctrl.swap (a b : ℕ) {N K I J : ℕ} (hI : I = a + 2) (hJ : J = a + 2)
    (h1 : N = I + b) (h2 : K = J + b) {x : Hom R 1 N} (hx : Ctrl x) :
    Ctrl (x ≫ Hom.layer a swap b hI hJ h1 h2) := by
  refine Ctrl.layer mergeHom_swap ?_ a b hI hJ h1 h2 hx
  intro b N K h1 h2 x hx
  obtain rfl : N = b + 1 + 1 := by omega
  obtain rfl : K = b + 1 + 1 := by omega
  exact hx.swap_head h1

/-- The states in normal form are closed under a swap at any position. -/
theorem closedUnder_swap : ClosedUnder (Gen.swap : Gen R 2 2) := by
  intro N K I J a b hI hJ h1 h2 s hs
  obtain ⟨x, hx, rfl⟩ := hs
  exact ⟨_, hx.swap a b hI hJ h1 h2, Category.assoc _ _ _⟩

/-- The morphisms that are a composite of swaps of two adjacent wires. -/
inductive Perm : {p q : ℕ} → Hom R p q → Prop
  | id (p : ℕ) : Perm (idn p)
  | step {p q k I J : ℕ} {d : Hom R p q} (hd : Perm d) (a b : ℕ) (hI : I = a + 2) (hJ : J = a + 2)
      (h1 : q = I + b) (h2 : k = J + b) : Perm (d ≫ layer a swap b hI hJ h1 h2)

/-- A composite of two is one. -/
theorem Perm.comp {x : Hom R p q} {y : Hom R q k} (hx : Perm x) (hy : Perm y) : Perm (x ≫ y) := by
  induction hy with
  | id => rw [Category.comp_id]; exact hx
  | step _ a b hI hJ h1 h2 ih => rw [← Category.assoc]; exact ih.step a b hI hJ h1 h2

/-- Wires on the left of one make one. -/
theorem Perm.whiskerLeft (e : ℕ) {x : Hom R p q} (hx : Perm x) (hn : N = e + p)
    (hk : K = e + q) : Perm (tensor (idn e) x hn hk) := by
  induction hx generalizing N K with
  | id => subst hn hk; rw [tensor_id rfl]; exact .id _
  | step hd a b hI hJ h1 h2 ih =>
    rw [← Category.id_comp (idn e), ← tensor_comp _ _ _ _ hn rfl hk, whiskerLeft_layer]
    exact (ih hn rfl).step _ _ _ _ _ _

/-- Wires on the right of one make one. -/
theorem Perm.whiskerRight (e : ℕ) {x : Hom R p q} (hx : Perm x) (hn : N = p + e)
    (hk : K = q + e) : Perm (tensor x (idn e) hn hk) := by
  induction hx generalizing N K with
  | id => subst hn hk; rw [tensor_id rfl]; exact .id _
  | step hd a b hI hJ h1 h2 ih =>
    rw [← Category.id_comp (idn e), ← tensor_comp _ _ _ _ hn rfl hk, whiskerRight_layer]
    exact (ih hn rfl).step _ _ _ _ _ _

/-- One with its wire counts restated. -/
theorem Perm.cast {x : Hom R p q} (hx : Perm x) (hp : p = i) (hq : q = j) :
    Perm (Hom.cast hp hq x) := by
  subst hp hq; exact hx

/-- The swap is one. -/
theorem perm_swap : Perm (swap : Hom R 2 2) := by
  have h : (swap : Hom R 2 2) = idn 2 ≫ layer 0 swap 0 (Nat.zero_add 2).symm (Nat.zero_add 2).symm
      rfl rfl := by
    unfold layer
    rw [Category.id_comp, tensor_unit, unit_tensor]
  rw [h]
  exact (Perm.id 2).step 0 0 _ _ _ _

/-- Moving the last wire to the front is one. -/
theorem perm_swaps : (i : ℕ) → Perm (swaps i : Hom R (i + 1) (1 + i))
  | 0 => by rw [swaps_zero]; exact .id 1
  | i + 1 => by
    rw [swaps_succ]
    exact (perm_swap.whiskerLeft i rfl rfl).comp ((perm_swaps i).whiskerRight 1 rfl rfl)

/-- Moving a block in front of another is one. -/
theorem perm_braid (j : ℕ) : (i : ℕ) → Perm (braid j i : Hom R (j + i) (i + j))
  | 0 => by rw [braid_zero]; exact (Perm.id j).cast rfl _
  | i + 1 => by
    rw [braid_succ]
    exact ((perm_swaps j).whiskerRight i _ rfl).comp ((perm_braid j i).whiskerLeft 1 _ _)

/-- The controlled states are closed under the permutations of their wires. -/
theorem Ctrl.perm {L : Hom R p q} (hL : Perm L) {x : Hom R 1 p} (hx : Ctrl x) :
    Ctrl (x ≫ L) := by
  induction hL with
  | id => rw [Category.comp_id]; exact hx
  | step _ a b hI hJ h1 h2 ih => rw [← Category.assoc]; exact ih.swap a b hI hJ h1 h2

/-- A layer is its morphism on the first wires, between two block swaps. -/
theorem layer_eq_conj (a : ℕ) (g : Hom R i j) (b : ℕ) :
    layer a g b (I := a + i) (J := a + j) (N := a + i + b) (K := a + j + b) rfl rfl rfl rfl
      = tensor (braid a i) (idn b) rfl rfl
        ≫ tensor g (idn (a + b)) (by omega : i + a + b = i + (a + b)) rfl
        ≫ tensor (braid j a) (idn b) (by omega : j + (a + b) = j + a + b) rfl := by
  have key : tensor (idn a) g rfl rfl = braid a i ≫ (g ⊠ idn a) ≫ braid j a := by
    rw [braid_natural g a, ← Category.assoc, braid_braid, Category.id_comp]
  unfold layer
  rw [key, tensor_comp_idn, tensor_comp_idn, tensor_assoc g (idn a) (idn b), tensor_id]
  exact comp_mid3 (R := R) _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _

/-- The controlled states are closed under a layer of a morphism once they are
closed under it on their first wires. -/
theorem Ctrl.layer_of_head {g : Hom R i j}
    (H : ∀ (b : ℕ) {N K : ℕ} (h1 : N = i + b) (h2 : K = j + b) {x : Hom R 1 N},
      Ctrl x → Ctrl (x ≫ tensor g (idn b) h1 h2))
    (a b : ℕ) {N K I J : ℕ} (hI : I = a + i) (hJ : J = a + j) (h1 : N = I + b) (h2 : K = J + b)
    {x : Hom R 1 N} (hx : Ctrl x) : Ctrl (x ≫ Hom.layer a g b hI hJ h1 h2) := by
  subst hI hJ h1 h2
  rw [layer_eq_conj, ← Category.assoc, ← Category.assoc]
  exact Ctrl.perm ((perm_braid j a).whiskerRight b _ rfl)
    (H (a + b) _ rfl (Ctrl.perm ((perm_braid a i).whiskerRight b rfl rfl) hx))

/-- A label on the first output of a `fork` is a label on its last: both are
copies of the same leg. -/
theorem fork_label (r : R) :
    (fork ≫ (label r ⊠ idn 2) : Hom R 1 3) = fork ≫ (idn 1 ⊠ (idn 1 ⊠ label r)) := by
  have hA : ((swap ⊠ idn 1) ≫ (label r ⊠ idn 2) : Hom R 3 3)
      = ((idn 1 ⊠ label r) ⊠ idn 1) ≫ (swap ⊠ idn 1) := by
    rw [id2, tensor_assoc' (label r) (idn 1) (idn 1), whiskerRight_comp, whiskerRight_comp,
      swap_nat]
  have hB : ((idn 1 ⊠ c) ≫ ((idn 1 ⊠ label r) ⊠ idn 1) : Hom R 2 3)
      = (idn 1 ⊠ c) ≫ (idn 1 ⊠ (idn 1 ⊠ label r)) := by
    rw [tensor_assoc (idn 1) (label r) (idn 1), whiskerLeft_comp, whiskerLeft_comp, phR, phR']
  have hC : ((idn 1 ⊠ (idn 1 ⊠ label r)) ≫ (swap ⊠ idn 1) : Hom R 3 3)
      = (swap ⊠ idn 1) ≫ (idn 1 ⊠ (idn 1 ⊠ label r)) := by
    rw [tensor_assoc' (idn 1) (idn 1) (label r), ← id2, right_left, left_right]
  unfold fork
  simp only [Category.assoc]
  rw [hA, reassoc_of% hB, hC]

/-- A label on the first wire of a controlled state scales its copy branch. -/
theorem plus_cons_label (r : R) {n : ℕ} (a b : Hom R 1 n) (h : n + 1 = 1 + n) :
    plus (zeroCons a) (copyCons b) ≫ tensor (label r) (idn n) h h
      = plus (zeroCons a) (copyCons (label r ≫ b)) := by
  have hp : pair a (label r ≫ b) = (idn 1 ⊠ label r) ≫ pair a b := by
    rw [← pair_precomp, Category.id_comp]
  have hl : tensor (label r) (pair a b) rfl h
      = (label r ⊠ idn 2) ≫ tensor (idn 1) (pair a b) rfl h := by
    rw [tensor_comp, Category.comp_id, Category.id_comp]
  rw [plus_cons, plus_cons, Category.assoc, tensor_comp, Category.id_comp, Category.comp_id, hl,
    hp, tensor_idn_comp, ← Category.assoc, fork_label, Category.assoc]

/-- The controlled states are closed under a label on their first wire. -/
theorem Ctrl.label_head (r : R) {n : ℕ} {x : Hom R 1 (n + 1)} (hx : Ctrl x) (h : n + 1 = 1 + n) :
    Ctrl (x ≫ tensor (Hom.label r) (idn n) h h) := by
  cases hx with
  | succ ha hb =>
    rw [plus_cons_label]
    exact Ctrl.succ ha (hb.label r)

/-- The states in normal form are closed under a label at any position. -/
theorem closedUnder_label (r : R) : ClosedUnder (Gen.label r : Gen R 1 1) := by
  intro N K I J a b hI hJ h1 h2 s hs
  obtain ⟨x, hx, rfl⟩ := hs
  refine ⟨_, Ctrl.layer_of_head ?_ a b hI hJ h1 h2 hx, Category.assoc _ _ _⟩
  intro b N K h1 h2 x hx
  obtain rfl : N = b + 1 := by omega
  obtain rfl : K = b + 1 := by omega
  exact hx.label_head r h1

end Hom
end DisCoLean.ZW
