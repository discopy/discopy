import DisCoLean.ZW.Rewriting

/-!
# The symmetry of blocks of wires

The rules move one wire through a diagram (`swap_natural`). This file moves a
block of wires through another one, `braid j i`, by recursion on the second
block, and proves what a symmetric monoidal category asks of it: it is natural
in both blocks and `braid i j` undoes it. The merge of two blocks of wires is
then commutative at any arity, `braid_merge`.

The wire counts of a morphism are natural numbers and two of them that are
equal need not be so by definition, e.g. `1 + n` and `n + 1`. `Hom.cast`
restates them, a tensor absorbs a cast of either factor, and `comp_mid`
restates the count between two tensors: this is the bookkeeping the proofs at
variable arity need.
-/

namespace DisCoLean.ZW

universe u

open CategoryTheory

variable {R : Type u} [CommRing R]

namespace Hom

variable {i j k l i' j' N K I J : ℕ}

/-- Whiskering on the left is a functor, whatever the wire counts. -/
theorem tensor_idn_comp (a : Hom R i j) (b : Hom R j k) (h1 : N = l + i) (h2 : K = l + k) :
    tensor (idn l) (a ≫ b) h1 h2 = tensor (idn l) a h1 rfl ≫ tensor (idn l) b rfl h2 := by
  rw [tensor_comp, Category.id_comp]

/-- Whiskering on the right is a functor, whatever the wire counts. -/
theorem tensor_comp_idn (a : Hom R i j) (b : Hom R j k) (h1 : N = i + l) (h2 : K = k + l) :
    tensor (a ≫ b) (idn l) h1 h2 = tensor a (idn l) h1 rfl ≫ tensor b (idn l) rfl h2 := by
  rw [tensor_comp, Category.id_comp]

/-- The last wire moves to the front of two blocks one block at a time. -/
theorem swaps_add (a : ℕ) : (b : ℕ) → (swaps (a + b) : Hom R (a + b + 1) (1 + (a + b)))
    = tensor (idn a) (swaps b) rfl (by omega : a + 1 + b = a + (1 + b))
      ≫ tensor (swaps a) (idn b) rfl (by omega)
  | 0 => by
    have h : (tensor (idn a) (swaps 0) rfl rfl : Hom R (a + 1) (a + 1)) = idn (a + 1) := by
      rw [swaps_zero, tensor_id]
    rw [h, Category.id_comp]
    exact (tensor_unit _).symm
  | b + 1 => by
    have e : (swaps (a + (b + 1)) : Hom R (a + (b + 1) + 1) (1 + (a + (b + 1))))
        = (idn (a + b) ⊠ swap) ≫ (swaps (a + b) ⊠ idn 1) := swaps_succ (a + b)
    rw [e, swaps_add a b, swaps_succ b, tensor_comp_idn, tensor_idn_comp, Category.assoc,
      tensor_assoc (idn a) (swaps b) (idn 1), tensor_assoc (swaps a) (idn b) (idn 1),
      tensor_id, ← tensor_assoc (idn a) (idn b) swap rfl rfl, tensor_id]

/-- A morphism with its wire counts restated. -/
def cast (hi : i = i') (hj : j = j') (x : Hom R i j) : Hom R i' j' := hi ▸ hj ▸ x

/-- Restating nothing is nothing. -/
theorem cast_rfl (x : Hom R i j) : cast rfl rfl x = x := rfl

/-- Restated morphisms compose. -/
theorem cast_comp_cast {k' : ℕ} (hi : i = i') (hj : j = j') (hk : k = k') (x : Hom R i j)
    (y : Hom R j k) : cast hi hj x ≫ cast hj hk y = cast hi hk (x ≫ y) := by
  subst hi hj hk; rfl

/-- A restated codomain after a composite. -/
theorem comp_cast {k' : ℕ} (hk : k = k') (x : Hom R i j) (y : Hom R j k) :
    x ≫ cast rfl hk y = cast rfl hk (x ≫ y) := by
  subst hk; rfl

/-- A restated domain before a composite. -/
theorem cast_comp (hi : i = i') (x : Hom R i j) (y : Hom R j k) :
    cast hi rfl x ≫ y = cast hi rfl (x ≫ y) := by
  subst hi; rfl

/-- A restated wire count between two morphisms moves from one to the other. -/
theorem cast_comp_mid (hj : j = j') (x : Hom R i j) (y : Hom R j' k) :
    cast rfl hj x ≫ y = x ≫ cast hj.symm rfl y := by
  subst hj; rfl

/-- A tensor absorbs the restated wire counts of its left factor. -/
theorem tensor_cast_left (x : Hom R i j) (y : Hom R k l) (hi : i = i') (hj : j = j')
    (h1 : N = i' + k) (h2 : K = j' + l) :
    tensor (cast hi hj x) y h1 h2 = tensor x y (by omega) (by omega) := by
  subst hi hj; rfl

/-- A tensor absorbs the restated wire counts of its right factor. -/
theorem tensor_cast_right (x : Hom R k l) (y : Hom R i j) (hi : i = i') (hj : j = j')
    (h1 : N = k + i') (h2 : K = l + j') :
    tensor x (cast hi hj y) h1 h2 = tensor x y (by omega) (by omega) := by
  subst hi hj; rfl

/-- A tensor absorbs its own restated wire counts. -/
theorem cast_tensor {N' K' : ℕ} (x : Hom R i j) (y : Hom R k l) (h1 : N = i + k) (h2 : K = j + l)
    (hN : N = N') (hK : K = K') :
    cast hN hK (tensor x y h1 h2) = tensor x y (by omega) (by omega) := by
  subst hN hK; rfl

/-- No wire on the left of a morphism restates its wire counts. -/
theorem unit_tensor' (a : Hom R i j) (h1 : N = 0 + i) (h2 : K = 0 + j) :
    tensor (idn 0) a h1 h2 = cast (by omega) (by omega) a := by
  obtain rfl : N = i := by omega
  obtain rfl : K = j := by omega
  exact unit_tensor a h1 h2

/-- No wire on the right of a morphism restates its wire counts. -/
theorem tensor_unit' (a : Hom R i j) (h1 : N = i + 0) (h2 : K = j + 0) :
    tensor a (idn 0) h1 h2 = cast h1.symm h2.symm a := by
  obtain rfl : N = i := h1
  obtain rfl : K = j := h2
  exact tensor_unit a

/-- The identity in a tensor, with its number of wires restated. -/
theorem tensor_idn_congr {a b : ℕ} (hab : a = b) (f : Hom R k l) (h1 : N = a + k)
    (h2 : K = a + l) : tensor (idn a) f h1 h2 = tensor (idn b) f (by omega) (by omega) := by
  subst hab; rfl

/-- The identity on the right of a tensor, with its number of wires restated. -/
theorem tensor_congr_idn {a b : ℕ} (hab : a = b) (f : Hom R k l) (h1 : N = k + a)
    (h2 : K = l + a) : tensor f (idn a) h1 h2 = tensor f (idn b) (by omega) (by omega) := by
  subst hab; rfl

/-- Wires on the left of wires on the left. -/
theorem idn_add_tensor (a b : ℕ) (f : Hom R k l) (h1 : N = a + b + k) (h2 : K = a + b + l) :
    tensor (idn (a + b)) f h1 h2
      = tensor (idn a) (tensor (idn b) f rfl rfl) (by omega) (by omega) := by
  rw [tensor_assoc' (idn a) (idn b) f rfl rfl, tensor_id]

/-- Wires on the right of wires on the right. -/
theorem tensor_idn_add (a b : ℕ) (f : Hom R k l) (h1 : N = k + (a + b)) (h2 : K = l + (a + b)) :
    tensor f (idn (a + b)) h1 h2
      = tensor (tensor f (idn a) rfl rfl) (idn b) (by omega) (by omega) := by
  rw [tensor_assoc f (idn a) (idn b) rfl rfl, tensor_id]

/-- Moving a block of `i` wires in front of a block of `j` wires. -/
def braid (j : ℕ) : (i : ℕ) → Hom R (j + i) (i + j)
  | 0 => cast rfl (Nat.zero_add j).symm (idn j)
  | i + 1 => tensor (swaps j) (idn i) (by omega) rfl
      ≫ tensor (idn 1) (braid j i) (by omega) (by omega)

/-- Moving no wire is nothing. -/
theorem braid_zero (j : ℕ) :
    (braid j 0 : Hom R (j + 0) (0 + j)) = cast rfl (Nat.zero_add j).symm (idn j) := rfl

/-- Moving `i + 1` wires in front: the first one, then the others. -/
theorem braid_succ (j i : ℕ) : (braid j (i + 1) : Hom R (j + (i + 1)) (i + 1 + j))
    = tensor (swaps j) (idn i) (by omega) rfl
      ≫ tensor (idn 1) (braid j i) (by omega) (by omega) := rfl

/-- A block slides through the wires that move in front of it. -/
theorem braid_natural (f : Hom R j j') : (i : ℕ) →
    (f ⊠ idn i) ≫ braid j' i = braid j i ≫ tensor (idn i) f rfl rfl
  | 0 => by
    rw [braid_zero, braid_zero, tensor_unit, unit_tensor' f rfl rfl, comp_cast,
      cast_comp_cast rfl (Nat.zero_add j).symm (Nat.zero_add j').symm, Category.comp_id,
      Category.id_comp]
  | i + 1 => by
    have e1 : (f ⊠ idn (i + 1) : Hom R (j + (i + 1)) (j' + (i + 1)))
        = tensor (f ⊠ idn 1) (idn i) (by omega) (by omega) := by
      rw [tensor_congr_idn (Nat.add_comm i 1), tensor_idn_add]
    have e2 : (tensor (idn (i + 1)) f rfl rfl : Hom R (i + 1 + j) (i + 1 + j'))
        = tensor (idn 1) (tensor (idn i) f rfl rfl) (by omega) (by omega) := by
      rw [tensor_idn_congr (Nat.add_comm i 1), idn_add_tensor]
    rw [braid_succ, braid_succ, e1, e2, tensor_comp_assoc, swap_natural, Category.assoc,
      tensor_comp, Category.id_comp, ← braid_natural f i, Category.id_comp]
    rw [tensor_comp_idn, Category.assoc, tensor_assoc (idn 1) f (idn i) rfl rfl, tensor_comp,
      Category.id_comp]

/-- Restating a wire count as itself is nothing. -/
theorem cast_self (h1 : i = i) (h2 : j = j) (x : Hom R i j) : cast h1 h2 x = x := rfl

/-- Restating twice is restating once. -/
theorem cast_cast {i'' j'' : ℕ} (hi : i = i') (hj : j = j') (hi' : i' = i'') (hj' : j' = j'')
    (x : Hom R i j) : cast hi' hj' (cast hi hj x) = cast (hi.trans hi') (hj.trans hj') x := by
  subst hi hj hi' hj'; rfl

/-- Two morphisms with restated wire counts compose. -/
theorem cast_comp_cast' {j₂ k' : ℕ} (x : Hom R i j) (y : Hom R j₂ k) (hi : i = i') (hj : j = j')
    (hj₂ : j₂ = j') (hk : k = k') :
    cast hi hj x ≫ cast hj₂ hk y = cast hi hk (x ≫ cast (hj₂.trans hj.symm) rfl y) := by
  subst hi hj hj₂ hk; rfl

/-- The tensor of two identities, with its wire counts restated. -/
theorem tensor_id' (h1 : N = i + i') (h2 : K = i + i') :
    (tensor (idn i) (idn i') h1 h2 : Hom R N K) = cast h1.symm h2.symm (idn (i + i')) := by
  subst h1 h2; exact tensor_id rfl

/-- An identity with restated wire counts restates those of what follows. -/
theorem cast_idn_comp (h1 : i = i') (h2 : i = j') (y : Hom R j' k) :
    cast h1 h2 (idn i) ≫ y = cast (h2.symm.trans h1) rfl y := by
  subst h1 h2; exact Category.id_comp _

/-- An identity with restated wire counts restates those of what precedes. -/
theorem comp_cast_idn (x : Hom R i j) (h1 : k = j) (h2 : k = j') :
    x ≫ cast h1 h2 (idn k) = cast rfl (h1.symm.trans h2) x := by
  subst h1 h2; exact Category.comp_id _

/-- The last of `i + 2` wires moves to the front: through all but the first,
then through the first. -/
theorem swaps_succ' (n : ℕ) : (swaps (n + 1) : Hom R (n + 1 + 1) (1 + (n + 1)))
    = tensor (idn 1) (swaps n) (by omega) (by omega : 1 + 1 + n = 1 + (1 + n))
      ≫ tensor swap (idn n) rfl (by omega) := by
  have key : ∀ (m : ℕ) (hm : m = 1 + n), (swaps m : Hom R (m + 1) (1 + m))
      = tensor (idn 1) (swaps n) (by omega) (by omega : 1 + 1 + n = 1 + (1 + n))
        ≫ tensor swap (idn n) rfl (by omega) := by
    intro m hm
    subst hm
    rw [swaps_add 1 n, swaps_one]
  exact key (n + 1) (Nat.add_comm n 1)

/-- The last wire moves to the front, then back. -/
theorem swaps_braid : (n : ℕ) → (swaps n ≫ braid 1 n : Hom R (n + 1) (n + 1)) = idn (n + 1)
  | 0 => by
    show (idn 1 : Hom R 1 1) ≫ idn 1 = idn 1
    exact Category.id_comp _
  | n + 1 => by
    rw [swaps_succ', braid_succ, swaps_one, Category.assoc, tensor_comp_assoc, swapSwap,
      Category.id_comp, tensor_id', cast_comp_mid, Category.id_comp, cast_tensor, tensor_comp,
      Category.id_comp, swaps_braid n, tensor_id]

/-- The first wire moves to the back, then to the front again. -/
theorem braid_swaps : (n : ℕ) → (braid 1 n ≫ swaps n : Hom R (1 + n) (1 + n)) = idn (1 + n)
  | 0 => by
    show (idn 1 : Hom R 1 1) ≫ idn 1 = idn 1
    exact Category.id_comp _
  | n + 1 => by
    rw [swaps_succ', braid_succ, swaps_one, Category.assoc, tensor_comp_assoc, Category.id_comp,
      braid_swaps n, tensor_id', cast_idn_comp, cast_tensor, tensor_comp, swapSwap,
      Category.id_comp, tensor_id]

/-- The tensor is associative, whatever the wire counts of the right bracket. -/
theorem tensor_assoc_gen {i₁ j₁ i₂ j₂ i₃ j₃ i₁₂ j₁₂ i₂₃ j₂₃ : ℕ} (a : Hom R i₁ j₁) (b : Hom R i₂ j₂)
    (c : Hom R i₃ j₃) (hi₁₂ : i₁₂ = i₁ + i₂) (hj₁₂ : j₁₂ = j₁ + j₂) (hi : I = i₁₂ + i₃)
    (hj : J = j₁₂ + j₃) (hi₂₃ : i₂₃ = i₂ + i₃) (hj₂₃ : j₂₃ = j₂ + j₃) :
    tensor (tensor a b hi₁₂ hj₁₂) c hi hj
      = tensor a (tensor b c hi₂₃ hj₂₃) (by omega) (by omega) := by
  subst hi₂₃ hj₂₃
  exact tensor_assoc a b c hi₁₂ hj₁₂ hi hj

/-- The wire counts of a left bracket can be the obvious ones. -/
theorem tensor_left_canon {i₁ j₁ i₂ j₂ i₃ j₃ I' J' : ℕ} (a : Hom R i₁ j₁) (b : Hom R i₂ j₂)
    (c : Hom R i₃ j₃) (h : I' = i₁ + i₂) (h' : J' = j₁ + j₂) (H : N = I' + i₃) (H' : K = J' + j₃) :
    tensor (tensor a b h h') c H H' = tensor (a ⊠ b) c (by omega) (by omega) := by
  subst h h'; rfl

/-- The wire counts of a right bracket can be the obvious ones. -/
theorem tensor_right_canon {i₁ j₁ i₂ j₂ i₃ j₃ I' J' : ℕ} (a : Hom R i₁ j₁) (b : Hom R i₂ j₂)
    (c : Hom R i₃ j₃) (h : I' = i₂ + i₃) (h' : J' = j₂ + j₃) (H : N = i₁ + I') (H' : K = j₁ + J') :
    tensor a (tensor b c h h') H H' = tensor a (b ⊠ c) (by omega) (by omega) := by
  subst h h'; rfl

/-- The wire count between two tensors can be restated. -/
theorem comp_mid {i₁ j₁ i₂ j₂ k₁ l₁ k₂ l₂ M M' : ℕ} (a : Hom R i₁ j₁) (b : Hom R i₂ j₂)
    (c : Hom R k₁ l₁) (d : Hom R k₂ l₂) (h1 : N = i₁ + i₂) (h2 : M = j₁ + j₂) (h3 : M = k₁ + k₂)
    (h4 : K = l₁ + l₂) (h2' : M' = j₁ + j₂) (h3' : M' = k₁ + k₂) :
    tensor a b h1 h2 ≫ tensor c d h3 h4 = tensor a b h1 h2' ≫ tensor c d h3' h4 := by
  subst h2
  obtain rfl : M' = j₁ + j₂ := h2'
  rfl

/-- Moving a block in front of a block that starts with one more wire. -/
theorem braid_one_add (n : ℕ) : (i : ℕ) →
    (braid (1 + n) i ≫ tensor (swaps i) (idn n) (by omega) rfl : Hom R (1 + n + i) (1 + i + n))
      = tensor (idn 1) (braid n i) (by omega) (by omega)
  | 0 => by
    rw [braid_zero, braid_zero, swaps_zero, tensor_cast_right, tensor_id', tensor_id',
      cast_comp_cast', Category.id_comp]
    rfl
  | i + 1 => by
    rw [braid_succ, braid_succ, swaps_succ' i, swaps_add 1 n, swaps_one, tensor_comp_idn,
      tensor_comp_idn, tensor_idn_comp]
    simp only [Category.assoc]
    rw [tensor_assoc_gen (idn 1) (swaps i) (idn n) _ _ _ _ (by omega : i + (1 + n) = i + 1 + n) rfl,
      tensor_comp_assoc (idn 1) (braid (1 + n) i),
      Category.id_comp, braid_one_add n i, tensor_assoc swap (idn n) (idn i),
      tensor_assoc swap (idn i) (idn n), tensor_assoc' (idn 1) (idn 1) (braid n i),
      tensor_assoc' (idn 1) (idn 1) (braid n i), tensor_id, tensor_id, tensor_id,
      tensor_comp_assoc swap (idn (n + i)), tensor_comp, Category.id_comp, Category.comp_id,
      Category.comp_id, swapSwap, tensor_assoc (idn 1) (swaps n) (idn i)]
    conv_rhs => rw [tensor_right_canon (idn 1) (swaps n) (idn i)]
    exact comp_mid _ _ _ _ _ _ _ _ _ _

/-- The same, the wire count of the first block written `n + 1`. -/
theorem braid_succ_left (n i : ℕ) :
    (braid (n + 1) i ≫ tensor (swaps i) (idn n) (by omega) rfl : Hom R (n + 1 + i) (1 + i + n))
      = tensor (idn 1) (braid n i) (by omega) (by omega) := by
  have key : ∀ (m : ℕ) (hm : m = 1 + n),
      (braid m i ≫ tensor (swaps i) (idn n) (by omega) rfl : Hom R (m + i) (1 + i + n))
        = tensor (idn 1) (braid n i) (by omega) (by omega) := by
    intro m hm
    subst hm
    exact braid_one_add n i
  exact key (n + 1) (Nat.add_comm n 1)

/-- Merging two blocks is commutative. -/
theorem braid_merge : (n : ℕ) → (braid n n ≫ merge n : Hom R (n + n) n) = merge n
  | 0 => by
    show (idn 0 : Hom R 0 0) ≫ idn 0 = idn 0
    exact Category.id_comp _
  | n + 1 => by
    conv_lhs =>
      rw [braid_succ, merge_succ, swaps_succ' n, tensor_comp_idn]
      simp only [Category.assoc]
      rw [tensor_assoc_gen (idn 1) (swaps n) (idn n) rfl rfl _ _
          (by omega : n + (n + 1) = n + 1 + n) rfl,
        tensor_comp_assoc (idn 1) (braid (n + 1) n), Category.id_comp, braid_succ_left n n,
        tensor_assoc swap (idn n) (idn n), tensor_assoc' (idn 1) (idn 1) (braid n n), tensor_id,
        tensor_id, tensor_comp_assoc swap (idn (n + n)), tensor_comp, Category.id_comp,
        Category.comp_id, m_swap, braid_merge n, tensor_left_canon (idn 1) (swaps n) (idn n)]
    rw [merge_succ]
    exact comp_mid _ _ _ _ _ _ _ _ _ _

/-- Moving a block in front of a block with one more wire, as two moves. -/
theorem braid_succ_left' (n i : ℕ) : (braid (n + 1) i : Hom R (n + 1 + i) (i + (n + 1)))
    = tensor (idn 1) (braid n i) (by omega) (by omega : 1 + i + n = 1 + (i + n))
      ≫ tensor (braid 1 i) (idn n) rfl (by omega) := by
  have h := congrArg (· ≫ tensor (braid 1 i) (idn n) rfl (by omega : i + (n + 1) = i + 1 + n))
    (braid_succ_left (R := R) n i)
  beta_reduce at h
  rw [Category.assoc, tensor_comp, Category.id_comp, swaps_braid, tensor_id', comp_cast_idn] at h
  exact h

/-- An identity with restated wire counts, in normal form. -/
theorem cast_idn {a : ℕ} (h1 : a = N) (h2 : a = K) :
    cast h1 h2 (idn a : Hom R a a) = cast rfl (h1.symm.trans h2) (idn N) := by
  subst h1 h2; rfl

/-- Moving a block in front of no wire is nothing. -/
theorem braid_zero_left : (j : ℕ) →
    (braid 0 j : Hom R (0 + j) (j + 0)) = cast (Nat.zero_add j).symm rfl (idn j)
  | 0 => rfl
  | j + 1 => by
    rw [braid_succ, swaps_zero, tensor_id', braid_zero_left j, tensor_cast_right, tensor_id',
      cast_comp_cast', Category.id_comp, cast_cast, cast_idn]
    conv_rhs => rw [cast_idn]

/-- Moving a block in front of another, then back. -/
theorem braid_braid (j : ℕ) : (i : ℕ) → (braid j i ≫ braid i j : Hom R (j + i) (j + i)) = idn (j + i)
  | 0 => by
    rw [braid_zero, braid_zero_left, cast_comp_cast', Category.id_comp]
    rfl
  | i + 1 => by
    rw [braid_succ, braid_succ_left', Category.assoc, tensor_comp_assoc (idn 1) (braid j i),
      Category.id_comp, braid_braid j i, tensor_id', cast_idn_comp, cast_tensor, tensor_comp,
      swaps_braid, Category.id_comp, tensor_id]

/-- The wires that move in front of a block slide through a box. -/
theorem braid_natural_right (j : ℕ) (g : Hom R i i') :
    tensor (idn j) g rfl rfl ≫ braid j i' = braid j i ≫ (g ⊠ idn j) := by
  have h := congrArg (fun x => braid j i ≫ x ≫ braid j i') (braid_natural g j)
  beta_reduce at h
  rw [Category.assoc, braid_braid, Category.comp_id, Category.assoc, ← Category.assoc,
    braid_braid, Category.id_comp] at h
  exact h.symm

/-- Moving one wire in front of a block is `swaps`. -/
theorem braid_one (j : ℕ) : (braid j 1 : Hom R (j + 1) (1 + j)) = swaps j := by
  rw [braid_succ, braid_zero, tensor_unit', tensor_cast_right, tensor_id', cast_comp_cast',
    comp_cast_idn, cast_cast]
  rfl

/-- Moving two wires in front of a block, one at a time. -/
theorem braid_two (j : ℕ) : (braid j 2 : Hom R (j + 2) (2 + j))
    = (swaps j ⊠ idn 1) ≫ tensor (idn 1) (swaps j) rfl (by omega) := by
  rw [braid_succ, braid_one]

end Hom

end DisCoLean.ZW
