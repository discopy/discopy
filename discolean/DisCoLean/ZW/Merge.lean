import DisCoLean.ZW.Symmetry

/-!
# The merge of blocks of wires is a commutative monoid

`merge n` multiplies two blocks of `n` wires pairwise by `m`. It is
commutative (`braid_merge`) and here associative, `merge_assoc`, at any arity:
the first wires meet by `m_assoc`, the rest by induction, and the two
permutations that bring them together are one, `swaps_swaps`.

`pair a b` merges two morphisms to the same wires, so that the sum of two
controlled states is `w ≫ pair a b`. It is commutative and associative, hence
the medial law `pair_medial`, and the sums of controlled states satisfy
`plus_medial`: `(a + b) + (c + d) = (a + c) + (b + d)`.
-/

namespace DisCoLean.ZW

universe u

open CategoryTheory

variable {R : Type u} [CommRing R]

namespace Hom

variable {i j k l i' j' N K I J : ℕ}

/-- The second wire of a pair moves in front of two blocks, or the pair moves
in front of the first after its second wire moved in front of the second. -/
theorem swaps_swaps (n : ℕ) :
    (tensor (swaps n) (idn (n + 1)) rfl rfl
        ≫ tensor (idn 1) (swaps (n + n)) (by omega) rfl : Hom R (n + 1 + (n + 1)) (1 + (1 + (n + n))))
      = tensor (idn (n + 1)) (swaps n) rfl rfl
        ≫ tensor (braid n 2) (idn n) (by omega) (by omega) := by
  rw [swaps_add n n, braid_two, tensor_idn_comp, tensor_comp_idn,
    tensor_assoc' (idn 1) (idn n) (swaps n), tensor_id, tensor_assoc (swaps n) (idn 1) (idn n),
    tensor_id, tensor_comp_assoc (swaps n) (idn (n + 1)), tensor_comp_assoc (idn (n + 1)) (swaps n),
    Category.comp_id, Category.id_comp, tensor_assoc' (idn 1) (swaps n) (idn n)]
  conv_rhs => rw [tensor_left_canon (idn 1) (swaps n) (idn n)]
  exact comp_mid _ _ _ _ _ _ _ _ _ _

/-- The wire counts of a left bracket can be restated. -/
theorem tensor_left_retype {i₁ j₁ i₂ j₂ i₃ j₃ I' J' I'' J'' : ℕ} (a : Hom R i₁ j₁) (b : Hom R i₂ j₂)
    (c : Hom R i₃ j₃) (h : I' = i₁ + i₂) (h' : J' = j₁ + j₂) (H : N = I' + i₃) (H' : K = J' + j₃)
    (g : I'' = i₁ + i₂) (g' : J'' = j₁ + j₂) :
    tensor (tensor a b h h') c H H' = tensor (tensor a b g g') c (by omega) (by omega) := by
  subst h h' g g'; rfl

/-- The wire counts of a right bracket can be restated. -/
theorem tensor_right_retype {i₁ j₁ i₂ j₂ i₃ j₃ I' J' I'' J'' : ℕ} (a : Hom R i₁ j₁) (b : Hom R i₂ j₂)
    (c : Hom R i₃ j₃) (h : I' = i₂ + i₃) (h' : J' = j₂ + j₃) (H : N = i₁ + I') (H' : K = j₁ + J')
    (g : I'' = i₂ + i₃) (g' : J'' = j₂ + j₃) :
    tensor a (tensor b c h h') H H' = tensor a (tensor b c g g') (by omega) (by omega) := by
  subst h h' g g'; rfl

/-- A composite on the right of a tensor: its first part beside wires, then
the rest. -/
theorem tensor_split_right {i₁ j₁ i₂ j₂ k₂ : ℕ} (a : Hom R i₁ j₁) (b : Hom R i₂ j₂) (c : Hom R j₂ k₂)
    (h1 : N = i₁ + i₂) (h2 : K = j₁ + k₂) :
    tensor a (b ≫ c) h1 h2 = tensor (idn i₁) b h1 rfl ≫ tensor a c rfl h2 := by
  rw [tensor_comp, Category.id_comp]

/-- A merge of two blocks then a merge with a third: the first wires meet,
then the rest. -/
theorem merge_assoc_left (n : ℕ) {A : ℕ} (hA : A = 2 + (n + n) + (n + 1)) :
    (tensor (tensor m (merge n) rfl (Nat.add_comm n 1)) (idn (n + 1)) hA rfl ≫ merge (n + 1)
        : Hom R A (n + 1))
      = tensor (tensor (idn 2) (swaps (n + n)) rfl rfl) (idn n) (by omega) rfl
        ≫ tensor ((m ⊠ idn 1) ≫ m) ((merge n ⊠ idn n) ≫ merge n)
            (by omega : 2 + (1 + (n + n)) + n = 3 + (n + n + n)) (by omega) := by
  rw [merge_succ, tensor_congr_idn (Nat.add_comm n 1), tensor_idn_add 1 n,
    tensor_left_retype (tensor m (merge n) _ _) (idn 1) (idn n) _ _ _ _
      (rfl : 2 + (n + n) + 1 = 2 + (n + n) + 1) (by omega : 1 + (n + 1) = n + 1 + 1),
    tensor_assoc_gen m (merge n) (idn 1) _ _ _ _ rfl rfl,
    tensor_comp_assoc (tensor m (tensor (merge n) (idn 1) rfl rfl) _ _) (idn n), tensor_comp m,
    swap_natural, Category.comp_id, Category.comp_id, tensor_split_right m, tensor_comp_idn,
    Category.assoc, tensor_assoc' m (idn 1) (merge n), tensor_assoc (m ⊠ idn 1) (merge n) (idn n),
    tensor_comp (m ⊠ idn 1)]

/-- A composite on the left of a tensor: its first part beside wires, then the
rest. -/
theorem tensor_split_left {i₁ j₁ k₁ i₂ j₂ : ℕ} (a : Hom R i₁ j₁) (b : Hom R j₁ k₁) (c : Hom R i₂ j₂)
    (h1 : N = i₁ + i₂) (h2 : K = k₁ + j₂) :
    tensor (a ≫ b) c h1 h2 = tensor a (idn i₂) h1 rfl ≫ tensor b c rfl h2 := by
  rw [tensor_comp, Category.id_comp]

/-- A block merged with the merge of two others: the first wires meet, then
the rest. -/
theorem merge_assoc_right (n : ℕ) {A : ℕ} (hA : A = n + 1 + (2 + (n + n))) :
    (tensor (idn (n + 1)) (tensor m (merge n) rfl (Nat.add_comm n 1)) hA rfl ≫ merge (n + 1)
        : Hom R A (n + 1))
      = tensor (tensor (idn 1) (braid n 2) rfl rfl) (idn (n + n)) (by omega) rfl
        ≫ tensor ((idn 1 ⊠ m) ≫ m) ((idn n ⊠ merge n) ≫ merge n)
            (by omega : 1 + (2 + n) + (n + n) = 3 + (n + (n + n))) (by omega) := by
  rw [merge_succ, tensor_idn_congr (Nat.add_comm n 1), idn_add_tensor 1 n,
    tensor_assoc' (idn n) m (merge n), tensor_assoc' (idn 1) (idn n ⊠ m) (merge n),
    tensor_comp_assoc (idn 1 ⊠ (idn n ⊠ m)) (merge n), tensor_comp (idn 1), ← braid_one n,
    braid_natural_right n m, Category.comp_id, Category.comp_id, tensor_idn_comp,
    tensor_split_left (tensor (idn 1) (braid n 2) _ _), Category.assoc,
    tensor_assoc' (idn 1) m (idn n), tensor_assoc (idn 1 ⊠ m) (idn n) (merge n),
    tensor_comp (idn 1 ⊠ m)]

/-- The two permutations of the associativity of merge, on the left: under a
wire and beside a block. -/
theorem merge_assoc_perm_left (n : ℕ) {K : ℕ} (hK : K = 2 + (1 + (n + n)) + n) :
    (tensor (tensor (tensor (idn 1) (swaps n) rfl rfl) (idn n) (by omega) rfl) (idn (n + 1)) rfl rfl
        ≫ tensor (tensor (idn 2) (swaps (n + n)) rfl rfl) (idn n) (by omega) hK
        : Hom R (n + 1 + (n + 1) + (n + 1)) K)
      = tensor (idn 1) (tensor (tensor (swaps n) (idn (n + 1)) rfl rfl
          ≫ tensor (idn 1) (swaps (n + n)) (by omega) rfl) (idn n) rfl rfl) (by omega) (by omega) := by
  rw [tensor_assoc (tensor (idn 1) (swaps n) rfl rfl) (idn n) (idn (n + 1)), tensor_id,
    tensor_congr_idn (by omega : n + (n + 1) = n + 1 + n), tensor_idn_add (n + 1) n,
    tensor_assoc (idn 1) (swaps n) (idn (n + 1)),
    tensor_assoc (idn 1) (swaps n ⊠ idn (n + 1)) (idn n), id2,
    tensor_assoc (idn 1) (idn 1) (swaps (n + n)),
    tensor_assoc_gen (idn 1) (idn 1 ⊠ swaps (n + n)) (idn n) _ _ _ _
      (by omega : 1 + n + (n + 1) + n = 1 + (n + n + 1) + n) rfl,
    tensor_left_retype (idn 1) (swaps (n + n)) (idn n) _ _ _ _
      (by omega : 1 + n + (n + 1) = 1 + (n + n + 1)) rfl,
    tensor_comp (idn 1), tensor_comp (swaps n ⊠ idn (n + 1)), Category.comp_id, Category.comp_id]

/-- The two permutations of the associativity of merge, on the right: under a
wire and beside a block. -/
theorem merge_assoc_perm_right (n : ℕ) {A K : ℕ} (hA : A = n + 1 + (n + 1 + (n + 1)))
    (hK : K = 1 + (2 + n) + (n + n)) :
    (tensor (idn (n + 1)) (tensor (tensor (idn 1) (swaps n) rfl rfl) (idn n)
            (by omega : n + 1 + (n + 1) = 1 + (n + 1) + n) rfl) hA rfl
        ≫ tensor (tensor (idn 1) (braid n 2) rfl rfl) (idn (n + n)) (by omega) hK
        : Hom R A K)
      = tensor (idn 1) (tensor (tensor (idn (n + 1)) (swaps n) rfl rfl
          ≫ tensor (braid n 2) (idn n) (by omega) (by omega : 1 + (1 + (n + n)) = 2 + n + n))
            (idn n) rfl rfl) (by omega) (by omega) := by
  rw [tensor_idn_congr (Nat.add_comm n 1), idn_add_tensor 1 n,
    tensor_assoc' (idn n) (tensor (idn 1) (swaps n) rfl rfl) (idn n),
    tensor_assoc' (idn n) (idn 1) (swaps n), tensor_id, tensor_idn_add n n,
    tensor_assoc (idn 1) (braid n 2) (idn n),
    tensor_assoc_gen (idn 1) (braid n 2 ⊠ idn n) (idn n) _ _ _ _
      (by omega : n + (1 + (1 + n) + n) = n + 2 + n + n) rfl,
    tensor_left_retype (braid n 2) (idn n) (idn n) _ _ _ _
      (by omega : n + 1 + (1 + n) = n + 2 + n) (by omega : 1 + (1 + (n + n)) = 2 + n + n),
    tensor_left_retype (idn (n + 1)) (swaps n) (idn n) _ _ _ _ rfl rfl,
    tensor_comp (idn 1), tensor_comp (idn (n + 1) ⊠ swaps n), Category.comp_id, Category.comp_id]
  conv_lhs => rw [tensor_right_canon (idn 1)]

/-- Merging three blocks is associative. -/
theorem merge_assoc : (n : ℕ) → ((merge n ⊠ idn n) ≫ merge n : Hom R (n + n + n) n)
    = cast (Nat.add_assoc n n n).symm rfl ((idn n ⊠ merge n) ≫ merge n)
  | 0 => by
    rw [merge_zero, Category.comp_id]
    rfl
  | n + 1 => by
    have eL : (merge (n + 1) ⊠ idn (n + 1) : Hom R (n + 1 + (n + 1) + (n + 1)) (n + 1 + (n + 1)))
        = tensor (tensor (tensor (idn 1) (swaps n) rfl rfl) (idn n) (by omega) rfl) (idn (n + 1))
            rfl rfl
          ≫ tensor (tensor m (merge n) rfl (Nat.add_comm n 1)) (idn (n + 1)) (by omega) rfl := by
      rw [merge_succ, tensor_comp_idn]
      conv_lhs => rw [tensor_left_retype m (merge n) (idn (n + 1)) _ _ _ _ rfl (Nat.add_comm n 1)]
    have eR : (tensor (idn (n + 1)) (merge (n + 1)) rfl rfl
          : Hom R (n + 1 + (n + 1 + (n + 1))) (n + 1 + (n + 1)))
        = tensor (idn (n + 1)) (tensor (tensor (idn 1) (swaps n) rfl rfl) (idn n)
              (by omega : n + 1 + (n + 1) = 1 + (n + 1) + n) rfl) rfl rfl
          ≫ tensor (idn (n + 1)) (tensor m (merge n) rfl (Nat.add_comm n 1)) (by omega) rfl := by
      rw [merge_succ, tensor_idn_comp]
      conv_lhs => rw [tensor_right_retype (idn (n + 1)) m (merge n) _ _ _ _ rfl (Nat.add_comm n 1)]
    rw [eL, eR, Category.assoc, Category.assoc, merge_assoc_left, merge_assoc_right]
    conv_lhs => rw [← Category.assoc, merge_assoc_perm_left, m_assoc, merge_assoc n,
      tensor_cast_right, swaps_swaps]
    conv_rhs => rw [← Category.assoc, merge_assoc_perm_right, ← cast_comp, cast_tensor]
    exact comp_mid _ _ _ _ _ _ _ _ _ _

/-- The merge of two morphisms to the same wires. -/
def pair {n : ℕ} (a : Hom R i n) (b : Hom R j n) : Hom R (i + j) n := (a ⊠ b) ≫ merge n

/-- The sum of two controlled states is the merge of the two, after `w`. -/
theorem plus_eq_pair {n : ℕ} (a b : Hom R 1 n) : plus a b = w ≫ pair a b := rfl

/-- Morphisms before a merge of two. -/
theorem pair_precomp {n i₀ j₀ : ℕ} (f : Hom R i₀ i) (g : Hom R j₀ j) (a : Hom R i n)
    (b : Hom R j n) : pair (f ≫ a) (g ≫ b) = (f ⊠ g) ≫ pair a b := by
  unfold pair
  rw [← tensor_comp_assoc]

/-- The merge of two morphisms is commutative. -/
theorem pair_comm {n : ℕ} (a : Hom R i n) (b : Hom R j n) : pair a b = braid i j ≫ pair b a := by
  unfold pair
  have h : (a ⊠ b) ≫ braid n n = braid i j ≫ (b ⊠ a) := by
    rw [← left_right a b, Category.assoc, braid_natural_right n b, ← Category.assoc,
      braid_natural a j, Category.assoc, tensor_comp, Category.id_comp, Category.comp_id]
  rw [← Category.assoc, ← h, Category.assoc, braid_merge]

/-- The merge of two morphisms from one wire is commutative. -/
theorem pair_swap {n : ℕ} (a b : Hom R 1 n) : swap ≫ pair b a = pair a b := by
  rw [pair_comm a b, braid_one, swaps_one]

/-- The merge of three morphisms is associative. -/
theorem pair_assoc {n : ℕ} (a : Hom R i n) (b : Hom R j n) (c : Hom R k n) :
    pair (pair a b) c = cast (Nat.add_assoc i j k).symm rfl (pair a (pair b c)) := by
  have e : ((a ⊠ b) ≫ merge n) ⊠ c = ((a ⊠ b) ⊠ c) ≫ (merge n ⊠ idn n) := by
    rw [tensor_comp, Category.comp_id]
  unfold pair
  rw [e, Category.assoc, merge_assoc, ← cast_comp_mid, cast_tensor,
    tensor_assoc_gen a b c _ _ _ _ rfl rfl, tensor_comp_assoc, Category.comp_id, ← cast_comp,
    cast_tensor]
  omega

/-- The merge of four morphisms from one wire: the middle two can be exchanged. -/
theorem pair_medial {n : ℕ} (a b c d : Hom R 1 n) :
    pair (pair a b) (pair c d)
      = (((idn 1 ⊠ swap) ⊠ idn 1 : Hom R (1 + 1 + (1 + 1)) (1 + 1 + (1 + 1)))
        ≫ (pair (pair a c) (pair b d) : Hom R (1 + 1 + (1 + 1)) n)) := by
  have h1 : pair (pair a b) (pair c d) = pair a (pair (pair b c) d) := by
    rw [pair_assoc a b (pair c d), pair_assoc b c d]
    rfl
  have h2 : pair (pair a c) (pair b d) = pair a (pair (pair c b) d) := by
    rw [pair_assoc a c (pair b d), pair_assoc c b d]
    rfl
  have h3 : pair (swap ≫ pair c b) d = (swap ⊠ idn 1) ≫ pair (pair c b) d := by
    rw [← pair_precomp, Category.id_comp]
  have h4 : pair a ((swap ⊠ idn 1) ≫ pair (pair c b) d)
      = (idn 1 ⊠ (swap ⊠ idn 1)) ≫ pair a (pair (pair c b) d) := by
    have h := pair_precomp (idn 1) (swap ⊠ idn 1) a (pair (pair c b) d)
    rwa [Category.id_comp] at h
  rw [h1, h2, ← pair_swap b c, h3, h4, tensor_assoc' (idn 1) swap (idn 1)]

/-- The sum of four controlled states: the middle two can be exchanged. -/
theorem plus_medial {n : ℕ} (a b c d : Hom R 1 n) :
    plus (plus a b) (plus c d) = plus (plus a c) (plus b d) := by
  simp only [plus_eq_pair, pair_precomp]
  rw [pair_medial a b c d, natWW_assoc]

/-- The wire counts between three tensors can be restated. -/
theorem comp_mid3 {i₁ j₁ i₂ j₂ k₁ l₁ k₂ l₂ p₁ q₁ p₂ q₂ M M' M₂ M₂' : ℕ} (a : Hom R i₁ j₁)
    (b : Hom R i₂ j₂) (c : Hom R k₁ l₁) (d : Hom R k₂ l₂) (e : Hom R p₁ q₁) (f : Hom R p₂ q₂)
    (h1 : N = i₁ + i₂) (h2 : M = j₁ + j₂) (h3 : M = k₁ + k₂) (h4 : M₂ = l₁ + l₂)
    (h5 : M₂ = p₁ + p₂) (h6 : K = q₁ + q₂) (h2' : M' = j₁ + j₂) (h3' : M' = k₁ + k₂)
    (h4' : M₂' = l₁ + l₂) (h5' : M₂' = p₁ + p₂) :
    tensor a b h1 h2 ≫ tensor c d h3 h4 ≫ tensor e f h5 h6
      = tensor a b h1 h2' ≫ tensor c d h3' h4' ≫ tensor e f h5' h6 := by
  subst h2 h4
  obtain rfl : M' = j₁ + j₂ := h2'
  obtain rfl : M₂' = l₁ + l₂ := h4'
  rfl

/-- The merge of two blocks of `k + n` wires merges their first `k` wires and
their last `n` wires. -/
theorem merge_add : (k n : ℕ) → {T : ℕ} → (hT : T = k + n) →
    (merge T : Hom R (T + T) T)
      = tensor (tensor (idn k) (braid n k) rfl rfl) (idn n) (by omega : T + T = k + (n + k) + n) rfl
        ≫ tensor (merge k) (merge n) (by omega : k + (k + n) + n = k + k + (n + n)) hT
  | 0, n, T, hT => by
    obtain rfl : T = n := by omega
    rw [braid_zero, tensor_cast_right, tensor_id', tensor_cast_left, tensor_id', cast_idn_comp,
      cast_tensor, merge_zero, unit_tensor']
    rfl
  | k + 1, n, T, hT => by
    obtain rfl : T = k + n + 1 := by omega
    rw [merge_succ (k + n), merge_add k n rfl, tensor_split_right m, braid_succ, merge_succ k,
      tensor_split_left (tensor (tensor (idn 1) (swaps k) rfl rfl) (idn k) _ _), swaps_add k n]
    have hL : (tensor (tensor (idn 1) (tensor (idn k) (swaps n) rfl
              (by omega : k + 1 + n = k + (1 + n))
            ≫ tensor (swaps k) (idn n) rfl (by omega : 1 + (k + n) = 1 + k + n)) rfl rfl)
            (idn (k + n)) (by omega : k + n + 1 + (k + n + 1) = 1 + (k + n + 1) + (k + n)) rfl
          ≫ tensor (idn 2) (tensor (tensor (idn k) (braid n k) rfl rfl) (idn n)
              (by omega : k + n + (k + n) = k + (n + k) + n) rfl)
              (by omega : 1 + (1 + (k + n)) + (k + n) = 2 + (k + n + (k + n))) rfl
          : Hom R (k + n + 1 + (k + n + 1)) (2 + (k + (k + n) + n)))
        = tensor (tensor (idn (1 + k)) (swaps n) rfl rfl) (idn (k + n)) (by omega) rfl
          ≫ tensor (tensor (idn 1) (swaps k) rfl rfl) (tensor (braid n k) (idn n) rfl rfl)
              (by omega : 1 + k + (1 + n) + (k + n) = 1 + (k + 1) + (n + k + n)) (by omega) := by
      rw [tensor_idn_comp, tensor_comp_idn, tensor_assoc' (idn 1) (idn k) (swaps n), tensor_id,
        tensor_assoc' (idn 1) (swaps k) (idn n),
        tensor_assoc (tensor (idn 1) (swaps k) rfl rfl) (idn n) (idn (k + n)), tensor_id,
        tensor_assoc (idn k) (braid n k) (idn n), tensor_assoc' (idn 2) (idn k) (braid n k ⊠ idn n),
        tensor_id, Category.assoc, tensor_congr_idn (by omega : n + (k + n) = n + k + n),
        tensor_idn_congr (by omega : 2 + k = 1 + (1 + k)),
        tensor_comp (tensor (idn 1) (swaps k) rfl rfl), Category.comp_id, Category.id_comp]
      conv_lhs => rw [tensor_left_canon (idn (1 + k)) (swaps n) (idn (k + n))]
      exact comp_mid _ _ _ _ _ _ _ _ _ _
    have hR : (tensor (tensor (idn (k + 1)) (tensor (swaps n) (idn k)
              (by omega : n + (k + 1) = n + 1 + k) rfl
            ≫ tensor (idn 1) (braid n k) (by omega : 1 + n + k = 1 + (n + k))
              (by omega : k + 1 + n = 1 + (k + n))) rfl rfl) (idn n)
              (by omega : k + n + 1 + (k + n + 1) = k + 1 + (n + (k + 1)) + n) rfl
          ≫ tensor (tensor (tensor (idn 1) (swaps k) rfl rfl) (idn k)
              (by omega : k + 1 + (k + 1) = 1 + (k + 1) + k) rfl) (idn (n + n))
              (by omega : k + 1 + (k + 1 + n) + n = k + 1 + (k + 1) + (n + n)) rfl
          : Hom R (k + n + 1 + (k + n + 1)) (1 + (1 + k) + k + (n + n)))
        = tensor (tensor (idn (1 + k)) (swaps n) rfl rfl) (idn (k + n)) (by omega) rfl
          ≫ tensor (tensor (idn 1) (swaps k) rfl rfl) (tensor (braid n k) (idn n) rfl rfl)
              (by omega : 1 + k + (1 + n) + (k + n) = 1 + (k + 1) + (n + k + n)) (by omega) := by
      rw [tensor_idn_comp, tensor_comp_idn, tensor_assoc' (idn (k + 1)) (swaps n) (idn k),
        tensor_assoc (tensor (idn (k + 1)) (swaps n) rfl rfl) (idn k) (idn n), tensor_id,
        tensor_assoc' (idn (k + 1)) (idn 1) (braid n k), tensor_id,
        tensor_assoc (idn (k + 1 + 1)) (braid n k) (idn n),
        tensor_assoc (tensor (idn 1) (swaps k) rfl rfl) (idn k) (idn (n + n)), tensor_id,
        Category.assoc, tensor_idn_congr (Nat.add_comm k 1),
        tensor_idn_congr (by omega : k + 1 + 1 = 1 + (k + 1)),
        tensor_congr_idn (by omega : k + (n + n) = k + n + n), tensor_comp (idn (1 + (k + 1))),
        Category.comp_id, Category.id_comp]
      conv_lhs => rw [tensor_left_canon (idn (1 + k)) (swaps n) (idn (k + n))]
      exact comp_mid _ _ _ _ _ _ _ _ _ _
    rw [← Category.assoc, hL]
    conv_rhs => rw [← Category.assoc, hR, tensor_assoc m (merge k) (merge n)]
    simp only [Category.assoc]
    conv_lhs => rw [tensor_right_canon m (merge k) (merge n)]
    exact comp_mid3 (R := R) _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _

end Hom

end DisCoLean.ZW
