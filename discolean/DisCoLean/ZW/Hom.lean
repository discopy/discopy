import DisCoLean.ZW.Attr
import DisCoLean.ZW.Calculus
import DisCoLean.ZW.NormalForm
import Mathlib.CategoryTheory.Category.Basic
import Mathlib.Tactic.CategoryTheory.Reassoc

/-!
# The category of ZW diagrams up to the rules

The rules of `DisCoLean/ZW/Rules.lean` generate a congruence `≈`, so the
diagrams up to `≈` are the morphisms of a category whose objects are numbers
of wires. In it an equation of the calculus is an equality, which `rw` and
`simp` rewrite with anywhere in a diagram, and `@[reassoc]` extends along a
composition: this file is the proof device of
`DisCoLean/ZW/Rewriting.lean`, and `Hom.exact` brings a result back to `≈`.

The tensor of two morphisms takes the equations its numbers of wires satisfy,
as that of two diagrams does, and is written `a ⊠ b` when they hold by `rfl`.
-/

namespace DisCoLean.ZW

universe u

open CategoryTheory

variable {R : Type u} [CommRing R]

/-- Equality in the ZW calculus as a setoid. It is not an instance, so that
`≈` keeps meaning `Eqv`. -/
def Diagram.setoid (R : Type u) [CommRing R] (i j : ℕ) : Setoid (Diagram R i j) :=
  ⟨Eqv, ⟨Eqv.refl, Eqv.symm, Eqv.trans⟩⟩

/-- The objects of the category of ZW diagrams over `R`: numbers of wires. -/
structure Wires (R : Type u) : Type where
  /-- The number of wires. -/
  n : ℕ

instance : Category.{u} (Wires R) where
  Hom X Y := Quotient (Diagram.setoid R X.n Y.n)
  id X := Quotient.mk _ (.id X.n)
  comp := Quotient.map₂ Diagram.comp fun _ _ h _ _ h' => Eqv.comp h h'
  id_comp := by rintro _ _ ⟨a⟩; exact Quotient.sound (Eqv.idComp a)
  comp_id := by rintro _ _ ⟨a⟩; exact Quotient.sound (Eqv.compId a)
  assoc := by rintro _ _ _ _ ⟨a⟩ ⟨b⟩ ⟨c⟩; exact Quotient.sound (Eqv.compAssoc a b c)

/-- The ZW diagrams from `i` wires to `j` up to the rules. -/
abbrev Hom (R : Type u) [CommRing R] (i j : ℕ) : Type u := (⟨i⟩ : Wires R) ⟶ ⟨j⟩

namespace Hom

variable {i j k l i' j' k' I J K : ℕ}

/-- A diagram up to the rules. -/
def mk (d : Diagram R i j) : Hom R i j := Quotient.mk _ d

/-- Two diagrams the rules prove equal are the same morphism. -/
theorem sound {a b : Diagram R i j} (h : a ≈ b) : mk a = mk b := Quotient.sound h

/-- Two diagrams that are the same morphism are equal by the rules. -/
theorem exact {a b : Diagram R i j} (h : mk a = mk b) : a ≈ b := Quotient.exact h

/-- Every morphism is a diagram up to the rules. -/
theorem mk_surjective (x : Hom R i j) : ∃ d, mk d = x := Quotient.exists_rep x

/-- The tensor of two morphisms. -/
def tensor (a : Hom R i j) (b : Hom R i' j') (hi : I = i + i') (hj : J = j + j') : Hom R I J :=
  Quotient.map₂ (fun a b => Diagram.tensor a b hi hj) (fun _ _ h _ _ h' => Eqv.tensor hi hj h h') a b

/-- The tensor of two morphisms. -/
notation:65 a:65 " ⊠ " b:66 => Hom.tensor a b rfl rfl

/-- The identity on `i` wires. -/
abbrev idn (i : ℕ) : Hom R i i := 𝟙 _

@[zw_mk] theorem mk_id (i : ℕ) : (mk (.id i) : Hom R i i) = idn i := rfl
@[zw_mk] theorem mk_comp (a : Diagram R i j) (b : Diagram R j k) : mk (a ⨾ b) = mk a ≫ mk b := rfl
@[zw_mk] theorem mk_tensor (a : Diagram R i j) (b : Diagram R i' j') (hi : I = i + i')
    (hj : J = j + j') : mk (.tensor a b hi hj) = tensor (mk a) (mk b) hi hj := rfl

/-! ### The laws of a PROP -/

/-- The interchange law. -/
@[reassoc]
theorem tensor_comp (a : Hom R i j) (b : Hom R i' j') (c : Hom R j k) (d : Hom R j' k')
    (hi : I = i + i') (hj : J = j + j') (hk : K = k + k') :
    tensor a b hi hj ≫ tensor c d hj hk = tensor (a ≫ c) (b ≫ d) hi hk := by
  obtain ⟨a, rfl⟩ := mk_surjective a
  obtain ⟨b, rfl⟩ := mk_surjective b
  obtain ⟨c, rfl⟩ := mk_surjective c
  obtain ⟨d, rfl⟩ := mk_surjective d
  exact sound (.rule (.tensor_comp a b c d hi hj hk))

/-- The tensor of two identities is the identity. -/
theorem tensor_id (h : I = i + i') : (tensor (idn i) (idn i') h h : Hom R I I) = idn I :=
  sound (.rule (.tensor_id h))

/-- No wire is a right unit of the tensor. -/
theorem tensor_unit (a : Hom R i j) : a ⊠ idn 0 = a := by
  obtain ⟨a, rfl⟩ := mk_surjective a
  exact sound (.rule (.tensor_unit a))

/-- No wire is a left unit of the tensor. -/
theorem unit_tensor (a : Hom R i j) (hi : i = 0 + i) (hj : j = 0 + j) :
    tensor (idn 0) a hi hj = a := by
  obtain ⟨a, rfl⟩ := mk_surjective a
  exact sound (.rule (.unit_tensor a hi hj))

/-- The tensor is associative: brackets move to the right. -/
theorem tensor_assoc {i₁ j₁ i₂ j₂ i₃ j₃ i₁₂ j₁₂ : ℕ} (a : Hom R i₁ j₁) (b : Hom R i₂ j₂)
    (c : Hom R i₃ j₃) (hi₁₂ : i₁₂ = i₁ + i₂) (hj₁₂ : j₁₂ = j₁ + j₂) (hi : I = i₁₂ + i₃)
    (hj : J = j₁₂ + j₃) :
    tensor (tensor a b hi₁₂ hj₁₂) c hi hj = tensor a (b ⊠ c) (by omega) (by omega) := by
  obtain ⟨a, rfl⟩ := mk_surjective a
  obtain ⟨b, rfl⟩ := mk_surjective b
  obtain ⟨c, rfl⟩ := mk_surjective c
  exact sound (.rule (.tensor_assoc a b c hi₁₂ hj₁₂ hi hj rfl rfl _ _))

/-- The tensor is associative: brackets move to the left. -/
theorem tensor_assoc' {i₁ j₁ i₂ j₂ i₃ j₃ i₂₃ j₂₃ : ℕ} (a : Hom R i₁ j₁) (b : Hom R i₂ j₂)
    (c : Hom R i₃ j₃) (hi₂₃ : i₂₃ = i₂ + i₃) (hj₂₃ : j₂₃ = j₂ + j₃) (hi : I = i₁ + i₂₃)
    (hj : J = j₁ + j₂₃) :
    tensor a (tensor b c hi₂₃ hj₂₃) hi hj = tensor (a ⊠ b) c (by omega) (by omega) := by
  obtain ⟨a, rfl⟩ := mk_surjective a
  obtain ⟨b, rfl⟩ := mk_surjective b
  obtain ⟨c, rfl⟩ := mk_surjective c
  exact (sound (.rule (.tensor_assoc a b c rfl rfl _ _ hi₂₃ hj₂₃ hi hj))).symm

/-- A box on the right of some wires, then another: whiskering on the left is
a functor. -/
@[reassoc]
theorem whiskerLeft_comp (a : Hom R i j) (b : Hom R j k) :
    (idn l ⊠ a) ≫ (idn l ⊠ b) = idn l ⊠ (a ≫ b) := by
  rw [tensor_comp, Category.id_comp]

/-- Whiskering on the right is a functor. -/
@[reassoc]
theorem whiskerRight_comp (a : Hom R i j) (b : Hom R j k) :
    (a ⊠ idn l) ≫ (b ⊠ idn l) = (a ≫ b) ⊠ idn l := by
  rw [tensor_comp, Category.id_comp]

/-- A box on the left then a box on the right is their tensor. -/
@[reassoc]
theorem left_right (a : Hom R i j) (b : Hom R k l) : (a ⊠ idn k) ≫ (idn j ⊠ b) = a ⊠ b := by
  rw [tensor_comp, Category.comp_id, Category.id_comp]

/-- A box on the right then a box on the left is their tensor. -/
@[reassoc]
theorem right_left (a : Hom R i j) (b : Hom R k l) : (idn i ⊠ b) ≫ (a ⊠ idn l) = a ⊠ b := by
  rw [tensor_comp, Category.comp_id, Category.id_comp]

/-- Two boxes side by side slide past each other. -/
@[reassoc]
theorem exchange (a : Hom R i j) (b : Hom R k l) :
    (idn i ⊠ b) ≫ (a ⊠ idn l) = (a ⊠ idn k) ≫ (idn j ⊠ b) := by
  rw [left_right, right_left]

/-- A state on the left slides before a box. -/
@[reassoc] theorem state_left (s : Hom R 0 k) (a : Hom R i j) :
    a ≫ tensor s (idn j) (Nat.zero_add j).symm rfl
      = tensor s (idn i) (Nat.zero_add i).symm rfl ≫ (idn k ⊠ a) := by
  conv_lhs => arg 1; rw [← unit_tensor a (Nat.zero_add i).symm (Nat.zero_add j).symm]
  simp only [tensor_comp, Category.id_comp, Category.comp_id]

/-- An effect on the right slides after a box. -/
@[reassoc] theorem effect_right (e : Hom R i 0) (a : Hom R k l) : (idn k ⊠ e) ≫ a = a ⊠ e := by
  have h := right_left a e
  rwa [tensor_unit] at h

/-- An effect on the left slides after a box. -/
@[reassoc] theorem effect_left (e : Hom R i 0) (a : Hom R k l) :
    tensor e (idn k) rfl (Nat.zero_add k).symm ≫ a = tensor e a rfl (Nat.zero_add l).symm := by
  conv_lhs => arg 2; rw [← unit_tensor a (Nat.zero_add k).symm (Nat.zero_add l).symm]
  rw [tensor_comp, Category.comp_id, Category.id_comp]

/-- An effect on the left slides before a box. -/
@[reassoc] theorem effect_slide_left (e : Hom R i 0) (b : Hom R k l) :
    (idn i ⊠ b) ≫ tensor e (idn l) rfl (Nat.zero_add l).symm
      = tensor e (idn k) rfl (Nat.zero_add k).symm ≫ b := by
  rw [effect_left, tensor_comp, Category.id_comp, Category.comp_id]

/-- An effect on the right slides before a box. -/
@[reassoc] theorem effect_slide_right (e : Hom R i 0) (b : Hom R k l) :
    (b ⊠ idn i) ≫ (idn l ⊠ e) = (idn k ⊠ e) ≫ b := by
  rw [effect_right, left_right]

/-- A state on the right slides before a box. -/
@[reassoc] theorem state_right (s : Hom R 0 k) (a : Hom R i j) :
    a ≫ (idn j ⊠ s) = (idn i ⊠ s) ≫ (a ⊠ idn k) := by
  conv_lhs => arg 1; rw [← tensor_unit a]
  rw [left_right, right_left]

/-- Two wires are a wire beside a wire. -/
theorem id2 : (idn 2 : Hom R 2 2) = idn 1 ⊠ idn 1 :=
  (tensor_id (i := 1) (i' := 1) rfl).symm
/-- Three wires are a wire beside two. -/
theorem id3 : (idn 3 : Hom R 3 3) = idn 1 ⊠ idn 2 :=
  (tensor_id (i := 1) (i' := 2) rfl).symm
/-- Three wires are two beside a wire. -/
theorem id3' : (idn 3 : Hom R 3 3) = idn 2 ⊠ idn 1 :=
  (tensor_id (i := 2) (i' := 1) rfl).symm

/-- Four wires are two beside two. -/
theorem id4 : (idn 4 : Hom R 4 4) = idn 2 ⊠ idn 2 := (tensor_id (i := 2) (i' := 2) rfl).symm
/-- Four wires are a wire beside three. -/
theorem id4' : (idn 4 : Hom R 4 4) = idn 1 ⊠ idn 3 := (tensor_id (i := 1) (i' := 3) rfl).symm

/-! ### The generators and the diagrams defined from them -/

/-- The swap of two wires. -/
def swap : Hom R 2 2 := mk .swap
/-- The cup `η`. -/
def cup : Hom R 0 2 := mk .cup
/-- The cap `ε`. -/
def cap : Hom R 2 0 := mk .cap
/-- The crossing `x`. -/
def cross : Hom R 2 2 := mk .cross
/-- The binary black node `w₂`. -/
def w2 : Hom R 0 2 := mk .w2
/-- The ternary black node `w₃`. -/
def w3 : Hom R 0 3 := mk .w3
/-- The ternary white node `z₃`. -/
def z3 : Hom R 0 3 := mk .z3
/-- The wire labelled `r`. -/
def label (r : R) : Hom R 1 1 := mk (.label r)
/-- The negation `n`. -/
def not : Hom R 1 1 := mk .not
/-- The comultiplication `w` of the black nodes. -/
def w : Hom R 1 2 := mk .w
/-- The counit `εw` of `w`. -/
def discardW : Hom R 1 0 := mk .discardW
/-- The multiplication `m`, the transpose of `w`. -/
def m : Hom R 2 1 := mk .m
/-- The unit `mη` of `m`. -/
def unitW : Hom R 0 1 := mk .unitW
/-- The comultiplication `c` of the white nodes. -/
def c : Hom R 1 2 := mk .c
/-- The counit `εc` of `c`. -/
def discardZ : Hom R 1 0 := mk .discardZ
/-- The curl of the crossing. -/
def curl : Hom R 1 1 := mk .curl
/-- The curl of the crossing to the right. -/
def curlRight : Hom R 1 1 := mk .curlRight
/-- Moving the last of `i + 1` wires to the front. -/
def swaps (i : ℕ) : Hom R (i + 1) (1 + i) := mk (.swaps i)
/-- The state `|1⟩`. -/
def one : Hom R 0 1 := mk .one
/-- Two blocks of `i` wires merged pairwise by `m`. -/
def merge (i : ℕ) : Hom R (i + i) i := mk (.merge i)
/-- The sum of two controlled states. -/
def plus (a b : Hom R 1 i) : Hom R 1 i := w ≫ (a ⊠ b) ≫ merge i

@[zw_mk] theorem mk_swap : (mk .swap : Hom R 2 2) = swap := rfl
@[zw_mk] theorem mk_cup : (mk .cup : Hom R 0 2) = cup := rfl
@[zw_mk] theorem mk_cap : (mk .cap : Hom R 2 0) = cap := rfl
@[zw_mk] theorem mk_cross : (mk .cross : Hom R 2 2) = cross := rfl
@[zw_mk] theorem mk_w2 : (mk .w2 : Hom R 0 2) = w2 := rfl
@[zw_mk] theorem mk_w3 : (mk .w3 : Hom R 0 3) = w3 := rfl
@[zw_mk] theorem mk_z3 : (mk .z3 : Hom R 0 3) = z3 := rfl
@[zw_mk] theorem mk_label (r : R) : mk (.label r) = label r := rfl
@[zw_mk] theorem mk_not : (mk .not : Hom R 1 1) = not := rfl
@[zw_mk] theorem mk_w : (mk .w : Hom R 1 2) = w := rfl
@[zw_mk] theorem mk_discardW : (mk .discardW : Hom R 1 0) = discardW := rfl
@[zw_mk] theorem mk_m : (mk .m : Hom R 2 1) = m := rfl
@[zw_mk] theorem mk_unitW : (mk .unitW : Hom R 0 1) = unitW := rfl
@[zw_mk] theorem mk_c : (mk .c : Hom R 1 2) = c := rfl
@[zw_mk] theorem mk_discardZ : (mk .discardZ : Hom R 1 0) = discardZ := rfl
@[zw_mk] theorem mk_curl : (mk .curl : Hom R 1 1) = curl := rfl
@[zw_mk] theorem mk_curlRight : (mk .curlRight : Hom R 1 1) = curlRight := rfl
@[zw_mk] theorem mk_swaps (i : ℕ) : (mk (.swaps i) : Hom R (i + 1) (1 + i)) = swaps i := rfl
@[zw_mk] theorem mk_one : (mk .one : Hom R 0 1) = one := rfl
@[zw_mk] theorem mk_merge (i : ℕ) : (mk (.merge i) : Hom R (i + i) i) = merge i := rfl
@[zw_mk] theorem mk_plus (a b : Diagram R 1 i) : mk (.plus a b) = plus (mk a) (mk b) :=
  Category.assoc (mk Diagram.w) (mk (a ⊗ b)) (mk (Diagram.merge i))

/-- The negation is `w₂` with its first leg bent down. -/
theorem not_def : (not : Hom R 1 1) = (idn 1 ⊠ w2) ≫ (cap ⊠ idn 1) := rfl
/-- `w` is `w₃` with its first leg negated and bent down. -/
theorem w_def : (w : Hom R 1 2) = not ≫ (idn 1 ⊠ w3) ≫ (cap ⊠ idn 2) :=
  Category.assoc (mk Diagram.not) (mk (.id 1 ⊗ .w3)) (mk (.cap ⊗ .id 2))
/-- The counit of `w` is `w` capped. -/
theorem discardW_def : (discardW : Hom R 1 0) = w ≫ cap := rfl
/-- `m` is `w` with its input bent up and its outputs bent down. -/
theorem m_def : (m : Hom R 2 1) =
    (cup ⊠ idn 2) ≫ ((idn 1 ⊠ w) ⊠ idn 2) ≫ ((idn 2 ⊠ cap) ⊠ idn 1) ≫ (idn 1 ⊠ cap) := by
  show mk (_ ⨾ _ ⨾ _ ⨾ _) = _
  simp only [mk_comp, Category.assoc]
  rfl
/-- The unit of `m` is `m` on a cup. -/
theorem unitW_def : (unitW : Hom R 0 1) = cup ≫ m := rfl
/-- `c` is `z₃` with its first leg bent down. -/
theorem c_def : (c : Hom R 1 2) = (idn 1 ⊠ z3) ≫ (cap ⊠ idn 2) := rfl
/-- The counit of `c` is `c` capped. -/
theorem discardZ_def : (discardZ : Hom R 1 0) = c ≫ cap := rfl
/-- The state `|1⟩` is the unit of `m` negated. -/
theorem one_def : (one : Hom R 0 1) = unitW ≫ not := rfl
/-- No wire moves through no wire. -/
theorem swaps_zero : (swaps 0 : Hom R 1 1) = idn 1 := rfl
/-- The last of `i + 2` wires moves to the front one swap at a time. -/
theorem swaps_succ (i : ℕ) :
    (swaps (i + 1) : Hom R (i + 1 + 1) (1 + (i + 1))) = (idn i ⊠ swap) ≫ (swaps i ⊠ idn 1) := rfl
/-- Merging no wire is nothing. -/
theorem merge_zero : (merge 0 : Hom R 0 0) = idn 0 := rfl
/-- Merging two blocks of `i + 1` wires: bring the first wires of the two
blocks together, merge them by `m`, and merge the rest. -/
theorem merge_succ (i : ℕ) : (merge (i + 1) : Hom R (i + 1 + (i + 1)) (i + 1)) =
    tensor (tensor (idn 1) (swaps i) rfl rfl) (idn i) (by omega) rfl
      ≫ tensor m (merge i) (by omega) (by omega) := rfl

/-- An axiom with no label, as an equality of morphisms. -/
theorem ax (v : Axiom i j) : (mk (v.lhs R) : Hom R i j) = mk (v.rhs R) := sound (.rule (.ax v))

/-- The symmetry is natural: a diagram slides through a wire. -/
@[reassoc]
theorem swap_natural (a : Hom R i j) :
    (a ⊠ idn 1) ≫ swaps j = swaps i ≫ tensor (idn 1) a rfl rfl := by
  obtain ⟨a, rfl⟩ := mk_surjective a
  exact sound (.rule (.swap_natural a))

/-! ### The rules as equalities -/

/-- The swap is an involution. -/
@[reassoc] theorem swapSwap : (swap ≫ swap : Hom R 2 2) = idn 2 := by
  simpa only [zw_mk, Axiom.lhs, Axiom.rhs, Category.assoc] using ax (R := R) .swapSwap
/-- The left snake equation. -/
@[reassoc] theorem adj : ((idn 1 ⊠ cup) ≫ (cap ⊠ idn 1) : Hom R 1 1) = idn 1 := by
  simpa only [zw_mk, Axiom.lhs, Axiom.rhs, Category.assoc] using ax (R := R) .adj
/-- The right snake equation. -/
@[reassoc] theorem adjR : ((cup ⊠ idn 1) ≫ (idn 1 ⊠ cap) : Hom R 1 1) = idn 1 := by
  simpa only [zw_mk, Axiom.lhs, Axiom.rhs, Category.assoc] using ax (R := R) .adjR
/-- The cup is symmetric. -/
@[reassoc] theorem comCo : (cup ≫ swap : Hom R 0 2) = cup := by
  simpa only [zw_mk, Axiom.lhs, Axiom.rhs, Category.assoc] using ax (R := R) .comCo
/-- The cap is symmetric. -/
@[reassoc] theorem com : (swap ≫ cap : Hom R 2 0) = cap := by
  simpa only [zw_mk, Axiom.lhs, Axiom.rhs, Category.assoc] using ax (R := R) .com
/-- The second Reidemeister move of the crossing. -/
@[reassoc] theorem rei2 : (cross ≫ cross : Hom R 2 2) = idn 2 := by
  simpa only [zw_mk, Axiom.lhs, Axiom.rhs, Category.assoc] using ax (R := R) .rei2
/-- The third Reidemeister move of the crossing. -/
@[reassoc] theorem rei3 : ((cross ⊠ idn 1) ≫ (idn 1 ⊠ cross) ≫ (cross ⊠ idn 1) : Hom R 3 3) = (idn 1 ⊠ cross) ≫ (cross ⊠ idn 1) ≫ (idn 1 ⊠ cross) := by
  simpa only [zw_mk, Axiom.lhs, Axiom.rhs, Category.assoc] using ax (R := R) .rei3
/-- The two curls of the crossing are equal. -/
@[reassoc] theorem rei1 : (curl : Hom R 1 1) = curlRight := by
  simpa only [zw_mk, Axiom.lhs, Axiom.rhs, Category.assoc] using ax (R := R) .rei1
/-- A wire slides through a cup. -/
@[reassoc] theorem natEtaX : ((cup ⊠ idn 1) ≫ (idn 1 ⊠ cross) ≫ (cross ⊠ idn 1) : Hom R 1 3) = idn 1 ⊠ cup := by
  simpa only [zw_mk, Axiom.lhs, Axiom.rhs, Category.assoc] using ax (R := R) .natEtaX
/-- A wire slides through a cap. -/
@[reassoc] theorem natEpsX : ((idn 1 ⊠ cross) ≫ (cross ⊠ idn 1) ≫ (idn 1 ⊠ cap) : Hom R 3 1) = cap ⊠ idn 1 := by
  simpa only [zw_mk, Axiom.lhs, Axiom.rhs, Category.assoc] using ax (R := R) .natEpsX
/-- `w₃` is symmetric in its first two legs. -/
@[reassoc] theorem sym3L : (w3 ≫ (swap ⊠ idn 1) : Hom R 0 3) = w3 := by
  simpa only [zw_mk, Axiom.lhs, Axiom.rhs, Category.assoc] using ax (R := R) .sym3L
/-- `w₃` is symmetric in its last two legs. -/
@[reassoc] theorem sym3R : (w3 ≫ (idn 1 ⊠ swap) : Hom R 0 3) = w3 := by
  simpa only [zw_mk, Axiom.lhs, Axiom.rhs, Category.assoc] using ax (R := R) .sym3R
/-- `w₂` is symmetric. -/
@[reassoc] theorem sym2 : (w2 ≫ swap : Hom R 0 2) = w2 := by
  simpa only [zw_mk, Axiom.lhs, Axiom.rhs, Category.assoc] using ax (R := R) .sym2
/-- The left counit law of `w`. -/
@[reassoc] theorem unCoWL : (w ≫ (discardW ⊠ idn 1) : Hom R 1 1) = idn 1 := by
  simpa only [zw_mk, Axiom.lhs, Axiom.rhs, Category.assoc] using ax (R := R) .unCoWL
/-- The right counit law of `w`. -/
@[reassoc] theorem unCoWR : (w ≫ (idn 1 ⊠ discardW) : Hom R 1 1) = idn 1 := by
  simpa only [zw_mk, Axiom.lhs, Axiom.rhs, Category.assoc] using ax (R := R) .unCoWR
/-- `w` is coassociative and cocommutative. -/
@[reassoc] theorem natWW : (w ≫ (w ⊠ w) ≫ ((idn 1 ⊠ swap) ⊠ idn 1) : Hom R 1 4) = w ≫ (w ⊠ w) := by
  simpa only [zw_mk, Axiom.lhs, Axiom.rhs, Category.assoc] using ax (R := R) .natWW
/-- `w` slides through a crossing. -/
@[reassoc] theorem natWX : ((w ⊠ idn 1) ≫ (idn 1 ⊠ cross) ≫ (cross ⊠ idn 1) : Hom R 2 3) = cross ≫ (idn 1 ⊠ w) := by
  simpa only [zw_mk, Axiom.lhs, Axiom.rhs, Category.assoc] using ax (R := R) .natWX
/-- `w` is cocommutative for the crossing. -/
@[reassoc] theorem comCoW : (w ≫ cross : Hom R 1 2) = w := by
  simpa only [zw_mk, Axiom.lhs, Axiom.rhs, Category.assoc] using ax (R := R) .comCoW
/-- `m` and `w` form a bialgebra for the crossing. -/
@[reassoc] theorem natMW : ((w ⊠ w) ≫ ((idn 1 ⊠ cross) ⊠ idn 1) ≫ (m ⊠ m) : Hom R 2 2) = m ≫ w := by
  simpa only [zw_mk, Axiom.lhs, Axiom.rhs, Category.assoc] using ax (R := R) .natMW
/-- `w` copies the unit of `m`. -/
@[reassoc] theorem natMEtaW : (unitW ⊠ unitW : Hom R 0 2) = unitW ≫ w := by
  simpa only [zw_mk, Axiom.lhs, Axiom.rhs, Category.assoc] using ax (R := R) .natMEtaW
/-- The counit of `w` deletes the unit of `m`. -/
@[reassoc] theorem natMEtaEpsW : (idn 0 : Hom R 0 0) = unitW ≫ discardW := by
  simpa only [zw_mk, Axiom.lhs, Axiom.rhs, Category.assoc] using ax (R := R) .natMEtaEpsW
/-- The curl is the antipode. -/
@[reassoc] theorem hopf : (w ≫ (idn 1 ⊠ curl) ≫ m : Hom R 1 1) = discardW ≫ unitW := by
  simpa only [zw_mk, Axiom.lhs, Axiom.rhs, Category.assoc] using ax (R := R) .hopf
/-- The negation is an involution. -/
@[reassoc] theorem inv : (not ≫ not : Hom R 1 1) = idn 1 := by
  simpa only [zw_mk, Axiom.lhs, Axiom.rhs, Category.assoc] using ax (R := R) .inv
/-- The negation slides through a crossing up to a curl. -/
@[reassoc] theorem antNX : ((not ⊠ idn 1) ≫ cross : Hom R 2 2) = cross ≫ (curl ⊠ not) := by
  simpa only [zw_mk, Axiom.lhs, Axiom.rhs, Category.assoc] using ax (R := R) .antNX
/-- `z₃` is symmetric in its first two legs. -/
@[reassoc] theorem symZL : (z3 ≫ (swap ⊠ idn 1) : Hom R 0 3) = z3 := by
  simpa only [zw_mk, Axiom.lhs, Axiom.rhs, Category.assoc] using ax (R := R) .symZL
/-- `z₃` is symmetric in its last two legs. -/
@[reassoc] theorem symZR : (z3 ≫ (idn 1 ⊠ swap) : Hom R 0 3) = z3 := by
  simpa only [zw_mk, Axiom.lhs, Axiom.rhs, Category.assoc] using ax (R := R) .symZR
/-- The right counit law of `c`. -/
@[reassoc] theorem unCoZR : (c ≫ (idn 1 ⊠ discardZ) : Hom R 1 1) = idn 1 := by
  simpa only [zw_mk, Axiom.lhs, Axiom.rhs, Category.assoc] using ax (R := R) .unCoZR
/-- `c` is coassociative and cocommutative. -/
@[reassoc] theorem natZZ : (c ≫ (c ⊠ c) ≫ ((idn 1 ⊠ swap) ⊠ idn 1) : Hom R 1 4) = c ≫ (c ⊠ c) := by
  simpa only [zw_mk, Axiom.lhs, Axiom.rhs, Category.assoc] using ax (R := R) .natZZ
/-- The curl is a comodule homomorphism for `c`. -/
@[reassoc] theorem ph : (c ≫ (curl ⊠ idn 1) : Hom R 1 2) = curl ≫ c := by
  simpa only [zw_mk, Axiom.lhs, Axiom.rhs, Category.assoc] using ax (R := R) .ph
/-- The negation is a comonoid homomorphism for `c`. -/
@[reassoc] theorem natNC : (c ≫ (not ⊠ not) : Hom R 1 2) = not ≫ c := by
  simpa only [zw_mk, Axiom.lhs, Axiom.rhs, Category.assoc] using ax (R := R) .natNC
/-- `m` and `c` form a bialgebra. -/
@[reassoc] theorem natMC : ((c ⊠ c) ≫ ((idn 1 ⊠ swap) ⊠ idn 1) ≫ (m ⊠ m) : Hom R 2 2) = m ≫ c := by
  simpa only [zw_mk, Axiom.lhs, Axiom.rhs, Category.assoc] using ax (R := R) .natMC
/-- A copy then a multiplication is zero on `|1⟩`. -/
@[reassoc] theorem loop : (c ≫ m : Hom R 1 1) = discardW ≫ unitW := by
  simpa only [zw_mk, Axiom.lhs, Axiom.rhs, Category.assoc] using ax (R := R) .loop
/-- A crossing between two copies of the legs of a `w` is a swap. -/
@[reassoc] theorem unx : (w ≫ (c ⊠ c) ≫ ((idn 1 ⊠ cross) ⊠ idn 1) : Hom R 1 4) = w ≫ (c ⊠ c) ≫ ((idn 1 ⊠ swap) ⊠ idn 1) := by
  simpa only [zw_mk, Axiom.lhs, Axiom.rhs, Category.assoc] using ax (R := R) .unx
/-- The wire labelled `1` is the identity. -/
@[reassoc] theorem rng1 : (label 1 : Hom R 1 1) = idn 1 := by
  simpa only [zw_mk, Category.assoc] using sound (R := R) (.rule (.rng1))
/-- The wire labelled `-1` is the curl. -/
@[reassoc] theorem rngNeg : (label (-1) : Hom R 1 1) = curl := by
  simpa only [zw_mk, Category.assoc] using sound (R := R) (.rule (.rngNeg))
/-- Composition multiplies the labels. -/
@[reassoc] theorem rngMul (r s : R) : (label r ≫ label s : Hom R 1 1) = label (r * s) := by
  simpa only [zw_mk, Category.assoc] using sound (R := R) (.rule (.rngMul r s))
/-- Convolution by `w` and `m` adds the labels. -/
@[reassoc] theorem rngAdd (r s : R) : (w ≫ (label r ⊠ label s) ≫ m : Hom R 1 1) = label (r + s) := by
  simpa only [zw_mk, Category.assoc] using sound (R := R) (.rule (.rngAdd r s))
/-- A label is a comonoid homomorphism for `w`. -/
@[reassoc] theorem natRC (r : R) : (w ≫ (label r ⊠ label r) : Hom R 1 2) = label r ≫ w := by
  simpa only [zw_mk, Category.assoc] using sound (R := R) (.rule (.natRC r))
/-- The counit of `w` deletes a label. -/
@[reassoc] theorem natREps (r : R) : (discardW : Hom R 1 0) = label r ≫ discardW := by
  simpa only [zw_mk, Category.assoc] using sound (R := R) (.rule (.natREps r))
/-- A label is a comodule homomorphism for `c`. -/
@[reassoc] theorem phR (r : R) : (c ≫ (label r ⊠ idn 1) : Hom R 1 2) = label r ≫ c := by
  simpa only [zw_mk, Category.assoc] using sound (R := R) (.rule (.phR r))

/-- Moving one wire through one wire is the swap. -/
theorem swaps_one : (swaps 1 : Hom R 2 2) = swap := by
  simpa only [zw_mk] using sound (Diagram.swaps_one (R := R))

/-- Moving the last of three wires to the front, as two swaps. -/
theorem swaps_two : (swaps 2 : Hom R 3 3) = (idn 1 ⊠ swap) ≫ (swap ⊠ idn 1) := by
  simpa only [zw_mk] using sound (Diagram.swaps_two (R := R))

/-- Moving the last of three wires to the front, then back. -/
theorem swaps_two_inv : ((swaps 2 : Hom R 3 3) ≫ (swap ⊠ idn 1) ≫ (idn 1 ⊠ swap)) = idn 3 := by
  rw [swaps_two, Category.assoc, whiskerRight_comp_assoc, swapSwap, tensor_id, Category.id_comp,
    whiskerLeft_comp, swapSwap, tensor_id]

end Hom

end DisCoLean.ZW
