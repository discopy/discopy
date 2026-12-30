import DisCoLean.ZW.Rules

/-!
# Derived rules of the ZW calculus

Equalities the rules of `DisCoLean/ZW/Rules.lean` prove, towards the
rewriting of a diagram to its normal form, arXiv:1709.08086, Section 5.2: so
far, that `w` is cocommutative for the swap, which the thesis reads off the
symmetry of `w₃` in a sentence after Definition 5.7.
-/

namespace DisCoLean.ZW

universe u

open Diagram

variable {R : Type u} [CommRing R] {n m : ℕ}

instance : Trans (Eqv : Diagram R n m → Diagram R n m → Prop) Eqv Eqv := ⟨Eqv.trans⟩

namespace Eqv

/-- Whisker a diagram on the right of an equation. -/
theorem whiskerRight {k l : ℕ} {a a' : Diagram R n m} (h : a ≈ a') (b : Diagram R k l) :
    a ⊗ b ≈ a' ⊗ b := .tensor rfl rfl h (.refl b)
/-- Whisker a diagram on the left of an equation. -/
theorem whiskerLeft {k l : ℕ} (b : Diagram R k l) {a a' : Diagram R n m} (h : a ≈ a') :
    b ⊗ a ≈ b ⊗ a' := .tensor rfl rfl (.refl b) h
/-- Pre-compose both sides of an equation. -/
theorem compLeft {k : ℕ} (a : Diagram R n m) {b b' : Diagram R m k} (h : b ≈ b') :
    a ⨾ b ≈ a ⨾ b' := .comp (.refl a) h
/-- Post-compose both sides of an equation. -/
theorem compRight {k : ℕ} {a a' : Diagram R n m} (h : a ≈ a') (b : Diagram R m k) :
    a ⨾ b ≈ a' ⨾ b := .comp h (.refl b)
/-- The identity is a left unit of composition. -/
theorem idComp (a : Diagram R n m) : id n ⨾ a ≈ a := .rule (.id_comp a)
/-- The identity is a right unit of composition. -/
theorem compId (a : Diagram R n m) : a ⨾ id m ≈ a := .rule (.comp_id a)
/-- Composition is associative. -/
theorem compAssoc {k l : ℕ} (a : Diagram R n m) (b : Diagram R m k) (c : Diagram R k l) :
    a ⨾ b ⨾ c ≈ a ⨾ (b ⨾ c) := .rule (.comp_assoc a b c)
/-- The interchange law of a strict monoidal category. -/
theorem interchange {k n' m' k' : ℕ} (a : Diagram R n m) (b : Diagram R n' m')
    (c : Diagram R m k) (d : Diagram R m' k') : (a ⊗ b) ⨾ (c ⊗ d) ≈ (a ⨾ c) ⊗ (b ⨾ d) :=
  .rule (.tensor_comp a b c d rfl rfl rfl)
/-- A tensor as a box on the left whiskered, then a box on the right. -/
theorem whiskerSeqL {k l : ℕ} (a : Diagram R n m) (b : Diagram R k l) :
    (a ⊗ id k) ⨾ (id m ⊗ b) ≈ a ⊗ b :=
  (interchange a (id k) (id m) b).trans (.tensor rfl rfl (compId a) (idComp b))
/-- A tensor as a box on the right whiskered, then a box on the left. -/
theorem whiskerSeqR {k l : ℕ} (a : Diagram R n m) (b : Diagram R k l) :
    (id n ⊗ b) ⨾ (a ⊗ id l) ≈ a ⊗ b :=
  (interchange (id n) b a (id l)).trans (.tensor rfl rfl (idComp a) (compId b))
/-- The swap is an involution, so a diagram into two wires is unchanged by two
swaps appended. -/
theorem reSwap (a : Diagram R n 2) : a ≈ (a ⨾ swap) ⨾ swap :=
  ((compId a).symm.trans (compLeft _ (Eqv.rule (.ax .swapSwap)).symm)).trans (compAssoc _ _ _).symm

end Eqv

/-- Split an `Eqv` goal through composition and tensor, closing reflexive
leaves, so only the genuinely different sub-diagrams of the two sides remain
as goals. -/
syntax "zw_cong" : tactic
macro_rules
  | `(tactic| zw_cong) =>
    `(tactic| repeat' first
        | exact Eqv.refl _
        | apply Eqv.comp
        | apply Eqv.tensor rfl rfl)

/-- Re-bracket a tensor at concrete arity, `(a ⊗ b) ⊗ c ≈ a ⊗ (b ⊗ c)`: the
wire counts are literals, so the `tensor_assoc` wire-count equalities are
`rfl`. `zw_assoc'` is the same the other way. -/
syntax "zw_assoc" : tactic
macro_rules
  | `(tactic| zw_assoc) =>
    `(tactic| exact Eqv.rule (Rule.tensor_assoc _ _ _ rfl rfl rfl rfl rfl rfl rfl rfl))
syntax "zw_assoc'" : tactic
macro_rules
  | `(tactic| zw_assoc') =>
    `(tactic| exact Eqv.symm (Eqv.rule (Rule.tensor_assoc _ _ _ rfl rfl rfl rfl rfl rfl rfl rfl)))
/-- The tensor of identities is the identity at concrete arity; `zw_tid'` the
other way. -/
syntax "zw_tid" : tactic
macro_rules
  | `(tactic| zw_tid) => `(tactic| exact Eqv.rule (Rule.tensor_id rfl))
syntax "zw_tid'" : tactic
macro_rules
  | `(tactic| zw_tid') => `(tactic| exact Eqv.symm (Eqv.rule (Rule.tensor_id rfl)))

open Eqv

namespace Diagram

/-- The counits of `w` on the outer two of four wires, bracketed for a swap
of the inner two or for two copies of `w`. -/
theorem counits_assoc : ((discardW ⊗ id 2) ⊗ discardW : Diagram R 4 2) ≈
    (discardW ⊗ id 1) ⊗ (id 1 ⊗ discardW) :=
  calc ((discardW ⊗ id 2) ⊗ discardW : Diagram R 4 2)
      ≈ (discardW ⊗ (id 1 ⊗ id 1)) ⊗ discardW := by zw_cong; zw_tid'
    _ ≈ ((discardW ⊗ id 1) ⊗ id 1) ⊗ discardW := by apply whiskerRight _ _; zw_assoc'
    _ ≈ (discardW ⊗ id 1) ⊗ (id 1 ⊗ discardW) := by zw_assoc

/-- Two copies of `w` with their outer legs deleted are two wires. -/
theorem w_w_counits :
    ((w ⊗ w) ⨾ ((discardW ⊗ id 1) ⊗ (id 1 ⊗ discardW)) : Diagram R 2 2) ≈ id 2 :=
  calc ((w ⊗ w) ⨾ ((discardW ⊗ id 1) ⊗ (id 1 ⊗ discardW)) : Diagram R 2 2)
      ≈ (w ⨾ (discardW ⊗ id 1)) ⊗ (w ⨾ (id 1 ⊗ discardW)) := interchange _ _ _ _
    _ ≈ id 1 ⊗ id 1 := by zw_cong <;> [exact .rule (.ax .unCoWL); exact .rule (.ax .unCoWR)]
    _ ≈ id 2 := by zw_tid

/-- A swap of the inner two of four wires slides through the counits of the
outer two. -/
theorem swap_counits :
    ((id 1 ⊗ swap ⊗ id 1) ⨾ ((discardW ⊗ id 2) ⊗ discardW) : Diagram R 4 2) ≈
      ((discardW ⊗ id 2) ⊗ discardW) ⨾ swap :=
  calc ((id 1 ⊗ swap ⊗ id 1) ⨾ ((discardW ⊗ id 2) ⊗ discardW) : Diagram R 4 2)
      ≈ ((id 1 ⨾ discardW) ⊗ (swap ⨾ id 2)) ⊗ (id 1 ⨾ discardW) :=
        (Eqv.rule (.tensor_comp _ _ _ _ rfl rfl rfl)).trans
          (.tensor rfl rfl (.rule (.tensor_comp _ _ _ _ rfl rfl rfl)) (.refl _))
    _ ≈ (discardW ⊗ swap) ⊗ discardW :=
        .tensor rfl rfl (.tensor rfl rfl (.rule (.id_comp _)) (.rule (.comp_id _)))
          (.rule (.id_comp _))
    _ ≈ ((discardW ⨾ id 0) ⊗ (id 2 ⨾ swap)) ⊗ (discardW ⨾ id 0) :=
        .symm (.tensor rfl rfl (.tensor rfl rfl (.rule (.comp_id _)) (.rule (.id_comp _)))
          (.rule (.comp_id _)))
    _ ≈ ((discardW ⊗ id 2) ⊗ discardW) ⨾ ((id 0 ⊗ swap) ⊗ id 0) :=
        .symm ((Eqv.rule (.tensor_comp _ _ _ _ rfl rfl rfl)).trans
          (.tensor rfl rfl (.rule (.tensor_comp _ _ _ _ rfl rfl rfl)) (.refl _)))
    _ ≈ ((discardW ⊗ id 2) ⊗ discardW) ⨾ swap :=
        .comp (.refl _) ((Eqv.rule (.tensor_unit _)).trans (.rule (.unit_tensor _ rfl rfl)))

/-- `w` is cocommutative for the swap: delete the outer legs of both sides
of `nat^w_w`. -/
theorem w_swap : (w : Diagram R 1 2) ⨾ swap ≈ w := by
  have hR : (w : Diagram R 1 2) ⨾ (w ⊗ w) ⨾ ((discardW ⊗ id 2) ⊗ discardW) ≈ w :=
    calc (w : Diagram R 1 2) ⨾ (w ⊗ w) ⨾ ((discardW ⊗ id 2) ⊗ discardW)
        ≈ w ⨾ ((w ⊗ w) ⨾ ((discardW ⊗ id 1) ⊗ (id 1 ⊗ discardW))) :=
          (Eqv.rule (.comp_assoc _ _ _)).trans (.comp (.refl _) (.comp (.refl _) counits_assoc))
      _ ≈ w ⨾ id 2 := .comp (.refl _) w_w_counits
      _ ≈ w := .rule (.comp_id _)
  calc (w : Diagram R 1 2) ⨾ swap
      ≈ (w ⨾ (w ⊗ w) ⨾ ((discardW ⊗ id 2) ⊗ discardW)) ⨾ swap := .comp hR.symm (.refl _)
    _ ≈ w ⨾ (w ⊗ w) ⨾ (((discardW ⊗ id 2) ⊗ discardW) ⨾ swap) := .rule (.comp_assoc _ _ _)
    _ ≈ w ⨾ (w ⊗ w) ⨾ ((id 1 ⊗ swap ⊗ id 1) ⨾ ((discardW ⊗ id 2) ⊗ discardW)) :=
        .comp (.refl _) swap_counits.symm
    _ ≈ (w ⨾ (w ⊗ w) ⨾ (id 1 ⊗ swap ⊗ id 1)) ⨾ ((discardW ⊗ id 2) ⊗ discardW) :=
        .symm (.rule (.comp_assoc _ _ _))
    _ ≈ (w ⨾ (w ⊗ w)) ⨾ ((discardW ⊗ id 2) ⊗ discardW) := .comp (.rule (.ax .natWW)) (.refl _)
    _ ≈ w := hR

/-- The symmetry of one wire and one is the swap. -/
theorem swaps_one : (swaps 1 : Diagram R 2 2) ≈ swap := by
  show (tensor (id 0) swap rfl rfl ⨾ tensor (swaps 0) (id 1) rfl rfl : Diagram R 2 2) ≈ swap
  calc (tensor (id 0) swap rfl rfl ⨾ tensor (swaps 0) (id 1) rfl rfl : Diagram R 2 2)
      ≈ swap ⨾ tensor (id 1) (id 1) rfl rfl := by
        apply Eqv.comp
        · exact .rule (.unit_tensor _ rfl rfl)
        · exact .refl _
    _ ≈ swap ⨾ id 2 := by apply compLeft; zw_tid
    _ ≈ swap := compId _

/-- Naturality of the swap over a single box: a box on the left slides to the
right through a swap. -/
theorem nat_swap (a : Diagram R 1 1) : (a ⊗ id 1) ⨾ swap ≈ swap ⨾ (id 1 ⊗ a) :=
  calc (a ⊗ id 1) ⨾ swap
      ≈ (a ⊗ id 1) ⨾ swaps 1 := compLeft _ swaps_one.symm
    _ ≈ swaps 1 ⨾ (id 1 ⊗ a) := .rule (.swap_natural a)
    _ ≈ swap ⨾ (id 1 ⊗ a) := compRight swaps_one _

/-- Mirror of `nat_swap`: a box on the right slides to the left through a
swap. -/
theorem nat_swap' (a : Diagram R 1 1) : (id 1 ⊗ a) ⨾ swap ≈ swap ⨾ (a ⊗ id 1) := by
  have hX : ((id 1 ⊗ a) ⨾ swap) ⨾ swap ≈ id 1 ⊗ a :=
    (compAssoc _ _ _).trans ((compLeft _ (Eqv.rule (.ax .swapSwap))).trans (compId _))
  have hY : (swap ⨾ (a ⊗ id 1)) ⨾ swap ≈ id 1 ⊗ a :=
    calc (swap ⨾ (a ⊗ id 1)) ⨾ swap ≈ swap ⨾ ((a ⊗ id 1) ⨾ swap) := compAssoc _ _ _
      _ ≈ swap ⨾ (swap ⨾ (id 1 ⊗ a)) := compLeft _ (nat_swap a)
      _ ≈ (swap ⨾ swap) ⨾ (id 1 ⊗ a) := (compAssoc _ _ _).symm
      _ ≈ id 1 ⊗ a := (compRight (Eqv.rule (.ax .swapSwap)) _).trans (idComp _)
  calc (id 1 ⊗ a) ⨾ swap
      ≈ (((id 1 ⊗ a) ⨾ swap) ⨾ swap) ⨾ swap := reSwap _
    _ ≈ ((swap ⨾ (a ⊗ id 1)) ⨾ swap) ⨾ swap := compRight (hX.trans hY.symm) _
    _ ≈ swap ⨾ (a ⊗ id 1) := (reSwap _).symm

/-- Naturality of the swap over two single boxes, `(a ⊗ b) ⨾ swap ≈
swap ⨾ (b ⊗ a)`. -/
theorem swap_nat (a b : Diagram R 1 1) : (a ⊗ b) ⨾ swap ≈ swap ⨾ (b ⊗ a) :=
  calc (a ⊗ b) ⨾ swap
      ≈ ((a ⊗ id 1) ⨾ (id 1 ⊗ b)) ⨾ swap := compRight (whiskerSeqL a b).symm _
    _ ≈ (a ⊗ id 1) ⨾ ((id 1 ⊗ b) ⨾ swap) := compAssoc _ _ _
    _ ≈ (a ⊗ id 1) ⨾ (swap ⨾ (b ⊗ id 1)) := compLeft _ (nat_swap' b)
    _ ≈ ((a ⊗ id 1) ⨾ swap) ⨾ (b ⊗ id 1) := (compAssoc _ _ _).symm
    _ ≈ (swap ⨾ (id 1 ⊗ a)) ⨾ (b ⊗ id 1) := compRight (nat_swap a) _
    _ ≈ swap ⨾ ((id 1 ⊗ a) ⨾ (b ⊗ id 1)) := compAssoc _ _ _
    _ ≈ swap ⨾ (b ⊗ a) := compLeft _ (whiskerSeqR b a)

/-- Moving a swap on the two passed wires of a cap to after it. -/
theorem cap_swap_out : ((cap ⊗ id 2) ⨾ swap : Diagram R 4 2) ≈ cap ⊗ swap :=
  calc ((cap ⊗ id 2) ⨾ swap : Diagram R 4 2)
      ≈ (cap ⊗ id 2) ⨾ (id 0 ⊗ swap) := compLeft _ (Eqv.rule (.unit_tensor swap rfl rfl)).symm
    _ ≈ (cap ⨾ id 0) ⊗ (id 2 ⨾ swap) := interchange _ _ _ _
    _ ≈ cap ⊗ swap := by zw_cong <;> [exact compId _; exact idComp _]

/-- Pushing a swap on the last two outputs of the white node onto its legs. -/
theorem z3_swap_push :
    ((id 1 ⊗ z3) ⨾ (id 2 ⊗ swap) : Diagram R 1 4) ≈ id 1 ⊗ (z3 ⨾ (id 1 ⊗ swap)) :=
  calc ((id 1 ⊗ z3) ⨾ (id 2 ⊗ swap) : Diagram R 1 4)
      ≈ (id 1 ⊗ z3) ⨾ (id 1 ⊗ (id 1 ⊗ swap)) := by
        apply compLeft
        calc (id 2 ⊗ swap : Diagram R 4 4) ≈ (id 1 ⊗ id 1) ⊗ swap := whiskerRight (by zw_tid') _
          _ ≈ id 1 ⊗ (id 1 ⊗ swap) := by zw_assoc
    _ ≈ (id 1 ⨾ id 1) ⊗ (z3 ⨾ (id 1 ⊗ swap)) := interchange _ _ _ _
    _ ≈ id 1 ⊗ (z3 ⨾ (id 1 ⊗ swap)) := whiskerRight (idComp _) _

/-- The copy `c` is cocommutative for the swap. -/
theorem c_swap : (c : Diagram R 1 2) ⨾ swap ≈ c :=
  calc (c : Diagram R 1 2) ⨾ swap
      ≈ (id 1 ⊗ z3) ⨾ ((cap ⊗ id 2) ⨾ swap) := compAssoc _ _ _
    _ ≈ (id 1 ⊗ z3) ⨾ (cap ⊗ swap) := compLeft _ cap_swap_out
    _ ≈ (id 1 ⊗ z3) ⨾ ((id 2 ⊗ swap) ⨾ (cap ⊗ id 2)) := compLeft _ (whiskerSeqR cap swap).symm
    _ ≈ ((id 1 ⊗ z3) ⨾ (id 2 ⊗ swap)) ⨾ (cap ⊗ id 2) := (compAssoc _ _ _).symm
    _ ≈ (id 1 ⊗ (z3 ⨾ (id 1 ⊗ swap))) ⨾ (cap ⊗ id 2) := compRight z3_swap_push _
    _ ≈ (id 1 ⊗ z3) ⨾ (cap ⊗ id 2) := compRight (whiskerLeft _ (Eqv.rule (.ax .symZR))) _

/-- A state on two wires slides a swap from its inputs to its outputs. -/
theorem state_swap2 (s : Diagram R 0 2) :
    swap ⨾ (s ⊗ id 2) ≈ (s ⊗ id 2) ⨾ (id 2 ⊗ swap) :=
  calc swap ⨾ (s ⊗ id 2)
      ≈ (id 0 ⊗ swap) ⨾ (s ⊗ id 2) := compRight (Eqv.rule (.unit_tensor swap rfl rfl)).symm _
    _ ≈ (id 0 ⨾ s) ⊗ (swap ⨾ id 2) := interchange _ _ _ _
    _ ≈ s ⊗ swap := by zw_cong <;> [exact idComp _; exact compId _]
    _ ≈ (s ⨾ id 2) ⊗ (id 2 ⨾ swap) := by zw_cong <;> [exact (compId _).symm; exact (idComp _).symm]
    _ ≈ (s ⊗ id 2) ⨾ (id 2 ⊗ swap) := (interchange _ _ _ _).symm

/-- The symmetry of two wires and one is a braid of two swaps. -/
theorem swaps_two : (swaps 2 : Diagram R 3 3) ≈ (id 1 ⊗ swap) ⨾ (swap ⊗ id 1) := by
  show ((id 1 ⊗ swap) ⨾ (swaps 1 ⊗ id 1) : Diagram R 3 3) ≈ (id 1 ⊗ swap) ⨾ (swap ⊗ id 1)
  exact compLeft _ (whiskerRight swaps_one _)

/-- The Yang-Baxter equation for the swap, derived from the naturality of the
symmetry applied to the swap itself (it is not an axiom). -/
theorem yang_baxter :
    ((swap ⊗ id 1) ⨾ (id 1 ⊗ swap) ⨾ (swap ⊗ id 1) : Diagram R 3 3)
    ≈ (id 1 ⊗ swap) ⨾ (swap ⊗ id 1) ⨾ (id 1 ⊗ swap) :=
  calc ((swap ⊗ id 1) ⨾ (id 1 ⊗ swap) ⨾ (swap ⊗ id 1) : Diagram R 3 3)
      ≈ (swap ⊗ id 1) ⨾ ((id 1 ⊗ swap) ⨾ (swap ⊗ id 1)) := compAssoc _ _ _
    _ ≈ (swap ⊗ id 1) ⨾ swaps 2 := compLeft _ swaps_two.symm
    _ ≈ swaps 2 ⨾ (id 1 ⊗ swap) := .rule (.swap_natural swap)
    _ ≈ (id 1 ⊗ swap) ⨾ (swap ⊗ id 1) ⨾ (id 1 ⊗ swap) := compRight swaps_two _

/-- Naturality of the symmetry for the cap: moving the cap past a wire is the
symmetry of two wires and one. -/
theorem cap_nat : (cap ⊗ id 1 : Diagram R 3 1) ≈ swaps 2 ⨾ (id 1 ⊗ cap) :=
  (compId _).symm.trans (.rule (.swap_natural cap))

/-- Transferring a swap through a cap: a swap on the two wires one of which a
cap consumes moves to the cap's other side. -/
theorem cap_reroute :
    ((id 1 ⊗ swap) ⨾ (cap ⊗ id 1) : Diagram R 3 1) ≈ (swap ⊗ id 1) ⨾ (id 1 ⊗ cap) := by
  have hbraid : ((id 1 ⊗ swap) ⨾ (id 1 ⊗ swap) : Diagram R 3 3) ≈ id 3 :=
    (interchange _ _ _ _).trans
      ((Eqv.tensor rfl rfl (idComp _) (Eqv.rule (.ax .swapSwap))).trans (by zw_tid))
  calc ((id 1 ⊗ swap) ⨾ (cap ⊗ id 1) : Diagram R 3 1)
      ≈ (id 1 ⊗ swap) ⨾ (swaps 2 ⨾ (id 1 ⊗ cap)) := compLeft _ cap_nat
    _ ≈ (id 1 ⊗ swap) ⨾ (((id 1 ⊗ swap) ⨾ (swap ⊗ id 1)) ⨾ (id 1 ⊗ cap)) :=
        compLeft _ (compRight swaps_two _)
    _ ≈ ((id 1 ⊗ swap) ⨾ (id 1 ⊗ swap)) ⨾ ((swap ⊗ id 1) ⨾ (id 1 ⊗ cap)) :=
        (compLeft _ (compAssoc _ _ _)).trans (compAssoc _ _ _).symm
    _ ≈ id 3 ⨾ ((swap ⊗ id 1) ⨾ (id 1 ⊗ cap)) := compRight hbraid _
    _ ≈ (swap ⊗ id 1) ⨾ (id 1 ⊗ cap) := idComp _

/-- A swap on the right two wires commutes past the middle layer of the
multiplication `m` onto the wires after the white node. -/
theorem commL2 :
    ((id 2 ⊗ swap) ⨾ ((id 1 ⊗ w) ⊗ id 2) : Diagram R 4 5)
    ≈ ((id 1 ⊗ w) ⊗ id 2) ⨾ (id 3 ⊗ swap) :=
  calc ((id 2 ⊗ swap) ⨾ ((id 1 ⊗ w) ⊗ id 2) : Diagram R 4 5)
      ≈ (id 2 ⨾ (id 1 ⊗ w)) ⊗ (swap ⨾ id 2) := interchange _ _ _ _
    _ ≈ (id 1 ⊗ w) ⊗ swap := by zw_cong <;> [exact idComp _; exact compId _]
    _ ≈ ((id 1 ⊗ w) ⨾ id 3) ⊗ (id 2 ⨾ swap) := by
        zw_cong <;> [exact (compId _).symm; exact (idComp _).symm]
    _ ≈ ((id 1 ⊗ w) ⊗ id 2) ⨾ (id 3 ⊗ swap) := (interchange _ _ _ _).symm

end Diagram

end DisCoLean.ZW
