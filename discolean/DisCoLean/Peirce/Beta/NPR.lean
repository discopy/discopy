import DisCoLean.Peirce.Beta.Model

/-!
# The axioms of NPR and their soundness

The laws of `discopy.peirce.beta.NPR`, Fig. 9 of Bonchi, Di Giorgio, Haydon
and Sobociński (arXiv:2401.07055), under the same names but for
`copy_counitality` and `merge_unitality`, each split in a `_left` and a
`_right` law, with the equations of the symmetric monoidal structure the paper
calls structural congruence (Table 1). `double_cutting` and `de_morgan` are
identities of diagrams here, `Diagram.neg_neg` and `Diagram.de_morgan`.

The paper defines the mirror image of a box by bending its wires (Table 1).
Here `converse c R` is a generator, as `R[::-1]` is in the Python, and
`box_unit` alone says only that each of a box and its converse is linear
adjoint to the cut of the other: reading the converse as a second, unrelated
box validates every other law, so that `box R ≲ converse R` has no derivation
for a proposition `R` (commit f7e3292a1 checks this countermodel).
`converse_cup` and `converse_cap` say what the paper defines: a box slides
through a cup or a cap as its converse, so that a proposition derives its
converse, `prop_converse`. They are axioms of a box only, as the definition
is: every diagram slides through as its mirror image in every model,
`eval_converse_cup` and `eval_converse_cap`. `discopy.peirce.beta.NPR` has
neither yet.

The laws of the wires are stated on one wire, but for the linear Frobenius
laws, `linear_frobenius_black_white` and `linear_frobenius_white_black`, on
`n` wires: Definition 6.1 of the long version (arXiv:2505.05306) states them
for every object, as `discopy.peirce.beta.NPR` does for every type. On one
wire they are the case `n = 1`, `linear_frobenius_black_white_one`, and no
derivation of the laws of `n` wires from those of one is known
(rel-int/discopy-next#1100): it would distribute a white wire over a black
tensor.

`box_unit` and `converse_unit` are axioms of a box only, the four of Fig. 6
of the long version, Remark 5.9: a box and its converse of each colour are
left linear adjoint to the cut of the mirror image: `box_unit .white R` is
`(τR◦)`, `converse_unit .black R` is `(τR•)`, and `(γR◦)` and `(γR•)` are the
`negate` of `converse_unit .white R` and of `box_unit .black R`.
`discopy.peirce.beta.NPR` states
`box_unit` for every diagram: here that is a lemma, `linear_adjoint` in
`Derived.lean`, by induction on the diagram, and it holds in every model,
`eval_unit`.

`Derives d e`, `d ≲ e`, is the least precongruence for both compositions and
both tensors that holds the laws, and that a cut turns upside down: `negate`
is how `discopy.peirce.beta` states a law once on `Diagram` and applies it in
`Assertion` as stated and in `Denial` backwards, on black diagrams. Each law
is stated in the sheet of assertion, with black generators where the Python
states it with cuts, e.g. `linear_frobenius_black_white` and the linear
adjunctions of Fig. 4 and 5; the black figures of the paper, Fig. 3, are
their `negate`.

`soundness`: what is derived holds in every model, the empty one included.
-/

namespace DisCoLean.Peirce.Beta

open Diagram

variable {S : Signature}

/-- The black composition, the relative sum `d.relative_sum(e)`. -/
infixl:60 " ⨟ " => comp Colour.black
/-- The black tensor, `d.par(e)`. -/
infixl:65 " ⅋ " => tensor Colour.black

/-- The equations of NPR, each in white. -/
inductive Equation : {n m : ℕ} → Diagram S n m → Diagram S n m → Prop
  | comp_assoc {n m k l} (d : Diagram S n m) (e : Diagram S m k) (f : Diagram S k l) :
      Equation ((d ⨾ e) ⨾ f) (d ⨾ (e ⨾ f))
  | id_left {n m} (d : Diagram S n m) : Equation (ids .white n ⨾ d) d
  | id_right {n m} (d : Diagram S n m) : Equation (d ⨾ ids .white m) d
  | tensor_assoc {n m n' m' n'' m''} (d : Diagram S n m) (e : Diagram S n' m')
      (f : Diagram S n'' m'') : Equation ((d ⊗ e) ⊗ f)
        ((d ⊗ (e ⊗ f)).cast (Nat.add_assoc ..).symm (Nat.add_assoc ..).symm)
  | tensor_unit_left {n m} (d : Diagram S n m) :
      Equation (unit .white ⊗ d) (d.cast (Nat.zero_add n).symm (Nat.zero_add m).symm)
  | tensor_unit_right {n m} (d : Diagram S n m) : Equation (d ⊗ unit .white) d
  | interchange {n m k n' m' k'} (d : Diagram S n m) (e : Diagram S n' m')
      (f : Diagram S m k) (g : Diagram S m' k') :
      Equation ((d ⊗ e) ⨾ (f ⊗ g)) ((d ⨾ f) ⊗ (e ⨾ g))
  | swap_involution :
      Equation (swap .white ⨾ swap .white) (wire .white ⊗ wire .white : Diagram S 2 2)
  | swap_naturality {n m} (d : Diagram S n m) (o : ℕ) :
      Equation ((d ⊗ ids .white o) ⨾ swaps .white m o)
        (swaps .white n o ⨾ (ids .white o ⊗ d))
  | copy_coassociativity :
      Equation (copy .white ⨾ (copy .white ⊗ wire .white : Diagram S 2 3))
        (copy .white ⨾ (wire .white ⊗ copy .white : Diagram S 2 3))
  | copy_counitality_left :
      Equation (copy .white ⨾ (discard .white ⊗ wire .white : Diagram S 2 1)) (wire .white)
  | copy_counitality_right :
      Equation (copy .white ⨾ (wire .white ⊗ discard .white : Diagram S 2 1)) (wire .white)
  | copy_cocommutativity : Equation (copy .white ⨾ swap .white) (copy .white)
  | merge_associativity :
      Equation ((merge .white ⊗ wire .white : Diagram S 3 2) ⨾ merge .white)
        ((wire .white ⊗ merge .white : Diagram S 3 2) ⨾ merge .white)
  | merge_unitality_left :
      Equation ((start .white ⊗ wire .white : Diagram S 1 2) ⨾ merge .white) (wire .white)
  | merge_unitality_right :
      Equation ((wire .white ⊗ start .white : Diagram S 1 2) ⨾ merge .white) (wire .white)
  | merge_commutativity : Equation (swap .white ⨾ merge .white) (merge .white)
  | frobenius_law :
      Equation ((copy .white ⊗ wire .white : Diagram S 2 3) ⨾ (wire .white ⊗ merge .white : Diagram S 3 2))
        ((wire .white ⊗ copy .white : Diagram S 2 3) ⨾ (merge .white ⊗ wire .white : Diagram S 3 2))
  | eye_popping : Equation (copy .white ⨾ merge .white) (wire .white)
  | linear_frobenius_black_white (n : ℕ) :
      Equation ((copies .black n ⊗ ids .white n) ⨾
          (ids .white n ⊗ merges .white n).cast (Nat.add_assoc n n n).symm rfl)
        ((ids .white n ⊗ copies .white n) ⨾
          (merges .black n ⊗ ids .white n).cast (Nat.add_assoc n n n) rfl)
  | linear_frobenius_white_black (n : ℕ) :
      Equation ((copies .white n ⊗ ids .white n) ⨾
          (ids .white n ⊗ merges .black n).cast (Nat.add_assoc n n n).symm rfl)
        ((ids .white n ⊗ copies .black n) ⨾
          (merges .white n ⊗ ids .white n).cast (Nat.add_assoc n n n) rfl)
  | converse_cup (R : S.Box) :
      Equation ((box .white R ⊗ ids .white (S.cod R)) ⨾ cups .white (S.cod R))
        ((ids .white (S.dom R) ⊗ converse .white R) ⨾ cups .white (S.dom R))
  | converse_cap (R : S.Box) :
      Equation (caps .white (S.cod R) ⨾ (converse .white R ⊗ ids .white (S.cod R)))
        (caps .white (S.dom R) ⨾ (ids .white (S.dom R) ⊗ box .white R))

/-- The inequations of NPR, each in white: the first entails the second. -/
inductive Inequation : {n m : ℕ} → Diagram S n m → Diagram S n m → Prop
  | discard_counit : Inequation (start .white ⨾ discard .white) (unit .white)
  | copy_counit :
      Inequation (merge .white ⨾ copy .white) (wire .white ⊗ wire .white : Diagram S 2 2)
  | discard_unit : Inequation (wire .white) (discard .white ⨾ start .white)
  | copy_unit : Inequation (wire .white) (copy .white ⨾ merge .white)
  | copying {n m} (d : Diagram S n m) :
      Inequation (d ⨾ copies .white m) (copies .white n ⨾ (d ⊗ d))
  | discarding {n m} (d : Diagram S n m) :
      Inequation (d ⨾ discards .white m) (discards .white n)
  | linear_distributivity_left {n m k l} (d : Diagram S n m) (e : Diagram S m k)
      (f : Diagram S k l) : Inequation (d ⨾ (e ⨟ f)) ((d ⨾ e) ⨟ f)
  | linear_distributivity_right {n m k l} (d : Diagram S n m) (e : Diagram S m k)
      (f : Diagram S k l) : Inequation ((d ⨟ e) ⨾ f) (d ⨟ (e ⨾ f))
  | swap_white_unit :
      Inequation (wire .white ⊗ wire .white : Diagram S 2 2) (swap .white ⨟ swap .black)
  | swap_black_unit :
      Inequation (wire .white ⊗ wire .white : Diagram S 2 2) (swap .black ⨟ swap .white)
  | box_unit (c : Colour) (R : S.Box) :
      Inequation (ids .white (S.dom R)) (box c R ⨟ converse c.swap R)
  | converse_unit (c : Colour) (R : S.Box) :
      Inequation (ids .white (S.cod R)) (converse c R ⨟ box c.swap R)
  | par_identity : Inequation (wire .white ⊗ wire .white : Diagram S 2 2) (wire .white ⅋ wire .white)
  | linear_strength_left {a b c d' e' f'} (d : Diagram S a b) (e : Diagram S b c)
      (f : Diagram S d' e') (g : Diagram S e' f') :
      Inequation ((d ⨟ e) ⊗ (f ⨟ g)) ((d ⊗ f) ⨟ (e ⅋ g))
  | linear_strength_right {a b c d' e' f'} (d : Diagram S a b) (e : Diagram S b c)
      (f : Diagram S d' e') (g : Diagram S e' f') :
      Inequation ((d ⨟ e) ⊗ (f ⨟ g)) ((d ⅋ f) ⨟ (e ⊗ g))
  | copy_black_merge_unit : Inequation (wire .white) (copy .white ⨟ merge .black)
  | discard_black_start_unit :
      Inequation (wire .white) (discard .white ⨟ start .black)
  | black_copy_merge_unit : Inequation (wire .white) (copy .black ⨟ merge .white)
  | black_discard_start_unit :
      Inequation (wire .white) (discard .black ⨟ start .white)
  | merge_black_copy_unit :
      Inequation (wire .white ⊗ wire .white : Diagram S 2 2) (merge .white ⨟ copy .black)
  | start_black_discard_unit :
      Inequation (unit .white) (start .white ⨟ discard .black)
  | black_merge_copy_unit :
      Inequation (wire .white ⊗ wire .white : Diagram S 2 2) (merge .black ⨟ copy .white)
  | black_start_discard_unit :
      Inequation (unit .white) (start .black ⨟ discard .white)

/-- The derivations of NPR, syntactic inclusion: the least precongruence that
holds the laws, closed under the cut. -/
inductive Derives : {n m : ℕ} → Diagram S n m → Diagram S n m → Prop
  | refl {n m} (d : Diagram S n m) : Derives d d
  | trans {n m} {d e f : Diagram S n m} : Derives d e → Derives e f → Derives d f
  | equation {n m} {d e : Diagram S n m} : Equation d e → Derives d e
  | equation_symm {n m} {d e : Diagram S n m} : Equation d e → Derives e d
  | inequation {n m} {d e : Diagram S n m} : Inequation d e → Derives d e
  | comp {n m k} (c : Colour) {d d' : Diagram S n m} {e e' : Diagram S m k} :
      Derives d d' → Derives e e' → Derives (comp c d e) (comp c d' e')
  | tensor {n m n' m'} (c : Colour) {d d' : Diagram S n m} {e e' : Diagram S n' m'} :
      Derives d d' → Derives e e' → Derives (tensor c d e) (tensor c d' e')
  | negate {n m} {d e : Diagram S n m} : Derives d e → Derives e.neg d.neg

@[inherit_doc] infix:50 " ≲ " => Derives

/-- Semantic inclusion: in every model, the first relation is in the second. -/
def Entails {n m} (d e : Diagram S n m) : Prop :=
  ∀ (M : Model S) (xs ys : List M.X), xs.length = n → ys.length = m →
    M.eval d xs ys → M.eval e xs ys

@[inherit_doc] infix:50 " ≦ " => Entails

namespace Soundness

theorem exists_length_zero {α} (P : List α → Prop) :
    (∃ ys : List α, ys.length = 0 ∧ P ys) ↔ P [] := by
  simp [List.length_eq_zero_iff]
theorem exists_length_one {α} (P : List α → Prop) :
    (∃ ys : List α, ys.length = 1 ∧ P ys) ↔ ∃ a, P [a] := by
  simp [List.length_eq_one_iff]
theorem exists_length_two {α} (P : List α → Prop) :
    (∃ ys : List α, ys.length = 2 ∧ P ys) ↔ ∃ a b, P [a, b] := by
  simp [List.length_eq_two]
theorem exists_length_three {α} (P : List α → Prop) :
    (∃ ys : List α, ys.length = 3 ∧ P ys) ↔ ∃ a b c, P [a, b, c] := by
  simp [List.length_eq_three]
theorem forall_length_zero {α} (P : List α → Prop) :
    (∀ ys : List α, ys.length = 0 → P ys) ↔ P [] := by
  simp [List.length_eq_zero_iff]
theorem forall_length_one {α} (P : List α → Prop) :
    (∀ ys : List α, ys.length = 1 → P ys) ↔ ∀ a, P [a] := by
  simp [List.length_eq_one_iff]
theorem forall_length_two {α} (P : List α → Prop) :
    (∀ ys : List α, ys.length = 2 → P ys) ↔ ∀ a b, P [a, b] := by
  simp [List.length_eq_two]; exact ⟨fun h a b => h _ a b rfl, fun h _ a b e => e ▸ h a b⟩
theorem forall_length_three {α} (P : List α → Prop) :
    (∀ ys : List α, ys.length = 3 → P ys) ↔ ∀ a b c, P [a, b, c] := by
  simp [List.length_eq_three]
  exact ⟨fun h a b c => h _ a b c rfl, fun h _ a b c e => e ▸ h a b c⟩

/-- Unfold a law on lists of at most three elements into first-order logic. -/
macro "npr_auto" : tactic => `(tactic| (
  intro M xs ys hx hy
  rcases xs with _ | ⟨a, _ | ⟨b, _ | ⟨c, _ | ⟨d, xs⟩⟩⟩⟩ <;> simp at hx <;>
  rcases ys with _ | ⟨a', _ | ⟨b', _ | ⟨c', _ | ⟨d', ys⟩⟩⟩⟩ <;> simp at hy <;>
  simp [Model.eval, Colour.paint, exists_length_zero, exists_length_one,
    exists_length_two, exists_length_three, forall_length_zero, forall_length_one,
    forall_length_two, forall_length_three] <;> grind))

open Model in
theorem eval_comp_assoc {n m k l} (M : Model S) (d : Diagram S n m) (e : Diagram S m k)
    (f : Diagram S k l) (xs zs : List M.X) :
    M.eval ((d ⨾ e) ⨾ f) xs zs ↔ M.eval (d ⨾ (e ⨾ f)) xs zs := by
  simp only [eval]
  constructor
  · rintro ⟨ws, hw, ⟨ys, hy, h1, h2⟩, h3⟩; exact ⟨ys, hy, h1, ws, hw, h2, h3⟩
  · rintro ⟨ys, hy, h1, ws, hw, h2, h3⟩; exact ⟨ws, hw, ⟨ys, hy, h1, h2⟩, h3⟩

/-- Split the lists of a law at the lengths of its wires. -/
theorem split {α} {n k} {xs : List α} (h : xs.length = n + k) :
    ∃ a b, xs = a ++ b ∧ a.length = n ∧ b.length = k := Model.exists_append xs h

/-- Lists of at least `n` elements, those of a composite of `n` wires. -/
theorem take_append_drop_length {α} {n k} {ws : List α} (h : ws.length = n + k) :
    (ws.take n).length = n ∧ (ws.drop n).length = k := by
  simp; omega

open Model in
/-- Every diagram is left linear adjoint to the cut of its mirror image, in
every model: `Inequation.box_unit` and `Inequation.converse_unit` are the law
of a box and of its converse. -/
theorem eval_unit {n m} (M : Model S) (d : Diagram S n m) (xs zs : List M.X)
    (h : M.eval (ids .white n) xs zs) : M.eval (d ⨟ d.op.neg) xs zs := by
  simp only [eval, (isFun_ids _).2, id] at h ⊢
  obtain ⟨-, rfl⟩ := h
  intro ys _
  rw [eval_neg, eval_op]
  exact em _

open Model in
/-- Every diagram slides through a cup as its mirror image, in every model:
`Equation.converse_cup` is the law of a box. -/
theorem eval_converse_cup {n m} (M : Model S) (d : Diagram S n m) (xs ys : List M.X)
    (hx : xs.length = n + m) (hy : ys.length = 0) :
    M.eval ((d ⊗ ids .white m) ⨾ cups .white m) xs ys
      ↔ M.eval ((ids .white n ⊗ d.op) ⨾ cups .white n) xs ys := by
  obtain ⟨a, b, rfl, ha, hb⟩ := split hx
  obtain rfl := List.length_eq_zero_iff.1 hy
  have l : M.eval ((d ⊗ ids .white _) ⨾ cups .white _) (a ++ b) [] ↔ M.eval d a b := by
    simp only [eval, eval_cups, (isFun_ids _).2, id, List.take_left' ha, List.drop_left' ha]
    constructor
    · rintro ⟨_, -, ⟨h1, -, h2⟩, -, zs, hz, rfl⟩
      rw [List.take_left' hz] at h1; rw [List.drop_left' hz] at h2
      exact h2 ▸ h1
    · intro h
      exact ⟨b ++ b, by simp [hb], ⟨by rwa [List.take_left' hb], hb,
        by rw [List.drop_left' hb]⟩, trivial, b, hb, rfl⟩
  have r : M.eval ((ids .white _ ⊗ d.op) ⨾ cups .white _) (a ++ b) [] ↔ M.eval d a b := by
    simp only [eval, eval_cups, (isFun_ids _).2, id, eval_op, List.take_left' ha,
      List.drop_left' ha]
    constructor
    · rintro ⟨_, -, ⟨⟨-, h1⟩, h2⟩, -, zs, hz, rfl⟩
      rw [List.take_left' hz] at h1; rw [List.drop_left' hz] at h2
      exact h1 ▸ h2
    · intro h
      exact ⟨a ++ a, by simp [ha], ⟨⟨ha, by rw [List.take_left' ha]⟩,
        by rwa [List.drop_left' ha]⟩, trivial, a, ha, rfl⟩
  rw [l, r]

open Model in
/-- Every diagram slides through a cap as its mirror image, in every model:
`Equation.converse_cap` is the law of a box. -/
theorem eval_converse_cap {n m} (M : Model S) (d : Diagram S n m) (xs ys : List M.X)
    (hx : xs.length = 0) (hy : ys.length = n + m) :
    M.eval (caps .white m ⨾ (d.op ⊗ ids .white m)) xs ys
      ↔ M.eval (caps .white n ⨾ (ids .white n ⊗ d)) xs ys := by
  obtain ⟨a, b, rfl, ha, hb⟩ := split hy
  obtain rfl := List.length_eq_zero_iff.1 hx
  have l : M.eval (caps .white _ ⨾ (d.op ⊗ ids .white _)) [] (a ++ b) ↔ M.eval d a b := by
    simp only [eval, eval_caps, (isFun_ids _).2, id, eval_op, List.take_left' ha,
      List.drop_left' ha]
    constructor
    · rintro ⟨_, -, ⟨-, zs, hz, rfl⟩, h1, -, h2⟩
      rw [List.take_left' hz] at h1; rw [List.drop_left' hz] at h2
      exact h2 ▸ h1
    · intro h
      exact ⟨b ++ b, by simp [hb], ⟨trivial, b, hb, rfl⟩, by rwa [List.take_left' hb],
        by rw [List.drop_left' hb]; exact hb, by rw [List.drop_left' hb]⟩
  have r : M.eval (caps .white _ ⨾ (ids .white _ ⊗ d)) [] (a ++ b) ↔ M.eval d a b := by
    simp only [eval, eval_caps, (isFun_ids _).2, id, List.take_left' ha, List.drop_left' ha]
    constructor
    · rintro ⟨_, -, ⟨-, zs, hz, rfl⟩, ⟨-, h1⟩, h2⟩
      rw [List.take_left' hz] at h1; rw [List.drop_left' hz] at h2
      exact h1 ▸ h2
    · intro h
      exact ⟨a ++ a, by simp [ha], ⟨trivial, a, ha, rfl⟩, ⟨by rw [List.take_left' ha]; exact ha,
        by rw [List.take_left' ha]⟩, by rwa [List.drop_left' ha]⟩
  rw [l, r]

open Model in
/-- The black copy of `n` wires then the white merge, on lists split at `n`:
the second input is the second output, and the first input is not both. -/
theorem eval_black_copies_merges (M : Model S) (n : ℕ) {x u a b : List M.X}
    (hx : x.length = n) (ha : a.length = n) (hb : b.length = n) :
    M.eval ((copies .black n ⊗ ids .white n) ⨾
        (ids .white n ⊗ merges .white n).cast (Nat.add_assoc n n n).symm rfl) (x ++ u) (a ++ b)
      ↔ u = b ∧ ¬(a = x ∧ b = x) := by
  have hc : (copies .black n : Diagram S n (n + n)) = (copies .white n).neg := by simp [Colour.swap]
  simp only [eval, eval_cast, hc, eval_neg, (isFun_copies n).2, (isFun_ids n).2, eval_merges, id,
    List.take_left' hx, List.drop_left' hx, List.take_left' ha, List.drop_left' ha]
  constructor
  · rintro ⟨zs, -, ⟨h1, -, h2⟩, ⟨-, h3⟩, -, h4⟩
    have hz : zs = a ++ (b ++ b) := by rw [← List.take_append_drop n zs, ← h3, h4]
    subst hz
    rw [← List.append_assoc, List.drop_left' (by simp [ha, hb])] at h2
    rw [← List.append_assoc, List.take_left' (by simp [ha, hb])] at h1
    refine ⟨h2.symm, fun h => h1 ⟨hx, ?_⟩⟩
    rw [h.1, h.2]
  · rintro ⟨rfl, h⟩
    refine ⟨a ++ (u ++ u), by simp [ha, hb]; omega, ⟨?_, hb, ?_⟩, ⟨by simp [ha], ?_⟩, hb, ?_⟩
    · rw [← List.append_assoc, List.take_left' (by simp [ha, hb])]
      rintro ⟨-, h'⟩
      obtain ⟨h1, h2⟩ := List.append_inj h' (ha.trans hx.symm)
      exact h ⟨h1, h2⟩
    · rw [← List.append_assoc, List.drop_left' (by simp [ha, hb])]
    · rw [List.take_left' ha]
    · rw [List.drop_left' ha]

open Model in
/-- The white copy of `n` wires then the black merge, on lists split at `n`. -/
theorem eval_copies_black_merges (M : Model S) (n : ℕ) {x u a b : List M.X}
    (hx : x.length = n) (hu : u.length = n) (ha : a.length = n) (hb : b.length = n) :
    M.eval ((ids .white n ⊗ copies .white n) ⨾
        (merges .black n ⊗ ids .white n).cast (Nat.add_assoc n n n) rfl) (x ++ u) (a ++ b)
      ↔ u = b ∧ ¬(a = x ∧ b = x) := by
  have hm : (merges .black n : Diagram S (n + n) n) = (merges .white n).neg := by
    simp [Colour.swap]
  simp only [eval, eval_cast, hm, eval_neg, (isFun_copies n).2, (isFun_ids n).2, eval_merges, id,
    List.take_left' hx, List.drop_left' hx, List.take_left' ha, List.drop_left' ha]
  constructor
  · rintro ⟨zs, -, ⟨⟨-, h1⟩, -, h2⟩, h3, -, h4⟩
    have hz : zs = x ++ (u ++ u) := by rw [← List.take_append_drop n zs, h1, h2]
    subst hz
    rw [← List.append_assoc, List.drop_left' (by simp [hx, hu])] at h4
    rw [← List.append_assoc, List.take_left' (by simp [hx, hu])] at h3
    refine ⟨h4.symm, fun h => h3 ⟨ha, ?_⟩⟩
    rw [h.1, ← h4, h.2]
  · rintro ⟨rfl, h⟩
    refine ⟨x ++ (u ++ u), by simp [hx, hu], ⟨⟨hx, ?_⟩, hu, ?_⟩, ?_,
      by simp [hx, hu], ?_⟩
    · rw [List.take_left' hx]
    · rw [List.drop_left' hx]
    · rw [← List.append_assoc, List.take_left' (by simp [hx, hu])]
      rintro ⟨-, h'⟩
      obtain ⟨h1, h2⟩ := List.append_inj h' (hx.trans ha.symm)
      exact h ⟨h1.symm, h1 ▸ h2⟩
    · rw [← List.append_assoc, List.drop_left' (by simp [hx, hu])]

open Model in
/-- The white copy of `n` wires then the black merge: the first input is the
first output, and the second input is not both. -/
theorem eval_copies_black_merges' (M : Model S) (n : ℕ) {x u a b : List M.X}
    (hx : x.length = n) (hu : u.length = n) (ha : a.length = n) (hb : b.length = n) :
    M.eval ((copies .white n ⊗ ids .white n) ⨾
        (ids .white n ⊗ merges .black n).cast (Nat.add_assoc n n n).symm rfl) (x ++ u) (a ++ b)
      ↔ a = x ∧ ¬(b = x ∧ u = x) := by
  have hm : (merges .black n : Diagram S (n + n) n) = (merges .white n).neg := by
    simp [Colour.swap]
  simp only [eval, eval_cast, hm, eval_neg, (isFun_copies n).2, (isFun_ids n).2, eval_merges, id,
    List.take_left' hx, List.drop_left' hx, List.take_left' ha, List.drop_left' ha]
  constructor
  · rintro ⟨zs, -, ⟨⟨-, h1⟩, -, h2⟩, ⟨-, h3⟩, h4⟩
    have hz : zs = x ++ (x ++ u) := by
      rw [← List.take_append_drop (n + n) zs, h1, h2, List.append_assoc]
    subst hz
    rw [List.take_left' hx] at h3
    rw [List.drop_left' hx] at h4
    exact ⟨h3, fun h => h4 ⟨hb, by rw [h.1, h.2]⟩⟩
  · rintro ⟨rfl, h⟩
    refine ⟨a ++ (a ++ u), by simp [ha, hu]; omega, ⟨⟨ha, ?_⟩, hu, ?_⟩, ⟨by simp [ha], ?_⟩, ?_⟩
    · rw [← List.append_assoc, List.take_left' (by simp [ha])]
    · rw [← List.append_assoc, List.drop_left' (by simp [ha])]
    · rw [List.take_left' ha]
    · rw [List.drop_left' ha]
      rintro ⟨-, h'⟩
      obtain ⟨h1, h2⟩ := List.append_inj h' (ha.trans hb.symm)
      exact h ⟨h1.symm, h1 ▸ h2⟩

open Model in
/-- The black copy of `n` wires then the white merge, the other way. -/
theorem eval_black_copies_merges' (M : Model S) (n : ℕ) {x u a b : List M.X}
    (hx : x.length = n) (hu : u.length = n) (ha : a.length = n) (hb : b.length = n) :
    M.eval ((ids .white n ⊗ copies .black n) ⨾
        (merges .white n ⊗ ids .white n).cast (Nat.add_assoc n n n) rfl) (x ++ u) (a ++ b)
      ↔ a = x ∧ ¬(b = x ∧ u = x) := by
  have hc : (copies .black n : Diagram S n (n + n)) = (copies .white n).neg := by simp [Colour.swap]
  simp only [eval, eval_cast, hc, eval_neg, (isFun_copies n).2, (isFun_ids n).2, eval_merges, id,
    List.take_left' hx, List.drop_left' hx, List.take_left' ha, List.drop_left' ha]
  constructor
  · rintro ⟨zs, -, ⟨⟨-, h1⟩, h2⟩, ⟨-, h3⟩, -, h4⟩
    have hz : zs = a ++ (a ++ b) := by
      rw [← List.take_append_drop (n + n) zs, h3, h4, List.append_assoc]
    subst hz
    rw [List.take_left' ha] at h1
    rw [List.drop_left' ha] at h2
    exact ⟨h1, fun h => h2 ⟨hu, by rw [h1, h.1, h.2]⟩⟩
  · rintro ⟨rfl, h⟩
    refine ⟨a ++ (a ++ b), by simp [ha, hb], ⟨⟨ha, ?_⟩, ?_⟩, ⟨ha, ?_⟩,
      by simp [ha, hb], ?_⟩
    · rw [List.take_left' ha]
    · rw [List.drop_left' ha]
      rintro ⟨-, h'⟩
      obtain ⟨h1, h2⟩ := List.append_inj h' (ha.trans hu.symm)
      exact h ⟨h1 ▸ h2, h1.symm⟩
    · rw [← List.append_assoc, List.take_left' (by simp [ha])]
    · rw [← List.append_assoc, List.drop_left' (by simp [ha])]

open Model in
theorem equation_sound {n m} {d e : Diagram S n m} (h : Equation d e) :
    ∀ (M : Model S) (xs ys : List M.X), xs.length = n → ys.length = m →
      (M.eval d xs ys ↔ M.eval e xs ys) := by
  cases h with
  | comp_assoc d e f => intro M xs ys _ _; exact eval_comp_assoc M d e f xs ys
  | id_left d =>
    intro M xs ys hx _
    simp only [eval, (isFun_ids _).2, id]
    constructor
    · rintro ⟨_, _, ⟨_, rfl⟩, h'⟩; exact h'
    · exact fun h' => ⟨xs, hx, ⟨hx, rfl⟩, h'⟩
  | id_right d =>
    intro M xs ys _ hy
    simp only [eval, (isFun_ids _).2, id]
    constructor
    · rintro ⟨_, _, h', _, rfl⟩; exact h'
    · exact fun h' => ⟨ys, hy, h', hy, rfl⟩
  | tensor_assoc d e f =>
    intro M xs ys hx hy
    obtain ⟨ab, c, rfl, hab, rfl⟩ := split hx
    obtain ⟨a, b, rfl, rfl, rfl⟩ := split hab
    obtain ⟨ab', c', rfl, hab', rfl⟩ := split hy
    obtain ⟨a', b', rfl, rfl, rfl⟩ := split hab'
    simp [eval, eval_cast, List.take_append, List.drop_append, List.take_of_length_le,
      List.drop_eq_nil_of_le, and_assoc]
  | tensor_unit_left d =>
    intro M xs ys _ _
    simp [eval, eval_cast, Colour.paint]
  | tensor_unit_right d =>
    intro M xs ys hx hy
    simp [eval, Colour.paint, List.take_of_length_le, List.drop_eq_nil_of_le, hx, hy]
  | interchange d e f g =>
    intro M xs zs hx hz
    obtain ⟨a, b, rfl, rfl, rfl⟩ := split hx
    obtain ⟨c, c', rfl, rfl, rfl⟩ := split hz
    simp only [eval, List.take_left, List.drop_left]
    constructor
    · rintro ⟨ws, hw, ⟨h1, h2⟩, h3, h4⟩
      have := take_append_drop_length hw
      exact ⟨⟨_, this.1, h1, h3⟩, ⟨_, this.2, h2, h4⟩⟩
    · rintro ⟨⟨w, rfl, h1, h3⟩, ⟨w', rfl, h2, h4⟩⟩
      exact ⟨w ++ w', by simp, by simp [h1, h2], by simp [h3, h4]⟩
  | @swap_naturality n m d o =>
    intro M xs zs hx hz
    obtain ⟨a, b, rfl, rfl, rfl⟩ := split hx
    obtain ⟨c, c', rfl, hc, hc'⟩ := split hz
    have rhs : M.eval (swaps .white a.length b.length ⨾ (ids .white b.length ⊗ d))
        (a ++ b) (c ++ c') ↔ M.eval d a c' ∧ c = b := by
      simp [eval, (isFun_swaps _ _).2, (isFun_ids _).2, List.take_left' hc,
        List.drop_left' hc]
      tauto
    rw [rhs]
    simp only [eval, (isFun_swaps _ _).2, (isFun_ids _).2, List.take_left,
      List.drop_left, id]
    constructor
    · rintro ⟨ws, hw, ⟨h1, -, h2⟩, -, h3⟩
      rw [h2] at h3
      obtain ⟨h4, h5⟩ := List.append_inj h3 hc
      exact ⟨h5 ▸ h1, h4⟩
    · rintro ⟨h1, rfl⟩
      refine ⟨c' ++ c, by simp; omega, ⟨by simpa [List.take_left' hc'] using h1, by simp,
        by simp [List.drop_left' hc']⟩, by simp; omega, by simp [List.drop_left' hc',
        List.take_left' hc']⟩
  | converse_cup R =>
    intro M xs ys hx hy; exact eval_converse_cup M (box .white R) xs ys hx hy
  | converse_cap R =>
    intro M xs ys hx hy; exact eval_converse_cap M (box .white R) xs ys hx hy
  | swap_involution => npr_auto
  | copy_coassociativity => npr_auto
  | copy_counitality_left => npr_auto
  | copy_counitality_right => npr_auto
  | copy_cocommutativity => npr_auto
  | merge_associativity => npr_auto
  | merge_unitality_left => npr_auto
  | merge_unitality_right => npr_auto
  | merge_commutativity => npr_auto
  | frobenius_law => npr_auto
  | eye_popping => npr_auto
  | linear_frobenius_black_white n =>
    intro M xs ys hx hy
    obtain ⟨x, u, rfl, hx, hu⟩ := split hx
    obtain ⟨a, b, rfl, ha, hb⟩ := split hy
    rw [eval_black_copies_merges M n hx ha hb, eval_copies_black_merges M n hx hu ha hb]
  | linear_frobenius_white_black n =>
    intro M xs ys hx hy
    obtain ⟨x, u, rfl, hx, hu⟩ := split hx
    obtain ⟨a, b, rfl, ha, hb⟩ := split hy
    rw [eval_copies_black_merges' M n hx hu ha hb, eval_black_copies_merges' M n hx hu ha hb]

open Model in
theorem inequation_sound {n m} {d e : Diagram S n m} (h : Inequation d e) : d ≦ e := by
  cases h with
  | copying d =>
    intro M xs zs hx hz h
    simp only [eval, (isFun_copies _).2] at h ⊢
    obtain ⟨ys, hy, h1, -, rfl⟩ := h
    refine ⟨xs ++ xs, by simp; omega, ⟨hx, rfl⟩, ?_⟩
    simp [List.take_left' hx, List.drop_left' hx, List.take_left' hy,
      List.drop_left' hy, h1]
  | discarding d =>
    intro M xs zs hx _ h
    simp only [eval, (isFun_discards _).2] at h ⊢
    obtain ⟨_, _, _, -, rfl⟩ := h
    exact ⟨hx, rfl⟩
  | linear_distributivity_left d e f =>
    intro M xs zs _ _ h
    simp only [eval] at h ⊢
    obtain ⟨ys, hy, h1, h2⟩ := h
    intro ws hw
    rcases h2 ws hw with h2 | h2
    · exact Or.inl ⟨ys, hy, h1, h2⟩
    · exact Or.inr h2
  | linear_distributivity_right d e f =>
    intro M xs zs _ _ h
    simp only [eval] at h ⊢
    obtain ⟨ws, hw, h1, h2⟩ := h
    intro ys hy
    rcases h1 ys hy with h1 | h1
    · exact Or.inl h1
    · exact Or.inr ⟨ws, hw, h1, h2⟩
  | box_unit c R => intro M xs zs _ _ h; exact eval_unit M (box c R) xs zs h
  | converse_unit c R => intro M xs zs _ _ h; exact eval_unit M (converse c R) xs zs h
  | linear_strength_left d e f g =>
    intro M xs zs hx hz h
    obtain ⟨a, b, rfl, rfl, rfl⟩ := split hx
    obtain ⟨c, c', rfl, rfl, rfl⟩ := split hz
    simp only [eval, List.take_left, List.drop_left] at h ⊢
    intro ws hw
    rcases h.1 (ws.take _) (take_append_drop_length hw).1 with h1 | h1 <;>
    rcases h.2 (ws.drop _) (take_append_drop_length hw).2 with h2 | h2
    · exact Or.inl ⟨h1, h2⟩
    all_goals tauto
  | linear_strength_right d e f g =>
    intro M xs zs hx hz h
    obtain ⟨a, b, rfl, rfl, rfl⟩ := split hx
    obtain ⟨c, c', rfl, rfl, rfl⟩ := split hz
    simp only [eval, List.take_left, List.drop_left] at h ⊢
    intro ws hw
    rcases h.1 (ws.take _) (take_append_drop_length hw).1 with h1 | h1 <;>
    rcases h.2 (ws.drop _) (take_append_drop_length hw).2 with h2 | h2
    · exact Or.inl (Or.inl h1)
    all_goals tauto
  | discard_counit => npr_auto
  | copy_counit => npr_auto
  | discard_unit => npr_auto
  | copy_unit => npr_auto
  | swap_white_unit => npr_auto
  | swap_black_unit => npr_auto
  | par_identity => npr_auto
  | copy_black_merge_unit => npr_auto
  | discard_black_start_unit => npr_auto
  | black_copy_merge_unit => npr_auto
  | black_discard_start_unit => npr_auto
  | merge_black_copy_unit => npr_auto
  | start_black_discard_unit => npr_auto
  | black_merge_copy_unit => npr_auto
  | black_start_discard_unit => npr_auto

end Soundness

open Model Soundness in
/-- **Soundness**: what NPR derives holds in every model, the empty one
included. -/
theorem soundness {n m} {d e : Diagram S n m} (h : d ≲ e) : d ≦ e := by
  induction h with
  | refl d => exact fun _ _ _ _ _ h => h
  | trans _ _ ih ih' =>
    exact fun M xs ys hx hy h => ih' M xs ys hx hy (ih M xs ys hx hy h)
  | equation h =>
    exact fun M xs ys hx hy => (equation_sound h M xs ys hx hy).1
  | equation_symm h =>
    exact fun M xs ys hx hy => (equation_sound h M xs ys hx hy).2
  | inequation h => exact inequation_sound h
  | comp c _ _ ih ih' =>
    intro M xs zs hx hz h
    cases c with
    | white =>
      obtain ⟨ys, hy, h1, h2⟩ := h
      exact ⟨ys, hy, ih M xs ys hx hy h1, ih' M ys zs hy hz h2⟩
    | black =>
      intro ys hy
      exact (h ys hy).imp (ih M xs ys hx hy) (ih' M ys zs hy hz)
  | tensor c _ _ ih ih' =>
    intro M xs ys hx hy h
    have hx' := take_append_drop_length hx
    have hy' := take_append_drop_length hy
    cases c with
    | white =>
      exact ⟨ih M _ _ hx'.1 hy'.1 h.1, ih' M _ _ hx'.2 hy'.2 h.2⟩
    | black =>
      exact h.imp (ih M _ _ hx'.1 hy'.1) (ih' M _ _ hx'.2 hy'.2)
  | negate _ ih =>
    intro M xs ys hx hy h
    rw [eval_neg] at h ⊢
    exact fun h' => h (ih M xs ys hx hy h')

/-! ## A proposition is its converse

With `box_unit` alone, `box R ≲ converse R` had no derivation for a box `R` of
no wire, though it holds in every model (commit f7e3292a1, `not_complete`).
The cup of no wire is no diagram, so `converse_cup` on `R` says it. -/

/-- A relation of no wire before the cup of no wire is the relation. -/
theorem cups_zero_left (b : Diagram S 0 0) :
    (b ⊗ ids .white 0) ⨾ cups .white 0 ≲ b ∧ b ≲ (b ⊗ ids .white 0) ⨾ cups .white 0 :=
  ⟨((Derives.comp .white (.refl (b ⊗ unit .white)) (.equation (.id_left (unit .white)))).trans
      (.equation (.id_right (b ⊗ unit .white)))).trans (.equation (.tensor_unit_right b)),
    ((Derives.equation_symm (.tensor_unit_right b)).trans
      (.equation_symm (.id_right (b ⊗ unit .white)))).trans
      (.comp .white (.refl (b ⊗ unit .white)) (.equation_symm (.id_left (unit .white))))⟩

/-- The same on the other side of the cup. -/
theorem cups_zero_right (c : Diagram S 0 0) :
    (ids .white 0 ⊗ c) ⨾ cups .white 0 ≲ c ∧ c ≲ (ids .white 0 ⊗ c) ⨾ cups .white 0 :=
  ⟨((Derives.comp .white (.refl (unit .white ⊗ c)) (.equation (.id_left (unit .white)))).trans
      (.equation (.id_right (unit .white ⊗ c)))).trans (.equation (.tensor_unit_left c)),
    ((Derives.equation_symm (.tensor_unit_left c)).trans
      (.equation_symm (.id_right (unit .white ⊗ c)))).trans
      (.comp .white (.refl (unit .white ⊗ c)) (.equation_symm (.id_left (unit .white))))⟩

/-- Two relations of no wire, one sliding through the cup as the other,
derive each other. -/
theorem of_cups_zero {n m} {b : Diagram S n m} {c : Diagram S m n} (hn : n = 0) (hm : m = 0)
    (h : (b ⊗ ids .white m) ⨾ cups .white m ≲ (ids .white n ⊗ c) ⨾ cups .white n)
    (h' : (ids .white n ⊗ c) ⨾ cups .white n ≲ (b ⊗ ids .white m) ⨾ cups .white m) :
    b.cast hn hm ≲ c.cast hm hn ∧ c.cast hm hn ≲ b.cast hn hm := by
  subst hn; subst hm
  exact ⟨(cups_zero_left b).2.trans (h.trans (cups_zero_right c).1),
    (cups_zero_right c).2.trans (h'.trans (cups_zero_left b).1)⟩

/-- **A proposition is its converse**: a box of no wire and its converse
derive each other, by `converse_cup`. The laws with `box_unit` alone do not
derive it. -/
theorem prop_converse (R : S.Box) (hd : S.dom R = 0) (hc : S.cod R = 0) :
    (box .white R).cast hd hc ≲ (converse .white R).cast hc hd
      ∧ (converse .white R).cast hc hd ≲ (box .white R).cast hd hc :=
  of_cups_zero hd hc (.equation (.converse_cup R)) (.equation_symm (.converse_cup R))

end DisCoLean.Peirce.Beta
