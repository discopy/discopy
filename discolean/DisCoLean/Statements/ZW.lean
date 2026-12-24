import DisCoLean.ZW

/-!
# What is proved of the ZW calculus

The qubit ZW calculus of Hadzihasanovic over a commutative ring `R`,
arXiv:1709.08086, Chapter 5: its diagrams, its rules, its matrices and its
normal form. The
definitions are restated by `rfl`, and a theorem names the broken
implementation it rules out where that is not plain from its statement. `Audit.lean` covers this file. No module of
DisCoPy implements this calculus: `discopy.photonic.core.zw` is the bosonic
one, of infinite dimension.
-/

namespace DisCoLean.Statements.ZW
open _root_.DisCoLean.ZW _root_.DisCoLean.ZW.Diagram

universe u

variable {R : Type u} [CommRing R] {n k l n' k' : ℕ}

/-! ## Definitions -/

/-- The composition of two diagrams is the product of their matrices, the
tensor their Kronecker product and the identity the identity matrix. -/
theorem eval_def (a : Diagram R n k) (b : Diagram R k l) (c : Diagram R n' k')
    (o : Bits (k + k')) (i : Bits (n + n')) :
    (Diagram.id n : Diagram R n n).eval = 1 ∧ (a ⨾ b).eval = b.eval * a.eval ∧
      (a ⊗ c).eval o i = a.eval (o.left rfl) (i.left rfl) * c.eval (o.right rfl) (i.right rfl) :=
  ⟨rfl, rfl, rfl⟩

/-- The matrices of the generators, Section 5.2 of the thesis: the swap, the
cup `|00⟩ + |11⟩`, the cap, the crossing with its sign on `|11⟩`, the black
nodes `|01⟩ + |10⟩` and `|001⟩ + |010⟩ + |100⟩`, the white node
`|000⟩ + |111⟩` and the label `|0⟩⟨0| + r |1⟩⟨1|`. -/
theorem eval_gen (r : R) (o₂ i₂ : Bits 2) (o₃ : Bits 3) (o₁ i₁ : Bits 1) (e : Bits 0) :
    (swap : Diagram R 2 2).eval o₂ i₂ = (if o₂ 0 = i₂ 1 ∧ o₂ 1 = i₂ 0 then 1 else 0) ∧
    (cup : Diagram R 0 2).eval o₂ e = (if o₂ 0 = o₂ 1 then 1 else 0) ∧
    (cap : Diagram R 2 0).eval e i₂ = (if i₂ 0 = i₂ 1 then 1 else 0) ∧
    (cross : Diagram R 2 2).eval o₂ i₂ =
      (if o₂ 0 = i₂ 1 ∧ o₂ 1 = i₂ 0 then (if i₂ 0 && i₂ 1 then -1 else 1) else 0) ∧
    (w2 : Diagram R 0 2).eval o₂ e = (if o₂ 0 = !o₂ 1 then 1 else 0) ∧
    (w3 : Diagram R 0 3).eval o₃ e =
      (if (o₃ 0 && !o₃ 1 && !o₃ 2) || (!o₃ 0 && o₃ 1 && !o₃ 2) || (!o₃ 0 && !o₃ 1 && o₃ 2)
        then 1 else 0) ∧
    (z3 : Diagram R 0 3).eval o₃ e = (if o₃ 0 = o₃ 1 ∧ o₃ 1 = o₃ 2 then 1 else 0) ∧
    (label r).eval o₁ i₁ = (if o₁ 0 = i₁ 0 then (if i₁ 0 then r else 1) else 0) :=
  ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩

omit [CommRing R] in
/-- The maps the rules are stated on, Definitions 5.4 to 5.8: the negation,
the comultiplication `w` and its transpose `m`, the copy `c` and the curl. -/
theorem derived_def :
    (not : Diagram R 1 1) = (id 1 ⊗ w2) ⨾ (cap ⊗ id 1) ∧
    (w : Diagram R 1 2) = not ⨾ (id 1 ⊗ w3) ⨾ (cap ⊗ id 2) ∧
    (m : Diagram R 2 1) =
      (cup ⊗ id 2) ⨾ (id 1 ⊗ w ⊗ id 2) ⨾ (id 2 ⊗ cap ⊗ id 1) ⨾ (id 1 ⊗ cap) ∧
    (c : Diagram R 1 2) = (id 1 ⊗ z3) ⨾ (cap ⊗ id 2) ∧
    (curl : Diagram R 1 1) = (cup ⊗ id 1) ⨾ (id 1 ⊗ cross) ⨾ (cap ⊗ id 1) :=
  ⟨rfl, rfl, rfl, rfl, rfl⟩

/-- The rules of the labels, Definition 5.9: composition multiplies them and
convolution by `w` and `m` adds them. -/
theorem rule_labels (r s : R) :
    label r ⨾ label s ≈ label (r * s) ∧ w ⨾ (label r ⊗ label s) ⨾ m ≈ label (r + s) ∧
      label (1 : R) ≈ id 1 ∧ label (-1 : R) ≈ curl :=
  ⟨.rule (.rngMul r s), .rule (.rngAdd r s), .rule .rng1, .rule .rngNeg⟩

/-! ## Theorems -/

/-- The calculus is sound: two diagrams the rules prove equal have the same
matrix, over every commutative ring.
Rules out: an axiom that fails on some basis state, e.g. `unx` with a swap for
the crossing on both sides of a `w` it does not follow. -/
theorem sound {a b : Diagram R n k} (h : a ≈ b) : a.eval = b.eval := h.sound

/-- Every axiom with no label holds of the matrices: there are 33 of them.
Rules out: a transcription of an axiom of the thesis with a mirrored leg. -/
theorem axiom_sound (v : Axiom n k) : (v.lhs R).eval = (v.rhs R).eval := v.sound

/-- The semantics is natural in the ring: the matrix of the image of a diagram
under a ring homomorphism is the image of its matrix.
Rules out: a generator whose matrix has an entry that is not built from its
label, `0`, `1` and `-1`. -/
theorem eval_map {S : Type u} [CommRing S] (f : R →+* S) (a : Diagram R n k) :
    (a.map f).eval = a.eval.map f := a.eval_map f

/-- The symmetry of `n` wires and one moves the last bit to the front. -/
theorem swaps_eval (o : Bits (1 + n)) (i : Bits (n + 1)) :
    (swaps n : Diagram R (n + 1) (1 + n)).eval o i =
      if o = (i.right rfl).append (i.left rfl) then 1 else 0 := swaps_isFun n o i

/-- The calculus is universal, Theorem 5.18 of the thesis: every matrix over
`R` is the matrix of a diagram, its normal form.
Rules out: a normal form that adds two states by merging wires of the wrong
pairs, or that bends an input to the wrong output. -/
theorem universal (A : Matrix (Bits k) (Bits n) R) : (nf A).eval = A := eval_nf A

/-- Normal forms are unique: two diagrams have the same matrix exactly when
they have the same normal form, so the calculus is complete as soon as every
diagram is equal in it to its normal form. -/
theorem nf_unique {a b : Diagram R n k} : nf a.eval = nf b.eval ↔ a.eval = b.eval :=
  nf_eval_eq_iff

/-- The controlled state of `v` sends `|0⟩` to `|0…0⟩` and `|1⟩` to `v`. -/
theorem ctrl_eval (v : Bits n → R) (o : Bits n) (i : Bits 1) :
    (ctrl v).eval o i = if i 0 then v o else if o = (fun _ => false) then 1 else 0 :=
  ctrl_isCtrl v o i

/-- A first derived rule, by the rules alone: `w` is cocommutative for the
swap, from `nat^w_w` and the two counit laws. -/
theorem w_swap : (w : Diagram R 1 2) ⨾ swap ≈ w := Diagram.w_swap

/-! ## Completeness -/

/-- The calculus is complete as soon as the states in normal form are closed
under each generator applied at any position: two diagrams with the same matrix
are then equal by the rules. Rules out: a reduction of completeness to
closures that forgets a generator or a position. -/
theorem complete_of_closure (H : Hom.Closure R) {a b : Diagram R n k} (h : a.eval = b.eval) :
    a ≈ b :=
  DisCoLean.ZW.complete_of_closure H h

/-- The sum of two controlled states is a controlled state. Rules out: a sum
that merges the copies of the control of the two branches without multiplying
them. -/
theorem ctrl_plus {a b : Hom R 1 n} (ha : Hom.Ctrl a) (hb : Hom.Ctrl b) :
    Hom.Ctrl (Hom.plus a b) :=
  ha.plus hb

/-- The states in normal form are closed under a swap at any position. Rules
out: a closure that holds on the first two wires only. -/
theorem closed_swap : Hom.ClosedUnder (R := R) .swap := Hom.closedUnder_swap

/-- The states in normal form are closed under a label at any position. Rules
out: a label that scales the `|0⟩` branch of a node too. -/
theorem closed_label (r : R) : Hom.ClosedUnder (.label r) := Hom.closedUnder_label r

/-- The tensor of two controlled states under one control is a controlled
state. Rules out: a tensor that holds only when one of the two is a product of
single wires, since `w` is not a comonoid homomorphism for the merge. -/
theorem ctrl_tensor {a : Hom R 1 n} {y : Hom R 1 k} (ha : Hom.Ctrl a) (hy : Hom.Ctrl y) :
    Hom.Ctrl (CategoryTheory.CategoryStruct.comp Hom.c (Hom.tensor a y rfl rfl)) :=
  ha.tensor hy rfl

/-- The states in normal form are closed under a cup at any position. Rules
out: a cup that is in normal form only on its own, with no state beside it. -/
theorem closed_cup : Hom.ClosedUnder (R := R) .cup := Hom.closedUnder_cup

/-- The states in normal form are closed under a `w₂` at any position. -/
theorem closed_w2 : Hom.ClosedUnder (R := R) .w2 := Hom.closedUnder_w2

/-- The states in normal form are closed under a `w₃` at any position. -/
theorem closed_w3 : Hom.ClosedUnder (R := R) .w3 := Hom.closedUnder_w3

/-- The states in normal form are closed under a `z₃` at any position. -/
theorem closed_z3 : Hom.ClosedUnder (R := R) .z3 := Hom.closedUnder_z3

/-- The states in normal form are closed under a cap at any position: the
trace, Lemma 5.24 of the thesis. -/
theorem closed_cap : Hom.ClosedUnder (R := R) .cap := Hom.closedUnder_cap

/-- A crossing of the first two wires of a controlled state exchanges its two
middle branches and negates its last one, `|11⟩`. Rules out: a crossing that
is a swap, or that puts its sign on another branch. -/
theorem ctrl_cross {x00 x01 x10 x11 : Hom R 1 n} (h : n + 1 + 1 = 2 + n) :
    CategoryTheory.CategoryStruct.comp
        (Hom.plus (Hom.zeroCons (Hom.plus (Hom.zeroCons x00) (Hom.copyCons x01)))
          (Hom.copyCons (Hom.plus (Hom.zeroCons x10) (Hom.copyCons x11))))
        (Hom.tensor Hom.cross (Hom.idn n) h h)
      = Hom.plus (Hom.zeroCons (Hom.plus (Hom.zeroCons x00) (Hom.copyCons x10)))
          (Hom.copyCons (Hom.plus (Hom.zeroCons x01) (Hom.copyCons
            (CategoryTheory.CategoryStruct.comp (Hom.label (-1)) x11)))) :=
  Hom.plus_cons_cons_cross x00 x01 x10 x11 h

/-- The states in normal form are closed under a crossing at any position. -/
theorem closed_cross : Hom.ClosedUnder (R := R) .cross := Hom.closedUnder_cross

/-- The states in normal form are closed under every generator at any
position: the hypothesis of `complete_of_closure`. -/
theorem closure : Hom.Closure R := DisCoLean.ZW.closure

/-- The ZW calculus is complete, Theorem 5.27 of the thesis: two diagrams with
the same matrix over `R` are equal in the calculus. Rules out: a set of rules
that misses an equation between two diagrams of the same matrix. -/
theorem complete {a b : Diagram R n k} (h : a.eval = b.eval) : a ≈ b :=
  DisCoLean.ZW.complete h

/-- The rules prove two diagrams equal exactly when they have the same matrix:
soundness and completeness. -/
theorem eqv_iff {a b : Diagram R n k} : a ≈ b ↔ a.eval = b.eval := DisCoLean.ZW.eqv_iff

/-- Every diagram rewrites to the normal form of its matrix. Rules out: a
normal form that some diagram of its matrix does not reach. -/
theorem eqv_nf (a : Diagram R n k) : a ≈ nf a.eval := DisCoLean.ZW.eqv_nf a

end DisCoLean.Statements.ZW
