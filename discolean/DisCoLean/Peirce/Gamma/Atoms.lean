import DisCoLean.Peirce.Gamma.Kripke

/-!
# A bubble is a box of NPR

The signature `S.flat` of beta has the boxes of `S` and one more for each
bubble, an `Atom`: an accessibility relation and the diagram inside, from the
agents and the inputs of that diagram to its outputs. A diagram of gamma is a
diagram of beta of this signature, `Diagram.flat`, a bubble the box of its
atom and its mirror image the converse, and every diagram of beta of `S.flat`
is one of gamma, `Diagram.unflat`: the two are inverse, `flat_unflat` and
`unflat_flat`, and the cut of the one is the cut of the other, `flat_neg`.

So the laws of NPR are laws of gamma, with a bubble for a box. They are
sound: at a world of a Kripke model the boxes and the bubbles are relations
on the individuals, a model of beta of `S.flat`, `Kripke.flat`, which reads a
diagram of gamma as the Kripke model does at that world, `Kripke.eval_flat`.

The wires of gamma are those of beta of this signature: the identities,
`Diagram.ids`, the true predicate, `Diagram.top`, and the conjunction,
`Diagram.conj`, are the diagrams of beta, read back.
-/

namespace DisCoLean.Peirce.Gamma

open Beta (Colour)

/-- What a bubble is made of: an accessibility relation and the diagram
inside. -/
structure Atom (S : Signature) where
  r : S.Rel
  n : ℕ
  m : ℕ
  d : Diagram S n m

/-- The signature of beta whose boxes are the boxes and the bubbles: a bubble
goes from the agents of its relation and the inputs of the diagram inside to
its outputs. -/
def Signature.flat (S : Signature) : Beta.Signature where
  Box := S.Box ⊕ Atom S
  dom
    | .inl R => S.dom R
    | .inr a => S.agents a.r + a.n
  cod
    | .inl R => S.cod R
    | .inr a => a.m

variable {S : Signature}

/-- A generator of a colour as a diagram of beta of the boxes and the
bubbles. -/
def Gen.flat (c : Colour) : {n m : ℕ} → Gen S n m → Beta.Diagram S.flat n m
  | _, _, .unit => .unit c
  | _, _, .wire => .wire c
  | _, _, .swap => .swap c
  | _, _, .copy => .copy c
  | _, _, .discard => .discard c
  | _, _, .merge => .merge c
  | _, _, .start => .start c
  | _, _, .box R => .box (S := S.flat) c (.inl R)
  | _, _, .converse R => .converse (S := S.flat) c (.inl R)

namespace Diagram

/-- A diagram of gamma as a diagram of beta: a bubble is the box of its atom,
and its mirror image the converse of that box. -/
def flat : {n m : ℕ} → Diagram S n m → Beta.Diagram S.flat n m
  | _, _, .gen c g => g.flat c
  | _, _, .comp c d e => .comp c d.flat e.flat
  | _, _, .tensor c d e => .tensor c d.flat e.flat
  | _, _, .bubble c r d => .box (S := S.flat) c (.inr ⟨r, _, _, d⟩)
  | _, _, .bubbleOp c r d => .converse (S := S.flat) c (.inr ⟨r, _, _, d⟩)

/-- A diagram of beta of the boxes and the bubbles as a diagram of gamma. -/
def unflat : {n m : ℕ} → Beta.Diagram S.flat n m → Diagram S n m
  | _, _, .unit c => .gen c .unit
  | _, _, .wire c => .gen c .wire
  | _, _, .swap c => .gen c .swap
  | _, _, .copy c => .gen c .copy
  | _, _, .discard c => .gen c .discard
  | _, _, .merge c => .gen c .merge
  | _, _, .start c => .gen c .start
  | _, _, .box c B =>
    match B with
    | .inl R => .gen c (.box R)
    | .inr a => .bubble c a.r a.d
  | _, _, .converse c B =>
    match B with
    | .inl R => .gen c (.converse R)
    | .inr a => .bubbleOp c a.r a.d
  | _, _, .comp c d e => .comp c (unflat d) (unflat e)
  | _, _, .tensor c d e => .tensor c (unflat d) (unflat e)

@[simp] theorem flat_unflat {n m} (q : Beta.Diagram S.flat n m) : (unflat q).flat = q := by
  induction q with
  | box c B => cases B <;> rfl
  | converse c B => cases B <;> rfl
  | comp c d e ihd ihe => simp [unflat, flat, ihd, ihe]
  | tensor c d e ihd ihe => simp [unflat, flat, ihd, ihe]
  | _ => rfl

@[simp] theorem unflat_flat {n m} (d : Diagram S n m) : unflat d.flat = d := by
  induction d with
  | gen c g => cases g <;> rfl
  | comp c d e ihd ihe => simp [unflat, flat, ihd, ihe]
  | tensor c d e ihd ihe => simp [unflat, flat, ihd, ihe]
  | bubble c r d | bubbleOp c r d => rfl

/-- The cut of a diagram of gamma is its cut in beta. -/
@[simp] theorem flat_neg {n m} (d : Diagram S n m) : d.neg.flat = d.flat.neg := by
  induction d with
  | gen c g => cases g <;> rfl
  | comp c d e ihd ihe => simp [neg, flat, Beta.Diagram.neg, ihd, ihe]
  | tensor c d e ihd ihe => simp [neg, flat, Beta.Diagram.neg, ihd, ihe]
  | bubble c r d | bubbleOp c r d => rfl

@[simp] theorem unflat_neg {n m} (q : Beta.Diagram S.flat n m) : unflat q.neg = (unflat q).neg := by
  rw [← unflat_flat (unflat q).neg, flat_neg, flat_unflat]

theorem flat_cast {n m n' m'} (h : n = n') (h' : m = m') (d : Diagram S n m) :
    (d.cast h h').flat = d.flat.cast h h' := by
  subst h; subst h'; rfl

/-- The identity of `n` wires. -/
abbrev ids (n : ℕ) : Diagram S n n := unflat (.ids .white n)

/-- The true predicate of `n` wires, their discards. -/
abbrev top (n : ℕ) : Diagram S n 0 := unflat (.discards .white n)

/-- The conjunction of two relations, `d & e`: copy, both, merge. -/
def conj {n m} (d e : Diagram S n m) : Diagram S n m :=
  unflat (Beta.Diagram.conj d.flat e.flat)

end Diagram

namespace Kripke

variable (K : Kripke S)

/-- The model of beta at a world: the boxes there, and each bubble as the
relation it reads as. -/
def flat (w : K.W) : Beta.Model S.flat where
  X := K.D
  R
    | .inl R, xs, ys => K.I w R xs ys
    | .inr a, xs, ys =>
        ∀ v, K.R a.r w (xs.take (S.agents a.r)) v → K.eval a.d v (xs.drop (S.agents a.r)) ys

variable {K}

/-- A diagram of gamma reads at a world as it does, a diagram of beta, in the
model of beta there. -/
theorem eval_flat {n m} (d : Diagram S n m) (w : K.W) (xs ys : List K.D) :
    (K.flat w).eval d.flat xs ys ↔ K.eval d w xs ys := by
  induction d generalizing xs ys with
  | gen c g => cases g <;> cases c <;> exact Iff.rfl
  | comp c d e ihd ihe =>
    cases c
    · exact exists_congr fun zs => and_congr Iff.rfl (and_congr (ihd xs zs) (ihe zs ys))
    · exact forall_congr' fun zs => imp_congr Iff.rfl (or_congr (ihd xs zs) (ihe zs ys))
  | tensor c d e ihd ihe =>
    cases c
    · exact and_congr (ihd _ _) (ihe _ _)
    · exact or_congr (ihd _ _) (ihe _ _)
  | bubble c r d | bubbleOp c r d => exact Iff.rfl

/-- A diagram of beta of the boxes and the bubbles reads in the model of beta
at a world as the diagram of gamma does there. -/
theorem eval_unflat {n m} (q : Beta.Diagram S.flat n m) (w : K.W) (xs ys : List K.D) :
    K.eval (.unflat q) w xs ys ↔ (K.flat w).eval q xs ys := by
  rw [← eval_flat, Diagram.flat_unflat]

/-- A conjunction reads as both relations. -/
theorem eval_conj {n m} (d e : Diagram S n m) (w : K.W) (xs ys : List K.D)
    (hx : xs.length = n) (hy : ys.length = m) :
    K.eval (d.conj e) w xs ys ↔ K.eval d w xs ys ∧ K.eval e w xs ys :=
  (eval_unflat _ w xs ys).trans ((Beta.Model.eval_conj (M := K.flat w) _ _ xs ys hx hy).trans
    (and_congr (eval_flat d w xs ys) (eval_flat e w xs ys)))

end Kripke

end DisCoLean.Peirce.Gamma
