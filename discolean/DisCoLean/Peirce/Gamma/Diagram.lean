import DisCoLean.Peirce.Beta.Model

/-!
# The diagrams of Peirce's gamma graphs

The diagrams of `discopy.peirce.gamma`: those of beta, `Beta.Diagram`, with
a bubble for each modality. A signature has the boxes of beta and a type of
accessibility relations, each with a number of agents, e.g. `Believe` and
`Desire` of one agent and `Necessary` of none in the Python. An agent is a
wire like any other, which can be named, shared, quantified and cut: a bubble
around a diagram from `n` wires to `m` goes from the agents and those `n`
wires to `m`.

A bubble is a box of NPR, as `gamma.Modality` is a `Box` in the Python: it is
white or black, and it has a mirror image. `bubble .white r d` holds of
agents at a world when `d` holds at every world `r` reaches from the world
and the agents, `Believe(d)`, `Desire(d)` and `Necessary(d)` in the Python,
and `bubble .black r d` is its cut. So `necessary r d` is the white bubble,
and `possible r d`, which holds when `d` holds at some world, is the black
bubble of the cut of `d`, `Possible(d)`. `bubbleOp c r d` is the mirror image
of `bubble c r d`, from the outputs to the agents and the inputs, the dagger
of a modality in the Python.

The generators of beta are a type of their own, `Gen`, so that a definition
by cases on a diagram has one case for them all. As in `Beta.Diagram`, the
cuts are left out: `neg`, the photographic negative, is the cut. It swaps the
colour of a bubble and leaves the diagram inside as it is, so that possibility
is the cut of the necessity of the cut, `possibility_duality` in the Python,
by definition.

The Python is `discopy/peirce/gamma.py`, from rel-int/discopy-next#1123:
the files of `Gamma/` follow it and name what they model in it.
-/

namespace DisCoLean.Peirce.Gamma

open Beta (Colour)

/-- A modal signature: the boxes of beta and the accessibility relations, each
with a number of agents. -/
structure Signature extends Beta.Signature where
  Rel : Type
  agents : Rel → ℕ

/-- The generators of beta, in white: the identities of no wire and one wire,
the swap, copy, discard, merge and start, the boxes and their converses. -/
inductive Gen (S : Signature) : ℕ → ℕ → Type
  | unit : Gen S 0 0
  | wire : Gen S 1 1
  | swap : Gen S 2 2
  | copy : Gen S 1 2
  | discard : Gen S 1 0
  | merge : Gen S 2 1
  | start : Gen S 0 1
  | box (R : S.Box) : Gen S (S.dom R) (S.cod R)
  | converse (R : S.Box) : Gen S (S.cod R) (S.dom R)

/-- A generator as a white diagram of beta. -/
def Gen.toBeta {S : Signature} : {n m : ℕ} → Gen S n m → Beta.Diagram S.toSignature n m
  | _, _, .unit => .unit .white
  | _, _, .wire => .wire .white
  | _, _, .swap => .swap .white
  | _, _, .copy => .copy .white
  | _, _, .discard => .discard .white
  | _, _, .merge => .merge .white
  | _, _, .start => .start .white
  | _, _, .box R => .box .white R
  | _, _, .converse R => .converse .white R

/-- The diagrams of gamma from `n` wires to `m`: the generators of beta, each
white or black, composed and tensored in white or in black, and the bubbles of
each accessibility relation, white or black, from its agents and the inputs of
the diagram inside, with their mirror images. -/
inductive Diagram (S : Signature) : ℕ → ℕ → Type
  | gen {n m} (c : Colour) : Gen S n m → Diagram S n m
  | comp {n m k} (c : Colour) : Diagram S n m → Diagram S m k → Diagram S n k
  | tensor {n m n' m'} (c : Colour) :
      Diagram S n m → Diagram S n' m' → Diagram S (n + n') (m + m')
  | bubble {n m} (c : Colour) (r : S.Rel) : Diagram S n m → Diagram S (S.agents r + n) m
  | bubbleOp {n m} (c : Colour) (r : S.Rel) : Diagram S n m → Diagram S m (S.agents r + n)

namespace Diagram

variable {S : Signature}

/-- The photographic negative, the cut `~d`: every colour swapped, that of a
bubble too, with the diagram inside left as it is. -/
def neg : {n m : ℕ} → Diagram S n m → Diagram S n m
  | _, _, gen c g => gen c.swap g
  | _, _, comp c d e => comp c.swap d.neg e.neg
  | _, _, tensor c d e => tensor c.swap d.neg e.neg
  | _, _, bubble c r d => bubble c.swap r d
  | _, _, bubbleOp c r d => bubbleOp c.swap r d

/-- The double cut is no cut. -/
@[simp] theorem neg_neg {n m} (d : Diagram S n m) : d.neg.neg = d := by
  induction d <;> simp_all [neg]

/-- Necessity, the white bubble: `d` at every world the relation reaches. -/
abbrev necessary {n m} (r : S.Rel) (d : Diagram S n m) : Diagram S (S.agents r + n) m :=
  bubble .white r d

/-- Possibility, the black bubble of the cut: `d` at some world the relation
reaches. -/
abbrev possible {n m} (r : S.Rel) (d : Diagram S n m) : Diagram S (S.agents r + n) m :=
  bubble .black r d.neg

/-- Possibility is the cut of the necessity of the cut,
`gamma.Model.possibility_duality`, here an identity of diagrams. -/
theorem neg_necessary_neg {n m} (r : S.Rel) (d : Diagram S n m) :
    (necessary r d.neg).neg = possible r d := rfl

/-- Necessity is the cut of the possibility of the cut. -/
theorem neg_possible_neg {n m} (r : S.Rel) (d : Diagram S n m) :
    (possible r d.neg).neg = necessary r d := by
  simp [neg, Colour.swap]

/-- A diagram of beta is a diagram of gamma, with no bubble. -/
def ofBeta : {n m : ℕ} → Beta.Diagram S.toSignature n m → Diagram S n m
  | _, _, .unit c => gen c .unit
  | _, _, .wire c => gen c .wire
  | _, _, .swap c => gen c .swap
  | _, _, .copy c => gen c .copy
  | _, _, .discard c => gen c .discard
  | _, _, .merge c => gen c .merge
  | _, _, .start c => gen c .start
  | _, _, .box c R => gen c (.box R)
  | _, _, .converse c R => gen c (.converse R)
  | _, _, .comp c d e => comp c (ofBeta d) (ofBeta e)
  | _, _, .tensor c d e => tensor c (ofBeta d) (ofBeta e)

/-- The cut of a diagram of beta is its cut in gamma. -/
theorem ofBeta_neg {n m} (d : Beta.Diagram S.toSignature n m) :
    ofBeta d.neg = (ofBeta d).neg := by
  induction d <;> simp_all [ofBeta, neg, Beta.Diagram.neg]

/-- A diagram on wires of equal numbers. -/
def cast {n m n' m'} (h : n = n') (h' : m = m') (d : Diagram S n m) : Diagram S n' m' :=
  h ▸ h' ▸ d

@[simp] theorem cast_rfl {n m} (d : Diagram S n m) : d.cast rfl rfl = d := rfl

theorem neg_cast {n m n' m'} (h : n = n') (h' : m = m') (d : Diagram S n m) :
    (d.cast h h').neg = d.neg.cast h h' := by
  subst h; subst h'; rfl

end Diagram

end DisCoLean.Peirce.Gamma
