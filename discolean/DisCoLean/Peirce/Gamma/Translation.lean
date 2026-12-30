import DisCoLean.Peirce.Gamma.Diagram
import DisCoLean.Peirce.Gamma.Worlds

/-!
# The standard translation of gamma into beta

`Diagram.translate`, `gamma.Diagram.to_beta` in the Python: a diagram of
gamma from `n` wires to `m` is a diagram of beta from `n + 1` wires to `m`,
the last input wire the world it holds at. A box takes the world as its last
input, a generator of no box discards it, a composition and a tensor copy it
to both sides, `seq` and `par`, and a black bubble replaces it by a world its
relation reaches from it and the agents, `reach`, where the cut of the diagram
inside holds; a white bubble is the cut of that, and the mirror image of a
bubble bends its world back into an input, `Beta.Diagram.bend`. A black
constructor is the cut of the white one of the cuts, so that the translation
of a cut is the cut of the translation, `translate_neg`.

The diagrams of beta have one sort, where the Python has a wire `W` of its
own for the worlds. So the signature `S.world` has, with the boxes of `S` on
one more wire and the accessibility relations, from their agents and a world
to a world, a predicate of the worlds,
`isWorld`: an individual is what is not a world, `isInd`. The translation is
relative to it: the wires inside a composition are individuals, `seq`, and a
relation reaches worlds only, `reach`.
-/

namespace DisCoLean.Peirce.Gamma

open Beta (Colour)

/-- The boxes of the translation: those of gamma, the accessibility relations
and the predicate of the worlds. -/
inductive WorldBox (S : Signature)
  | box (R : S.Box)
  | rel (r : S.Rel)
  | world

/-- The signature of the translation: a box takes the world as one more
input, an accessibility relation goes from its agents and a world to a world,
and the worlds are a predicate. -/
def Signature.world (S : Signature) : Beta.Signature where
  Box := WorldBox S
  dom
    | .box R => S.dom R + 1
    | .rel r => S.agents r + 1
    | .world => 1
  cod
    | .box R => S.cod R
    | .rel _ => 1
    | .world => 0

variable {S : Signature}

/-- The predicate of the worlds. -/
def isWorld : Beta.Diagram S.world 1 0 := .box (S := S.world) .white WorldBox.world

/-- The predicate of the individuals, the cut of that of the worlds. -/
def isInd : Beta.Diagram S.world 1 0 := .box (S := S.world) .black WorldBox.world

/-- The predicate of `n` individuals. -/
def inds : (n : ℕ) → Beta.Diagram S.world n 0
  | 0 => .unit .white
  | n + 1 => inds n ⊗ isInd

/-- An accessibility relation, from its agents and a world to a world. -/
def access (r : S.Rel) : Beta.Diagram S.world (S.agents r + 1) 1 :=
  .box (S := S.world) .white (WorldBox.rel r)

/-- A composition at a world: the world is copied to both sides, and the
wires in the middle are individuals. -/
def seq {n m k} (t : Beta.Diagram S.world (n + 1) m) (e : Beta.Diagram S.world (m + 1) k) :
    Beta.Diagram S.world (n + 1) k :=
  .thread (t ⨾ .guard (inds m)) e

/-- A tensor at a world: the world is copied to both sides. -/
def par {n m n' m'} (t : Beta.Diagram S.world (n + 1) m) (t' : Beta.Diagram S.world (n' + 1) m') :
    Beta.Diagram S.world (n + n' + 1) (m + m') :=
  .spread n n' ⨾ (t ⊗ t')

/-- A diagram at some world a relation reaches from the world and the agents,
the first inputs. -/
def reach {n m} (r : S.Rel) (t : Beta.Diagram S.world (n + 1) m) :
    Beta.Diagram S.world (S.agents r + n + 1) m :=
  .hop (S.agents r) (access r ⨾ .guard isWorld) t

/-- The translation of a white generator: a box takes the world as its last
input, its converse too, bent from the outputs of the box, and a generator of
no box discards it. -/
def Gen.translate : {n m : ℕ} → Gen S n m → Beta.Diagram S.world (n + 1) m
  | _, _, .unit => .unit .white ⊗ .discard .white
  | _, _, .wire => .wire .white ⊗ .discard .white
  | _, _, .swap => .swap .white ⊗ .discard .white
  | _, _, .copy => .copy .white ⊗ .discard .white
  | _, _, .discard => .discard .white ⊗ .discard .white
  | _, _, .merge => .merge .white ⊗ .discard .white
  | _, _, .start => .start .white ⊗ .discard .white
  | _, _, .box R => .box (S := S.world) .white (WorldBox.box R)
  | _, _, .converse R =>
      Beta.Diagram.bend (n := S.cod R) (k := S.dom R) (.converse (S := S.world) .white (WorldBox.box R))

namespace Diagram

/-- The standard translation: a diagram of gamma as a diagram of beta on one
more wire, the world. -/
def translate : {n m : ℕ} → Diagram S n m → Beta.Diagram S.world (n + 1) m
  | _, _, .gen .white g => g.translate
  | _, _, .gen .black g => g.translate.neg
  | _, _, .comp .white d e => seq d.translate e.translate
  | _, _, .comp .black d e => (seq d.translate.neg e.translate.neg).neg
  | _, _, .tensor .white d e => par d.translate e.translate
  | _, _, .tensor .black d e => (par d.translate.neg e.translate.neg).neg
  | _, _, .bubble .white r d => (reach r d.translate.neg).neg
  | _, _, .bubble .black r d => reach r d.translate.neg
  | _, _, .bubbleOp (n := n) (m := m) .white r d =>
      Beta.Diagram.bend (n := m) (k := S.agents r + n) (reach r d.translate.neg).neg.op
  | _, _, .bubbleOp (n := n) (m := m) .black r d =>
      (Beta.Diagram.bend (n := m) (k := S.agents r + n) (reach r d.translate.neg).neg.op).neg

/-- The translation of a cut is the cut of the translation. -/
theorem translate_neg {n m} (d : Diagram S n m) : d.neg.translate = d.translate.neg := by
  induction d with
  | gen c g => cases c <;> simp [neg, translate, Colour.swap]
  | comp c d e ihd ihe => cases c <;> simp [neg, translate, Colour.swap, ihd, ihe]
  | tensor c d e ihd ihe => cases c <;> simp [neg, translate, Colour.swap, ihd, ihe]
  | bubble c r d | bubbleOp c r d => cases c <;> simp [neg, translate, Colour.swap]

end Diagram

end DisCoLean.Peirce.Gamma
