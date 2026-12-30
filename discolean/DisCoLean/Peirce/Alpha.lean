import Mathlib.Tactic.Tauto

/-!
# The diagrams of `discopy.peirce.alpha`

An alpha diagram is on the unit type, where composition and tensor are both
juxtaposition, so it is the list of its boxes, `alpha.Diagram.boxes`: each one
an atomic proposition or a cut around another diagram. A `Region` says the
colour of the page around it.

`Diagram.read` is `alpha.Formula.read`, a box a `prop`, a cut a negation and
the boxes the left-nested conjunction `reduce(operator.and_, …)`, `Top` for
none; `fromDiagram` negates it in the black region (`Formula.from_diagram`).
`toDiagram` is `alpha.Formula.to_diagram`: a conjunction is juxtaposition, a
negation a cut, a disjunction `~(~p & ~q)` and an implication the scroll
`~(p & ~q)`, with no double cut their connectives make (`complement`).

Reading a white diagram and compiling it back gives the same diagram, and both
translations keep the truth value in every valuation.

The model mirrors `discopy/peirce/alpha.py` as of `695105f96`.
-/

namespace DisCoLean.Peirce.Alpha

mutual
/-- A box of an alpha diagram: an atomic proposition, or a cut around a diagram. -/
inductive Box (P : Type)
  | atom : P → Box P
  | cut : Diagram P → Box P

/-- An alpha diagram, the list of its boxes. -/
inductive Diagram (P : Type)
  | nil : Diagram P
  | cons : Box P → Diagram P → Diagram P
end

/-- The colour of a region. -/
inductive Region
  | white
  | black

/-- The formulae of propositional logic: `alpha.Prop` and the connectives
of `alpha.CONNECTIVES`. -/
inductive Formula (P : Type)
  | prop : P → Formula P
  | top : Formula P
  | bottom : Formula P
  | not : Formula P → Formula P
  | and : Formula P → Formula P → Formula P
  | or : Formula P → Formula P → Formula P
  | implies : Formula P → Formula P → Formula P
  | iff : Formula P → Formula P → Formula P

variable {P : Type}

namespace Diagram

/-- Juxtaposition, the tensor and the composition of alpha diagrams. -/
def append : Diagram P → Diagram P → Diagram P
  | nil, h => h
  | cons i g, h => cons i (append g h)

@[simp] theorem nil_append (h : Diagram P) : append nil h = h := rfl
@[simp] theorem cons_append (i : Box P) (g h : Diagram P) :
    append (cons i g) h = cons i (append g h) := rfl

theorem append_assoc : (f g h : Diagram P) → append (append f g) h = append f (append g h)
  | nil, _, _ => rfl
  | cons i f, g, h => by simp [append_assoc f g h]

@[simp] theorem append_nil : (g : Diagram P) → append g nil = g
  | nil => rfl
  | cons i g => by simp [append_nil g]

end Diagram

open Diagram Box

mutual
/-- The formula of a box. -/
def Box.read : Box P → Formula P
  | atom p => .prop p
  | cut g => .not g.read

/-- The formula of a diagram: `alpha.Formula.read`. -/
def Diagram.read : Diagram P → Formula P
  | nil => .top
  | cons i g => g.readFrom i.read

/-- The conjunction of a formula then those of the boxes of a diagram, left
nested as `functools.reduce` makes it. -/
def Diagram.readFrom : Diagram P → Formula P → Formula P
  | nil, φ => φ
  | cons i g, φ => g.readFrom (.and φ i.read)
end

/-- The formula of a diagram in a region: `alpha.Formula.from_diagram`. -/
def fromDiagram : Region → Diagram P → Formula P
  | .white, g => g.read
  | .black, g => .not g.read

/-- The complement of a diagram, the cut of it, or `g` when it is the cut of
`g`: `alpha.complement`. -/
def complement : Diagram P → Diagram P
  | cons (cut g) nil => g
  | g => cons (cut g) nil

/-- The diagram of a formula: `alpha.Formula.to_diagram`. -/
def toDiagram : Formula P → Diagram P
  | .prop p => cons (atom p) nil
  | .top => nil
  | .bottom => cons (cut nil) nil
  | .not φ => cons (cut (toDiagram φ)) nil
  | .and φ ψ => (toDiagram φ).append (toDiagram ψ)
  | .or φ ψ => cons (cut ((complement (toDiagram φ)).append (complement (toDiagram ψ)))) nil
  | .implies φ ψ => cons (cut ((toDiagram φ).append (complement (toDiagram ψ)))) nil
  | .iff φ ψ => (cons (cut ((toDiagram φ).append (complement (toDiagram ψ)))) nil).append
      (cons (cut ((toDiagram ψ).append (complement (toDiagram φ)))) nil)

mutual
theorem toDiagram_read_box : (i : Box P) → toDiagram i.read = cons i nil
  | atom _ => rfl
  | cut g => by rw [Box.read, toDiagram, toDiagram_read g]

theorem toDiagram_readFrom : (g : Diagram P) → (φ : Formula P) →
    toDiagram (g.readFrom φ) = (toDiagram φ).append g
  | nil, φ => by rw [Diagram.readFrom, append_nil]
  | cons i g, φ => by
    rw [Diagram.readFrom, toDiagram_readFrom g, toDiagram, toDiagram_read_box i, append_assoc]
    rfl

/-- Reading a white diagram and compiling its formula gives the diagram back. -/
theorem toDiagram_read : (g : Diagram P) → toDiagram g.read = g
  | nil => rfl
  | cons i g => by rw [Diagram.read, toDiagram_readFrom g, toDiagram_read_box i]; rfl
end

/-! ## Semantics -/

variable (v : P → Prop)

mutual
/-- The truth of a box in a valuation, a cut the negation of its diagram. -/
def Box.eval : Box P → Prop
  | atom p => v p
  | cut g => ¬ g.eval

/-- The truth of a white diagram, the conjunction of its boxes. -/
def Diagram.eval : Diagram P → Prop
  | nil => True
  | cons i g => i.eval ∧ g.eval
end

/-- The truth of a diagram in a region, `alpha.Model.__call__`: the negation of
the white one in the black region. -/
def eval : Region → Diagram P → Prop
  | .white, g => g.eval v
  | .black, g => ¬ g.eval v

/-- The truth of a formula: `alpha.Formula.value`. -/
def Formula.eval : Formula P → Prop
  | .prop p => v p
  | .top => True
  | .bottom => False
  | .not φ => ¬ φ.eval
  | .and φ ψ => φ.eval ∧ ψ.eval
  | .or φ ψ => φ.eval ∨ ψ.eval
  | .implies φ ψ => φ.eval → ψ.eval
  | .iff φ ψ => (φ.eval ↔ ψ.eval)

@[simp] theorem eval_nil : (nil : Diagram P).eval v ↔ True := by simp [Diagram.eval]
@[simp] theorem eval_cons (i : Box P) (g : Diagram P) :
    (cons i g).eval v ↔ i.eval v ∧ g.eval v := by simp [Diagram.eval]
@[simp] theorem eval_atom (p : P) : (atom p).eval v ↔ v p := by simp [Box.eval]
@[simp] theorem eval_cut (g : Diagram P) : (cut g).eval v ↔ ¬ g.eval v := by simp [Box.eval]

@[simp] theorem eval_append : (g h : Diagram P) →
    ((g.append h).eval v ↔ g.eval v ∧ h.eval v)
  | nil, _ => by simp
  | cons i g, h => by simp [eval_append g h, and_assoc]

@[simp] theorem eval_complement (g : Diagram P) : (complement g).eval v ↔ ¬ g.eval v := by
  unfold complement
  split <;> simp_all

/-- The diagram of a formula is true when the formula is. -/
theorem eval_toDiagram (φ : Formula P) : (toDiagram φ).eval v ↔ φ.eval v := by
  induction φ with
  | iff φ ψ ihφ ihψ => simp [toDiagram, Formula.eval, ihφ, ihψ]; tauto
  | or φ ψ ihφ ihψ => simp [toDiagram, Formula.eval, ihφ, ihψ]; tauto
  | _ => simp_all [toDiagram, Formula.eval]

mutual
theorem eval_read_box : (i : Box P) → i.read.eval v ↔ i.eval v
  | atom _ => by simp [Box.read, Formula.eval]
  | cut g => by simp [Box.read, Formula.eval, eval_read g]

theorem eval_readFrom : (g : Diagram P) → (φ : Formula P) →
    (g.readFrom φ).eval v ↔ φ.eval v ∧ g.eval v
  | nil, φ => by simp [Diagram.readFrom]
  | cons i g, φ => by
    simp [Diagram.readFrom, eval_readFrom g, Formula.eval, eval_read_box i, and_assoc]

theorem eval_read : (g : Diagram P) → g.read.eval v ↔ g.eval v
  | nil => by simp [Diagram.read, Formula.eval]
  | cons i g => by simp [Diagram.read, eval_readFrom g, eval_read_box i]
end

/-- The formula of a diagram in a region is true when the diagram is. -/
theorem eval_fromDiagram (r : Region) (g : Diagram P) : (fromDiagram r g).eval v ↔ eval v r g := by
  cases r <;> simp [fromDiagram, eval, Formula.eval, eval_read]

end DisCoLean.Peirce.Alpha
