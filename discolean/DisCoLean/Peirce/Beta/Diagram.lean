import Mathlib.Tactic

/-!
# The diagrams of Peirce's beta graphs

The terms of the calculus of neo-Peircean relations, NPR, of Bonchi, Di
Giorgio, Haydon and Sobociński, *Diagrammatic Algebra of First Order Logic*
(LICS 2024, arXiv:2401.07055), Table 1: the constants and the two
compositions of a symmetric monoidal category, each white or black, typed by
their numbers of wires, on one sort. A box can be read backwards, its
converse, as a box of `discopy.peirce.beta` can, `R[::-1]`.

`discopy.peirce.beta` draws a black diagram inside a cut, a box read as the
identity in models; here the cuts are left out, as in the paper: a black
generator is a generator inside an odd number of cuts, the black composition
is the composition inside one. `neg`, the photographic negative, is the cut,
`~d` in the Python, and `op` the mirror image, `d[::-1]`.
-/

namespace DisCoLean.Peirce.Beta

/-- A monoidal signature: boxes with a number of wires in and out. -/
structure Signature where
  Box : Type
  dom : Box → ℕ
  cod : Box → ℕ

/-- The colour of a region, `alpha.white` and `alpha.black` in the Python. -/
inductive Colour
  | white
  | black
  deriving DecidableEq, Repr

/-- The other colour, what a cut does to a region. -/
def Colour.swap : Colour → Colour
  | .white => .black
  | .black => .white

@[simp] theorem Colour.swap_swap (c : Colour) : c.swap.swap = c := by
  cases c <;> rfl

/-- The diagrams of NPR from `n` wires to `m`: the identities of no wire and
one wire, the swap, copy, discard, merge and start, and the boxes, each white
or black, composed and tensored in white or in black. -/
inductive Diagram (S : Signature) : ℕ → ℕ → Type
  | unit (c : Colour) : Diagram S 0 0
  | wire (c : Colour) : Diagram S 1 1
  | swap (c : Colour) : Diagram S 2 2
  | copy (c : Colour) : Diagram S 1 2
  | discard (c : Colour) : Diagram S 1 0
  | merge (c : Colour) : Diagram S 2 1
  | start (c : Colour) : Diagram S 0 1
  | box (c : Colour) (R : S.Box) : Diagram S (S.dom R) (S.cod R)
  | converse (c : Colour) (R : S.Box) : Diagram S (S.cod R) (S.dom R)
  | comp {n m k} (c : Colour) : Diagram S n m → Diagram S m k → Diagram S n k
  | tensor {n m n' m'} (c : Colour) :
      Diagram S n m → Diagram S n' m' → Diagram S (n + n') (m + m')

namespace Diagram

variable {S : Signature}

/-- The white composition, `>>` on the sheet of assertion. -/
infixl:60 " ⨾ " => comp Colour.white
/-- The white tensor, `@` on the sheet of assertion. -/
infixl:65 " ⊗ " => tensor Colour.white

/-- A diagram on wires of equal numbers. -/
def cast {n m n' m'} (h : n = n') (h' : m = m') (d : Diagram S n m) :
    Diagram S n' m' := h ▸ h' ▸ d

@[simp] theorem cast_rfl {n m} (d : Diagram S n m) : d.cast rfl rfl = d := rfl

/-- The photographic negative, the cut `~d`: every colour swapped. -/
def neg : {n m : ℕ} → Diagram S n m → Diagram S n m
  | _, _, unit c => unit c.swap
  | _, _, wire c => wire c.swap
  | _, _, swap c => swap c.swap
  | _, _, copy c => copy c.swap
  | _, _, discard c => discard c.swap
  | _, _, merge c => merge c.swap
  | _, _, start c => start c.swap
  | _, _, box c R => box c.swap R
  | _, _, converse c R => converse c.swap R
  | _, _, comp c d e => comp c.swap d.neg e.neg
  | _, _, tensor c d e => tensor c.swap d.neg e.neg

/-- The double cut is no cut. -/
@[simp] theorem neg_neg {n m} (d : Diagram S n m) : d.neg.neg = d := by
  induction d <;> simp_all [neg]

theorem neg_cast {n m n' m'} (h : n = n') (h' : m = m') (d : Diagram S n m) :
    (d.cast h h').neg = d.neg.cast h h' := by
  subst h; subst h'; rfl

/-- The mirror image, `d[::-1]`: copy and merge, discard and start, a box
and its converse exchanged, compositions reversed. -/
def op : {n m : ℕ} → Diagram S n m → Diagram S m n
  | _, _, unit c => unit c
  | _, _, wire c => wire c
  | _, _, swap c => swap c
  | _, _, copy c => merge c
  | _, _, discard c => start c
  | _, _, merge c => copy c
  | _, _, start c => discard c
  | _, _, box c R => converse c R
  | _, _, converse c R => box c R
  | _, _, comp c d e => comp c e.op d.op
  | _, _, tensor c d e => tensor c d.op e.op

theorem op_cast {n m n' m'} (h : n = n') (h' : m = m') (d : Diagram S n m) :
    (d.cast h h').op = d.op.cast h' h := by
  subst h; subst h'; rfl

/-- The mirror image of the mirror image is the diagram. -/
@[simp] theorem op_op {n m} (d : Diagram S n m) : d.op.op = d := by
  induction d <;> simp_all [op]

/-- The mirror image of a cut is the cut of the mirror image. -/
@[simp] theorem neg_op {n m} (d : Diagram S n m) : d.neg.op = d.op.neg := by
  induction d <;> simp_all [op, neg]

/-- The identity of `n` wires. -/
def ids (c : Colour) : (n : ℕ) → Diagram S n n
  | 0 => unit c
  | n + 1 => tensor c (ids c n) (wire c)

@[simp] theorem ids_neg (c : Colour) (n : ℕ) : (ids c n : Diagram S n n).neg = ids c.swap n := by
  induction n <;> simp_all [ids, neg]

@[simp] theorem ids_op (c : Colour) (n : ℕ) : (ids c n : Diagram S n n).op = ids c n := by
  induction n <;> simp_all [ids, op]

/-- Moving the last of `m + 1` wires to the front. -/
def swapLast (c : Colour) : (m : ℕ) → Diagram S (m + 1) (1 + m)
  | 0 => wire c
  | m + 1 => comp c (tensor c (n := m) (m := m) (n' := 2) (m' := 2) (ids c m) (swap c))
      (tensor c (n := m + 1) (m := 1 + m) (n' := 1) (swapLast c m) (wire c))

/-- The symmetry of `n` wires and `m` wires, Table 1. -/
def swaps (c : Colour) (n : ℕ) : (m : ℕ) → Diagram S (n + m) (m + n)
  | 0 => (ids c n).cast rfl (by omega)
  | m + 1 => (comp c (tensor c (swaps c n m) (wire c))
      (tensor c (n := m) (m := m) (n' := n + 1) (ids c m) (swapLast c n)) :
        Diagram S (n + m + 1) (m + (1 + n))).cast
        rfl (by omega)

/-- Copying `n` wires, Table 1. -/
def copies (c : Colour) : (n : ℕ) → Diagram S n (n + n)
  | 0 => unit c
  | n + 1 => (comp c (tensor c (copies c n) (copy c))
      (tensor c (n := n + (n + 1)) (m := n + (1 + n)) (n' := 1)
        (tensor c (ids c n) (swaps c n 1)) (wire c)) :
        Diagram S (n + 1) (n + (1 + n) + 1)).cast rfl (by omega)

/-- Discarding `n` wires, Table 1. -/
def discards (c : Colour) : (n : ℕ) → Diagram S n 0
  | 0 => unit c
  | n + 1 => tensor c (discards c n) (discard c)

/-- Merging two copies of `n` wires, the mirror image of `copies`. -/
def merges (c : Colour) (n : ℕ) : Diagram S (n + n) n := (copies c n).op

/-- Starting `n` wires, the mirror image of `discards`. -/
def starts (c : Colour) (n : ℕ) : Diagram S 0 n := (discards c n).op

/-- The cup of `n` wires: two copies of them merged and discarded. -/
def cups (c : Colour) (n : ℕ) : Diagram S (n + n) 0 := comp c (merges c n) (discards c n)

/-- The cap of `n` wires, the mirror image of `cups`. -/
def caps (c : Colour) (n : ℕ) : Diagram S 0 (n + n) := comp c (starts c n) (copies c n)

/-! The cut of the wires of `n` wires is their black version, as `ids_neg`. -/

@[simp] theorem swapLast_neg (c : Colour) (m : ℕ) :
    (swapLast c m : Diagram S (m + 1) (1 + m)).neg = swapLast c.swap m := by
  induction m <;> simp_all [swapLast, neg]

@[simp] theorem swaps_neg (c : Colour) (n m : ℕ) :
    (swaps c n m : Diagram S (n + m) (m + n)).neg = swaps c.swap n m := by
  induction m <;> simp_all [swaps, neg, neg_cast]

@[simp] theorem copies_neg (c : Colour) (n : ℕ) :
    (copies c n : Diagram S n (n + n)).neg = copies c.swap n := by
  induction n <;> simp_all [copies, neg, neg_cast]

@[simp] theorem discards_neg (c : Colour) (n : ℕ) :
    (discards c n : Diagram S n 0).neg = discards c.swap n := by
  induction n <;> simp_all [discards, neg]

@[simp] theorem merges_neg (c : Colour) (n : ℕ) :
    (merges c n : Diagram S (n + n) n).neg = merges c.swap n := by
  rw [merges, ← neg_op, copies_neg, merges]

@[simp] theorem starts_neg (c : Colour) (n : ℕ) :
    (starts c n : Diagram S 0 n).neg = starts c.swap n := by
  rw [starts, ← neg_op, discards_neg, starts]

@[simp] theorem cups_neg (c : Colour) (n : ℕ) :
    (cups c n : Diagram S (n + n) 0).neg = cups c.swap n := by
  simp [cups, neg]

@[simp] theorem caps_neg (c : Colour) (n : ℕ) :
    (caps c n : Diagram S 0 (n + n)).neg = caps c.swap n := by
  simp [caps, neg]

/-- The conjunction of two relations, `d & e`: copy, both, merge. -/
def conj {n m} (d e : Diagram S n m) : Diagram S n m :=
  copies .white n ⨾ (d ⊗ e) ⨾ merges .white m

/-- The disjunction of two relations, `d | e`, the negative of the
conjunction of their negatives. -/
def disj {n m} (d e : Diagram S n m) : Diagram S n m := (conj d.neg e.neg).neg

/-- De Morgan: the cut of a conjunction is the disjunction of the cuts,
`beta.Diagram.de_morgan`, here an identity of diagrams. -/
theorem de_morgan {n m} (d e : Diagram S n m) :
    (conj d e).neg = disj d.neg e.neg := by
  simp [disj]

end Diagram

end DisCoLean.Peirce.Beta
