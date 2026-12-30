import DisCoLean.ZW.Semantics

/-!
# The normal form of the ZW calculus

A diagram for each matrix over `R`, so that two diagrams with the same matrix
have the same normal form: the normal form of arXiv:1709.08086, Section 5.2,
built by recursion on the number of wires in place of its spiders of every
arity.

A state `v` on `n` wires is drawn as a *controlled state* `ctrl v`, from one
wire to `n`, that sends `|0⟩` to `|0…0⟩` and `|1⟩` to `v`. A scalar `r` is the
label `r` then the counit of the white node. Two controlled states are added
by `plus`: the control goes through `w`, which sends `|1⟩` to `|01⟩ + |10⟩`,
one leg controls each state and their wires are merged pairwise by `m`. A
state on `1 + n` wires is the sum of `|0⟩ ⊗ v₀` and `|1⟩ ⊗ v₁`, the first wire
of the latter a copy of the control. Plugging `|1⟩` in the control gives the
state, and bending the inputs of a matrix one by one gives its diagram.
-/

namespace DisCoLean.ZW

universe u

variable {R : Type u}

namespace Diagram

/-- The state `|1⟩`, the unit of `m` negated. -/
def one : Diagram R 0 1 := unitW ⨾ not

/-- Two blocks of `n` wires merged pairwise by `m`: the sum of two controlled
states, when at most one of them is not `|0…0⟩`. -/
def merge : (n : ℕ) → Diagram R (n + n) n
  | 0 => id 0
  | n + 1 => tensor (tensor (id 1) (swaps n) rfl rfl) (id n) (by omega) rfl
      ⨾ tensor m (merge n) (by omega) (by omega)

/-- The sum of two controlled states: the control goes through `w`, one leg
to each, and their wires are merged pairwise. -/
def plus {n : ℕ} (a b : Diagram R 1 n) : Diagram R 1 n := w ⨾ (a ⊗ b) ⨾ merge n

/-- The controlled state of `v`: `|0⟩ ↦ |0…0⟩` and `|1⟩ ↦ v`. On one more
wire, it is the sum of `|0⟩ ⊗ v₀` and of `|1⟩ ⊗ v₁`, whose first wire is a
copy of the control. -/
def ctrl : {n : ℕ} → (Bits n → R) → Diagram R 1 n
  | 0, v => label (v fun k => k.elim0) ⨾ discardZ
  | _ + 1, v => plus (tensor unitW (ctrl fun x => v (Fin.cons false x)) (by omega) (by omega))
      (c ⨾ tensor (id 1) (ctrl fun x => v (Fin.cons true x)) rfl (by omega))

/-- The normal form of a state on `n` wires. -/
def state {n : ℕ} (v : Bits n → R) : Diagram R 0 n := one ⨾ ctrl v

/-- The normal form of a matrix: its last input is bent to an output, until it
is a state. -/
def nf : {n m : ℕ} → Matrix (Bits m) (Bits n) R → Diagram R n m
  | 0, _, M => state fun o => M o fun k => k.elim0
  | _ + 1, m, M =>
    (nf (.of fun o i => M (o.left rfl) (i.append (o.right rfl))) ⊗ id 1) ⨾ (id m ⊗ cap)

end Diagram

end DisCoLean.ZW
