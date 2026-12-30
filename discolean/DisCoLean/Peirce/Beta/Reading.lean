import DisCoLean.Peirce.Beta.Formula
import DisCoLean.Peirce.Beta.Henkin

/-!
# Reading a beta diagram as a formula

The first variables are the inputs, the last ones the outputs. Composition
binds the middle wires after both. In black it binds them universally and
joins the two predicates by disjunction, even if there are no witnesses.
-/

namespace DisCoLean.Peirce.Beta

variable {S : Signature} {α : Type}

theorem exists_ofFn {n} (xs : List α) (h : xs.length = n) :
    ∃ x : Fin n → α, xs = List.ofFn x := by
  subst n
  exact ⟨xs.get, (List.ofFn_get xs).symm⟩

namespace Formula

/-- White keeps the formula, black negates it. -/
def paint {n} : Colour → Formula S n → Formula S n
  | .white, p => p
  | .black, p => not p

/-- Conjunction in white, disjunction in black. -/
def join {n} : Colour → Formula S n → Formula S n → Formula S n
  | .white, p, q => and p q
  | .black, p, q => or p q

/-- Bind the last `k` variables existentially in white, universally in black. -/
def quantify {n} (k : ℕ) : Colour → Formula S (n + k) → Formula S n
  | .white, p => exs k p
  | .black, p => not (exs k (not p))

end Formula

namespace Diagram

/-- Read `n + m` variables, inputs first. Black composition reads as
`∀ z, d(x, z) ∨ e(z, y)` over the middle wires `z`. -/
def toFormula : {n m : ℕ} → Diagram S n m → Formula S (n + m)
  | _, _, unit c | _, _, discard c | _, _, start c => .paint c .top
  | _, _, wire c => .paint c (.eq 0 1)
  | _, _, swap c => .paint c (.and (.eq 0 3) (.eq 1 2))
  | _, _, copy c => .paint c (.and (.eq 0 1) (.eq 0 2))
  | _, _, merge c => .paint c (.and (.eq 2 0) (.eq 2 1))
  | _, _, box c R => .paint c (.rel R id)
  | _, _, converse c R => .paint c (.rel R (Fin.append (Fin.natAdd _) (Fin.castAdd _)))
  | _, _, comp (n := n) (m := k) (k := m) c d e => .quantify k c (.join c
      (.rename (Fin.append (Fin.castAdd k ∘ Fin.castAdd m) (Fin.natAdd (n + m))) (toFormula d))
      (.rename (Fin.append (Fin.natAdd (n + m)) (Fin.castAdd k ∘ Fin.natAdd n)) (toFormula e)))
  | _, _, tensor (n := n) (m := m) (n' := n') (m' := m') c d e => .join c
      (.rename (Fin.append (Fin.castAdd (m + m') ∘ Fin.castAdd n')
        (Fin.natAdd (n + n') ∘ Fin.castAdd m')) (toFormula d))
      (.rename (Fin.append (Fin.castAdd (m + m') ∘ Fin.natAdd n)
        (Fin.natAdd (n + n') ∘ Fin.natAdd m)) (toFormula e))

theorem ofFn_parts {n m} (x : Fin (n + m) → α) :
    List.ofFn x = List.ofFn (x ∘ Fin.castAdd m) ++ List.ofFn (x ∘ Fin.natAdd n) := by
  rw [← List.ofFn_fin_append]
  exact congrArg List.ofFn (Fin.append_castAdd_natAdd (f := x)).symm

theorem realize_toFormula (M : Model S) {n m} (d : Diagram S n m)
    (x : Fin n → M.X) (y : Fin m → M.X) :
    d.toFormula.realize M (Fin.append x y) ↔ M.eval d (List.ofFn x) (List.ofFn y) := by
  induction d with
  | unit c | discard c | start c | wire c | swap c | copy c | merge c =>
    cases c <;> simp [toFormula, Formula.paint, Model.eval, Colour.paint, List.ofFn_succ,
      Fin.append, Fin.addCases] <;> grind
  | box c R | converse c R =>
    cases c <;> simp [toFormula, Formula.paint, Model.eval, Colour.paint, Model.rel,
      append_comp_castAdd, append_comp_natAdd]
  | comp c d e hd he =>
    cases c <;> simp only [toFormula, Formula.quantify, Formula.join, Formula.realize_not,
      Formula.realize_exs, Formula.realize_and, Formula.realize_or, Formula.realize_rename,
      comp_append, ← Function.comp_assoc, append_comp_castAdd, append_comp_natAdd, hd, he,
      Model.eval, not_exists, not_not]
    · constructor
      · rintro ⟨z, h⟩; exact ⟨_, List.length_ofFn, h⟩
      · rintro ⟨zs, hz, h⟩; obtain ⟨z, rfl⟩ := exists_ofFn zs hz; exact ⟨z, h⟩
    · constructor
      · intro h zs hz; obtain ⟨z, rfl⟩ := exists_ofFn zs hz; exact h z
      · intro h z; exact h _ List.length_ofFn
  | tensor c d e hd he =>
    cases c <;> simp only [toFormula, Formula.join, Formula.realize_and, Formula.realize_or,
      Formula.realize_rename, comp_append, ← Function.comp_assoc, append_comp_castAdd,
      append_comp_natAdd, hd, he, Model.eval] <;>
      rw [ofFn_parts x, ofFn_parts y, List.take_left' List.length_ofFn,
        List.take_left' List.length_ofFn, List.drop_left' List.length_ofFn,
        List.drop_left' List.length_ofFn]

end Diagram
end DisCoLean.Peirce.Beta
