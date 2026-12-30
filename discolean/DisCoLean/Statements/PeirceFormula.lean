import DisCoLean.Peirce.Alpha
import DisCoLean.Peirce.Beta.Mathlib
import DisCoLean.Peirce.Beta.Deduction

/-! # Peirce graphs, formulae and consequence -/

namespace DisCoLean.Statements.PeirceFormula

open DisCoLean.Peirce

theorem alpha_diagram {P : Type} (g : Alpha.Diagram P) : Alpha.toDiagram g.read = g :=
  Alpha.toDiagram_read g

theorem alpha_formula {P : Type} (v : P → Prop) (φ : Alpha.Formula P) :
    (Alpha.toDiagram φ).read.eval v ↔ φ.eval v :=
  (Alpha.eval_read v _).trans (Alpha.eval_toDiagram v φ)

open Beta Beta.Diagram Beta.Sentences

variable {S : Signature} {n m : ℕ} {T : Set (Diagram S 0 0)}

theorem beta_diagram (d : Diagram S n m) : ofFormula d.toFormula ≋ d :=
  ofFormula_toFormula d

theorem beta_formula (M : Model S) (φ : Formula S n) (x : Fin n → M.X) :
    (toDiagram φ).toFormula.realize M x ↔ φ.realize M x :=
  realize_toFormula_toDiagram M φ x

theorem bounded (p : (language S).BoundedFormula Empty n) :
    Formula.toBounded (Formula.ofBounded p) = p := Formula.toBounded_ofBounded p

theorem consequence (p q : (language S).BoundedFormula Empty n) :
    (∀ (A : Type) [(language S).Structure A] (x : Fin n → A),
      p.Realize Empty.elim x → q.Realize Empty.elim x) ↔
    toDiagram (Formula.ofBounded p) ≲ toDiagram (Formula.ofBounded q) :=
  Formula.consequence_iff p q

theorem deduction (p : Diagram S 0 0) (d e : Diagram S n m) :
    Under (insert p T) d e ↔ Under T (d ⊗ p) e := Sentences.deduction p d e

theorem extension (h : ¬ Contradictory T) :
    ∃ U, T ⊆ U ∧ ¬ Contradictory U ∧ ∀ p, Under U (unit .white) p ∨ Under U (unit .white) p.neg :=
  Sentences.extension h

end DisCoLean.Statements.PeirceFormula
