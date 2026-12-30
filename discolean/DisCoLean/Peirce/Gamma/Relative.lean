import DisCoLean.Peirce.Gamma.Agreement
import DisCoLean.Peirce.Beta.Completeness

/-!
# The standard translation is exact

A diagram of gamma entails another at every world of every Kripke model
exactly when NPR derives the translation of the second from that of the
first, on individuals and a world, `restrict`: `entails_iff_translate`, by the
soundness and the completeness of NPR, `Beta.soundness` and `Beta.complete`.
The Kripke models are the models of beta of the signature `S.world`,
`Kripke.represents` and `Kripke.represents_ofModel`, and each reads a diagram
as the other reads its translation, `Represents.eval_translate`.

This is a lemma on the translation, not the calculus of gamma: the laws of
gamma are stated on its own diagrams, `Laws.lean`.
-/

namespace DisCoLean.Peirce.Gamma

open Beta (Colour)

variable {S : Signature}

/-- A diagram of beta on individuals and a world: its first inputs and its
outputs are individuals, its last input a world. -/
def restrict {n m} (t : Beta.Diagram S.world (n + 1) m) : Beta.Diagram S.world (n + 1) m :=
  .guard (inds n ⊗ isWorld) ⨾ t ⨾ .guard (inds m)

theorem eval_restrict {M : Beta.Model S.world} {n m} (t : Beta.Diagram S.world (n + 1) m)
    (a : List M.X) (v : M.X) (zs : List M.X) (ha : a.length = n) (hz : zs.length = m) :
    M.eval (restrict t) (a ++ [v]) zs
      ↔ (M.eval (inds n) a [] ∧ M.R .world [v] [])
        ∧ M.eval t (a ++ [v]) zs ∧ M.eval (inds m) zs [] := by
  rw [restrict, Beta.Model.eval_comp_guard _ _ _ _ hz,
    Beta.Model.eval_guard_comp _ _ _ _ (by simp [ha]), and_assoc]
  exact and_congr (Beta.Model.eval_tensor_append (inds n) isWorld a [v] [] [] ha rfl) Iff.rfl

/-- A semantic inclusion of diagrams of gamma, in every Kripke model, is one
of their translations, in every model of beta. -/
theorem entails_iff {n m} (d e : Diagram S n m) :
    d ⊨ e ↔ restrict d.translate ≦ e.translate := by
  constructor
  · intro h M xs ys hx hy hr
    obtain ⟨a, b, rfl, ha, hb⟩ := Beta.Model.exists_append xs hx
    obtain ⟨u, rfl⟩ := List.length_eq_one_iff.1 hb
    obtain ⟨⟨hia, hw⟩, ht, hiy⟩ := (eval_restrict _ a u ys ha hy).1 hr
    have rep := Kripke.represents_ofModel M
    obtain ⟨as, rfl⟩ := (rep.eval_inds a ha).1 hia
    obtain ⟨w, rfl⟩ := (rep.world u).1 hw
    obtain ⟨bs, rfl⟩ := (rep.eval_inds ys hy).1 hiy
    have ha' : as.length = n := by simpa using ha
    have hy' : bs.length = m := by simpa using hy
    exact (rep.eval_translate e w as bs ha' hy').2
      (h _ w as bs ha' hy' ((rep.eval_translate d w as bs ha' hy').1 ht))
  · intro h K w xs ys hx hy hd
    have rep := K.represents
    have hx' : (xs.map rep.iD).length = n := by simpa using hx
    have hy' : (ys.map rep.iD).length = m := by simpa using hy
    refine (rep.eval_translate e w xs ys hx hy).1 (h K.model _ _ (by simp [hx]) hy' ?_)
    exact (eval_restrict _ _ _ _ hx' hy').2 ⟨⟨(rep.eval_inds _ hx').2 ⟨xs, rfl⟩,
      (rep.world _).2 ⟨w, rfl⟩⟩, (rep.eval_translate d w xs ys hx hy).2 hd,
      (rep.eval_inds _ hy').2 ⟨ys, rfl⟩⟩

/-- The standard translation is exact: a semantic inclusion of diagrams of
gamma, in every Kripke model, is a derivation of NPR between their
translations, on individuals and a world. -/
theorem entails_iff_translate {n m} (d e : Diagram S n m) :
    d ⊨ e ↔ restrict d.translate ≲ e.translate :=
  (entails_iff d e).trans ⟨Beta.complete _ _, Beta.soundness⟩

end DisCoLean.Peirce.Gamma
