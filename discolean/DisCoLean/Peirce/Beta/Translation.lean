import DisCoLean.Peirce.Beta.Reading
import DisCoLean.Peirce.Beta.Saturation

/-!
# Drawing first-order formulae

A formula with `n` variables is a predicate on `n` wires. A box reads its
variables by a renaming, an existential hides the last wire, and a universal
is the negative of an existential of a negative. To draw a relation, project
the inputs and outputs from the tuples satisfying its predicate.
-/

namespace DisCoLean.Peirce.Beta

open Diagram
open List (ofFn length_ofFn)

variable {S : Signature} (M : Model S)

namespace Model

theorem eval_proj {n} (i : Fin n) (x : Fin n → M.X) (ys : List M.X) :
    M.eval (proj n i) (ofFn x) ys ↔ ys = [x i] := by
  induction n with
  | zero => exact i.elim0
  | succ n ih =>
    rw [List.ofFn_succ', List.concat_eq_append]
    refine Fin.lastCases ?_ (fun j => ?_) i
    · rw [proj_last, Diagram.last, eval, (isFun_discards n).2, (isFun_wire).2]
      simp
    · rw [proj_castSucc, eval, Diagram.init]
      simp only [eval, eval_ids, Colour.paint, List.take_left' length_ofFn,
        List.drop_left' length_ofFn, length_ofFn, true_and]
      constructor
      · rintro ⟨zs, hz, ⟨h, -⟩, hp⟩
        rw [List.take_of_length_le hz.le] at h
        subst zs; exact (ih j _).1 hp
      · intro h
        exact ⟨ofFn (x ∘ Fin.castSucc), length_ofFn, ⟨by simp [Function.comp_def], by simp⟩,
          (ih j (x ∘ Fin.castSucc)).2 h⟩

theorem eval_pair {k n m} (d : Diagram S k n) (e : Diagram S k m) (xs ys : List M.X)
    (hx : xs.length = k) : M.eval (pair d e) xs ys ↔
      M.eval d xs (ys.take n) ∧ M.eval e xs (ys.drop n) := by
  simp [pair, eval, (isFun_copies k).2, hx, List.take_left' hx, List.drop_left' hx]

theorem eval_ren {N n} (v : Fin n → Fin N) (x : Fin N → M.X) (ys : List M.X)
    (hy : ys.length = n) : M.eval (ren v) (ofFn x) ys ↔ ys = ofFn (x ∘ v) := by
  induction n generalizing ys with
  | zero => simp [ren, tuple, (isFun_discards _).2]
  | succ n ih =>
    obtain ⟨a, b, rfl, ha, hb⟩ := exists_append ys hy
    rw [ren, tuple, eval_pair M _ _ _ _ length_ofFn, List.take_left' ha, List.drop_left' ha,
      eval_proj, List.ofFn_succ', List.concat_eq_append]
    rw [show tuple n (fun i => proj N (v i.castSucc)) = (ren (v ∘ Fin.castSucc) : Diagram S N n)
      from rfl, ih _ a ha]
    constructor
    · rintro ⟨rfl, rfl⟩; rfl
    · intro h
      constructor
      · simpa only [List.take_left' ha, List.take_left' length_ofFn, Function.comp_def]
          using congrArg (List.take n) h
      · simpa only [List.drop_left' ha, List.drop_left' length_ofFn, Function.comp_apply]
          using congrArg (List.drop n) h

theorem eval_graph {n m} (d : Diagram S n m) (xs ys : List M.X)
    (hx : xs.length = n) (hy : ys.length = m) :
    M.eval (graph d) (xs ++ ys) [] ↔ M.eval d xs ys := by
  simp only [graph, eval, eval_cups, eval_ids, List.take_left' hx, List.drop_left' hx]
  constructor
  · rintro ⟨_, -, ⟨hd, -, h⟩, -, zs, hz, rfl⟩
    rw [List.take_left' hz] at hd; rw [List.drop_left' hz] at h
    exact h ▸ hd
  · intro h
    exact ⟨ys ++ ys, by simp [hy], ⟨by rwa [List.take_left' hy], hy,
      by rw [List.drop_left' hy]⟩, trivial, ys, hy, rfl⟩

theorem eval_fst_op {n m} (x : Fin n → M.X) (zs : List M.X) (hz : zs.length = n + m) :
    M.eval (fst n m).op (ofFn x) zs ↔ ∃ y : Fin m → M.X, zs = ofFn x ++ ofFn y := by
  obtain ⟨a, b, rfl, ha, hb⟩ := exists_append zs hz
  obtain ⟨y, rfl⟩ := exists_ofFn b hb
  rw [eval_op, fst, eval, List.take_left' ha, List.drop_left' ha, eval_ids,
    (isFun_discards _).2]
  simp only [ha, length_ofFn, List.take_of_length_le (length_ofFn (f := x)).le,
    List.drop_eq_nil_of_le (length_ofFn (f := x)).le, true_and, and_true]
  constructor
  · rintro rfl; exact ⟨y, rfl⟩
  · rintro ⟨z, h⟩
    simpa only [List.take_left' ha, List.take_left' length_ofFn] using (congrArg (List.take n) h).symm

theorem eval_hide {n m} (d : Diagram S (n + m) 0) (x : Fin n → M.X) :
    M.eval ((fst n m).op ⨾ d) (ofFn x) [] ↔
      ∃ y : Fin m → M.X, M.eval d (ofFn x ++ ofFn y) [] := by
  rw [eval]
  constructor
  · rintro ⟨zs, hz, h, hd⟩
    obtain ⟨y, rfl⟩ := (eval_fst_op M x zs hz).1 h
    exact ⟨y, hd⟩
  · rintro ⟨y, h⟩
    have hz : (ofFn x ++ ofFn y).length = n + m := by simp
    exact ⟨_, hz, (eval_fst_op M x _ hz).2 ⟨y, rfl⟩, h⟩

end Model

namespace Diagram

/-- A formula as a predicate on its free variables. -/
def toDiagram : {n : ℕ} → Formula S n → Diagram S n 0
  | n, .top => discards .white n
  | n, .bottom => (discards .white n).neg
  | _, .rel R v => ren v ⨾ graph (box .white R)
  | _, .eq i j => ren ![i, j] ⨾ graph (wire .white)
  | _, .not φ => (toDiagram φ).neg
  | _, .and φ ψ => conj (toDiagram φ) (toDiagram ψ)
  | _, .or φ ψ => disj (toDiagram φ) (toDiagram ψ)
  | _, .implies φ ψ => impl (toDiagram φ) (toDiagram ψ)
  | _, .iff φ ψ => conj (impl (toDiagram φ) (toDiagram ψ)) (impl (toDiagram ψ) (toDiagram φ))
  | n, .ex φ => (fst n 1).op ⨾ toDiagram φ
  | n, .all φ => ((fst n 1).op ⨾ (toDiagram φ).neg).neg

theorem eval_atom {N n m} (v : Fin (n + m) → Fin N) (d : Diagram S n m) (x : Fin N → M.X) :
    M.eval (ren v ⨾ graph d) (ofFn x) [] ↔
      M.eval d (ofFn ((x ∘ v) ∘ Fin.castAdd m)) (ofFn ((x ∘ v) ∘ Fin.natAdd n)) := by
  rw [Model.eval, ← M.eval_graph d _ _ length_ofFn length_ofFn, ← ofFn_parts (x ∘ v)]
  exact ⟨fun ⟨_, h, hv, hd⟩ => (M.eval_ren v x _ h).1 hv ▸ hd,
    fun hd => ⟨_, length_ofFn, (M.eval_ren v x _ length_ofFn).2 rfl, hd⟩⟩

theorem eval_bind {n} (d : Diagram S (n + 1) 0) (x : Fin n → M.X) :
    M.eval ((fst n 1).op ⨾ d) (ofFn x) [] ↔ ∃ a, M.eval d (ofFn (Fin.snoc x a)) [] := by
  rw [M.eval_hide]
  have h (a : M.X) : ofFn (Fin.snoc x a) = ofFn x ++ [a] := by
    rw [List.ofFn_succ']; simp
  simp only [h]
  exact ⟨fun ⟨y, hy⟩ => ⟨y 0, hy⟩, fun ⟨a, ha⟩ => ⟨fun _ => a, ha⟩⟩

theorem eval_and {n} (d e : Diagram S n 0) (x : Fin n → M.X) :
    M.eval (conj d e) (ofFn x) [] ↔ M.eval d (ofFn x) [] ∧ M.eval e (ofFn x) [] :=
  Model.eval_conj _ _ _ _ length_ofFn rfl

theorem eval_toDiagram {n} (φ : Formula S n) (x : Fin n → M.X) :
    M.eval (toDiagram φ) (ofFn x) [] ↔ φ.realize M x := by
  induction φ with
  | top | bottom => simp only [toDiagram, Model.eval_neg, (Model.isFun_discards _).2,
      length_ofFn, Formula.realize_top, Formula.realize_bottom]; simp
  | rel R v => rw [toDiagram, eval_atom]; rfl
  | eq i j =>
    rw [toDiagram, eval_atom M ![i, j] (wire .white) x, Model.isFun_wire.2]
    change (1 = 1 ∧ [x j] = [x i]) ↔ x i = x j
    simp [eq_comm]
  | ex φ ih | all φ ih => simp only [toDiagram, Model.eval_neg, eval_bind, ih,
      Formula.realize_ex, Formula.realize_all, not_exists, not_not]
  | not φ ih => rw [toDiagram, Model.eval_neg, ih]; rfl
  | and φ ψ ihφ ihψ => rw [toDiagram, eval_and, ihφ, ihψ]; rfl
  | _ => simp_all only [toDiagram, disj, impl, Model.eval_neg, eval_and,
      Formula.realize_or, Formula.realize_implies, Formula.realize_iff]; tauto

/-- Keep the first `n` variables as inputs and read the last `m` as outputs. -/
def ofFormula {n m} (φ : Formula S (n + m)) : Diagram S n m :=
  (fst n m).op ⨾ (pair (toDiagram φ) (snd n m)).cast rfl (Nat.zero_add m)

theorem eval_ofFormula {n m} (φ : Formula S (n + m)) (x : Fin n → M.X) (y : Fin m → M.X) :
    M.eval (ofFormula φ) (ofFn x) (ofFn y) ↔ φ.realize M (Fin.append x y) := by
  have key (z : Fin m → M.X) :
      M.eval (pair (toDiagram φ) (snd n m)) (ofFn x ++ ofFn z) (ofFn y) ↔
        φ.realize M (Fin.append x z) ∧ y = z := by
    rw [M.eval_pair _ _ _ _ (by simp), ← eval_toDiagram, List.ofFn_fin_append, snd,
      Model.eval_cast, Model.eval, (Model.isFun_discards _).2, Model.eval_ids]
    simp [List.ofFn_injective.eq_iff]
  rw [ofFormula, Model.eval]
  constructor
  · rintro ⟨zs, hz, hx, h⟩
    obtain ⟨z, rfl⟩ := (M.eval_fst_op x zs hz).1 hx
    rw [Model.eval_cast] at h
    obtain ⟨hp, rfl⟩ := (key z).1 h
    exact hp
  · intro h
    have hz : (ofFn x ++ ofFn y).length = n + m := by simp
    exact ⟨_, hz, (M.eval_fst_op x _ hz).2 ⟨y, rfl⟩, by rw [Model.eval_cast, key]; exact ⟨h, rfl⟩⟩

/-- Reading and drawing again is the identity up to the laws of NPR. -/
theorem ofFormula_toFormula {n m} (d : Diagram S n m) : ofFormula d.toFormula ≋ d := by
  have h (N : Model S) (xs ys : List N.X) (hx : xs.length = n) (hy : ys.length = m) :
      N.eval (ofFormula d.toFormula) xs ys ↔ N.eval d xs ys := by
    obtain ⟨x, rfl⟩ := exists_ofFn xs hx
    obtain ⟨y, rfl⟩ := exists_ofFn ys hy
    rw [eval_ofFormula, realize_toFormula]
  exact ⟨complete _ _ fun N xs ys hx hy => (h N xs ys hx hy).1,
    complete _ _ fun N xs ys hx hy => (h N xs ys hx hy).2⟩

theorem realize_toFormula_toDiagram {n} (φ : Formula S n) (x : Fin n → M.X) :
    (toDiagram φ).toFormula.realize M x ↔ φ.realize M x := by
  simpa using (realize_toFormula M (toDiagram φ) x Fin.elim0).trans (eval_toDiagram M φ x)

end Diagram
end DisCoLean.Peirce.Beta
