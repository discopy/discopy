import DisCoLean.Peirce.Beta.NPR

/-!
# A diagram is a diagram of its own boxes

A diagram has finitely many boxes, `Diagram.boxes`, whatever the signature,
and completeness for a countable signature is completeness for any once a
question about two diagrams is one about their boxes:

* `S.sub P` is the signature of the boxes of `S` that satisfy `P`, and
  `Diagram.incl` reads a diagram of these boxes as a diagram of all of them;
  a diagram is one of any boxes that hold its own, `Diagram.exists_incl`;
* what the boxes of `P` derive, all the boxes derive, `Derives.incl`: each
  law of `S.sub P` is the same law of `S`;
* a model of the boxes of `P` is a model of all of them, `Model.extend`, the
  other boxes relating nothing, and a diagram reads in it as it did,
  `Model.eval_incl`.
-/

namespace DisCoLean.Peirce.Beta

open Diagram

variable {S : Signature}

/-- The signature of the boxes that satisfy a predicate. -/
abbrev Signature.sub (S : Signature) (P : S.Box → Prop) : Signature :=
  ⟨{R // P R}, fun R => S.dom R.1, fun R => S.cod R.1⟩

namespace Diagram

variable {P : S.Box → Prop}

/-- A diagram of some of the boxes is a diagram of all of them. -/
def incl : {n m : ℕ} → Diagram (S.sub P) n m → Diagram S n m
  | _, _, unit c => unit c
  | _, _, wire c => wire c
  | _, _, swap c => swap c
  | _, _, copy c => copy c
  | _, _, discard c => discard c
  | _, _, merge c => merge c
  | _, _, start c => start c
  | _, _, box c R => box c R.1
  | _, _, converse c R => converse c R.1
  | _, _, comp c d e => comp c d.incl e.incl
  | _, _, tensor c d e => tensor c d.incl e.incl

@[simp] theorem incl_cast {n m n' m'} (h : n = n') (h' : m = m') (d : Diagram (S.sub P) n m) :
    (d.cast h h').incl = d.incl.cast h h' := by
  subst h; subst h'; rfl

@[simp] theorem incl_neg {n m} (d : Diagram (S.sub P) n m) : d.neg.incl = d.incl.neg := by
  induction d <;> simp_all [incl, neg]

@[simp] theorem incl_op {n m} (d : Diagram (S.sub P) n m) : d.op.incl = d.incl.op := by
  induction d <;> simp_all [incl, op]

@[simp] theorem incl_ids (c : Colour) (n : ℕ) :
    (ids c n : Diagram (S.sub P) n n).incl = ids c n := by
  induction n <;> simp_all [ids, incl]

@[simp] theorem incl_swapLast (c : Colour) (m : ℕ) :
    (swapLast c m : Diagram (S.sub P) (m + 1) (1 + m)).incl = swapLast c m := by
  induction m <;> simp_all [swapLast, incl]

@[simp] theorem incl_swaps (c : Colour) (n m : ℕ) :
    (swaps c n m : Diagram (S.sub P) (n + m) (m + n)).incl = swaps c n m := by
  induction m <;> simp_all [swaps, incl]

@[simp] theorem incl_copies (c : Colour) (n : ℕ) :
    (copies c n : Diagram (S.sub P) n (n + n)).incl = copies c n := by
  induction n <;> simp_all [copies, incl]

@[simp] theorem incl_discards (c : Colour) (n : ℕ) :
    (discards c n : Diagram (S.sub P) n 0).incl = discards c n := by
  induction n <;> simp_all [discards, incl]

@[simp] theorem incl_merges (c : Colour) (n : ℕ) :
    (merges c n : Diagram (S.sub P) (n + n) n).incl = merges c n := by
  simp [merges]

@[simp] theorem incl_starts (c : Colour) (n : ℕ) :
    (starts c n : Diagram (S.sub P) 0 n).incl = starts c n := by
  simp [starts]

@[simp] theorem incl_cups (c : Colour) (n : ℕ) :
    (cups c n : Diagram (S.sub P) (n + n) 0).incl = cups c n := by
  simp [cups, incl]

@[simp] theorem incl_caps (c : Colour) (n : ℕ) :
    (caps c n : Diagram (S.sub P) 0 (n + n)).incl = caps c n := by
  simp [caps, incl]

/-- The boxes of a diagram. -/
def boxes : {n m : ℕ} → Diagram S n m → List S.Box
  | _, _, box _ R => [R]
  | _, _, converse _ R => [R]
  | _, _, comp _ d e => d.boxes ++ e.boxes
  | _, _, tensor _ d e => d.boxes ++ e.boxes
  | _, _, _ => []

/-- A diagram is a diagram of any boxes that hold its own. -/
theorem exists_incl {n m} (d : Diagram S n m) (h : ∀ R ∈ d.boxes, P R) :
    ∃ d' : Diagram (S.sub P) n m, d'.incl = d := by
  induction d with
  | box c R =>
    exact ⟨(box c (Subtype.mk R (h R (by simp [boxes]))) : Diagram (S.sub P) _ _), rfl⟩
  | converse c R =>
    exact ⟨(converse c (Subtype.mk R (h R (by simp [boxes]))) : Diagram (S.sub P) _ _), rfl⟩
  | comp c d e hd he =>
    obtain ⟨d', rfl⟩ := hd fun R hR => h R (by simp [boxes, hR])
    obtain ⟨e', rfl⟩ := he fun R hR => h R (by simp [boxes, hR])
    exact ⟨comp c d' e', rfl⟩
  | tensor c d e hd he =>
    obtain ⟨d', rfl⟩ := hd fun R hR => h R (by simp [boxes, hR])
    obtain ⟨e', rfl⟩ := he fun R hR => h R (by simp [boxes, hR])
    exact ⟨tensor c d' e', rfl⟩
  | unit c => exact ⟨unit c, rfl⟩
  | wire c => exact ⟨wire c, rfl⟩
  | swap c => exact ⟨swap c, rfl⟩
  | copy c => exact ⟨copy c, rfl⟩
  | discard c => exact ⟨discard c, rfl⟩
  | merge c => exact ⟨merge c, rfl⟩
  | start c => exact ⟨start c, rfl⟩

end Diagram

variable {P : S.Box → Prop}

theorem Equation.incl {n m} {d e : Diagram (S.sub P) n m} (h : Equation d e) :
    Equation d.incl e.incl := by
  cases h <;> simp only [Diagram.incl, incl_cast, incl_ids, incl_swaps, incl_copies,
    incl_merges, incl_cups, incl_caps] <;> constructor

theorem Inequation.incl {n m} {d e : Diagram (S.sub P) n m} (h : Inequation d e) :
    Inequation d.incl e.incl := by
  cases h <;> simp only [Diagram.incl, incl_ids, incl_copies, incl_discards] <;> constructor

/-- What some of the boxes derive, all of them do. -/
theorem Derives.incl {n m} {d e : Diagram (S.sub P) n m} (h : d ≲ e) : d.incl ≲ e.incl := by
  induction h with
  | refl d => exact .refl _
  | trans _ _ ih ih' => exact ih.trans ih'
  | equation h => exact .equation h.incl
  | equation_symm h => exact .equation_symm h.incl
  | inequation h => exact .inequation h.incl
  | comp c _ _ ih ih' => exact .comp c ih ih'
  | tensor c _ _ ih ih' => exact .tensor c ih ih'
  | negate _ ih => simpa using ih.negate

/-- A model of some of the boxes is a model of all of them: the others
relate nothing. -/
def Model.extend (M : Model (S.sub P)) : Model S where
  X := M.X
  R R xs ys := ∃ h : P R, M.R ⟨R, h⟩ xs ys

theorem Model.eval_incl (M : Model (S.sub P)) {n m} (d : Diagram (S.sub P) n m) :
    ∀ xs ys : List M.X, M.extend.eval d.incl xs ys ↔ M.eval d xs ys := by
  induction d with
  | box c R =>
    intro xs ys
    have h : (∃ h : P R.1, M.R ⟨R.1, h⟩ xs ys) ↔ M.R R xs ys :=
      ⟨fun ⟨_, h⟩ => h, fun h => ⟨R.2, h⟩⟩
    cases c
    · exact h
    · exact not_congr h
  | converse c R =>
    intro xs ys
    have h : (∃ h : P R.1, M.R ⟨R.1, h⟩ ys xs) ↔ M.R R ys xs :=
      ⟨fun ⟨_, h⟩ => h, fun h => ⟨R.2, h⟩⟩
    cases c
    · exact h
    · exact not_congr h
  | comp c d e hd he =>
    intro xs ys
    cases c
    · exact exists_congr fun zs => and_congr Iff.rfl (and_congr (hd xs zs) (he zs ys))
    · exact forall_congr' fun zs => imp_congr Iff.rfl (or_congr (hd xs zs) (he zs ys))
  | tensor c d e hd he =>
    intro xs ys
    cases c
    · exact and_congr (hd _ _) (he _ _)
    · exact or_congr (hd _ _) (he _ _)
  | _ => intro xs ys; rfl

end DisCoLean.Peirce.Beta
