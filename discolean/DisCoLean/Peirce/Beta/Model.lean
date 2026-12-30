import DisCoLean.Peirce.Beta.Diagram

/-!
# Models of Peirce's beta graphs

A model is a set and a relation for each box, `discopy.peirce.beta.Model`,
here a type and a relation on lists of its elements. `eval` reads a box on
lists of any length, but a diagram is only ever read on lists of the lengths
of its wires, see `Entails`, and composition and tensor pass them on. The set may be empty, as in the paper and unlike in
first-order logic, where the empty models are the propositional ones.

A diagram reads as a relation (8 of the paper): a white generator as the
relation of its name, a black one as its complement, the white composition as
the relational one, `∃ y`, the black composition as its De Morgan dual, the
relative sum `∀ y`, the white tensor as the conjunction and the black one as
the disjunction. A cut reads as the complement, `eval_neg`, and the mirror
image as the converse, `eval_op`.
-/

namespace DisCoLean.Peirce.Beta

/-- A model: a set, possibly empty, and a relation for each box. -/
structure Model (S : Signature) where
  X : Type
  R : S.Box → List X → List X → Prop

/-- A proposition in a region: itself in white, its negation in black. -/
def Colour.paint : Colour → Prop → Prop
  | .white, p => p
  | .black, p => ¬p

/-- Lists split at the lengths of their parts. -/
macro "list_simp" : tactic => `(tactic| simp [List.take_append, List.drop_append,
  List.take_of_length_le, List.drop_eq_nil_of_le])

namespace Model

variable {S : Signature} (M : Model S)

/-- The relation a diagram reads as, on lists of the lengths of its wires. -/
def eval : {n m : ℕ} → Diagram S n m → List M.X → List M.X → Prop
  | _, _, .unit c, xs, ys => c.paint (xs = [] ∧ ys = [])
  | _, _, .wire c, xs, ys => c.paint (∃ x, xs = [x] ∧ ys = [x])
  | _, _, .swap c, xs, ys => c.paint (∃ x y, xs = [x, y] ∧ ys = [y, x])
  | _, _, .copy c, xs, ys => c.paint (∃ x, xs = [x] ∧ ys = [x, x])
  | _, _, .discard c, xs, ys => c.paint (∃ x, xs = [x] ∧ ys = [])
  | _, _, .merge c, xs, ys => c.paint (∃ x, xs = [x, x] ∧ ys = [x])
  | _, _, .start c, xs, ys => c.paint (∃ x, xs = [] ∧ ys = [x])
  | _, _, .box c R, xs, ys => c.paint (M.R R xs ys)
  | _, _, .converse c R, xs, ys => c.paint (M.R R ys xs)
  | _, _, .comp (m := m) .white d e, xs, zs =>
      ∃ ys, ys.length = m ∧ eval d xs ys ∧ eval e ys zs
  | _, _, .comp (m := m) .black d e, xs, zs =>
      ∀ ys, ys.length = m → eval d xs ys ∨ eval e ys zs
  | _, _, .tensor (n := n) (m := m) .white d e, xs, ys =>
      eval d (xs.take n) (ys.take m) ∧ eval e (xs.drop n) (ys.drop m)
  | _, _, .tensor (n := n) (m := m) .black d e, xs, ys =>
      eval d (xs.take n) (ys.take m) ∨ eval e (xs.drop n) (ys.drop m)

variable {M}

theorem eval_cast {n m n' m'} (h : n = n') (h' : m = m') (d : Diagram S n m)
    (xs ys : List M.X) : M.eval (d.cast h h') xs ys = M.eval d xs ys := by
  subst h; subst h'; rfl

/-- A cut reads as the complement. -/
theorem eval_neg {n m} (d : Diagram S n m) (xs ys : List M.X) :
    M.eval d.neg xs ys ↔ ¬ M.eval d xs ys := by
  induction d generalizing xs ys with
  | unit c | wire c | swap c | copy c | discard c | merge c | start c
  | box c R | converse c R =>
    cases c <;> simp [Diagram.neg, eval, Colour.swap, Colour.paint]
  | comp c d e ihd ihe =>
    cases c <;> simp only [Diagram.neg, eval, Colour.swap, ihd, ihe, not_or,
      not_exists, not_forall, not_and, exists_prop]
    exact forall_congr' fun _ => forall_congr' fun _ => by tauto
  | tensor c d e ihd ihe =>
    cases c <;> simp only [Diagram.neg, eval, Colour.swap, ihd, ihe, not_or,
      not_and_or]

/-- The mirror image reads as the converse. -/
theorem eval_op {n m} (d : Diagram S n m) (xs ys : List M.X) :
    M.eval d.op xs ys ↔ M.eval d ys xs := by
  induction d generalizing xs ys with
  | unit c | wire c | swap c | box c R | converse c R =>
    cases c <;> simp [Diagram.op, eval, Colour.paint] <;> aesop
  | copy c | discard c | merge c | start c =>
    cases c <;> simp [Diagram.op, eval, Colour.paint] <;> aesop
  | comp c d e ihd ihe =>
    cases c <;> simp only [Diagram.op, eval, ihd, ihe]
    · exact ⟨fun ⟨ys, h, a, b⟩ => ⟨ys, h, b, a⟩, fun ⟨ys, h, a, b⟩ => ⟨ys, h, b, a⟩⟩
    · exact forall_congr' fun _ => forall_congr' fun _ => or_comm
  | tensor c d e ihd ihe =>
    cases c <;> simp [Diagram.op, eval, ihd, ihe]

/-- The white tensor on lists split at its wires. -/
theorem eval_tensor_append {n m n' m'} (d : Diagram S n m) (e : Diagram S n' m')
    (xs xs' ys ys' : List M.X) (hx : xs.length = n) (hy : ys.length = m) :
    M.eval (d ⊗ e) (xs ++ xs') (ys ++ ys') ↔ M.eval d xs ys ∧ M.eval e xs' ys' := by
  subst hx; subst hy; simp [eval]

theorem exists_append {α} {n k} (xs : List α) (h : xs.length = n + k) :
    ∃ a b, xs = a ++ b ∧ a.length = n ∧ b.length = k :=
  ⟨xs.take n, xs.drop n, by simp, by simp; omega, by simp; omega⟩

theorem eval_ids (n : ℕ) (xs ys : List M.X) :
    M.eval (Diagram.ids .white n) xs ys ↔ xs.length = n ∧ ys = xs := by
  induction n generalizing xs ys with
  | zero => simp [Diagram.ids, eval, Colour.paint]; aesop
  | succ n ih =>
    simp only [Diagram.ids, eval, ih, Colour.paint]
    constructor
    · rintro ⟨⟨h1, h2⟩, x, h3, h4⟩
      have hx : xs = List.take n xs ++ [x] := by rw [← h3, List.take_append_drop]
      have hy : ys = List.take n ys ++ [x] := by rw [← h4, List.take_append_drop]
      refine ⟨?_, ?_⟩
      · rw [hx]; simp [h1]
      · rw [hy, hx, h2]
    · rintro ⟨h1, h2⟩
      obtain ⟨a, b, h3, ha, hb⟩ := exists_append xs h1
      obtain ⟨x, rfl⟩ : ∃ x, b = [x] := by
        match b, hb with | [x], _ => exact ⟨x, rfl⟩
      subst h3; subst h2
      simp [ha]

/-- A diagram that reads as a function on lists of its length `n`, as the
identities, swaps, copies and discards of white wires do. -/
def IsFun {n m} (d : Diagram S n m) (f : List M.X → List M.X) : Prop :=
  (∀ xs : List M.X, xs.length = n → (f xs).length = m)
    ∧ ∀ xs ys, M.eval d xs ys ↔ xs.length = n ∧ ys = f xs

theorem IsFun.congr {n m} {d : Diagram S n m} {f g : List M.X → List M.X}
    (hd : IsFun d f) (h : ∀ xs : List M.X, xs.length = n → f xs = g xs) :
    IsFun d g :=
  ⟨fun xs hx => h xs hx ▸ hd.1 xs hx, fun xs ys => by
    rw [hd.2]; exact ⟨fun ⟨h1, h2⟩ => ⟨h1, h xs h1 ▸ h2⟩,
      fun ⟨h1, h2⟩ => ⟨h1, (h xs h1).symm ▸ h2⟩⟩⟩

theorem IsFun.cast {n m n' m'} {d : Diagram S n m} {f : List M.X → List M.X}
    (h : n = n') (h' : m = m') (hd : IsFun d f) : IsFun (d.cast h h') f := by
  subst h; subst h'; exact hd

theorem IsFun.comp {n m k} {d : Diagram S n m} {e : Diagram S m k}
    {f g : List M.X → List M.X} (hd : IsFun d f) (he : IsFun e g) :
    IsFun (d ⨾ e) (g ∘ f) := by
  refine ⟨fun xs hx => he.1 _ (hd.1 xs hx), fun xs zs => ?_⟩
  simp only [eval, hd.2, he.2, Function.comp]
  constructor
  · rintro ⟨ys, -, ⟨h1, rfl⟩, -, rfl⟩; exact ⟨h1, rfl⟩
  · rintro ⟨h1, rfl⟩; exact ⟨f xs, hd.1 xs h1, ⟨h1, rfl⟩, hd.1 xs h1, rfl⟩

theorem IsFun.tensor {n m n' m'} {d : Diagram S n m} {e : Diagram S n' m'}
    {f g : List M.X → List M.X} (hd : IsFun d f) (he : IsFun e g) :
    IsFun (d ⊗ e) (fun xs => f (xs.take n) ++ g (xs.drop n)) := by
  refine ⟨fun xs hx => ?_, fun xs ys => ?_⟩
  · simp only [List.length_append]
    rw [hd.1 _ (by simp; omega), he.1 _ (by simp; omega)]
  simp only [eval, hd.2, he.2]
  constructor
  · rintro ⟨⟨h1, h2⟩, h3, h4⟩
    refine ⟨?_, ?_⟩
    · rw [← List.take_append_drop n xs, List.length_append, h1, h3]
    · rw [← List.take_append_drop m ys, h2, h4]
  · rintro ⟨h1, rfl⟩
    have hf := hd.1 (xs.take n) (by simp; omega)
    refine ⟨⟨by simp; omega, ?_⟩, by simp; omega, ?_⟩
    · rw [← hf, List.take_left]
    · rw [← hf, List.drop_left]

theorem isFun_unit : IsFun (M := M) (Diagram.unit .white) id := by
  refine ⟨fun _ h => h, fun xs ys => ?_⟩
  simp only [eval, Colour.paint, id, List.length_eq_zero_iff]
  constructor <;> rintro ⟨h1, h2⟩ <;> subst h1 <;> simp_all

theorem isFun_wire : IsFun (M := M) (Diagram.wire .white) id := by
  refine ⟨fun _ h => h, fun xs ys => ?_⟩
  simp only [eval, Colour.paint, id, List.length_eq_one_iff]
  constructor
  · rintro ⟨x, rfl, rfl⟩; simp
  · rintro ⟨⟨x, rfl⟩, rfl⟩; exact ⟨x, rfl, rfl⟩

theorem isFun_swap :
    IsFun (M := M) (Diagram.swap .white) (fun xs => xs.drop 1 ++ xs.take 1) := by
  refine ⟨fun xs h => by simp; omega, fun xs ys => ?_⟩
  simp only [eval, Colour.paint, List.length_eq_two]
  constructor
  · rintro ⟨x, y, rfl, rfl⟩; simp
  · rintro ⟨⟨x, y, rfl⟩, rfl⟩; exact ⟨x, y, rfl, rfl⟩

theorem isFun_copy :
    IsFun (M := M) (Diagram.copy .white) (fun xs => xs ++ xs) := by
  refine ⟨fun xs h => by simp; omega, fun xs ys => ?_⟩
  simp only [eval, Colour.paint, List.length_eq_one_iff]
  constructor
  · rintro ⟨x, rfl, rfl⟩; simp
  · rintro ⟨⟨x, rfl⟩, rfl⟩; exact ⟨x, rfl, rfl⟩

theorem isFun_discard :
    IsFun (M := M) (Diagram.discard .white) (fun _ => []) := by
  refine ⟨fun _ _ => rfl, fun xs ys => ?_⟩
  simp only [eval, Colour.paint, List.length_eq_one_iff]
  constructor
  · rintro ⟨x, rfl, rfl⟩; simp
  · rintro ⟨⟨x, rfl⟩, rfl⟩; exact ⟨x, rfl, rfl⟩

theorem isFun_ids (n : ℕ) : IsFun (M := M) (Diagram.ids .white n) id := by
  induction n with
  | zero => exact isFun_unit
  | succ n ih =>
    exact (ih.tensor isFun_wire).congr fun xs _ => by simp

theorem isFun_swapLast (m : ℕ) : IsFun (M := M) (Diagram.swapLast .white m)
    (fun xs => xs.drop m ++ xs.take m) := by
  induction m with
  | zero => exact isFun_wire.congr fun xs _ => by simp
  | succ m ih =>
    refine (((isFun_ids m).tensor isFun_swap).comp
      ((ih.tensor isFun_wire).congr fun xs _ => rfl)).congr fun xs hx => ?_
    obtain ⟨a, b, rfl, ha, hb⟩ := exists_append xs hx
    match b, hb with
    | [p, q], _ => subst ha; list_simp

theorem isFun_swaps (n m : ℕ) : IsFun (M := M) (Diagram.swaps .white n m)
    (fun xs => xs.drop n ++ xs.take n) := by
  induction m with
  | zero =>
    refine ((isFun_ids n).cast _ _).congr fun xs hx => ?_
    simp [List.drop_eq_nil_of_le, List.take_of_length_le, hx]
  | succ m ih =>
    refine ((((ih.tensor isFun_wire).comp
      ((isFun_ids m).tensor (isFun_swapLast n))).cast _ _)).congr fun xs hx => ?_
    obtain ⟨a, b, rfl, ha, hb⟩ := exists_append xs (n := n + m) (k := 1) hx
    obtain ⟨c, d, rfl, hc, hd⟩ := exists_append a ha
    match b, hb with
    | [p], _ => subst hc; subst hd; list_simp

theorem isFun_copies (n : ℕ) :
    IsFun (M := M) (Diagram.copies .white n) (fun xs => xs ++ xs) := by
  induction n with
  | zero => exact isFun_unit.congr fun xs hx => by simp [List.length_eq_zero_iff.1 hx]
  | succ n ih =>
    refine ((((ih.tensor isFun_copy).comp
      (((isFun_ids n).tensor (isFun_swaps n 1)).tensor isFun_wire)).cast _ _)).congr
        fun xs hx => ?_
    obtain ⟨a, b, rfl, ha, hb⟩ := exists_append xs hx
    match b, hb with
    | [p], _ => subst ha; list_simp

theorem isFun_discards (n : ℕ) :
    IsFun (M := M) (Diagram.discards .white n) (fun _ => []) := by
  induction n with
  | zero => exact isFun_unit.congr fun xs hx => by simp [List.length_eq_zero_iff.1 hx]
  | succ n ih => exact (ih.tensor isFun_discard).congr fun _ _ => rfl

theorem eval_merges (n : ℕ) (xs ys : List M.X) :
    M.eval (Diagram.merges .white n) xs ys ↔ ys.length = n ∧ xs = ys ++ ys := by
  rw [Diagram.merges, eval_op, (isFun_copies n).2]

theorem eval_starts (n : ℕ) (xs ys : List M.X) :
    M.eval (Diagram.starts .white n) xs ys ↔ ys.length = n ∧ xs = [] := by
  rw [Diagram.starts, eval_op, (isFun_discards n).2]

theorem eval_cups (n : ℕ) (xs ys : List M.X) :
    M.eval (Diagram.cups .white n) xs ys ↔ ys = [] ∧ ∃ zs, zs.length = n ∧ xs = zs ++ zs := by
  simp only [Diagram.cups, eval, eval_merges, (isFun_discards n).2]
  constructor
  · rintro ⟨zs, hz, ⟨-, rfl⟩, -, rfl⟩; exact ⟨rfl, zs, hz, rfl⟩
  · rintro ⟨rfl, zs, hz, rfl⟩; exact ⟨zs, hz, ⟨hz, rfl⟩, hz, rfl⟩

theorem eval_caps (n : ℕ) (xs ys : List M.X) :
    M.eval (Diagram.caps .white n) xs ys ↔ xs = [] ∧ ∃ zs, zs.length = n ∧ ys = zs ++ zs := by
  simp only [Diagram.caps, eval, eval_starts, (isFun_copies n).2]
  constructor
  · rintro ⟨zs, hz, ⟨-, rfl⟩, -, rfl⟩; exact ⟨rfl, zs, hz, rfl⟩
  · rintro ⟨rfl, zs, hz, rfl⟩; exact ⟨zs, hz, ⟨hz, rfl⟩, hz, rfl⟩

/-- A conjunction reads as both relations. -/
theorem eval_conj {n m} (d e : Diagram S n m) (xs ys : List M.X)
    (hx : xs.length = n) (hy : ys.length = m) :
    M.eval (Diagram.conj d e) xs ys ↔ M.eval d xs ys ∧ M.eval e xs ys := by
  simp only [Diagram.conj, eval, (isFun_copies n).2, eval_merges]
  constructor
  · rintro ⟨_, -, ⟨_, -, ⟨-, rfl⟩, hd, he⟩, -, rfl⟩
    rw [List.take_left' hx, List.take_left' hy] at hd
    rw [List.drop_left' hx, List.drop_left' hy] at he
    exact ⟨hd, he⟩
  · rintro ⟨hd, he⟩
    exact ⟨ys ++ ys, by simp [hy], ⟨xs ++ xs, by simp [hx], ⟨hx, rfl⟩,
      by rwa [List.take_left' hx, List.take_left' hy],
      by rwa [List.drop_left' hx, List.drop_left' hy]⟩, hy, rfl⟩

end Model

end DisCoLean.Peirce.Beta
