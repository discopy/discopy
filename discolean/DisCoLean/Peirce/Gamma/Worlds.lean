import DisCoLean.Peirce.Beta.Guards

/-!
# The wire of the worlds

The bookkeeping of one more wire, the last, through a diagram of beta: the
world a diagram of gamma holds at, see `Translation.lean`. It is copied to
both sides of a composition, `thread`, and of a tensor, `spread`, replaced by
a world it reaches with the first wires, the agents, `hop`, discarded by a
generator that holds at every world, `eval_tensor_discard`, and bent from an
output to an input, `bend`.

These diagrams are made of identities, copies, swaps and discards only, and
each lemma here says what one of them reads as in a model, a function on
lists. They are kept apart from the translation and from what it proves: with
normal forms for cartesian diagrams they would be instances of one statement,
and nothing else in `Gamma/` reads a list by its positions.
-/

namespace DisCoLean.Peirce.Beta

open Diagram

variable {S : Signature}

namespace Diagram

/-- Copying the last of `n + 1` wires. -/
def dup (n : ℕ) : Diagram S (n + 1) (n + 2) := ids .white n ⊗ copy .white

/-- A composition on one more wire, copied to both sides. -/
def thread {n m k} (t : Diagram S (n + 1) m) (e : Diagram S (m + 1) k) : Diagram S (n + 1) k :=
  dup n ⨾ tensor .white (n := n + 1) (n' := 1) t (wire .white) ⨾ e

/-- Copying the last of `n + n' + 1` wires after the first `n`. -/
def spread (n n' : ℕ) : Diagram S (n + n' + 1) ((n + 1) + (n' + 1)) :=
  (comp .white (dup (n + n'))
      (tensor .white (n := n + (n' + 1)) (m := n + (1 + n')) (n' := 1)
        (tensor .white (ids .white n) (swaps .white n' 1)) (wire .white)) :
    Diagram S (n + n' + 1) (n + (1 + n') + 1)).cast rfl (by omega)

/-- A relation from the first `k` wires and the last to one wire, before a
diagram on the wires in between and that one. -/
def hop (k : ℕ) {n m} (s : Diagram S (k + 1) 1) (t : Diagram S (n + 1) m) :
    Diagram S (k + n + 1) m :=
  (tensor .white (n' := 1) (swaps .white k n) (wire .white)).cast rfl (Nat.add_assoc n k 1)
    ⨾ ((ids .white n ⊗ s) ⨾ t)

/-- The last output wire of a diagram bent into an input. -/
def bend {n k} (r : Diagram S n (k + 1)) : Diagram S (n + 1) k :=
  (r ⊗ wire .white) ⨾ (ids .white k ⊗ (merge .white ⨾ discard .white))

end Diagram

namespace Model

variable {M : Model S}

/-- A diagram that reads as a function, before another. -/
theorem IsFun.eval_comp {n m k} {d : Diagram S n m} {f : List M.X → List M.X}
    (hd : IsFun d f) (e : Diagram S m k) (xs zs : List M.X) :
    M.eval (d ⨾ e) xs zs ↔ xs.length = n ∧ M.eval e (f xs) zs := by
  simp only [eval, hd.2]
  constructor
  · rintro ⟨ys, -, ⟨h, rfl⟩, he⟩; exact ⟨h, he⟩
  · rintro ⟨h, he⟩; exact ⟨f xs, hd.1 xs h, ⟨h, rfl⟩, he⟩

/-- The guard of a predicate relates the lists it holds of to themselves. -/
theorem eval_guard {n} (p : Diagram S n 0) (xs ys : List M.X) (hy : ys.length = n) :
    M.eval (guard p) xs ys ↔ ys = xs ∧ M.eval p xs [] := by
  rw [Diagram.guard, (isFun_copies n).eval_comp]
  simp only [eval, eval_ids]
  constructor
  · rintro ⟨hx, ⟨-, h⟩, hp⟩
    subst hx
    obtain rfl : ys = xs := by simpa [List.take_of_length_le, hy] using h
    exact ⟨rfl, by simpa using hp⟩
  · rintro ⟨rfl, hp⟩
    subst hy
    exact ⟨rfl, ⟨by simp, by simp⟩, by simpa using hp⟩

/-- A guard before a diagram: the predicate holds of its inputs. -/
theorem eval_guard_comp {n m} (p : Diagram S n 0) (t : Diagram S n m) (xs zs : List M.X)
    (hx : xs.length = n) : M.eval (guard p ⨾ t) xs zs ↔ M.eval p xs [] ∧ M.eval t xs zs := by
  simp only [eval]
  constructor
  · rintro ⟨ys, hy, hg, ht⟩
    obtain ⟨rfl, hp⟩ := (eval_guard p xs ys hy).1 hg
    exact ⟨hp, ht⟩
  · rintro ⟨hp, ht⟩
    exact ⟨xs, hx, (eval_guard p xs xs hx).2 ⟨rfl, hp⟩, ht⟩

/-- A guard after a diagram: the predicate holds of its outputs. -/
theorem eval_comp_guard {n m} (t : Diagram S n m) (p : Diagram S m 0) (xs zs : List M.X)
    (hz : zs.length = m) : M.eval (t ⨾ guard p) xs zs ↔ M.eval t xs zs ∧ M.eval p zs [] := by
  simp only [eval]
  constructor
  · rintro ⟨ys, -, ht, hg⟩
    obtain ⟨rfl, hp⟩ := (eval_guard p ys zs hz).1 hg
    exact ⟨ht, hp⟩
  · rintro ⟨ht, hp⟩
    exact ⟨zs, hz, ht, (eval_guard p zs zs hz).2 ⟨rfl, hp⟩⟩

theorem isFun_dup (n : ℕ) : IsFun (M := M) (dup n) (fun xs => xs ++ xs.drop n) :=
  ((isFun_ids n).tensor isFun_copy).congr fun xs _ => by simp [← List.append_assoc]

theorem isFun_spread (n n' : ℕ) :
    IsFun (M := M) (spread n n') (fun xs => xs.take n ++ xs.drop (n + n') ++ xs.drop n) := by
  refine (((isFun_dup (n + n')).comp
    (((isFun_ids n).tensor (isFun_swaps n' 1)).tensor isFun_wire)).cast _ _).congr
      fun xs hx => ?_
  obtain ⟨c, d, rfl, hc, hd⟩ := exists_append xs (n := n + n') (k := 1) hx
  obtain ⟨a, b, rfl, ha, hb⟩ := exists_append c hc
  match d, hd with
  | [p], _ => subst ha; subst hb; list_simp

/-- A generator beside a discard: the last input wire is left out. -/
theorem eval_tensor_discard {n m} (g : Diagram S n m) (a : List M.X) (v : M.X)
    (zs : List M.X) (ha : a.length = n) (hz : zs.length = m) :
    M.eval (g ⊗ discard .white) (a ++ [v]) zs ↔ M.eval g a zs := by
  have h := eval_tensor_append g (discard .white) a [v] zs [] ha hz
  rw [List.append_nil] at h
  rw [h]
  simp [eval, Colour.paint]

/-- A composition on one more wire: the world is copied to both sides. -/
theorem eval_thread {n m k} (t : Diagram S (n + 1) m) (e : Diagram S (m + 1) k)
    (a : List M.X) (v : M.X) (zs : List M.X) (ha : a.length = n) :
    M.eval (thread t e) (a ++ [v]) zs
      ↔ ∃ bs, bs.length = m ∧ M.eval t (a ++ [v]) bs ∧ M.eval e (bs ++ [v]) zs := by
  subst ha
  have hd : ∀ ys, M.eval (dup a.length) (a ++ [v]) ys ↔ ys = a ++ [v, v] := fun ys => by
    rw [(isFun_dup _).2]; simp
  have h1 : List.take (a.length + 1) (a ++ [v, v]) = a ++ [v] := by list_simp
  have h2 : List.drop (a.length + 1) (a ++ [v, v]) = [v] := by list_simp
  simp only [thread, eval, hd, Colour.paint]
  constructor
  · rintro ⟨ys, hy, ⟨_, -, rfl, ht, x, hx, hx'⟩, he⟩
    rw [h1] at ht
    rw [h2] at hx
    obtain rfl : v = x := by simpa using hx
    refine ⟨ys.take m, by rw [List.length_take]; omega, ht, ?_⟩
    rwa [← hx', List.take_append_drop]
  · rintro ⟨bs, hb, ht, he⟩
    exact ⟨bs ++ [v], by simp [hb], ⟨a ++ [v, v], by simp, rfl,
      by rw [h1, List.take_left' hb]; exact ht, v, h2, List.drop_left' hb⟩, he⟩

/-- A tensor on one more wire: the world is copied to both sides. -/
theorem eval_spread {n m n' m'} (t : Diagram S (n + 1) m) (t' : Diagram S (n' + 1) m')
    (a b : List M.X) (v : M.X) (zs : List M.X) (ha : a.length = n) (hb : b.length = n') :
    M.eval (spread n n' ⨾ (t ⊗ t')) (a ++ b ++ [v]) zs
      ↔ M.eval t (a ++ [v]) (zs.take m) ∧ M.eval t' (b ++ [v]) (zs.drop m) := by
  subst ha; subst hb
  have key : List.take a.length (a ++ b ++ [v]) ++ List.drop (a.length + b.length) (a ++ b ++ [v])
      ++ List.drop a.length (a ++ b ++ [v]) = (a ++ [v]) ++ (b ++ [v]) := by list_simp
  have h1 : List.take (a.length + 1) (a ++ [v] ++ (b ++ [v])) = a ++ [v] :=
    List.take_left' (by simp)
  have h2 : List.drop (a.length + 1) (a ++ [v] ++ (b ++ [v])) = b ++ [v] :=
    List.drop_left' (by simp)
  rw [(isFun_spread _ _).eval_comp, key]
  simp only [eval, h1, h2]
  exact and_iff_right (by simp [Nat.add_assoc])

/-- A relation on the last wires, before a diagram: they are replaced by one
the relation relates them to. -/
theorem eval_last {n j m} (s : Diagram S j 1) (t : Diagram S (n + 1) m) (a b : List M.X)
    (zs : List M.X) (ha : a.length = n) :
    M.eval ((ids .white n ⊗ s) ⨾ t) (a ++ b) zs
      ↔ ∃ u, M.eval s b [u] ∧ M.eval t (a ++ [u]) zs := by
  subst ha
  simp only [eval, eval_ids]
  constructor
  · rintro ⟨ys, hy, ⟨⟨-, h⟩, hs⟩, ht⟩
    obtain ⟨b', c, rfl, hb, hc⟩ := exists_append ys hy
    obtain ⟨u, rfl⟩ := List.length_eq_one_iff.1 hc
    obtain rfl : b' = a := by simpa [hb] using h
    exact ⟨u, by simpa using hs, ht⟩
  · rintro ⟨u, hs, ht⟩
    exact ⟨a ++ [u], by simp, ⟨⟨by simp, by simp⟩, by simpa using hs⟩, ht⟩

/-- A relation on the first wires and the last, before a diagram: the world
is replaced by one the relation relates it to, with the agents. -/
theorem eval_hop {k n m} (s : Diagram S (k + 1) 1) (t : Diagram S (n + 1) m)
    (c a : List M.X) (v : M.X) (zs : List M.X) (hc : c.length = k) (ha : a.length = n) :
    M.eval (hop k s t) (c ++ a ++ [v]) zs
      ↔ ∃ u, M.eval s (c ++ [v]) [u] ∧ M.eval t (a ++ [u]) zs := by
  subst hc; subst ha
  have hf := ((isFun_swaps (M := M) c.length a.length).tensor isFun_wire).cast rfl
    (Nat.add_assoc a.length c.length 1)
  have key : List.drop c.length (List.take (c.length + a.length) (c ++ a ++ [v]))
      ++ List.take c.length (List.take (c.length + a.length) (c ++ a ++ [v]))
      ++ id (List.drop (c.length + a.length) (c ++ a ++ [v])) = a ++ (c ++ [v]) := by
    list_simp
  refine (hf.eval_comp _ _ _).trans ?_
  rw [key, eval_last _ _ _ _ _ rfl]
  exact and_iff_right (by simp [Nat.add_assoc])

/-- A bent wire: the diagram relates the inputs but the last to the outputs
and the last input. -/
theorem eval_bend {n k} (r : Diagram S n (k + 1)) (a : List M.X) (v : M.X)
    (zs : List M.X) (ha : a.length = n) (hz : zs.length = k) :
    M.eval r.bend (a ++ [v]) zs ↔ M.eval r a (zs ++ [v]) := by
  subst ha; subst hz
  have ht : ∀ y : M.X, List.take (zs.length + 1) (zs ++ [y, y]) = zs ++ [y] := fun y => by
    list_simp
  simp only [bend, eval, eval_ids, Colour.paint]
  constructor
  · rintro ⟨ys, hy, ⟨hr, x, hx, hx'⟩, ⟨-, h⟩, ws, -, ⟨y, hm, rfl⟩, -⟩
    obtain rfl : v = x := by simpa using hx
    obtain ⟨b, c, rfl, hb, hc⟩ := exists_append ys (n := zs.length) (k := 2) hy
    obtain rfl : zs = b := by simpa [hb] using h
    obtain rfl : c = [y, y] := by simpa [hb] using hm
    obtain rfl : y = v := by simpa [← List.append_assoc, hb] using hx'
    simpa [ht] using hr
  · intro hr
    exact ⟨zs ++ [v, v], by simp, ⟨by simpa [ht] using hr, v, by simp, by simp⟩,
      ⟨by simp, by simp⟩, [v], by simp, ⟨v, by simp, rfl⟩, v, rfl, by simp⟩

end Model

end DisCoLean.Peirce.Beta
