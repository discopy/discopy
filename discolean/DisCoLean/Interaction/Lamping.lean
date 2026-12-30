import DisCoLean.Interaction.Context

/-!
# The rules of Lamping's algorithm keep the execution invariant

An active pair is two agents that meet on their principal ports. A token that
enters an auxiliary port of the first is pushed by it, then popped by the
second, and exits through an auxiliary port of the second: `pop t j (push s i
p c)` for an agent of shape `s` at the level `i` and one of shape `t` at the
level `j`. This is the execution of the pair, a partial function, and
`discopy.interaction.lamping` rewrites the pair to a net with the same one:

* `pop_push`: two agents of the same shape and level annihilate, the token
  goes straight through with its context,
* `pop_push_comm`: two agents of different levels commute, the token is
  popped by a copy of the second, then pushed by a copy of the first, the
  lower one having changed the level of the other as `lift` says,
* `pop_push_stuck`: two agents of the same level and of different shapes
  stop every token, and `lamping` has no rule for them.

`push_pop` is the converse of `pop_push`: an agent is a partial bijection on
contexts, as in the geometry of interaction.
-/

namespace DisCoLean.Interaction

/-- Close an equation between contexts, or between their levels, by cases on
where a level stands. -/
macro "levels" : tactic => `(tactic| (
  try funext n
  simp only [Context.set, Context.insert, Context.remove]
  repeat' split
  all_goals first
    | rfl
    | omega
    | (congr 1; omega)
    | (congr 2 <;> omega)
    | (congr 3 <;> omega)
    | (subst_vars; simp_all; done)))

/-- The level of a context that a node pushed on. -/
theorem push_node_self (name : Name) (i : Nat) (p : Bool) (c : Context) :
    push (.node name) i p c i = .port name p :: c i := by
  simp [push, Context.set]

/-- The level of a context that a croissant added. -/
theorem push_croissant_self (i : Nat) (p : Unit) (c : Context) :
    push .croissant i p c i = [] := by
  simp [push, Context.insert]

/-- The level of a context that a bracket packed. -/
theorem push_bracket_self (i : Nat) (p : Unit) (c : Context) :
    push .bracket i p c i = [.pair (c i) (c (i + 1))] := by
  simp [push, Context.set]

/-- A token pushed by an agent is popped by one of the same shape and level,
through the port it entered and with the context it had: the two annihilate.
-/
theorem pop_push (s : Shape) (i : Nat) (p : s.Port) (c : Context) :
    pop s i (push s i p c) = some (p, c) := by
  cases s with
  | node name =>
    simp only [pop]
    simp only [push_node_self, popMark, ↓reduceIte, Option.map_some]
    congr 2
    simp only [push]; levels
  | croissant =>
    simp only [pop]
    simp only [push_croissant_self, List.isEmpty_nil, ↓reduceIte]
    congr 2
    simp only [push]; levels
  | bracket =>
    simp only [pop]
    simp only [push_bracket_self, unpair, Option.map_some]
    congr 2
    simp only [push]; levels
  | eraser => exact p.elim

/-- A level a node pops is the mark of its name and of a port on a stack. -/
theorem popMark_eq_some {name : Name} {level rest : Level} {p : Bool}
    (popped : popMark name level = some (p, rest)) :
    level = .port name p :: rest := by
  cases level with
  | nil => simp [popMark] at popped
  | cons mark tail =>
    cases mark with
    | pair low high => simp [popMark] at popped
    | port name' right =>
      simp only [popMark] at popped
      split at popped
      · simp only [Option.some.injEq, Prod.mk.injEq] at popped
        obtain ⟨rfl, rfl⟩ := popped
        subst_vars
        rfl
      · simp at popped

/-- A level a bracket unpacks is the pair of two levels, alone. -/
theorem unpair_eq_some {level low high : Level}
    (unpaired : unpair level = some (low, high)) :
    level = [.pair low high] := by
  cases level with
  | nil => simp [unpair] at unpaired
  | cons mark tail =>
    cases mark with
    | port name right => simp [unpair] at unpaired
    | pair low' high' =>
      cases tail with
      | cons mark' tail' => simp [unpair] at unpaired
      | nil =>
        simp only [unpair, Option.some.injEq, Prod.mk.injEq] at unpaired
        obtain ⟨rfl, rfl⟩ := unpaired
        rfl

/-- A token popped by an agent is pushed back by it to the context it had: an
agent is a partial bijection on contexts. -/
theorem push_pop {s : Shape} {i : Nat} {p : s.Port} {c c' : Context}
    (popped : pop s i c = some (p, c')) : push s i p c' = c := by
  cases s with
  | node name =>
    simp only [pop] at popped
    cases mark : popMark name (c i) with
    | none => simp [mark] at popped
    | some found =>
      obtain ⟨q, rest⟩ := found
      have level := popMark_eq_some mark
      simp only [mark, Option.map_some, Option.some.injEq, Prod.mk.injEq]
        at popped
      obtain ⟨rfl, rfl⟩ := popped
      simp only [push]; levels
  | croissant =>
    simp only [pop] at popped
    split at popped
    · rename_i empty
      have level : c i = [] := List.isEmpty_iff.mp empty
      simp only [Option.some.injEq, Prod.mk.injEq] at popped
      obtain ⟨-, rfl⟩ := popped
      simp only [push]; levels
    · simp at popped
  | bracket =>
    simp only [pop] at popped
    cases pair : unpair (c i) with
    | none => simp [pair] at popped
    | some found =>
      obtain ⟨low, high⟩ := found
      have level := unpair_eq_some pair
      simp only [pair, Option.map_some, Option.some.injEq, Prod.mk.injEq]
        at popped
      obtain ⟨-, rfl⟩ := popped
      simp only [push]; levels
  | eraser => exact p.elim

/-- The level `j` of a context that an agent of another level pushed is the
level of the context it had that `lift` says. -/
theorem push_apply (s : Shape) {i j : Nat} (h : i ≠ j) (p : s.Port)
    (c : Context) : push s i p c j = c (lift s i j) := by
  cases s with
  | eraser => exact p.elim
  | _ => simp only [push, lift, shift]; levels

/-- Pushing by an agent commutes with replacing a level other than its own,
the level it lifts to once pushed. -/
theorem push_set (s : Shape) {i j : Nat} (h : i ≠ j) (p : s.Port)
    (c : Context) (level : Level) :
    (push s i p c).set j level = push s i p (c.set (lift s i j) level) := by
  cases s with
  | eraser => exact p.elim
  | _ =>
    rcases Nat.lt_or_gt_of_ne h with lt | gt
    · simp only [push, lift, shift, lt, ↓reduceIte]; levels
    · have : ¬ i < j := Nat.lt_asymm gt
      simp only [push, lift, this, ↓reduceIte]; levels

/-- Pushing by an agent commutes with a croissant of another level removing
its level, each lifting the other. -/
theorem push_remove (s : Shape) {i j : Nat} (h : i ≠ j) (p : s.Port)
    (c : Context) :
    (push s i p c).remove j
      = push s (lift .croissant j i) p (c.remove (lift s i j)) := by
  cases s with
  | eraser => exact p.elim
  | _ =>
    rcases Nat.lt_or_gt_of_ne h with lt | gt
    · have : ¬ j < i := Nat.lt_asymm lt
      simp only [push, lift, shift, lt, this, ↓reduceIte]; levels
    · have : ¬ i < j := Nat.lt_asymm gt
      simp only [push, lift, shift, gt, this, ↓reduceIte]; levels

set_option maxHeartbeats 1000000 in
/-- Pushing by an agent commutes with a bracket of another level unpacking
its level, each lifting the other. -/
theorem push_insert (s : Shape) {i j : Nat} (h : i ≠ j) (p : s.Port)
    (c : Context) (low high : Level) :
    ((push s i p c).set j high).insert j low
      = push s (lift .bracket j i) p
        ((c.set (lift s i j) high).insert (lift s i j) low) := by
  cases s with
  | eraser => exact p.elim
  | _ =>
    rcases Nat.lt_or_gt_of_ne h with lt | gt
    · have : ¬ j < i := Nat.lt_asymm lt
      simp only [push, lift, shift, lt, this, ↓reduceIte]; levels
    · have : ¬ i < j := Nat.lt_asymm gt
      simp only [push, lift, shift, gt, this, ↓reduceIte]; levels

/-- Two agents of different levels commute: a token pushed by the first then
popped by the second is popped by a copy of the second then pushed by a copy
of the first, the lower one having changed the level of the other. -/
theorem pop_push_comm (s t : Shape) {i j : Nat} (h : i ≠ j) (p : s.Port)
    (c : Context) :
    pop t j (push s i p c)
      = (pop t (lift s i j) c).map
        fun (q, c') => (q, push s (lift t j i) p c') := by
  have read := push_apply s h p c
  cases t with
  | eraser => rfl
  | node name =>
    have level : lift (.node name) j i = i := by simp [lift, shift]
    simp only [pop, read, Option.map_map, level]
    cases popMark name (c (lift s i j)) with
    | none => rfl
    | some popped =>
      simp only [Option.map_some, Function.comp, push_set s h]
  | croissant =>
    simp only [pop, read]
    split
    · simp only [Option.map_some, push_remove s h]
    · rfl
  | bracket =>
    simp only [pop, read, Option.map_map]
    cases unpair (c (lift s i j)) with
    | none => rfl
    | some popped =>
      simp only [Option.map_some, Function.comp, push_insert s h]

/-- Two agents of the same level and of different shapes stop every token. -/
theorem pop_push_stuck {s t : Shape} (h : s ≠ t) (i : Nat) (p : s.Port)
    (c : Context) : pop t i (push s i p c) = none := by
  cases s with
  | eraser => exact p.elim
  | node name =>
    cases t with
    | node name' =>
      have : name ≠ name' := fun eq => h (congrArg _ eq)
      simp [pop, push_node_self, popMark, this]
    | croissant => simp [pop, push_node_self]
    | bracket => simp [pop, push_node_self, unpair]
    | eraser => rfl
  | croissant =>
    cases t with
    | node name => simp [pop, push_croissant_self, popMark]
    | croissant => exact absurd rfl h
    | bracket => simp [pop, push_croissant_self, unpair]
    | eraser => rfl
  | bracket =>
    cases t with
    | node name => simp [pop, push_bracket_self, popMark]
    | croissant => simp [pop, push_bracket_self]
    | bracket => exact absurd rfl h
    | eraser => rfl

/-- The execution of an active pair: a token enters an auxiliary port of an
agent of shape `s` at the level `i` with a context, and exits through one of
the agent of shape `t` at the level `j` it meets on its principal port. -/
def redex (s t : Shape) (i j : Nat) (token : s.Port × Context) :
    Option (t.Port × Context) :=
  pop t j (push s i token.1 token.2)

/-- The execution of the net two agents of different levels commute to: a
copy of the second on each auxiliary port of the first, then a copy of the
first on each auxiliary port of the second, each lifted by the other. -/
def commuted (s t : Shape) (i j : Nat) (token : s.Port × Context) :
    Option (t.Port × Context) :=
  (pop t (lift s i j) token.2).map
    fun (q, c) => (q, push s (lift t j i) token.1 c)

end DisCoLean.Interaction
