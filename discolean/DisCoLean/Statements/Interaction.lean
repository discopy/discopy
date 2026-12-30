import DisCoLean.Interaction

/-!
# What is proved of Lamping's algorithm

The execution of a sharing graph is the partial function its tokens compute:
a token carries a `Context`, a stack of marks for each level, an agent pushes
the context of a token that enters one of its auxiliary ports and pops that
of one entering its principal port. An active pair is two agents that meet on
their principal ports, and `redex` is its execution, from an auxiliary port
of one to an auxiliary port of the other.

Each rule of `discopy.interaction.lamping` rewrites an active pair to a net
with the same execution: `annihilation` for two agents of the same shape and
level, `commutation` for two of different levels, each rule in both
directions, the pair being symmetric. Two agents of the same level and of
different shapes have no rule, and `stuck` says no token gets through them.
`partial_bijection` is the converse of `annihilation`.

What is not proved here: that the execution of a net is that of its parts
wired together, which the Python has by construction, `Execution` being a
functor into the `Int` of partial functions, so that a rule which keeps the
execution of a pair keeps that of any net the pair is in, that `commuted` is
the execution of the net of copies `discopy.interaction.commute` builds,
which is read off its wiring, and that the readback of the sharing graph of
a term is its beta normal form, which `test/interaction.py` checks on random
terms. The definitions are restated by `rfl`, and `Audit.lean` covers this
file. The Python counterpart is `discopy.interaction.Context`, and no theorem
here is about it.
-/

namespace DisCoLean.Statements.Interaction

open _root_.DisCoLean.Interaction

/-! ## Definitions -/

/-- A context with one level replaced, with a level added below the level
`i`, those from `i` on going one up, and without its level `i`, those above
going one down. -/
theorem context_def (c : Context) (i : Nat) (level : Level) :
    c.set i level = (fun n => if n = i then level else c n)
    ∧ c.insert i level
        = (fun n => if n < i then c n else if n = i then level else c (n - 1))
    ∧ c.remove i = (fun n => if n < i then c n else c (n + 1)) :=
  ⟨rfl, rfl, rfl⟩

/-- A node, i.e. an abstraction, an application or a fan, pushes the mark of
its name and of the port on its level, a croissant adds an empty level below
its own, and a bracket packs its level and the next into one mark. -/
theorem push_def (name : Name) (i : Nat) (p : Bool) (c : Context) :
    push (.node name) i p c = c.set i (.port name p :: c i)
    ∧ push .croissant i () c = c.insert i []
    ∧ push .bracket i () c
        = (c.remove i).set i [.pair (c i) (c (i + 1))] :=
  ⟨rfl, rfl, rfl⟩

/-- A node pops the mark of its name on top of its level, a croissant
removes its level if it is empty, a bracket unpacks the pair that is alone on
its level, and an eraser stops every token. -/
theorem pop_def (name : Name) (i : Nat) (c : Context) :
    pop (.node name) i c
        = (popMark name (c i)).map (fun (p, level) => (p, c.set i level))
    ∧ pop .croissant i c
        = (if (c i).isEmpty then some ((), c.remove i) else none)
    ∧ pop .bracket i c
        = (unpair (c i)).map
          (fun (low, high) => ((), (c.set i high).insert i low))
    ∧ pop .eraser i c = none :=
  ⟨rfl, rfl, rfl, rfl⟩

/-- The mark a node pops and the pair a bracket unpacks. -/
theorem popMark_def (name name' : Name) (p : Bool) (level low high : Level) :
    popMark name (.port name' p :: level)
        = (if name' = name then some (p, level) else none)
    ∧ popMark name [] = none
    ∧ popMark name (.pair low high :: level) = none
    ∧ unpair [.pair low high] = some (low, high)
    ∧ unpair [] = none :=
  ⟨rfl, rfl, rfl, rfl, rfl⟩

/-- An agent above a croissant goes one level down when it crosses it, one
above a bracket one level up, and any other keeps its level. -/
theorem lift_def (name : Name) (i j : Nat) :
    lift .croissant i j = (if i < j then j - 1 else j)
    ∧ lift .bracket i j = (if i < j then j + 1 else j)
    ∧ lift (.node name) i j = j
    ∧ lift .eraser i j = j := by
  refine ⟨rfl, rfl, ?_, ?_⟩ <;> simp [lift, shift]

/-- The execution of an active pair, and of the net it commutes to. -/
theorem redex_def (s t : Shape) (i j : Nat) (p : s.Port) (c : Context) :
    redex s t i j (p, c) = pop t j (push s i p c)
    ∧ commuted s t i j (p, c)
        = (pop t (lift s i j) c).map
          (fun (q, c') => (q, push s (lift t j i) p c')) :=
  ⟨rfl, rfl⟩

/-! ## Theorems -/

/-- Two agents of the same shape and level annihilate: every token goes
through the pair by the port it entered, with the context it had. The beta
rule is the case of an abstraction and an application. -/
theorem annihilation (s : Shape) (i : Nat) : redex s s i i = some :=
  funext fun (p, c) => pop_push s i p c

/-- Two agents of different levels commute: the pair and the net of their
copies, each lifted by the other, send every token the same way. -/
theorem commutation (s t : Shape) {i j : Nat} (h : i ≠ j) :
    redex s t i j = commuted s t i j :=
  funext fun (p, c) => pop_push_comm s t h p c

/-- Without croissants and brackets no level changes: two nodes of different
levels commute as they are, e.g. two fans indexed by their level. -/
theorem commutation_nodes (name name' : Name) {i j : Nat} (h : i ≠ j)
    (p : Bool) (c : Context) :
    pop (.node name') j (push (.node name) i p c)
      = (pop (.node name') j c).map
        fun (q, c') => (q, push (.node name) i p c') := by
  have comm := pop_push_comm (.node name) (.node name') h p c
  simpa [lift, shift] using comm

/-- Two agents of the same level and of different shapes stop every token,
and Lamping's algorithm has no rule for them. -/
theorem stuck {s t : Shape} (h : s ≠ t) (i : Nat) :
    redex s t i i = fun _ => none :=
  funext fun (p, c) => pop_push_stuck h i p c

/-- An agent is a partial bijection on contexts: it pushes back what it
popped. -/
theorem partial_bijection {s : Shape} {i : Nat} {p : s.Port}
    {c c' : Context} (popped : pop s i c = some (p, c')) :
    push s i p c' = c :=
  push_pop popped

end DisCoLean.Statements.Interaction
