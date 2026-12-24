/-!
# The context semantics of Lamping's algorithm

A model of `discopy.interaction.Context` and of the levels of
`discopy.interaction.lamping`, the interaction system of Gonthier, Abadi and
Lévy. A context is a bus of wires, one stack of marks for each level. An agent
of a level acts on that level: an abstraction, an application or a fan pushes
and pops a mark, a croissant adds an empty level below its own and removes it,
a bracket packs its level and the next into one mark and unpacks it. A token
that enters an auxiliary port of an agent is pushed, one that enters its
principal port is popped, and stops there if it cannot be.

A context of the Python is a tuple of levels with every level beyond the last
empty, here a function from the levels, and the top of a stack is its head.
-/

namespace DisCoLean.Interaction

/-- What a mark is named after: an abstraction or an application, which are of
one kind, or a fan. -/
inductive Name where
  | lam
  | fan
  deriving DecidableEq

/-- A mark on a level: the auxiliary port a token entered an abstraction, an
application or a fan through, or the two levels a bracket packed. -/
inductive Mark where
  | port (name : Name) (right : Bool)
  | pair (low high : List Mark)

/-- A level of a context, a stack of marks with its top first. -/
abbrev Level := List Mark

/-- A context: the stack of each level. -/
abbrev Context := Nat → Level

/-- The shape of an agent: an abstraction, an application or a fan by its
name, a croissant, a bracket or an eraser. -/
inductive Shape where
  | node (name : Name)
  | croissant
  | bracket
  | eraser
  deriving DecidableEq

/-- The auxiliary ports of an agent: two of a node, one of a croissant and of
a bracket, none of an eraser. -/
abbrev Shape.Port : Shape → Type
  | node _ => Bool
  | croissant => Unit
  | bracket => Unit
  | eraser => Empty

/-- A context with one level replaced. -/
def Context.set (c : Context) (i : Nat) (level : Level) : Context :=
  fun n => if n = i then level else c n

/-- A context with a level added below the level `i`, those from `i` on going
one up: what a croissant pushes with the empty level. -/
def Context.insert (c : Context) (i : Nat) (level : Level) : Context :=
  fun n => if n < i then c n else if n = i then level else c (n - 1)

/-- A context without its level `i`, those above going one down: what a
croissant pops. -/
def Context.remove (c : Context) (i : Nat) : Context :=
  fun n => if n < i then c n else c (n + 1)

/-- The context a token has once it entered an auxiliary port of an agent of
a shape and a level. -/
def push : (s : Shape) → Nat → s.Port → Context → Context
  | .node name, i, p, c => c.set i (.port name p :: c i)
  | .croissant, i, _, c => c.insert i []
  | .bracket, i, _, c => (c.remove i).set i [.pair (c i) (c (i + 1))]
  | .eraser, _, p, _ => p.elim

/-- The port and the stack under the mark of a name on top of a level. -/
def popMark (name : Name) : Level → Option (Bool × Level)
  | .port name' p :: level => if name' = name then some (p, level) else none
  | _ => none

/-- The two levels a bracket packed, when their pair is alone on a level. -/
def unpair : Level → Option (Level × Level)
  | [.pair low high] => some (low, high)
  | _ => none

/-- The auxiliary port a token exits through, and its context, once it
entered the principal port of an agent of a shape and a level, or `none` when
it stops there. -/
def pop : (s : Shape) → Nat → Context → Option (s.Port × Context)
  | .node name, i, c =>
    (popMark name (c i)).map fun (p, level) => (p, c.set i level)
  | .croissant, i, c => if (c i).isEmpty then some ((), c.remove i) else none
  | .bracket, i, c =>
    (unpair (c i)).map fun (low, high) => ((), (c.set i high).insert i low)
  | .eraser, _, _ => none

/-- What an agent of a shape adds to the level of an agent above its own that
crosses it, `discopy.interaction.LEVELS`: a croissant takes it one level down
and a bracket one level up. -/
def shift : Shape → Nat → Nat
  | .croissant, j => j - 1
  | .bracket, j => j + 1
  | _, j => j

/-- The level `j` of an agent once it crossed one of a shape at the level `i`,
`discopy.interaction.lift`. -/
def lift (s : Shape) (i j : Nat) : Nat :=
  if i < j then shift s j else j

end DisCoLean.Interaction
