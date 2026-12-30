import DisCoLean.Peirce.Gamma.Completeness
import DisCoLean.Peirce.Gamma.Tell

/-!
# The theory of agents

The signature and the frames of `gamma.Model` and `gamma.EventModel`, as of
rel-int/discopy-next#1123, #1134 and #1137: belief, desire and obligation of
one agent, necessity of none, requests and tellings of two, a box `T` saying
who is truthful and a box `Trusted` of two agents, the second trusting the
first as in the Python, beside any other boxes.

* `deontic events` is the frame of obligation and trust: obligation is KD,
  `obligation_consistency`, and a trusted request is an obligation,
  `trusted_request`, as is, when a telling is an event, a trusted telling,
  `trusted_telling`. A Kripke model obeys it when obligation is serial and
  the worlds that the obligation of an agent reaches are among those that
  each request, or telling, of one it trusts does, `obeys_deontic`, and its
  laws are complete for these models, `deontic_complete`.
* `frame events` adds belief KD45, desire KD and the bridge
  `desire_belief_possibility`: its laws are complete for the Kripke models
  that satisfy it, in which the law of the bridge holds, `agents_complete`,
  and not for those that obey the condition of the bridge,
  `bridge_incomplete`.
-/

namespace DisCoLean.Peirce.Gamma.Agents

/-- The accessibility relations of `gamma.Model`. -/
inductive Mod
  | believe
  | desire
  | necessary
  | should
  | request
  | tell
  deriving Countable

/-- The boxes: who is truthful, `T`, of one agent, trust, `Trusted`, of two
agents, the second trusting the first, and any others. -/
inductive Pred (B : Type)
  | truthful
  | trusted
  | other (b : B)
  deriving Countable

variable {B : Type} {dom cod : B → ℕ}

/-- The signature of `gamma.Model` on the boxes `B`. -/
abbrev sig (dom cod : B → ℕ) : Signature where
  Box := Pred B
  dom
    | .truthful => 1
    | .trusted => 2
    | .other b => dom b
  cod
    | .other b => cod b
    | _ => 0
  Rel := Mod
  agents
    | .necessary => 0
    | .request => 2
    | .tell => 2
    | _ => 1

/-- The frame of obligation and trust: obligation is serial, and a trusted
request is an obligation, as is a trusted telling when tellings are
`events`. -/
def deontic (events : Bool) : Frame (sig dom cod) where
  serial r := r = .should
  transitive _ := False
  euclidean _ := False
  bridge _ _ _ := False
  trust t q o := t = .trusted ∧ o = .should ∧ (q = .request ∨ (events = true ∧ q = .tell))

/-- The frame of `gamma.Model`, or of `gamma.EventModel` when tellings are
`events`: belief is KD45, desire and obligation KD, what is desired is
believed possible and a trusted request is an obligation. -/
def frame (events : Bool) : Frame (sig dom cod) where
  serial r := r = .believe ∨ r = .desire ∨ r = .should
  transitive r := r = .believe
  euclidean r := r = .believe
  bridge d b p := d = .desire ∧ b = .believe ∧ p = .necessary
  trust := (deontic events).trust

/-- A Kripke model obeys the frame of obligation and trust when obligation is
serial and, where an agent `s` trusts an agent `r`, the worlds that the
obligation of `s` reaches are among those that the request of `r` to `s`
does, and the telling of `r` to `s` when tellings are events. -/
theorem obeys_deontic (events : Bool) (K : Kripke (sig dom cod)) :
    K.Obeys (deontic events) ↔
      (∀ w s, ∃ v, K.R .should w [s] v)
      ∧ (∀ w r s v, K.I w .trusted [r, s] [] → K.R .should w [s] v → K.R .request w [r, s] v)
      ∧ (events = true → ∀ w r s v, K.I w .trusted [r, s] [] → K.R .should w [s] v →
          K.R .tell w [r, s] v) := by
  constructor
  · intro h
    refine ⟨fun w s => h.serial .should rfl w [s] rfl, fun w r s v ht hs => ?_,
      fun he w r s v ht hs => ?_⟩
    · exact h.trust .trusted .request .should ⟨rfl, rfl, .inl rfl⟩ rfl rfl (Nat.le_succ 1) w
        [r, s] v rfl ht hs
    · exact h.trust .trusted .tell .should ⟨rfl, rfl, .inr ⟨he, rfl⟩⟩ rfl rfl (Nat.le_succ 1) w
        [r, s] v rfl ht hs
  · rintro ⟨h1, h2, h3⟩
    refine ⟨?_, fun _ h => h.elim, fun _ h => h.elim, fun _ _ _ h => h.elim, ?_⟩
    · rintro r rfl w as has
      obtain ⟨s, rfl⟩ := List.length_eq_one_iff.1 has
      exact h1 w s
    · rintro t q o ⟨rfl, rfl, rfl | ⟨he, rfl⟩⟩ - - - w as v has ht hs
      · obtain ⟨r, s, rfl⟩ := List.length_eq_two.1 has
        exact h2 w r s v ht hs
      · obtain ⟨r, s, rfl⟩ := List.length_eq_two.1 has
        exact h3 he w r s v ht hs

/-- **Soundness and completeness of obligation and trust**: the laws of
obligation, KD, and of trusted requests, and of trusted tellings when
tellings are events, derive exactly what holds at every world of every
Kripke model with a constant domain that obeys their frame, for countably
many boxes. -/
theorem deontic_complete [Countable B] (events : Bool) {n m}
    (d e : Diagram (sig dom cod) n m) :
    (d ≲[deontic events] e) ↔ d ⊨[deontic events] e :=
  derives_iff_valid_of_countable (fun _ _ _ h => h) d e

/-- **Soundness and completeness of the theory of agents**: the laws of
`gamma.Model`, or of `gamma.EventModel`, derive exactly what holds at every
world of every Kripke model with a constant domain that satisfies their
frame, in which the law of the bridge holds, for countably many boxes. -/
theorem agents_complete [Countable B] (events : Bool) {n m}
    (d e : Diagram (sig dom cod) n m) :
    (d ≲[frame events] e) ↔ Consequence (frame events) d e :=
  derives_iff_consequence d e

end DisCoLean.Peirce.Gamma.Agents
