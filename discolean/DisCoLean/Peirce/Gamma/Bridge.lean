import DisCoLean.Peirce.Gamma.Bisimulation
import DisCoLean.Peirce.Gamma.Laws

/-!
# The bridge law is incomplete for its frame condition

The law `desire_belief_possibility`, `□_d a ≲ □_b ◇_p a`, is sound for the
Kripke models where a world that the belief reaches shares, by the
possibility, a world with those that the desire reaches, `Kripke.Obeys`. With
a constant domain its laws do not derive all that holds in these models,
`bridge_incomplete`, whether or not belief is KD45 and desire KD.

With two predicates `Q` and `A`, the inclusion of `premise` in `conclusion`,

  `∀z (□_d Q z ∨ □_b □_p A z)  ≲  □_b ◇_p ∀z (Q z ∨ A z)`,

holds in every model that obeys the bridge, `valid`: the shared world holds
`Q z` or `A z` for each `z`. It is not derived, since it fails in a model
where every instance of the law holds, `model_satisfies`. Its individuals are
the numbers. The desire reaches, from the root, the worlds `left k j`, where
`Q` is the even numbers, and the possibility reaches, from the world `mid`
that the belief reaches, the worlds `right k j`, where `A` is the odd ones
and `Q` fails of the even number `2 * j`. The exchange of `2 * k + 1` and
`2 * j` sends `left k j` to `right k j`, `left_right`, so what holds at every
`left k j`, of numbers below `k` and `j`, holds at some `right k j`: the law
holds, of each diagram, with no world shared.

The obstacle is that of the Barcan formula with convergence: Cresswell,
"Incompleteness and the Barcan formula", Journal of Philosophical Logic 24
(1995), doi:10.1007/BF01048353.
-/

namespace DisCoLean.Peirce.Gamma.Bridge

open Beta (Colour)

/-- The three relations of the bridge. -/
inductive Mod
  | desire
  | belief
  | possibility

/-- The signature of the counterexample: two predicates of one individual,
`Q` for `true` and `A` for `false`, and three relations of no agent. -/
abbrev sig : Signature where
  Box := Bool
  dom _ := 1
  cod _ := 0
  Rel := Mod
  agents _ := 0

/-- The frame of the bridge, alone or, when `full`, with belief KD45 and
desire KD. -/
def frame (full : Bool) : Frame sig where
  serial r := full = true ∧ (r = .belief ∨ r = .desire)
  transitive r := full = true ∧ r = .belief
  euclidean r := full = true ∧ r = .belief
  bridge d b p := d = .desire ∧ b = .belief ∧ p = .possibility
  trust _ _ _ := False

/-! ## The inclusion -/

/-- The predicate of a box. -/
def pred (B : Bool) : Diagram sig 1 0 := .gen .white (.box B)

/-- The disjunction of two predicates. -/
def or (a b : Diagram sig 1 0) : Diagram sig 1 0 := (Diagram.conj a.neg b.neg).neg

/-- The universal closure of a predicate. -/
def all (a : Diagram sig 1 0) : Diagram sig 0 0 := .comp .black (.gen .black .start) a

/-- The necessity of a predicate of `n` individuals, by a relation of no
agent. -/
def box (r : Mod) {n} (a : Diagram sig n 0) : Diagram sig n 0 :=
  (Diagram.necessary r a).cast (Nat.zero_add n) rfl

/-- The possibility of a predicate. -/
def dia (r : Mod) {n} (a : Diagram sig n 0) : Diagram sig n 0 :=
  (Diagram.possible r a).cast (Nat.zero_add n) rfl

/-- `∀z (□_d Q z ∨ □_b □_p A z)`. -/
def premise : Diagram sig 0 0 :=
  all (or (box .desire (pred true)) (box .belief (box .possibility (pred false))))

/-- `□_b ◇_p ∀z (Q z ∨ A z)`. -/
def conclusion : Diagram sig 0 0 :=
  box .belief (dia .possibility (all (or (pred true) (pred false))))

variable {K : Kripke sig}

theorem eval_pred (B : Bool) (w : K.W) (xs ys : List K.D) :
    K.eval (pred B) w xs ys ↔ K.I w B xs ys := Iff.rfl

theorem eval_or (a b : Diagram sig 1 0) (w : K.W) (x : K.D) :
    K.eval (or a b) w [x] [] ↔ K.eval a w [x] [] ∨ K.eval b w [x] [] := by
  rw [or, Kripke.eval_neg, Kripke.eval_conj _ _ w [x] [] rfl rfl, Kripke.eval_neg,
    Kripke.eval_neg]
  tauto

theorem eval_all (a : Diagram sig 1 0) (w : K.W) :
    K.eval (all a) w [] [] ↔ ∀ x, K.eval a w [x] [] := by
  show (∀ ys : List K.D, ys.length = 1 → (¬ ∃ x, ([] : List K.D) = [] ∧ ys = [x])
    ∨ K.eval a w ys []) ↔ _
  constructor
  · intro h x
    exact (h [x] rfl).resolve_left fun hn => hn ⟨x, rfl, rfl⟩
  · intro h ys hl
    obtain ⟨x, rfl⟩ := List.length_eq_one_iff.1 hl
    exact .inr (h x)

theorem eval_box (r : Mod) {n} (a : Diagram sig n 0) (w : K.W) (xs ys : List K.D) :
    K.eval (box r a) w xs ys ↔ ∀ v, K.R r w [] v → K.eval a v xs ys := by
  rw [box, Kripke.eval_cast]
  exact Iff.rfl

theorem eval_dia (r : Mod) {n} (a : Diagram sig n 0) (w : K.W) (xs ys : List K.D) :
    K.eval (dia r a) w xs ys ↔ ∃ v, K.R r w [] v ∧ K.eval a v xs ys := by
  rw [dia, Kripke.eval_cast, Kripke.eval_possible]
  exact Iff.rfl

/-- The inclusion holds in every Kripke model that obeys the bridge: the
world that a belief shares with the desires holds `Q` or `A` of each
individual. -/
theorem valid (full : Bool) : premise ⊨[frame full] conclusion := by
  intro K hK w xs ys hx hy h
  obtain rfl := List.length_eq_zero_iff.1 hx
  obtain rfl := List.length_eq_zero_iff.1 hy
  rw [conclusion, eval_box]
  intro v hv
  obtain ⟨u, hd, hp⟩ := hK.bridge .desire .belief .possibility ⟨rfl, rfl, rfl⟩ w [] v hv
  refine (eval_dia _ _ v [] []).2 ⟨u, hp, (eval_all _ u).2 fun x => (eval_or _ _ u x).2 ?_⟩
  refine ((eval_or _ _ w x).1 ((eval_all _ w).1 h x)).imp (fun hq => ?_) fun ha => ?_
  · exact (eval_box _ _ w [x] []).1 hq u hd
  · exact (eval_box _ _ v [x] []).1 ((eval_box _ _ w [x] []).1 ha v hv) u hp

/-! ## The model -/

/-- The worlds of the model. -/
inductive World
  | root
  | mid
  | left (k j : ℕ)
  | right (k j : ℕ)

/-- The exchange of the odd number `2 * k + 1` and the even number `2 * j`. -/
def exchange (k j : ℕ) : ℕ ≃ ℕ := Equiv.swap (2 * k + 1) (2 * j)

/-- The two predicates at a world: at `left k j`, `Q` is the even numbers and
`A` the odd ones exchanged, and at `right k j` the other way round. -/
def holds : World → Bool → ℕ → Prop
  | .left _ _, true, x => Even x
  | .left k j, false, x => Odd (exchange k j x)
  | .right k j, true, x => Even (exchange k j x)
  | .right _ _, false, x => Odd x
  | _, _, _ => False

/-- The relations of the model: the desire reaches every `left` from the root
and every `right` from `mid`, the belief reaches `mid` from the root and from
itself, the possibility reaches every `right` from `mid`, and each of the
three reaches a `left` or a `right` from itself alone. -/
def reaches : Mod → World → World → Prop
  | .desire, .root, .left _ _ => True
  | .desire, .mid, .right _ _ => True
  | .belief, .root, .mid => True
  | .belief, .mid, .mid => True
  | .possibility, .mid, .right _ _ => True
  | _, .left k j, .left k' j' => k = k' ∧ j = j'
  | _, .right k j, .right k' j' => k = k' ∧ j = j'
  | _, _, _ => False

/-- The model: the individuals are the numbers. -/
def model : Kripke sig where
  W := World
  D := ℕ
  R r w _ v := reaches r w v
  I w B xs _ := ∃ x, xs = [x] ∧ holds w B x

/-- A diagram reads at `left k j` as it does at `right k j`, the two numbers
exchanged. -/
theorem left_right (k j : ℕ) {n m} (a : Diagram sig n m) (xs ys : List ℕ) :
    model.eval a (.left k j) xs ys
      ↔ model.eval a (.right k j) (xs.map (exchange k j)) (ys.map (exchange k j)) := by
  refine Kripke.eval_bisimulation (K := model) (K' := model) (exchange k j)
    (fun w w' => w = .left k j ∧ w' = .right k j) ?_ ?_ ?_ a _ _ ⟨rfl, rfl⟩ xs ys
  · rintro _ _ ⟨rfl, rfl⟩ B xs ys
    constructor
    · rintro ⟨x, rfl, h⟩
      refine ⟨exchange k j x, rfl, ?_⟩
      cases B <;> simpa [holds, exchange] using h
    · rintro ⟨x, hx, h⟩
      refine ⟨(exchange k j).symm x, (map_eq_iff _).1 hx, ?_⟩
      cases B <;> simpa [holds, exchange] using h
  · rintro _ _ ⟨rfl, rfl⟩ r as v hv
    refine ⟨.right k j, ?_, ?_, rfl⟩
    · cases r <;> exact ⟨rfl, rfl⟩
    · cases v <;> cases r <;> simp_all [model, reaches]
  · rintro _ _ ⟨rfl, rfl⟩ r as v' hv
    refine ⟨.left k j, ?_, rfl, ?_⟩
    · cases r <;> exact ⟨rfl, rfl⟩
    · cases v' <;> cases r <;> simp_all [model, reaches]

/-- A bound on a list of numbers. -/
theorem exists_bound : ∀ l : List ℕ, ∃ N, ∀ x ∈ l, x < N
  | [] => ⟨0, by simp⟩
  | a :: l => by
    obtain ⟨N, hN⟩ := exists_bound l
    refine ⟨max (a + 1) N, fun x hx => ?_⟩
    rcases List.mem_cons.1 hx with rfl | hx
    · omega
    · have := hN x hx
      omega

/-- What holds at every `left`, of some numbers, holds of them at some
`right`: one that exchanges two numbers greater than them all. -/
theorem exists_right {n m} (a : Diagram sig n m) (xs ys : List ℕ)
    (h : ∀ k j, model.eval a (.left k j) xs ys) : ∃ k j, model.eval a (.right k j) xs ys := by
  obtain ⟨N, hN⟩ := exists_bound (xs ++ ys)
  have hfix : ∀ l : List ℕ, (∀ x ∈ l, x < N) → l.map (exchange N N) = l := fun l hl => by
    conv_rhs => rw [← List.map_id l]
    refine List.map_congr_left fun x hx => ?_
    have := hl x hx
    exact Equiv.swap_apply_of_ne_of_ne (by omega) (by omega)
  exact ⟨N, N, Eq.mp (congrArg₂ (model.eval a (.right N N))
    (hfix xs fun x hx => hN x (List.mem_append_left _ hx))
    (hfix ys fun x hx => hN x (List.mem_append_right _ hx))) ((left_right N N a xs ys).1 (h N N))⟩

/-- Every instance of the law of the bridge holds at every world of the
model, belief is serial, transitive and Euclidean and desire serial: the
model satisfies the frame, though no `left` is a `right`. -/
theorem model_satisfies (full : Bool) : model.Satisfies (frame full) where
  serial := by
    rintro r ⟨-, rfl | rfl⟩ w as -
    · cases w
      exacts [⟨.mid, trivial⟩, ⟨.mid, trivial⟩, ⟨.left _ _, rfl, rfl⟩, ⟨.right _ _, rfl, rfl⟩]
    · cases w
      exacts [⟨.left 0 0, trivial⟩, ⟨.right 0 0, trivial⟩, ⟨.left _ _, rfl, rfl⟩,
        ⟨.right _ _, rfl, rfl⟩]
  transitive := by
    rintro r ⟨-, rfl⟩ w as v u h1 h2
    cases w <;> cases v <;> cases u <;> simp_all [model, reaches]
  euclidean := by
    rintro r ⟨-, rfl⟩ w as v u h1 h2
    cases w <;> cases v <;> cases u <;> simp_all [model, reaches]
  trust _ _ _ h := h.elim
  bridge := by
    rintro d b p ⟨rfl, rfl, rfl⟩ hb hp n m a w xs ys hx hy h
    rw [Kripke.eval_cast]
    have hd : ∀ u, reaches .desire w u → model.eval a u xs ys := h
    show ∀ v, reaches .belief w v → model.eval (Diagram.possible (S := sig) Mod.possibility a) v xs ys
    intro v hv
    refine (Kripke.eval_possible _ a v xs ys).2 ?_
    show ∃ u, reaches .possibility v u ∧ model.eval a u xs ys
    cases w with
    | root =>
      cases v <;> try exact hv.elim
      obtain ⟨k, j, hkj⟩ := exists_right a xs ys fun k j => hd (.left k j) trivial
      exact ⟨.right k j, trivial, hkj⟩
    | mid =>
      cases v <;> try exact hv.elim
      exact ⟨.right 0 0, trivial, hd (.right 0 0) trivial⟩
    | left k j =>
      cases v <;> try exact hv.elim
      obtain ⟨rfl, rfl⟩ := hv
      exact ⟨.left k j, ⟨rfl, rfl⟩, hd (.left k j) ⟨rfl, rfl⟩⟩
    | right k j =>
      cases v <;> try exact hv.elim
      obtain ⟨rfl, rfl⟩ := hv
      exact ⟨.right k j, ⟨rfl, rfl⟩, hd (.right k j) ⟨rfl, rfl⟩⟩

/-- The premise holds at the root: the desire reaches worlds where `Q` is the
even numbers, and the belief, then the possibility, worlds where `A` is the
odd ones. -/
theorem eval_premise : model.eval premise .root [] [] := by
  refine (eval_all _ _).2 fun x => (eval_or _ _ _ x).2 ?_
  rcases Nat.even_or_odd x with hx | hx
  · refine .inl ((eval_box _ _ _ _ _).2 fun v hv => ?_)
    cases v <;> try exact (hv : False).elim
    exact ⟨x, rfl, hx⟩
  · refine .inr ((eval_box _ _ _ _ _).2 fun v hv => (eval_box _ _ _ _ _).2 fun u hu => ?_)
    cases v <;> try exact (hv : False).elim
    cases u <;> try exact (hu : False).elim
    exact ⟨x, rfl, hx⟩

/-- The conclusion fails at the root: at `right k j`, neither `Q` nor `A`
holds of `2 * j`. -/
theorem not_eval_conclusion : ¬ model.eval conclusion .root [] [] := by
  intro h
  obtain ⟨u, hu, hall⟩ := (eval_dia _ _ _ _ _).1 ((eval_box _ _ _ _ _).1 h .mid trivial)
  cases u <;> try exact (hu : False).elim
  rename_i k j
  rcases (eval_or _ _ _ _).1 ((eval_all _ _).1 hall (2 * j)) with ⟨x, hx, hq⟩ | ⟨x, hx, ha⟩
  · obtain rfl : 2 * j = x := (List.cons.inj hx).1
    simp [holds, exchange] at hq
  · obtain rfl : 2 * j = x := (List.cons.inj hx).1
    exact (Nat.not_odd_iff_even.2 ⟨j, by omega⟩) ha

/-- **The bridge law is incomplete** for its frame condition, alone or with
belief KD45 and desire KD: an inclusion holds at every world of every Kripke
model with a constant domain that obeys the frame, and the laws of the frame
do not derive it. -/
theorem _root_.DisCoLean.Peirce.Gamma.bridge_incomplete (full : Bool) :
    (premise ⊨[frame full] conclusion) ∧ ¬ (premise ≲[frame full] conclusion) :=
  ⟨valid full, fun h => not_eval_conclusion
    (h.consequence model (model_satisfies full) .root [] [] rfl rfl eval_premise)⟩

end DisCoLean.Peirce.Gamma.Bridge
