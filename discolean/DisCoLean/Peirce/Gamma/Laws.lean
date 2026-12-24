import DisCoLean.Peirce.Gamma.Atoms
import DisCoLean.Peirce.Beta.NPR
import DisCoLean.Peirce.Beta.Products

/-!
# The laws of gamma and their soundness

The laws of `discopy.peirce.gamma`, stated on its own diagrams. `Derives F d
e`, `d ≲[F] e`, is the least precongruence for both compositions, both
tensors and the bubbles, closed under the cut, that holds:

* the laws of NPR with a bubble for a box, `Derives.npr`: a diagram of gamma
  is a diagram of beta whose boxes are the boxes and the bubbles,
  `Diagram.flat`;
* `distribution`, the law K of each relation, `belief_distribution` and
  `desire_distribution` in the Python: if `a` implies `b` necessarily and `a`
  holds necessarily, so does `b`;
* `necessitation`: what is true is necessarily true. With the rule that a
  bubble is monotone, `Derives.bubble`, each relation gives a normal modal
  logic;
* rigidity: a diagram of wires alone, `Wiring`, with no box and no bubble,
  goes through a bubble of possibility, on its inputs, `rigidity_left`, on its
  outputs, `rigidity_right`, and beside it, `rigidity_tensor`. An individual
  is the same at every world and so is the domain: the Barcan formula and its
  converse are the case of the discard, `barcan_derives`, the necessity of
  identity and that of distinctness the cases of the copy and the merge, and
  an agent is a wire like any other;
* the laws of a frame `F`, each for the relations the frame says it holds of:
  `consistency`, the law D of a serial relation, `positive_introspection`,
  the law 4 of a transitive one, `negative_introspection`, the law 5 of a
  Euclidean one, where the agents of the bubble are copied to the bubble
  inside, `desire_belief_possibility`, of three relations: what one desires
  one believes possible, and `trusted_request`, of a box and two relations:
  where the box of trust holds of the agents of a request, what is requested
  is an obligation of the last of them, `trusted_telling` when the request
  is a telling.

The cut exchanges necessity and possibility, `possibility_duality`, by the
definition of `Diagram.neg`, and `Derives.negate` gives each law its dual.

`Valid F d e`, `d ⊨[F] e`, is semantic inclusion at every world of every
Kripke model that obeys the frame, `Kripke.Obeys`, and `soundness` says that
what is derived is valid. The frame `Frame.K` has no law: its models are all
the Kripke models, `valid_K`.
-/

namespace DisCoLean.Peirce.Gamma

open Beta (Colour)

variable {S : Signature}

theorem drop_take_add {α : Type} (xs : List α) (j a : ℕ) :
    (xs.take (j + a)).drop j = (xs.drop j).take a := by
  rw [List.drop_take, Nat.add_sub_cancel_left]

/-! ## Wires -/

/-- A generator of wires: not a box. -/
def Gen.IsWire : {n m : ℕ} → Gen S n m → Prop
  | _, _, .box _ => False
  | _, _, .converse _ => False
  | _, _, _ => True

/-- A diagram of wires alone: no box and no bubble. -/
inductive Wiring : {n m : ℕ} → Diagram S n m → Prop
  | gen {n m} (c : Colour) {g : Gen S n m} : g.IsWire → Wiring (.gen c g)
  | comp {n m k} (c : Colour) {d : Diagram S n m} {e : Diagram S m k} :
      Wiring d → Wiring e → Wiring (.comp c d e)
  | tensor {n m n' m'} (c : Colour) {d : Diagram S n m} {e : Diagram S n' m'} :
      Wiring d → Wiring e → Wiring (.tensor c d e)

namespace Diagram

/-- The agents of a bubble copied, beside `n` wires: the wiring of a bubble
in a bubble of the same agents. -/
def copyAgents (k n : ℕ) : Diagram S (k + n) (k + (k + n)) :=
  unflat ((Beta.Diagram.tensor .white (Beta.Diagram.copies .white k)
    (Beta.Diagram.ids .white n)).cast rfl (Nat.add_assoc k k n))

end Diagram

/-! ## Frames -/

/-- A frame: the laws that each accessibility relation holds, beyond those of
K. `bridge d b p` relates three relations, a desire, a belief and a
possibility of no agent. `trust t q o` relates a box and two relations, a
trust between agents, a request and an obligation: a trusted request is an
obligation. -/
structure Frame (S : Signature) where
  serial : S.Rel → Prop
  transitive : S.Rel → Prop
  euclidean : S.Rel → Prop
  bridge : S.Rel → S.Rel → S.Rel → Prop
  trust : S.Box → S.Rel → S.Rel → Prop

/-- The frame of the modal logic K: no law. -/
def Frame.K : Frame S :=
  ⟨fun _ => False, fun _ => False, fun _ => False, fun _ _ _ => False, fun _ _ _ => False⟩

/-- A Kripke model obeys a frame: its relations have the properties the frame
says, for every tuple of agents. `bridge d b p`: a world that `b` reaches
shares, by `p`, a world with those that `d` reaches,
`gamma.Model.believes_possible`. -/
structure Kripke.Obeys (K : Kripke S) (F : Frame S) : Prop where
  serial : ∀ r, F.serial r → ∀ w as, as.length = S.agents r → ∃ v, K.R r w as v
  transitive : ∀ r, F.transitive r → ∀ w as v u, K.R r w as v → K.R r v as u → K.R r w as u
  euclidean : ∀ r, F.euclidean r → ∀ w as v u, K.R r w as v → K.R r w as u → K.R r v as u
  bridge : ∀ d b p, F.bridge d b p → ∀ w as v, K.R b w as v → ∃ u, K.R d w as u ∧ K.R p v [] u
  trust : ∀ t q o, F.trust t q o → S.dom t = S.agents q → S.cod t = 0 →
    S.agents o ≤ S.agents q → ∀ w as v, as.length = S.agents q → K.I w t as [] →
      K.R o w (as.drop (S.agents q - S.agents o)) v → K.R q w as v

/-- Every Kripke model obeys the frame of K. -/
theorem Kripke.obeys_K (K : Kripke S) : K.Obeys Frame.K :=
  ⟨fun _ h => h.elim, fun _ h => h.elim, fun _ h => h.elim, fun _ _ _ h => h.elim,
    fun _ _ _ h => h.elim⟩

/-- A Kripke model satisfies a frame: its relations are serial, transitive
and Euclidean as the frame says, and the law `desire_belief_possibility` of
each of its bridges holds at every world, of every diagram. A model that
obeys the frame satisfies it, `Kripke.Obeys.satisfies`, and not the other way
round. -/
structure Kripke.Satisfies (K : Kripke S) (F : Frame S) : Prop where
  serial : ∀ r, F.serial r → ∀ w as, as.length = S.agents r → ∃ v, K.R r w as v
  transitive : ∀ r, F.transitive r → ∀ w as v u, K.R r w as v → K.R r v as u → K.R r w as u
  euclidean : ∀ r, F.euclidean r → ∀ w as v u, K.R r w as v → K.R r w as u → K.R r v as u
  bridge : ∀ d b p, F.bridge d b p → ∀ (hb : S.agents b = S.agents d) (hp : S.agents p = 0)
    {n m} (a : Diagram S n m) (w : K.W) (xs ys : List K.D), xs.length = S.agents d + n →
      ys.length = m → K.eval (.necessary d a) w xs ys →
        K.eval ((Diagram.necessary b (.possible p a)).cast (by omega) rfl :
          Diagram S (S.agents d + n) m) w xs ys
  trust : ∀ t q o, F.trust t q o → S.dom t = S.agents q → S.cod t = 0 →
    S.agents o ≤ S.agents q → ∀ w as v, as.length = S.agents q → K.I w t as [] →
      K.R o w (as.drop (S.agents q - S.agents o)) v → K.R q w as v

open Kripke in
/-- A Kripke model that obeys a frame satisfies it: the law of a bridge holds
where a world that the belief reaches shares a world with those that the
desire reaches. -/
theorem Kripke.Obeys.satisfies {K : Kripke S} {F : Frame S} (hK : K.Obeys F) :
    K.Satisfies F where
  serial := hK.serial
  transitive := hK.transitive
  euclidean := hK.euclidean
  trust := hK.trust
  bridge d b p hF hb hp _ _ a w xs ys _ _ h := by
    rw [Kripke.eval_cast]
    intro v hv
    rw [hb] at hv
    obtain ⟨u, hu, hpu⟩ := hK.bridge d b p hF w _ v hv
    refine (eval_possible p a v _ ys).2 ⟨u, ?_, ?_⟩
    · simpa [hp] using hpu
    · simpa [hp, hb] using h u hu

/-! ## The laws -/

open Diagram in
/-- The equations of gamma: a diagram of wires alone goes through a bubble of
possibility. -/
inductive Equation : {n m : ℕ} → Diagram S n m → Diagram S n m → Prop
  | rigidity_left {n' n m} (r : S.Rel) {g : Diagram S n' n} (hg : Wiring g)
      (d : Diagram S n m) :
      Equation (possible r (.comp .white g d))
        (.comp .white (.tensor .white (ids (S.agents r)) g) (possible r d))
  | rigidity_right {n m m'} (r : S.Rel) (d : Diagram S n m) {g : Diagram S m m'}
      (hg : Wiring g) :
      Equation (possible r (.comp .white d g)) (.comp .white (possible r d) g)
  | rigidity_tensor {n m n' m'} (r : S.Rel) (d : Diagram S n m) {g : Diagram S n' m'}
      (hg : Wiring g) :
      Equation (possible r (.tensor .white d g))
        ((Diagram.tensor .white (possible r d) g).cast (Nat.add_assoc ..) rfl)

open Diagram in
/-- The inequations of gamma: the first entails the second. -/
inductive Inequation (F : Frame S) : {n m : ℕ} → Diagram S n m → Diagram S n m → Prop
  | distribution {n m} (r : S.Rel) (a b : Diagram S n m) :
      Inequation F (conj (necessary r (conj a b.neg).neg) (necessary r a)) (necessary r b)
  | necessitation (r : S.Rel) (n : ℕ) :
      Inequation F (top (S.agents r + n)) (necessary r (top n))
  | consistency {n m} (r : S.Rel) (hr : F.serial r) (d : Diagram S n m) :
      Inequation F (necessary r d) (possible r d)
  | positive_introspection {n m} (r : S.Rel) (hr : F.transitive r) (d : Diagram S n m) :
      Inequation F (necessary r d)
        (.comp .white (copyAgents (S.agents r) n) (necessary r (necessary r d)))
  | negative_introspection {n m} (r : S.Rel) (hr : F.euclidean r) (d : Diagram S n m) :
      Inequation F (possible r d)
        (.comp .white (copyAgents (S.agents r) n) (necessary r (possible r d)))
  | desire_belief_possibility {n m} (d b p : S.Rel) (h : F.bridge d b p)
      (hb : S.agents b = S.agents d) (hp : S.agents p = 0) (a : Diagram S n m) :
      Inequation F (necessary d a) ((necessary b (possible p a)).cast (by omega) rfl)
  | trusted_request {n m} (t : S.Box) (q o : S.Rel) (h : F.trust t q o) (j : ℕ)
      (hd : S.dom t = S.agents q) (hc : S.cod t = 0) (hq : S.agents q = j + S.agents o)
      (a : Diagram S n m) :
      Inequation F
        (.comp .white (copyAgents (S.agents q) n)
          ((Diagram.tensor .white (.gen .white (.box t)) (necessary q a)).cast
            (by omega) (by omega)))
        ((Diagram.comp .white (unflat (Beta.Diagram.snd (S := S.flat) j (S.agents o + n)))
          (necessary o a)).cast (by omega) rfl)

/-- The derivations of gamma, syntactic inclusion: the least precongruence
that holds the laws of NPR, with a bubble for a box, and those of gamma,
closed under the cut. -/
inductive Derives (F : Frame S) : {n m : ℕ} → Diagram S n m → Diagram S n m → Prop
  | refl {n m} (d : Diagram S n m) : Derives F d d
  | trans {n m} {d e f : Diagram S n m} : Derives F d e → Derives F e f → Derives F d f
  | npr {n m} {d e : Diagram S n m} : Beta.Derives d.flat e.flat → Derives F d e
  | equation {n m} {d e : Diagram S n m} : Equation d e → Derives F d e
  | equation_symm {n m} {d e : Diagram S n m} : Equation d e → Derives F e d
  | inequation {n m} {d e : Diagram S n m} : Inequation F d e → Derives F d e
  | comp {n m k} (c : Colour) {d d' : Diagram S n m} {e e' : Diagram S m k} :
      Derives F d d' → Derives F e e' → Derives F (.comp c d e) (.comp c d' e')
  | tensor {n m n' m'} (c : Colour) {d d' : Diagram S n m} {e e' : Diagram S n' m'} :
      Derives F d d' → Derives F e e' → Derives F (.tensor c d e) (.tensor c d' e')
  | bubble {n m} (r : S.Rel) {d e : Diagram S n m} :
      Derives F d e → Derives F (.bubble .white r d) (.bubble .white r e)
  | bubbleOp {n m} (r : S.Rel) {d e : Diagram S n m} :
      Derives F d e → Derives F (.bubbleOp .white r d) (.bubbleOp .white r e)
  | negate {n m} {d e : Diagram S n m} : Derives F d e → Derives F e.neg d.neg

@[inherit_doc] notation:50 d " ≲[" F "] " e => Derives F d e

/-- Semantic inclusion in a frame: at every world of every Kripke model that
obeys it, the first relation is in the second. -/
def Valid (F : Frame S) {n m} (d e : Diagram S n m) : Prop :=
  ∀ (K : Kripke S), K.Obeys F → ∀ (w : K.W) (xs ys : List K.D), xs.length = n →
    ys.length = m → K.eval d w xs ys → K.eval e w xs ys

@[inherit_doc] notation:50 d " ⊨[" F "] " e => Valid F d e

/-- The models of the frame of K are all the Kripke models. -/
theorem valid_K {n m} (d e : Diagram S n m) : (d ⊨[Frame.K] e) ↔ d ⊨ e :=
  ⟨fun h K => h K K.obeys_K, fun h K _ => h K⟩

/-! ## What the laws derive -/

namespace Derives

variable {F : Frame S}

/-- A bubble of possibility is monotone, the cut of the rule of necessity. -/
theorem possible {n m} (r : S.Rel) {d e : Diagram S n m} (h : d ≲[F] e) :
    Diagram.possible r d ≲[F] Diagram.possible r e := by
  simpa [Diagram.neg, Colour.swap] using (Derives.bubble r h.negate).negate

end Derives

/-- The Barcan formula and its converse, `∀ y □ d ↔ □ ∀ y d`, are derived: the
cut of the rigidity of the discard, on the outputs of a bubble of
possibility. -/
theorem barcan_derives (F : Frame S) {n} (r : S.Rel) (d : Diagram S n 1) :
    (Diagram.comp .black (.necessary r d) (.gen .black .discard)
        ≲[F] .necessary r (.comp .black d (.gen .black .discard)))
      ∧ (Diagram.necessary r (.comp .black d (.gen .black .discard))
        ≲[F] .comp .black (.necessary r d) (.gen .black .discard)) := by
  have h := Equation.rigidity_right r d.neg (g := .gen .white .discard) (.gen .white trivial)
  exact ⟨by simpa [Diagram.neg, Colour.swap] using (Derives.equation (F := F) h).negate,
    by simpa [Diagram.neg, Colour.swap] using (Derives.equation_symm (F := F) h).negate⟩

/-! ## Soundness -/

namespace Kripke

variable {K : Kripke S}

/-- A diagram of wires alone reads the same at every world. -/
theorem eval_wiring {n m} {g : Diagram S n m} (hg : Wiring g) (w v : K.W) (xs ys : List K.D) :
    K.eval g w xs ys ↔ K.eval g v xs ys := by
  induction hg generalizing xs ys with
  | @gen n m c g h =>
    cases g with
    | box R => exact h.elim
    | converse R => exact h.elim
    | _ => exact Iff.rfl
  | comp c _ _ ihd ihe =>
    cases c
    · exact exists_congr fun zs => and_congr Iff.rfl (and_congr (ihd xs zs) (ihe zs ys))
    · exact forall_congr' fun zs => imp_congr Iff.rfl (or_congr (ihd xs zs) (ihe zs ys))
  | tensor c _ _ ihd ihe =>
    cases c
    · exact and_congr (ihd _ _) (ihe _ _)
    · exact or_congr (ihd _ _) (ihe _ _)

theorem eval_ids (n : ℕ) (w : K.W) (xs ys : List K.D) :
    K.eval (.ids n) w xs ys ↔ xs.length = n ∧ ys = xs :=
  (eval_unflat _ w xs ys).trans (Beta.Model.eval_ids (M := K.flat w) n xs ys)

theorem eval_top (n : ℕ) (w : K.W) (xs ys : List K.D) :
    K.eval (.top n) w xs ys ↔ xs.length = n ∧ ys = [] :=
  (eval_unflat _ w xs ys).trans ((Beta.Model.isFun_discards (M := K.flat w) n).2 xs ys)

theorem eval_snd (j n : ℕ) (w : K.W) (xs ys : List K.D) :
    K.eval (.unflat (Beta.Diagram.snd (S := S.flat) j n)) w xs ys
      ↔ xs.length = j + n ∧ ys = xs.drop j :=
  (eval_unflat _ w xs ys).trans <|
    (Beta.Model.eval_cast (M := K.flat w) rfl (Nat.zero_add n) _ xs ys).to_iff.trans <|
      (((Beta.Model.isFun_discards (M := K.flat w) j).tensor (Beta.Model.isFun_ids n)).2 xs
        ys).trans Iff.rfl

theorem eval_copyAgents (k n : ℕ) (w : K.W) (xs ys : List K.D) :
    K.eval (.copyAgents k n) w xs ys
      ↔ xs.length = k + n ∧ ys = xs.take k ++ xs.take k ++ xs.drop k :=
  (eval_unflat _ w xs ys).trans <|
    (Beta.Model.eval_cast (M := K.flat w) rfl (Nat.add_assoc k k n) _ xs ys).to_iff.trans <|
      (((Beta.Model.isFun_copies (M := K.flat w) k).tensor (Beta.Model.isFun_ids n)).2 xs
        ys).trans Iff.rfl

/-- A trusted request, the premise of the law `trusted_request`: the box of
trust holds of the agents of the request, and the request is made. -/
theorem eval_trusted {n m} (t : S.Box) (q : S.Rel) (a : Diagram S n m)
    (hd : S.dom t = S.agents q) (hc : S.cod t = 0)
    (h1 : S.dom t + (S.agents q + n) = S.agents q + (S.agents q + n)) (h2 : S.cod t + m = m)
    (w : K.W) (xs ys : List K.D) (hx : xs.length = S.agents q + n) :
    K.eval (.comp .white (.copyAgents (S.agents q) n)
        ((Diagram.tensor .white (.gen .white (.box t)) (.necessary q a)).cast h1 h2)) w xs ys
      ↔ K.I w t (xs.take (S.agents q)) [] ∧ K.eval (.necessary q a) w xs ys := by
  have ht : (xs.take (S.agents q)).length = S.agents q := by simp; omega
  have key : ∀ zs : List K.D, zs = xs.take (S.agents q) ++ xs.take (S.agents q)
      ++ xs.drop (S.agents q) →
      (K.eval ((Diagram.tensor .white (.gen .white (.box t)) (.necessary q a)).cast h1 h2) w zs ys
        ↔ K.I w t (xs.take (S.agents q)) [] ∧ K.eval (.necessary q a) w xs ys) := by
    rintro zs rfl
    rw [Kripke.eval_cast]
    show K.I w t ((xs.take (S.agents q) ++ xs.take (S.agents q)
        ++ xs.drop (S.agents q)).take (S.dom t)) (ys.take (S.cod t))
      ∧ K.eval (.necessary q a) w ((xs.take (S.agents q) ++ xs.take (S.agents q)
        ++ xs.drop (S.agents q)).drop (S.dom t)) (ys.drop (S.cod t)) ↔ _
    rw [List.append_assoc, hd, List.take_left' ht, List.drop_left' ht, hc, List.take_zero,
      List.drop_zero, List.take_append_drop]
  constructor
  · rintro ⟨zs, -, hcopy, h⟩
    exact (key zs ((eval_copyAgents _ n w xs zs).1 hcopy).2).1 h
  · intro h
    exact ⟨_, by simp; omega, (eval_copyAgents _ n w xs _).2 ⟨hx, rfl⟩, (key _ rfl).2 h⟩

/-- The obligation of the last agents of a request, the conclusion of the law
`trusted_request`. -/
theorem eval_obliged {n m} (o : S.Rel) (j : ℕ) (a : Diagram S n m) {k : ℕ}
    (h : j + (S.agents o + n) = k) (w : K.W) (xs ys : List K.D)
    (hx : xs.length = j + (S.agents o + n)) :
    K.eval ((Diagram.comp .white (.unflat (Beta.Diagram.snd (S := S.flat) j (S.agents o + n)))
        (.necessary o a)).cast h rfl) w xs ys
      ↔ K.eval (.necessary o a) w (xs.drop j) ys := by
  rw [Kripke.eval_cast]
  constructor
  · rintro ⟨zs, -, hs, h⟩
    rwa [((eval_snd j _ w xs zs).1 hs).2] at h
  · intro h
    exact ⟨xs.drop j, by simp; omega, (eval_snd j _ w xs _).2 ⟨hx, rfl⟩, h⟩

end Kripke

open Kripke in
/-- An equation of gamma holds at every world of every Kripke model. -/
theorem Equation.sound {n m} {d e : Diagram S n m} (h : Equation d e) (K : Kripke S) (w : K.W)
    (xs ys : List K.D) (hx : xs.length = n) : K.eval d w xs ys ↔ K.eval e w xs ys := by
  cases h with
  | @rigidity_left n' n m r g hg d =>
    rw [eval_possible]
    constructor
    · rintro ⟨v, hv, zs, hz, h1, h2⟩
      refine ⟨xs.take (S.agents r) ++ zs, by simp [hz]; omega, ⟨(eval_ids _ w _ _).2
        ⟨by simp; omega, ?_⟩, ?_⟩, (eval_possible r d w _ ys).2 ⟨v, ?_, ?_⟩⟩
      · rw [List.take_left' (by simp; omega)]
      · rw [List.drop_left' (by simp; omega)]
        exact (eval_wiring hg v w _ _).1 h1
      · rwa [List.take_left' (by simp; omega)]
      · rwa [List.drop_left' (by simp; omega)]
    · rintro ⟨us, hu, ⟨h0, h1⟩, h2⟩
      obtain ⟨v, hv, h3⟩ := (eval_possible r d w us ys).1 h2
      obtain ⟨-, h0⟩ := (eval_ids _ w _ _).1 h0
      exact ⟨v, h0 ▸ hv, us.drop (S.agents r), by simp [hu],
        (eval_wiring hg w v _ _).1 h1, h3⟩
  | @rigidity_right n m m' r d g hg =>
    rw [eval_possible]
    constructor
    · rintro ⟨v, hv, zs, hz, h1, h2⟩
      exact ⟨zs, hz, (eval_possible r d w xs zs).2 ⟨v, hv, h1⟩, (eval_wiring hg v w _ _).1 h2⟩
    · rintro ⟨zs, hz, h1, h2⟩
      obtain ⟨v, hv, h3⟩ := (eval_possible r d w xs zs).1 h1
      exact ⟨v, hv, zs, hz, h3, (eval_wiring hg w v _ _).1 h2⟩
  | @rigidity_tensor n m n' m' r d g hg =>
    rw [eval_possible, Kripke.eval_cast]
    have h1 : (xs.take (S.agents r + n)).take (S.agents r) = xs.take (S.agents r) := by
      rw [List.take_take]; congr 1; omega
    have h2 : (xs.take (S.agents r + n)).drop (S.agents r) = (xs.drop (S.agents r)).take n := by
      rw [List.drop_take]; congr 1; omega
    have h3 : xs.drop (S.agents r + n) = (xs.drop (S.agents r)).drop n := by
      rw [List.drop_drop]
    constructor
    · rintro ⟨v, hv, hd, he⟩
      exact ⟨(eval_possible r d w _ _).2 ⟨v, h1 ▸ hv, h2 ▸ hd⟩,
        h3 ▸ (eval_wiring hg v w _ _).1 he⟩
    · rintro ⟨hd, he⟩
      obtain ⟨v, hv, hd⟩ := (eval_possible r d w _ _).1 hd
      exact ⟨v, h1 ▸ hv, h2 ▸ hd, (eval_wiring hg w v _ _).1 (h3 ▸ he)⟩

open Kripke in
/-- An inequation of gamma holds at every world of every Kripke model that
satisfies the frame. -/
theorem Inequation.sound {F : Frame S} {n m} {d e : Diagram S n m} (h : Inequation F d e)
    (K : Kripke S) (hK : K.Satisfies F) (w : K.W) (xs ys : List K.D) (hx : xs.length = n)
    (hy : ys.length = m) : K.eval d w xs ys → K.eval e w xs ys := by
  cases h with
  | @distribution n m r a b =>
    intro h v hv
    have hd : (xs.drop (S.agents r)).length = n := by simp; omega
    obtain ⟨h1, h2⟩ := (K.eval_conj _ _ w xs ys hx hy).1 h
    by_contra hb
    exact (Kripke.eval_neg _ v _ ys).1 (h1 v hv) ((K.eval_conj a b.neg v _ ys hd hy).2
      ⟨h2 v hv, (Kripke.eval_neg b v _ ys).2 hb⟩)
  | necessitation r n =>
    intro h v _
    exact (eval_top n v _ _).2 ⟨by simp; omega, ((eval_top _ w xs ys).1 h).2⟩
  | @consistency n m r hr d =>
    intro h
    obtain ⟨v, hv⟩ := hK.serial r hr w (xs.take (S.agents r)) (by simp; omega)
    exact (eval_possible r d w xs ys).2 ⟨v, hv, h v hv⟩
  | @positive_introspection n m r hr d =>
    intro h
    refine ⟨_, by simp; omega, (eval_copyAgents _ n w xs _).2 ⟨hx, rfl⟩, fun v hv u hu => ?_⟩
    have ht : (xs.take (S.agents r)).length = S.agents r := by simp; omega
    simp only [List.append_assoc, List.take_left' ht, List.drop_left' ht] at hv hu ⊢
    exact h u (hK.transitive r hr w _ v u hv hu)
  | @negative_introspection n m r hr d =>
    intro h
    obtain ⟨u, hu, hd⟩ := (eval_possible r d w xs ys).1 h
    refine ⟨_, by simp; omega, (eval_copyAgents _ n w xs _).2 ⟨hx, rfl⟩, fun v hv => ?_⟩
    have ht : (xs.take (S.agents r)).length = S.agents r := by simp; omega
    simp only [List.append_assoc, List.take_left' ht, List.drop_left' ht] at hv ⊢
    exact (eval_possible r d v _ ys).2 ⟨u, by
      simpa only [List.take_left' ht] using hK.euclidean r hr w _ v u hv hu, by
      simpa only [List.drop_left' ht] using hd⟩
  | @desire_belief_possibility n m d b p hF hb hp a =>
    exact hK.bridge d b p hF hb hp a w xs ys hx hy
  | @trusted_request n m t q o hF j hd hc hq a =>
    intro h
    obtain ⟨h1, h2⟩ := (eval_trusted t q a hd hc _ _ w xs ys hx).1 h
    refine (eval_obliged o j a _ w xs ys (by omega)).2 fun v hv => ?_
    have ht : (xs.take (S.agents q)).length = S.agents q := by simp; omega
    have e1 : (xs.take (S.agents q)).drop (S.agents q - S.agents o)
        = (xs.drop j).take (S.agents o) := by
      rw [hq, Nat.add_sub_cancel]
      exact drop_take_add xs j _
    have e2 : (xs.drop j).drop (S.agents o) = xs.drop (S.agents q) := by
      rw [List.drop_drop, hq]
    rw [e2]
    exact h2 v (hK.trust t q o hF hd hc (by omega) w _ v ht h1 (e1 ▸ hv))

/-- Semantic inclusion in the Kripke models that satisfy a frame, where the
law of each bridge holds: stronger than `Valid`, inclusion in the models that
obey it, which are among them, `Kripke.Obeys.satisfies`. -/
def Consequence (F : Frame S) {n m} (d e : Diagram S n m) : Prop :=
  ∀ (K : Kripke S), K.Satisfies F → ∀ (w : K.W) (xs ys : List K.D), xs.length = n →
    ys.length = m → K.eval d w xs ys → K.eval e w xs ys

/-- What gamma derives in a frame holds at every world of every Kripke model
that satisfies it. -/
theorem Derives.consequence {F : Frame S} {n m} {d e : Diagram S n m} (h : d ≲[F] e) :
    Consequence F d e := by
  intro K hK
  induction h with
  | refl d => exact fun _ _ _ _ _ h => h
  | trans _ _ ih1 ih2 => exact fun w xs ys hx hy h => ih2 w xs ys hx hy (ih1 w xs ys hx hy h)
  | npr h =>
    exact fun w xs ys hx hy hd =>
      (Kripke.eval_flat _ w xs ys).1 (Beta.soundness h (K.flat w) xs ys hx hy
        ((Kripke.eval_flat _ w xs ys).2 hd))
  | equation h => exact fun w xs ys hx _ => (h.sound K w xs ys hx).1
  | equation_symm h => exact fun w xs ys hx _ => (h.sound K w xs ys hx).2
  | inequation h => exact fun w xs ys hx hy => h.sound K hK w xs ys hx hy
  | comp c _ _ ihd ihe =>
    intro w xs zs hx hz
    cases c
    · exact fun ⟨ys, hy, h1, h2⟩ => ⟨ys, hy, ihd w xs ys hx hy h1, ihe w ys zs hy hz h2⟩
    · exact fun h ys hy => (h ys hy).imp (ihd w xs ys hx hy) (ihe w ys zs hy hz)
  | tensor c _ _ ihd ihe =>
    intro w xs ys hx hy
    cases c
    · exact fun ⟨h1, h2⟩ => ⟨ihd w _ _ (by simp; omega) (by simp; omega) h1,
        ihe w _ _ (by simp; omega) (by simp; omega) h2⟩
    · exact fun h => h.imp (ihd w _ _ (by simp; omega) (by simp; omega))
        (ihe w _ _ (by simp; omega) (by simp; omega))
  | bubble r _ ih =>
    exact fun w xs ys hx hy h v hv => ih v _ ys (by simp; omega) hy (h v hv)
  | bubbleOp r _ ih =>
    exact fun w xs ys hx hy h v hv => ih v _ xs (by simp; omega) hx (h v hv)
  | negate _ ih =>
    exact fun w xs ys hx hy h =>
      (Kripke.eval_neg _ w xs ys).2 fun he =>
        (Kripke.eval_neg _ w xs ys).1 h (ih w xs ys hx hy he)

/-- **Soundness**: what gamma derives in a frame holds at every world of every
Kripke model that obeys it. -/
theorem soundness {F : Frame S} {n m} {d e : Diagram S n m} (h : d ≲[F] e) : d ⊨[F] e :=
  fun K hK => h.consequence K hK.satisfies

end DisCoLean.Peirce.Gamma
