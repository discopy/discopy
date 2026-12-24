import DisCoLean.Peirce

/-!
# What is proved of Peirce's gamma graphs

The diagrams of `discopy.peirce.gamma`, those of beta with a bubble for each
accessibility relation, white or black, its agents input wires of the bubble,
read at each world of a Kripke model with a constant domain. Gamma has laws
of its own, on top of those of NPR with a bubble for a box: distribution,
necessitation, the rigidity of the wires through a bubble, and the laws of a
frame. They are sound for the Kripke models that obey the frame, `soundness`,
and the Barcan formula and its converse are derived, `statement_barcan`.
The laws of K are complete, `statement_completeness`: they derive every
inclusion that holds at every world of every Kripke model, by the canonical
model, `canonical_def`, and its truth lemma, `statement_truth`. So are the
laws of a frame with no bridge law and no trust, `statement_frame_completeness`,
for the Kripke models that obey it, and, for countably many boxes and
relations, those of a frame with trust, `statement_trust_completeness`. The
law of a bridge is complete for the Kripke models in which it holds,
`statement_bridge_completeness`, and not for those that obey its frame
condition, `statement_bridge_incomplete`.

A telling as the guards answer is a diagram of the calculus, `tell_def`, and
its three laws are derived, `law_tell_truth`, `law_tell_lie` and
`law_tell_negation`. The theory of agents of `gamma.Model` and
`gamma.EventModel` is one frame, `agents_def`: its laws of obligation and
trust are complete for their frame condition,
`statement_deontic_completeness`, and all of them for the Kripke models in
which the law of the bridge holds, `statement_agents_completeness`.

The standard translation sends a diagram to one of beta on one more wire, the
world, and it is exact: a diagram entails another in every Kripke model
exactly when NPR derives the translation of the one from that of the other,
`statement_translation`. The readings are restated by `rfl`, and `Audit.lean`
covers this file.
-/

namespace DisCoLean.Statements.Gamma

open _root_.DisCoLean.Peirce _root_.DisCoLean.Peirce.Gamma
open _root_.DisCoLean.Peirce.Beta (Colour)

variable {S : Signature}

/-! ## Definitions -/

/-- A generator reads at a world as in the model of beta there, and a black
one as its complement. -/
theorem eval_gen_def (K : Kripke S) {n m} (c : Colour) (g : Gen S n m) (w : K.W)
    (xs ys : List K.D) :
    K.eval (.gen c g) w xs ys
      = c.paint ((⟨K.D, K.I w⟩ : Beta.Model S.toSignature).eval g.toBeta xs ys) := rfl

/-- The white composition is the relational one at the world, the black one
its De Morgan dual. -/
theorem eval_comp_def (K : Kripke S) {n m k} (d : Diagram S n m) (e : Diagram S m k)
    (w : K.W) (xs zs : List K.D) :
    K.eval (.comp .white d e) w xs zs
        = (∃ ys, ys.length = m ∧ K.eval d w xs ys ∧ K.eval e w ys zs)
    ∧ K.eval (.comp .black d e) w xs zs
        = ∀ ys, ys.length = m → K.eval d w xs ys ∨ K.eval e w ys zs := ⟨rfl, rfl⟩

/-- A bubble goes from the agents of its relation and the inputs of the
diagram inside it. A white one reads as that diagram at every world its
relation reaches from the world and the agents, a black one as the
complement, and the mirror image of a bubble as its converse. -/
theorem eval_bubble_def (K : Kripke S) {n m} (c : Colour) (r : S.Rel) (d : Diagram S n m)
    (w : K.W) (xs ys : List K.D) :
    K.eval (.bubble c r d : Diagram S (S.agents r + n) m) w xs ys
        = c.paint (∀ v, K.R r w (xs.take (S.agents r)) v
            → K.eval d v (xs.drop (S.agents r)) ys)
    ∧ K.eval (.bubbleOp c r d : Diagram S m (S.agents r + n)) w ys xs
        = K.eval (.bubble c r d) w xs ys := ⟨rfl, rfl⟩

/-- Necessity is the white bubble, and possibility the black bubble of the
cut. -/
theorem modalities_def {n m} (r : S.Rel) (d : Diagram S n m) :
    Diagram.necessary r d = .bubble .white r d
    ∧ Diagram.possible r d = .bubble .black r d.neg := ⟨rfl, rfl⟩

/-- A frame says which relations are serial, transitive and Euclidean, which
three hold the law of desire, belief and possibility, and which box, request
and obligation the law of trust; a Kripke model obeys it when its relations
are, for every tuple of agents, and a trusted request reaches every world
that the obligation of its last agents does. -/
theorem obeys_def (K : Kripke S) (F : Frame S) :
    K.Obeys F ↔
      (∀ r, F.serial r → ∀ w as, as.length = S.agents r → ∃ v, K.R r w as v)
      ∧ (∀ r, F.transitive r → ∀ w as v u, K.R r w as v → K.R r v as u → K.R r w as u)
      ∧ (∀ r, F.euclidean r → ∀ w as v u, K.R r w as v → K.R r w as u → K.R r v as u)
      ∧ (∀ d b p, F.bridge d b p → ∀ w as v, K.R b w as v →
          ∃ u, K.R d w as u ∧ K.R p v [] u)
      ∧ (∀ t q o, F.trust t q o → S.dom t = S.agents q → S.cod t = 0 →
          S.agents o ≤ S.agents q → ∀ w as v, as.length = S.agents q → K.I w t as [] →
            K.R o w (as.drop (S.agents q - S.agents o)) v → K.R q w as v) :=
  ⟨fun h => ⟨h.serial, h.transitive, h.euclidean, h.bridge, h.trust⟩,
    fun h => ⟨h.1, h.2.1, h.2.2.1, h.2.2.2.1, h.2.2.2.2⟩⟩

/-- Semantic inclusion in a frame: at every world of every Kripke model that
obeys it, the worlds and the individuals possibly empty. -/
theorem valid_def (F : Frame S) {n m} (d e : Diagram S n m) :
    (d ⊨[F] e) = ∀ (K : Kripke S), K.Obeys F → ∀ (w : K.W) (xs ys : List K.D),
      xs.length = n → ys.length = m → K.eval d w xs ys → K.eval e w xs ys := rfl

/-- A diagram of gamma is a diagram of beta whose boxes are the boxes and the
bubbles: a bubble is the box of its atom and its mirror image the
converse. -/
theorem flat_def {n m k} (c : Colour) (r : S.Rel) (d : Diagram S n m) (e : Diagram S m k) :
    (Diagram.bubble c r d).flat = .box (S := S.flat) c (.inr ⟨r, n, m, d⟩)
    ∧ (Diagram.bubbleOp c r d).flat = .converse (S := S.flat) c (.inr ⟨r, n, m, d⟩)
    ∧ (Diagram.comp c d e).flat = .comp c d.flat e.flat := ⟨rfl, rfl, rfl⟩

/-- The agents of a bubble copied, beside `n` wires. -/
theorem copyAgents_def (k n : ℕ) :
    (Diagram.copyAgents k n : Diagram S (k + n) (k + (k + n)))
      = .unflat ((Beta.Diagram.tensor .white (Beta.Diagram.copies .white k)
          (Beta.Diagram.ids .white n)).cast rfl (Nat.add_assoc k k n)) := rfl

/-! ## The laws -/

/-- The laws of NPR are laws of gamma, with a bubble for a box. -/
theorem law_npr (F : Frame S) {n m} {d e : Diagram S n m}
    (h : Beta.Derives d.flat e.flat) : d ≲[F] e := .npr h

/-- Distribution, the law K of each relation, `belief_distribution` and
`desire_distribution`: if `a` implies `b` necessarily and `a` holds
necessarily, so does `b`. -/
theorem law_distribution (F : Frame S) {n m} (r : S.Rel) (a b : Diagram S n m) :
    Diagram.conj (.necessary r (Diagram.conj a b.neg).neg) (.necessary r a)
      ≲[F] .necessary r b := .inequation (.distribution r a b)

/-- Necessitation, `belief_necessitation` and `desire_necessitation`: what is
true is necessarily true, and a bubble is monotone. -/
theorem law_necessitation (F : Frame S) {n m} (r : S.Rel) {d e : Diagram S n m}
    (h : d ≲[F] e) :
    (Diagram.top (S.agents r + n) ≲[F] .necessary r (.top n))
      ∧ (Diagram.necessary r d ≲[F] .necessary r e)
      ∧ (Diagram.possible r d ≲[F] .possible r e) :=
  ⟨.inequation (.necessitation r n), .bubble r h, .possible r h⟩

/-- Rigidity: a diagram of wires alone, with no box and no bubble, goes
through a bubble of possibility, on its inputs, on its outputs and beside
it. -/
theorem law_rigidity (F : Frame S) {n' n m m' k l} (r : S.Rel) (d : Diagram S n m)
    {g : Diagram S n' n} {g' : Diagram S m m'} {g'' : Diagram S k l}
    (hg : Wiring g) (hg' : Wiring g') (hg'' : Wiring g'') :
    ((Diagram.possible r (.comp .white g d)
        ≲[F] .comp .white (.tensor .white (.ids (S.agents r)) g) (.possible r d))
      ∧ (Diagram.comp .white (.tensor .white (.ids (S.agents r)) g) (.possible r d)
        ≲[F] .possible r (.comp .white g d)))
    ∧ ((Diagram.possible r (.comp .white d g') ≲[F] .comp .white (.possible r d) g')
      ∧ (Diagram.comp .white (.possible r d) g' ≲[F] .possible r (.comp .white d g')))
    ∧ ((Diagram.possible r (.tensor .white d g'')
        ≲[F] (Diagram.tensor .white (.possible r d) g'').cast (Nat.add_assoc ..) rfl)
      ∧ ((Diagram.tensor .white (.possible r d) g'').cast (Nat.add_assoc ..) rfl
        ≲[F] .possible r (.tensor .white d g''))) :=
  ⟨⟨.equation (.rigidity_left r hg d), .equation_symm (.rigidity_left r hg d)⟩,
    ⟨.equation (.rigidity_right r d hg'), .equation_symm (.rigidity_right r d hg')⟩,
    ⟨.equation (.rigidity_tensor r d hg''), .equation_symm (.rigidity_tensor r d hg'')⟩⟩

/-- Consistency, the law D of a serial relation, `belief_consistency` and
`desire_consistency`: what is necessary is possible. -/
theorem law_consistency (F : Frame S) {n m} (r : S.Rel) (hr : F.serial r)
    (d : Diagram S n m) : Diagram.necessary r d ≲[F] .possible r d :=
  .inequation (.consistency r hr d)

/-- Positive introspection, the law 4 of a transitive relation,
`belief_positive_introspection`: what is necessary is necessarily necessary,
for the same agents. -/
theorem law_positive_introspection (F : Frame S) {n m} (r : S.Rel) (hr : F.transitive r)
    (d : Diagram S n m) :
    Diagram.necessary r d
      ≲[F] .comp .white (.copyAgents (S.agents r) n) (.necessary r (.necessary r d)) :=
  .inequation (.positive_introspection r hr d)

/-- Negative introspection, the law 5 of a Euclidean relation,
`belief_negative_introspection`: what is possible is necessarily possible,
for the same agents. -/
theorem law_negative_introspection (F : Frame S) {n m} (r : S.Rel) (hr : F.euclidean r)
    (d : Diagram S n m) :
    Diagram.possible r d
      ≲[F] .comp .white (.copyAgents (S.agents r) n) (.necessary r (.possible r d)) :=
  .inequation (.negative_introspection r hr d)

/-- `desire_belief_possibility`: what one desires one believes possible. -/
theorem law_desire_belief_possibility (F : Frame S) {n m} (d b p : S.Rel)
    (h : F.bridge d b p) (hb : S.agents b = S.agents d) (hp : S.agents p = 0)
    (a : Diagram S n m) :
    Diagram.necessary d a
      ≲[F] (Diagram.necessary b (.possible p a)).cast (by omega) rfl :=
  .inequation (.desire_belief_possibility d b p h hb hp a)

/-- `trusted_request`: a trusted request is an obligation. Where the box `t`
of trust holds of the agents of the request `q`, what is requested is an
obligation, by `o`, of the last of them. -/
theorem law_trusted_request (F : Frame S) {n m} (t : S.Box) (q o : S.Rel) (h : F.trust t q o)
    (j : ℕ) (hd : S.dom t = S.agents q) (hc : S.cod t = 0) (hq : S.agents q = j + S.agents o)
    (a : Diagram S n m) :
    Diagram.comp .white (.copyAgents (S.agents q) n)
        ((Diagram.tensor .white (.gen .white (.box t)) (.necessary q a)).cast
          (by omega) (by omega))
      ≲[F] (Diagram.comp .white
          (.unflat (Beta.Diagram.snd (S := S.flat) j (S.agents o + n)))
          (.necessary o a)).cast (by omega) rfl :=
  .inequation (.trusted_request t q o h j hd hc hq a)

/-- Derivations are a precongruence for both compositions and both tensors,
and a cut turns them upside down. -/
theorem law_congruence (F : Frame S) {n m k n' m'} (c : Colour) {d d' : Diagram S n m}
    {e e' : Diagram S m k} {f f' : Diagram S n' m'} (hd : d ≲[F] d') (he : e ≲[F] e')
    (hf : f ≲[F] f') :
    (Diagram.comp c d e ≲[F] .comp c d' e') ∧ (Diagram.tensor c d f ≲[F] .tensor c d' f')
      ∧ (d'.neg ≲[F] d.neg) :=
  ⟨.comp c hd he, .tensor c hd hf, .negate hd⟩

/-! ## Theorems -/

/-- A cut reads as the complement. -/
theorem eval_neg (K : Kripke S) {n m} (d : Diagram S n m) (w : K.W) (xs ys : List K.D) :
    K.eval d.neg w xs ys ↔ ¬ K.eval d w xs ys := Kripke.eval_neg d w xs ys

/-- Necessity reads as the diagram inside at every world the relation
reaches, possibility at some. -/
theorem eval_modalities (K : Kripke S) {n m} (r : S.Rel) (d : Diagram S n m) (w : K.W)
    (xs ys : List K.D) :
    (K.eval (.necessary r d) w xs ys
        ↔ ∀ v, K.R r w (xs.take (S.agents r)) v → K.eval d v (xs.drop (S.agents r)) ys)
    ∧ (K.eval (.possible r d) w xs ys
        ↔ ∃ v, K.R r w (xs.take (S.agents r)) v ∧ K.eval d v (xs.drop (S.agents r)) ys) :=
  ⟨Kripke.eval_necessary r d w xs ys, Kripke.eval_possible r d w xs ys⟩

/-- Possibility is the cut of the necessity of the cut,
`gamma.Model.possibility_duality`, an identity of diagrams. -/
theorem possibility_duality {n m} (r : S.Rel) (d : Diagram S n m) :
    (Diagram.necessary r d.neg).neg = .possible r d := Diagram.neg_necessary_neg r d

/-- A diagram of gamma and a diagram of beta of the boxes and the bubbles are
the same thing, cuts included. -/
theorem statement_flat {n m} (d : Diagram S n m) (q : Beta.Diagram S.flat n m) :
    Diagram.unflat d.flat = d ∧ (Diagram.unflat q).flat = q ∧ d.neg.flat = d.flat.neg :=
  ⟨Diagram.unflat_flat d, Diagram.flat_unflat q, Diagram.flat_neg d⟩

/-- **Soundness**: what gamma derives in a frame holds at every world of every
Kripke model that obeys it. -/
theorem soundness {F : Frame S} {n m} {d e : Diagram S n m} (h : d ≲[F] e) : d ⊨[F] e :=
  _root_.DisCoLean.Peirce.Gamma.soundness h

/-- The frame of K has no law, and every Kripke model obeys it. -/
theorem statement_K {n m} (d e : Diagram S n m) : (d ⊨[Frame.K] e) ↔ d ⊨ e := valid_K d e

/-- The Barcan formula and its converse are derived: a bubble of necessity
goes through a universal quantifier, the black composition with the black
discard, both ways. -/
theorem statement_barcan (F : Frame S) {n} (r : S.Rel) (d : Diagram S n 1) :
    (Diagram.comp .black (.necessary r d) (.gen .black .discard)
        ≲[F] .necessary r (.comp .black d (.gen .black .discard)))
      ∧ (Diagram.necessary r (.comp .black d (.gen .black .discard))
        ≲[F] .comp .black (.necessary r d) (.gen .black .discard)) := barcan_derives F r d

/-! ## The standard translation -/

/-- The signature of the translation: a box takes the world as one more
input, an accessibility relation goes from its agents and a world to a world
and the worlds are a predicate. -/
theorem world_def (R : S.Box) (r : S.Rel) :
    S.world.Box = WorldBox S
    ∧ (S.world.dom (.box R) = S.dom R + 1 ∧ S.world.cod (.box R) = S.cod R)
    ∧ (S.world.dom (.rel r) = S.agents r + 1 ∧ S.world.cod (.rel r) = 1)
    ∧ (S.world.dom .world = 1 ∧ S.world.cod .world = 0) :=
  ⟨rfl, ⟨rfl, rfl⟩, ⟨rfl, rfl⟩, rfl, rfl⟩

/-- The translation of a composition copies the world to both sides, its
middle wires individuals, that of a black bubble replaces the world by a
world its relation reaches from the agents and the world, where the cut of
the diagram inside holds, and that of a white bubble is its cut. -/
theorem translate_def {n m k} (r : S.Rel) (d : Diagram S n m) (e : Diagram S m k) :
    (Diagram.comp .white d e).translate
        = Beta.Diagram.thread (d.translate ⨾ Beta.Diagram.guard (inds m)) e.translate
    ∧ (Diagram.bubble .black r d).translate
        = Beta.Diagram.hop (S.agents r) (access r ⨾ Beta.Diagram.guard isWorld)
          d.translate.neg
    ∧ (Diagram.bubble .white r d).translate = (Diagram.bubble .black r d).translate.neg :=
  ⟨rfl, rfl, rfl⟩

/-- The translation of a cut is the cut of the translation. -/
theorem translate_neg {n m} (d : Diagram S n m) : d.neg.translate = d.translate.neg :=
  Diagram.translate_neg d

/-- The agreement: the translation of a diagram reads in a model of beta, on
individuals and a world, as the diagram does at that world in the Kripke model
it represents. -/
theorem statement_agreement {K : Kripke S} {M : Beta.Model S.world} (rep : Represents K M)
    {n m} (d : Diagram S n m) (w : K.W) (xs ys : List K.D) (hx : xs.length = n)
    (hy : ys.length = m) :
    M.eval d.translate (xs.map rep.iD ++ [rep.iW w]) (ys.map rep.iD) ↔ K.eval d w xs ys :=
  rep.eval_translate d w xs ys hx hy

/-- The Kripke models are the models of beta of the signature of the
translation: each Kripke model is represented by a model of beta, and each
model of beta represents a Kripke model. -/
theorem statement_models (K : Kripke S) (M : Beta.Model S.world) :
    Nonempty (Represents K K.model) ∧ Nonempty (Represents (Kripke.ofModel M) M) :=
  ⟨⟨K.represents⟩, ⟨Kripke.represents_ofModel M⟩⟩

/-- The standard translation is exact: a semantic inclusion of diagrams of
gamma, in every Kripke model, is a derivation of NPR between their
translations, on individuals and a world. -/
theorem statement_translation {n m} (d e : Diagram S n m) :
    d ⊨ e ↔ Beta.Diagram.guard (inds n ⊗ isWorld) ⨾ d.translate
      ⨾ Beta.Diagram.guard (inds m) ≲ e.translate := entails_iff_translate d e

/-! ## Completeness -/

/-- The canonical model of a frame, on variables with an equality: the
individuals are the classes of the variables, the same at every world, the
worlds the theories with that equality, closed under the laws, and a world
reaches another, from the classes of agents, when the second holds all that
is necessary at the first of those agents. -/
theorem canonical_def (F : Frame S) (V : Type) (s : Setoid V) (r : S.Rel)
    (T T' : (canonical F V s).W) (as : List (Quotient s)) :
    (canonical F V s).D = Quotient s
    ∧ (canonical F V s).W = {T : Beta.Theory (calculus F) V // T.henkin.setoid = s}
    ∧ ((canonical F V s).R r T as T' ↔ ∀ a : Fin (S.agents r) → V, classes s a = as →
        ∀ {n} (x : Fin n → V) (q : Beta.Diagram S.flat n 0),
          T.1.mem (Fin.append a x) (nec r q) → T'.1.mem x q) :=
  ⟨rfl, rfl, Iff.rfl⟩

/-- The truth lemma: a diagram reads at a world of the canonical model, on
the classes of two tuples of variables, as what the theory of the world
holds of them. -/
theorem statement_truth [Countable S.flat.Box] (F : Frame S) (V : Type) [Countable V]
    {n m} (d : Diagram S n m) (s : Setoid V) (w : (canonical F V s).W) (x : Fin n → V)
    (y : Fin m → V) :
    (canonical F V s).eval d w (classes s x) (classes s y) ↔ w.1.henkin.Holds d.flat x y :=
  truth d s w x y

/-- If a diagram does not derive another from the laws of a frame,
a world of a canonical model has two tuples that the first relates and the
second does not. -/
theorem statement_root [Countable S.flat.Box] {F : Frame S} {n m}
    {d e : Diagram S n m} (h : ¬ d ≲[F] e) :
    ∃ (V : Type) (_ : Countable V) (s : Setoid V) (w : (canonical F V s).W)
      (xs ys : List (Quotient s)), xs.length = n ∧ ys.length = m
        ∧ (canonical F V s).eval d w xs ys ∧ ¬ (canonical F V s).eval e w xs ys :=
  exists_world h

/-- **Completeness** of gamma: what holds at every world of every Kripke
model with a constant domain, possibly empty, is derivable from the laws of
K, for any signature. -/
theorem statement_completeness {n m} (d e : Diagram S n m) (h : d ⊨ e) : d ≲[Frame.K] e :=
  complete h

/-- **Soundness and completeness**: the laws of K derive exactly what holds
at every world of every Kripke model with a constant domain. -/
theorem statement_soundness_completeness {n m} (d e : Diagram S n m) :
    (d ≲[Frame.K] e) ↔ d ⊨ e := derives_iff_entails d e

/-- The canonical models of a frame with no bridge law obey it: the laws D,
4 and 5 and the law of trust are canonical. -/
theorem statement_canonical [Countable S.flat.Box] {F : Frame S} {V : Type} [Countable V]
    (hb : ∀ d b p, ¬ F.bridge d b p) (s : Setoid V) : (canonical F V s).Obeys F :=
  canonical_obeys hb s

/-- **Soundness and completeness of a frame** with no bridge law and no
trust, for any signature: its laws, each relation with any of D, 4 and 5,
e.g. KD45 for belief and KD for desire, derive exactly what holds at every
world of every Kripke model with a constant domain whose relations are
serial, transitive and Euclidean as the frame says. -/
theorem statement_frame_completeness {F : Frame S} (hb : ∀ d b p, ¬ F.bridge d b p)
    (ht : ∀ t q o, ¬ F.trust t q o) {n m} (d e : Diagram S n m) : (d ≲[F] e) ↔ d ⊨[F] e :=
  derives_iff_valid hb ht d e

/-- **Soundness and completeness of a frame with trust** and no bridge law,
for countably many boxes and relations: its laws derive exactly what holds
at every world of every Kripke model with a constant domain that obeys the
frame, where a trusted request reaches every world that the obligation
does. -/
theorem statement_trust_completeness [Countable S.Box] [Countable S.Rel] {F : Frame S}
    (hb : ∀ d b p, ¬ F.bridge d b p) {n m} (d e : Diagram S n m) : (d ≲[F] e) ↔ d ⊨[F] e :=
  derives_iff_valid_of_countable hb d e

/-! ## The bridge law -/

/-- A Kripke model satisfies a frame when its relations are serial,
transitive and Euclidean as the frame says, every instance of the law
`desire_belief_possibility` of each of its bridges holds at every world, and
a trusted request reaches every world that the obligation does. -/
theorem satisfies_def (K : Kripke S) (F : Frame S) :
    K.Satisfies F ↔
      (∀ r, F.serial r → ∀ w as, as.length = S.agents r → ∃ v, K.R r w as v)
      ∧ (∀ r, F.transitive r → ∀ w as v u, K.R r w as v → K.R r v as u → K.R r w as u)
      ∧ (∀ r, F.euclidean r → ∀ w as v u, K.R r w as v → K.R r w as u → K.R r v as u)
      ∧ (∀ d b p, F.bridge d b p → ∀ (hb : S.agents b = S.agents d) (hp : S.agents p = 0)
          {n m} (a : Diagram S n m) (w : K.W) (xs ys : List K.D),
          xs.length = S.agents d + n → ys.length = m → K.eval (.necessary d a) w xs ys →
            K.eval ((Diagram.necessary b (.possible p a)).cast (by omega) rfl :
              Diagram S (S.agents d + n) m) w xs ys)
      ∧ (∀ t q o, F.trust t q o → S.dom t = S.agents q → S.cod t = 0 →
          S.agents o ≤ S.agents q → ∀ w as v, as.length = S.agents q → K.I w t as [] →
            K.R o w (as.drop (S.agents q - S.agents o)) v → K.R q w as v) :=
  ⟨fun h => ⟨h.serial, h.transitive, h.euclidean, h.bridge, h.trust⟩,
    fun h => ⟨h.1, h.2.1, h.2.2.1, h.2.2.2.1, h.2.2.2.2⟩⟩

/-- A Kripke model that obeys a frame satisfies it. -/
theorem statement_obeys_satisfies {K : Kripke S} {F : Frame S} (h : K.Obeys F) :
    K.Satisfies F := h.satisfies

/-- **Soundness and completeness of a frame with its bridges** and its
trusts, for countably many boxes and relations: its laws derive exactly what
holds at every world of every Kripke model with a constant domain that
satisfies the frame, in which the law of each bridge holds. -/
theorem statement_bridge_completeness [Countable S.Box] [Countable S.Rel] (F : Frame S) {n m}
    (d e : Diagram S n m) :
    (d ≲[F] e) ↔ ∀ (K : Kripke S), K.Satisfies F → ∀ (w : K.W) (xs ys : List K.D),
      xs.length = n → ys.length = m → K.eval d w xs ys → K.eval e w xs ys :=
  derives_iff_consequence d e

/-- The counterexample: two predicates of one individual and three relations
of no agent, with the bridge alone or, when `full`, with belief KD45 and
desire KD; the premise is `∀z (□_d Q z ∨ □_b □_p A z)` and the conclusion
`□_b ◇_p ∀z (Q z ∨ A z)`. -/
theorem bridge_def (full : Bool) (r d b p : Bridge.Mod) (t : Bool) :
    ((Bridge.frame full).serial r ↔ full = true ∧ (r = .belief ∨ r = .desire))
    ∧ ((Bridge.frame full).transitive r ↔ full = true ∧ r = .belief)
    ∧ ((Bridge.frame full).euclidean r ↔ full = true ∧ r = .belief)
    ∧ ((Bridge.frame full).bridge d b p ↔ d = .desire ∧ b = .belief ∧ p = .possibility)
    ∧ ¬ (Bridge.frame full).trust t d b
    ∧ Bridge.premise = Bridge.all (Bridge.or (Bridge.box .desire (Bridge.pred true))
        (Bridge.box .belief (Bridge.box .possibility (Bridge.pred false))))
    ∧ Bridge.conclusion = Bridge.box .belief (Bridge.dia .possibility
        (Bridge.all (Bridge.or (Bridge.pred true) (Bridge.pred false)))) :=
  ⟨Iff.rfl, Iff.rfl, Iff.rfl, Iff.rfl, id, rfl, rfl⟩

/-- **The bridge law is incomplete for its frame condition**, alone or with
belief KD45 and desire KD: the conclusion holds wherever the premise does in
every Kripke model with a constant domain that obeys the frame, and the laws
of the frame do not derive it. -/
theorem statement_bridge_incomplete (full : Bool) :
    (Bridge.premise ⊨[Bridge.frame full] Bridge.conclusion)
      ∧ ¬ (Bridge.premise ≲[Bridge.frame full] Bridge.conclusion) := bridge_incomplete full

/-! ## Telling -/

/-- A telling, `gamma.Tell`, from a speaker, a hearer and the inputs of a
diagram: the speaker is truthful, by the box `T`, and the diagram holds, or
the speaker lies and it does not, the hearer discarded. -/
theorem tell_def (T : S.Box) (hd : S.dom T = 1) (hc : S.cod T = 0) {n m} (a : Diagram S n m) :
    Diagram.tell T hd hc a
        = (Diagram.conj (Diagram.conj (.veracity T hd hc n m) (.content a)).neg
            (Diagram.conj (Diagram.veracity T hd hc n m).neg (Diagram.content a).neg).neg).neg
    ∧ Diagram.veracity T hd hc n m
        = (Diagram.tensor .white (.tensor .white (.gen .white (.box T)) (.gen .white .discard))
            (.full n m)).cast (by omega) (by omega)
    ∧ Diagram.content a = (Diagram.tensor .white (.top 2) a).cast rfl (Nat.zero_add m) :=
  ⟨rfl, rfl, rfl⟩

/-- A telling holds at a world exactly when the speaker is truthful there if
and only if what it tells holds. -/
theorem statement_tell (K : Kripke S) (T : S.Box) (hd : S.dom T = 1) (hc : S.cod T = 0) {n m}
    (a : Diagram S n m) (w : K.W) (xs ys : List K.D) (hx : xs.length = 2 + n)
    (hy : ys.length = m) :
    K.eval (.tell T hd hc a) w xs ys ↔ (K.I w T (xs.take 1) [] ↔ K.eval a w (xs.drop 2) ys) :=
  Kripke.eval_tell T hd hc a w xs ys hx hy

/-- `tell_truth`: a truthful speaker's telling is what it tells, in every
frame. -/
theorem law_tell_truth (F : Frame S) (T : S.Box) (hd : S.dom T = 1) (hc : S.cod T = 0) {n m}
    (a : Diagram S n m) :
    (Diagram.conj (.veracity T hd hc n m) (.tell T hd hc a)
        ≲[F] Diagram.conj (.veracity T hd hc n m) (.content a))
      ∧ (Diagram.conj (.veracity T hd hc n m) (.content a)
        ≲[F] Diagram.conj (.veracity T hd hc n m) (.tell T hd hc a)) :=
  tell_truth F T hd hc a

/-- `tell_lie`: a liar's telling is the complement of what it tells. -/
theorem law_tell_lie (F : Frame S) (T : S.Box) (hd : S.dom T = 1) (hc : S.cod T = 0) {n m}
    (a : Diagram S n m) :
    (Diagram.conj (Diagram.veracity T hd hc n m).neg (.tell T hd hc a)
        ≲[F] Diagram.conj (Diagram.veracity T hd hc n m).neg (Diagram.content a).neg)
      ∧ (Diagram.conj (Diagram.veracity T hd hc n m).neg (Diagram.content a).neg
        ≲[F] Diagram.conj (Diagram.veracity T hd hc n m).neg (.tell T hd hc a)) :=
  tell_lie F T hd hc a

/-- `tell_negation`: telling commutes with the cut. -/
theorem law_tell_negation (F : Frame S) (T : S.Box) (hd : S.dom T = 1) (hc : S.cod T = 0)
    {n m} (a : Diagram S n m) :
    (Diagram.tell T hd hc a.neg ≲[F] (Diagram.tell T hd hc a).neg)
      ∧ ((Diagram.tell T hd hc a).neg ≲[F] Diagram.tell T hd hc a.neg) :=
  tell_negation F T hd hc a

/-! ## The theory of agents -/

section Agents

open Agents (Mod Pred)

variable {B : Type} {dom cod : B → ℕ}

/-- The signature of `gamma.Model`: belief, desire and obligation of one
agent, necessity of none, requests and tellings of two, the box `T` of one
agent and the box `Trusted` of two. Its frame, or that of `gamma.EventModel`
when tellings are `events`: belief KD45, desire and obligation KD, the
bridge of desire, belief and necessity, and the trust of requests, and of
tellings when they are events; the frame of obligation and trust keeps the
last two. -/
theorem agents_def (events : Bool) (r d b p q o : Mod) (t : Pred B) :
    ((Agents.sig dom cod).agents r
        = match r with | .necessary => 0 | .request => 2 | .tell => 2 | _ => 1)
    ∧ (Agents.sig dom cod).dom .truthful = 1 ∧ (Agents.sig dom cod).dom .trusted = 2
    ∧ (Agents.sig dom cod).cod .truthful = 0 ∧ (Agents.sig dom cod).cod .trusted = 0
    ∧ ((Agents.frame (dom := dom) (cod := cod) events).serial r
        ↔ r = .believe ∨ r = .desire ∨ r = .should)
    ∧ ((Agents.frame (dom := dom) (cod := cod) events).transitive r ↔ r = .believe)
    ∧ ((Agents.frame (dom := dom) (cod := cod) events).euclidean r ↔ r = .believe)
    ∧ ((Agents.frame (dom := dom) (cod := cod) events).bridge d b p
        ↔ d = .desire ∧ b = .believe ∧ p = .necessary)
    ∧ ((Agents.frame (dom := dom) (cod := cod) events).trust t q o
        ↔ t = .trusted ∧ o = .should ∧ (q = .request ∨ (events = true ∧ q = .tell)))
    ∧ ((Agents.deontic (dom := dom) (cod := cod) events).serial r ↔ r = .should)
    ∧ ¬ (Agents.deontic (dom := dom) (cod := cod) events).transitive r
    ∧ ¬ (Agents.deontic (dom := dom) (cod := cod) events).euclidean r
    ∧ ¬ (Agents.deontic (dom := dom) (cod := cod) events).bridge d b p
    ∧ ((Agents.deontic (dom := dom) (cod := cod) events).trust t q o
        ↔ t = .trusted ∧ o = .should ∧ (q = .request ∨ (events = true ∧ q = .tell))) :=
  ⟨by cases r <;> rfl, rfl, rfl, rfl, rfl, Iff.rfl, Iff.rfl, Iff.rfl, Iff.rfl, Iff.rfl, Iff.rfl,
    id, id, id, Iff.rfl⟩

/-- `permission_duality`: permission is the cut of the obligation of the
cut, an identity of diagrams. -/
theorem permission_duality {n m} (d : Diagram (Agents.sig dom cod) n m) :
    (Diagram.necessary Mod.should d.neg).neg = .possible Mod.should d := rfl

/-- `obligation_consistency`, the law D: no two obligations conflict. -/
theorem law_obligation_consistency (events : Bool) {n m} (d : Diagram (Agents.sig dom cod) n m) :
    Diagram.necessary Mod.should d ≲[Agents.deontic events] .possible Mod.should d :=
  .inequation (.consistency _ rfl d)

/-- `trusted_request`: a trusted request is an obligation, `Trusted(r, s) &
Request(r, s, a) ⊸ Should(s, a)`, the two agents copied and the requester
discarded. -/
theorem law_agents_trusted_request (events : Bool) {n m}
    (a : Diagram (Agents.sig dom cod) n m) :
    Diagram.comp .white (.copyAgents 2 n)
        ((Diagram.tensor .white (.gen .white (.box Pred.trusted))
          (.necessary Mod.request a)).cast rfl (Nat.zero_add m))
      ≲[Agents.deontic events] (Diagram.comp .white
          (.unflat (Beta.Diagram.snd (S := (Agents.sig dom cod).flat) 1 (1 + n)))
          (Diagram.necessary (S := Agents.sig dom cod) Mod.should a)).cast
        (by omega) rfl :=
  law_trusted_request (Agents.deontic events) Pred.trusted Mod.request Mod.should
    ⟨rfl, rfl, .inl rfl⟩ 1 rfl rfl rfl a

/-- `trusted_telling`, where a telling is an event, the bubble of the
relation `tell`: a trusted telling is an obligation, `Trusted(r, s) &
Tell(r, s, a) ⊸ Should(s, a)`. -/
theorem law_agents_trusted_telling {n m} (a : Diagram (Agents.sig dom cod) n m) :
    Diagram.comp .white (.copyAgents 2 n)
        ((Diagram.tensor .white (.gen .white (.box Pred.trusted))
          (.necessary Mod.tell a)).cast rfl (Nat.zero_add m))
      ≲[Agents.deontic true] (Diagram.comp .white
          (.unflat (Beta.Diagram.snd (S := (Agents.sig dom cod).flat) 1 (1 + n)))
          (Diagram.necessary (S := Agents.sig dom cod) Mod.should a)).cast
        (by omega) rfl :=
  law_trusted_request (Agents.deontic true) Pred.trusted Mod.tell Mod.should
    ⟨rfl, rfl, .inr ⟨rfl, rfl⟩⟩ 1 rfl rfl rfl a

/-- The frame condition of obligation and trust: obligation is serial and,
where an agent `s` trusts an agent `r`, the worlds that the obligation of
`s` reaches are among those that the request of `r` to `s` does, and the
telling of `r` to `s` when tellings are events. -/
theorem deontic_def (events : Bool) (K : Kripke (Agents.sig dom cod)) :
    K.Obeys (Agents.deontic events) ↔
      (∀ w s, ∃ v, K.R .should w [s] v)
      ∧ (∀ w r s v, K.I w .trusted [r, s] [] → K.R .should w [s] v → K.R .request w [r, s] v)
      ∧ (events = true → ∀ w r s v, K.I w .trusted [r, s] [] → K.R .should w [s] v →
          K.R .tell w [r, s] v) :=
  Agents.obeys_deontic events K

/-- **Soundness and completeness of obligation and trust**, for countably
many boxes: the laws of obligation, KD, of trusted requests,
`trusted_request`, and of trusted tellings when tellings are events,
`trusted_telling`, derive exactly what holds at every world of every Kripke
model with a constant domain that obeys their frame. -/
theorem statement_deontic_completeness [Countable B] (events : Bool) {n m}
    (d e : Diagram (Agents.sig dom cod) n m) :
    (d ≲[Agents.deontic events] e) ↔ d ⊨[Agents.deontic events] e :=
  Agents.deontic_complete events d e

/-- **Soundness and completeness of the theory of agents**, for countably
many boxes: the laws of `gamma.Model`, or of `gamma.EventModel`, derive
exactly what holds at every world of every Kripke model with a constant
domain that satisfies their frame, in which the law
`desire_belief_possibility` holds. -/
theorem statement_agents_completeness [Countable B] (events : Bool) {n m}
    (d e : Diagram (Agents.sig dom cod) n m) :
    (d ≲[Agents.frame events] e) ↔ ∀ (K : Kripke (Agents.sig dom cod)),
      K.Satisfies (Agents.frame events) → ∀ (w : K.W) (xs ys : List K.D), xs.length = n →
        ys.length = m → K.eval d w xs ys → K.eval e w xs ys :=
  Agents.agents_complete events d e

end Agents

end DisCoLean.Statements.Gamma
