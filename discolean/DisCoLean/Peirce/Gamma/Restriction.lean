import DisCoLean.Peirce.Beta.Completeness
import DisCoLean.Peirce.Gamma.Laws

/-!
# A diagram is a diagram of its own boxes and relations

A diagram of gamma has finitely many boxes and accessibility relations,
`Diagram.boxes` and `Diagram.rels`, those inside its bubbles included, and
completeness for a countable signature is completeness for any, as in
`Beta/Restriction.lean`:

* `S.sub P Q` is the signature of the boxes that satisfy `P` and the
  relations that satisfy `Q`, and `Diagram.incl` reads a diagram of these as
  a diagram of all of them; a diagram is one of any boxes and relations that
  hold its own, `Diagram.exists_incl`;
* what these derive, all the boxes and relations derive, `Derives.incl`: each
  law of gamma is the same law, and a derivation of NPR between diagrams
  with bubbles for boxes is one, by the completeness of NPR, since a model of
  the boxes and bubbles of `S` is one of those of `S.sub P Q`,
  `Model.pull`;
* a Kripke model of these is a Kripke model of all of them, `Kripke.extend`,
  the other boxes relating nothing and each of the other relations reaching
  a world from itself alone, so that it obeys a frame with no bridge law and
  no trust when the model does, `Kripke.extend_obeys`, and a diagram reads
  in it as it did, `Kripke.eval_incl`.
-/

namespace DisCoLean.Peirce.Gamma

open Beta (Colour)

variable {S : Signature}

/-- The signature of the boxes and the relations that satisfy two
predicates. -/
abbrev Signature.sub (S : Signature) (P : S.Box → Prop) (Q : S.Rel → Prop) : Signature where
  Box := {B // P B}
  dom B := S.dom B.1
  cod B := S.cod B.1
  Rel := {r // Q r}
  agents r := S.agents r.1

variable {P : S.Box → Prop} {Q : S.Rel → Prop}

/-- A generator of some of the boxes is a generator of all of them. -/
def Gen.incl : {n m : ℕ} → Gen (S.sub P Q) n m → Gen S n m
  | _, _, .unit => .unit
  | _, _, .wire => .wire
  | _, _, .swap => .swap
  | _, _, .copy => .copy
  | _, _, .discard => .discard
  | _, _, .merge => .merge
  | _, _, .start => .start
  | _, _, .box R => .box R.1
  | _, _, .converse R => .converse R.1

namespace Diagram

/-- A diagram of some of the boxes and relations is a diagram of all of
them. -/
def incl : {n m : ℕ} → Diagram (S.sub P Q) n m → Diagram S n m
  | _, _, gen c g => gen c g.incl
  | _, _, comp c d e => comp c d.incl e.incl
  | _, _, tensor c d e => tensor c d.incl e.incl
  | _, _, bubble c r d => bubble c r.1 d.incl
  | _, _, bubbleOp c r d => bubbleOp c r.1 d.incl

/-- A diagram of beta of some of the boxes and bubbles is one of all of
them. -/
def flatIncl : {n m : ℕ} → Beta.Diagram (S.sub P Q).flat n m → Beta.Diagram S.flat n m
  | _, _, .unit c => .unit c
  | _, _, .wire c => .wire c
  | _, _, .swap c => .swap c
  | _, _, .copy c => .copy c
  | _, _, .discard c => .discard c
  | _, _, .merge c => .merge c
  | _, _, .start c => .start c
  | _, _, .box c B =>
    match B with
    | .inl R => .box (S := S.flat) c (.inl R.1)
    | .inr a => .box (S := S.flat) c (.inr ⟨a.r.1, a.n, a.m, a.d.incl⟩)
  | _, _, .converse c B =>
    match B with
    | .inl R => .converse (S := S.flat) c (.inl R.1)
    | .inr a => .converse (S := S.flat) c (.inr ⟨a.r.1, a.n, a.m, a.d.incl⟩)
  | _, _, .comp c d e => .comp c (flatIncl d) (flatIncl e)
  | _, _, .tensor c d e => .tensor c (flatIncl d) (flatIncl e)

theorem flat_incl {n m} (d : Diagram (S.sub P Q) n m) : d.incl.flat = flatIncl d.flat := by
  induction d with
  | gen c g => cases g <;> rfl
  | comp c d e ihd ihe => simp [incl, flat, flatIncl, ihd, ihe]
  | tensor c d e ihd ihe => simp [incl, flat, flatIncl, ihd, ihe]
  | bubble c r d | bubbleOp c r d => rfl

theorem incl_unflat {n m} (q : Beta.Diagram (S.sub P Q).flat n m) :
    (unflat q).incl = unflat (flatIncl q) := by
  induction q with
  | box c B => cases B <;> rfl
  | converse c B => cases B <;> rfl
  | comp c d e ihd ihe => simp [incl, unflat, flatIncl, ihd, ihe]
  | tensor c d e ihd ihe => simp [incl, unflat, flatIncl, ihd, ihe]
  | _ => rfl

@[simp] theorem flatIncl_cast {n m n' m'} (h : n = n') (h' : m = m')
    (q : Beta.Diagram (S.sub P Q).flat n m) :
    flatIncl (q.cast h h') = (flatIncl q).cast h h' := by
  subst h; subst h'; rfl

@[simp] theorem flatIncl_op {n m} (q : Beta.Diagram (S.sub P Q).flat n m) :
    flatIncl q.op = (flatIncl q).op := by
  induction q with
  | box c B => cases B <;> rfl
  | converse c B => cases B <;> rfl
  | comp c d e ihd ihe => simp [flatIncl, Beta.Diagram.op, ihd, ihe]
  | tensor c d e ihd ihe => simp [flatIncl, Beta.Diagram.op, ihd, ihe]
  | _ => rfl

@[simp] theorem flatIncl_ids (c : Colour) (n : ℕ) :
    flatIncl (Beta.Diagram.ids c n : Beta.Diagram (S.sub P Q).flat n n) = .ids c n := by
  induction n <;> simp_all [Beta.Diagram.ids, flatIncl]

@[simp] theorem flatIncl_swapLast (c : Colour) (m : ℕ) :
    flatIncl (Beta.Diagram.swapLast c m : Beta.Diagram (S.sub P Q).flat (m + 1) (1 + m))
      = .swapLast c m := by
  induction m <;> simp_all [Beta.Diagram.swapLast, flatIncl]

@[simp] theorem flatIncl_swaps (c : Colour) (n m : ℕ) :
    flatIncl (Beta.Diagram.swaps c n m : Beta.Diagram (S.sub P Q).flat (n + m) (m + n))
      = .swaps c n m := by
  induction m <;> simp_all [Beta.Diagram.swaps, flatIncl]

@[simp] theorem flatIncl_copies (c : Colour) (n : ℕ) :
    flatIncl (Beta.Diagram.copies c n : Beta.Diagram (S.sub P Q).flat n (n + n))
      = .copies c n := by
  induction n <;> simp_all [Beta.Diagram.copies, flatIncl]

@[simp] theorem flatIncl_discards (c : Colour) (n : ℕ) :
    flatIncl (Beta.Diagram.discards c n : Beta.Diagram (S.sub P Q).flat n 0)
      = .discards c n := by
  induction n <;> simp_all [Beta.Diagram.discards, flatIncl]

@[simp] theorem flatIncl_merges (c : Colour) (n : ℕ) :
    flatIncl (Beta.Diagram.merges c n : Beta.Diagram (S.sub P Q).flat (n + n) n)
      = .merges c n := by
  simp [Beta.Diagram.merges]

@[simp] theorem flatIncl_snd (n m : ℕ) :
    flatIncl (Beta.Diagram.snd (S := (S.sub P Q).flat) n m)
      = Beta.Diagram.snd (S := S.flat) n m := by
  simp [Beta.Diagram.snd, flatIncl]

@[simp] theorem incl_cast {n m n' m'} (h : n = n') (h' : m = m')
    (d : Diagram (S.sub P Q) n m) : (d.cast h h').incl = d.incl.cast h h' := by
  subst h; subst h'; rfl

@[simp] theorem incl_neg {n m} (d : Diagram (S.sub P Q) n m) : d.neg.incl = d.incl.neg := by
  induction d <;> simp_all [incl, neg]

@[simp] theorem incl_ids (n : ℕ) : (ids n : Diagram (S.sub P Q) n n).incl = ids n := by
  simp [incl_unflat]

@[simp] theorem incl_top (n : ℕ) : (top n : Diagram (S.sub P Q) n 0).incl = top n := by
  simp [incl_unflat]

@[simp] theorem incl_conj {n m} (d e : Diagram (S.sub P Q) n m) :
    (conj d e).incl = conj d.incl e.incl := by
  simp [conj, incl_unflat, flat_incl, Beta.Diagram.conj, flatIncl]

@[simp] theorem incl_copyAgents (k n : ℕ) :
    (copyAgents k n : Diagram (S.sub P Q) (k + n) (k + (k + n))).incl = copyAgents k n := by
  simp [copyAgents, incl_unflat, flatIncl]

/-- The boxes of a diagram, those inside its bubbles too. -/
def boxes : {n m : ℕ} → Diagram S n m → List S.Box
  | _, _, gen _ (.box R) => [R]
  | _, _, gen _ (.converse R) => [R]
  | _, _, gen _ _ => []
  | _, _, comp _ d e => d.boxes ++ e.boxes
  | _, _, tensor _ d e => d.boxes ++ e.boxes
  | _, _, bubble _ _ d => d.boxes
  | _, _, bubbleOp _ _ d => d.boxes

/-- The accessibility relations of a diagram. -/
def rels : {n m : ℕ} → Diagram S n m → List S.Rel
  | _, _, gen _ _ => []
  | _, _, comp _ d e => d.rels ++ e.rels
  | _, _, tensor _ d e => d.rels ++ e.rels
  | _, _, bubble _ r d => r :: d.rels
  | _, _, bubbleOp _ r d => r :: d.rels

/-- A diagram is a diagram of any boxes and relations that hold its own. -/
theorem exists_incl {n m} (d : Diagram S n m) (hB : ∀ R ∈ d.boxes, P R)
    (hR : ∀ r ∈ d.rels, Q r) : ∃ d' : Diagram (S.sub P Q) n m, d'.incl = d := by
  induction d with
  | gen c g =>
    cases g with
    | box R =>
      exact ⟨(gen c (.box (Subtype.mk R (hB R (by simp [boxes])))) : Diagram (S.sub P Q) _ _),
        rfl⟩
    | converse R =>
      exact ⟨(gen c (.converse (Subtype.mk R (hB R (by simp [boxes])))) :
        Diagram (S.sub P Q) _ _), rfl⟩
    | unit => exact ⟨gen c .unit, rfl⟩
    | wire => exact ⟨gen c .wire, rfl⟩
    | swap => exact ⟨gen c .swap, rfl⟩
    | copy => exact ⟨gen c .copy, rfl⟩
    | discard => exact ⟨gen c .discard, rfl⟩
    | merge => exact ⟨gen c .merge, rfl⟩
    | start => exact ⟨gen c .start, rfl⟩
  | comp c d e hd he =>
    obtain ⟨d', rfl⟩ := hd (fun R h => hB R (by simp [boxes, h]))
      (fun r h => hR r (by simp [rels, h]))
    obtain ⟨e', rfl⟩ := he (fun R h => hB R (by simp [boxes, h]))
      (fun r h => hR r (by simp [rels, h]))
    exact ⟨comp c d' e', rfl⟩
  | tensor c d e hd he =>
    obtain ⟨d', rfl⟩ := hd (fun R h => hB R (by simp [boxes, h]))
      (fun r h => hR r (by simp [rels, h]))
    obtain ⟨e', rfl⟩ := he (fun R h => hB R (by simp [boxes, h]))
      (fun r h => hR r (by simp [rels, h]))
    exact ⟨tensor c d' e', rfl⟩
  | bubble c r d hd =>
    obtain ⟨d', rfl⟩ := hd (fun R h => hB R (by simpa [boxes] using h))
      (fun r' h => hR r' (by simp [rels, h]))
    exact ⟨(bubble c (Subtype.mk r (hR r (by simp [rels]))) d' : Diagram (S.sub P Q) _ _), rfl⟩
  | bubbleOp c r d hd =>
    obtain ⟨d', rfl⟩ := hd (fun R h => hB R (by simpa [boxes] using h))
      (fun r' h => hR r' (by simp [rels, h]))
    exact ⟨(bubbleOp c (Subtype.mk r (hR r (by simp [rels]))) d' : Diagram (S.sub P Q) _ _),
      rfl⟩

end Diagram

/-! ## Derivations -/

theorem Wiring.incl {n m} {g : Diagram (S.sub P Q) n m} (hg : Wiring g) : Wiring g.incl := by
  induction hg with
  | gen c h =>
    rename_i g
    exact .gen c (by cases g <;> exact h)
  | comp c _ _ ihd ihe => exact .comp c ihd ihe
  | tensor c _ _ ihd ihe => exact .tensor c ihd ihe

/-- The frame of some of the relations. -/
def Frame.sub (F : Frame S) (P : S.Box → Prop) (Q : S.Rel → Prop) : Frame (S.sub P Q) :=
  ⟨fun r => F.serial r.1, fun r => F.transitive r.1, fun r => F.euclidean r.1,
    fun d b p => F.bridge d.1 b.1 p.1, fun t q o => F.trust t.1 q.1 o.1⟩

theorem Equation.incl {n m} {d e : Diagram (S.sub P Q) n m} (h : Equation d e) :
    Equation d.incl e.incl := by
  cases h with
  | rigidity_left r hg d =>
    simpa [Diagram.incl] using Equation.rigidity_left r.1 hg.incl d.incl
  | rigidity_right r d hg =>
    simpa [Diagram.incl] using Equation.rigidity_right r.1 d.incl hg.incl
  | rigidity_tensor r d hg =>
    simpa [Diagram.incl] using Equation.rigidity_tensor r.1 d.incl hg.incl

theorem Inequation.incl {F : Frame S} {n m} {d e : Diagram (S.sub P Q) n m}
    (h : Inequation (F.sub P Q) d e) : Inequation F d.incl e.incl := by
  cases h with
  | distribution r a b => simpa [Diagram.incl] using Inequation.distribution r.1 a.incl b.incl
  | necessitation r n => simpa [Diagram.incl] using Inequation.necessitation (F := F) r.1 n
  | consistency r hr d => simpa [Diagram.incl] using Inequation.consistency r.1 hr d.incl
  | positive_introspection r hr d =>
    simpa [Diagram.incl] using Inequation.positive_introspection r.1 hr d.incl
  | negative_introspection r hr d =>
    simpa [Diagram.incl] using Inequation.negative_introspection r.1 hr d.incl
  | desire_belief_possibility d b p h hb hp a =>
    simpa [Diagram.incl] using
      Inequation.desire_belief_possibility d.1 b.1 p.1 h hb hp a.incl
  | trusted_request t q o h j hd hc hq a =>
    simpa [Diagram.incl, Diagram.incl_unflat, Gen.incl] using
      Inequation.trusted_request t.1 q.1 o.1 h j hd hc hq a.incl

/-- A model of the boxes and the bubbles of `S` is one of those of some of
its boxes and relations. -/
def Model.pull (M : Beta.Model S.flat) (P : S.Box → Prop) (Q : S.Rel → Prop) :
    Beta.Model (S.sub P Q).flat where
  X := M.X
  R
    | .inl R => M.R (.inl R.1)
    | .inr a => M.R (.inr ⟨a.r.1, a.n, a.m, a.d.incl⟩)

theorem Model.eval_pull (M : Beta.Model S.flat) {n m} (q : Beta.Diagram (S.sub P Q).flat n m) :
    ∀ xs ys : List M.X, (Model.pull M P Q).eval q xs ys ↔ M.eval (Diagram.flatIncl q) xs ys := by
  induction q with
  | box c B => intro xs ys; cases B <;> cases c <;> exact Iff.rfl
  | converse c B => intro xs ys; cases B <;> cases c <;> exact Iff.rfl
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

/-- What some of the boxes and relations derive, all of them do. -/
theorem Derives.incl {F : Frame S} {n m} {d e : Diagram (S.sub P Q) n m}
    (h : d ≲[F.sub P Q] e) : d.incl ≲[F] e.incl := by
  induction h with
  | refl d => exact .refl _
  | trans _ _ ih ih' => exact ih.trans ih'
  | npr h =>
    refine .npr (Beta.complete _ _ fun M xs ys hx hy hd => ?_)
    rw [Diagram.flat_incl, ← Model.eval_pull] at hd ⊢
    exact Beta.soundness h (Model.pull M P Q) xs ys hx hy hd
  | equation h => exact .equation h.incl
  | equation_symm h => exact .equation_symm h.incl
  | inequation h => exact .inequation h.incl
  | comp c _ _ ih ih' => exact .comp c ih ih'
  | tensor c _ _ ih ih' => exact .tensor c ih ih'
  | bubble r _ ih => exact .bubble r.1 ih
  | bubbleOp r _ ih => exact .bubbleOp r.1 ih
  | negate _ ih => simpa using ih.negate

/-! ## Kripke models -/

/-- A Kripke model of some of the boxes and relations is one of all of them:
the other boxes relate nothing, and each of the other relations reaches a
world from itself alone, which is serial, transitive and Euclidean. -/
def Kripke.extend (K : Kripke (S.sub P Q)) : Kripke S where
  W := K.W
  D := K.D
  R r w as v := (∃ h : Q r, K.R ⟨r, h⟩ w as v) ∨ (¬ Q r ∧ w = v)
  I w B xs ys := ∃ h : P B, K.I w ⟨B, h⟩ xs ys

/-- The extension of a Kripke model that obeys a frame with no bridge law
and no trust obeys it. -/
theorem Kripke.extend_obeys {F : Frame S} (hb : ∀ d b p, ¬ F.bridge d b p)
    (ht : ∀ t q o, ¬ F.trust t q o) {K : Kripke (S.sub P Q)} (hK : K.Obeys (F.sub P Q)) :
    K.extend.Obeys F where
  serial r hr w as has := by
    by_cases hQ : Q r
    · obtain ⟨v, hv⟩ := hK.serial ⟨r, hQ⟩ hr w as has
      exact ⟨v, .inl ⟨hQ, hv⟩⟩
    · exact ⟨w, .inr ⟨hQ, rfl⟩⟩
  transitive r hr w as v u := by
    rintro (⟨hQ, h1⟩ | ⟨hQ, rfl⟩) (⟨hQ', h2⟩ | ⟨hQ', rfl⟩)
    · exact .inl ⟨hQ, hK.transitive ⟨r, hQ⟩ hr w as v u h1 h2⟩
    · exact (hQ' hQ).elim
    · exact (hQ hQ').elim
    · exact .inr ⟨hQ, rfl⟩
  euclidean r hr w as v u := by
    rintro (⟨hQ, h1⟩ | ⟨hQ, rfl⟩) (⟨hQ', h2⟩ | ⟨hQ', rfl⟩)
    · exact .inl ⟨hQ, hK.euclidean ⟨r, hQ⟩ hr w as v u h1 h2⟩
    · exact (hQ' hQ).elim
    · exact (hQ hQ').elim
    · exact .inr ⟨hQ, rfl⟩
  bridge d b p h := (hb d b p h).elim
  trust t q o h := (ht t q o h).elim

theorem Kripke.extend_R (K : Kripke (S.sub P Q)) (r : (S.sub P Q).Rel) (w : K.W)
    (as : List K.D) (v : K.W) : K.extend.R r.1 w as v ↔ K.R r w as v :=
  ⟨fun h => h.elim (fun ⟨_, h⟩ => h) fun h => (h.1 r.2).elim, fun h => .inl ⟨r.2, h⟩⟩

theorem Kripke.eval_incl (K : Kripke (S.sub P Q)) {n m} (d : Diagram (S.sub P Q) n m) :
    ∀ (w : K.W) (xs ys : List K.D), K.extend.eval d.incl w xs ys ↔ K.eval d w xs ys := by
  induction d with
  | gen c g =>
    intro w xs ys
    cases g with
    | box R =>
      have h : (∃ h : P R.1, K.I w ⟨R.1, h⟩ xs ys) ↔ K.I w R xs ys :=
        ⟨fun ⟨_, h⟩ => h, fun h => ⟨R.2, h⟩⟩
      cases c
      · exact h
      · exact not_congr h
    | converse R =>
      have h : (∃ h : P R.1, K.I w ⟨R.1, h⟩ ys xs) ↔ K.I w R ys xs :=
        ⟨fun ⟨_, h⟩ => h, fun h => ⟨R.2, h⟩⟩
      cases c
      · exact h
      · exact not_congr h
    | _ => cases c <;> exact Iff.rfl
  | comp c d e hd he =>
    intro w xs ys
    cases c
    · exact exists_congr fun zs => and_congr Iff.rfl (and_congr (hd w xs zs) (he w zs ys))
    · exact forall_congr' fun zs => imp_congr Iff.rfl (or_congr (hd w xs zs) (he w zs ys))
  | tensor c d e hd he =>
    intro w xs ys
    cases c
    · exact and_congr (hd _ _ _) (he _ _ _)
    · exact or_congr (hd _ _ _) (he _ _ _)
  | bubble c r d hd =>
    intro w xs ys
    have h : (∀ v, K.extend.R r.1 w (xs.take (S.agents r.1)) v →
        K.extend.eval d.incl v (xs.drop (S.agents r.1)) ys) ↔
        ∀ v, K.R r w (xs.take (S.agents r.1)) v → K.eval d v (xs.drop (S.agents r.1)) ys :=
      forall_congr' fun v => imp_congr (K.extend_R r w _ v) (hd v _ _)
    cases c
    · exact h
    · exact not_congr h
  | bubbleOp c r d hd =>
    intro w ys xs
    have h : (∀ v, K.extend.R r.1 w (xs.take (S.agents r.1)) v →
        K.extend.eval d.incl v (xs.drop (S.agents r.1)) ys) ↔
        ∀ v, K.R r w (xs.take (S.agents r.1)) v → K.eval d v (xs.drop (S.agents r.1)) ys :=
      forall_congr' fun v => imp_congr (K.extend_R r w _ v) (hd v _ _)
    cases c
    · exact h
    · exact not_congr h

end DisCoLean.Peirce.Gamma
