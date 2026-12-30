import DisCoLean.Peirce.Gamma.Frames
import DisCoLean.Peirce.Gamma.Countable
import DisCoLean.Peirce.Gamma.Restriction

/-!
# Completeness of gamma

Every inclusion of diagrams that holds at every world of every Kripke model
with a constant domain is derivable from the laws of gamma, `complete`:
quantified modal logic K with many modalities, the Barcan formula and its
converse. So is, from the laws of a frame with no bridge law and no trust,
every inclusion that holds in the Kripke models that obey the frame,
`complete_frame`: each relation with any of the laws D, 4 and 5, e.g. KD45
for belief and KD for desire, since the canonical models obey the frame,
`canonical_obeys`.

The law of a trust, `trusted_request`, is complete for its frame condition,
a trusted request reaching every world that the obligation does, for
countably many boxes and relations, `complete_of_trust`: the canonical models
obey it too. The restriction below does not carry it to any signature, since
a trusted request of the diagrams may oblige by a relation outside them.

The law of a bridge, `desire_belief_possibility`, is complete for the Kripke
models in which it holds, `complete_of_satisfies`, for countably many boxes
and relations, and not for those that obey its frame condition,
`bridge_incomplete` in `Bridge.lean`.

If `d` does not derive `e`, the predicate `gap d e` of the tuples that `d`
relates to one that `e` does not is not false, `le_of_gap_le`. A theory holds
it of a tuple of variables, `exists_world`: on the numbers, starting from
what the laws prove of them, `Beta.Calculus.free`, or, if the predicate says
there is no individual, on no variable at all, `Beta.Calculus.closed`, since
the domain of a Kripke model may be empty. The theory is a world of the
canonical model, where, by the truth lemma, `d` relates two tuples that `e`
does not.

For an arbitrary signature, the two diagrams are restricted to the boxes and
the relations they use, `Restriction.lean`. There are finitely many of these,
so the diagrams of the restricted signature are countable, `Countable.lean`.
-/

namespace DisCoLean.Peirce.Gamma

open Beta (Colour)
open Beta.Diagram (discards starts fst conj)

variable {S : Signature} {F : Frame S}

/-! ## The gap between two diagrams -/

/-- The predicate of the tuples that `d` relates to one that `e` does not. -/
def gap {n m} (d e : Diagram S n m) : Beta.Diagram S.flat n 0 :=
  (conj d.flat e.flat.neg).dom

namespace Derives

variable {n m : ℕ} {p q : Beta.Diagram S.flat n m}

theorem unflat_neg (h : Diagram.unflat p ≲[F] Diagram.unflat q) :
    Diagram.unflat q.neg ≲[F] Diagram.unflat p.neg := by
  simpa using h.negate

theorem unflat_comp {k} (h : Diagram.unflat p ≲[F] Diagram.unflat q)
    (g : Beta.Diagram S.flat m k) :
    Diagram.unflat (p ⨾ g) ≲[F] Diagram.unflat (q ⨾ g) :=
  .comp .white h (.refl _)

theorem unflat_conj (a : Beta.Diagram S.flat n m)
    (h : Diagram.unflat p ≲[F] Diagram.unflat q) :
    Diagram.unflat (conj a p) ≲[F] Diagram.unflat (conj a q) :=
  .comp .white (.comp .white (.refl _) (.tensor .white (.refl _) h)) (.refl _)

end Derives

/-- If the laws refute the gap between two diagrams, the first derives the
second: either `e` holds or the gap does, and this is monotone in the gap. -/
theorem le_of_gap_le {n m} {d e : Diagram S n m}
    (h : (calculus F).le (gap d e) (discards .white n).neg) : d ≲[F] e := by
  let Φ (P : Beta.Diagram S.flat n 0) : Beta.Diagram S.flat n m :=
    (conj e.flat.neg (P ⨾ starts .white m).neg).neg
  have hΦ : Diagram.unflat (Φ (gap d e)) ≲[F] Diagram.unflat (Φ (discards .white n).neg) :=
    (((Derives.unflat_comp h _).unflat_neg).unflat_conj _).unflat_neg
  have hd : Beta.Derives d.flat (Φ (gap d e)) :=
    Beta.complete _ _ fun M xs ys hx hy hd => by
      simp only [Φ, Beta.Model.eval_neg, Beta.Model.eval_conj _ _ xs ys hx hy]
      rintro ⟨he, hg⟩
      exact hg ⟨[], rfl, ⟨ys, hy, (Beta.Model.eval_conj _ _ xs ys hx hy).2
        ⟨hd, (Beta.Model.eval_neg _ _ _).2 he⟩, ((Beta.Model.isFun_discards m).2 ys []).2
          ⟨hy, rfl⟩⟩, (Beta.Model.eval_starts m [] ys).2 ⟨hy, rfl⟩⟩
  have he : Beta.Derives (Φ (discards .white n).neg) e.flat :=
    Beta.complete _ _ fun M xs ys hx hy h => by
      simp only [Φ, Beta.Model.eval_neg, Beta.Model.eval_conj _ _ xs ys hx hy] at h
      by_contra hne
      refine h ⟨hne, ?_⟩
      rintro ⟨zs, hz, hb, -⟩
      exact (Beta.Model.eval_neg _ _ _).1 hb
        (((Beta.Model.isFun_discards n).2 xs zs).2 ⟨hx, List.length_eq_zero_iff.1 hz⟩)
  exact (Derives.npr (by simpa using hd)).trans (hΦ.trans (Derives.npr (by simpa using he)))

/-! ## The root world -/

/-- At a world of the canonical model that holds the gap between two
diagrams of a tuple, the first relates the tuple to one that the second does
not. -/
theorem exists_eval_of_mem [Countable S.flat.Box] {V : Type} [Countable V] (s : Setoid V)
    (w : (canonical F V s).W) {n m} (d e : Diagram S n m) (x : Fin n → V)
    (h : w.1.mem x (gap d e)) :
    ∃ y : Fin m → V, (canonical F V s).eval d w (classes s x) (classes s y)
      ∧ ¬ (canonical F V s).eval e w (classes s x) (classes s y) := by
  obtain ⟨y, hy, -⟩ := (w.1.henkin.holds_comp _ _ x _).1 ((w.1.holds_pred (gap d e) x).2 h)
  have h2 := (w.1.henkin.eval_iff _ x y).2 hy
  have h3 := (Beta.Model.eval_conj (M := w.1.henkin.model) _ _ _ _ (w.1.henkin.cls_length x)
    (w.1.henkin.cls_length y)).1 h2
  exact ⟨y, (truth d s w x y).2 ((w.1.henkin.eval_iff _ x y).1 h3.1), fun hc =>
    (Beta.Model.eval_neg (M := w.1.henkin.model) _ _ _).1 h3.2
      ((w.1.henkin.eval_iff _ x y).2 ((truth e s w x y).1 hc))⟩

/-- The Kripke model of one world and one individual, where every relation
and every box holds: it obeys every frame. -/
def Kripke.point (S : Signature) : Kripke S :=
  ⟨Unit, Unit, fun _ _ _ _ => True, fun _ _ _ _ => True⟩

theorem Kripke.point_obeys (F : Frame S) : (Kripke.point S).Obeys F :=
  ⟨fun _ _ _ _ _ => ⟨(), trivial⟩, fun _ _ _ _ _ _ _ _ => trivial,
    fun _ _ _ _ _ _ _ _ => trivial, fun _ _ _ _ _ _ _ _ => ⟨(), trivial, trivial⟩,
    fun _ _ _ _ _ _ _ _ _ _ _ _ _ => trivial⟩

/-- Every frame is consistent: its laws do not prove that nothing holds, of
any number of wires, since the model of one world and one individual obeys
it. -/
theorem Frame.consistent (F : Frame S) (N : ℕ) :
    ¬ (calculus F).le (discards .white N) (discards .white N).neg := fun h => by
  have h1 := soundness h (Kripke.point S) (Kripke.point_obeys F) () (List.replicate N ()) []
    List.length_replicate rfl
  have h2 : ((Kripke.point S).flat ()).eval (discards .white N) (List.replicate N ()) [] :=
    ((Beta.Model.isFun_discards (M := (Kripke.point S).flat ()) N).2 (List.replicate N ()) []).2
      ⟨List.length_replicate, rfl⟩
  exact (Beta.Model.eval_neg (M := (Kripke.point S).flat ()) _ _ _).1
    ((Kripke.eval_unflat _ () _ _).1 (h1 ((Kripke.eval_unflat _ () _ _).2 h2))) h2

/-- **The root world**: if a diagram does not derive another, a world of a
canonical model has two tuples that the first relates and the second does
not. -/
theorem exists_world [Countable S.flat.Box] {n m} {d e : Diagram S n m}
    (h : ¬ d ≲[F] e) :
    ∃ (V : Type) (_ : Countable V) (s : Setoid V) (w : (canonical F V s).W)
      (xs ys : List (Quotient s)), xs.length = n ∧ ys.length = m
        ∧ (canonical F V s).eval d w xs ys ∧ ¬ (canonical F V s).eval e w xs ys := by
  have hp : ¬ (calculus F).le (gap d e) (discards .white n).neg := fun hp => h (le_of_gap_le hp)
  by_cases hE : (calculus F).le (gap d e) ((fst n 1).op ⨾ discards .white (n + 1)).neg
  · obtain rfl : n = 0 := by
      by_contra hn
      obtain ⟨k, rfl⟩ := Nat.exists_eq_succ_of_ne_zero hn
      exact hp ((calculus F).trans hE ((calculus F).of_derives
        (Beta.le_fst_op_of_pos (0 : Fin (k + 1))).negate))
    obtain ⟨T, hT⟩ := ((calculus F).closed (gap d e) hp hE).exists_theory
    have hm : T.mem Fin.elim0 (gap d e) :=
      hT Fin.elim0 _ ((calculus F).of_derives (Beta.ren_elim0_comp (gap d e)).1)
    obtain ⟨y, h1, h2⟩ := exists_eval_of_mem (V := Empty) T.henkin.setoid ⟨T, rfl⟩ d e Fin.elim0 hm
    exact ⟨Empty, inferInstance, T.henkin.setoid, ⟨T, rfl⟩, _, _, classes_length _ _,
      classes_length _ _, h1, h2⟩
  · let s : Beta.Family.Stage S.flat ℕ := ⟨n, fun i => i.1, gap d e⟩
    have hs : s.Ok ((calculus F).free F.consistent) := by
      rintro ⟨N, hx, hN⟩
      let ρ : Fin N → Fin (n + 1) := fun i =>
        if h : i.1 < n then Fin.castAdd 1 ⟨i.1, h⟩ else Fin.last n
      have hρ : ρ ∘ Beta.below (fun i : Fin n => i.1) hx = Fin.castAdd 1 := by
        funext i
        simp [ρ, Beta.below]
        rfl
      have h1 := (calculus F).trans ((calculus F).lift ρ hN)
        ((calculus F).of_derives (Beta.ren_ren _ _ _).1)
      rw [hρ] at h1
      have h2 := (calculus F).forall_intro ((calculus F).trans h1 ((calculus F).of_derives
        ((Beta.Derives.comp_left .white (Beta.fst_eqv_ren n 1).2 _).trans
          ((Beta.IsMap.fst n 1).comp_neg (gap d e)).2)))
      have h4 : Beta.Derives (conj (gap d e) ((fst n 1).op ⨾ discards .white (n + 1)))
          ((fst n 1).op ⨾ (fst n 1 ⨾ gap d e)) :=
        (Beta.conj_comm _ _).1.trans ((Beta.conj_fst_op_comp _ (gap d e)).1.trans
          (.comp_right .white _ (Beta.conj_le_right _ _)))
      exact hE ((calculus F).le_neg_of_top_le
        ((calculus F).trans h2 ((calculus F).of_derives h4.negate)))
    obtain ⟨T, hT⟩ := (s.family _ hs).exists_theory
    have hm : T.mem (fun i : Fin n => i.1) (gap d e) :=
      hT (fun i : Fin n => i.1) (gap d e) (Beta.Family.Stage.holds_of_le
        (F := (calculus F).free F.consistent) s id ((Beta.Derives.equation_symm (.id_left _)).trans
          (.comp_left .white (Beta.ren_id n).2 _)))
    obtain ⟨y, h1, h2⟩ := exists_eval_of_mem (V := ℕ) T.henkin.setoid ⟨T, rfl⟩ d e _ hm
    exact ⟨ℕ, inferInstance, T.henkin.setoid, ⟨T, rfl⟩, _, _, classes_length _ _,
      classes_length _ _, h1, h2⟩

/-! ## Completeness -/

/-- Completeness of the laws of a frame that its canonical models obey, for
countably many boxes and bubbles. -/
theorem complete_of_canonical [Countable S.flat.Box]
    (hcan : ∀ (V : Type) [Countable V] (s : Setoid V), (canonical F V s).Obeys F) {n m}
    {d e : Diagram S n m} (h : d ⊨[F] e) : d ≲[F] e := by
  by_contra hde
  obtain ⟨V, _, s, w, xs, ys, hx, hy, h1, h2⟩ := exists_world hde
  exact h2 (h _ (hcan V s) w xs ys hx hy h1)

/-- **Completeness of a frame**, with its bridges, for the Kripke models that
satisfy it, in which the law of each bridge holds: what holds at every world
of every one of them is derivable from the laws of the frame, for countably
many boxes and relations. The canonical models are such models,
`canonical_satisfies`. -/
theorem complete_of_satisfies [Countable S.Box] [Countable S.Rel] {n m} {d e : Diagram S n m}
    (h : Consequence F d e) : d ≲[F] e := by
  by_contra hde
  obtain ⟨V, _, s, w, xs, ys, hx, hy, h1, h2⟩ := exists_world hde
  exact h2 (h _ (canonical_satisfies s) w xs ys hx hy h1)

/-- **Soundness and completeness of a frame**, with its bridges, for the
Kripke models that satisfy it. -/
theorem derives_iff_consequence [Countable S.Box] [Countable S.Rel] {n m}
    (d e : Diagram S n m) : (d ≲[F] e) ↔ Consequence F d e :=
  ⟨Derives.consequence, complete_of_satisfies⟩

/-- What holds in the Kripke models that satisfy a frame holds in those that
obey it. -/
theorem Consequence.valid {n m} {d e : Diagram S n m} (h : Consequence F d e) : d ⊨[F] e :=
  fun K hK => h K hK.satisfies

/-- Completeness of the laws of a frame with no bridge law, for countably
many boxes and bubbles: the canonical models obey it, its trusted requests
included, `canonical_trust`. -/
theorem complete_of_countable [Countable S.flat.Box] (hb : ∀ d b p, ¬ F.bridge d b p) {n m}
    {d e : Diagram S n m} (h : d ⊨[F] e) : d ≲[F] e :=
  complete_of_canonical (fun _ _ s => canonical_obeys hb s) h

/-- **Completeness of a frame with trust** and no bridge law, for countably
many boxes and relations: what holds at every world of every Kripke model
that obeys the frame, where a trusted request reaches every world that the
obligation does, is derivable from its laws. -/
theorem complete_of_trust [Countable S.Box] [Countable S.Rel] (hb : ∀ d b p, ¬ F.bridge d b p)
    {n m} {d e : Diagram S n m} (h : d ⊨[F] e) : d ≲[F] e :=
  complete_of_countable hb h

/-- **Soundness and completeness of a frame with trust** and no bridge law,
for countably many boxes and relations. -/
theorem derives_iff_valid_of_countable [Countable S.Box] [Countable S.Rel]
    (hb : ∀ d b p, ¬ F.bridge d b p) {n m} (d e : Diagram S n m) : (d ≲[F] e) ↔ d ⊨[F] e :=
  ⟨soundness, complete_of_trust hb⟩

/-- **Completeness of a frame** with no bridge law and no trust, for any
signature: what holds at every world of every Kripke model that obeys the
frame, its relations serial, transitive or Euclidean as the frame says, is
derivable from its laws. -/
theorem complete_frame (hb : ∀ d b p, ¬ F.bridge d b p) (ht : ∀ t q o, ¬ F.trust t q o) {n m}
    {d e : Diagram S n m} (h : d ⊨[F] e) : d ≲[F] e := by
  obtain ⟨d', hd⟩ := Diagram.exists_incl (P := fun R => R ∈ d.boxes ++ e.boxes)
    (Q := fun r => r ∈ d.rels ++ e.rels) d (fun R hR => List.mem_append_left _ hR)
    fun r hr => List.mem_append_left _ hr
  obtain ⟨e', he⟩ := Diagram.exists_incl (P := fun R => R ∈ d.boxes ++ e.boxes)
    (Q := fun r => r ∈ d.rels ++ e.rels) e (fun R hR => List.mem_append_right _ hR)
    fun r hr => List.mem_append_right _ hr
  have : Countable {R // R ∈ d.boxes ++ e.boxes} :=
    (List.finite_toSet (d.boxes ++ e.boxes)).countable.to_subtype
  have : Countable {r // r ∈ d.rels ++ e.rels} :=
    (List.finite_toSet (d.rels ++ e.rels)).countable.to_subtype
  have h' : d'.incl ⊨[F] e'.incl := by rw [hd, he]; exact h
  have key := Derives.incl (complete_of_countable (F := F.sub _ _) (d := d') (e := e')
    (fun d b p => hb d.1 b.1 p.1) fun K hK w xs ys hx hy hd' => (K.eval_incl e' w xs ys).1
      (h' K.extend (Kripke.extend_obeys hb ht hK) w xs ys hx hy ((K.eval_incl d' w xs ys).2 hd')))
  rwa [hd, he] at key

/-- **Soundness and completeness of a frame** with no bridge law and no
trust, for any signature. -/
theorem derives_iff_valid (hb : ∀ d b p, ¬ F.bridge d b p) (ht : ∀ t q o, ¬ F.trust t q o)
    {n m} (d e : Diagram S n m) : (d ≲[F] e) ↔ d ⊨[F] e :=
  ⟨soundness, complete_frame hb ht⟩

/-- **Completeness** of gamma: what holds at every world of every Kripke
model, with a constant domain, is derivable from the laws of K. -/
theorem complete {n m} {d e : Diagram S n m} (h : d ⊨ e) : d ≲[Frame.K] e :=
  complete_frame (fun _ _ _ h => h) (fun _ _ _ h => h) ((valid_K d e).2 h)

/-- **Soundness and completeness** of gamma: the laws of K derive exactly what
holds at every world of every Kripke model with a constant domain. -/
theorem derives_iff_entails {n m} (d e : Diagram S n m) : (d ≲[Frame.K] e) ↔ d ⊨ e :=
  ⟨fun h => (valid_K d e).1 (soundness h), complete⟩

end DisCoLean.Peirce.Gamma
