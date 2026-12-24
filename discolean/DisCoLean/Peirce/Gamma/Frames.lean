import DisCoLean.Peirce.Gamma.Canonical

/-!
# The canonical models obey the laws of a frame

The laws D, 4 and 5 are canonical: where a frame says that a relation is
serial, transitive or Euclidean, the relation of its canonical models is,
`canonical_serial`, `canonical_transitive` and `canonical_euclidean`. So is
the law of trust, `canonical_trust`: where the box of trust holds of the
agents of a request, the request reaches every world that the obligation
does. So the canonical models of a frame with no bridge law obey it,
`canonical_obeys`.
The law of a bridge is not: the canonical models satisfy it,
`canonical_satisfies`, as they do every law the frame derives,
`canonical_derives`, and need not obey its frame condition,
`Bridge.lean`.

Seriality builds a world, by `exists_accessible`: by the law `consistency`,
what is false is not necessary. Transitivity and Euclideanness build none:
the laws `positive_introspection` and `negative_introspection` say that what
is necessary, or possible, at a world is necessarily so, of the same agents,
copied to the bubble inside, `Theory.mem_copyAgents`. Trust builds none
either: the law `trusted_request` says that what a trusted request makes
necessary, the obligation does.
-/

namespace DisCoLean.Peirce.Gamma

open Beta (Colour)
open Beta.Diagram (discards)

variable {S : Signature} {F : Frame S} {V : Type}

/-! ## What the laws of a frame derive -/

/-- The law D: what is necessary by a serial relation is possible. -/
theorem nec_le_pos {r : S.Rel} (hr : F.serial r) {n} (q : Beta.Diagram S.flat n 0) :
    (calculus F).le (nec r q) (pos r q) := by
  show Diagram.unflat (nec r q) ≲[F] Diagram.unflat (pos r q)
  rw [unflat_nec, unflat_pos]
  exact .inequation (.consistency r hr _)

/-- The law 4: what is necessary by a transitive relation is necessarily
necessary, of the same agents. -/
theorem nec_le_nec_nec {r : S.Rel} (hr : F.transitive r) {n} (q : Beta.Diagram S.flat n 0) :
    (calculus F).le (nec r q)
      ((Diagram.copyAgents (S := S) (S.agents r) n).flat ⨾ nec r (nec r q)) := by
  show Diagram.unflat (nec r q) ≲[F] Diagram.comp .white
    (Diagram.unflat (Diagram.copyAgents (S := S) (S.agents r) n).flat)
    (Diagram.unflat (nec r (nec r q)))
  rw [Diagram.unflat_flat]
  exact .inequation (.positive_introspection r hr _)

/-- The law 5: what is possible by a Euclidean relation is necessarily
possible, of the same agents. -/
theorem pos_le_nec_pos {r : S.Rel} (hr : F.euclidean r) {n} (q : Beta.Diagram S.flat n 0) :
    (calculus F).le (pos r q)
      ((Diagram.copyAgents (S := S) (S.agents r) n).flat ⨾ nec r (pos r q)) := by
  show Diagram.unflat (pos r q) ≲[F] Diagram.comp .white
    (Diagram.unflat (Diagram.copyAgents (S := S) (S.agents r) n).flat)
    (Diagram.unflat (nec r (pos r q)))
  rw [Diagram.unflat_flat, unflat_nec, unflat_pos]
  exact .inequation (.negative_introspection r hr _)

/-- A predicate holds of agents and variables after the agents are copied
exactly when it holds of the agents, twice, and the variables. -/
theorem Theory.mem_copyAgents (T : Beta.Theory (calculus F) V) {k n} (a : Fin k → V)
    (x : Fin n → V) (p : Beta.Diagram S.flat (k + (k + n)) 0) :
    T.mem (Fin.append a x) ((Diagram.copyAgents (S := S) k n).flat ⨾ p)
      ↔ T.mem (Fin.append a (Fin.append a x)) p := by
  have h1 : T.henkin.cls (Fin.append a x) = T.henkin.cls a ++ T.henkin.cls x :=
    (T.henkin.cls_append (Fin.append a x)).trans (congrArg₂ (· ++ ·)
      (congrArg T.henkin.cls (Beta.append_comp_castAdd a x))
      (congrArg T.henkin.cls (Beta.append_comp_natAdd a x)))
  have h2 : T.henkin.cls (Fin.append a (Fin.append a x))
      = T.henkin.cls a ++ (T.henkin.cls a ++ T.henkin.cls x) :=
    (T.henkin.cls_append (Fin.append a (Fin.append a x))).trans (congrArg₂ (· ++ ·)
      (congrArg T.henkin.cls (Beta.append_comp_castAdd a (Fin.append a x)))
      ((congrArg T.henkin.cls (Beta.append_comp_natAdd a (Fin.append a x))).trans h1))
  have h3 : List.take k (T.henkin.cls (Fin.append a x))
      ++ List.take k (T.henkin.cls (Fin.append a x)) ++ List.drop k (T.henkin.cls (Fin.append a x))
      = T.henkin.cls (Fin.append a (Fin.append a x)) := by
    rw [h1, h2, List.take_left' (T.henkin.cls_length a), List.drop_left' (T.henkin.cls_length a),
      List.append_assoc]
  have hC : ∀ z : Fin (k + (k + n)) → V,
      T.henkin.Holds (Diagram.copyAgents (S := S) k n).flat (Fin.append a x) z
        ↔ ∀ i, T.henkin.Eq (z i) (Fin.append a (Fin.append a x) i) := by
    intro z
    refine (T.henkin.eval_iff _ (Fin.append a x) z).symm.trans ?_
    have e : (Diagram.copyAgents (S := S) k n).flat
        = (Beta.Diagram.tensor .white (Beta.Diagram.copies .white k)
          (Beta.Diagram.ids .white n)).cast rfl (Nat.add_assoc k k n) := by
      simp [Diagram.copyAgents]
    rw [e]
    refine (Beta.Model.eval_cast (M := T.henkin.model) rfl (Nat.add_assoc k k n) _ _ _).to_iff.trans
      ((((Beta.Model.isFun_copies (M := T.henkin.model) k).tensor
        (Beta.Model.isFun_ids n)).2 _ _).trans ?_)
    exact ⟨fun h => T.henkin.cls_eq_iff.1 (h.2.trans h3), fun h =>
      ⟨T.henkin.cls_length _, (T.henkin.cls_eq_iff.2 h).trans h3.symm⟩⟩
  refine (T.holds_pred _ _).symm.trans ((T.henkin.holds_comp _ _ _ _).trans ⟨?_, fun h => ?_⟩)
  · rintro ⟨z, hz, hp⟩
    exact T.mem_of_eq (fun i => T.henkin.eq_symm ((hC z).1 hz i)) ((T.holds_pred p z).1 hp)
  · exact ⟨Fin.append a (Fin.append a x), (hC _).2 fun i => T.henkin.eq_refl _,
      (T.holds_pred p _).2 h⟩

/-! ## The canonical models -/

/-- A relation that a frame says is serial is serial in its canonical
models. -/
theorem canonical_serial [Countable S.flat.Box] [Countable V] (s : Setoid V) (r : S.Rel)
    (hr : F.serial r) (w : (canonical F V s).W) (as : List (Quotient s))
    (has : as.length = S.agents r) : ∃ v, (canonical F V s).R r w as v := by
  obtain ⟨T, hT⟩ := w
  obtain ⟨a, rfl⟩ := exists_classes s as has
  have h : ¬ T.mem (Fin.append a Fin.elim0) (nec r (discards .white 0).neg) := fun h => by
    have h1 : T.mem (Fin.append a Fin.elim0) (nec r (discards .white 0)).neg := by
      simpa [pos] using T.mono h (nec_le_pos hr _)
    exact (T.neg _ _).1 h1 (T.mono (T.top _) (nec_top F r 0))
  obtain ⟨T', hacc, -⟩ := exists_accessible (r := r) T a Fin.elim0 (discards .white 0) h
  obtain ⟨hs, hR⟩ := reaches hT a hacc
  exact ⟨⟨T', hs⟩, hR⟩

/-- A relation that a frame says is transitive is transitive in its
canonical models. -/
theorem canonical_transitive (s : Setoid V) (r : S.Rel) (hr : F.transitive r)
    (w : (canonical F V s).W) (as : List (Quotient s)) (v u : (canonical F V s).W)
    (h1 : (canonical F V s).R r w as v) (h2 : (canonical F V s).R r v as u) :
    (canonical F V s).R r w as u := fun a ha _ x q hq =>
  h2 a ha x q (h1 a ha (Fin.append a x) (nec r q)
    ((Theory.mem_copyAgents w.1 a x _).1 (w.1.mono hq (nec_le_nec_nec hr q))))

/-- A relation that a frame says is Euclidean is Euclidean in its canonical
models. -/
theorem canonical_euclidean (s : Setoid V) (r : S.Rel) (hr : F.euclidean r)
    (w : (canonical F V s).W) (as : List (Quotient s)) (v u : (canonical F V s).W)
    (h1 : (canonical F V s).R r w as v) (h2 : (canonical F V s).R r w as u) :
    (canonical F V s).R r v as u := by
  intro a ha n x q hq
  by_contra hn
  have h3 : w.1.mem (Fin.append a x) (pos r q.neg) := by
    simpa [pos] using (w.1.neg _ (nec r q)).2 fun h => hn (h2 a ha x q h)
  have h4 := h1 a ha (Fin.append a x) (pos r q.neg)
    ((Theory.mem_copyAgents w.1 a x _).1 (w.1.mono h3 (pos_le_nec_pos hr q.neg)))
  exact (v.1.neg _ (nec r q)).1 (by simpa [pos] using h4) hq

/-- What a frame derives holds at every world of its canonical models: the
theory of a world is closed under the laws. -/
theorem canonical_derives [Countable S.flat.Box] [Countable V] (s : Setoid V) {n m}
    {d e : Diagram S n m} (h : d ≲[F] e) (w : (canonical F V s).W) (xs ys : List (Quotient s))
    (hx : xs.length = n) (hy : ys.length = m) (hd : (canonical F V s).eval d w xs ys) :
    (canonical F V s).eval e w xs ys := by
  obtain ⟨x, rfl⟩ := exists_classes s xs hx
  obtain ⟨y, rfl⟩ := exists_classes s ys hy
  have hg : (calculus F).le d.flat.graph e.flat.graph := by
    show Diagram.comp .white (.tensor .white (Diagram.unflat d.flat)
        (Diagram.unflat (Beta.Diagram.ids .white m))) (Diagram.unflat (Beta.Diagram.cups .white m))
      ≲[F] Diagram.comp .white (.tensor .white (Diagram.unflat e.flat)
        (Diagram.unflat (Beta.Diagram.ids .white m))) (Diagram.unflat (Beta.Diagram.cups .white m))
    rw [Diagram.unflat_flat, Diagram.unflat_flat]
    exact .comp .white (.tensor .white h (.refl _)) (.refl _)
  exact (truth e s w x y).2 (w.1.mono ((truth d s w x y).1 hd) hg)

/-- A trusted request is an obligation in the canonical models: where the
box of trust holds of the agents of a request, the worlds that the obligation
reaches, the request does, since the law `trusted_request` holds at every
world, of every predicate. -/
theorem canonical_trust [Countable S.flat.Box] [Countable V] (s : Setoid V) (t : S.Box)
    (q o : S.Rel) (hF : F.trust t q o) (hd : S.dom t = S.agents q) (hc : S.cod t = 0)
    (ho : S.agents o ≤ S.agents q) (w : (canonical F V s).W) (as : List (Quotient s))
    (v : (canonical F V s).W) (_ : as.length = S.agents q)
    (ht : (canonical F V s).I w t as [])
    (hv : (canonical F V s).R o w (as.drop (S.agents q - S.agents o)) v) :
    (canonical F V s).R q w as v := by
  intro a ha n x p hp
  subst ha
  have hq : S.agents q = (S.agents q - S.agents o) + S.agents o := by omega
  have hxs : classes s (Fin.append a x) = classes s a ++ classes s x := by
    rw [classes_append, Beta.append_comp_castAdd, Beta.append_comp_natAdd]
  have hla : (classes s a).length = S.agents q := classes_length s a
  have hl : (classes s (Fin.append a x)).length = S.agents q + n := classes_length s _
  have he : classes s (Fin.elim0 : Fin 0 → V) = [] := by simp [classes]
  have htake : (classes s (Fin.append a x)).take (S.agents q) = classes s a := by
    rw [hxs, List.take_left' hla]
  have hdt : ((classes s (Fin.append a x)).drop (S.agents q - S.agents o)).take (S.agents o)
      = (classes s a).drop (S.agents q - S.agents o) := by
    rw [hxs, ← drop_take_add, ← hq, List.take_left' hla]
  have hdd : ((classes s (Fin.append a x)).drop (S.agents q - S.agents o)).drop (S.agents o)
      = classes s x := by
    rw [List.drop_drop, ← hq, hxs, List.drop_left' hla]
  have hnec : (canonical F V s).eval (.necessary q (.unflat p)) w
      (classes s (Fin.append a x)) [] :=
    Eq.mp (congrArg ((canonical F V s).eval (.necessary q (.unflat p)) w
        (classes s (Fin.append a x))) he)
      ((truth (Diagram.necessary q (Diagram.unflat p)) s w (Fin.append a x) Fin.elim0).2
        ((w.1.holds_pred _ _).2 (by simpa [← unflat_nec] using hp)))
  have hlaw := canonical_derives s
    (.inequation (.trusted_request t q o hF _ hd hc hq (Diagram.unflat p))) w
    (classes s (Fin.append a x)) [] hl rfl
    ((Kripke.eval_trusted t q _ hd hc _ _ w _ [] hl).2
      ⟨Eq.mpr (congrArg (fun l => (canonical F V s).I w t l []) htake) ht, hnec⟩)
  have h2 := (Kripke.eval_obliged o _ (Diagram.unflat p) _ w _ [] (hl.trans (by omega))).1 hlaw
  have h3 := h2 v (Eq.mpr (congrArg (fun l => (canonical F V s).R o w l v) hdt) hv)
  have h4 : (canonical F V s).eval (.unflat p) v (classes s x) (classes s Fin.elim0) :=
    Eq.mp (congrArg₂ ((canonical F V s).eval (.unflat p) v) hdd he.symm) h3
  have h5 := (truth (Diagram.unflat p) s v x Fin.elim0).1 h4
  rw [Diagram.flat_unflat] at h5
  exact (v.1.holds_pred p x).1 h5

/-- The canonical models of a frame satisfy it: its relations are serial,
transitive and Euclidean as the frame says, and the law of each bridge holds
at every world, since the frame derives it. -/
theorem canonical_satisfies [Countable S.flat.Box] [Countable V] (s : Setoid V) :
    (canonical F V s).Satisfies F where
  serial := canonical_serial s
  transitive := canonical_transitive s
  euclidean := canonical_euclidean s
  bridge d b p hF hb hp _ _ a w xs ys hx hy :=
    canonical_derives s (.inequation (.desire_belief_possibility d b p hF hb hp a)) w xs ys hx hy
  trust := canonical_trust s

/-- The canonical models of a frame with no bridge law obey it. -/
theorem canonical_obeys [Countable S.flat.Box] [Countable V]
    (hb : ∀ d b p, ¬ F.bridge d b p) (s : Setoid V) : (canonical F V s).Obeys F :=
  ⟨canonical_serial s, canonical_transitive s, canonical_euclidean s,
    fun d b p h => (hb d b p h).elim, canonical_trust s⟩

end DisCoLean.Peirce.Gamma
