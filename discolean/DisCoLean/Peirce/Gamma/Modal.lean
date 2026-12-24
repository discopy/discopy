import DisCoLean.Peirce.Gamma.Laws
import DisCoLean.Peirce.Beta.Saturation

/-!
# What is necessary at a world

The laws of gamma on the predicates of beta of the boxes and the bubbles,
which is where the theories of `Beta/Saturation.lean` live. `calculus F` is
the derivations of gamma in a frame as a calculus that extends NPR, `nec r q`
the necessity of a predicate and `pos r q` its possibility.

The wires are kept apart from the modal reasoning:

* `Beta.Diagram.IsWiring`: a diagram of beta with no box, e.g. a renaming,
  `isWiring_ren`, and it is a diagram of wires alone of gamma,
  `wiring_unflat`;
* `pos_comp`: a diagram of wires alone goes through a possibility, the law
  `rigidity_left`;
* `nec_ren`: a renaming goes through a necessity, beside its agents;
* `Theory.mem_pos_ex`, the Barcan formula as it is used: if a theory says
  that witnesses are possible, it says of some variables that they are
  possible witnesses.

`necFamily`: what a theory says is necessary, for a relation and agents, is a
family of filters with witnesses. So a world has a world for each possibility,
on the same variables, `exists_accessible`: if a theory does not say that the
cut of a predicate is necessary, a theory holds the predicate and all that is
necessary. The two have the same equality, `Theory.eq_iff_of_accessible`,
since a predicate of wires alone is necessary where it holds,
`nec_of_wiring`.

A bubble holds of two tuples exactly when the graph of the diagram inside is
necessary, `Theory.holds_bubble`: the graph of a bubble is the bubble of the
graph, `graph_nec`, by the laws `rigidity_right` and `rigidity_tensor`.
-/

namespace DisCoLean.Peirce

/-! ## Diagrams with no box -/

namespace Beta.Diagram

variable {S : Beta.Signature}

/-- A diagram of beta with no box. -/
def IsWiring : {n m : ℕ} → Diagram S n m → Prop
  | _, _, box _ _ => False
  | _, _, converse _ _ => False
  | _, _, comp _ d e => IsWiring d ∧ IsWiring e
  | _, _, tensor _ d e => IsWiring d ∧ IsWiring e
  | _, _, _ => True

theorem isWiring_cast {n m n' m'} (h : n = n') (h' : m = m') {d : Diagram S n m} :
    (d.cast h h').IsWiring ↔ d.IsWiring := by
  subst h; subst h'; rfl

theorem isWiring_op {n m} (d : Diagram S n m) : d.op.IsWiring ↔ d.IsWiring := by
  induction d <;> simp_all [op, IsWiring, and_comm]

theorem isWiring_ids (c : Colour) (n : ℕ) : (ids c n : Diagram S n n).IsWiring := by
  induction n <;> simp_all [ids, IsWiring]

theorem isWiring_discards (c : Colour) (n : ℕ) : (discards c n : Diagram S n 0).IsWiring := by
  induction n <;> simp_all [discards, IsWiring]

theorem isWiring_swapLast (c : Colour) (m : ℕ) :
    (swapLast c m : Diagram S (m + 1) (1 + m)).IsWiring := by
  induction m <;> simp_all [swapLast, IsWiring, isWiring_ids]

theorem isWiring_swaps (c : Colour) (n m : ℕ) :
    (swaps c n m : Diagram S (n + m) (m + n)).IsWiring := by
  induction m <;> simp_all [swaps, IsWiring, isWiring_cast, isWiring_ids, isWiring_swapLast]

theorem isWiring_copies (c : Colour) (n : ℕ) : (copies c n : Diagram S n (n + n)).IsWiring := by
  induction n <;> simp_all [copies, IsWiring, isWiring_cast, isWiring_ids, isWiring_swaps]

theorem isWiring_fst (n j : ℕ) : (fst n j : Diagram S (n + j) n).IsWiring :=
  ⟨isWiring_ids _ _, isWiring_discards _ _⟩

theorem isWiring_proj : ∀ (n : ℕ) (i : Fin n), (proj n i : Diagram S n 1).IsWiring
  | 0, i => i.elim0
  | n + 1, i => by
    induction i using Fin.lastCases with
    | last => simp [last, IsWiring, isWiring_discards]
    | cast j => simp [init, IsWiring, isWiring_ids, isWiring_proj n j]

theorem isWiring_tuple {N : ℕ} : ∀ (n : ℕ) (t : Fin n → Diagram S N 1),
    (∀ i, (t i).IsWiring) → (tuple n t).IsWiring
  | 0, _, _ => isWiring_discards _ _
  | n + 1, _, h => ⟨isWiring_copies _ _, isWiring_tuple n _ fun _ => h _, h _⟩

theorem isWiring_ren {N n} (f : Fin n → Fin N) : (ren f : Diagram S N n).IsWiring :=
  isWiring_tuple _ _ fun _ => isWiring_proj _ _

theorem isWiring_neg {n m} (d : Diagram S n m) : d.neg.IsWiring ↔ d.IsWiring := by
  induction d <;> simp_all [neg, IsWiring]

theorem isWiring_cups (c : Colour) (n : ℕ) : (cups c n : Diagram S (n + n) 0).IsWiring :=
  ⟨(isWiring_op _).2 (isWiring_copies c n), isWiring_discards c n⟩

theorem isWiring_graph {n m} {d : Diagram S n m} (h : d.IsWiring) : d.graph.IsWiring :=
  ⟨⟨h, isWiring_ids _ _⟩, isWiring_cups _ _⟩

end Beta.Diagram

/-- A predicate of the last wires, beside the others and before any
predicate of those, is in the predicate of the last wires. -/
theorem Beta.ids_tensor_comp_le {S : Beta.Signature} {k n} (w : Beta.Diagram S n 0)
    (q : Beta.Diagram S (k + 0) 0) :
    (Beta.Diagram.ids .white k ⊗ w) ⨾ q ≲ Beta.Diagram.snd k n ⨾ w :=
  Beta.complete _ _ fun M xs ys hx hy h => by
    obtain ⟨zs, hz, ⟨-, hw⟩, -⟩ := h
    have hs := ((Beta.Model.isFun_discards (M := M) k).tensor
      (Beta.Model.isFun_ids n)).cast rfl (Nat.zero_add n)
    have hd : zs.drop k = [] := List.drop_eq_nil_of_le (by omega)
    rw [hd] at hw
    obtain rfl := List.length_eq_zero_iff.1 hy
    exact ⟨xs.drop k, by simp [hx], (hs.2 xs _).2 ⟨hx, by simp⟩, hw⟩

namespace Gamma

open Beta (Colour)
open Beta.Diagram (ren conj impl discards ids fst)

variable {S : Signature}

/-- A diagram of beta with no box is a diagram of wires alone of gamma. -/
theorem wiring_unflat : ∀ {n m : ℕ} (q : Beta.Diagram S.flat n m), q.IsWiring →
    Wiring (Diagram.unflat q)
  | _, _, .unit c, _ => .gen c trivial
  | _, _, .wire c, _ => .gen c trivial
  | _, _, .swap c, _ => .gen c trivial
  | _, _, .copy c, _ => .gen c trivial
  | _, _, .discard c, _ => .gen c trivial
  | _, _, .merge c, _ => .gen c trivial
  | _, _, .start c, _ => .gen c trivial
  | _, _, .box _ _, h => h.elim
  | _, _, .converse _ _, h => h.elim
  | _, _, .comp c d e, h => .comp c (wiring_unflat d h.1) (wiring_unflat e h.2)
  | _, _, .tensor c d e, h => .tensor c (wiring_unflat d h.1) (wiring_unflat e h.2)

/-! ## The calculus of gamma -/

/-- The derivations of gamma in a frame, on the predicates of beta of the
boxes and the bubbles: a calculus that extends NPR. -/
def calculus (F : Frame S) : Beta.Calculus S.flat where
  le p q := Diagram.unflat p ≲[F] Diagram.unflat q
  of_derives h := .npr (by simpa using h)
  trans := Derives.trans
  comp _ _ _ h := .comp .white (.refl _) h
  conj _ _ _ h := .comp .white (.comp .white (.refl _) (.tensor .white (.refl _) h)) (.refl _)
  neg h := by simpa using h.negate

/-- The necessity of a predicate, of the agents and its variables. -/
def nec (r : S.Rel) {n} (q : Beta.Diagram S.flat n 0) : Beta.Diagram S.flat (S.agents r + n) 0 :=
  .box (S := S.flat) .white (.inr ⟨r, n, 0, Diagram.unflat q⟩)

/-- The possibility of a predicate, the cut of the necessity of its cut. -/
def pos (r : S.Rel) {n} (q : Beta.Diagram S.flat n 0) : Beta.Diagram S.flat (S.agents r + n) 0 :=
  (nec r q.neg).neg

theorem unflat_nec (r : S.Rel) {n} (q : Beta.Diagram S.flat n 0) :
    Diagram.unflat (nec r q) = Diagram.necessary r (Diagram.unflat q) := rfl

theorem unflat_pos (r : S.Rel) {n} (q : Beta.Diagram S.flat n 0) :
    Diagram.unflat (pos r q) = Diagram.possible r (Diagram.unflat q) := by
  simp [pos, unflat_nec, Diagram.neg, Colour.swap]

theorem nec_eq (r : S.Rel) {n} (q : Beta.Diagram S.flat n 0) : nec r q = (pos r q.neg).neg := by
  simp [pos]

theorem Diagram.conj_unflat {n m} (a b : Beta.Diagram S.flat n m) :
    Diagram.conj (Diagram.unflat a) (Diagram.unflat b)
      = Diagram.unflat (Beta.Diagram.conj a b) := by
  simp [Diagram.conj]

variable (F : Frame S) (r : S.Rel)

/-- Necessity is monotone, the rule of necessitation. -/
theorem nec_mono {n} {p q : Beta.Diagram S.flat n 0} (h : (calculus F).le p q) :
    (calculus F).le (nec r p) (nec r q) := Derives.bubble r h

theorem pos_mono {n} {p q : Beta.Diagram S.flat n 0} (h : (calculus F).le p q) :
    (calculus F).le (pos r p) (pos r q) :=
  (calculus F).neg (nec_mono F r ((calculus F).neg h))

/-- What is true is necessary. -/
theorem nec_top (n : ℕ) :
    (calculus F).le (discards .white (S.agents r + n)) (nec r (discards .white n)) :=
  .inequation (.necessitation r n)

/-- Two necessities are the necessity of both, by distribution. -/
theorem nec_conj {n} (p q : Beta.Diagram S.flat n 0) :
    (calculus F).le (conj (nec r p) (nec r q)) (nec r (conj p q)) := by
  have h1 : (calculus F).le (nec r p) (nec r (impl q (conj p q))) :=
    nec_mono F r ((calculus F).of_derives (Beta.le_impl_conj p q))
  have h2 : (calculus F).le (conj (nec r (impl q (conj p q))) (nec r q)) (nec r (conj p q)) := by
    have h := Derives.inequation (F := F)
      (Inequation.distribution r (Diagram.unflat q) (Diagram.unflat (conj p q)))
    simp only [← Diagram.unflat_neg, Diagram.conj_unflat, ← unflat_nec] at h
    exact h
  exact (calculus F).trans ((calculus F).conj_left _ h1) h2

/-- A diagram of wires alone goes through a possibility, beside its agents:
the law `rigidity_left`. -/
theorem pos_comp {n' n} {w : Beta.Diagram S.flat n' n} (hw : w.IsWiring)
    (p : Beta.Diagram S.flat n 0) :
    (calculus F).Eqv (pos r (w ⨾ p)) ((ids .white (S.agents r) ⊗ w) ⨾ pos r p) := by
  have h := Equation.rigidity_left r (wiring_unflat w hw) (Diagram.unflat p)
  constructor
  · show Diagram.unflat (pos r (w ⨾ p)) ≲[F] Diagram.comp .white
      (.tensor .white (Diagram.ids _) (Diagram.unflat w)) (Diagram.unflat (pos r p))
    rw [unflat_pos, unflat_pos]
    exact .equation h
  · show Diagram.comp .white (.tensor .white (Diagram.ids _) (Diagram.unflat w))
      (Diagram.unflat (pos r p)) ≲[F] Diagram.unflat (pos r (w ⨾ p))
    rw [unflat_pos, unflat_pos]
    exact .equation_symm h

/-- A renaming goes through a necessity, beside its agents. -/
theorem nec_ren {N n} (f : Fin n → Fin N) (p : Beta.Diagram S.flat n 0) :
    (calculus F).Eqv (nec r (ren f ⨾ p))
      (ren (Fin.append (Fin.castAdd N) (Fin.natAdd (S.agents r) ∘ f)) ⨾ nec r p) := by
  have hW : Beta.IsMap (ids .white (S.agents r) ⊗ ren f : Beta.Diagram S.flat _ _) :=
    (Beta.IsMap.ids _).tensor (Beta.IsMap.ren f)
  have h1 : (calculus F).Eqv (pos r (ren f ⨾ p).neg) (pos r (ren f ⨾ p.neg)) :=
    ⟨pos_mono F r ((calculus F).of_derives ((Beta.IsMap.ren f).comp_neg p).1),
      pos_mono F r ((calculus F).of_derives ((Beta.IsMap.ren f).comp_neg p).2)⟩
  have h2 := (h1.trans (pos_comp F r (Beta.Diagram.isWiring_ren f) p.neg)).neg
  rw [← nec_eq] at h2
  refine h2.trans (.of_eqv ((hW.comp_neg _).trans ?_))
  rw [← nec_eq]
  exact Beta.Eqv.comp .white (Beta.ids_tensor_ren _ f).symm (.refl _)

/-- A predicate of wires alone is necessary where it holds: the necessity of
identity and of distinctness. -/
theorem nec_of_wiring {n} {e : Beta.Diagram S.flat n 0} (he : e.IsWiring) :
    (calculus F).le (Beta.Diagram.snd (S.agents r) n ⨾ e) (nec r e) := by
  have h1 := (pos_comp F r ((Beta.Diagram.isWiring_neg e).2 he) (discards .white 0)).1
  have h2 : (calculus F).le (pos r e.neg) (pos r (e.neg ⨾ discards .white 0)) :=
    pos_mono F r ((calculus F).of_derives (Beta.Derives.equation_symm (.id_right e.neg)))
  have h3 := (calculus F).neg ((calculus F).trans ((calculus F).trans h2 h1)
    ((calculus F).of_derives (Beta.ids_tensor_comp_le e.neg _)))
  rw [← nec_eq] at h3
  exact (calculus F).trans ((calculus F).of_derives
    (by simpa using ((Beta.IsMap.snd _ _).comp_neg e.neg).2)) h3

/-! ## The graph of a bubble -/

theorem Diagram.comp_cast {n n' m k} (h : n = n') (x : Diagram S n m) (y : Diagram S m k) :
    Diagram.comp .white (x.cast h rfl) y = (Diagram.comp .white x y).cast h rfl := by
  subst h; rfl

theorem Diagram.unflat_cast {n m n' m'} (h : n = n') (h' : m = m')
    (q : Beta.Diagram S.flat n m) :
    Diagram.unflat (q.cast h h') = (Diagram.unflat q).cast h h' := by
  subst h; subst h'; rfl

theorem Derives.cast {n m n' m'} (h : n = n') (h' : m = m') {d e : Diagram S n m}
    (hd : d ≲[F] e) : d.cast h h' ≲[F] e.cast h h' := by
  subst h; subst h'; exact hd

theorem calculus_cast {n n'} (h : n = n') {p q : Beta.Diagram S.flat n 0}
    (hpq : (calculus F).Eqv p q) : (calculus F).Eqv (p.cast h rfl) (q.cast h rfl) := by
  subst h; exact hpq

/-- The graph of a diagram of gamma: the diagram beside the identity, before
the cup. -/
theorem unflat_graph {n m} (e : Diagram S n m) :
    Diagram.unflat e.flat.graph = Diagram.comp .white (.tensor .white e (Diagram.ids m))
      (Diagram.unflat (Beta.Diagram.cups .white m)) := by
  show Diagram.comp .white (.tensor .white (Diagram.unflat e.flat) (Diagram.ids m)) _ = _
  rw [Diagram.unflat_flat]

/-- The possibility of a graph is the graph of the possibility: the laws
`rigidity_right` of the cup and `rigidity_tensor` of the identity. -/
theorem pos_graph {n m} (e : Diagram S n m) :
    (calculus F).Eqv (pos r e.flat.graph)
      ((Diagram.possible r e).flat.graph.cast (Nat.add_assoc (S.agents r) n m) rfl) := by
  have hc : Wiring (Diagram.unflat (Beta.Diagram.cups .white m) : Diagram S (m + m) 0) :=
    wiring_unflat _ (Beta.Diagram.isWiring_cups _ _)
  have hi : Wiring (Diagram.ids m : Diagram S m m) :=
    wiring_unflat _ (Beta.Diagram.isWiring_ids _ _)
  have h1 := Equation.rigidity_right r (Diagram.tensor .white e (Diagram.ids m)) hc
  have h2 := Equation.rigidity_tensor r e hi
  have key : ∀ (X : Diagram S (S.agents r + (n + m)) 0),
      X = Diagram.possible r (Diagram.unflat e.flat.graph) → ∀ (Y : Diagram S (S.agents r + (n + m)) 0),
      Y = (Diagram.unflat (Diagram.possible r e).flat.graph).cast
        (Nat.add_assoc (S.agents r) n m) rfl → (X ≲[F] Y) ∧ (Y ≲[F] X) := by
    intro X hX Y hY
    rw [unflat_graph] at hX hY
    rw [← Diagram.comp_cast] at hY
    subst hX; subst hY
    exact ⟨(Derives.equation h1).trans (.comp .white (.equation h2) (.refl _)),
      (Derives.comp .white (.equation_symm h2) (.refl _)).trans (.equation_symm h1)⟩
  exact key _ (unflat_pos r _) _ (Diagram.unflat_cast _ _ _)

/-- **The graph of a bubble is the bubble of the graph.** -/
theorem graph_nec {n m} (d : Diagram S n m) :
    (calculus F).Eqv (Diagram.bubble .white r d).flat.graph
      ((nec r d.flat.graph).cast (Nat.add_assoc (S.agents r) n m).symm rfl) := by
  have e1 : (Diagram.bubble .white r d).flat = (Diagram.possible r d.neg).flat.neg := by
    have h : Diagram.possible r d.neg = Diagram.bubble .black r d := by simp
    rw [h]; rfl
  have h1 : (calculus F).Eqv (Diagram.possible r d.neg).flat.graph
      ((pos r d.neg.flat.graph).cast (Nat.add_assoc (S.agents r) n m).symm rfl) := by
    have h := (calculus_cast F (Nat.add_assoc (S.agents r) n m).symm (pos_graph F r d.neg)).symm
    rwa [Beta.Diagram.cast_cast_symm] at h
  have h2 : (calculus F).Eqv (pos r d.neg.flat.graph).neg (nec r d.flat.graph) := by
    have hg : d.neg.flat.graph ≋ d.flat.graph.neg := by
      rw [Diagram.flat_neg]; exact Beta.graph_neg _
    have h : (calculus F).Eqv (pos r d.neg.flat.graph) (pos r d.flat.graph.neg) :=
      ⟨pos_mono F r ((calculus F).of_derives hg.1), pos_mono F r ((calculus F).of_derives hg.2)⟩
    rw [nec_eq]
    exact h.neg
  rw [e1]
  refine (Beta.Calculus.Eqv.of_eqv (Beta.graph_neg _)).trans (h1.neg.trans ?_)
  rw [Beta.Diagram.neg_cast]
  exact calculus_cast F _ h2

/-! ## The family of what is necessary -/

variable {F} {V : Type} (T : Beta.Theory (calculus F) V) {r} (a : Fin (S.agents r) → V)

/-- A renaming of the variables of a necessity. -/
theorem Theory.mem_nec_ren {N n} (f : Fin n → Fin N) (x : Fin N → V)
    (p : Beta.Diagram S.flat n 0) :
    T.mem (Fin.append a x) (nec r (ren f ⨾ p)) ↔ T.mem (Fin.append a (x ∘ f)) (nec r p) := by
  have hu : Fin.append a x ∘ Fin.append (Fin.castAdd N) (Fin.natAdd (S.agents r) ∘ f)
      = Fin.append a (x ∘ f) := by
    simp only [Beta.comp_append, ← Function.comp_assoc, Beta.append_comp_castAdd,
      Beta.append_comp_natAdd]
  rw [← hu]
  exact (T.congr' (nec_ren F r f p)).trans (T.ren _ _ _)

/-- The Barcan formula, as it is used: if witnesses are possible, some
variables are possible witnesses. -/
theorem Theory.mem_pos_ex {n j} (x : Fin n → V) (p : Beta.Diagram S.flat (n + j) 0)
    (h : T.mem (Fin.append a x) (pos r ((fst n j).op ⨾ p))) :
    ∃ z : Fin j → V, T.mem (Fin.append a (Fin.append x z)) (pos r p) := by
  have hw : ((fst n j).op : Beta.Diagram S.flat n (n + j)).IsWiring :=
    (Beta.Diagram.isWiring_op _).2 (Beta.Diagram.isWiring_fst n j)
  have h1 := (T.congr (Beta.ids_tensor_fst_op (S.agents r) n j (pos r p))).1
    ((T.congr' (pos_comp F r hw p)).1 h)
  obtain ⟨z, hz⟩ := T.ex _ _ fun hn => (T.neg _ _).1 hn h1
  have hz' := by_contra fun hc => hz ((T.neg _ _).2 hc)
  refine ⟨z, (T.mem_cast (Nat.add_assoc (S.agents r) n j) _ _).1 ?_⟩
  rw [← Fin.append_assoc]
  exact hz'

/-- What a theory says is necessary, for a relation and agents: a family of
filters with witnesses, proper when the theory does not say that the false
is necessary. -/
def necFamily (h : ¬ T.mem (Fin.append a Fin.elim0) (nec r (discards .white 0).neg)) :
    Beta.Family (calculus F) V where
  mem x q := T.mem (Fin.append a x) (nec r q)
  mono hp hpq := T.mono hp (nec_mono F r hpq)
  conj hp hq := T.mono (T.conj hp hq) (nec_conj F r _ _)
  top _ := T.mono (T.top _) (nec_top F r _)
  ren f x p := Theory.mem_nec_ren T a f x p
  proper := h
  ex x p hx := by
    obtain ⟨z, hz⟩ := Theory.mem_pos_ex T a x p ((T.neg _ _).2 hx)
    exact ⟨z, (T.neg _ _).1 hz⟩

/-- **A world for each possibility**, on the same variables: if a theory does
not say that the cut of a predicate is necessary, a theory holds the predicate
and all that the first says is necessary. -/
theorem exists_accessible [Countable S.flat.Box] [Countable V] {n₀} (x₀ : Fin n₀ → V)
    (p₀ : Beta.Diagram S.flat n₀ 0) (h : ¬ T.mem (Fin.append a x₀) (nec r p₀.neg)) :
    ∃ T' : Beta.Theory (calculus F) V,
      (∀ {n} (x : Fin n → V) (q : Beta.Diagram S.flat n 0),
        T.mem (Fin.append a x) (nec r q) → T'.mem x q) ∧ T'.mem x₀ p₀ := by
  have hp : ¬ T.mem (Fin.append a Fin.elim0) (nec r (discards .white 0).neg) := fun hf =>
    h (T.mono ((Theory.mem_nec_ren T a Fin.elim0 x₀ _).2
        (by rwa [show x₀ ∘ Fin.elim0 = Fin.elim0 from funext fun i => i.elim0]))
      (nec_mono F r ((calculus F).of_derives
        ((Beta.IsMap.ren _).comp_false.1.trans (Beta.false_le _)))))
  let N := necFamily T a hp
  let s : Beta.Family.Stage S.flat V := ⟨n₀, x₀, p₀⟩
  obtain ⟨T', hT'⟩ := (Beta.Family.Stage.family N s h).exists_theory
  refine ⟨T', fun x q hq =>
    hT' x q (Beta.Family.Stage.holds_of_mem (F := N) s (show N.mem x q from hq)), hT' x₀ p₀ ?_⟩
  exact Beta.Family.Stage.holds_of_le (F := N) s id
    ((Beta.Derives.equation_symm (.id_left p₀)).trans (.comp_left .white (Beta.ren_id n₀).2 _))

/-- A predicate of wires alone that a theory holds is necessary. -/
theorem Theory.mem_nec_of_wiring {n} {e : Beta.Diagram S.flat n 0} (he : e.IsWiring)
    (x : Fin n → V) (h : T.mem x e) : T.mem (Fin.append a x) (nec r e) :=
  T.mono ((T.congr (Beta.Eqv.comp .white (Beta.snd_eqv_ren (S.agents r) n) (.refl e))).2
    ((T.ren (Fin.natAdd (S.agents r)) (Fin.append a x) e).2
      (by rwa [Beta.append_comp_natAdd]))) (nec_of_wiring F r he)

/-- Two worlds, the second holding all that is necessary at the first, have
the same equality: identity and distinctness are necessary. -/
theorem Theory.eq_iff_of_accessible {T' : Beta.Theory (calculus F) V}
    (hacc : ∀ {n} (x : Fin n → V) (q : Beta.Diagram S.flat n 0),
      T.mem (Fin.append a x) (nec r q) → T'.mem x q) (i j : V) :
    T'.henkin.Eq i j ↔ T.henkin.Eq i j := by
  have hw : ((Beta.Diagram.wire .white : Beta.Diagram S.flat 1 1).graph).IsWiring :=
    Beta.Diagram.isWiring_graph trivial
  constructor
  · intro h
    by_contra hn
    exact (T'.neg _ _).1 (hacc _ _ (Theory.mem_nec_of_wiring T a
      ((Beta.Diagram.isWiring_neg _).2 hw) _ ((T.neg _ _).2 hn))) h
  · exact fun h => hacc _ _ (Theory.mem_nec_of_wiring T a hw _ h)

/-- A bubble holds of agents, variables and outputs exactly when the graph of
the diagram inside is necessary. -/
theorem Theory.holds_bubble {n m} (d : Diagram S n m) (x : Fin (S.agents r + n) → V)
    (y : Fin m → V) :
    T.henkin.Holds (Diagram.bubble .white r d).flat x y
      ↔ T.mem (Fin.append (x ∘ Fin.castAdd n) (Fin.append (x ∘ Fin.natAdd (S.agents r)) y))
        (nec r d.flat.graph) := by
  have hx : Fin.append x y = Fin.append (x ∘ Fin.castAdd n)
      (Fin.append (x ∘ Fin.natAdd (S.agents r)) y) ∘ Fin.cast (Nat.add_assoc ..) := by
    rw [← Fin.append_assoc]
    congr 1
    exact Fin.append_castAdd_natAdd.symm
  show T.mem (Fin.append x y) _ ↔ _
  rw [hx]
  exact (T.congr' (graph_nec F r d)).trans (T.mem_cast (Nat.add_assoc (S.agents r) n m) _ _)

end Gamma

end DisCoLean.Peirce
