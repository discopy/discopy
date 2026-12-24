import DisCoLean.Peirce.Beta.Henkin
import DisCoLean.Peirce.Beta.Countable

/-!
# The Henkin chain

Every consistent predicate of a countable signature holds in a Henkin
theory, `exists_henkin`: Theorem 8.13 of Bonchi, Di Giorgio, Haydon and
Sobociński (arXiv:2505.05306), with variables for the constants that
Lemma 8.6 adds and a chain over an enumeration for Zorn's Lemma
(Proposition 8.12).

A stage of the chain is a predicate `P` of a context of `N` variables, the
numbers below `N`, and it is consistent: it does not derive the false
predicate. A task is a tuple of numbers `x` and a predicate `p` of them and
of `j` more. A step, `Stage.step`, does a task whose variables are those of
the stage: it adds `j` fresh variables of which `p` holds, with `x`, when the
result is consistent, `extend`, and nothing otherwise. So either the next
stage has witnesses or the stage says that there is none, `Stage.step_spec`,
by Frobenius reciprocity, `conj_fst_op_comp`: a predicate holds with some
witnesses of another exactly when some witnesses make both hold.

What holds along a chain, `Chain`, at some stage, is a Henkin theory when the
chain does every task again and again, `henkinOfChain`. Its variables are the
numbers that are variables of some stage. If no fresh witnesses are ever
added, only the initial variables remain. When the initial context is also
empty, the theory then has the empty model, so that the trivial
theories of section 8.3 are not treated apart. A task with no fresh variable
decides its predicate, `Chain.neg_of_not`, and one with some gives a
statement of existence its witnesses, `Chain.ex`.
-/

namespace DisCoLean.Peirce.Beta

open Diagram

variable {S : Signature}

/-- A predicate is consistent when it does not derive the false one. -/
def Consistent {n} (p : Diagram S n 0) : Prop := ¬ p ≲ (discards .white n).neg

/-! ## Hiding wires -/

/-- Nothing false has a witness. -/
theorem fst_op_comp_false (N j : ℕ) :
    (fst N j).op ⨾ (discards .white (N + j)).neg ≲ (discards .white N : Diagram S N 0).neg :=
  left_residual.2 (false_le _)

/-- A guard goes through hidden wires as the guard of its weakening. -/
theorem guard_comp_fst_op {N} (P : Diagram S N 0) (j : ℕ) :
    guard P ⨾ (fst N j).op ≋ (fst N j).op ⨾ guard (fst N j ⨾ P) := by
  have h : (guard P).op ⨾ (fst N j).op ≋ (fst N j).op ⨾ (guard (fst N j ⨾ P)).op :=
    ((IsMap.fst N j).comp_guard P).op
  exact (Eqv.comp .white (guard_op P).symm (.refl _)).trans
    (h.trans (Eqv.comp .white (.refl _) (guard_op _)))

/-- Frobenius reciprocity: a predicate holds with some witnesses of another
exactly when some witnesses make both hold. -/
theorem conj_fst_op_comp {N j} (p : Diagram S (N + j) 0) (P : Diagram S N 0) :
    conj ((fst N j).op ⨾ p) P ≋ (fst N j).op ⨾ conj p (fst N j ⨾ P) :=
  (guard_comp_predicate P ((fst N j).op ⨾ p)).symm.trans <|
    (Eqv.of_equation (.comp_assoc ..)).symm.trans <|
      (Eqv.comp .white (guard_comp_fst_op P j) (.refl p)).trans <|
        (Eqv.of_equation (.comp_assoc ..)).trans
          (Eqv.comp .white (.refl _) (guard_comp_predicate (fst N j ⨾ P) p))

/-- Two renamings before a predicate are one. -/
theorem ren_ren {M N n} (g : Fin N → Fin M) (f : Fin n → Fin N) (q : Diagram S n 0) :
    ren g ⨾ (ren f ⨾ q) ≋ ren (g ∘ f) ⨾ q :=
  (Eqv.of_equation (.comp_assoc ..)).symm.trans (Eqv.comp .white (ren_comp g f) (.refl q))

/-- The renaming of a context with `j` fresh variables. -/
theorem ren_append_natAdd {N n} (f : Fin n → Fin N) (j : ℕ) :
    (ren (Fin.append (Fin.castAdd j ∘ f) (Fin.natAdd N)) : Diagram S (N + j) (n + j))
      ≋ ren f ⊗ ids .white j :=
  ((tensor_eqv_pair (ren f) (ids .white j)).trans <|
    (Eqv.pair
      ((Eqv.comp .white (fst_eqv_ren N j) (.refl _)).trans (ren_comp (Fin.castAdd j) f))
      ((Eqv.of_equation (.id_right _)).trans (snd_eqv_ren N j))).trans (pair_ren _ _)).symm

/-- Hiding fresh variables after a renaming is the renaming after hiding. -/
theorem fst_op_comp_ren {N n j} (f : Fin n → Fin N) (p : Diagram S (n + j) 0) :
    (fst N j).op ⨾ (ren (Fin.append (Fin.castAdd j ∘ f) (Fin.natAdd N)) ⨾ p)
      ≋ ren f ⨾ ((fst n j).op ⨾ p) :=
  (Eqv.of_equation (.comp_assoc ..)).symm.trans <|
    (Eqv.comp .white ((Eqv.comp .white (.refl _) (ren_append_natAdd f j)).trans
      (comp_fst_op (ren f) j).symm) (.refl p)).trans (Eqv.of_equation (.comp_assoc ..))

/-! ## Stages -/

/-- The predicate of a context of `N` variables extended by `j` fresh ones
of which `p` holds, with the variables `f` picks. -/
def extend {N n j} (P : Diagram S N 0) (f : Fin n → Fin N) (p : Diagram S (n + j) 0) :
    Diagram S (N + j) 0 :=
  conj (ren (Fin.append (Fin.castAdd j ∘ f) (Fin.natAdd N)) ⨾ p) (fst N j ⨾ P)

/-- A predicate that fresh witnesses of `p` contradict says that `p` has no
witness. -/
theorem le_neg_of_extend_le {N n j} {P : Diagram S N 0} {f : Fin n → Fin N}
    {p : Diagram S (n + j) 0} (h : extend P f p ≲ (discards .white (N + j)).neg) :
    P ≲ ren f ⨾ ((fst n j).op ⨾ p).neg := by
  have h1 := (conj_fst_op_comp _ P).1.trans
    ((Derives.comp_right .white _ h).trans (fst_op_comp_false N j))
  have h2 := Derives.le_neg_comm.1 (conj_le_false_iff.1 h1)
  exact h2.trans ((fst_op_comp_ren f p).neg.1.trans ((IsMap.ren f).comp_neg _).1)

/-- A stage of the Henkin chain: a predicate of a context of `N` variables,
the numbers below `N`. -/
structure Stage (S : Signature) where
  N : ℕ
  P : Diagram S N 0

/-- A task of the chain: variables `x`, and a predicate `p` of them and of
`j` more, to give witnesses to if they exist. -/
abbrev Task (S : Signature) : Type := Σ n j : ℕ, (Fin n → ℕ) × Diagram S (n + j) 0

namespace Stage

/-- A stage extends another: more variables, and a stronger predicate. -/
def le (s t : Stage S) : Prop :=
  s.N ≤ t.N ∧ ∀ h : s.N ≤ t.N, t.P ≲ ren (Fin.castLE h) ⨾ s.P

theorem le_refl (s : Stage S) : s.le s :=
  ⟨Nat.le_refl _, fun _ => (Derives.equation_symm (.id_left s.P)).trans
    (.comp_left .white (ren_id s.N).2 _)⟩

theorem le_trans {s t u : Stage S} (h : s.le t) (h' : t.le u) : s.le u :=
  ⟨h.1.trans h'.1, fun _ => (h'.2 h'.1).trans
    ((Derives.comp_right .white _ (h.2 h.1)).trans (ren_ren _ _ _).1)⟩

/-- A predicate holds of a tuple of numbers at a stage: they are variables
of the stage, whose predicate says so. -/
def Forces (s : Stage S) {n} (x : Fin n → ℕ) (q : Diagram S n 0) : Prop :=
  ∃ hx : ∀ i, x i < s.N, s.P ≲ ren (fun i => ⟨x i, hx i⟩) ⨾ q

theorem Forces.mono {s t : Stage S} (h : s.le t) {n} {x : Fin n → ℕ} {q : Diagram S n 0} :
    s.Forces x q → t.Forces x q
  | ⟨hx, hq⟩ => ⟨fun i => (hx i).trans_le h.1,
    (h.2 h.1).trans ((Derives.comp_right .white _ hq).trans (ren_ren _ _ _).1)⟩

theorem Forces.conj {s : Stage S} {n} {x : Fin n → ℕ} {p q : Diagram S n 0} :
    s.Forces x p → s.Forces x q → s.Forces x (Diagram.conj p q)
  | ⟨hx, hp⟩, ⟨_, hq⟩ => ⟨hx, (le_conj hp hq).trans ((IsMap.ren _).comp_conj p q).2⟩

theorem Forces.not_neg {s : Stage S} (hs : Consistent s.P) {n} {x : Fin n → ℕ}
    {p : Diagram S n 0} : s.Forces x p → ¬ s.Forces x p.neg
  | ⟨_, hp⟩, ⟨_, hn⟩ => hs (le_false_of_le_neg hp (hn.trans ((IsMap.ren _).comp_neg p).2))

open Classical in
/-- A step of the chain: when the variables of the task are those of the
stage and fresh witnesses are consistent with it, add them. -/
noncomputable def step (s : Stage S) (t : Task S) : Stage S :=
  if h : ∃ hx : ∀ i, t.2.2.1 i < s.N,
      Consistent (extend s.P (fun i => ⟨t.2.2.1 i, hx i⟩) t.2.2.2) then
    ⟨s.N + t.2.1, extend s.P (fun i => ⟨t.2.2.1 i, h.fst i⟩) t.2.2.2⟩
  else s

theorem step_pos {s : Stage S} {t : Task S} (h : ∃ hx : ∀ i, t.2.2.1 i < s.N,
    Consistent (extend s.P (fun i => ⟨t.2.2.1 i, hx i⟩) t.2.2.2)) :
    s.step t = ⟨s.N + t.2.1, extend s.P (fun i => ⟨t.2.2.1 i, h.fst i⟩) t.2.2.2⟩ :=
  dite_eq_left_of_eq_true (eq_true h)

theorem step_neg {s : Stage S} {t : Task S} (h : ¬ ∃ hx : ∀ i, t.2.2.1 i < s.N,
    Consistent (extend s.P (fun i => ⟨t.2.2.1 i, hx i⟩) t.2.2.2)) : s.step t = s :=
  dite_eq_right_of_eq_false (eq_false h)

theorem le_step (s : Stage S) (t : Task S) : s.le (s.step t) := by
  by_cases h : ∃ hx : ∀ i, t.2.2.1 i < s.N,
    Consistent (extend s.P (fun i => ⟨t.2.2.1 i, hx i⟩) t.2.2.2)
  · rw [step_pos h]
    exact ⟨Nat.le_add_right _ _, fun _ => (conj_le_right _ _).trans
      (.comp_left .white (fst_eqv_ren s.N t.2.1).1 _)⟩
  · rw [step_neg h]; exact s.le_refl

theorem step_consistent {s : Stage S} (hs : Consistent s.P) (t : Task S) :
    Consistent (s.step t).P := by
  by_cases h : ∃ hx : ∀ i, t.2.2.1 i < s.N,
    Consistent (extend s.P (fun i => ⟨t.2.2.1 i, hx i⟩) t.2.2.2)
  · rw [step_pos h]; exact h.snd
  · rw [step_neg h]; exact hs

/-- A step gives the task its witnesses, the next variables, or the stage
says there is none. -/
theorem step_spec (s : Stage S) {n j} (x : Fin n → ℕ) (p : Diagram S (n + j) 0)
    (hx : ∀ i, x i < s.N) :
    (s.step ⟨n, j, x, p⟩).Forces (Fin.append x fun i : Fin j => s.N + i) p
      ∨ s.P ≲ ren (fun i => ⟨x i, hx i⟩) ⨾ ((fst n j).op ⨾ p).neg := by
  by_cases hc : Consistent (extend s.P (fun i => ⟨x i, hx i⟩) p)
  · have e : s.step ⟨n, j, x, p⟩ = ⟨s.N + j, extend s.P (fun i => ⟨x i, hx i⟩) p⟩ :=
      step_pos ⟨hx, hc⟩
    have hx' : ∀ i, Fin.append x (fun i : Fin j => s.N + i) i < s.N + j := fun i => by
      refine Fin.addCases (fun i => ?_) (fun i => ?_) i
      · rw [Fin.append_left]; exact (hx i).trans_le (Nat.le_add_right _ _)
      · rw [Fin.append_right]; exact Nat.add_lt_add_left i.2 _
    have ef : (fun i => (⟨Fin.append x (fun i : Fin j => s.N + i) i, hx' i⟩ : Fin (s.N + j)))
        = Fin.append (Fin.castAdd j ∘ fun i => ⟨x i, hx i⟩) (Fin.natAdd s.N) := by
      funext i
      refine Fin.addCases (fun i => ?_) (fun i => ?_) i <;> ext <;> simp
    rw [e]
    exact Or.inl ⟨hx', by rw [ef]; exact conj_le_left _ _⟩
  · exact Or.inr (le_neg_of_extend_le (not_not.1 hc))

end Stage

/-! ## The chain -/

/-- The chain of stages from a first one, a task at each step. -/
noncomputable def chain (s : Stage S) (e : ℕ → Task S) : ℕ → Stage S
  | 0 => s
  | k + 1 => (chain s e k).step (e k)

theorem chain_le (s : Stage S) (e : ℕ → Task S) {k k' : ℕ} (h : k ≤ k') :
    (chain s e k).le (chain s e k') := by
  induction h with
  | refl => exact Stage.le_refl _
  | step _ ih => exact Stage.le_trans ih (Stage.le_step _ _)

theorem chain_consistent {s : Stage S} (hs : Consistent s.P) (e : ℕ → Task S) :
    ∀ k, Consistent (chain s e k).P
  | 0 => hs
  | k + 1 => Stage.step_consistent (chain_consistent hs e k) (e k)

/-- A predicate holds of a tuple of numbers along the chain: at some stage. -/
def Chain (s : Stage S) (e : ℕ → Task S) {n} (x : Fin n → ℕ) (q : Diagram S n 0) : Prop :=
  ∃ k, (chain s e k).Forces x q

namespace Chain

variable {s : Stage S} {e : ℕ → Task S} {n : ℕ} {x : Fin n → ℕ}

theorem mono {p q : Diagram S n 0} : Chain s e x p → p ≲ q → Chain s e x q
  | ⟨k, hx, hp⟩, h => ⟨k, hx, hp.trans (.comp_right .white _ h)⟩

theorem conj {p q : Diagram S n 0} : Chain s e x p → Chain s e x q →
    Chain s e x (Diagram.conj p q)
  | ⟨k, hp⟩, ⟨k', hq⟩ => ⟨max k k', (hp.mono (chain_le s e (le_max_left k k'))).conj
    (hq.mono (chain_le s e (le_max_right k k')))⟩

theorem not_neg (hs : Consistent s.P) {p : Diagram S n 0} :
    Chain s e x p.neg → ¬ Chain s e x p
  | ⟨k, hn⟩, ⟨k', hp⟩ => (hp.mono (chain_le s e (le_max_right k k'))).not_neg
    (chain_consistent hs e _) (hn.mono (chain_le s e (le_max_left k k')))

theorem ren {N} {y : Fin N → ℕ} (f : Fin n → Fin N) {p : Diagram S n 0} :
    Chain s e y (Diagram.ren f ⨾ p) → Chain s e (y ∘ f) p
  | ⟨k, hy, hp⟩ => ⟨k, fun i => hy (f i), hp.trans (ren_ren _ f p).1⟩

theorem of_ren {N} {y : Fin N → ℕ} (f : Fin n → Fin N) {p : Diagram S n 0}
    (hy : ∃ k, ∀ i, y i < (chain s e k).N) :
    Chain s e (y ∘ f) p → Chain s e y (Diagram.ren f ⨾ p)
  | ⟨k, h⟩ => by
    obtain ⟨k', hy⟩ := hy
    obtain ⟨_, hp⟩ := h.mono (chain_le s e (le_max_left k k'))
    have hy' : ∀ i, y i < (chain s e (max k k')).N := fun i =>
      (hy i).trans_le (chain_le s e (le_max_right k k')).1
    exact ⟨max k k', hy', hp.trans (ren_ren (fun i => ⟨y i, hy' i⟩) f p).2⟩

/-- Every task is done: along the chain, either a predicate has no witness
or the next variables of some stage are its witnesses. -/
theorem witness (he : ∀ t k, ∃ k' ≥ k, e k' = t) {j} (p : Diagram S (n + j) 0)
    (hx : ∃ k, ∀ i, x i < (chain s e k).N) :
    Chain s e x ((fst n j).op ⨾ p).neg
      ∨ ∃ k, (chain s e (k + 1)).Forces (Fin.append x fun i : Fin j => (chain s e k).N + i) p := by
  obtain ⟨k, hx⟩ := hx
  obtain ⟨k', hk, hek⟩ := he ⟨n, j, x, p⟩ k
  have hx' : ∀ i, x i < (chain s e k').N := fun i => (hx i).trans_le (chain_le s e hk).1
  rcases (chain s e k').step_spec x p hx' with h | h
  · refine Or.inr ⟨k', ?_⟩
    show ((chain s e k').step (e k')).Forces _ _
    rw [hek]; exact h
  · exact Or.inl ⟨k', hx', h⟩

theorem neg_of_not (he : ∀ t k, ∃ k' ≥ k, e k' = t) {p : Diagram S n 0}
    (hx : ∃ k, ∀ i, x i < (chain s e k).N) (h : ¬ Chain s e x p) : Chain s e x p.neg := by
  rcases witness he (j := 0) p hx with h' | ⟨k, h'⟩
  · have e' : (fst n 0).op ⨾ p ≋ p :=
      (Eqv.comp .white (fst_zero n).op (.refl p)).trans
        (by simpa using Eqv.of_equation (.id_left p))
    exact h'.mono e'.neg.1
  · have ex : (Fin.append x fun i : Fin 0 => (chain s e k).N + i) = x :=
      funext fun i => Fin.append_left x _ i
    rw [ex] at h'
    exact absurd ⟨k + 1, h'⟩ h

theorem ex (hs : Consistent s.P) (he : ∀ t k, ∃ k' ≥ k, e k' = t) {j} {p : Diagram S (n + j) 0}
    (hx : ∃ k, ∀ i, x i < (chain s e k).N) (h : Chain s e x ((fst n j).op ⨾ p)) :
    ∃ z : Fin j → ℕ, (∃ k, ∀ i, z i < (chain s e k).N) ∧ Chain s e (Fin.append x z) p := by
  rcases witness he p hx with h' | ⟨k, h'⟩
  · exact absurd h (not_neg hs h')
  · refine ⟨_, ⟨k + 1, fun i => ?_⟩, k + 1, h'⟩
    obtain ⟨hz, -⟩ := h'
    simpa using hz (Fin.natAdd n i)

end Chain

/-- The variables of the chain: the numbers below the number of variables of
some stage. There is none when no witness is ever added. -/
abbrev chainVar (s : Stage S) (e : ℕ → Task S) : Type := {v : ℕ // ∃ k, v < (chain s e k).N}

theorem exists_stage {s : Stage S} {e : ℕ → Task S} {n} (x : Fin n → chainVar s e) :
    ∃ k, ∀ i, (x i).1 < (chain s e k).N := by
  choose k hk using fun i => (x i).2
  exact ⟨Finset.univ.sup k, fun i =>
    (hk i).trans_le (chain_le s e (Finset.le_sup (Finset.mem_univ i))).1⟩

/-- The Henkin theory of a chain that does every task again and again: what
holds along the chain. -/
noncomputable def henkinOfChain (s : Stage S) (e : ℕ → Task S) (hs : Consistent s.P)
    (he : ∀ t k, ∃ k' ≥ k, e k' = t) : Henkin S where
  V := chainVar s e
  mem x q := Chain s e (fun i => (x i).1) q
  mem_mono := Chain.mono
  mem_conj := Chain.conj
  mem_ren f x p := ⟨Chain.ren f, Chain.of_ren f (exists_stage x)⟩
  mem_neg x p := ⟨Chain.not_neg hs, Chain.neg_of_not he (exists_stage x)⟩
  mem_ex x p h := by
    obtain ⟨z, ⟨k, hz⟩, hm⟩ := Chain.ex hs he (exists_stage x) h
    refine ⟨fun i => ⟨z i, k, hz i⟩, ?_⟩
    have e' : (fun i => (Fin.append x (fun i => (⟨z i, k, hz i⟩ : chainVar s e)) i).1)
        = Fin.append (fun i => (x i).1) z := by
      funext i
      refine Fin.addCases (fun i => ?_) (fun i => ?_) i <;> simp [Fin.append_left, Fin.append_right]
    show Chain s e _ p
    rw [e']; exact hm

/-- **Every consistent predicate holds in a Henkin theory**, of some tuple
of its variables. -/
theorem exists_henkin [Countable S.Box] {n} {p : Diagram S n 0} (hp : Consistent p) :
    ∃ (T : Henkin S) (x : Fin n → T.V), T.mem x p := by
  have : Nonempty (Task S) := ⟨⟨0, 0, Fin.elim0, unit .white⟩⟩
  obtain ⟨g, hg⟩ := exists_surjective_nat (Task S)
  have he : ∀ t k, ∃ k' ≥ k, g (Nat.unpair k').1 = t := fun t k => by
    obtain ⟨a, rfl⟩ := hg t
    exact ⟨Nat.pair a k, Nat.right_le_pair a k, by simp⟩
  refine ⟨henkinOfChain ⟨n, p⟩ (fun k => g (Nat.unpair k).1) hp he, fun i => ⟨i, 0, i.2⟩,
    0, fun i => i.2, ?_⟩
  exact (Derives.equation_symm (.id_left p)).trans (.comp_left .white (ren_id n).2 _)

end DisCoLean.Peirce.Beta
