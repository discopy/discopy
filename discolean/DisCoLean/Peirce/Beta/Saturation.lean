import DisCoLean.Peirce.Beta.Completeness

/-!
# Saturation: a Henkin theory on given variables

`exists_henkin` builds a Henkin theory on variables of its own. Here the
variables are given, a countable type `V`, with what is already known of
them: a `Family`, for each tuple of variables a filter of predicates,
compatible with renamings, proper, and with witnesses among the variables,
`Family.ex`: when a statement of existence is not refuted, neither is it of
some variables. Such a family is in a `Theory`, a family that decides every
predicate, `Family.exists_theory`, and a theory is a Henkin theory on the
variables `V`, `Theory.henkin`.

The filters are closed under a `Calculus`: any preorder on predicates that
contains the derivations of NPR and is a congruence for what an implication
is made of. So the theory holds the laws of a calculus that extends NPR, when
the family does.

The chain is that of `Chain.lean`, with a stage a predicate `P` of a tuple
`u` of variables that the family does not refute, `Stage.Ok`. A predicate
holds of a tuple `x` at a stage, `Stage.Holds`, when the family says that
`P` of `u` implies it of `x`. A step, `Stage.step`, does a task, a tuple `x`
and a predicate `p` of it and of `j` more: it adds `x` to the variables, with
witnesses of `p` when the family has some that the stage does not refute, and
the statement that there is none otherwise.

What holds at a stage is a family again, `Stage.family`: a family with one
more predicate, of some variables, that it does not refute.
-/

namespace DisCoLean.Peirce.Beta

open Diagram

variable {S : Signature}

/-! ## Implication -/

/-- The implication of two predicates, `p ⊸ q`. -/
def Diagram.impl {n} (p q : Diagram S n 0) : Diagram S n 0 := (conj p q.neg).neg

theorem Eqv.conj {n m} {a a' b b' : Diagram S n m} (ha : a ≋ a') (hb : b ≋ b') :
    Diagram.conj a b ≋ Diagram.conj a' b' :=
  ⟨Derives.conj ha.1 hb.1, Derives.conj ha.2 hb.2⟩

theorem Eqv.impl {n} {a a' b b' : Diagram S n 0} (ha : a ≋ a') (hb : b ≋ b') :
    impl a b ≋ impl a' b' :=
  (Eqv.conj ha hb.neg).neg

/-- An implication is antitone in its premise and monotone in its
conclusion. -/
theorem Derives.impl {n} {a a' b b' : Diagram S n 0} (ha : a' ≲ a) (hb : b ≲ b') :
    impl a b ≲ impl a' b' :=
  (Derives.conj ha hb.negate).negate

/-- A map before an implication is the implication of the two after the
map. -/
theorem IsMap.comp_impl {k n} {f : Diagram S k n} (hf : IsMap f) (a b : Diagram S n 0) :
    f ⨾ impl a b ≋ impl (f ⨾ a) (f ⨾ b) :=
  (hf.comp_neg _).symm.trans
    ((hf.comp_conj a b.neg).trans (Eqv.conj (.refl _) (hf.comp_neg b).symm)).neg

/-- What a predicate entails it implies, of everything. -/
theorem top_le_impl {n} {a b : Diagram S n 0} (h : a ≲ b) : discards .white n ≲ impl a b := by
  have h' : conj a b.neg ≲ (discards .white n).neg := conj_le_false_iff.2 (by simpa using h)
  simpa [Diagram.impl] using h'.negate

theorem Diagram.cast_cast_symm {n n' m} (h : n = n') (q : Diagram S n m) :
    (q.cast h rfl).cast h.symm rfl = q := by
  subst h; rfl

/-- The identity beside a renaming is a renaming. -/
theorem ids_tensor_ren (k : ℕ) {N n} (f : Fin n → Fin N) :
    (Diagram.ren (Fin.append (Fin.castAdd N) (Fin.natAdd k ∘ f)) : Diagram S (k + N) (k + n))
      ≋ ids .white k ⊗ Diagram.ren f :=
  ((tensor_eqv_pair (ids .white k) (Diagram.ren f)).trans <|
    (Eqv.pair ((Eqv.of_equation (.id_right _)).trans (fst_eqv_ren k N))
      ((Eqv.comp .white (snd_eqv_ren k N) (.refl _)).trans
        (ren_comp (Fin.natAdd k) f))).trans (pair_ren _ _)).symm

/-- Hiding the last wires beside `k` wires is hiding the last wires. -/
theorem ids_tensor_fst_op (k n j : ℕ) (q : Diagram S (k + (n + j)) 0) :
    (ids .white k ⊗ (fst n j).op) ⨾ q
      ≋ (fst (k + n) j).op ⨾ q.cast (Nat.add_assoc k n j).symm rfl := by
  have h : (fst (k + n) j).op
      ≋ (ids .white k ⊗ (fst n j).op : Diagram S (k + n) (k + (n + j))).cast rfl
        (Nat.add_assoc k n j).symm := by
    have h1 : (fst (k + n) j).op ≋ ((ids .white k ⊗ ids .white n) ⊗ (discards .white j).op :
        Diagram S (k + n + 0) (k + n + j)) := by
      simpa [fst, Diagram.op] using
        Eqv.tensor .white (ids_tensor k n) (.refl (discards .white j : Diagram S j 0).op)
    have h2 := Eqv.of_equation (S := S)
      (.tensor_assoc (ids .white k) (ids .white n) (discards .white j).op)
    simpa [fst, Diagram.op] using h1.trans h2
  have e := Diagram.cast_comp (Nat.add_assoc k n j).symm (ids .white k ⊗ (fst n j).op)
    (q.cast (Nat.add_assoc k n j).symm rfl)
  rw [Diagram.cast_cast_symm] at e
  exact (Eqv.of_eq e.symm).trans (Eqv.comp .white h.symm (.refl _))

/-! Tautologies, by the completeness of NPR. -/

theorem le_impl {n} (a b : Diagram S n 0) : b ≲ impl a b :=
  complete _ _ fun M xs ys hx hy => by
    simp only [impl, Model.eval_neg, Model.eval_conj _ _ xs ys hx hy]; tauto

theorem conj_impl_le {n} (a b b' : Diagram S n 0) :
    conj (impl a b) (impl a b') ≲ impl a (conj b b') :=
  complete _ _ fun M xs ys hx hy => by
    simp only [impl, Model.eval_neg, Model.eval_conj _ _ xs ys hx hy]; tauto

theorem conj_impl_neg_le {n} (a b : Diagram S n 0) :
    conj (impl a b) (impl a b.neg) ≲ a.neg :=
  complete _ _ fun M xs ys hx hy => by
    simp only [impl, Model.eval_neg, Model.eval_conj _ _ xs ys hx hy]; tauto

theorem conj_neg_conj_le {n} (a b : Diagram S n 0) :
    conj (conj b a).neg (conj a b.neg).neg ≲ a.neg :=
  complete _ _ fun M xs ys hx hy => by
    simp only [Model.eval_neg, Model.eval_conj _ _ xs ys hx hy]; tauto

theorem le_impl_conj {n} (a b : Diagram S n 0) : a ≲ impl b (conj a b) :=
  complete _ _ fun M xs ys hx hy => by
    simp only [impl, Model.eval_neg, Model.eval_conj _ _ xs ys hx hy]; tauto

theorem conj_comm {n} (a b : Diagram S n 0) : conj a b ≋ conj b a :=
  ⟨complete _ _ fun M xs ys hx hy => by
      simp only [Model.eval_conj _ _ xs ys hx hy]; tauto,
    complete _ _ fun M xs ys hx hy => by
      simp only [Model.eval_conj _ _ xs ys hx hy]; tauto⟩

/-! ## Calculi, families and theories -/

/-- A calculus that extends NPR: a preorder on predicates that contains its
derivations and is a congruence for a map before, a conjunction and a cut. -/
structure Calculus (S : Signature) where
  le : {n : ℕ} → Diagram S n 0 → Diagram S n 0 → Prop
  of_derives : ∀ {n} {p q : Diagram S n 0}, p ≲ q → le p q
  trans : ∀ {n} {p q r : Diagram S n 0}, le p q → le q r → le p r
  comp : ∀ {N n} (g : Diagram S N n) {p q : Diagram S n 0}, le p q → le (g ⨾ p) (g ⨾ q)
  conj : ∀ {n} (a : Diagram S n 0) {p q : Diagram S n 0}, le p q → le (conj a p) (conj a q)
  neg : ∀ {n} {p q : Diagram S n 0}, le p q → le q.neg p.neg

/-- The calculus of NPR itself. -/
def Calculus.npr (S : Signature) : Calculus S where
  le p q := p ≲ q
  of_derives h := h
  trans := Derives.trans
  comp g _ _ h := .comp_right .white g h
  conj a _ _ h := Derives.conj (.refl a) h
  neg := Derives.negate

theorem Calculus.conj_left (C : Calculus S) {n} (a : Diagram S n 0) {p q : Diagram S n 0}
    (h : C.le p q) : C.le (Diagram.conj p a) (Diagram.conj q a) :=
  C.trans (C.of_derives (conj_comm p a).1) (C.trans (C.conj a h) (C.of_derives (conj_comm a q).1))

/-- Two predicates are equal in a calculus. -/
def Calculus.Eqv (C : Calculus S) {n} (p q : Diagram S n 0) : Prop := C.le p q ∧ C.le q p

namespace Calculus.Eqv

variable {C : Calculus S} {n : ℕ} {p q r : Diagram S n 0}

theorem of_eqv (h : p ≋ q) : C.Eqv p q := ⟨C.of_derives h.1, C.of_derives h.2⟩

theorem symm (h : C.Eqv p q) : C.Eqv q p := ⟨h.2, h.1⟩

theorem trans (h : C.Eqv p q) (h' : C.Eqv q r) : C.Eqv p r :=
  ⟨C.trans h.1 h'.1, C.trans h'.2 h.2⟩

theorem neg (h : C.Eqv p q) : C.Eqv p.neg q.neg := ⟨C.neg h.2, C.neg h.1⟩

end Calculus.Eqv

/-- A family of filters on the variables `V`: what is known of each tuple of
variables, closed under a calculus and compatible with renamings, proper, and
with witnesses among the variables. -/
structure Family (C : Calculus S) (V : Type) where
  mem : {n : ℕ} → (Fin n → V) → Diagram S n 0 → Prop
  mono : ∀ {n} {x : Fin n → V} {p q : Diagram S n 0}, mem x p → C.le p q → mem x q
  conj : ∀ {n} {x : Fin n → V} {p q : Diagram S n 0}, mem x p → mem x q →
    mem x (Diagram.conj p q)
  top : ∀ {n} (x : Fin n → V), mem x (discards .white n)
  ren : ∀ {N n} (f : Fin n → Fin N) (x : Fin N → V) (p : Diagram S n 0),
    mem x (Diagram.ren f ⨾ p) ↔ mem (x ∘ f) p
  proper : ¬ mem Fin.elim0 (discards .white 0).neg
  ex : ∀ {n j} (x : Fin n → V) (p : Diagram S (n + j) 0),
    ¬ mem x ((fst n j).op ⨾ p).neg → ∃ z : Fin j → V, ¬ mem (Fin.append x z) p.neg

/-- A theory on the variables `V`: a family that decides every predicate. -/
structure Theory (C : Calculus S) (V : Type) extends Family C V where
  neg : ∀ {n} (x : Fin n → V) (p : Diagram S n 0), mem x p.neg ↔ ¬ mem x p

/-- A theory is a Henkin theory, on its variables. -/
def Theory.henkin {C : Calculus S} {V : Type} (T : Theory C V) : Henkin S where
  V := V
  mem := T.mem
  mem_mono h hpq := T.mono h (C.of_derives hpq)
  mem_conj := T.conj
  mem_ren := T.ren
  mem_neg := T.neg
  mem_ex x p h := by
    obtain ⟨z, hz⟩ := T.ex x p fun hn => (T.neg _ _).1 hn h
    exact ⟨z, by_contra fun hc => hz ((T.neg _ _).2 hc)⟩

namespace Theory

variable {C : Calculus S} {V : Type} (T : Theory C V)

/-- A predicate holds of a tuple and no variable exactly when the theory says
it of the tuple. -/
theorem holds_pred {n} (p : Diagram S n 0) (x : Fin n → V) :
    T.henkin.Holds p x Fin.elim0 ↔ T.mem x p := by
  have hx : Fin.append x (Fin.elim0 : Fin 0 → V) = x := funext fun i => Fin.append_left x _ i
  have hg : p.graph ≋ p :=
    (Eqv.comp .white (Eqv.of_equation (.tensor_unit_right p)) cups_zero).trans
      (Eqv.of_equation (.id_right p))
  show T.mem (Fin.append x Fin.elim0) p.graph ↔ _
  rw [hx]
  exact ⟨fun h => T.mono h (C.of_derives hg.1), fun h => T.mono h (C.of_derives hg.2)⟩

/-- A theory does not tell equal variables apart. -/
theorem mem_of_eq {n} {x x' : Fin n → V} {p : Diagram S n 0}
    (hx : ∀ i, T.henkin.Eq (x i) (x' i)) (h : T.mem x' p) : T.mem x p :=
  (T.holds_pred p x).1
    (T.henkin.holds_of_eq hx (fun i => i.elim0) ((T.holds_pred p x').2 h))

end Theory

namespace Family

variable {C : Calculus S} {V : Type} (F : Family C V)

theorem congr {n} {x : Fin n → V} {p q : Diagram S n 0} (h : p ≋ q) : F.mem x p ↔ F.mem x q :=
  ⟨fun hp => F.mono hp (C.of_derives h.1), fun hq => F.mono hq (C.of_derives h.2)⟩

theorem congr' {n} {x : Fin n → V} {p q : Diagram S n 0} (h : C.Eqv p q) :
    F.mem x p ↔ F.mem x q :=
  ⟨fun hp => F.mono hp h.1, fun hq => F.mono hq h.2⟩

/-- A predicate of as many variables, counted another way. -/
theorem mem_cast {n n'} (h : n = n') (y : Fin n' → V) (q : Diagram S n' 0) :
    F.mem (y ∘ Fin.cast h) (q.cast h.symm rfl) ↔ F.mem y q := by
  subst h; rfl

/-- An implication of two renamed predicates, of renamed variables. -/
theorem mem_ren_impl {M m k k'} (g : Fin m → Fin M) (y : Fin M → V) (fa : Fin k → Fin m)
    (fb : Fin k' → Fin m) (a : Diagram S k 0) (b : Diagram S k' 0) :
    F.mem (y ∘ g) (impl (Diagram.ren fa ⨾ a) (Diagram.ren fb ⨾ b))
      ↔ F.mem y (impl (Diagram.ren (g ∘ fa) ⨾ a) (Diagram.ren (g ∘ fb) ⨾ b)) :=
  (F.ren g y _).symm.trans <| F.congr <|
    ((IsMap.ren g).comp_impl _ _).trans (Eqv.impl (ren_ren g fa a) (ren_ren g fb b))

/-! ## Stages -/

/-- A stage of the chain: a predicate `P` of a tuple `u` of variables. -/
structure Stage (S : Signature) (V : Type) where
  N : ℕ
  u : Fin N → V
  P : Diagram S N 0

/-- A task: a tuple of variables, and a predicate of them and of `j` more,
to give witnesses to if there are some. -/
abbrev Task (S : Signature) (V : Type) : Type :=
  Σ n j : ℕ, (Fin n → V) × Diagram S (n + j) 0

namespace Stage

/-- The family does not refute a stage. -/
def Ok (s : Stage S V) : Prop := ¬ F.mem s.u s.P.neg

/-- A predicate holds of a tuple at a stage: the family says that the stage
implies it. -/
def Holds (s : Stage S V) {n} (x : Fin n → V) (q : Diagram S n 0) : Prop :=
  F.mem (Fin.append s.u x)
    (impl (Diagram.ren (Fin.castAdd n) ⨾ s.P) (Diagram.ren (Fin.natAdd s.N) ⨾ q))

/-- A stage extends another: its variables contain those of the other, and
its predicate is stronger. -/
def le (s t : Stage S V) : Prop :=
  ∃ f : Fin s.N → Fin t.N, t.u ∘ f = s.u ∧ t.P ≲ Diagram.ren f ⨾ s.P

theorem le_refl (s : Stage S V) : s.le s :=
  ⟨id, rfl, (Derives.equation_symm (.id_left s.P)).trans (.comp_left .white (ren_id s.N).2 _)⟩

theorem le_trans {s t u : Stage S V} : s.le t → t.le u → s.le u
  | ⟨f, hf, hP⟩, ⟨g, hg, hQ⟩ => ⟨g ∘ f, by rw [← Function.comp_assoc, hg, hf],
    hQ.trans ((Derives.comp_right .white _ hP).trans (ren_ren _ _ _).1)⟩

variable {F}

/-- The family does not refute a stage of more variables. -/
theorem Ok.not_mem {s : Stage S V} (hs : s.Ok F) {n} (x : Fin n → V) :
    ¬ F.mem (Fin.append s.u x) (Diagram.ren (Fin.castAdd n) ⨾ s.P).neg := fun h =>
  hs (by
    have h' := (F.ren (Fin.castAdd n) (Fin.append s.u x) s.P.neg).1
      ((F.congr ((IsMap.ren _).comp_neg s.P)).1 h)
    rwa [append_comp_castAdd] at h')

/-- What holds at a stage holds at the stages that extend it. -/
theorem Holds.mono {s t : Stage S V} (h : s.le t) {n} {x : Fin n → V} {q : Diagram S n 0}
    (hq : s.Holds F x q) : t.Holds F x q := by
  obtain ⟨f, hf, hP⟩ := h
  let g : Fin (s.N + n) → Fin (t.N + n) := Fin.append (Fin.castAdd n ∘ f) (Fin.natAdd t.N)
  have hu : Fin.append t.u x ∘ g = Fin.append s.u x := by
    rw [comp_append, ← Function.comp_assoc, append_comp_castAdd, append_comp_natAdd, hf]
  have e1 : g ∘ Fin.castAdd n = Fin.castAdd n ∘ f := by funext i; simp [g]
  have e2 : g ∘ Fin.natAdd s.N = Fin.natAdd t.N := by funext i; simp [g]
  unfold Holds at hq
  rw [← hu, F.mem_ren_impl, e1, e2] at hq
  exact F.mono hq (C.of_derives (Derives.impl
    ((Derives.comp_right .white _ hP).trans (ren_ren _ _ _).1) (.refl _)))

/-- What a stage says of some of its variables holds at it. -/
theorem holds_of_le (s : Stage S V) {m} (g : Fin m → Fin s.N) {q : Diagram S m 0}
    (h : s.P ≲ Diagram.ren g ⨾ q) : s.Holds F (s.u ∘ g) q := by
  let δ : Fin (s.N + m) → Fin s.N := Fin.append id g
  have hu : s.u ∘ δ = Fin.append s.u (s.u ∘ g) := by rw [comp_append]; rfl
  have e1 : δ ∘ Fin.castAdd m = id := by funext i; simp [δ]
  have e2 : δ ∘ Fin.natAdd s.N = g := by funext i; simp [δ]
  unfold Holds
  rw [← hu, F.mem_ren_impl, e1, e2]
  exact F.mono (F.top s.u) (C.of_derives (top_le_impl
    (((Derives.comp_left .white (ren_id s.N).1 _).trans (.equation (.id_left s.P))).trans h)))

/-- What the family says holds at every stage. -/
theorem holds_of_mem (s : Stage S V) {n} {x : Fin n → V} {q : Diagram S n 0}
    (h : F.mem x q) : s.Holds F x q := by
  have h' := (F.ren (Fin.natAdd s.N) (Fin.append s.u x) q).2 (by rwa [append_comp_natAdd])
  exact F.mono h' (C.of_derives (le_impl _ _))

/-- What holds at a stage is closed under the calculus. -/
theorem Holds.le {s : Stage S V} {n} {x : Fin n → V} {p q : Diagram S n 0}
    (hp : s.Holds F x p) (h : C.le p q) : s.Holds F x q :=
  F.mono hp (C.neg (C.conj _ (C.neg (C.comp _ h))))

theorem Holds.conj {s : Stage S V} {n} {x : Fin n → V} {p q : Diagram S n 0}
    (hp : s.Holds F x p) (hq : s.Holds F x q) : s.Holds F x (Diagram.conj p q) :=
  F.mono (F.conj hp hq) (C.of_derives ((conj_impl_le _ _ _).trans
    (Derives.impl (.refl _) ((IsMap.ren _).comp_conj p q).2)))

/-- A stage that the family does not refute is consistent. -/
theorem Holds.not_neg {s : Stage S V} (hs : s.Ok F) {n} {x : Fin n → V} {q : Diagram S n 0}
    (hq : s.Holds F x q) : ¬ s.Holds F x q.neg := fun hn =>
  hs.not_mem x (F.mono (F.conj hq
    ((F.congr (Eqv.impl (.refl _) ((IsMap.ren _).comp_neg q).symm)).1 hn))
    (C.of_derives (conj_impl_neg_le _ _)))

theorem Holds.ren {s : Stage S V} {M n} (f : Fin n → Fin M) (y : Fin M → V)
    (q : Diagram S n 0) : s.Holds F y (Diagram.ren f ⨾ q) ↔ s.Holds F (y ∘ f) q := by
  let g : Fin (s.N + n) → Fin (s.N + M) := Fin.append (Fin.castAdd M) (Fin.natAdd s.N ∘ f)
  have hu : Fin.append s.u y ∘ g = Fin.append s.u (y ∘ f) := by
    rw [comp_append, append_comp_castAdd, ← Function.comp_assoc, append_comp_natAdd]
  have e1 : g ∘ Fin.castAdd n = Fin.castAdd M := by funext i; simp [g]
  have e2 : g ∘ Fin.natAdd s.N = Fin.natAdd s.N ∘ f := by funext i; simp [g]
  unfold Holds
  rw [← hu, F.mem_ren_impl, e1, e2]
  exact F.congr (Eqv.impl (.refl _) (ren_ren _ f q))

/-! ## A step -/

variable (F)

/-- The predicate of a stage, of more variables. -/
def weak (s : Stage S V) (n : ℕ) : Diagram S (s.N + n) 0 := Diagram.ren (Fin.castAdd n) ⨾ s.P

open Classical in
/-- A step of the chain: the variables of the task are added to the stage,
with witnesses of its predicate when the family has some that the stage does
not refute, and the statement that there is none otherwise. -/
noncomputable def step (s : Stage S V) (t : Task S V) : Stage S V :=
  if h : ∃ z : Fin t.2.1 → V, ¬ F.mem (Fin.append (Fin.append s.u t.2.2.1) z)
      (extend (s.weak t.1) (Fin.natAdd s.N) t.2.2.2).neg then
    ⟨s.N + t.1 + t.2.1, Fin.append (Fin.append s.u t.2.2.1) h.choose,
      extend (s.weak t.1) (Fin.natAdd s.N) t.2.2.2⟩
  else
    ⟨s.N + t.1, Fin.append s.u t.2.2.1,
      Diagram.conj (s.weak t.1)
        (Diagram.ren (Fin.natAdd s.N) ⨾ ((fst t.1 t.2.1).op ⨾ t.2.2.2)).neg⟩

variable {F}

theorem step_pos {s : Stage S V} {t : Task S V}
    (h : ∃ z : Fin t.2.1 → V, ¬ F.mem (Fin.append (Fin.append s.u t.2.2.1) z)
      (extend (s.weak t.1) (Fin.natAdd s.N) t.2.2.2).neg) :
    s.step F t = ⟨s.N + t.1 + t.2.1, Fin.append (Fin.append s.u t.2.2.1) h.choose,
      extend (s.weak t.1) (Fin.natAdd s.N) t.2.2.2⟩ :=
  dite_eq_left_of_eq_true (eq_true h)

theorem step_neg {s : Stage S V} {t : Task S V}
    (h : ¬ ∃ z : Fin t.2.1 → V, ¬ F.mem (Fin.append (Fin.append s.u t.2.2.1) z)
      (extend (s.weak t.1) (Fin.natAdd s.N) t.2.2.2).neg) :
    s.step F t = ⟨s.N + t.1, Fin.append s.u t.2.2.1,
      Diagram.conj (s.weak t.1)
        (Diagram.ren (Fin.natAdd s.N) ⨾ ((fst t.1 t.2.1).op ⨾ t.2.2.2)).neg⟩ :=
  dite_eq_right_of_eq_false (eq_false h)

/-- With no witness that the stage does not refute, the family says that the
stage and the statement of existence do not both hold. -/
theorem mem_of_no_witness {s : Stage S V} {n j} {x : Fin n → V} {p : Diagram S (n + j) 0}
    (h : ¬ ∃ z : Fin j → V, ¬ F.mem (Fin.append (Fin.append s.u x) z)
      (extend (s.weak n) (Fin.natAdd s.N) p).neg) :
    F.mem (Fin.append s.u x)
      (Diagram.conj (Diagram.ren (Fin.natAdd s.N) ⨾ ((fst n j).op ⨾ p)) (s.weak n)).neg := by
  have h1 : F.mem (Fin.append s.u x)
      ((fst (s.N + n) j).op ⨾ extend (s.weak n) (Fin.natAdd s.N) p).neg :=
    by_contra fun hc => h (F.ex _ _ hc)
  exact (F.congr ((conj_fst_op_comp _ (s.weak n)).symm.trans
    (Eqv.conj (fst_op_comp_ren (Fin.natAdd s.N) p) (.refl _))).neg).1 h1

theorem le_step (s : Stage S V) (t : Task S V) : s.le (s.step F t) := by
  by_cases h : ∃ z : Fin t.2.1 → V, ¬ F.mem (Fin.append (Fin.append s.u t.2.2.1) z)
      (extend (s.weak t.1) (Fin.natAdd s.N) t.2.2.2).neg
  · rw [step_pos h]
    refine ⟨Fin.castAdd t.2.1 ∘ Fin.castAdd t.1, ?_, ?_⟩
    · show Fin.append (Fin.append s.u t.2.2.1) _ ∘ (Fin.castAdd t.2.1 ∘ Fin.castAdd t.1) = s.u
      rw [← Function.comp_assoc, append_comp_castAdd, append_comp_castAdd]
    · exact (conj_le_right _ _).trans ((Derives.comp_left .white
        (fst_eqv_ren (s.N + t.1) t.2.1).1 _).trans (ren_ren _ _ _).1)
  · rw [step_neg h]
    exact ⟨Fin.castAdd t.1, append_comp_castAdd _ _, conj_le_left _ _⟩

theorem step_ok {s : Stage S V} (hs : s.Ok F) (t : Task S V) : (s.step F t).Ok F := by
  by_cases h : ∃ z : Fin t.2.1 → V, ¬ F.mem (Fin.append (Fin.append s.u t.2.2.1) z)
      (extend (s.weak t.1) (Fin.natAdd s.N) t.2.2.2).neg
  · rw [step_pos h]; exact h.choose_spec
  · rw [step_neg h]
    exact fun hn => hs.not_mem t.2.2.1
      (F.mono (F.conj (mem_of_no_witness h) hn) (C.of_derives (conj_neg_conj_le _ _)))

/-- A step does its task: the next stage has witnesses, or it says that
there is none. -/
theorem step_spec (s : Stage S V) {n j} (x : Fin n → V) (p : Diagram S (n + j) 0) :
    (∃ z : Fin j → V, (s.step F ⟨n, j, x, p⟩).Holds F (Fin.append x z) p)
      ∨ (s.step F ⟨n, j, x, p⟩).Holds F x ((fst n j).op ⨾ p).neg := by
  by_cases h : ∃ z : Fin j → V, ¬ F.mem (Fin.append (Fin.append s.u x) z)
      (extend (s.weak n) (Fin.natAdd s.N) p).neg
  · refine Or.inl ⟨h.choose, ?_⟩
    rw [step_pos (t := ⟨n, j, x, p⟩) h]
    let g : Fin (n + j) → Fin (s.N + n + j) :=
      Fin.append (Fin.castAdd j ∘ Fin.natAdd s.N) (Fin.natAdd (s.N + n))
    have hu : Fin.append (Fin.append s.u x) h.choose ∘ g = Fin.append x h.choose := by
      rw [comp_append, ← Function.comp_assoc, append_comp_castAdd, append_comp_natAdd,
        append_comp_natAdd]
    have := holds_of_le (F := F) ⟨s.N + n + j, Fin.append (Fin.append s.u x) h.choose,
      extend (s.weak n) (Fin.natAdd s.N) p⟩ g (q := p) (conj_le_left _ _)
    rwa [hu] at this
  · refine Or.inr ?_
    rw [step_neg (t := ⟨n, j, x, p⟩) h]
    have := holds_of_le (F := F) ⟨s.N + n, Fin.append s.u x, Diagram.conj (s.weak n)
      (Diagram.ren (Fin.natAdd s.N) ⨾ ((fst n j).op ⨾ p)).neg⟩ (Fin.natAdd s.N)
      (q := ((fst n j).op ⨾ p).neg) ((conj_le_right _ _).trans ((IsMap.ren _).comp_neg _).1)
    rwa [append_comp_natAdd] at this

/-- A predicate does not hold of some variables at a stage exactly when the
family refutes them as witnesses, with the stage. -/
theorem holds_append_neg {s : Stage S V} {n j} (x : Fin n → V) (z : Fin j → V)
    (p : Diagram S (n + j) 0) :
    s.Holds F (Fin.append x z) p.neg ↔ F.mem (Fin.append (Fin.append s.u x) z)
      (extend (s.weak n) (Fin.natAdd s.N) p).neg := by
  let g : Fin (s.N + (n + j)) → Fin (s.N + n + j) :=
    Fin.append (Fin.castAdd j ∘ Fin.castAdd n)
      (Fin.append (Fin.castAdd j ∘ Fin.natAdd s.N) (Fin.natAdd (s.N + n)))
  have hu : Fin.append (Fin.append s.u x) z ∘ g = Fin.append s.u (Fin.append x z) := by
    simp only [g, comp_append, ← Function.comp_assoc, append_comp_castAdd, append_comp_natAdd]
  have e1 : g ∘ Fin.castAdd (n + j) = Fin.castAdd j ∘ Fin.castAdd n := by funext i; simp [g]
  have e2 : g ∘ Fin.natAdd s.N
      = Fin.append (Fin.castAdd j ∘ Fin.natAdd s.N) (Fin.natAdd (s.N + n)) := by
    funext i; simp [g]
  unfold Holds
  rw [← hu, F.mem_ren_impl, e1, e2]
  have hb : (Diagram.ren (Fin.append (Fin.castAdd j ∘ Fin.natAdd s.N) (Fin.natAdd (s.N + n)))
      ⨾ p.neg).neg ≋ Diagram.ren (Fin.append (Fin.castAdd j ∘ Fin.natAdd s.N)
        (Fin.natAdd (s.N + n))) ⨾ p := by
    simpa using ((IsMap.ren _).comp_neg p).symm.neg
  have ha : Diagram.ren (Fin.castAdd j ∘ Fin.castAdd n) ⨾ s.P ≋ fst (s.N + n) j ⨾ s.weak n :=
    (ren_ren _ _ _).symm.trans (Eqv.comp .white (fst_eqv_ren _ _).symm (.refl _))
  exact F.congr ((conj_comm _ _).trans (Eqv.conj hb ha)).neg

variable (F) in
/-- A stage that a family does not refute, adjoined to it: the family of
what holds at the stage. -/
def family (s : Stage S V) (hs : s.Ok F) : Family C V where
  mem x q := s.Holds F x q
  mono := Holds.le
  conj := Holds.conj
  top x := holds_of_mem s (F.top x)
  ren f x p := Holds.ren f x p
  proper := fun h => Holds.not_neg hs (q := discards .white 0) (holds_of_mem s (F.top _)) h
  ex {n j} x p h := by
    by_contra hc
    have h1 := mem_of_no_witness (s := s) (x := x) (p := p) fun ⟨z, hz⟩ =>
      hc ⟨z, fun hh => hz ((holds_append_neg x z p).1 hh)⟩
    have hE : (Diagram.ren (Fin.natAdd s.N) ⨾ ((fst n j).op ⨾ p).neg).neg
        ≋ Diagram.ren (Fin.natAdd s.N) ⨾ ((fst n j).op ⨾ p) := by
      simpa using ((IsMap.ren _).comp_neg ((fst n j).op ⨾ p)).symm.neg
    exact h ((F.congr ((conj_comm _ _).trans (Eqv.conj (.refl _) hE.symm)).neg).1 h1)

end Stage

/-! ## The chain -/

/-- The chain of stages, from the stage of no variable, a task at each
step. -/
noncomputable def chain (e : ℕ → Task S V) : ℕ → Stage S V
  | 0 => ⟨0, Fin.elim0, discards .white 0⟩
  | k + 1 => (chain e k).step F (e k)

theorem chain_le (e : ℕ → Task S V) {k k' : ℕ} (h : k ≤ k') :
    (F.chain e k).le (F.chain e k') := by
  induction h with
  | refl => exact Stage.le_refl _
  | step _ ih => exact Stage.le_trans ih (Stage.le_step _ _)

theorem chain_ok (e : ℕ → Task S V) : ∀ k, (F.chain e k).Ok F
  | 0 => F.proper
  | k + 1 => Stage.step_ok (chain_ok e k) (e k)

/-- A predicate holds of a tuple along the chain: at some stage. -/
def Chain (e : ℕ → Task S V) {n} (x : Fin n → V) (q : Diagram S n 0) : Prop :=
  ∃ k, (F.chain e k).Holds F x q

namespace Chain

variable {F} {e : ℕ → Task S V} {n : ℕ} {x : Fin n → V}

theorem conj {p q : Diagram S n 0} : F.Chain e x p → F.Chain e x q →
    F.Chain e x (Diagram.conj p q)
  | ⟨k, hp⟩, ⟨k', hq⟩ => ⟨max k k', (hp.mono (F.chain_le e (le_max_left k k'))).conj
    (hq.mono (F.chain_le e (le_max_right k k')))⟩

theorem not_neg {p : Diagram S n 0} : F.Chain e x p.neg → ¬ F.Chain e x p
  | ⟨k, hn⟩, ⟨k', hp⟩ => (hp.mono (F.chain_le e (le_max_right k k'))).not_neg
    (F.chain_ok e _) (hn.mono (F.chain_le e (le_max_left k k')))

/-- Every task is done: a predicate has witnesses along the chain, or the
chain says that there is none. -/
theorem witness (he : ∀ t, ∃ k, e k = t) {j} (p : Diagram S (n + j) 0) :
    (∃ z : Fin j → V, F.Chain e (Fin.append x z) p)
      ∨ F.Chain e x ((fst n j).op ⨾ p).neg := by
  obtain ⟨k, hk⟩ := he ⟨n, j, x, p⟩
  have h := (F.chain e k).step_spec (F := F) x p
  rw [← hk] at h
  exact h.imp (fun ⟨z, hz⟩ => ⟨z, k + 1, hz⟩) fun hn => ⟨k + 1, hn⟩

theorem neg_of_not (he : ∀ t, ∃ k, e k = t) {p : Diagram S n 0} (h : ¬ F.Chain e x p) :
    F.Chain e x p.neg := by
  rcases witness (x := x) he (j := 0) p with ⟨z, k, h'⟩ | ⟨k, h'⟩
  · have ex : Fin.append x z = x := funext fun i => Fin.append_left x z i
    rw [ex] at h'
    exact absurd ⟨k, h'⟩ h
  · have e' : (fst n 0).op ⨾ p ≋ p :=
      (Eqv.comp .white (fst_zero n).op (.refl p)).trans
        (by simpa using Eqv.of_equation (.id_left p))
    exact ⟨k, h'.le (C.of_derives e'.neg.1)⟩

end Chain

/-- The theory of a chain that does every task: what holds along it. -/
noncomputable def theoryOfChain (e : ℕ → Task S V) (he : ∀ t, ∃ k, e k = t) : Theory C V where
  mem x q := F.Chain e x q
  mono := fun ⟨k, hp⟩ h => ⟨k, hp.le h⟩
  conj := Chain.conj
  top x := ⟨0, Stage.holds_of_mem _ (F.top x)⟩
  ren f x p := exists_congr fun _ => Stage.Holds.ren f x p
  proper := fun h => Chain.not_neg (p := (discards .white 0).neg) (by
    rw [Diagram.neg_neg]; exact ⟨0, Stage.holds_of_mem _ (F.top Fin.elim0)⟩) h
  ex x p h := by
    rcases Chain.witness (x := x) he p with ⟨z, hz⟩ | hn
    · exact ⟨z, fun hc => Chain.not_neg hc hz⟩
    · exact absurd hn h
  neg x p := ⟨Chain.not_neg, Chain.neg_of_not he⟩

/-- **Saturation**: a family of filters with witnesses, on countably many
variables, is in a theory on the same variables. -/
theorem exists_theory [Countable S.Box] [Countable V] (F : Family C V) :
    ∃ T : Theory C V, ∀ {n} (x : Fin n → V) (p : Diagram S n 0), F.mem x p → T.mem x p := by
  have : Nonempty (Task S V) := ⟨⟨0, 0, Fin.elim0, unit .white⟩⟩
  obtain ⟨e, he⟩ := exists_surjective_nat (Task S V)
  exact ⟨F.theoryOfChain e he, fun x p h => ⟨0, Stage.holds_of_mem _ h⟩⟩

end Family

/-! ## The theorems of a calculus

Where to start a saturation from: what a calculus proves of numbers, with as
many fresh numbers as a witness needs, `Calculus.free`, and, on no variable
at all, what follows from a closed predicate that says there is no
individual, `Calculus.closed`. -/

/-- A predicate, with one that it and another exclude, excludes the other. -/
theorem conj_neg_le {n} (a b : Diagram S n 0) : conj a (conj a b).neg ≲ b.neg :=
  complete _ _ fun M xs ys hx hy => by
    simp only [Model.eval_neg, Model.eval_conj _ _ xs ys hx hy]; tauto

/-- There is an individual where there is a wire. -/
theorem le_fst_op_of_pos {n} (i : Fin n) :
    (discards .white n : Diagram S n 0) ≲ (fst n 1).op ⨾ discards .white (n + 1) :=
  (IsMap.ren fun _ : Fin 1 => i).comp_discards.2.trans
    ((exists_graph_eqv_dom (Diagram.ren fun _ : Fin 1 => i)).2.trans
      (.comp_right .white _ (le_discards _)))

/-- The renaming of no variable to no variable is the identity. -/
theorem ren_elim0_comp (g : Diagram S 0 0) :
    Diagram.ren (fun i : Fin 0 => (i.elim0 : Fin 0)) ⨾ g ≋ g := by
  rw [show (fun i : Fin 0 => (i.elim0 : Fin 0)) = id from funext fun i => i.elim0]
  exact ⟨(Derives.comp_left .white (ren_id 0).1 _).trans (.equation (.id_left g)),
    (Derives.equation_symm (.id_left g)).trans (.comp_left .white (ren_id 0).2 _)⟩

/-- Hiding no wire. -/
theorem fst_op_zero_comp_le (p : Diagram S (0 + 0) 0) : (fst 0 0).op ⨾ p ≲ p :=
  complete _ _ fun M xs ys hx _ h => by
    obtain ⟨zs, hz, -, h⟩ := h
    rw [List.length_eq_zero_iff.1 hx]
    rwa [List.length_eq_zero_iff.1 hz] at h

/-- A witness is an individual. -/
theorem fst_op_succ_comp_le (j : ℕ) (p : Diagram S (0 + (j + 1)) 0) :
    (fst 0 (j + 1)).op ⨾ p ≲ (fst 0 1).op ⨾ discards .white (0 + 1) :=
  complete _ _ fun M xs ys hx hy h => by
    obtain ⟨zs, hz, -, -⟩ := h
    obtain rfl := List.length_eq_zero_iff.1 hx
    obtain rfl := List.length_eq_zero_iff.1 hy
    refine ⟨zs.take 1, by simp; omega, ?_, ?_⟩
    · rw [Model.eval_op]
      simp [fst, Model.eval, Model.eval_ids, (Model.isFun_discards _).2]
      omega
    · simp [(Model.isFun_discards _).2]
      omega

/-- A bound on a tuple of numbers. -/
theorem exists_lt {n} (x : Fin n → ℕ) : ∃ N, ∀ i, x i < N :=
  ⟨Finset.univ.sup x + 1, fun i => Nat.lt_succ_of_le (Finset.le_sup (Finset.mem_univ i))⟩

/-- A tuple of numbers below a bound. -/
def below {n N} (x : Fin n → ℕ) (hx : ∀ i, x i < N) : Fin n → Fin N := fun i => ⟨x i, hx i⟩

/-- The `j` numbers from `M` on, moved after the `N` first. -/
def shift (M N j : ℕ) (i : Fin N) : Fin (N + j) :=
  if h : M ≤ i.1 ∧ i.1 < M + j then Fin.natAdd N ⟨i.1 - M, by omega⟩ else Fin.castAdd j i

theorem shift_append {n j M N} (x : Fin n → ℕ) (hM : ∀ i, x i < M)
    (hxz : ∀ i, Fin.append x (fun i : Fin j => M + i.1) i < N) (hx : ∀ i, x i < N) :
    shift M N j ∘ below (Fin.append x fun i : Fin j => M + i.1) hxz
      = Fin.append (Fin.castAdd j ∘ below x hx) (Fin.natAdd N) := by
  funext i
  refine Fin.addCases (fun i => ?_) (fun i => ?_) i
  · have e : Fin.append x (fun i : Fin j => M + i.1) (Fin.castAdd j i) = x i :=
      Fin.append_left _ _ i
    have := hM i
    apply Fin.ext
    simp only [Function.comp, below, shift, e, Fin.append_left]
    split_ifs with h
    · omega
    · rfl
  · have e : Fin.append x (fun i : Fin j => M + i.1) (Fin.natAdd n i) = M + i.1 :=
      Fin.append_right _ _ i
    have := i.2
    apply Fin.ext
    simp only [Function.comp, below, shift, e, Fin.append_right]
    split_ifs with h
    · simp
    · omega

namespace Calculus

variable (C : Calculus S)

/-- What holds of everything holds of every renaming. -/
theorem lift {N N'} (g : Fin N → Fin N') {P : Diagram S N 0}
    (h : C.le (discards .white N) P) : C.le (discards .white N') (Diagram.ren g ⨾ P) :=
  C.trans (C.of_derives (IsMap.ren g).comp_discards.2) (C.comp _ h)

theorem top_conj {n} {a b : Diagram S n 0} (ha : C.le (discards .white n) a)
    (hb : C.le (discards .white n) b) : C.le (discards .white n) (Diagram.conj a b) :=
  C.trans (C.of_derives (le_conj (.refl _) (.refl _)))
    (C.trans (C.conj _ hb) (C.conj_left b ha))

/-- Generalisation: what fails of everything, with `j` more wires, has no
witness. -/
theorem forall_intro {N j} {q : Diagram S (N + j) 0}
    (h : C.le (discards .white (N + j)) q.neg) :
    C.le (discards .white N) ((fst N j).op ⨾ q).neg := by
  have h1 : C.le q (discards .white (N + j)).neg := by
    have := C.neg h
    rwa [Diagram.neg_neg] at this
  have h2 := C.neg (C.trans (C.comp (fst N j).op h1) (C.of_derives (fst_op_comp_false N j)))
  rwa [Diagram.neg_neg] at h2

/-- Two predicates that nothing satisfies together exclude each other. -/
theorem le_neg_of_top_le {n} {a b : Diagram S n 0}
    (h : C.le (discards .white n) (Diagram.conj a b).neg) : C.le a b.neg :=
  C.trans (C.of_derives (le_conj (.refl a) (le_discards a)))
    (C.trans (C.conj a h) (C.of_derives (conj_neg_le a b)))

/-- The calculus proves a predicate of a tuple of numbers: of them among all
the numbers below a bound. -/
def Proves {n} (x : Fin n → ℕ) (q : Diagram S n 0) : Prop :=
  ∃ N, ∃ hx : ∀ i, x i < N, C.le (discards .white N) (Diagram.ren (below x hx) ⨾ q)

variable {C}

/-- What is proved below a bound is proved below every greater one. -/
theorem Proves.of_le {n} {x : Fin n → ℕ} {q : Diagram S n 0} (h : C.Proves x q) :
    ∃ N₀, ∀ N, N₀ ≤ N → ∃ hx : ∀ i, x i < N,
      C.le (discards .white N) (Diagram.ren (below x hx) ⨾ q) := by
  obtain ⟨N₀, hx, h⟩ := h
  exact ⟨N₀, fun N hN => ⟨fun i => lt_of_lt_of_le (hx i) hN,
    C.trans (C.lift (Fin.castLE hN) h) (C.of_derives (ren_ren _ _ q).1)⟩⟩

variable (C)

/-- The family of what a calculus proves of numbers, if it does not prove
that nothing holds. -/
def free (hC : ∀ N, ¬ C.le (discards .white N) (discards .white N).neg) : Family C ℕ where
  mem x q := C.Proves x q
  mono := fun ⟨N, hx, h⟩ hpq => ⟨N, hx, C.trans h (C.comp _ hpq)⟩
  conj {n x p q} hp hq := by
    obtain ⟨N₁, k₁⟩ := hp.of_le
    obtain ⟨N₂, k₂⟩ := hq.of_le
    obtain ⟨hx, h₁⟩ := k₁ (max N₁ N₂) (le_max_left _ _)
    obtain ⟨_, h₂⟩ := k₂ (max N₁ N₂) (le_max_right _ _)
    exact ⟨_, hx, C.trans (C.top_conj h₁ h₂) (C.of_derives ((IsMap.ren _).comp_conj p q).2)⟩
  top x := by
    obtain ⟨N, hx⟩ := exists_lt x
    exact ⟨N, hx, C.of_derives (IsMap.ren _).comp_discards.2⟩
  ren f x p := by
    constructor
    · rintro ⟨N, hx, h⟩
      exact ⟨N, fun i => hx (f i), C.trans h (C.of_derives (ren_ren _ f p).1)⟩
    · intro h
      obtain ⟨N₀, k⟩ := h.of_le
      obtain ⟨M, hM⟩ := exists_lt x
      obtain ⟨_, h'⟩ := k (max N₀ M) (le_max_left _ _)
      have hx : ∀ i, x i < max N₀ M := fun i => lt_of_lt_of_le (hM i) (le_max_right _ _)
      exact ⟨max N₀ M, hx, C.trans h' (C.of_derives (ren_ren (below x hx) f p).2)⟩
  proper := fun ⟨N, _, h⟩ => hC N (C.trans h (C.of_derives (IsMap.ren _).comp_false.1))
  ex {n j} x p h := by
    by_contra hc
    obtain ⟨M, hM⟩ := exists_lt x
    obtain ⟨N, hxz, hN⟩ : C.Proves (Fin.append x fun i : Fin j => M + i.1) p.neg :=
      not_not.1 fun hn => hc ⟨_, hn⟩
    have hx : ∀ i, x i < N := fun i => by
      have := hxz (Fin.castAdd j i)
      rwa [Fin.append_left] at this
    have h1 := C.trans (C.lift (shift M N j) hN) (C.of_derives (ren_ren _ _ p.neg).1)
    rw [shift_append x hM hxz hx] at h1
    have h2 := C.forall_intro (C.trans h1 (C.of_derives ((IsMap.ren _).comp_neg p).2))
    exact h ⟨N, hx, C.trans h2 (C.of_derives
      ((fst_op_comp_ren (below x hx) p).neg.1.trans ((IsMap.ren _).comp_neg _).1))⟩

/-- The family, on no variable, of what follows from a closed predicate that
is not false and says that there is no individual. -/
def closed (g : Diagram S 0 0) (hg : ¬ C.le g (discards .white 0).neg)
    (he : C.le g ((fst 0 1).op ⨾ discards .white (0 + 1)).neg) : Family C Empty where
  mem {n} _ q := C.le (Diagram.ren (fun i : Fin 0 => i.elim0) ⨾ g) q
  mono h hpq := C.trans h hpq
  conj hp hq := C.trans (C.of_derives (le_conj (.refl _) (.refl _)))
    (C.trans (C.conj _ hq) (C.conj_left _ hp))
  top _ := C.of_derives (le_discards _)
  ren {N n} f x p := by
    obtain rfl : N = 0 := Nat.eq_zero_of_not_pos fun h => (x ⟨0, h⟩).elim
    obtain rfl : n = 0 := Nat.eq_zero_of_not_pos fun h => (f ⟨0, h⟩).elim0
    obtain rfl : f = id := funext fun i => i.elim0
    exact ⟨fun h => C.trans h (C.of_derives
        ((Derives.comp_left .white (ren_id 0).1 _).trans (.equation (.id_left p)))),
      fun h => C.trans h (C.of_derives
        ((Derives.equation_symm (.id_left p)).trans (.comp_left .white (ren_id 0).2 _)))⟩
  proper h := hg (C.trans (C.of_derives (ren_elim0_comp g).2) h)
  ex {n j} x p h := by
    obtain rfl : n = 0 := Nat.eq_zero_of_not_pos fun h => (x ⟨0, h⟩).elim
    cases j with
    | zero =>
      exact ⟨Fin.elim0, fun h' => h (C.trans h' (C.of_derives (fst_op_zero_comp_le p).negate))⟩
    | succ j =>
      exact (h (C.trans (C.of_derives (ren_elim0_comp g).1) (C.trans he
        (C.of_derives (fst_op_succ_comp_le j p).negate)))).elim

end Calculus

end DisCoLean.Peirce.Beta
