import DisCoLean.Peirce.Gamma.Modal

/-!
# The canonical model

The worlds of the canonical Kripke model, `canonical`, are the theories on a
type of variables `V`, closed under the laws of gamma, that have the same
equality, a setoid `s`: its individuals are the classes of the variables,
the same at every world. A world reaches another by a relation, from agents,
when the second holds all that is necessary at the first, of those agents.

The truth lemma, `truth`: a diagram reads at a world, on the classes of two
tuples of variables, as what holds of them in the theory. It is that of the
term model of a Henkin theory, `Beta.Henkin.eval_iff`, for the generators,
the compositions and the tensors. For a bubble, what is necessary holds at
every world the relation reaches by the definition of the model, and what is
not necessary fails at a world that `exists_accessible` builds, on the same
variables and with the same equality.
-/

namespace DisCoLean.Peirce.Gamma

open Beta (Colour)

variable {S : Signature}

/-- The classes of a tuple of variables. -/
def classes {V : Type} (s : Setoid V) {n} (x : Fin n → V) : List (Quotient s) :=
  List.ofFn fun i => Quotient.mk s (x i)

theorem classes_append {V : Type} (s : Setoid V) {n n'} (x : Fin (n + n') → V) :
    classes s x = classes s (x ∘ Fin.castAdd n') ++ classes s (x ∘ Fin.natAdd n) := by
  unfold classes
  rw [← List.ofFn_fin_append]
  congr 1
  funext i
  refine Fin.addCases (fun i => ?_) (fun i => ?_) i <;> simp

theorem classes_length {V : Type} (s : Setoid V) {n} (x : Fin n → V) :
    (classes s x).length = n := List.length_ofFn

theorem classes_take {V : Type} (s : Setoid V) {n n'} (x : Fin (n + n') → V) :
    (classes s x).take n = classes s (x ∘ Fin.castAdd n') := by
  rw [classes_append s x, List.take_left' (classes_length s _)]

theorem classes_drop {V : Type} (s : Setoid V) {n n'} (x : Fin (n + n') → V) :
    (classes s x).drop n = classes s (x ∘ Fin.natAdd n) := by
  rw [classes_append s x, List.drop_left' (classes_length s _)]

/-- Every list of classes is the classes of a tuple. -/
theorem exists_classes {V : Type} (s : Setoid V) {n} (as : List (Quotient s))
    (h : as.length = n) : ∃ a : Fin n → V, classes s a = as := by
  subst h
  exact ⟨fun i => (as.get i).out, by simp [classes, Quotient.out_eq]⟩

variable (F : Frame S) (V : Type)

/-- The canonical Kripke model of a frame, on variables with an equality: its
worlds are the theories with that equality, its individuals the classes of
the variables. -/
def canonical (s : Setoid V) : Kripke S where
  W := {T : Beta.Theory (calculus F) V // T.henkin.setoid = s}
  D := Quotient s
  R r T as T' := ∀ a : Fin (S.agents r) → V, classes s a = as →
    ∀ {n} (x : Fin n → V) (q : Beta.Diagram S.flat n 0),
      T.1.mem (Fin.append a x) (nec r q) → T'.1.mem x q
  I T B xs ys := ∃ (x : Fin (S.dom B) → V) (y : Fin (S.cod B) → V),
    xs = classes s x ∧ ys = classes s y
      ∧ T.1.henkin.Holds (.box (S := S.flat) .white (.inl B)) x y

/-- A diagram reads at every world of the canonical model, on the classes of
two tuples of variables, as what holds of them in the theory. -/
def Truth {n m} (d : Diagram S n m) : Prop :=
  ∀ (s : Setoid V) (w : (canonical F V s).W) (x : Fin n → V) (y : Fin m → V),
    (canonical F V s).eval d w (classes s x) (classes s y) ↔ w.1.henkin.Holds d.flat x y

variable {F V}

theorem Truth.neg {n m} {d : Diagram S n m} (h : Truth F V d) : Truth F V d.neg :=
  fun s w x y => (Kripke.eval_neg d w _ _).trans <| (not_congr (h s w x y)).trans <| by
    rw [Diagram.flat_neg]; exact (w.1.henkin.holds_neg d.flat x y).symm

theorem truth_gen {n m} (c : Colour) (g : Gen S n m) : Truth F V (.gen c g) := by
  rintro s ⟨T, hT⟩ x y
  subst hT
  refine Iff.trans ?_ (T.henkin.eval_iff (g.flat c) x y)
  cases g <;> cases c <;> exact Iff.rfl

theorem truth_comp {n m k} {d : Diagram S n m} {e : Diagram S m k} (hd : Truth F V d)
    (he : Truth F V e) : Truth F V (.comp .white d e) := by
  rintro s ⟨T, hT⟩ x z
  subst hT
  refine Iff.trans ?_ (T.henkin.holds_comp d.flat e.flat x z).symm
  constructor
  · rintro ⟨ys, hy, h1, h2⟩
    obtain ⟨y, rfl⟩ := T.henkin.exists_cls ys hy
    exact ⟨y, (hd _ ⟨T, rfl⟩ x y).1 h1, (he _ ⟨T, rfl⟩ y z).1 h2⟩
  · rintro ⟨y, h1, h2⟩
    exact ⟨T.henkin.cls y, T.henkin.cls_length y, (hd _ ⟨T, rfl⟩ x y).2 h1,
      (he _ ⟨T, rfl⟩ y z).2 h2⟩

theorem truth_tensor {n m n' m'} {d : Diagram S n m} {e : Diagram S n' m'}
    (hd : Truth F V d) (he : Truth F V e) : Truth F V (.tensor .white d e) := by
  intro s w x y
  show (canonical F V s).eval d w ((classes s x).take n) ((classes s y).take m)
    ∧ (canonical F V s).eval e w ((classes s x).drop n) ((classes s y).drop m) ↔ _
  refine Iff.trans (and_congr ?_ ?_) (w.1.henkin.holds_tensor d.flat e.flat x y).symm
  · exact (iff_of_eq (congrArg₂ ((canonical F V s).eval d w) (classes_take s x)
      (classes_take s y))).trans (hd s w _ _)
  · exact (iff_of_eq (congrArg₂ ((canonical F V s).eval e w) (classes_drop s x)
      (classes_drop s y))).trans (he s w _ _)

/-- A theory that holds all that is necessary at a world, of agents, is a
world that the relation reaches from the classes of the agents: it has the
same equality. -/
theorem reaches {s : Setoid V} {T T' : Beta.Theory (calculus F) V} (hT : T.henkin.setoid = s)
    {r : S.Rel} (a : Fin (S.agents r) → V)
    (hacc : ∀ {n} (x : Fin n → V) (q : Beta.Diagram S.flat n 0),
      T.mem (Fin.append a x) (nec r q) → T'.mem x q) :
    ∃ hs : T'.henkin.setoid = s, (canonical F V s).R r ⟨T, hT⟩ (classes s a) ⟨T', hs⟩ := by
  refine ⟨(Setoid.ext (s := T'.henkin.setoid) (t := T.henkin.setoid) fun i j =>
    Theory.eq_iff_of_accessible T _ hacc i j).trans hT, ?_⟩
  intro a' ha k z q hq
  subst hT
  have ha' : ∀ i, T.henkin.Eq (a' i) (a i) := T.henkin.cls_eq_iff.1 ha
  refine hacc z q (T.mem_of_eq (fun i => ?_) hq)
  refine Fin.addCases (fun i => ?_) (fun i => ?_) i
  · simpa using T.henkin.eq_symm (ha' i)
  · simpa using T.henkin.eq_refl (z i)

theorem truth_bubble [Countable S.flat.Box] [Countable V] {n m} (r : S.Rel)
    {d : Diagram S n m} (hd : Truth F V d) : Truth F V (.bubble .white r d) := by
  rintro s ⟨T, hT⟩ x y
  refine Iff.trans ?_ (Theory.holds_bubble T d x y).symm
  show (∀ v, (canonical F V s).R r ⟨T, hT⟩ ((classes s x).take (S.agents r)) v →
    (canonical F V s).eval d v ((classes s x).drop (S.agents r)) (classes s y)) ↔ _
  refine Iff.trans (forall_congr' fun v => imp_congr
    (iff_of_eq (congrArg (fun as => (canonical F V s).R r ⟨T, hT⟩ as v) (classes_take s x)))
    (iff_of_eq (congrArg (fun xs => (canonical F V s).eval d v xs (classes s y))
      (classes_drop s x)))) ?_
  constructor
  · intro h
    by_contra hn
    obtain ⟨T', hacc, hT'⟩ := exists_accessible (r := r) T (x ∘ Fin.castAdd n)
      (Fin.append (x ∘ Fin.natAdd _) y) d.flat.graph.neg (by rwa [Beta.Diagram.neg_neg])
    obtain ⟨hs, hR⟩ := reaches hT (x ∘ Fin.castAdd n) hacc
    exact (T'.neg _ _).1 hT' ((hd s ⟨T', hs⟩ _ y).1 (h _ hR))
  · intro h v hv
    exact (hd s v _ y).2 (hv _ rfl _ _ h)

/-- **The truth lemma**: a diagram reads at a world of the canonical model as
what holds in its theory. -/
theorem truth [Countable S.flat.Box] [Countable V] {n m} (d : Diagram S n m) :
    Truth F V d := by
  induction d with
  | gen c g => exact truth_gen c g
  | comp c d e ihd ihe =>
    cases c
    · exact truth_comp ihd ihe
    · simpa [Diagram.neg, Colour.swap] using (truth_comp ihd.neg ihe.neg).neg
  | tensor c d e ihd ihe =>
    cases c
    · exact truth_tensor ihd ihe
    · simpa [Diagram.neg, Colour.swap] using (truth_tensor ihd.neg ihe.neg).neg
  | bubble c r d ih =>
    cases c
    · exact truth_bubble r ih
    · exact (truth_bubble r ih).neg
  | bubbleOp c r d ih =>
    have hw : Truth F V (.bubbleOp .white r d) := fun s w x y =>
      (truth_bubble r ih s w y x).trans
        (w.1.henkin.holds_op (Diagram.bubble .white r d).flat y x).symm
    cases c
    · exact hw
    · exact hw.neg

end DisCoLean.Peirce.Gamma
