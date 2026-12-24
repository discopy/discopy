import DisCoLean.Peirce.Beta.Henkin

/-!
# The model of a Henkin theory

The variables of a Henkin theory `T`, up to its equality `T.Eq`, are a model,
`T.model`: a box relates two lists of classes when it holds of variables in
them. This is the Henkin interpretation, Definition 8.3 of Bonchi, Di
Giorgio, Haydon and Sobociński (arXiv:2505.05306), with variables in place of
constants. A theory with no variable has the empty model.

The truth lemma, `eval_iff`, Proposition 8.4: a diagram reads in the model as
what holds in the theory, `T.model.eval c (T.cls x) (T.cls y) ↔ T.Holds c x y`
for the classes `T.cls x` of a tuple of variables. The proof is an induction
on the diagram, each case one lemma of `Henkin.lean`:

* a wire, a swap, a copy and a discard are renamings (`swap_eqv_ren`,
  `copy_eqv_ren`), so they hold exactly of equal variables, `holds_ren`, and
  a merge and a start are their mirror images, `holds_op`;
* a box holds by definition, since what holds does not tell equal variables
  apart, `holds_of_eq`, and its converse is its mirror image;
* a white composition holds exactly when some tuple of variables stands
  between its parts, `holds_comp`, a white tensor when each part does,
  `holds_tensor`;
* a black diagram is the cut of a white one, and a cut holds exactly when
  what is cut does not, `holds_neg`, as it reads in a model, `Model.eval_neg`.
-/

namespace DisCoLean.Peirce.Beta

open Diagram

variable {S : Signature}

/-! ## The wires are renamings -/

/-- Moving the last of two wires to the front is the swap. -/
theorem swapLast_one : (swapLast .white 1 : Diagram S 2 2) ≋ swap .white := by
  have hS : (unit .white ⊗ swap .white : Diagram S 2 2) ≋ swap .white :=
    Eqv.of_equation (.tensor_unit_left (swap .white))
  exact (Eqv.comp .white hS ids_two.symm).trans (Eqv.of_equation (.id_right _))

/-- The symmetry of one wire and one wire is the swap. -/
theorem swaps_one_one : (swaps .white 1 1 : Diagram S 2 2) ≋ swap .white := by
  have hA : ((unit .white ⊗ wire .white) ⊗ wire .white : Diagram S 2 2) ≋ ids .white 2 :=
    (Eqv.tensor .white (Eqv.of_equation (.tensor_unit_left (wire .white))) (.refl _)).trans
      ids_two.symm
  have hU : (unit .white ⊗ swapLast .white 1 : Diagram S 2 2) ≋ swapLast .white 1 :=
    Eqv.of_equation (.tensor_unit_left (swapLast .white 1))
  exact (Eqv.comp .white hA (hU.trans swapLast_one)).trans (Eqv.of_equation (.id_left _))

/-- The first wire after a swap is the second. -/
theorem swap_fst : (swap .white ⨾ fst 1 1 : Diagram S 2 1) ≋ snd 1 1 :=
  (Eqv.comp .white swaps_one_one.symm (Eqv.tensor .white (.refl _) discards_one)).trans <|
    (Eqv.of_equation (.swap_naturality (discard .white : Diagram S 1 0) 1)).symm.trans <|
      (Eqv.comp .white (.refl _) swaps_zero_one).trans <|
        (Eqv.of_equation (.id_right _)).trans (Eqv.tensor .white discards_one.symm (.refl _))

/-- The second wire after a swap is the first. -/
theorem swap_snd : (swap .white ⨾ snd 1 1 : Diagram S 2 1) ≋ fst 1 1 :=
  (Eqv.comp .white (.refl _) swap_fst.symm).trans <|
    (Eqv.of_equation (.comp_assoc ..)).symm.trans <|
      (Eqv.comp .white ((Eqv.of_equation .swap_involution).trans ids_two.symm) (.refl _)).trans
        (Eqv.of_equation (.id_left _))

/-- The swap is the renaming that exchanges two variables. -/
theorem swap_eqv_ren :
    (swap .white : Diagram S 2 2) ≋ ren (Fin.append (Fin.natAdd 1) (Fin.castAdd 1)) :=
  (IsMap.swap.eqv_pair_fst_snd (n := 1) (m := 1)).trans <|
    (Eqv.pair (swap_fst.trans (snd_eqv_ren 1 1)) (swap_snd.trans (fst_eqv_ren 1 1))).trans
      (pair_ren _ _)

/-- The copy is the renaming that picks its variable twice. -/
theorem copy_eqv_ren : (copy .white : Diagram S 1 2) ≋ ren (fun _ : Fin 2 => (0 : Fin 1)) := by
  have h := copies_one.symm.trans (copies_eqv_ren (S := S) 1)
  rwa [Subsingleton.elim (Fin.append id id : Fin (1 + 1) → Fin 1) fun _ => 0] at h

/-- The discard is the renaming that picks no variable. -/
theorem discard_eqv_ren (g : Fin 0 → Fin 1) : (discard .white : Diagram S 1 0) ≋ ren g :=
  IsMap.discard.eqv_discards.trans (IsMap.ren g).eqv_discards.symm

namespace Henkin

variable (T : Henkin S)

/-! ## The model -/

/-- The variables of a theory up to its equality. -/
def setoid : Setoid T.V := ⟨T.Eq, ⟨T.eq_refl, T.eq_symm, T.eq_trans⟩⟩

/-- The classes of a tuple of variables. -/
def cls {n} (x : Fin n → T.V) : List (Quotient T.setoid) :=
  List.ofFn fun i => Quotient.mk T.setoid (x i)

/-- The model of a Henkin theory, on the classes of its variables: a box
relates two lists when it holds of variables in them. -/
def model : Model S where
  X := Quotient T.setoid
  R r xs ys := ∃ (x : Fin (S.dom r) → T.V) (y : Fin (S.cod r) → T.V),
    xs = T.cls x ∧ ys = T.cls y ∧ T.Holds (box .white r) x y

theorem mk_eq_iff {a b : T.V} :
    Quotient.mk T.setoid a = Quotient.mk T.setoid b ↔ T.Eq a b :=
  ⟨Quotient.exact, fun h => Quotient.sound h⟩

theorem cls_length {n} (x : Fin n → T.V) : (T.cls x).length = n := List.length_ofFn

/-- Two tuples have the same classes exactly when they are equal in the
theory, wire by wire. -/
theorem cls_eq_iff {n} {x y : Fin n → T.V} : T.cls x = T.cls y ↔ ∀ i, T.Eq (x i) (y i) := by
  unfold cls
  rw [List.ofFn_injective.eq_iff, funext_iff]
  exact forall_congr' fun i => T.mk_eq_iff

/-- Every list of classes is the classes of a tuple. -/
theorem exists_cls {m} (ys : List (Quotient T.setoid)) (h : ys.length = m) :
    ∃ z : Fin m → T.V, ys = T.cls z := by
  subst h
  exact ⟨fun i => (ys.get i).out, by simp [cls, Quotient.out_eq]⟩

theorem cls_append {n n'} (x : Fin (n + n') → T.V) :
    T.cls x = T.cls (x ∘ Fin.castAdd n') ++ T.cls (x ∘ Fin.natAdd n) := by
  unfold cls
  rw [← List.ofFn_fin_append]
  congr 1
  funext i
  refine Fin.addCases (fun i => ?_) (fun i => ?_) i <;> simp

theorem cls_take {n n'} (x : Fin (n + n') → T.V) :
    (T.cls x).take n = T.cls (x ∘ Fin.castAdd n') := by
  rw [T.cls_append x, List.take_left' (T.cls_length _)]

theorem cls_drop {n n'} (x : Fin (n + n') → T.V) :
    (T.cls x).drop n = T.cls (x ∘ Fin.natAdd n) := by
  rw [T.cls_append x, List.drop_left' (T.cls_length _)]

/-! ## The truth lemma -/

/-- A diagram reads in the model as what holds in the theory. -/
def Truth {n m} (c : Diagram S n m) : Prop :=
  ∀ (x : Fin n → T.V) (y : Fin m → T.V), T.model.eval c (T.cls x) (T.cls y) ↔ T.Holds c x y

/-- The truth lemma of a cut, from that of what is cut. -/
theorem Truth.neg {n m} {c : Diagram S n m} (h : T.Truth c) : T.Truth c.neg := fun x y =>
  (Model.eval_neg c _ _).trans ((not_congr (h x y)).trans (T.holds_neg c x y).symm)

theorem truth_unit : T.Truth (unit .white) := fun x y =>
  ⟨fun _ => (T.holds_ids x y).2 fun i => i.elim0, fun _ => ⟨rfl, rfl⟩⟩

theorem truth_wire : T.Truth (wire .white) := fun x y => by
  have cx : T.cls x = [Quotient.mk T.setoid (x 0)] := rfl
  have cy : T.cls y = [Quotient.mk T.setoid (y 0)] := rfl
  rw [← T.holds_congr ids_one, T.holds_ids, Fin.forall_fin_one]
  simp only [← T.mk_eq_iff]
  change (∃ v, T.cls x = [v] ∧ T.cls y = [v]) ↔ _
  rw [cx, cy]
  constructor
  · rintro ⟨v, h, h'⟩
    exact (List.cons.inj h).1.trans (List.cons.inj h').1.symm
  · intro h
    exact ⟨_, rfl, by rw [h]⟩

theorem truth_swap : T.Truth (swap .white) := fun x y => by
  have cx : T.cls x = [Quotient.mk T.setoid (x 0), Quotient.mk T.setoid (x 1)] := rfl
  have cy : T.cls y = [Quotient.mk T.setoid (y 0), Quotient.mk T.setoid (y 1)] := rfl
  rw [T.holds_congr swap_eqv_ren, T.holds_ren, Fin.forall_fin_two]
  simp only [← T.mk_eq_iff]
  change (∃ a b, T.cls x = [a, b] ∧ T.cls y = [b, a]) ↔
    Quotient.mk T.setoid (x 1) = Quotient.mk T.setoid (y 0)
      ∧ Quotient.mk T.setoid (x 0) = Quotient.mk T.setoid (y 1)
  rw [cx, cy]
  constructor
  · rintro ⟨a, b, h, h'⟩
    have h1 := List.cons.inj h
    have h2 := List.cons.inj h1.2
    have h3 := List.cons.inj h'
    have h4 := List.cons.inj h3.2
    exact ⟨h2.1.trans h3.1.symm, h1.1.trans h4.1.symm⟩
  · rintro ⟨h1, h2⟩
    exact ⟨_, _, rfl, by rw [h1, h2]⟩

theorem truth_copy : T.Truth (copy .white) := fun x y => by
  have cx : T.cls x = [Quotient.mk T.setoid (x 0)] := rfl
  have cy : T.cls y = [Quotient.mk T.setoid (y 0), Quotient.mk T.setoid (y 1)] := rfl
  rw [T.holds_congr copy_eqv_ren, T.holds_ren, Fin.forall_fin_two]
  simp only [← T.mk_eq_iff]
  change (∃ v, T.cls x = [v] ∧ T.cls y = [v, v]) ↔ _
  rw [cx, cy]
  constructor
  · rintro ⟨v, h, h'⟩
    have h1 := List.cons.inj h
    have h2 := List.cons.inj h'
    have h3 := List.cons.inj h2.2
    exact ⟨h1.1.trans h2.1.symm, h1.1.trans h3.1.symm⟩
  · rintro ⟨h1, h2⟩
    exact ⟨_, rfl, by rw [← h1, ← h2]⟩

theorem truth_discard : T.Truth (discard .white) := fun x y => by
  rw [T.holds_congr (discard_eqv_ren Fin.elim0), T.holds_ren]
  exact ⟨fun _ i => i.elim0, fun _ => ⟨_, rfl, rfl⟩⟩

/-- The truth lemma of a mirror image, from that of the diagram. -/
theorem truth_op {n m} {c : Diagram S n m} (h : T.Truth c) : T.Truth c.op := fun x y =>
  (Model.eval_op c _ _).trans ((h y x).trans (T.holds_op c y x).symm)

theorem truth_box (r : S.Box) : T.Truth (box .white r) := fun x y => by
  constructor
  · rintro ⟨x', y', hx, hy, h⟩
    exact T.holds_of_eq (T.cls_eq_iff.1 hx) (T.cls_eq_iff.1 hy.symm) h
  · intro h
    exact ⟨x, y, rfl, rfl, h⟩

theorem truth_comp {n j m} {d : Diagram S n j} {e : Diagram S j m} (hd : T.Truth d)
    (he : T.Truth e) : T.Truth (d ⨾ e) := fun x y => by
  rw [T.holds_comp]
  change (∃ ys, ys.length = j ∧ T.model.eval d (T.cls x) ys ∧ T.model.eval e ys (T.cls y)) ↔ _
  constructor
  · rintro ⟨ys, hl, h1, h2⟩
    obtain ⟨z, rfl⟩ := T.exists_cls ys hl
    exact ⟨z, (hd x z).1 h1, (he z y).1 h2⟩
  · rintro ⟨z, h1, h2⟩
    exact ⟨T.cls z, T.cls_length z, (hd x z).2 h1, (he z y).2 h2⟩

theorem truth_tensor {n m n' m'} {d : Diagram S n m} {e : Diagram S n' m'} (hd : T.Truth d)
    (he : T.Truth e) : T.Truth (d ⊗ e) := fun x y => by
  rw [T.holds_tensor, ← hd, ← he, ← T.cls_take x, ← T.cls_take y, ← T.cls_drop x, ← T.cls_drop y]
  exact Iff.rfl

/-- The truth lemma, Proposition 8.4: a diagram reads in the model of a
Henkin theory as what holds in the theory. -/
theorem truth {n m} (c : Diagram S n m) : T.Truth c := by
  induction c with
  | unit c => cases c; exacts [T.truth_unit, T.truth_unit.neg]
  | wire c => cases c; exacts [T.truth_wire, T.truth_wire.neg]
  | swap c => cases c; exacts [T.truth_swap, T.truth_swap.neg]
  | copy c => cases c; exacts [T.truth_copy, T.truth_copy.neg]
  | discard c => cases c; exacts [T.truth_discard, T.truth_discard.neg]
  | merge c => cases c; exacts [T.truth_op T.truth_copy, (T.truth_op T.truth_copy).neg]
  | start c => cases c; exacts [T.truth_op T.truth_discard, (T.truth_op T.truth_discard).neg]
  | box c r => cases c; exacts [T.truth_box r, (T.truth_box r).neg]
  | converse c r =>
    cases c; exacts [T.truth_op (T.truth_box r), (T.truth_op (T.truth_box r)).neg]
  | comp c d e hd he =>
    cases c
    · exact T.truth_comp hd he
    · have h := (T.truth_comp hd.neg he.neg).neg
      simpa [Diagram.neg, Colour.swap] using h
  | tensor c d e hd he =>
    cases c
    · exact T.truth_tensor hd he
    · have h := (T.truth_tensor hd.neg he.neg).neg
      simpa [Diagram.neg, Colour.swap] using h

/-- A diagram reads in the model as what holds in the theory. -/
theorem eval_iff {n m} (c : Diagram S n m) (x : Fin n → T.V) (y : Fin m → T.V) :
    T.model.eval c (T.cls x) (T.cls y) ↔ T.Holds c x y :=
  T.truth c x y

end Henkin

end DisCoLean.Peirce.Beta
