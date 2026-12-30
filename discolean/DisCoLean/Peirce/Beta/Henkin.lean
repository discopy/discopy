import DisCoLean.Peirce.Beta.Tabulation

/-!
# Henkin theories

A Henkin theory is a complete theory with witnesses, on a type of variables
`T.V` and with no constant added to the signature: `T.mem x p` says that the
predicate `p` of `n` wires holds of the tuple `x` of `n` variables. The
variables are `ℕ` for a theory with an element, and there is none for a
theory that says there is no element, whose model is the empty one: the
paper treats these theories apart, Lemmas 8.14 to 8.17. For each
tuple the predicates that hold are an ultrafilter (`mem_mono`, `mem_conj`,
`mem_neg`); a renaming is a substitution, `mem_ren`; and a tuple of which
`p` holds with its last wires hidden is completed by variables to one of
which `p` holds, `mem_ex`: these are the witnesses, Definition 8.1 of
Bonchi, Di Giorgio, Haydon and Sobociński (arXiv:2505.05306) with variables
in place of constants.

`T.Holds c x y` says that the graph of a relation `c` holds of the tuple `x`
followed by `y`. It reads each constructor of a diagram as a model does:

* `holds_neg`: a cut holds exactly when what is cut does not;
* `holds_op`: a mirror image holds exactly when the diagram does, with the
  tuples exchanged;
* `holds_tensor`: a tensor holds exactly when each part does;
* `holds_comp`: a composition holds exactly when some tuple of variables
  stands between the two;
* `holds_ren`: a renaming holds exactly when the variables it picks are
  equal to those on the other side, for the equality `T.Eq` of the theory.

`T.Eq` is an equivalence, and `Holds` does not tell equal variables apart,
`holds_of_eq`: the model of the theory is on its classes.
-/

namespace DisCoLean.Peirce.Beta

open Diagram

variable {S : Signature}

/-- A Henkin theory: a type of variables and, for each tuple of them, an
ultrafilter of predicates, compatible with renamings and with witnesses. -/
structure Henkin (S : Signature) where
  /-- The variables of the theory. -/
  V : Type
  /-- A predicate holds of a tuple of variables. -/
  mem : {n : ℕ} → (Fin n → V) → Diagram S n 0 → Prop
  mem_mono : ∀ {n : ℕ} {x : Fin n → V} {p q : Diagram S n 0}, mem x p → p ≲ q → mem x q
  mem_conj : ∀ {n : ℕ} {x : Fin n → V} {p q : Diagram S n 0},
    mem x p → mem x q → mem x (Diagram.conj p q)
  mem_ren : ∀ {N n : ℕ} (f : Fin n → Fin N) (x : Fin N → V) (p : Diagram S n 0),
    mem x (Diagram.ren f ⨾ p) ↔ mem (x ∘ f) p
  mem_neg : ∀ {n : ℕ} (x : Fin n → V) (p : Diagram S n 0), mem x p.neg ↔ ¬ mem x p
  mem_ex : ∀ {n j : ℕ} (x : Fin n → V) (p : Diagram S (n + j) 0),
    mem x ((Diagram.fst n j).op ⨾ p) → ∃ z : Fin j → V, mem (Fin.append x z) p

/-! ## Tuples of variables -/

theorem comp_append {α : Type} {N n m : ℕ} (a : Fin N → α) (f : Fin n → Fin N)
    (g : Fin m → Fin N) : a ∘ Fin.append f g = Fin.append (a ∘ f) (a ∘ g) := by
  funext i
  refine Fin.addCases (fun i => ?_) (fun i => ?_) i <;> simp

theorem append_comp_castAdd {α : Type} {n m : ℕ} (x : Fin n → α) (y : Fin m → α) :
    Fin.append x y ∘ Fin.castAdd m = x := funext (Fin.append_left x y)

theorem append_comp_natAdd {α : Type} {n m : ℕ} (x : Fin n → α) (y : Fin m → α) :
    Fin.append x y ∘ Fin.natAdd n = y := funext (Fin.append_right x y)

/-- Equal relations have equal graphs. -/
theorem graph_congr {n m} {c c' : Diagram S n m} (h : c ≋ c') : c.graph ≋ c'.graph :=
  Eqv.comp .white (Eqv.tensor .white h (.refl _)) (.refl _)

namespace Henkin

variable (T : Henkin S)

/-! ## The ultrafilter of a tuple -/

theorem mem_congr {n} {x : Fin n → T.V} {p q : Diagram S n 0} (h : p ≋ q) :
    T.mem x p ↔ T.mem x q :=
  ⟨fun hp => T.mem_mono hp h.1, fun hq => T.mem_mono hq h.2⟩

/-- The true predicate holds of every tuple. -/
theorem mem_true {n} (x : Fin n → T.V) : T.mem x (discards .white n) := by
  by_contra h
  exact h (T.mem_mono ((T.mem_neg x _).2 h) (false_le _))

/-- The false predicate holds of no tuple: the theory is consistent. -/
theorem not_mem_false {n} (x : Fin n → T.V) : ¬ T.mem x (discards .white n).neg :=
  fun h => (T.mem_neg x _).1 h (T.mem_true x)

theorem mem_conj_iff {n} {x : Fin n → T.V} {p q : Diagram S n 0} :
    T.mem x (Diagram.conj p q) ↔ T.mem x p ∧ T.mem x q :=
  ⟨fun h => ⟨T.mem_mono h (conj_le_left p q), T.mem_mono h (conj_le_right p q)⟩,
    fun h => T.mem_conj h.1 h.2⟩

/-! ## What holds -/

/-- A relation holds of two tuples of variables: its graph holds of the one
followed by the other. -/
def Holds {n m} (c : Diagram S n m) (x : Fin n → T.V) (y : Fin m → T.V) : Prop :=
  T.mem (Fin.append x y) c.graph

theorem holds_congr {n m} {c c' : Diagram S n m} (h : c ≋ c') {x : Fin n → T.V}
    {y : Fin m → T.V} : T.Holds c x y ↔ T.Holds c' x y :=
  T.mem_congr (graph_congr h)

/-- In a context, a renaming is in a relation after another exactly when the
relation holds of the variables the two pick. -/
theorem mem_pair_cups {N n m} {a : Fin N → T.V} {k : Diagram S N n} {l : Diagram S N m}
    {f : Fin n → Fin N} {g : Fin m → Fin N} (hk : k ≋ ren f) (hl : l ≋ ren g)
    (c : Diagram S n m) {x : Fin n → T.V} {y : Fin m → T.V} (hx : a ∘ f = x) (hy : a ∘ g = y) :
    T.mem a (pair (k ⨾ c) l ⨾ cups .white m) ↔ T.Holds c x y := by
  have h : pair (k ⨾ c) l ⨾ cups .white m ≋ ren (Fin.append f g) ⨾ c.graph :=
    (pair_comp_graph k l c).symm.trans
      (Eqv.comp .white ((Eqv.pair hk hl).trans (pair_ren f g)) (.refl _))
  unfold Holds
  rw [T.mem_congr h, T.mem_ren, comp_append, hx, hy]

/-- A cut holds exactly when what is cut does not. -/
theorem holds_neg {n m} (c : Diagram S n m) (x : Fin n → T.V) (y : Fin m → T.V) :
    T.Holds c.neg x y ↔ ¬ T.Holds c x y :=
  (T.mem_congr (graph_neg c)).trans (T.mem_neg _ _)

/-- A mirror image holds exactly when the diagram does, with the tuples
exchanged. -/
theorem holds_op {n m} (c : Diagram S n m) (x : Fin n → T.V) (y : Fin m → T.V) :
    T.Holds c.op y x ↔ T.Holds c x y := by
  have h : c.graph ≋ ren (Fin.append (Fin.natAdd n) (Fin.castAdd m)) ⨾ c.op.graph :=
    (graph_op c).symm.trans (Eqv.comp .white
      ((Eqv.pair (snd_eqv_ren n m) (fst_eqv_ren n m)).trans (pair_ren _ _)) (.refl _))
  unfold Holds
  rw [T.mem_congr h, T.mem_ren, comp_append, append_comp_natAdd, append_comp_castAdd]

/-- A tensor holds exactly when each of its two parts does, of its own
variables. -/
theorem holds_tensor {n m n' m'} (d : Diagram S n m) (e : Diagram S n' m')
    (x : Fin (n + n') → T.V) (y : Fin (m + m') → T.V) :
    T.Holds (d ⊗ e) x y ↔ T.Holds d (x ∘ Fin.castAdd n') (y ∘ Fin.castAdd m')
      ∧ T.Holds e (x ∘ Fin.natAdd n) (y ∘ Fin.natAdd m) := by
  have hf := fst_eqv_ren (S := S) (n + n') (m + m')
  have hs := snd_eqv_ren (S := S) (n + n') (m + m')
  have h1 := T.mem_pair_cups (a := Fin.append x y)
    ((Eqv.comp .white hf (fst_eqv_ren n n')).trans (ren_comp _ _))
    ((Eqv.comp .white hs (fst_eqv_ren m m')).trans (ren_comp _ _)) d
    (x := x ∘ Fin.castAdd n') (y := y ∘ Fin.castAdd m') (by funext i; simp) (by funext i; simp)
  have h2 := T.mem_pair_cups (a := Fin.append x y)
    ((Eqv.comp .white hf (snd_eqv_ren n n')).trans (ren_comp _ _))
    ((Eqv.comp .white hs (snd_eqv_ren m m')).trans (ren_comp _ _)) e
    (x := x ∘ Fin.natAdd n) (y := y ∘ Fin.natAdd m) (by funext i; simp) (by funext i; simp)
  exact (T.mem_congr (graph_tensor d e)).trans <| T.mem_conj_iff.trans (and_congr h1 h2)

/-- A composition holds exactly when some tuple of variables stands between
its two parts: the witnesses of the theory. -/
theorem holds_comp {n j m} (c : Diagram S n j) (c' : Diagram S j m) (x : Fin n → T.V)
    (y : Fin m → T.V) :
    T.Holds (c ⨾ c') x y ↔ ∃ z : Fin j → T.V, T.Holds c x z ∧ T.Holds c' z y := by
  constructor
  · intro h
    set s : Diagram S (n + m) j := Diagram.conj (fst n m ⨾ c) (snd n m ⨾ c'.op)
    have he : (c ⨾ c').graph ≋ (fst (n + m) j).op ⨾ s.graph :=
      (graph_eqv_pair _).trans <|
        (pair_comp_cups_eqv_dom _ _ c c').trans (exists_graph_eqv_dom s).symm
    obtain ⟨z, hz⟩ := T.mem_ex _ _ ((T.mem_congr he).1 h)
    have hg := T.mem_mono hz (graph_eqv_pair s).1
    have hf := fst_eqv_ren (S := S) (n + m) j
    have hs := snd_eqv_ren (S := S) (n + m) j
    refine ⟨z, ?_, (T.holds_op c' z y).1 ?_⟩
    · refine (T.mem_pair_cups ((Eqv.comp .white hf (fst_eqv_ren n m)).trans (ren_comp _ _))
        hs c (by funext i; simp) (by funext i; simp)).1 (T.mem_mono hg ?_)
      exact .comp_left .white (Derives.pair ((Derives.comp_right .white _
        (conj_le_left _ _)).trans (.equation_symm (.comp_assoc ..))) (.refl _)) _
    · refine (T.mem_pair_cups ((Eqv.comp .white hf (snd_eqv_ren n m)).trans (ren_comp _ _))
        hs c'.op (by funext i; simp) (by funext i; simp)).1 (T.mem_mono hg ?_)
      exact .comp_left .white (Derives.pair ((Derives.comp_right .white _
        (conj_le_right _ _)).trans (.equation_symm (.comp_assoc ..))) (.refl _)) _
  · rintro ⟨z, h1, h2⟩
    have hx : Fin.append (Fin.append x z) y ∘ (Fin.castAdd m ∘ Fin.castAdd j) = x := by
      funext i; simp
    have hz : Fin.append (Fin.append x z) y ∘ (Fin.castAdd m ∘ Fin.natAdd n) = z := by
      funext i; simp
    have hy : Fin.append (Fin.append x z) y ∘ Fin.natAdd (n + j) = y := by
      funext i; simp
    have m1 := (T.mem_pair_cups (.refl (ren _)) (.refl (ren _)) c hx hz).2 h1
    have m2 := (T.mem_pair_cups (.refl (ren _)) (.refl (ren _)) c' hz hy).2 h2
    exact (T.mem_pair_cups (.refl (ren _)) (.refl (ren _)) (c ⨾ c') hx hy).1
      (T.mem_mono (T.mem_conj m1 m2)
        (conj_pair_cups_le_comp _ (IsMap.ren _) (IsMap.ren _) c c'))

/-! ## Equality of variables -/

/-- Two variables are equal in the theory. -/
def Eq (i j : T.V) : Prop := T.Holds (wire .white) (fun _ => i) (fun _ => j)

/-- The identity holds of two tuples exactly when they are equal, wire by
wire. -/
theorem holds_ids : ∀ {m : ℕ} (x y : Fin m → T.V),
    T.Holds (ids .white m) x y ↔ ∀ i, T.Eq (x i) (y i)
  | 0, x, y => by
    have hm : IsMap ((ids .white 0 : Diagram S 0 0).graph) :=
      ((IsMap.ids 0).tensor (IsMap.ids 0)).comp ((IsMap.ids 0).of_eqv cups_zero.symm)
    exact ⟨fun _ i => i.elim0, fun _ => (T.mem_congr hm.eqv_discards).2 (T.mem_true _)⟩
  | m + 1, x, y => by
    have h := T.holds_tensor (ids .white m) (wire .white) x y
    have e1 : x ∘ Fin.natAdd m = fun _ : Fin 1 => x (Fin.last m) :=
      funext fun i => by rw [Subsingleton.elim i 0]; rfl
    have e2 : y ∘ Fin.natAdd m = fun _ : Fin 1 => y (Fin.last m) :=
      funext fun i => by rw [Subsingleton.elim i 0]; rfl
    rw [e1, e2, holds_ids] at h
    exact h.trans (Fin.forall_fin_succ' (P := fun i => T.Eq (x i) (y i))).symm

/-- A renaming holds exactly when the variables it picks are equal to those
on the other side. -/
theorem holds_ren {n m} (g : Fin m → Fin n) (x : Fin n → T.V) (y : Fin m → T.V) :
    T.Holds (ren g) x y ↔ ∀ i, T.Eq (x (g i)) (y i) := by
  have h : (ren g : Diagram S n m).graph
      ≋ pair ((fst n m ⨾ ren g) ⨾ ids .white m) (snd n m) ⨾ cups .white m :=
    (graph_eqv_pair _).trans (Eqv.comp .white
      (Eqv.pair (Eqv.of_equation (.id_right _)).symm (.refl _)) (.refl _))
  have hb := T.mem_pair_cups (a := Fin.append x y)
    ((Eqv.comp .white (fst_eqv_ren n m) (.refl (ren g))).trans (ren_comp _ _))
    (snd_eqv_ren n m) (ids .white m) (x := x ∘ g) (y := y) (by funext i; simp)
    (by funext i; simp)
  exact (T.mem_congr h).trans <| hb.trans (T.holds_ids _ _)

/-- The identity holds of a tuple and itself. -/
theorem holds_ids_self {n} (x : Fin n → T.V) : T.Holds (ids .white n) x x := by
  have h : discards .white n ≲ ren (Fin.append id id) ⨾ (ids .white n : Diagram S n n).graph :=
    calc discards .white n
        ≲ pair (ids .white n ⨾ ids .white n) (ids .white n) ⨾ cups .white n :=
          le_pair_cups (IsMap.ids n) (.comp_left .white (guard_le_ids _) _)
      _ ≲ pair (ids .white n) (ids .white n) ⨾ (ids .white n).graph := (pair_comp_graph _ _ _).2
      _ ≲ ren (Fin.append id id) ⨾ (ids .white n).graph :=
          .comp_left .white ((Eqv.pair (ren_id n).symm (ren_id n).symm).trans (pair_ren id id)).1 _
  have h' := (T.mem_ren (Fin.append id id) x _).1 (T.mem_mono (T.mem_true x) h)
  rw [comp_append, Function.comp_id] at h'
  exact h'

theorem eq_refl (i : T.V) : T.Eq i i :=
  (T.holds_ids (fun _ : Fin 1 => i) (fun _ => i)).1 (T.holds_ids_self _) 0

theorem eq_symm {i j : T.V} (h : T.Eq i j) : T.Eq j i :=
  (T.holds_op (wire .white) (fun _ => i) (fun _ => j)).2 h

theorem eq_trans {i j k : T.V} (h : T.Eq i j) (h' : T.Eq j k) : T.Eq i k :=
  (T.holds_congr ((Eqv.comp .white ids_one.symm (.refl _)).trans
    (Eqv.of_equation (.id_left _)))).1 ((T.holds_comp _ _ _ _).2 ⟨_, h, h'⟩)

/-- What holds does not tell equal variables apart. -/
theorem holds_of_eq {n m} {c : Diagram S n m} {x x' : Fin n → T.V} {y y' : Fin m → T.V}
    (hx : ∀ i, T.Eq (x i) (x' i)) (hy : ∀ i, T.Eq (y' i) (y i)) (h : T.Holds c x' y') :
    T.Holds c x y :=
  (T.holds_congr ((Eqv.of_equation (.id_right _)).trans (Eqv.of_equation (.id_left c)))).1
    ((T.holds_comp _ _ _ _).2 ⟨y', (T.holds_comp _ _ _ _).2 ⟨x', (T.holds_ids _ _).2 hx, h⟩,
      (T.holds_ids _ _).2 hy⟩)

end Henkin

end DisCoLean.Peirce.Beta
