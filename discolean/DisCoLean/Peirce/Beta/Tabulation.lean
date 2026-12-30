import DisCoLean.Peirce.Beta.Renamings

/-!
# The graph of a relation

`graph d` is the predicate of the pairs a relation `d` relates, the left side
of `Slides d`. A predicate is in it exactly when, under the predicate, the
second projection is in the first after `d`, `le_graph_iff`.

A relation is recovered from its graph, `tabulation`: it relates a tuple to
another exactly when the pair of them is in the graph, the half that takes a
proof being `le_tabulation`. So the domain of a relation
is its graph with the last wires hidden, `exists_graph_eqv_dom`: a tuple in
the domain is related to some tuple. This is the existential statement a
Henkin theory gives witnesses for, and the witnesses are the hidden wires.

The graph of a cut is the cut of the graph, `graph_neg`; the graph of a
mirror image is the graph with its two sides exchanged, `graph_op`; the graph
of a tensor is the conjunction of two graphs, `graph_tensor`; and a
composition relates two diagrams `k` and `l` exactly when some tuple is related
to `k` by the first relation and to `l` by the mirror image of the second,
`pair_comp_cups_eqv_dom`, as it does when a map stands between them,
`conj_pair_cups_le_comp`.
-/

namespace DisCoLean.Peirce.Beta

open Diagram

variable {S : Signature}

namespace Diagram

/-- The graph of a relation: the predicate of the pairs it relates. -/
def graph {n m} (d : Diagram S n m) : Diagram S (n + m) 0 :=
  (d ⊗ ids .white m) ⨾ cups .white m

end Diagram

/-- The graph of a relation says that the second projection is in the first
after the relation. -/
theorem graph_eqv_pair {n m} (d : Diagram S n m) :
    graph d ≋ pair (fst n m ⨾ d) (snd n m) ⨾ cups .white m :=
  Eqv.comp .white ((tensor_eqv_pair d (ids .white m)).trans
    (Eqv.pair (.refl _) (Eqv.of_equation (.id_right _)))) (.refl _)

/-- A pair of relations in a graph: the second is in the first after the
relation. -/
theorem pair_comp_graph {N n m} (k : Diagram S N n) (l : Diagram S N m) (d : Diagram S n m) :
    pair k l ⨾ graph d ≋ pair (k ⨾ d) l ⨾ cups .white m :=
  (pair_comp_cups k l d).symm

/-- A predicate is in a graph exactly when, under it, the second projection
is in the first after the relation. -/
theorem le_graph_iff {n m} {p : Diagram S (n + m) 0} {d : Diagram S n m} :
    p ≲ graph d ↔ guard p ⨾ snd n m ≲ fst n m ⨾ d :=
  Iff.trans ⟨fun h => h.trans (graph_eqv_pair d).1, fun h => h.trans (graph_eqv_pair d).2⟩
    (le_pair_cups_iff (IsMap.snd n m))

/-! ## Tabulation -/

/-- The cup of no wire is the identity. -/
theorem cups_zero : (cups .white 0 : Diagram S (0 + 0) 0) ≋ ids .white 0 :=
  Eqv.of_equation (.id_left _)

/-- A guard is its own mirror image. -/
theorem guard_op {n} (q : Diagram S n 0) : (guard q).op ≋ guard q := by
  have e : (guard q).op = (ids .white n ⊗ q.op) ⨾ merges .white n := by
    unfold Diagram.guard; simp [Diagram.op, merges]
  have h1 : ((guard q).op).dom ≋ (ids .white n ⊗ q.op) ⨾ cups .white n := by
    rw [e]; exact Eqv.of_equation (.comp_assoc ..)
  have h2 : (q ⊗ ids .white 0) ⨾ cups .white 0 ≋ (ids .white n ⊗ q.op) ⨾ cups .white n :=
    slides_law q
  have h3 : (q ⊗ ids .white 0) ⨾ cups .white 0 ≋ q :=
    (Eqv.comp .white (.refl _) cups_zero).trans <|
      (Eqv.of_equation (.id_right _)).trans (Eqv.of_equation (.tensor_unit_right q))
  have hle : (guard q).op ≲ guard q :=
    le_guard (by simpa using (guard_le_ids q).op) (h1.trans (h2.symm.trans h3)).1
  exact ⟨hle, by simpa using hle.op⟩

/-- The copy of `n` wires is tabulated by the cup: the mirror image of
`merges_eqv_guard`. -/
theorem copies_eqv_guard (n : ℕ) :
    (copies .white n : Diagram S n (n + n)) ≋ (fst n n).op ⨾ guard (cups .white n) := by
  have h : ((copies .white n : Diagram S n (n + n)).op).op
      ≋ (fst n n).op ⨾ (guard (cups .white n)).op := (merges_eqv_guard n).op
  rw [op_op] at h
  exact h.trans (Eqv.comp .white (.refl _) (guard_op _))

/-- A guard after a relation is in the relation after the guard of what the
relation sends to the predicate. -/
theorem comp_guard_le {n m} (x : Diagram S n m) (q : Diagram S m 0) :
    x ⨾ guard q ≲ guard (x ⨾ q) ⨾ x :=
  calc x ⨾ guard q ≲ (x ⨾ copies .white m) ⨾ (ids .white m ⊗ q) := .equation_symm (.comp_assoc ..)
    _ ≲ (copies .white n ⨾ (x ⊗ x)) ⨾ (ids .white m ⊗ q) :=
        .comp_left .white (.inequation (.copying x)) _
    _ ≲ copies .white n ⨾ ((x ⊗ x) ⨾ (ids .white m ⊗ q)) := .equation (.comp_assoc ..)
    _ ≲ copies .white n ⨾ (x ⊗ (x ⨾ q)) := .comp_right .white _
        ((Derives.equation (.interchange ..)).trans
          (.tensor .white (.equation (.id_right x)) (.refl _)))
    _ ≲ guard (x ⨾ q) ⨾ x := (guard_comp (x ⨾ q) x).2

/-- The mirror image of the first projection starts the last wires. -/
theorem fst_op (n m : ℕ) :
    (fst n m : Diagram S (n + m) n).op = ids .white n ⊗ starts .white m := by
  simp [fst, Diagram.op, starts]

/-- A relation then fresh wires is fresh wires then the relation beside
them. -/
theorem comp_fst_op {N n} (s : Diagram S N n) (j : ℕ) :
    s ⨾ (fst n j).op ≋ (fst N j).op ⨾ (s ⊗ ids .white j) := by
  rw [fst_op, fst_op]
  exact (Eqv.comp .white (Eqv.of_equation (.tensor_unit_right s)).symm (.refl _)).trans <|
    (Eqv.of_equation (.interchange s (unit .white) (ids .white n) (starts .white j))).trans <|
      (Eqv.tensor .white
        ((Eqv.of_equation (.id_right s)).trans (Eqv.of_equation (.id_left s)).symm)
        ((Eqv.of_equation (.id_left (starts .white j))).trans
          (Eqv.of_equation (.id_right _)).symm)).trans
        (Eqv.of_equation (.interchange (ids .white N) (starts .white j) s (ids .white j))).symm

/-- One half of tabulation: a relation relates a tuple to another only when
the pair of them is in its graph. -/
theorem le_tabulation {N j} (s : Diagram S N j) :
    s ≲ ((fst N j).op ⨾ guard (graph s)) ⨾ snd N j :=
  calc s ≲ s ⨾ ids .white j := .equation_symm (.id_right s)
    _ ≲ s ⨾ (copies .white j ⨾ snd j j) := .comp_right .white _ (copies_snd j).2
    _ ≲ s ⨾ (((fst j j).op ⨾ guard (cups .white j)) ⨾ snd j j) :=
        .comp_right .white _ (.comp_left .white (copies_eqv_guard j).1 _)
    _ ≲ ((s ⨾ (fst j j).op) ⨾ guard (cups .white j)) ⨾ snd j j :=
        (Derives.equation_symm (.comp_assoc ..)).trans
          (.comp_left .white (.equation_symm (.comp_assoc ..)) _)
    _ ≲ (((fst N j).op ⨾ (s ⊗ ids .white j)) ⨾ guard (cups .white j)) ⨾ snd j j :=
        .comp_left .white (.comp_left .white (comp_fst_op s j).1 _) _
    _ ≲ ((fst N j).op ⨾ ((s ⊗ ids .white j) ⨾ guard (cups .white j))) ⨾ snd j j :=
        .comp_left .white (.equation (.comp_assoc ..)) _
    _ ≲ ((fst N j).op ⨾ (guard (graph s) ⨾ (s ⊗ ids .white j))) ⨾ snd j j :=
        .comp_left .white (.comp_right .white _ (comp_guard_le _ _)) _
    _ ≲ ((fst N j).op ⨾ guard (graph s)) ⨾ ((s ⊗ ids .white j) ⨾ snd j j) :=
        (Derives.comp_left .white (.equation_symm (.comp_assoc ..)) _).trans
          (.equation (.comp_assoc ..))
    _ ≲ ((fst N j).op ⨾ guard (graph s)) ⨾ (snd N j ⨾ ids .white j) :=
        .comp_right .white _ (tensor_snd_le _ _)
    _ ≲ ((fst N j).op ⨾ guard (graph s)) ⨾ snd N j :=
        .comp_right .white _ (.equation (.id_right _))

/-- Tabulation: a relation relates a tuple to another exactly when the pair
of them is in its graph. -/
theorem tabulation {N j} (s : Diagram S N j) :
    ((fst N j).op ⨾ guard (graph s)) ⨾ snd N j ≋ s := by
  refine ⟨?_, le_tabulation s⟩
  calc ((fst N j).op ⨾ guard (graph s)) ⨾ snd N j
      ≲ (fst N j).op ⨾ (guard (graph s) ⨾ snd N j) := .equation (.comp_assoc ..)
    _ ≲ (fst N j).op ⨾ (fst N j ⨾ s) := .comp_right .white _ (le_graph_iff.1 (.refl _))
    _ ≲ ((fst N j).op ⨾ fst N j) ⨾ s := .equation_symm (.comp_assoc ..)
    _ ≲ ids .white N ⨾ s := .comp_left .white (IsMap.fst N j).single_valued s
    _ ≲ s := .equation (.id_left s)

/-- The domain of a relation is its graph with the last wires hidden: a tuple
in the domain is related to some tuple. -/
theorem exists_graph_eqv_dom {N j} (s : Diagram S N j) : (fst N j).op ⨾ graph s ≋ s.dom := by
  constructor
  · refine (IsMap.fst N j).le_comp_iff.1 ?_
    calc graph s ≲ pair (fst N j ⨾ s) (snd N j) ⨾ cups .white j := (graph_eqv_pair s).1
      _ ≲ (conj (fst N j ⨾ s) (snd N j)).dom := (pair_cups_eqv_dom_conj _ _).1
      _ ≲ (fst N j ⨾ s).dom := Derives.dom (conj_le_left _ _)
      _ ≲ fst N j ⨾ s.dom := .equation (.comp_assoc ..)
  · calc s.dom ≲ (((fst N j).op ⨾ guard (graph s)) ⨾ snd N j).dom := Derives.dom (le_tabulation s)
      _ ≲ ((fst N j).op ⨾ guard (graph s)) ⨾ (snd N j ⨾ discards .white j) :=
          .equation (.comp_assoc ..)
      _ ≲ ((fst N j).op ⨾ guard (graph s)) ⨾ discards .white (N + j) :=
          .comp_right .white _ (IsMap.snd N j).comp_discards.1
      _ ≲ (fst N j).op ⨾ (guard (graph s)).dom := .equation (.comp_assoc ..)
      _ ≲ (fst N j).op ⨾ graph s := .comp_right .white _ (dom_guard _).1

/-! ## The graph of a cut, a mirror image, a tensor and a composition -/

/-- The graph of a cut is the cut of the graph. -/
theorem graph_neg {n m} (d : Diagram S n m) : graph d.neg ≋ (graph d).neg :=
  (graph_eqv_pair d.neg).trans <|
    (Eqv.comp .white (Eqv.pair ((IsMap.fst n m).comp_neg d).symm (.refl _)) (.refl _)).trans <|
      (pair_neg_cups (fst n m ⨾ d) (IsMap.snd n m)).trans (graph_eqv_pair d).neg.symm

/-- The graph of a mirror image is the graph with its two sides exchanged. -/
theorem graph_op {n m} (d : Diagram S n m) :
    pair (snd n m) (fst n m) ⨾ graph d.op ≋ graph d := by
  have hc : pair (snd n m ⨾ d.op) (fst n m) ⨾ cups .white n
      ≋ pair (fst n m) (snd n m ⨾ d.op) ⨾ cups .white n :=
    ⟨pair_cups_comm _ _, pair_cups_comm _ _⟩
  exact (pair_comp_graph (snd n m) (fst n m) d.op).trans <| hc.trans <|
    (Eqv.comp .white ((tensor_eqv_pair (ids .white n) d.op).trans
      (Eqv.pair (Eqv.of_equation (.id_right _)) (.refl _))).symm (.refl _)).trans
      (slides_law d).symm

/-- A predicate is in the graph of a tensor exactly when it is in the graph
of each part, on the wires of that part. -/
theorem le_graph_tensor_iff {n m n' m'} (d : Diagram S n m) (e : Diagram S n' m')
    (p : Diagram S (n + n' + (m + m')) 0) :
    p ≲ graph (d ⊗ e)
      ↔ p ≲ pair ((fst (n + n') (m + m') ⨾ fst n n') ⨾ d) (snd (n + n') (m + m') ⨾ fst m m')
            ⨾ cups .white m
        ∧ p ≲ pair ((fst (n + n') (m + m') ⨾ snd n n') ⨾ e) (snd (n + n') (m + m') ⨾ snd m m')
            ⨾ cups .white m' := by
  have hs := IsMap.snd (S := S) (n + n') (m + m')
  have ht := (IsMap.fst (S := S) (n + n') (m + m')).comp_tensor d e
  refine le_graph_iff.trans <| Iff.trans
    ⟨fun h => h.trans ht.1, fun h => h.trans ht.2⟩ <| (guard_comp_le_pair_iff hs).trans ?_
  exact and_congr (le_pair_cups_iff (hs.comp (IsMap.fst m m'))).symm
    (le_pair_cups_iff (hs.comp (IsMap.snd m m'))).symm

/-- The graph of a tensor is the conjunction of the graphs of its two parts,
each on its own wires. -/
theorem graph_tensor {n m n' m'} (d : Diagram S n m) (e : Diagram S n' m') :
    graph (d ⊗ e)
      ≋ conj (pair ((fst (n + n') (m + m') ⨾ fst n n') ⨾ d) (snd (n + n') (m + m') ⨾ fst m m')
            ⨾ cups .white m)
          (pair ((fst (n + n') (m + m') ⨾ snd n n') ⨾ e) (snd (n + n') (m + m') ⨾ snd m m')
            ⨾ cups .white m') :=
  ⟨le_conj ((le_graph_tensor_iff d e _).1 (.refl _)).1 ((le_graph_tensor_iff d e _).1 (.refl _)).2,
    (le_graph_tensor_iff d e _).2 ⟨conj_le_left _ _, conj_le_right _ _⟩⟩

/-- A map between two relations: when it is in the first after `k` and `l` is
in the second after it, `l` is in their composition after `k`. -/
theorem conj_pair_cups_le_comp {N n j m} (k : Diagram S N n) {w : Diagram S N j}
    {l : Diagram S N m} (hw : IsMap w) (hl : IsMap l) (c : Diagram S n j) (c' : Diagram S j m) :
    conj (pair (k ⨾ c) w ⨾ cups .white j) (pair (w ⨾ c') l ⨾ cups .white m)
      ≲ pair (k ⨾ (c ⨾ c')) l ⨾ cups .white m := by
  refine (le_pair_cups_iff hl).2 ?_
  set q := conj (pair (k ⨾ c) w ⨾ cups .white j) (pair (w ⨾ c') l ⨾ cups .white m)
  have h1 : guard q ⨾ w ≲ k ⨾ c := (le_pair_cups_iff hw).1 (conj_le_left _ _)
  have h2 : guard q ⨾ l ≲ w ⨾ c' := (le_pair_cups_iff hl).1 (conj_le_right _ _)
  calc guard q ⨾ l ≲ (guard q ⨾ guard q) ⨾ l := .comp_left .white (guard_idem q).2 l
    _ ≲ guard q ⨾ (guard q ⨾ l) := .equation (.comp_assoc ..)
    _ ≲ guard q ⨾ (w ⨾ c') := .comp_right .white _ h2
    _ ≲ (guard q ⨾ w) ⨾ c' := .equation_symm (.comp_assoc ..)
    _ ≲ (k ⨾ c) ⨾ c' := .comp_left .white h1 _
    _ ≲ k ⨾ (c ⨾ c') := .equation (.comp_assoc ..)

/-- A composition relates `k` to `l` exactly when some tuple is related to
`k` by the first relation and to `l` by the mirror image of the second: the
domain of the conjunction of the two. -/
theorem pair_comp_cups_eqv_dom {N n j m} (k : Diagram S N n) (l : Diagram S N m)
    (c : Diagram S n j) (c' : Diagram S j m) :
    pair (k ⨾ (c ⨾ c')) l ⨾ cups .white m ≋ (conj (k ⨾ c) (l ⨾ c'.op)).dom :=
  (Eqv.comp .white (Eqv.pair (Eqv.of_equation (.comp_assoc ..)).symm (.refl l)) (.refl _)).trans <|
    (pair_comp_cups (k ⨾ c) l c').trans <|
      (Eqv.comp .white (.refl _) (slides_law c')).trans <|
        (pair_comp_cups' (k ⨾ c) l c'.op).symm.trans (pair_cups_eqv_dom_conj _ _)

end DisCoLean.Peirce.Beta
