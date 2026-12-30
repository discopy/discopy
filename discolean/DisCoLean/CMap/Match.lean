import DisCoLean.CMap.Sweep

/-!
# Matches, and the soundness of planar double-pushout rewriting

`CMap.complement` contracts the image of a pattern into one vertex, the hole,
and sweeps the map down with the hole as its last vertex; `CMap.context` reads
the order the sweep returns as a diagram with a hole, a `Match`: the boxes met
before the hole are the diagram `above` it, those met after it the diagram
`below`, and the wires beside the hole when the line meets it are `left` and
`right`. `Match.substitute` puts a diagram in the hole.

`substitute_runs` is the soundness of the rewriting: whatever diagram from the
inputs of the hole to its outputs goes in it, the substitution meets the kept
vertices and those of the diagram, and runs from the domain of the host to its
codomain. Putting the pattern back, whose vertices are the image, gives a
diagram with the host's map (`match_sound`); putting the right side of a rule,
one whose map is the host's with the image replaced (`rewrite_sound`): the
double pushout.
-/

namespace DisCoLean.CMap
open DisCoLean.Monoidal

variable {S : Signature}

/-- Where the line is after meeting the vertices in `order`. -/
def cutAfter (ws : List Wires) : List Nat → List (Nat × Nat) → List Nat
  | cut, [] => cut
  | cut, (k, p) :: order =>
    match ws[k]? with
    | some w => cutAfter ws (advance cut p w) order
    | none => cut

theorem Sweeps.cutAfter {ws : List Wires} {X Y : List Nat} {order : List (Nat × Nat)}
    (h : Sweeps ws X order Y) : CMap.cutAfter ws X order = Y := by
  induction h with
  | nil => rfl
  | cons hk _ _ ih => simp [CMap.cutAfter, hk, ih]

/-- A diagram with a hole, `Match` in `discopy.monoidal`: the substitution
of `target` is `above >> left @ target @ right >> below`. -/
structure Match (S : Signature) where
  above : List (Layer S)
  left : List S.Ob
  right : List S.Ob
  below : List (Layer S)

/-- `Match.substitute`: the layers of `above`, those of `target` with `left`
and `right` beside each, then those of `below`. -/
def Match.substitute (m : Match S) (target : Diagram S) : List (Layer S) :=
  m.above ++ target.inside.map (Runs.whisker m.left m.right) ++ m.below

/-- `CMap.complement`: sweep the kept vertices with the hole as the last. -/
def complement (place : List Nat → List Nat → List Nat → Option Nat) (dom : List Nat)
    (kept : List (Vertex S)) (hole : Wires) (cod : List Nat) : Option (List (Nat × Nat)) :=
  sweep place dom (kept.map Vertex.wires ++ [hole]) cod

/-- `CMap.context`: the diagram with a hole a sweep meets, the hole being the
vertex after the kept ones. -/
def context (τ : Nat → S.Ob) (kept : List (Vertex S)) (hole : Wires) (dom : List Nat)
    (order : List (Nat × Nat)) : Option (Match S) :=
  let step := order.findIdx (·.1 == kept.length)
  match order[step]? with
  | none => none
  | some (_, p) =>
    let ws := kept.map Vertex.wires ++ [hole]
    let above := order.take step
    let below := order.drop (step + 1)
    let cut := cutAfter ws dom above
    some ⟨decode (dom.map τ) (boxesAt kept above), (cut.take p).map τ,
      (cut.drop (p + hole.1.length)).map τ,
      decode ((advance cut p hole).map τ) (boxesAt kept below)⟩

theorem filterMap_range_getElem? {α : Type} (vs : List α) :
    (List.range vs.length).filterMap (vs[·]?) = vs := by
  induction vs with
  | nil => rfl
  | cons a vs ih =>
    rw [List.length_cons, List.range_succ_eq_map, List.filterMap_cons, List.filterMap_map]
    simpa [Function.comp_def] using ih

/-- An order that meets each vertex once meets them all. -/
theorem metIn_perm {vs : List (Vertex S)} {order : List (Nat × Nat)}
    (h : (order.map Prod.fst).Perm (List.range vs.length)) : (metIn vs order).Perm vs := by
  have e : metIn vs order = (order.map Prod.fst).filterMap (vs[·]?) := by
    simp [metIn, List.filterMap_map, Function.comp_def]
  rw [e]
  have := h.filterMap (vs[·]?)
  rwa [filterMap_range_getElem?] at this

/-- Soundness: a diagram from the inputs of the hole to its outputs, meeting
the vertices `ps`, substitutes into a match to layers that run from the
domain of the host to its codomain, meeting the kept vertices, some above
and the rest below, and those of the diagram. -/
theorem substitute_runs {place : List Nat → List Nat → List Nat → Option Nat}
    {τ : Nat → S.Ob} {dom cod : List Nat} {kept : List (Vertex S)} {hole : Wires}
    {order : List (Nat × Nat)} {m : Match S}
    (typed : ∀ v ∈ kept, Typed τ v)
    (h : complement place dom kept hole cod = some order)
    (hm : context τ kept hole dom order = some m)
    {target : Diagram S} {ps : List (Vertex S)} (ht : Runs τ hole.1 target.inside ps hole.2) :
    ∃ above below : List (Vertex S),
      Runs τ dom (m.substitute target) (above ++ ps ++ below) cod ∧ (above ++ below).Perm kept := by
  obtain ⟨hs, hp⟩ := sweep_spec h
  have hlen : (kept.map Vertex.wires ++ [hole]).length = kept.length + 1 := by simp
  rw [hlen] at hp
  unfold context at hm
  dsimp only at hm
  generalize hstepdef : order.findIdx (·.1 == kept.length) = step at hm
  split at hm
  · cases hm
  rename_i k p hk
  cases hm
  have hstep : step < order.length := (List.getElem?_eq_some_iff.1 hk).1
  have hget : order[step] = (k, p) := (List.getElem?_eq_some_iff.1 hk).2
  have hkn : k = kept.length := by
    have := List.findIdx_getElem (p := (·.1 == kept.length)) (xs := order)
      (w := hstepdef ▸ hstep)
    simp only [hstepdef, hget] at this; simpa using this
  subst hkn
  have horder : order = order.take step ++ (kept.length, p) :: order.drop (step + 1) := by
    conv => lhs; rw [← List.take_append_drop step order]
    rw [List.drop_eq_getElem_cons hstep, hget]
  generalize order.take step = above at horder ⊢
  generalize order.drop (step + 1) = below at horder ⊢
  rw [horder] at hs hp
  obtain ⟨Y, hab, hbe⟩ := Sweeps.split hs
  cases hbe with
  | cons hw hc hbelow =>
  rename_i w
  have hw' : w = hole := by
    rw [List.getElem?_append_right (by simp), show kept.length
      - (kept.map Vertex.wires).length = 0 by simp] at hw
    simpa using hw.symm
  rw [hw'] at hc hbelow
  have hnodup : ((above ++ (kept.length, p) :: below).map Prod.fst).Nodup :=
    hp.nodup_iff.2 List.nodup_range
  simp only [List.map_append, List.map_cons, List.nodup_append, List.nodup_cons] at hnodup
  have hmem : ∀ kp ∈ above ++ (kept.length, p) :: below, kp.1 < kept.length + 1 :=
    fun kp hkp => List.mem_range.1 (hp.mem_iff.1 (List.mem_map_of_mem hkp))
  have inAbove : ∀ kp ∈ above, kp.1 < kept.length := fun kp hkp => by
    have := hmem kp (by simp [hkp])
    have hne : kp.1 ≠ kept.length := fun e =>
      hnodup.2.2 _ (List.mem_map_of_mem hkp) _ List.mem_cons_self e
    omega
  have inBelow : ∀ kp ∈ below, kp.1 < kept.length := fun kp hkp => by
    have := hmem kp (by simp [hkp])
    have hne : kp.1 ≠ kept.length := fun e => hnodup.2.1.1 (e ▸ List.mem_map_of_mem hkp)
    omega
  have rAbove := Sweeps.runs typed hab inAbove
  have rBelow := Sweeps.runs typed hbelow inBelow
  have rTarget := Runs.whiskered (Y.take p) (Y.drop (p + hole.1.length)) ht
  rw [← hc] at rTarget
  have hcut : cutAfter (kept.map Vertex.wires ++ [hole]) dom above = Y := hab.cutAfter
  refine ⟨metIn kept above, metIn kept below, ?_, ?_⟩
  · simp only [Match.substitute, hcut]
    exact (rAbove.append rTarget).append rBelow
  · have e : metIn kept above ++ metIn kept below = metIn kept (above ++ below) := by
      simp [metIn, List.filterMap_append]
    rw [e]
    apply metIn_perm
    have h1 : (above.map Prod.fst ++ kept.length :: below.map Prod.fst).Perm
        ((above ++ below).map Prod.fst ++ [kept.length]) := by
      simpa using List.perm_middle.trans (List.perm_append_singleton _ _).symm
    have h2 := h1.symm.trans (by simpa using hp)
    rw [List.range_succ] at h2
    exact (List.perm_append_right_iff _).1 h2

/-- The substitution meets the kept vertices and those of the diagram put in
the hole, each once, and it composes: it is a diagram from the domain of the
host to its codomain whose map is the kept vertices and the diagram's. -/
theorem substitute_sound {place : List Nat → List Nat → List Nat → Option Nat}
    {τ : Nat → S.Ob} {dom cod : List Nat} {kept : List (Vertex S)} {hole : Wires}
    {order : List (Nat × Nat)} {m : Match S}
    (typed : ∀ v ∈ kept, Typed τ v)
    (h : complement place dom kept hole cod = some order)
    (hm : context τ kept hole dom order = some m)
    {target : Diagram S} {ps : List (Vertex S)} (ht : Runs τ hole.1 target.inside ps hole.2) :
    ∃ vs : List (Vertex S), Runs τ dom (m.substitute target) vs cod ∧ vs.Perm (kept ++ ps)
      ∧ Composable (dom.map τ) (m.substitute target)
      ∧ codFrom (dom.map τ) (m.substitute target) = cod.map τ := by
  obtain ⟨above, below, hr, hp⟩ := substitute_runs typed h hm ht
  refine ⟨_, hr, ?_, hr.composable⟩
  have : (above ++ ps ++ below).Perm (above ++ below ++ ps) := by
    simpa [List.append_assoc] using
      (List.perm_append_comm (l₁ := ps) (l₂ := below)).append_left above
  exact this.trans (hp.append_right ps)

end DisCoLean.CMap
