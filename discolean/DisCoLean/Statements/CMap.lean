import DisCoLean.CMap

/-!
# What is proved of planar double-pushout rewriting

The model of `CMap.sweep`, `CMap.complement`, `CMap.context` and
`Match.substitute` in `discopy/combinatorial.py` and `discopy/monoidal.py`, on the map
of a diagram read with a name for each wire: a box of the map is a `Vertex`,
its box with the names of its input and output wires, and
`Runs τ dom ls vs cod` says that the layers `ls` run from the wires `dom` to
the wires `cod` meeting the vertices `vs` in that order, `τ` typing each wire.
Two diagrams that run between the same wires meeting the same vertices up to
order have the same map up to the order of its boxes.

Where a state goes is `CMap.gap`, which reads the faces of the planar map: it
is any function `place` here, and every theorem holds whatever it answers.
What `place` decides is only completeness, i.e. that the sweep does not fail
on a map some line sweeps, which is not proved. Nor are the homomorphisms
and the hole they cut, `CMap.homomorphisms` and `CMap.hole`: the theorems
take the kept vertices and the wires of the hole as given.

The definitions are restated by `rfl` and each theorem names one broken
implementation it rules out. `Audit.lean` covers this file.
-/

namespace DisCoLean.Statements.CMap
open _root_.DisCoLean.CMap DisCoLean.Monoidal

variable {S : Signature}

/-! ## Definitions -/

/-- `Match.substitute` is `above >> left @ target @ right >> below`. -/
theorem substitute_def (m : Match S) (target : Diagram S) :
    m.substitute target
      = m.above ++ target.inside.map (Runs.whisker m.left m.right) ++ m.below := rfl

/-- `CMap.complement` sweeps the kept vertices with the hole as the last. -/
theorem complement_def (place : List Nat → List Nat → List Nat → Option Nat)
    (dom cod : List Nat) (kept : List (Vertex S)) (hole : Wires) :
    complement place dom kept hole cod
      = sweep place dom (kept.map Vertex.wires ++ [hole]) cod := rfl

/-- `Diagram.decode` puts each box at its offset on the line. -/
theorem decode_def (X : List S.Ob) (b : S.Box) (i : Nat) (rest : List (S.Box × Nat)) :
    decode X ((b, i) :: rest)
      = ⟨X.take i, b, X.drop (i + (S.dom b).length)⟩
        :: decode (X.take i ++ S.cod b ++ X.drop (i + (S.dom b).length)) rest := rfl

/-! ## Theorems -/

/-- `encode_sound`: whatever order a sweep returns, the diagram it decodes to
meets every vertex of the map once and runs from its domain to its codomain,
i.e. it has the map. This is `CMap.encode` followed by `Diagram.decode`, the
`cmap_roundtrip` law, for the maps that the sweep does not reject.
Rules out: a step that takes a box whose inputs are on the line but not side
by side, or a sweep that stops before meeting every vertex. -/
theorem encode_sound {place : List Nat → List Nat → List Nat → Option Nat}
    {τ : Nat → S.Ob} {dom cod : List Nat} {vs : List (Vertex S)}
    {order : List (Nat × Nat)} (typed : ∀ v ∈ vs, Typed τ v)
    (h : sweep place dom (vs.map Vertex.wires) cod = some order) :
    Runs τ dom (decode (dom.map τ) (boxesAt vs order)) (metIn vs order) cod
      ∧ (metIn vs order).Perm vs := by
  obtain ⟨hs, hp⟩ := sweep_spec h
  simp only [List.length_map] at hp
  have inside : ∀ kp ∈ order, kp.1 < vs.length := fun kp hkp =>
    List.mem_range.1 (hp.mem_iff.1 (List.mem_map_of_mem hkp))
  exact ⟨Sweeps.runs (extra := []) typed (by simpa using hs) inside, metIn_perm hp⟩

/-- `match_sound`, the soundness of `CMap.match`: when the vertices of the host
are the kept ones and the image of a pattern, which runs from the wires into
the hole to those out of it, putting the pattern back into the match gives a
diagram with the host's map, i.e. `match.substitute(left)` and the host have
one normal form, the doctest of `CMap.match`.
Rules out: a `context` that takes `left` and `right` from the line before the
boxes above the hole, or that puts the boxes met after the hole above it. -/
theorem match_sound {place : List Nat → List Nat → List Nat → Option Nat}
    {τ : Nat → S.Ob} {dom cod : List Nat} {kept image host : List (Vertex S)}
    {hole : Wires} {order : List (Nat × Nat)} {m : Match S}
    (typed : ∀ v ∈ kept, Typed τ v)
    (h : complement place dom kept hole cod = some order)
    (hm : context τ kept hole dom order = some m)
    (hhost : host.Perm (kept ++ image))
    {left : Diagram S} (hl : Diagram.Runs τ left hole.1 image hole.2) :
    ∃ vs : List (Vertex S), Runs τ dom (m.substitute left) vs cod ∧ vs.Perm host := by
  obtain ⟨vs, hr, hp, _⟩ := substitute_sound typed h hm hl.2
  exact ⟨vs, hr, hp.trans hhost.symm⟩

/-- `rewrite_sound`, the double pushout of `CMap.rewrite`: when the vertices of
the host are the kept ones and the image of the left side, putting the right
side of a rule into the match gives a diagram from the domain of the host to
its codomain, whose layers compose, and whose map is the host's with the
image replaced by the vertices of the right side: adding the image back to
it gives the host and the right side.
Rules out: a substitution that whiskers the right side with the wires beside
the hole swapped, or that drops the boxes below the hole. -/
theorem rewrite_sound {place : List Nat → List Nat → List Nat → Option Nat}
    {τ : Nat → S.Ob} {dom cod : List Nat} {kept : List (Vertex S)}
    {hole : Wires} {order : List (Nat × Nat)} {m : Match S}
    (typed : ∀ v ∈ kept, Typed τ v)
    (h : complement place dom kept hole cod = some order)
    (hm : context τ kept hole dom order = some m)
    {host image : List (Vertex S)} (hhost : host.Perm (kept ++ image))
    {right : Diagram S} {rs : List (Vertex S)} (hr : Diagram.Runs τ right hole.1 rs hole.2) :
    ∃ vs : List (Vertex S), Runs τ dom (m.substitute right) vs cod
      ∧ (vs ++ image).Perm (host ++ rs)
      ∧ Composable (dom.map τ) (m.substitute right)
      ∧ codFrom (dom.map τ) (m.substitute right) = cod.map τ := by
  obtain ⟨vs, hrun, hp, hc⟩ := substitute_sound typed h hm hr.2
  refine ⟨vs, hrun, ?_, hc⟩
  have swap : (kept ++ rs ++ image).Perm (kept ++ image ++ rs) := by
    simpa [List.append_assoc] using List.perm_append_comm.append_left kept
  exact (hp.append_right image).trans (swap.trans (hhost.symm.append_right rs))

/-- `runs_rename`: a run is kept by renaming its wires, as long as their types
are, so that the theorems hold of any naming of the wires, the ports
`CMap.wiring` names them by included.
Rules out: a `Runs` that depends on the numbers wires are named by. -/
theorem runs_rename {τ τ' : Nat → S.Ob} (f : Nat → Nat) (hf : ∀ x, τ' (f x) = τ x)
    {X Y : List Nat} {ls : List (Layer S)} {vs : List (Vertex S)} (h : Runs τ X ls vs Y) :
    Runs τ' (X.map f) ls (vs.map (Vertex.rename f)) (Y.map f) := h.rename f hf

end DisCoLean.Statements.CMap
