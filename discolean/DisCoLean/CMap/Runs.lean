import DisCoLean.Monoidal.Diagram

/-!
# The map of a diagram, as the named wires its layers meet

The map of `discopy.combinatorial.Map.from_diagram`, for a diagram whose every wire
goes down, read with a name for each wire rather than a port: a box of the
map is a `Vertex`, a box with the names of its input and output wires, and
`Runs τ cut ls vs cod` says that the layers `ls`, run on a line of wires
named `cut`, meet the vertices `vs` in that order and leave the line `cod`,
`τ` typing each name. A layer meets the wires that its box sits on, between
those of its `left` and its `right`.

Two diagrams that run from one line to another meeting the same vertices up
to their order have one map, up to the order of its boxes: when the names of
the domain and of the box outputs are distinct, this is the equality of maps
`cmap_roundtrip` states, as a hypergraph. A name is only a name: `Runs` is
kept by any renaming that keeps the types (`Runs.rename`).
-/

namespace DisCoLean.CMap
open DisCoLean.Monoidal

variable {S : Signature}

/-- A box of a map, with the names of the wires into it and out of it. -/
structure Vertex (S : Signature) where
  box : S.Box
  ins : List Nat
  outs : List Nat

namespace Vertex

/-- Rename the wires of a vertex. -/
def rename (f : Nat → Nat) (v : Vertex S) : Vertex S := ⟨v.box, v.ins.map f, v.outs.map f⟩

/-- Rename the wires into a vertex, as the consumer of a wire cut in two
sees it. -/
def renameIns (f : Nat → Nat) (v : Vertex S) : Vertex S := ⟨v.box, v.ins.map f, v.outs⟩

/-- The wires into and out of a vertex, what `CMap.sweep` sees of a box. -/
def wires (v : Vertex S) : List Nat × List Nat := (v.ins, v.outs)

/-- The names of a vertex. -/
def names (v : Vertex S) : List Nat := v.ins ++ v.outs

theorem rename_comp (f g : Nat → Nat) (v : Vertex S) :
    (v.rename f).rename g = v.rename (g ∘ f) := by
  simp [rename, List.map_map]

theorem rename_eq_self {f : Nat → Nat} {v : Vertex S} (h : ∀ x ∈ v.names, f x = x) :
    v.rename f = v := by
  cases v with
  | mk box ins outs =>
    simp only [names, List.mem_append] at h
    simp only [rename, Vertex.mk.injEq, true_and]
    exact ⟨(List.map_congr_left (g := id) fun x hx => h x (.inl hx)).trans (List.map_id _),
      (List.map_congr_left (g := id) fun x hx => h x (.inr hx)).trans (List.map_id _)⟩

end Vertex

/-- The layers `ls`, run on a line of wires named `cut`, meet the vertices `vs`
and leave the line `cod`, each name typed by `τ`. -/
inductive Runs (τ : Nat → S.Ob) : List Nat → List (Layer S) → List (Vertex S) → List Nat → Prop
  | nil (cut : List Nat) : Runs τ cut [] [] cut
  | cons {L ins R outs : List Nat} {l : Layer S} {ls : List (Layer S)}
      {vs : List (Vertex S)} {cod : List Nat} :
      l.left = L.map τ → l.right = R.map τ →
      S.dom l.box = ins.map τ → S.cod l.box = outs.map τ →
      Runs τ (L ++ outs ++ R) ls vs cod →
      Runs τ (L ++ ins ++ R) (l :: ls) (⟨l.box, ins, outs⟩ :: vs) cod

namespace Runs

variable {τ : Nat → S.Ob}

/-- Running two lists of layers one after the other. -/
theorem append {X Y Z : List Nat} {ls ms : List (Layer S)} {vs ws : List (Vertex S)}
    (h : Runs τ X ls vs Y) (h' : Runs τ Y ms ws Z) : Runs τ X (ls ++ ms) (vs ++ ws) Z := by
  induction h with
  | nil => exact h'
  | cons hl hr hd hc _ ih => exact .cons hl hr hd hc (ih h')

/-- Renaming the wires keeps a run, as long as it keeps their types. -/
theorem rename {τ' : Nat → S.Ob} (f : Nat → Nat) (hf : ∀ x, τ' (f x) = τ x)
    {X Y : List Nat} {ls : List (Layer S)} {vs : List (Vertex S)}
    (h : Runs τ X ls vs Y) :
    Runs τ' (X.map f) ls (vs.map (Vertex.rename f)) (Y.map f) := by
  have hm : ∀ L : List Nat, (L.map f).map τ' = L.map τ := fun L => by
    simp [List.map_map, Function.comp_def, hf]
  induction h with
  | nil => exact .nil _
  | cons hl hr hd hc _ ih =>
    simp only [List.map_append, List.map_cons]
    exact .cons (hl.trans (hm _).symm) (hr.trans (hm _).symm) (hd.trans (hm _).symm)
      (hc.trans (hm _).symm) (by simpa using ih)

/-- Adding the wires `L` on the left and `R` on the right of every layer. -/
def whisker (A B : List S.Ob) (l : Layer S) : Layer S := (l.whiskerLeft A).whiskerRight B

/-- Whiskering keeps a run, with the wires `L` and `R` on either side. -/
theorem whiskered (L R : List Nat) {X Y : List Nat} {ls : List (Layer S)}
    {vs : List (Vertex S)} (h : Runs τ X ls vs Y) :
    Runs τ (L ++ X ++ R) (ls.map (whisker (L.map τ) (R.map τ))) vs (L ++ Y ++ R) := by
  induction h with
  | nil => exact .nil _
  | @cons L' ins R' outs l ls vs cod hl hr hd hc _ ih =>
    have := Runs.cons (L := L ++ L') (R := R' ++ R) (l := whisker (L.map τ) (R.map τ) l)
      (by simp [whisker, Layer.whiskerLeft, Layer.whiskerRight, hl])
      (by simp [whisker, Layer.whiskerLeft, Layer.whiskerRight, hr]) hd hc
      (by simpa using ih)
    have hb : (whisker (L.map τ) (R.map τ) l).box = l.box := rfl
    rw [hb] at this
    simpa using this

/-- A run is composable: its layers compose from the types of the line it
starts on, and end on those of the line it leaves. -/
theorem composable {X Y : List Nat} {ls : List (Layer S)} {vs : List (Vertex S)}
    (h : Runs τ X ls vs Y) :
    Composable (X.map τ) ls ∧ codFrom (X.map τ) ls = Y.map τ := by
  induction h with
  | nil => exact ⟨trivial, rfl⟩
  | @cons L ins R outs l _ _ _ hl hr hd hc _ ih =>
    have e : l.cod = (L ++ outs ++ R).map τ := by simp [Layer.cod, hl, hr, hc]
    exact ⟨⟨by simp [Layer.dom, hl, hr, hd], e ▸ ih.1⟩, by simp only [codFrom]; rw [e]; exact ih.2⟩

/-- Each wire a run leaves was on the line it started on or comes out of a
vertex it met. -/
theorem produced {X Y : List Nat} {ls : List (Layer S)} {vs : List (Vertex S)}
    (h : Runs τ X ls vs Y) : ∀ y ∈ Y, y ∈ X ∨ ∃ v ∈ vs, y ∈ v.outs := by
  induction h with
  | nil => exact fun y hy => .inl hy
  | cons _ _ _ _ _ ih =>
    intro y hy
    rcases ih y hy with h | ⟨v, hv, hy⟩
    · simp only [List.mem_append] at h
      rcases h with (h | h) | h
      · exact .inl (by simp [h])
      · exact .inr ⟨_, List.mem_cons_self, h⟩
      · exact .inl (by simp [h])
    · exact .inr ⟨v, List.mem_cons_of_mem _ hv, hy⟩

end Runs

/-- A diagram with its domain typed and its layers run from `dom` to `cod`
meeting `vs`: the diagram has the map `(dom, vs, cod)`. -/
def Diagram.Runs (τ : Nat → S.Ob) (d : Diagram S) (dom : List Nat) (vs : List (Vertex S))
    (cod : List Nat) : Prop :=
  d.dom = dom.map τ ∧ CMap.Runs τ dom d.inside vs cod

end DisCoLean.CMap
