import DisCoLean.CMap.Runs

/-!
# The sweep of a map, and what it decodes to

`CMap.sweep` meets the vertices of a map one at a time with a line going
down: a vertex with inputs goes as soon as they are side by side on the
line, a scalar on the right, and a state wherever `CMap.gap` says, which reads
the faces of the planar map to keep every face turning by a full turn. Here
`gap` is any function `place`: the sweep is sound whatever it answers, and only
its completeness, that it never gets stuck on a map some line sweeps, rests
on the planarity of the faces, which is not modelled.

Soundness is `sweep_spec`: the order a sweep returns meets each vertex once
and runs from the domain to the codomain, so that `decode`, the model of
`Diagram.decode`, gives layers that meet the vertices in that order
(`Sweeps.runs`).
-/

namespace DisCoLean.CMap
open DisCoLean.Monoidal

variable {S : Signature}

/-- The wires into and out of each vertex, the `vertices` of `CMap.sweep`. -/
abbrev Wires := List Nat × List Nat

/-- Put the outputs of a vertex where its inputs were, `offset` wires from the
left of the line. -/
def advance (cut : List Nat) (offset : Nat) (w : Wires) : List Nat :=
  cut.take offset ++ w.2 ++ cut.drop (offset + w.1.length)

/-- `CMap.step`: the first of `todo` with its inputs side by side on the line,
a scalar on the right, or a state where `place` puts it. -/
def step (place : List Nat → List Nat → List Nat → Option Nat) (ws : List Wires)
    (cut rem : List Nat) : List Nat → Option (Nat × Nat)
  | [] => none
  | k :: todo =>
    match ws[k]? with
    | some (i :: ins, _) =>
      let p := cut.idxOf i
      if (cut.drop p).take (ins.length + 1) = i :: ins then some (k, p)
      else step place ws cut rem todo
    | some ([], []) => some (k, cut.length)
    | some ([], outs) =>
      match place rem cut outs with
      | some q => some (k, q)
      | none => step place ws cut rem todo
    | none => step place ws cut rem todo

/-- The loop of `CMap.sweep` on the vertices `rem` left, with `fuel` steps. -/
def sweepFrom (place : List Nat → List Nat → List Nat → Option Nat) (ws : List Wires) :
    Nat → List Nat → List Nat → Option (List (Nat × Nat) × List Nat)
  | _, cut, [] => some ([], cut)
  | 0, _, _ :: _ => none
  | fuel + 1, cut, rem@(_ :: _) =>
    match step place ws cut rem rem with
    | none => none
    | some (k, p) =>
      match ws[k]? with
      | none => none
      | some w =>
        match sweepFrom place ws fuel (advance cut p w) (rem.erase k) with
        | none => none
        | some (order, last) => some ((k, p) :: order, last)

/-- `CMap.sweep`: the order in which a line going down from `dom` to `cod`
meets the vertices, with the offset of each, or `none` where the Python raises. -/
def sweep (place : List Nat → List Nat → List Nat → Option Nat) (dom : List Nat)
    (ws : List Wires) (cod : List Nat) : Option (List (Nat × Nat)) :=
  match sweepFrom place ws ws.length dom (List.range ws.length) with
  | some (order, last) => if last = cod then some order else none
  | none => none

/-- The vertices met in `order`, each at its offset, take the line `cut` to
`last`: each one's inputs are side by side on the line where it goes. -/
inductive Sweeps (ws : List Wires) : List Nat → List (Nat × Nat) → List Nat → Prop
  | nil (cut : List Nat) : Sweeps ws cut [] cut
  | cons {cut last : List Nat} {k p : Nat} {w : Wires} {order : List (Nat × Nat)} :
      ws[k]? = some w → cut = cut.take p ++ w.1 ++ cut.drop (p + w.1.length) →
      Sweeps ws (advance cut p w) order last → Sweeps ws cut ((k, p) :: order) last

theorem step_spec {place : List Nat → List Nat → List Nat → Option Nat} {ws : List Wires}
    {cut rem : List Nat} :
    ∀ {todo : List Nat} {k p : Nat}, step place ws cut rem todo = some (k, p) →
      k ∈ todo ∧ ∃ w, ws[k]? = some w ∧ cut = cut.take p ++ w.1 ++ cut.drop (p + w.1.length)
  | [], _, _, h => by simp [step] at h
  | j :: todo, k, p, h => by
    have next := @step_spec place ws cut rem todo k p
    unfold step at h
    split at h
    · rename_i i ins outs hw
      dsimp only at h
      split at h
      · rename_i hin
        cases h
        refine ⟨List.mem_cons_self, _, hw, ?_⟩
        have e := List.take_append_drop (ins.length + 1) (cut.drop (cut.idxOf i))
        rw [hin, List.drop_drop] at e
        conv => lhs; rw [← List.take_append_drop (cut.idxOf i) cut, ← e]
        simp
      · obtain ⟨hk, rest⟩ := next h
        exact ⟨List.mem_cons_of_mem _ hk, rest⟩
    · rename_i hw
      cases h
      exact ⟨List.mem_cons_self, _, hw, by simp⟩
    · rename_i outs _ hw
      split at h
      · cases h
        exact ⟨List.mem_cons_self, _, hw, by simp⟩
      · obtain ⟨hk, rest⟩ := next h
        exact ⟨List.mem_cons_of_mem _ hk, rest⟩
    · obtain ⟨hk, rest⟩ := next h
      exact ⟨List.mem_cons_of_mem _ hk, rest⟩

theorem sweepFrom_spec {place : List Nat → List Nat → List Nat → Option Nat}
    {ws : List Wires} :
    ∀ {fuel : Nat} {cut rem : List Nat} {order : List (Nat × Nat)} {last : List Nat},
      sweepFrom place ws fuel cut rem = some (order, last) →
      Sweeps ws cut order last ∧ (order.map Prod.fst).Perm rem
  | _, cut, [], order, last, h => by
    simp [sweepFrom] at h; obtain ⟨rfl, rfl⟩ := h; exact ⟨.nil _, .nil⟩
  | 0, _, _ :: _, _, _, h => by simp [sweepFrom] at h
  | fuel + 1, cut, j :: rem, order, last, h => by
    simp only [sweepFrom] at h
    split at h
    · cases h
    · rename_i k p hstep
      split at h
      · cases h
      · rename_i w hw
        split at h
        · cases h
        · rename_i order' last' hrest
          cases h
          obtain ⟨hk, w', hw', hcut⟩ := step_spec hstep
          rw [hw] at hw'; cases hw'
          obtain ⟨hs, hp⟩ := sweepFrom_spec hrest
          exact ⟨.cons hw hcut hs, by
            simpa using (hp.cons k).trans (List.perm_cons_erase hk).symm⟩

theorem sweep_spec {place : List Nat → List Nat → List Nat → Option Nat}
    {dom cod : List Nat} {ws : List Wires} {order : List (Nat × Nat)}
    (h : sweep place dom ws cod = some order) :
    Sweeps ws dom order cod ∧ (order.map Prod.fst).Perm (List.range ws.length) := by
  unfold sweep at h
  split at h
  · rename_i order' last hs
    split at h
    · cases h; subst_vars; exact sweepFrom_spec hs
    · cases h
  · cases h

namespace Sweeps

variable {ws : List Wires}

theorem append {X Y Z : List Nat} {o o' : List (Nat × Nat)}
    (h : Sweeps ws X o Y) (h' : Sweeps ws Y o' Z) : Sweeps ws X (o ++ o') Z := by
  induction h with
  | nil => exact h'
  | cons hk hc _ ih => exact .cons hk hc (ih h')

/-- A sweep cut in two goes through the line where the first part leaves it. -/
theorem split {X Z : List Nat} {o o' : List (Nat × Nat)} (h : Sweeps ws X (o ++ o') Z) :
    ∃ Y, Sweeps ws X o Y ∧ Sweeps ws Y o' Z := by
  induction o generalizing X with
  | nil => exact ⟨X, .nil _, h⟩
  | cons kp o ih =>
    cases h with
    | cons hk hc hs =>
      obtain ⟨Y, h1, h2⟩ := ih hs
      exact ⟨Y, .cons hk hc h1, h2⟩

end Sweeps

/-- `Diagram.decode`: a layer for each box at its offset on the line, from the
types `X`. -/
def decode : List S.Ob → List (S.Box × Nat) → List (Layer S)
  | _, [] => []
  | X, (b, i) :: rest =>
    let l : Layer S := ⟨X.take i, b, X.drop (i + (S.dom b).length)⟩
    l :: decode l.cod rest

/-- The boxes of the vertices met in an order, at their offsets. -/
def boxesAt (vs : List (Vertex S)) (order : List (Nat × Nat)) : List (S.Box × Nat) :=
  order.filterMap fun (k, p) => vs[k]?.map (·.box, p)

/-- The vertices met in an order. -/
def metIn (vs : List (Vertex S)) (order : List (Nat × Nat)) : List (Vertex S) :=
  order.filterMap fun (k, _) => vs[k]?

/-- A vertex is well typed when its box's domain and codomain are the types of
its wires. -/
def Typed (τ : Nat → S.Ob) (v : Vertex S) : Prop :=
  S.dom v.box = v.ins.map τ ∧ S.cod v.box = v.outs.map τ

/-- The order a sweep meets the vertices in decodes to layers that meet them in
that order, as long as it meets only vertices of `vs`, the first of `ws`. -/
theorem Sweeps.runs {τ : Nat → S.Ob} {vs : List (Vertex S)} {extra : List Wires}
    (typed : ∀ v ∈ vs, Typed τ v) {X Y : List Nat} {order : List (Nat × Nat)}
    (h : Sweeps (vs.map Vertex.wires ++ extra) X order Y)
    (inside : ∀ kp ∈ order, kp.1 < vs.length) :
    Runs τ X (decode (X.map τ) (boxesAt vs order)) (metIn vs order) Y := by
  induction h with
  | nil => exact .nil _
  | @cons cut last k p w order hk hc _ ih =>
    have hlt := inside (k, p) List.mem_cons_self
    have ih := ih fun kp hkp => inside kp (List.mem_cons_of_mem _ hkp)
    have hv : vs[k]? = some vs[k] := List.getElem?_eq_getElem hlt
    have hw : w = vs[k].wires := by
      rw [List.getElem?_append_left (by simpa using hlt), List.getElem?_map, hv] at hk
      simp at hk; exact hk.symm
    subst hw
    obtain ⟨hd, hcod⟩ := typed _ (List.getElem_mem hlt)
    have hb : boxesAt vs ((k, p) :: order) = (vs[k].box, p) :: boxesAt vs order := by
      simp [boxesAt, hv]
    have hm : metIn vs ((k, p) :: order) = vs[k] :: metIn vs order := by simp [metIn, hv]
    rw [hb, hm]
    simp only [Vertex.wires] at hc
    have hlen : (S.dom vs[k].box).length = vs[k].ins.length := by simp [hd]
    let l : Layer S :=
      ⟨(cut.map τ).take p, vs[k].box, (cut.map τ).drop (p + (S.dom vs[k].box).length)⟩
    have hcod' : l.cod = (advance cut p vs[k].wires).map τ := by
      simp [l, Layer.cod, advance, Vertex.wires, hcod, hlen]
    show Runs τ cut (l :: decode l.cod (boxesAt vs order)) (vs[k] :: metIn vs order) last
    rw [hcod']
    have run := Runs.cons (τ := τ) (L := cut.take p) (R := cut.drop (p + vs[k].ins.length))
      (l := l) (by simp [l]) (by simp [l, hlen]) hd hcod
      (ih : Runs τ (cut.take p ++ vs[k].outs ++ cut.drop (p + vs[k].ins.length)) _ _ _)
    rw [← hc] at run
    exact run

end DisCoLean.CMap
