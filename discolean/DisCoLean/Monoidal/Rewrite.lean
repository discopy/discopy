import DisCoLean.ABC
import DisCoLean.Monoidal.Diagram

/-!
# Rewrites as data

The model of `discopy.rewrite`: a rewrite from a cell `f` to a cell `g` is a
term of the type `Rewrite Step f g`, not a proof of `f = g`. It is a path of
one-step layers, each a context with one hole filled by a generating step
`s : Step L M` or by its dagger, as a `rewrite.Layer` holds a context with
the `hole` of its step. Rewrites compose, whisker by the cells one
dimension down and have a dagger.

The construction is generic over a `Level`: cells, contexts with one hole
and how to plug a cell into one. The rewrites of a level are a level of
their own (`Level.next`), so that `Rewrite` of a rewrite of rewrites is a
4-cell, and so on. `Level.Laws` are the laws of its contexts: they hold of
the rewrites when they hold of the level. The `ABC.Precategory` laws
also need `PlugAfter`, proved for the base level of layer lists
(`layers_precategory_laws`), not for `Level.next`.

The base level is the layer lists of `DisCoLean.Monoidal`, as close as the
model gets to `discopy.monoidal.Diagram`: composition is `++` and a context
adds layers before and after and wires on the left and on the right of each
layer, so that the layers of two consecutive steps meet by computation, with
no cast. Whether a list of layers composes is not part of a cell, as a
`rewrite.Rewrite` is typed by the diagrams it relates and nothing else.

`Eq` comes back by truncation: `Rewrite.toEq` sends a rewrite to an
equality in any model where the steps hold and contexts are congruences,
and `Nonempty (Rewrite Step f g)` is the proposition that `f` rewrites to
`g`.
-/

namespace DisCoLean.Monoidal.Rewrite

/-! ## Levels -/

/-- Cells with contexts of one hole: `plug c x` is `x` in the context `c`,
`comp c d` is `d` inside `c`, `before X` and `after X` compose a cell
before and after the hole, `seq` composes cells and `unit` is the unit of
`seq`. -/
structure Level where
  Cell : Type
  Ctx : Type
  plug : Ctx → Cell → Cell
  comp : Ctx → Ctx → Ctx
  id : Ctx
  before : Cell → Ctx
  after : Cell → Ctx
  seq : Cell → Cell → Cell
  unit : Cell

/-- The laws of the contexts of a level, which `Level.next` keeps. -/
structure Level.Laws (lv : Level) : Prop where
  plug_comp : ∀ c d x, lv.plug (lv.comp c d) x = lv.plug c (lv.plug d x)
  plug_id : ∀ x, lv.plug lv.id x = x
  comp_assoc : ∀ c d e, lv.comp (lv.comp c d) e = lv.comp c (lv.comp d e)
  id_comp : ∀ c, lv.comp lv.id c = c
  comp_id : ∀ c, lv.comp c lv.id = c
  before_then : ∀ X Y, lv.before (lv.seq X Y) = lv.comp (lv.before X) (lv.before Y)
  after_then : ∀ X Y, lv.after (lv.seq X Y) = lv.comp (lv.after Y) (lv.after X)
  before_unit : lv.before lv.unit = lv.id
  after_unit : lv.after lv.unit = lv.id
  before_after : ∀ X Y, lv.comp (lv.before X) (lv.after Y) = lv.comp (lv.after Y) (lv.before X)
  plug_before : ∀ X A, lv.plug (lv.before X) A = lv.seq X A

/-- Composing after a cell is composing with it, on any cells. It holds of
layer lists, but not of rewrites: an identity rewrite has a domain, so
`after (nil Y)` would have to be `id` by `after_unit` and still give
`nil Y` on `nil A`. Above dimension 2, `whisker_unitality` of
`ABC.Precategory`, which takes cells that need not compose, fails with it. -/
def Level.PlugAfter (lv : Level) : Prop := ∀ Y A, lv.plug (lv.after Y) A = lv.seq A Y

variable {lv : Level} {Step : lv.Cell → lv.Cell → Type}

/-- A one-step layer: a step, or its dagger, in a context. -/
structure Generator (lv : Level) (Step : lv.Cell → lv.Cell → Type) where
  ctx : lv.Ctx
  src : lv.Cell
  tgt : lv.Cell
  step : Step src tgt
  dagger : Bool := false

namespace Generator

def dom (g : Generator lv Step) : lv.Cell := lv.plug g.ctx (if g.dagger then g.tgt else g.src)
def cod (g : Generator lv Step) : lv.Cell := lv.plug g.ctx (if g.dagger then g.src else g.tgt)

/-- The layer in a context. -/
def whisker (c : lv.Ctx) (g : Generator lv Step) : Generator lv Step := { g with ctx := lv.comp c g.ctx }

/-- The layer with its step reversed. -/
def flip (g : Generator lv Step) : Generator lv Step := { g with dagger := !g.dagger }

theorem dom_whisker (h : lv.Laws) (c : lv.Ctx) (g : Generator lv Step) :
    (g.whisker c).dom = lv.plug c g.dom := h.plug_comp _ _ _

theorem cod_whisker (h : lv.Laws) (c : lv.Ctx) (g : Generator lv Step) :
    (g.whisker c).cod = lv.plug c g.cod := h.plug_comp _ _ _

theorem whisker_whisker (h : lv.Laws) (c d : lv.Ctx) (g : Generator lv Step) :
    (g.whisker d).whisker c = g.whisker (lv.comp c d) := by simp [whisker, h.comp_assoc]

theorem whisker_id (h : lv.Laws) (g : Generator lv Step) : g.whisker lv.id = g := by
  simp [whisker, h.id_comp]

theorem map_whisker_id (h : lv.Laws) (gs : List (Generator lv Step)) :
    gs.map (Generator.whisker lv.id) = gs := by
  induction gs with
  | nil => rfl
  | cons g gs ih => simp [whisker_id h, ih]

end Generator

/-- A path of one-step layers: the identity on a cell, or a first layer and
the rest, so that composing with an identity is the identity on the nose. -/
inductive Path (lv : Level) (Step : lv.Cell → lv.Cell → Type) where
  | nil (X : lv.Cell)
  | cons (g : Generator lv Step) (gs : List (Generator lv Step))

namespace Path

def layers : Path lv Step → List (Generator lv Step)
  | nil _ => []
  | cons g gs => g :: gs

def dom : Path lv Step → lv.Cell
  | nil X => X
  | cons g _ => g.dom

/-- The codomain of the last layer, from the cell `x` when there is none. -/
def last (x : lv.Cell) (gs : List (Generator lv Step)) : lv.Cell := gs.foldl (fun _ g => g.cod) x

def cod : Path lv Step → lv.Cell
  | nil X => X
  | cons g gs => last g.cod gs

/-- The path of the layers, the identity on `X` when there is none. -/
def ofList (X : lv.Cell) : List (Generator lv Step) → Path lv Step
  | [] => nil X
  | g :: gs => cons g gs

def comp : Path lv Step → Path lv Step → Path lv Step
  | nil _, q => q
  | cons g gs, q => cons g (gs ++ q.layers)

def whisker (c : lv.Ctx) : Path lv Step → Path lv Step
  | nil X => nil (lv.plug c X)
  | cons g gs => cons (g.whisker c) (gs.map (Generator.whisker c))

/-- The path backwards, each step reversed. -/
def dagger : Path lv Step → Path lv Step
  | nil X => nil X
  | cons g gs => ofList g.cod ((g :: gs).reverse.map Generator.flip)

@[simp] theorem layers_ofList (X : lv.Cell) (gs : List (Generator lv Step)) :
    (ofList X gs).layers = gs := by cases gs <;> rfl

@[simp] theorem layers_comp (p q : Path lv Step) : (p.comp q).layers = p.layers ++ q.layers := by
  cases p <;> rfl

@[simp] theorem layers_whisker (c : lv.Ctx) (p : Path lv Step) :
    (p.whisker c).layers = p.layers.map (Generator.whisker c) := by cases p <;> rfl

theorem ofList_layers (p : Path lv Step) : ofList p.dom p.layers = p := by cases p <;> rfl

theorem ofList_ne (X Y : lv.Cell) {gs : List (Generator lv Step)} (h : gs ≠ []) :
    ofList (Step := Step) X gs = ofList Y gs := by cases gs <;> simp_all [ofList]

theorem last_ne (x y : lv.Cell) {gs : List (Generator lv Step)} (h : gs ≠ []) :
    last x gs = last y gs := by
  induction gs generalizing x y with
  | nil => contradiction
  | cons g gs ih => cases gs <;> simp_all [last, List.foldl]

theorem comp_assoc (p q r : Path lv Step) : (p.comp q).comp r = p.comp (q.comp r) := by
  cases p <;> cases q <;> simp [comp, layers]

theorem comp_nil (p : Path lv Step) : p.comp (nil p.cod) = p := by
  cases p <;> simp [comp, layers, cod]

theorem whisker_comp (c : lv.Ctx) (p q : Path lv Step) :
    (p.comp q).whisker c = (p.whisker c).comp (q.whisker c) := by
  cases p <;> cases q <;> simp [comp, whisker, layers]

theorem whisker_whisker (h : lv.Laws) (c d : lv.Ctx) (p : Path lv Step) :
    (p.whisker d).whisker c = p.whisker (lv.comp c d) := by
  cases p <;> simp [whisker, h.plug_comp, Generator.whisker_whisker h, Function.comp_def]

theorem whisker_id (h : lv.Laws) (p : Path lv Step) : p.whisker lv.id = p := by
  cases p <;> simp [whisker, h.plug_id, Generator.whisker_id h, Generator.map_whisker_id h]

theorem whisker_eq (c d : lv.Ctx) (e : c = d) (p : Path lv Step) : p.whisker c = p.whisker d := by
  rw [e]

theorem dom_whisker (h : lv.Laws) (c : lv.Ctx) (p : Path lv Step) :
    (p.whisker c).dom = lv.plug c p.dom := by
  cases p <;> simp [whisker, dom, Generator.dom_whisker h]

theorem last_map (h : lv.Laws) (c : lv.Ctx) (x : lv.Cell) (gs : List (Generator lv Step)) :
    last (lv.plug c x) (gs.map (Generator.whisker c)) = lv.plug c (last x gs) := by
  induction gs generalizing x with
  | nil => rfl
  | cons g gs ih => simpa [last, List.foldl, Generator.cod_whisker h] using ih g.cod

theorem cod_whisker (h : lv.Laws) (c : lv.Ctx) (p : Path lv Step) :
    (p.whisker c).cod = lv.plug c p.cod := by
  cases p with
  | nil => rfl
  | cons g gs => simp [whisker, cod, Generator.cod_whisker h, last_map h]

theorem last_append (x : lv.Cell) (gs hs : List (Generator lv Step)) :
    last x (gs ++ hs) = last (last x gs) hs := by simp [last, List.foldl_append]

theorem cod_comp {p q : Path lv Step} (e : p.cod = q.dom) : (p.comp q).cod = q.cod := by
  cases p with
  | nil X => rfl
  | cons g gs =>
    cases q with
    | nil Y => simp_all [comp, cod, layers, dom]
    | cons k ks => simp [comp, cod, layers, last, List.foldl]

theorem dom_comp {p q : Path lv Step} (e : p.cod = q.dom) : (p.comp q).dom = p.dom := by
  cases p with
  | nil X => simp_all [comp, cod, dom]
  | cons g gs => rfl

end Path

/-! ## The rewrites of a level are a precategory -/

/-- The rewrites of a level, with the cells one dimension down as objects:
composition is that of paths, whiskering by a cell is the path in the
context `before` or `after` it. A rewrite need not be invertible, so it
designates no daggers. -/
def precategory (lv : Level) (Step : lv.Cell → lv.Cell → Type) :
    ABC.Precategory lv.Cell (Path lv Step) where
  dom := Path.dom
  cod := Path.cod
  id := Path.nil
  comp := Path.comp
  has_dagger _ := false
  dagger f := f
  id_typed := fun _ => ⟨rfl, rfl⟩
  comp_typed := fun _ _ _ f g hf hfg hg hgc => by
    subst hf; subst hgc
    exact ⟨Path.dom_comp (hfg.trans hg.symm), Path.cod_comp (hfg.trans hg.symm)⟩
  whiskerLeft := fun f X => f.whisker (lv.before X)
  whiskerRight := fun f X => f.whisker (lv.after X)
  compOb := lv.seq
  unitOb := lv.unit

/-- The rewrites of a level whose contexts have their laws have those of a
precategory. -/
theorem precategory_laws (lv : Level) (Step : lv.Cell → lv.Cell → Type) (h : lv.Laws)
    (after : lv.PlugAfter) : (precategory lv Step).Laws where
  toCategory :=
    { unitality := fun _ _ f _ _ => ⟨rfl, (Path.comp_nil f).symm⟩
      associativity := fun _ _ _ _ f g k _ _ _ _ _ _ => Path.comp_assoc f g k
      dagger_subcategory := fun _ _ _ _ _ _ _ h => absurd h Bool.false_ne_true
      dagger_involution := fun _ _ _ _ _ h => absurd h Bool.false_ne_true
      dagger_contravariance := fun _ _ _ _ _ _ _ h => absurd h Bool.false_ne_true }
  left_whiskering := fun _ _ _ _ f g _ _ _ _ => Path.whisker_comp _ f g
  right_whiskering := fun _ _ _ _ f g _ _ _ _ => Path.whisker_comp _ f g
  whisker_associativity := fun X _ _ Y f _ _ => by
    show (f.whisker _).whisker _ = (f.whisker _).whisker _
    rw [Path.whisker_whisker h, Path.whisker_whisker h, h.before_after]
  whisker_composition := fun X Y _ _ f _ _ =>
    (Path.whisker_whisker h _ _ f).trans (Path.whisker_eq _ _ (h.before_then X Y).symm f)
  right_whisker_composition := fun _ _ X Y f _ _ =>
    (Path.whisker_whisker h _ _ f).trans (Path.whisker_eq _ _ (h.after_then X Y).symm f)
  whisker_unitality := fun X A Y => by
    show Path.nil (lv.plug (lv.after Y) (lv.plug (lv.before X) A)) = Path.nil (lv.seq (lv.seq X A) Y)
    rw [h.plug_before, after]
  whisker_unit := fun _ _ f _ _ =>
    ⟨(Path.whisker_eq _ _ h.before_unit f).trans (Path.whisker_id h f),
      ((Path.whisker_eq _ _ h.after_unit f).trans (Path.whisker_id h f)).symm⟩

/-! ## The rewrites of a level are a level -/

/-- The contexts of a rewrite: the layers before it, the context of its
cells and the layers after it. -/
structure Context (lv : Level) (Step : lv.Cell → lv.Cell → Type) where
  pre : List (Generator lv Step)
  ctx : lv.Ctx
  post : List (Generator lv Step)

/-- The level of the rewrites of a level, whose steps are 3-cells. -/
@[reducible] def Level.next (lv : Level) (Step : lv.Cell → lv.Cell → Type) : Level where
  Cell := Path lv Step
  Ctx := Context lv Step
  plug c r := Path.ofList (lv.plug c.ctx r.dom) (c.pre ++ (r.whisker c.ctx).layers ++ c.post)
  comp c d := ⟨c.pre ++ d.pre.map (Generator.whisker c.ctx), lv.comp c.ctx d.ctx,
    d.post.map (Generator.whisker c.ctx) ++ c.post⟩
  id := ⟨[], lv.id, []⟩
  before X := ⟨X.layers, lv.id, []⟩
  after Y := ⟨[], lv.id, Y.layers⟩
  seq := Path.comp
  unit := Path.nil lv.unit

theorem Level.next_laws (lv : Level) (Step : lv.Cell → lv.Cell → Type) (h : lv.Laws) :
    (lv.next Step).Laws := by
  have wid := Generator.map_whisker_id (Step := Step) h
  have wcomp : ∀ (c d : lv.Ctx) (gs : List (Generator lv Step)),
      (gs.map (Generator.whisker d)).map (Generator.whisker c) = gs.map (Generator.whisker (lv.comp c d)) :=
    fun c d gs => by simp [Generator.whisker_whisker h, Function.comp_def]
  constructor
  · intro c d r
    simp only [Level.next, Path.layers_whisker, Path.layers_ofList, List.map_append, wcomp]
    by_cases e : c.pre ++ (d.pre.map (Generator.whisker c.ctx) ++
        (r.layers.map (Generator.whisker (lv.comp c.ctx d.ctx)) ++
          (d.post.map (Generator.whisker c.ctx) ++ c.post))) = []
    · simp only [List.append_eq_nil_iff, List.map_eq_nil_iff] at e
      obtain ⟨e1, e2, e3, e4, e5⟩ := e
      cases r with
      | nil X =>
        simp_all [Path.ofList, Path.dom, h.plug_comp]
      | cons g gs => simp [Path.layers] at e3
    · rw [Path.ofList_ne _ (lv.plug c.ctx (Path.ofList (lv.plug d.ctx r.dom)
          (d.pre ++ (r.layers.map (Generator.whisker d.ctx) ++ d.post))).dom)]
      · simp [List.append_assoc]
      · simpa [List.append_assoc] using e
  · intro r
    simp [Level.next, h.plug_id, Path.whisker_id h, Path.ofList_layers]
  · intro c d e
    cases c; cases d; cases e
    simp [Level.next, h.comp_assoc, wcomp, List.append_assoc]
  · intro c
    cases c
    simp [Level.next, h.id_comp, wid]
  · intro c
    cases c
    simp [Level.next, h.comp_id]
  · intro X Y
    simp [Level.next, h.id_comp, wid]
  · intro X Y
    simp [Level.next, h.id_comp, wid]
  · simp [Level.next, Path.layers]
  · simp [Level.next, Path.layers]
  · intro X Y
    simp [Level.next, h.id_comp, wid]
  · intro X A
    cases X <;> cases A <;> simp [Level.next, Path.layers, Path.comp, Path.ofList, Path.dom,
      h.plug_id, wid, Path.whisker, Generator.whisker_id h]

/-! ## The base level: layer lists -/

/-- A context of layer lists: layers before the hole, wires on its left and
on its right, and layers after it. -/
structure Frame (S : Signature) where
  pre : List (Layer S) := []
  left : List S.Ob := []
  right : List S.Ob := []
  post : List (Layer S) := []

/-- A layer with wires on its left and on its right. -/
def wire {S : Signature} (left right : List S.Ob) (l : Layer S) : Layer S :=
  (l.whiskerLeft left).whiskerRight right

/-- The level of layer lists, the model of `discopy.monoidal.Diagram` with
`inside` as cell: `seq` is `++`, and a frame wires the layers of the hole
and adds layers before and after them. -/
@[reducible] def layers (S : Signature) : Level where
  Cell := List (Layer S)
  Ctx := Frame S
  plug c x := c.pre ++ x.map (wire c.left c.right) ++ c.post
  comp c d := ⟨c.pre ++ d.pre.map (wire c.left c.right), c.left ++ d.left, d.right ++ c.right,
    d.post.map (wire c.left c.right) ++ c.post⟩
  id := {}
  before X := { pre := X }
  after Y := { post := Y }
  seq := (· ++ ·)
  unit := []

section Layers

variable {S : Signature}

@[simp] theorem wire_wire (a b c d : List S.Ob) (l : Layer S) :
    wire a b (wire c d l) = wire (a ++ c) (d ++ b) l := by
  simp [wire, Layer.whiskerLeft, Layer.whiskerRight, List.append_assoc]

@[simp] theorem map_wire_nil (xs : List (Layer S)) : xs.map (wire [] []) = xs := by
  induction xs <;> simp_all [wire, Layer.whiskerLeft, Layer.whiskerRight]

theorem layers_laws (S : Signature) : (layers S).Laws where
  plug_comp c d x := by simp [layers, List.map_map, Function.comp_def, List.append_assoc]
  plug_id x := by simp [layers]
  comp_assoc c d e := by simp [layers, Function.comp_def, List.append_assoc]
  id_comp c := by cases c; simp [layers]
  comp_id c := by cases c; simp [layers]
  before_then X Y := by simp [layers]
  after_then X Y := by simp [layers]
  before_unit := rfl
  after_unit := rfl
  before_after X Y := by simp [layers]
  plug_before X A := by simp [layers]

theorem layers_after (S : Signature) : (layers S).PlugAfter := fun Y A => by
  simp [layers]

/-- The rewrites of layer lists are a precategory with its laws: rewrites
compose, and whisker by the layer lists before and after them. -/
theorem layers_precategory_laws (S : Signature) (Step : List (Layer S) → List (Layer S) → Type) :
    (precategory (layers S) Step).Laws :=
  precategory_laws _ _ (layers_laws S) (layers_after S)

end Layers

/-! ## Typed rewrites, steps as generators, and truncation -/

/-- The layers chain from `x`: each starts where the one before it ends. -/
def chains : lv.Cell → List (Generator lv Step) → Prop
  | _, [] => True
  | x, g :: gs => g.dom = x ∧ chains g.cod gs

theorem chains_append (x : lv.Cell) (gs hs : List (Generator lv Step)) :
    chains x (gs ++ hs) ↔ chains x gs ∧ chains (Path.last x gs) hs := by
  induction gs generalizing x with
  | nil => simp [chains, Path.last]
  | cons g gs ih => simp [chains, ih, Path.last, and_assoc]

theorem chains_whisker (h : lv.Laws) (c : lv.Ctx) (x : lv.Cell) (gs : List (Generator lv Step))
    (hc : chains x gs) : chains (lv.plug c x) (gs.map (Generator.whisker c)) := by
  induction gs generalizing x with
  | nil => trivial
  | cons g gs ih =>
    obtain ⟨e, hc⟩ := hc
    exact ⟨by rw [Generator.dom_whisker h, e], by rw [Generator.cod_whisker h]; exact ih _ hc⟩

theorem Generator.dom_flip (g : Generator lv Step) : g.flip.dom = g.cod := by
  cases g with | mk c x y s d => cases d <;> rfl

theorem Generator.cod_flip (g : Generator lv Step) : g.flip.cod = g.dom := by
  cases g with | mk c x y s d => cases d <;> rfl

theorem chains_dagger (x : lv.Cell) (gs : List (Generator lv Step)) (hc : chains x gs) :
    chains (Path.last x gs) (gs.reverse.map Generator.flip) ∧
      Path.last (Path.last x gs) (gs.reverse.map Generator.flip) = x := by
  induction gs generalizing x with
  | nil => exact ⟨trivial, rfl⟩
  | cons g gs ih =>
    obtain ⟨e, hc⟩ := hc
    obtain ⟨h1, h2⟩ := ih _ hc
    have hl : Path.last x (g :: gs) = Path.last g.cod gs := rfl
    rw [hl, List.reverse_cons, List.map_append]
    refine ⟨(chains_append _ _ _).2 ⟨h1, ?_⟩, ?_⟩
    · show g.flip.dom = Path.last (Path.last g.cod gs) (gs.reverse.map Generator.flip) ∧ True
      exact ⟨by rw [Generator.dom_flip, h2], trivial⟩
    · rw [Path.last_append, h2]
      show g.flip.cod = x
      rw [Generator.cod_flip, e]

end DisCoLean.Monoidal.Rewrite

namespace DisCoLean.Monoidal

open Rewrite

/-- The rewrites from `f` to `g`: a Type-valued family, whose terms are the
lists of one-step layers that chain from `f` and end at `g`. Two rewrites
with the same layers are equal, whatever proofs they carry. -/
def Rewrite (lv : Level) (Step : lv.Cell → lv.Cell → Type) (f g : lv.Cell) : Type :=
  { gs : List (Generator lv Step) // chains f gs ∧ Path.last f gs = g }

namespace Rewrite

variable {lv : Level} {Step : lv.Cell → lv.Cell → Type}

/-- The step `s`, in the context `c`. -/
def step (c : lv.Ctx) {L M : lv.Cell} (s : Step L M) :
    Rewrite lv Step (lv.plug c L) (lv.plug c M) :=
  ⟨[⟨c, L, M, s, false⟩], ⟨rfl, trivial⟩, rfl⟩

/-- The identity rewrite, with no step. -/
def id (f : lv.Cell) : Rewrite lv Step f f := ⟨[], trivial, rfl⟩

/-- One rewrite then the other. -/
def comp {f g k : lv.Cell} (r : Rewrite lv Step f g) (s : Rewrite lv Step g k) :
    Rewrite lv Step f k :=
  ⟨r.1 ++ s.1, (chains_append _ _ _).2 ⟨r.2.1, by rw [r.2.2]; exact s.2.1⟩,
    by rw [Path.last_append, r.2.2, s.2.2]⟩

/-- The rewrite in a context. -/
def whisker (h : lv.Laws) (c : lv.Ctx) {f g : lv.Cell} (r : Rewrite lv Step f g) :
    Rewrite lv Step (lv.plug c f) (lv.plug c g) :=
  ⟨r.1.map (Generator.whisker c), chains_whisker h c f r.1 r.2.1,
    by rw [Path.last_map h, r.2.2]⟩

/-- The rewrite backwards, each step reversed. -/
def dagger {f g : lv.Cell} (r : Rewrite lv Step f g) : Rewrite lv Step g f :=
  ⟨r.1.reverse.map Generator.flip, by have := (chains_dagger f r.1 r.2.1).1; rwa [r.2.2] at this,
    by have := (chains_dagger f r.1 r.2.1).2; rwa [r.2.2] at this⟩

/-- The rewrite as a path, an arrow of `precategory`. -/
def toPath {f g : lv.Cell} (r : Rewrite lv Step f g) : Path lv Step := Path.ofList f r.1

theorem ext {f g : lv.Cell} {r s : Rewrite lv Step f g} (e : r.1 = s.1) : r = s :=
  Subtype.ext e

theorem comp_assoc {f g k l : lv.Cell} (r : Rewrite lv Step f g) (s : Rewrite lv Step g k)
    (t : Rewrite lv Step k l) : (r.comp s).comp t = r.comp (s.comp t) :=
  ext (List.append_assoc _ _ _)

theorem id_comp {f g : lv.Cell} (r : Rewrite lv Step f g) : (id f).comp r = r := ext rfl

theorem comp_id {f g : lv.Cell} (r : Rewrite lv Step f g) : r.comp (id g) = r :=
  ext (List.append_nil _)

theorem dagger_dagger {f g : lv.Cell} (r : Rewrite lv Step f g) : r.dagger.dagger = r :=
  ext (by simp [dagger, Generator.flip, List.map_reverse, Function.comp_def])

theorem dagger_comp {f g k : lv.Cell} (r : Rewrite lv Step f g) (s : Rewrite lv Step g k) :
    (r.comp s).dagger = s.dagger.comp r.dagger :=
  ext (by simp [dagger, comp])

theorem whisker_comp (h : lv.Laws) (c : lv.Ctx) {f g k : lv.Cell} (r : Rewrite lv Step f g)
    (s : Rewrite lv Step g k) : (r.comp s).whisker h c = (r.whisker h c).comp (s.whisker h c) :=
  ext (List.map_append ..)

/-- Truncation: a rewrite is an equality in any model `F` where the steps
hold and the contexts are congruences. -/
theorem toEq {α : Type} (F : lv.Cell → α)
    (step : ∀ {L M : lv.Cell}, Step L M → F L = F M)
    (ctx : ∀ (c : lv.Ctx) (x y : lv.Cell), F x = F y → F (lv.plug c x) = F (lv.plug c y))
    {f g : lv.Cell} (r : Rewrite lv Step f g) : F f = F g := by
  obtain ⟨gs, hc, e⟩ := r
  subst e
  revert hc
  induction gs generalizing f with
  | nil => intro; rfl
  | cons k ks ih =>
    intro ⟨d, hc⟩
    subst d
    refine Eq.trans ?_ (ih hc)
    obtain ⟨c, L, M, s, b⟩ := k
    cases b
    · exact ctx c L M (step s)
    · exact ctx c M L (step s).symm

/-- `f` rewrites to `g`: the truncation of `Rewrite` to a proposition. -/
def Rewrites (lv : Level) (Step : lv.Cell → lv.Cell → Type) (f g : lv.Cell) : Prop :=
  Nonempty (Rewrite lv Step f g)

end Rewrite

end DisCoLean.Monoidal
