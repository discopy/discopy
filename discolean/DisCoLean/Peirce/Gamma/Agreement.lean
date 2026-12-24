import DisCoLean.Peirce.Gamma.Kripke
import DisCoLean.Peirce.Gamma.Translation

/-!
# A Kripke model and a model of beta read a diagram alike

A model of beta `M` of the signature `S.world` represents a Kripke model `K`,
`Represents K M`, when the worlds of `K` are the elements of `M` the
predicate of the worlds holds of, its individuals the others, and the
accessibility relations, on agents and worlds, and the boxes are those of `M`. Then a diagram of
gamma reads in `K` as its translation does in `M`, `Represents.eval_translate`,
which is what `gamma.Model.__call__` computes in the Python.

Every Kripke model is represented, by the disjoint union of its worlds and
its individuals, `Kripke.represents`, and every model of beta represents one,
`Kripke.represents_ofModel`: the Kripke models and the models of beta of
`S.world` are the same models.
-/

namespace DisCoLean.Peirce.Gamma

open Beta (Colour)

variable {S : Signature}

/-- A model of beta represents a Kripke model: its elements are the worlds,
of which the predicate of the worlds holds, and the individuals. -/
structure Represents (K : Kripke S) (M : Beta.Model S.world) where
  iW : K.W → M.X
  iD : K.D → M.X
  iD_inj : Function.Injective iD
  world : ∀ x, M.R .world [x] [] ↔ ∃ w, iW w = x
  ind : ∀ x, ¬ M.R .world [x] [] ↔ ∃ a, iD a = x
  rel : ∀ r w as v, M.R (.rel r) (as.map iD ++ [iW w]) [iW v] ↔ K.R r w as v
  box : ∀ w R xs ys, M.R (.box R) (xs.map iD ++ [iW w]) (ys.map iD) ↔ K.I w R xs ys

/-! ## What the translation reads as in a model of beta -/

section Model

variable {M : Beta.Model S.world}

/-- The predicate of `n` individuals holds of the lists of no world. -/
theorem eval_inds : ∀ (n : ℕ) (xs : List M.X), xs.length = n →
    (M.eval (inds n) xs [] ↔ ∀ x ∈ xs, ¬ M.R .world [x] [])
  | 0, xs, hx => by
    obtain rfl := List.length_eq_zero_iff.1 hx
    simp [inds, Beta.Model.eval, Colour.paint]
  | n + 1, xs, hx => by
    obtain ⟨a, b, rfl, ha, hb⟩ := Beta.Model.exists_append xs hx
    obtain ⟨x, rfl⟩ := List.length_eq_one_iff.1 hb
    refine (Beta.Model.eval_tensor_append (inds n) isInd a [x] [] [] ha rfl).trans ?_
    rw [eval_inds n a ha]
    have h : M.eval isInd [x] [] ↔ ¬ M.R .world [x] [] := Iff.rfl
    simp [h, or_imp, forall_and]

/-- A diagram at some world a relation reaches from the last input and the
first ones, the agents. -/
theorem eval_reach {n m} (r : S.Rel) (t : Beta.Diagram S.world (n + 1) m) (c a : List M.X)
    (v : M.X) (zs : List M.X) (hc : c.length = S.agents r) (ha : a.length = n) :
    M.eval (reach r t) (c ++ a ++ [v]) zs
      ↔ ∃ u, (M.R (.rel r) (c ++ [v]) [u] ∧ M.R .world [u] []) ∧ M.eval t (a ++ [u]) zs := by
  rw [reach, Beta.Model.eval_hop _ _ _ _ _ _ hc ha]
  exact exists_congr fun u => and_congr
    ((Beta.Model.eval_comp_guard (access r) isWorld (c ++ [v]) [u] rfl).trans Iff.rfl) Iff.rfl

end Model

/-! ## The agreement -/

namespace Represents

variable {K : Kripke S} {M : Beta.Model S.world} (rep : Represents K M)

/-- The lists of individuals of the model are the lists of individuals of the
Kripke model. -/
theorem exists_map_iD (bs : List M.X) :
    (∀ x ∈ bs, ¬ M.R .world [x] []) ↔ ∃ ys : List K.D, ys.map rep.iD = bs := by
  constructor
  · intro h
    induction bs with
    | nil => exact ⟨[], rfl⟩
    | cons b bs ih =>
      obtain ⟨a, rfl⟩ := (rep.ind b).1 (h b (by simp))
      obtain ⟨ys, rfl⟩ := ih fun x hx => h x (by simp [hx])
      exact ⟨a :: ys, rfl⟩
  · rintro ⟨ys, rfl⟩ x hx
    obtain ⟨a, -, rfl⟩ := List.mem_map.1 hx
    exact (rep.ind _).2 ⟨a, rfl⟩

theorem eval_inds {n} (bs : List M.X) (hb : bs.length = n) :
    M.eval (inds n) bs [] ↔ ∃ ys : List K.D, ys.map rep.iD = bs :=
  (Gamma.eval_inds n bs hb).trans (rep.exists_map_iD bs)

/-- A white generator reads as it does at the world. -/
theorem eval_gen {n m} (g : Gen S n m) (w : K.W) (xs ys : List K.D) (hx : xs.length = n)
    (hy : ys.length = m) :
    M.eval g.translate (xs.map rep.iD ++ [rep.iW w]) (ys.map rep.iD)
      ↔ (K.at w).eval g.toBeta xs ys := by
  have inj : ∀ a b : K.D, rep.iD a = rep.iD b ↔ a = b := fun _ _ => rep.iD_inj.eq_iff
  cases g with
  | box R => exact rep.box w R xs ys
  | converse R =>
    exact (Beta.Model.eval_bend (n := S.cod R) (k := S.dom R) _ _ _ _ (by simpa using hx)
      (by simpa using hy)).trans (rep.box w R ys xs)
  | unit =>
    rw [Gen.translate, Beta.Model.eval_tensor_discard _ _ _ _ (by simpa using hx)
      (by simpa using hy)]
    match xs, hx, ys, hy with
    | [], _, [], _ => simp [Gen.toBeta, Beta.Model.eval, Colour.paint]
  | wire =>
    rw [Gen.translate, Beta.Model.eval_tensor_discard _ _ _ _ (by simpa using hx)
      (by simpa using hy)]
    match xs, hx, ys, hy with
    | [a], _, [b], _ => simp [Gen.toBeta, Beta.Model.eval, Colour.paint, inj, eq_comm]
  | swap =>
    rw [Gen.translate, Beta.Model.eval_tensor_discard _ _ _ _ (by simpa using hx)
      (by simpa using hy)]
    match xs, hx, ys, hy with
    | [a, b], _, [c, d], _ => simp [Gen.toBeta, Beta.Model.eval, Colour.paint, inj, eq_comm]
  | copy =>
    rw [Gen.translate, Beta.Model.eval_tensor_discard _ _ _ _ (by simpa using hx)
      (by simpa using hy)]
    match xs, hx, ys, hy with
    | [a], _, [c, d], _ => simp [Gen.toBeta, Beta.Model.eval, Colour.paint, inj, eq_comm]
  | discard =>
    rw [Gen.translate, Beta.Model.eval_tensor_discard _ _ _ _ (by simpa using hx)
      (by simpa using hy)]
    match xs, hx, ys, hy with
    | [a], _, [], _ => simp [Gen.toBeta, Beta.Model.eval, Colour.paint]
  | merge =>
    rw [Gen.translate, Beta.Model.eval_tensor_discard _ _ _ _ (by simpa using hx)
      (by simpa using hy)]
    match xs, hx, ys, hy with
    | [a, b], _, [c], _ => simp [Gen.toBeta, Beta.Model.eval, Colour.paint, inj, eq_comm]
  | start =>
    rw [Gen.translate, Beta.Model.eval_tensor_discard _ _ _ _ (by simpa using hx)
      (by simpa using hy)]
    match xs, hx, ys, hy with
    | [], _, [c], _ => simp [Gen.toBeta, Beta.Model.eval, Colour.paint]

/-- A composition at a world, of two diagrams that read as `P` and `Q`. -/
theorem eval_seq {n m k} (t : Beta.Diagram S.world (n + 1) m) (e : Beta.Diagram S.world (m + 1) k)
    (P Q : List K.D → Prop) (w : K.W) (xs : List K.D) (zs : List M.X) (hx : xs.length = n)
    (ht : ∀ ys : List K.D, ys.length = m →
      (M.eval t (xs.map rep.iD ++ [rep.iW w]) (ys.map rep.iD) ↔ P ys))
    (he : ∀ ys : List K.D, ys.length = m → (M.eval e (ys.map rep.iD ++ [rep.iW w]) zs ↔ Q ys)) :
    M.eval (seq t e) (xs.map rep.iD ++ [rep.iW w]) zs
      ↔ ∃ ys : List K.D, ys.length = m ∧ P ys ∧ Q ys := by
  rw [seq, Beta.Model.eval_thread _ _ _ _ _ (by simpa using hx)]
  constructor
  · rintro ⟨bs, hb, htg, he'⟩
    obtain ⟨ht', hi⟩ := (Beta.Model.eval_comp_guard t (inds m) _ bs hb).1 htg
    obtain ⟨ys, rfl⟩ := (rep.eval_inds bs hb).1 hi
    have hy : ys.length = m := by simpa using hb
    exact ⟨ys, hy, (ht ys hy).1 ht', (he ys hy).1 he'⟩
  · rintro ⟨ys, hy, hp, hq⟩
    have hb : (ys.map rep.iD).length = m := by simpa using hy
    exact ⟨ys.map rep.iD, hb, (Beta.Model.eval_comp_guard t (inds m) _ _ hb).2
      ⟨(ht ys hy).2 hp, (rep.eval_inds _ hb).2 ⟨ys, rfl⟩⟩, (he ys hy).2 hq⟩

/-- A tensor at a world, of two diagrams that read as `P` and `Q`. -/
theorem eval_par {n m n' m'} (t : Beta.Diagram S.world (n + 1) m)
    (t' : Beta.Diagram S.world (n' + 1) m') (P Q : Prop) (w : K.W) (xs ys : List K.D)
    (hx : xs.length = n + n')
    (ht : M.eval t ((xs.take n).map rep.iD ++ [rep.iW w]) ((ys.take m).map rep.iD) ↔ P)
    (ht' : M.eval t' ((xs.drop n).map rep.iD ++ [rep.iW w]) ((ys.drop m).map rep.iD) ↔ Q) :
    M.eval (par t t') (xs.map rep.iD ++ [rep.iW w]) (ys.map rep.iD) ↔ P ∧ Q := by
  have h := Beta.Model.eval_spread t t' ((xs.take n).map rep.iD) ((xs.drop n).map rep.iD)
    (rep.iW w) (ys.map rep.iD) (by simp; omega) (by simp; omega)
  rw [← List.map_append, List.take_append_drop] at h
  rw [par, h, ← List.map_take, ← List.map_drop, ht, ht']

/-- A diagram that reads as `P` at a world, at some world a relation reaches
from the world and the agents, the first inputs. -/
theorem eval_reach {n m} (r : S.Rel) (t : Beta.Diagram S.world (n + 1) m) (P : K.W → Prop)
    (w : K.W) (xs : List K.D) (zs : List M.X) (hx : xs.length = S.agents r + n)
    (ht : ∀ v, M.eval t ((xs.drop (S.agents r)).map rep.iD ++ [rep.iW v]) zs ↔ P v) :
    M.eval (reach r t) (xs.map rep.iD ++ [rep.iW w]) zs
      ↔ ∃ v, K.R r w (xs.take (S.agents r)) v ∧ P v := by
  have h := Gamma.eval_reach r t ((xs.take (S.agents r)).map rep.iD)
    ((xs.drop (S.agents r)).map rep.iD) (rep.iW w) zs (by simp; omega) (by simp; omega)
  rw [← List.map_append, List.take_append_drop] at h
  rw [h]
  constructor
  · rintro ⟨u, ⟨hr, hw⟩, ht'⟩
    obtain ⟨v, rfl⟩ := (rep.world u).1 hw
    exact ⟨v, (rep.rel r w _ v).1 hr, (ht v).1 ht'⟩
  · rintro ⟨v, hr, hp⟩
    exact ⟨rep.iW v, ⟨(rep.rel r w _ v).2 hr, (rep.world _).2 ⟨v, rfl⟩⟩, (ht v).2 hp⟩

/-- A bubble reads as it does at the world, when the diagram inside does at
every world. -/
theorem eval_bubble {n m} (c : Colour) (r : S.Rel) (d : Diagram S n m) (w : K.W)
    (xs ys : List K.D) (hx : xs.length = S.agents r + n)
    (ih : ∀ v, M.eval d.translate ((xs.drop (S.agents r)).map rep.iD ++ [rep.iW v])
      (ys.map rep.iD) ↔ K.eval d v (xs.drop (S.agents r)) ys) :
    M.eval (Diagram.bubble c r d).translate (xs.map rep.iD ++ [rep.iW w]) (ys.map rep.iD)
      ↔ K.eval (.bubble c r d) w xs ys := by
  have h := rep.eval_reach r d.translate.neg (fun v => ¬ K.eval d v (xs.drop (S.agents r)) ys)
    w xs (ys.map rep.iD) hx fun v => (Beta.Model.eval_neg _ _ _).trans (not_congr (ih v))
  cases c
  · exact (Beta.Model.eval_neg _ _ _).trans ((not_congr h).trans (by simp [Kripke.eval, Colour.paint]))
  · exact h.trans (by simp [Kripke.eval, Colour.paint])

/-- **The agreement**: the translation of a diagram reads in a model of beta,
on individuals and a world, as the diagram does at that world in the Kripke
model it represents. -/
theorem eval_translate {n m} (d : Diagram S n m) (w : K.W) (xs ys : List K.D)
    (hx : xs.length = n) (hy : ys.length = m) :
    M.eval d.translate (xs.map rep.iD ++ [rep.iW w]) (ys.map rep.iD) ↔ K.eval d w xs ys := by
  induction d generalizing w xs ys with
  | gen c g =>
    cases c
    · exact rep.eval_gen g w xs ys hx hy
    · exact (Beta.Model.eval_neg _ _ _).trans (not_congr (rep.eval_gen g w xs ys hx hy))
  | comp c d e ihd ihe =>
    cases c
    · exact rep.eval_seq _ _ _ (fun bs => K.eval e w bs ys) w xs _ hx
        (fun bs hb => ihd w xs bs hx hb) (fun bs hb => ihe w bs ys hb hy)
    · refine (Beta.Model.eval_neg _ _ _).trans ((not_congr (rep.eval_seq _ _
        (fun bs => ¬ K.eval d w xs bs) (fun bs => ¬ K.eval e w bs ys) w xs _ hx
        (fun bs hb => (Beta.Model.eval_neg _ _ _).trans (not_congr (ihd w xs bs hx hb)))
        (fun bs hb => (Beta.Model.eval_neg _ _ _).trans (not_congr (ihe w bs ys hb hy))))).trans
        ?_)
      simp only [Kripke.eval, not_exists, not_and]
      exact forall_congr' fun _ => forall_congr' fun _ => by tauto
  | @tensor n m n' m' c d e ihd ihe =>
    have h1 := ihd w (xs.take n) (ys.take m) (by simp; omega) (by simp; omega)
    have h2 := ihe w (xs.drop n) (ys.drop m) (by simp; omega) (by simp; omega)
    cases c
    · exact rep.eval_par _ _ _ _ w xs ys hx h1 h2
    · refine (Beta.Model.eval_neg _ _ _).trans ((not_congr (rep.eval_par _ _ _ _ w xs ys hx
        ((Beta.Model.eval_neg _ _ _).trans (not_congr h1))
        ((Beta.Model.eval_neg _ _ _).trans (not_congr h2)))).trans ?_)
      simp only [Kripke.eval]
      tauto
  | @bubble n m c r d ih =>
    exact rep.eval_bubble c r d w xs ys hx fun v => ih v _ ys (by simp; omega) hy
  | @bubbleOp n m c r d ih =>
    have key := rep.eval_bubble .white r d w ys xs hy fun v => ih v _ xs (by simp; omega) hx
    have hb := Beta.Model.eval_bend (M := M) (n := m) (k := S.agents r + n)
      (reach r d.translate.neg).neg.op (xs.map rep.iD) (rep.iW w) (ys.map rep.iD)
      (by simpa using hx) (by simpa using hy)
    rw [Beta.Model.eval_op] at hb
    cases c
    · exact hb.trans key
    · exact (Beta.Model.eval_neg _ _ _).trans (not_congr (hb.trans key))

end Represents

/-! ## The two models -/

namespace Kripke

/-- The model of beta of a Kripke model: the disjoint union of its worlds and
its individuals. -/
def model (K : Kripke S) : Beta.Model S.world where
  X := K.W ⊕ K.D
  R
    | .box R, xs, ys => ∃ as w bs,
        xs = as.map .inr ++ [.inl w] ∧ ys = bs.map .inr ∧ K.I w R as bs
    | .rel r, xs, ys => ∃ as w v,
        xs = as.map .inr ++ [.inl w] ∧ ys = [.inl v] ∧ K.R r w as v
    | .world, xs, _ => ∃ w, xs = [.inl w]

/-- Every Kripke model is represented by its model of beta. -/
def represents (K : Kripke S) : Represents K K.model where
  iW := .inl
  iD := .inr
  iD_inj := Sum.inr_injective
  world x := ⟨fun ⟨w, h⟩ => ⟨w, (List.cons.inj h).1.symm⟩, fun ⟨w, h⟩ => ⟨w, by subst h; rfl⟩⟩
  ind x := by
    cases x with
    | inl w => exact ⟨fun h => (h ⟨w, rfl⟩).elim, fun ⟨a, h⟩ => by cases h⟩
    | inr a => exact ⟨fun _ => ⟨a, rfl⟩, fun _ ⟨w, h⟩ => by cases (List.cons.inj h).1⟩
  rel r w as v := ⟨fun ⟨as', w', v', h, h', hr⟩ => by
    obtain ⟨h1, h2⟩ := List.append_inj' h rfl
    obtain rfl := List.map_injective_iff.2 Sum.inr_injective h1
    obtain rfl : w = w' := Sum.inl.inj (List.cons.inj h2).1
    obtain rfl : v = v' := Sum.inl.inj (List.cons.inj h').1
    exact hr, fun h => ⟨as, w, v, rfl, rfl, h⟩⟩
  box w R xs ys := ⟨fun ⟨as, w', bs, h, h', hr⟩ => by
    obtain ⟨h1, h2⟩ := List.append_inj' h rfl
    obtain rfl := List.map_injective_iff.2 Sum.inr_injective h1
    obtain rfl := List.map_injective_iff.2 Sum.inr_injective h'
    obtain rfl : w = w' := Sum.inl.inj (List.cons.inj h2).1
    exact hr, fun h => ⟨xs, w, ys, rfl, rfl, h⟩⟩

/-- The Kripke model of a model of beta: its worlds are the elements the
predicate of the worlds holds of, its individuals the others. -/
def ofModel (M : Beta.Model S.world) : Kripke S where
  W := {x // M.R .world [x] []}
  D := {x // ¬ M.R .world [x] []}
  R r w as v := M.R (.rel r) (as.map Subtype.val ++ [w.1]) [v.1]
  I w R xs ys := M.R (.box R) (xs.map Subtype.val ++ [w.1]) (ys.map Subtype.val)

/-- Every model of beta represents its Kripke model. -/
def represents_ofModel (M : Beta.Model S.world) : Represents (ofModel M) M where
  iW := Subtype.val
  iD := Subtype.val
  iD_inj := Subtype.val_injective
  world x := ⟨fun h => ⟨⟨x, h⟩, rfl⟩, fun ⟨w, h⟩ => h ▸ w.2⟩
  ind x := ⟨fun h => ⟨⟨x, h⟩, rfl⟩, fun ⟨a, h⟩ => h ▸ a.2⟩
  rel _ _ _ _ := Iff.rfl
  box _ _ _ _ := Iff.rfl

end Kripke

end DisCoLean.Peirce.Gamma
