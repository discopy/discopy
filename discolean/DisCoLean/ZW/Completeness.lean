import DisCoLean.ZW.Controlled
import DisCoLean.ZW.Universality

/-!
# The completeness of the ZW calculus, from the closure of its normal forms

Theorem 5.27 of arXiv:1709.08086 reduced to one statement. Up to the rules,
every diagram is a composite of layers, a generator with wires on its left and
on its right (`layered_mk`). A morphism is in normal form (`NF`) when it is a
controlled state plugged with `|1⟩` whose last outputs are bent to inputs, the
shape of `Diagram.nf`. A layer slides under the bending caps, so the diagrams
are all in normal form as soon as the states in normal form are closed under
a generator applied at any position: this is `Closure`, a proposition and not
an axiom, and `complete_of_closure` proves the completeness from it. Soundness
says which matrix the normal form is that of, so no proof here computes with
vectors.
-/

namespace DisCoLean.ZW

universe u

open CategoryTheory

variable {R : Type u} [CommRing R]

namespace Hom

variable {i j k l p q N K I J : ℕ}

/-- A morphism with `a` wires on its left and `b` on its right. -/
def layer (a : ℕ) (x : Hom R i j) (b : ℕ) (hI : I = a + i) (hJ : J = a + j) (h1 : N = I + b)
    (h2 : K = J + b) : Hom R N K :=
  tensor (tensor (idn a) x hI hJ) (idn b) h1 h2

/-- Wires on the left of a layer make a layer. -/
theorem whiskerLeft_layer (e a : ℕ) (x : Hom R i j) (b : ℕ) (hI : I = a + i) (hJ : J = a + j)
    (h1 : N = I + b) (h2 : K = J + b) {N' K' : ℕ} (hn : N' = e + N) (hk : K' = e + K) :
    tensor (idn e) (layer a x b hI hJ h1 h2) hn hk
      = layer (e + a) x b (I := e + I) (J := e + J) (by omega) (by omega) (by omega) (by omega) := by
  unfold layer
  rw [tensor_assoc' (idn e) (tensor (idn a) x hI hJ) (idn b) h1 h2 hn hk,
    tensor_assoc' (idn e) (idn a) x hI hJ rfl rfl, tensor_id rfl]

/-- Wires on the right of a layer make a layer. -/
theorem whiskerRight_layer (e a : ℕ) (x : Hom R i j) (b : ℕ) (hI : I = a + i) (hJ : J = a + j)
    (h1 : N = I + b) (h2 : K = J + b) {N' K' : ℕ} (hn : N' = N + e) (hk : K' = K + e) :
    tensor (layer a x b hI hJ h1 h2) (idn e) hn hk
      = layer a x (b + e) hI hJ (by omega) (by omega) := by
  unfold layer
  rw [tensor_assoc (tensor (idn a) x hI hJ) (idn b) (idn e) h1 h2 hn hk, tensor_id rfl]

/-- The morphisms that are a composite of layers of one generator each. -/
inductive Layered : {p q : ℕ} → Hom R p q → Prop
  | id (p : ℕ) : Layered (idn p)
  | step {p q k i j I J : ℕ} {d : Hom R p q} (hd : Layered d) (a b : ℕ) (g : Gen R i j)
      (hI : I = a + i) (hJ : J = a + j) (h1 : q = I + b) (h2 : k = J + b) :
      Layered (d ≫ layer a (mk (.gen g)) b hI hJ h1 h2)

/-- A composite of composites of layers is one. -/
theorem Layered.comp {x : Hom R p q} {y : Hom R q k} (hx : Layered x) (hy : Layered y) :
    Layered (x ≫ y) := by
  induction hy with
  | id => rw [Category.comp_id]; exact hx
  | step _ a b g hI hJ h1 h2 ih => rw [← Category.assoc]; exact ih.step a b g hI hJ h1 h2

/-- Wires on the left of a composite of layers make one. -/
theorem Layered.whiskerLeft (e : ℕ) {x : Hom R p q} (hx : Layered x) (hn : N = e + p)
    (hk : K = e + q) : Layered (tensor (idn e) x hn hk) := by
  induction hx generalizing N K with
  | id => subst hn hk; rw [tensor_id rfl]; exact .id _
  | step hd a b g hI hJ h1 h2 ih =>
    rw [← Category.id_comp (idn e), ← tensor_comp _ _ _ _ hn rfl hk, whiskerLeft_layer]
    exact (ih hn rfl).step _ _ _ _ _ _ _

/-- Wires on the right of a composite of layers make one. -/
theorem Layered.whiskerRight (e : ℕ) {x : Hom R p q} (hx : Layered x) (hn : N = p + e)
    (hk : K = q + e) : Layered (tensor x (idn e) hn hk) := by
  induction hx generalizing N K with
  | id => subst hn hk; rw [tensor_id rfl]; exact .id _
  | step hd a b g hI hJ h1 h2 ih =>
    rw [← Category.id_comp (idn e), ← tensor_comp _ _ _ _ hn rfl hk, whiskerRight_layer]
    exact (ih hn rfl).step _ _ _ _ _ _ _

/-- The tensor of two composites of layers is one. -/
theorem Layered.tensor {x : Hom R p q} {y : Hom R i j} (hx : Layered x) (hy : Layered y)
    (hn : N = p + i) (hk : K = q + j) : Layered (Hom.tensor x y hn hk) := by
  have h : Hom.tensor x y hn hk = Hom.tensor x (idn i) hn rfl ≫ Hom.tensor (idn q) y rfl hk := by
    rw [tensor_comp, Category.comp_id, Category.id_comp]
  rw [h]
  exact (hx.whiskerRight i hn rfl).comp (hy.whiskerLeft q rfl hk)

/-- Every diagram is a composite of layers, up to the rules. -/
theorem layered_mk : {p q : ℕ} → (d : Diagram R p q) → Layered (mk d)
  | _, _, .id p => .id p
  | _, _, .gen g => by
    have h : mk (.gen g) = idn _ ≫ layer 0 (mk (.gen g)) 0 (Nat.zero_add _).symm (Nat.zero_add _).symm
        rfl rfl := by
      unfold layer
      rw [Category.id_comp, tensor_unit, unit_tensor]
    rw [h]
    exact (Layered.id _).step 0 0 g _ _ _ _
  | _, _, .comp a b => (layered_mk a).comp (layered_mk b)
  | _, _, .tensor a b hn hm => (layered_mk a).tensor (layered_mk b) hn hm

/-- A state in normal form: a controlled state with its control plugged with
`|1⟩`. -/
def St {q : ℕ} (s : Hom R 0 q) : Prop := ∃ a : Hom R 1 q, Ctrl a ∧ s = one ≫ a

/-- The morphisms in normal form: a state in normal form with its last outputs
bent to inputs. -/
inductive NF : {p q : ℕ} → Hom R p q → Prop
  | state {q : ℕ} {s : Hom R 0 q} : St s → NF s
  | bend {p q : ℕ} {d : Hom R p (q + 1)} :
      NF d → NF (p := p + 1) (q := q) ((d ⊠ idn 1) ≫ (idn q ⊠ cap))

/-- A controlled state is that of a vector. -/
theorem Ctrl.exists_ctrl {q : ℕ} {a : Hom R 1 q} (h : Ctrl a) :
    ∃ v : Bits q → R, a = mk (Diagram.ctrl v) := by
  induction h with
  | zero r => exact ⟨fun _ => r, rfl⟩
  | succ _ _ iha ihb =>
    obtain ⟨v0, rfl⟩ := iha
    obtain ⟨v1, rfl⟩ := ihb
    refine ⟨fun x => bif x 0 then v1 (Fin.tail x) else v0 (Fin.tail x), ?_⟩
    rw [mk_ctrl_succ]
    simp only [Fin.cons_zero, Fin.tail_cons, Bool.cond_false, Bool.cond_true]

/-- A morphism in normal form is the normal form of a matrix. -/
theorem NF.exists_nf {p q : ℕ} {x : Hom R p q} (h : NF x) :
    ∃ M : Matrix (Bits q) (Bits p) R, x = mk (Diagram.nf M) := by
  induction h with
  | state hs =>
    obtain ⟨a, ha, rfl⟩ := hs
    obtain ⟨v, rfl⟩ := ha.exists_ctrl
    exact ⟨Matrix.of fun o _ => v o, rfl⟩
  | @bend p q d _ ih =>
    obtain ⟨M', rfl⟩ := ih
    refine ⟨Matrix.of fun o i => M' (o.append (Bits.right (n := p) (n' := 1) rfl i))
      (Bits.left (n := p) (n' := 1) rfl i), ?_⟩
    have hM : (Matrix.of fun (o : Bits (q + 1)) (i : Bits p) =>
        (Matrix.of fun (o : Bits q) (i : Bits (p + 1)) =>
          M' (o.append (Bits.right (n := p) (n' := 1) rfl i)) (Bits.left (n := p) (n' := 1) rfl i))
          (o.left rfl) (i.append (o.right rfl))) = M' := by
      ext o i
      simp
    show _ = mk ((Diagram.nf _ ⊗ Diagram.id 1) ⨾ (Diagram.id q ⊗ Diagram.cap))
    rw [hM]
    rfl

/-- The states in normal form are closed under a generator applied at any
position. -/
def ClosedUnder (g : Gen R i j) : Prop :=
  ∀ {N K I J : ℕ} (a b : ℕ) (hI : I = a + i) (hJ : J = a + j) (h1 : N = I + b) (h2 : K = J + b)
    {s : Hom R 0 N}, St s → St (s ≫ layer a (mk (.gen g)) b hI hJ h1 h2)

/-- The closure of the states in normal form under every generator applied at
any position: what is left to prove for the completeness of the calculus. -/
def Closure (R : Type u) [CommRing R] : Prop := ∀ {i j : ℕ} (g : Gen R i j), ClosedUnder g

/-- A layer after a morphism in normal form is in normal form. -/
theorem NF.comp_layer (H : Closure R) {p q : ℕ} {d : Hom R p q} (hd : NF d) :
    ∀ {K i j I J : ℕ} (g : Gen R i j) (a b : ℕ) (hI : I = a + i) (hJ : J = a + j)
      (h1 : q = I + b) (h2 : K = J + b), NF (d ≫ layer a (mk (.gen g)) b hI hJ h1 h2) := by
  induction hd with
  | state hs => intro K i j I J g a b hI hJ h1 h2; exact .state (H g a b hI hJ h1 h2 hs)
  | @bend p q d _ ih =>
    intro K i j I J g a b hI hJ h1 h2
    have key : ((d ⊠ idn 1) ≫ (idn q ⊠ cap)) ≫ layer a (mk (.gen g)) b hI hJ h1 h2
        = ((d ≫ layer a (mk (.gen g)) (b + 1) hI hJ (by omega) (by omega : K + 1 = J + (b + 1)))
            ⊠ idn 1) ≫ (idn K ⊠ cap) := by
      rw [Category.assoc, ← effect_slide_right cap (layer a (mk (.gen g)) b hI hJ h1 h2), id2,
        tensor_assoc' _ (idn 1) (idn 1), whiskerRight_comp_assoc, whiskerRight_layer]
    rw [key]
    exact .bend (ih g a (b + 1) hI hJ _ _)

/-- The identity is in normal form. -/
theorem NF.of_idn (H : Closure R) : (p : ℕ) → NF (Hom.idn p : Hom R p p)
  | 0 => .state ⟨label 1 ≫ discardZ, .zero 1, by rw [rng1, Category.id_comp, one_discardZ]⟩
  | p + 1 => by
    have h := (NF.of_idn H p).comp_layer H Gen.cup p 0 (I := p + 0) (J := p + 2) rfl rfl rfl rfl
    have hc : (mk (.gen .cup) : Hom R 0 2) = cup := rfl
    have key : (Hom.idn (p + 1) : Hom R (p + 1) (p + 1))
        = ((Hom.idn p ≫ layer p (mk (.gen .cup)) 0 (I := p + 0) (J := p + 2) rfl rfl rfl rfl)
            ⊠ Hom.idn 1) ≫ (Hom.idn (p + 1) ⊠ cap) := by
      unfold layer
      rw [Category.id_comp, tensor_unit, hc, tensor_assoc (Hom.idn p) cup (Hom.idn 1),
        ← tensor_id (i := p) (i' := 1) rfl, tensor_assoc (Hom.idn p) (Hom.idn 1) cap,
        whiskerLeft_comp, adjR]
    rw [key]
    exact .bend h

/-- A composite of layers is in normal form, when the states in normal form are
closed under the generators. -/
theorem NF.of_layered (H : Closure R) {p q : ℕ} {x : Hom R p q} (h : Layered x) : NF x := by
  induction h with
  | id => exact NF.of_idn H _
  | step _ a b g hI hJ h1 h2 ih => exact ih.comp_layer H g a b hI hJ h1 h2

/-- Every diagram is in normal form up to the rules, under the same
hypothesis. -/
theorem nf_mk (H : Closure R) {p q : ℕ} (d : Diagram R p q) : NF (mk d) :=
  NF.of_layered H (layered_mk d)

/-- Every diagram is its normal form up to the rules, under the same
hypothesis. -/
theorem mk_eq_nf (H : Closure R) {p q : ℕ} (d : Diagram R p q) :
    mk d = mk (Diagram.nf d.eval) := by
  obtain ⟨M, hM⟩ := (nf_mk H d).exists_nf
  have h := Eqv.sound (exact hM)
  rw [Diagram.eval_nf] at h
  rw [h]
  exact hM

end Hom

/-- The ZW calculus is complete when the states in normal form are closed under
the generators: two diagrams with the same matrix are then equal by the
rules. -/
theorem complete_of_closure (H : Hom.Closure R) {n m : ℕ} {a b : Diagram R n m}
    (h : a.eval = b.eval) : a ≈ b :=
  Hom.exact (by rw [Hom.mk_eq_nf H a, Hom.mk_eq_nf H b, h])

end DisCoLean.ZW
