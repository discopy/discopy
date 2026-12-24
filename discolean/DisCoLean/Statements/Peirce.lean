import DisCoLean.Peirce

/-!
# What is proved of Peirce's beta graphs

The diagrams of NPR, the calculus of neo-Peircean relations of Bonchi, Di
Giorgio, Haydon and Sobociński (arXiv:2505.05306), read as relations in
every model, the empty one included. Lean's NPR derives exactly the
inclusions that hold in every model (`soundness` and `completeness`),
proving the sentence parsed from `discopy.peirce.beta` (`headline`).
`Audit.lean` covers this file.
-/

namespace DisCoLean.Statements.Peirce

open _root_.DisCoLean.Peirce.Beta _root_.DisCoLean.Peirce.Beta.Diagram

variable {S : Signature} (M : Model S)

/-! ## Definitions -/

/-- The white structure reads as the relations of its names, the black as
their complements. -/
theorem eval_def (c : Colour) (R : S.Box) (xs ys : List M.X) :
    M.eval (wire c) xs ys = c.paint (∃ x, xs = [x] ∧ ys = [x])
    ∧ M.eval (copy c) xs ys = c.paint (∃ x, xs = [x] ∧ ys = [x, x])
    ∧ M.eval (discard c) xs ys = c.paint (∃ x, xs = [x] ∧ ys = [])
    ∧ M.eval (box c R) xs ys = c.paint (M.R R xs ys) := ⟨rfl, rfl, rfl, rfl⟩

/-- The white composition is the relational one, the black one its De
Morgan dual, the relative sum. -/
theorem eval_comp_def {n m k} (d : Diagram S n m) (e : Diagram S m k)
    (xs zs : List M.X) :
    M.eval (d ⨾ e) xs zs = (∃ ys, ys.length = m ∧ M.eval d xs ys ∧ M.eval e ys zs)
    ∧ M.eval (comp .black d e) xs zs
      = ∀ ys, ys.length = m → M.eval d xs ys ∨ M.eval e ys zs := ⟨rfl, rfl⟩

/-- Semantic inclusion: in every model, the empty one included. -/
theorem entails_def {n m} (d e : Diagram S n m) :
    (d ≦ e) = ∀ (M : Model S) (xs ys : List M.X), xs.length = n → ys.length = m →
      M.eval d xs ys → M.eval e xs ys := rfl

/-! ## Theorems -/

/-- A cut reads as the complement. -/
theorem eval_neg {n m} (d : Diagram S n m) (xs ys : List M.X) :
    M.eval d.neg xs ys ↔ ¬ M.eval d xs ys := Model.eval_neg d xs ys

/-- A box slides through a cup as its converse: the converse of a box is a
generator, and this law, with `Equation.converse_cap`, is what ties it to the
box. -/
theorem converse_cup (R : S.Box) :
    (box .white R ⊗ ids .white (S.cod R)) ⨾ cups .white (S.cod R)
      ≲ (ids .white (S.dom R) ⊗ converse .white R) ⨾ cups .white (S.dom R) :=
  .equation (.converse_cup R)

/-- A box slides through a cap as its converse, the mirror image of
`converse_cup`. -/
theorem converse_cap (R : S.Box) :
    caps .white (S.cod R) ⨾ (converse .white R ⊗ ids .white (S.cod R))
      ≲ caps .white (S.dom R) ⨾ (ids .white (S.dom R) ⊗ box .white R) :=
  .equation (.converse_cap R)

/-- Every diagram slides through a cup as its mirror image, in every model. -/
theorem eval_converse_cup {n m} (d : Diagram S n m) (xs ys : List M.X)
    (hx : xs.length = n + m) (hy : ys.length = 0) :
    M.eval ((d ⊗ ids .white m) ⨾ cups .white m) xs ys
      ↔ M.eval ((ids .white n ⊗ d.op) ⨾ cups .white n) xs ys :=
  Soundness.eval_converse_cup M d xs ys hx hy

/-- A proposition is its converse: a box of no wire and its converse derive
each other, which the laws with `box_unit` alone do not derive. -/
theorem prop_converse (R : S.Box) (hd : S.dom R = 0) (hc : S.cod R = 0) :
    (box .white R).cast hd hc ≲ (converse .white R).cast hc hd
      ∧ (converse .white R).cast hc hd ≲ (box .white R).cast hd hc :=
  _root_.DisCoLean.Peirce.Beta.prop_converse R hd hc

/-- What NPR derives holds in every model. -/
theorem soundness {n m} {d e : Diagram S n m} (h : d ≲ e) : d ≦ e :=
  _root_.DisCoLean.Peirce.Beta.soundness h

/-- A box of either colour is left linear adjoint to the cut of its converse,
and its converse to the cut of the box: axioms of a box only, the four of
Fig. 6 of arXiv:2505.05306 with their cuts. -/
theorem box_unit (c : Colour) (R : S.Box) :
    ids .white (S.dom R) ≲ comp .black (box c R) (converse c.swap R)
    ∧ ids .white (S.cod R) ≲ comp .black (converse c R) (box c.swap R) :=
  ⟨.inequation (.box_unit c R), .inequation (.converse_unit c R)⟩

/-- Every diagram is left linear adjoint to the cut of its mirror image, by
induction on the diagram from the axioms of the generators. -/
theorem linear_adjoint {n m} (d : Diagram S n m) : ids .white n ≲ comp .black d d.op.neg :=
  _root_.DisCoLean.Peirce.Beta.linear_adjoint d

/-- Residuation, Lemma 5.7 of arXiv:2505.05306: an inclusion is a unit, the
mirror image inside a cut being the linear adjoint. -/
theorem residuation {n m} {d e : Diagram S n m} :
    d ≲ e ↔ ids .white n ≲ comp .black e d.op.neg :=
  _root_.DisCoLean.Peirce.Beta.residuation

/-- The mirror image is monotone. -/
theorem derives_op {n m} {d e : Diagram S n m} (h : d ≲ e) : d.op ≲ e.op := h.op

/-- A map, a total and single-valued relation, goes through a cut,
Proposition 6.5 of arXiv:2505.05306. -/
theorem map_comp_neg {n m k} {f : Diagram S n m} (total : ids .white n ≲ f ⨾ f.op)
    (single_valued : f.op ⨾ f ≲ ids .white m) (d : Diagram S m k) :
    (f ⨾ d).neg ≲ f ⨾ d.neg ∧ f ⨾ d.neg ≲ (f ⨾ d).neg :=
  IsMap.comp_neg ⟨total, single_valued⟩ d

/-- Copying `n` wires is a map: total and single-valued, its mirror image
merging them. -/
theorem copies_map (n : ℕ) :
    (ids .white n : Diagram S n n) ≲ copies .white n ⨾ merges .white n
      ∧ (merges .white n ⨾ copies .white n : Diagram S (n + n) (n + n)) ≲ ids .white (n + n) :=
  ⟨(IsMap.copies n).total, (IsMap.copies n).single_valued⟩

/-- A map commutes with copying, Proposition 4.4 of arXiv:2505.05306, where
any relation only goes one way, `Inequation.copying`. -/
theorem map_comp_copies {n m} {f : Diagram S n m} (total : ids .white n ≲ f ⨾ f.op)
    (single_valued : f.op ⨾ f ≲ ids .white m) :
    copies .white n ⨾ (f ⊗ f) ≲ f ⨾ copies .white m :=
  (IsMap.comp_copies ⟨total, single_valued⟩).2

/-- Copying `n` wires then discarding the second copy is the identity, by
induction from the law on one wire. -/
theorem copies_discards (n : ℕ) :
    copies .white n ⨾ (ids .white n ⊗ discards .white n) ≲ (ids .white n : Diagram S n n)
      ∧ (ids .white n : Diagram S n n) ≲ copies .white n ⨾ (ids .white n ⊗ discards .white n) :=
  _root_.DisCoLean.Peirce.Beta.copies_discards n

/-- The `i`-th of `n` wires: the last one, or one of the others. -/
theorem proj_def (n : ℕ) (j : Fin n) :
    (proj (n + 1) (Fin.last n) : Diagram S (n + 1) 1) = discards .white n ⊗ wire .white
      ∧ (proj (n + 1) j.castSucc : Diagram S (n + 1) 1)
        = (ids .white n ⊗ discard .white) ⨾ proj n j :=
  ⟨proj_last n, proj_castSucc n j⟩

/-- A map into `n` wires is the tuple of its projections: a map whose
projections are in those of another is in it, the maps forming a cartesian
category, Proposition 4.4 of arXiv:2505.05306. -/
theorem map_ext {n k} {h h' : Diagram S k n} (total : ids .white k ≲ h ⨾ h.op)
    (single_valued : h.op ⨾ h ≲ ids .white n) (total' : ids .white k ≲ h' ⨾ h'.op)
    (single_valued' : h'.op ⨾ h' ≲ ids .white n)
    (hp : ∀ i, h ⨾ proj n i ≲ h' ⨾ proj n i) : h ≲ h' :=
  have hh : IsMap h := ⟨total, single_valued⟩
  have hh' : IsMap h' := ⟨total', single_valued'⟩
  (hh.ext hh' fun i =>
    (hh.comp (IsMap.proj n i)).eqv_of_le (hh'.comp (IsMap.proj n i)) (hp i)).1

/-- The first `n` and the last `m` of `n + m` wires: an identity beside a
discard. -/
theorem fst_snd_def (n m : ℕ) :
    (fst n m : Diagram S (n + m) n) = ids .white n ⊗ discards .white m
      ∧ (snd n m : Diagram S (n + m) m)
        = (discards .white n ⊗ ids .white m).cast rfl (Nat.zero_add m) := ⟨rfl, rfl⟩

/-- `n + m` wires are the product of `n` wires and `m`: copying them, then
the first `n` of one copy and the last `m` of the other, is the identity. -/
theorem wires_product (n m : ℕ) :
    copies .white (n + m) ⨾ (fst n m ⊗ snd n m)
        ≲ (ids .white (n + m) : Diagram S (n + m) (n + m))
      ∧ (ids .white (n + m) : Diagram S (n + m) (n + m))
        ≲ copies .white (n + m) ⨾ (fst n m ⊗ snd n m) :=
  copies_fst_snd n m

/-- The conjunction of two relations is their meet. -/
theorem conj_meet {n m} (a b c : Diagram S n m) : c ≲ conj a b ↔ c ≲ a ∧ c ≲ b :=
  ⟨fun h => ⟨h.trans (conj_le_left a b), h.trans (conj_le_right a b)⟩,
    fun h => le_conj h.1 h.2⟩

/-- The white composition has both residuals, the black composition with the
linear adjoint `d.op.neg`: Lemma 6.9 of arXiv:2505.05306. -/
theorem residuals {n m k} (a : Diagram S n m) (b : Diagram S m k) (c : Diagram S n k) :
    (a ⨾ b ≲ c ↔ b ≲ a.op.neg ⨟ c) ∧ (a ⨾ b ≲ c ↔ a ≲ c ⨟ b.op.neg) :=
  ⟨left_residual, right_residual⟩

/-- The guard of a predicate, the coreflexive of the wires it holds of, and
the domain of a relation. -/
theorem guard_dom_def {n m} (p : Diagram S n 0) (r : Diagram S n m) :
    guard p = copies .white n ⨾ (ids .white n ⊗ p) ∧ r.dom = r ⨾ discards .white m :=
  ⟨rfl, rfl⟩

/-- A guard is the greatest coreflexive of its domain. -/
theorem guard_greatest {n} (p : Diagram S n 0) (c : Diagram S n n) :
    guard p ≲ ids .white n ∧ (guard p).dom ≲ p
      ∧ (c ≲ ids .white n → c.dom ≲ p → c ≲ guard p) :=
  ⟨guard_le_ids p, (dom_guard p).1, le_guard⟩

/-- The guard of a conjunction is the composite of the guards: the guards of
the predicates of `n` wires are a semilattice under composition. -/
theorem guard_conj_eqv {n} (p q : Diagram S n 0) :
    guard (conj p q) ≲ guard p ⨾ guard q ∧ guard p ⨾ guard q ≲ guard (conj p q) :=
  guard_conj p q

/-- The cup of `n` wires is the equality of two tuples: the greatest predicate
of `n + n` wires under which the first `n` are the last `n`. The Frobenius law
is an axiom of one wire only, `Equation.frobenius_law`. -/
theorem cups_equality {n} (p : Diagram S (n + n) 0) :
    p ≲ cups .white n ↔ guard p ⨾ fst n n ≲ snd n n :=
  ⟨fun h => (Derives.comp_left .white (Derives.guard h) _).trans (leibniz n), le_cups⟩

/-- The cup is symmetric: the twist, the last `n` wires then the first `n`,
leaves it as it is. -/
theorem cups_symmetric (n : ℕ) :
    (twist n : Diagram S (n + n) (n + n)) = pair (snd n n) (fst n n)
      ∧ (twist n ⨾ cups .white n : Diagram S (n + n) 0) ≲ cups .white n
      ∧ (cups .white n : Diagram S (n + n) 0) ≲ twist n ⨾ cups .white n :=
  ⟨rfl, twist_cups n⟩

/-- The merge of `n` wires is a projection guarded by the cup, the Frobenius
law of `n` wires. -/
theorem merges_guard (n : ℕ) :
    (merges .white n : Diagram S (n + n) n) ≲ guard (cups .white n) ⨾ fst n n
      ∧ guard (cups .white n) ⨾ fst n n ≲ (merges .white n : Diagram S (n + n) n) :=
  merges_eqv_guard n

/-- Two maps agree under a predicate exactly when the predicate is in their
equality, the pair of the two in a cup. -/
theorem maps_agree_iff {k m} (p : Diagram S k 0) {f g : Diagram S k m} (hf : IsMap f)
    (hg : IsMap g) : guard p ⨾ g ≲ f ↔ p ≲ pair f g ⨾ cups .white m :=
  guard_comp_le_iff hf hg

/-- The graph of a relation: a map `l` is in a relation `r` under a predicate
exactly when the predicate is in their equality, the pair of the two in a cup. -/
theorem graph {N m} (p : Diagram S N 0) (r : Diagram S N m) {l : Diagram S N m}
    (hl : IsMap l) : p ≲ pair r l ⨾ cups .white m ↔ guard p ⨾ l ≲ r :=
  le_pair_cups_iff hl

/-- A relation below a map is the map guarded by the domain of the relation,
and a coreflexive is the guard of its domain. -/
theorem below_map {N m} {s l : Diagram S N m} (hl : IsMap l) (h : s ≲ l) :
    s ≲ guard s.dom ⨾ l ∧ guard s.dom ⨾ l ≲ s :=
  eqv_guard_dom_comp hl h

/-- The converse law of a diagram, with maps: under a predicate of a context,
a tuple `l` is in the image of a tuple `k` by the diagram exactly when `k` is
in the image of `l` by its mirror image. -/
theorem converse_def {n m} (d : Diagram S n m) :
    Converse d ↔ ∀ {N : ℕ} (p : Diagram S N 0) {k : Diagram S N n} {l : Diagram S N m},
      IsMap k → IsMap l → (guard p ⨾ l ≲ k ⨾ d ↔ guard p ⨾ k ≲ l ⨾ d.op) :=
  ⟨fun h => h.iff, fun h => ⟨h⟩⟩

/-- A diagram has the converse law exactly when it slides through the cup as
its mirror image, which is how `Equation.converse_cup` states it for a box. -/
theorem converse_iff_cups {n m} (d : Diagram S n m) :
    Converse d ↔ ((d ⊗ ids .white m) ⨾ cups .white m ≲ (ids .white n ⊗ d.op) ⨾ cups .white n
      ∧ (ids .white n ⊗ d.op) ⨾ cups .white n ≲ (d ⊗ ids .white m) ⨾ cups .white m) :=
  ⟨Converse.slides, Slides.converse⟩

/-- A map and a box have the converse law, and the mirror image, the white
composition and the white tensor keep it. -/
theorem converse_white {n m k n' m'} (R : S.Box) {f d : Diagram S n m} {e : Diagram S m k}
    {e' : Diagram S n' m'} (hf : IsMap f) (hd : Converse d) (he : Converse e)
    (he' : Converse e') :
    Converse f ∧ Converse (box .white R : Diagram S _ _) ∧ Converse d.op ∧ Converse (d ⨾ e)
      ∧ Converse (d ⊗ e') :=
  ⟨hf.converse, (Slides.box R).converse, hd.op, (hd.slides.comp he.slides).converse,
    hd.tensor he'⟩

/-- Every diagram has the converse law once a cut keeps it. -/
theorem converse_of_cut
    (hneg : ∀ {n m : ℕ} (d : Diagram S n m), Converse d → Converse d.neg) {n m : ℕ}
    (d : Diagram S n m) : Converse d :=
  converse_of_neg hneg d

/-- A map moves from before a cut to the other side as its own cut. -/
theorem statement_le_comp_neg_iff {K n m} {k : Diagram S K n} (hk : IsMap k)
    {a : Diagram S K m} {d : Diagram S n m} : a ≲ k ⨾ d.neg ↔ a ⨾ d.op ≲ k.neg :=
  hk.le_comp_neg_iff

/-- The two laws of equality the cut case of the converse law needs: a
predicate under which a map is in its own cut is false, and a relation whose
equality with a map is false is in the cut of the map. -/
theorem statement_equality_laws :
    (Irreflexive S ↔ ∀ {K m : ℕ} (q : Diagram S K 0) {k : Diagram S K m}, IsMap k →
      guard q ⨾ k ≲ k.neg → q ≲ (discards .white K).neg)
    ∧ (Decided S ↔ ∀ {K m : ℕ} (r : Diagram S K m) {l : Diagram S K m}, IsMap l →
      pair r l ⨾ cups .white m ≲ (discards .white K).neg → r ≲ l.neg) :=
  ⟨Iff.rfl, Iff.rfl⟩

/-- A cut keeps the converse law, and so every diagram has it, once equality
is irreflexive and decided. -/
theorem statement_converse_of_equality (hi : Irreflexive S) (hd : Decided S) {n m : ℕ}
    (d : Diagram S n m) : (Converse d → Converse d.neg) ∧ Converse d :=
  ⟨fun h => h.neg hi hd, converse_of_equality hi hd d⟩

/-- The two laws of equality hold, the two halves of one: a relation of `n`
wires never relates a tuple to itself exactly when it is in the black
identity. -/
theorem statement_equality {n : ℕ} (W : Diagram S n n) :
    (pair W (ids .white n) ⨾ cups .white n ≲ (discards .white n).neg ↔ W ≲ ids .black n)
    ∧ Irreflexive S ∧ Decided S :=
  ⟨pair_ids_cups_le_iff, irreflexive, decided⟩

/-- Every diagram has the converse law, with maps and with cups. -/
theorem statement_converse_law {n m : ℕ} (d : Diagram S n m) : Converse d ∧ Slides d :=
  ⟨converse_law d, slides_law d⟩

/-- The cut is the complement: a relation is in the cut of another exactly
when their equality is false, two predicates are disjoint exactly when one is
in the cut of the other, and a map is in the cut of a relation exactly when
it is not in the relation. -/
theorem statement_complement {n m : ℕ} (a b : Diagram S n m) (p q : Diagram S n 0)
    {l : Diagram S n m} (hl : IsMap l) :
    (a ≲ b.neg ↔ pair a b ⨾ cups .white m ≲ (discards .white n).neg)
    ∧ (conj p q ≲ (discards .white n).neg ↔ p ≲ q.neg)
    ∧ pair a.neg l ⨾ cups .white m ≋ (pair a l ⨾ cups .white m).neg :=
  ⟨le_neg_iff, conj_le_false_iff, pair_neg_cups a hl⟩

/-- A map before predicates is a substitution: it keeps the conjunction and
the false predicate. -/
theorem statement_substitution {k n : ℕ} {f : Diagram S k n} (hf : IsMap f)
    (p q : Diagram S n 0) :
    f ⨾ conj p q ≋ conj (f ⨾ p) (f ⨾ q)
    ∧ f ⨾ (discards .white n).neg ≋ (discards .white k).neg :=
  ⟨hf.comp_conj p q, hf.comp_false⟩

/-- The renaming along a function of variables is the tuple of the variables
it picks, a map, and renamings compose as their functions do. -/
theorem statement_renamings {M N n : ℕ} (g : Fin N → Fin M) (f : Fin n → Fin N) (i : Fin n) :
    (ren f : Diagram S N n) = tuple n (fun i => proj N (f i))
    ∧ IsMap (ren f : Diagram S N n)
    ∧ (ren f ⨾ proj n i : Diagram S N 1) ≋ proj N (f i)
    ∧ (ren g ⨾ ren f : Diagram S M n) ≋ ren (g ∘ f) :=
  ⟨rfl, IsMap.ren f, ren_proj f i, ren_comp g f⟩

/-- The projections of a product, a pair of renamings, the identity and the
copy are renamings. -/
theorem statement_renamings_of {N n m : ℕ} (f : Fin n → Fin N) (g : Fin m → Fin N) :
    (fst n m : Diagram S (n + m) n) ≋ ren (Fin.castAdd m)
    ∧ (snd n m : Diagram S (n + m) m) ≋ ren (Fin.natAdd n)
    ∧ (pair (ren f) (ren g) : Diagram S N (n + m)) ≋ ren (Fin.append f g)
    ∧ (ren id : Diagram S n n) ≋ ids .white n
    ∧ (copies .white n : Diagram S n (n + n)) ≋ ren (Fin.append id id) :=
  ⟨fst_eqv_ren n m, snd_eqv_ren n m, pair_ren f g, ren_id n, copies_eqv_ren n⟩

/-- Tabulation: a relation is recovered from its graph, the predicate of the
pairs it relates, and its domain is the graph with the last wires hidden. -/
theorem statement_tabulation {N j : ℕ} (s : Diagram S N j) :
    s.graph = (s ⊗ ids .white j) ⨾ cups .white j
    ∧ ((fst N j).op ⨾ guard s.graph) ⨾ snd N j ≋ s
    ∧ (fst N j).op ⨾ s.graph ≋ s.dom :=
  ⟨rfl, tabulation s, exists_graph_eqv_dom s⟩

/-- The graph of a cut is the cut of the graph, the graph of a mirror image
is the graph with its sides exchanged, and a composition relates two relations
exactly when some tuple is related to the first by its first part and to the
second by the mirror image of its second part. -/
theorem statement_graphs {N n j m : ℕ} (d : Diagram S n m) (k : Diagram S N n)
    (l : Diagram S N m) (c : Diagram S n j) (c' : Diagram S j m) :
    d.neg.graph ≋ d.graph.neg
    ∧ pair (snd n m) (fst n m) ⨾ d.op.graph ≋ d.graph
    ∧ pair (k ⨾ (c ⨾ c')) l ⨾ cups .white m ≋ (conj (k ⨾ c) (l ⨾ c'.op)).dom :=
  ⟨graph_neg d, graph_op d, pair_comp_cups_eqv_dom k l c c'⟩

/-- The graph of a tensor is the conjunction of the graphs of its two parts,
each on its own wires. -/
theorem statement_graph_tensor {n m n' m' : ℕ} (d : Diagram S n m) (e : Diagram S n' m') :
    (d ⊗ e).graph
      ≋ conj (pair ((fst (n + n') (m + m') ⨾ fst n n') ⨾ d) (snd (n + n') (m + m') ⨾ fst m m')
            ⨾ cups .white m)
          (pair ((fst (n + n') (m + m') ⨾ snd n n') ⨾ e) (snd (n + n') (m + m') ⨾ snd m m')
            ⨾ cups .white m') :=
  graph_tensor d e

/-- What holds in a Henkin theory reads each constructor of a diagram as a
model does: a cut as a negation, a mirror image as an exchange, a tensor as a
conjunction, and a composition as an existential over tuples of variables. -/
theorem statement_henkin (T : Henkin S) {n j m n' m' : ℕ} (c : Diagram S n j)
    (c' : Diagram S j m) (d : Diagram S n m) (e : Diagram S n' m') (x : Fin n → T.V)
    (y : Fin m → T.V) (u : Fin (n + n') → T.V) (v : Fin (m + m') → T.V) :
    (T.Holds d x y ↔ T.mem (Fin.append x y) d.graph)
    ∧ (T.Holds d.neg x y ↔ ¬ T.Holds d x y)
    ∧ (T.Holds d.op y x ↔ T.Holds d x y)
    ∧ (T.Holds (d ⊗ e) u v ↔ T.Holds d (u ∘ Fin.castAdd n') (v ∘ Fin.castAdd m')
      ∧ T.Holds e (u ∘ Fin.natAdd n) (v ∘ Fin.natAdd m))
    ∧ (T.Holds (c ⨾ c') x y ↔ ∃ z : Fin j → T.V, T.Holds c x z ∧ T.Holds c' z y) :=
  ⟨Iff.rfl, T.holds_neg d x y, T.holds_op d x y, T.holds_tensor d e u v, T.holds_comp c c' x y⟩

/-- A renaming holds exactly when the variables it picks are equal to those
on the other side, for the equality of the theory, an equivalence. -/
theorem statement_henkin_eq (T : Henkin S) {n m : ℕ} (g : Fin m → Fin n) (x : Fin n → T.V)
    (y : Fin m → T.V) :
    (T.Holds (ren g) x y ↔ ∀ i, T.Eq (x (g i)) (y i)) ∧ Equivalence T.Eq :=
  ⟨T.holds_ren g x y, ⟨T.eq_refl, T.eq_symm, T.eq_trans⟩⟩

/-- The model of a Henkin theory: its variables up to its equality, a box
relating two lists of classes when it holds of variables in them. -/
theorem statement_term_model (T : Henkin S) (r : S.Box) (a b : T.V)
    (xs ys : List (Quotient T.setoid)) {n : ℕ} (x : Fin n → T.V) :
    T.model.X = Quotient T.setoid
    ∧ (Quotient.mk T.setoid a = Quotient.mk T.setoid b ↔ T.Eq a b)
    ∧ T.cls x = List.ofFn (fun i => Quotient.mk T.setoid (x i))
    ∧ (T.model.R r xs ys ↔ ∃ (u : Fin (S.dom r) → T.V) (v : Fin (S.cod r) → T.V),
      xs = T.cls u ∧ ys = T.cls v ∧ T.Holds (box .white r) u v) :=
  ⟨rfl, T.mk_eq_iff, rfl, Iff.rfl⟩

/-- The truth lemma, Proposition 8.4 of arXiv:2505.05306: a diagram reads in
the model of a Henkin theory as what holds in the theory. -/
theorem statement_truth (T : Henkin S) {n m : ℕ} (c : Diagram S n m) (x : Fin n → T.V)
    (y : Fin m → T.V) : T.model.eval c (T.cls x) (T.cls y) ↔ T.Holds c x y :=
  T.eval_iff c x y

/-- The diagrams of a countable signature are countable: a diagram is its
shape, the tree of its constructors. -/
theorem statement_countable [Countable S.Box] {n m n' m' : ℕ} (d : Diagram S n m)
    (d' : Diagram S n' m') :
    Countable (Diagram S n m) ∧ (d.shape = d'.shape → n = n' ∧ m = m' ∧ HEq d d') :=
  ⟨inferInstance, d.shape_inj d'⟩

/-- Every consistent predicate of a countable signature, one that does not
derive the false predicate, holds in a Henkin theory, of some tuple of its
variables: Theorem 8.13 of arXiv:2505.05306. -/
theorem statement_exists_henkin [Countable S.Box] {n : ℕ} {p : Diagram S n 0}
    (hp : ¬ p ≲ (discards .white n).neg) : ∃ (T : Henkin S) (x : Fin n → T.V), T.mem x p :=
  exists_henkin hp

/-- Completeness for a countable signature: every semantic inclusion of
diagrams is derivable. -/
theorem statement_complete_of_countable [Countable S.Box] {n m : ℕ} (d e : Diagram S n m)
    (h : d ≦ e) : d ≲ e :=
  complete_of_countable d e h

/-- A diagram of some of the boxes is a diagram of all of them: what these
boxes derive all the boxes do, and a model of these boxes, extended by
relating nothing with the others, reads the diagram as it did. -/
theorem statement_incl {P : S.Box → Prop} (N : Model (S.sub P)) {n m : ℕ}
    {d e : Diagram (S.sub P) n m} (xs ys : List N.X) :
    (d ≲ e → d.incl ≲ e.incl) ∧ (N.extend.eval d.incl xs ys ↔ N.eval d xs ys) :=
  ⟨Derives.incl, N.eval_incl d xs ys⟩

/-- **Completeness**: every semantic inclusion of diagrams is derivable,
Gödel's completeness theorem for the calculus of neo-Peircean relations,
section 8 of arXiv:2505.05306. -/
theorem completeness {n m : ℕ} (d e : Diagram S n m) (h : d ≦ e) : d ≲ e :=
  _root_.DisCoLean.Peirce.Beta.complete d e h

/-! ## The headline

*Diagrams are a sound and complete axiomatisation of first-order logic*, the
headline of `discopy.peirce.beta`, as Bobcat parses it and
`discopy.montague.Lexicon` reads it, its individuals the calculi on diagrams
and its words defined below. `test/peirce/beta.py` checks that `Headline` is
what the pipeline prints, word for word. -/

/-- A calculus on diagrams: what it derives between diagrams of one type. -/
def Calculus (S : Signature) : Type :=
  ∀ n m : ℕ, Diagram S n m → Diagram S n m → Prop

/-- NPR's derivations, *diagrams*. -/
def Diagrams (c : Calculus S) : Prop := c = fun _ _ d e => d ≲ e

/-- Inclusion in every model, the empty one included: the consequence of
first-order logic on diagrams, *first-order*. -/
def «first-order» (c : Calculus S) : Prop := c = fun _ _ d e => d ≦ e

/-- A logic is a calculus: the word restricts nothing. -/
def logic (_ : Calculus S) : Prop := True

/-- *Of* marks the noun phrase it takes and adds nothing. -/
def «of» (Q : (Calculus S → Prop) → Prop) : (Calculus S → Prop) → Prop := Q

/-- A calculus derives only what holds in every model, *sound*. -/
def sound (c : Calculus S) : Prop :=
  ∀ n m (d e : Diagram S n m), c n m d e → d ≦ e

/-- A calculus derives all that holds in every model, *complete*. -/
def complete (c : Calculus S) : Prop :=
  ∀ n m (d e : Diagram S n m), d ≦ e → c n m d e

/-- An axiomatisation of the logic of a noun phrase derives what it does. -/
def axiomatisation (Q : (Calculus S → Prop) → Prop) (c : Calculus S) : Prop :=
  Q fun l => c = l

/-- Diagrams are a sound and complete axiomatisation of first-order logic. -/
def Headline (S : Signature) : Prop :=
  ∃ y : Calculus S, Diagrams y ∧ (∃ y_ : Calculus S, ((sound y_ ∧
    axiomatisation (of (fun Q : (Calculus S → Prop) => ∃ y : Calculus S,
    («first-order» y ∧ logic y) ∧ Q y)) y_) ∧ complete y_ ∧ axiomatisation (of
    (fun Q : (Calculus S → Prop) => ∃ y : Calculus S, («first-order» y ∧ logic
    y) ∧ Q y)) y_) ∧ y = y_)

/-- The headline says completeness and no more: soundness proves the rest.
The adjectives are redundant: `ax` identifies an axiomatisation with the
semantic calculus, so the forward proof uses neither adjective. -/
theorem headline_iff_complete :
    Headline S ↔ ∀ {n m} (d e : Diagram S n m), d ≦ e → d ≲ e := by
  have ax : ∀ c : Calculus S, axiomatisation («of» fun Q => ∃ y : Calculus S,
      («first-order» y ∧ logic y) ∧ Q y) c ↔ c = fun _ _ d e => d ≦ e := by
    intro c
    simp only [axiomatisation, «of», «first-order», logic, and_true]
    exact ⟨fun ⟨_, h, h'⟩ => h' ▸ h, fun h => ⟨_, h, rfl⟩⟩
  simp only [Headline, ax, Diagrams]
  constructor
  · rintro ⟨y, rfl, y', ⟨⟨-, h⟩, -, -⟩, h'⟩ n m d e he
    have := congrFun (congrFun (congrFun (congrFun h' n) m) d) e
    rw [this, h]; exact he
  · intro h
    have eq : (fun _ _ d e => d ≲ e : Calculus S) = fun _ _ d e => d ≦ e := by
      funext n m d e; exact propext ⟨soundness, h d e⟩
    refine ⟨_, rfl, _, ⟨⟨fun _ _ _ _ => soundness, eq⟩,
      fun _ _ d e => h d e, eq⟩, rfl⟩

/-- **Diagrams are a sound and complete axiomatisation of first-order
logic.** -/
theorem headline : Headline S := headline_iff_complete.2 completeness

/-- Half of the headline: NPR's derivations are sound. -/
theorem diagrams_are_sound : sound (S := S) fun _ _ d e => d ≲ e :=
  fun _ _ _ _ => soundness

end DisCoLean.Statements.Peirce
