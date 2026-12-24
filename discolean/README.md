# discolean

`discolean` is the Lake package of DisCoPy's Lean, built on
[Mathlib](https://github.com/leanprover-community/mathlib4): its library
`DisCoLean` holds the categories of [`discopy.abc`](../discopy/abc.py)
compiled to Lean, the proof that diagrams are the arrows of the free category
with each structure, one module of DisCoPy at a time, and the models of the
algorithms of [`discopy/egraph.py`](../discopy/egraph.py), linked to the Python
by a differential test, and the terms of `cat` and `monoidal`.

## Layout

The files mirror the modules of `discopy/`: `discopy/X.py` is
`DisCoLean/X.lean`, or the directory `DisCoLean/X/` with `DisCoLean/X.lean`
importing its parts, each named after the class it models, and the namespace
is the path, e.g. `DisCoLean.Monoidal.Diagram` in
`DisCoLean/Monoidal/Diagram.lean`. `Statements/X.lean` restates what is proved
of `X`, `Statements.lean` imports them all and `Audit.lean` checks them.
`ABC.lean` (generated), `Mathlib.lean`, `HalfBalanced.lean` and `Oracle.lean` have no Python module.

## Every balanced braided category admits a half-balancing after equivalence

[`HalfBalanced`](DisCoLean/HalfBalanced.lean) proves the laws of
[Enriquez §2.1](https://arxiv.org/abs/1009.2652) for any Mathlib braided
monoidal category with a natural invertible twist satisfying balancing.
No strictness, symmetry, duals or square roots of individual twists are needed.
The [statement](DisCoLean/Statements/HalfBalanced.lean) uses a concrete witness:
parenthesised signed words, including a unit. Evaluation `U` forgets signs
and tensors according to the brackets. Morphisms are exactly the maps between
evaluations, and every object has a positive singleton over it. Thus `U` is
a braided strong monoidal functor, an equivalence and twist-preserving.

Reversal switches signs and reverses each pair. The half-turn is the identity
on positive letters and the twist on negative ones. On a pair, braid first,
then turn the two factors. Conjugation by these maps defines a covariant
functor. Two turns compose to the twist, so its naturality gives **equality**
of the squared functor with the identity. Reversal takes the associator to
the inverse associator on reversed inputs (the direction forced by its
endpoints), by the hexagons and Yang–Baxter. It exchanges the unitors.
These laws make reversal a braided monoidal functor into Mathlib's
`MonoidalOpposite`, with identity tensor and unit comparisons.

For rigid inputs choose both duals as positive letters representing the
corresponding duals of the evaluation. The pairings, hence the mates, are
the original ones. If the twist commutes with right mates it still does so
on words. This is the ribbon claim. Reversal is neither the dual functor
nor required to preserve chosen duals strictly.

## A fixed Hopf algebra needs extra fibre data

[`Hopf`](DisCoLean/Hopf.lean) models part of [`discopy.hopf`](../discopy/hopf.py)
over a commutative semiring. Mathlib 4.35 supplies `HopfAlgebra`, group algebras,
tensor products and linear maps. [TauCeti at b1f62893](https://github.com/TauCetiProject/TauCeti/tree/b1f62893dc0edf54f08fcd82ee0a71ad9ed3fd70/TauCeti)
has `BalancedCategory`, `RibbonCategory`, `RMatrix` and antipode identities,
but uses Lean 4.37.0-rc2. We adapt its R-matrix fields and trivial example,
use its right-mate convention and state balancing componentwise (naturality
moves the twists past the double braid). Neither checkout supplied half-balancing.

An R-matrix gives an intertwining braid on the regular tensor square. A
**separate** ribbon unit satisfies the centrality, antipode and square tests
of `is_ribbon` as well as the counit and coproduct laws. Its inverse acts
naturally on modules and satisfies balancing on the regular tensor square.
For group algebras the trivial R-matrix admits the half-ribbon element 1.
There is no verification here of Python arrays, pivot search, doubles or the
full rigid braided category of finite representations.

**Fibre conjecture.** For finite-dimensional H over a field, let F be the
usual forgetful functor composed with evaluation. Seek natural linear
identifications `j_X : F(RX) ≅ F(X)` that cancel under double reversal and
on a tensor are the ordinary flip followed by `j_X ⊗ j_Y`, with identity
unit comparison. Conjecturally such identifications exist exactly for a
half-ribbon element for the prescribed ribbon data. Then `T_X = j_X F(h_X)`
descends along evaluation by naturality. Its tensor rule is `(T ⊗ T) R`,
where R here denotes the universal R-matrix, and its square acts by `v⁻¹`.
Taking `j` to be the inverse half-turn need not meet these requirements.

The [algebraic lemma](DisCoLean/Statements/Hopf.lean) starts with a
`Hopf.HalfTurn` on the left regular representation, a linear automorphism T
satisfying `T(a) = T(1) a`,
`Δ(T(1)) = (T ⊗ T) R` and `T(T(1)) = v⁻¹`. It proves that `t = T(1)` is a
unit and rearranges the last two hypotheses to `R = (t⁻¹ ⊗ t⁻¹) Δ(t)` and
`t⁻² = v`. This step uses no R-matrix or ribbon axioms.
The descent, converse and topological completions remain outside the proof.
[Snyder–Tingley, Theorem 5.17](https://arxiv.org/abs/0810.0084) exclude even
a topological half-ribbon element for the usual ribbon element of quantum
sl₂. That obstruction concerns the fixed fibre data, not the word category.

## The categories of `discopy.abc`

[`DisCoLean/ABC.lean`](DisCoLean/ABC.lean) is generated by
`python -m discopy.lean`, see [`discopy/lean.py`](../discopy/lean.py): each
class is a structure of the operations its rules state, with their typing
laws, and of the laws its axioms state, read off the declarations by
evaluating them on symbols. Morphisms are untyped, as in the Python. The
classes it does not compile yet are listed at its top, each with the reason.
Regenerate it after a change to `discopy.abc`: `test/lean.py` fails until it
is.

`Precategory` is compiled with a single 0-cell: its objects have no
boundaries of their own, so `whiskerLeft`, `whiskerRight` and `compOb` take
any objects, with no composability hypotheses. That is exact for
`MonoidalCategory`, whose objects compose by their tensor.

The theory of a module is the laws of an abstract class its diagrams do not
declare broken, `DisCoLean.ABC.monoidal` for `monoidal.Diagram`, and its
coherence theorem says the diagrams are the arrows of the free model of it.
Each compiled class also has a `Functor` structure, the maps that preserve its
operations. For `monoidal`, [`DisCoLean/Monoidal/Coherence.lean`](DisCoLean/Monoidal/Coherence.lean)
proves the whole theorem: the models of `DisCoLean.ABC.monoidal` are the
strict premonoidal categories (`toABC` and `ofABC`), and `Diagram.free` says a
compiled `MonoidalCategory.Functor` from Diagram(S) to any model is given by
where it sends the generating objects and the boxes, and by nothing else.

## The model of `discopy.egraph`

A pure model of `partition`, the pure `EGraph` and the `Builder`, with
theorems proved on the model. Nothing here is a proof about the Python:
the two are linked by a differential test, the model run as an oracle against
the Python on generated cases.

The model mirrors `discopy/egraph.py` as of `45f9200`. A change to the
algorithms there is followed here, or the differential test says so.

| file | what it holds |
| --- | --- |
| [`DisCoLean/ABC.lean`](DisCoLean/ABC.lean) | the categories of `discopy.abc`, generated by `python -m discopy.lean` |
| [`DisCoLean/Mathlib.lean`](DisCoLean/Mathlib.lean) | a compiled category with its laws is a category of Mathlib |
| [`DisCoLean/HalfBalanced.lean`](DisCoLean/HalfBalanced.lean) | signed words, reversal and the half-turn |
| [`DisCoLean/Statements/HalfBalanced.lean`](DisCoLean/Statements/HalfBalanced.lean) | balanced and ribbon completion, restated |
| [`DisCoLean/Hopf.lean`](DisCoLean/Hopf.lean) | R-matrices, ribbon elements and half-turns on the regular representation |
| [`DisCoLean/Statements/Hopf.lean`](DisCoLean/Statements/Hopf.lean) | regular braiding, balancing and the half-ribbon element of a half-turn, restated |
| [`DisCoLean/Monoidal/Coherence.lean`](DisCoLean/Monoidal/Coherence.lean) | the coherence of `monoidal`: Diagram(S) is the free model of its theory |
| [`DisCoLean/Statements/Monoidal.lean`](DisCoLean/Statements/Monoidal.lean) | what is proved of the compiled categories, restated |
| [`DisCoLean/Statements/EGraph.lean`](DisCoLean/Statements/EGraph.lean) | the definitions and the main theorems of the e-graph restated |
| [`DisCoLean/EGraph/Partition.lean`](DisCoLean/EGraph/Partition.lean) | `partition` and the proof of `partition_least` |
| [`DisCoLean/EGraph/Classes.lean`](DisCoLean/EGraph/Classes.lean) | lists of classes: normal ones are equal when they relate the same spiders |
| [`DisCoLean/EGraph/Graph.lean`](DisCoLean/EGraph/Graph.lean) | the e-graph, `merge` and `add`, with the lemmas `merge_equivalence` is made of and `add_hashcons` |
| [`DisCoLean/EGraph/Rebuild.lean`](DisCoLean/EGraph/Rebuild.lean) | `rebuild`, its termination, and that it is the least congruent equivalence |
| [`DisCoLean/EGraph/History.lean`](DisCoLean/EGraph/History.lean) | operations and the fold of a history |
| [`DisCoLean/EGraph/UnionFind.lean`](DisCoLean/EGraph/UnionFind.lean) | the labels of the builder: `root` with path halving, which ends on the root and keeps every root |
| [`DisCoLean/EGraph/Builder.lean`](DisCoLean/EGraph/Builder.lean) | the `Builder`, method by method, and `build`, what it freezes into after a history |
| [`DisCoLean/EGraph/Invariant.lean`](DisCoLean/EGraph/Invariant.lean) | the invariant of the builder, stated on the root of each spider |
| [`DisCoLean/EGraph/Hashed.lean`](DisCoLean/EGraph/Hashed.lean) | entering a node in the hash-cons keeps it |
| [`DisCoLean/EGraph/Place.lean`](DisCoLean/EGraph/Place.lean) | placing a node keeps it |
| [`DisCoLean/EGraph/Link.lean`](DisCoLean/EGraph/Link.lean) | a class joining another keeps it |
| [`DisCoLean/EGraph/Union.lean`](DisCoLean/EGraph/Union.lean) | `union` keeps it, relates its two spiders and lowers what `rebuild` has left to do |
| [`DisCoLean/EGraph/Drain.lean`](DisCoLean/EGraph/Drain.lean) | `rebuild` keeps it and ends with an empty worklist |
| [`DisCoLean/EGraph/Freeze.lean`](DisCoLean/EGraph/Freeze.lean) | what a builder freezes into, where `merge` and `rebuild` are those of the e-graph |
| [`DisCoLean/EGraph/Add.lean`](DisCoLean/EGraph/Add.lean) | appending a node on new spiders keeps the invariant |
| [`DisCoLean/EGraph/Building.lean`](DisCoLean/EGraph/Building.lean) | `add` is that of the e-graph, the builder of an e-graph, and the laws `building` and `adding` |
| [`DisCoLean/Statements/Monoidal.lean`](DisCoLean/Statements/Monoidal.lean) | the same for diagrams: strict premonoidal categories, Diagram(S) and what is proved of it |
| [`DisCoLean/Monoidal/Category.lean`](DisCoLean/Monoidal/Category.lean) | strict premonoidal categories |
| [`DisCoLean/Monoidal/Diagram.lean`](DisCoLean/Monoidal/Diagram.lean) | Diagram(S), the proof that it is strict premonoidal and not monoidal |
| [`DisCoLean/Monoidal/Functor.lean`](DisCoLean/Monoidal/Functor.lean) | strict premonoidal functors, the functor out of Diagram(S) and its uniqueness |
| [`DisCoLean/Monoidal/Oracle.lean`](DisCoLean/Monoidal/Oracle.lean) | diagrams read and written as `Diagram.encode` does, for the oracle |
| [`test_monoidal.py`](test_monoidal.py) | the differential test of diagrams against `monoidal.Diagram` |
| [`DisCoLean/Cat/Category.lean`](DisCoLean/Cat/Category.lean) | categories, with morphisms untyped |
| [`DisCoLean/Cat/Term.lean`](DisCoLean/Cat/Term.lean) | the terms of `cat`, nameless, and the five laws of `cat.TermBase` |
| [`DisCoLean/Monoidal/Term.lean`](DisCoLean/Monoidal/Term.lean) | planar linear terms of `monoidal`, their diagrams and the reading of a diagram |
| [`DisCoLean/Statements/Cat.lean`](DisCoLean/Statements/Cat.lean) | what is proved of the terms of `cat`, restated; those of `monoidal` are in `Statements/Monoidal.lean` |
| [`DisCoLean/CMap/Runs.lean`](DisCoLean/CMap/Runs.lean) | the map of a diagram as the named wires its layers meet |
| [`DisCoLean/CMap/Sweep.lean`](DisCoLean/CMap/Sweep.lean) | `CMap.sweep` and `Diagram.decode`, and that the order a sweep returns decodes to the map |
| [`DisCoLean/CMap/Match.lean`](DisCoLean/CMap/Match.lean) | `CMap.complement`, `CMap.context`, `Match.substitute` and the soundness of the substitution |
| [`DisCoLean/Statements/CMap.lean`](DisCoLean/Statements/CMap.lean) | what is proved of planar double-pushout rewriting, restated |
| [`DisCoLean/Feedback/Category.lean`](DisCoLean/Feedback/Category.lean) | strict feedback categories: a strict monoidal category with a delay, the five laws of feedback and a sixth, the delay preserves it |
| [`DisCoLean/Feedback/Term.lean`](DisCoLean/Feedback/Term.lean) | the terms and the equations of the compact semicategory a feedback category generates |
| [`DisCoLean/Feedback/Interaction.lean`](DisCoLean/Feedback/Interaction.lean) | the geometry of delayed interaction: a term runs on the morphisms of the feedback category, equal terms the same |
| [`DisCoLean/Feedback/Full.lean`](DisCoLean/Feedback/Full.lean) | the inclusion of the feedback category is faithful and full |
| [`DisCoLean/Feedback/Functor.lean`](DisCoLean/Feedback/Functor.lean) | feedback functors, the identity and the delay among them |
| [`DisCoLean/Feedback/Compact.lean`](DisCoLean/Feedback/Compact.lean) | compact semicategories and their functors |
| [`DisCoLean/Feedback/Sliding.lean`](DisCoLean/Feedback/Sliding.lean) | in a compact semicategory the sliding of the feedback is the sliding of the cup then that of the cap |
| [`DisCoLean/Feedback/Free.lean`](DisCoLean/Feedback/Free.lean) | the well typed terms are a compact semicategory, the free one on the feedback category |
| [`DisCoLean/Statements/Feedback.lean`](DisCoLean/Statements/Feedback.lean) | what is proved of the geometry of delayed interaction, restated |
| [`DisCoLean/Peirce/Beta/Diagram.lean`](DisCoLean/Peirce/Beta/Diagram.lean) | the diagrams of NPR, white and black, the cut `neg` and the mirror image `op`, and the identities, swaps, copies and discards of `n` wires |
| [`DisCoLean/Peirce/Beta/Model.lean`](DisCoLean/Peirce/Beta/Model.lean) | models, possibly empty, and the relation a diagram reads as: a cut is the complement, the mirror image the converse |
| [`DisCoLean/Peirce/Beta/NPR.lean`](DisCoLean/Peirce/Beta/NPR.lean) | Lean's NPR adds two laws missing from `discopy.peirce.beta.NPR` ([#1060](https://github.com/rel-int/discopy-next/issues/1060)): `converse_cup` and `converse_cap` define the converse of a box by bending its wires, so that a proposition derives its converse, `prop_converse`; the linear Frobenius laws are axioms on `n` wires, as the paper states them for every object, not derived from the laws of one wire ([#1100](https://github.com/rel-int/discopy-next/issues/1100)); `box_unit` and `converse_unit` are axioms of a box only, as the paper states them (Fig. 6); derivations, and `soundness` |
| [`DisCoLean/Peirce/Beta/Derived.lean`](DisCoLean/Peirce/Beta/Derived.lean) | what the laws derive with no induction on the wires: the mirror image inside a cut is the linear adjoint on both sides, `linear_adjoint`, for every diagram by induction on it from the axioms of the generators, `residuation`, the mirror image is monotone, and a map, total and single-valued, goes through a cut |
| [`DisCoLean/Peirce/Beta/Wires.lean`](DisCoLean/Peirce/Beta/Wires.lean) | the cartesian structure of `n` wires: copies, discards and swaps are maps, a map is a homomorphism of comonoids and a left adjoint, the conjunction is above every lower bound, and the counit law of `n` wires by induction from one |
| [`DisCoLean/Peirce/Beta/Tuples.lean`](DisCoLean/Peirce/Beta/Tuples.lean) | the maps form a cartesian category: `n + 1` wires are the product of `n` wires and one, `copies_init_last`, a map to no wire is the discard, and a map into `n` wires is the tuple of its projections, `IsMap.ext` |
| [`DisCoLean/Peirce/Beta/Products.lean`](DisCoLean/Peirce/Beta/Products.lean) | `n + m` wires are the product of `n` wires and `m`, `copies_fst_snd`, with the left counit law of `n` wires, `copies_snd`: a tensor is a pair, a map into `n + m` wires is the pair of its two parts, and the conjunction of two relations is their meet, `conj_le_left` and `conj_le_right` |
| [`DisCoLean/Peirce/Beta/Guards.lean`](DisCoLean/Peirce/Beta/Guards.lean) | the two residuals of the white composition, `left_residual` and `right_residual`, and the guard of a predicate, its coreflexive: the greatest coreflexive of its domain, `le_guard`, idempotent, the guard of a conjunction the composite of the guards, `guard_conj`, and pulled back by a map, `IsMap.comp_guard` |
| [`DisCoLean/Peirce/Beta/Equality.lean`](DisCoLean/Peirce/Beta/Equality.lean) | the cup of `n` wires is the equality of two tuples, from the Frobenius law of one wire: under it the two projections agree, `leibniz`, it is the greatest such predicate, `le_cups`, and it is symmetric, `twist_cups`; the merge is a projection guarded by the cup, `merges_eqv_guard`, and two maps agree under a predicate exactly when it is in their equality, `guard_comp_le_iff` |
| [`DisCoLean/Peirce/Beta/Graphs.lean`](DisCoLean/Peirce/Beta/Graphs.lean) | the graph of a relation: a map is in a relation under a predicate exactly when the predicate is in their equality, `le_pair_cups_iff`, by the one fact of tensors the stack needs, `copies_fst_ids`; a relation below a map is the map guarded by its domain, `eqv_guard_dom_comp`, and a coreflexive is the guard of its domain, `eqv_guard_dom` |
| [`DisCoLean/Peirce/Beta/Converse.lean`](DisCoLean/Peirce/Beta/Converse.lean) | the converse law of a diagram, with maps, `Converse d`: under a predicate of a context a tuple `l` is in the image of a tuple `k` by `d` exactly when `k` is in the image of `l` by `d.op`, and with cups, `Slides d`, as `Equation.converse_cup` states it for a box; the two are equivalent, a map, a box, a white composition and a white tensor have the law, and so has every diagram once a cut keeps it, `converse_of_neg` |
| [`DisCoLean/Peirce/Beta/Cut.lean`](DisCoLean/Peirce/Beta/Cut.lean) | the cut case of the converse law: a map moves from before a cut to the other side by residuation, `IsMap.le_comp_neg_iff`, so that a cut keeps the law, `Converse.neg`, and every diagram has it, `converse_of_equality`, once equality is irreflexive, `Irreflexive`, and decided, `Decided`: a predicate under which a map is in its own cut is false, and a relation whose equality with a map is false is in the cut of the map |
| [`DisCoLean/Peirce/Beta/Inequality.lean`](DisCoLean/Peirce/Beta/Inequality.lean) | the two laws of equality, `irreflexive` and `decided`, from the linear Frobenius law on `n` wires, so that every diagram has the converse law, `converse_law`, and slides around the cup, `slides_law`: a relation of `n` wires never relates a tuple to itself exactly when it is in the black identity, `pair_ids_cups_le_iff`, each half one inclusion of the law: `decided_ids` from the black merge to the black copy, `irreflexive_ids` from the black copy back to the black merge |
| [`DisCoLean/Peirce/Beta/Negation.lean`](DisCoLean/Peirce/Beta/Negation.lean) | the cut is the complement: a relation is in the cut of another exactly when their equality is false, `le_neg_iff`, so that the predicates of a context are a Boolean algebra, two of them disjoint exactly when one is in the cut of the other, `conj_le_false_iff`; a map is in the cut of a relation exactly when it is not in the relation, `pair_neg_cups`; and a map before predicates, a substitution, keeps the conjunction and the false predicate, `IsMap.comp_conj` and `IsMap.comp_false` |
| [`DisCoLean/Peirce/Beta/Renamings.lean`](DisCoLean/Peirce/Beta/Renamings.lean) | the renamings of the variables of a context, the maps the Henkin witnesses will be: `tuple n t`, the tuple of `n` maps to one wire, with `tuple_proj`, and `ren f`, the map that reads the variables a function `f : Fin n → Fin N` picks; renamings compose as their functions do, the other way round, `ren_comp`: `ren g ⨾ ren f ≋ ren (g ∘ f)`; the projections of a product, a pair of renamings, the identity and the copy are renamings, `fst_eqv_ren`, `snd_eqv_ren`, `pair_ren`, `ren_id` and `copies_eqv_ren` |
| [`DisCoLean/Peirce/Beta/Tabulation.lean`](DisCoLean/Peirce/Beta/Tabulation.lean) | the graph of a relation, `graph d`, the predicate of the pairs it relates: a relation is recovered from its graph, `tabulation`, so that its domain is the graph with the last wires hidden, `exists_graph_eqv_dom`, the existential statement a Henkin theory gives witnesses for; the graph of a cut is the cut of the graph, `graph_neg`, that of a mirror image the graph with its sides exchanged, `graph_op`, that of a tensor a conjunction, `graph_tensor`, and a composition relates two maps exactly when some tuple stands between them, `pair_comp_cups_eqv_dom` and `conj_pair_cups_le_comp` |
| [`DisCoLean/Peirce/Beta/Henkin.lean`](DisCoLean/Peirce/Beta/Henkin.lean) | a Henkin theory, `Henkin S`: a type of variables, empty for a theory with no element, and for each tuple of them an ultrafilter of predicates, compatible with renamings and with witnesses, the variables that complete a tuple, no constant being added to the signature; `T.Holds c x y`, the graph of `c` holding of `x` followed by `y`, reads a cut as a negation, `holds_neg`, a mirror image as an exchange, `holds_op`, a tensor as a conjunction, `holds_tensor`, a composition as an existential over tuples of variables, `holds_comp`, and a renaming as equalities, `holds_ren`, for the equality `T.Eq` of the theory, an equivalence that `Holds` respects, `holds_of_eq` |
| [`DisCoLean/Peirce/Beta/TermModel.lean`](DisCoLean/Peirce/Beta/TermModel.lean) | the model of a Henkin theory, `T.model`, the Henkin interpretation of Definition 8.3 of the paper with variables for constants: the variables up to the equality of the theory, a box relating two lists of classes when it holds of variables in them; the truth lemma, `eval_iff`, Proposition 8.4: a diagram reads in the model as what holds in the theory, `T.model.eval c (T.cls x) (T.cls y) ↔ T.Holds c x y`, by induction on the diagram, the swap, the copy and the discard being renamings, `swap_eqv_ren`, `copy_eqv_ren` and `discard_eqv_ren` |
| [`DisCoLean/Peirce/Beta/Countable.lean`](DisCoLean/Peirce/Beta/Countable.lean) | the diagrams of a countable signature are countable, which the Henkin construction needs to enumerate the predicates: a diagram is its shape, `Diagram.shape`, the tree of its constructors with no number of wires, `Diagram.shape_inj` |
| [`DisCoLean/Peirce/Beta/Chain.lean`](DisCoLean/Peirce/Beta/Chain.lean) | the Henkin chain, Theorem 8.13 of the paper with variables for constants and an enumeration for Zorn's Lemma: a stage is a consistent predicate of a context of `N` variables, a step, `Stage.step`, gives a task fresh witnesses when they are consistent with the stage, so that the next stage has them or the stage says there is none, `Stage.step_spec`, by Frobenius reciprocity, `conj_fst_op_comp`; what holds along a chain that does every task again and again is a Henkin theory, `henkinOfChain`, with no variable when no witness is ever consistent; so every consistent predicate of a countable signature holds in a Henkin theory, `exists_henkin` |
| [`DisCoLean/Peirce/Beta/Restriction.lean`](DisCoLean/Peirce/Beta/Restriction.lean) | a diagram is a diagram of its own boxes, of which there are finitely many: the signature `S.sub P` of the boxes that satisfy `P`, its inclusion `Diagram.incl`, what these boxes derive all the boxes do, `Derives.incl`, and a model of these boxes is a model of all of them, `Model.extend`, that reads a diagram as it did, `Model.eval_incl` |
| [`DisCoLean/Peirce/Beta/Completeness.lean`](DisCoLean/Peirce/Beta/Completeness.lean) | **completeness**, `complete`: every semantic inclusion of diagrams is derivable. For a countable signature, `complete_of_countable`: if `d` does not derive `e`, the predicate of the tuples `d` relates and `e` does not is consistent, it holds in a Henkin theory, and the model of the theory relates two tuples by `d` and not by `e`, by the truth lemma. For any signature, completeness follows by restricting to the boxes of `d` and `e`, of which there are finitely many |
| [`DisCoLean/Peirce/Beta/Saturation.lean`](DisCoLean/Peirce/Beta/Saturation.lean) | the Henkin construction once more, on variables that are given and for any calculus that extends NPR, `Calculus S`: a `Family C V` says what is known of each tuple of the variables `V`, closed under the calculus, proper and with witnesses among the variables, and a `Theory C V` decides every predicate, so that it is a Henkin theory on `V`, `Theory.henkin`; **saturation**, `Family.exists_theory`: a family on countably many variables, of a countable signature, is in a theory on the same variables, by a chain of stages, each a predicate of a tuple that the family does not refute, `Stage.family`; where to start from: what a calculus proves of numbers, with fresh numbers for witnesses, `Calculus.free`, and, on no variable, what follows from a closed predicate that says there is no individual, `Calculus.closed` |
| [`DisCoLean/Peirce/Alpha.lean`](DisCoLean/Peirce/Alpha.lean) | an alpha `Diagram` consists of boxes, each a `Box.atom` or a `Box.cut`. Reading a white diagram and drawing it back gives the same diagram; drawing a propositional formula and reading it back preserves truth |
| [`DisCoLean/Peirce/Beta/Formula.lean`](DisCoLean/Peirce/Beta/Formula.lean) | first-order formulae with one variable per wire |
| [`DisCoLean/Peirce/Beta/Reading.lean`](DisCoLean/Peirce/Beta/Reading.lean) | a beta diagram reads as a first-order formula with inputs before outputs |
| [`DisCoLean/Peirce/Beta/Translation.lean`](DisCoLean/Peirce/Beta/Translation.lean) | drawing the formula back gives an equivalent diagram by completeness of NPR, `ofFormula_toFormula` |
| [`DisCoLean/Peirce/Beta/Mathlib.lean`](DisCoLean/Peirce/Beta/Mathlib.lean) | consequence between Mathlib bounded formulae in every structure on `A : Type`, including the empty one, is derivability between their diagrams, `Formula.consequence_iff` |
| [`DisCoLean/Peirce/Beta/Deduction.lean`](DisCoLean/Peirce/Beta/Deduction.lean) | `Sentences.Under` uses finitely many closed assumptions. Adding one is equivalent to tensoring it with the premise. Every consistent set extends to one deciding every sentence |
| [`DisCoLean/Statements/Peirce.lean`](DisCoLean/Statements/Peirce.lean) | what is proved of Peirce's beta graphs, restated |
| [`DisCoLean/Statements/PeirceFormula.lean`](DisCoLean/Statements/PeirceFormula.lean) | the round trips, consequence, deduction and consistent extension, restated |
| [`DisCoLean/Peirce/Gamma/Diagram.lean`](DisCoLean/Peirce/Gamma/Diagram.lean) | the diagrams of `discopy.peirce.gamma` from [#1123](https://github.com/rel-int/discopy-next/pull/1123): those of beta with a bubble for each accessibility relation of a signature; a bubble is a box of NPR, as `gamma.Modality` is a `Box`: `bubble c r d` is white or black and has a mirror image, `bubbleOp c r d`; `necessary r d` is the white bubble, `Believe(d)`, `Desire(d)` and `Necessary(d)` in the Python, and `possible r d` the black bubble of the cut, `Possible(d)`; a relation has a number of agents, `S.agents r`, one for `Believe` and `Desire` and none for `Necessary`, and a bubble around a diagram from `n` wires goes from the agents and those `n` wires, an agent a line of identity like any other; the cut `neg` swaps the colour of a bubble, so that `possibility_duality` is an identity of diagrams, `neg_necessary_neg` |
| [`DisCoLean/Peirce/Gamma/Kripke.lean`](DisCoLean/Peirce/Gamma/Kripke.lean) | Kripke models with a constant domain, worlds and individuals possibly empty, an accessibility relation from a world and agents to a world, and the relation a diagram reads as at a world, `Kripke.eval`: a white bubble is the diagram inside at every world its relation reaches, a black one the complement, so that necessity is at every world and possibility at some, `eval_necessary` and `eval_possible`; a cut is the complement, a diagram of beta reads as in the model of its world, and the Barcan formula and its converse hold, `barcan` |
| [`DisCoLean/Peirce/Gamma/Atoms.lean`](DisCoLean/Peirce/Gamma/Atoms.lean) | a bubble is a box of NPR: the signature `S.flat` of beta has the boxes and one more for each bubble, a diagram of gamma is a diagram of beta of it, `Diagram.flat`, and back, `Diagram.unflat`, cuts included, so that the laws of NPR are laws of gamma; the model of beta at a world of a Kripke model, `Kripke.flat`, reads a diagram as the Kripke model does there, `Kripke.eval_flat` |
| [`DisCoLean/Peirce/Gamma/Laws.lean`](DisCoLean/Peirce/Gamma/Laws.lean) | **the laws of gamma**, stated on its own diagrams, and their **soundness**: `Derives F d e`, `d ≲[F] e`, is the least precongruence for the compositions, the tensors and the bubbles, closed under the cut, that holds the laws of NPR with a bubble for a box, `npr`, `distribution` (the law K of each relation), `necessitation`, the rigidity of a diagram of wires alone, `Wiring`, through a bubble of possibility, `rigidity_left`, `rigidity_right` and `rigidity_tensor`, which gives the Barcan formula and its converse, `barcan_derives`, and the laws of a frame `F`: `consistency` (D) of a serial relation, `positive_introspection` (4) of a transitive one, `negative_introspection` (5) of a Euclidean one, `desire_belief_possibility` of three and `trusted_request` of a box and two relations, the Python of [#1137](https://github.com/rel-int/discopy-next/pull/1137): where the box of trust holds of the agents of a request, what is requested is an obligation of the last of them; `soundness` for the Kripke models that obey the frame, `Kripke.Obeys`, all of them for `Frame.K`, `valid_K`, and, more generally, `Derives.consequence` for those that satisfy it, `Kripke.Satisfies`: the frame conditions of D, 4 and 5, and every instance of `desire_belief_possibility` in place of its frame condition; the frame condition of a trust is that the request reaches every world that the obligation does |
| [`DisCoLean/Peirce/Gamma/Bisimulation.lean`](DisCoLean/Peirce/Gamma/Bisimulation.lean) | a diagram reads the same at two worlds of two Kripke models that a bisimulation relates, the individuals of the one renamed to those of the other by a bijection, `Kripke.eval_bisimulation` |
| [`DisCoLean/Peirce/Gamma/Bridge.lean`](DisCoLean/Peirce/Gamma/Bridge.lean) | **the bridge law is incomplete for its frame condition**, `bridge_incomplete`, alone or with belief KD45 and desire KD: with two predicates, `∀z (□_d Q z ∨ □_b □_p A z) ≲ □_b ◇_p ∀z (Q z ∨ A z)` holds in every Kripke model with a constant domain that obeys the bridge, `Bridge.valid`, and is not derived, since it fails in a model on the numbers that satisfies the frame, `Bridge.model_satisfies`: the exchange of an odd and an even number sends each world the desire reaches to one the possibility reaches, `Bridge.left_right`, so every instance of the law holds with no world shared; the obstacle of the Barcan formula with convergence, Cresswell (1995) |
| [`DisCoLean/Peirce/Gamma/Worlds.lean`](DisCoLean/Peirce/Gamma/Worlds.lean) | the bookkeeping of the wire of the worlds through a diagram of beta, apart from what uses it: the last wire copied to both sides of a composition, `eval_thread`, and of a tensor, `eval_spread`, replaced by a world it reaches with the first wires, the agents, `eval_hop`, discarded, `eval_tensor_discard`, and bent from an output to an input, `eval_bend`, with what a guard reads as, `eval_guard` |
| [`DisCoLean/Peirce/Gamma/Translation.lean`](DisCoLean/Peirce/Gamma/Translation.lean) | the standard translation, `Diagram.translate`, `gamma.Diagram.to_beta` in the Python: a diagram of gamma as a diagram of beta on one more wire, the world, of the signature `S.world`; beta has one sort, so the worlds are a predicate, `isWorld`, and the translation is relative to it: the wires inside a composition are individuals, a relation goes from its agents and a world and reaches worlds only; the translation of a cut is the cut of the translation, `translate_neg` |
| [`DisCoLean/Peirce/Gamma/Agreement.lean`](DisCoLean/Peirce/Gamma/Agreement.lean) | a model of beta represents a Kripke model, `Represents K M`, when its elements are the worlds and the individuals of `K`; then the translation of a diagram reads in `M` as the diagram does at a world of `K`, `Represents.eval_translate`; every Kripke model is represented, `Kripke.represents`, and every model of beta represents one, `Kripke.represents_ofModel` |
| [`DisCoLean/Peirce/Gamma/Relative.lean`](DisCoLean/Peirce/Gamma/Relative.lean) | the standard translation is exact, a lemma and not the calculus: a diagram of gamma entails another at every world of every Kripke model exactly when NPR derives the translation of the second from that of the first on individuals and a world, `entails_iff_translate`, by the soundness and the completeness of beta |
| [`DisCoLean/Peirce/Gamma/Modal.lean`](DisCoLean/Peirce/Gamma/Modal.lean) | what the laws of gamma derive, on the predicates of beta of the boxes and the bubbles, `calculus F`, kept apart from the model that uses it: necessity `nec r q` is monotone, `nec_mono`, holds of the true predicate, `nec_top`, and of a conjunction, `nec_conj`; a renaming goes through a bubble, `nec_ren`, and so do the wires that witnesses hide, `Theory.mem_pos_ex`, the Barcan formula for witnesses; a predicate of wires alone is necessary where it holds, `nec_of_wiring`, so that identity and distinctness are; the graph of a bubble is the bubble of the graph, `graph_nec`; what is necessary at a theory, of agents, is a family, `necFamily`, and if the cut of a predicate is not necessary, a theory on the same variables holds the predicate and all that is necessary, `exists_accessible`, with the same equality, `Theory.eq_iff_of_accessible` |
| [`DisCoLean/Peirce/Gamma/Canonical.lean`](DisCoLean/Peirce/Gamma/Canonical.lean) | the canonical Kripke model of a frame, `canonical F V s`: its worlds are the theories on the variables `V`, closed under the laws, with the equality `s`, its individuals the classes of the variables, the same at every world, and a world reaches another when the second holds all that is necessary at the first; the truth lemma, `truth`: a diagram reads at a world, on the classes of two tuples, as what the theory holds of them |
| [`DisCoLean/Peirce/Gamma/Frames.lean`](DisCoLean/Peirce/Gamma/Frames.lean) | the laws D, 4 and 5 are canonical: a relation that a frame says is serial, transitive or Euclidean is so in its canonical models, `canonical_serial`, `canonical_transitive` and `canonical_euclidean`, and so is the law of trust, `canonical_trust`, with no new world, so that the canonical models of a frame with no bridge law obey it, `canonical_obeys`; seriality builds a world, what is false not being necessary, and the two others build none, the agents of a bubble copied to the bubble inside, `Theory.mem_copyAgents`; the canonical models of any frame satisfy it, `canonical_satisfies`, the law of a bridge holding at every world as does all that the frame derives, `canonical_derives` |
| [`DisCoLean/Peirce/Gamma/Countable.lean`](DisCoLean/Peirce/Gamma/Countable.lean) | the diagrams and the bubbles of a countable modal signature are countable, `Diagram.shape_inj`, as in `Beta/Countable.lean` |
| [`DisCoLean/Peirce/Gamma/Restriction.lean`](DisCoLean/Peirce/Gamma/Restriction.lean) | a diagram of gamma is a diagram of its own boxes and relations, those inside its bubbles included, `Diagram.exists_incl`: the signature `S.sub P Q`, what its laws derive those of `S` do, `Derives.incl`, a derivation of NPR by the completeness of NPR, and a Kripke model of it is one of `S`, `Kripke.extend`, each of the other relations reaching a world from itself alone, that obeys a frame with no bridge law and no trust when the model does, `Kripke.extend_obeys`, and reads a diagram as it did, `Kripke.eval_incl` |
| [`DisCoLean/Peirce/Gamma/Completeness.lean`](DisCoLean/Peirce/Gamma/Completeness.lean) | **completeness of gamma**, `complete`: what holds at every world of every Kripke model with a constant domain is derivable from the laws of K, quantified modal logic K with many modalities, the Barcan formula and its converse; with `soundness`, `derives_iff_entails`. If `d` does not derive `e`, the predicate of the tuples that `d` relates to one that `e` does not, `gap d e`, is not refuted, `le_of_gap_le`, and a theory holds it of a tuple of variables, `exists_world`, on the numbers or, when it says there is no individual, on no variable, the domain of a Kripke model being possibly empty; the theory is a world of the canonical model. **completeness of a frame** with no bridge law and no trust, `complete_frame`, with `soundness` `derives_iff_valid`: each relation with any of the laws D, 4 and 5, e.g. KD45 for belief and KD for desire, for the Kripke models that obey the frame, since its canonical models do, `complete_of_canonical`; **completeness of a frame with trust** and no bridge law, `complete_of_trust`, with `derives_iff_valid_of_countable`, for countably many boxes and relations, the restriction to the boxes and relations of two diagrams not keeping a trust whose obligation is outside them; every frame is consistent, `Frame.consistent`, by the model of one world and one individual; **completeness of a frame with its bridges**, `complete_of_satisfies`, with `derives_iff_consequence`, for countably many boxes and relations and for the Kripke models that satisfy the frame, in which the law of each bridge holds |
| [`DisCoLean/Peirce/Gamma/Tell.lean`](DisCoLean/Peirce/Gamma/Tell.lean) | telling as the guards answer, `gamma.Tell` of [#1134](https://github.com/rel-int/discopy-next/pull/1134), is no modality but a diagram of the calculus, `Diagram.tell T a`: the speaker is truthful, by the box `T`, and `a` holds, or the speaker lies and `a` does not, the hearer discarded; it reads at a world as the equivalence of the two, `Kripke.eval_tell`, and its three laws are derived in every frame, by the completeness of NPR: `tell_truth`, `tell_lie` and `tell_negation` |
| [`DisCoLean/Peirce/Gamma/Agents.lean`](DisCoLean/Peirce/Gamma/Agents.lean) | the theory of agents of `gamma.Model` and `gamma.EventModel`, as of [#1123](https://github.com/rel-int/discopy-next/pull/1123), [#1134](https://github.com/rel-int/discopy-next/pull/1134) and [#1137](https://github.com/rel-int/discopy-next/pull/1137): the signature `Agents.sig` of belief, desire and obligation of one agent, necessity of none, requests and tellings of two, the boxes `T` and `Trusted` and any others; the frame of obligation and trust, `Agents.deontic`, obligation KD and a trusted request, or a trusted telling when tellings are events, an obligation, with its frame condition, `obeys_deontic`, for which its laws are **complete**, `deontic_complete`; the whole frame, `Agents.frame`, with belief KD45, desire KD and the bridge, whose laws are **complete** for the Kripke models that satisfy it, `agents_complete` |
| [`DisCoLean/Statements/Gamma.lean`](DisCoLean/Statements/Gamma.lean) | what is proved of Peirce's gamma graphs, restated |
| [`DisCoLean/ZW/Diagram.lean`](DisCoLean/ZW/Diagram.lean) | the generators and the diagrams of the qubit ZW calculus over a commutative ring |
| [`DisCoLean/ZW/Rules.lean`](DisCoLean/ZW/Rules.lean) | its rules: those of a PROP, 33 axioms with no label, 7 rules of the labels, and the congruence they generate |
| [`DisCoLean/ZW/Semantics.lean`](DisCoLean/ZW/Semantics.lean) | the matrix of a diagram, indexed by bit strings |
| [`DisCoLean/ZW/Soundness.lean`](DisCoLean/ZW/Soundness.lean) | equal diagrams have the same matrix |
| [`DisCoLean/ZW/Calculus.lean`](DisCoLean/ZW/Calculus.lean) | derived rules: `w` is cocommutative for the swap, the swap satisfies Yang-Baxter and moves through a cap |
| [`DisCoLean/ZW/NormalForm.lean`](DisCoLean/ZW/NormalForm.lean) | the normal form of a matrix, built from controlled states |
| [`DisCoLean/ZW/Universality.lean`](DisCoLean/ZW/Universality.lean) | the matrix of the normal form of a matrix is this matrix |
| [`DisCoLean/ZW/Hom.lean`](DisCoLean/ZW/Hom.lean) | the category of diagrams up to the rules, where an equation of the calculus is an equality that `rw` rewrites with ([`Attr.lean`](DisCoLean/ZW/Attr.lean) registers its simp set) |
| [`DisCoLean/ZW/Rewriting.lean`](DisCoLean/ZW/Rewriting.lean) | towards the normal form: `m` is a commutative monoid and the transpose of `w`, `w` and `c` are coassociative, `c` copies `\|0⟩` and `\|1⟩`, the negation is its own transpose |
| [`DisCoLean/ZW/Controlled.lean`](DisCoLean/ZW/Controlled.lean) | the controlled states as a predicate on morphisms, closed under a label; the normal form of the scalar one is the empty diagram |
| [`DisCoLean/Statements/ZW.lean`](DisCoLean/Statements/ZW.lean) | what is proved of the ZW calculus, restated |
| [`DisCoLean/ZW/Completeness.lean`](DisCoLean/ZW/Completeness.lean) | every diagram is a composite of layers; the calculus is complete when the states in normal form are closed under each generator at any position |
| [`DisCoLean/ZW/Symmetry.lean`](DisCoLean/ZW/Symmetry.lean) | wire counts restated (`cast`), the swap of two blocks of wires, natural in both, and the merge commutative at any arity |
| [`DisCoLean/ZW/Merge.lean`](DisCoLean/ZW/Merge.lean) | the merge is associative at any arity and splits over two blocks of wires (`merge_add`); the medial law of sums of controlled states |
| [`DisCoLean/ZW/CopyW.lean`](DisCoLean/ZW/CopyW.lean) | a copy passes through `w` (`copyW`): the bialgebra rule `nat^m_c` with two inputs bent up and one output bent down |
| [`DisCoLean/ZW/Sum.lean`](DisCoLean/ZW/Sum.lean) | the sum of two controlled states is a controlled state (`Ctrl.plus`) |
| [`DisCoLean/ZW/Natural.lean`](DisCoLean/ZW/Natural.lean) | the morphisms the merge is natural in (`MergeHom`), the swap among them; a swap of the first two wires of a controlled state |
| [`DisCoLean/ZW/Closure.lean`](DisCoLean/ZW/Closure.lean) | the states in normal form are closed under a swap and under a label at any position; a generator needs its closure on the first wires only |
| [`DisCoLean/ZW/Additive.lean`](DisCoLean/ZW/Additive.lean) | every controlled state is `Additive` on the legs of `w` (`Ctrl.additive`): `w` itself is (`pairW`), from `unx`, `nat^m_w` and `copyW` |
| [`DisCoLean/ZW/Tensor.lean`](DisCoLean/ZW/Tensor.lean) | the tensor of two controlled states is one (`Ctrl.tensor`), so the states in normal form are closed under a generator that is one of them (`closedUnder_of_St`) |
| [`DisCoLean/ZW/States.lean`](DisCoLean/ZW/States.lean) | the cup, `w₂`, `w₃` and `z₃` are states in normal form, so the states in normal form are closed under each at any position |
| [`DisCoLean/ZW/Cap.lean`](DisCoLean/ZW/Cap.lean) | the cap is a negation, `m`, a negation and the counit of `w` (`cap_eq`), each going through the first node of a state in normal form, so the states in normal form are closed under a cap at any position |
| [`DisCoLean/ZW/Cross.lean`](DisCoLean/ZW/Cross.lean) | `m` slides through a crossing (`natMX`), a crossing of two copies of a wire is a curl (`c_cross`); a crossing of the first two wires of a controlled state exchanges its middle branches and negates its last (`plus_cons_cons_cross`), so the states in normal form are closed under a crossing at any position |
| [`DisCoLean/ZW/Complete.lean`](DisCoLean/ZW/Complete.lean) | the ZW calculus is complete (`complete`): the rules prove two diagrams equal exactly when they have the same matrix (`eqv_iff`), and every diagram rewrites to the normal form of its matrix (`eqv_nf`) |
| [`DisCoLean/Interaction/Context.lean`](DisCoLean/Interaction/Context.lean) | the context semantics of Lamping's algorithm: a stack of marks for each level, what each agent pushes and pops, and the level an agent has once it crossed another |
| [`DisCoLean/Interaction/Lamping.lean`](DisCoLean/Interaction/Lamping.lean) | the execution of an active pair is invariant under annihilation and commutation, and a pair with no rule stops every token |
| [`DisCoLean/Statements/Interaction.lean`](DisCoLean/Statements/Interaction.lean) | what is proved of Lamping's algorithm, restated |
| [`DisCoLean/Karoubi.lean`](DisCoLean/Karoubi.lean) | the retracts of a reflexive object in a cartesian closed category, a full subcategory of Mathlib's Karoubi envelope, its products and exponentials |
| [`DisCoLean/Karoubi/Adjunction.lean`](DisCoLean/Karoubi/Adjunction.lean) | semicategories, the Karoubi envelope of one, and that it is right adjoint to forgetting identities |
| [`DisCoLean/Statements/Karoubi.lean`](DisCoLean/Statements/Karoubi.lean) | Scott's theorem, that the retracts are cartesian closed, and the adjunction `U ⊣ K`, restated |
| [`Audit.lean`](Audit.lean) | fails on `sorry`, `native_decide` or an axiom beyond `propext`, `Quot.sound`, `Classical.choice` in a theorem of `DisCoLean/Statements`, which restates the main ones, or of [`DisCoLean.Monoidal.Rewrite`](DisCoLean/Monoidal/Rewrite.lean) |
| [`Oracle.lean`](Oracle.lean) | the `oracle` executable: one JSON case per line in, the model's answer out |
| [`test_oracle.py`](test_oracle.py) | the differential test against the Python |

What is modelled, and what is not:

- `partition n pairs` is modelled by its result, the least spider related to
  each spider, not by its union-find: the model rewrites the whole list of
  classes for each pair.
- An e-graph is a list of nodes and the class of each spider: a node is a
  box, given by a number, whether it is deterministic, and its input and
  output spiders. There is no `Hypergraph`: no domain or codomain, and
  left-monogamy and acyclicity are neither modelled nor needed.
- `rebuild` runs on fuel, the sum of the classes, where the Python loops
  until nothing changes: `rebuild_congruent` shows the fuel is enough.
- `add` leaves out the `partition` of `EGraph.__init__`, which changes nothing
  on normal classes.
- The `Builder` keeps `least` and `parents` in arrays where the Python has
  dictionaries, has no `heads` or `known`, since a node carries the number of
  its box, and cuts `union` in three methods, `union`, `join` and `link`. Its
  loops, in `root` and `rebuild`, run on fuel, which `building` shows is
  enough. That law, a builder freezes into what its operations give in turn,
  is proved for a valid e-graph whose nodes read spiders that are there, and
  for the histories the Python accepts: each box added reads spiders that are
  there and has the number of outputs of its head, each merge relates spiders
  that are there.
- Spiders are natural numbers and have no type: `partition` takes any pairs,
  in the Python as in the model, and it is `EGraph.__init__` that refuses
  classes relating spiders of two types. A valid e-graph of the model has
  one number of outputs for each head, which the Python reads off the type.

## Diagrams are the morphisms of a premonoidal category

[`DisCoLean/Statements/Monoidal.lean`](DisCoLean/Statements/Monoidal.lean) models
[`monoidal.Diagram`](../discopy/monoidal.py) as `Diagram.encode` writes it, a
domain and a list of boxes with offsets, and proves that these diagrams are a
strict premonoidal category in which interchange holds for two boxes only
when they are one and the same scalar: with any other box, Diagram(S) is not
monoidal. It is the free one: generating objects and boxes sent into a strict
premonoidal category extend to exactly one strict premonoidal functor. The
model mirrors
`discopy/monoidal.py` as of `c842a24`.

- Morphisms are untyped, with `dom` and `cod`, as in the Python, so that
  `(X ⊗ Y) ⋊ f = X ⋊ (Y ⋊ f)` is an equality of morphisms with no transport
  along `(X ++ Y) ++ Z = X ++ (Y ++ Z)`. Composition is total and every law
  about it assumes its arguments composable: where the Python raises, the
  model returns its first argument and nothing is said of it.
- A functor is tested against `monoidal.Functor` into diagrams only, where
  it sends each box to a diagram; the theorem is about any codomain.
- One box per layer: a `Layer` with several boxes, which `foliation` makes
  and `encode` flattens, is not modelled.
- No colours: types are lists of wires, the free monoid, where a coloured
  `Ty` is a path and its tensor is partial.
- `Sum`, `Bubble` and the subclasses of `Diagram` are not modelled.

## Terms are diagrams

[`DisCoLean/Statements/Cat.lean`](DisCoLean/Statements/Cat.lean) models the
kappa calculus of [`cat.TermBase`](../discopy/cat.py), and the section `Term` of
[`DisCoLean/Statements/Monoidal.lean`](DisCoLean/Statements/Monoidal.lean) the
planar linear one of [`monoidal.TermBase`](../discopy/monoidal.py), as of `b66485d`. Nothing links
the model to the Python but its definitions: there is no differential test.

- Terms are nameless and indexed by their boundary: in `cat` a context has
  one variable, so that `Open S a b` is `x : a ⊢ e : b`; in `monoidal` a
  variable is where it stands in the context, `Open S Γ b` is `Γ ⊢ e : b`.
  Alpha-equivalent terms are equal and substitution captures nothing, where
  the Python names its variables (which is how `rel-int/discopy-next#704`
  showed up).
- In `cat`, the five laws of `cat.TermBase` are proved: `eta`,
  `normal_form_soundness`, `normal_form_idempotence`,
  `normal_form_completeness` and `reading`. Evaluation into any category
  factors through the free one, so beta reduction is sound under every
  functor.
- In `monoidal`, only terms with no stack and boxes with one output: a term
  evaluates into Diagram(S) of the premonoidal model, its arguments the last
  one first as the Python does, from its context to its output, eta holds for
  a box, and a diagram with one output reads as a term that evaluates back
  to it, box for box. The reading gives a `let` to every box, the last one
  included, where the Python gives none to the last. No normal form, no
  kappa with a stack or offset, no boxes of several outputs, and none of
  `symmetric` or `copydiscard`.

## The geometry of delayed interaction

[`DisCoLean/Statements/Feedback.lean`](DisCoLean/Statements/Feedback.lean)
restates what is proved: a feedback category `C` generates a compact
semicategory, the free one on it (`free_exists`, `free_unique`), and the
functor sending a morphism of `C` to itself as a positive morphism is
faithful (`inclusion_faithful`) and full (`inclusion_full`). The files of
`DisCoLean/Feedback/` import no Mathlib. The statement leaves choices open,
and these are the ones made:

- A feedback category is strict monoidal with no symmetry, its delay `∂` a
  strict monoidal functor, its feedback taking `f : X ⊗ ∂M ⟶ Y ⊗ M` to
  `X ⟶ Y` with the memory on the right, under the six laws of
  [`abc.FeedbackCategory`](../discopy/abc.py), the five of the papers and
  the delay preserves the feedback (`delay_feedback`): `StrictFeedback`.
- An object of the compact semicategory is a pair `(X⁺, X⁻)` of objects of
  `C`, read `X⁺ ⊗ X⁻`: its positive part and its negative part are kept
  apart, so that a positive object commutes with a negative one and nothing
  else commutes. A positive morphism `pos f` goes from `(dom f, I)` to
  `(cod f, I)`, a negative one `neg f` from `(I, cod f)` to `(I, dom f)`, so
  the positive category is `C` and the negative one its opposite. The tensor
  is whiskering by an object on the left.
- The half-delay from positive to negative is the identity of `C`, sending
  `pos f` to `neg f`, and the one back is the delay, sending `neg f` to
  `pos (∂f)`: both are contravariant and both composites are the delay. The
  delay is not cut in two equal halves, which `C` need not have.
- The cup goes from `x ⊗ ½x = (X, X)` to the unit for `x` positive, and the
  cap from the unit to `½x ⊗ x = (∂X, X)` for `x` negative. Sliding says a
  morphism goes around either: `neg f` then the cup of `dom f` is `pos f`
  then the cup of `cod f`, and the cap of `cod f` then `neg f` is the cap of
  `dom f` then `pos (∂f)`. Both are monoidal.
- The feedback of `f` is the loop of the cap of its memory, `f`, then the
  cup: this equation, on the positive side and on the negative one, is what
  makes the positive category and the opposite of the negative one feedback
  categories, and the inclusion preserves the feedback.
- No identity is asked on a mixed object and there is no snake equation: the
  snake of a cap and a cup goes from `X` to `∂X`. Hence a semicategory.
- The sliding of the feedback is two slidings, of the cup then of the cap
  (`sliding_from_cup_and_cap`): a morphism `k` on the memory of a loop
  slides through the cup to `neg k`, passes the morphism of the loop on
  another wire, then slides through the cap to `pos (∂k)`. The proof uses
  neither the sliding law of the positive category nor that its inclusion is
  injective, which with it gives the law.

The proof is a geometry of interaction. A term `t : X ⟶ Y` runs on the
morphisms of `C`: it takes `ψ : P ⊗ Y⁺ ⟶ B ⊗ N ⊗ Y⁻` to
`P ⊗ X⁺ ⟶ B ⊗ N ⊗ X⁻`, a positive morphism composed before `ψ`, a negative
one after it, a cup whiskering it and a cap feeding it back. Equal terms run
the same (`interaction_sound`), each law of feedback used by one equation:
vanishing and joining by the cap of the unit and of a tensor, sliding by its
dinaturality, strength and tightening by the two loops. A positive morphism
runs the identity of its codomain to itself, hence faithful. A term followed
by a morphism of `C` with its output bent by a cup is what the term runs it
to, bent, by induction on the term, hence full.

A `CompactSemicategory` is this reading with nothing of `C` left in it: a
positive and a negative feedback category `pos` and `neg`, objects the pairs
of an object of each, morphisms compared up to `eqv`, the half-delays
`posHalf` from `pos` to `neg` and `negHalf` back, feedback functors with
either composite the delay (`half_delays_feedback`),
`cup X : (X, posHalf X) ⟶ I` for `X` positive and
`cap Y : I ⟶ (negHalf Y, Y)` for `Y` negative, and the laws the equations of
`Eqv` are instances of. The well typed terms are one, `Term.compact C`, with
`C` on both sides: that its positive and negative morphisms are
subcategories is the faithfulness above, on each side. It is the free one on
`C`: a feedback functor `F` from `C` to the positive category of a compact
semicategory `D` evaluates a term in `D`, the negative side through the
half-delay of `D`, equal terms evaluate the same (`eval_sound`), and this
evaluation is a functor of compact semicategories that is `F` on `C`
(`free_exists`), the only one up to `eqv` (`free_unique`).

- Both half-delays preserve the feedback, a law of compact semicategories
  the reading above does not say. Freeness uses that of `posHalf`: the
  evaluation relates the negative loop of `F f` to the half-delay of its
  positive loop. That of `negHalf` is why a feedback category is asked the
  sixth law: the composite of the half-delays is the delay, which then
  preserves the feedback in the positive and the negative category of every
  compact semicategory, so a feedback category whose delay does not is
  embedded in none. On the terms `negHalf` is the delay of `C`, and the law
  is that of `C`. `abc.FeedbackCategory` asks it too, and the property
  matrix checks it on every feedback category of the Python; nothing here
  says whether it follows from the five other laws.
- A composition of two terms that do not compose is the first one, picked by
  excluded middle on the equality of objects: the laws say nothing of it.
- The negative morphisms are a subcategory, the opposite of `C`
  (`inclusion_faithful_neg`), but nothing says a term between negative
  objects is a negative morphism: a term runs from its codomain, which
  cancels cups and not caps
  ([next#973](https://github.com/rel-int/discopy-next/issues/973)).
- No symmetry, so no `wait`, and no theorem links `StrictFeedback` to the
  compiled `DisCoLean.ABC.FeedbackCategory`, which states the same six laws
  and does not ask the delay to be a functor. Its feedback takes a morphism
  and a memory, or a number of wires, and reads the domain and the codomain
  off the morphism, which an untyped `StrictFeedback` cannot: the link has
  to go from the compiled structure to the strict one
  ([next#973](https://github.com/rel-int/discopy-next/issues/973)).
- The Python counterpart is `interaction.Semicompact`, over a symmetric
  feedback category: the forward leg and the backward leg a term runs to,
  with a residual and a delayed memory. No theorem says it is the compact
  semicategory of terms, nor the free one: the Python is tested, not proved.

## Lamping's rules keep the execution of an active pair

[`DisCoLean/Statements/Interaction.lean`](DisCoLean/Statements/Interaction.lean)
restates what is proved of `lamping`, the interaction system of Gonthier,
Abadi and Lévy in [`discopy/interaction.py`](../discopy/interaction.py). A
token carries a context, a stack of marks for each level. An agent pushes the
context of a token that enters one of its auxiliary ports and pops that of one
entering its principal port, where the token stops if the context cannot be
popped. The execution of an active pair, `redex`, takes a token from an
auxiliary port of one agent to an auxiliary port of the other. The files of
`DisCoLean/Interaction/` import no Mathlib.

- Two agents of the same shape and level let every token through by the port
  it entered, with the context it had (`annihilation`). The beta rule is the
  case of an abstraction and an application, which are of one shape.
- Two agents of different levels send every token the way the net of their
  copies does, each copy lifted by the other agent (`commutation`): one above
  a croissant goes a level down, one above a bracket a level up, as
  `discopy.interaction.LEVELS` says. This holds for any two shapes, erasers
  included.
- With no croissant and no bracket no level changes (`commutation_nodes`),
  which is the abstract algorithm on fans indexed by their level, as in
  elementary affine logic.
- Two agents of the same level and of different shapes stop every token
  (`stuck`): `lamping` has no rule for them, and none is needed.
- An agent pushes back what it popped (`partial_bijection`).

No `sorry` stands in for what follows: it is not stated in Lean
([next#1117](https://github.com/rel-int/discopy-next/issues/1117)).

- A context is a function from the levels to stacks, where the Python has a
  tuple with every level beyond its last empty, and an agent is a shape and a
  level: there is no net. That a rule which keeps the execution of a pair
  keeps that of any net the pair is in is the functoriality of `Execution`
  into the `Int` of partial functions, which the Python has by construction
  and the Lean does not model.
- `commuted`, the execution of the net two agents commute to, is written from
  the wiring of `discopy.interaction.commute`: pop the copy of the second
  agent, then push the copy of the first. It is a definition, not a theorem
  about a net.
- The readback of the sharing graph of a term is its beta normal form:
  neither `Net.sharing` nor `readback` is modelled, and
  `test_readback_is_the_normal_form` in `test/interaction.py` checks it on
  random terms, before and after reduction.
- No differential test links these definitions to
  `discopy.interaction.Context`: the Python is tested, not proved.
## The retracts of a reflexive object are cartesian closed

[`DisCoLean/Statements/Karoubi.lean`](DisCoLean/Statements/Karoubi.lean)
restates Scott's theorem: in a cartesian closed category `C`, an object `U`
with `U ⟶[C] U` a retract of it has its idempotents form a cartesian closed
category (`retracts_cartesianClosed'`), the full subcategory `Retracts U` of
Mathlib's `Karoubi C` on the idempotents on `U`. The choices made:

- The products are Church's pairs `λz. z x y` in `U`, coerced by the
  idempotents, and the terminal object the constant idempotent on a point of
  `U`, the abstraction `λx.λy.x`: the reflexive object is all the theorem
  assumes, not that `U ⊗ U` is a retract of `U` too.
- The Python counterpart is `karoubi.Retract`, Python's `object` with its
  coercions, e.g. `bool` and `str`, as idempotents, and `karoubi.Typed`. No
  theorem is about it: Python functions are not a category Lean can state,
  and the property matrix checks the laws on sampled inputs instead.

The same file restates that the Karoubi envelope `K`, from semicategories to
categories, is the **right** adjoint of the functor `U` forgetting identities,
`U ⊣ K`: a functor `C ⥤ K S` is a semifunctor `U C ⟶ S`, the idempotent on
the image of `A` being the image of `𝟙 A` (`adjunction_bijective`), naturally
in `C` and `S`, with both triangle identities (`triangles`). The choices made:

- The left adjoint of `U` adjoins identities. The envelope is a left adjoint
  only on categories, to the inclusion of the Cauchy complete ones and up to
  equivalence, which is not stated.
- `Cat` and `SemiCat` are not built as categories: the adjunction is the
  natural bijection of homs and the triangle identities, as equalities of
  functors and semifunctors. `K` sends a semicategory with objects in
  `Type u` and morphisms in `Type v` to a category with objects in
  `Type (max u v)`.

## Planar double-pushout rewriting is sound

[`DisCoLean/Statements/CMap.lean`](DisCoLean/Statements/CMap.lean)
models the rewriting of [`CMap`](../discopy/combinatorial.py) as of `dc8abfe`:
`complement` sweeps the kept boxes with the hole as one more box, `context`
reads the order of the sweep as a `Match`, and `Match.substitute` puts a
diagram in the hole. A diagram has a map when its layers run from the wires
of its domain to those of its codomain meeting its boxes, each with the names
of its wires (`Runs`). Proved: what a sweep returns decodes to a diagram with
the map (`encode_sound`), putting the pattern back gives the host's map
(`match_sound`, the doctest of `CMap.match`), and putting the right side of a
rule gives a diagram whose map is the host's with the image replaced
(`rewrite_sound`, the double pushout).

- Where a state goes, `CMap.gap`, is any function: soundness holds whatever
  it answers. Completeness, that the sweep finds an order on every map some
  line sweeps, rests on the faces of the planar map and is not proved, so
  neither is that every pushout complement is found.
- `CMap.homomorphisms` and `CMap.hole` are not modelled: the kept boxes and
  the wires of the hole are hypotheses; `match_sound` and `rewrite_sound`
  also assume that the boxes of the host are the kept ones and the image.
- One box per layer, no colours, as in the premonoidal model, and no
  scalars apart from boxes: loops and spacial components are not modelled.
- There is no differential test against the Python.

## The ZW calculus is sound and universal

[`DisCoLean/Statements/ZW.lean`](DisCoLean/Statements/ZW.lean) is about the
qubit ZW calculus of Hadzihasanovic over a commutative ring `R`
(arXiv:1709.08086, Chapter 5), which no module of DisCoPy implements:
`discopy.photonic.core.zw` is the bosonic calculus. A diagram is a term on
eight generators, typed by its numbers of wires, and its matrix has the bit
strings of its outputs for rows and those of its inputs for columns. Proved,
over every commutative ring: two diagrams the rules prove equal have the same
matrix (`sound`), every matrix is that of its normal form (`universal`), two
diagrams have the same matrix exactly when they have the same normal form
(`nf_unique`), and two diagrams with the same matrix are equal by the rules
(`complete`), so the rules prove two diagrams equal exactly when they have the
same matrix (`eqv_iff`).

- Completeness, Theorem 5.27 of the thesis, is proved in two steps.
  [`DisCoLean/ZW/Completeness.lean`](DisCoLean/ZW/Completeness.lean) shows that
  two diagrams with the same matrix are equal in the calculus when the states
  in normal form are closed under each generator applied at any position
  (`complete_of_closure`).
  [`DisCoLean/ZW/Closure.lean`](DisCoLean/ZW/Closure.lean) proves the closure
  under the swap and under a label, and
  [`DisCoLean/ZW/States.lean`](DisCoLean/ZW/States.lean) under the cup, `w₂`,
  `w₃` and `z₃`, from the tensor of two states in normal form
  ([`DisCoLean/ZW/Tensor.lean`](DisCoLean/ZW/Tensor.lean)), and
  [`DisCoLean/ZW/Cap.lean`](DisCoLean/ZW/Cap.lean) under the cap, which is a
  negation, `m`, a negation and the counit of `w`, and
  [`DisCoLean/ZW/Cross.lean`](DisCoLean/ZW/Cross.lean) under the crossing,
  which on the first two wires of a controlled state exchanges the two middle
  branches and negates the last.
  [`DisCoLean/ZW/Complete.lean`](DisCoLean/ZW/Complete.lean) puts the eight
  closures together.
- The rules are the finite ones of Definitions 4.29 and 5.3 to 5.9 as
  transcribed in [`DisCoLean/ZW/Rules.lean`](DisCoLean/ZW/Rules.lean), not the
  spider schemes at the end of Section 5.2: equation (5.3) stands for `frm`
  and `frm'`, as the thesis allows, and `m` is the mirror image of the
  thesis's picture. Completeness holds for these rules; no person has yet
  checked the transcription against the thesis figures.
- The normal form is built by recursion on the wires from controlled states,
  not from spiders of every arity.
- An axiom with no label is checked by the kernel on the matrices over the
  integers, and the map from the integers carries it to every ring.
- The symmetry is natural in every diagram by a rule, not by one rule per
  generator.

How to build and run it is in
[CONTRIBUTING.md](../CONTRIBUTING.md#run-the-lean-proofs).
