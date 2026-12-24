The `*_factory` class attributes are gone: each generator is a factory declared
once, with `@Diagram.factory` above its class, e.g. `symmetric.Diagram.Swap`,
and every level below builds the subclass it needs on first access, or reuses
that of its base when the class depends on no level, e.g. `markov.Swap`, so
that a module writes only the classes it changes, with `@Diagram.extend`. A
generator concluding a rule, e.g. `Braid` of `BraidedCategory.atomic_braid`, knows
its `rule` and its `premises`, which a functor reads instead of matching the
class of each box. A box rebuilds, serialises and prints its `repr` from its
fields, and a box built from the arguments of its constructor, e.g. a swap or a
cup, subclasses `cat.Structural`, which gives them to a pickle and a delay. An
optyx box keeps the arguments of its constructor, named by its
`serialised_attrs`, so that it rebuilds, prints and serialises as any other,
and its tree changes accordingly. `feedback.structural_boxes` is gone with the
`Wait`, `Feedback`, `Feedforward` and `Trace` factories. The class attribute
`factory` that the `@factory` decorator sets is now spelled `ar`, as it already
was too, freeing the name for `@Diagram.factory`. The objects `ob` of a diagram
category, the `Atom` of a type and its `Nat` are factories too, so that a level
whose type adds nothing writes none, and a class assigned in a level's body to
the name of a factory it inherits extends it rather than hiding it from the
levels below. A functor sends a box missing from its `ar_map` to the box of its
codomain with the same name and data, an atom missing from its `ob_map` to the
atom of the same name and a constant to the constant of the same name, raising
a `KeyError` only when its codomain has no such generator, e.g. `Matrix`. A
permutation is the conclusion of the rule `SymmetricCategory.permuting`, which
every symmetric category derives: `symmetric.Diagram.permutation` is one native
`Permutation` box, `Diagram.swaps` its composite of swaps, and a functor into a
category with braids and no permutations sends it to its swaps. A functor sends
a generator to the rule of its codomain only when the codomain subclasses the
level declaring it, `Rule.level`, so every codomain declares its level:
`Matrix` and `python.additive.Function` are balanced, `Tensor` a hypergraph
category, `Drawing` symmetric, and `Hypergraph[C]` and `Stream[C]` inherit the
levels of `C` they implement. The laws `generation` and `box_transparency` of
`monoidal.Diagram`, checked on every box each level builds, replace
`testable.assert_structural_boxes`. `ribbon` and `compact` have wires of their
own rather than those of `pivotal`, so that a diagram holds the types of its
own level only: `pivotal.Ty('x') != ribbon.Ty('x')`, a ribbon or compact box
refuses a pivotal type, and a tree or a pickle written before, holding pivotal
types in a ribbon or compact diagram, no longer loads. Reading or assigning an
old `*_factory` still works, with a `DeprecationWarning`. The rewrites of a
level are `Diagram.Rewrite`, their steps `Rewrite.Box` and their layers
`Rewrite.Layer`, in place of `rewrite_factory`, `box_factory` and
`generator_factory`. The braid words, matchings, Brauer diagrams and tangles of
a level's plumbing, and the matrices of `biproduct`, are factories too:
`Diagram.Plumbing` and `Diagram.Layer` replace `plumbing_factory` and
`layer_factory`. The terms of a level are factories of its `TermBase`, its
`Let` and, at the feedback levels, its `TraceTerm` included, and those of a
closed type are factories of the type, its `Lambda` and `Kappa` included
([next#763](https://github.com/rel-int/discopy-next/pull/763)).
