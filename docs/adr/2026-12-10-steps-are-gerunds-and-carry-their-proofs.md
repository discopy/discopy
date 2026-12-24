# Steps are gerunds and carry their proofs

## Context

[#1015](https://github.com/rel-int/discopy-next/pull/1015) made the laws of `discopy.abc` and the
axioms of NPR ([BonchiEtAl24](https://arxiv.org/abs/2401.07055), Fig. 9) rewrite steps: a law is
an `Inequation` or an `Equation` of its category, and its instance at some arguments is a step
of `discopy.rewrite`. The steps were verbs (`Interchange`, `Slide`, `Erase`, `Iterate`) and so
were some laws (`double_negation`), and a derived rule such as iteration in `peirce.beta` had
its proof as a free function (`lemma`) next to helpers that composed lists of steps in the
order of their region (`compose`). The black region reverses the order. toumix ruled on the names and the
structure in thread
[T-01a259c7](https://ampcode.com/threads/T-01a259c7-75bb-76e5-ba42-d9b5ea876a46) on 2026-12-10,
and named the laws after their steps on 2026-12-11. On 2026-12-15 he
[chose `Interchanging`](https://github.com/rel-int/discopy-next/pull/1015#issuecomment-7747515215)
for the interchange of two boxes.

## Decision

A step is a gerund and its law is named after it: the axiom method is the step's gerund in
lower case, so the law `interchanging` returns an `Interchanging` step, `braid_sliding` a `BraidSliding`, `copying` a
`Copying` and `double_cutting` a `DoubleCutting`.

[Direction is structure](https://github.com/rel-int/discopy-next/pull/1015#issuecomment-7764961482).
Use the same `Braid`, `Twist` and `BraidSliding` classes for both directions. A caption such as
`Deiterating` describes `Iterating` read backwards, without introducing another step class.
Reversing a rewrite exchanges its source and target without taking their daggers. For
example, we can reverse a snake equation even though neither the rigid cup nor the rigid
cap has a dagger. In a pivotal category the cup and cap are each other's daggers.

A rule that builds a generator takes no gerund, e.g.
`atomic_braid` and `atomic_twist`, which leaves `braiding` and `twist_sliding` to the laws.
The law `twist_sliding` states naturality of the twist. It reserves the name of
`balanced.TwistSliding` in [#1235](https://github.com/rel-int/discopy-next/pull/1235).
Until that pull request lands, the law has no dedicated step. The law `double_twisting`
cancels `n` twists with `n` inverse twists. Where two
sides cannot be one law, because their terms live in different homs, the law takes a suffix,
e.g. `tightening_left` and `tightening_right`, `curling_cap` and `curling_cup`. A law with no step
yet keeps its noun, e.g. `hexagon_left`, which holds on the nose.

A derived step is a generating 2-cell like any other, with a `proof` property: the 3-cell, an
`Equation` of the rewrites of its category, from the step to a rewrite of axioms and other
steps. A `rewrite.Functor` that sends each step to its proof unfolds a rewrite into axioms;
nothing else expands lemmas. A rewrite is carried into a cut by `negative` and
`Rewrite.bubble`, as `~step` does.

A law of Peirce's regions is stated once, in white, as `cls.entailment(left, right)`: the step
`cls.Inequation(left, right)` in `Assertion` and `cls.Inequation(right, left)` in `Denial`, so
that its `Denial` instance is the black figure. Every step stores its terms in the order it
goes, domain first, and is sound as written, read with `<=` in a model; the `Inequation` of
`Denial` is the ordinary one.

## Consequences

- Renamed steps keep no alias, as for modules ([2026-11-20](2026-11-20-renames-take-no-alias.md)):
  branches stacked on #1015, e.g. [#1046](https://github.com/rel-int/discopy-next/pull/1046),
  rename their uses when they merge it.
- A step goes from its first term to its last in either region: `entailment` is the one place
  that reads the region, so a black law stated with `cls.Inequation` directly is not reversed.
- Deiteration stays a law of `peirce.alpha`: two of the eight cases of iteration in `beta`
  need lemmas not derived yet, [#1045](https://github.com/rel-int/discopy-next/issues/1045),
  and their `proof` is `None`.
- A proof in the black region is the dagger of its chain read backwards, the inequations of
  `Denial` already going the other way.

## Status

Accepted, 2026-12-10, amended 2026-12-11, 2026-12-15 and 2026-12-16, carried out by [#1015](https://github.com/rel-int/discopy-next/pull/1015).
