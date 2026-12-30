# Every category designates its daggers

## Context

[`2026-12-18-cmon-categories-carry-a-dagger.md`](2026-12-18-cmon-categories-carry-a-dagger.md)
put `rig.CMonCategory` under `abc.DaggerCategory` and left the designated dagger on
`DaggerCategory`. toumix ruled the same day, on
[next#1258](https://github.com/rel-int/discopy-next/pull/1258), that there is no
`DaggerCategory`: every category comes with a designated wide dagger subcategory, marked by a
boolean attribute `has_dagger`, which functors preserve. The same ruling asked for the laws that
were missing: the dagger is a strict monoidal functor, braids and twists are unitary, pivotal
cups and caps are each other's dagger and so are spiders. It asked for the braid group relations
in the equality of braided diagrams, Yang-Baxter included, without the word problem for knots.

## Decision

- `abc.Category` has the property `has_dagger`, true of the identities alone by default, an
  identity being one by structure or by an equation that decides it, never by one that only
  samples, as that of Python functions does: Python functions and Kleisli channels share one
  identity for each domain, which composition and tensor keep, a
  `dagger()` that is the identity on them, `is_unitary`, and the laws `dagger_subcategory`,
  `dagger_involution` and `dagger_contravariance` over the new sort `Dagger[C1, A, B]` of the
  morphisms with a dagger. A category that designates more sets `has_dagger = True`, e.g.
  `cat.Arrow`, `Array`, `CMap`, `Drawing`, `Cospan`, `Rig`, a hypergraph over a category
  with daggers, and the dagger envelope of `karoubi`; an integer diagram has one when its inside
  does.
- `abc.DaggerCategory`, `abc.DaggerMonoidalCategory`, `abc.DaggerDataflowCategory` and the class
  method `has_dagger()` are removed. `MonoidalCategory` states `dagger_monoidality` and
  `dagger_unit`; `DataflowCategory` states `head_dagger`, `tail_dagger` and
  `followed_by_unitarity`, the last rejecting a followed-by outside the designated daggers;
  `Groupoid` has a dagger on every arrow; `CMonCategory` extends `Category`.
- `BraidedCategory.braid_unitarity`, `BalancedCategory.twist_unitarity`,
  `PivotalCategory.cup_dagger` and `HypergraphCategory.spider_dagger` are new. Cups are stated on
  pivotal categories, not rigid ones, whose adjoints differ. An example outside the designated
  daggers is rejected, and a category that designates none of its braids, cups or spiders, e.g.
  Python functions, declares the law inapplicable.
- A functor sends a daggered box to the dagger of its image when the image has one, else reads it
  off its `ar_map`; in `DisCoLean/ABC.lean`, `Category.Functor` has `map_has_dagger` and
  `map_dagger` on the morphisms with a dagger only.
- `braided.BraidWord.from_diagram` reads each maximal run of layers of braids, and twists, as a
  word and folds it into one `BraidWord` in Garside normal form (`BraidWord.normal_form`, or its
  symmetric form `N^-1 P` with `symmetric=True`) followed by the twists of each wire, and the
  `Equation` of braided, balanced and ribbon diagrams compares up to it. It decides equality only:
  a diagram is never replaced or drawn by it. A braid does not slide past a box, so naturality
  across boxes and closed diagrams stay out.
- The inverse of a braid or a twist is its dagger in the free categories, and their equality
  cancels a braid or a twist with its inverse: that is the axiom up to which braids and twists are
  unitary, so `braid_unitarity` restates `braiding` there. `braid_inverse`, `twist_inverse` and
  the `atomic_inverse_*` rules stay, for the categories whose braids have no designated dagger,
  e.g. Python functions or `hopf.Intertwiner`.

## Consequences

`braid_unitarity`, `twist_unitarity`, `braiding` and `double_twisting` hold in the free braided,
balanced and ribbon categories. Stored braid words read off the fraction `N⁻¹P` of positive
braids, which does not expand a negative braid into powers of the half twist. Normal forms of
random words grow, so equality of long braids is slow: about 8 ms for 20 crossings on 4 wires
and 250 ms for 60 on 6.

`DisCoLean/ABC.lean` states the dagger laws of categories, monoidal and braided categories, but
not those of balanced, pivotal or hypergraph categories, as on `main`: its generator translates a
law by running its Python on symbols, and the traced and closed laws count the wires of a type,
`len(x)`, the balanced ones build an object from `cls.ob()`, neither of which a symbol has. Every
class built on these is skipped, with the reason listed at the top of the file, so
`twist_unitarity`, `cup_dagger` and `spider_dagger` are checked in Python alone.

## Status

Accepted, 2026-12-18, [next#1258](https://github.com/rel-int/discopy-next/pull/1258).
