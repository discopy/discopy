# A hypergraph declares its level

## Context

Every functor class declares in `requires` the abstract base class its codomain must subclass.
`Hypergraph[C]` declared `DaggerMonoidalCategory` whatever `C` was, and `CMap[C]`
`CompactCategory`, so the functor `from_diagram` builds into them was rejected at every level
that is not monoidal, and `symmetric.CMap` declared 45 compact laws inapplicable. Dropping to a
monoidal functor would make spiders, cups and copies boxes, which loses the faithfulness the
hypergraph is for. Alexis ruled on 2026-11-28: "yes they should declare their level but the main
issue is the contravariance: monogamous acyclic hypergraphs are a subclass of hypergraphs but the
symmetric monoidal categories they represent are a superclass of hypergraph categories", then, on
the offsets of a planar hypergraph, "for boundary connected the offset can be computed from the
structure alone", and, on a category with copies and merges but no Frobenius law, "merge is a box
copy is wiring". On 2026-12-03, on next#514, he ruled that the subscript gives the level and "the
same should apply to CMap: it should only declare as much structure as its base category does",
which `Hypergraph.levels` and `CMap.levels` carry out.

## Decision

- Subclassing follows the structure, not the terms. `Hypergraph[C]` subclasses the levels of `C`
  that `Hypergraph.levels` reads off it, set when the subscript is built. No subscript subclasses
  another.
- The inclusion of terms is checked on the instance. `Hypergraph.scan_level`, called by
  `__init__` unless `_scan=False`, refuses a wiring that is no morphism of the level: spiders with
  two ports below rigid, one producer below Markov, one consumer below comarkov, monogamous
  otherwise; cycles only with a symmetric trace or along cups; planarity below symmetric.
- A Markov category that is neither a hypergraph nor a biproduct category copies on its spiders
  and keeps its merges as boxes (`Hypergraph.keeps_merges_as_boxes`): spiders for both would
  prove the Frobenius law. Its hypergraphs are not comarkov, and a function into several wires is
  the permutation and the merges it factors into. A biproduct category keeps both as spiders,
  which `discopy.biproduct` reads as matrices of paths.
- A hypergraph is a dagger category when its category is, unless the category is Markov or
  comarkov and neither a hypergraph nor a biproduct category: the dagger of a copy, a spider,
  would be a merge. The bare `Hypergraph` is a `MonoidalCategory`, and a subclass that is not a
  subscript, e.g. the hypergraphs of optyx, declares its dagger itself.
- Below symmetric, `to_diagram` places a state where the faces of its map put it; an offset only
  places a scalar.

## Consequences

- A wiring off its level fails when it is built, not in `to_diagram`, e.g.
  `Hypergraph[symmetric.Diagram].copy(x)`.
- `Hypergraph.glue` and `EGraph.reduced` build with `_scan=False`: the first may close a cycle that
  a plug opens again, the second stores egg's tables, which are not left-monogamous.
- `neural.Network` loses its `Spider` and declares its merge laws failing, compared on the nose,
  and `closed.markov.Hypergraph` and `lambek.abstract.Hypergraph` have no dagger to declare
  failing.

## Status

Superseded by [`2026-12-10-biproduct-merges-stay-boxes.md`](2026-12-10-biproduct-merges-stay-boxes.md)
for the biproduct exception only.
