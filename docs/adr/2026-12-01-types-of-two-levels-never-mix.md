# Types of two levels never mix

## Context

[Each level has its types](2026-11-21-a-type-of-its-level.md) gave every level of the hierarchy a
`Ty` of its own, and read a type of another level as one of the level it meets, by `Ty.cast_ty`:
at the boundary of a box, a diagram, a hypergraph or a map, in a layer, in the image of a functor,
in a tensor of types and in a pickle written while two levels shared their types.
[#834](https://github.com/rel-int/discopy-next/pull/834) made a box refuse a type of a level that
is neither above nor below its own, and [#835](https://github.com/rel-int/discopy-next/pull/835)
folded `cast_ty` into `Ty.cast`.

On [#763](https://github.com/rel-int/discopy-next/pull/763), toumix ruled on 2026-12-01 that he
sees no good reason for types of different levels to live in the same diagram, and then that
casting between levels goes altogether: "let's be as strict as possible, same reason why
functors into a codomain without the appropriate structure should raise".

## Decision

A type is of one level, `Ty.level`, the first level among the classes of its type that is no
natural number, so that the natural numbers of a level are of it. Nothing reads a type of one
level as one of another, and no type holds a wire of another level: `Ty.cast` returns a type of
its own level as it is and raises a `TypeError` naming both levels on any other, and every place
that cast a type calls it, so that the
boundary of a box, a layer, a hypergraph or a map, the tensor of two types and the image of an
object by a functor all raise on a type of another level, a level above or below included. The
atom of a closed type is a closed wire, a rigid wire among them, and the bang of a linear type is
a `Factory`, so that the bang of a categorial type with modalities is a closed wire too; a
closed type takes no `monoidal.Wire`, and a drawing draws a permutation with a box of its own
level. Moving a diagram from one level to another is a functor, or a method that applies one,
e.g. `to_ribbon`.

A functor sends a box concluding a rule of its domain to that rule of its codomain, and raises a
`TypeError` when its codomain does not declare the level of the rule, as a functor into a
category without the structure of its domain should, with no exception for an `ar_map` that
names the box. A construction into a category of a lower level, e.g. drawing a closed diagram,
its hypergraph or its map, or compiling a network to Python functions, is a plain functor of
that level: it uses `Functor.below(cod)`, the functor of the highest level, along the method
resolution order, whose rules `cod` has, whose `ar_map` maps the other generators as boxes,
e.g. an evaluation drawn as a box. A map over a Markov or comarkov category is one, as a map over a
hypergraph category is one: it keeps their copies and merges as boxes. A symmetric category is
a balanced one whose twist is the identity, as a symmetric diagram already was a balanced
diagram, so that a symmetric codomain, e.g. Python functions or lenses, has every level a
symmetric functor preserves.

A user category, `@factory class Recipe(symmetric.Diagram)`, that declares no `ob` is a level
of its own with a type of its own, so its boxes take `Recipe.ob`, not `symmetric.Ty`; one
that shares the types of its base says so with `ob = symmetric.Ty`.

The lambda terms of `closed.monoidal`, `Ty.__call__`, are biclosed: a `closed.symmetric`,
`compact` or `ribbon` type has no lambda terms of its own, and one applied to a name or a
Python function raises, where it was read as a biclosed type and lost its structure. It inherits
`Ty.__call__`, which builds a `closed.monoidal.Constant` or `Abstraction`, a box of biclosed
diagrams, and that box raises on its boundary of another level. Its kappa terms are unchanged.

## Consequences

- A box, a type or a diagram built from types of another module raises where it was read at its
  own level: `braided.Braid(monoidal.Ty('x'), monoidal.Ty('x'))` raises, as does
  `monoidal.Ty('x') @ braided.Ty('y')`.
- The image of an object by a functor is of the type of its codomain: an `ob_map` sending a type
  to one of another level raises.
- A tree written while two levels shared their types, before
  [#679](https://github.com/rel-int/discopy-next/pull/679), no longer loads, as those of a ribbon
  or a compact diagram holding pivotal types did not after #763, and neither does a pickle that
  holds types or wires of two levels, e.g. a tensor diagram of 0.6 with a rigid cup in it. A
  pickle that names the types of its level loads as it did.
- A functor sending a swap, a cup or another structural box to a category without that
  structure raises, whatever its `ar_map`.
- `abc.SymmetricCategory` subclasses `abc.BalancedCategory`, with the identity as its twist,
  so every symmetric category has `twist` and is checked against the laws of balanced ones, and
  `abc.HypergraphCategory` is a `ClosedMarkovCategory`, as a compact Markov category is.
- The hypergraph of a closed lambda term is that of its evaluation, as its drawing is; inside a
  diagram the term is one box of the hypergraph, as it is one box of the drawing.
- `x(lambda a: a)` raises for `x` of a closed level above biclosed: write the term on
  `closed.monoidal` types and apply a functor. Lambda terms at every closed level would be
  built per level as the generators are, which is left for later.

## Status

Accepted, 2026-12-01. Carried out by
[#838](https://github.com/rel-int/discopy-next/pull/838).
