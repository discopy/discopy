# A functor requires the category of its codomain

## Context

A functor class said which category it maps into only by its default `cod`, and its `__call__`
tested the codomain for the structure it needed with `hasattr`, falling back to `ob_map` and
`ar_map` when it was missing: a symmetric functor sent a swap to a braid in a balanced codomain,
a linear functor sent a bang through `ar_map` into tensors, a monoidal functor folded a layer
into a Kleisli category with `@`. Alexis (toumix) approved the functor codomain inventory on
2026-11-27, "otherwise all your propostions make sense", as the rule that every functor class
declares the abc its codomain must subclass and the constructor raises when it does not; the
first slice, `matrix.Array`, is
[`2026-12-03-tensor-and-channel-are-siblings-of-matrix.md`](2026-12-03-tensor-and-channel-are-siblings-of-matrix.md).
On 2026-12-03 he ruled on the open cases: "yeah ofc linear functors require LinearCategory",
the dual rail is "braided ofc", a pregroup functor requires a rigid category ("ribbon is a
subclass of rigid"), "yes everything declares its level", and `quantum.channel.Functor`
requires a compact category.

## Decision

- `cat.Functor.requires`, `abc.Category` by default, is the abc a codomain must subclass, and
  the constructor raises a `TypeError` naming both when it does not.
- The functor of each level requires the abc of that level, e.g. `abc.SymmetricCategory` for
  `symmetric.Functor`; a dual rail requires `abc.BraidedCategory`, a pregroup functor
  `abc.RigidCategory`, `quantum.channel.Functor` `abc.CompactCategory`.
- A functor into a category of a lower level is the functor of that level,
  `Functor.below(cod)`, which now also skips the classes whose `requires` the codomain lacks.
- A codomain declares its level, e.g. `lambek.cfg.Operad` is an `abc.Category`; a branch of
  `__call__` that tested the codomain for structure its `requires` guarantees is deleted.

## Consequences

- A symmetric functor into balanced diagrams, a linear functor into tensors and a monoidal
  functor into a Kleisli `multiplicative.Channel` raise at construction. The first two map
  with `Functor.below(cod)`; the third has no functor until the Kleisli channel declares a
  monoidal category.
- The optyx term compiler maps a term into channels layer by layer, since optyx channels are
  no linear category; a hypergraph of biproduct diagrams sends a matrix box to its plumbing
  itself, as its functor is now the Markov one.
- A functor class of two levels whose meet has no abc, e.g. `feedback.markov.Functor`,
  requires the abc of the first base in its method resolution order.

## Status

Accepted, 2026-12-04. Carried out by
[next#932](https://github.com/rel-int/discopy-next/pull/932).
