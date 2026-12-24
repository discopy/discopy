# Symmetric exponentials are isomorphic

## Context

`abc.ClosedSymmetricCategory.currying_symmetry` stated that currying on the left equals
currying on the right after a swap, which takes the two exponentials `y << x` and `x >> y` to
be one object. They are one in `closed.symmetric` and in `python.multiplicative`, and not in a
compact category, whose exponentials are `y @ x.l` and `x.r @ y`, so
[`2026-11-25-closed-is-a-package.md`](2026-11-25-closed-is-a-package.md) declared the law
inapplicable to every `abc.CompactCategory`
([#1017](https://github.com/rel-int/discopy-next/issues/1017)). A residuated monoid whose
exponentials are equal objects would not hold of compact types either. daydream6728 ruled on
2026-12-09: "would it make sense to instead require the existence of a natural isomorphism
between X >> Y and Y << X?", then "go ahead with the natural iso".

## Decision

- A symmetric closed category relates its exponentials by a morphism, not by equality of
  objects: `ClosedSymmetricCategory.exponential_swap(base, exponent)` is
  `base << exponent -> exponent >> base`, the right curry of the left evaluation after a swap,
  and `left=False` gives its inverse, the left curry of the right evaluation after a swap.
- `currying_symmetry` states that the left curry followed by `exponential_swap` is the right
  curry after a swap. No law states that `exponential_swap` is invertible: it follows from the
  currying laws and the naturality of the swap, as `currying_symmetry` itself does. The law is
  kept because a category implements its right curry apart from its left one, and the law
  checks that they agree.
- The objects of a symmetric closed category are bounded by `abc.ResiduatedMonoid`, with no
  law of their own relating `<<` and `>>`.

## Consequences

- This reverses one consequence of
  [`2026-11-25-closed-is-a-package.md`](2026-11-25-closed-is-a-package.md), that
  `currying_symmetry` is inapplicable to every `abc.CompactCategory`, and leaves its decision
  standing, so that record is not superseded.
- `currying_symmetry` applies to compact categories and holds there. Its two sides are not
  equal as lists of layers: `exponential_swap` adds a cap and a cup, which form a snake with
  the curry. A compact category compares diagrams by their hypergraphs, where the snake is a
  wire, and there the two sides are equal. `interaction.Compact` declares the law
  inapplicable, as it does its other currying laws, because a pair of types has no single
  number of atoms to curry.
- In a category whose exponentials are one object, such as Python functions,
  `exponential_swap` is the identity extensionally, not syntactically.
- `ClosedSymmetricCategory` has no axiom independent of those of a symmetric
  `ClosedMonoidalCategory`: a symmetric category closed on one side is closed on the other.

## Status

Accepted, 2026-12-09, carried out by [#1021](https://github.com/rel-int/discopy-next/pull/1021).
