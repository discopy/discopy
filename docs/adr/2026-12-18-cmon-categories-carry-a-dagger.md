# CMon-categories carry a dagger

## Context

[`2026-11-30-rigs-and-polynomial-functors.md`](2026-11-30-rigs-and-polynomial-functors.md)
made `rig.CMonCategory` a sibling of `abc.DaggerCategory` under `abc.Category`, and left
`cat.Arrow` out of it: "only the scalars are `CMonCategory`s for now". `cat.Arrow` has `zero`
and `Sum` all the same, so `discopy.lean` found no compiled class extending both of its
structures, read it as a `DaggerCategory` alone, and `to_lean` raised `Unsupported` on the zero
and the sums of `cat` arrows and of `monoidal` diagrams.

toumix called it a bug in the hierarchy on 2026-12-18: every category comes with a designated
wide dagger subcategory, which functors preserve, so a CMon-category has one too, while a dagger
category need not be enriched in monoids. The designated dagger is the signature of
[next#1211](https://github.com/rel-int/discopy-next/issues/1211).

## Decision

- `CMonCategory` extends `DaggerCategory`, in `discopy.rig` and in `DisCoLean/ABC.lean`, and its
  `Functor` extends that of `DaggerCategory`, so it preserves the dagger. `DaggerCategory`
  states nothing about sums.
- A category whose dagger is defined on fewer arrows weakens or fails the laws of the dagger, as
  `rigid.Diagram` already does. A `Rig`'s dagger is the identity, since the product of every
  rig here commutes, and `Complex` takes the conjugate.
- `rig.CMonMonoidalCategory` is a `CMonCategory` and an `abc.DaggerMonoidalCategory` whose
  tensor is bilinear: `tensor_bilinearity` and `tensor_zero_absorption`.
- `cat.Arrow` is a `CMonCategory` and `monoidal.Diagram` a `CMonMonoidalCategory`, so every free
  category inherits its sums, and `to_lean` compiles them to `add` and `zero`. `Matrix` stays out.
- A `cat.Sum` stays a list under `==`, but an `Equation` compares sums as the multisets of their
  terms, `rewrite.termwise`, at every level, rewrites included, so the laws of a CMon-category
  hold in every free category. From symmetric categories on, each term is compared as a hypergraph, which cannot encode a sum; this
  is the rule `frobenius.Equation` already followed.
- A functor of a lower level, chosen by `cat.Functor.below`, does not require its codomain to
  have sums: it sends a sum to the sum of the images of its terms when it meets one, as before.

This reverses the bullet of the rigs record that left `cat.Arrow` out and leaves the rest of it
standing, so that record is not superseded.

## Consequences

Every free category is checked against the laws of a CMon-category, which add the terms they are
given. Its strategy draws no sums: `cat.Arrow` declares the rules `plus` and `nil` inapplicable to
the search, since a law such as `trace_iteration` would put a sum under a trace, whose trace need
not be the sum of the traces and which no hypergraph encodes. Its Lean statements name
`CMonCategory` or `CMonMonoidalCategory` where they named `DaggerCategory` or
`DaggerMonoidalCategory`. Equality of sums by `==` waits on
the work that unifies sums. The designated dagger moves down to `abc.Category` only with
next#1211.

## Status

Superseded by [`2026-12-18-every-category-designates-its-daggers.md`](2026-12-18-every-category-designates-its-daggers.md).
