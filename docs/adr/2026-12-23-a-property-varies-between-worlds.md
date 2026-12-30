# A property varies between worlds

## Context

`peirce.beta` has formulas of higher order, where a quantifier over `X >> Prop` ranges over the
subsets of `X`, and `peirce.gamma` has bubbles for necessity and possibility, but no formula had
a modality and a gamma model could not read a quantifier over properties. A graph of the
propositions of Spinoza's Ethics needed both: proposition 29 of Part I, "Nothing in the universe
is contingent", says that whatever property a thing has, it has by necessity,
`∀P ∀x. P(x) → □P(x)`. If `P` is one subset for every world, this holds in every model and says
nothing. Asked whether a property should vary between worlds, toumix ruled on 2026-12-23:
"ah yes varying is good".

## Decision

- In a `gamma.Model`, `Prop` is the set of propositions, i.e. of sets of worlds, so that a
  property, a value of `X >> Prop`, is a subset of `X` at each world. Individuals, and functions
  between them, are the same at every world.
- Two properties are equal when they agree at every world, not at the current one. The diagram
  of a formula names an abstraction by a property equal to it, so it says so with a bubble of its
  own, `Everywhere`, which reads every world whether or not necessity reaches it.
- The formulas of gamma are a level of their own, `gamma.Sort` and `gamma.Formula`, as types of
  two levels never mix. `Formula.from_beta` is the functor from those of beta, e.g. those that
  `montague` gives, and reads their constants `Necessary` and `Possible` as connectives.

## Consequences

- With two worlds, two individuals have 16 properties rather than 4, and a model is that much
  slower to read.
- The rigid reading is still a formula: a property that does not vary is one with
  `∀x. Everywhere(P(x)) ∨ Everywhere(¬P(x))`.
- `Diagram.to_formula` gives a `gamma.Formula` on a gamma diagram, and reads the bubbles of
  necessity and possibility back. It still refuses those of an agent, e.g. `Believe`.

## Status

Accepted, 2026-12-23, carried out by the pull request that adds this record.
