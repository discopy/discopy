# A closed category has no coevaluation

## Context

`discopy.closed` had a `Coeval` box, the dagger of `Eval`, at every closed level: `closed`,
`feedback.closed` and the categorial grammars of `lambek`. A closed category has no such
morphism unless its exponentials are dual objects (see
[Zeilberger, 2016](https://arxiv.org/abs/1512.06751)), so the box was there only for two
uses. `Curry.to_drawing` drew a curry as its argument then a coevaluation, traced over the
curried wires. `to_compact` turned a curry into the same trace, in `CMap` for `closed` and in
the diagram itself for `feedback.closed`.

Alexis (toumix) ruled on the architecture diagram of the syntax page on 2026-12-02: the
curry drawn as a trace is "a nice trick but too confusing", and "Coeval goes away altogether
it was never meant to be in closed". All of it can be drawn again once
`discopy.interaction.Net` is properly implemented.

## Decision

- A closed level has `Eval` and `Curry` and no coevaluation. `Eval.dagger` raises an
  `AxiomError`, as `Curry.dagger` does.
- A curry is drawn as its bubble.
- No closed diagram or map opens its curries into feedback: `to_compact` is gone from
  `closed`, `feedback.closed` and `CMap`.

## Consequences

- `Coeval`, `Diagram.coeval_factory` and `to_compact` are removed with no alias (ADR 1). A
  pickle or a tree that names a `Coeval` no longer loads.
- A closed functor maps `Eval` and `Curry`, and no coevaluation. A diagram that holds a
  curry has a `CMap` only as an opaque `Curry` box, and a lambda term's map keeps its curries
  closed.
- The consequence of `2026-11-25-feedback-and-linear-are-packages.md` that
  `closed.Diagram.to_compact` is `feedback.closed.Diagram.to_compact` no longer applies.
  Neither method exists any more.

## Status

Accepted, 2026-12-02. [next#870](https://github.com/rel-int/discopy-next/pull/870) carries it
out.
