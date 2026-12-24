# Traced starts at monoidal

## Context

[Traced levels with duals](2026-11-26-traced-levels-with-duals.md) made `feedback.cat` the free
`abc.DelayCategory`, a category with a delay and no tensor, the part of a feedback category
that needs none. `discopy.traced` later mirrored every level of `feedback`, `cat` included:
`traced.cat` was the free category whose delay is the identity, with a time step that raised.
Alexis ruled on 2026-12-21: "feedback.cat made sense for defining the delay, traced.cat doesn't
make any sense, remove it".

## Decision

- `discopy.traced` has a module per monoidal level of `feedback`, from `traced.monoidal` up,
  and none for `cat`: a trace needs a tensor, and a category whose delay is the identity is
  just a category, i.e. `discopy.cat`.
- `feedback.cat` stays, since the delay is defined without a tensor.

## Consequences

`discopy.traced.cat` is removed with no alias: an import of it, or a serialised arrow naming
it, fails. Nothing in DisCoPy imported it.

## Status

Accepted, 2026-12-21, [#1274](https://github.com/rel-int/discopy-next/pull/1274).
