# A fast implementation is a special method of the general class it agrees with

## Context

[`2026-11-14-fast-beside-slow.md`](2026-11-14-fast-beside-slow.md) let a specialised
implementation land beside the general one that checks it, and interaction nets landed as a
module of their own, `discopy.inet`, with classes of its own (`Symbol`, `Signature`, `Net`,
`Rewriter`) on flat port lists. toumix ruled on 2026-12-02, in thread
[T-cbc292e0](https://ampcode.com/threads/T-cbc292e0-cdc6-4be9-b5e9-91af2d65dac6), that this
reinvents an interface: "we should not reinvent any new interface, only implement special methods
for faster interaction net rewrites". An interaction net is a compact diagram whose boxes are
agents, a box with one principal port, and its rewrites fit in the `Int` construction, so it lives
in `discopy.interaction`, which imports `discopy.compact`
([next#854](https://github.com/rel-int/discopy-next/pull/854)).

## Decision

A fast implementation is not a class hierarchy of its own: it is a subclass of the general data
structure, e.g. `interaction.Net(compact.Diagram)` with `Agent` boxes, and its speed comes from
special methods on it, e.g. `Net.reduce` with an `interaction.Rewriter(hypergraph.Rewriter)` that
finds active pairs without a search. Its results are those of the general construction, checked
against it, as the superseded record asked.

## Consequences

- `discopy.inet` is removed, before any release: `interaction.Net`, `Agent`, `System`,
  `combinators` and `Rewriter` replace it.
- A net inherits the laws of `compact.Diagram` in the property matrix, and states its own, e.g.
  `Net.strong_confluence`.
- A fast method costs the structure it specialises: a net reduced in place goes through its
  hypergraph, not a flat port list of its own.

## Status

Accepted, 2026-12-03, carried out by [next#854](https://github.com/rel-int/discopy-next/pull/854).
