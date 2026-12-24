# Drawings are string diagrams, and pasting diagrams are their duals

## Context

`discopy.drawing.planegraph` held `Drawing`, the category of plane graphs that every diagram is
sent to by `to_drawing`, and whose layout the DisCoLean proof is about. On 2026-12-22 toumix asked
for pasting diagrams, the Poincaré duals of string diagrams: "implemented as a new module
discopy.drawing.pasting with the current module renamed to discopy.drawing.string both with a
class Diagram which replaces the current Drawing". The design questions were settled on
[next#1329](https://github.com/rel-int/discopy-next/pull/1329) the same day.

## Decision

- `discopy.drawing.string` is what `discopy.drawing.planegraph` was, and `string.Diagram` is what
  `Drawing` was, with the same layout, behaviour and pictures.
- `discopy.drawing.pasting.Diagram` is the Poincaré dual of a `string.Diagram`: regions are
  points, wires are arrows from the region on their left to the region on their right, and boxes
  are 2-cells from the path of their inputs to that of their outputs. It is computed from the
  string layout, not laid out by a functor of its own.
- `discopy.drawing` exports no bare `Diagram`: code writes `string.Diagram` and
  `pasting.Diagram`, which never read as `monoidal.Diagram`.
- No old name keeps an alias, as `2026-11-20-renames-take-no-alias.md` rules.

## Consequences

- Code importing `discopy.drawing.planegraph` or `discopy.drawing.Drawing` breaks, and the open
  branches that use them are fixed when they next merge `main`.
- `to_drawing` keeps its name: it gives a `string.Diagram`.
- Every level that draws a string diagram draws a pasting diagram, with no second layout to keep
  consistent with the first.

## Status

Accepted, 2026-12-22. The rename is carried out by [next#1343](https://github.com/rel-int/discopy-next/pull/1343), and `pasting.Diagram` by [next#1329](https://github.com/rel-int/discopy-next/pull/1329).
