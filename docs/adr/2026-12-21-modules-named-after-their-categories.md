# Modules named after their categories

## Context

`discopy.frobenius` was the free hypergraph category, i.e. symmetric with a special commutative
Frobenius algebra on every wire, while every other level of the hierarchy is named after its
category: `compact`, `copydiscard`, `symmetric`. `discopy.hypergraph` beside it held the cospans
of labelled hypergraphs that encode its diagrams faithfully (Bonchi et al.) and the
double-pushout rewriting of every level below `cat`, and `discopy.cmap.CMap` the combinatorial
maps of the compact levels. The request of 2026-12-21 reads: "rename the module
`discopy.frobenius` to `discopy.hypergraph` [...] No compatibility shims unless something forces
one". A first cut put the cospans in `discopy.hypergraph.cospan`, which forced
`discopy/__init__.py` to import `hypergraph` before `monoidal`: a submodule loads its package
first, and every level below `cat` reads the cospans. toumix read the cycle as the hint that the
cospans belong at `discopy.cospan.hypergraph`, and asked the same day for `discopy.cmap.CMap` to
become `discopy.combinatorial.Map`.

## Decision

- `discopy.hypergraph` is the free hypergraph category, what `discopy.frobenius` was.
- `discopy.cospan` is a package of the data structures of cospans; `discopy.cospan.hypergraph`
  is what `discopy.hypergraph` was.
- `discopy.combinatorial.Map` is what `discopy.cmap.CMap` was, and the `CMap` of each level, e.g.
  `symmetric.CMap`, is its `Map`.
- No old name keeps an alias, as the closed split kept none
  (`2026-11-25-closed-is-a-package.md`). Nothing forces a shim, and `discopy/__init__.py` imports
  in the order it did.

## Consequences

- A serialised tree or a pickle saved under `frobenius.*`, `hypergraph.Hypergraph` or
  `cmap.CMap` does not load, and every repr prints the new names, e.g.
  `cospan.hypergraph.Hypergraph[hypergraph.Diagram](...)`.
- The name `hypergraph` always means the category: a module that reads the cospans imports
  `cospan` and writes `cospan.hypergraph.X`, so that `from discopy.comarkov import *` binds no
  `hypergraph` to the cospans.
- Names of laws, rewrites and methods keep their names: `Equation.frobenius_law` names the
  Frobenius algebra and `to_map` a map, not the module. The Lean model keeps `DisCoLean.CMap`.

## Status

Accepted, 2026-12-21, carried out by [#1295](https://github.com/rel-int/discopy-next/pull/1295).
