# Biproduct merges stay boxes

## Context

The [level rule](2026-11-28-a-hypergraph-declares-its-level.md) let a
biproduct hypergraph fuse copies and merges into one spider. This made a
copy then a merge the identity, losing one of its two paths
([next#1072, S1-3](https://github.com/rel-int/discopy-next/issues/1072)).

## Decision

Use the same representation as for other Markov categories without the
Frobenius laws. Spiders copy and discard. Merges, including noise, are boxes.

## Consequences

These hypergraphs no longer declare a dagger or a supply of commutative
monoids. Decoding keeps successive matrices separate: multiplying them can
erase a merge followed by discard. That composite and two separate discards
are equal as matrices of paths, but distinct as hypergraphs
([next#1198](https://github.com/rel-int/discopy-next/issues/1198)).

## Status

Accepted, 2026-12-10, implemented by
[next#1199](https://github.com/rel-int/discopy-next/pull/1199).
