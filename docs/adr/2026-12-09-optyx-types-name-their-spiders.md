# Optyx types name their spiders

## Context

A diagram of `optyx.core` is a `frobenius.Diagram`, its cups, caps and traces bent with its
`Spider`, but it was compared up to a hypergraph whose functor was symmetric, so that every
spider stayed a box: a bit carries two Frobenius structures, the Z and the X spiders, and
neither was to dissolve into the wiring. So the laws of spiders, duals and traces held only
once a diagram was evaluated: `Diagram.swap(bit, bit).trace()` was not `Diagram.id(bit)`, and
the property matrix declared twenty-two of them failing
([#813](https://github.com/rel-int/discopy-next/issues/813)). toumix ruled on 2026-12-03,
relayed on #813: "make cups and spiders structural, with the type naming its Frobenius
structure". Circuits were built first, in
[`2026-12-08-circuits-have-structural-spiders.md`](2026-12-08-circuits-have-structural-spiders.md),
which left a wire with two Frobenius structures to this record.

## Decision

- The hypergraph of a core diagram is that of a hypergraph category: its functor is
  `frobenius.Functor`, and a `Spider` with no phase fuses in its wiring. A `Feedback` stays a
  box, as it was.
- A `Bit` names the Frobenius structure of the computational basis and a `Mode` that of the
  occupation numbers: those a `Spider` with no phase already evaluated to. Its cups and caps
  are those spiders, as they were.
- The other spiders are generators: `zx.Z`, `zx.X` and `zx.ZBox` have a phase, zero
  included, and a `zw.ZBox` has its amplitudes as its phase. They are boxes, whose evaluation
  gives their semantics: e.g. a `zx.Z` with phase zero, or a `zw.ZBox` whose amplitudes are
  all one, evaluates to the structural spider, as the gates of a circuit do, and a `zx.X` or a
  phased `zx.Z` does not.

## Consequences

- The laws of spiders, duals and traces hold of core diagrams on the nose; their
  declarations as failing are gone. A `zw.ZBox` rotates to the box with its legs swapped, and
  a `Mode` or a `Bit` casts a plain `Ty` it equals, as those laws need.
- `zx.Z(1, 2) >> zx.Z(2, 1)` is not the identity of a bit as a diagram: the X spider is not
  the structure of a bit, and a Z spider with phase zero is its own generator. Code that
  compared the two compares their evaluations.
- The frobenius functor daggers a feedforward before mapping it, which raises
  ([#1012](https://github.com/rel-int/discopy-next/issues/1012)): the law `generation` of core
  diagrams is declared failing on it, as that of channels was on #988.
- A `zw.ZBox` whose amplitudes are a function, which the matrix now draws in the laws it
  reaches, has no tree ([#1008](https://github.com/rel-int/discopy-next/issues/1008)): the
  law `serialisation` of core diagrams and of their hypergraphs is declared failing on it.

## Status

Accepted, 2026-12-09, carried out by [next#1011](https://github.com/rel-int/discopy-next/pull/1011).
