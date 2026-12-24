# Circuits have structural spiders

## Context

A `quantum.circuit.Circuit` built its spiders, cups and caps out of gates: `Copy`, `Match` and
the discard of a bit, and `CX`, `H` and the kets and bras of zero on a qubit. A circuit is
compared up to its hypergraph, which keeps gates as boxes, so the laws of spiders, duals and
traces held only once a circuit was evaluated: `Circuit.swap(bit, bit).trace()` was not
`Circuit.id(bit)`, and the property matrix declared twenty-two of them failing
([#807](https://github.com/rel-int/discopy-next/issues/807)). toumix ruled on 2026-12-03,
relayed on #807: "make cups and spiders structural, with the type naming its Frobenius
structure", for circuits and for the diagrams of `optyx.core`
([#813](https://github.com/rel-int/discopy-next/issues/813)).

## Decision

- The spiders, cups and caps of a circuit are the structural boxes of `tensor`, which `Circuit`
  inherits: `Circuit.copy(bit)` is `Spider(1, 2, bit)`, which fuses in the hypergraph.
- A `Digit` and a `Qudit` name the Frobenius structure of the computational basis, the one the
  gates evaluated to: the classical copy on a bit, the Z spider on a qubit, doubled in a
  channel. Their evaluation is unchanged.
- The gates stay gates: `Copy()`, `Match()`, `Discard(bit)` and `MixedState(bit)` are boxes a
  backend runs, equal to the spiders once evaluated, not as circuits.
  `Circuit.to_gates` makes the structural boxes of gates, and `to_tk`, `to_pennylane` and the
  mixed `to_tn` call it.

## Consequences

- The laws of spiders, duals and traces hold of circuits on the nose; their declarations as
  failing are gone.
- A circuit built with a cup, a cap, a trace or a spider is not equal to the one built with
  the gates; code that compared the two compares `to_gates()` or the evaluations.
- A circuit drawing shows a cup as a cup: the baseline `quantum/functor-example.svg` changed.
- A spider with a phase on a circuit type is a box, where it raised when built: it has no
  gates, and its evaluation raises
  ([#802](https://github.com/rel-int/discopy-next/issues/802)).
- A wire with two Frobenius structures, e.g. the Z and X spiders of a bit in `optyx`, is the
  question of #813.

## Status

Accepted, 2026-12-08, on the default of the question asked on
[next#987](https://github.com/rel-int/discopy-next/pull/987), which carries it out.
