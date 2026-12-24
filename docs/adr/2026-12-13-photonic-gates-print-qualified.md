# Photonic gates print qualified

## Context

STYLE.md asks that `eval(str(x)) == x` in the environment of a type, and the string of a
photonic channel did not read back for 22 of the 27 gates its strategy samples
([#809](https://github.com/rel-int/discopy-next/issues/809)). A gate printed its name: some
names are not Python (`|0>` for `qubits.Ket(0)`), some name no class (`Loss(0.5)` for
`modes.PhotonLoss(0.5)`, `AddInt(2)` for `classical.Add(2)`), and `Measure`, `Encode` and
`Discard` each name a class in `channel`, `qubits` and `modes`. The question was asked on
2026-12-11 with three options, and its default (a) was taken on 2026-12-13 with no objection.

## Decision

- A gate of `qubits`, `modes` or `classical` prints its constructor call qualified by its
  module, e.g. `qubits.Ket(0)`, `modes.BBS(0.25)`, `classical.Add(2)`: its representation
  without the leading `photonic.`.
- The environment of a channel diagram binds `qubits`, `modes` and `classical`.
- Any other channel prints as a box: a free one, such as `Channel("f", ...)`, by its bare name.
- A drawing labels a gate by its name, as before, so `modes.PhotonLoss(0.5)` still draws as
  `Loss(0.5)`.

## Consequences

- The string of a channel diagram is longer: `qubits.Ket(0) >> qubits.H()` for what printed
  `|0> >> H`, and a gate whose name differs from its call, e.g. `modes.Gate(..., 'U')`,
  prints the call.
- `channel.Measure`, `channel.Encode` and `channel.Discard` still print their bare names, which
  the environment binds to their classes: the law assumes them away rather than reading them
  back.

## Status

Accepted, 2026-12-13, carried out by [#1271](https://github.com/rel-int/discopy-next/pull/1271).
