# Tensor and Channel are siblings of Matrix

## Context

Every functor class declares in `requires` the abstract base class its codomain must subclass,
the rule Alexis (toumix) approved on 2026-11-27 with the functor codomain inventory: "otherwise
all your propostions make sense", then, for the arrays, "yes let's go". `tensor.Tensor`
subclassed `matrix.Matrix` and `quantum.channel.Channel` subclassed `Tensor`, so each inherited
the category of its parent: a tensor was a biproduct category whose direct sum it does not have,
and a channel a hypergraph category whose merge it does not have. `main` declared the laws of
each failing on the subclass. On 2026-12-03 he ruled on the array itself: "yes array is dagger",
and on the functor into channels, "yeah compact sounds right".

## Decision

- `matrix.Array` holds what the three share: the array, its `dtype`, sums, `map`, `resolvent`,
  the identity `delay` and the conjugate transpose. It is an `abc.DaggerCategory` and no
  monoidal category.
- `Matrix`, `Tensor` and `Channel` are siblings on it, each declaring the category its own
  monoidal product makes: a biproduct category for the direct sum, a hypergraph category for the
  Kronecker product, a dagger compact and comarkov category for the doubled CQ product, not
  Markov since discarding a copy of a quantum wire decoheres it.
- A law a class does not have is not declared failing on it: it is not inherited at all.

## Consequences

- `isinstance(t, Matrix)` is false for a tensor or a channel; code that wants any array tests
  `Array`.
- `Channel.trace` takes a CQ memory `mem=` alone, a CQ type being a classical and a quantum
  block with no last wire, and the laws and rules that split a type into wires are declared
  inapplicable on it.
- `quantum.channel.Functor` is to require `abc.CompactCategory` once every functor class
  declares `requires`.

## Status

Accepted, 2026-12-03. Carried out by
[next#771](https://github.com/rel-int/discopy-next/pull/771); `requires` is planned in
[next#932](https://github.com/rel-int/discopy-next/pull/932).
