# The free category with copy and discard is `copydiscard`, `markov` its quotient

## Context

`discopy.markov` was the free symmetric category with a supply of commutative comonoids, and
its docstring hedged about that name: discard is not natural on its diagrams, so they form
what Fritz and Liang call the free gs-monoidal, or copy-discard, category rather than a
Markov category, which asks discard to be natural. The modules built on it, `closed.markov`,
`feedback.markov`, `feedback.closed.markov`, `dataflow.markov` and `linear.markov`, carried
the same name. toumix ruled on 2026-12-10: "rename the `markov` module to `copydiscard`, and
remove the caveats in its docs", then: "add `markov` back as a real module, the free Markov
category, i.e. copy-discard where discard is natural".

## Decision

- The free category with copy and discard is `discopy.copydiscard`, and each module built on
  it is `copydiscard` in its package: `closed.copydiscard`, `feedback.copydiscard`,
  `feedback.closed.copydiscard`, `dataflow.copydiscard` and `linear.copydiscard`. Its docs
  say what the category is and what holds of it, with no caveat about its name.
- `discopy.markov` is the free Markov category: its classes subclass those of `copydiscard`
  and share its layers, its boxes are affine, and its `Equation` compares the hypergraphs of
  `Diagram.remove_discarded`, which deletes every box whose outputs are all discarded,
  with their discards, until none is left. Removing a box never gives another a reader, so
  the normal form does not depend on the order, and two diagrams are equal in the free Markov
  category exactly when their normal forms are isomorphic hypergraphs.
- A tree or a pickle saved under `markov` loads as a diagram of the new `markov`, a quotient
  of the copy-discard diagram it was saved as, with the same layers and boxes; only
  `markov.Merge` stays a deprecated alias, of `comarkov.Merge`. A box saved with
  `is_affine=False` does not load, as no box of a Markov category is one.
- The nested `markov` modules stay for one release as deprecated aliases of their
  `copydiscard` module, as `discopy.traced` does: their packages import them, so that a tree
  naming one loads in a fresh process, and each has an `__all__` for star imports. A Markov
  level of `closed`, `feedback`, `dataflow` and `linear` is left to a later ruling.

## Consequences

- A serialised copy-discard diagram now names `copydiscard.Diagram`.
- The abstract classes keep their names: `abc.MarkovCategory`, `abc.ClosedMarkovCategory`,
  and the classes named after them, `op.Markov`, `lens.Markov`, `para.Markov` and
  `egraph.Markov`. So does `comarkov`, the dual of `copydiscard`.
- `biproduct` extends `copydiscard`, not `markov`: a biproduct diagram compares its own way.

## Status

Accepted, 2026-12-10, carried out by [#1063](https://github.com/rel-int/discopy-next/pull/1063).
