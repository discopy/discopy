On circuits, `discard` is the trace and `noise` the maximally mixed state, one
`Discard` or `MixedState` per wire, and so are `copy` and `merge` with no leg.
So `eval` of a circuit that discards a qubit this way gives a `Channel` rather
than a `Tensor`.
The Z spiders that post-select and prepare are `spiders(1, 0, x)` and
`spiders(0, 1, x)`. Copying a qubit then discarding a copy decoheres it, so
`copy_counitality` and `merge_unitality` are declared failing ([next#1471](https://github.com/rel-int/discopy-next/pull/1471)).
