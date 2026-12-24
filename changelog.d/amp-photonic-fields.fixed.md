`photonic.Swap` takes the type of a mode, e.g. `Swap(1, 2, typ=qmode)`, so its delay is the swap
of delayed modes. `photonic.Gate` takes `dom` and `cod` as numbers of modes or as types, so
`Gate.delay()` builds the delayed gate instead of raising. The dagger and conjugate of a delayed
gate, `HadamardBS` included, keep the delay
([next#1003](https://github.com/rel-int/discopy-next/pull/1003)).
