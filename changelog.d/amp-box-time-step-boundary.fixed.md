A feedback box built with a `time_step` on a boundary below it, e.g.
`Box('f', x, y, time_step=1)`, delays that boundary, as `from_args` does,
so it is the delay of `Box('f', x, y)` and resets to it, at the `cat` and
the monoidal levels alike, where its `reset()` used to raise
`NotImplementedError`. A boundary already at its time step stays as given
([next#779](https://github.com/rel-int/discopy-next/issues/779)).
