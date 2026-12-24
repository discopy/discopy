`discopy.photonic`: the feedback loops of photonic and channel diagrams are
written once, in `discopy.photonic.stateful`, and the stationary-state solvers
of channel diagrams (`fix`, `power_fix`, `eigen_fix` and their certificate)
move to `discopy.photonic.fixpoint`, normalising by the trace in one function,
`fixpoint.normalise`; the methods of `channel.Diagram` keep their names
([next#1087](https://github.com/rel-int/discopy-next/pull/1087)).
