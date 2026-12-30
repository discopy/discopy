Three quadratic costs are gone. `hypergraph.Rewriter` keeps its boxes ranked
in a topological order as it rewrites, so that `is_convex` stops at the last
box writing into a match and `Rewriter.normalize` is linear on a chain. A
composition or a cut of `Hypergraph` checks the types of the spiders it fuses
or touches, passed as its new `unchecked` keyword, and a tensor checks none,
since its spiders were checked already. The trace or feedback of `n` wires of
a `feedback.Diagram` builds its nest of `n` boxes in one pass, with a
`monoidal.Ty` built with `_scan=False` taking its wires as given
([next#908](https://github.com/rel-int/discopy-next/pull/908)).
