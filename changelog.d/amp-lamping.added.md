Lamping's algorithm for optimal reduction in `discopy.interaction`: `lamping`,
the interaction system of Gonthier, Abadi and Lévy with fans, croissants and
brackets at each level, of which fans indexed by a level alone are a special
case. `Net.sharing` is the sharing graph of a lambda term, and `Context` the
token of the context semantics, under which the `Execution` into `Int` of
partial functions is invariant. `readback` reads the beta normal form of a
term off the execution of its sharing graph, however far it is reduced,
through the functor (`Net.readback`) or by walking the net in place
(`Rewriter.execute`, `Rewriter.readback`); it does not read a net of level
fans alone, with no croissant and no bracket
([next#1112](https://github.com/rel-int/discopy-next/issues/1112))
([next#1109](https://github.com/rel-int/discopy-next/pull/1109)).
