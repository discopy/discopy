`hypergraph.Hypergraph[C]`, `cmap.CMap[C]` and `interaction.Diagram[C]`
declare as much structure as `C` has, through `subscript_bases`: a
hypergraph has the levels of `C` whose methods it implements (no currying
unless `C` is compact, no delayed feedback over a dataflow category); a map
has the levels of `C` up to compact, where before it was compact for every
`C`; and an integer diagram is compact, with a `swap`, when `C` is symmetric. A functor
into them then reaches their own `permutation`, and the matrix checks the
laws of each level they now declare ([next#514](https://github.com/rel-int/discopy-next/pull/514)).
