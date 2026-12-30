A hypergraph refuses to be built from a wiring that is no morphism of its
level, e.g. `Hypergraph[symmetric.Diagram].copy(x)` or a crossing in
`Hypergraph[monoidal.Diagram]`, which failed only in `to_diagram` before. A
Markov category that is neither a hypergraph nor a biproduct category, e.g.
`neural.Network`, keeps its merges as boxes, since a spider for both copy and
merge proved the Frobenius law: its hypergraphs are neither comarkov nor
dagger, and `Network` declares its merge laws failing. The bare `Hypergraph`
is no longer a dagger category, a subscript is one when its category is and
is not such a Markov or comarkov category.
Below symmetric categories, `Hypergraph.to_diagram` places a state where its
wiring puts it, so that a boundary-connected hypergraph needs no offset; an
offset only places a scalar
([next#783](https://github.com/rel-int/discopy-next/pull/783)).
