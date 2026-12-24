`Hypergraph.strategy`, which samples the symmetric levels and above, and
`CMap.strategy`, which samples the symmetric and compact levels only (a
Markov or hypergraph category has spiders that a map cannot draw), and the
laws of the conversions they rely on: `to_hypergraph` is a strict monoidal
functor, decoding is its section, maps agree with hypergraphs, foliation is
idempotent, and maps and hypergraphs read back from their diagrams and
their strings; a sampled Markov diagram reads back from its string only up
to interchange ([next#1](https://github.com/rel-int/discopy-next/pull/1)).
