`closed.markov.Diagram.to_term` builds its tuples and let statements,
`Tuple.eval` its packs and `TermBase.eval_unpacked` its unpacks at the level
of the diagram rather than `closed.markov`, so that the abstract diagram of a
categorial parse, e.g. `lambek.abstract.Diagram.from_categorial(d).to_term()`,
no longer raises `TypeError`
([next#952](https://github.com/rel-int/discopy-next/pull/952)).
