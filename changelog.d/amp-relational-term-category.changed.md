A term of the relational machine calculus declares the category it evaluates in,
`frobenius.TermBase[C]`, e.g. `Kappa[markov.Diagram]`, rather than evaluating in the category of
its boxes; a term with no subscript is a term of `frobenius.Diagram`, and `Diagram.to_term` gives
one of the category of the diagram
([next#1268](https://github.com/rel-int/discopy-next/pull/1268)).
