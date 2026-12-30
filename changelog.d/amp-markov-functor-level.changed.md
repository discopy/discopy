`markov.Diagram.cofunction`, `comarkov.Diagram.function` and `biproduct.Diagram.matrix` take
a block per type and widen it into one native box, as `symmetric.Diagram.permutation` does,
and the Markov, comarkov and biproduct functors call them on their codomain rather than
asking whether it has a `Cofunction`, `Function` or `Matrix` box
([next#996](https://github.com/rel-int/discopy-next/pull/996)).
