Subscripting a subclass of a subscripted class, e.g. `Circuit[float]`, raises
`TypeError` instead of building another class. A permutation with no boundary
at a level whose objects have no `Nat`, e.g. `tensor.Diagram.permutation([1, 0])`,
raises a `TypeError` asking for the boundary instead of a mixed-level error
([next#445](https://github.com/rel-int/discopy-next/issues/445),
[next#1039](https://github.com/rel-int/discopy-next/pull/1039)).
