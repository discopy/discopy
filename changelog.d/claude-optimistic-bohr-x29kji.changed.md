A functor from a symmetric category asks the level of its codomain rather
than its attributes: a permutation goes to the codomain's own `permutation`
of the images of the wires when it is a `SymmetricCategory`, and swap by
swap otherwise. `symmetric.Diagram.permutation` takes a permutation of blocks
of wires and widens it into one native `Permutation` box, where it was a
composition of swaps (`Permutation.to_swaps` still gives those).
`stream.Stream`, which had a swap, and `drawing.Drawing`, which had a
permutation, are `SymmetricCategory`, and `Drawing.swap` draws one. The
matrix then checks `scalar_sliding` and `crossing` on streams up to
the same reordering of their memory as `interchanging` ([next#514](https://github.com/rel-int/discopy-next/pull/514)).
