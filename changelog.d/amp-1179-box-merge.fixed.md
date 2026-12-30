A box of `biproduct` or `traced.biproduct` builds a copy, a merge or a matrix
in its category, as its diagrams do: `Box.from_matrix` built the `Matrix` box
only when called on the category itself, and on a box class it went back and
forth with `cofunction` until a `RecursionError`
([next#1179](https://github.com/rel-int/discopy-next/issues/1179)).
