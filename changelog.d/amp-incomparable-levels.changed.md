A box, a diagram or a whiskering of one level refuses a type of a level
that is neither above nor below its own:
`markov.Box('f', comarkov.Ty('x'), comarkov.Ty('x'))` raises a `TypeError`,
and no longer reads the type as a `markov.Ty`. `Ty.cast` reads a type
of a level below only, so that a box agrees with the tensor of two types,
which raised already
([next#834](https://github.com/rel-int/discopy-next/pull/834)).
