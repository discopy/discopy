`monoidal.Ty.cast` refuses a type of a level below over other wires:
`Nat.cast(Ty('x'))` now raises a `TypeError`; it used to read the length of
the type and give `Nat(1)`. A `Hypergraph` and a `CMap` now read a string at
their boundary as a type, as a box does; they used to raise a `TypeError`
([next#835](https://github.com/rel-int/discopy-next/pull/835)).
