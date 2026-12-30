`Matrix.subs` leaves the entries with no symbol, where it replaced them by the
symbol. A mixed circuit box no longer equals the pure box of the same array,
its dagger and its rotation no longer evaluate to the box, and
`quantum.channel.Functor` defaults to `complex`, where it dropped imaginary
parts ([next#1419](https://github.com/rel-int/discopy-next/pull/1419)).
