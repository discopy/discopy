The `Nat` of a closed level has no exponential: `Nat(1) << Nat(2)` and `>>` raise a
`TypeError` saying so instead of failing to count the wires of an `Over`, while a `Nat` may
still be an exponent
([next#1016](https://github.com/rel-int/discopy-next/issues/1016)).
