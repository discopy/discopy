**Breaking:** the conjugate half of a doubled channel is mirrored, as the
conjugate of a dagger compact category is: `CQ(c, q).double()` is
`c @ q @ q.r`, e.g. `Dim(2, 3, 4, 4, 3)` for `CQ(Dim(2), Dim(3, 4))`, and
`Channel.double(f)` is `f @ f.conjugate()`, so the cups of a discard nest.
The array of a channel follows: with two or more quantum wires on one
side, e.g. `(Ket(0, 0) >> H @ qubit >> CX).eval(mixed=True).array`, the
conjugate axes come in reverse, `rho[i, j, l, k]` where the last release
had `rho[i, j, k, l]`. Channels with at most one quantum wire per side,
and photonic doubles, which pair each wire with its conjugate, are
unchanged: `photonic.channel.Channel.mirror` relabels between the two
layouts at the boundary, so a photonic double costs no layer more.
`Channel.to_tree` writes `"convention": "diagrammatic"`; `from_tree`
converts a tree without it, with an `"array"` or an `"inside"`, by
reversing each conjugate block, so every saved entry keeps its meaning
([next#1121](https://github.com/rel-int/discopy-next/pull/1121)).
