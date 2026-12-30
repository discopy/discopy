The `proof` of `frobenius.Fusing` along two wires and of `frobenius.LegCrossing`
of the two inputs of a spider is now the rewrite of instances of `fusing`,
`eye_popping` and `leg_crossing` it is derived as, and `Fusing` whiskers its
spiders only by non-empty types, so that a `Spider(0, 2)`, `Spider(2, 0)` or
`Spider(1, 1)` stays a spider in its domain. The other shapes do not follow
from these laws, see [next#1309](https://github.com/rel-int/discopy-next/issues/1309)
([next#1308](https://github.com/rel-int/discopy-next/pull/1308)).
