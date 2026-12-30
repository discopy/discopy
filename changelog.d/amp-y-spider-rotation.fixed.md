The rotation of a `quantum.zx.Y` spider is its transpose: its basis is not
real, so `Y(n, m, a).r` is no longer `Y(m, n, a)` but the spider turned once,
`Y(n, m, a).r`, whose array, dagger and `to_x` are those of the spider it turns
([next#1327](https://github.com/rel-int/discopy-next/issues/1327)).
