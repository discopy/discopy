`optyx.core.zx.And` and `Or`: the dagger keeps the number of bits instead of
passing the flag as-is, and a daggered gate has the types it is evaluated
with, `bit -> bit ** n` ([next#292](https://github.com/rel-int/discopy-next/issues/292)); `optyx.core.zx.SWAP` evaluates, as its
`truncation` is no longer an unbound function set on the instance
([next#293](https://github.com/rel-int/discopy-next/issues/293)).
