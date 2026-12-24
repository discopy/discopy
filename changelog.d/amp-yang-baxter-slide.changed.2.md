`braided.DoubleBraiding` and `rigid.Snaking` replace `braided.Unbraid` and
`rigid.Unsnake`. The old imports no longer work. The new steps introduce
a braid and its inverse or a snake. To cancel them, use
`DoubleBraiding(X, Y).dagger()` or `Snaking(X).dagger()`
([next#1230](https://github.com/rel-int/discopy-next/pull/1230)).
