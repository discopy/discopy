A box's drawing attributes belong to it: `monoidal.Box.drawing_attributes`
gives the ones it was given that differ from its constructor's and the
defaults, and its `repr` and `to_tree` carry them, so a drawing's `repr` reads
back its bubbles and swaps; equality still ignores them. A `Sum` is one box:
it has no `__iter__` or `__len__` over its terms, which `.terms` gives, so its
`normal_form()` and `depth()` no longer fail, and the zero sum is false
([next#445](https://github.com/rel-int/discopy-next/issues/445),
[next#942](https://github.com/rel-int/discopy-next/issues/942),
[next#1039](https://github.com/rel-int/discopy-next/pull/1039)).
