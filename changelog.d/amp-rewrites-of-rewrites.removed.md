The classmethod `whisker(other)` of `abc.MonoidalCategory`, `abc.ColouredMonoid` and
`monoidal.Layer`: `@` does its work. The arguments `above` and `below` of `Rewrite.whisker` and
its positional arguments: it takes `left` and `right` by keyword only. A diagram `above=f` is now
`left=f`, a diagram `below=g` is now `right=g`, and a type beside a rewrite is `X @ rewrite`
([next#1048](https://github.com/rel-int/discopy-next/pull/1048)).
