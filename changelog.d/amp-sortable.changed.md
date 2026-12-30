The syntactic order of terms, `order_key`, `compare`, `<`, `<=`, `>` and
`>=`, moves from `testable.Serialisable` to a mixin of its own,
`testable.Sortable`, which objects, arrows and terms inherit as before, so
that a serialisable type such as a matrix or a formula can give `<=` a
meaning of its own
([next#952](https://github.com/rel-int/discopy-next/pull/952)).
