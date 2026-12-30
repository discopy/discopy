The free category with copy and discard is `discopy.copydiscard`, and so are
the modules built on it: `closed`, `feedback`, `feedback.closed`, `dataflow`
and `linear` each have a `copydiscard` module in place of their `markov` one,
which stays a deprecated alias. `markov.Merge` stays a deprecated alias of
`comarkov.Merge`
([next#1063](https://github.com/rel-int/discopy-next/pull/1063)).
