Objects, wires, types and boxes are ordered by one `Serialisable.compare`,
which `<`, `<=`, `>` and `>=` call: by factory, then by `serialised_attrs`
lexicographically, a tuple shortest first, then by `repr`, so that of two
terms with distinct `repr` exactly one is less, across levels too. Every
object class declares its `serialised_attrs`. Previously `cat.Ob` and
`cat.Box` compared names alone, a wire and a colour of one name were
incomparable, and `Ty('x') < Dim(2)` raised `AttributeError`
([next#923](https://github.com/rel-int/discopy-next/pull/923)).
