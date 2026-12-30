The string of a `rewrite.Rewrite` reads back for identities, composites and
daggers: a layer's atoms are its steps, not the layer itself, and
`Rewrite.environment` binds `Id` to the identity one dimension up from its
argument ([next#1047](https://github.com/rel-int/discopy-next/issues/1047)).
