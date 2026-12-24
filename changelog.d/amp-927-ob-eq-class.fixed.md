`cat.Ob.__eq__` compares classes, as `monoidal.Wire.__eq__` does, so a
`cat.Ob` no longer equals an instance of a subclass with the same name and a
different hash, e.g. a `monoidal.Colour`
([next#927](https://github.com/rel-int/discopy-next/issues/927)).
