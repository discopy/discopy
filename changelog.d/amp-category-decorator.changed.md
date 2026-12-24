The decorator `discopy.utils.factory`, re-exported as `discopy.cat.factory`,
which marks a class as the arrows of a category by setting `cls.ar = cls`, is
renamed `category`, with no alias: `@category class Recipe(symmetric.Diagram)`,
so that `factory` only names the generators of a free category,
`@Diagram.factory`. The parameter of `interaction.Int` is `C`, no longer
`category`, which the import would shadow
([next#953](https://github.com/rel-int/discopy-next/pull/953)).
