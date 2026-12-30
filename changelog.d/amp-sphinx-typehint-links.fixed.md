The API docs link each name of a type to what it means in the module that
writes it, so a type parameter, e.g. the `X` of `abc.Category.ax`, no longer
links to `quantum.zx.X` and `Tensor` in an axiom links to `testable.Tensor`;
the build's "more than one target found" warnings go from 2,220 to 35
([next#1038](https://github.com/rel-int/discopy-next/pull/1038)).
