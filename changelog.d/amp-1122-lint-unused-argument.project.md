pylint's `fail-on` passes on `main` again: the unused arguments of
`photonic.core.diagram.Box.lambdify`, the three `delay`s of `discopy.traced`
that are the identity, and `quantum.circuit`'s `grad` are disabled with their
reason ([next#1122](https://github.com/rel-int/discopy-next/issues/1122)).
