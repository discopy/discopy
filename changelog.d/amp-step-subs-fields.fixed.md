A rewrite step's `subs` and `lambdify` substitute in each of its fields that
is a diagram, e.g. the boxes of a `monoidal.Interchanging` or a slide, and its
`free_symbols` counts theirs, so the step they give is the one built from the
substituted diagrams ([next#972](https://github.com/rel-int/discopy-next/issues/972)).
