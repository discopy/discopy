The reading law of terms holds on the nose at every level:
`t.closure().eval().to_term() == t.closure().canonical_form()`. The canonical form of a feedback
term orders its state by first use, and a kappa closes the feedback binders in its body over the
variables they capture in the order it binds them, outermost first. So the canonical form absorbs
sliding, which alpha-equivalence no longer has to
([next#924](https://github.com/rel-int/discopy-next/pull/924)).
