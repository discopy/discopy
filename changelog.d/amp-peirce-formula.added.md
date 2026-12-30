`peirce.alpha.Formula` and `peirce.beta.Formula`, closed Markov terms of a
`Sort` with the connectives `Top`, `Bottom`, `Not`, `And`, `Or`, `Implies`,
`Iff` and, in beta, `Forall(T)`, `Exists(T)` and `Eq(T)` of any sort `T`, so
that higher-order logic types as it is; each dunder (`~`, `&`, `|`, `^`, `<=`,
`>=`) applies a connective, a call applies a term to its arguments one after
the other and a Python lambda is an abstraction; a formula whose constants are
named by identifiers prints as Python that reads back and, with `to_latex`, as
on the board; `formula.eval(model)` evaluates it on finite sets, higher sorts on all
their functions, `formula.to_diagram()` gives its existential graph, through
membership and evaluation boxes above order one, and `diagram.to_formula()`
reads an existential graph back
([next#958](https://github.com/rel-int/discopy-next/pull/958)).
