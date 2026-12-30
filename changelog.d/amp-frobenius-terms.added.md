`discopy.frobenius.TermBase` is the relational machine calculus of Barrett,
Castle and Heijltjes (LICS 2024). A value used as a term pushes it and its
`dagger` pops it. `N << M` is a `Sequence` that runs `M` then `N`, `+` a
`Choice` and `.star()` a `Star`. `A.exists(lambda x: ..., phase=p)` binds a
fresh variable whose spider has phase `p`, so zx diagrams have terms too.
`A(lambda x: ...)` is a `Kappa`, which binds its variables to the wires it
pops and is compiled to an `Exists` only by `desugar()`. It is only outermost
or the head of a
`let`, and a kappa in a kappa is refused until #931 builds it as a lambda.
`let(t, lambda x: ...)` binds what `t` pushes in a body, and `t.at('a')`
pushes on another stack. The head of a stack is its first wire, so a term
reads from left to right as its outputs do, and the terms that markov prints
read here too. A term evaluates by running the machine on spiders into a
`Hypergraph` in the category of its boxes, `Diagram.to_term` reads any
frobenius diagram back in normal form, with any number of outputs, and the
dagger of a term evaluates to the new `Diagram.converse`. Its laws include
beta for a variable used once, scope extrusion and the exchange of binders, with `∃x. M = M` declared
failing, since an unused binder is a spider with no leg. A frobenius
`Equation` compares a formal `Sum` as the multiset of the hypergraphs of its
terms, and a sum reads back as a choice
([next#734](https://github.com/rel-int/discopy-next/pull/734)).
