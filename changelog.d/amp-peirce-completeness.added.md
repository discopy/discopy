`Formula.to_lean` translates the headline of `discopy.peirce.beta` to Lean.
`DisCoLean/Statements/Peirce.lean` proves it: for any signature, Lean's NPR
derives exactly the diagram inclusions that hold in every model, including
the empty model. Python's `NPR` still lacks the two converse laws
([#1060](https://github.com/rel-int/discopy-next/issues/1060),
[next#1197](https://github.com/rel-int/discopy-next/pull/1197)).
