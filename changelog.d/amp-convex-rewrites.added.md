`monoidal.Diagram.gather` brings a convex set of boxes into one block by
exact moves (interchangers, `symmetric.SwapSliding` through permutations, and
a double swap where two boxes are stuck), and `rewrite.Substitution` rewrites
that block in place, its left side shrinking to a point and its right side
growing out of it. `interaction.Net.reduction` plays every interaction this
way with no relayout: `compact.Diagram.tighten` pulls a wire taut snake by
snake (`compact.Diagram.strand`, `compact.Diagram.unsnake`,
`compact.Twisting`), a box whose output feeds back into the other end made
convex by a snake (`rigid.Diagram.bend`). Both premises
of Barbara reduce with no jump
([next#1084](https://github.com/rel-int/discopy-next/pull/1084)).
