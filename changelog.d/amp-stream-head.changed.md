The head of a stream discards the memory its first step writes, so that
`Stream.head` is a functor from streams to their first step: over a
Markov category it composes that step with a discard, and over a category
with no discard, e.g. symmetric, it raises an `AxiomError` when that memory
is not the unit, as in Di Lavore et al. (2022), where dataflow is Markov.
A stream whose first step reads a memory raises too. Both used to return
a stream whose boundary was not the head of its domain and codomain
([next#769](https://github.com/rel-int/discopy-next/issues/769)).
