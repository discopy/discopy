`closed.markov.Diagram.to_term` reads a wire of product type: one variable
per factor, a `Pack` as a tuple and an `Unpack` as its input, so that
`diagram.to_term().eval().to_term()` no longer raises
([next#991](https://github.com/rel-int/discopy-next/pull/991)).
