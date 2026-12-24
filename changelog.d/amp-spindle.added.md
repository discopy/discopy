`lambek.spindle`, SPINDLE as an ACG port of CCGrebank:
`Parser.from_pretrained` loads the weights of a reproduction of SPINDLE
trained on CCGrebank and `Parser` reads a sentence as a
`lambek.abstract.proofnet.ProofNet`, the categories of its words with their
slashes forgotten, a ghost constant for each unary rule
([next#677](https://github.com/rel-int/discopy-next/pull/677)).
