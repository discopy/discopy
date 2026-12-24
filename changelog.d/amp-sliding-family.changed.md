`braided.BraidSliding` and `symmetric.SwapSliding` replace `Crossing`.
`rigid.CupSliding` and `CapSliding` animate sliding a diagram round a bend.
The laws introduced under the names `crossing`, `twisting`, `sliding_cap`
and `sliding_cup` in [next#1015](https://github.com/rel-int/discopy-next/pull/1015)
are now `braid_sliding`, `twist_sliding`, `cap_sliding` and `cup_sliding`,
respectively, with no aliases for the old names. In symmetric categories
`swap_sliding` is an alias of `braid_sliding`
([next#1236](https://github.com/rel-int/discopy-next/pull/1236)).
