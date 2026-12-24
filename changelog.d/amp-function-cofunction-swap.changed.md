Plumbing is named after the maths, with no alias for the old names: in a
comarkov category plumbing is a function, in a Markov category a cofunction.
`python.finset.Function` is now a plain function between finite sets, input
`i` going to output `inside[i]`, i.e. the free comarkov category on one
object with merges and noise, and `python.finset.Cofunction` is its opposite
`op.Markov[finset.Function]`, the free Markov category on one object, where
the old backward `finset.Function` was;
`markov.Function` is `markov.Cofunction`, holding a `finset.Cofunction`, and
`comarkov.Cofunction` is `comarkov.Function`, holding a `finset.Function`, at
every level (`feedback`, `closed`, `dataflow`, `linear`, `lambek.abstract`,
`neural.network`); with them `function_factory` and `cofunction_factory`,
`from_function` and `from_cofunction`, `abc.MarkovCategory.function` and
`abc.ComarkovCategory.cofunction`, the `func` and `cofunc` attributes and
the keys of their trees swap names. `op.Markov` defaults to
`finset.Function` and `op.Comarkov` to its opposite, and `comarkov.Function`,
`Merge` and `Noise` now rebuild
([next#868](https://github.com/rel-int/discopy-next/pull/868)).
