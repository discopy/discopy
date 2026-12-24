A term of `linear.symmetric` or `linear.markov` binds its variables in any
order, so `(x @ y)(lambda a, b: f(b, a)).eval()` is `Swap(x, y) >> f`
instead of raising `ValueError`, and copies or discards a variable only if it
is banged, by `Copy` and `Discard` in `linear.markov`. A `linear.markov` term
takes the terms of `linear.symmetric`, not those of `markov`: a `Copy` or
`Discard` box in it reads as a constant, without `markov`'s `eta` axiom
([next#776](https://github.com/rel-int/discopy-next/issues/776)).
