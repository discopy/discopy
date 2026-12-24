`python.multiplicative.exp(base, Ty())` is `base` and `Function.ev(base, Ty())`
is `Function.id(base)`, so that currying the unit, which leaves a function
unchanged, gives it the codomain the currying laws ask for
([next#1000](https://github.com/rel-int/discopy-next/issues/1000), [next#1021](https://github.com/rel-int/discopy-next/pull/1021)).
