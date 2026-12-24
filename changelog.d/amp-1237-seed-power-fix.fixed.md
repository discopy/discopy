`fix` and `power_fix` under `max_chi` search their compressed contraction path
with a seeded, serial optimiser of 32 trials, so the same diagram gives the same
state every time: a random path could truncate it to a zero or non-finite trace
([next#1237](https://github.com/rel-int/discopy-next/issues/1237)).
