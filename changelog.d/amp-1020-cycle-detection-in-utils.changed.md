`fixed_point`, which iterates a function to its fixed point with Brent's
cycle detection, and `Divergence`, the exception it raises on a cycle, move
from `python.function` to `discopy.utils`. The traces of
`python.additive.Function` and `python.multiplicative.Function` use them as
before ([next#1020](https://github.com/rel-int/discopy-next/issues/1020)).
