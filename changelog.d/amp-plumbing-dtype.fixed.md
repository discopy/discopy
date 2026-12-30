`tensor.Diagram.eval` of a diagram with no typed box, plumbing alone,
evaluates to `Tensor[float]` as its identity does, where a lone swap,
permutation or spider was `Tensor[int]` and two swaps `Tensor[float]`
([next#876](https://github.com/rel-int/discopy-next/issues/876)).
