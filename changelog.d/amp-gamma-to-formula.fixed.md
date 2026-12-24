The formula of a `peirce` diagram, by `to_formula` or `Formula.from_diagram`,
refuses a modality at any depth instead of reading its bubble as an atom that
drops what is inside, and points to `to_beta().to_formula()`
([next#1336](https://github.com/rel-int/discopy-next/pull/1336)).
