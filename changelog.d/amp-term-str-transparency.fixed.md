A type applied to a Python function is a kappa of the module of the type,
`Ty.term_factory`, where it was one of the lowest level that accepted the
body: the string of a term with no box, e.g. `x(lambda a: a)`, reads back as
a term of its own class, as `str_transparency` asks at every level. A term
over a box of a level below its own, e.g. a symmetric application of a
monoidal constant, raises a `TypeError` when it is built, see
`cat.TermBase.scan_constants`, where it failed when evaluated
([next#679](https://github.com/rel-int/discopy-next/pull/679)).
