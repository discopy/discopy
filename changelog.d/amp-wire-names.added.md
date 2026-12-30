Variable names on wires: `Ob.named(name)` gives a wire the name of a variable as data, which
equality ignores. `Diagram.name_wires` sets these names, evaluating a term puts them on the wires
it binds, a drawing labels such a wire `x: X`, and `Diagram.to_term` reads it back as its
variable. `X.fix(lambda x: e)` is the traced fixpoint of `x : X`, and the guarded fixpoint is
now `X.gfix` ([next#924](https://github.com/rel-int/discopy-next/pull/924)).
