`rig.CMonCategory` extends `abc.DaggerCategory`, in Python and in `DisCoLean/ABC.lean`, and
`rig.CMonMonoidalCategory` joins it with `DaggerMonoidalCategory`: `cat.Arrow` and
`monoidal.Diagram` are enrolled, so `to_lean` compiles their zero and sums to `zero` and `add`
([next#1256](https://github.com/rel-int/discopy-next/pull/1256)).
