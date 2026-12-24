`interaction.Int(F)` and `para.Para(F)`: the action of the Int construction and of parametric
maps on a functor `F : C -> D`, i.e. the functors `interaction.Functor(F) : Int(C) -> Int(D)`
and `para.Functor(F) : Para(C) -> Para(D)`, which apply `F` to the halves of a type, the
hidden spaces and the inside of a map, with `Int(F >> G) == Int(F) >> Int(G)`
([next#935](https://github.com/rel-int/discopy-next/pull/935)).
