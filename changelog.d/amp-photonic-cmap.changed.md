`photonic.interaction.CMap` is now `cmap.CMap[photonic.channel.Diagram]` with a recurrent
`protocol`, `unroll` and `fix`, its wires between boxes delayed by one tick: `interaction.Box`
is removed, a memory is a wire from a box to itself, a prediction a wire to the codomain, and
`CMap.from_wires` builds a map from its boxes and wires
([next#1076](https://github.com/rel-int/discopy-next/pull/1076)).
