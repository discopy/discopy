`discopy.rewrite`, rewrites as explicit 2-cells between diagrams, a
sesquicategory (`docs/adr/2026-11-25-rewrites-are-explicit-2-cells.md`): a
`Rewrite[category]` is a sequence of `Layer`s, each a diagram of the
`category` with a hole for each `Step` that happens at once, each level having
its own, e.g. `monoidal.Rewrite`, with `monoidal.Interchanging`
(`interchanging` with identities, the side it winds an argument),
`braided.Crossing` (`crossing`, a box through a braid, and the third
Reidemeister move when the box is a braid, which turns slightly as it slides
while the wire keeps its curve and only moves up or down), `braided.DoubleBraiding`
(`braiding`, the second Reidemeister move) and `rigid.Snaking`
(`snaking`, a wire bent into a snake) as steps,
`Diagram.rewrite_to` the step from a diagram to one a move away, whiskering
and tensor. `Diagram.normalization` is the rewrite to the normal form, and
`braided.Diagram.naturality` is the codomain of `Crossing.at`.
`Rewrite.to_gif(tween=n)` animates a rewrite as an isotopy: an interchanger
moves the two boxes apart, swaps their rows and moves them back
(`Drawing.interpolate`, `Drawing.apart`), a box slides through the braids or
swaps next to it (`Drawing.slide`), and between two drawings of one diagram
the laxator moves every node vertically then horizontally. Tweened, wires
between two ports are vertical at both ends (`draw(smooth_wires=True)`) and
every frame keeps the same axes, which `draw` now passes on as `xlim` and
`ylim` ([next#706](https://github.com/rel-int/discopy-next/pull/706)).
