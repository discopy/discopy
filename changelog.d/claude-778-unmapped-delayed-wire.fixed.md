A feedback functor sends a delayed wire that a mapping `ob_map` gives, e.g.
`{x: y, x.delay(): z}`, to its image instead of to the delay of the image of
the wire, and into a codomain whose objects have no delay, e.g. `Matrix` or
`python.Function`, one it does not give to the image of the wire instead of
raising `KeyError`
([next#786](https://github.com/rel-int/discopy-next/pull/786)).
