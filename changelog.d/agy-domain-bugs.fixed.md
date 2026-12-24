Fixed five domain bugs: `optyx.core.zx.ZBox.dagger` conjugates its amplitude
instead of negating it; subscripted `tensor.Diagram[dtype]` plumbing (`swap`,
`spiders`, `copy`, `merge`, `discard`, `noise`, `permutation` and `zero`)
preserves `dtype` through `eval()` and `to_map().eval()`;
`draw_dual_rail_twist` breaks behind rails of opaque ribbons when mixed with
transparent or unfilled ones; `lambek.categorial.Diagram`'s weakened monoidal
dagger laws drop `.failing()` with crossed-composition corpus probes moved to
`dagger_involution` and `dagger_contravariance`; and the broken `fixpoints.md`
link in `docs/notebooks/optyx/what_is_a_channel.md` now points to
`fixpoints.html`.
