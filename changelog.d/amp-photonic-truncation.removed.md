`discopy.photonic.core.diagram.PhotonNumberPreservation` and the
`photon_preservation_behaviour` of a box, and the classes `Mode` and `Bit`
with their `Mode.from_tree` and `Mode.cast`: `isinstance(ty, Mode)` no longer
holds, a tree of `Mode(n)` no longer loads, and `Mode(n)` is now a plain
`Ty`. From `discopy.photonic.utils.misc`, `BasisTransition`,
`get_max_dim_for_box` and `is_diagram_LO`, now in
`discopy.photonic.core.truncation`, and the light-cone helpers
`update_connections`, `calculate_right_offset`,
`is_previous_box_connected_to_current_box`,
`get_previous_box_cod_index_in_light_cone` and `is_identity`
([next#1077](https://github.com/rel-int/discopy-next/pull/1077)).
