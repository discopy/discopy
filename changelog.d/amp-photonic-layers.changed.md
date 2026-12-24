`discopy.photonic`: the imports go one way, `core` → `channel` → the rest,
which renames: `core.backends` to `backends`, now below `channel`;
`core.diagram.DualRail`, `core.diagram.PhotonThresholdDetector`,
`core.diagram.dual_rail` and `core.zw.Mod2` to `core.control`, the boxes
between modes and bits; `channel.Diagram.from_tket`, `from_pyzx`,
`from_discopy` and `from_graphix` to `qubits.Circuit`, which they called;
`channel.Diagram.from_bosonic_operator` to `modes.from_bosonic_operator`;
`channel.Diagram.from_perceval(p)` to `perceval.from_perceval(p)`;
`path.Matrix.prob(n, with_perceval=True)` to `perceval.prob(matrix, n)`; and,
as `utils.misc` dissolves into its callers, `utils.misc.hashable` to
`core.diagram`, `occupation_numbers`, `basis_vector_from_kets` and
`amplitudes_2_tensor` to `core.path`, `listed`, `multinomial` and
`matrix_to_zw` to `core.zw`, `compare_arrays_of_different_sizes` to
`core.truncation` and `invert_perm` to `perceval`
([next#1094](https://github.com/rel-int/discopy-next/pull/1094)).
