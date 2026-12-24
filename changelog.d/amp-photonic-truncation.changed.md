The truncation of a photonic diagram to a tensor network is gathered in
`discopy.photonic.core.truncation`: a box that preserves the number of photons
overrides `photon_number_transform`, the kind of a wire is read from
`Ob.is_mode` and `Ob.is_bit`, and `Mode(n)` and `Bit(n)` are functions
returning `mode ** n` and `bit ** n`
([next#1077](https://github.com/rel-int/discopy-next/pull/1077)).
