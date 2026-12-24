`quantum.circuit.Circuit` has spiders on bits: `Circuit.copy(bit)` is `Copy()`,
`Circuit.merge(bit)` is `Match()`, their counit is the discard of a bit and
their unit its dagger, where they raised `NotImplementedError`. A spider on a
delayed bit or qubit is the delay of the spider. A phased spider still raises
([next#802](https://github.com/rel-int/discopy-next/issues/802)).
