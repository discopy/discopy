`quantum.channel.Channel[C]` takes a dagger compact category `C`. Its arrows
go between doubles of `CQ[C.ob]` types. Quantum discard and noise use cups
and caps even without classical spiders. `photonic.channel.Doubled` computes
`Channel.double` over photonic diagrams. `Channel` is `Channel[Tensor[complex]]`.
Write `Channel[Tensor[float]]` instead of `Channel[float]` and pass
`inside=` instead of `array=` to the constructor
([next#1121](https://github.com/rel-int/discopy-next/pull/1121)).
