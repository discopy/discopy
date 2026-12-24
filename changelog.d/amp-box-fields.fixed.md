The optyx boxes of the #773 family follow the ADR "A box's constructor takes its fields": a `zx`
spider and a `zw.ZBox` take their type, so their delay is the box on the delayed type rather than
the undelayed box; `Measure` and `Encode` keep the delay of each wire; `Channel` and `CQMap` delay
with their Kraus map or density matrix, and a `Feedback` delays its body, memory, state and effect;
the dagger of a channel or a `CQMap` keeps its class, e.g.
`classical.Not().dagger().dagger() == classical.Not()`, and `photonic.BBS` takes `is_dagger`, so
`BS.dagger().dagger() == BS`; and `zw.Select`, a `zw.ZBox` and the dagger of a `Not` load their own
tree ([next#990](https://github.com/rel-int/discopy-next/pull/990)).
