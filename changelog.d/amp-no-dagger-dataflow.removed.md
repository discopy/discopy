`abc.DaggerDataflowCategory`, with no alias: every category designates its daggers, so
`abc.DataflowCategory` states `head_dagger`, `tail_dagger` and `followed_by_unitarity` itself,
which `stream.Stream` now satisfies too, the last rejecting a followed-by outside the designated
daggers ([next#1313](https://github.com/rel-int/discopy-next/pull/1313)).
