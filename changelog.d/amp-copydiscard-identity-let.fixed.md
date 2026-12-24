`copydiscard` terms inline a `let` that binds one variable to another
even when the body copies it. A copied box output still keeps its `let`
([next#1222](https://github.com/rel-int/discopy-next/pull/1222)).
