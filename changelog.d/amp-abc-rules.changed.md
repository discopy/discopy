The typing rules of `id`, `then` and `tensor` are declared with `@rule` on
the abstract operations themselves and read as `Category.rules["then"]`:
`@rule` above an abstract method makes the rule call it, and implementing
the operation keeps the rule. `@unbiased` keeps the rules binary while
`then` and `tensor` take any number of arrows. In the generated Lean, their
typing laws are the fields `id_typed`, `comp_typed` and `tensor_typed`.
An `interaction.Ty` has the boundary `None` of a one-object category, as an
`abc.Monoid` does, so these rules hold there rather than being skipped
([next#1246](https://github.com/rel-int/discopy-next/pull/1246)).
