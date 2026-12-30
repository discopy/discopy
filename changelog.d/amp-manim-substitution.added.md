`Step.is_substitution` and `Layer.is_substitution` identify steps and layers
without a move of their own. `Layer.to_manim` shrinks the domain into a dashed
outline and grows the codomain in its place, keeping the surrounding wires.
`Rewrite.to_manim` eases to rest around each substitution by default;
`easing="steady"` eases the whole rewrite at once. `Step.frame` cuts from
domain to codomain halfway through a substitution instead of raising
([next#1132](https://github.com/rel-int/discopy-next/pull/1132)).
