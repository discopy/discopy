`biproduct.Functor` dispatches directly to `self.cod.matrix` now that
`Testable.axiom_matrix` no longer shadows it; `biproduct.Paths` rejects
booleans, negatives and non-integer falsy values in `cast`, returns
`NotImplemented` on invalid operand types and validates before multiplying
empty sums; `biproduct.Diagram.to_paths` handles boxes with unhashable
`data` and returns `Paths` entries consistently; and `biproduct` and
`feedback.biproduct` plumbing boxes (`Matrix`, `Copy`, `Discard`, `Merge`,
`Noise`) define `strategy` overrides.
