Every module of the hierarchy has a `Ty` of its own, where `spacial`,
`braided`, `balanced`, `symmetric`, `markov` and `comarkov` shared that of
`monoidal`, `ribbon` that of `pivotal`, and the modules of `feedback`,
`linear` and `dataflow` that of the first of their package:
`symmetric.Ty('x') != markov.Ty('x')`, and the repr of a type names its
module. The bases of a `Ty` are the types of the bases of its `Diagram`, in
the same order, and a module below the closed ones has a `Nat` built the
same way, found as `Ty.nat_factory`, so that `Diagram.permutation` with no
types is also defined on `compact` and `frobenius` diagrams. A type of
another level with the same wires is read as one of the level it meets, see
`monoidal.Ty.cast`: at the boundary of a box, of a diagram, of a
`Hypergraph` or of a `CMap`, in a layer, as the image of a functor, and in a
tensor of types, which is of the higher of the two levels, `utils.highest`.
A tree or a pickle written with the shared types loads with those of its
level. Over Markov or comarkov diagrams a type of lenses is `lens.Markov.ob`
or `lens.Prism.ob`, i.e. `lens.Ty[markov.Ty]` or `lens.Ty[comarkov.Ty]`,
where `lens.Ty` alone was enough
([next#679](https://github.com/rel-int/discopy-next/pull/679)).
