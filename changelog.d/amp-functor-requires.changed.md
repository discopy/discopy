Every functor class names the abstract base class its codomain must subclass in `requires`, and
`cat.Functor` raises a `TypeError` at construction when the codomain does not subclass it, e.g. a
symmetric functor into balanced diagrams or a linear functor into tensors: map the underlying
diagram with the functor `Functor.below(cod)` instead. A linear functor requires
`abc.LinearCategory`, a dual rail requires `abc.BraidedCategory`, a pregroup functor requires
`abc.RigidCategory` and `quantum.channel.Functor` requires `abc.CompactCategory`. A symmetric
functor no longer sends a swap to a braid, a monoidal functor no longer folds a layer into a
category that is not monoidal, e.g. a Kleisli `multiplicative.Channel`, and `lambek.cfg.Operad`
is a category class rather than an instance
([next#932](https://github.com/rel-int/discopy-next/pull/932)).
