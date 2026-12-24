`discopy.photonic`: `QuimbBackend` and `DiscopyBackend` are gone,
`channel.Diagram.eval(backend=None, contractor=None, **params)` contracts the
tensor network with the contractor of `discopy.tensor`, Quimb by default, when
no backend is given, `params` such as `optimize` going to the contractor, or
to the backend when one is given, and
`Diagram.fix` takes `contractor` and `optimize` in place of `backend`; the
Perceval code is one module, `discopy.photonic.perceval`, holding
`PercevalBackend`, the conversions of `utils.perceval_conversion` and
`prob`, which replaces `path.Matrix.prob_with_perceval`, still reached by
`Matrix.prob(with_perceval=True)`
([next#1090](https://github.com/rel-int/discopy-next/pull/1090)).
