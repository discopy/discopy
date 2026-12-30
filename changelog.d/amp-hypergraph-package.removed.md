Breaking: three modules take the names of what they hold, with no alias kept.
`discopy.frobenius`, the free hypergraph category, is now `discopy.hypergraph`; the cospans of
labelled hypergraphs that were `discopy.hypergraph` are now `discopy.cospan.hypergraph`; and
`discopy.cmap.CMap` is now `discopy.combinatorial.Map`, as is the `CMap` of each level, e.g.
`symmetric.Map`. So `from discopy.hypergraph import Spider`,
`from discopy.cospan.hypergraph import Hypergraph` and `from discopy.combinatorial import Map`.
`discopy.frobenius` and `discopy.cmap` do not import, reprs print the new names, e.g.
`cospan.hypergraph.Hypergraph[hypergraph.Diagram](...)` and
`combinatorial.Map[symmetric.Diagram](...)`, and trees or pickles saved under `frobenius.*`,
`hypergraph.Hypergraph` or `cmap.CMap` do not load
([next#1295](https://github.com/rel-int/discopy-next/pull/1295)).
