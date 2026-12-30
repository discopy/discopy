`attribute_key` now keys `frozenset`, `set` and `dict` in canonical sorted
order so equal located boxes and equal dict payloads share an `order_key`
regardless of hash-table order or `PYTHONHASHSEED`, and `Sortable.compare`
computes `repr` only to break `order_key` ties. `Hypergraph.box_setoid` now
builds on `box.setoid()`, converting diagram-valued attributes (including
`args` and other diagram fields) into hypergraphs while preserving drawing-only
invariance and array/list data normalisation, and is used consistently by
`extend_box` (`homomorphisms`) and `Rewriter.matches`. `utils.Node.__hash__`
now hashes values directly (handling unhashable containers safely) so equal
nodes always share a hash.
