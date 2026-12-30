`Hypergraph.from_box` rotates the hypergraph of a rotated box itself, rather
than through the functor of `from_diagram`, so that comparing the rotation of
a composite of optyx boxes, whose hypergraph functor is symmetric, no longer
recurses without end
([next#989](https://github.com/rel-int/discopy-next/issues/989)).
