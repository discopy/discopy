Types of two levels never mix: `Ty.cast`, the tensor of types, the boundary of
a box, a layer, a hypergraph or a map and the image of an object by a functor
raise a `TypeError` naming both levels on a type of another level, rather than
reading it as one of their own, and a closed type takes no `monoidal.Wire`: its
atoms, `rigid.Wire` included, are closed wires. A diagram moves between levels
by a functor. A tree or a pickle holding types or wires of two levels, e.g. one
written while levels shared their types, no longer loads; one naming the types
of its own level still does. A functor sending a box that concludes a rule to a
codomain without the level of the rule raises, whatever its `ar_map`:
a construction into a lower level, a drawing, a hypergraph, a map or the
function of a network, uses `Functor.below(cod)`, the functor of the highest
level `cod` has, and a map over a Markov or comarkov category is one. A
symmetric category is a balanced one whose twist is the identity. A
user category that declares no `ob` takes types of its own level, and a
closed type above biclosed takes no lambda term
([next#838](https://github.com/rel-int/discopy-next/pull/838)).
