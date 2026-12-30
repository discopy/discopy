`monoidal.Box(..., locations={...})`, the names of the effects of a box: two boxes interchange
only when their locations are disjoint, a box with none is central (`Diagram.is_central`), and
`normal_form` places the boxes one at a time, so it stays canonical, as in the monoidal
categories graded by a partial commutative monoid of Earnshaw, Nester and Román
([next#878](https://github.com/rel-int/discopy-next/pull/878)).
