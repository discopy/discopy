`Formula.to_lean` of `discopy.peirce` prints a constant or a sort of a dotted
name whose components are Lean identifiers, or names in guillemets that are
not, as the path of a Lean declaration rather than as one quoted name, keeps
any other name, e.g. `Thm 5.27`, and every variable one name, and renames a
bound variable that a constant, a sort or the namespace of one would
capture
([next#1337](https://github.com/rel-int/discopy-next/pull/1337)).
