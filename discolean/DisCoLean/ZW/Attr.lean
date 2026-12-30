import Mathlib.Tactic.Attr.Register

/-!
# The simp set that reads a ZW diagram as a morphism

`zw_mk` holds the equations that push the quotient map `Hom.mk` of
`DisCoLean/ZW/Hom.lean` through a diagram, down to its generators.
-/

/-- The equations that push `Hom.mk` through a diagram. -/
register_simp_attr zw_mk
