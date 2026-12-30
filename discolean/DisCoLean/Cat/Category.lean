/-!
# Categories

Morphisms are untyped, as in the Python: one type `Hom` with `dom` and `cod`
into the objects, so that the laws relating `(X ⊗ Y) ⊗ Z` and `X ⊗ (Y ⊗ Z)`
are plain equalities of morphisms, with no transport along an equality of
objects. Composition is a total function, written in diagrammatic order, and
every law about it assumes its arguments composable: nothing is said of
`comp f g` when `cod f ≠ dom g`, where the Python raises.
-/

namespace DisCoLean.Cat

universe u v

/-- A category, with `comp f g` meaning `f` then `g`. -/
structure Category where
  Ob : Type u
  Hom : Type v
  dom : Hom → Ob
  cod : Hom → Ob
  id : Ob → Hom
  comp : Hom → Hom → Hom
  dom_id : ∀ X, dom (id X) = X
  cod_id : ∀ X, cod (id X) = X
  dom_comp : ∀ f g, cod f = dom g → dom (comp f g) = dom f
  cod_comp : ∀ f g, cod f = dom g → cod (comp f g) = cod g
  id_comp : ∀ f, comp (id (dom f)) f = f
  comp_id : ∀ f, comp f (id (cod f)) = f
  assoc : ∀ f g h, cod f = dom g → cod g = dom h →
    comp (comp f g) h = comp f (comp g h)

end DisCoLean.Cat
