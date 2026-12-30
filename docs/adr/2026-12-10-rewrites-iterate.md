# Rewrites iterate

## Context

[`2026-11-25-rewrites-are-explicit-2-cells.md`](2026-11-25-rewrites-are-explicit-2-cells.md)
made rewrites the cells one dimension above diagrams. `Rewrite[Rewrite[Diagram]]` already built,
and so did a `Step` between two parallel rewrites, e.g. the two interchangers of two scalars
(Eckmann–Hilton), but nothing else did: `Layer.fill` sent its context through a monoidal functor,
so whiskering, tensor and bubbles failed on a rewrite of rewrites. The property matrix did not
check rewrites, since a step goes between parallel cells only and the matrix drew each object of a
law with its own boundary. toumix approved lifting rewrites to every dimension live on
2026-12-10, for the tool paper, and ruled on three points of the design: a map from steps to
rewrites is a functor, the laws are those of a precategory, and the equation of the cells of an
n-precategory is an (n + 1)-cell. The work is tracked by
[#1043](https://github.com/rel-int/discopy-next/issues/1043).

## Decision

`Rewrite[C]` is a construction that iterates: an n-precategory in the sense of Forest and
Mimram, i.e. cells of every dimension with strictly associative and unital composition and
whiskering but no interchange law in any dimension, of which a sesquicategory is the case n = 2. Interchangers stay generating cells one dimension up.

- `abc.Precategory` states the laws: a category whose objects are the arrows of a category, with a
  whiskering `whisker(left=, right=)` that is a functor on each side (`left_whiskering`,
  `right_whiskering`), preserves identities (`whisker_unitality`), whiskers by the identity cell as
  the identity (`whisker_unit`), is associative (`whisker_associativity`) and whiskers twice as
  once by the composite (`whisker_composition`, `right_whisker_composition`). No law states interchange. `discopy.lean` exports it.
- `abc.MonoidalCategory` is a precategory over its objects, by toumix's ruling on #1048: the
  composite of two objects is their tensor (`object_composition`) and whiskering by an object is
  the tensor with its identity (`left_whisker_is_tensor`, `right_whisker_is_tensor`), so its
  `left_whiskering` and `right_whiskering` are those of `Precategory`. The classmethod
  `whisker(other)` that cast an object to its identity behind `@` is gone: `whisker` means one
  thing at every level, and `@` stays sugar for whiskering by and tensoring with 1-cells.
- `Rewrite.whisker(left=, right=)` dispatches on the dimension of each argument: a cell one
  dimension down is composed before or after each layer, a cell lower still whiskers each layer.
  `>>` stays strict composition in one dimension.
- The equation of the cells of a precategory is a cell one dimension up: `Rewrite[C].Equation`
  gives a `rewrite.Equation`, the rewrite of a step named after the equation between each pair of
  consecutive terms, which is still an equation, true when its terms are equal.
- A layer of dimension n + 1 is an n-cell with holes, filled by the `Functor` of its context: a
  monoidal functor for a diagram, a `rewrite.Functor` for a rewrite. A `rewrite.Functor` is a
  functor of precategories, by toumix's ruling on #1048: its `ob_map` is a functor on the cells
  one dimension down, the identity by default, which sends the context around each hole, and its
  `ar_map` sends each step to a rewrite between the images of its boundary, checked, keeping the
  steps of a layer in parallel. The same code gives every dimension, e.g. a functor of 4-cells
  over a functor of 3-cells.
- The property matrix checks `Rewrite[monoidal.Diagram]` and `Rewrite[Rewrite[monoidal.Diagram]]`,
  drawing every object of a law in one hom (`rewrite.Parallel`) and every generator as a free
  step between parallel cells.

## Consequences

The dimensions count a monoidal category as a precategory with one 0-cell, as
`abc.MonoidalCategory` is: types are 1-cells, diagrams 2-cells, rewrites of diagrams 3-cells and
rewrites of those 4-cells. The record of 2026-11-25 counts from the diagrams instead, so its
2-cells are the 3-cells here.

- The Eckmann–Hilton pair is a 4-cell that composes, whiskers by cells of every lower dimension,
  tensors and serialises; a 5-cell comes from the same code.
- The equation of two diagrams is still an equation and nothing more: making
  `monoidal.Diagram.Equation` a `rewrite.Equation` is left to a later ruling, since such an
  equation must have parallel terms and `symmetric.Diagram.Equation` compares up to hypergraphs.
- The matrix checks the laws on loops of one hom, whose boundary is fixed, and on free steps only:
  it says nothing about interchangers or user steps.
- The string of a rewrite does not read back, so `str_transparency` is declared failing
  ([#1047](https://github.com/rel-int/discopy-next/issues/1047)).
- Drawing and animating 4-cells, canonical foliation, the Gray axioms as equalities and
  confluence witnesses are left out.

## Status

Accepted, 2026-12-10, carried out by
[#1048](https://github.com/rel-int/discopy-next/pull/1048).
