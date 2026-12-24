# Each level has its types, and a type knows its terms

## Context

[#658](https://github.com/rel-int/discopy-next/pull/658) gave each module below `biclosed` the
terms of a kappa calculus, and made a type applied to a Python function the kappa abstraction of
that function. Several levels shared one class of types: `spacial` and `braided` used
`monoidal.Ty`, and `balanced`, `symmetric`, `markov` and `comarkov` used `feedback.Ty`. A type
could therefore not say which level its kappa was of, so the kappa was of the lowest level that
accepted the body. A closed term with no box, e.g. an identity, read back from its string as a
term of another class, and `str_transparency` failed on seven levels on `main`.

[#679](https://github.com/rel-int/discopy-next/pull/679) first weakened the law to an equation
between terms of any level. toumix ruled on it on 2026-11-21: "doesn't look very good, it would be
better to introduce a Ty subclass for each module with its own pointer to the Term class".

## Decision

Every module of the hierarchy has a `Ty` of its own, the `ob` of its `Diagram`, whose bases are the
types of the bases of that `Diagram`, in the same order: `feedback.symmetric.Diagram` is a
`symmetric.Diagram` and a `feedback.balanced.Diagram`, so `feedback.symmetric.Ty` is a
`symmetric.Ty` and a `feedback.balanced.Ty`. The types then form the lattice the diagrams form,
and their method resolution order is consistent wherever that of the diagrams is. A module below
the closed ones also has a `Nat`, built the same way. `Ty.TermBase` is the class of terms of
the module, and a type applied to a function is a kappa of that class; a closed type applied to a
function is a lambda abstraction.

Types of two levels with the same class of wires are lists of the same wires. A type of a level
below is read as one of the level it meets, by `Ty.cast`: at the boundary of a box or of a
diagram, of a hypergraph or of a map, as the plumbing of a layer, as the image of a functor, and
in a tensor of types, which is of the higher of the two levels. Nothing else converts: types of
two levels are not equal, and two levels with neither above the other, e.g. `markov` and
`comarkov`, do not mix. Their tensor raises, and so does a box of one given a type of the other.

A term is of the level of its type, so it evaluates in the category of that level, and a box of a
lower level is not an arrow there: a symmetric kappa binds its variables in any order, which a
monoidal box has no swap for. A constant, an application and a kappa check the boxes of their
parts when they are built, `TermBase.scan_constants`, and raise a `TypeError` on one of a lower
level, where the term used to be built and to fail when evaluated
([#684](https://github.com/rel-int/discopy-next/issues/684)).

## Consequences

- `symmetric.Ty('x') != markov.Ty('x')`, and the repr of a type names its module.
- `str_transparency` is an equation between terms of one class again, at every level.
- Code that built a type in one module and compared it with the boundary of a box of another
  breaks. So does a type of lenses over Markov diagrams written `lens.Ty(x, y)`: it is
  `lens.Markov.ob(x, y)`.
- A tree or a pickle written with the shared types loads with those of its level.
- A level needs its `Nat` to be found from its `Ty`, hence `Ty.Nat`.
- Since [#763](https://github.com/rel-int/discopy-next/pull/763), the `ob` of a `Diagram` and the
  `Nat` of a `Ty` are factories: a level whose types add no behaviour writes neither class, and
  its `Diagram.ob` and `Ty.Nat` are built on first access, with the bases above, so that only the
  levels whose types add something, e.g. `rigid.Ty` with its adjoints, write them.
- `cat.kappa_calculus` gives a module its terms and points the `ob` of its `Diagram` to them, so
  two modules that share a class of types would each overwrite the pointer of the other: the
  packages `feedback`, `linear` and `dataflow`
  ([feedback and linear are packages](2026-11-25-feedback-and-linear-are-packages.md),
  [dataflow is a package](2026-11-27-dataflow-is-a-package.md)) each got a `Ty` per module when
  this record met them.
- The cast reads the wires of a type and not the types a wire holds: `x.bang()` holds the type
  `x`, so that the bang of a `linear.monoidal.Ty` read at the boundary of a `linear.symmetric`
  box is not the bang of the `linear.symmetric.Ty` with the same wire.
- `ribbon` and `compact` shared `pivotal.Ty`, which is neither a `balanced.Ty` nor a
  `symmetric.Ty`: they got their types in a second round
  ([#683](https://github.com/rel-int/discopy-next/issues/683)), so that `pivotal.Ty('x')`,
  `ribbon.Ty('x')` and `compact.Ty('x')` are three types.
- A box used to read a type of a level neither above nor below its own, e.g.
  `markov.Box('f', comarkov.Ty('x'), ...)`, which the deprecated `markov.Diagram.merge` relied
  on to return a comarkov diagram from a Markov type. toumix ruled on 2026-12-01 that this was
  "too much of a hack": the box raises a `TypeError` and `markov.Diagram.merge` is removed. The
  merge is `comarkov.Diagram.merge` on a `comarkov.Ty`, and a diagram that is also comarkov,
  e.g. a `frobenius` one, keeps its own.

## Status

Superseded by [`2026-12-01-types-of-two-levels-never-mix.md`](2026-12-01-types-of-two-levels-never-mix.md).
