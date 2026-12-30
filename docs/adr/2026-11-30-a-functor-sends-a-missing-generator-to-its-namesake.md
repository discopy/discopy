# A functor sends a missing generator to its namesake

## Context

[A box is mapped by its method](2026-11-16-a-functor-dispatches-by-method.md) made a box an
operation symbol of arity n: a functor sends a box with args by one call on its codomain, and a
generator, a box with none, through `ar_map`. That left the nullary operation the only one a
functor had to be told about: a box missing from `ar_map` raised a `KeyError`, even into a
category of diagrams that has boxes of its own, and so did an atom missing from `ob_map`.

On [#763](https://github.com/rel-int/discopy-next/pull/763), which declares the boxes and types
of every level once, as factories, toumix ruled on 2026-11-30 that sums and terms being boxes,
the only distinction left is between box constructors, e.g. `Box`, `Swap`, `Cup`, and type
constructors, e.g. `Ty.Atom`, `Over`, `Under`; that a functor sends a box to a box, as it sends
a constant to a constant for terms; that atoms get the same default; and that the change of
behaviour is accepted.

## Decision

A functor sends a box missing from its `ar_map` to the box of its codomain with the same name,
the same data and the image of its boundary, `cod.Box(name, F(dom), F(cod), data=data)`, unless
the box concludes a rule of its domain, e.g. a braid or a cup, which goes to that rule of its
codomain on the image of its premises when the codomain subclasses the abstract base class that
declares the rule, `Rule.level`, e.g. `BraidedCategory` for a braid, and an
atom missing from its `ob_map` to the atom of its codomain with the same name and the image of
its colours. `ob_map` and `ar_map` only override these defaults. A functor raises `KeyError`
only when its codomain has no constructor to send the generator to: no `Box`, e.g. `Matrix` or
`python.Function`, or objects that name no atom, e.g. `Dim` or a circuit `Ty`. A map given as a
callable is total, so it has no default.

## Consequences

- A functor into a category of diagrams with an incomplete `ar_map` returns the boxes it does not
  map, renamed onto the codomain, where it raised a `KeyError`: code that relied on the error to
  detect a missing generator checks membership in `ar_map` instead.
- The identity on a category of diagrams is the functor with two empty dictionaries, and a
  functor that renames a few boxes lists only those.
- The default reads the codomain's `Box` and its type's `Atom` factories, so a level gets it by
  declaring them, as it gets its other generators.
- Every codomain declares the level it satisfies, which the property matrix then checks: a method
  of the same name, e.g. the `copy` of a banged wire in `linear.monoidal`, no longer receives a
  generator. A level that depends on a parameter, e.g. `Hypergraph[C]` or `Stream[C]`, reads it
  off `C` with `NamedGeneric.levels`.

## Status

Accepted, 2026-11-30. Carried out by [#763](https://github.com/rel-int/discopy-next/pull/763).
