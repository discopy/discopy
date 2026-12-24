# A box's constructor takes its fields

## Context

`cat.Box.rebuild` makes a box of the same type with some of its attributes changed: the
dagger, a delay, a rotation, a substitution and a functor's image all go through it. It reads
the attributes named by `serialised_attrs` and calls `type(self)(*args, **fields)`, then sets
with `setattr` the ones the constructor does not take. That works only when a subclass's
`__init__` takes those attributes. Many do not: optyx's `Z(1, 2)`, `BBS(bias)` and `Measure(qubit)`
take parameters and derive their name, `dom` and `cod` from them, and `lambek.categorial`'s
crossed compositions take no `dom`. Each one is a bug of the same family: a dagger, a
conjugate or a delay that raises a `TypeError` because `rebuild` passes a field the
constructor does not take ([#410](https://github.com/rel-int/discopy-next/issues/410),
[#476](https://github.com/rel-int/discopy-next/issues/476),
[#666](https://github.com/rel-int/discopy-next/issues/666),
[#720](https://github.com/rel-int/discopy-next/issues/720),
[#747](https://github.com/rel-int/discopy-next/issues/747)).

Alexis (toumix) asked on #666 on 2026-11-27 "can't we use frozen dataclass everywhere?", put as
[#773](https://github.com/rel-int/discopy-next/issues/773) with three options: keep `rebuild`
as it is, a rule for new classes written as an ADR, or every box converted at once. He chose
the second on 2026-11-30, the ADR first and no flag-day rewrite.

## Decision

- A box's constructor takes exactly its fields: every name in its `serialised_attrs`, by that
  name, and nothing else it must derive them from. So `rebuild(**changes)` is
  `type(self)(**(fields | changes))`, the meaning of `dataclasses.replace`, and needs no
  `setattr`.
- A box built from parameters, e.g. a spider from its numbers of legs or a gate from its
  angle, is built by a classmethod or a function, which keeps the name users call where it
  can, not by `__init__`.
- The rule holds for every class written from now on, and an existing class follows it in the
  pull request that next changes that class. No pull request converts every box at once.
- Equality and hashing stay the setoids of [#507](https://github.com/rel-int/discopy-next/pull/507),
  led by `utils.factory_key(type(self))` and counting `is_dagger`: a box that is a dataclass
  declares `eq=False`, so that the generated `__eq__` and `__hash__` do not replace them.

## Consequences

- An existing class whose `__init__` narrows its fields keeps `rebuild`'s `setattr` route until
  it is touched, and its bugs of this family are fixed by moving it to the rule, not by a
  setter of its own.
- A class that moves changes its public constructor unless the old one stays as a classmethod
  or function under the old name. A tree names its factory and a pickle its class, and
  `from_tree` and `__setstate__` run only once that name resolves, so a class that moves keeps
  a class under its old name, or registers how its old trees and pickles migrate, for one
  release.
- `repr` follows the constructor, so `eval(repr(box)) == box` reads the fields, e.g.
  `Z(1, 2)` stays the `repr` only while `Z` is the function that builds it.
- A frozen dataclass forbids `setattr`; a derived attribute is either a field or recomputed,
  since `dataclasses.replace` refuses a field with `init=False`.

## Status

Accepted, 2026-11-30. [#773](https://github.com/rel-int/discopy-next/issues/773) carries it
out; #666, #410 and #747 follow it.
