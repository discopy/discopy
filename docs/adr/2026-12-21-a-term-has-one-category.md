# A relational machine term has one category

## Context

[`2026-12-18-a-term-declares-its-category.md`](2026-12-18-a-term-declares-its-category.md) made a
term of the relational machine calculus a term of a category `C`, `frobenius.TermBase[C]`, with a
term building the terms of its own category. It left open what a term made of the terms of another
category is: `then` and `+` took the category of the first term and ignored that of the second,
so the order of a composition chose where it evaluated
([#1276](https://github.com/rel-int/discopy-next/issues/1276), raised by gottfried-wilhelm on
[#1268](https://github.com/rel-int/discopy-next/pull/1268)). toumix ruled on 2026-12-21: refuse
composing terms of two categories, even though every variable then needs a subscript.

## Decision

A term has one category: building a `TermBase[C]` from a term of another category raises
`TypeError`, whatever builds it, a sequence, a choice, a binding, a push, a pop or a box applied to
values. A box is not a term and declares its own category, so `f(a)` is an `Application[f.ar]` and
refuses a variable of another category.

## Consequences

- The variables of a term of a category other than `frobenius.Diagram` carry its subscript,
  `Variable[markov.Diagram]("a", x)`. `Ty.__call__` and `Ty.exists` build terms of
  `frobenius.Diagram` only, so they bind no variable of another category.
- The string of a term does not show its subscript, so that of a term of another category, e.g. a
  `tensor` term, no longer reads back as a term: it raises `TypeError` instead of giving a term of
  `frobenius.Diagram`. Its `repr` still reads back.
- The order of a composition no longer decides where it evaluates.

## Status

Accepted, 2026-12-21, carried out by the pull request that adds this record.
