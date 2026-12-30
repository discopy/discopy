# A relational machine term declares its category

## Context

[`2026-12-03-frobenius-terms-are-relational-machine-terms.md`](2026-12-03-frobenius-terms-are-relational-machine-terms.md)
made a term of the relational machine calculus evaluate in the category of its boxes, and left
the levels from `compact` down to `symmetric` to be built as restrictions of how a variable is
pushed and popped. [#833](https://github.com/rel-int/discopy-next/pull/833) built them as a check
of variable use against a table of levels, and closed unmerged: toumix called it "hardcoding the
hierarchy of diagrams into a dict rather than using object oriented subclassing".
[#1264](https://github.com/rel-int/discopy-next/pull/1264) read the level off the category a term
evaluates in, found from its boxes or else from the terms of the types of its variables. toumix
ruled on it on 2026-12-18: "a term takes its category from its boxes" sounds clunky, and the
category should be an explicit `NamedGeneric` argument of the terms, as `Hypergraph[C]` and
`CMap[C]` carry theirs. On the first draft of
[#1268](https://github.com/rel-int/discopy-next/pull/1268), which inferred the category of a
term built with no subscript from its parts, he ruled: "terms should always have a subscript".

## Decision

- A term of the relational machine calculus is a term of a category `C`, `frobenius.TermBase[C]`,
  and each of its classes is subscripted the same way, e.g. `Kappa[markov.Diagram]`. Its
  `category` is what it evaluates in: the `Machine[C]` that runs it builds a `Hypergraph[C]`.
  Evaluation never looks at the boxes or the types of a term.
- The classes themselves are subscripted by `frobenius.Diagram`, `Kappa[frobenius.Diagram]` being
  `Kappa`. A term of any other category says so: nothing infers a category, and a term builds
  the terms of its own category, e.g. its dagger, a sequence or a choice. `Diagram.to_term`
  builds the terms of the category of the diagram, `TermBase[diagram.ar]`.
- The terms of a level below `frobenius` are those that evaluate in it: its `Hypergraph` refuses
  the others through the abstract base classes the level subclasses, with no table of levels. A
  kappa term of `symmetric` or below compiles to the term of its diagram in its category, which
  evaluates back to it, the law `symmetric.TermBase.relational_compilation`
  ([#1261](https://github.com/rel-int/discopy-next/issues/1261)).

## Consequences

- This reverses one consequence of the record of 2026-12-03, that a term evaluates in the
  category of its boxes, and builds the restrictions it left for later. The rest of its decision
  stands, so that record is not superseded.
- A term over the types or the boxes of another category has to say so: `x(lambda a: a << a)`
  with `x` of `markov.Ty` is a term of `frobenius.Diagram` and fails to evaluate, while
  `Kappa[markov.Diagram]((a, ), a << a)` is a copy. So is a term with a box:
  `Dim(2)(lambda a: f(a))` with `f` a `tensor.Box` is a term of `frobenius.Diagram` and refuses the
  types of `tensor`, while `f(a)` with `a` a `Variable[tensor.Diagram]` is a term of the category of
  `f`, as a box declares its own. The string of a term does not show its
  subscript, so the string of a `tensor` term reads back as a term of `frobenius.Diagram`.
- Two terms of the same syntax and different categories are different terms, as two hypergraphs
  of different categories are.
- `compact` waits on self-dual types ([#1262](https://github.com/rel-int/discopy-next/issues/1262)):
  a variable has one type, so a cup of `X` and `X` is refused as not adjoint.

## Status

Accepted, 2026-12-18, carried out by the pull request that adds this record.
