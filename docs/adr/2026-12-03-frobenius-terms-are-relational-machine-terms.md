# The terms of a Frobenius diagram are those of the relational machine calculus

## Context

[#658](https://github.com/rel-int/discopy-next/pull/658) gave each module below `closed.monoidal` a kappa
calculus, and [ADR 2026-11-21](2026-11-21-a-type-of-its-level.md) gave each level a type that knows its terms.
Above `closed.monoidal` a type applied to a function is a lambda abstraction, and a Frobenius diagram read
as the symmetric kappa term of `markov`, which needs exactly one output, so a cup, a cap or an
effect had no term at all.

The relational machine calculus of Barrett, Castle and Heijltjes (LICS 2024,
[arXiv:2405.10801](https://arxiv.org/abs/2405.10801)) splits kappa abstraction into a binder and a
pop, `κx. M = ∃x. ⟨x⟩ ; M`. Its terms have a syntactic dagger: reverse the term and exchange push
and pop. Its typed fragment with no sums, no star and no function symbols is the free extra
hypergraph category (Theorem 6.5). toumix and Joseph Fourment asked for it on 2026-11-24 and agreed
its design and syntax in [the thread that built it](https://ampcode.com/threads/T-aa6d903b-73cd-4bd5-a7a3-2b9f8e77bf39).

## Decision

`discopy.frobenius` has a `TermBase` whose classes are the constructs of the calculus, one Python
form each:

- a value used as a term is its push, either a `Variable` or a box applied to values, an
  `Application`; `t.at(a)` pushes it on location `a`, a `Push`
- `t.dagger()` is its pop, a `Pop`
- `N << M` is a `Sequence`, the `M ; N` of the paper, also written `M >> N`, and `M + N` and
  `M.star()` are a `Choice` and a `Star`
- `A.exists(lambda x: M)` is an `Exists`

Four rulings shaped the syntax, quoted below: one by Joseph Fourment (daydream6728) and three by
toumix, in the design thread and on the pull request.

> i think we want to preserve the fact that `A(lambda x: e)` means lambda-abstraction, while other
> sorts of binders would require an extra method on `Ty`, like `A.exists(lambda x: e)`. this way
> terms from one level would also work on higher levels of the hierarchy, but now as syntactic
> sugar. i also think we want locations from the beginning, so that we can more easily implement
> compilation to frobenius terms.

(daydream6728, 2026-11-25.)

> I would rather keep explicit kappa abstractions so A(lambda x: e) stays printed as such, only
> compile it down when required explicitly

(toumix, 2026-12-01.) So `A(lambda x: e)` is kappa abstraction at every level, here a `Kappa` that
prints as such. Only `desugar()` compiles it to `∃x. ⟨x⟩ ; e`, and its dagger is the dagger of that
compiled term. `let` is the kappa of what an expression pushes, applied to that expression. A term
applied to values runs on the stack they push, so the strings the levels below print read here.

> this option sounds better honestly, can we use `<<` instead so terms do read left to right?

(toumix, 2026-12-01, on which wire the outer of two kappas binds.) So **the head of a stack is its
first wire, and a sequence is written from right to left** as functions compose:

- `(x @ y)(lambda a, b: g(a, b))` is `g`, of domain `x @ y`. With the head the last wire, as the
  pull request first had it, it was `Swap(y, x) >> g`.
- `b << a` pushes `a` then `b` and its codomain is `b.cod @ a.cod`: a term reads from left to
  right as its outputs do.
- `(x @ y)(lambda a, b: M)` is `∃a b. M << b.dagger() << a.dagger()`: the first wire is popped
  first.
- what a term does not touch lies to the right: the `k ⊗ M` of the paper is `M @ k`.

It is the mirror image of the paper's convention, so each law of the paper holds once it is read
through the three translations above: its `M ; N` is `N << M`, its stack `k ⊗ M` is `M @ k`, and
what it pops first is the first wire.

> nested kappas don't exist anymore: they are lambdas and refused anywhere below closed. frobenius
> is closed so the nested lambdas exist but it's compact closed so their canonical form is a flat
> kappa.

(toumix, 2026-12-03, after the terms of #837.) So **a kappa is only outermost or the head of a
`let`**, as the record of 2026-12-01 has it at every level: a kappa in a kappa is never read as a
pop. It is a `Lambda`, whose canonical form is a flat kappa through the cap of a self-dual type.
Until that lambda is built ([#931](https://github.com/rel-int/discopy-next/issues/931)), a kappa in
a kappa is refused, and the tuple form `(x @ y)(lambda a, b: ...)` binds several wires.

A term evaluates by running the machine on spiders rather than values: a pop merges spiders and a
box applies to the head of the stack. What the machine builds is the `Hypergraph` of the term, in
the category of its boxes, and a hypergraph reads back as a term in normal form. The pop of an
`Application` applies the box backwards, its `Diagram.converse`, so the dagger of a term evaluates
to the converse of its diagram.

Locations are there from the start, so that other models compile to these terms. A location is a
`str`, the empty one the default stack. The domain of a term is one block per location, the default
first and then the others by name.

## Consequences

- `frobenius.Ty('x')(lambda a: ...)` is no longer a `closed.monoidal` lambda term, and
  `frobenius.Diagram.to_term()` gives a term for every diagram, of any number of outputs. A type
  applied to a string, `x('c')`, is the box of that name with no input applied to no value.
- A frobenius box applied to values is an `Application`, unless a class below it calls boxes
  otherwise, as `Diagram.from_callable` does while it runs.
- The classes that subclass `frobenius.Diagram` inherit the terms: a term keeps the types of its
  variables and evaluates in the category of its boxes, e.g. `tensor.Diagram`. A term with no box
  evaluates in `frobenius.Diagram`, a failure included. A spider with a phase, as those of
  `quantum.zx`, is bound with it, `x.exists(lambda a: ..., phase=p)` (toumix, 2026-12-02). A
  hypergraph whose spider joins a wire to its adjoint, as a cup of `lambek.pregroup` does, has no
  term, since a variable has one type: pregroup diagrams get their terms from abstract categorial
  grammars, sent down by a lexicon (toumix, 2026-12-02).
- A variable bound and never used is a spider with no leg, which `frobenius.Equation` does not
  remove: DisCoPy's spiders are special but not extra, so the ν law `∃x. ⋆ = ⋆` fails.
- Nothing is assumed of a box, which need not commute with copies and discards. So β,
  `∃x. N ; [t] ; ⟨x⟩ ; M = {t/x}(N ; M)`, holds of a value `t` with any number of boxes only when `x`
  occurs once in `N` and `M`: used twice, the substitution writes the boxes twice where the term
  copies their output, and never used it drops them. It is the choice `markov.TermBase` makes. The
  laws of unification hold of values but not of the boxes they evaluate to.
- A normal form is a section of evaluation, not a canonical form: a term of the same hypergraph at
  the same locations, so two terms the laws equate may have normal forms that list their boxes in
  another order.
- A `Star` has no diagram, and a `Choice` evaluates to the formal sum of its branches. Failure, the
  empty choice, has every type.
- The levels from `compact` down to `symmetric` are restrictions of how a variable is pushed and
  popped. They are not built yet.

## Status

Accepted, 2026-12-03, with the rulings of 2026-11-25, 2026-12-01 and 2026-12-03 quoted above and
those of 2026-12-02 on phases and pregroup, and carried out by
[next#734](https://github.com/rel-int/discopy-next/pull/734).
