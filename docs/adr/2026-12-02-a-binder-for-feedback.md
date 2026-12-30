# A binder for feedback

## Context

[`2026-12-01-terms-are-not-diagrams.md`](2026-12-01-terms-are-not-diagrams.md) gave the levels
with feedback a `TraceTerm`, `U.trace(lambda w: e)`, binding `w : U` or `w : U.delay()`: one
binder for two operators, the trace and the delayed feedback. Kappa and lambda are kept apart
because they have two translations to diagrams; so are these. toumix asked, on 2026-12-02, in
the Amp thread T-01a23c31:

> We need a term language for feedback categories

and, on the proposal made there:

> all your recommendations make sense, only nitpick is we should have the state as last argument
> of the binder not the first

## Decision

- Feedback has a binder of its own, `S.feedback(lambda *xs, s: (*ys, t))`, a `FeedbackTerm`: it
  binds inputs `xs : X` and the state `s : S.d`, the state last both as a parameter and as an
  output, as `Feedback` goes from `X @ S.d` to `Y @ S`, and it evaluates to the `Feedback` of the
  diagram of its body. The binder sees the previous state already delayed, so every term is
  causal: it reads as a Mealy machine. Without `dom=`, the types of the inputs are those of the
  arguments it is applied to.
- `S.trace(lambda w: e)` binds `w : S` only, and evaluates to a `Trace`: a `TraceTerm` over a
  delayed variable is refused.
- Terms side by side are a `Tuple`, which a Python function returns as a tuple, from `feedback`
  up. `wait(e) : X.d` is the constant of a `Wait` applied to `e`, and `f.d` the constant of the
  delayed box, applied to delayed arguments. Followed-by stays in `discopy.dataflow`.
- The axioms of feedback are rewrites of terms. Vanishing, a binder of no input over the empty
  type is its body, and joining, nested binders are one over the tensor of the states, hold of
  free diagrams on the nose and are part of `canonical_form`. Tightening, substitution of the
  arguments into the body, and strength, outputs that use no state float out, hold of streams and
  not of free diagrams, so they are methods, `tighten` and `strengthen`, checked against streams.
  Sliding is renaming the state along an isomorphism only, a permutation from `feedback.symmetric`
  up: alpha equivalence of feedback terms is up to the permutations of their states.
- `Diagram.to_term` reads a feedback on the right as the binder of the term of its argument, and
  the reading law holds as for #837: `t.eval().to_term()` is alpha-equivalent to
  `t.closure().canonical_form()`.
- A functor into a category with no trace, e.g. streams, raises on a `Trace` with a message
  saying so: a trace has no stream, a feedback over a delayed state does
  ([#843](https://github.com/rel-int/discopy-next/issues/843)).

## Consequences

- `U.delay().trace(lambda w: e)` is refused where it evaluated to a feedback: it is written
  `U.feedback(lambda w: e)`.
- A term with several outputs reads back from a diagram with several outputs from `feedback` up,
  as a tuple, and a `let` whose body is a tuple taking its variables in a block, in order, is
  inlined into that tuple.
- The property matrix does not generate feedback terms yet: the strategies draw the terms of the
  level below, so the reading law on them is checked by the unit tests alone.

## Status

Accepted, 2026-12-02, carried out by a pull request stacked on
[#837](https://github.com/rel-int/discopy-next/pull/837).
