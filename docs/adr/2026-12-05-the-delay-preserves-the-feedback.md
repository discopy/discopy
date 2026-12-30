# The delay preserves the feedback

## Context

A feedback category embeds, fully and faithfully, in the free compact semicategory it
generates, the geometry of delayed interaction proved in `discolean/DisCoLean/Feedback/`
([next#974](https://github.com/rel-int/discopy-next/pull/974),
[next#979](https://github.com/rel-int/discopy-next/pull/979)). A compact semicategory has a
half-delay from its positive category to its negative one and one back, and either composite
is the delay. Alexis (toumix) ruled that both half-delays are feedback functors; the ruling was
relayed to the thread that did the work by another one, and
[next#980](https://github.com/rel-int/discopy-next/pull/980) found what it forces: the delay of
the positive category of every compact semicategory then preserves the feedback, so a feedback
category whose delay does not is embedded in none. On 2026-12-05 he ruled on it, in his words:
"Yes, the delay preserves feedback".

The five laws of feedback of Katis, Sabadini and Walters (2002) and of Di Lavore, de Felice
and Román (2022) do not state it. Nothing here says whether it follows from them.

## Decision

- A feedback category asks a sixth law, `delay_feedback`: the delay of the feedback of `f`
  over a memory `m` is the feedback of the delay of `f` over the delay of `m`. It is a law of
  `StrictFeedback` in Lean and an axiom of `abc.FeedbackCategory` in Python, which the property
  matrix checks on every feedback category.
- A compact semicategory asks both half-delays to preserve the feedback,
  `posHalf_feedback` and `negHalf_feedback`.

## Consequences

- The delay of a feedback category is a feedback functor, `StrictFeedback.delayFunctor`.
- The diagrams of `discopy.optyx` are declared failing it, as they are joining and vanishing:
  their feedback takes its memory undelayed
  ([next#803](https://github.com/rel-int/discopy-next/issues/803)).
- A proof that the law follows from the five others would make it a theorem of `StrictFeedback`
  and leave the axiom of `abc.FeedbackCategory` as a check.

## Status

Accepted, 2026-12-05. Carried out by
[next#980](https://github.com/rel-int/discopy-next/pull/980) in Lean and by
[next#981](https://github.com/rel-int/discopy-next/pull/981) in Python.
