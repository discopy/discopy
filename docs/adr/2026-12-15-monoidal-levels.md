# Monoidal levels have their own modules

## Context

[Feedback and linear are packages](2026-11-25-feedback-and-linear-are-packages.md)
put the planar feedback diagrams in the package itself. [#1170](https://github.com/rel-int/discopy-next/pull/1170)
gave them and their traced counterparts separate pages, so the paths in the
API index could not be imported. Alexis asked that “the docs should reflect
the python imports faithfully”.

## Decision

`feedback.monoidal` and `traced.monoidal` define the planar levels. The
packages expose modules. Only traced levels expose the public name
`TraceTerm`. At feedback levels, `U.trace` builds a private `_TraceTerm`.

## Consequences

Import `Ty`, `Box` and their peers from the desired level. Old imports and
serialised diagrams naming the package instead of the level need migrating.
Feedback diagrams still admit traces over undelayed wires.

## Status

Accepted, 2026-12-15, [#1172](https://github.com/rel-int/discopy-next/pull/1172).
