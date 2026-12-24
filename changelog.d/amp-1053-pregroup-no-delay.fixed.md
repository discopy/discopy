`pregroup.Diagram` declares the feedback rules `waiting`, `delaying` and
`feedback_right` inapplicable, and its `wait` and `delay` raise `AxiomError`,
as a pregroup type has no delay, instead of raising `AttributeError` (#1053).
