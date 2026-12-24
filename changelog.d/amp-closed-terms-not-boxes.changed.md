The lambda terms of `closed.monoidal`, `closed.markov` and `lambek` are no longer boxes: a term evaluates to a diagram, `term.eval()`, and is never a box inside one, so it loses the methods of a diagram, and the laws of `Box` no longer apply to it, see the ADR "Terms are not diagrams"
([next#837](https://github.com/rel-int/discopy-next/pull/837)).
