Update imports and serialised diagrams that name planar classes at the
package roots to use `discopy.feedback.monoidal` or `discopy.traced.monoidal`.
The old paths no longer load. Import `TraceTerm` from `discopy.traced.monoidal`
or another traced level. Feedback diagrams still support undelayed
loops through `Ty.trace` ([next#1172](https://github.com/rel-int/discopy-next/pull/1172)).
