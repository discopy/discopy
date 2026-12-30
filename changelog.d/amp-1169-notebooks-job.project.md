`build` runs the notebooks of a push to `main` in a job of their own,
`test-notebooks`, on the same three Pythons and with a 35-minute timeout:
inside `test` they cut 10 of the 90 jobs of `main`'s last 30 runs at its
40 minutes ([next#1169](https://github.com/rel-int/discopy-next/issues/1169)).
