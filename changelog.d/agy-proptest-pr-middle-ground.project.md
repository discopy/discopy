Pull requests running `proptest` under `fast` now replay the shared
`hypothesis-example-db` artifact, compare executed and statically deferred
cells against `main`'s `--proptest-baseline` report, and expand to every cell
of categories in `discopy/` modules touched by the pull request diff
([next#959](https://github.com/rel-int/discopy-next/pull/959)).
