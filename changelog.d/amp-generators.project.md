The `proptest` job that runs the full matrix, on `main` and on a manual
dispatch, times out after 45 minutes instead of 30, since the matrix checks
every level the generators build; a pull request keeps its 30 minutes
([next#763](https://github.com/rel-int/discopy-next/pull/763)).
