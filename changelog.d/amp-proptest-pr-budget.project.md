A pull request's `proptest` job draws fifty examples per cell under `fast`
rather than a hundred, and times out after 45 minutes like `main`'s, so a pull
request touching many modules no longer times out; the `pr` profile, which
`main` runs and pull requests do not, is renamed `full`
([next#998](https://github.com/rel-int/discopy-next/pull/998)).
