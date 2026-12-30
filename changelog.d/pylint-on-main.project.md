CI runs pylint on `main` after a merge rather than on every pull request, and
`.pylintrc`'s `fail-under` is a fixed 9, no longer the score of `main`, which
need not rise; flake8, ruff and ty still run on every pull request
([next#791](https://github.com/rel-int/discopy-next/pull/791)).
