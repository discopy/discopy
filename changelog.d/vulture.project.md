`vulture` fails a pull request that adds code nothing in the package, its
tests, docs or benchmarks uses; `.github/vulture_whitelist.py` lists the 151
names it found on `main`, each to be deleted or justified
([next#794](https://github.com/rel-int/discopy-next/pull/794)).
