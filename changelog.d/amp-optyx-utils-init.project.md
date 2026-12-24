`discopy/optyx/utils/` is a package with an `__init__.py`, so `pylint discopy`
lints its three modules, which astroid's package walk skipped
([next#552](https://github.com/rel-int/discopy-next/issues/552)).
