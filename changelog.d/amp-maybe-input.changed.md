`Maybe` channels now raise `TypeError` on `None` as an ordinary input.
Reserving `None` for failure restores the identity law
([next#1195](https://github.com/rel-int/discopy-next/pull/1195)).
