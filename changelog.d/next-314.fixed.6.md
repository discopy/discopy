`optyx.classical.PostselectBit()` on no bit raises a `ValueError` that
says to postselect on at least one bit or compose `Id()` instead; it used
to fail later, with an `IndexError` when reading the first bit
([next#314](https://github.com/rel-int/discopy-next/issues/314)).
