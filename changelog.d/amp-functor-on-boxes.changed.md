One `Functor` maps diagrams and terms alike, keyed by boxes: a lambda constant of `closed` and `lambek` has a `box`, the state of its type, and maps to `ar_map[constant.box]`; a constant given as a key of `ar_map` is stored as its box, so a lexicon is still written `{x("a"): y("b")}`, and the identity functor sends a term to itself
([next#837](https://github.com/rel-int/discopy-next/pull/837)).
