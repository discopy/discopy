A `quantum.channel.Channel` pickles and deep-copies: it unpickles through its
constructor, where it raised that `Matrix.__new__` was missing its array
([next#814](https://github.com/rel-int/discopy-next/issues/814)).
