`Discard` and `MixedState` take a single wire, e.g. a qudit, where building
them raised `TypeError`. The string of a controlled gate with no name of its own, of a mixed scalar,
of the dagger of a square root and of the discard of a qudit reads back as the
gate ([next#1465](https://github.com/rel-int/discopy-next/pull/1465)).
