`Copy` and `Match` print as their constructors, a self-adjoint `QuantumGate`
such as `Y` shows its `is_dagger=None` in its repr, and `repr_nonfinite`
spells a complex number with a negative zero as `complex('(-0-1j)')`, so
the strings and reprs of `quantum.gates` read back
([next#806](https://github.com/rel-int/discopy-next/issues/806)).
