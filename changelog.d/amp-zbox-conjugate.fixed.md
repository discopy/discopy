`optyx.qubits.BitFlipError(p)` and `DephasingError(p)` are the positive channels `p·ρ + (1−p)·UρU`, where they had a minus, and are defined at `p = 0`, where they raised `ZeroDivisionError`: `optyx.core.zx.ZBox.conjugate` takes the complex conjugate of its amplitude instead of negating it like an angle
([next#905](https://github.com/rel-int/discopy-next/pull/905)).
