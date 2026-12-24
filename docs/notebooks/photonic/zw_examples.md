---
title: Zw Examples
marimo-version: 0.24.0
---

```python {.marimo}
import marimo as mo
```

# Evaluating photonic circuits using the permanent method and tensor networks
<!---->
By representing the circuits in $\bf{ZW}_\infty$, we can treat them as tensor networks which can be contracted using different methods: the permanent of the unitary, Perceval's simulator, or a tensor network contracted by DisCoPy or Quimb.

```python {.marimo}
import numpy as np

from discopy.photonic import modes
from discopy.matrix import OptEinsum
from discopy.photonic.backends import PermanentBackend
from discopy.photonic.perceval import PercevalBackend
```

## Hong-Ou-Mandel effect
<!---->
We can define the optical circuit for the Hong-Ou-Mandel effect as a photonic diagram:

```python {.marimo}
hom = modes.Create(1, 1) >> modes.BS >> modes.Select(1, 1)
```

```python {.marimo}
hom.draw()
```

Its Kraus map is a $\bf{ZW}_\infty$ diagram:

```python {.marimo}
hom.get_kraus().draw()
```

Evaluating the permanent, and with Perceval, which gives the probability rather than the amplitude:

```python {.marimo}
hom.eval(PermanentBackend()).tensor.array
```

```python {.marimo}
hom.eval(PercevalBackend()).tensor.array
```

Evaluating the tensor network with `opt_einsum` in place of Quimb, the default of `eval()`:

```python {.marimo}
hom.eval(contractor=OptEinsum()).tensor.array
```

# Number operator

```python {.marimo}
number_operator = modes.NumOp()
number_operator.get_kraus().draw()
```

On $n$ photons, the number operator gives the amplitude $n$:

```python {.marimo}
def number(n):
    return modes.Create(n) >> number_operator >> modes.Select(n)

for _n in (2, 3, 12):
    assert np.isclose(number(_n).eval(PermanentBackend()).tensor.array, _n)
    assert np.isclose(number(_n).eval(contractor=OptEinsum()).tensor.array, _n)

number(12).eval(contractor=OptEinsum()).tensor.array
```

## More complicated circuit

```python {.marimo}
circ = (
    modes.Create(1, 1, 1, 1)
    >> modes.BBS(0.3) @ modes.MZI(0.34, 0.10)
    >> modes.Phase(1 / 4) @ modes.Id(2) @ modes.Phase(1 / 8)
)
```

```python {.marimo}
circ.draw()
```

```python {.marimo}
circ.get_kraus().draw()
```

The four methods give the same distribution over the output occupations:

```python {.marimo}
distributions = [
    circ.eval(**params).prob_dist()
    for params in (
        {"backend": PercevalBackend()}, {"backend": PermanentBackend()},
        {"contractor": OptEinsum()}, {})]
occupations = set().union(*distributions)

assert all(
    np.isclose(distribution.get(key, 0), distributions[0].get(key, 0))
    for distribution in distributions for key in occupations)

dict(sorted(distributions[0].items()))
```
