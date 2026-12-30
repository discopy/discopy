"""
The corpus of :mod:`discopy.tensor`: cups and caps around a state and an
effect, whose hypergraph lists the effect before the state that feeds it, so
its foliation sorts the boxes first, see rel-int/discopy-next#1282.
"""

from discopy import tensor
from discopy.tensor import Box, Cap, Cup, Dim

x, y = Dim(2), Dim(3)
f = Box("f", Dim(1), x @ y @ x @ x @ x, [0] * 48)
e = Box("e", x @ y @ x, Dim(1), [0] * 12)

CORPUS = {tensor.Diagram: {
    "foliation_idempotence": {
        "cups around a state and an effect": lambda: {"f": (
            Cap(y, y) @ x >> y @ Cap(x, x) @ y @ x >> y @ x @ e
            >> y @ x @ f >> y @ Cup(x, x) @ y @ x @ x @ x
            >> Cup(y, y) @ x @ x @ x)},
    },
}}
