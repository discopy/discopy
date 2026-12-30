"""
The corpus of :class:`discopy.linear.monoidal.Diagram`, aimed at what its strategy does
not draw: the structural boxes of a linear category, i.e. dereliction,
digging, contraction, weakening, exchange and laxator.
"""

from discopy.linear.monoidal import (
    Box, Contraction, Dereliction, Diagram, Digging, Exchange, Laxator, Ty,
    Weakening)

x, y = Ty("x"), Ty("y")
f = Box("f", x, y)
twice = f.bang() >> Contraction(y) >> Dereliction(y) @ Dereliction(y)
structural = twice @ Digging(x) @ Weakening(x) @ Laxator(x, y)\
    @ Exchange(x, y)

CORPUS = {Diagram: {
    "dagger_involution": {
        "exchange": lambda: {"f": Exchange(x.bang(), y)},
    },
    "str_transparency": {
        "every structural box": lambda: {"term": structural},
    },
    "repr_transparency": {
        "every structural box": lambda: {"term": structural},
    },
    "serialisation": {
        "every structural box": lambda: {"term": structural},
    },
}}
