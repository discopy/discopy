"""
The corpus of :class:`discopy.copydiscard.TermBase`, aimed at what its strategy
does not draw: statements whose variables are copied or discarded, as the
argument of a box and nested on the left of another.
"""

from discopy.copydiscard import Box, Constant, TermBase, Ty, Variable, let

x, y = Ty("x"), Ty("y")
f, g = Constant(Box("f", x, y)), Constant(Box("g", y @ y, x))
a = Variable("a", x)

copied = g(f(let(f(a), lambda b: g(b, b))), f(a))
nested = let(let(f(a), lambda b: g(b, b)), lambda c: g(f(c), f(a)))
discarded = let(f(a), lambda b: a, offset=0)

CORPUS = {TermBase: {
    "reading": {
        "a copied statement as an argument": lambda: {"term": copied},
        "a copied statement nested on the left": lambda: {"term": nested},
        "a discarded statement": lambda: {"term": discarded},
    },
}}
