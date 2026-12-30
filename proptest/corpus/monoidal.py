"""
The corpus of :class:`discopy.monoidal.TermBase`, aimed at what its strategy
does not draw: statements nested on the left of another, as the argument of
a box, of several outputs or none, and binding a name free around them.
"""

from discopy.monoidal import Box, Constant, TermBase, Ty, Variable, let

x, y = Ty("x"), Ty("y")
k, h = Constant(Box("k", x, y @ y)), Constant(Box("h", y @ y, x))
f, e = Constant(Box("f", x, x)), Constant(Box("e", x, Ty()))
m = Constant(Box("m", x @ y, x))
a, b, c = Variable("a", x), Variable("b", x), Variable("c", y)

nested = let(let(k(a), lambda c, d: k(h(c, d))), lambda c, d: h(c, d))
argument = f(let(k(a), lambda c, d: h(c, d)))
captured = let(let(k(a), lambda c, d: h(c, d)), lambda u: m(u, c))
discarded = let(e(a), lambda: f(b), offset=0)

CORPUS = {TermBase: {
    "reading": {
        "a statement nested on the left": lambda: {"term": nested},
        "a statement as an argument": lambda: {"term": argument},
        "a statement binding a name free around it":
            lambda: {"term": captured},
        "a statement of no output": lambda: {"term": discarded},
    },
    "normal_form_completeness": {
        "a statement as an argument": lambda: {"term": argument},
        "a statement nested on the left": lambda: {"term": nested},
    },
}}
