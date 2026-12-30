"""
The corpus of :class:`discopy.rewrite.Rewrite`, aimed at what its strategy
does not draw: the tensor of two rewrites, whose layers are whiskered by a box.
"""

from discopy.monoidal import Box, Diagram, Ty
from discopy.rewrite import Rewrite

x = Ty("x")
s = Rewrite[Diagram].Box("s", Box("f", x, x), Box("g", x, x))

CORPUS = {Rewrite: {
    "str_transparency": {
        "a rewrite whiskered by a box, s @ s": lambda: {"term": s @ s},
    },
}}
