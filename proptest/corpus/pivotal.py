"""
The corpus of :class:`discopy.pivotal.Diagram`, :class:`discopy.ribbon.Diagram`
and :class:`discopy.compact.Diagram`, aimed at closed loops, which their
strategies draw rarely or never: a loop is a scalar that the plumbing of each
level keeps as data, nested, beside a strand or in either orientation.
"""

from discopy import compact, pivotal, ribbon


def loops(module):
    """ Loops of ``module``, in the order: plain, reversed, nested, beside. """
    x, y = module.Ty("x"), module.Ty("y")
    cup, cap = module.Cup, module.Cap
    loop = lambda w: cap(w, w.r) >> cup(w, w.r)
    nested = cap(x, x.r) >> x @ loop(y) @ x.r >> cup(x, x.r)
    beside = x @ loop(y) @ x.r >> cup(x, x.r) >> cap(x, x.r)
    return loop(x), loop(x.r), nested, beside


def corpus(module):
    """ The entries of one level, for each law a loop probes. """
    loop, reverse, nested, beside = loops(module)
    return {
        "repr_transparency": {
            "nested loops": lambda: {"term": nested.foliation()},
            "a loop beside a strand": lambda: {"term": beside.foliation()},
        },
        "serialisation": {
            "nested loops": lambda: {"term": nested.foliation()},
            "two loops": lambda: {"term": (loop @ reverse).foliation()},
        },
        "foliation_idempotence": {
            "nested loops": lambda: {"f": nested},
            "a loop beside a strand": lambda: {"f": beside},
        },
        "hypergraph_section": {
            "a loop either way": lambda: {"f": loop @ reverse},
            "nested loops": lambda: {"f": nested.foliation()},
        },
        "hypergraph_composition": {
            "loops": lambda: {"f": beside, "g": beside.foliation()},
        },
    }


CORPUS = {module.Diagram: corpus(module)
          for module in (pivotal, ribbon, compact)}
