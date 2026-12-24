"""
The free `cartesian category
<https://ncatlab.org/nlab/show/cartesian+monoidal+category>`_ extends
:mod:`~discopy.markov` by making copying natural too. Equality ``==`` still
compares layers on the nose.

>>> from discopy.cartesian import Ty, Box, Copy, Discard, Equation
>>> X, Y = map(Ty, "XY")
>>> f = Box("f", X, Y)
>>> assert Equation(f >> Copy(Y), Copy(X) >> f @ f)
>>> assert Equation(f >> Discard(Y), Discard(X))

.. autosummary::
    :template: class.rst
    :nosignatures:
    :toctree:

    Ty
    Diagram
    Box
    Copy
    Discard
    Cofunction
    Functor
    Equation
"""

from __future__ import annotations

from discopy import combinatorial, markov, messages
from discopy import cospan
from discopy.abc import CartesianCategory
from discopy.cat import category, kappa_calculus, termwise
from discopy.markov import Layer  # noqa: F401  pylint: disable=unused-import
from discopy.utils import AxiomError, export


def _normal_form(graph, dual=False, share=True):
    """ Visit producers in boundary order, optionally sharing applications. """
    source, target = (graph.cod_wires, graph.dom_wires) if dual else (
        graph.dom_wires, graph.cod_wires)
    producers = {}
    for box, (dom, cod) in zip(graph.boxes, graph.box_wires):
        inputs, outputs = (cod, dom) if dual else (dom, cod)
        for wire in outputs:
            producers[wire] = box, inputs, outputs

    representative = {wire: wire for wire in source}
    shared, boxes, wires = {}, [], []
    stack = list(reversed(target))
    while stack:
        wire = stack[-1]
        if wire in representative:
            stack.pop()
            continue
        box, inputs, outputs = producers[wire]
        missing = [i for i in inputs if i not in representative]
        if missing:
            stack.extend(reversed(missing))
            continue
        args = tuple(representative[i] for i in inputs)
        if not share or (box, args) not in shared:
            boxes.append(box)
            wires.append((outputs, args) if dual else (args, outputs))
        images = shared.setdefault((box, args), outputs) if share else outputs
        representative.update(zip(outputs, images))
    result = tuple(representative[i] for i in target)
    if dual:
        boxes.reverse()
        wires.reverse()
        result, source = source, result
    return type(graph)(graph.dom, graph.cod, tuple(boxes),
                       (source, tuple(wires), result))


@category
class Diagram(markov.Diagram, CartesianCategory):
    """
    A Markov diagram in which every box preserves copying.

    >>> X = Ty("X")
    >>> f = Box("f", X, X)
    >>> assert Diagram.copying(f)
    """
    @classmethod
    def Equation(cls, *terms, **params):
        """
        Compare laws in the free cartesian category.

        >>> assert Diagram.Equation(Id(), Id())
        """
        return Equation(*terms, **params)

    def normal_form(self, normalize=None, **params):
        """
        Keep only boxes needed by the outputs and share equal boxes fed
        by the same ordered wires. An explicit rewrite uses the inherited
        planar normal form instead.

        >>> X = Ty("X")
        >>> f = Box("f", X, X)
        >>> assert (Copy(X) >> f @ f).normal_form() == f >> Copy(X)
        """
        if normalize is not None or params:
            return super().normal_form(normalize, **params)
        return _normal_form(self.to_hypergraph()).to_diagram()


@Diagram.extend
class Box(markov.Box, Diagram):
    """
    A deterministic, affine box.

    >>> X = Ty("X")
    >>> assert Box("f", X, X).is_cartesian
    """
    def __init__(self, *args, is_deterministic=True, **params):
        if not is_deterministic:
            raise AxiomError(messages.CARTESIAN_IS_DETERMINISTIC)
        super().__init__(*args, **params)


@Diagram.extend
class Functor(markov.Functor):
    """
    A functor preserving finite products.

    >>> X = Ty("X")
    >>> assert Functor({X: X})(Copy(X)) == Copy(X)
    """
    dom = cod = Diagram
    requires = CartesianCategory


class Equation(markov.Equation):
    """
    Compare normal hypergraphs without converting them back to layers.

    >>> X = Ty("X")
    >>> assert Equation(Box("e", X, Ty()), Discard(X))
    """
    up_to = staticmethod(termwise(
        lambda d: _normal_form(d.to_hypergraph())))


Map = combinatorial.Map[Diagram]
Hypergraph = cospan.hypergraph.Hypergraph[Diagram]
Id = Diagram.id
TermBase = kappa_calculus(Diagram)
Term = TermBase.Variable | TermBase.Constant | TermBase.Application\
    | TermBase.Kappa | TermBase.Let
Bubble = Box.from_args

export(__name__)
