# -*- coding: utf-8 -*-

"""
The free `Markov category <https://ncatlab.org/nlab/show/Markov+category>`_,
i.e. a copy-discard category where discarding is natural, see
:cite:t:`FritzLiang23`: discarding the output of a box is discarding its input,
``f >> Discard(f.cod) == Discard(f.dom)``.

Every class of this module subclasses that of
:mod:`~discopy.copydiscard`, so a Markov diagram is a copy-discard diagram
with the same layers, those of :class:`copydiscard.Layer
<discopy.copydiscard.Layer>`: ``==`` is still equality on the nose, while
:class:`Equation` compares diagrams in the free Markov category, i.e. by the
hypergraphs of their :meth:`Diagram.remove_discarded`.

Summary
-------

.. autosummary::
    :template: class.rst
    :nosignatures:
    :toctree:

    Ty
    Nat
    Diagram
    Box
    Cofunction
    Swap
    Permutation
    Copy
    Discard
    Sum
    Functor
    Equation
    TermBase
    Variable
    Constant
    Application
    Kappa
    Let
"""

from __future__ import annotations

from discopy import copydiscard, combinatorial, messages, monoidal
from discopy import cospan
from typing import Self

from discopy.cat import category, kappa_calculus, termwise
from discopy.copydiscard import (  # noqa: F401  pylint: disable=unused-import
    Layer)
from discopy.testable import (
    Equation as AbstractEquation, Hom, Obj, Tensor, axiom)
from discopy.utils import AxiomError, deprecated_alias, export


@category
class Diagram(copydiscard.Diagram):
    """
    A Markov diagram is a copy-discard diagram whose discards are natural,
    compared up to :meth:`remove_discarded`.

    Parameters:
        inside(Layer) : The layers inside the diagram.
        dom (monoidal.Ty) : The domain of the diagram, i.e. its input.
        cod (monoidal.Ty) : The codomain of the diagram, i.e. its output.

    Example
    -------
    >>> x, y = map(Ty, "xy")
    >>> f, g = Box("f", x, y), Box("g", y, x)
    >>> assert Diagram.Equation(Copy(x) >> f @ x >> Discard(y) @ x, Id(x))
    >>> assert not copydiscard.Equation(
    ...     Copy(x) >> f @ x >> Discard(y) @ x, Id(x))

    Copying is not natural: a copy of a sample is not two samples.

    >>> f = Box("f", x, x)
    >>> assert not Equation(f >> Copy(x), Copy(x) >> f @ f)
    """
    def remove_discarded(self) -> Diagram:
        """
        The normal form of a diagram under the naturality of discarding:
        remove each box whose outputs are all discarded, i.e. read by no
        other box nor by the codomain, along with their discards, and repeat
        until no box is left to remove. A box with no output, e.g. an
        effect, is removed with the discard of its input.

        Removing a box never gives another box a reader, so the boxes
        removed and the result do not depend on the order they are removed
        in: two diagrams are equal in the free Markov category if and only
        if their normal forms have isomorphic hypergraphs, see
        :cite:t:`FritzLiang23` and :class:`Equation`.

        Example
        -------
        >>> x, y = map(Ty, "xy")
        >>> f, g = Box("f", x, y @ y), Box("g", y, x)
        >>> diagram = f >> g @ Discard(y) >> Discard(x)
        >>> print(diagram.remove_discarded())
        Discard(x)
        >>> diagram = f >> g @ Discard(y) >> Copy(x) >> x @ Discard(x)
        >>> print(diagram.remove_discarded())
        f >> Cofunction(y @ y, [0]) >> g
        """
        graph = self.to_hypergraph()
        while True:
            read = set(graph.cod_wires).union(
                *(spiders for spiders, _ in graph.box_wires))
            kept = [i for i, (_, outputs) in enumerate(graph.box_wires)
                    if read.intersection(outputs)]
            if len(kept) == len(graph.boxes):
                return graph.to_diagram()  # ty: ignore[invalid-return-type]
            box_wires = tuple(graph.box_wires[i] for i in kept)
            spiders = set(graph.dom_wires).union(graph.cod_wires, *(
                inputs + outputs for inputs, outputs in box_wires))
            graph = type(graph)(
                graph.dom, graph.cod, tuple(graph.boxes[i] for i in kept),
                (graph.dom_wires, box_wires, graph.cod_wires),
                {spider: typ for spider, typ in enumerate(graph.spider_types)
                 if spider in spiders})

    @axiom
    def discarding[A: Obj[monoidal.Ty], B: Obj[monoidal.Ty]](
            cls, f: Hom[Self, A, B]) -> AbstractEquation:
        """ Discarding the output is discarding the input. """
        return cls.Equation(f >> cls.discard(f.cod), cls.discard(f.dom))

    @axiom
    def remove_discarded_idempotence[A: Obj[monoidal.Ty], B: Obj[monoidal.Ty]](
            cls, f: Hom[Self, A, B]
    ) -> AbstractEquation[Hom[Self, A, B]]:
        """ The normal form of a normal form is itself, up to hypergraph. """
        normal_form = f.remove_discarded()
        return copydiscard.Equation(
            normal_form.remove_discarded(), normal_form)

    @axiom
    def remove_discarded_congruence[
            A: Obj[monoidal.Ty], B: Obj[monoidal.Ty], C: Obj[monoidal.Ty],
            D: Obj[monoidal.Ty], E: Obj[monoidal.Ty]](
            cls, f: Hom[Self, A, B], g: Hom[Self, B, C], h: Hom[Self, D, E]
    ) -> AbstractEquation[Hom[Self, Tensor[A, D], Tensor[C, E]]]:
        """
        The normal form respects composition and tensor: normalising the
        parts first gives the same normal form as the whole.
        """
        f_, g_, h_ = (d.remove_discarded() for d in (f, g, h))
        return cls.Equation((f >> g) @ h, (f_ >> g_) @ h_)


@Diagram.extend
class Box(copydiscard.Box, Diagram):
    """
    A Markov box is a copy-discard box that is affine, i.e. discarding its
    output is discarding its input: it need not be deterministic.

    Parameters:
        name (str) : The name of the box.
        dom (monoidal.Ty) : The domain of the box, i.e. its input.
        cod (monoidal.Ty) : The codomain of the box, i.e. its output.
        is_deterministic : Whether copying commutes with the box.

    Example
    -------
    >>> p, x = map(Ty, "px")
    >>> sample = Box("sample", p, x, is_deterministic=False)
    >>> assert sample.is_affine and not sample.is_deterministic
    >>> Box("condition", x, Ty(), is_affine=False)
    Traceback (most recent call last):
    ...
    discopy.utils.AxiomError: Every box of markov.Diagram is affine, \
discarding being natural: condition is not.
    """
    def __init__(self, *args, is_affine=True, **params):
        if not is_affine:
            raise AxiomError(messages.MARKOV_IS_AFFINE.format(
                "markov.Diagram", args[0] if args else params.get("name")))
        super().__init__(*args, **params)


@Diagram.extend
class Equation(copydiscard.Equation):
    """
    The equation of Markov diagrams, compared by the hypergraphs of their
    :meth:`Diagram.remove_discarded`.

    >>> x = Ty("x")
    >>> f = Box("f", x, x)
    >>> assert Equation(Copy(x) >> f @ x >> Discard(x) @ x, Id(x))
    >>> assert Diagram.Equation(Box("s", Ty(), x) >> Discard(x), Id())
    """
    up_to = staticmethod(termwise(
        lambda diagram: diagram.remove_discarded().to_hypergraph()))


Map = combinatorial.Map[Diagram]
Hypergraph = cospan.hypergraph.Hypergraph[Diagram]
Id = Diagram.id

TermBase = kappa_calculus(Diagram)
Term = TermBase.Variable | TermBase.Constant | TermBase.Application\
    | TermBase.Kappa | TermBase.Let

Bubble = Box.from_args

export(__name__)

__getattr__ = deprecated_alias(__name__, {"Merge": "discopy.comarkov.Merge"})
