"""
Property tests for the strategies of diagrams and of their quotients.

Every diagram category generates its arrows from the structure up to which
it compares them: a :class:`discopy.combinatorial.Map` for symmetric and compact
categories, a :class:`discopy.cospan.hypergraph.Hypergraph` for Markov and
hypergraph categories, and the :meth:`discopy.monoidal.Diagram.normal_form`
of a planar diagram otherwise. These tests check that each strategy meets
its contract, that the boundaries it is asked for are honoured and the
structure it claims is there. That a generated quotient reads back to
itself through the diagram it downgrades to is a law of its category,
:meth:`discopy.testable.Decodable.decoding`, and that a rule concludes what
its signature states is checked by ``test_rules.py``.
"""

import pytest
from hypothesis import strategies as st

from discopy import (
    balanced, braided, closed, compact, feedback, hypergraph, copydiscard,
    markov, monoidal, pivotal, ribbon, rigid, symmetric, traced)
from discopy.combinatorial import Map
from discopy.cospan.hypergraph import Hypergraph
from discopy.utils import factory_name

PLANAR = (monoidal, braided, balanced, traced.monoidal, closed.monoidal,
          rigid, pivotal, ribbon)
""" The modules whose diagrams have no symmetry, compared syntactically. """

SYMMETRIC = (symmetric, closed.symmetric, compact)
""" The modules whose diagrams are generated through a combinatorial map. """

COPY_DISCARD = (copydiscard, markov, closed.copydiscard, hypergraph)
""" The modules whose diagrams are generated through a hypergraph. """

MODULES = PLANAR + SYMMETRIC + COPY_DISCARD + (feedback.monoidal, )


def parameters(modules):
    """ One pytest parameter per module, named after its diagrams. """
    return [pytest.param(module, id=factory_name(module.Diagram))
            for module in modules]


SHAPES = {
    symmetric: lambda graph: graph.is_monogamous,
    compact: lambda graph: graph.is_bijective,
    copydiscard: lambda graph: graph.is_left_monogamous,
    markov: lambda graph: graph.is_left_monogamous,
    closed.symmetric: lambda graph: graph.is_monogamous,
    closed.copydiscard: lambda graph: graph.is_left_monogamous,
    hypergraph: lambda graph: True,
}
""" The shape of the hypergraphs each category generates. """


def property_test(check):
    def test(module, search):
        search(lambda data: check(module, data))
    return test


@pytest.mark.parametrize("module", parameters(MODULES))
@property_test
def test_boundaries(module, data):
    """ A diagram has the boundary it is asked for, in its own category. """
    dom = data.draw(module.Ty.strategy(), label="dom")
    cod = data.draw(module.Ty.strategy(), label="cod")
    diagram = data.draw(
        module.Diagram.strategy(dom=dom, cod=cod), label="diagram")
    assert isinstance(diagram, module.Diagram)
    assert (diagram.dom, diagram.cod) == (dom, cod)


@pytest.mark.parametrize("module", parameters(SYMMETRIC + COPY_DISCARD))
@property_test
def test_hypergraph_shape(module, data):
    """
    A hypergraph has the boundary it is asked for and the shape of its
    category, whatever the boundary, and is acyclic when asked to be in a
    category whose spiders have a producer.
    """
    dom = data.draw(module.Ty.strategy(), label="dom")
    cod = data.draw(module.Ty.strategy(), label="cod")
    acyclic = data.draw(st.booleans(), label="acyclic")
    graph = data.draw(Hypergraph[module.Diagram].strategy(
        dom=dom, cod=cod, acyclic=acyclic), label="graph")
    assert (graph.dom, graph.cod) == (dom, cod)
    assert SHAPES[module](graph)
    if acyclic and module in (
            symmetric, closed.symmetric, copydiscard, closed.copydiscard):
        assert graph.is_acyclic


@pytest.mark.parametrize("module", parameters(SYMMETRIC))
@property_test
def test_cmap_shape(module, data):
    """ A map is monogamous unless its category has cups and caps. """
    cmap = data.draw(Map[module.Diagram].strategy(), label="cmap")
    assert cmap.is_monogamous or module is compact
