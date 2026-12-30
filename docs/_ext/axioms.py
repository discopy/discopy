"""Draw each law once, on the page of the abc class that states it."""

import re
from pathlib import Path

from sphinx.util import logging

from discopy import (
    abc, balanced, biproduct, braided, cartesian, cat, cocartesian, comarkov,
    hypergraph, markov, messages, monoidal, pivotal, ribbon, rigid, spacial,
    symmetric)
from discopy.closed import monoidal as closed, symmetric as closed_symmetric
from discopy.dataflow import symmetric as dataflow
from discopy.feedback import (
    balanced as feedback_balanced, cat as feedback_cat, monoidal as feedback,
    spacial as feedback_spacial, symmetric as feedback_symmetric)
from discopy.linear import cat as linear_cat, monoidal as linear
from discopy.testable import Axiom, Equation
from discopy.utils import AxiomError

logger = logging.getLogger(__name__)

FREE = (
    cat.Arrow, monoidal.Diagram, spacial.Diagram, braided.Diagram,
    balanced.Diagram, symmetric.Diagram, markov.Diagram, comarkov.Diagram,
    cartesian.Diagram, cocartesian.Diagram, biproduct.Diagram,
    closed.Diagram, closed_symmetric.Diagram, rigid.Diagram,
    linear_cat.Arrow, linear.Diagram, feedback_cat.Arrow, feedback.Diagram,
    feedback_spacial.Diagram, feedback_balanced.Diagram,
    feedback_symmetric.Diagram, dataflow.Diagram, pivotal.Diagram,
    ribbon.Diagram, hypergraph.Diagram)
"""
The free categories to draw in, the least structure first: a law is drawn in
the first one that implements the class stating it and can build its terms.
"""

KINDS = {
    "Axioms that equality does not decide": (
        messages.NO_PLANAR_NORMAL_FORM, messages.NOT_BOUNDARY_CONNECTED,
        messages.DRAWING_PLUMBING, messages.DRAWING_DAGGER_LAYOUT,
        messages.FREE_SCALAR, messages.MERGE_IS_A_BOX, messages.OPAQUE_TRACE,
        messages.PARA_REPARAM, messages.LENS_NATURALITY,
        messages.LENS_BRAID_NATURALITY, messages.PRISM_NATURALITY,
        messages.PRISM_BRAID_NATURALITY, messages.STREAM_WAIT,
        messages.STREAM_SLIDING),
    "Axioms that are not imposed": (
        messages.FREE_BANG, messages.FREE_CURL, messages.FREE_CURRY,
        messages.FREE_FEEDBACK, messages.FREE_SPHERICAL, messages.FREE_TWIST,
        messages.FREE_WAIT, messages.FREE_WAIT_SWAP, messages.FREE_YANKING,
        messages.NO_BRAID_GROUP)}
"""
The reasons a law is declared failing that are no counterexample to it: either
the law belongs to the category but its equality tells the two sides apart, or
the free category leaves the law out. Any other reason is a law that fails.
"""

COLUMN = 800
"""The widest picture, in points, to show whole: the page shrinks the rest."""

STEPS = {
    (abc.MonoidalCategory, "interchanging"): monoidal.Interchanging,
    (abc.BraidedCategory, "braiding"): braided.DoubleBraiding,
    (abc.BraidedCategory, "braid_sliding"): braided.BraidSliding,
    (abc.SymmetricCategory, "swap_sliding"): symmetric.SwapSliding,
    (abc.RigidCategory, "snaking"): rigid.Snaking,
    (abc.RigidCategory, "cup_sliding"): rigid.CupSliding,
    (abc.RigidCategory, "cap_sliding"): rigid.CapSliding,
    (abc.HypergraphCategory, "fusing"): hypergraph.Fusing,
    (abc.HypergraphCategory, "eye_popping"): hypergraph.EyePopping,
    (abc.HypergraphCategory, "leg_crossing"): hypergraph.LegCrossing}
"""The rewrite step that applies a law."""


def canonical(owner, law):
    """The equation an abc class states, on the boxes of a free category."""
    for category in FREE:
        if not issubclass(category, owner):
            continue
        try:
            return law.bind(category).canonical()
        except (AttributeError, AxiomError, TypeError, ValueError) as error:
            logger.info("Cannot draw %s in %s: %s", law, category, error)
    return None


def on_one_wire(arrow):
    """Embed a plain category's paths in the free monoidal category."""
    def wire(obj):
        return monoidal.Ty(str(obj))

    return monoidal.Id(wire(arrow.dom)).then(*(
        monoidal.Box(str(box), wire(box.dom), wire(box.cod))
        for box in arrow.inside))


def components(equation):
    """A law of a functor can equate tuples of both objects and arrows."""
    if not isinstance(equation.terms[0], tuple):
        yield "", equation
        return
    for i, terms in enumerate(zip(*equation.terms, strict=True)):
        cls = monoidal.Equation if isinstance(terms[0], monoidal.Diagram) \
            else Equation
        yield f"-{i}", cls(*terms, symbols=equation.symbols)


def picture(equation, stem, directory):
    """Draw an equation, one side above the other when it is too wide."""
    path = directory / f"{stem}.svg"
    equation.draw(path=str(path))
    images = [(stem, equation)]
    if float(re.search(r'width="([\d.]+)pt"', path.read_text())[1]) > COLUMN:
        path.unlink()
        images = [(f"{stem}-side{i}", term)
                  for i, term in enumerate(equation.terms)]
        for name, term in images:
            term.draw(path=str(directory / f"{name}.svg"))
    for i, (name, term) in enumerate(images):
        if i:
            yield from (f".. centered:: {equation.symbols[i - 1]}", "")
        yield from (f".. image:: /_api/{name}.svg",
                    f"   :alt: {term}", "   :align: center", "")


def illustrate(owner, name, law, directory):
    """Draw a law its class states itself, not one it aliases or drops."""
    if not law.applicable or law.function.__qualname__ \
            != f"{owner.__qualname__}.{name}":
        return
    equation = canonical(owner, law)
    if equation is None:
        return
    yield ""
    for suffix, part in components(equation):
        if isinstance(part.terms[0], bool):
            continue
        if not hasattr(part, "draw") and isinstance(part.terms[0], cat.Arrow):
            part = monoidal.Equation(*map(on_one_wire, part.terms),
                                     symbols=part.symbols)
        if not hasattr(part, "draw"):
            yield from (f"``{part}``", "")
            continue
        stem = f"{owner.__module__}.{owner.__name__}.{name}{suffix}"
        yield from picture(part, stem, directory)


def link_step(owner, name):
    """Link a law to the rewrite step that applies it, if there is one."""
    step = STEPS.get((owner, name))
    if step is not None:
        path = f"{step.__module__}.{step.__name__}"
        yield from ("", "As a rewrite step: "
                    f":class:`{path.removeprefix('discopy.')} <{path}>`.", "")


def failing(category):
    """The laws of abc declared failing in a category, by their reason."""
    groups = {}
    for name, law in category.axioms.items():
        owner = next((
            base for base in reversed(category.__mro__)
            if base.__module__ == abc.__name__
            and isinstance(vars(base).get(name), Axiom)), None)
        if owner is not None and law.broken:
            groups.setdefault(law.__doc__, []).append((owner, name))
    return groups


def list_failing(category):
    """Link each law that fails to its drawing, under the reason it does."""
    kinds = {title: [] for title in (*KINDS, "Axioms that fail")}
    for reason, laws in failing(category).items():
        title = next((title for title, reasons in KINDS.items()
                      if reason in reasons), "Axioms that fail")
        kinds[title].append((reason, laws))
    for title, groups in kinds.items():
        if groups:
            yield from ("", f".. rubric:: {title}", "")
        for reason, laws in groups:
            links = ", ".join(
                f":meth:`{name} <{owner.__module__}.{owner.__name__}.{name}>`"
                for owner, name in laws)
            yield from (f"* {links}", "", f"  {reason}", "")


def process_docstring(app, what, name, obj, options, lines):
    """Only the page of a class itself, not its summaries and re-exports."""
    page = app.env.temp_data.get("docname")
    if what == "class" and page == f"_api/{name}" and isinstance(obj, type) \
            and getattr(obj, "ar", None) is obj and hasattr(obj, "axioms"):
        lines.extend(list_failing(obj))
    owner, _, law = name.rpartition(".")
    if what == "method" and page == f"_api/{owner}" and isinstance(obj, Axiom)\
            and owner == f"{abc.__name__}.{obj.category.__name__}":
        lines.extend(illustrate(
            obj.category, law, obj, Path(app.srcdir) / "_api"))
        lines.extend(link_step(obj.category, law))


def setup(app):
    app.connect("autodoc-process-docstring", process_docstring, priority=700)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
