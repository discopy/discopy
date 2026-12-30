"""
Draw docs/api/architecture.html, the table of the free categories that
docs/api/syntax.rst includes, and the picture of each of its cells in
docs/_static/architecture/, each drawn by its own module.

    uv run python docs/architecture.py
"""

import importlib
from pathlib import Path

from discopy import monoidal
from discopy.drawing import string

DOCS = Path(__file__).parent
PICTURES = DOCS / "_static" / "architecture"

HEAD = [("progressive", None), ("traced", "traced"), ("closed", "closed"),
        ("duals", None)]
GRID = [
    ["cat", None, "closed.monoidal", "rigid"],
    ["monoidal", "traced.monoidal", "traced.closed.monoidal", "pivotal"],
    ["spacial", "traced.spacial", None, None],
    ["braided", None, None, None],
    ["balanced", "traced.balanced", None, "ribbon"],
    ["symmetric", "traced.symmetric", "closed.symmetric", "compact"],
    ["copydiscard", "traced.copydiscard", "closed.copydiscard", "hypergraph"],
    ["biproduct", "traced.biproduct", None, None],
]


def picture(name):
    """ The equation that defines a module, drawn by itself; that of
    ``cat`` is put together from drawings, with the identity a longer wire,
    since composing with the identity diagram draws nothing, and the left of
    ``balanced`` turns two ribbons over as one band, which the right braids
    and twists one by one. The picture is a law of the category, which its
    module need not decide: ``traced.biproduct`` unfolds a loop of copy
    and merge once, both sides being the series of ``f`` repeated at least
    once, while its trace is an opaque box. """
    m = importlib.import_module(
        "discopy." + ("monoidal" if name == "cat" else name))
    eq = getattr(m, "Equation", monoidal.Equation)
    x, y = m.Ty("x"), m.Ty("y")
    f, g = m.Box("f", x, x), m.Box("g", x, x)
    if name == "cat":
        wire = string.Diagram.id(x).stretch(1)
        lhs, rhs = wire >> f.to_drawing(), f.to_drawing() >> wire
        return lhs.add(f.to_drawing(), "=").add(rhs, "=")
    if name == "monoidal":
        return eq(f @ x >> x @ g, x @ g >> f @ x)
    if name == "spacial":
        s = m.Box("s", m.Ty(), m.Ty())
        return eq(s @ x, x @ s)
    if name == "braided":
        return eq(f @ x >> m.Braid(x, x), m.Braid(x, x) >> x @ f)
    if name == "balanced":
        twist = m.DualRailTwist(m.double_rail(x @ x))
        twist.height = 3
        rhs = (m.Braid(x, x) >> m.Twist(x) @ m.Twist(x)
               >> m.Braid(x, x)).to_braided().foliation()
        return twist.to_drawing().stretch(.5).add(
            rhs.to_drawing().stretch(.5), "=")
    if name == "symmetric":
        return eq(m.Swap(x, y) >> m.Swap(y, x), m.Id(x @ y))
    if name == "copydiscard":
        return eq(m.Copy(x) >> x @ m.Discard(x), m.Id(x))
    if name == "biproduct":
        copy, merge = m.Copy(x), m.Merge(x)
        return eq(merge >> copy,
                  copy @ copy >> x @ m.Swap(x, x) @ x >> merge @ merge)
    if name == "traced.monoidal":
        f = m.Box("f", x @ x, x @ x)
        return eq((f >> x @ g).trace(), (x @ g >> f).trace())
    if name == "traced.spacial":
        return eq(f.trace(left=True), f.trace())
    if name == "traced.balanced":
        return eq(*(d.to_braided() for d in (
            m.Braid(x, x).trace(), m.Twist(x))))
    if name == "traced.symmetric":
        return eq(m.Swap(x, x).trace(), m.Id(x))
    if name == "traced.copydiscard":
        copies = m.Box("f", y, x @ y).trace() >> m.Copy(x)
        return eq(copies >> m.Swap(x, x), copies)
    if name == "traced.biproduct":
        loop = (m.Merge(x) >> f >> m.Copy(x)).trace()
        return eq(loop, f >> m.Copy(x) >> x @ loop >> m.Merge(x))
    if name == "traced.closed.monoidal":
        ev = m.Eval(x << y)
        f = m.Box("f", x @ x, x @ x)
        return eq((ev @ x >> f).trace(), ev >> f.trace())
    if name.startswith("closed."):
        z = m.Ty("z")
        f = m.Box("f", x @ y, z)
    if name == "closed.monoidal":
        return eq(f.curry() @ y >> m.Eval(z << y), f,
                  x @ f.curry(left=False) >> m.Eval(x >> z, left=False))
    if name == "closed.symmetric":
        return eq(f.curry(), (m.Swap(y, x) >> f).curry(left=False))
    if name == "closed.copydiscard":
        return eq(x @ m.Copy(y) >> f.curry() @ y @ y >> m.Eval(z << y) @ y,
                  x @ m.Copy(y) >> f @ y)
    if name == "rigid":
        return eq(x @ m.Cap(x.r, x) >> m.Cup(x, x.r) @ x, m.Id(x))
    if name == "pivotal":
        g = m.Box("f", x, y)
        transpose = m.Cap(x.r, x) @ g.cod.r >> x.r @ g @ g.cod.r\
            >> x.r @ m.Cup(g.cod, g.cod.r)
        return eq(transpose, g.r)
    if name == "ribbon":
        return eq(*(d.to_ribbons() for d in (
            m.Twist(x) @ x.r >> m.Cup(x, x.r),
            x @ m.Twist(x.r) >> m.Cup(x, x.r))))
    if name == "compact":
        return eq(f @ x.r >> m.Cup(x, x.r), x @ f.r >> m.Cup(x, x.r))
    if name == "hypergraph":
        return eq(m.Spider(1, 2, x) @ x >> x @ m.Spider(2, 1, x),
                  m.Spider(2, 2, x))
    raise KeyError(name)


def draw(name):
    """ Draw the picture of a module. """
    drawing = picture(name).to_drawing()
    # Drawn to scale, at one unit per 0.4 inch and at least three units high:
    # the images share a height in the table, so they share a scale up to it.
    drawing.draw(path=str(PICTURES / f"{name}.svg"), margins=(.1, .1),
                 wire_labels=False, fontsize=10, aspect="equal", nodesize=.4,
                 figsize=(.4 * drawing.width, .4 * max(drawing.height, 3)))


def link(name, text=None):
    """ A link to the API page of a module, relative to api/. """
    return f'<a href="../_api/discopy.{name}.html">{text or name}</a>'


def cell(name):
    """ The module of a cell with its picture. """
    return (f'{link(name)}<br><img src="../_static/architecture/{name}.svg"'
            f' alt="{name}"/>')


def table():
    """ The HTML of the table. """
    lines = [
        "<!-- Written by docs/architecture.py and included in",
        "     docs/api/syntax.rst: the links are relative to api/. -->",
        '<table id="architecture-diagram">', "    <thead>", "    <tr>"]
    for title, module in HEAD:
        lines.append(
            f"        <th>{link(module, title) if module else title}</th>")
    lines += ["    </tr>", "    </thead>", "    <tbody>"]
    for row in GRID:
        lines.append("    <tr>")
        for name in row:
            lines.append(f"        <td>{cell(name) if name else ''}</td>")
        lines.append("    </tr>")
    lines += ["    </tbody>", "</table>", ""]
    return "\n".join(lines)


def main():
    """ Draw every picture and write the table. """
    PICTURES.mkdir(parents=True, exist_ok=True)
    for row in GRID:
        for name in filter(None, row):
            draw(name)
    (DOCS / "api" / "architecture.html").write_text(table())


if __name__ == "__main__":
    main()
