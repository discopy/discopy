"""List the public members of a class, those it inherits collapsed."""

from collections import defaultdict
from pydoc import ErrorDuringImport, locate

from docutils import nodes
from sphinx import addnodes
from sphinx.util.nodes import make_refnode


def restored(cls, name):
    """The abc class whose axiom or rule a class takes back unchanged."""
    from discopy.testable import Declaration
    member = vars(cls).get(name)
    if not isinstance(member, Declaration):
        return None
    return next((
        base for base in cls.__mro__[1:] if base.__module__ == "discopy.abc"
        and isinstance(vars(base).get(name), Declaration)
        and vars(base)[name].bind(None) == member.bind(None)), None)


def select_member(app, what, name, obj, skip, options):
    """Skip what another entry documents: attributes, aliases, restorations."""
    if what not in ("class", "exception"):
        return None
    if name in app.env.temp_data.get("documented_attributes", ()):
        return True
    mro = app.env.temp_data.get("class_mro", ())
    if mro and restored(mro[0], name):
        return True
    cutoff = options.get("inherited-members")
    if isinstance(obj, type) and cutoff:
        # Autodoc copies annotations from bases onto subclasses. Look for
        # the binding itself before the inherited-members cutoff.
        for i, base in enumerate(mro):
            if i and base.__name__ in cutoff:
                return True
            if name in vars(base):
                break
    if name == "ar" and isinstance(obj, type):
        from discopy.cat import Arrow
        if obj is not Arrow and vars(obj).get("ar") is obj:
            return True
    return None


def record_bases(app, what, name, obj, options, lines):
    """Remember the MRO while autodoc has the class, including re-exports."""
    if what in ("class", "exception") and isinstance(obj, type):
        app.env.temp_data["class_mro"] = obj.__mro__
        app.env.temp_data["documented_attributes"] = {
            line.removeprefix(".. attribute:: ") for line in lines
            if line.startswith(".. attribute:: ")}
        if app.env.docname.rsplit("/", 1)[-1] == name:
            app.env.temp_data["class_bases"] = [name] + [
                f"{base.__module__}.{base.__qualname__}"
                for base in obj.__mro__[1:]]


def attach_bases(app, doctree):
    """Only summarise the page's own class, e.g. traced.monoidal.TraceTerm."""
    bases = app.env.temp_data.get("class_bases")
    if not bases:
        return
    for desc in doctree.findall(addnodes.desc):
        if bases[0] in desc[0].get("ids", ()):
            desc["class_bases"] = bases
            return


def section(cls, name, entry):
    """The list a member goes in: axioms and rules are class methods too."""
    from discopy.testable import Axiom, Rule
    member = getattr(cls, name, None)
    if isinstance(member, Axiom):
        return "Axioms"
    if isinstance(member, Rule):
        return "Rules"
    return "Methods" if entry.objtype.endswith("method") else "Attributes"


def index_members(app, env):
    """Index actual anchors once, after parallel readers have finished."""
    objects = env.get_domain("py").objects
    members = defaultdict(dict)
    for path, entry in objects.items():
        owner, _, name = path.rpartition(".")
        if entry.objtype in ("class", "exception"):
            members.setdefault(path, {})
        if not name.startswith("_"):
            members[owner][name] = owner, entry
    app.class_members = {}
    for owner, entries in members.items():
        try:
            cls = locate(owner)
        except ErrorDuringImport:
            cls = None
        for name in vars(cls) if isinstance(cls, type) else ():
            base = restored(cls, name)
            path = base and f"{base.__module__}.{base.__qualname__}"
            if base and f"{path}.{name}" in objects:
                entries[name] = path, objects[f"{path}.{name}"]
        app.class_members[owner] = {
            name: (section(cls, name, entry), path, entry)
            for name, (path, entry) in entries.items()}


def link(app, docname, path, entry, text):
    """Link a page to the entry of a class or a member."""
    return make_refnode(app.builder, docname, entry.docname, entry.node_id,
                        nodes.literal("", text), path)


def listing(app, docname, path, members):
    """Link the members of one class, separated by commas."""
    result = nodes.paragraph()
    for member, entry in sorted(members.items()):
        if result.children:
            result += nodes.Text(", ")
        result += link(app, docname, f"{path}.{member}", entry, member)
    return result


def inherited(app, docname, groups):
    """Collapse the members of the bases, under the name of each base."""
    classes = app.env.get_domain("py").objects
    items = nodes.bullet_list()
    for path, members in groups.items():
        name = path.removeprefix("discopy.")
        title = link(app, docname, path, classes[path], name) \
            if path in classes else nodes.literal("", name)
        content = listing(app, docname, path, members)
        content.insert(0, [title, nodes.Text(": ")])
        items += nodes.list_item("", content)
    count = sum(map(len, groups.values()))
    return [nodes.raw("", "<details class=\"inherited\"><summary>"
                      f"{count} inherited</summary>", format="html"),
            items, nodes.raw("", "</details>", format="html")]


def summary(app, doctree, docname):
    """List the members a class defines, then those it inherits, hidden."""
    for desc in doctree.findall(addnodes.desc):
        if not desc.get("class_bases"):
            continue
        seen, groups = set(), {
            title: {} for title in (
                "Attributes", "Methods", "Axioms", "Rules")}
        for path in desc["class_bases"]:
            for member, (title, home, entry) in app.class_members.get(
                    path, {}).items():
                if member not in seen:
                    seen.add(member)
                    groups[title].setdefault(home, {})[member] = entry
        content = desc[-1]
        position = next((i for i, child in enumerate(content)
                         if isinstance(child, addnodes.desc)), len(content))
        for title, bases in groups.items():
            own = bases.pop(desc["class_bases"][0], {})
            shown = [nodes.rubric("", title)] if own or bases else []
            if own:
                shown.append(listing(
                    app, docname, desc["class_bases"][0], own))
            if bases:
                shown += inherited(app, docname, bases)
            content.insert(position, shown)
            position += len(shown)
        if position < len(content):
            content.insert(position, nodes.rubric("", "Details"))


def setup(app):
    app.connect("autodoc-skip-member", select_member)
    app.connect("autodoc-process-docstring", record_bases, priority=600)
    app.connect("doctree-read", attach_bases)
    app.connect("env-updated", index_members)
    app.connect("doctree-resolved", summary)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
