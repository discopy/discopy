"""
Make inheritance unambiguous with as short a name as possible.

Every base is shown by its short name, unless it shares it with another base
or with the class itself: then it is qualified only as far as it takes to
tell them apart, e.g. the bases of `discopy.ribbon.Diagram` read
`pivotal.Diagram, balanced.Diagram, RibbonCategory` and those of
`discopy.symmetric.Box` read `balanced.Box, Diagram`.
"""
import sys


def path(cls):
    """ Where the docs show a class: under the name its module binds it by,
    else its qualified name, e.g. ``discopy.peirce.alpha.Denial.Cut``. """
    module = sys.modules.get(cls.__module__)
    name = cls.__name__ if getattr(module, cls.__name__, None) is cls\
        else cls.__qualname__
    return f"{cls.__module__}.{name}"


def qualify(names):
    """ The shortest dotted suffix of each name that no other name ends in. """
    def suffix(name):
        parts = name.split(".")
        for k in range(1, len(parts)):
            if not any(other != name and other.split(".")[-k:] == parts[-k:]
                       for other in names):
                return ".".join(parts[-k:])
        return name
    return [suffix(name) for name in names]


def process_bases(app, name, obj, options, bases):
    if isinstance(obj, type):
        classes = [getattr(base, "__origin__", base) for base in bases]
        names = [path(cls) for cls in classes if isinstance(cls, type)]
        shown = dict(zip(names, qualify(names + [path(obj)])))
        for i, cls in enumerate(classes):
            if not isinstance(cls, type):
                continue
            full = path(cls)
            if "." in shown[full]:
                bases[i] = f":class:`{shown[full]} <{full}>`"


def setup(app):
    app.connect("autodoc-process-bases", process_bases)

    return {
        "version": "0.2",
        "parallel_read_safe": True,
        "parallel_write_safe": True,
    }
