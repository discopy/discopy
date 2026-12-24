"""
Link each name of a type to what it means where it is written.

A type, e.g. ``Hom[C1, X, X]`` in the signature of
`discopy.abc.Category.id`, is a list of names that Sphinx looks up by suffix
when the documented object's own module does not define them, so ``Tensor``
matches a class at every level and the type parameter ``X`` the spider
`discopy.quantum.zx.X`. Each name is read instead as a type checker reads
it: among the type parameters of the object and of its classes, then in the
globals of the module that defines it and what it imports under
``if TYPE_CHECKING:``. A name bound to a documented object links to it,
and one bound to anything else, e.g. a type parameter or the type alias
`discopy.cat.Term`, links nothing.
"""

import ast
import importlib
import importlib.util
import inspect
from collections import ChainMap
from functools import cache, cached_property
from types import ModuleType

from docutils import nodes
from sphinx import addnodes
from sphinx.transforms.post_transforms import SphinxPostTransform


def owners(module, fullname):
    """
    The module, then each object down the dotted ``fullname``, as far as one
    can be called and, if annotated, is a Python function, e.g. a rule, or a
    factory, i.e. a class of the module bound under its own name: any other
    attribute is read in the scope of its class, and a property in that of
    its function.
    """
    chain = [importlib.import_module(module)]
    for part in fullname.split("."):
        value = getattr(chain[-1], part, None)
        value = value.fget if isinstance(value, property)\
            else value.func if isinstance(value, cached_property)\
            else value
        annotated = part in getattr(chain[-1], "__annotations__", {})
        factory = isinstance(value, type) and value.__name__ == part\
            and value.__module__ == module
        rule = inspect.isfunction(getattr(value, "__func__", value))
        if not callable(value) or annotated and not (factory or rule):
            break
        chain.append(value)
    return chain


@cache
def checking(module):
    """ The names ``module`` imports under ``if TYPE_CHECKING:``. """
    scope = {}
    if module is None:
        return scope
    tree = ast.parse(inspect.getsource(importlib.import_module(module)))
    for block in tree.body:
        if not (isinstance(block, ast.If)
                and ast.unparse(block.test).endswith("TYPE_CHECKING")):
            continue
        for statement in block.body:
            for alias in getattr(statement, "names", ()):
                try:
                    if isinstance(statement, ast.ImportFrom):
                        base = importlib.util.resolve_name(
                            "." * statement.level + (statement.module or ""),
                            importlib.import_module(module).__package__)
                        parent = importlib.import_module(base)
                        scope[alias.asname or alias.name] = getattr(
                            parent, alias.name) if hasattr(
                            parent, alias.name) else importlib.import_module(
                            f"{base}.{alias.name}")
                    elif alias.asname:  # import a.b as c binds c to a.b
                        scope[alias.asname] = importlib.import_module(
                            alias.name)
                    else:  # import a.b binds a, once a.b is imported
                        importlib.import_module(alias.name)
                        top = alias.name.split(".")[0]
                        scope[top] = importlib.import_module(top)
                except (AttributeError, ImportError):
                    continue
    return scope


def lookup(name, chain):
    """
    The value of a dotted ``name`` in the scope of ``chain[-1]``, and the
    module whose globals bind it, ``None`` for a type parameter.
    """
    head, *rest = name.split(".")
    functions = [getattr(obj, "__func__", obj) for obj in chain[1:]]
    for obj in reversed(functions):
        for parameter in getattr(obj, "__type_params__", ()):
            if parameter.__name__ == head:
                return parameter, None
    # a class takes the types of its constructor and of its own docstring
    target = functions[-1]
    constructor = target.__init__ if isinstance(target, type) else target
    for scope in (getattr(constructor, "__globals__", {}),
                  vars(importlib.import_module(target.__module__))):
        names = ChainMap(scope, checking(scope.get("__name__")))
        if head in names:
            module, value = scope["__name__"], names[head]
            break
    else:
        raise KeyError(head)
    for attribute in rest:
        value = getattr(value, attribute)
    return value, module


def paths(value, name, module):
    """ The paths where ``value``, bound to ``name`` in ``module``, can be. """
    if isinstance(value, ModuleType):
        yield value.__name__
    elif hasattr(value, "__module__") and hasattr(value, "__qualname__"):
        yield f"{value.__module__}.{value.__qualname__}"
    yield f"{module}.{name}"


class ScopedTypes(SphinxPostTransform):
    """ Resolve the names of each type in the scope of its object. """
    default_priority = 5  # before ReferencesResolver, at 10

    def run(self, **kwargs):
        objects = self.env.get_domain("py").objects
        for node in list(self.document.findall(addnodes.pending_xref)):
            # Sphinx searches by suffix whenever the key is there at all
            if node.get("refdomain") != "py" or "refspecific" not in node:
                continue
            parent = node.parent
            while parent is not None and not isinstance(parent, addnodes.desc):
                parent = parent.parent
            if parent is None:
                continue
            signature = parent.children[0]
            try:
                value, module = lookup(node["reftarget"], owners(
                    signature["module"], signature["fullname"]))
            except Exception:  # a documented attribute can raise anything
                continue
            documented = module and next((
                path for path in paths(value, node["reftarget"], module)
                if path in objects), None)
            if documented:
                node["reftarget"] = documented
            else:
                node.replace_self(node.children or nodes.Text(
                    node["reftarget"]))


def setup(app):
    app.add_post_transform(ScopedTypes)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
