"""Check that the public names a pull request adds to ``discopy/`` show
themselves in a doctest.

Runs from ``doctests.yml`` with the files the pull request changes against
its merge base, one ``<status>\\t<path>`` line each as ``git diff
--name-status`` prints them, ``<status>\\t<old>\\t<new>`` for a file it
moved, on standard input, ``BASE_SHA`` naming the merge base, ``HEAD_SHA``
the head of the pull request and ``LABELS``
set to ``no-doctest`` when the pull request carries that label. A name is
public when no part of its dotted path starts with ``_``.
A new public function or class needs ``>>>`` in its docstring; so does a new
public method of a class that was already there, whereas the methods of a new
class are shown by its own doctest. A law decorated ``@axiom`` is checked by
the property matrix and needs none. ``--report PATH...`` prints the share of
public names with a doctest, module by module.
"""

import ast
import os
import subprocess
import sys

LABEL = "no-doctest"
SKIP = {"discopy/version.py"}


def is_axiom(node):
    return any(getattr(d, "id", getattr(d, "attr", None)) == "axiom"
               or getattr(getattr(d, "func", None), "id", None) == "axiom"
               for d in node.decorator_list)


def names(source):
    """Each public function, class or method of a module, by qualified
    name, with whether its docstring has a doctest and whether it is a
    class."""
    found = {}

    def visit(node, prefix):
        for child in ast.iter_child_nodes(node):
            if not isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef,
                                      ast.ClassDef)):
                visit(child, prefix)
                continue
            if child.name.startswith("_") or is_axiom(child):
                continue
            name = prefix + child.name
            doc = ast.get_docstring(child) or ""
            shown = ">>>" in doc or found.get(name, (False, False))[0]
            found[name] = (shown, isinstance(child, ast.ClassDef))
            if isinstance(child, ast.ClassDef):
                visit(child, name + ".")

    visit(ast.parse(source), "")
    return found


def undocumented(head, base):
    """The public names of ``head`` not in ``base`` with no doctest, but the
    methods of a class that is new itself."""
    new_classes = {n for n, (_, is_class) in head.items()
                   if is_class and n not in base}
    return [name for name, (doctest, _) in head.items()
            if name not in base and not doctest
            and name.rpartition(".")[0] not in new_classes]


def show(ref, path):
    result = subprocess.run(["git", "show", f"{ref}:{path}"],
                            capture_output=True, text=True, check=False)
    return result.stdout if result.returncode == 0 else ""


def problems(changes, labels, read_head, read_base):
    if LABEL in labels:
        return []
    found = []
    for status, old, path in changes:
        status = status[0]
        if (status not in "AMR" or not path.startswith("discopy/")
                or not path.endswith(".py") or path in SKIP):
            continue
        base = names(read_base(old)) if status in "MR" else {}
        for name in undocumented(names(read_head(path)), base):
            found.append(f"{path}: {name} has no doctest: show it with a "
                         f"`>>>` example, or label the pull request {LABEL}")
    return found


def report(paths):
    for path in paths:
        with open(path, encoding="utf-8") as file:
            found = names(file.read())
        shown = sum(doctest for doctest, _ in found.values())
        if found:
            print(f"{shown / len(found):4.0%} {shown:4}/{len(found):<4}",
                  path)


def main():
    if sys.argv[1:2] == ["--report"]:
        report(sys.argv[2:])
        return 0
    changes = [line.rstrip("\n").split("\t") for line in sys.stdin
               if line.strip()]
    labels = set(filter(None, os.environ.get("LABELS", "").split(",")))
    base, head = os.environ["BASE_SHA"], os.environ["HEAD_SHA"]
    found = problems([(s, p[0], p[-1]) for s, *p in changes], labels,
                     lambda path: show(head, path),
                     lambda path: show(base, path))
    for problem in found:
        print(f"::error::{problem}")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
