"""
The categories of :mod:`~discopy.abc` compiled to definitions of `Lean
<https://lean-lang.org>`_, read off the classes themselves.

Each :class:`~discopy.testable.Declaration` of a class is evaluated on
:class:`Term`, symbols that record what is done to them, instead of the
morphisms of a category. A :class:`~discopy.testable.Rule` gives an operation
of the structure with its typing law, e.g. ``then`` gives ``comp`` and
``comp_typed``, ``dom (comp f g) = A ∧ cod (comp f g) = C`` for ``f : A → B``
and ``g : B → C``, and an :class:`~discopy.testable.Axiom` gives a law, a
proposition about these operations. A class compiles to a ``structure`` of
these operations and of its abstract methods, extending those of its bases,
with one ``def`` per law, a ``Laws`` predicate of all the laws it inherits
and a ``Functor`` structure of the maps that preserve its operations.
Morphisms are untyped, as in the Python: one type ``Hom`` with ``dom`` and
``cod`` into ``Ob``, or into the objects a class specialises its bases to,
e.g. ``Nat`` for :class:`~discopy.abc.PRO`, see :func:`ob_type`, every law
assuming its morphisms have the boundary their annotation states, so that the
laws of a strict structure are plain equalities.

A category declares which of the laws it inherits are broken, see
:meth:`~discopy.testable.Declaration.failing`: its :func:`theory` is the
conjunction of the others, the structure its diagrams are meant to be the
free one of. The Lean package ``discolean/`` proves it of the diagrams of
:mod:`~discopy.monoidal` and checks every definition compiled here, see
:func:`generate`.

Summary
-------

.. autosummary::
    :template: class.rst
    :nosignatures:
    :toctree:

    Term
    Unsupported
    Ty
    Lean
    Scope

.. admonition:: Functions

    .. autosummary::
        :template: function.rst
        :nosignatures:
        :toctree:

        declaration
        structure
        theory
        generate
        to_lean
"""

from __future__ import annotations

import inspect
import re
import sys
from collections.abc import Callable, Hashable, Mapping
from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import cache
from typing import Any, Self, TypeVar, get_args, get_origin

from discopy import abc, cat, monoidal, rewrite, rig
from discopy.utils import assert_isparallel, factory_name
from discopy.testable import (
    Atom, Axiom, Dagger, Declaration, Equation, Hom, Inequation, Obj, Rule,
    TestableGeneric, Var,
    position, substitute)

LEAN_NAMES = {"then": "comp", "__add__": "add", "__neg__": "neg"}
""" The Lean names of methods whose own name is a keyword there. """

SORTS = {Obj: "Ob", Atom: "Ob"}
""" The Lean type of a variable, from the sort its bound states. """


CLASS: ContextVar[type | None] = ContextVar("CLASS", default=None)
""" The class whose declaration is being evaluated, see :func:`apply`. """


class Unsupported(Exception):
    """ A declaration the compiler does not translate, with the reason. """


@dataclass(frozen=True)
class Term:
    """
    A symbol that records what is done to it: a method called on a term, or
    on the category, is a term with that method as symbol, the term and the
    arguments as arguments, and the sort of the result.

    Parameters:
        symbol : The variable, or the name of the method.
        args : The arguments of the method, terms or numbers.
        sort : ``"Ob"`` for an object, ``"Hom"`` for a morphism.
        applied : Whether the symbol is a method rather than a variable.

    >>> f, g = Term("f"), Term("g")
    >>> print((f >> g).dom)
    dom (comp f g)
    """
    symbol: str
    args: tuple = ()
    sort: str = "Hom"
    applied: bool = False

    def __str__(self):
        args = (f"({arg})" if isinstance(arg, Term) and arg.args else str(arg)
                for arg in self.args)
        return " ".join((self.name, *args))

    @property
    def name(self) -> str:
        """ The Lean name of the symbol: ``Ob`` after one returning objects
        from objects, as ``tensorOb`` is the tensor of objects. """
        name = LEAN_NAMES.get(self.symbol, self.symbol)
        is_object_operation = self.applied and self.sort == "Ob" and all(
            isinstance(arg, Term) and arg.sort == "Ob" for arg in self.args)
        return f"{name}Ob" if is_object_operation else name

    @property
    def signature(self) -> str:
        """ The Lean type of the head, e.g. ``Hom → Hom → Hom``. """
        return " → ".join([
            arg.sort if isinstance(arg, Term) else "Nat"
            for arg in self.args] + [self.sort])

    def operations(self) -> dict[str, str]:
        """ The signature of each operation the term applies. """
        result = {self.name: self.signature} if self.applied else {}
        for arg in self.args:
            if isinstance(arg, Term):
                result.update(arg.operations())
        return result

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        if name in ("dom", "cod", "l", "r", "head", "tail"):
            return Term(name, (self, ), "Ob" if name in ("dom", "cod")
                        else self.sort, True)
        if name in ("has_dagger", "is_unitary"):
            return Term(name, (self, ), "Bool", True)
        return lambda *args, **kwargs: apply(name, (self, *args), kwargs,
                                             self.sort)

    def __matmul__(self, other):
        """
        The tensor, whiskering an object beside a morphism into its identity
        as ``@`` does on a
        :class:`~discopy.abc.MonoidalCategory`.
        """
        left, right = (
            apply("id", (term, ), {}, "Hom") if term.sort == "Ob"
            and {self.sort, other.sort} == {"Ob", "Hom"} else term
            for term in (self, other))
        return left.tensor(right)

    def __rshift__(self, other):
        return self.then(other)

    def __add__(self, other):
        return apply("__add__", (self, other), {}, self.sort)

    def __neg__(self):
        return apply("__neg__", (self, ), {}, self.sort)

    def __lshift__(self, other):
        return other.then(self)

    def __len__(self):
        raise Unsupported("it takes the length of a symbol")

    def __getitem__(self, key):
        raise Unsupported("it slices a symbol")


def apply(name, args, kwargs, sort) -> Term:
    """
    The term of a method applied. A call with keywords is an operation of its
    own, named after the method and its keywords in the order given, their
    values its last arguments: ``f.feedback(mem=m)`` is ``feedbackMem f m``.

    >>> f, x, m = Term("f"), Term("x", sort="Ob"), Term("m", sort="Ob")
    >>> term = f.feedback(dom=x, mem=m)
    >>> print(term, ":", term.signature)
    feedbackDomMem f x m : Hom → Ob → Ob → Hom
    """
    args = (*args, *defaults(name, args, kwargs))
    for key, value in kwargs.items():
        if not isinstance(value, Term):
            raise Unsupported(f"it calls {name} with {key}={value!r}")
    name += "".join(key.title().replace("_", "") for key in kwargs)
    return Term(name, (*args, *kwargs.values()), sort, True)


def defaults(name, args, kwargs) -> tuple:
    """
    The default numbers of a call with no keywords to a method of the class
    being evaluated, see :data:`CLASS`, after its positional arguments, so
    that ``f.delay()`` is ``f.delay(1)``. It stops at the first default
    that is not a number, e.g. ``left=False`` of a trace.
    """
    function = getattr(CLASS.get(), name, None)
    if kwargs or function is None:
        return ()
    parameters = list(inspect.signature(function).parameters.values())
    result = []
    for parameter in parameters[len(args):]:
        default = parameter.default
        if parameter.kind != parameter.POSITIONAL_OR_KEYWORD\
                or not isinstance(default, int) or isinstance(default, bool):
            break
        result.append(default)
    return tuple(result)


class Symbolic:
    """
    The category or the objects of an abstract class as symbols: calling
    one of its class methods is a term of the sort its annotation returns,
    and calling the objects themselves is the unit.
    """
    def __init__(self, cls: type):
        self.cls = cls

    def __call__(self, *args):
        return apply("unit", args, {}, "Ob")

    def Equation(self, *terms):
        """
        The equation of the terms, unchecked.

        Example
        -------
        >>> from discopy.abc import Category
        >>> assert Symbolic(Category).Equation(1, 2) == Equation(1, 2)
        """
        return Equation(*terms)

    def tuple_equation(self, *terms):
        """
        The equation of tuples of terms, unchecked, Lean comparing tuples
        component by component.

        Example
        -------
        >>> from discopy.abc import Category
        >>> assert Symbolic(Category).tuple_equation((1, 2), (1, 2))\\
        ...     == Equation((1, 2), (1, 2))
        """
        return Equation(*terms)

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        if not hasattr(self.cls, name):
            raise Unsupported(f"{name} is not declared")
        value = getattr(self.cls, name)
        returns = value.annotations()["return"] if isinstance(value, Rule)\
            else inspect.signature(value).return_annotation
        sort = "Hom" if get_origin(returns) is Hom else {
            "C0": "Ob", "C1": "Hom", "Self": "Hom"}.get(
                getattr(returns, "__name__", returns))
        if sort is None:
            raise Unsupported(f"{name} returns {returns}")
        return lambda *args, **kwargs: apply(name, args, kwargs, sort)


def render(value) -> str:
    """ The Lean expression of a term, a number or a tuple of them. """
    if isinstance(value, tuple):
        return f"({', '.join(map(render, value))})"
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, (Term, int)):
        return str(value)
    raise Unsupported(f"it evaluates to {value!r}")


@dataclass
class Compiled:
    """
    A declaration evaluated on symbols, see :func:`declaration`.

    Parameters:
        binders : The Lean binders of its variables, e.g. ``(A B : Ob)``.
        premises : The boundary of each morphism it quantifies over.
        conclusion : The typing law of a rule, the equation of an axiom.
        output : What it evaluates to on the symbols.
        boundaries : The objects its premises and conclusion mention.
    """
    binders: str
    premises: list[str]
    conclusion: str
    output: object
    boundaries: tuple = ()

    def statement(self, prefix: str = "", names=()) -> str:
        """
        The Lean proposition of the declaration, its operations prefixed,
        e.g. by ``cat.`` outside the structure that has them as fields.
        """
        statement = " → ".join(self.premises + [self.conclusion])
        if self.binders:
            statement = f"∀ {self.binders}, {statement}"
        if not prefix:
            return statement
        names = set(names) | set(self.operations())
        words = statement.replace("(", "( ").replace(")", " )")\
            .replace(",", " ,").split(" ")
        return " ".join(prefix + word if word in names else word
                        for word in words)\
            .replace("( ", "(").replace(" )", ")").replace(" ,", ",")

    def operations(self) -> dict[str, str]:
        """ The signature of each operation the declaration applies. """
        result = {}
        terms = self.output.terms if isinstance(self.output, Inequation)\
            else (self.output, )
        for term in (*terms, *self.boundaries):
            for item in term if isinstance(term, tuple) else (term, ):
                if isinstance(item, Term):
                    result.update(item.operations())
        return result


def variables(cls: type, decl: Declaration) -> tuple[dict, list]:
    """
    The scope a declaration of an abstract class is evaluated in, the
    category and its objects as :class:`Symbolic`, and its binders: each
    type parameter of sort ``Obj`` or ``Atom`` an object.
    """
    category = Symbolic(cls)
    scope: dict = {Self: category}
    for klass in cls.__mro__:
        for parameter in getattr(klass, "__type_params__", ()):
            index = position(parameter, cls)
            if index is not None:
                scope[parameter] = Symbolic(cls) if index else category
    binders = []
    for parameter in inspect.unwrap(decl.function).__type_params__:
        sort = SORTS.get(get_origin(parameter.__bound__))
        if sort is None:
            raise Unsupported(f"{parameter} is not an object")
        scope[parameter] = Term(parameter.__name__, (), "Ob")
        binders.append((parameter.__name__, sort))
    return scope, binders


def conclusion(decl: Declaration, output, scope: dict) -> tuple[str, list]:
    """
    The Lean conclusion of a declaration evaluated to an output, and the
    objects it mentions: the boundary of the term a rule concludes, the
    terms of an axiom equal two by two.
    """
    if isinstance(decl, Rule):
        _, dom, cod = get_args(substitute(decl.annotations()["return"], scope))
        term = render(output)
        return (f"dom ({term}) = {render(dom)} ∧ cod ({term}) = "
                f"{render(cod)}", [dom, cod])
    if not isinstance(output, Equation):
        raise Unsupported(f"it evaluates to {output!r}")
    terms = [render(term) for term in output.terms]
    return " ∧ ".join(
        f"{left} = {right}" for left, right in zip(terms, terms[1:])), []


def declaration(cls: type, decl: Declaration) -> Compiled:
    """
    A declaration of an abstract class evaluated on symbols, see
    :func:`variables`: a premise ``Hom[C1, A, B]`` is a morphism with its
    boundary as premises and ``Var[C0, x]`` the object ``x``.

    >>> from discopy.abc import Category
    >>> compiled = declaration(Category, Category.associativity)
    >>> print(compiled.output)
    Equation(comp (comp f g) h, comp f (comp g h))
    """
    token = CLASS.set(cls)
    try:
        return evaluate(cls, decl.bind(cls))
    finally:
        CLASS.reset(token)


def evaluate(cls: type, decl: Declaration) -> Compiled:
    """ The body of :func:`declaration`, with :data:`CLASS` set. """
    scope, binders = variables(cls, decl)
    arguments, premises, boundaries = {}, [], []
    for parameter in decl.parameters:
        kind = substitute(decl.annotations()[parameter.name], scope)
        if get_origin(kind) is Var:
            arguments[parameter.name] = get_args(kind)[1]
        elif get_origin(kind) in (Hom, Dagger):
            _, dom, cod = get_args(kind)
            arguments[parameter.name] = Term(parameter.name)
            binders.append((parameter.name, "Hom"))
            boundaries += [dom, cod]
            premises += [f"dom {parameter.name} = {render(dom)}",
                         f"cod {parameter.name} = {render(cod)}"]
            if get_origin(kind) is Dagger:
                boundaries.append(Term(parameter.name).has_dagger)
                premises.append(f"has_dagger {parameter.name} = true")
        else:
            raise Unsupported(f"it quantifies over {kind}")
    output = decl.function(scope[Self], **arguments)
    if output is NotImplemented:
        return Compiled("", [], "", output)
    statement, objects = conclusion(decl, output, scope)
    return Compiled(group(binders), premises, statement, output,
                    tuple(boundaries + objects))


def group(binders: list[tuple[str, str]]) -> str:
    """ Lean binders, one per sort, e.g. ``(A B : Ob) (f : Hom)``. """
    groups: dict[str, list[str]] = {}
    for name, sort in binders:
        groups.setdefault(sort, []).append(name)
    return " ".join(
        f"({' '.join(names)} : {sort})" for sort, names in groups.items())


def declarations(cls: type) -> dict[str, tuple[Declaration, Compiled]]:
    """
    The rules then the axioms a class states itself, evaluated on symbols,
    leaving out the axioms it declares inapplicable.
    """
    result = {}
    for kind in (Rule, Axiom):
        for name, value in vars(cls).items():
            if isinstance(value, kind):
                compiled = declaration(cls, value)
                if compiled.output is not NotImplemented:
                    result[value.name if kind is Rule else name] = (
                        value, compiled)
    return result


RIGS = (rig.CMonCategory, rig.CMonMonoidalCategory, rig.Rig, rig.Ring)
""" The classes of :mod:`~discopy.rig` that state laws, of sums and of rigs,
compiled after those of :mod:`~discopy.abc`: the others are rigs. """


def compiles(cls) -> bool:
    """
    Whether :func:`generate` compiles a class: an abstract category of
    :mod:`~discopy.abc` or one of the :data:`RIGS`.

    >>> assert compiles(abc.Category) and compiles(rig.Rig)
    >>> assert not compiles(rig.Natural) and not compiles(abc.Nat)
    """
    return cls in RIGS or isinstance(cls, type)\
        and issubclass(cls, abc.Category) and cls.__module__ == abc.__name__\
        and inspect.isabstract(cls)


def bases(cls: type) -> list[type]:
    """ The classes a class extends that :func:`generate` compiles. """
    return [base for base in cls.__bases__ if compiles(base)]


OBJECTS = {abc.Nat: "Nat", type(None): "Unit"}
""" The Lean type of the objects a class specialises its bases to. """


def ob_type(cls: type) -> str:
    """
    The Lean type of the objects of an abstract class: ``Ob``, unless it or
    one of its bases specialises them, e.g. :class:`~discopy.abc.PRO` to
    ``Nat`` and :class:`~discopy.abc.Monoid` to the single object ``Unit``.

    >>> print(ob_type(abc.PROB), ob_type(abc.Group), ob_type(abc.Category))
    Nat Unit Ob
    """
    found = set()
    for base in getattr(cls, "__orig_bases__", ()):
        origin, args = get_origin(base) or base, get_args(base)
        if origin not in bases(cls):
            continue
        if len(origin.__type_params__) < 2 or isinstance(args[0], TypeVar):
            found.add(ob_type(origin))
        elif args[0] in OBJECTS:
            found.add(OBJECTS[args[0]])
        else:
            raise Unsupported(f"its objects are {args[0]}")
    if len(found) > 1:
        raise Unsupported(f"its objects are {' and '.join(sorted(found))}")
    return found.pop() if found else "Ob"


def type_arguments(cls: type, prime: str = "") -> str:
    """ The Lean arguments of a structure, e.g. ``Ob Hom`` or ``Hom``. """
    return f"Hom{prime}" if ob_type(cls) != "Ob" else f"Ob{prime} Hom{prime}"


SIGNATURE_SORTS = {"C0": "Ob", "C1": "Hom", "int": "Nat", "bool": "Bool"}
""" The Lean type of an annotation of the methods of :mod:`~discopy.abc`. """


def method(cls: type, name: str) -> tuple[str, str]:
    """
    The Lean name and signature of a method of a class read off its
    annotations, a morphism ``self`` first unless it is a class method, e.g.
    a property, and variadic arguments as one more.

    >>> method(abc.ColouredMonoid, "tensor")
    ('tensor', 'Hom → Hom → Hom')
    """
    value = vars(cls)[name]
    is_classmethod = isinstance(value, classmethod)
    signature = inspect.signature(
        value.fget if isinstance(value, property) else getattr(cls, name))
    parameters = list(signature.parameters.values())[
        0 if is_classmethod else 1:]
    sorts = [] if is_classmethod else ["Hom"]
    for annotation in [parameter.annotation for parameter in parameters if
                       parameter.kind != parameter.VAR_KEYWORD]\
            + [signature.return_annotation]:
        sort = SIGNATURE_SORTS.get(
            getattr(annotation, "__name__", annotation))
        if sort is None:
            raise Unsupported(f"{name} takes or returns {annotation}")
        sorts.append(sort)
    if any(parameter.kind in (parameter.KEYWORD_ONLY, parameter.VAR_KEYWORD)
           for parameter in parameters):
        raise Unsupported(f"{name} takes keywords")
    name = LEAN_NAMES.get(name, name)
    is_object_operation = set(sorts) == {"Ob"} and len(sorts) > 1
    return f"{name}Ob" if is_object_operation else name, " → ".join(sorts)


def takes_keywords(function) -> bool:
    """
    Whether a method takes keyword-only arguments, so that each of its calls
    with keywords is an operation of its own, see :func:`apply`, and the
    method itself is not one.
    """
    parameters = inspect.signature(function).parameters.values()
    return any(parameter.kind == parameter.KEYWORD_ONLY
               for parameter in parameters)


def operations(cls: type) -> dict[str, str]:
    """
    The signature of each operation of a class and of its bases: those its
    rules and axioms apply, then its abstract methods.
    """
    result = {"dom": "Hom → Ob", "cod": "Hom → Ob"}
    for base in bases(cls):
        result.update(operations(base))
    found = [item for _, compiled in declarations(cls).values()
             for item in compiled.operations().items()]
    found += [method(cls, name) for name, value in vars(cls).items()
              if not isinstance(value, Rule)
              and getattr(getattr(value, "__func__", value),
                          "__isabstractmethod__", False)
              and not takes_keywords(
                  getattr(value, "fget", None) or getattr(cls, name))]
    for name, signature in found:
        if result.setdefault(name, signature) != signature:
            raise Unsupported(f"{name} is {result[name]} and {signature}")
    return result


def summary(obj) -> str:
    """
    The first sentence of a docstring, on one line, its reStructuredText
    read as Markdown.

    >>> print(summary(abc.SpacialCategory))
    A spacial category is a `MonoidalCategory` where scalars slide: a \
scalar `s : I -> I` on the left of any morphism is the same scalar on its \
right, see `Selinger10`.
    """
    doc = " ".join((inspect.getdoc(obj) or "").split())
    doc = re.sub(r"`([^`<]*) <([^>]*)>`_", r"[\1](\2)", doc)
    doc = re.sub(r"(:[a-z:]+:)?``?([^`]*)``?", r"`\2`", doc)
    doc = doc.replace("`~", "`").replace("`t:`", "`")
    sentence = re.split(r"(?<=[a-z`)])\.\s+(?=[A-Z])", doc)[0]
    return sentence.rstrip(".") + "."


def typing_law(name: str, operations: Mapping[str, str]) -> str:
    """
    The Lean field of the typing law of a rule, its Lean name with the
    suffix ``_typed`` when the rule is declared on an operation of the
    same name, e.g. ``then`` on ``comp``.

    >>> typing_law("then", {"comp": "Hom → Hom → Hom"})
    'comp_typed'
    >>> typing_law("atomic_braid", {"braid": "Ob → Ob → Hom"})
    'atomic_braid'
    """
    name = LEAN_NAMES.get(name, name)
    return f"{name}_typed" if name in operations else name


def structure(cls: type) -> str:
    """
    The Lean definitions of an abstract class: a ``structure`` of the
    operations its rules and axioms apply, extending those of its bases,
    with the typing law of each rule, then a ``def`` for each law and the
    ``Laws`` of the structure, extending those of its bases.

    Parameters:
        cls : An abstract class, e.g. :class:`~discopy.abc.Category`.

    >>> print(structure(abc.Category).splitlines()[7])
      dagger : Hom → Hom
    """
    name, parents = cls.__name__, bases(cls)
    inherited: dict[str, str] = {}
    for base in parents:
        inherited.update(operations(base))
    own = {operation: signature
           for operation, signature in operations(cls).items()
           if operation not in inherited}
    declared = declarations(cls)
    extends = ", ".join(f"{base.__name__} "
                        + (type_arguments(base) if ob_type(base) != "Ob"
                           else "Ob Hom") for base in parents)
    lines = [f"/-- `{cls.__module__}.{name}`: {summary(cls)} -/",
             f"structure {name} "
             + ("(Ob : Type u) " if ob_type(cls) == "Ob" else "")
             + "(Hom : Type v)"
             + (f" extends {extends}" if extends else "") + " where"]
    lines += [f"  {operation} : {signature}"
              for operation, signature in own.items()]
    for law_name, (decl, compiled) in declared.items():
        if isinstance(decl, Rule):
            field = typing_law(law_name, operations(cls))
            lines += [f"  /-- `{field}`: {summary(decl)} -/",
                      f"  {field} : {compiled.statement()}"]
    lines.append("")
    axioms = [(law_name, decl, compiled)
              for law_name, (decl, compiled) in declared.items()
              if isinstance(decl, Axiom)]
    for law_name, decl, compiled in axioms:
        lines += [f"/-- {summary(decl)} -/",
                  f"def {name}.{law_name} (cat : {name} {type_arguments(cls)})"
                  " : Prop :=",
                  f"  {compiled.statement('cat.', operations(cls))}", ""]
    lines.append(f"/-- The laws of `{name}`. -/")
    lines.append(
        f"structure {name}.Laws (cat : {name} {type_arguments(cls)}) : Prop"
        + "".join(
            (" extends " if i == 0 else ", ")
            + f"to{base.__name__} : {base.__name__}.Laws cat.to{base.__name__}"
            for i, base in enumerate(parents))
        + (" where" if axioms else ""))
    lines += [f"  {law_name} : cat.{law_name}"
              for law_name, _, _ in axioms]
    text = "\n".join(lines) + "\n\n" + functor(cls, own, declared)
    return text if ob_type(cls) == "Ob"\
        else re.sub(r"\bOb\b'?", ob_type(cls), text)


def wrap(expression: str) -> str:
    """ An expression in parentheses when it is an application. """
    return f"({expression})" if " " in expression else expression


def image(value) -> str:
    """
    The Lean expression of a term sent by a functor ``F``, with ``ob`` and
    ``map`` its action on objects and morphisms: a variable is sent by ``F``
    and an operation is that of the codomain ``cat'``.

    >>> f, g = Term("f"), Term("g")
    >>> print(image(f >> g))
    cat'.comp (map f) (map g)
    """
    if not isinstance(value, Term):
        return render(value)
    if not value.applied:
        return f"{'ob' if value.sort == 'Ob' else 'map'} {value.symbol}"
    return " ".join([f"cat'.{value.name}", *map(wrap, map(image, value.args))])


def preservation(name: str, signature: str) -> Compiled:
    """
    That a functor preserves an operation no rule concludes, on any
    arguments, e.g. ``ob (cat.tensorOb X Y) = cat'.tensorOb (ob X) (ob Y)``.
    """
    *sorts, sort = signature.split(" → ")
    names = {"Ob": iter("XYZW"), "Hom": iter("fghk"), "Nat": iter("nm"),
             "Bool": iter("bc")}
    args = [(next(names[s]), s) for s in sorts]
    sent = {"Ob": "ob {}", "Hom": "map {}", "Nat": "{}", "Bool": "{}"}
    source = " ".join([f"cat.{name}", *(arg for arg, _ in args)])
    target = " ".join([f"cat'.{name}", *(
        wrap(sent[s].format(arg)) for arg, s in args)])
    return Compiled(group(args),
                    [], f"{sent[sort].format(wrap(source))} = {target}", None)


DAGGER_PRESERVATION = {
    "has_dagger": "∀ (f : Hom), cat.has_dagger f = true → "
                  "cat'.has_dagger (map f) = true",
    "dagger": "∀ (f : Hom), cat.has_dagger f = true → "
              "map (cat.dagger f) = cat'.dagger (map f)"}
""" What a functor preserves of the designated dagger: it sends a morphism
with a dagger to one, and its dagger to the dagger of its image, on the
morphisms with a dagger only. """


def functor(cls: type, own: dict[str, str], declared: dict) -> str:
    """
    The Lean structure of a functor between two structures of an abstract
    class, extending those of its bases: its action ``ob`` on objects and
    ``map`` on morphisms preserve each operation of the class, under the
    premises of the rule that concludes it, if any, e.g. ``comp`` on
    composable morphisms only, as ``then`` concludes it. A rule that fixes a
    number, e.g. ``delaying`` the one time step of ``delay f 1``, does not:
    the operation is preserved on every number.
    """
    name, parents = cls.__name__, bases(cls)
    fields = {}
    for decl, compiled in declared.values():
        if isinstance(decl, Rule) and compiled.output.name in own and all(
                isinstance(arg, Term) for arg in compiled.output.args):
            sort = "ob" if compiled.output.sort == "Ob" else "map"
            source = Compiled(
                compiled.binders, compiled.premises,
                f"{sort} ({compiled.output})", None).statement(
                "cat.", operations(cls))
            fields[f"{sort}_{compiled.output.name}"] =\
                f"{source} = {image(compiled.output)}"
    for operation, signature in own.items():
        sort = "ob" if signature.endswith("Ob") else "map"
        if operation in DAGGER_PRESERVATION:
            fields[f"map_{operation}"] = DAGGER_PRESERVATION[operation]
        elif f"{sort}_{operation}" not in fields:
            fields[f"{sort}_{operation}"] = preservation(
                operation, signature).statement()
    extends = ", ".join(f"to{base.__name__} : {base.__name__}.Functor "
                        f"cat.to{base.__name__} "
                        f"cat'.to{base.__name__}" for base in parents)
    lines = [f"/-- A functor of `{name}`: it preserves each of its"
             " operations. -/",
             f"structure {name}.Functor (cat : {name} {type_arguments(cls)})"
             f" (cat' : {name} {type_arguments(cls, chr(39))})"
             + (f" extends {extends}" if extends else "") + " where"]
    if not parents:
        lines += ["  ob : Ob → Ob'", "  map : Hom → Hom'"]
    lines += [f"  {field} : {statement}"
              for field, statement in fields.items()]
    return "\n".join(lines) + "\n"


def theory(category: type, cls: type) -> str:
    """
    The Lean proposition that a structure of an abstract class has the laws
    a category below it does not declare broken or inapplicable: the
    structure its diagrams are meant to be the free one of.

    Parameters:
        category : A concrete category, e.g.
            :class:`~discopy.monoidal.Diagram`.
        cls : The abstract class whose operations it is stated with.

    >>> from discopy.monoidal import Diagram
    >>> print(theory(Diagram, abc.MonoidalCategory).splitlines()[-1])
    ... # doctest: +NORMALIZE_WHITESPACE
      cat.unitality ∧ cat.associativity ∧ cat.dagger_subcategory ∧
      cat.dagger_involution ∧ cat.dagger_contravariance ∧
      cat.left_whiskering ∧ cat.right_whiskering ∧
      cat.whisker_associativity ∧ cat.whisker_composition ∧
      cat.right_whisker_composition ∧ cat.whisker_unitality ∧
      cat.whisker_unit ∧ cat.tensor_unitality ∧ cat.tensor_associativity ∧
      cat.tensor_unit ∧ cat.object_composition ∧ cat.left_whisker_is_tensor ∧
      cat.right_whisker_is_tensor ∧ cat.tensor_whiskering ∧ cat.dagger_unit
    """
    laws = [
        name for klass in reversed(cls.__mro__)
        if compiles(klass)
        for name, (decl, _) in declarations(klass).items()
        if isinstance(decl, Axiom) and not getattr(category, name).broken
        and getattr(category, name).applicable]
    module = category.__module__.removeprefix("discopy.")
    return "\n".join([
        f"/-- The laws of `{cls.__name__}` that `{module}."
        f"{category.__name__}` does not declare broken. -/",
        f"def {module} (cat : {cls.__name__} {type_arguments(cls)}) : Prop :=",
        "  " + " ∧ ".join(f"cat.{name}" for name in laws)])


THEORIES = ((monoidal.Diagram, abc.MonoidalCategory), )
""" The theories :func:`generate` states: of each category, with a class. """


def generate() -> str:
    """
    The Lean file of every class of :mod:`~discopy.abc` the compiler
    translates, in order, then of the :data:`RIGS` and the
    :data:`THEORIES`, listing the classes it does not translate with the
    reason, a class whose base it does not translate included. Run
    ``python -m discopy.lean`` to print it, as
    ``discolean/DisCoLean/ABC.lean`` is.
    """
    compiled, skipped, parts = set(), [], []
    for cls in [*vars(abc).values(), *RIGS]:
        if not compiles(cls):
            continue
        missing = [base.__name__ for base in bases(cls)
                   if base not in compiled]
        try:
            if missing:
                raise Unsupported(f"it extends {', '.join(missing)}")
            parts.append(structure(cls))
            compiled.add(cls)
        except Unsupported as reason:
            skipped.append(f"- `{cls.__name__}`: {reason}")
    for category, cls in THEORIES:
        parts.append(theory(category, cls) + "\n")
    return "\n".join([
        "/-!",
        f"# The categories of `{abc.__name__}`",
        "",
        "Generated by `python -m discopy.lean` from the classes of",
        f"`{abc.__name__}` and the rigs of `{rig.__name__}`: do not edit."
        " Each structure",
        "has the operations of its",
        "rules, axioms and abstract methods, untyped as in the Python, each"
        " rule its",
        "typing law and each axiom a `def`, all of them in its `Laws`. The"
        " classes it",
        "does not compile yet:",
        "", *skipped, "-/", "",
        "namespace DisCoLean.ABC", "",
        "universe u v u' v'", "",
        "variable {Ob : Type u} {Hom : Type v} {Ob' : Type u'}"
        " {Hom' : Type v'}", "",
        *parts, "end DisCoLean.ABC", ""])


KEYWORDS = {
    "Type", "Prop", "fun", "let", "have", "show", "from", "at",
    "by", "do", "then", "else", "if", "match", "with", "end", "where", "in",
    "def", "example", "theorem", "variable", "open", "import", "namespace",
    "_", "Sort", "axiom", "abbrev", "opaque", "structure", "class", "extends",
    "instance", "inductive", "coinductive", "deriving", "mutual", "section",
    "universe", "universes", "export", "prelude", "module", "public",
    "private", "initialize", "builtin_initialize", "set_option", "finally",
    "protected", "noncomputable", "partial", "unsafe", "local", "scoped",
    "syntax", "macro", "macro_rules", "elab", "elab_rules", "notation",
    "infix", "infixl", "infixr", "prefix", "postfix", "attribute",
    "as", "hiding", "renaming", "using", "forall", "exists", "for", "return",
    "unless", "while", "repeat", "break", "continue", "try", "catch",
    "sorry", "admit", "nomatch", "calc", "suffices", "include", "omit",
    "termination_by", "decreasing_by", "let_mut", "mut"}
""" The words of Lean, which :func:`identifier` puts in guillemets. """

STRUCTURE: ContextVar[str] = ContextVar("STRUCTURE", default="cat")
""" The identifier of the structure the terms being built are in. """


def identifier(name: str) -> str:
    """
    A Lean identifier for a name, in guillemets unless it is one already.

    >>> print(identifier("f"), identifier("f g"), identifier("then"))
    f «f g» «then»
    """
    if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*'*", name)\
            and name not in KEYWORDS:
        return name
    return f"«{name}»"


@dataclass(frozen=True)
class Ty:
    """
    An object of the category of Lean terms :class:`Lean`: the expressions
    of the objects it is the tensor of, in the structure
    :data:`STRUCTURE`, ``cat`` unless set.

    Parameters:
        inside : The expressions of its objects.

    >>> x, y = Ty("x"), Ty("y")
    >>> print(x @ y @ Ty(), "|", Ty())
    cat.tensorOb x y | cat.unitOb
    """
    inside: tuple[str, ...]

    def __init__(self, *inside: str):
        object.__setattr__(self, "inside", inside)

    def __getitem__(self, key):
        return Ty(*self.inside[key])\
            if isinstance(key, slice) else Ty(self.inside[key])

    def tensor(self, *others: Ty) -> Ty:
        """ The tensor of objects, the concatenation of their lists. """
        return Ty(*self.inside, *(x for other in others for x in other.inside))

    def __matmul__(self, other):
        return other.whisker(left=self) if isinstance(other, Lean)\
            else self.tensor(other)

    def __str__(self):
        cat = STRUCTURE.get()
        if not self.inside:
            return f"{cat}.unitOb"
        *init, last = self.inside
        for expression in reversed(init):
            last = f"{cat}.tensorOb {wrap(expression)} {wrap(last)}"
        return last


@dataclass(frozen=True)
class Lean[category](abc.MonoidalCategory[Any, "Lean"], TestableGeneric):
    """
    A morphism of the category of Lean terms: the expression of a term in
    the structure :data:`STRUCTURE`, with its domain and codomain. It is the
    codomain of :meth:`Scope.compiler`, which :func:`to_lean` applies:
    composition is ``cat.comp``, the tensor ``cat.tensor``, whiskering
    ``cat.whiskerLeft`` and ``cat.whiskerRight``, the dagger ``cat.dagger``,
    and an identity is left out of a composition and of a tensor, the unit
    out of a whiskering.

    Parameters:
        expression : The Lean expression.
        dom : Its domain.
        cod : Its codomain.
        is_identity : Whether it is an identity, left out when composed.

    >>> x, y = Ty("x"), Ty("y")
    >>> C = Lean[monoidal.Diagram]
    >>> f, g = C("f", x, y), C("g", y, x)
    >>> print(C.id(x) >> f >> g, "|", x @ f @ y, "|", (f @ g).dagger())
    cat.comp f g | cat.whiskerRight (cat.whiskerLeft f x) y \
| cat.dagger (cat.tensor f g)
    """
    has_dagger = True
    expression: str
    dom: Ty
    cod: Ty
    is_identity: bool = False

    ob = Ty

    @classmethod
    def checked_params(cls) -> tuple:
        """ None, Lean checks the generated files in their own scopes. """
        return ()

    def __str__(self):
        return self.expression

    def apply(self, name: str, *args, dom: Ty, cod: Ty) -> Lean:
        """
        The term of an operation of the structure on this one and arguments.

        >>> print(Lean[cat.Arrow]("f", Ty("x"), Ty("x")).apply(
        ...     "delay", 1, dom=Ty("x"), cod=Ty("x")))
        cat.delay f 1
        """
        return type(self)(" ".join([f"{STRUCTURE.get()}.{name}", *(
            wrap(str(arg)) for arg in (self, *args))]), dom, cod)

    @classmethod
    def id(cls, dom: Ty) -> Lean:
        return cls(f"{STRUCTURE.get()}.id {wrap(str(dom))}", dom, dom, True)

    @classmethod
    def zero(cls, dom: Ty, cod: Ty) -> Lean:
        """ Only an additive Lean structure supplies ``zero`` and ``add``.

        >>> C = Lean[rig.CMonCategory]
        >>> print(C.zero(Ty("X"), Ty("Y")))
        cat.zero X Y
        """
        if not issubclass(structure_of(cls.category), rig.CMonCategory):
            raise Unsupported(f"{factory_name(cls.category)} has no Lean sum.")
        return cls(f"{STRUCTURE.get()}.zero {wrap(str(dom))} {wrap(str(cod))}",
                   dom, cod)

    def __add__(self, other):
        assert_isparallel(self, other)
        if not issubclass(structure_of(self.category), rig.CMonCategory):
            raise Unsupported(
                f"{factory_name(self.category)} has no Lean sum.")
        return self.apply("add", other, dom=self.dom, cod=self.cod)

    def then(self, *others: Lean) -> Lean:
        result = self
        for other in others:
            result = other if result.is_identity else result\
                if other.is_identity else result.apply(
                    "comp", other, dom=result.dom, cod=other.cod)
        return result

    def tensor(self, *others: Lean) -> Lean:
        result = self
        for other in others:
            result = result.whisker(right=other.dom) if other.is_identity\
                else other.whisker(left=result.dom) if result.is_identity\
                else result.apply("tensor", other, dom=result.dom @ other.dom,
                                  cod=result.cod @ other.cod)
        return result

    def whisker(self, *, left: Ty | None = None,
                right: Ty | None = None) -> Lean:
        result = self
        if result.is_identity:
            return self.id((left or Ty()) @ result.dom @ (right or Ty()))
        if left is not None and left.inside:
            result = result.apply("whiskerLeft", left, dom=left @ result.dom,
                                  cod=left @ result.cod)
        if right is not None and right.inside:
            result = result.apply("whiskerRight", right,
                                  dom=result.dom @ right,
                                  cod=result.cod @ right)
        return result

    def __matmul__(self, other):
        return self.whisker(right=other) if isinstance(other, Ty)\
            else self.tensor(other)

    def dagger(self) -> Lean:
        return self.apply("dagger", dom=self.cod, cod=self.dom)


def structure_of(category: type) -> type:
    """
    The compiled class of :mod:`~discopy.abc` that a category is an
    instance of, the one extending the others, see :func:`compiles`.

    >>> from discopy import cat, symmetric
    >>> print(structure_of(cat.Arrow).__name__,
    ...       structure_of(monoidal.Diagram).__name__)
    CMonCategory CMonMonoidalCategory
    >>> structure_of(symmetric.Diagram)
    Traceback (most recent call last):
    ...
    discopy.lean.Unsupported: symmetric.Diagram is a SymmetricCategory, \
which does not compile.
    """
    found = [base for base in getattr(category, "__mro__", ())
             if (base.__module__ == abc.__name__ or base in RIGS)
             and issubclass(base, abc.Category)]
    for base in found:
        if base not in generated():
            raise Unsupported(f"{factory_name(category)} is a "
                              f"{base.__name__}, which does not compile.")
    joins = [base for base in found
             if all(issubclass(base, other) for other in found)]
    if not joins:
        raise Unsupported(f"no compiled class extends those of {category}.")
    return joins[0]


@cache
def generated() -> frozenset[type]:
    """
    The classes :func:`generate` compiles to a structure.

    >>> assert abc.MonoidalCategory in generated()
    >>> assert abc.SymmetricCategory not in generated()
    """
    result: set[type] = set()
    for cls in [*vars(abc).values(), *RIGS]:
        if compiles(cls) and set(bases(cls)) <= result:
            try:
                structure(cls)
            except Unsupported:
                continue
            result.add(cls)
    return frozenset(result)


@dataclass
class Scope:
    """
    The identifiers of a Lean file: those of the ``context``, a dictionary
    from DisCoPy objects to the identifiers they already have, and those it
    gives to the generators missing from it, which the file declares with
    the boundary of each box as a hypothesis. A category is a key too, its
    value the identifier of its structure, with the types of its objects and
    morphisms ``Ob`` and ``Hom`` unless given, e.g. ``("C", "X", "f")``.

    Parameters:
        context : The objects already declared, by identifier.
        declared : The categories and generators declared, by identifier.
        hypotheses : The name and the statement of each hypothesis.

    >>> from discopy.monoidal import Box, Diagram, Ty
    >>> X = Ty("X")
    >>> scope = Scope({Diagram: "C", X: "X"})
    >>> print(scope.show(Diagram, Box("f", X, X) >> Box("g", X, X)))
    C.comp f g
    >>> for line in scope.variables():
    ...     print(line)
    variable (f g : Hom)
    variable (hf : C.dom f = X ∧ C.cod f = X)
    variable (hg : C.dom g = X ∧ C.cod g = X)
    """
    context: dict
    declared: dict = field(default_factory=dict)
    hypotheses: list = field(default_factory=list)

    def taken(self) -> set[str]:
        """ The identifiers of the context and of the declarations, and
        those a generated file uses itself, which no generator is given. """
        result = KEYWORDS | {"Ob", "Hom", "rfl", "congr", "congrArg",
                             "Signature", "Layer", "Rewrite", "List"}
        for value in [*self.context.values(), *self.declared.values(),
                      *self.hypotheses]:
            result.update(value if isinstance(value, tuple) else (value, ))
        return result

    def fresh(self, name: str) -> str:
        """ An identifier for a name, primed until it is not taken. """
        result, taken = identifier(name), self.taken()
        while result in taken:
            result = result[:-1] + "'»" if result.endswith("»")\
                else result + "'"
        return result

    def structure(self, category: type) -> tuple[str, str, str]:
        """ The identifiers of the structure of a category, its objects and
        its morphisms, declared when missing. """
        value = self.context.get(category, self.declared.get(category))
        if isinstance(value, tuple):
            return value
        objects = ob_type(structure_of(category))
        if value is None:
            primes = "'" * sum(isinstance(key, type) for key in self.declared)
            value = self.declared[category] = (
                self.fresh("cat" + primes), "Ob" + primes
                if objects == "Ob" else objects, "Hom" + primes)
            return value
        return value, objects, "Hom"

    def name(self, obj, sort: str, hint: str | None = None) -> str:
        """ The identifier of a generator, declared of a sort if missing,
        e.g. a functor, which is not hashable, by its ``id``. """
        if not isinstance(obj, Hashable):
            obj = id(obj)
        if obj in self.context:
            return self.context[obj]
        if obj not in self.declared:
            self.declared[obj] = (self.fresh(hint or (
                obj.name if isinstance(obj, cat.Box) else str(obj))), sort)
        return self.declared[obj][0]

    def assume(self, name: str, statement: str) -> str:
        """ The name of a hypothesis, added unless it is there. """
        for known, other in self.hypotheses:
            if other == statement:
                return known
        name = self.fresh(name)
        self.hypotheses.append((name, statement))
        return name

    def variables(self) -> list[str]:
        """ The ``variable`` lines of the declarations, then of the
        hypotheses on them. """
        lines, groups = [], {}
        for key, value in self.declared.items():
            if isinstance(key, type):
                cat, ob, hom = value
                kind = structure_of(key)
                types = f"{ob} {hom}" if ob_type(kind) == "Ob" else hom
                lines.append(f"variable {{{types} : Type}} ({cat} : "
                             f"{kind.__name__} {types})")
            else:
                groups.setdefault(value[1], []).append(value[0])
        lines += [f"variable ({' '.join(names)} : {sort})"
                  for sort, names in groups.items()]
        return lines + [f"variable ({name} : {statement})"
                        for name, statement in self.hypotheses]

    def compiler(self, category: type, holes=None) -> Callable:
        """
        The functor sending the arrows of a category to :class:`Lean`,
        defined on its generators: an object or a box of the context is
        sent to its identifier, any other to one the scope declares, and a
        box for which ``holes`` returns an image, e.g. a hole of a rewrite,
        to that image. A generator is declared once for each category.

        Parameters:
            category : The category of the arrows, e.g.
                :class:`~discopy.monoidal.Diagram`.
            holes : A function from a box to its image or ``None``.
        """
        cat_name, ob, hom = self.structure(category)
        target = Lean[category]  # ty: ignore[invalid-type-form]

        def ob_map(x):
            return Ty(self.context[x] if x in self.context
                      else self.name((category, x), ob, hint=str(x)))

        def ar_map(box):
            image = holes and holes(box)
            if image is not None:
                return image
            dom, cod = functor(box.dom), functor(box.cod)
            if box in self.context:
                return target(self.context[box], dom, cod)
            name = self.name((category, box), hom, hint=box.name)
            self.assume("h" + name.strip("«»"), f"{cat_name}.dom {name} = "
                        f"{dom} ∧ {cat_name}.cod {name} = {cod}")
            return target(name, dom, cod)

        functor = getattr(category, "Functor", cat.Functor)(
            ob_map, ar_map, dom=category, cod=target)

        def compiled(value):
            token = STRUCTURE.set(cat_name)
            try:
                if value in self.context:
                    return target(self.context[value], *map(
                        functor, (value.dom, value.cod)))\
                        if isinstance(value, cat.Arrow)\
                        else Ty(self.context[value])
                return functor(value)
            finally:
                STRUCTURE.reset(token)
        return compiled

    def show(self, category: type, value) -> str:
        """ The expression of an object or an arrow of a category. """
        token = STRUCTURE.set(self.structure(category)[0])
        try:
            return str(self.compiler(category)(value))
        finally:
            STRUCTURE.reset(token)

    def file(self, kind: str, term: str) -> str:
        """ A Lean file of the declarations and of a term of a kind, over
        ``DisCoLean.ABC`` or, for a rewrite, ``DisCoLean.Monoidal.Rewrite``.
        """
        module, namespace = ("Monoidal.Rewrite", "Monoidal")\
            if "Signature" in self.declared else ("ABC", "ABC")
        return "\n".join([f"import DisCoLean.{module}", "",
                          f"open DisCoLean.{namespace}", "",
                          *self.variables(), "",
                          f"example : {kind} := {term}", ""])


def category_of(value) -> type:
    """
    The category of a DisCoPy object or arrow: its ``ar``, or for a type,
    the diagrams of its module.

    >>> from discopy.monoidal import Diagram, Ty
    >>> assert category_of(Ty("x")) is Diagram is category_of(Diagram.id())
    """
    if isinstance(value, cat.Arrow):
        return value.ar
    module = sys.modules[type(value).__module__]
    result = getattr(module, "Diagram", getattr(module, "Arrow", None))
    if not isinstance(result, type):
        raise Unsupported(f"{value!r} is in no category.")
    return result


def law_statement(law: Axiom, scope: Scope) -> tuple[str, str]:
    """
    The statement of a law and its proof: its definition in ``ABC.lean`` is
    its statement compiled from the Python, a variable named as the
    structure or as one of its types renamed.

    >>> from discopy.monoidal import Diagram
    >>> kind, proof = law_statement(Diagram.associativity,
    ...                             Scope({Diagram: "C"}))
    >>> print(kind, ":=", proof)  # doctest: +NORMALIZE_WHITESPACE
    C.associativity ↔ ∀ (A B C' D : Ob) (f g h : Hom), C.dom f = A →
    C.cod f = B → C.dom g = B → C.cod g = C' → C.dom h = C' → C.cod h = D →
    C.comp (C.comp f g) h = C.comp f (C.comp g h) := Iff.rfl
    """
    category = law.category
    if category is None:
        raise Unsupported(f"{law.name} is not bound to a class.")
    if not law.applicable:
        raise Unsupported(f"{law.name} is inapplicable to "
                          f"{category.__name__}.")
    cat_name, ob, hom = scope.structure(category)
    declaring = next((base for base in structure_of(category).__mro__
                      if base in generated() and law.name in vars(base)),
                     None)
    if declaring is None:
        raise Unsupported(f"{law.name} is not a law ABC.lean states.")
    compiled = declaration(declaring, vars(declaring)[law.name])
    statement = compiled.statement(f"{cat_name}.", operations(declaring))
    names = [cat_name, ob, hom]
    for name in dict.fromkeys(names):
        if name in ("Ob", "Hom", ob_type(declaring)):
            continue
        primed = name + "'"
        while primed in names or re.search(
                rf"(?<![.\w']){re.escape(primed)}(?![.\w'])", statement):
            primed += "'"
        statement = re.sub(rf"(?<![.\w']){re.escape(name)}(?![.\w'])",
                           primed, statement)
    statement = re.sub(r"\bHom\b", hom, re.sub(r"\bOb\b", ob, statement))
    return f"{cat_name}.{law.name} ↔ {statement}", "Iff.rfl"


def signature(scope: Scope) -> tuple[str, str]:
    """
    The identifiers of the monoidal signature that rewrites are over and of
    the family of their steps, declared unless the context has them under
    the keys ``"Signature"`` and ``"Step"``, see :func:`to_lean`.

    >>> scope = Scope({})
    >>> print(*signature(scope))
    S Step
    >>> print(*scope.variables(), sep="\\n")
    variable (S : Signature)
    variable (Step : List (Layer S) → List (Layer S) → Type)
    """
    S = scope.name("Signature", "Signature", hint="S")
    return S, scope.name(
        "Step", f"List (Layer {S}) → List (Layer {S}) → Type", hint="Step")


def wires(ty, scope: Scope) -> str:
    """ The list of the generating objects of a type, each of sort
    ``S.Ob``, see :func:`signature`.

    >>> from discopy.monoidal import Ty
    >>> X = Ty("X")
    >>> print(wires(X @ Ty("Y") @ X, Scope({X: "X"})))
    [X, Y, X]
    """
    S, _ = signature(scope)
    return f"[{', '.join(scope.name(x, f'{S}.Ob') for x in ty)}]"


def split(layer) -> tuple:
    """ The box of a layer of one box, and the wires on its left and on its
    right.

    >>> from discopy.monoidal import Box, Ty
    >>> X, Y = Ty("X"), Ty("Y")
    >>> print(*split((X @ Box("f", X, Y) @ Y).inside[0]), sep=" | ")
    f | X | Y
    """
    if len(layer.boxes_and_offsets) != 1:
        raise Unsupported(f"{layer} is not one box with wires.")
    (box, offset), = layer.boxes_and_offsets
    if any(list(rewrite.Layer.holes(arg)) for arg in getattr(box, "args", ())):
        raise Unsupported(f"{box} has a hole inside.")
    return box, layer.dom[:offset], layer.dom[offset + len(box.dom):]


def layer_list(layers, scope: Scope) -> str:
    """
    The layers of a diagram as a list, each a box with the wires on its left
    and on its right, the model of :class:`~discopy.monoidal.Layer` in
    ``DisCoLean/Monoidal/Diagram.lean``, each box declared of sort ``S.Box``
    with its boundary as a hypothesis.

    >>> from discopy.monoidal import Box, Ty
    >>> X, Y = Ty("X"), Ty("Y")
    >>> scope = Scope({X: "X", Y: "Y"})
    >>> diagram = X @ Box("f", X, Y) >> Box("g", X @ Y, X)
    >>> print(layer_list(diagram, scope))
    [⟨[X], f, []⟩, ⟨[], g, []⟩]
    >>> print(scope.variables()[-1])
    variable (hg : S.dom g = [X, Y] ∧ S.cod g = [X])
    """
    if isinstance(layers, monoidal.Diagram):
        if not layers.inside and layers.dom:
            raise Unsupported("An empty layer list cannot record wires.")
        layers = layers.to_staircases().inside
    S, _ = signature(scope)
    result = []
    for layer in layers:
        box, left, right = split(layer)
        name = scope.name(box, f"{S}.Box")
        scope.assume("h" + name.strip("«»"),
                     f"{S}.dom {name} = {wires(box.dom, scope)} ∧ "
                     f"{S}.cod {name} = {wires(box.cod, scope)}")
        result.append(f"⟨{wires(left, scope)}, {name}, "
                      f"{wires(right, scope)}⟩")
    return f"[{', '.join(result)}]"


def step_statement(step, scope: Scope) -> tuple[str, str]:
    """
    A step as data: a generator of the family ``Step`` from the layers of
    its domain to those of its codomain, see :func:`signature`, and the
    dagger of a step as the dagger of the rewrite of that step.

    >>> from discopy.monoidal import Box, Ty
    >>> X = Ty("X")
    >>> f, g = Box("f", X, X), Box("g", X, X)
    >>> scope = Scope({X: "X", f: "f", g: "g"})
    >>> step = rewrite.Step("s", f, g)
    >>> print(*step_statement(step, scope), sep=" := ")
    Step [⟨[], f, []⟩] [⟨[], g, []⟩] := s
    >>> print(*step_statement(step.dagger(), scope), sep=" := ")
    ... # doctest: +NORMALIZE_WHITESPACE
    Rewrite (Rewrite.layers S) Step [⟨[], g, []⟩] [⟨[], f, []⟩]
    := (Rewrite.step (lv := Rewrite.layers S) {} s).dagger
    """
    if step.is_dagger:
        return rewrite_statement(step, scope)
    _, Step = signature(scope)
    dom, cod = layer_list(step.dom, scope), layer_list(step.cod, scope)
    kind = f"{Step} {dom} {cod}"
    return kind, scope.name(step, kind, hint=re.sub(r"\W.*", "", step.name))


def step_term(layer, j: int, scope: Scope) -> str:
    """
    The rewrite of the ``j``-th step of a layer of a rewrite: the step in
    its frame, the layers of the context before and after its hole, the
    holes before it filled with the codomains of their steps and those
    after with the domains, and the wires on either side of its hole.

    >>> from discopy.monoidal import Box, Interchanging, Ty
    >>> X = Ty("X")
    >>> f, g = Box("f", X, X), Box("g", X, X)
    >>> step = Interchanging(f, g)
    >>> layer, = step.whisker(right=f @ X).inside
    >>> scope = Scope({X: "X", f: "f", g: "g", step: "p"})
    >>> print(step_term(layer, 0, scope))
    Rewrite.step (lv := Rewrite.layers S) { post := [⟨[], f, [X]⟩] } p
    """
    steps, (S, _) = layer.steps, signature(scope)
    before, after, k = [], [], 0
    hole: tuple = ()
    for inner in layer.context.to_staircases().inside:
        box, left, right = split(inner)
        if not isinstance(box.data, rewrite.Step):
            (after if hole else before).append(inner)
            continue
        if k == j:
            hole = left, right
        else:
            filled = steps[k].cod if k < j else steps[k].dom
            (after if hole else before).extend(
                (left @ filled @ right).to_staircases().inside)
        k += 1
    fields = [f"{key} := {value}" for key, value in [
        ("pre", layer_list(before, scope)),
        ("left", wires(hole[0], scope)), ("right", wires(hole[1], scope)),
        ("post", layer_list(after, scope))] if value != "[]"]
    frame = f"{{ {', '.join(fields)} }}" if fields else "{}"
    step = steps[j]
    name = step_statement(step.dagger() if step.is_dagger else step, scope)[1]
    term = f"Rewrite.step (lv := Rewrite.layers {S}) {frame} {name}"
    return f"({term}).dagger" if step.is_dagger else term


def rewrite_statement(value, scope: Scope) -> tuple[str, str]:
    """
    A rewrite as data, a term of the family ``Rewrite`` of
    ``DisCoLean/Monoidal/Rewrite.lean`` from the layers of its domain to
    those of its codomain: each step of each layer in its frame, see
    :func:`step_term`, composed with ``Rewrite.comp``, so that Lean checks
    that each step starts where the one before it ends.

    >>> from discopy.monoidal import Box, Diagram, Rewrite, Ty
    >>> X = Ty("X")
    >>> f = Box("f", X, X)
    >>> print(*rewrite_statement(Rewrite.id(f), Scope({X: "X", f: "f"})))
    ... # doctest: +NORMALIZE_WHITESPACE
    Rewrite (Rewrite.layers S) Step [⟨[], f, []⟩] [⟨[], f, []⟩]
    Rewrite.id (lv := Rewrite.layers S) (Step := Step) [⟨[], f, []⟩]
    """
    if isinstance(value.category, type)\
            and issubclass(value.category, rewrite.Rewrite):
        raise Unsupported("rewrites of rewrites do not compile yet.")
    S, Step = signature(scope)
    dom, cod = layer_list(value.dom, scope), layer_list(value.cod, scope)
    terms = [step_term(layer, j, scope)
             for layer in value.inside for j in range(len(layer.steps))]
    term = terms[0] if terms else\
        f"Rewrite.id (lv := Rewrite.layers {S}) (Step := {Step}) {dom}"
    for other in terms[1:]:
        term = f"Rewrite.comp ({term}) ({other})"
    return f"Rewrite (Rewrite.layers {S}) {Step} {dom} {cod}", term


def to_lean(value, context: dict | None = None) -> str:
    """
    The Lean term of a DisCoPy object, a category, a type, a box, a diagram,
    a functor, a law, a step or a rewrite, as the image of a functor into
    :class:`Lean` defined on the generators, see :meth:`Scope.compiler`.

    Without a ``context``, a Lean file checking the term: what it imports
    and opens, a ``variable`` for the structure the term is in, see
    :func:`structure_of`, and for each generator, with the boundary of
    each box as a hypothesis, then the term as an ``example``. With one, a
    dictionary from DisCoPy objects to the identifiers they already have,
    the term alone, after a ``variable`` for each generator missing from it.

    A law is the equivalence of its definition in ``DisCoLean/ABC.lean``
    with its statement. A step and a rewrite are data, not proofs: they are
    over the layer lists of ``DisCoLean/Monoidal/Rewrite.lean``, a step a
    generator of a family ``Step`` and a rewrite a term of ``Rewrite``,
    whose type Lean checks, i.e. that each step starts where the one before
    it ends, see :func:`rewrite_statement`. Only steps and rewrites between
    diagrams compile, not rewrites of rewrites. Layers with several boxes
    expand to staircases. A frame can surround a hole with layers and wires,
    but cannot put it inside a box argument such as a bubble. An empty list
    of layers can only represent the identity on the unit.

    Parameters:
        value : The DisCoPy object.
        context : The objects already declared, by identifier, a category
            by the identifier of its structure, see :class:`Scope`, and the
            signature and the family of steps of a rewrite under the keys
            ``"Signature"`` and ``"Step"``, see :func:`signature`.

    Example
    -------
    >>> from discopy.monoidal import Box, Ty
    >>> x, y = Ty("x"), Ty("y")
    >>> f, g = Box("f", x, y), Box("g", y, x)
    >>> print(to_lean(f >> g))
    import DisCoLean.ABC
    <BLANKLINE>
    open DisCoLean.ABC
    <BLANKLINE>
    variable {Ob Hom : Type} (cat : CMonMonoidalCategory Ob Hom)
    variable (x y : Ob)
    variable (f g : Hom)
    variable (hf : cat.dom f = x ∧ cat.cod f = y)
    variable (hg : cat.dom g = y ∧ cat.cod g = x)
    <BLANKLINE>
    example : Hom := cat.comp f g
    <BLANKLINE>

    A rewrite is a term of the family of rewrites, its steps generators:

    >>> from discopy.monoidal import Interchanging
    >>> X = Ty("X")
    >>> h, k = Box("h", X, X), Box("k", X, X)
    >>> print(Interchanging(h, k).whisker(right=h @ X).to_lean())
    ... # doctest: +NORMALIZE_WHITESPACE
    import DisCoLean.Monoidal.Rewrite
    <BLANKLINE>
    open DisCoLean.Monoidal
    <BLANKLINE>
    variable (S : Signature)
    variable (Step : List (Layer S) → List (Layer S) → Type)
    variable (h k : S.Box)
    variable (X : S.Ob)
    variable (Interchanging : Step [⟨[X], h, []⟩, ⟨[], k, [X]⟩]
                                   [⟨[], k, [X]⟩, ⟨[X], h, []⟩])
    variable (hh : S.dom h = [X] ∧ S.cod h = [X])
    variable (hk : S.dom k = [X] ∧ S.cod k = [X])
    <BLANKLINE>
    example : Rewrite (Rewrite.layers S) Step
        [⟨[X], h, []⟩, ⟨[], k, [X]⟩, ⟨[], h, [X]⟩]
        [⟨[], k, [X]⟩, ⟨[X], h, []⟩, ⟨[], h, [X]⟩]
        := Rewrite.step (lv := Rewrite.layers S)
           { post := [⟨[], h, [X]⟩] } Interchanging
    <BLANKLINE>

    With a context, only what is missing from it is declared:

    >>> context = {monoidal.Diagram: "cat", x: "x", y: "y", f: "f"}
    >>> print(to_lean(x @ f @ g[::-1], context))
    ... # doctest: +NORMALIZE_WHITESPACE
    variable (g : Hom)
    variable (hg : cat.dom g = y ∧ cat.cod g = x)
    cat.comp (cat.whiskerRight (cat.whiskerLeft f x) x)
             (cat.whiskerLeft (cat.dagger g) (cat.tensorOb x y))
    """
    scope = Scope(dict(context or {}))
    kind, term = statement(value, scope)
    if context is None:
        return scope.file(kind, term)
    is_plain = isinstance(value, (cat.Ob, cat.Arrow))\
        and not isinstance(value, rewrite.Rewrite)
    return "\n".join([*scope.variables(),
                      term if is_plain else f"({term} : {kind})"])


def statement(value, scope: Scope) -> tuple[str, str]:
    """
    The kind of the term of a DisCoPy object and the term, see
    :func:`to_lean`.

    >>> from discopy.monoidal import Diagram, Ty
    >>> X = Ty("X")
    >>> print(statement(X @ X, Scope({Diagram: "C", X: "X"})))
    ('Ob', 'C.tensorOb X X')
    """
    if isinstance(value, Axiom):
        return law_statement(value, scope)
    if isinstance(value, rewrite.Step):
        return step_statement(value, scope)
    if isinstance(value, rewrite.Rewrite):
        return rewrite_statement(value, scope)
    if isinstance(value, cat.Functor):
        return functor_statement(value, scope)
    if isinstance(value, type):
        cat_name, ob, hom = scope.structure(value)
        kind = structure_of(value)
        types = f"{ob} {hom}" if ob_type(kind) == "Ob" else hom
        return f"{kind.__name__} {types}", cat_name
    category = category_of(value)
    _, ob, hom = scope.structure(category)
    term = scope.show(category, value)
    return (hom if isinstance(value, cat.Arrow) else ob), term


def functor_statement(functor: cat.Functor, scope: Scope) -> tuple[str, str]:
    """
    A functor between two categories compiled to the same structure, with
    its image of each generator as a hypothesis.

    >>> from discopy.monoidal import Box, Diagram, Functor, Ty
    >>> X = Ty("X")
    >>> scope = Scope({Diagram: "C", X: "X"})
    >>> print(functor_statement(Functor({X: X @ X}, {}), scope))
    ('CMonMonoidalCategory.Functor C C', 'F')
    >>> print(scope.variables()[-1])
    variable (F_X : F.ob X = C.tensorOb X X)

    >>> f = Box("f g", X, X)
    >>> print(Functor({X: X}, {f: f >> f}).to_lean())
    import DisCoLean.ABC
    <BLANKLINE>
    open DisCoLean.ABC
    <BLANKLINE>
    variable {Ob Hom : Type} (cat : CMonMonoidalCategory Ob Hom)
    variable (F : CMonMonoidalCategory.Functor cat cat)
    variable (X : Ob)
    variable («f g» : Hom)
    variable (F_X : F.ob X = X)
    variable («hf g» : cat.dom «f g» = X ∧ cat.cod «f g» = X)
    variable («F_f g» : F.map («f g») = cat.comp («f g») («f g»))
    <BLANKLINE>
    example : CMonMonoidalCategory.Functor cat cat := F
    <BLANKLINE>
    """
    kind = structure_of(functor.dom)
    if structure_of(functor.cod) is not kind:
        raise Unsupported(f"{factory_name(functor.dom)} and "
                          f"{factory_name(functor.cod)} are not compiled to "
                          "the same structure.")
    maps = functor.ob_map.mapping, functor.ar_map.mapping
    if not all(isinstance(mapping, Mapping) for mapping in maps):
        raise Unsupported("its maps are functions.")
    dom, cod = (scope.structure(c)[0] for c in (functor.dom, functor.cod))
    kind = f"{kind.__name__}.Functor {dom} {cod}"
    name = scope.name(functor, kind, hint="F")
    for projection, mapping in zip(("ob", "map"), maps):
        for key in mapping:
            term = scope.show(functor.dom, key)
            hint = term.replace("«", "").replace("»", "")
            image = scope.show(functor.cod, functor(key))
            scope.assume(f"{name}_{hint}",
                         f"{name}.{projection} {wrap(term)} = {image}")
    return kind, name


if __name__ == "__main__":
    print(generate(), end="")
