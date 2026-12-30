# -*- coding: utf-8 -*-

"""
The free `biclosed monoidal category
<https://ncatlab.org/nlab/show/closed+monoidal+category>`_, i.e. with left and
right exponentials.

Summary
-------

.. autosummary::
    :template: class.rst
    :nosignatures:
    :toctree:

    Wire
    Ty
    Exp
    Over
    Under
    Diagram
    Box
    Eval
    Curry
    Sum
    Functor
    Map
    TermBase
    Constant
    Variable
    Application
    Lambda
    Sampler
    Constraints
    AlphaEquation
"""

from __future__ import annotations

from abc import abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from functools import cached_property
from inspect import signature
from itertools import count
from typing import (
    TYPE_CHECKING, Callable, ClassVar, Iterator, Mapping, Self, Sequence)

from discopy import cat, monoidal, combinatorial, messages
from discopy.abc import (
    ClosedMonoidalCategory)

from discopy.testable import (
    GENERATORS, Equation as AbstractEquation, Rule, Serialisable, Sortable,
    Testable, TestableGeneric, axiom)
from discopy.cat import AlphaEquivalence, Renamed, category
# pylint: disable-next=unused-import  # still imported from this module
from discopy.cat import Canonical  # noqa: F401
from discopy.utils import (
    export,
    AxiomError,
    assert_isinstance,
    deprecated_alias,
    factory_key,
    factory_name,
    from_tree,
    get_origin,
    identity,
    latex_factor,
)

if TYPE_CHECKING:
    from hypothesis import strategies as st


class Wire(monoidal.Wire):
    """
    A biclosed object is a self-dagger :class:`monoidal.Wire`, i.e. its left
    and right colours always match. Exponentials do not interact meaningfully
    with colours, so for now we assume nothing is coloured.
    """
    def dagger(self) -> Wire:
        return self


@category
class Ty(monoidal.Ty):
    """
    A biclosed type is a monoidal type that can be exponentiated.

    Parameters:
        inside (Ty) : The objects inside the type.

    Note
    ----
    Applying a biclosed type to a callable yields a :class:`Kappa`, the
    :class:`Lambda` of its variable inside another term, and applying the
    unit to a callable of no parameter yields the term it returns, as it
    reads inside another term: ``Ty()(lambda: X(lambda x: x))`` is the
    lambda that ``X(lambda x: x)`` is inside a term. Applying a type to a
    string yields a :class:`Constant`.
    """
    Atom = Wire
    Variable: ClassVar[type["Variable"]]
    Constant: ClassVar[type["Constant"]]
    Application: ClassVar[Callable[..., "Application"]]
    Lambda: ClassVar[type["Lambda"]]
    Kappa: ClassVar[type["Kappa"]]
    Over: ClassVar[Callable[..., "Exp"]]
    Under: ClassVar[Callable[..., "Exp"]]

    def __pow__(self, other: "Ty | int") -> Self:
        return self.exp(other) if isinstance(other, Ty)\
            else monoidal.Ty.__pow__(self, other)

    def exp(self, other: "Ty") -> Self:
        """
        The exponential of a type, called with ``**``, is its :meth:`over`,
        the default one of the two: the type itself when the exponent is the
        unit, as is any exponential of the unit.

        >>> X, Y = map(Ty, "XY")
        >>> assert X ** Y == X << Y and str(X ** Y) == "(X << Y)"
        >>> assert X ** Ty() == X << Ty() == Ty() >> X == X
        """
        return self.over(other)

    def over(self, other: Ty) -> Ty:
        """
        The left exponential of a type, called with ``<<``. A natural number
        has none, as :class:`~discopy.monoidal.Nat` is the free monoid on one
        generator: a ``Nat`` may only be the exponent of an exponential.

        >>> X = Ty("X")
        >>> assert X << Ty.Nat(1) == Ty(Over(X, Ty.Nat(1)))
        >>> Ty.Nat(1) << Ty.Nat(2)
        Traceback (most recent call last):
        ...
        TypeError: Nat(1) has no exponential: a Nat is the free monoid...
        """
        if other and isinstance(self, monoidal.Nat):
            raise TypeError(messages.NAT_HAS_NO_EXP.format(self))
        return self.ar(self.Over(self, other)) if other else self

    def under(self, other: Ty) -> Ty:
        """
        The right exponential of a type, called with ``>>``, which a natural
        number has none of, as for :meth:`over`.

        >>> Ty.Nat(1) >> Ty.Nat(2)
        Traceback (most recent call last):
        ...
        TypeError: Nat(2) has no exponential: a Nat is the free monoid...
        """
        if other and isinstance(self, monoidal.Nat):
            raise TypeError(messages.NAT_HAS_NO_EXP.format(self))
        return self.ar(self.Under(self, other)) if other else self

    def __lshift__(self, other):
        return self.over(other)

    def __rshift__(self, other):
        return other.under(self)

    def __call__(self, arg):
        # pylint: disable=signature-differs  # a lambda, with no offset
        if isinstance(arg, str):
            return self.Constant(arg, self)
        elif isinstance(arg, Callable):
            parameters = dict(signature(arg).parameters)
            left = False
            if "left" in parameters:
                left_param = parameters.pop("left")
                left = left_param.default
                if not isinstance(left, bool):
                    raise NotImplementedError
            varnames = list(parameters.keys())
            if not varnames and not self:
                return arg().nested()
            if len(varnames) != 1:
                raise NotImplementedError
            var = self.Variable(varnames[0], self)
            return self.Kappa(var, arg(var), left)
        raise ValueError

    @classmethod
    def strategy(cls, *, max_leaves=3, **params):
        """
        Generate atomic types and their exponentials, ``max_leaves`` atoms
        at most, or with ``params`` the types the search of the free monoid
        derives within them, e.g. between a given ``dom`` and ``cod``.
        """
        from hypothesis import strategies as st

        if params:
            return super().strategy(**params)

        def exponentials(types):
            return st.builds(lambda x, y: x << y, types, types)\
                | st.builds(lambda x, y: x >> y, types, types)

        return st.recursive(
            cls.generator_strategy(), exponentials, max_leaves=max_leaves)

    def cast_wire(self, x: str | cat.Ob) -> cat.Ob:
        """
        Turn a constructor argument into an atom of the type: a wire of this
        level or an exponential, as a rigid type is a biclosed type.

        A name gives a :class:`Wire`, and so does a plain ``cat.Ob``, as
        dumps from before hold it, but a :class:`monoidal.Wire` is a wire of
        another level, which raises. A pickled :class:`Exp` of no side
        becomes the ``over`` of its base.

        >>> assert Ty(cat.Ob("X")) == Ty("X") == Ty(Wire("X"))
        >>> Ty(monoidal.Wire("X"))
        Traceback (most recent call last):
        ...
        TypeError: Expected closed.monoidal.Wire, got monoidal.Wire instead.
        """
        x = super().cast_wire(x)
        # pylint: disable-next=unidiomatic-typecheck  # not its subclasses
        return Exp(x.base, x.exponent) if type(x) is Exp else x

    @property
    def is_exp(self):
        """
        Whether the type is an :class:`Exp` object.

        Example
        -------
        >>> X, Y = map(Ty, "XY")
        >>> assert (X ** Y).is_exp and (X ** Y @ Ty()).is_exp
        """
        return len(self) == 1 and isinstance(self.inside[0], Exp)

    @property
    def is_over(self):
        """
        Whether the type is an :class:`Over` object.

        Example
        -------
        >>> X, Y = map(Ty, "XY")
        >>> assert (X << Y).is_over and (X << Y @ Ty()).is_over
        """
        return len(self) == 1 and isinstance(self.inside[0], Over)

    @property
    def is_under(self):
        """
        Whether the type is an :class:`Under` object.

        Example
        -------
        >>> X, Y = map(Ty, "XY")
        >>> assert (X >> Y).is_under and (X >> Y @ Ty()).is_under
        """
        return len(self) == 1 and isinstance(self.inside[0], Under)

    @property
    def base(self):
        "The base of an exponential type, assumes ``self.is_exp``."
        assert self.is_exp
        return self.inside[0].base

    @property
    def exponent(self):
        "The exponent of an exponential type, assumes ``self.is_exp``."
        assert self.is_exp
        return self.inside[0].exponent


class Exp(Wire):
    """
    A :code:`base` type to an :code:`exponent` type, either :class:`Over` or
    :class:`Under`: a biclosed exponential with no side is the ``over`` of
    its base, the default one, as :meth:`Ty.exp` is.

    Parameters:
        base : The base type.
        exponent : The exponent type.

    >>> X, Y = map(Ty, "XY")
    >>> assert Exp(X, Y) == Over(X, Y) and Ty(Exp(X, Y)) == X ** Y
    """
    serialised_attrs = ("base", "exponent")

    ob = Ty

    # pylint: disable-next=unused-argument  # passed to __init__
    def __new__(cls, *args, **kwargs):
        base = args[0] if args else kwargs.get("base")
        return super().__new__(
            getattr(base, "Over", cls) if cls is Exp else cls)

    def __init__(self, base: Ty, exponent: Ty):
        assert_isinstance(base, self.ob)
        assert_isinstance(exponent, self.ob)
        self.base, self.exponent = base, exponent
        super().__init__("")
        del self.name

    @cached_property
    def name(self):  # pylint: disable=method-hidden  # deleted by __init__
        "The name of an exponential is its print, computed when first read."
        return str(self)

    def __eq__(self, other):
        return isinstance(other, type(self))\
            and (self.base, self.exponent) == (other.base, other.exponent)

    def __hash__(self):
        return hash(repr(self))

    def __str__(self):
        return self.show(self.base, self.exponent)

    def show(self, base, exponent) -> str:
        """ The print of an exponential, given that of its base and exponent.
        """
        return f"({base} ** {exponent})"

    @property
    def drawing_name(self) -> str:
        """
        The label of an exponential wire, made of the labels of its base and
        exponent, e.g. ``(!x >> y)`` rather than ``(x.bang() >> y)``.
        """
        return self.show(self.base.to_drawing(), self.exponent.to_drawing())

    def to_latex(self) -> str:
        """
        The exponential as LaTeX mathematics, its base and exponent in
        brackets unless they are a whole, see
        :func:`~discopy.utils.latex_factor`.

        >>> X, Y, Z = map(Ty, "XYZ")
        >>> print((X << Y).inside[0].to_latex())
        X \\leftarrow Y
        >>> print(((Z >> X @ Y) << Y).inside[0].to_latex())
        (Z \\rightarrow (X \\otimes Y)) \\leftarrow Y
        """
        return rf"{latex_factor(self.base.to_latex())} \leftarrow "\
            rf"{latex_factor(self.exponent.to_latex())}"

    def atoms(self) -> list:
        """ The atoms of an exponential: those of its base and exponent. """
        return self.base.atoms() + self.exponent.atoms()

    def __repr__(self):
        return factory_name(type(self)) + f"({self.base!r}, {self.exponent!r})"

    def to_tree(self):
        return {
            "factory": factory_name(type(self)),
            "base": self.base.to_tree(),
            "exponent": self.exponent.to_tree()}

    @classmethod
    def from_tree(cls, tree):
        return cls(*map(from_tree, (tree["base"], tree["exponent"])))

    @property
    def left(self):
        return self.exponent if isinstance(self, Under) else self.base

    @property
    def right(self):
        return self.base if isinstance(self, Under) else self.exponent


@Ty.factory
class Over(Exp):
    """
    An :code:`exponent` type over a :code:`base` type, called with :code:`<<`.

    Parameters:
        base : The base type.
        exponent : The exponent type.
    """
    def show(self, base, exponent) -> str:
        return f"({base} << {exponent})"


@Ty.factory
class Under(Exp):
    """
    A :code:`base` type under an :code:`exponent` type, called with :code:`>>`.

    Parameters:
        base : The base type.
        exponent : The exponent type.
    """
    def show(self, base, exponent) -> str:
        return f"({exponent} >> {base})"

    def to_latex(self) -> str:
        """
        The exponential as LaTeX mathematics, its exponent on the left.

        >>> X, Y = map(Ty, "XY")
        >>> print((X >> Y).inside[0].to_latex())
        X \\rightarrow Y
        """
        return rf"{latex_factor(self.exponent.to_latex())} \rightarrow "\
            rf"{latex_factor(self.base.to_latex())}"


@category
class Diagram(monoidal.Diagram, ClosedMonoidalCategory):
    """
    A biclosed diagram is a monoidal diagram
    with :class:`Curry` and :class:`Eval` boxes.

    Parameters:
        inside(Layer) : The layers inside the diagram.
        dom (Ty) : The domain of the diagram, i.e. its input.
        cod (Ty) : The codomain of the diagram, i.e. its output.
    """
    Box: ClassVar[type["monoidal.Box"]]
    Curry: ClassVar[type["Curry"]]
    Eval: ClassVar[type["Eval"]]
    Sum: ClassVar[type["monoidal.Sum"]]
    Functor: ClassVar[type["Functor"]]

    ob = Ty

    def curry(self, n=1, left=True) -> Diagram:
        """
        Wrapper around :class:`Curry` called by :class:`Functor`.

        Parameters:
            n : The number of atomic types to curry.
            left : Whether to curry on the left, i.e. into :class:`Over`,
                or on the right, i.e. into :class:`Under`.

        Currying no type is the identity, as an exponential of the unit is
        its base.

        >>> f = Box("f", Ty("X"), Ty("Y"))
        >>> assert f.curry(0) == f
        """
        return self.Curry(self, n, left) if n else self

    @classmethod
    def ev(cls, base: Ty, exponent: Ty, left=True) -> "Eval":
        """
        Wrapper around :class:`Eval` called by :class:`Functor`.

        Parameters:
            base : The base of the exponential type to evaluate.
            exponent : The exponent of the exponential type to evaluate.
            left : Whether to evaluate on the left, i.e. from :class:`Over`,
                or on the right, i.e. from :class:`Under`.

        The evaluation at the unit is the identity.
        """
        if not exponent:
            return cls.id(base)
        return cls.Eval(
            base << exponent if left else exponent >> base)

    def to_drawing(self):
        return monoidal.Diagram.to_drawing(self, functor=Functor)

    currying_left = ClosedMonoidalCategory.currying_left.failing(
        messages.FREE_CURRY)
    currying_right = ClosedMonoidalCategory.currying_right.failing(
        messages.FREE_CURRY)
    currying_eta_left = ClosedMonoidalCategory.currying_eta_left.failing(
        messages.FREE_CURRY)
    currying_eta_right = ClosedMonoidalCategory.currying_eta_right.failing(
        messages.FREE_CURRY)
    currying_naturality_left = ClosedMonoidalCategory.currying_naturality_left\
        .failing(messages.FREE_CURRY)
    currying_naturality_right = ClosedMonoidalCategory\
        .currying_naturality_right.failing(messages.FREE_CURRY)


@Diagram.factory(ClosedMonoidalCategory.ev_left)
class Eval(Diagram.Box):
    """
    The evaluation of an exponential type.

    Parameters:
        x : The exponential type to evaluate.
        left : Whether to evaluate ``x @ x.exponent`` on the left or
            ``x.exponent @ x`` on the right, by default the right for an
            :class:`Under` and the left otherwise, as :meth:`Diagram.ev`.
            An :class:`Over` is evaluated on the left only and an
            :class:`Under` on the right only.
    """
    has_dagger = False
    serialised_attrs = ("x", "left")

    def __init__(self, x: Exp, left=None):
        assert x.is_exp
        self.x = x
        exp = x.inside[0]
        self.left = not isinstance(exp, Under) if left is None else left
        if isinstance(exp, Under if self.left else Over):
            raise AxiomError(messages.WRONG_SIDE.format(
                not self.left, x, self.left))
        dom, cod = (x @ x.exponent, x.base) if self.left\
            else (x.exponent @ x, x.base)
        # Labelled with the arrow of its exponential, as its type is.
        super().__init__("Eval" + str(x), dom, cod, shape="evaluation_" + (
            "left" if self.left else "right"), latex=r"\leftarrow"
            if type(exp).to_latex is Exp.to_latex else r"\rightarrow")

    def __setstate__(self, state):
        """ A pickle from before is named after ``x ** y``, renamed here. """
        super().__setstate__(state)
        self.name = "Eval" + str(self.x)

    @classmethod
    # pylint: disable-next=arguments-differ  # drawn with no boundary
    def strategy(cls, *, types=None):
        """
        Generate the evaluation of an exponential of two atomic types,
        ``x << y`` on the left or ``y >> x`` on the right.

        Parameters:
            types : The strategy to draw the types from, see
                :meth:`atomic_strategy`.
        """
        from hypothesis import strategies as st

        atoms = cls.atomic_strategy(types)
        return st.tuples(atoms, atoms, st.booleans()).map(
            lambda args: cls(
                args[0] << args[1] if args[2] else args[1] >> args[0],
                left=args[2]))

    def dagger(self):
        """
        An evaluation has no dagger, which would be a coevaluation: a closed
        category has none unless its exponentials are dual objects.

        >>> X, Y = map(Ty, "XY")
        >>> Eval(X << Y).dagger()
        Traceback (most recent call last):
        ...
        discopy.utils.AxiomError: An evaluation has no dagger.
        """
        raise AxiomError(messages.EVAL_HAS_NO_DAGGER)

    @property
    def rule(self) -> Rule:
        """
        The evaluation on the left or on the right, as :attr:`left`.

        Example
        -------
        >>> X, Y = map(Ty, "XY")
        >>> assert Eval(X << Y).rule == Diagram.ev_left
        >>> assert Eval(Y >> X, left=False).rule == Diagram.ev_right
        """
        return getattr(self.ar, "ev_left" if self.left else "ev_right")

    @property
    def premises(self) -> dict[str, Ty]:
        """
        The base and the exponent of the evaluated type.

        Example
        -------
        >>> ev = Eval(Ty("X") << Ty("Y"))
        >>> assert ev.rule(**ev.premises) == ev
        """
        return {"base": self.x.base, "exponent": self.x.exponent}

    @property
    def drawing_name(self):
        return "<<" if self.left else ">>"


@Diagram.factory
class Curry(Diagram.Box):
    """
    The currying of a biclosed diagram.

    Parameters:
        arg : The diagram to curry.
        n : The number of atomic types to curry, at most ``len(arg.dom)``.
        left : Whether to curry on the left or right, default is ``True``.

    Example
    -------
    >>> X, Y, Z = map(Ty, "XYZ")
    >>> print(Curry(Box("f", X @ Y, Z)))
    Curry(f, 1, True)

    It is labelled with the arrow of the exponential it outputs, as is an
    evaluation:

    >>> f = Box("f", X @ Y, Z)
    >>> print(f.curry().to_latex(), f.curry(left=False).to_latex())
    \\leftarrow \\rightarrow
    >>> print(Eval(Z << Y).to_latex(), Eval(X >> Z).to_latex())
    \\leftarrow \\rightarrow
    >>> from discopy.closed import symmetric
    >>> A, B = map(symmetric.Ty, "AB")
    >>> print(symmetric.Eval(A << B).to_latex())
    \\rightarrow
    """
    has_dagger = False
    serialised_attrs = ("*args", "n", "left")

    def __init__(self, arg: Diagram, n=1, left=True):
        if not 0 <= n <= len(arg.dom):
            raise AxiomError(messages.NOT_SPLITTABLE.format(n, arg.dom))
        self.n, self.left = n, left
        name = f"Curry({arg}, {n}, {left})"
        if left:
            dom = arg.dom[:len(arg.dom) - n]
            cod = arg.cod << arg.dom[len(arg.dom) - n:]
        else:
            dom, cod = arg.dom[n:], arg.dom[:n] >> arg.cod
        # Labelled as the evaluation of the exponential it outputs.
        exp, = cod.inside if n and len(cod) == 1 else (None, )
        latex = self.Eval(cod).latex if isinstance(exp, Exp) else ""
        Diagram.Box.__init__(self, name, dom, cod, args=(arg, ),
                             drawing_name="<<" if left else ">>", latex=latex)

    def __str__(self):
        return self.name

    def to_drawing(self, args=None):
        """
        The drawing of a currying: its arg followed by the dagger of an
        evaluation, a right-angled triangle with its right angle on the side
        of the function type, in a bubble. The curried wires come out of the
        triangle and go round the bubble back into the arg, a loop that is
        one half of the bubble, the other half dotted.

        Parameters:
            args : The drawing of its arg, if not its own.

        Example
        -------
        >>> X, Y, Z = map(Ty, "XYZ")
        >>> f = Box("f", X @ Y, Z)
        >>> (f.curry() @ f.curry(left=False)).draw(
        ...     doctest="docs/_static/closed/curry.svg")

        .. image:: /_static/closed/curry.svg
            :align: center
        """
        if not self.n:
            return super().to_drawing(args)
        arg, = [self.arg.to_drawing()] if args is None else args
        k = len(self.arg.dom) - self.n if self.left else 0
        exponent = self.arg.dom[k:k + self.n]
        triangle = monoidal.Box(
            self.drawing_name, self.arg.cod.to_drawing(), (
                self.cod @ exponent if self.left else exponent @ self.cod
            ).to_drawing(), latex=self.to_latex(),
            shape="currying_" + ("left" if self.left else "right"))
        n = 0 if self.left else self.n
        return (arg >> triangle.to_drawing()).bubble(
            self.dom, self.cod, dotted="left" if self.left else "right",
            arg_wire_map=(tuple(range(n, n + len(self.dom))), (n, )))

    def default_wire_map(self) -> tuple[tuple[int | None, ...], ...]:
        """
        The wires a curry keeps go straight through, the curried ones end at
        the bubble, as does the exponential unless it comes out of one wire.

        >>> X, Y, Z = map(Ty, "XYZ")
        >>> f = Box("f", X @ Y, Z)
        >>> assert f.curry().arg_wire_map == ((0, ), (0, ))
        >>> assert f.curry(left=False).arg_wire_map == ((1, ), (0, ))
        >>> assert Box("g", X, Y @ Z).curry().arg_wire_map == ((), (None, ))
        >>> g = Curry(Box("g", X, Y @ Z), n=0)
        >>> assert g.arg_wire_map == ((0, ), (0, 1))
        """
        dom, cod = self.aligned_wire_map(at_end=not self.left)
        return dom, cod if len(self.cod) == len(self.arg.cod)\
            or len(self.arg.cod) == 1 else len(self.cod) * (None, )

    def dagger(self):
        """
        A curry has no dagger, which would uncurry an exponential in the
        domain of a diagram.

        >>> X = Ty("X")
        >>> Box("f", X @ X, X).curry().dagger()
        Traceback (most recent call last):
        ...
        discopy.utils.AxiomError: A curry has no dagger.
        """
        raise AxiomError(messages.CURRY_HAS_NO_DAGGER)


Id = Diagram.id


@Diagram.extend
class Functor(monoidal.Functor):
    """
    A biclosed functor is a monoidal functor
    that preserves evaluation and currying.

    Parameters:
        ob_map (Mapping[Ty, Ty]) :
            Map from atomic :class:`Ty` to :code:`cod.ob`.
        ar_map (Mapping[Box, Diagram]) : Map from :class:`Box` to :code:`cod`.
        cod (~discopy.abc.Category) : The codomain of the functor.

    Note
    ----
    When the codomain has terms and the functor sends the constants of a term
    to terms, it sends the term to a term rather than evaluating it to a
    morphism:

    >>> X, Y = map(Ty, "XY")
    >>> f, x = (Y << X)("f"), X("x")
    >>> F = Functor(ob_map={X: Ty("A"), Y: Ty("B")},
    ...             ar_map={f: (Ty("B") << Ty("A"))("g"), x: Ty("A")("a")})
    >>> assert F(f(x)) == F(f)(F(x))

    The identity functor sends a term to itself, whose evaluation is
    :meth:`TermBase.eval`:

    >>> assert Functor.id()(f(x)) == f(x) != f(x).eval()

    Otherwise a term is evaluated, see :meth:`TermBase.eval`: a term is not a
    diagram, so it is never a box inside one, and a codomain with no
    :meth:`Diagram.ev`, e.g. :class:`~discopy.cospan.hypergraph.Hypergraph`,
    gets
    the image of the diagram of the term.

    The image of a term is checked to have the image of its type:

    >>> Functor(ob_map={X: Ty("A"), Y: Ty("B")}, ar_map={f: Ty("A")("a")})(f)
    Traceback (most recent call last):
        ...
    discopy.utils.AxiomError: Expected a term of type (B << A) for ...
    """
    dom = cod = Diagram
    requires = ClosedMonoidalCategory

    def _maps_terms(self, term: "TermBase") -> bool:
        origin = get_origin(self.cod)
        if not issubclass(origin, Diagram):
            return False
        constant = getattr(origin.ob, "Constant", None)
        if constant is None or constant.functor.cod is not origin:
            return False
        if term.constants:
            return all(
                isinstance(c.map(self, {}), TermBase) for c in term.constants)
        mapping = self.ar_map.mapping
        return isinstance(mapping, Mapping) and all(
            isinstance(v, TermBase) for v in mapping.values())

    def __call__(self, other):
        if isinstance(other, TermBase):
            if (self.ob_map.mapping is self.ar_map.mapping is identity
                    and self == self.id(self.dom)
                    and issubclass(other.functor.cod, self.cod)):
                return other
            if self._maps_terms(other):
                return self.map_term(other)
            return other.eval(self)
        if isinstance(other, Exp):
            method = "under" if isinstance(other, Under) else "over"
            return getattr(self(other.base), method)(self(other.exponent))
        if isinstance(other, Curry):
            n = len(self(other.cod.exponent)) if other.n else 0
            return self.cod.curry(self(other.arg), n, other.left)
        return super().__call__(other)

    def map_variable(self, variable: Variable, context: dict) -> Variable:
        """
        The image of a variable, of the image of its type, renamed with
        underscores until it differs from the free variables of the images
        already in the context, so that a binder captures none of them.

        Parameters:
            variable : The variable to map.
            context : The images of the variables bound so far.
        """
        name, cod = variable.name, self(variable.cod)
        result = self.cod.ob.Variable(name, cod)
        while any(result in image.freevars for image in context.values()):
            name += "_"
            result = self.cod.ob.Variable(name, cod)
        return result

    def map_term(
            self, term: "TermBase", context: dict | None = None) -> "TermBase":
        """
        The image of a term, a term in the internal language of the codomain,
        checked to have the image of its type and exactly the free variables
        of the images of its free variables, in order when the codomain is
        planar: an image may be a term, which is substituted for the variable.

        Parameters:
            term : The term to map.
            context : The images of the free variables, fresh ones by default.
        """
        if context is None:
            context = {}
            for variable in term.freevars:
                context[variable] = self.map_variable(variable, context)
        result = term.map(self, context)
        if not isinstance(result, TermBase):
            raise AxiomError(f"Expected a term for {term}, got {result}.")
        if result.cod != self(term.cod):
            raise AxiomError(
                f"Expected a term of type {self(term.cod)} for "
                f"{term}, got {result} of type {result.cod}.")
        expected = [x for v in term.freevars for x in context[v].freevars]
        ordered = self.cod.ob.Over is not self.cod.ob.Under
        valid = result.freevars == expected if ordered else (
            set(result.freevars) == set(expected))
        if not valid:
            raise AxiomError(f"Expected context {expected} for {term}, "
                             f"got {result.freevars}.")
        return result


Map = combinatorial.Map[Diagram]


class Reducible[category](TestableGeneric, tuple):
    """
    A term of the ``category`` with free variables in place of constants, so
    that beta reduction reads a variable at every head, see
    :class:`Normalising`.
    """
    @classmethod
    def checked_params(cls) -> tuple:
        """ None, a sort of premises being drawn over a category. """
        return ()

    @classmethod
    def strategy(cls, **params) -> "st.SearchStrategy[Reducible]":
        """
        Generate a shape and a naming, with no constants.

        Parameters:
            params : Passed to :meth:`TermBase.shapes`.
        """
        from hypothesis import strategies as st

        C = cls.category
        return st.builds(
            lambda shape, letters: cls((
                C.generate(*shape, letters, constants=False), )),
            C.shapes(**params), C.namings())


class Normalising(Testable):
    """
    The laws of beta reduction, for terms with a ``normal_form`` reached by
    each of their :attr:`reduction_strategies`, e.g.
    :class:`~discopy.closed.copydiscard.TermBase`.
    """
    reduction_strategies: ClassVar[tuple] = ()

    @axiom
    def normal_form_idempotence(
            cls, terms: Reducible[Self]) -> AbstractEquation:
        """ A normal form is its own normal form. """
        normal_form = terms[0].normal_form()
        return AbstractEquation(normal_form.normal_form(), normal_form)

    @axiom
    def normal_form_typing(cls, terms: Reducible[Self]) -> AbstractEquation:
        """ Beta reduction preserves the type of a term. """
        return AbstractEquation(terms[0].normal_form().cod, terms[0].cod)

    @axiom
    def normal_form_confluence(
            cls, terms: Reducible[Self]) -> AbstractEquation:
        """
        Every reduction strategy reaches the same normal form, up to the
        names of its bound variables.
        """
        return AlphaEquation(*(
            terms[0].normal_form(strategy=strategy)
            for strategy in cls.reduction_strategies))


class TermBase(Sortable, Serialisable, AlphaEquivalence):
    """
    A term in the internal language of biclosed categories, an
    :class:`~discopy.testable.Equivalence` up to the names of its bound
    variables, see :meth:`alpha_eq`. A term is not a diagram: it evaluates to
    one, see :meth:`eval`, by a :class:`Functor` that sends each constant to
    a diagram.

    Attributes:
        dom (Ty): The tensor of the types for each free variable.
        cod (Ty): The type of a term, i.e. the codomain of its morphism.
        freevars (Ty): The list of free variables.
        functor (Functor): The functor to evaluate the term, ``id`` by default.

    Note
    ----
    Constant terms can be instantiated from any diagram, if the domain is not
    empty (i.e. the diagram is a process not a state) then the constant is a
    given a function type with the argument coming either the left or right:

    >>> X, Y = map(Ty, "XY")
    >>> x, f, g = X("x"), (X >> Y)("f"), (Y << X)("g")

    Terms can be the :class:`Application` of a function to an argument from its
    left ``>>`` or right ``<<`` with the type inferred automatically e.g.

    >>> xf, gx = x(f, left=True), g(x)
    >>> assert xf.cod == Y == gx.cod

    Applying a biclosed type to a function yields a :class:`Kappa`, the
    outermost abstraction of a term, which evaluates to a diagram with the
    variable as input, and a :class:`Lambda` inside another term, which
    evaluates to its currying, e.g.

    >>> f_, g_ = X(lambda y, left=True: y(f, left=True)), X(lambda y: g(y))
    >>> assert f_.cod == Y == g_.cod
    >>> f_, g_ = Ty()(lambda: f_), Ty()(lambda: g_)
    >>> assert f.cod == f_.cod == X >> Y and g.cod == g_.cod == Y << X

    Terms are required to be linear and planar, they are drawn as the diagram
    they evaluate to:

    >>> N, S = map(Ty, "NS")
    >>> Alice, loves, Bob = N("Alice"), ((N >> S) << N)("loves"), N("Bob")
    >>> Alice(loves(Bob), left=True).draw(
    ...     doctest="docs/_static/biclosed/alice-loves-bob.svg",
    ...     margins=(.3, 0), figsize=(5, 4))
    """
    dom: Ty
    cod: Ty
    freevars: list[Variable]
    functor: ClassVar[Functor] = Functor.id(Diagram)
    ob: ClassVar[type[Ty]] = Ty

    def __init__(self, name: str, dom: Ty, cod: Ty, data=None,
                 is_dagger: bool = False):
        self.name, self.dom, self.cod = name, dom, cod
        self.data, self.is_dagger = data, is_dagger

    def __str__(self):
        return str(self.name)

    def setoid(self):
        """
        Terms are equal when they are of the same class, with the same name,
        boundary and data, unless a term former says otherwise, e.g.
        :meth:`Application.setoid`.

        >>> X = Ty("X")
        >>> assert X("x") == X("x") != X("y") and X("x") != Variable("x", X)
        """
        return (factory_key(type(self)), self.name, self.dom, self.cod,
                self.is_dagger, self.data)

    def __eq__(self, other):
        return isinstance(other, TermBase) and self.setoid() == other.setoid()

    def __hash__(self):
        return hash(self.setoid())

    def to_tree(self) -> dict:
        """
        The tree of a term: its factory, name and type.

        >>> X = Ty("X")
        >>> assert X("x").to_tree()["name"] == "x"
        """
        tree = {"factory": factory_name(type(self)), "name": self.name,
                "dom": self.dom.to_tree(), "cod": self.cod.to_tree()}
        if self.is_dagger:
            tree["is_dagger"] = True
        if self.data is not None:
            tree["data"] = self.data
        return tree

    @abstractmethod
    def eval(self, functor: Functor | None = None) -> ClosedMonoidalCategory:
        """
        The evaluation of a :class:`Functor` on a term gives a morphism in its
        codomain. By default, this is the identity functor on the free biclosed
        category, i.e. terms are compiled to diagrams with constants as boxes.
        """

    @abstractmethod
    def map(self, functor: Functor, context: dict) -> "Term":
        """
        The image of a term under a :class:`Functor` whose codomain objects
        are biclosed types, i.e. a term in the codomain's internal language
        rather than a morphism.
        """

    def nested(self) -> Self:
        """
        The term as it is inside another one: itself, but for a
        :class:`Kappa`, which is the :class:`Lambda` of its variable there.

        >>> X = Ty("X")
        >>> assert X("x").nested() == X("x")
        """
        return self

    def inner(self) -> str:
        """
        The term as printed inside another one: as itself, but for a
        :class:`Lambda`, which prints under the kappa of no variable outside
        any other term and bare inside one.

        >>> X = Ty("X")
        >>> f, term = (X << (X << X))("f"), Ty()(lambda: X(lambda x: x))
        >>> assert str(term) == "Ty()(lambda: X(lambda x: x))"
        >>> assert term.inner() == "X(lambda x: x)"
        >>> print(f(term))
        (X << (X << X))('f')(X(lambda x: x))
        """
        return str(self)

    def draw(self, **kwargs):
        """ Draw the diagram of the term, see :meth:`eval`. """
        return self.eval().draw(**kwargs)

    def to_hypergraph(self):
        """
        The hypergraph of a term is that of its evaluation.

        >>> X, Y = map(Ty, "XY")
        >>> f, x = (Y << X)("f"), X("x")
        >>> assert f(x).to_hypergraph() == f(x).eval().to_hypergraph()
        """
        return self.eval().to_hypergraph()

    def then(self, other: "Term") -> "Term":
        """
        The composition of judgements ``self >> other``, also written
        ``other << self``: the output of ``self`` substituted for the one
        input of ``other``, its free variable or the variable of its
        :class:`Kappa`. It evaluates to ``self.eval() >> other.eval()`` in
        any closed category, though not always on the nose: a lambda of
        ``other`` curries the diagram of ``self`` with its own. The variable
        of a kappa ``self`` stays bound.

        Parameters:
            other : A term with one input, of the type of ``self``.

        Example
        -------
        >>> X, Y, Z = map(Ty, "XYZ")
        >>> f, g = (Y << X)("f"), (Z << Y)("g")
        >>> t, u = X(lambda x: f(x)), Y(lambda y: g(y))
        >>> print(t >> u)
        X(lambda x: (Z << Y)('g')((Y << X)('f')(x)))
        >>> assert t >> u == u << t
        >>> assert (t >> u).eval().normal_form()\\
        ...     == (t.eval() >> u.eval()).normal_form()
        """
        assert_isinstance(other, TermBase)
        inputs = other.freevars + (
            [other.var] if isinstance(other, Kappa) else [])
        if len(inputs) != 1 or inputs[0].cod != self.cod:
            raise AxiomError(messages.NOT_COMPOSABLE.format(
                self, other, self.cod, other.dom))
        output = self.body if isinstance(self, Kappa) else self
        body = other.body if isinstance(other, Kappa) else other
        functor = type(self.functor)(
            ob_map=lambda x: x, ar_map=lambda box: self.ob.Constant(
                box.name, box.cod, data=box.data, is_dagger=box.is_dagger),
            cod=self.functor.cod)
        result = body.map(functor, {inputs[0]: output.nested()})
        return self.ob.Kappa(self.var, result, self.left)\
            if isinstance(self, Kappa) else result

    def __rshift__(self, other):
        if not isinstance(other, TermBase):
            return NotImplemented
        return self.then(other)

    def __lshift__(self, other):
        if not isinstance(other, TermBase):
            return NotImplemented
        return other.then(self)

    def __call__(self, other, left=False):
        args = (other, self, left) if left else (self, other, left)
        return self.cod.Application(*args)

    @classmethod
    # pylint: disable-next=too-many-arguments,too-many-positional-arguments
    def generate(  # a shape, a naming and whether it takes constants
            cls, cod: Ty, choices: Sequence[int], types: Sequence[Ty],
            letters: Sequence[str], constants: bool = True) -> "Term":
        """
        Build a term of type ``cod`` from a sequence of ``choices``, one per
        node of the term, taking leaves once it runs out; the exponents of
        its applications are drawn from ``types`` and the variable bound at
        each level of binders is named by the letter at that level, so that
        the same choices under other letters give an alpha-equivalent term.
        Free variables are named ``v0, v1, ...`` and constants ``c0, c1, ...``,
        free variables taking the place of constants unless ``constants``.
        The term is planar and linear, as any term of a closed category is
        too, see :class:`Sampler` for the procedure.

        Example
        -------
        >>> X, Y = map(Ty, "XY")
        >>> term = TermBase.generate(Y << X, [8, 0, 0], [X], "xy")
        >>> print(term)
        Ty()(lambda: X(lambda x0: (Y << X)('c0')(x0)))
        >>> assert term.alpha_eq(
        ...     TermBase.generate(Y << X, [8, 0, 0], [X], "z"))
        """
        return Sampler(
            cls, iter(choices), types, letters, constants=constants).term(cod)

    @classmethod
    def shapes(cls, *, types=None, cod=None) -> st.SearchStrategy[tuple]:
        """
        Generate the arguments of :meth:`generate` but its letters: a type,
        the choices and the types the exponents are drawn from, so that one
        shape under several namings gives :class:`Renamed` terms.
        """
        from hypothesis import strategies as st

        types = cls.ob.strategy() if types is None else types
        cods = types if cod is None else st.just(cod)
        return st.tuples(
            cods,
            cls.choices(),
            st.lists(types, min_size=1, max_size=3))

    strategy = classmethod(AlphaEquivalence.strategy.__func__)

    @axiom
    def alpha_application(cls, terms: Renamed[Self]) -> AbstractEquation:
        """
        Alpha-equivalence is a congruence with respect to application: a
        function applied to alpha-equivalent arguments gives alpha-equivalent
        terms, and so do alpha-equivalent functions applied to an argument.
        """
        x = cls.ob(GENERATORS[0])
        f = ((x << x) << terms[0].cod)("f")
        a = x("a")  # pylint: disable=not-callable  # x is a Ty
        return AlphaEquation(*(f(term)(a) for term in terms))

    @axiom
    def alpha_abstraction(cls, terms: Renamed[Self]) -> AbstractEquation:
        """
        Alpha-equivalence is a congruence with respect to abstraction:
        binding a variable in alpha-equivalent bodies gives alpha-equivalent
        terms.
        """
        x = cls.ob(GENERATORS[0])
        f, w = ((x << x) << terms[0].cod)("f"), cls.ob.Variable("w", x)
        return AlphaEquation(*(
            cls.ob.Lambda(w, f(term)(w), False)
            for term in terms))

    @axiom
    def eval_functoriality(cls, term: Self) -> AbstractEquation:
        """
        Evaluation is the functor out of the free closed category: a term
        evaluated by a functor is the image of its diagram, here under the
        functor that doubles every wire, so that the exponential a lambda
        curries has more wires than its variable.
        """
        functor = type(cls.functor)(
            ob_map=lambda x: x @ x, ar_map=lambda box: box.ar.Box(
                box.name, functor(box.dom), functor(box.cod)),
            cod=cls.functor.cod)
        return Equation(term.eval(functor), functor(term.eval()))

    @axiom
    def kappa_currying(cls, term: Self) -> AbstractEquation:
        """
        The :class:`Lambda` and the :class:`Kappa` of a term are equal up to
        currying: the kappa keeps its variable as an input, the lambda it is
        inside another term curries it into an exponential.
        """
        x = cls.ob(GENERATORS[0])
        f, w = ((x << x) << term.cod)("f"), cls.ob.Variable("w", x)
        kappa = cls.ob.Kappa(w, f(term)(w), False)
        return Equation(
            kappa.nested().eval(), kappa.eval().curry(len(w.cod), True))


@Ty.factory
class Constant(TermBase):
    """
    A constant term with a string as name and a :class:`Ty`, i.e. a term with
    no free variable: ``X("x")`` is a constant of type ``X`` and
    ``(X >> Y)("f")`` a function constant, applied to an argument by
    :class:`Application`. Under the identity functor it is a box with the
    empty domain, i.e. a state of its type; any other :class:`Functor`
    interprets it through its :code:`ar_map`.

    Attributes:
        name (str): The name of the constant.
        cod (Ty): The type of the constant.
    """
    serialised_attrs = ("name", "cod", "*", "is_dagger", "data")

    def __init__(self, name: str, cod: Ty, **kwargs):
        super().__init__(name, dom=self.ob.id(cod.dom), cod=cod, **kwargs)
        self.freevars = []

    @classmethod
    def from_tree(cls, tree):
        kwargs = {k: tree[k] for k in ("data", "is_dagger") if k in tree}
        return cls(tree["name"], from_tree(tree["cod"]), **kwargs)

    @property
    def constants(self):
        return [self]

    def atoms(self) -> list:
        """ A constant prints as its type called on its name: its atoms. """
        return self.cod.atoms()

    @property
    def box(self) -> monoidal.Box:
        """
        The box the constant stands for, a state of its type: what a
        :class:`Functor` maps, keyed in its :code:`ar_map`.

        >>> X = Ty("X")
        >>> assert X("x").box == Box("x", Ty(), X)
        """
        return self.functor.cod.Box(
            self.name, self.cod[:0], self.cod,
            data=self.data, is_dagger=self.is_dagger)

    def eval(self, functor=None):
        """
        The image of the constant under a functor: the image of its
        :attr:`box`, the box itself under the identity functor.

        >>> X = Ty("X")
        >>> assert X("x").eval() == X("x").box
        """
        return (functor or self.functor)(self.box)

    def map(self, functor, context):
        """
        The image of the constant: its image in the dictionary of the
        functor, or the constant of the same name, data and dagger and the
        image of its type, as a functor sends a box missing from it to its
        namesake, see :meth:`cat.Functor.default`.

        >>> X, Y = map(Ty, "XY")
        >>> assert Functor({X: Y}, {})(X("c")) == Y("c")
        """
        if isinstance(functor.ar_map.mapping, Mapping)\
                and self.box not in functor.ar_map.mapping:
            cod = functor(self.cod)
            return cod.Constant(
                self.name, cod, data=self.data, is_dagger=self.is_dagger)
        image = functor.ar_map[self.box]
        return image.nested() if isinstance(image, TermBase) else image

    def __repr__(self):
        data = "" if self.data is None else f", data={self.data!r}"
        dagger = ", is_dagger=True" if self.is_dagger else ""
        return factory_name(type(self))\
            + f"({self.name!r}, {self.cod!r}{data}{dagger})"

    def __str__(self):
        return f"{self.cod!s}({self.name!r})"


@Ty.factory
class Variable(TermBase):
    """
    A variable with a string as name and a :class:`Ty`.

    Attributes:
        name (str): The name of the variable
        cod (Ty): The type of the variable.
    """
    serialised_attrs = ("name", "cod")

    def __init__(self, name: str, cod: Ty):
        cod = self.functor.cod.ob.cast(cod)
        super().__init__(name, dom=cod, cod=cod)
        self.freevars = [self]

    @classmethod
    def from_tree(cls, tree):
        return cls(tree["name"], from_tree(tree["cod"]))

    def eval(self, functor=None):
        functor = functor or self.functor
        return functor.cod.id(functor(self.cod))

    def map(self, functor, context):
        return context[self]

    @property
    def constants(self):
        return []

    def atoms(self) -> list[Variable]:
        """ A variable prints as its bare name, it is its own atom. """
        return [self]

    alpha_eq_under = cat.Variable.alpha_eq_under
    fresh = classmethod(cat.Variable.fresh.__func__)
    __repr__ = Constant.__repr__


@Ty.factory
class Application(TermBase):
    """
    The application either ``function(argument)`` of a term ``function`` of
    type ``Y << X`` to a term ``argument`` of type ``X`` or
    ``argument(function, left=True)`` of a term ``argument`` of type ``X`` fed
    as input to a term ``function`` of type ``X >> Y``.

    Attributes:
        function (Term): The function being applied.
        argument (Term): The argument to which the function is applied.
        left (bool): Whether the argument comes in from the left or right.
    """
    serialised_attrs = ("function", "argument", "left")

    def __init__(
            self, function: TermBase, argument: TermBase, left: bool = False):
        assert_isinstance(function, TermBase)
        assert_isinstance(argument, TermBase)
        function, argument = function.nested(), argument.nested()
        if not function.cod.is_exp:
            raise TypeError(
                messages.NOT_EXPONENTIAL.format(function, function.cod))
        self.function, self.argument, self.left = function, argument, left
        if function.cod.exponent != argument.cod:
            raise ValueError(
                f"Expected {function.cod.exponent}, got {argument.cod}")
        cod = function.cod.base
        fname, xname = function.inner(), argument.inner()
        name = f"{xname}({fname}, left=True)" if left else f"{fname}({xname})"
        dom = self.__check_dom__(function, argument, left)
        super().__init__(name, dom, cod)

    def __check_dom__(self, func, args, left):
        assert_isinstance(func.cod.inside[0], Under if left else Over)
        if set(func.freevars).intersection(args.freevars):
            raise ValueError("Expected disjoint free variables.")
        self.freevars = args.freevars + func.freevars if self.left\
            else func.freevars + args.freevars
        return args.dom @ func.dom if left else func.dom @ args.dom

    def eval(self, functor=None):
        functor = functor or self.functor
        func = self.function.eval(functor=functor)
        args = self.argument.eval(functor=functor)
        base, exponent = self.function.cod.base, self.function.cod.exponent
        ev = functor.cod.ev(
            functor(base), functor(exponent), left=not self.left)
        return args @ func >> ev if self.left else func @ args >> ev

    def map(self, functor, context):
        return functor.cod.ob.Application(
            functor.map_term(self.function, context),
            functor.map_term(self.argument, context), self.left)

    @staticmethod
    def subtrees(tree):
        """
        The trees of the function and the argument of an application, read
        from the keys ``func`` and ``args`` of a tree from before they were
        spelled out.
        """
        return tuple(map(from_tree, (
            tree.get("function", tree.get("func")),
            tree.get("argument", tree.get("args")))))

    @classmethod
    def from_tree(cls, tree):
        return cls(*cls.subtrees(tree), left=tree["left"])

    def setoid(self):
        """
        Applications are equal when their functions, arguments and sides
        are, rather than when they print the same between the same types:
        a closed constant prints as its bare name, whatever its type.
        """
        return factory_key(type(self)), self.function, self.argument, self.left

    @property
    def constants(self):
        return self.argument.constants + self.function.constants if self.left\
            else self.function.constants + self.argument.constants

    def atoms(self) -> list:
        """ The atoms of an application: those of its function and args. """
        return self.function.atoms() + self.argument.atoms()

    def alpha_eq_under(self, scopes, others, depth=0):
        """ Applications on one side, functions and arguments alike. """
        if any(type(other) is not type(self) or other.left != self.left
               for other in others):
            return False
        return self.function.alpha_eq_under(
            scopes, [other.function for other in others], depth)\
            and self.argument.alpha_eq_under(
                scopes, [other.argument for other in others], depth)

    def __repr__(self):
        func, arg = repr(self.function), repr(self.argument)
        left = ", left=True" if self.left else ""
        return factory_name(type(self)) + f"({func}, {arg}{left})"

    def to_tree(self):
        return dict(factory=factory_name(type(self)),
                    function=self.function.to_tree(),
                    argument=self.argument.to_tree(), left=self.left)


@Ty.factory
class Lambda(TermBase):
    """
    The lambda abstraction of the variable of one side of a term: it
    evaluates to the currying of its body, a diagram whose codomain is an
    exponential.

    Parameters:
        var : The variable to bind, the last one of the body or the first
            one when ``left``.
        body : The term in which it is bound.
        left : Whether to bind the first variable, giving ``X >> Y``.

    Note
    ----
    Applying a type to a Python function gives the :class:`Kappa` of its
    variable, which is a lambda inside another term: outside any, a lambda
    prints under the kappa of no variable, see :meth:`Ty.__call__`.

    Example
    -------
    >>> X, Y = map(Ty, "XY")
    >>> term = Ty()(lambda: X(lambda x: (Y << X)("f")(x)))
    >>> assert isinstance(term, Lambda) and term.cod == Y << X
    >>> assert term.eval() == (Box("f", Ty(), Y << X) @ X >> Eval(Y << X))\\
    ...     .curry()
    >>> print(term)
    Ty()(lambda: X(lambda x: (Y << X)('f')(x)))
    """
    serialised_attrs = ("var", "body", "left")
    var: Variable
    body: TermBase
    left: bool = False

    def __init__(self, var: Variable, body: TermBase, left: bool = False):
        body = body.nested()
        self.var, self.body, self.left = var, body, left
        left_str = ", left=True" if left else ""
        name = f"{var.cod}(lambda {var.name}{left_str}: {body.inner()})"
        cod = var.cod >> body.cod if left else body.cod << var.cod
        dom = self.__check_dom__()
        super().__init__(name, dom, cod)

    def __str__(self):
        return f"{self.var.cod[:0]}(lambda: {self.name})"

    def inner(self):
        """
        A lambda prints bare inside another term.

        >>> X = Ty("X")
        >>> assert Ty()(lambda: X(lambda x: x)).inner() == "X(lambda x: x)"
        """
        return str(self.name)

    def __check_dom__(self):
        body_freevars = self.body.freevars
        if body_freevars.count(self.var) != 1:
            raise ValueError("Expected variable to occur exactly once.")
        index = body_freevars.index(self.var)
        if self.left and index != 0:
            raise ValueError("Expected abstraction of left-most variable.")
        if not self.left and index != len(body_freevars) - 1:
            raise ValueError("Expected abstraction of right-most variable.")
        self.freevars = body_freevars[1:] if self.left else body_freevars[:-1]
        n = len(self.var.cod)
        return self.body.dom[n:] if self.left\
            else self.body.dom[:len(self.body.dom) - n]

    def eval(self, functor=None):
        functor = functor or self.functor
        return functor.cod.curry(
            self.body.eval(functor),  # ty: ignore[invalid-argument-type]
            len(functor(self.var.cod)), not self.left)

    def map(self, functor, context):
        context = {key: value for key, value in context.items()
                   if key != self.var}
        variable = functor.map_variable(self.var, context)
        context[self.var] = variable
        return functor.cod.ob.Lambda(
            variable, functor.map_term(self.body, context), self.left)

    def setoid(self):
        """
        Abstractions are equal when their variables, bodies and sides are,
        see :meth:`Application.setoid`.
        """
        return factory_key(type(self)), self.var, self.body, self.left

    @property
    def constants(self):
        return self.body.constants

    def atoms(self) -> list:
        """
        The atoms of an abstraction: those of the type of its variable and
        of its body but the variable, which the lambda it prints binds.
        """
        return self.var.cod.atoms() + [
            atom for atom in self.body.atoms() if atom != self.var]

    def alpha_eq_under(self, scopes, others, depth=0):
        """ Binders of one type on one side, bodies alike one level down. """
        if any(type(other) is not type(self)
               or (other.left, other.var.cod) != (self.left, self.var.cod)
               for other in others):
            return False
        terms = (self, *others)
        return self.alpha_eq_bound(
            scopes, [term.body for term in terms],
            [[term.var] for term in terms], depth)

    def __repr__(self):
        var, body = repr(self.var), repr(self.body)
        left = ", left=True" if self.left else ""
        return factory_name(type(self)) + f"({var}, {body}{left})"

    def to_tree(self):
        return dict(factory=factory_name(type(self)), var=self.var.to_tree(),
                    body=self.body.to_tree(), left=self.left)

    @classmethod
    def from_tree(cls, tree):
        return cls(*map(from_tree, (tree["var"], tree["body"])),
                   left=tree["left"])


@Ty.factory
class Kappa(Lambda):
    """
    The kappa abstraction of the variable of one side of a term, the
    outermost abstraction of a term: the variable stays an input, so that
    it evaluates to the diagram of its body, from :attr:`dom`, the types of
    its free variables and of the bound one on its side, to :attr:`cod`,
    the codomain of the body.
    Inside another term, it is the :class:`Lambda` of its variable, see
    :meth:`nested`, which evaluates to the currying of the same diagram.

    Parameters:
        var : The variable to bind, the last one of the body or the first
            one when ``left``.
        body : The term in which it is bound.
        left : Whether to bind the first variable.

    Example
    -------
    >>> X, Y = map(Ty, "XY")
    >>> f = (Y << X)("f")
    >>> term = X(lambda x: f(x))
    >>> assert isinstance(term, Kappa) and term.cod == Y
    >>> assert term.eval() == Box("f", Ty(), Y << X) @ X >> Eval(Y << X)
    >>> assert X(lambda x: x).eval() == Diagram.id(X)
    >>> assert term.nested() == Ty()(lambda: term)\\
    ...     == Lambda(term.var, f(term.var))
    >>> assert term.nested().eval() == term.eval().curry()
    """
    def __init__(self, var: Variable, body: TermBase, left: bool = False):
        super().__init__(var, body, left)
        self.dom, self.cod = self.body.dom, self.body.cod

    def __str__(self):
        return str(self.name)

    def eval(self, functor=None):
        return self.body.eval(functor or self.functor)

    def nested(self):
        return self.var.cod.Lambda(self.var, self.body, self.left)

    def map(self, functor, context):
        nested = self.nested().map(functor, context)
        return functor.cod.ob.Kappa(
            nested.var, nested.body, nested.left)


type Term = Constant | Variable | Application | Lambda


@dataclass
class Sampler:
    """
    Samples a term from a sequence of choices, one per node, taking leaves
    once it runs out, see :meth:`TermBase.generate`.

    The term is planar and linear: the free variables of each subterm open
    with a prefix and close with a suffix of the bound variables in scope,
    with extra free ones in between or not, its :class:`Constraints`, which
    an application :meth:`splits` between its function and its argument and
    an :meth:`abstraction` extends with the variable it binds; a subterm that
    cannot be a leaf is a :meth:`spine`, a constant applied to the bound
    variables in order. The options of a choice are closures calling the
    method that builds the node with its arguments spelt out, so that the
    recursion runs in Python frames, as deep as the recursion limit allows:
    :func:`functools.partial`, or a call through ``*args``, goes through C
    at every level and overflows its stack a few thousand nodes deep.

    Parameters:
        category : The class of terms to sample.
        choices : The choices left, consumed one per node.
        types : The types the exponents of applications are drawn from.
        letters : The letters naming the bound variables, one per level.
        counter : The numbers of the free variables and constants built.
        linear : Whether each bound variable occurs exactly once, in the
            order of the binders, as :mod:`biclosed` requires; a term of
            :mod:`~discopy.closed` may use one any number of times.
        constants : Whether a leaf or the head of a spine may be a
            constant, else a free variable, so that beta reduction reads a
            variable at every head, see :class:`Reducible`.

    Example
    -------
    >>> X, Y = map(Ty, "XY")
    >>> sampler = Sampler(TermBase, iter([]), [X], "x")
    >>> print(sampler.spine(Y, (Variable("x0", X), )))
    (Y << X)('c0')(x0)
    >>> print(sampler.term(Y << X))
    (Y << X)('c1')
    """
    category: type[TermBase]
    choices: Iterator[int]
    types: Sequence[Ty]
    letters: Sequence[str]
    counter: Iterator[int] = field(default_factory=count)
    linear: bool = True
    constants: bool = True

    def choose(self, options: Sequence):
        """ Pick an option by the next choice, the first when they ran out. """
        return options[next(self.choices, 0) % len(options)]

    def constant(self, cod: Ty) -> Constant | Variable:
        """ A fresh constant of a given type, if the sampler takes any. """
        if not self.constants:
            return self.variable(cod)
        return self.category.ob.Constant(
            f"c{next(self.counter)}", cod)

    def variable(self, cod: Ty) -> Variable:
        """ A fresh free variable of a given type. """
        return self.category.ob.Variable(
            f"v{next(self.counter)}", cod)

    def bound(self, level: int, cod: Ty) -> Variable:
        """ The variable bound at a given level, named by its letter. """
        letter = self.letters[level % len(self.letters)]
        return self.category.ob.Variable(f"{letter}{level}", cod)

    def spine(self, cod: Ty, bound: tuple[Variable, ...]) -> Term:
        """ A fresh constant applied to the bound variables in order. """
        function_type = cod
        for variable in reversed(bound):
            function_type = function_type << variable.cod
        result = self.constant(function_type)
        for variable in bound:
            result = self.category.ob.Application(
                result, variable, False)
        return result

    @staticmethod
    def leaf(variable: Variable) -> Callable[[], Variable]:
        """ The option of a bound variable as a leaf. """
        return lambda: variable

    def leaves(self, cod: Ty, bound: tuple[Variable, ...],
               extra: bool) -> list[Callable[[], Term]]:
        """
        The leaves allowed: a constant or, if ``extra``, a free variable
        when no variable is bound, and the bound variables of the type; a
        linear term takes the only bound variable and nothing else.
        """
        result = []
        if not bound or not self.linear:
            result.append(lambda: self.constant(cod))
        if (not bound or not self.linear) and extra:
            result.append(lambda: self.variable(cod))
        if not self.linear or len(bound) == 1:
            result += [self.leaf(variable)
                       for variable in bound if variable.cod == cod]
        return result

    def splits(self, constraints: Constraints
               ) -> list[tuple[Constraints, Constraints]]:
        """
        The ways of splitting the constraints between two subterms in
        sequence: at a bound variable of the prefix, among the extras or at
        a bound variable of the suffix, each a pair of constraints; a term
        that need not be linear passes every bound variable to both.
        """
        if not self.linear:
            return [(constraints, constraints)]
        prefix, suffix = constraints.prefix, constraints.suffix
        result = [(
            replace(constraints, prefix=prefix[:i], suffix=(), extra=False),
            replace(constraints, prefix=prefix[i:]))
            for i in range(len(prefix) + 1)]
        result += [(
            replace(constraints, suffix=()),
            replace(constraints, prefix=()))] if constraints.extra else []
        result += [(
            replace(constraints, suffix=suffix[:j]),
            replace(constraints, prefix=(), suffix=suffix[j:], extra=False))
            for j in range(len(suffix) + 1)]
        return result

    def application(self, cod: Ty, first: Constraints, second: Constraints,
                    left: bool) -> Application:
        """
        A function applied to an argument of an exponent drawn from the
        types, ``first`` the constraints of whichever comes first in the
        free variables: the function, or the argument if ``left``.
        """
        exponent = self.choose(self.types)
        if left:
            args = self.term(exponent, first)
            func = self.term(exponent >> cod, second)
            return self.category.ob.Application(func, args, True)
        func = self.term(cod << exponent, first)
        args = self.term(exponent, second)
        return self.category.ob.Application(func, args, False)

    def applications(self, cod: Ty, constraints: Constraints
                     ) -> list[Callable[[], Term]]:
        """ The applications allowed, one per split and side. """
        return [self.split(cod, first, second, left)
                for first, second in self.splits(constraints)
                for left in (False, True)]

    def split(self, cod: Ty, first: Constraints, second: Constraints,
              left: bool) -> Callable[[], Application]:
        """ The option of an application with its constraints split. """
        return lambda: self.application(cod, first, second, left)

    def abstraction(self, cod: Ty, constraints: Constraints) -> Lambda:
        """
        The abstraction of the variable bound at this level, first in the
        free variables of the body when the type is a left exponential and
        last otherwise.
        """
        left = cod.is_under
        var = self.bound(constraints.level, cod.exponent)
        opening, closing = ((var, *constraints.prefix), constraints.suffix)\
            if left else (constraints.prefix, (*constraints.suffix, var))
        body = self.term(cod.base, replace(
            constraints, prefix=opening, suffix=closing,
            level=constraints.level + 1))
        return self.category.ob.Lambda(var, body, left)

    def term(self, cod: Ty, constraints: "Constraints | None" = None) -> Term:
        """
        A term of a given type under the constraints, none by default: a
        leaf when the choices ran out, or the spine when none fits, else the
        option the next choice picks among the leaves, the applications and
        the abstraction if the type is an exponential.
        """
        constraints = Constraints() if constraints is None else constraints
        bound = constraints.variables
        options = self.leaves(cod, bound, constraints.extra)
        choice = next(self.choices, None)
        if choice is None:
            return options[0]() if options else self.spine(cod, bound)
        options += self.applications(cod, constraints)
        if cod.is_exp:
            options.append(lambda: self.abstraction(cod, constraints))
        return options[choice % len(options)]()


@dataclass(frozen=True)
class Constraints:
    """
    The constraints on a subterm of a :class:`Sampler`: its free variables
    open with a ``prefix`` and close with a ``suffix`` of the bound
    variables in scope, with ``extra`` free ones in between or not, and its
    binders are named from ``level``.

    Example
    -------
    >>> X = Ty("X")
    >>> x = Variable("x0", X)
    >>> assert Constraints((x, )).variables == (x, ) and Constraints().extra
    """
    prefix: tuple[Variable, ...] = ()
    suffix: tuple[Variable, ...] = ()
    extra: bool = True
    level: int = 0

    @property
    def variables(self) -> tuple[Variable, ...]:
        """ The bound variables in scope, the prefix then the suffix. """
        return self.prefix + self.suffix


@Diagram.extend
class Equation(monoidal.Equation):
    """ The :class:`monoidal.Equation` of biclosed diagrams. """


class AlphaEquation(cat.AlphaEquation):
    """
    An equation between terms which holds when they are
    alpha-equivalent, see :meth:`~discopy.cat.AlphaEquivalence.alpha_eq`.

    Example
    -------
    >>> X, Y = map(Ty, "XY")
    >>> f = (Y << X)("f")
    >>> assert AlphaEquation(X(lambda x: f(x)), X(lambda y: f(y)))
    >>> assert not AlphaEquation(f(Variable("x", X)), f(Variable("y", X)))
    """


TermBase.Equation = AlphaEquation

__getattr__ = deprecated_alias(__name__, {"Ob": "Wire"})


Bubble = Diagram.Box.from_args


export(__name__)
