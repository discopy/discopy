# -*- coding: utf-8 -*-

"""
The free linear category, i.e. a monoidal category with a bang: a comonad
``!`` whose objects are comonoids, central and lax monoidal, see
:class:`~discopy.abc.LinearCategory`. The comonad, its :class:`Bang`,
:class:`Dereliction` and :class:`Digging`, are those of
:mod:`linear.cat <discopy.linear.cat>`; this module adds what uses the tensor,
the :class:`Contraction` and :class:`Weakening` of the comonoid on a banged
object, the :class:`Laxator` and the :class:`Exchange`, which makes a banged
object central and needs no symmetry.

Summary
-------

.. autosummary::
    :template: class.rst
    :nosignatures:
    :toctree:

    Ty
    BangOb
    Diagram
    Box
    Sum
    Bang
    Structural
    Dereliction
    Digging
    Contraction
    Weakening
    Exchange
    Laxator
    Functor
    TermBase
    Variable
    Constant
    Application
    Kappa
    Let

Example
-------
The translation of the non-linear term ``lambda x: (f(x), f(x))`` banged its
argument: it copies ``!x`` by contraction and reads each copy once by
dereliction, after the bang of ``f``.

>>> X, Y = map(Ty, "XY")
>>> f = Box("f", X, Y)
>>> twice = f.bang() >> Contraction(Y) >> Dereliction(Y) @ Dereliction(Y)
>>> assert twice.dom == X.bang() and twice.cod == Y @ Y
>>> twice.draw(doctest="docs/_static/linear/twice.svg")

.. image:: /_static/linear/twice.svg
    :align: center

A :class:`Functor` into a category without a bang, e.g.
:class:`~discopy.tensor.Diagram`, sends banged wires and boxes through its
``ob_map`` and ``ar_map``, e.g. ``!x`` to a Fock space and ``f.bang()`` to
the second quantisation of ``f``, see the notebook
:doc:`/notebooks/photonic/linear_logic`.
"""

from __future__ import annotations

from typing import ClassVar, Self

from discopy import monoidal, messages
from discopy.abc import (
    LinearCategory, MonoidalCategory)
from discopy.cat import category
from discopy.linear import cat
from discopy.testable import Factory
from discopy.utils import (
    export, AxiomError, assert_isinstance, get_origin, latex_factor)


@category
class Ty(monoidal.Ty):
    """
    A type with a bang, a monoidal type whose wires may be
    :class:`BangOb`. Applied to a Python function it is a :class:`Kappa`
    of the terms of its :attr:`TermBase`, which binds its variables in
    a linear category even when the body has no box, e.g. weakens a banged
    variable it does not use.

    Example
    -------
    >>> X = Ty("X")
    >>> term = (X.bang() @ X)(lambda a, b: b)
    >>> assert isinstance(term, Kappa)
    >>> assert term.eval() == Weakening(X) @ X
    >>> assert eval(str(term)) == term
    """
    Bang: ClassVar[type[BangOb]]
    TermBase: ClassVar[type["TermBase"]]
    __call__ = monoidal.Ty.__call__  # before that of a closed type

    def bang(self) -> Self:
        """
        The bang of a type, a single wire :class:`BangOb` holding it: the
        bang is lax monoidal, ``!(x @ y)`` is one wire and not ``!x @ !y``.

        Example
        -------
        >>> X, Y = map(Ty, "XY")
        >>> assert X.bang() == Ty(BangOb(X)) != Ty(BangOb(X @ Y))
        >>> assert (X @ Y).bang() != X.bang() @ Y.bang()
        >>> assert str(X.bang()) == "X.bang()"
        >>> assert eval(str((X @ Y).bang().bang())) == (X @ Y).bang().bang()
        """
        return type(self)(self.Bang(self))


class BangOb(cat.BangOb, monoidal.Wire):
    """
    The bang ``!x`` of a type ``x``, a wire of its own holding it, the way an
    :class:`Exp` holds its base and exponent.

    Parameters:
        arg : The type to bang.

    Example
    -------
    >>> from discopy import linear
    >>> X, Y = map(Ty, "XY")
    >>> assert Ty(BangOb(X @ Y)) == (X @ Y).bang()
    >>> assert eval(repr(BangOb(X))) == BangOb(X)
    >>> assert BangOb(X @ Y).drawing_name == "!(X @ Y)"
    """
    ob = Ty

    def __str__(self):
        arg = str(self.arg) if len(self.arg) == 1 else f"({self.arg})"
        return arg + ".bang()"

    @property
    def drawing_name(self) -> str:
        """ The label of a banged wire, e.g. ``!x`` or ``!(x @ y)``. """
        arg = self.arg.to_drawing()
        return "!" + (str(arg) if len(arg) == 1 else f"({arg})")

    def to_latex(self) -> str:
        """
        The bang as LaTeX mathematics, e.g. ``!(X \\otimes Y)``.

        >>> X, Y = map(Ty, "XY")
        >>> print(BangOb(X).to_latex(), BangOb(X @ Y).to_latex())
        !X !(X \\otimes Y)
        """
        return "!" + latex_factor(self.arg.to_latex())

    def atoms(self) -> list:
        """ The atoms of a bang: those of the type it holds. """
        return self.arg.atoms()

    def dagger(self) -> BangOb:
        """ A banged wire is its own dagger, as it has no colour. """
        return self


Ty.declare(Factory(BangOb), "Bang")


@category
class Diagram(monoidal.Diagram, cat.Arrow, LinearCategory):
    """
    A diagram in the free linear category: a monoidal diagram with
    :class:`Bang` bubbles and the :class:`Dereliction`, :class:`Digging`,
    :class:`Contraction`, :class:`Weakening`, :class:`Exchange` and
    :class:`Laxator` boxes, see :class:`~discopy.abc.LinearCategory`.

    Parameters:
        inside(Layer) : The layers inside the diagram.
        dom (Ty) : The domain of the diagram, i.e. its input.
        cod (Ty) : The codomain of the diagram, i.e. its output.
    """
    Box: ClassVar[type["monoidal.Box"]]
    Sum: ClassVar[type["monoidal.Sum"]]
    Functor: ClassVar[type["Functor"]]
    Bang: ClassVar[type["Bang"]]
    Dereliction: ClassVar[type["Dereliction"]]
    Digging: ClassVar[type["Digging"]]
    Contraction: ClassVar[type["Contraction"]]
    Weakening: ClassVar[type["Weakening"]]
    Exchange: ClassVar[type["Exchange"]]
    Laxator: ClassVar[type["Laxator"]]

    ob = Ty

    @classmethod
    def contraction(cls, x: Ty) -> "Contraction":
        """ Wrapper around :class:`Contraction`. """
        return cls.Contraction(x)

    @classmethod
    def weakening(cls, x: Ty) -> "Weakening":
        """ Wrapper around :class:`Weakening`. """
        return cls.Weakening(x)

    @classmethod
    def exchange(cls, x: Ty, y: Ty, is_dagger: bool = False) -> "Exchange":
        """ Wrapper around :class:`Exchange`. """
        return cls.Exchange(x, y, is_dagger)

    @classmethod
    def laxator(cls, x: Ty | None = None, y: Ty | None = None) -> "Laxator":
        """ Wrapper around :class:`Laxator`. """
        return cls.Laxator(x, y)

    @classmethod
    def copy(cls, x: Ty, n: int = 2) -> Diagram:
        """
        The ``n`` copies of a banged wire ``!y``, by :class:`Contraction`, so
        that a term language sharing its variables with ``cod.copy`` and
        ``cod.discard``, e.g. :class:`~discopy.closed.copydiscard.TermBase`,
        copies only what linear logic lets it copy.

        Parameters:
            x : The banged wire to copy.
            n : The number of copies.

        Example
        -------
        >>> Y = Ty("Y")
        >>> assert Diagram.copy(Y.bang(), 3) == Contraction(Y)\\
        ...     >> Y.bang() @ Contraction(Y)
        >>> assert Diagram.copy(Y.bang(), 0) == Weakening(Y)
        >>> Diagram.copy(Y.bang(), -1)
        Traceback (most recent call last):
        ...
        ValueError: Expected a number of copies, got -1.
        >>> Diagram.copy(Y)
        Traceback (most recent call last):
        ...
        discopy.utils.AxiomError: Y is not banged: ...
        """
        if len(x) != 1 or not isinstance(x.inside[0], BangOb):
            raise AxiomError(messages.NOT_BANGED.format(x))
        if n < 0:
            raise ValueError(messages.NEGATIVE_COPIES.format(n))
        arg = x.inside[0].arg
        if not n:
            return cls.weakening(arg)
        result = cls.id(x)
        for i in range(n - 1):
            result = result >> x ** i @ cls.contraction(arg)
        return result

    @classmethod
    def discard(cls, x: Ty) -> Diagram:
        """
        The discard of a tensor of banged wires, by :class:`Weakening`.

        Parameters:
            x : The banged wires to discard.

        Example
        -------
        >>> Y, Z = map(Ty, "YZ")
        >>> assert Diagram.discard(Y.bang() @ Z.bang())\\
        ...     == Weakening(Y) @ Weakening(Z)
        """
        return cls.id(x[:0]).tensor(*(
            cls.copy(x[i:i + 1], 0) for i in range(len(x))))

    @classmethod
    def wiring(cls, wiring: list[int], dom: Ty) -> Diagram:
        """
        The wiring of a type to the wires at the given indices, where only a
        banged wire is copied, discarded or moved: the copies of each banged
        wire by :meth:`copy`, then the exchanges that bring each copy where
        it is read. A wire that is not banged is read once and in order.

        Parameters:
            wiring : The index of the input each output reads.
            dom : The type of the inputs.

        Example
        -------
        >>> X, Y = map(Ty, "XY")
        >>> assert Diagram.wiring([0, 1, 0], X.bang() @ Y)\\
        ...     == Contraction(X) @ Y >> X.bang() @ Exchange(X, Y)
        >>> Diagram.wiring([1, 0], X @ Y)
        Traceback (most recent call last):
        ...
        discopy.utils.AxiomError: X @ Y is not banged: ...
        """
        if any(not 0 <= i < len(dom) for i in wiring):
            raise ValueError(messages.WIRING_OUT_OF_RANGE.format(dom, wiring))
        wires = [dom[i:i + 1] for i in range(len(dom))]
        banged = [isinstance(wire.inside[0], BangOb) for wire in wires]
        counts = [wiring.count(i) for i in range(len(dom))]
        if any(n != 1 and not b for n, b in zip(counts, banged)):
            raise AxiomError(messages.NOT_BANGED.format(dom))
        result = cls.id(dom[:0]).tensor(*(
            cls.copy(wire, n) if b else cls.id(wire)
            for wire, n, b in zip(wires, counts, banged)))
        targets = {i: [j for j, k in enumerate(wiring) if k == i]
                   for i in range(len(dom))}
        order = [j for i in range(len(dom)) for j in targets[i]]
        types = [wires[wiring[j]] for j in order]
        for _ in order:
            for i in range(len(order) - 1):
                if order[i] < order[i + 1]:
                    continue
                left, right = types[i], types[i + 1]
                result = result >> dom[:0].tensor(*types[:i])\
                    @ cls.crossing(left, right)\
                    @ dom[:0].tensor(*types[i + 2:])
                order[i], order[i + 1] = order[i + 1], order[i]
                types[i], types[i + 1] = right, left
        return result

    @classmethod
    def crossing(cls, left: Ty, right: Ty) -> Diagram:
        """
        The crossing of two adjacent wires that :meth:`wiring` moves past
        each other, an :meth:`exchange` of the banged one: two wires that are
        not banged do not cross.

        Parameters:
            left : The wire on the left.
            right : The wire on the right.
        """
        if isinstance(left.inside[0], BangOb):
            return cls.exchange(left.inside[0].arg, right)
        if isinstance(right.inside[0], BangOb):
            return cls.exchange(right.inside[0].arg, left, True)
        raise AxiomError(messages.NOT_BANGED.format(left @ right))

    def __call__(self, *arguments: TermBase) -> TermBase:
        """
        A box called on terms is its :class:`Constant` applied to them, so
        that a term is written with the boxes it calls, e.g. ``f.bang()(x)``.

        Example
        -------
        >>> X, Y = map(Ty, "XY")
        >>> f = Box("f", X, Y)
        >>> print(X.bang()(lambda a: Dereliction(Y)(f.bang()(a))))
        X.bang()(lambda a: Dereliction(Y)((f).bang()(a)))
        """
        return self.TermBase.Constant(self)(*arguments)


@Diagram.extend
class Bang(cat.Bang, Diagram.Box):
    """
    The bang ``!f : !x -> !y`` of a diagram ``f : x -> y``, a box with ``f``
    as its arg, drawn with an exclamation mark.

    Parameters:
        arg : The diagram to bang.

    Example
    -------
    >>> from discopy import linear
    >>> X, Y = map(Ty, "XY")
    >>> f = Box("f", X, Y)
    >>> assert Bang(f).dom == X.bang() and Bang(f).cod == Y.bang()
    >>> assert eval(repr(Bang(f))) == Bang(f) and eval(str(Bang(f))) == Bang(f)

    The promotion of !L*, from ``!x -> y`` to ``!x -> !y``, is the digging
    followed by the bang:

    >>> g = Box("g", X.bang(), Y)
    >>> promotion = Digging(X) >> g.bang()
    >>> assert promotion.dom == X.bang() and promotion.cod == Y.bang()
    """
    # pylint: disable-next=super-init-not-called  # a monoidal box is drawn
    def __init__(self, arg: Diagram):
        dom, cod = arg.dom.bang(), arg.cod.bang()
        Diagram.Box.__init__(self, f"({arg}).bang()", dom, cod, args=(arg, ),
                             drawing_name="!")


@Diagram.extend
class Dereliction(cat.Dereliction, Diagram.Structural):
    """
    The dereliction ``!x -> x`` of a type, see
    :class:`~discopy.linear.cat.Dereliction`.

    Parameters:
        x : The type to derelict.

    Example
    -------
    >>> X = Ty("X")
    >>> assert Dereliction(X).dom == X.bang() and Dereliction(X).cod == X
    """
    @classmethod
    # pylint: disable-next=arguments-differ  # drawn with no boundary
    def strategy(cls, *, types=None):
        """
        Generate the box at an atomic type.

        Parameters:
            types : The strategy to draw the types from, see
                :meth:`atomic_strategy`.
        """
        return cls.atomic_strategy(types).map(cls)


@Diagram.extend
class Digging(cat.Digging, Diagram.Structural):
    """
    The digging ``!x -> !!x`` of a type, see
    :class:`~discopy.linear.cat.Digging`.

    Parameters:
        x : The type to dig.

    Example
    -------
    >>> X = Ty("X")
    >>> assert Digging(X).cod == X.bang().bang()
    """
    strategy = classmethod(Diagram.Dereliction.strategy.__func__)


@Diagram.factory
class Contraction(Diagram.Structural):
    """
    The contraction ``!x -> !x @ !x``, the rule of !L* deriving
    ``Γ, !x, Δ ⊢ y`` from ``Γ, !x, !x, Δ ⊢ y``.

    Parameters:
        x : The type to contract.

    Example
    -------
    >>> X = Ty("X")
    >>> assert Contraction(X).cod == X.bang() @ X.bang()
    """
    serialised_attrs = ("x", )
    drawing_name = "Δ"
    strategy = classmethod(Diagram.Dereliction.strategy.__func__)

    def __init__(self, x: Ty):
        self.x = x
        super().__init__(f"Contraction({x})", x.bang(), x.bang() @ x.bang())


@Diagram.factory
class Weakening(Diagram.Structural):
    """
    The weakening ``!x -> Ty()``, the counit of the contraction. !L* is
    relevant: it has no weakening, which an example of it never uses.

    Parameters:
        x : The type to weaken.

    Example
    -------
    >>> X = Ty("X")
    >>> assert Weakening(X).dom == X.bang() and not Weakening(X).cod
    """
    serialised_attrs = ("x", )
    drawing_name = "e"
    strategy = classmethod(Diagram.Dereliction.strategy.__func__)

    def __init__(self, x: Ty):
        self.x = x
        super().__init__(f"Weakening({x})", x.bang(), x[:0])


@Diagram.factory
class Exchange(Diagram.Structural):
    """
    The exchange ``!x @ y -> y @ !x`` of a banged type with any type, and its
    inverse ``y @ !x -> !x @ y`` when ``is_dagger``, the permutation rule of
    !L*: it makes ``!x`` central rather than the category symmetric.

    Parameters:
        x : The type that is banged.
        y : The type it is exchanged with.
        is_dagger : Whether to take the inverse.

    Example
    -------
    >>> X, Y = map(Ty, "XY")
    >>> assert Exchange(X, Y).dom == X.bang() @ Y
    >>> assert Exchange(X, Y).dagger() == Exchange(X, Y, True)
    >>> assert Exchange(X, Y, True).dom == Y @ X.bang()
    >>> assert eval(str(Exchange(X, Y)[::-1])) == Exchange(X, Y, True)
    """
    has_dagger = True
    serialised_attrs = ("x", "y", "is_dagger")
    drawing_name = "σ"

    def __init__(self, x: Ty, y: Ty, is_dagger: bool = False):
        self.x, self.y = x, y
        dom, cod = x.bang() @ y, y @ x.bang()
        super().__init__(f"Exchange({x}, {y})", *(
            (cod, dom) if is_dagger else (dom, cod)), is_dagger=is_dagger)

    def dagger(self) -> Exchange:
        return type(self)(self.x, self.y, not self.is_dagger)

    @classmethod
    # pylint: disable-next=arguments-differ  # drawn with no boundary
    def strategy(cls, *, types=None):
        """
        Generate the exchange of two atomic types, or its inverse.

        Parameters:
            types : The strategy to draw the types from, see
                :meth:`atomic_strategy`.
        """
        from hypothesis import strategies as st

        atoms = cls.atomic_strategy(types)
        return st.builds(cls, atoms, atoms, st.booleans())


@Diagram.factory
class Laxator(Diagram.Structural):
    """
    The laxator ``!x @ !y -> !(x @ y)`` of the bang, and its unit
    ``Ty() -> !Ty()`` when given no type.

    Parameters:
        x : The type on the left.
        y : The type on the right.

    Example
    -------
    >>> from discopy import linear
    >>> X, Y = map(Ty, "XY")
    >>> assert Laxator(X, Y).dom == X.bang() @ Y.bang()
    >>> assert Laxator(X, Y).cod == (X @ Y).bang()
    >>> assert not Laxator().dom and Laxator().cod == Ty().bang()
    >>> assert eval(repr(Laxator())) == Laxator()
    """
    serialised_attrs = ("x", "y")
    drawing_name = "m"

    def __init__(self, x: Ty | None = None, y: Ty | None = None):
        if (x is None) != (y is None):
            raise ValueError(messages.LAXATOR_ARITY.format((x, y)))
        self.x, self.y = x, y
        if x is None or y is None:
            name, dom = "Laxator()", self.ob()
            cod = Ty.bang(dom)
        else:
            name, dom = f"Laxator({x}, {y})", x.bang() @ y.bang()
            cod = (x @ y).bang()
        super().__init__(name, dom, cod)

    @classmethod
    # pylint: disable-next=arguments-differ  # drawn with no boundary
    def strategy(cls, *, types=None):
        """
        Generate the laxator of two atomic types, or its unit.

        Parameters:
            types : The strategy to draw the types from, see
                :meth:`atomic_strategy`.
        """
        from hypothesis import strategies as st

        atoms = cls.atomic_strategy(types)
        return st.one_of(st.just(cls()), st.builds(cls, atoms, atoms))


Id = Diagram.id
for law in sorted(
        set(LinearCategory.axioms) - set(MonoidalCategory.axioms)):
    setattr(Diagram, law, getattr(LinearCategory, law).failing(
        messages.FREE_BANG))


@Diagram.extend
class Functor(monoidal.Functor, cat.Functor):
    """
    A functor from the free linear category into a linear category, which
    sends a :class:`BangOb`, a :class:`Bang` and the structural boxes
    through the bang and the structure of its codomain. Into any other
    category, e.g. :class:`~discopy.tensor.Diagram`, send the underlying
    monoidal diagram with the functor :meth:`~discopy.cat.Functor.below` it,
    which takes them through its ``ob_map`` and ``ar_map`` like generators.

    Example
    -------
    >>> from discopy import tensor
    >>> X, Y = map(Ty, "XY")
    >>> f = Box("f", X, Y)
    >>> F = Functor({X: Y, Y: X}, {f: f[::-1]})
    >>> assert F(Contraction(X) >> f.bang() @ Weakening(X)) == (
    ...     Contraction(Y) >> f[::-1].bang() @ Weakening(Y))
    >>> e = tensor.Box("e", tensor.Dim(3), tensor.Dim(2))
    >>> G = Functor.below(tensor.Diagram)(
    ...     ob_map={X: tensor.Dim(2), X.bang(): tensor.Dim(3)},
    ...     ar_map={Dereliction(X): e}, dom=Diagram, cod=tensor.Diagram)
    >>> assert G(Dereliction(X)) == e
    """
    dom = cod = Diagram
    requires = LinearCategory

    @property
    def has_bang(self) -> bool:
        """
        Whether the codomain is a linear category, which a :class:`BangOb`,
        a :class:`Bang` and the structural boxes are sent through.
        """
        return issubclass(get_origin(self.cod), LinearCategory)

    def map_bang(self, other):
        """
        The image of a :class:`BangOb`, a :class:`Bang` or a structural box
        in a codomain with a bang, see :attr:`has_bang`.

        Parameters:
            other : The wire or box to map.
        """
        if isinstance(other, BangOb):
            return self.cod.banged(self(other.arg))
        if isinstance(other, Bang):
            return self(other.arg).bang()
        if isinstance(other, Laxator):
            return self.cod.laxator() if other.x is None\
                else self.cod.laxator(self(other.x), self(other.y))
        if isinstance(other, Exchange):
            return self.cod.exchange(
                self(other.x), self(other.y), other.is_dagger)
        method = getattr(self.cod, type(other).__name__.lower())
        return method(self(other.x))

    def __call__(self, other):
        if isinstance(other, (BangOb, Bang, Diagram.Structural)):
            if self.has_bang:
                return self.map_bang(other)
            if isinstance(other, Bang):
                return self.ar_map[other]
        return super().__call__(other)


class TermBase(monoidal.TermBase):
    """
    A term of a linear category, i.e. of the planar kappa calculus with a
    bang: a :class:`~discopy.monoidal.TermBase` where a variable of a banged
    type ``!x`` occurs any number of times, every other variable once and in
    order. An :class:`Application` copies the banged variables its function
    and its argument share by :class:`Contraction` and brings each copy
    where it is read by :class:`Exchange`, see :meth:`Diagram.wiring`.

    Example
    -------
    >>> X, Y = map(Ty, "XY")
    >>> f, g = Box("f", X, Y), Box("g", Y.bang() @ Y.bang(), X)
    >>> term = X.bang()(lambda a: g(f.bang()(a), f.bang()(a)))
    >>> assert term.eval() == Contraction(X) >> X.bang() @ f.bang()\\
    ...     >> f.bang() @ Y.bang() >> g
    >>> h = Box("h", X @ X, Y)
    >>> X(lambda a: h(a, a))
    Traceback (most recent call last):
    ...
    ValueError: Expected banged variables to share, got a.
    """
    arrow = Diagram

    @staticmethod
    def wire(functor, wiring: list[int], dom: Ty):
        """
        The image under a functor of the wiring from a type to its wires at
        the given indices, see :meth:`Diagram.wiring`, built in the domain
        of the functor so that a subclass copies with its own boxes.
        """
        return functor(functor.dom.wiring(wiring, dom))


@TermBase.extend
class Application(TermBase, monoidal.Application):
    """
    The application of a term to an argument with no stack, which shares
    their banged variables: their context is that of the function with the
    variables of the argument where its stack was, each one where it first
    occurs.

    Parameters:
        func : The term that is applied.
        arg : The argument, a term with no stack.
    """
    @staticmethod
    def share(*contexts):
        """ The distinct free variables of terms side by side. """
        variables = [x for context in contexts for x in context]
        shared = [x for x in dict.fromkeys(variables)
                  if variables.count(x) > 1]
        if any(not isinstance(x.cod.inside[0], BangOb) for x in shared):
            raise ValueError(messages.NOT_SHARED.format(
                ", ".join(x.name for x in shared)))
        return list(dict.fromkeys(variables))

    def eval(self, functor=None):
        functor = self.identity(functor)
        left, _, right = self.func.context
        stack = list(range(len(self.stack)))
        before, _, after = self.context
        source = before + stack + after
        wiring = [source.index(wire)
                  for wire in left + self.arg.freevars + stack + right]
        return self.wire(functor, wiring, self.dom) >> super().eval(functor)


@TermBase.extend
class Kappa(TermBase, monoidal.Kappa):
    """
    The abstraction of a block of ``variables`` of the ``body``, as in a
    monoidal category, where a banged variable the body does not use is
    discarded by :class:`Weakening`: the ones it uses are a block in order,
    the others stand among them in the stack.

    Parameters:
        variables : The variables to bind, in the order of the stack.
        body : The term in which they are bound.
        offset : The number of free variables left of the stack, needed
            when nothing says where it is: no stack in the body, which uses
            none of the variables.

    Example
    -------
    >>> X, Y = map(Ty, "XY")
    >>> f = Box("f", X, Y)
    >>> term = (X.bang() @ X)(lambda a, b: f(b))
    >>> assert term.stack == X.bang() @ X
    >>> assert term.eval() == Weakening(X) @ X >> f
    >>> assert X.bang()(lambda a: Constant(f), offset=0).eval()\\
    ...     == Weakening(X) @ f
    >>> (X @ X)(lambda a, b: f(b))
    Traceback (most recent call last):
    ...
    ValueError: Expected a block of variables next to the stack of f(b), \
got a, b.
    """

    @staticmethod
    def used(variables, body) -> tuple:
        """ The variables the body uses, in the order they are bound. """
        return tuple(x for x in variables if x in body.freevars)

    @staticmethod
    def binds(variables, body):
        """
        Whether a body has the variables to bind: distinct ones, each free
        in it or banged, so that it is discarded when the body does not use
        it.
        """
        return len(set(variables)) == len(variables) and all(
            x in body.freevars or isinstance(x.cod.inside[0], BangOb)
            for x in variables)

    @classmethod
    def place(cls, variables, body):
        """
        The number of free variables left of the stack: where the first
        variable the body uses stands in its context, or else where its
        stack does, ``None`` when it has none.
        """
        used = cls.used(variables, body)
        return body.freevars.index(used[0]) if used else body.offset

    def __init__(self, variables: tuple, body: monoidal.TermBase,
                 offset: int | None = None):
        # pylint: disable=super-init-not-called  # unused variables too
        assert_isinstance(body, monoidal.TermBase)
        self.scan_constants(body)
        variables = tuple(variables)
        used = self.used(variables, body)
        start = self.start(variables, body, offset)
        stop = start + len(used)
        if tuple(body.freevars[start:stop]) != used\
                or body.offset not in (None, stop):
            raise ValueError(self.unbound.format(
                body, ", ".join(x.name for x in variables)))
        self.variables, self.body, self.offset = variables, body, start
        self.freevars = body.freevars[:start] + body.freevars[stop:]
        self.cod = body.cod
        self.stack = body.types(variables) @ body.stack

    def eval(self, functor=None):
        functor, body = self.identity(functor), self.body
        stack = list(range(len(body.stack)))
        left, _, right = body.context
        source = self.freevars[:self.offset] + list(self.variables) + stack\
            + self.freevars[self.offset:]
        wiring = [source.index(wire) for wire in left + stack + right]
        return self.name_inputs(
            self.wire(functor, wiring, self.dom) >> body.eval(functor))


@TermBase.extend
class Let:
    """
    The statement ``let x = c in e`` of a linear category, see
    :class:`~discopy.monoidal.Let`, inlined only when it uses its variable
    exactly once, which is then not copied.

    Parameters:
        func : The kappa of the variables over the body.
        arg : The expression.

    Example
    -------
    >>> from discopy.monoidal import let
    >>> X, Y = map(Ty, "XY")
    >>> f, g = Box("f", X, Y.bang()), Box("g", Y.bang() @ Y.bang(), X)
    >>> term = let(Constant(f)(Variable("a", X)),
    ...            lambda b: Constant(g)(b, b))
    >>> assert isinstance(term, Let) and term.normal_form() == term
    """
    @staticmethod
    def contractible(func, arg):
        """
        Whether a statement is a redex to contract: one that uses its
        variable exactly once, which is not copied.
        """
        return monoidal.Let.contractible(func, arg)\
            and func.body.count(func.head) == 1


Diagram.TermBase = Ty.TermBase = TermBase


Bubble = Diagram.Box.from_args


export(__name__)
