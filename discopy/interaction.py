# -*- coding: utf-8 -*-

"""
The free compact category on a symmetric traced category, or more generally the
free ribbon category on a balanced traced category.

Concretely, this is a "glorification of the construction of the integers from
the natural numbers". This so-called Int-construction first appeared in Joyal,
Street & Verity :cite:p:`JoyalEtAl96`. It is sometimes called the "geometry of
interaction" construction, see :cite:t:`Abramsky96`.

An interaction :class:`Net` is a compact diagram of agents, rewritten by an
interaction :data:`System`, e.g. Lafont's :func:`combinators` or Lamping's
algorithm for the optimal reduction of lambda terms, :func:`lamping`. Its
:class:`Execution` is a functor into the ``Int`` of partial functions, i.e.
the token machine of the geometry of interaction, invariant under reduction:
the :func:`readback` of the sharing graph of a lambda term, see
:meth:`Net.sharing`, is its beta normal form whether the net is reduced or
not.

Summary
-------

.. autosummary::
    :template: class.rst
    :nosignatures:
    :toctree:

    Ty
    Pair
    Ribbon
    Compact
    Semicompact
    Functor
    Net
    Box
    Agent
    Interaction
    Token
    Context
    Execution
    Rewriter
    Name
    Term
    Configuration

.. admonition:: Functions

    .. autosummary::
        :template: function.rst
        :nosignatures:
        :toctree:

        Int
        boxing
        kind
        commute
        combinators
        lift
        lamping
        executions
        invariance
        level_invariance
        readback

Example
-------

>>> from discopy.lambek import pregroup
>>> from discopy.lambek.pregroup import Word, Cup, Diagram, Functor
>>> s, n = map(pregroup.Ty, "sn")
>>> Alice, loves, Bob\\
...     = Word("Alice", n), Word("loves", n.r @ s @ n.l), Word("Bob", n)
>>> who = Word("who", n.r @ n @ (n.r @ s).l)
>>> noun_phrase = Alice @ who @ loves @ Bob\\
...     >> Cup(n, n.r) @ n @ Diagram.cups((n.r @ s).l, n.r @ s) @ Cup(n.l, n)

>>> from discopy.hypergraph import Ty as T, Diagram as D, Box, Swap
>>> S, N = map(T, "SN")
>>> F = Functor(
...     ob_map={s: Ty[T](S), n: Ty[T](N)},
...     ar_map={Alice: Box("A", T(), N),
...         who: Box("W", S @ N, N @ N),
...         loves: Box("L", N @ N, S),
...         Bob: Box("B", T(), N)},
...     cod=Int(D))
>>> image = F(noun_phrase).inside.to_hypergraph().interchange(1, 3)\\
...     .to_diagram().interchange(1, 2).naturality(2, left=False)

>>> from discopy.drawing import side_by_side
>>> side_by_side(noun_phrase, image, symbol="$\\\\mapsto$").draw(
...     doctest="docs/_static/int/alice-loves-interaction.svg")

.. image:: /_static/int/alice-loves-interaction.svg
    :align: center
"""

from __future__ import annotations
from types import FunctionType
from typing import Callable, Self, Sequence, cast, overload
from dataclasses import dataclass
from functools import partial, wraps
from itertools import (
    combinations, combinations_with_replacement, count, product)
from operator import index

from discopy import (
    balanced,
    cat,
    compact,
    monoidal,
    hypergraph,
    pivotal,
    rewrite,
    ribbon,
    symmetric,
    messages
)
from discopy import cospan
from discopy.abc import (
    BalancedCategory, CompactCategory, MonoidalCategory, Nat, Pregroup,
    RibbonCategory, RigidCategory, SymmetricCategory, TracedCategory)
from discopy.kleisli.additive import Channel, Tagged
from discopy.kleisli.monad import Maybe
from discopy.testable import (
    Axiom, Equation, Equation as AbstractEquation, Testable, TestableGeneric,
    Var, axiom, quotient)
from discopy.cat import assert_iscomposable
from discopy.closed import copydiscard as terms
from discopy.feedback import symmetric as traced
from discopy.python import finset
from discopy.utils import (
    AxiomError, BinaryBoxConstructor, category, classproperty, unbiased,
    assert_isinstance,
    factory_name, from_tree, get_origin, resolve_factory)


@dataclass(unsafe_hash=True)
class Ty[natural](Pregroup, TestableGeneric):
    """
    An integer type is a pair of :attr:`natural` types.

    Parameters:
        positive : The positive half of the type.
        negative : The negative half of the type.

    Note
    ----
    Integer types are parameterised by natural types, e.g.

    >>> from discopy.abc import Nat
    >>> assert Ty == Ty[ribbon.Ty] and Ty[Nat].natural == Nat

    The prefix operator ``-`` reverses positive and negative, e.g.

    >>> x, y, z = (Ty[Nat](Nat(n)) for n in (1, 2, 3))
    >>> assert x @ -y @ z == Ty[Nat](Nat(1) @ Nat(3), Nat(2))

    The negative halves of a tensor come in reverse order, as the duals of
    a rigid category do; :attr:`negatives` is the hook that orders them,
    which :class:`lens.Ty <discopy.lens.Ty>` overrides to keep them
    side by side.

    >>> from discopy.ribbon import Ty as T
    >>> x, y = Ty(T("x"), T("x'")), Ty(T("y"), T("y'"))
    >>> assert x @ y == Ty(T("x") @ T("y"), T("y'") @ T("x'"))
    """
    ob = type(None)
    dom = cod = None

    @classmethod
    def checked_params(cls) -> tuple:
        """ The default :attr:`natural` types, for the class itself. """
        return (cls.natural, )

    natural = ribbon.Ty
    negatives = staticmethod(reversed)

    unitality = Pregroup.unitality.inapplicable(messages.PAIR_TYPES)
    associativity = Pregroup.associativity.inapplicable(messages.PAIR_TYPES)
    then_is_tensor = Pregroup.then_is_tensor.inapplicable(messages.PAIR_TYPES)
    dagger_subcategory, dagger_involution, dagger_contravariance = (
        law.inapplicable(messages.PAIR_TYPES) for law in (
            Pregroup.dagger_subcategory, Pregroup.dagger_involution,
            Pregroup.dagger_contravariance))

    @classmethod
    def strategy(cls, *, dom=None, cod=None):
        """
        Generate pairs of :attr:`natural` types of at most two generators
        each: two tell the conventions of cups and caps apart, while the
        terms of the laws on integer diagrams grow with the square of the
        width of their types. A pair is a morphism of the one-object
        category of the monoid, its boundary ``None`` as that of a
        :class:`~discopy.abc.Monoid`, so ``dom`` and ``cod`` are ignored.

        >>> from hypothesis import find
        >>> from discopy.compact import Ty as T
        >>> pair = find(Ty[T].strategy(), lambda x: len(x.positive) > 1)
        >>> assert len(pair.positive) == 2
        """
        # pylint: disable=unused-argument  # a pair has one colour
        from hypothesis import strategies as st

        types = st.lists(cls.natural.generator_strategy(), max_size=2).map(
            lambda xs: cls.natural().tensor(*xs))
        return st.tuples(types, types).map(lambda pair: cls(*pair))

    @classmethod
    def generator_strategy(cls, *, dom=None, cod=None):
        """ Generate pairs of atomic :attr:`natural` types. """
        # pylint: disable=unused-argument  # a pair has one colour
        from hypothesis import strategies as st

        atoms = cls.natural.generator_strategy()
        return st.tuples(atoms, atoms).map(lambda pair: cls(*pair))

    positive: natural
    negative: natural

    def __init__(self, positive=None, negative=None):
        positive, negative = (
            self.natural() if x is None else x for x in (positive, negative))
        positive, negative = (
            x if isinstance(x, type(self).natural)
            else type(self).natural.cast(x)
            for x in (positive, negative))
        self.positive, self.negative = positive, negative

    def __iter__(self):
        yield self.positive
        yield self.negative

    def __bool__(self):
        return bool(self.positive) or bool(self.negative)

    def to_tree(self) -> dict:
        """
        Serialise an integer type, with the name of its natural types, each
        half as its tree or, when it has none, e.g. an integer, as itself.

        >>> from discopy.utils import dumps, loads
        >>> from discopy.ribbon import Ty as T
        >>> for x in (Ty[T](T("x"), T("y")), Ty[int](1, 2)):
        ...     assert loads(dumps(x)) == x
        """
        positive, negative = (
            half.to_tree() if hasattr(half, "to_tree") else half
            for half in (self.positive, self.negative))
        return {
            "factory": factory_name(get_origin(type(self))),
            "natural": factory_name(self.natural),
            "positive": positive, "negative": negative}

    @classmethod
    def from_tree(cls, tree: dict) -> Ty:
        """ Decode a serialised integer type, see :meth:`to_tree`. """
        factory = cls[resolve_factory(tree["natural"])]
        return factory(*(
            from_tree(half) if isinstance(half, dict) else half
            for half in (tree["positive"], tree["negative"])))

    def __repr__(self):
        factory, natural = map(
            factory_name, (get_origin(type(self)), self.natural))
        return f"{factory}[{natural}]"\
            f"(positive={self.positive!r}, negative={self.negative!r})"

    def __str__(self):
        try:
            negatives = self.negatives(self.negative)
            return " @ ".join(list(map(str, self.positive)) + [
                f"-{x}" for x in negatives])
        except TypeError:  # e.g. when Ty.natural == int
            return repr(self)

    @classmethod
    def unit(cls) -> Ty:
        return cls()

    def __pow__(self, n_times: int) -> Self:
        """
        The tensor of a pair with itself ``n_times``.

        >>> from discopy.ribbon import Ty as T
        >>> x = Ty[T](T("x"), T("y"))
        >>> assert x ** 2 == x @ x and x ** 0 == Ty[T]()
        """
        return type(self)().tensor(*index(n_times) * [self])

    def tensor(self, *others: Ty):
        if any(not isinstance(other, type(self)) for other in others):
            return NotImplemented
        unit = type(self).natural()
        positive = unit.tensor(*(x.positive for x in (self, ) + others))
        negative = unit.tensor(
            *(x.negative for x in self.negatives((self, ) + others)))
        return type(self)(positive, negative)

    __matmul__ = tensor

    def __rmatmul__(self, other):
        """ A type does not whisker: the tensor with anything but a type of
        the same natural numbers is undefined. """
        return NotImplemented

    def __neg__(self):
        positive, negative = self
        return type(self)(negative, positive)

    l = r = property(__neg__)

    @property
    def is_atomic(self) -> bool:
        """
        Whether a pair of types is a generator, i.e. of atomic halves, an
        integer half being atomic when it is one, as a :class:`Nat` is.

        >>> assert Ty[int](1, 1).is_atomic and not Ty[int](1, 2).is_atomic
        """
        return all((Nat(half) if isinstance(half, int) else half).is_atomic
                   for half in self)

    def split(self, n: int | tuple[int, int] = 1, left: bool = False
              ) -> tuple[Ty, Ty]:
        """
        The pair of types that tensor to ``self``, the second with ``n`` atoms
        on each half, or the first when ``left``.

        Parameters:
            n : The number of atoms of each half to split off, or one number
                per half.
            left : Whether to split them off the left rather than the right.

        Note
        ----
        An integer type is not a sequence of atoms: positive and negative
        atoms commute, i.e. ``x @ -y == -y @ x``, so there is no slicing.
        The negative halves of the two factors are tensored in the order of
        :attr:`negatives`, which is where the negative half is cut.

        >>> from discopy.ribbon import Ty as T
        >>> x, y = Ty(T("x"), T("x'")), Ty(T("y"), T("y'"))
        >>> assert (x @ y).split() == (x, y) == (x @ y).split(left=True)
        >>> assert (x @ y).split((1, 0))\\
        ...     == (Ty(T("x"), T("y'") @ T("x'")), Ty(T("y")))
        """
        positive, negative = self
        n_pos, n_neg = (n, n) if isinstance(n, int) else n
        if not 0 <= n_pos <= len(positive) or not 0 <= n_neg <= len(negative):
            raise ValueError(messages.NOT_SPLITTABLE.format(n, self))
        i, j = (n_pos, n_neg) if left else (
            len(positive) - n_pos, len(negative) - n_neg)
        cut, _ = self.negatives((j, len(negative) - j))
        first_negative, second_negative = self.negatives(
            (negative[:cut], negative[cut:]))
        return (type(self)(positive[:i], first_negative),
                type(self)(positive[i:], second_negative))


class Pair(Ty):
    """
    A pair of :attr:`natural` types tensored side by side, the negative
    halves in the order of the positive ones: the objects of
    :class:`Semicompact`, over a symmetric category.

    Parameters:
        positive : The half of the type that goes forward.
        negative : The half of the type that goes backward.

    Example
    -------
    >>> from discopy.feedback.symmetric import Ty as T
    >>> x, y = Pair[T](T("x"), T("x'")), Pair[T](T("y"), T("y'"))
    >>> assert x @ y == Pair[T](T("x", "y"), T("x'", "y'"))
    """
    natural = traced.Ty
    negatives = staticmethod(tuple)


@dataclass(unsafe_hash=True)
class Ribbon[natural](
        RibbonCategory, TestableGeneric):
    """
    An integer diagram from ``x`` to ``y`` is a :attr:`natural` diagram
    from ``x.positive @ y.negative`` to ``y.positive @ x.negative``, i.e.
    the positive halves go forward and the negative halves backward. Over a
    balanced traced :attr:`natural` category, they form its free ribbon
    category :cite:p:`JoyalEtAl96`, the inverses of its braid and twist being
    their daggers.

    Parameters:
        inside : The natural diagram inside.
        dom : The domain of the diagram, i.e. its input.
        cod : The codomain of the diagram, i.e. its output.

    Example
    -------
    >>> from discopy.ribbon import Ty as T, Box
    >>> x, y = Ty[T]("x", "u"), Ty[T]("y", "v")
    >>> f = Ribbon(Box("f", T("x", "v"), T("y", "u")), x, y)
    >>> assert f.inside.dom == x.positive @ y.negative
    >>> assert f.inside.cod == y.positive @ x.negative

    Note
    ----
    By default we take ``natural = ribbon.Diagram``, the free balanced traced
    category. Over a symmetric traced one, take :class:`Compact` instead, or
    let :func:`Int` choose.
    """
    @classmethod
    def checked_params(cls) -> tuple:
        """
        None: the planar categories have no normal form to compare the
        insides of their integer diagrams by yet.
        """
        return ()

    ar = classproperty(lambda cls: cls)
    natural = ribbon.Diagram

    ob = classproperty(lambda cls: Ty[cls.natural.ob])

    inside: natural
    dom: Ty
    cod: Ty

    @classmethod
    def Equation(cls, *terms: Ribbon, **params) -> AbstractEquation:
        """
        The equation of a law, compared by the boundaries of its terms and
        by the equation of the :attr:`natural` category on their insides.

        Example
        -------
        >>> from discopy.compact import Ty as T, Box as B, Diagram as D
        >>> x = Ty[T](T("x"), T())
        >>> f = Ribbon[D](B("f", T("x"), T("x")), x, x)
        >>> assert Ribbon[D].Equation(f, f >> Ribbon[D].id(x))
        >>> assert not Ribbon[D].Equation(f, f >> f)
        """
        return Equation(*terms, **params, up_to=lambda diagram: (
            diagram.dom, diagram.cod, quotient(cls.natural, diagram.inside)))

    @classmethod
    def strategy(cls, *, dom=None, cod=None, **params):
        """
        Generate integer diagrams, their insides drawn by the strategy of
        the :attr:`natural` category with the boundary they need, when it
        is symmetric, the planar categories having no normal form to
        compare their insides by yet.
        """
        from hypothesis import strategies as st
        if not issubclass(cls.natural, SymmetricCategory):
            raise NotImplementedError

        @st.composite
        def diagrams(draw):
            source = draw(cls.ob.strategy()) if dom is None else dom
            target = draw(cls.ob.strategy()) if cod is None else cod
            inside = draw(cls.natural.strategy(
                dom=source.positive @ target.negative,
                cod=target.positive @ source.negative, **params))
            return cls(inside, source, target)
        return diagrams()

    def __init__(self, inside: natural, dom: Ty, cod: Ty):
        assert_isinstance(inside, self.natural)
        if inside.dom != dom.positive @ cod.negative:
            raise ValueError(messages.WRONG_DOM.format(
                dom.positive @ cod.negative, inside.dom))
        if inside.cod != cod.positive @ dom.negative:
            raise ValueError(messages.WRONG_COD.format(
                cod.positive @ dom.negative, inside.cod))
        self.inside, self.dom, self.cod = inside, dom, cod

    def to_tree(self) -> dict:
        """
        Serialise an integer diagram, with the name of its natural category.

        >>> from discopy.utils import dumps, loads
        >>> from discopy.ribbon import Ty as T, Box
        >>> x, y = Ty[T]("x", "u"), Ty[T]("y", "v")
        >>> f = Ribbon(Box("f", T("x", "v"), T("y", "u")), x, y)
        >>> assert loads(dumps(f)) == f
        """
        return {
            "factory": factory_name(get_origin(type(self))),
            "natural": factory_name(self.natural),
            "inside": self.inside.to_tree(),
            "dom": self.dom.to_tree(),
            "cod": self.cod.to_tree()}

    @classmethod
    def from_tree(cls, tree: dict) -> Ribbon:
        """ Decode a serialised integer diagram, see :meth:`to_tree`. """
        factory = cls[resolve_factory(tree["natural"])]
        return factory(*map(from_tree, (
            tree["inside"], tree["dom"], tree["cod"])))

    @property
    def has_dagger(self) -> bool:
        """
        Whether an integer diagram has a dagger: when its :attr:`inside` has
        one in the :attr:`natural` category, so that a functor into integer
        diagrams over e.g. :class:`~discopy.python.Function` reads a daggered
        box off its :code:`ar_map`.

        >>> from discopy import compact, python
        >>> x = compact.Ty("x")
        >>> f = compact.Box("f", x, x)
        >>> T = Ty[compact.Ty](x, compact.Ty())
        >>> assert Compact[compact.Diagram](f, T, T).has_dagger
        >>> g = python.Function(abs, int, int)
        >>> T = Ty[python.Function.ob]((int, ), ())
        >>> assert not Compact[python.Function](g, T, T).has_dagger
        """
        return self.inside.has_dagger

    @classmethod
    def natural_braid(
            cls, left: natural.ob, right: natural.ob, inverse: bool = False
            ) -> natural:
        """
        The braid of the :attr:`natural` category or its inverse, i.e. the
        dagger of the braid.

        Parameters:
            left : The natural type on the left of the braid.
            right : The natural type on the right of the braid.
            inverse : Whether to take the inverse, from ``right @ left``.
        """
        braid = cls.natural.braid(left, right)
        return braid.dagger() if inverse\
            else braid  # ty: ignore[invalid-return-type]

    @classmethod
    def natural_twist(cls, dom: natural.ob, inverse: bool = False) -> natural:
        """
        The twist of the :attr:`natural` category or its inverse, i.e. the
        dagger of the twist.

        Parameters:
            dom : The natural type to twist.
            inverse : Whether to take the inverse twist.
        """
        twist = cls.natural.twist(dom)
        if inverse:
            twist = twist.dagger()
        return twist  # ty: ignore[invalid-return-type]

    @unbiased
    def then(self, other: Ribbon):
        """
        The composition of two integer diagrams.

        Parameters:
            other : The other diagram with which to compose.

        Example
        -------

        >>> from discopy.ribbon import Ty as T, Diagram as D, Box as B
        >>> x0, y0, z0 = map(T, [obj + "0" for obj in "xyz"])
        >>> x1, y1, z1 = map(T, [obj + "1" for obj in "xyz"])
        >>> X, Y, Z = Ty[T](x0, x1), Ty[T](y0, y1), Ty[T](z0, z1)
        >>> f = Int(D)(B("f", x0 @ y1, y0 @ x1), X, Y)
        >>> g = Int(D)(B("g", y0 @ z1, z0 @ y1), Y, Z)
        >>> (f >> g).draw(doctest="docs/_static/int/composition.svg")

        .. image:: /_static/int/composition.svg
            :align: center

        Note
        ----

        In the compact case, composition is equivalent to symmetric feedback:

        >>> from discopy.interaction import *
        >>> from discopy.compact import Ty, Box, Swap, Cup, Cap
        >>> x0, y0, z0 = map(Ty, ["x0", "y0", "z0"])
        >>> x1, y1, z1 = map(Ty, ["x1", "y1", "z1"])
        >>> f_, g_ = Box("f", x0 @ y1, x1 @ y0), Box("g", y0 @ z1, y1 @ z0)
        >>> caps = (x0 @ Cap(y1, y1.r) @ Cap(y0.r, y0) @ z1).foliation()
        >>> cups = (x1 @ Cup(y0, y0.r) @ Cup(y1.r, y1) @ z0).foliation()
        >>> symmetric_feedback =\\
        ...     caps >> (f_ @ Swap(y1.r, y0.r) @ g_).foliation() >> cups
        >>> symmetric_feedback.draw(
        ...     doctest="docs/_static/int/symmetric-feedback.svg")

        .. image:: /_static/int/symmetric-feedback.svg
            :align: center
        """
        assert_iscomposable(self, other)
        x, u = self.dom
        y, v = self.cod
        z, w = other.cod
        braid = self.natural_braid
        dom, cod = type(self.dom)(x, u), type(self.cod)(z, w)
        inside = (
            x @ braid(w, v)
            >> self.inside @ w
            >> y @ braid(w, u, inverse=True)
            >> other.inside @ u
            >> z @ braid(v, u)).trace(n=v if isinstance(v, int) else len(v))
        return type(self)(inside, dom, cod)

    @classmethod
    def id(cls, dom: Ty | None = None) -> Ribbon:
        """
        The identity on an integer type.

        Parameters:
            dom : The integer type on which to take the identity.

        Example
        -------

        >>> from discopy.ribbon import Ty as T, Diagram as D, Box as B
        >>> x, y, u, v = map(Ty[T], "xyuv")
        >>> f = Int(D)(B("f", T("x", "v"), T("y", "u")), x @ -u, y @ -v)
        >>> (Int(D).id(x @ -u) >> f).draw(
        ...     doctest="docs/_static/int/idl.svg")

        .. image:: /_static/int/idl.svg
            :align: center

        >>> (f >> Int(D).id(y @ -v)).draw(
        ...     doctest="docs/_static/int/idr.svg")

        .. image:: /_static/int/idr.svg
            :align: center
        """
        dom = cls.ob() if dom is None else dom
        positive, negative = dom
        inside = cls.natural.id(positive) @ cls.natural_twist(negative)
        return cls(inside, dom, dom)

    @unbiased
    def tensor(self, other):
        """
        The tensor of two integer diagrams.

        Parameters:
            other : The other diagram to tensor.

        Example
        -------

        >>> from discopy.ribbon import Ty as T, Diagram as D, Box as B
        >>> x, y, u, v = map(Ty[T], "xyuv")
        >>> x_, y_, u_, v_ = map(lambda x: Ty[T](x + "_"), "xyuv")
        >>> f = Int(D)(B("f", T("x", "v"), T("y", "u")), x @ -u, y @ -v)
        >>> f_ = Int(D)(
        ...     B("f_", T("x_", "v_"), T("y_", "u_")), x_ @ -u_, y_ @ -v_)
        >>> (f @ f_).draw(doctest="docs/_static/int/tensor.svg")

        .. image:: /_static/int/tensor.svg
            :align: center
        """
        x, u, y, v = tuple(self.dom) + tuple(self.cod)
        x_, _, _, v_ = tuple(other.dom) + tuple(other.cod)
        braid = self.natural_braid
        inside = braid(x, x_) @ braid(v, v_, inverse=True)\
            >> x_ @ self.inside @ v_\
            >> braid(y, x_, inverse=True) @ braid(v_, u, inverse=True)\
            >> y @ other.inside @ u
        return type(self)(inside, self.dom @ other.dom, self.cod @ other.cod)

    @classmethod
    def braid(cls, left: Ty, right: Ty) -> Ribbon:
        """
        The braid of integer diagrams is given by the following diagram:

        >>> from discopy.ribbon import Ty as T, Diagram as D, Box as B
        >>> x, u, y, v = map(Ty[T], "xuyv")
        >>> Ribbon.braid(x @ -u, y @ -v).draw(
        ...     doctest="docs/_static/int/braid.svg")

        .. image:: /_static/int/braid.svg
            :align: center

        Parameters:
            left : The left input of the braid.
            right : The right input of the braid.
        """
        braid, twist = cls.natural_braid, cls.natural_twist
        x, u = left
        y, v = right
        braids = braid(x, y) @ braid(v, u, inverse=True) >> y @ (
            braid(v, x, inverse=True) >> braid(x, v, inverse=True)) @ u
        twists = y @ x @ twist(v, inverse=True) @ twist(u, inverse=True)
        return cls(braids >> twists, left @ right, right @ left)

    @classmethod
    def cups(cls, left: Ty, right: Ty) -> Ribbon:
        """
        The integer cups are given by natural identities.

        Parameters:
            left : The left-hand side of the cups.
            right : The right-hand side of the cups.

        Example
        -------

        This is what the snake equations look like:

        >>> from discopy.drawing import side_by_side
        >>> X = Ty("X")
        >>> side_by_side(
        ...     Ribbon.caps(X, -X) @ X >> X @ Ribbon.cups(-X, X),
        ...     Ribbon.id(X),
        ...     X @ Ribbon.caps(-X, X) >> Ribbon.cups(X, -X) @ X,
        ...     symbol="=").draw(
        ...         doctest="docs/_static/int/int-snake-equations.svg")

        .. image:: /_static/int/int-snake-equations.svg
            :align: center
        """
        left.assert_isadjoint(right)
        inside = cls.natural.id(left.positive @ left.negative)
        return cls(inside, left @ right, type(left)())

    @classmethod
    def caps(cls, left: Ty, right: Ty) -> Ribbon:
        """
        The integer caps are given by natural identities.

        Parameters:
            left : The left-hand side of the caps.
            right : The right-hand side of the caps.
        """
        right.assert_isadjoint(left)
        inside = cls.natural.id(left.positive @ left.negative)
        return cls(inside, type(left)(), left @ right)

    def dagger(self):
        """
        The dagger of an integer diagram is given by the dagger of its inside.

        >>> from discopy.ribbon import Ty as T, Diagram as D, Box as B
        >>> x, y, u, v = map(Ty[T], "xyuv")
        >>> f = Int(D)(B("f", T("x", "v"), T("y", "u")), x @ -u, y @ -v)
        >>> from discopy.drawing import side_by_side
        >>> side_by_side(f, f[::-1], symbol="$\\\\mapsto$").draw(
        ...     doctest="docs/_static/int/dagger.svg")

        .. image:: /_static/int/dagger.svg
            :align: center
        """
        return type(self)(self.inside.dagger(), self.cod, self.dom)

    def __getitem__(self, key):
        if key == slice(None, None, -1):
            return self.dagger()
        raise IndexError

    def draw(self, **params):
        """ The drawing of an integer diagram is the drawing of its inside. """
        return self.inside.draw(**params)

    def simplify(self):
        """
        Simplify by going back and forth to :class:`Hypergraph`.

        Example
        -------
        >>> from discopy import hypergraph
        >>> x = Ty[hypergraph.Ty]("x")
        >>> D = Int(hypergraph.Diagram)
        >>> left_snake = D.id(-x).transpose(left=True)
        >>> right_snake = D.id(-x).transpose(left=False)
        >>> assert left_snake.simplify() == D.id(x) == right_snake.simplify()

        >>> from discopy.drawing import side_by_side
        >>> side_by_side(left_snake, D.id(x), right_snake, symbols=[
        ...     "$\\\\rightarrow$", "$\\\\leftarrow$"]).draw(
        ...             doctest="docs/_static/int/simplify.svg")

        .. image:: /_static/int/simplify.svg
            :align: center
        """
        return type(self)(self.inside.simplify(), self.dom, self.cod)

    @wraps(balanced.Diagram.naturality)
    def naturality(self, i: int, left=True, down=True, braid=None) -> Ribbon:
        return type(self)(
            self.inside.naturality(i, left, down, braid), self.dom, self.cod)

    def trace(self, n: int | tuple[int, int] = 1, left: bool = False
              ) -> Ribbon:
        """
        The trace of an integer diagram over the last ``n`` atoms of each half
        of its domain and codomain, or the first when ``left``, is the natural
        trace of its inside over the two halves at once, after the braids that
        bring them side by side on the right.

        Parameters:
            n : The number of atoms of each half to trace over, or one number
                per half.
            left : Whether to trace the atoms on the left or right.

        Example
        -------
        >>> from discopy.compact import Ty as T, Box, Diagram as D
        >>> a, a_, u, u_, b, b_ = map(T, ["a", "a'", "u", "u'", "b", "b'"])
        >>> A, U, B = Ty[T](a, a_), Ty[T](u, u_), Ty[T](b, b_)
        >>> f = Int(D)(
        ...     Box("f", a @ u @ u_ @ b_, b @ u @ u_ @ a_), A @ U, B @ U)
        >>> assert f.trace().dom == A and f.trace().cod == B
        >>> f.trace().draw(doctest="docs/_static/int/trace.svg")

        .. image:: /_static/int/trace.svg
            :align: center

        Note
        ----
        Integer diagrams are compact, so the trace is also the feedback loop
        made of cups and caps, up to the axioms of traced categories, which
        the hypergraph decides when the natural category is symmetric:

        >>> feedback = A @ Int(D).caps(U, -U) >> f @ -U\\
        ...     >> B @ Int(D).cups(U, -U)
        >>> assert f.trace().inside.to_hypergraph()\\
        ...     == feedback.inside.to_hypergraph()
        """
        (dom, traced), (cod, traced_cod) = (
            x.split(n, left)[::-1] if left else x.split(n, left)
            for x in (self.dom, self.cod))
        if traced != traced_cod:
            raise AxiomError(messages.NOT_TRACEABLE.format(traced, traced_cod))
        if not traced:
            return self
        (a, a_), (b, b_), (u, u_) = dom, cod, traced
        braid = self.natural_braid
        inside = braid(a @ b_, u) @ u_ >> self.inside >> braid(u, b @ a_) @ u_\
            if left else a @ braid(b_, u @ u_) >> self.inside >> b @ braid(
                u @ u_, a_)
        return type(self)(inside.trace(len(u @ u_)), dom, cod)

    def split_memory(
            self, n: int | tuple[int, int] | None = None,
            left: bool = False, *,
            dom: Ty | None = None, cod: Ty | None = None, mem: Ty | None = None
            ) -> tuple[Ty, Ty, Ty]:
        """
        The domain, codomain and memory of a trace, read off either form of
        :meth:`~discopy.abc.FeedbackCategory.feedback` with :meth:`Ty.split`,
        since an integer type is not a sequence: ``n`` counts the atoms of
        each half, or one number per half, one by default, and the memory is
        ``mem``, or what ``cod`` leaves of the codomain.

        Example
        -------
        >>> from discopy.compact import Ty as T, Box, Diagram as D
        >>> a, a_, u, u_ = map(T, ["a", "a'", "u", "u'"])
        >>> A, U = Ty[T](a, a_), Ty[T](u, u_)
        >>> box = Box("f", a @ u @ u_ @ a_, a @ u @ u_ @ a_)
        >>> f = Int(D)(box, A @ U, A @ U)
        >>> assert f.split_memory() == f.split_memory(mem=U) == (A, A, U)
        >>> assert f.trace(mem=U) == f.trace() == f.feedback(cod=A)
        """
        if n is not None and (dom, cod, mem) != (None, None, None):
            raise TypeError(messages.FEEDBACK_FORMS)
        if mem is not None:
            n = self.memory_size(mem)
        elif cod is not None:
            n = tuple(  # ty: ignore[invalid-assignment]
                len(x) - len(y) for x, y in zip(self.cod, cod))
        (rest_dom, _), (rest_cod, traced) = (
            x.split(1 if n is None else n, left)[::-1] if left
            else x.split(1 if n is None else n, left)
            for x in (self.dom, self.cod))
        return (rest_dom if dom is None else dom,
                rest_cod if cod is None else cod,
                traced if mem is None else mem)

    def memory_size(self, mem: Ty) -> tuple[int, int]:
        """
        The number of atoms of each half of a memory, as :meth:`trace`
        counts them.

        Parameters:
            mem : The memory.
        """
        return tuple(map(len, mem))  # ty: ignore[invalid-return-type]

    @classmethod
    def twist(cls, dom: Ty) -> Ribbon:
        """
        The twist of an integer type is the trace of its braid, as in
        :mod:`~discopy.ribbon`.

        Parameters:
            dom : The integer type to twist.

        Example
        -------
        >>> X = Ty("X")
        >>> assert Ribbon.twist(X).dom == X == Ribbon.twist(X).cod
        """
        return cls.braid(dom, dom).trace(
            tuple(map(len, dom)))  # ty: ignore[invalid-argument-type]

    def curry(self, n: int | tuple[int, int] = 1, left: bool = True
              ) -> Ribbon:
        """
        The currying of an integer diagram is given by caps, as in any rigid
        category, over the last ``n`` atoms of each half of its domain, or the
        first when not ``left``.

        Parameters:
            n : The number of atoms of each half to curry, or one number per
                half.
            left : Whether to curry on the left or right.

        Example
        -------
        >>> from discopy.compact import Ty as T, Box, Diagram as D
        >>> x, x_, y, y_ = map(T, ["x", "x'", "y", "y'"])
        >>> X, Y = Ty[T](x, x_), Ty[T](y, y_)
        >>> f = Int(D)(Box("f", x @ y_, y @ x_), X, Y)
        >>> assert f.curry().dom == Ty[T]() and f.curry().cod == Y @ -X
        >>> assert f.curry().uncurry().inside.to_hypergraph()\\
        ...     == f.inside.to_hypergraph()
        """
        base, exponent = self.dom.split(n) if left\
            else self.dom.split(n, left=True)[::-1]
        if not exponent:
            return self
        if left:
            return base @ self.caps(exponent, -exponent) >> self @ -exponent
        return self.caps(-exponent, exponent) @ base >> -exponent @ self

    def base_and_exponent(self, n: int | tuple[int, int], left: bool
                          ) -> tuple[Ty, Ty]:
        """
        The base and exponent that :meth:`uncurry` evaluates, read off the
        codomain where the exponent comes dualised, i.e. with its halves
        exchanged.

        Parameters:
            n : The number of atoms of each half of the exponent, or one
                number per half.
            left : Whether to uncurry on the left or right.
        """
        n = n if isinstance(n, int) else n[::-1]
        base, exponent = self.cod.split(n) if left\
            else self.cod.split(n, left=True)[::-1]
        return base, -exponent

    def uncurry(self, n: int | tuple[int, int] = 1, left: bool = True
                ) -> Ribbon:
        """
        The uncurrying of an integer diagram is its evaluation, as in any
        rigid category, over the exponent at the end of its codomain, or at
        the start when not ``left``.

        Parameters:
            n : The number of atoms of each half of the exponent, or one
                number per half.
            left : Whether to uncurry on the left or right.
        """
        base, exponent = self.base_and_exponent(n, left)
        if not exponent:
            return self
        return self @ exponent >> self.ev(base, exponent, True) if left\
            else exponent @ self >> self.ev(base, exponent, False)

    def rotate(self, left: bool = False) -> Ribbon:
        """
        The rotation of an integer diagram is its :meth:`transpose`, since it
        has no box to rotate.

        Parameters:
            left : Whether to rotate left or right.
        """
        return self.transpose(left)

    l = property(lambda self: self.rotate(left=True))
    r = property(lambda self: self.rotate(left=False))
    conjugate = pivotal.Diagram.conjugate
    boxes = property(lambda self: self.inside.boxes)
    to_drawing = lambda self: self.inside.to_drawing()


class Compact(Ribbon, CompactCategory):
    """
    Integer diagrams over a symmetric traced :attr:`natural` category form its
    free compact category :cite:p:`JoyalEtAl96`: the braid of the
    :attr:`natural` category is its own inverse and its twist the identity,
    so that it needs neither a dagger nor a twist.

    Example
    -------
    The category of boolean matrices with the direct sum has a trace given
    by reflexive transitive closure. We can use it to check the snake
    equations:

    >>> from discopy.abc import Nat
    >>> from discopy.matrix import Matrix
    >>> T, D = Ty[Nat], Compact[Matrix[bool]]
    >>> two = T(Nat(2), Nat(2))
    >>> assert D.id(two).transpose()\\
    ...     == D.id(two)\\
    ...     == D.id(two).transpose(left=True)

    Python functions with tuples as tensor have neither dagger nor twist,
    their integer diagrams are the lenses of :mod:`~discopy.lens`:

    >>> from discopy.python import Function
    >>> R = Ty[Function.ob]((float, ), (float, ))
    >>> inside = Function(
    ...     lambda a, da: (a * a, 2 * a * da), (float, float), (float, float))
    >>> square = Int(Function)(inside, R, R)
    >>> assert (square @ square).inside(2., 3., 1., 1.) == (4., 9., 6., 4.)
    >>> assert (square >> square).dom == R == (square >> square).cod
    """
    @classmethod
    def checked_params(cls) -> tuple:
        """
        The free traced symmetric and compact categories, the default
        :attr:`natural` category and the one of the drawings.
        """
        return (cls.natural, compact.Diagram)

    natural = traced.Diagram

    @classmethod
    def natural_braid(
            cls, left: Ribbon.natural.ob, right: Ribbon.natural.ob,
            inverse: bool = False) -> Ribbon.natural:
        """
        The swap of the :attr:`natural` category, the other way around for
        its inverse.

        Parameters:
            left : The natural type on the left of the swap.
            right : The natural type on the right of the swap.
            inverse : Whether to take the inverse, from ``right @ left``.
        """
        return cls.natural.braid(*(right, left) if inverse else (
            left, right))  # ty: ignore[invalid-return-type]

    @classmethod
    def natural_twist(cls, dom: Ribbon.natural.ob, inverse: bool = False
                      ) -> Ribbon.natural:
        """
        The identity of the :attr:`natural` category, the twist of a
        symmetric category.

        Parameters:
            dom : The natural type to twist.
            inverse : Whether to take the inverse twist, the same.
        """
        # pylint: disable-next=unused-argument  # the twist is self-inverse
        return cls.natural.id(dom)

    @classmethod
    def twist(cls, dom: Ty) -> Ribbon:
        """
        The twist of an integer type, the identity.

        Parameters:
            dom : The integer type to twist.

        Example
        -------
        >>> from discopy import compact
        >>> X = Ty[compact.Ty]("x")
        >>> assert Int(compact.Diagram).twist(X)\\
        ...     == Int(compact.Diagram).id(X)
        """
        return cls.id(dom)

    @classmethod
    def swap(cls, left: Ty, right: Ty) -> Ribbon:
        """
        The swap of integer diagrams, their braid.

        Parameters:
            left : The object on the left of the swap.
            right : The object on the right of the swap.

        Example
        -------
        >>> from discopy.compact import Ty as T, Diagram as D
        >>> x, y = Ty[T]("x", "u"), Ty[T]("y", "v")
        >>> assert Int(D).swap(x, y) == Int(D).braid(x, y)
        """
        return cls.braid(left, right)

    @classmethod
    def permutation(cls, xs: Sequence[int], doms: Sequence[Ty]) -> Ribbon:
        xs = finset.Permutation(xs, len(doms))
        dom = cls.ob.tensor(*doms) if doms else cls.ob.unit()
        if xs.is_identity:
            return cls.id(dom)

        base = cls.natural
        positive = [ob.positive for ob in doms]
        negative = [doms[i].negative for i in reversed(xs)]
        inside = (
            base.permutation(xs, positive) @
            base.permutation(xs.rotate(), negative)
        )
        cod = cls.ob.tensor(*(doms[i] for i in xs)) if doms else cls.ob.unit()
        return cls(inside, dom, cod)


@dataclass
class Semicompact[natural](MonoidalCategory, TestableGeneric):
    """
    The geometry of delayed interaction: the Int construction with feedback
    in place of the trace, over a symmetric feedback :attr:`natural`
    category. A morphism from ``(x, x_)`` to ``(y, y_)`` is a ``forward`` leg
    ``x @ memory.delay() -> y @ residual`` and a ``backward`` leg
    ``residual @ y_ -> x_ @ memory``: the residual goes from the forward leg
    to the backward one at once, as in a lens of :mod:`~discopy.lens`, and
    the memory from the backward leg to the forward one a time step later.

    Parameters:
        dom (Pair) : The domain of the morphism.
        cod (Pair) : The codomain of the morphism.
        forward (natural) : The forward leg.
        backward (natural) : The backward leg.
        residual (natural.ob) : The residual, empty by default.
        memory (natural.ob) : The memory, empty by default.

    Note
    ----
    This is a compact semicategory, the structure of
    ``discolean/DisCoLean/Feedback/Compact.lean``, with the natural category
    both positive and negative:

    - :meth:`positive` embeds the natural category and :meth:`negative` its
      opposite. The half-delay from positive to negative is the identity of
      the natural category and the one back its delay, so that either
      composite is the delay.
    - :meth:`cup` goes from ``(x, x)`` to the unit and :meth:`cap` from the
      unit to ``(x.delay(), x)``: the cup turns a wire back at once and the
      cap a time step later. A morphism slides around either, through a
      half-delay.
    - The feedback of the natural category is the loop of a cap and a cup.

    Every pair has an identity, so this is a category, and what is semi is
    its compactness: the snake of a cap and a cup is the wait, from ``x`` to
    its delay, not the identity. Two morphisms are compared by their
    :meth:`comb`, see :meth:`Equation`, so a law holds as far as those of
    feedback do in the natural category: the free diagrams keep the two
    sides of sliding apart.

    Example
    -------
    >>> from discopy.feedback.symmetric import Ty as T, Box, Diagram as D
    >>> x, y, m = map(T, "xym")
    >>> S, id_ = Semicompact[D], Semicompact[D].id
    >>> f = Box("f", x @ m.delay(), y @ m)
    >>> loop = id_(S.ob(x)) @ S.cap(m)\\
    ...     >> id_(S.ob(T(), m)) @ S.positive(f) >> id_(S.ob(y)) @ S.cup(m)
    >>> assert S.Equation(S.positive(f.feedback(mem=m)), loop)

    >>> g = Box("g", x, y)
    >>> assert S.Equation(
    ...     id_(S.ob(x)) @ S.negative(g) >> S.cup(x),
    ...     id_(S.ob(T(), y)) @ S.positive(g) >> S.cup(y))

    >>> snake = id_(S.ob(x)) @ S.cap(x)\\
    ...     >> S.positive(D.swap(x, x.delay())) @ id_(S.ob(T(), x))\\
    ...     >> id_(S.ob(x.delay())) @ S.cup(x)
    >>> assert snake.comb() == D.swap(x, x.delay()).feedback(mem=x)
    """
    @classmethod
    def checked_params(cls) -> tuple:
        """
        None: the free feedback diagrams have no normal form to compare the
        feedback of a :meth:`comb` by yet.
        """
        return ()

    natural = traced.Diagram
    ob = classproperty(lambda cls: Pair[cls.natural.ob])

    dom: ob  # ty: ignore[invalid-type-form]
    cod: ob  # ty: ignore[invalid-type-form]
    forward: natural
    backward: natural
    residual: natural.ob = None  # ty: ignore[invalid-assignment]
    memory: natural.ob = None  # ty: ignore[invalid-assignment]

    @classmethod
    def Equation(cls, *terms: Semicompact, **params) -> AbstractEquation:
        """
        The equation of a law, compared by the boundary of its terms and
        their :meth:`comb` up to the equation of the :attr:`natural`
        category, whatever their residual and their memory.
        """
        return Equation(*terms, **params, up_to=lambda term: (
            term.dom, term.cod, quotient(cls.natural, term.comb())))

    def __post_init__(self):
        unit = self.natural.ob()
        self.residual, self.memory = (
            unit if x is None else x for x in (self.residual, self.memory))
        assert_isinstance(self.dom, self.ob)
        assert_isinstance(self.cod, self.ob)
        (x, x_), (y, y_) = self.dom, self.cod
        equal = self.natural.ob_equation
        for leg, dom, cod in (
                (self.forward, x @ self.delayed(self.memory),
                 y @ self.residual),
                (self.backward, self.residual @ y_, x_ @ self.memory)):
            assert_isinstance(leg, self.natural)
            if not (equal(leg.dom, dom) and equal(leg.cod, cod)):
                raise AxiomError(messages.TYPE_ERROR.format(
                    f"a leg from {dom} to {cod}", f"{leg.dom} -> {leg.cod}"))

    def is_composable(self, other: Semicompact) -> bool:
        """
        Whether two morphisms compose, each half of their common boundary
        compared as the :attr:`natural` category compares its objects, e.g.
        a stream of types up to a number of steps.

        >>> from discopy.feedback.symmetric import Ty as T
        >>> cup, cap = Semicompact.cup(T("x")), Semicompact.cap(T("x"))
        >>> assert cup.is_composable(cap) and not cap.is_composable(cup)
        """
        return all(self.natural.ob_equation(*halves)
                   for halves in zip(self.cod, other.dom))

    @classmethod
    def delayed(cls, dom: natural.ob) -> natural.ob:
        """
        The delay of an object of the :attr:`natural` category.

        >>> from discopy.feedback.symmetric import Ty as T
        >>> assert Semicompact.delayed(T("x")) == T("x").delay()
        """
        return cls.natural.id(dom).delay().dom

    @classmethod
    def id(cls, dom: ob = None  # ty: ignore[invalid-type-form]
           ) -> Semicompact:
        """
        The identity on a pair, with no residual and no memory.

        >>> from discopy.feedback.symmetric import Ty as T, Diagram as D
        >>> X = Pair[T](T("x"), T("x'"))
        >>> assert Semicompact.id(X).comb() == D.id(T("x", "x'"))
        """
        dom = cls.ob() if dom is None else dom
        return cls(dom, dom, *map(cls.natural.id, dom))

    @classmethod
    def positive(cls, forward: natural) -> Semicompact:
        """
        A morphism of the :attr:`natural` category going forward, between
        positive objects.

        >>> from discopy.feedback.symmetric import Ty as T, Box
        >>> f = Box("f", T("x"), T("y"))
        >>> assert Semicompact.positive(f).dom == Pair[T](T("x"))
        >>> assert Semicompact.positive(f).comb() == f
        """
        return cls(cls.ob(forward.dom), cls.ob(forward.cod), forward,
                   cls.natural.id(cls.natural.ob()))

    @classmethod
    def negative(cls, backward: natural) -> Semicompact:
        """
        A morphism of the :attr:`natural` category going backward, between
        negative objects, from its codomain to its domain.

        >>> from discopy.feedback.symmetric import Ty as T, Box
        >>> f = Box("f", T("x"), T("y"))
        >>> assert Semicompact.negative(f).dom == Pair[T](T(), T("y"))
        >>> assert Semicompact.negative(f).comb() == f
        """
        unit = cls.natural.ob()
        return cls(cls.ob(unit, backward.cod), cls.ob(unit, backward.dom),
                   cls.natural.id(unit), backward)

    @classmethod
    def cup(cls, dom: natural.ob) -> Semicompact:
        """
        The cup of an object, from it on both sides to the unit: it goes
        forward into the residual and comes back at once.

        >>> from discopy.feedback.symmetric import Ty as T, Diagram as D
        >>> x = T("x")
        >>> assert Semicompact.cup(x).dom == Pair[T](x, x)
        >>> assert Semicompact.cup(x).comb() == D.id(x)
        """
        identity = cls.natural.id(dom)
        return cls(cls.ob(dom, dom), cls.ob(), identity, identity, dom)

    @classmethod
    def cap(cls, dom: natural.ob) -> Semicompact:
        """
        The cap of an object, from the unit to it on the negative side and
        its delay on the positive one: it goes backward into the memory and
        comes forward a time step later.

        >>> from discopy.feedback.symmetric import Ty as T, Diagram as D
        >>> x = T("x")
        >>> assert Semicompact.cap(x).cod == Pair[T](x.delay(), x)
        >>> assert Semicompact.cap(x).comb()\\
        ...     == D.swap(x, x.delay()).feedback(mem=x)
        """
        delayed, identity = cls.delayed(dom), cls.natural.id
        return cls(cls.ob(), cls.ob(delayed, dom), identity(delayed),
                   identity(dom), memory=dom)

    @unbiased
    def then(self, other: Semicompact) -> Semicompact:
        """
        The composition tensors the residuals and the memories: the forward
        legs compose forward and the backward legs backward.

        Parameters:
            other : The morphism to compose with.

        Example
        -------
        >>> from discopy.feedback.symmetric import Ty as T, Box
        >>> x, x_, y, y_, z, z_, r, s, m, n = map(
        ...     T, ["x", "x'", "y", "y'", "z", "z'", "r", "s", "m", "n"])
        >>> X, Y, Z = Pair[T](x, x_), Pair[T](y, y_), Pair[T](z, z_)
        >>> f = Semicompact(X, Y, Box("f", x @ m.delay(), y @ r),
        ...                 Box("f'", r @ y_, x_ @ m), r, m)
        >>> g = Semicompact(Y, Z, Box("g", y @ n.delay(), z @ s),
        ...                 Box("g'", s @ z_, y_ @ n), s, n)
        >>> assert (f >> g).residual == r @ s and (f >> g).memory == m @ n
        >>> assert (f >> g).backward == r @ g.backward >> f.backward @ n
        >>> (f >> g).draw(doctest="docs/_static/int/semicompact-then.svg")

        .. image:: /_static/int/semicompact-then.svg
            :align: center
        """
        assert_isinstance(other, type(self))
        assert_iscomposable(self, other)
        identity, swap = self.natural.id, self.natural.swap
        delayed, z = self.delayed(other.memory), other.cod.positive
        forward = self.forward @ identity(delayed)\
            >> identity(self.cod.positive) @ swap(self.residual, delayed)\
            >> other.forward @ identity(self.residual)\
            >> identity(z) @ swap(other.residual, self.residual)
        backward = identity(self.residual) @ other.backward\
            >> self.backward @ identity(other.memory)
        return type(self)(
            self.dom, other.cod, forward, backward,
            self.residual @ other.residual, self.memory @ other.memory)

    @unbiased
    def tensor(self, other: Semicompact) -> Semicompact:
        """
        The tensor puts the forward legs side by side and the backward legs
        too, tensoring the residuals and the memories.

        Parameters:
            other : The morphism to tensor with.

        Example
        -------
        >>> from discopy.feedback.symmetric import Ty as T, Box, Diagram as D
        >>> x, y = T("x"), T("y")
        >>> f, g = Box("f", x, y), Box("g", x, y)
        >>> S = Semicompact[D]
        >>> assert (S.positive(f) @ S.negative(g)).comb() == f @ g
        """
        assert_isinstance(other, type(self))
        identity, swap = self.natural.id, self.natural.swap
        (x, x_), (y, y_) = self.dom, self.cod
        (z, z_), (w, w_) = other.dom, other.cod
        forward = identity(x) @ swap(z, self.delayed(self.memory))\
            @ identity(self.delayed(other.memory))\
            >> self.forward @ other.forward\
            >> identity(y) @ swap(self.residual, w) @ identity(other.residual)
        backward = identity(self.residual) @ swap(other.residual, y_)\
            @ identity(w_) >> self.backward @ other.backward\
            >> identity(x_) @ swap(self.memory, z_) @ identity(other.memory)
        return type(self)(
            self.dom @ other.dom, self.cod @ other.cod, forward, backward,
            self.residual @ other.residual, self.memory @ other.memory)

    def comb(self):
        """
        The morphism ``dom.positive @ cod.negative -> cod.positive @
        dom.negative`` of the :attr:`natural` category: the two legs side by
        side, the residual the wire between them and the memory fed back.
        A morphism to the unit is a morphism of the natural category from
        its positive half to its negative one, so that composing with one
        then taking the comb runs a morphism on it.

        >>> from discopy.feedback.symmetric import Ty as T, Box
        >>> x, x_, y, y_, r, m = map(T, ["x", "x'", "y", "y'", "r", "m"])
        >>> f = Semicompact(
        ...     Pair[T](x, x_), Pair[T](y, y_), Box("f", x @ m.delay(), y @ r),
        ...     Box("f'", r @ y_, x_ @ m), r, m)
        >>> assert f.comb().dom == x @ y_ and f.comb().cod == y @ x_
        >>> f.comb().draw(doctest="docs/_static/int/semicompact-comb.svg")

        .. image:: /_static/int/semicompact-comb.svg
            :align: center
        """
        identity, swap = self.natural.id, self.natural.swap
        (x, x_), (y, y_) = self.dom, self.cod
        inside = identity(x) @ swap(y_, self.delayed(self.memory))\
            >> self.forward @ identity(y_) >> identity(y) @ self.backward
        return inside.feedback(dom=x @ y_, cod=y @ x_, mem=self.memory)

    def draw(self, **params):
        """ The drawing of a morphism is that of its :meth:`comb`. """
        return self.comb().draw(**params)


class Functor(cat.Functor):
    """
    The action of the Int construction on a traced functor ``F : C -> D``,
    i.e. the functor ``Int(F) : Int(C) -> Int(D)`` applying ``F`` to both
    halves of a type and to the inside of a diagram.

    Parameters:
        functor : The traced functor ``F`` between balanced traced categories.

    Example
    -------
    >>> from discopy.compact import Ty as T, Box, Diagram as D, Functor as F
    >>> x, y = T("x"), T("y")
    >>> G = F({x: y, y: x}, {Box("f", x, y): Box("g", y, x)}, cod=D)
    >>> f = Int(D)(Box("f", x, y), Ty[T](x), Ty[T](y))
    >>> assert Int(G)(f) == Int(D)(Box("g", y, x), Ty[T](y), Ty[T](x))
    >>> assert Int(G).dom is Int(D) is Int(G).cod
    """
    def __init__(self, functor: cat.Functor):
        assert_isinstance(functor, cat.Functor)
        self.functor = functor
        super().__init__(self, self,
                         dom=Int(functor.dom), cod=Int(functor.cod))

    @classmethod
    def id(cls, dom: type[Ribbon] | None = None) -> Functor:
        """
        The identity on integer diagrams over a free category, the action of
        the identity functor on it.

        Parameters:
            dom : The category of integer diagrams, :class:`Ribbon` by
                default.

        Example
        -------
        >>> from discopy import compact
        >>> X = Ty[compact.Ty]("x")
        >>> I = Functor.id(Int(compact.Diagram))
        >>> assert I(X) == X and I(Int(compact.Diagram).id(X))\\
        ...     == Int(compact.Diagram).id(X)
        """
        natural = (dom or Ribbon).natural
        return cls(natural.Functor.id(natural))

    @unbiased
    def then(self, other: Functor) -> Functor:
        """
        The composition of the actions of two functors, the action of their
        composite: ``Int(F) >> Int(G) == Int(F >> G)``. Any
        other functor is composed as by :meth:`cat.Functor.then
        <discopy.cat.Functor.then>`, an identity dropped.

        Parameters:
            other : The other functor with which to compose.

        Example
        -------
        >>> F = Functor.id()
        >>> assert F >> cat.Functor.id(F.cod) == F
        """
        if isinstance(other, Functor):
            return type(self)(self.functor.then(other.functor))
        plain = cat.Functor(self, self, dom=self.dom, cod=self.cod)
        composite = plain.then(other)
        return self if composite is plain else composite

    def __call__(self, other):
        if isinstance(other, self.dom.ob):
            return self.cod.ob(*map(self.functor, other))
        if isinstance(other, self.dom):
            return self.cod(self.functor(other.inside),
                            self(other.dom), self(other.cod))
        raise TypeError(messages.TYPE_ERROR.format(
            Ribbon, factory_name(type(other))))

    def __eq__(self, other):
        return type(self) is type(other) and self.functor == other.functor

    def __repr__(self):
        return f"{factory_name(type(self))}({self.functor!r})"

    def to_tree(self) -> dict:
        """
        Serialise the action of a functor as the tree of the functor.

        >>> from discopy.compact import Ty as T, Box, Diagram as D
        >>> from discopy.utils import dumps, loads
        >>> x = T("x")
        >>> F = Int(D.Functor({x: x}, {}, cod=D))
        >>> assert loads(dumps(F)) == F
        """
        return {"factory": factory_name(type(self)),
                "functor": self.functor.to_tree()}

    @classmethod
    def from_tree(cls, tree: dict) -> Functor:
        """ Decode a serialised action of a functor, see :meth:`to_tree`. """
        return cls(from_tree(tree["functor"]))


@overload
def Int(C: cat.Functor) -> Functor: ...


@overload
def Int(C: type) -> type[Ribbon]: ...


def Int(C: type | cat.Functor) -> type[Ribbon] | Functor:
    """
    The Int construction :cite:p:`JoyalEtAl96`: the free compact category
    :class:`Compact` on a symmetric traced category ``C``, or else the free
    ribbon category :class:`Ribbon` on a balanced traced one, with
    :class:`Ty` as objects in both, and its action on a traced functor
    between them, a :class:`Functor`.

    Parameters:
        C : A balanced traced category, i.e. an arrow type, or a
            traced functor between two of them.

    Raises:
        TypeError : When ``C`` is not a balanced traced category, or a
            functor whose domain or codomain is not.

    Example
    -------
    >>> from discopy import compact, ribbon, symmetric
    >>> assert Int(ribbon.Diagram) is Ribbon[ribbon.Diagram]
    >>> assert Int(compact.Diagram) is Compact[compact.Diagram]
    >>> Int(symmetric.Diagram)
    Traceback (most recent call last):
    ...
    TypeError: symmetric.Diagram is not a balanced traced category.
    >>> Int(symmetric.Functor({}, {}, cod=compact.Diagram))
    Traceback (most recent call last):
    ...
    TypeError: symmetric.Diagram is not a balanced traced category.
    """
    if isinstance(C, cat.Functor):
        return Functor(C)
    if isinstance(C, type) and issubclass(C, TracedCategory):
        if issubclass(C, SymmetricCategory):
            return Compact[C]
        if issubclass(C, BalancedCategory):
            return Ribbon[C]
    raise TypeError(messages.NOT_BALANCED_TRACED.format(
        factory_name(C) if isinstance(C, type) else C))


Id = Ribbon.id

for name in (
        "looping_left", "looping_right",
        "trace_iteration_left", "trace_iteration_right",
        "tightening_left", "tightening_right",
        "currying_eta_left", "currying_eta_right",
        "currying_naturality_left", "currying_naturality_right",
        "joining", "tightening", "looping",
        "strength", "feedback_right", "trace_left",
        "trace_right", "curry_left", "curry_right", "trace_duals"):
    setattr(Ribbon, name, getattr(RibbonCategory, name).inapplicable(
        messages.PAIR_LENGTH))
Compact.currying_symmetry = CompactCategory.currying_symmetry.inapplicable(
    messages.PAIR_LENGTH)

Compact[compact.Diagram].dagger_involution_rigid\
    = MonoidalCategory.dagger_involution.weaken(within=RigidCategory)
Compact[compact.Diagram].dagger_contravariance_rigid\
    = MonoidalCategory.dagger_contravariance.weaken(within=RigidCategory)
Compact[compact.Diagram].dagger_monoidality_symmetric\
    = MonoidalCategory.dagger_monoidality.weaken(
        within=SymmetricCategory)


@category
class Net(compact.Diagram):
    """
    An interaction net :cite:p:`Lafont97` is a compact diagram whose boxes
    are :class:`Agent`, wired by cups, caps and swaps, with no spiders.

    Wires are typed: an agent with principal port ``A`` meets one with
    principal port ``A.r`` on a cup, and the two make an active pair.

    Parameters:
        inside (compact.Layer) : The layers of the net.
        dom (compact.Ty) : The domain of the net, i.e. its input.
        cod (compact.Ty) : The codomain of the net, i.e. its output.

    Example
    -------
    >>> A = compact.Ty("A")
    >>> gamma, gamma_r = Agent("γ", A @ A, A), Agent("γ", A.r @ A.r, A.r)
    >>> pair = gamma @ gamma_r >> Net.cups(A, A.r)
    >>> assert isinstance(pair, Net) and pair.cod == compact.Ty()
    >>> assert pair.to_hypergraph().to_diagram().boxes[:2] == [
    ...     gamma, gamma_r]
    """
    ob = compact.Ty
    Trace = classmethod(compact.Diagram.dual_trace.__func__)

    @classmethod
    def environment(cls) -> dict:
        """
        The namespace of a compact diagram, with ``Id`` and ``Ty`` those of a
        net rather than those of :class:`Ribbon`, which this module binds.

        >>> X = compact.Ty("X")
        >>> assert eval(str(Net.id(X)), Net.str_environment(Net.id(X)))\\
        ...     == Net.id(X)
        """
        return {**super().environment(), "Id": cls.id, "Ty": compact.Ty}

    @classmethod
    def strategy(cls, *, dom=None, cod=None, **params):
        """
        Generate nets of the :func:`combinators` on one wire, typed or
        self-dual, each agent upright or upside down and each duplicator
        labelled or not, their ports wired at random: any two on a self-dual
        wire, an output to an input otherwise, with free ports to even them
        out, and one box on each layer. Given a ``dom`` or a ``cod``, the
        free ports end on erasers and each wire of the boundary on one of
        its own.

        Parameters:
            dom : The domain of the net, drawn if None.
            cod : The codomain of the net, drawn if None.
            params : Ignored, the matrix passes those of a diagram.

        Example
        -------
        >>> from hypothesis import find
        >>> net = find(Net.strategy(), lambda net: len(net.boxes) > 2)
        >>> assert isinstance(net, Net)
        >>> X, Y = compact.Ty("X"), compact.Ty("Y")
        >>> net = find(Net.strategy(dom=X, cod=Y.r), lambda net: True)
        >>> assert (net.dom, net.cod) == (X, Y.r)
        """
        # pylint: disable=unused-argument  # a net is drawn the same way
        from hypothesis import strategies as st

        def erasers(typ: compact.Ty, upside_down: bool) -> Net:
            return cls.id().tensor(*(
                Agent("ε", compact.Ty(), x)[::-1 if upside_down else 1]
                for x in typ))

        @st.composite
        def graphs(draw) -> cospan.hypergraph.Hypergraph:
            typ = draw(st.sampled_from(
                [compact.Ty("x"), compact.Ty(hypergraph.Wire("x"))]))
            self_dual = typ.r == typ
            cells = draw(st.lists(st.tuples(
                st.sampled_from("γδε"), st.sampled_from([None, 0, 1]),
                st.booleans()), max_size=10))
            boxes, ends = [], []
            for j, (name, label, dagger) in enumerate(cells):
                agent = Agent(name, typ ** (0 if name == "ε" else 2), typ,
                              data=label if name == "δ" else None)
                boxes.append(agent[::-1] if dagger else agent)
                ends.append(((j, int(not dagger), 0), not dagger))
                ends += [((j, int(dagger), i), dagger)
                         for i in range(len(agent.dom))]
            extra = draw(st.integers(0, 2))
            outputs = [end for end, out in ends if out or self_dual]
            inputs = [end for end, out in ends if not out and not self_dual]
            n_dom = 0 if self_dual\
                else extra + max(0, len(inputs) - len(outputs))
            n_cod = 2 * extra + len(outputs) % 2 if self_dual\
                else extra + max(0, len(outputs) - len(inputs))
            outputs += [("dom", i) for i in range(n_dom)]
            inputs += [("cod", i) for i in range(n_cod)]
            if self_dual:
                ends = draw(st.permutations(outputs + inputs))
                wires = list(zip(ends[::2], ends[1::2]))
            else:
                wires = list(zip(outputs, draw(st.permutations(inputs))))
            boundary = {"dom": [0] * n_dom, "cod": [0] * n_cod}
            box_wires = [[[0] * len(b.dom), [0] * len(b.cod)] for b in boxes]
            for spider, wire in enumerate(wires):
                for end in wire:
                    if end[0] in boundary:
                        boundary[end[0]][end[1]] = spider
                    else:
                        box_wires[end[0]][end[1]][end[2]] = spider
            factory = cospan.hypergraph.Hypergraph
            return factory[cls](  # ty: ignore[invalid-type-form]
                typ ** n_dom, typ ** n_cod, tuple(boxes), (
                    tuple(boundary["dom"]), tuple(
                        (tuple(d), tuple(c)) for d, c in box_wires),
                    tuple(boundary["cod"])),
                (typ, ) * (len(wires) + draw(st.integers(0, 1))))

        nets = graphs().map(
            lambda graph: cast(Net, graph.to_diagram().to_staircases()))
        if dom is None and cod is None:
            return nets
        dom, cod = (compact.Ty() if x is None else x for x in (dom, cod))
        return nets.map(lambda net: erasers(dom, True) @ (
            erasers(net.dom, False) >> net >> erasers(net.cod, True))
            @ erasers(cod, False))

    @classmethod
    def sharing(cls, term: terms.Term) -> Net:
        """
        The sharing graph of a lambda term, i.e. the call-by-name coding of
        :cite:t:`GonthierEtAl92` in the agents of :func:`lamping`, from a
        port for each of its free variables, then each of its constants, to
        its root, on a self-dual wire.

        A term of level ``i`` has its agents at the level ``i``, the
        argument of an application being one level up, i.e. in a box. An
        abstraction ``λ`` has the root as principal port, then the body and
        the variable, with an eraser ``ε`` if the variable does not occur.
        An application ``@`` has the function as principal port, then the
        result and the argument. A variable is a croissant, which opens the
        box that is substituted for it. Each variable free in an argument
        leaves its box through a bracket, and a fan ``δ`` shares it with
        its occurrences in the function.

        Parameters:
            term : The lambda term, made of variables, constants,
                applications and abstractions.

        Raises:
            TypeError : When the term has a tuple, a projection or a let.

        Example
        -------
        >>> X = terms.Ty("X")
        >>> f, x = terms.Variable("f", X >> X), terms.Variable("x", X)
        >>> two = terms.Lambda(f, terms.Lambda(x, f(f(x))))
        >>> net = Net.sharing(two)
        >>> assert not net.dom and len(net.cod) == 1
        >>> assert sorted((box.name, box.data) for box in net.boxes
        ...               if isinstance(box, Agent)) == [
        ...     ("@", 0), ("@", 1), ("bracket", 0), ("bracket", 0),
        ...     ("bracket", 1), ("croissant", 0), ("croissant", 1),
        ...     ("croissant", 2), ("δ", 0), ("λ", 0), ("λ", 0)]
        >>> assert len(Net.sharing(f(x)).dom) == 2
        >>> Net.sharing(terms.Tuple(x, x))
        Traceback (most recent call last):
         ...
        TypeError: Expected a variable, a constant, an application or an \
abstraction, got closed.copydiscard.Tuple instead.
        """
        wire = compact.Ty(hypergraph.Wire("x"))
        boxes: list[Agent] = []
        box_wires: list[tuple[tuple[int, ...], tuple[int]]] = []
        spiders = count()

        def agent(name: str, auxiliary: tuple, level: int | None = None,
                  principal: int | None = None) -> int:
            principal = next(spiders) if principal is None else principal
            boxes.append(
                Agent(name, wire ** len(auxiliary), wire, data=level))
            box_wires.append((auxiliary, (principal, )))
            return principal

        def encode(term: terms.Term, level: int) -> tuple[int, dict]:
            if isinstance(term, (terms.Variable, terms.Constant)):
                root = next(spiders)
                return root, {term: agent("croissant", (root, ), level)}
            if isinstance(term, terms.Lambda):
                body, ports = encode(term.body, level)
                var = ports.pop(term.var) if term.var in ports\
                    else agent("ε", ())
                return agent("λ", (body, var), level), ports
            if not isinstance(term, terms.Application):
                raise TypeError(messages.NOT_A_LAMBDA_TERM.format(
                    factory_name(type(term))))
            function, ports = encode(term.function, level)
            argument, inner = encode(term.argument, level + 1)
            root = next(spiders)
            agent("@", (root, argument), level, function)
            for var, port in inner.items():
                port = agent("bracket", (port, ), level)
                ports[var] = agent("δ", (ports[var], port), level)\
                    if var in ports else port
            return root, ports
        root, ports = encode(term, 0)
        variables = dict.fromkeys(term.freevars + term.constants)
        factory = cospan.hypergraph.Hypergraph
        graph = factory[cls](  # ty: ignore[invalid-type-form]
            wire ** len(variables), wire, tuple(boxes), (
                tuple(ports[var] for var in variables), tuple(box_wires),
                (root, )), (wire, ) * next(spiders))
        return cast(Net, graph.to_diagram())

    @classmethod
    def abstract(cls, term: terms.Term, levels: dict | None = None) -> Net:
        """
        The net of a lambda term for the abstract algorithm, i.e. its
        :meth:`sharing` graph with no croissant and no bracket: abstractions
        and applications with no level, and each fan that contracts a
        variable at the level ``levels`` gives it, ``0`` by default, e.g. the
        box depth of its binder in a typing in elementary affine logic
        :cite:p:`CoppolaMartini06`. Under :func:`lamping` it reduces as the
        abstract algorithm, which is correct when the levels come from such
        a typing, and :meth:`to_sharing` reads it back.

        Parameters:
            term : The lambda term.
            levels : The level of the fans of each bound variable.

        Example
        -------
        >>> X = terms.Ty("X")
        >>> f, x = terms.Variable("f", X >> X), terms.Variable("x", X)
        >>> two = terms.Lambda(f, terms.Lambda(x, f(f(x))))
        >>> assert sorted((box.name, box.data) for box in Net.abstract(
        ...     two, {f: 1}).boxes if isinstance(box, Agent)) == [
        ...     ("@", None), ("@", None), ("δ", 1), ("λ", None), ("λ", None)]
        """
        levels = levels or {}
        wire = compact.Ty(hypergraph.Wire("x"))
        boxes: list[Agent] = []
        box_wires: list[tuple[tuple[int, ...], tuple[int]]] = []
        spiders = count()

        def agent(name: str, auxiliary: tuple, level: int | None = None,
                  principal: int | None = None) -> int:
            principal = next(spiders) if principal is None else principal
            boxes.append(
                Agent(name, wire ** len(auxiliary), wire, data=level))
            box_wires.append((auxiliary, (principal, )))
            return principal

        def encode(term: terms.Term) -> tuple[int, dict]:
            if isinstance(term, (terms.Variable, terms.Constant)):
                root = next(spiders)
                return root, {term: root}
            if isinstance(term, terms.Lambda):
                body, ports = encode(term.body)
                var = ports.pop(term.var) if term.var in ports\
                    else agent("ε", ())
                return agent("λ", (body, var)), ports
            if not isinstance(term, terms.Application):
                raise TypeError(messages.NOT_A_LAMBDA_TERM.format(
                    factory_name(type(term))))
            (function, ports), (argument, inner) = map(
                encode, (term.function, term.argument))
            root = next(spiders)
            agent("@", (root, argument), principal=function)
            for var, port in inner.items():
                ports[var] = agent("δ", (ports[var], port), levels.get(
                    var, 0)) if var in ports else port
            return root, ports
        root, ports = encode(term)
        variables = dict.fromkeys(term.freevars + term.constants)
        factory = cospan.hypergraph.Hypergraph
        graph = factory[cls](  # ty: ignore[invalid-type-form]
            wire ** len(variables), wire, tuple(boxes), (
                tuple(ports[var] for var in variables), tuple(box_wires),
                (root, )), (wire, ) * next(spiders))
        return cast(Net, graph.to_diagram())

    def to_sharing(self) -> Net:
        """
        The :meth:`sharing` graph of a net of abstractions, applications,
        erasers and fans with a level each, e.g. a net from :meth:`abstract`
        reduced by the abstract algorithm: croissants and brackets added, so
        that its :meth:`readback` is the term the net computes, see
        :func:`boxing`.

        Example
        -------
        Each of two quantifiers applies the same predicate to the variable
        it binds. The abstract algorithm shares the predicate's body between
        them, with a fan on its result, i.e. on a truth value, and one that
        unshares the variable: no term has that shape, and its sharing graph
        reads back the beta normal form all the same.

        >>> U = terms.Ty(terms.Unitype())
        >>> every, some, both, sleeps = (terms.Variable(name, U)
        ...     for name in ("every", "some", "both", "sleeps"))
        >>> P, x, y = (terms.Variable(name, U) for name in "Pxy")
        >>> term = terms.Lambda(P, both(every(terms.Lambda(x, P(x))))(
        ...     some(terms.Lambda(y, P(y)))))(terms.Lambda(x, sleeps(x)))
        >>> reduced = Net.abstract(term).reduce(lamping)
        >>> assert ("δ", 0) in [(box.name, box.data) for box in reduced.boxes
        ...     if isinstance(box, Agent)]
        >>> shared = Rewriter(reduced.to_sharing().to_hypergraph())
        >>> print(shared.readback(*term.freevars))
        both(every(U(lambda x0: sleeps(x0))))(some(U(lambda x0: sleeps(x0))))
        """
        return cast(Net, boxing(self.to_hypergraph()).to_diagram())

    def readback(self, *variables: terms.Variable | terms.Constant,
                 cod: terms.Ty | None = None,
                 max_lambdas: int | None = None) -> terms.Term:
        """
        The lambda term the net computes, read back through the
        :func:`Int` construction on partial functions, i.e. the
        :func:`readback` of its :class:`Execution`: the beta normal form of
        a term from its :meth:`sharing` graph, with no reduction, and the
        same once the net is reduced.

        Parameters:
            variables : Its free variables and constants, one for each port
                of the domain.
            cod : The type of the term, untyped if None.
            max_lambdas : How many abstractions to try at each node at most.

        Example
        -------
        >>> X = terms.Ty("X")
        >>> f, x = terms.Variable("f", X >> X), terms.Variable("x", X)
        >>> identity = terms.Lambda(x, x)
        >>> net = Net.sharing(terms.Lambda(f, f)(identity)(x))
        >>> reduced = net.reduce(lamping)
        >>> assert net.readback(x, cod=X) == x == reduced.readback(x, cod=X)
        >>> assert [box.name for box in reduced.boxes if isinstance(
        ...     box, Agent)] == ["croissant", "bracket", "croissant"]
        """
        return readback(
            Execution()(self).inside, *variables, cod=cod,
            max_lambdas=max_lambdas)

    @axiom
    def strong_confluence(cls, net: Self) -> Equation:
        """
        Lafont's strong confluence :cite:p:`Lafont97`: any two active pairs
        of a net, rewritten one after the other, give the same net in either
        order, up to its :meth:`to_hypergraph`, so that every reduction to a
        normal form takes the same number of steps.

        It is checked for the :func:`combinators`, and Lafont's proof holds
        for any :data:`System` that rewrites ``α >> β.dagger()`` and
        ``β >> α.dagger()`` alike: two active pairs share no agent, and the
        rule of each is the same whichever goes first.
        """
        graph = net.to_hypergraph()
        probe = Rewriter(graph)
        spiders = [spider for spider in range(graph.n_spiders)
                   if probe.redex(combinators, spider) is not None]

        def rewrite(*spiders: int) -> cospan.hypergraph.Hypergraph:
            rewriter = Rewriter(graph)
            for spider in map(rewriter.find, spiders):
                pair, rule = cast(tuple, rewriter.redex(combinators, spider))
                rewriter.step(spider, pair, rule)
            return rewriter.to_hypergraph()
        pairs = list(combinations(spiders, 2))
        return Equation(tuple(rewrite(s, t) for s, t in pairs),
                        tuple(rewrite(t, s) for s, t in pairs))

    def beside(self, i: int) -> int:
        """
        The number of boxes right under agent ``i`` of a net with one box in
        each layer that its principal wire runs beside, all on the same
        side of it, i.e. those an interchanger moves above it as one block,
        see :meth:`Interaction.at`.

        Parameters:
            i : The index of an agent with its principal port as output.

        Example
        -------
        >>> A = compact.Ty("A")
        >>> alpha, f = Agent("α", A, A), Agent("f", A @ A, A)
        >>> net = alpha @ A @ A >> A @ f[::-1] @ A >> A @ A @ f\\
        ...     >> A @ f >> alpha[::-1] @ A
        >>> assert net.beside(0) == 3
        """
        port, sides = self.offsets[i], []
        for box, offset in zip(self.boxes[i + 1:], self.offsets[i + 1:]):
            left = offset + len(box.dom) <= port
            if offset <= port < offset + len(box.dom)\
                    or sides and left != sides[0]:
                break
            port += (len(box.cod) - len(box.dom)) * left
            sides.append(left)
        return len(sides)

    def reduce(self, system: System, max_steps: int | None = None) -> Net:
        """
        Rewrite the active pairs of a net with an interaction
        :data:`System` until none is left, in place on its hypergraph with
        a :class:`Rewriter`: each step costs the size of its rule.

        Parameters:
            system : The rules of the active pairs.
            max_steps : How many steps to take at most, unbounded if None.

        Raises:
            RuntimeError : If ``max_steps`` steps leave an active pair.

        Example
        -------
        Lafont's :cite:p:`Lafont97` Fig. 11 reduces to two wires in five
        steps. Its combinators are untyped, i.e. their wire is self-dual: a
        :class:`~discopy.hypergraph.Wire` in a compact type, with no spiders.

        >>> from discopy import hypergraph
        >>> x = compact.Ty(hypergraph.Wire("x"))
        >>> gamma, delta = Agent("γ", x @ x, x), Agent("δ", x @ x, x)
        >>> fig11 = (Net.caps(x, x) >> delta[::-1] @ delta[::-1]
        ...     >> x @ Net.cups(x, x) @ x >> gamma[::-1].transpose()
        ...     >> delta[::-1] >> gamma[::-1] @ gamma[::-1])
        >>> assert fig11.reduce(combinators).to_hypergraph()\\
        ...     == (Net.caps(x, x) @ Net.caps(x, x)).to_hypergraph()
        >>> fig11.reduce(combinators, max_steps=4)
        Traceback (most recent call last):
         ...
        RuntimeError: Exceeded 4 reduction steps.
        """
        rewriter = Rewriter(self.to_hypergraph())
        rewriter.interact(system, max_steps)
        return cast(Net, rewriter.to_hypergraph().to_diagram())

    def reduction(self, system: System) -> rewrite.Rewrite:
        """
        The rewrite of the net to its normal form under ``system``, one
        :class:`Interaction` at a time, each of the first agent in an active
        pair, see :meth:`Interaction.at`, or, when no pair meets through
        permutations alone, of the first whose principal wire winds through
        cups and caps, see :meth:`Interaction.around`. It runs for ever when
        the net has no normal form.

        Two upright agents that meet on a cup, or two upside down on a cap,
        are left: their interaction needs the rotation of an agent.

        Parameters:
            system : The interaction system.

        Raises:
            AxiomError : When a layer has more than one box, e.g. after
                :meth:`foliation`, rather than miss an active pair.

        Example
        -------
        >>> A = compact.Ty("A")
        >>> gamma, delta = Agent("γ", A @ A, A), Agent("δ", A @ A, A)
        >>> epsilon = Agent("ε", compact.Ty(), A)
        >>> net = epsilon @ epsilon >> gamma >> delta[::-1]
        >>> reduction = net.reduction(combinators)
        >>> print(reduction.cod)
        ε >> A @ ε >> A @ A @ ε >> A @ A @ A @ ε \
>> Permutation(A @ A @ A @ A, [0, 2, 1, 3]) >> γ @ A @ A >> A @ γ
        >>> for step in reduction.inside: print(*step.steps)
        Interaction(γ, δ)
        Interchanging(ε, ε, left=True)
        Interaction(ε, δ)
        Interchanging(ε, ε >> A @ ε)
        Interaction(ε, δ)
        """
        result = self.Rewrite.id(self)
        while True:
            if any(len(layer.boxes) != 1 for layer in result.cod.inside):
                raise AxiomError(messages.NOT_ONE_BOX_EACH.format(result.cod))
            for at, i in product(
                    (Interaction.at, Interaction.around),
                    range(len(result.cod))):
                try:
                    result >>= at(result.cod, i, system)
                    break
                except AxiomError:
                    continue
            else:
                return result


@Net.extend
class Box(compact.Box, Net):
    """
    A box in an interaction net: an :class:`Agent`, or a cup, a cap or a
    swap wiring agents together.

    Example
    -------
    >>> A = compact.Ty("A")
    >>> gamma = Agent("γ", A @ A, A)
    >>> assert all(isinstance(box, Box) for box in (
    ...     gamma @ A.r >> Net.cups(A, A.r)).boxes)
    """


class Agent(Box):
    """
    An agent is a box with one principal port and its auxiliary ports: the
    principal port is its one output, and its auxiliary ports its domain.
    Its dagger and its rotations turn it upside down, with the principal
    port as its one input, so that an agent and the dagger of one whose
    principal ports are the same wire make an active pair, ``α >> β``.
    A label, e.g. the index of a duplicator, is its ``data``.

    Parameters:
        name : The symbol of the agent, e.g. ``"γ"``.
        dom : The auxiliary ports, or the principal port upside down.
        cod : The principal port, or the auxiliary ports upside down.

    Example
    -------
    >>> A = compact.Ty("A")
    >>> gamma, delta_0 = Agent("γ", A @ A, A), Agent("δ", A @ A, A, data=0)
    >>> assert (gamma >> delta_0.dagger()).boxes == [gamma, delta_0[::-1]]
    >>> assert delta_0[::-1][::-1] == delta_0 == delta_0.r.l
    >>> assert len(delta_0.r.dom) == 1 and len(delta_0.r[::-1].cod) == 1
    >>> Agent("f", A, A @ A)
    Traceback (most recent call last):
     ...
    ValueError: Agent has one principal port, got A @ A.
    """
    def __init__(self, name: str, dom: compact.Ty, cod: compact.Ty,
                 **params):
        super().__init__(name, dom, cod, **params)
        port = dom if self.is_upside_down else cod
        if len(port) != 1:
            raise ValueError(
                f"{type(self).__name__} has one principal port, got {port}.")

    @property
    def is_upside_down(self) -> bool:
        """
        Whether the principal port is the input, i.e. the agent is a dagger
        or an odd rotation of one with its principal port as output.

        >>> A = compact.Ty("A")
        >>> gamma = Agent("γ", A @ A, A)
        >>> assert gamma[::-1].is_upside_down and gamma.r.is_upside_down
        >>> assert not gamma.is_upside_down and not gamma.r.r.is_upside_down
        """
        return bool(self.is_dagger) != bool(self.z % 2)


@Net.extend
class Cup(compact.Cup, Box):  # ty: ignore[inconsistent-mro]
    """
    A cup in an interaction net, where two principal ports meet.

    Example
    -------
    >>> A = compact.Ty("A")
    >>> assert Net.cups(A, A.r).boxes == [Cup(A, A.r)]
    """


@Net.extend
class Cap(compact.Cap, Box):  # ty: ignore[inconsistent-mro]
    """
    A cap in an interaction net.

    Example
    -------
    >>> A = compact.Ty("A")
    >>> assert Net.caps(A.r, A).boxes == [Cap(A.r, A)]
    """


@Net.extend
class Permutation(compact.Permutation, Box):
    """
    A permutation in an interaction net.

    Example
    -------
    >>> A, B = compact.Ty("A"), compact.Ty("B")
    >>> assert Net.permutation([1, 0], A @ B).cod == B @ A
    """


@Net.extend
class Swap(  # ty: ignore[inconsistent-mro]
        Permutation, compact.Swap, BinaryBoxConstructor, Box):
    """
    A swap in an interaction net.

    Example
    -------
    >>> A, B = compact.Ty("A"), compact.Ty("B")
    >>> assert Net.swap(A, B) == Swap(A, B)
    """


@Net.extend
class Brauer(compact.Brauer, Box):
    """
    An oriented Brauer diagram in an interaction net: its plumbing of cups,
    caps and swaps, fused into one layer by its foliation.

    Example
    -------
    >>> X, Y = compact.Ty("X"), compact.Ty("Y")
    >>> crossed = Cup(X, X.r) @ Y >> Cap(X, X.r) @ Y >> X @ Swap(X.r, Y)
    >>> brauer = crossed.foliation().inside[0][0]
    >>> assert isinstance(brauer, Brauer) and brauer == Brauer(
    ...     X @ X.r @ Y, X @ Y @ X.r, [(0, 1), (2, 4), (3, 5)])
    """


System = Callable[[Agent, Agent], "Net | None"]
"""
An interaction system :cite:p:`Lafont97`: a function from a pair of agents
``alpha: X -> A`` and ``beta: Y -> A`` with the same principal port to the
net ``X -> Y`` that rewrites their active pair ``alpha >> beta.dagger()``,
or ``None`` when they do not interact, e.g. :func:`combinators`.
"""


def boxing(
        graph: cospan.hypergraph.Hypergraph
) -> cospan.hypergraph.Hypergraph:
    """
    The sharing graph of a net of abstractions ``λ``, applications ``@``,
    erasers ``ε`` and fans ``δ`` with a level each, e.g. one that
    :meth:`Net.abstract` builds and the abstract algorithm reduces, from
    the hypergraph of the net to that of its sharing graph, whose
    :func:`readback` is the term the net computes, see
    :meth:`Net.to_sharing`.

    Levels are those of :meth:`Net.sharing`, by call by name: the argument
    of an application one box up. A variable gets a croissant at each
    occurrence and a bracket at each box border on its way to its binder.
    A fan that shares a value is a let: the value goes one box up, at the
    level where its uses part, with a croissant and brackets at each use.
    A fan that unshares a variable inside such a value undoes the chain of
    the use it leaves by, when its level is that of the let; a let of
    another level gets a fan of its own there, as the commutation of fans
    of different levels would have made it.

    Parameters:
        graph : The hypergraph of the net, from its free variables and
            constants to its root.

    Raises:
        ValueError : When the net is not one of a term reduced by the
            abstract algorithm, e.g. a fan unshares no let around it.

    Example
    -------
    >>> U = terms.Ty(terms.Unitype())
    >>> f, x = terms.Variable("f", U), terms.Variable("x", U)
    >>> graph = boxing(Net.abstract(terms.Lambda(x, f(x)(x))).to_hypergraph())
    >>> assert sorted(box.name for box in graph.boxes) == [
    ...     "@", "@", "bracket", "croissant", "croissant", "croissant",
    ...     "δ", "λ"]
    """
    # pylint: disable=too-many-locals,too-many-statements
    wire = compact.Ty(hypergraph.Wire("x"))
    nodes, at = [], {}
    for j, (box, (dom, cod)) in enumerate(zip(graph.boxes, graph.box_wires)):
        p, aux = (dom[0], cod) if box.is_dagger else (cod[0], dom)
        nodes.append((box.name, box.data, len(aux)))
        at.setdefault(p, []).append((j, "p"))
        for i, s in enumerate(aux):
            at.setdefault(s, []).append((j, i))
    for side, wires in (("dom", graph.dom_wires), ("cod", graph.cod_wires)):
        for i, s in enumerate(wires):
            at.setdefault(s, []).append((side, i))
    peer = {}
    for a, b in at.values():
        peer[a], peer[b] = b, a
    n_dom = len(graph.dom_wires)

    def name(j):
        return nodes[j][0]

    def node(e):
        return isinstance(e[0], int)

    def common(routes):
        prefix = routes[0]
        for route in routes[1:]:
            k = 0
            while k < min(len(prefix), len(route)) and prefix[k] == route[k]:
                k += 1
            prefix = prefix[:k]
        return prefix

    binders = [("dom", i) for i in range(n_dom)] + [
        (j, 1) for j in range(len(nodes)) if name(j) == "λ"]
    varfans: set[int] = set()

    def mark(producer):
        j, port = peer[producer]
        if node((j, port)) and name(j) == "δ" and port == "p":
            varfans.add(j)
            mark((j, 0))
            mark((j, 1))
    for b in binders:
        mark(b)

    def is_variable(P):
        return P[0] == "dom" or (name(P[0]) == "λ" and P[1] == 1)\
            or (P[0] in varfans and P[1] != "p")

    level: dict = {}
    lets_of: dict = {}
    uses: dict = {}
    occurrences: dict = {}
    use_leaf: dict = {}
    context: dict = {("cod", 0): (0, (), ())}
    todo = [("cod", 0)]

    def is_merge(P):
        return node(P) and name(P[0]) == "δ" and P[1] == "p"\
            and P[0] not in varfans and P[0] not in uses

    def lower(j, ctx, lets):
        if j in level and level[j] <= ctx:
            return False
        level[j], lets_of[j] = ctx, lets
        return True

    def visit(e, ctx, lets, route):
        context[e] = (ctx, lets, route)
        todo.append(e)

    def revisit():
        # An argument behind a fan that unshares its let's variable and
        # is no variable is visited where the matching use puts it.
        for e, (ctx, lets) in list(occurrences.items()):
            P, route = peer[e], context[e][2]
            if not is_merge(P) or not lets\
                    or ("let", lets[-1], 1) not in route\
                    or nodes[lets[-1]][1] != nodes[P[0]][1]:
                continue
            inner, k = lets[-1], route.index(("let", lets[-1], 1))
            for i in (0, 1):
                arg, use = (P[0], i), peer[lets[-1], i]
                if use not in use_leaf or is_variable(peer[arg])\
                        or is_merge(peer[arg]):
                    continue
                new = (use_leaf[use] + ctx - level[inner] - 1,
                       context[use][1], context[use][2] + route[k + 1:])
                if context.get(arg) != new:
                    visit(arg, *new)
        return bool(todo)
    while todo or revisit():
        e = todo.pop()
        ctx, lets, route = context[e]
        j, port = P = peer[e]
        if is_variable(P) or is_merge(P):
            occurrences[e] = (ctx, lets)
        elif name(j) == "ε":
            continue
        elif name(j) == "δ":
            use_leaf[e] = ctx
            uses.setdefault(j, {})[e] = (route, lets)
            prefix = common([r for r, _ in uses[j].values()])
            outer = common([ls for _, ls in uses[j].values()])
            if lower(j, sum(step[-1] for step in prefix), outer):
                visit((j, "p"), level[j] + 1, outer + (j, ),
                      prefix + (("let", j, 1), ))
        elif name(j) == "λ" and port == "p":
            if lower(j, ctx, lets):
                visit((j, 0), ctx, lets, route)
        elif name(j) == "@" and port == 0:
            if lower(j, ctx, lets):
                visit((j, "p"), ctx, lets, route + (("@", j, 0), ))
                visit((j, 1), ctx + 1, lets, route + (("@", j, 1), ))
        else:
            raise ValueError(messages.NOT_ABSTRACT.format(name(j), port))

    boxes: list[Agent] = []
    links: list[tuple] = []

    def agent(kind_: str, arity: int, data) -> int:
        boxes.append(Agent(kind_, wire ** arity, wire, data=data))
        return len(boxes) - 1
    merges = {j for j in range(len(nodes)) if name(j) == "δ"
              and j not in varfans and j not in uses}
    index = {j: agent(name(j), nodes[j][2], level.get(j))
             for j in range(len(nodes))
             if j not in merges and j not in varfans}

    def end(e):
        return (index[e[0]], e[1]) if node(e) else e

    def climb(here, high, low, croissant):
        if high < low:
            raise ValueError(messages.NOT_ABSTRACT.format("variable", high))
        if croissant:
            k = agent("croissant", 1, high)
            links.append((here, (k, 0)))
            here = (k, "p")
        for i in range(high - 1, low - 1, -1):
            k = agent("bracket", 1, i)
            links.append((here, (k, 0)))
            here = (k, "p")
        return here

    def binder_lets(P):
        while P[0] in varfans:
            P = peer[P[0], "p"]
        return () if P[0] == "dom" else lets_of[P[0]]

    def undo(here, let, i):
        use = peer[let, i]
        if use not in use_leaf:
            raise ValueError(messages.NOT_ABSTRACT.format("δ", i))
        m, c = level[let], use_leaf[use]
        for k in range(m, c):
            b = agent("bracket", 1, k)
            links.append((here, (b, "p")))
            here = (b, 0)
        b = agent("croissant", 1, c)
        links.append((here, (b, "p")))
        return (b, 0), c, context[use][1]

    pending: dict = {}
    anchor: dict = {}

    def resolve(here, occ, lets, P):
        if is_merge(P):
            if not any(nodes[let][1] == nodes[P[0]][1] for let in lets):
                raise ValueError(messages.NOT_ABSTRACT.format("δ", "p"))
            inner, partner = lets[-1], nodes[lets[-1]][1] == nodes[P[0]][1]
        else:
            inner = next((let for let in reversed(lets)
                          if let not in binder_lets(P)), None)
            if inner is None:
                pending.setdefault(P, []).append(("leaf", here, occ))
                return
            partner = False
        m = level[inner]
        fan = agent("δ", 2, m)
        links.append((here, (fan, "p")))
        for i in (0, 1):
            tail, use, outer = undo((fan, i), inner, i)
            if partner and (P[0], i) in use_leaf:
                anchor[P[0], i] = tail
            elif partner and (P[0], i) in context:
                links.append((tail, end(peer[P[0], i])))
            else:
                resolve(tail, use + occ - m - 1, outer,
                        peer[P[0], i] if partner else P)
    for e, (ctx, lets) in occurrences.items():
        resolve(end(e), ctx, lets, peer[e])

    def tree(P):
        c = peer[P]
        if node(c) and c[0] in varfans and c[1] == "p":
            subs = [tree((c[0], 0)), tree((c[0], 1))]
            return ("fan", subs, min(
                (x[-1] for x in subs if x[-1] is not None), default=None))
        leaves = pending.get(P)
        if not leaves:
            return ("plain", c, None)
        while len(leaves) > 1:
            a, b = leaves.pop(), leaves.pop()
            leaves.append(("fan", [a, b], min(a[-1], b[-1])))
        return leaves[0]

    def emit(P, sub, low):
        if sub[0] == "plain":
            links.append((end(sub[1]), P))
            return
        if sub[0] == "leaf":
            here = climb(sub[1], sub[2], low, True)
        else:
            high = low if sub[2] is None else sub[2]
            fan = agent("δ", 2, high)
            for i, s in enumerate(sub[1]):
                emit((fan, i), s, high)
            here = climb((fan, "p"), high, low, False)
        links.append((here, P))
    for P in binders:
        low = 0 if P[0] == "dom" else level.get(P[0], 0)
        emit(end(P), tree(P), low)
    for j, us in uses.items():
        for use in us:
            here = climb(anchor[use] if use in anchor else end(use),
                         use_leaf[use], level[j], True)
            links.append((here, end(peer[use])))
    done = set(occurrences) | set(use_leaf) | set(binders)
    done |= {(j, port) for j in varfans | merges for port in ("p", 0, 1)}
    done |= {peer[e] for e in list(done)}
    seen = set()
    for a, b in peer.items():
        if a in done or (b, a) in seen:
            continue
        seen.add((a, b))
        links.append((end(a), end(b)))
    wires = {}
    for spider, (a, b) in enumerate(links):
        wires[a] = wires[b] = spider
    return cospan.hypergraph.Hypergraph[Net](
        wire ** n_dom, wire ** len(graph.cod_wires), tuple(boxes), (
            tuple(wires["dom", i] for i in range(n_dom)),
            tuple((tuple(wires[k, i] for i in range(len(box.dom))),
                   (wires[k, "p"], )) for k, box in enumerate(boxes)),
            tuple(wires["cod", i] for i in range(len(graph.cod_wires)))),
        (wire, ) * len(links))


def kind(agent: Agent) -> tuple:
    """
    The kind of an agent, i.e. what it annihilates with and the stack its
    :class:`Token` goes on: its name and its data, an application ``@``
    being of the kind of an abstraction ``λ``.

    >>> x = compact.Ty(hypergraph.Wire("x"))
    >>> assert kind(Agent("@", x @ x, x, data=1)) == ("λ", 1)\\
    ...     == kind(Agent("λ", x @ x, x, data=1))
    >>> assert kind(Agent("δ", x @ x, x)) == ("δ", None)
    """
    return "λ" if agent.name == "@" else agent.name, agent.data


def commute(alpha: Agent, beta: Agent) -> Net:
    """
    The net where two agents with the same principal port have crossed: a
    copy of each on every auxiliary port of the other, from the auxiliary
    ports of ``alpha`` to those of ``beta``.

    >>> A = compact.Ty("A")
    >>> gamma, epsilon = Agent("γ", A @ A, A), Agent("ε", compact.Ty(), A)
    >>> assert commute(gamma, epsilon) == epsilon[::-1] @ epsilon[::-1]
    >>> assert commute(epsilon, gamma) == epsilon @ epsilon
    """
    m, n = len(alpha.dom), len(beta.dom)
    return Net.id().tensor(*m * [beta.dagger()])\
        >> Net.permutation(
            [i * n + j for j in range(n) for i in range(m)], beta.dom ** m)\
        >> Net.id().tensor(*n * [alpha])


def combinators(alpha: Agent, beta: Agent) -> Net | None:
    """
    The symmetric interaction combinators :cite:p:`Lafont97`, an
    interaction :data:`System` on agents named ``γ``, ``δ`` and ``ε``, with
    a label as ``data``, e.g. the index of a duplicator ``δ``, and every
    port of the same type.

    Two agents with the same name and the same data annihilate, wiring each
    auxiliary port of one to the port of the other with the same name, i.e.
    in reverse order when one of them is rotated, as on a cup between dual
    types, see :class:`Rewriter`, and any other two commute: a copy of each
    goes on every auxiliary port of the other.

    Example
    -------
    >>> A = compact.Ty("A")
    >>> gamma, delta = Agent("γ", A @ A, A), Agent("δ", A @ A, A)
    >>> epsilon = Agent("ε", compact.Ty(), A)
    >>> assert combinators(gamma, gamma) == Net.id(A @ A)
    >>> gamma_l = Agent("γ", A.l @ A.l, A.l)
    >>> assert combinators(gamma, gamma_l.r[::-1]) == Net.swap(A, A)
    >>> assert combinators(gamma, delta).to_hypergraph() == (
    ...     delta[::-1] @ delta[::-1] >> A @ Net.swap(A, A) @ A
    ...     >> gamma @ gamma).to_hypergraph()
    >>> assert combinators(gamma, epsilon) == epsilon[::-1] @ epsilon[::-1]
    >>> assert combinators(gamma, Agent("f", A, A)) is None

    Each rule is parallel to its active pair, so it is a double-pushout
    rule of :class:`~discopy.cospan.hypergraph.Hypergraph`, which rewrites a
    net
    to its normal form:

    >>> agents = gamma, delta, epsilon
    >>> rules = [((a >> b[::-1]).to_hypergraph(),
    ...           combinators(a, b).to_hypergraph())
    ...          for a in agents for b in agents]
    >>> net = epsilon @ epsilon >> gamma >> delta[::-1]
    >>> assert net.to_hypergraph().normal_form(*rules)\\
    ...     == (epsilon @ epsilon @ epsilon @ epsilon
    ...         >> gamma @ gamma).to_hypergraph()
    """
    if {alpha.name, beta.name} - set("γδε"):
        return None
    if (alpha.name, alpha.data) == (beta.name, beta.data):
        return Net.permutation(list(range(len(alpha.dom)))[::-1], alpha.dom)\
            if (alpha.z - beta.z) % 2 else Net.id(alpha.dom)
    return commute(alpha, beta)


LEVELS = {"λ": 0, "@": 0, "δ": 0, "croissant": -1, "bracket": 1}
"""
The agents of :func:`lamping` that carry a level as ``data``, each with what
it adds to the level of an agent above its own that crosses it, see
:func:`lift`: a croissant opens a box and a bracket closes one over it.
"""


def lift(agent: Agent, other: Agent) -> Agent:
    """
    The ``agent`` once it has crossed ``other``: one level down if it was
    above a croissant, one level up if it was above a bracket, see
    :data:`LEVELS`, and itself otherwise.

    >>> x = compact.Ty(hypergraph.Wire("x"))
    >>> fan = Agent("δ", x @ x, x, data=2)
    >>> croissant, bracket = (
    ...     Agent(name, x, x, data=1) for name in ("croissant", "bracket"))
    >>> assert lift(fan, croissant).data == 1 and lift(fan, bracket).data == 3
    >>> assert lift(croissant, fan) == croissant == lift(croissant, bracket)
    """
    shift = LEVELS.get(other.name, 0)
    if not shift or None in (agent.data, other.data)\
            or agent.data <= other.data:
        return agent
    return agent.rebuild(data=agent.data + shift)


def lamping(alpha: Agent, beta: Agent) -> Net | None:
    """
    Lamping's algorithm for optimal reduction :cite:p:`Lamping90` as
    :cite:t:`GonthierEtAl92` present it, an interaction :data:`System`: the
    abstraction ``λ`` and the application ``@`` of the lambda calculus, the
    fan ``δ`` that shares a variable, the croissant that opens a box and the
    bracket that closes one, each with its level as ``data``, i.e. the
    number of boxes it is in, and the eraser ``ε``.

    Two agents of the same :func:`kind` annihilate, e.g. an abstraction and
    an application of the same level, which is the beta rule, or two fans,
    each auxiliary port wired to the one of the same name as in
    :func:`combinators`.
    Two of different levels :func:`commute`, the lower one changing the
    level of the other as :func:`lift` says. Two of the same level and of
    different kinds do not interact: they never meet in the net of a term,
    see :meth:`Net.sharing`.

    An agent with no level, i.e. ``None``, commutes with every agent of
    another kind and changes no level. Without croissants and brackets the
    levels never change, and this is the abstract algorithm with a fan for
    each level, as for the terms typed in elementary affine logic
    :cite:p:`Asperti98,CoppolaMartini06`, whose levels are fixed by their
    types.

    Example
    -------
    >>> x = compact.Ty(hypergraph.Wire("x"))
    >>> lam, app = (Agent(name, x @ x, x, data=0) for name in "λ@")
    >>> fan = Agent("δ", x @ x, x, data=1)
    >>> croissant, bracket = (
    ...     Agent(name, x, x, data=0) for name in ("croissant", "bracket"))
    >>> assert lamping(lam, app) == Net.id(x @ x) == lamping(fan, fan)
    >>> assert lamping(lam, croissant) is None
    >>> assert lamping(croissant, fan) == commute(
    ...     croissant, Agent("δ", x @ x, x, data=0))
    >>> assert lamping(fan, bracket) == commute(
    ...     Agent("δ", x @ x, x, data=2), bracket)

    On fans and erasers it is the :func:`combinators` with labelled
    duplicators:

    >>> other, epsilon = Agent("δ", x @ x, x, data=0), Agent("ε", x ** 0, x)
    >>> assert all(lamping(a, b) == combinators(a, b)
    ...            for a in (fan, other, epsilon)
    ...            for b in (fan, other, epsilon))
    """
    if {alpha.name, beta.name} - {"ε", *LEVELS}:
        return None
    if kind(alpha) == kind(beta):
        return Net.permutation(list(range(len(alpha.dom)))[::-1], alpha.dom)\
            if (alpha.z - beta.z) % 2 else Net.id(alpha.dom)
    if alpha.data is not None and alpha.data == beta.data:
        return None
    return commute(lift(alpha, beta), lift(beta, alpha))


def executions(alpha: Agent, beta: Agent, system: System, token: Token
               ) -> Equation[tuple]:
    """
    The :class:`Execution` of the active pair of ``alpha`` and ``beta`` and
    that of the net a ``system`` rewrites it to, on a ``token`` entering
    each of their ports: the two are equal when the rule keeps the
    execution invariant.

    >>> A = compact.Ty("A")
    >>> gamma, delta = Agent("γ", A @ A, A), Agent("δ", A @ A, A)
    >>> assert executions(gamma, delta, combinators, Token())
    """
    F = Execution()
    sides = F(alpha >> beta.dagger()), F(system(alpha, beta))
    return Equation(*(tuple(
        side.inside(token, entry) for entry in range(len(side.inside.dom)))
        for side in sides))


def invariance(left: str, right: str, data=None) -> Axiom:
    """
    Prop. 5 (iv) of :cite:t:`Lafont97` on the rule of an active pair of
    :func:`combinators`, named ``left`` and ``right``, the latter with label
    ``data``: the :class:`Execution` of the pair and of the net it reduces
    to send every :class:`Token` the same way.

    >>> law = invariance("γ", "δ").bind(Token)
    >>> assert law(Token({("δ", None): (0, )}))
    """
    A = compact.Ty("A")
    alpha, beta = (Agent(name, compact.Ty() if name == "ε" else A @ A, A,
                         data=label)
                   for name, label in ((left, None), (right, data)))

    @axiom
    def law(cls, token: Self  # ty: ignore[invalid-type-form]
            ) -> Equation[tuple]:
        """ The execution is invariant under a rule of the combinators. """
        # pylint: disable=unused-argument  # the same law on every class
        return executions(alpha, beta, combinators, token)
    return law


def level_invariance(left: str, right: str) -> Axiom:
    """
    The context semantics of :cite:t:`GonthierEtAl92` on the rule of an
    active pair of :func:`lamping`, named ``left`` and ``right``, of any two
    levels: the :class:`Execution` of the pair and of the net it reduces to
    send every :class:`Context` the same way. Two agents that do not
    interact have no rule to check.

    >>> law = level_invariance("croissant", "δ").bind(Context)
    >>> assert law(Context(levels=[[("δ", 1)]]), Nat(0), Nat(1))
    """
    A = compact.Ty("A")
    arity = {"ε": 0, "croissant": 1, "bracket": 1}

    @axiom
    def law[I: Nat, J: Nat](
            cls, token: Self,  # ty: ignore[invalid-type-form]
            i: Var[Nat, I], j: Var[Nat, J]) -> Equation[tuple]:
        """ The execution is invariant under a rule of Lamping's. """
        # pylint: disable=unused-argument  # the same law on every class
        alpha, beta = (
            Agent(name, A ** arity.get(name, 2), A,
                  data=None if name == "ε" else index(level))
            for name, level in ((left, i), (right, j)))
        if lamping(alpha, beta) is None:
            return Equation((), ())
        return executions(alpha, beta, lamping, token)
    return law


@dataclass(eq=True)
class Token(Testable):
    """
    The token of Lafont's execution :cite:p:`Lafont97`, Section 3.1: a
    stack of auxiliary ports for each kind of agent, i.e. each pair of a
    name and a label, the pair ``(u, v)`` of the ``γ``-stack and the
    ``δ``-stack for the combinators. Its top is the last port, and an
    empty stack is no stack at all.

    Parameters:
        stacks : The stacks by ``(name, data)``.

    Example
    -------
    >>> token = Token({("γ", None): (0, 1)}).push(("δ", None), 1)
    >>> assert token == eval(repr(token))
    >>> assert token.pop(("γ", None)) == (1, Token({
    ...     ("γ", None): (0, ), ("δ", None): (1, )}))
    >>> assert token.pop(("ε", None)) is None

    Its laws are Prop. 5 (iv) of :cite:t:`Lafont97`: the :class:`Execution`
    of a net is invariant under reduction. As it is a functor, it suffices
    to check that it is for each rule of the :func:`combinators`, on each
    token, e.g. a ``γ`` meeting a ``δ``:

    >>> assert Token.invariance_gamma_delta(Token({("γ", None): (1, )}))
    """
    stacks: dict

    def __init__(self, stacks: dict | None = None):
        self.stacks = {
            key: tuple(stack) for key, stack in (stacks or {}).items()
            if stack}

    def push(self, key: tuple, port: int) -> Token:
        """ The token with ``port`` pushed on the stack of ``key``. """
        return type(self)(
            self.stacks | {key: self.stacks.get(key, ()) + (port, )})

    def pop(self, key: tuple) -> tuple[int, Token] | None:
        """ The top of the stack of ``key`` and the token without it, or
        ``None`` when the stack is empty. """
        stack = self.stacks.get(key, ())
        if not stack:
            return None
        return stack[-1], type(self)(self.stacks | {key: stack[:-1]})

    @classmethod
    def strategy(cls, keys: tuple = (
            ("γ", None), ("δ", None), ("δ", 1)), width: int = 2):
        """
        Generate the tokens of the combinators: a stack for each of the
        ``keys``, of auxiliary ports below ``width``.
        """
        from hypothesis import strategies as st
        stack = st.lists(st.integers(0, width - 1), max_size=3).map(tuple)
        return st.fixed_dictionaries(dict.fromkeys(keys, stack)).map(cls)

    invariance_gamma_gamma = invariance("γ", "γ")
    invariance_delta_delta = invariance("δ", "δ")
    invariance_epsilon_epsilon = invariance("ε", "ε")
    invariance_gamma_delta = invariance("γ", "δ")
    invariance_gamma_epsilon = invariance("γ", "ε")
    invariance_delta_epsilon = invariance("δ", "ε")
    invariance_delta_labels = invariance("δ", "δ", data=1)


@dataclass(eq=True)
class Context(Token):
    """
    The context of :cite:t:`GonthierEtAl92`, i.e. the :class:`Token` of the
    execution of a sharing graph, see :func:`lamping`: a bus of wires, one
    for each level, on top of the stacks of a token, which the agents with
    no level keep using.

    A level is a stack of marks, its top last, and every level beyond the
    last is empty. An agent of level ``i`` acts on the level ``i``. An
    abstraction, an application or a fan pushes and pops the mark of its
    :func:`kind` and of a port, e.g. ``("δ", 1)``. A croissant adds an empty
    level below the level ``i``, raising those above, and removes it if it
    is empty. A bracket packs the levels ``i`` and ``i + 1`` into one mark
    on the level ``i``, the pair of them, lowering those above, and unpacks
    it if it is alone on its level.

    Parameters:
        stacks : The stacks of the agents with no level, by :func:`kind`.
        levels : The stack of each level.

    Example
    -------
    >>> context = Context(levels=[[("λ", 0)], [("δ", 1)]])
    >>> assert context == eval(repr(context))
    >>> assert context.pop(("δ", 1)) == (1, Context(levels=[[("λ", 0)]]))
    >>> assert context.pop(("δ", 0)) is None is context.pop(("croissant", 0))
    >>> opened = context.push(("croissant", 0), 0)
    >>> assert opened == Context(levels=[[], [("λ", 0)], [("δ", 1)]])
    >>> assert opened.pop(("croissant", 0)) == (0, context)
    >>> closed = context.push(("bracket", 0), 0)
    >>> assert closed == Context(levels=[[((("λ", 0), ), (("δ", 1), ))]])
    >>> assert closed.pop(("bracket", 0)) == (0, context)
    >>> assert context.push(("γ", None), 1).stacks == {("γ", None): (1, )}

    Its laws are the invariance of the :class:`Execution` under each rule
    of :func:`lamping`, see :func:`level_invariance`, e.g. an abstraction
    under a bracket of a lower level:

    >>> assert Context.invariance_lambda_bracket(closed, Nat(1), Nat(0))
    """
    levels: tuple

    def __init__(self, stacks: dict | None = None, levels: Sequence = ()):
        super().__init__(stacks)
        levels = tuple(map(tuple, levels))
        while levels and not levels[-1]:
            levels = levels[:-1]
        self.levels = levels

    def level(self, i: int) -> tuple:
        """ The stack of the level ``i``, empty beyond the last. """
        return self.levels[i] if i < len(self.levels) else ()

    def splice(self, i: int, width: int, *levels: tuple) -> Context:
        """ The context with ``width`` levels from ``i`` on replaced. """
        padded = self.levels + (i + width - len(self.levels)) * ((), )
        return type(self)(
            self.stacks, padded[:i] + levels + padded[i + width:])

    def push(self, key: tuple, port: int) -> Context:
        """ The context once it entered an auxiliary ``port`` of an agent
        of the :func:`kind` ``key``. """
        name, i = key
        if not isinstance(i, int):
            return type(self)(super().push(key, port).stacks, self.levels)
        if name == "croissant":
            return self.splice(i, 0, ())
        if name == "bracket":
            return self.splice(i, 2, ((self.level(i), self.level(i + 1)), ))
        return self.splice(i, 1, self.level(i) + ((name, port), ))

    def pop(self, key: tuple) -> tuple[int, Context] | None:
        """ The auxiliary port a context exits through when it entered the
        principal port of an agent of the :func:`kind` ``key``, and the
        context it exits with, or ``None`` when it stops there. """
        name, i = key
        if not isinstance(i, int):
            popped = super().pop(key)
            return popped and (
                popped[0], type(self)(popped[1].stacks, self.levels))
        stack = self.level(i)
        if name == "croissant":
            return None if stack else (0, self.splice(i, 1))
        if name == "bracket":
            packed = len(stack) == 1 and not isinstance(stack[0][0], str)
            return (0, self.splice(i, 1, *stack[0])) if packed else None
        if not stack or stack[-1][0] != name:
            return None
        return stack[-1][1], self.splice(i, 1, stack[:-1])

    @classmethod
    def strategy(cls, keys: tuple = (
            ("γ", None), ("δ", None)), width: int = 2, depth: int = 5):
        """
        Generate the contexts of Lamping's algorithm: a token of the
        ``keys``, and at most ``depth`` levels, each a short stack of marks
        of abstractions and of fans, or a pair of them on its own.
        """
        from hypothesis import strategies as st
        mark = st.tuples(st.sampled_from("λδ"), st.integers(0, width - 1))
        stack = st.lists(mark, max_size=2).map(tuple)
        level = st.one_of(stack, st.tuples(st.tuples(stack, stack)))
        return st.builds(
            lambda token, levels: cls(token.stacks, levels),
            super().strategy(keys, width), st.lists(level, max_size=depth))


for kinds, labels in (
        zip(*active) for active in combinations_with_replacement({
            "λ": "lambda", "@": "application", "δ": "fan",
            "croissant": "croissant", "bracket": "bracket",
            "ε": "eraser"}.items(), 2)):
    setattr(Context, "invariance_{}_{}".format(*labels),
            level_invariance(*kinds))


class Execution(compact.Functor):
    """
    Lafont's execution :cite:p:`Lafont97`, i.e. the token machine of
    interaction nets: the compact functor into the :func:`Int` construction
    of partial functions, i.e. of
    :class:`Channel[Maybe] <discopy.kleisli.additive.Channel>`, sending
    each wire to a pair of :class:`Token`, one for each way it goes.

    A token that enters an agent through an auxiliary port pushes the port
    on its stack and exits through the principal port, one that enters
    through the principal port pops the port to exit through, and stops if
    its stack is empty, or if the port is none of the agent's, e.g. at
    ``ε``. The execution of a net is the partial function from the free
    port a token enters through, and the token, to those it exits with,
    traced along the wires inside.

    Example
    -------
    Lafont's Fig. 11 reduces to two wires, which its execution computes
    without reducing it, here with the types of a compact diagram:

    >>> A = compact.Ty("A")
    >>> gamma, delta = Agent("γ", A @ A, A), Agent("δ", A @ A, A)
    >>> delta_r, gamma_t = Agent("δ", A.r @ A.r, A.r), Agent("γ", A @ A.r, A)
    >>> net = Net.caps(A, A.r) >> delta[::-1] @ delta_r[::-1]\\
    ...     >> A @ Net.cups(A, A.r) @ A.r\\
    ...     >> gamma_t >> delta[::-1] >> gamma[::-1] @ gamma[::-1]
    >>> F = Execution()
    >>> assert F(net).dom == F(compact.Ty()) and F(net).cod == F(A) ** 4

    The token entering the last port with no stack exits through the third,
    and the one entering the second exits through the first:

    >>> from discopy.kleisli.additive import Tagged
    >>> assert F(net).inside(Token(), 0) == Tagged(Token(), 2)
    >>> assert F(net).inside(Token(), 2) == Tagged(Token(), 0)

    Note
    ----
    The execution of a net whose token runs forever, e.g. through an agent
    with its principal port on one of its auxiliary ports, does not return.
    """
    def __init__(self):
        cod = Int(Channel[Maybe])  # ty: ignore[invalid-type-form]
        port = cod.ob(*2 * [cod.natural.ob(Token)])
        super().__init__(ob_map=lambda _: port, ar_map=self.agent, cod=cod)

    def __repr__(self):
        """
        The constructor call, as the arrow map is a method of the functor.

        >>> Execution()
        interaction.Execution()
        """
        return factory_name(type(self)) + "()"

    def agent(self, box: Agent):
        """
        The token machine of an agent: the partial function from the port a
        token enters through to the one it exits through, see
        :class:`Execution`.

        >>> A = compact.Ty("A")
        >>> gamma = Agent("γ", A @ A, A)
        >>> F = Execution()
        >>> assert F(gamma).inside(Token(), 0).value == Token({
        ...     ("γ", None): (0, )})
        >>> assert F(gamma).inside(Token(), 2) is None
        >>> assert F(gamma).inside(Token({("γ", None): (-1, )}), 2) is None

        A rotated agent is the rotation of its token machine, its ports
        keeping their names, e.g. ``gamma.r`` has its principal port first:

        >>> assert F(gamma.r).inside(Token(), 0) is None
        >>> assert F(gamma.r).inside(Token(), 1).value == Token({
        ...     ("γ", None): (0, )})
        """
        n, m, key = len(box.dom), len(box.cod), kind(box)
        ports = [("dom", i) for i in range(n)]\
            + [("cod", m - 1 - j) for j in range(m)]
        principal = ("dom", 0) if box.is_dagger else ("cod", 0)
        auxiliary = "cod" if box.is_dagger else "dom"

        def tag(side: str, i: int) -> int:
            return i if side == "cod" else m + n - 1 - i

        def inside(token: Token, entry: int = 0):
            side, i = ports[entry]
            if (side, i) != principal:
                token, out = token.push(key, i), tag(*principal)
            else:
                popped = token.pop(key)
                if popped is None or not 0 <= popped[0] < n + m - 1:
                    return None
                i, token = popped
                out = tag(auxiliary, i)
            return token if n + m == 1 else Tagged(token, out)
        X = self.cod.natural.ob(Token)
        return self.cod(self.cod.natural(inside, X ** (n + m), X ** (n + m)),
                        self(box.dom), self(box.cod))


class Rewriter(cospan.hypergraph.Rewriter):
    """
    A net rewritten in place, i.e. a
    :class:`~discopy.cospan.hypergraph.Rewriter`
    that finds its matches without a search: the active pairs are the
    spiders between two principal ports, kept on a stack, and each is
    rewritten by the double-pushout step of its rule, its active pair
    ``alpha >> beta[::-1]`` on the left and ``system(alpha, beta)`` on the
    right.

    Each agent of a hypergraph is upright, its principal port an output, or
    upside down, its dagger, its auxiliary ports in its own order however
    the net bends its wires. The rule of a pair is that of the two agents
    upright, the upright one first if there is one: two upright or two upside
    down meet on a cup or a cap, i.e. on a self-dual wire, and the rules of
    a system are assumed symmetric, as Lafont's are, so that either comes
    first. Two upright agents of dual types, e.g. ``A`` and ``A.r``, are
    the second one rotated, ``alpha >> beta.r``.

    The rewriter keeps the hypergraph it started from, its ``graph``, and
    the ``history`` of its steps, each the arguments of :meth:`step`, so that
    :meth:`to_rewrite` replays them as a :class:`~discopy.rewrite.Rewrite`.

    Parameters:
        graph : The hypergraph of a net, see :meth:`Net.to_hypergraph`.

    Example
    -------
    >>> A = compact.Ty("A")
    >>> gamma, delta = Agent("γ", A @ A, A), Agent("δ", A @ A, A)
    >>> rewriter = Rewriter((gamma >> delta[::-1]).to_hypergraph())
    >>> assert rewriter.interact(combinators) == 1
    >>> assert rewriter.to_hypergraph()\\
    ...     == combinators(gamma, delta).to_hypergraph()
    >>> assert len(rewriter.history) == 1
    """
    def __init__(self, graph: cospan.hypergraph.Hypergraph):
        super().__init__(graph)
        self.graph = graph
        self.history: list[
            tuple[int, tuple[int, int], cospan.hypergraph.Rule]] = []

    def principal(self, j: int) -> int | None:
        """ The spider of the principal port of box ``j``, if an agent. """
        box = self.boxes[j]
        if not isinstance(box, Agent):
            return None
        return self.box_wires[j][0][0] if box.is_dagger\
            else self.box_wires[j][1][0]

    def active(self, spider: int) -> tuple[int, int] | None:
        """
        The two agents of an active pair on ``spider``, if any, the upright
        one first if there is one.
        """
        boxes = [j for j, *_ in self.incidence[spider]]
        if self.ports[spider] or len(boxes) != 2 or boxes[0] == boxes[1]\
                or any(self.principal(j) != spider for j in boxes):
            return None
        first, second = boxes
        return (second, first) if self.boxes[first].is_dagger\
            and not self.boxes[second].is_dagger else (first, second)

    @staticmethod
    def auxiliary(box: cat.Box, wires: tuple[tuple[int, ...], ...]
                  ) -> tuple[int, ...]:
        """ The spiders of the auxiliary ports of an agent, in its order. """
        return wires[1] if box.is_dagger else wires[0]

    def rule(
            self, system: System, j: int, k: int
    ) -> cospan.hypergraph.Rule | None:
        """
        The rule of the active pair of agents ``j`` and ``k``, see
        :meth:`active`, or None if they do not interact.
        """
        alpha, beta = (
            cast(Agent, box[::-1] if box.is_dagger else box)
            for box in (self.boxes[j], self.boxes[k]))
        if beta.cod != alpha.cod:
            beta = cast(Agent, beta.r[::-1])
        right = system(alpha, beta)
        if right is None:
            return None
        return (alpha >> beta[::-1]).to_hypergraph(), right.to_hypergraph()

    def redex(self, system: System, spider: int
              ) -> tuple[tuple[int, int], cospan.hypergraph.Rule] | None:
        """
        The active pair on ``spider`` and its rule, or None if there is
        none or its agents do not interact.
        """
        if self.spider_types[spider] is None\
                or (pair := self.active(spider)) is None\
                or (rule := self.rule(system, *pair)) is None:
            return None
        return pair, rule

    def step(self, spider: int, pair: tuple[int, int],
             rule: cospan.hypergraph.Rule) -> list[int]:
        """
        Rewrite the active ``pair`` on ``spider`` with its ``rule``, see
        :meth:`redex`, returning the spiders where it may have made a new
        active pair: those of its auxiliary ports and the principal ports
        of its new agents.

        Example
        -------
        >>> A = compact.Ty("A")
        >>> gamma, delta = Agent("γ", A @ A, A), Agent("δ", A @ A, A)
        >>> rewriter = Rewriter((gamma >> delta[::-1]).to_hypergraph())
        >>> spider = rewriter.principal(0)
        >>> _ = rewriter.step(spider, *rewriter.redex(combinators, spider))
        >>> assert rewriter.redex(combinators, spider) is None
        >>> assert rewriter.to_hypergraph()\\
        ...     == combinators(gamma, delta).to_hypergraph()
        """
        left, right = rule
        spiders = [0] * left.n_spiders
        spiders[left.box_wires[0][1][0]] = spider
        for i, j in enumerate(pair):
            for pattern, image in zip(
                    self.auxiliary(left.boxes[i], left.box_wires[i]),
                    self.auxiliary(self.boxes[j], self.box_wires[j])):
                spiders[pattern] = image
        new = self.substitute(left, right, (tuple(spiders), pair))
        self.history.append((spider, pair, rule))
        return [self.find(image) for image in spiders] + [
            spider for j in new if (spider := self.principal(j)) is not None]

    def interact(self, system: System, max_steps: int | None = None) -> int:
        """
        Rewrite the active pairs with a :data:`System` until none is left,
        returning the number of steps.

        Parameters:
            system : The rules of the active pairs.
            max_steps : How many steps to take at most, unbounded if None.

        Raises:
            RuntimeError : If ``max_steps`` steps leave an active pair.
        """
        todo, steps = list(range(len(self.spider_types))), 0
        while todo:
            spider = self.find(todo.pop())
            if (redex := self.redex(system, spider)) is None:
                continue
            if steps == max_steps:
                raise RuntimeError(f"Exceeded {max_steps} reduction steps.")
            todo += self.step(spider, *redex)
            steps += 1
        return steps

    def execute(self, token: Token, entry: int = 0,
                max_steps: int | None = None) -> Tagged | Token | None:
        """
        The :class:`Execution` of the net as it stands, computed by walking
        the ``token`` along its wires from the port it enters to the one it
        exits, with no functor and no trace: it pushes the port it enters
        an agent through and pops the one it exits through.

        Parameters:
            token : The token, e.g. a :class:`Context`.
            entry : The port it enters: those of the domain, then those of
                the codomain from the last, as for the :func:`Int` of the
                partial functions.
            max_steps : How many agents to cross at most, unbounded if None.

        Returns the token tagged by the port it exits, those of the
        codomain then those of the domain from the last, the token alone if
        the net has one port, or ``None`` if it stops inside.

        Raises:
            RuntimeError : If the token meets more than ``max_steps`` agents.

        Example
        -------
        >>> x = compact.Ty(hypergraph.Wire("x"))
        >>> lam, app = (Agent(name, x @ x, x, data=0) for name in "λ@")
        >>> rewriter = Rewriter((lam >> app[::-1]).to_hypergraph())
        >>> F, token = Execution(), Context(levels=[[("δ", 1)]])
        >>> before = [rewriter.execute(token, i) for i in range(4)]
        >>> assert before == [Tagged(token, i) for i in range(4)] == [
        ...     F(lam >> app[::-1]).inside(token, i) for i in range(4)]
        >>> assert rewriter.interact(lamping) == 1
        >>> assert before == [rewriter.execute(token, i) for i in range(4)]
        >>> assert Rewriter(lam.to_hypergraph()).execute(token, 2) is None
        """
        n, m = len(self.dom_wires), len(self.cod_wires)
        side, i = (0, entry) if entry < n else (1, n + m - 1 - entry)
        end = (None, side, i)
        spider = (self.dom_wires, self.cod_wires)[side][i]
        for step in count():
            j, side, i = end = self.across(spider, end)
            if j is None:
                return token if n + m == 1\
                    else Tagged(token, i if side else n + m - 1 - i)
            if step == max_steps:
                raise RuntimeError(f"Exceeded {max_steps} execution steps.")
            auxiliary = int(bool(self.boxes[j].is_dagger))
            if side == auxiliary:
                token = token.push(kind(self.boxes[j]), i)
                end = (j, 1 - auxiliary, 0)
            else:
                popped = token.pop(kind(self.boxes[j]))
                if popped is None or not 0 <= popped[0] < len(
                        self.box_wires[j][auxiliary]):
                    return None
                token, end = popped[1], (j, auxiliary, popped[0])
            spider = self.box_wires[j][end[1]][end[2]]

    def across(self, spider: int, end: tuple) -> tuple:
        """
        The other end of the wire of a ``spider`` from one ``end``, each a
        box, a side and a position, the box ``None`` on the boundary.

        >>> x = compact.Ty(hypergraph.Wire("x"))
        >>> rewriter = Rewriter(Agent("λ", x @ x, x).to_hypergraph())
        >>> assert rewriter.across(0, (None, 0, 0)) == (0, 0, 0)
        """
        ends = [(None, side, i)
                for side, wires in enumerate((self.dom_wires, self.cod_wires))
                for i, other in enumerate(wires) if other == spider]
        ends += self.incidence[spider]
        ends.remove(end)
        other, = ends
        return other

    def readback(self, *variables: terms.Variable | terms.Constant,
                 cod: terms.Ty | None = None,
                 max_steps: int | None = None,
                 max_lambdas: int | None = None) -> terms.Term:
        """
        The lambda term the net computes as it stands, i.e. the
        :func:`readback` of :meth:`execute`.

        Parameters:
            variables : Its free variables and constants, one for each port
                of the domain.
            cod : The type of the term, untyped if None.
            max_steps : How many agents a token crosses at most.
            max_lambdas : How many abstractions to try at each node at most.

        Example
        -------
        >>> U = terms.Ty(terms.Unitype())
        >>> f, x = terms.Variable("f", U), terms.Variable("x", U)
        >>> two = terms.Lambda(f, terms.Lambda(x, f(f(x))))
        >>> rewriter = Rewriter(Net.sharing(two(two)).to_hypergraph())
        >>> before = rewriter.readback()
        >>> assert rewriter.interact(lamping) == 77
        >>> assert before == rewriter.readback()
        >>> assert before.alpha_eq(terms.Lambda(
        ...     f, terms.Lambda(x, f(f(f(f(x)))))))
        """
        return readback(
            partial(self.execute, max_steps=max_steps), *variables, cod=cod,
            max_lambdas=max_lambdas)

    def to_rewrite(self) -> rewrite.Rewrite:
        """
        The rewrite of the net so far: its :attr:`history` replayed from its
        first :attr:`graph`, each step a :class:`Substitution` from the
        diagram of the hypergraph before to that of the hypergraph after,
        see :meth:`~discopy.cospan.hypergraph.Hypergraph.to_diagram`, which
        keeps
        the agents that the step does not touch.

        Example
        -------
        The identity applied to the identity applied to a constant ``c``,
        reduced by the rule of the linear lambda calculus, where an
        abstraction ``λ`` meets an application ``@``, its body becomes the
        result and its variable the argument: each of its two interactions
        is a step that :meth:`~discopy.rewrite.Rewrite.to_gif` plays.

        >>> from discopy import hypergraph
        >>> x = compact.Ty(hypergraph.Wire("x"))
        >>> lam, app = Agent("λ", x @ x, x), Agent("@", x @ x, x)
        >>> c = Agent("c", compact.Ty(), x)
        >>> def beta(alpha, beta):
        ...     if {alpha.name, beta.name} == {"λ", "@"}:
        ...         return Net.id(alpha.dom)
        >>> identity = Net.caps(x, x) >> lam
        >>> def apply(f, a): return (f >> app[::-1]) @ a >> x @ Net.cups(x, x)
        >>> rewriter = Rewriter(apply(identity, apply(identity, c))
        ...     .to_hypergraph())
        >>> assert rewriter.interact(beta) == 2
        >>> reduction = rewriter.to_rewrite()
        >>> for layer in reduction.inside: print(layer)
        Substitution(λ, @[::-1])
        Substitution(λ, @[::-1])
        >>> assert reduction.cod == c
        >>> assert reduction.cod.to_hypergraph() == rewriter.to_hypergraph()
        >>> _ = reduction.to_gif(tween=8, timestep=60, loop=True,
        ...     doctest="docs/_static/int/rewriter-reduction.gif")

        .. image:: /_static/int/rewriter-reduction.gif
            :align: center
        """
        replay = type(self)(self.graph)
        net = cast(Net, self.graph.to_diagram())
        result = net.Rewrite.id(net)
        for spider, pair, rule in self.history:
            before = [j for j, box in enumerate(replay.boxes)
                      if box is not None]
            replay.step(spider, pair, rule)
            after = [j for j, box in enumerate(replay.boxes)
                     if box is not None]
            cod = cast(Net, replay.to_hypergraph().to_diagram())
            boxes = [[j for j, box in enumerate(diagram.boxes)
                      if not isinstance(box, cat.Structural)]
                     for diagram in (result.cod, cod)]
            result >>= Substitution(result.cod, cod, tuple(
                (boxes[0][before.index(j)], boxes[1][after.index(j)])
                for j in before if j in after))
        return result


def readback(
        inside: Callable, *variables: terms.Variable | terms.Constant,
        cod: terms.Ty | None = None,
        max_lambdas: int | None = None) -> terms.Term:
    """
    The lambda term that a sharing graph computes, i.e. its Böhm tree, read
    back from its execution alone, see :cite:t:`Mairson02`: the partial
    function ``inside`` of its :class:`Execution`, the token machine of the
    geometry of interaction, or :meth:`Rewriter.execute`. The execution is
    invariant under :func:`lamping`, hence so is the term: it is the beta
    normal form of the term the net is the :meth:`Net.sharing` of, however
    far the net is reduced.

    A :class:`Context` enters the root with ``n`` marks ``("λ", 0)`` on its
    last level, one for each abstraction it goes under, for the least ``n``
    that lets it through. It exits where the head variable is bound. Its
    last level counts the arguments of the head variable, and the one
    before spells out its binder: a mark ``("λ", 1)`` under one ``("λ", 0)``
    for each abstraction above it in the node the levels below are the
    address of, or no ``("λ", 1)`` at the port of a free variable. The
    argument ``j`` is read by entering where the context exited, with
    ``("λ", 1)`` under ``j`` marks ``("λ", 0)`` in place of the count.

    Parameters:
        inside : The execution, from a context and the port it enters to
            the context tagged by the port it exits.
        variables : The free variables and the constants of the term, one
            for each port of the domain.
        cod : The type of the term, untyped if None, i.e. on the
            :class:`~discopy.closed.copydiscard.Unitype`.
        max_lambdas : How many abstractions to try at each node at most,
            unbounded if None.

    Raises:
        ValueError : If no context gets through ``max_lambdas`` abstractions.

    Example
    -------
    The successor of the Church numeral one is two, read back from the
    typed net with no reduction:

    >>> X = terms.Ty("X")
    >>> N = (X >> X) >> (X >> X)
    >>> n = terms.Variable("n", N)
    >>> f, x = terms.Variable("f", X >> X), terms.Variable("x", X)
    >>> one = terms.Lambda(f, terms.Lambda(x, f(x)))
    >>> successor = terms.Lambda(n, terms.Lambda(f, terms.Lambda(
    ...     x, f(n(f)(x)))))
    >>> net = Net.sharing(successor(one))
    >>> two = readback(Execution()(net).inside, cod=N)
    >>> print(two)
    Ty()(lambda: (X >> X)(lambda x0: X(lambda x1: x0(x0(x1)))))
    >>> assert two.alpha_eq(successor(one).normal_form())

    A free variable or a constant is a port of the domain:

    >>> g = (X >> X)("g")
    >>> print(readback(Execution()(Net.sharing(one(g))).inside, g, cod=X >> X))
    Ty()(lambda: X(lambda x0: g(x0)))
    >>> readback(Execution()(Agent("ε", compact.Ty(), net.cod)).inside,
    ...          max_lambdas=3)
    Traceback (most recent call last):
     ...
    ValueError: No head variable under 3 abstractions.

    Note
    ----
    It runs for ever on the net of a term with no normal form.
    """
    cod = terms.Ty(terms.Unitype()) if cod is None else cod
    zero, one, n_ports = ("λ", 0), ("λ", 1), len(variables)

    def execute(port: int, levels: tuple) -> tuple[int, tuple] | None:
        out = inside(Context(levels=levels), port - 1 if port else n_ports)
        if out is None:
            return None
        token, tag = (out.value, out.tag) if isinstance(out, Tagged)\
            else (out, 0)
        return 1 + n_ports - tag if tag else 0, token.levels

    def read(port: int, address: tuple, cod: terms.Ty, scope: dict
             ) -> terms.Term:
        widths = count() if max_lambdas is None else range(max_lambdas + 1)
        found = next((
            (n, out) for n in widths if (out := execute(
                port, address + (n * (zero, ), ))) is not None), None)
        if found is None:
            raise ValueError(messages.NO_HEAD_VARIABLE.format(max_lambdas))
        n, (port_out, levels) = found
        bound: list[terms.Variable] = []
        for _ in range(n):
            bound.append(terms.Variable.fresh(
                f"x{len(scope) + len(bound)}", cod.exponent, *variables))
            cod = cod.base
        scope = scope | {
            (port, address, i): var for i, var in enumerate(bound)}
        p = max((i for i, level in enumerate(levels)
                 if set(level) - {zero}), default=0)
        binder, arguments = (levels + ((), (), ))[p:p + 2]
        i = next((i for i, mark in enumerate(reversed(binder))
                  if mark != zero), len(binder))
        term = scope[port_out, levels[:p], i] if binder[-i - 1:][:1] == (
            one, ) else variables[port_out - 1]
        typ = term.cod
        for j, _ in enumerate(arguments):
            term = term(read(port_out, levels[:p] + (
                binder, (one, ) + j * (zero, )), typ.exponent, scope))
            typ = typ.base
        for var in reversed(bound):
            term = terms.Lambda(var, term)
        return term
    return read(0, (), cod, {})


class Name:
    """
    A name of the interaction calculus :cite:p:`FernandezMackie99`: one end of
    a wire of a net, the other end being the other occurrence of the name.

    The type of an end is that of the wire leaving the term it stands for,
    so that the two ends of a name have dual types, ``A`` and ``A.r``.

    Parameters:
        name : The name, shared by both ends of the wire.
        cod : The type of this end, one wire.

    Example
    -------
    >>> A = compact.Ty("A")
    >>> x = Name("x", A)
    >>> print(x)
    x
    >>> assert x.names == [x] and x.substitute("x", Name("y", A)).name == "y"
    """
    def __init__(self, name: str, cod: compact.Ty):
        if len(cod) != 1:
            raise ValueError(messages.NOT_ATOMIC.format(cod, len(cod)))
        self.name, self.cod = name, cod

    def __eq__(self, other):
        return isinstance(other, Name)\
            and (self.name, self.cod) == (other.name, other.cod)

    def __hash__(self):
        return hash((self.name, self.cod))

    def __repr__(self):
        return f"{factory_name(type(self))}({self.name!r}, {self.cod!r})"

    def __str__(self):
        return self.name

    @property
    def names(self) -> list[Name]:
        """ The names in a term, from left to right: the name itself. """
        return [self]

    def substitute(self, name: str, term: Name | Term) -> Name | Term:
        """ The term in place of a name, ``t[term/name]`` in the calculus. """
        return term if self.name == name else self

    def rename(self, names: dict[str, str]) -> Name:
        """ The name renamed by a mapping, itself if the mapping misses it. """
        return type(self)(names.get(self.name, self.name), self.cod)


class Term:
    """
    A term of the interaction calculus :cite:p:`FernandezMackie99`: an agent
    applied to a term or a name on each of its auxiliary ports, i.e. a tree
    of agents with its principal port as root and names as leaves.

    The agent is either upright, of type its principal port ``A``, or upside
    down, i.e. the :meth:`~discopy.cat.Box.dagger` of an agent, of type
    ``A.r``: the type of a term is that of the wire leaving its root, and
    that of each argument the type of the wire leaving it.

    Parameters:
        agent : The agent at the root, upright or upside down.
        args : A name or a term for each of its auxiliary ports.

    Example
    -------
    >>> A = compact.Ty("A")
    >>> gamma, epsilon = Agent("γ", A @ A, A), Agent("ε", compact.Ty(), A)
    >>> term = Term(gamma, Name("x", A), Term(epsilon))
    >>> print(term)
    γ(x, ε)
    >>> assert term.cod == A and term.names == [Name("x", A)]
    >>> assert Term(gamma.dagger(), Name("x", A.r), Name("y", A.r)).cod == A.r
    >>> Term(gamma, Name("x", A))
    Traceback (most recent call last):
     ...
    ValueError: γ of auxiliary ports [A, A] does not apply to (x).
    """
    def __init__(self, agent: Agent, *args: Name | Term):
        assert_isinstance(agent, Agent)
        if agent.z:
            raise ValueError(messages.TYPE_ERROR.format(
                "an agent upright or upside down", agent))
        self.cod, ports = self.ports(agent)
        if [arg.cod for arg in args] != ports:
            raise ValueError(
                f"{agent} of auxiliary ports [{', '.join(map(str, ports))}] "
                f"does not apply to ({', '.join(map(str, args))}).")
        self.agent, self.args = agent, args

    @staticmethod
    def ports(agent) -> tuple[compact.Ty, list[compact.Ty]]:
        """
        The type of a term with an agent at its root, and that of each of its
        arguments: for an agent upside down, the duals of its ports.
        """
        if agent.is_dagger:
            return agent.dom.r, [
                agent.cod[i:i + 1].r for i in range(len(agent.cod))]
        return agent.cod, [agent.dom[i:i + 1] for i in range(len(agent.dom))]

    def __eq__(self, other):
        return isinstance(other, Term)\
            and (self.agent, self.args) == (other.agent, other.args)

    def __hash__(self):
        return hash((self.agent, self.args))

    def __repr__(self):
        return f"{factory_name(type(self))}("\
            + ", ".join(map(repr, (self.agent, ) + self.args)) + ")"

    def __str__(self):
        return str(self.agent) + (
            f"({', '.join(map(str, self.args))})" if self.args else "")

    @property
    def names(self) -> list[Name]:
        """ The names in a term, from left to right. """
        return [name for arg in self.args for name in arg.names]

    def substitute(self, name: str, term: Name | Term) -> Term:
        """ The term in place of a name, ``t[term/name]`` in the calculus. """
        return type(self)(self.agent, *(
            arg.substitute(name, term) for arg in self.args))

    def rename(self, names: dict[str, str]) -> Term:
        """ The term with its names renamed by a mapping. """
        return type(self)(
            self.agent, *(arg.rename(names) for arg in self.args))


class Configuration:
    """
    A configuration of the interaction calculus :cite:p:`FernandezMackie99`,
    ``⟨t1, ..., tn | v1 = w1, ..., vk = wk⟩``: an interface of terms and a
    multiset of equations between terms, each name occurring twice, i.e. a
    net cut into trees, see :meth:`to_net` and :meth:`from_net`.

    The trees of the interface are the outputs of the net, and those of its
    inputs, written ``⟨u1, ..., um → t1, ..., tn | ...⟩``, are the inputs, a
    term ``u`` of type ``X.r`` on an input of type ``X``. An equation joins
    two terms of dual types, as a cup does, and so do the two occurrences of
    a name, so that an active pair ``α >> β.dagger()`` is the equation
    ``α(...) = β[::-1](...)``.

    Parameters:
        interface : The terms on the outputs of the net.
        equations : The pairs of terms joined by a wire.
        inputs : The terms on the inputs of the net.

    Example
    -------
    >>> A = compact.Ty("A")
    >>> gamma, epsilon = Agent("γ", A @ A, A), Agent("ε", compact.Ty(), A)
    >>> x, y = Name("x", A), Name("y", A)
    >>> config = Configuration((y, ), ((
    ...     Term(gamma, x, Term(epsilon)),
    ...     Term(gamma.dagger(), Name("x", A.r), Name("y", A.r))), ))
    >>> print(config)
    ⟨y | γ(x, ε) = γ[::-1](x, y)⟩
    >>> print(Configuration.from_net(config.to_net()))
    ⟨x0 | γ(x1, ε) = γ[::-1](x1, x0)⟩
    >>> Configuration((x, x))
    Traceback (most recent call last):
     ...
    ValueError: Expected each name twice with dual types, got x: A, A instead.
    """
    def __init__(self, interface: Sequence[Name | Term] = (),
                 equations: Sequence[tuple[Name | Term, Name | Term]] = (),
                 inputs: Sequence[Name | Term] = ()):
        self.interface, self.inputs = tuple(interface), tuple(inputs)
        self.equations = tuple(map(tuple, equations))
        for left, right in self.equations:
            if left.cod != right.cod.r:
                raise ValueError(messages.TYPE_ERROR.format(
                    f"{right} of type {left.cod.r}", right.cod))
        ends = {}
        for name in self.names:
            ends.setdefault(name.name, []).append(name.cod)
        for name, cods in ends.items():
            if len(cods) != 2 or cods[0] != cods[1].r:
                raise ValueError(messages.TYPE_ERROR.format(
                    "each name twice with dual types",
                    f"{name}: {', '.join(map(str, cods))}"))

    @property
    def terms(self) -> list[Name | Term]:
        """ The inputs, the interface then each side of each equation. """
        return list(self.inputs + self.interface) + [
            side for equation in self.equations for side in equation]

    @property
    def names(self) -> list[Name]:
        """ The names of a configuration, each occurring twice. """
        return [name for term in self.terms for name in term.names]

    def __eq__(self, other):
        return isinstance(other, Configuration) and (
            self.interface, self.equations, self.inputs) == (
                other.interface, other.equations, other.inputs)

    def __hash__(self):
        return hash((self.interface, self.equations, self.inputs))

    def __repr__(self):
        inputs = f", inputs={self.inputs!r}" if self.inputs else ""
        return f"{factory_name(type(self))}({self.interface!r}, "\
            f"{self.equations!r}{inputs})"

    def __str__(self):
        inputs = ", ".join(map(str, self.inputs)) + " → " if self.inputs\
            else ""
        interface = ", ".join(map(str, self.interface))
        equations = ", ".join(
            f"{left} = {right}" for left, right in self.equations)
        return f"⟨{inputs}{interface} | {equations}⟩"

    def to_net(self) -> Net:
        """
        The net of a configuration: an agent for each node of its trees, and
        a wire for each name, each equation and each edge of its trees.

        Example
        -------
        >>> A = compact.Ty("A")
        >>> gamma = Agent("γ", A @ A, A)
        >>> x, y = Name("x", A), Name("y", A)
        >>> config = Configuration(
        ...     (Term(gamma, x, y), ), inputs=(Name("x", A.r), Name("y", A.r)))
        >>> print(config)
        ⟨x, y → γ(x, y) | ⟩
        >>> assert config.to_net() == gamma
        """
        parent, types, boxes, box_wires = [], [], [], []
        ends = {}

        def fresh(typ):
            parent.append(len(parent))
            types.append(typ)
            return len(parent) - 1

        def find(spider):
            while parent[spider] != spider:
                spider = parent[spider]
            return spider

        def place(term, spider):
            if isinstance(term, Name):
                ends.setdefault(term.name, []).append(spider)
                return
            args = [fresh(arg.cod) for arg in term.args]
            boxes.append(term.agent)
            box_wires.append(
                ((spider, ), tuple(args)) if term.agent.is_dagger
                else (tuple(args), (spider, )))
            for arg, wire in zip(term.args, args):
                place(arg, wire)

        dom_wires = tuple(fresh(term.cod) for term in self.inputs)
        cod_wires = tuple(fresh(term.cod) for term in self.interface)
        for term, spider in zip(
                self.inputs + self.interface, dom_wires + cod_wires):
            place(term, spider)
        for left, right in self.equations:
            spider = fresh(left.cod)
            place(left, spider)
            place(right, spider)
        for first, second in ends.values():
            parent[find(second)] = find(first)
        relabel = lambda wires: tuple(map(find, wires))
        wires = (relabel(dom_wires), tuple(
            (relabel(x), relabel(y)) for x, y in box_wires),
            relabel(cod_wires))
        dom = compact.Ty().tensor(*(term.cod.r for term in self.inputs))
        cod = compact.Ty().tensor(*(term.cod for term in self.interface))
        return cospan.hypergraph.Hypergraph[Net](
            dom, cod, tuple(boxes), wires,
            {find(s): types[s] for s in range(len(parent))}
        ).to_diagram()  # ty: ignore[invalid-return-type]

    @classmethod
    def from_net(cls, net: Net) -> Configuration:
        """
        The configuration of a net: a tree hangs from each agent whose
        principal port is on the boundary or on that of another agent, and
        a cycle of agents each on an auxiliary port of the next is cut by an
        equation ``x = t``. The names are ``x0``, ``x1``, ... in order.

        Example
        -------
        >>> A = compact.Ty("A")
        >>> gamma, epsilon = Agent("γ", A @ A, A), Agent("ε", compact.Ty(), A)
        >>> print(Configuration.from_net(epsilon @ A >> gamma))
        ⟨x0 → γ(ε, x0) | ⟩
        >>> print(Configuration.from_net(gamma >> gamma.dagger()))
        ⟨x0, x1 → x2, x3 | γ(x0, x1) = γ[::-1](x2, x3)⟩
        >>> print(Configuration.from_net(
        ...     Net.caps(A.r, A) >> A.r @ gamma.dagger()
        ...     >> Net.cups(A.r, A) @ A))
        ⟨x0 | x1 = γ[::-1](x1, x0)⟩
        """
        graph = net.to_hypergraph()
        n_inputs = len(graph.dom)
        ends, slots, box_ports, start = {}, {}, [], n_inputs
        for i, spider in enumerate(graph.flat_wires):
            ends.setdefault(spider, []).append(i)
        for i in range(n_inputs):
            slots[i] = graph.dom[i:i + 1].r
        for i in range(len(graph.cod)):
            slots[len(graph.flat_wires) - len(graph.cod) + i]\
                = graph.cod[i:i + 1]
        for box in graph.boxes:
            dom = list(range(start, start + len(box.dom)))
            start += len(box.dom)
            cod = list(range(start, start + len(box.cod)))
            start += len(box.cod)
            principal, aux = (dom[0], cod) if box.is_dagger else (cod[0], dom)
            box_ports.append((principal, aux))
            slots.update(zip(aux, Term.ports(box)[1]))
        other = {i: j for wire in ends.values() if len(wire) == 2
                 for i, j in (wire, wire[::-1])}
        owner = {principal: k for k, (principal, _) in enumerate(box_ports)}
        holder = {port: k for k, (_, aux) in enumerate(box_ports)
                  for port in aux}
        parent = lambda k: holder.get(other[box_ports[k][0]])

        cuts: list[int] = []
        for k in range(len(graph.boxes)):
            path: list[int | None] = []
            while k not in path + cuts + [None]:
                path, k = path + [k], parent(k)
            if k is not None and k in path:
                cuts.append(k)
        names = {}

        def name(port):
            spider = graph.flat_wires[port]
            names.setdefault(spider, f"x{len(names)}")
            return Name(names[spider], slots[port])

        def tree(k):
            return Term(graph.boxes[k], *map(arg, box_ports[k][1]))

        def arg(port):
            k = owner.get(other[port])
            return name(port) if k is None or k in cuts else tree(k)

        inputs = tuple(map(arg, range(n_inputs)))
        interface = tuple(map(arg, range(
            len(graph.flat_wires) - len(graph.cod), len(graph.flat_wires))))
        equations = [
            (tree(k), tree(owner[other[principal]]))
            for k, (principal, _) in enumerate(box_ports)
            if other[principal] in owner and owner[other[principal]] > k]
        for k in cuts:
            end = name(other[box_ports[k][0]])
            equations.append((Name(end.name, end.cod.r), tree(k)))
        for spider in graph.scalar_spiders:
            names.setdefault(spider, f"x{len(names)}")
            typ = graph.spider_types[spider]
            equations.append(
                (Name(names[spider], typ), Name(names[spider], typ.r)))
        return cls(interface, equations, inputs)

    def indirect(self, i: int) -> Configuration | None:
        """
        Substitute the term of the ``i``-th equation for its name, ``x = t``,
        at the other occurrence of the name, or ``None`` when neither side is
        a name, or when the name occurs in the term, a deadlock. This is one
        rule of the lightweight calculus, named after where the name occurs:
        communication in the side of an equation, ``t = x`` becoming
        ``t = t``, substitution inside one and collect in the interface.

        Example
        -------
        >>> A = compact.Ty("A")
        >>> gamma, epsilon = Agent("γ", A @ A, A), Agent("ε", compact.Ty(), A)
        >>> config = Configuration((Name("x", A), ), (
        ...     (Name("x", A.r), Term(gamma, Name("y", A), Term(epsilon))),
        ...     (Name("y", A.r), Term(epsilon))))
        >>> print(config.indirect(0))
        ⟨γ(y, ε) | y = ε⟩
        >>> print(config.indirect(1))
        ⟨x | x = γ(ε, ε)⟩
        >>> assert config.indirect(0).to_net() == config.to_net()
        """
        left, right = self.equations[i]
        name, term = (left, right) if isinstance(left, Name)\
            and left.name not in [x.name for x in right.names] else (
                right, left)
        if not isinstance(name, Name)\
                or name.name in [x.name for x in term.names]:
            return None
        rest = self.equations[:i] + self.equations[i + 1:]
        sub = lambda t: t.substitute(name.name, term)
        return type(self)(
            tuple(map(sub, self.interface)),
            tuple((sub(x), sub(y)) for x, y in rest),
            tuple(map(sub, self.inputs)))

    def interact(self, i: int, system: System) -> Configuration | None:
        """
        Rewrite the ``i``-th equation, ``α(t1, ..., tm) = β[::-1](s1, ...)``
        with ``α`` and ``β`` of the same principal port, by the net that a
        :data:`System` gives them, or ``None`` when it gives none: the
        equations of that net, with fresh names, are added with
        ``ti = ui`` for each of its inputs ``ui`` and ``vj = sj`` for each of
        its outputs ``vj``, as the interaction rule of the calculus does.

        Example
        -------
        >>> A = compact.Ty("A")
        >>> gamma, epsilon = Agent("γ", A @ A, A), Agent("ε", compact.Ty(), A)
        >>> x, y = Name("x", A), Name("y", A)
        >>> config = Configuration((Name("x", A.r), Name("y", A.r)), ((
        ...     Term(epsilon.dagger()), Term(gamma, x, y)), ))
        >>> print(config)
        ⟨x, y | ε[::-1] = γ(x, y)⟩
        >>> print(config.interact(0, combinators))
        ⟨x, y | x = ε[::-1], y = ε[::-1]⟩
        """
        term, other = self.equations[i]
        if isinstance(term, Term) and term.agent.is_dagger:
            term, other = other, term
        if not isinstance(term, Term) or not isinstance(other, Term)\
                or term.agent.is_dagger or not other.agent.is_dagger\
                or term.cod != other.cod.r:
            return None
        rule = system(term.agent, other.agent.dagger())
        if rule is None:
            return None
        result = type(self).from_net(rule)
        used = {x.name for x in self.names}
        fresh = {}
        for x in result.names:
            if x.name not in fresh:
                new = x.name
                while new in used:
                    new += "'"
                fresh[x.name] = new
                used.add(new)
        rename = lambda t: t.rename(fresh)
        equations = list(zip(term.args, map(rename, result.inputs)))\
            + list(zip(map(rename, result.interface), other.args))\
            + [(rename(x), rename(y)) for x, y in result.equations]
        return type(self)(
            self.interface,
            self.equations[:i] + tuple(equations) + self.equations[i + 1:],
            self.inputs)

    def normal_form(self, system: System) -> Configuration:
        """
        Reduce a configuration until no rule applies, every :meth:`indirect`
        before every :meth:`interact`. It need not terminate.

        Example
        -------
        >>> A = compact.Ty("A")
        >>> gamma, delta = Agent("γ", A @ A, A), Agent("δ", A @ A, A)
        >>> epsilon = Agent("ε", compact.Ty(), A)
        >>> net = epsilon @ epsilon >> gamma >> delta.dagger()
        >>> config = Configuration.from_net(net)
        >>> print(config)
        ⟨x0, x1 | γ(ε, ε) = δ[::-1](x0, x1)⟩
        >>> print(config.normal_form(combinators))
        ⟨γ(ε, ε), γ(ε, ε) | ⟩
        """
        config = self
        while True:
            for step in (config.indirect, lambda i: config.interact(
                    i, system)):
                result = next(filter(None, map(
                    step, range(len(config.equations)))), None)
                if result is not None:
                    config = result
                    break
            else:
                return config


Rewrite = rewrite.Rewrite[Net]


class Interaction[category](rewrite.Step):
    """
    The interaction of an active pair by an interaction :data:`System`, a
    step of the rewrites of the ``category``, that of ``alpha`` when not
    given: from the active pair ``alpha >> beta.dagger()`` to the net the
    system sends it to.

    Parameters:
        alpha : The agent above, with its principal port as output.
        beta : The agent whose dagger is below, with its principal port as
            output.
        system : The system that rewrites the pair.
        is_dagger : Whether the step goes from the net back to the pair.

    Example
    -------
    >>> A = compact.Ty("A")
    >>> gamma, epsilon = Agent("γ", A @ A, A), Agent("ε", compact.Ty(), A)
    >>> step = Interaction(gamma, epsilon, combinators)
    >>> assert type(step).ar is Rewrite
    >>> print(step.dom, "|", step.cod)
    γ >> ε[::-1] | ε[::-1] @ A >> ε[::-1]
    >>> assert step.dagger().cod == step.dom
    >>> assert step.frame(0) == step.dom.to_drawing()
    >>> assert step.frame(1) == step.cod.to_drawing()
    >>> Interaction(gamma, Agent("f", A, A), combinators)
    Traceback (most recent call last):
    ...
    discopy.utils.AxiomError: Agents γ and f do not interact.
    """
    serialised_attrs = ("alpha", "beta", "system", "*", "is_dagger")

    @classmethod
    def levels(cls, C) -> tuple[type, ...]:
        """
        The steps of the category, of which an interaction is one.

        >>> from discopy import rewrite
        >>> assert Interaction.levels(Net) == (rewrite.Step[Net], )
        >>> assert issubclass(Interaction[Net], rewrite.Step[Net])
        """
        return (rewrite.Step[C], )

    @staticmethod
    def category_of(*args, **kwargs) -> type:
        """ The category of the agent ``alpha``, the first argument. """
        return (args[0] if args else kwargs["alpha"]).ar

    def __init__(self, alpha: Agent, beta: Agent, system: System,
                 is_dagger=False):
        self.alpha, self.beta, self.system = alpha, beta, system
        dom, cod = alpha >> beta.dagger(), system(alpha, beta)
        if cod is None:
            raise AxiomError(messages.NO_INTERACTION.format(alpha, beta))
        dom, cod = (cod, dom) if is_dagger else (dom, cod)
        rewrite.Step.__init__(self, f"Interaction({alpha}, {beta})",
                              dom, cod, is_dagger=is_dagger)

    def __repr__(self):
        return f"interaction.Interaction({self.alpha!r}, {self.beta!r}, "\
            f"{self.system.__name__ if isinstance(self.system, FunctionType)
               else repr(self.system)}"\
            + (", is_dagger=True)" if self.is_dagger else ")")

    def dagger(self) -> Interaction:
        return type(self)(self.alpha, self.beta, self.system,
                          is_dagger=not self.is_dagger)

    def frame(self, t: float):
        """
        The active pair shrinks until half way, then the net it rewrites
        into grows, see :meth:`~discopy.rewrite.Substitution.frame`.

        Parameters:
            t : The fraction of the way, from ``0`` to ``1``.
        """
        return Substitution(self.dom, self.cod).frame(t)

    @classmethod
    def at(cls, net: Net, i: int, system: System) -> rewrite.Rewrite:
        """
        The rewrite of a net with one box in each layer that brings agent
        ``i`` and the agent at its principal port together, by interchangers
        and slides through permutations, see
        :class:`~discopy.monoidal.Interchanging` and
        :class:`~discopy.symmetric.SwapSliding`, then makes them interact.

        Parameters:
            net : The net to rewrite.
            i : The index of an agent with its principal port as output.
            system : The system that rewrites the pair.

        Raises:
            ValueError : When ``system`` raises on the pair, or sends it to
                a net of other boundaries.
            AxiomError : When a layer has more than one box, or the
                principal port of agent ``i`` meets no
                principal port through permutations, or ``system`` does not
                rewrite the pair.

        Example
        -------
        >>> A = compact.Ty("A")
        >>> gamma, delta = Agent("γ", A @ A, A), Agent("δ", A @ A, A)
        >>> epsilon = Agent("ε", compact.Ty(), A)
        >>> net = epsilon @ gamma >> Net.swap(A, A) >> A @ delta[::-1]
        >>> for layer in Interaction.at(net, 0, combinators).inside:
        ...     print(layer)
        Interchanging(ε, γ, left=True) >> Swap(A, A) >> A @ δ[::-1]
        γ >> SwapSliding(ε, Swap(A, A), 0) >> A @ δ[::-1]
        γ >> A @ Interaction(ε, δ)
        """
        if any(len(layer.boxes) != 1 for layer in net.inside):
            raise AxiomError(messages.NOT_ONE_BOX_EACH.format(net))
        if not isinstance(net.boxes[i], Agent) or net.boxes[i].is_upside_down:
            raise AxiomError(messages.NOT_AN_ACTIVE_PAIR.format(
                net.boxes[i], i))
        result = net.Rewrite.id(net)
        while i + 1 < len(result.cod):
            diagram = result.cod
            alpha, below = diagram.boxes[i:i + 2]
            port, offset = diagram.offsets[i:i + 2]
            if not offset <= port < offset + len(below.dom):
                k = diagram.beside(i)
                result >>= monoidal.Interchanging.at(
                    diagram, i, blocks=(1, k))
                i += k
            elif isinstance(below, symmetric.Permutation):
                result >>= symmetric.SwapSliding.at(diagram, i)
                i += len(result.cod) - len(diagram) + 1
            elif isinstance(below, Agent) and below.is_upside_down\
                    and port == offset:
                pair = alpha >> below
                try:
                    rule = system(alpha, below.dagger())
                except AxiomError as error:
                    raise ValueError(messages.RULE_RAISED.format(
                        alpha, below.dagger(), error)) from error
                if rule is None:
                    break
                if (rule.dom, rule.cod) != (pair.dom, pair.cod):
                    raise ValueError(messages.NOT_PARALLEL.format(*(
                        f"{d}: {d.dom} -> {d.cod}" for d in (pair, rule))))
                step = cls(alpha, below.dagger(), system)
                wires = diagram.inside[i].dom
                return result >> step.whisker(
                    left=wires[:port], right=wires[port + len(alpha.dom):]
                ).whisker(left=diagram[:i], right=diagram[i + 2:])
            else:
                break
        raise AxiomError(messages.NOT_AN_ACTIVE_PAIR.format(net.boxes[i], i))

    @classmethod
    def around(cls, net: Net, i: int, system: System) -> rewrite.Rewrite:
        """
        The rewrite of a net that pulls the principal wire of agent ``i``
        taut, see :meth:`~discopy.compact.Diagram.tighten`, then makes it
        interact with its partner, see :meth:`at`: every step is an exact
        move, so that its animation has no jump. This one is specific to
        nets, as an interaction is a rule of a system on an active pair.

        Parameters:
            net : The net to rewrite.
            i : The index of an agent with its principal port as output.
            system : The system that rewrites the pair.

        Raises:
            AxiomError : When agent ``i`` is upside down, its principal wire
                cannot be pulled taut, see
                :meth:`~discopy.compact.Diagram.tighten`, or ``system`` does
                not rewrite the pair.

        Example
        -------
        >>> from discopy import hypergraph
        >>> x = compact.Ty(hypergraph.Wire("x"))
        >>> lam, app = Agent("λ", x @ x, x), Agent("@", x @ x, x)
        >>> c = Agent("c", compact.Ty(), x)
        >>> def beta(alpha, beta):
        ...     if {alpha.name, beta.name} == {"λ", "@"}:
        ...         return Net.id(alpha.dom)
        >>> net = (Net.caps(x, x) >> app[::-1] @ x >> x @ x @ c @ x
        ...     >> x @ Net.cups(x, x) @ x >> x @ x @ Net.caps(x, x)
        ...     >> x @ x @ lam >> x @ Net.cups(x, x))
        >>> Interaction.at(net, 5, beta)
        Traceback (most recent call last):
        ...
        discopy.utils.AxiomError: Agent λ at layer 5 is in no active pair.
        >>> rewrite = Interaction.around(net, 5, beta)
        >>> assert not any(isinstance(step, Substitution)
        ...     for layer in rewrite.inside for step in layer.steps
        ...     if not isinstance(step.dom.boxes[0], symmetric.Permutation))
        >>> assert rewrite.cod.to_hypergraph() == c.to_hypergraph()
        """
        if not isinstance(net.boxes[i], Agent) or net.boxes[i].is_upside_down:
            raise AxiomError(messages.NOT_AN_ACTIVE_PAIR.format(
                net.boxes[i], i))
        tightened, k = net.tighten(i)
        return tightened >> cls.at(tightened.cod, k, system)


Substitution = rewrite.Substitution
