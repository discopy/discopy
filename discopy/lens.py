# -*- coding: utf-8 -*-

"""
Monoidal `lenses
<https://ncatlab.org/nlab/show/lens+%28in+computer+science%29>`_, also called
optics, over an underlying `category`, with one class for each doctrine as in
:mod:`~discopy.para`: :class:`Symmetric` over a symmetric category,
:class:`Traced` over a traced one, :class:`Compact` over a compact one,
:class:`Markov`, the lenses `(get, put)` of functional programming, over a
Markov one, i.e. the symmetric lenses whose residual is the input, copied, and
:class:`Comarkov` over one that is comarkov too, where they form a Markov
category.

A lens from a pair `(x, x_)` to a pair `(y, y_)` is a residual `m` with a
`forward` morphism `x -> y @ m` and a `backward` morphism `m @ y_ -> x_` in
the underlying category, see :cite:t:`Riley18`, the residual on the right
of the forward leg and on the left of the backward one, so that the two
legs side by side draw as a comb. Composition tensors the residuals, as in
the category of parametric maps :mod:`~discopy.para`: the forward leg is a
coparametric map with the residual as coparameter, the backward leg a
parametric map with the residual as parameter :cite:p:`CapucciEtAl21`.
When the underlying category is cartesian, a lens is a pair `(get, put)`
with the residual normalised to `x` by copying, the bidirectional accessors
of :cite:t:`ClarkeEtAl20`; when it is traced, a lens is an integer
diagram :mod:`~discopy.interaction` with the residual as the wire between
the two legs, see :meth:`Symmetric.to_int`. Two lenses are equal when their
representatives are; the quotient by sliding a morphism across the residual
is decided by :meth:`Symmetric.comb` for diagrams in the free traced
category and by :meth:`Symmetric.to_markov` when copy is natural, i.e. in a
cartesian category: over a Markov category, `to_markov` forgets the
correlation between output and residual.

Summary
-------

.. autosummary::
    :template: class.rst
    :nosignatures:
    :toctree:

    Ty
    Symmetric
    Traced
    Compact
    Markov
    Comarkov
    Prism

Example
-------

Lenses over :class:`Function <discopy.python.multiplicative.Function>` are
the accessors of functional programming: `get` reads a part of a structure
and `put` writes it back. The lens on the first component of a pair:

>>> from discopy import python
>>> from discopy.python import Function
>>> P = Ty[python.Ty]((int, str), (int, str))
>>> A = Ty[python.Ty]((int, ), (int, ))
>>> first = Markov[Function](P, A,
...     Function(lambda a, b: a, (int, str), (int, )),
...     Function(lambda a, b, a_: (a_, b), (int, str, int), (int, str)))
>>> first.get(1, "b")
1
>>> first.put(1, "b", 2)
(2, 'b')

It is well-behaved, i.e. it satisfies the three lens laws:

>>> assert first.get(*first.put(1, "b", 2)) == 2
>>> assert first.put(1, "b", first.get(1, "b")) == (1, "b")
>>> assert first.put(*first.put(1, "b", 2), 3) == first.put(1, "b", 3)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar, Self
from discopy import (
    comarkov, compact, hypergraph, interaction, copydiscard, messages, op,
    symmetric)
from discopy.feedback import symmetric as traced
from discopy.abc import (
    ComarkovCategory, CompactCategory, MarkovCategory, SymmetricCategory,
    TracedCategory)
from discopy.testable import (
    Equation, Equation as AbstractEquation, Hom, Obj, Tensor, TestableGeneric,
    Var, axiom, quotient)
from discopy.utils import (
    AxiomError, assert_iscomposable, assert_isinstance, classproperty,
    factory_name, get_origin, unbiased)


class Ty(interaction.Ty):
    """
    A pair of types of the underlying category, tensored componentwise.

    Parameters:
        positive : The forward half of the type.
        negative : The backward half of the type.

    Note
    ----
    An :class:`interaction.Ty <discopy.interaction.Ty>` reverses the
    negative halves when tensoring, as the duals of a rigid category do;
    the underlying category of a lens is symmetric, so its
    :attr:`negatives` stay side by side and a gradient comes back in the
    order of the inputs.

    >>> from discopy.monoidal import List
    >>> x = Ty[List[str]](("x", ), ("x'", ))
    >>> y = Ty[List[str]](("y", ), ("y'", ))
    >>> assert x @ y == Ty[List[str]](("x", "y"), ("x'", "y'"))
    >>> assert -(x @ y) == -x @ -y
    """
    natural = symmetric.Ty
    positive: natural
    negative: natural
    negatives = staticmethod(tuple)


def pairs(category) -> type:
    """ The pairs of objects of a category, e.g. of lists of types. """
    return Ty[category.ob]


class Sliding[category](TestableGeneric, tuple):
    """
    The premises of residual sliding: two boundaries and three maps.

    >>> from discopy.symmetric import Ty as T, Box, Id
    >>> E, F = T("E"), T("F")
    >>> h = Box("h", E, F)
    >>> data = Sliding[Symmetric]((Ty(E, F), Ty(), Id(E), h, Id(F)))
    >>> assert Symmetric.sliding(data)
    """
    @classmethod
    def checked_params(cls):
        return ()

    @classmethod
    def strategy(cls, **params):
        from hypothesis import strategies as st

        @st.composite
        def slides(draw):
            C = cls.category.category
            A, B = draw(pairs(C).strategy()), draw(pairs(C).strategy())
            E, F = draw(C.ob.strategy()), draw(C.ob.strategy())
            h = draw(C.strategy(dom=E, cod=F, **params))
            f = draw(C.strategy(dom=A.positive, cod=B.positive @ h.dom,
                                **params))
            g = draw(C.strategy(dom=h.cod @ B.negative, cod=A.negative,
                                **params))
            return cls((A, B, f, h, g))

        return slides()


@dataclass
class Symmetric[category](SymmetricCategory, TestableGeneric):
    """
    A lens from `dom` to `cod` over a symmetric `category` is a `residual`
    with a `forward` morphism `dom.positive -> cod.positive @ residual` and
    a `backward` morphism `residual @ cod.negative -> dom.negative`.

    Parameters:
        dom (Ty) : The domain of the lens.
        cod (Ty) : The codomain of the lens.
        forward (category) :
            The morphism ``dom.positive -> cod.positive @ residual``.
        backward (category) :
            The morphism ``residual @ cod.negative -> dom.negative``.
        residual (category.ob) : The residual, empty by default.

    Note
    ----
    The structure of the underlying category lifts leg by leg, or not at
    all. Over a traced category, lenses are traced, see :class:`Traced`.
    Over a compact or hypergraph category, cups, caps and spiders lift with
    empty residual, since :meth:`lift` is a strict monoidal functor from
    the category and its opposite: the dual of `(x, x_)` is `(x.r, x_.r)`,
    with the cup of `x` and the cap of `x_` as legs, and the copy of
    `(x, x_)` has the copy of `x` and the merge of `x_` as legs, which is
    how the reverse derivative of a fan-out sums the gradients. Over a
    Markov category, lenses are only symmetric: copying a pair would ask
    for a merge on its negative half and discarding for a unit, which is
    why :class:`Markov`, the subclass with the copied input as residual,
    is only a symmetric category too, and :class:`Comarkov`, over a
    category with both, a Markov one.

    .. admonition:: Summary

        .. autosummary::

            lift
            id
            then
            tensor
            swap
            comb
            to_int
            to_markov
    """
    @classmethod
    def checked_params(cls) -> tuple:
        """ The default underlying category, for the class itself. """
        return (cls.category, )

    category = symmetric.Diagram
    ob = classproperty(lambda cls: pairs(cls.category))

    dom: ob  # ty: ignore[invalid-type-form]
    cod: ob  # ty: ignore[invalid-type-form]
    forward: category
    backward: category
    residual: category.ob = None  # ty: ignore[invalid-type-form]

    @classmethod
    def Equation(cls, *terms: Symmetric, **params) -> AbstractEquation:
        """
        The equation of a law, compared by the boundary of its terms and
        their :meth:`comb` up to the equation of the underlying
        category, e.g. its hypergraph, so that two lenses are equal when they
        wire the same legs, whatever their residual.

        Example
        -------
        >>> from discopy.python import Function
        >>> A = Ty[Function.ob]((int, ), (int, ))
        >>> lens = Markov[Function](A, A,
        ...     Function(lambda a: a, (int, ), (int, )),
        ...     Function(lambda a, a_: a_, (int, int), (int, )))
        >>> M = Markov[Function]
        >>> assert M.Equation(lens, lens >> M.id(A))
        """
        return Equation(*terms, **params, up_to=lambda lens: (
            lens.dom, lens.cod, quotient(cls.category, lens.comb())))

    @axiom
    def sliding(cls, data: Sliding[Self]) -> AbstractEquation:
        """
        Slide `h : E -> F` from the forward leg to the backward leg.
        This is :meth:`~discopy.para.Symmetric.recopar` on the forward
        leg or :meth:`~discopy.para.Symmetric.reparam` on the backward
        leg, swapping the parameter to the right and back. Both sides
        live in the ambient lenses even for a restricted subclass.
        """
        A, B, f, h, g = data
        L = Symmetric[cls.category]  # ty: ignore[invalid-type-form]
        return L.Equation(L(A, B, f >> B.positive @ h, g, h.cod),
                          L(A, B, f, h @ B.negative >> g, h.dom))

    @classmethod
    def strategy(cls, *, dom=None, cod=None, **params):
        """
        Generate lenses: a residual, then a forward and a backward leg from
        the strategy of the underlying category, with the boundary they
        need, the parameters passed to both.
        """
        from hypothesis import strategies as st

        @st.composite
        def lenses(draw):
            source = draw(cls.ob.strategy()) if dom is None else dom
            target = draw(cls.ob.strategy()) if cod is None else cod
            residual = draw(cls.category.ob.strategy())
            forward = draw(cls.category.strategy(
                dom=source.positive, cod=target.positive @ residual,
                **params))
            backward = draw(cls.category.strategy(
                dom=residual @ target.negative, cod=source.negative,
                **params))
            return cls(source, target, forward, backward, residual)

        return lenses()

    def __post_init__(self):
        if self.residual is None:
            self.residual = self.category.ob()
        assert_isinstance(self.dom, self.ob)
        assert_isinstance(self.cod, self.ob)
        assert_isinstance(self.forward, self.category)
        assert_isinstance(self.backward, self.category)
        assert_isinstance(self.residual, self.category.ob)
        identity = self.category.id
        assert_iscomposable(identity(self.dom.positive), self.forward)
        assert_iscomposable(
            self.forward, identity(self.cod.positive @ self.residual))
        assert_iscomposable(
            identity(self.residual @ self.cod.negative), self.backward)
        assert_iscomposable(self.backward, identity(self.dom.negative))

    def __repr__(self):
        factory, category = map(
            factory_name, (get_origin(type(self)), self.category))
        return f"{factory}[{category}]({self.dom!r}, {self.cod!r}, "\
            f"{self.forward!r}, {self.backward!r}, {self.residual!r})"

    @classmethod
    def lift(
            cls, forward: category,
            backward: category = None,  # ty: ignore[invalid-parameter-default]
    ) -> Symmetric:
        """
        A morphism `x -> y` of the underlying category as a lens from
        `(x, x_)` to `(y, y_)` with empty residual, the backward morphism
        `y_ -> x_` being the identity on the unit by default: the two
        injection functors from the category and its opposite.

        Parameters:
            forward : The morphism to lift on the positive halves.
            backward : The morphism to lift on the negative halves.
        """
        if backward is None:
            backward = cls.category.id(cls.category.ob())
        return cls(cls.ob(forward.dom, backward.cod),
                   cls.ob(forward.cod, backward.dom), forward, backward)

    @classmethod
    def id(cls, dom: ob = None) -> Symmetric:  # ty: ignore[invalid-type-form]
        """
        The identity lens on `dom`, with empty residual.

        Parameters:
            dom : The domain of the identity, also its codomain.

        Example
        -------
        >>> from discopy.symmetric import Ty as T, Diagram
        >>> x, x_ = T("x"), T("x'")
        >>> X = Ty(x, x_)
        >>> assert Symmetric.id(X)\\
        ...     == Symmetric.lift(Diagram.id(x), Diagram.id(x_))
        """
        dom = cls.ob() if dom is None else dom
        return cls.lift(
            cls.category.id(dom.positive), cls.category.id(dom.negative))

    @unbiased
    def then(self, other: Symmetric) -> Symmetric:
        """
        Sequential composition tensors the residuals: the forward legs
        compose then swap the second residual past the first, the backward
        legs compose in reverse past the first residual, as
        :meth:`para.Symmetric.then <discopy.para.Symmetric.then>` does with its
        coparameters.

        Parameters:
            other : The lens to compose with.

        Example
        -------
        >>> from discopy.symmetric import Ty as T, Box, Diagram
        >>> x, x_, y, y_, z, z_ = map(T, ["x", "x'", "y", "y'", "z", "z'"])
        >>> m, n = map(T, "mn")
        >>> X, Y, Z = Ty(x, x_), Ty(y, y_), Ty(z, z_)
        >>> f = Symmetric(X, Y, Box("f", x, y @ m), Box("f'", m @ y_, x_), m)
        >>> g = Symmetric(Y, Z, Box("g", y, z @ n), Box("g'", n @ z_, y_), n)
        >>> assert (f >> g).residual == m @ n
        >>> assert (f >> g).forward\\
        ...     == f.forward >> g.forward @ m >> z @ Diagram.swap(n, m)
        >>> assert (f >> g).backward == m @ g.backward >> f.backward
        >>> (f >> g).comb().draw(doctest="docs/_static/lens/then.svg")

        .. image:: /_static/lens/then.svg
            :align: center
        """
        assert_isinstance(other, type(self))
        assert_iscomposable(self, other)
        identity, swap = self.category.id, self.category.swap
        forward = self.forward >> other.forward @ identity(self.residual)\
            >> identity(other.cod.positive)\
            @ swap(other.residual, self.residual)
        backward = identity(self.residual) @ other.backward >> self.backward
        return type(self)(self.dom, other.cod, forward, backward,
                          self.residual @ other.residual)

    @unbiased
    def tensor(self, other: Symmetric) -> Symmetric:
        """
        Parallel composition tensors the residuals: the forward legs swap
        the residual of `self` past the output of `other`, the backward legs
        swap the residual of `other` past the input of `self`.

        Parameters:
            other : The lens to compose in parallel.

        Example
        -------
        >>> from discopy.symmetric import Ty as T, Box, Diagram
        >>> x, x_, y, y_, z, z_, w, w_ = map(
        ...     T, ["x", "x'", "y", "y'", "z", "z'", "w", "w'"])
        >>> m, k = map(T, "mk")
        >>> X, Y, Z, W = Ty(x, x_), Ty(y, y_), Ty(z, z_), Ty(w, w_)
        >>> f = Symmetric(X, Y, Box("f", x, y @ m), Box("f'", m @ y_, x_), m)
        >>> h = Symmetric(Z, W, Box("h", z, w @ k), Box("h'", k @ w_, z_), k)
        >>> assert (f @ h).residual == m @ k
        >>> assert (f @ h).dom == X @ Z and (f @ h).cod == Y @ W
        >>> assert (f @ h).forward\\
        ...     == f.forward @ h.forward >> y @ Diagram.swap(m, w) @ k
        >>> assert (f @ h).backward\\
        ...     == m @ Diagram.swap(k, y_) @ w_ >> f.backward @ h.backward
        >>> (f @ h).comb().draw(doctest="docs/_static/lens/tensor.svg")

        .. image:: /_static/lens/tensor.svg
            :align: center
        """
        assert_isinstance(other, type(self))
        identity, swap = self.category.id, self.category.swap
        forward = self.forward @ other.forward >> identity(self.cod.positive)\
            @ swap(self.residual, other.cod.positive)\
            @ identity(other.residual)
        backward = identity(self.residual)\
            @ swap(other.residual, self.cod.negative)\
            @ identity(other.cod.negative) >> self.backward @ other.backward
        return type(self)(self.dom @ other.dom, self.cod @ other.cod,
                          forward, backward, self.residual @ other.residual)

    @classmethod
    def swap(
            cls, left: ob,  # ty: ignore[invalid-type-form]
            right: ob) -> Symmetric:  # ty: ignore[invalid-type-form]
        """
        The swap of two pairs is the swap of their positive halves forward
        and of their negative halves backward, with empty residual.

        Parameters:
            left : The pair on the left of the swap.
            right : The pair on the right of the swap.

        Example
        -------
        >>> from discopy.symmetric import Ty as T, Diagram
        >>> x, x_, y, y_ = map(T, ["x", "x'", "y", "y'"])
        >>> X, Y = Ty(x, x_), Ty(y, y_)
        >>> assert Symmetric.swap(X, Y).forward == Diagram.swap(x, y)
        >>> assert Symmetric.swap(X, Y).backward == Diagram.swap(y_, x_)
        """
        return cls.lift(cls.category.swap(left.positive, right.positive),
                        cls.category.swap(right.negative, left.negative))

    def comb(self):
        """
        The morphism `dom.positive @ cod.negative -> cod.positive @
        dom.negative` of the underlying category: the two legs side by side
        with the residual as the wire between them, no swap. It is
        dinatural in the residual, see :meth:`sliding`, so it is well-defined
        on lenses. It is not a functor: composing combs needs a trace,
        see :meth:`to_int`.

        >>> from discopy.symmetric import Ty as T, Box
        >>> x, x_, y, y_, m = map(T, ["x", "x'", "y", "y'", "m"])
        >>> f = Symmetric(Ty(x, x_), Ty(y, y_),
        ...           Box("f", x, y @ m), Box("f'", m @ y_, x_), m)
        >>> assert f.comb() == f.forward @ y_ >> y @ f.backward
        >>> f.comb().draw(doctest="docs/_static/lens/comb.svg")

        .. image:: /_static/lens/comb.svg
            :align: center
        """
        return self.forward @ self.cod.negative\
            >> self.cod.positive @ self.backward

    def to_int(self) -> interaction.Ribbon:
        """
        The integer diagram of a lens over a symmetric traced category,
        i.e. its :meth:`comb` in :func:`interaction.Int
        <discopy.interaction.Int>` of the category: the strict monoidal
        functor of :cite:t:`DiLavoreRoman19` from optics to the
        Int-construction, so that composition of lenses is the symmetric
        feedback of :mod:`~discopy.interaction` up to the axioms of traced
        categories, and the tensor is that of integer diagrams up to the
        swap of the negative halves.

        Raises
        ------
        TypeError
            When the category is not traced.

        Example
        -------
        >>> from discopy.feedback.symmetric import Ty as T, Box, Diagram
        >>> x, x_, y, y_, m = map(T, ["x", "x'", "y", "y'", "m"])
        >>> f = Symmetric[Diagram](Ty[T](x, x_), Ty[T](y, y_),
        ...           Box("f", x, y @ m), Box("f'", m @ y_, x_), m)
        >>> assert f.to_int().inside == f.comb()
        """
        ob = interaction.Ty[self.ob.natural]
        diagram = interaction.Int(self.category)
        return diagram(self.comb(), ob(*self.dom), ob(*self.cod))

    def to_markov(self) -> Markov:
        """
        The lens `(get, put)` over a Markov category: `get` discards the
        residual, `put` recomputes it from the input and discards the output.
        When copy is natural, i.e. over a cartesian category, this decides
        the quotient of lenses by sliding a morphism across the residual,
        which is then `dom.positive` up to sliding; over a Markov category,
        it forgets the correlation between output and residual.
        """
        markov_lens = Markov[self.category]
        markov_lens.assert_ismarkov()
        identity, discard = self.category.id, self.category.discard
        positive, negative, residual = *self.cod, self.residual
        get = self.forward >> identity(positive) @ discard(residual)
        put = self.forward @ identity(negative) >> discard(positive)\
            @ identity(residual @ negative) >> self.backward
        return markov_lens(self.dom, self.cod, get, put)


class Traced(Symmetric, TracedCategory):
    """
    Lenses over a traced category are traced leg by leg: the forward leg
    over the positive halves, with the residual swapped out of the way, the
    backward leg over the negative halves, so that :meth:`Symmetric.to_int`
    is a traced functor into :mod:`~discopy.interaction`.

    Example
    -------
    >>> from discopy.feedback.symmetric import Ty as T, Box, Diagram
    >>> x, x_, u, u_, m = map(T, ["x", "x'", "u", "u'", "m"])
    >>> X, U = Ty[T](x, x_), Ty[T](u, u_)
    >>> f = Traced(X @ U, X @ U, Box("f", x @ u, x @ u @ m),
    ...            Box("f'", m @ x_ @ u_, x_ @ u_), m)
    >>> assert f.trace().dom == X == f.trace().cod
    >>> assert f.trace().forward\\
    ...     == (f.forward >> x @ Diagram.swap(u, m)).trace()
    >>> assert f.trace().backward == f.backward.trace()
    """
    category = traced.Diagram
    trace_iteration_left = TracedCategory.trace_iteration_left.inapplicable(
        messages.PAIR_LENGTH)
    tightening_left = TracedCategory.tightening_left.inapplicable(
        messages.PAIR_LENGTH)
    looping_left = TracedCategory.looping_left\
        .inapplicable(messages.PAIR_LENGTH)

    trace_iteration_right = TracedCategory.trace_iteration_right.inapplicable(
        messages.PAIR_LENGTH)
    tightening_right = TracedCategory.tightening_right\
        .inapplicable(messages.PAIR_LENGTH)
    looping_right = TracedCategory.looping_right\
        .inapplicable(messages.PAIR_LENGTH)
    trace_left = TracedCategory.trace_left.inapplicable(
        messages.PAIR_LENGTH)
    trace_right = TracedCategory.trace_right.inapplicable(
        messages.PAIR_LENGTH)
    joining = TracedCategory.joining.inapplicable(
        messages.PAIR_LENGTH)
    tightening = TracedCategory.tightening.inapplicable(
        messages.PAIR_LENGTH)
    looping = TracedCategory.looping.inapplicable(
        messages.PAIR_LENGTH)
    strength = TracedCategory.strength.inapplicable(
        messages.PAIR_LENGTH)
    feedback_right = TracedCategory.feedback_right.inapplicable(
        messages.PAIR_LENGTH)
    def trace(self, n: int | tuple[int, int] = 1, left: bool = False
              ) -> Traced:
        """
        The trace of a lens over the last `n` atoms of each half of its
        domain and codomain, or one number per half, the residual never being
        traced.

        Parameters:
            n : The number of atoms to trace over on each half, or one number
                per half.
            left : Whether to trace the first atoms instead, i.e. the trace
                of the lens between swaps.
        """
        if left:
            (mem, x), (_, y) = (
                typ.split(n, left=True) for typ in (self.dom, self.cod))
            return (self.swap(x, mem) >> self >> self.swap(mem, y)).trace(n)
        (x, (u, u_)), (y, _) = self.dom.split(n), self.cod.split(n)
        if not u and not u_:
            return self
        forward = self.forward >> self.category.id(y.positive)\
            @ self.category.swap(u, self.residual)
        return type(self)(x, y, forward.trace(len(u)),
                          self.backward.trace(len(u_)), self.residual)

    split_memory = interaction.Ribbon.split_memory
    memory_size = interaction.Ribbon.memory_size


class Compact(Traced, CompactCategory):
    """
    Compact lenses lift a cup forward and a cap backward, and vice versa.

    >>> from discopy.compact import Ty as T
    >>> X = Compact.ob(T("x"), T("y", "z"))
    >>> assert Compact.snaking(X)
    >>> assert Compact.id(X).curry((1, 2)).cod == X @ X.r

    .. autosummary::

        Ty
    """
    category: ClassVar[type] = compact.Diagram

    class Ty(Ty):
        """
        Dualise both halves without exchanging them.

        >>> from discopy.compact import Ty as T
        >>> x, y = map(T, "xy")
        >>> assert Compact.Ty(x, y).r == Compact.Ty(x.r, y.r)
        """
        natural = compact.Ty
        l = r = property(lambda self: type(self)(
            self.positive.r, self.negative.r))

    ob = classproperty(lambda cls: cls.Ty[cls.category.ob])

    @classmethod
    def cups(cls, left, right):
        """ Evaluate the positive halves and coevaluate the negative ones. """
        return cls.lift(cls.category.cups(left.positive, right.positive),
                        cls.category.caps(left.negative, right.negative))

    @classmethod
    def caps(cls, left, right):
        """ Coevaluate the positive halves and evaluate the negative ones. """
        return cls.lift(cls.category.caps(left.positive, right.positive),
                        cls.category.cups(left.negative, right.negative))

    def curry(self, n=1, left=True):
        """ Bend `n` inputs per half, or a pair of possibly unequal counts. """
        base, exponent = self.dom.split(n) if left\
            else self.dom.split(n, left=True)[::-1]
        if left:
            return base @ self.caps(exponent, exponent.l) >> self @ exponent.l
        return self.caps(exponent.r, exponent) @ base >> exponent.r @ self

    def base_and_exponent(self, n, left):
        """ Read the exponent by dualising each half of the split pair. """
        base, dual = self.cod.split(n) if left\
            else self.cod.split(n, left=True)[::-1]
        return base, dual.r

    uncurry = interaction.Ribbon.uncurry
    rotate = interaction.Ribbon.rotate
    l, r = interaction.Ribbon.l, interaction.Ribbon.r

    @axiom
    def trace_duals[A: Obj[Ty], B: Obj[Ty], M: Obj[Ty]](
            cls, f: Hom[Self, Tensor[A, M], Tensor[B, M]], mem: Var[Ty, M]
    ) -> AbstractEquation:
        """ Close both halves of the memory, even of unequal lengths. """
        dom, cod, _ = f.split_memory(mem=mem)
        return cls.Equation(
            f.trace(f.memory_size(mem)),
            dom @ cls.caps(mem, mem.r) >> f @ mem.r
            >> cod @ cls.cups(mem, mem.r))


for name in ("currying_eta_left", "currying_eta_right", "currying_symmetry",
             "currying_naturality_left", "currying_naturality_right",
             "curry_left", "curry_right"):
    setattr(Compact, name, getattr(CompactCategory, name).inapplicable(
        messages.PAIR_LENGTH))


class Markov(Symmetric):
    """
    A lens from `dom` to `cod` over a Markov `category` given by a morphism
    `get : dom.positive -> cod.positive` and a morphism
    `put : dom.positive @ cod.negative -> dom.negative`, i.e. the symmetric
    lens with the input as residual, copied to be read by `get` and kept for
    `put`.

    Parameters:
        dom (Ty) : The domain of the lens.
        cod (Ty) : The codomain of the lens.
        get (category) : The morphism ``dom.positive -> cod.positive``.
        put (category) :
            The morphism ``dom.positive @ cod.negative -> dom.negative``.

    Example
    -------
    >>> from discopy.copydiscard import Ty as T, Box, Diagram
    >>> x, x_, y, y_ = map(T, ["x", "x'", "y", "y'"])
    >>> f = Markov(Ty(x, x_), Ty(y, y_),
    ...            Box("get", x, y), Box("put", x @ y_, x_))
    >>> assert f.residual == x and f.backward == f.put
    >>> assert f.forward == Diagram.copy(x) >> f.get @ x
    >>> f.comb().draw(doctest="docs/_static/lens/markov.svg")

    .. image:: /_static/lens/markov.svg
        :align: center

    Note
    ----
    The identity is a unit for composition up to the counit law on the left
    and the naturality of discard on the right, i.e. the axioms of Markov
    categories; composition is associative up to the naturality of copy for
    `get`, i.e. when `get` is deterministic, as every morphism of a
    cartesian category is. Unlike :class:`para.Markov <discopy.para.Markov>`,
    a Markov lens is not a Markov category but only a symmetric one: copying
    a pair would ask for a monoid on its negative half, which is how the
    reverse derivative of a fan-out sums the gradients, see
    :class:`Comarkov`. A neural network is
    a parametric lens, i.e. a :class:`para.Symmetric <discopy.para.Symmetric>`
    over `lens.Markov`.

    .. admonition:: Summary

        .. autosummary::

            lift
            then
            tensor
    """
    category = copydiscard.Diagram

    def __init__(self, dom: Ty, cod: Ty, get: category, put: category):
        self.assert_ismarkov()
        assert_isinstance(dom, self.ob)
        assert_isinstance(get, self.category)
        identity, copy = self.category.id, self.category.copy
        forward = copy(dom.positive) >> get @ identity(dom.positive)
        self.get = get
        super().__init__(dom, cod, forward, put, dom.positive)

    put = property(lambda self: self.backward)

    unitality = Symmetric.unitality.failing(messages.LENS_NATURALITY)
    twist_sliding = Symmetric.twist_sliding.failing(
        messages.LENS_NATURALITY)
    associativity = Symmetric.associativity.failing(messages.LENS_NATURALITY)
    tensor_whiskering = Symmetric.tensor_whiskering.failing(
        messages.LENS_NATURALITY)
    braid_sliding = Symmetric.braid_sliding.failing(
        messages.LENS_BRAID_NATURALITY)

    @classmethod
    def strategy(cls, *, dom=None, cod=None, **params):
        """
        Generate Markov lenses: a `get` and a `put` from the strategy of the
        underlying category, with the boundary they need.
        """
        from hypothesis import strategies as st

        @st.composite
        def lenses(draw):
            source = draw(cls.ob.strategy()) if dom is None else dom
            target = draw(cls.ob.strategy()) if cod is None else cod
            get = draw(cls.category.strategy(
                dom=source.positive, cod=target.positive, **params))
            put = draw(cls.category.strategy(
                dom=source.positive @ target.negative, cod=source.negative,
                **params))
            return cls(source, target, get, put)

        return lenses()

    def __repr__(self):
        factory, category = map(
            factory_name, (get_origin(type(self)), self.category))
        return f"{factory}[{category}]"\
            f"({self.dom!r}, {self.cod!r}, {self.get!r}, {self.put!r})"

    @classmethod
    def assert_ismarkov(cls):
        """ Assert that :attr:`category` has copy and discard. """
        if not issubclass(cls.category, MarkovCategory):
            raise AxiomError(messages.NOT_MARKOV.format(
                factory_name(cls.category)))

    @classmethod
    def lift(
            cls, get: category,
            backward: category = None,  # ty: ignore[invalid-parameter-default]
    ) -> Markov:
        """
        A morphism `x -> y` of the underlying category as a lens from
        `(x, x_)` to `(y, y_)`, with `put` discarding the input and applying
        the `backward` morphism `y_ -> x_`, the identity on the unit by
        default.

        Parameters:
            get : The morphism to lift on the positive halves.
            backward : The morphism to lift on the negative halves.
        """
        cls.assert_ismarkov()
        if backward is None:
            backward = cls.category.id(cls.category.ob())
        return cls(cls.ob(get.dom, backward.cod),
                   cls.ob(get.cod, backward.dom),
                   get, cls.category.discard(get.dom) @ backward)

    @unbiased
    def then(self, other: Markov) -> Markov:
        """
        Sequential composition is the chain rule: `put` copies the input,
        reads it with `self.get`, writes with `other.put` then `self.put`,
        so that the residual stays the input rather than accumulating as in
        :meth:`Symmetric.then`. This is why lenses over
        :class:`Function <discopy.python.multiplicative.Function>` are the
        semantics of reverse-mode differentiation :cite:p:`CruttwellEtAl22`:
        the reverse derivative of a function `f` is the lens with `get` its
        value and `put` its Jacobian transposed, applied to the incoming
        gradient.

        Parameters:
            other : The lens to compose with.

        Example
        -------
        >>> from discopy import python
        >>> from discopy.python import Function
        >>> R = Ty[python.Ty]((float, ), (float, ))
        >>> square = Markov[Function](R, R,
        ...     Function(lambda x: x * x, (float, ), (float, )),
        ...     Function(lambda x, dy: 2 * x * dy, (float, float), (float, )))
        >>> (square >> square).get(3.)
        81.0
        >>> (square >> square).put(3., 1.)
        108.0
        """
        assert_isinstance(other, type(self))
        assert_iscomposable(self, other)
        identity, copy = self.category.id, self.category.copy
        positive, negative = self.dom.positive, other.cod.negative
        get = self.get >> other.get
        put = copy(positive) @ identity(negative)\
            >> identity(positive) @ self.get @ identity(negative)\
            >> identity(positive) @ other.put >> self.put
        return type(self)(self.dom, other.cod, get, put)

    @unbiased
    def tensor(self, other: Markov) -> Markov:
        """
        Parallel composition swaps the input of `other` past the output of
        `self` before applying both `put`, so that the residual stays the
        input.

        Parameters:
            other : The lens to compose in parallel.
        """
        assert_isinstance(other, type(self))
        identity, swap = self.category.id, self.category.swap
        get = self.get @ other.get
        put = identity(self.dom.positive)\
            @ swap(other.dom.positive, self.cod.negative)\
            @ identity(other.cod.negative) >> self.put @ other.put
        return type(self)(self.dom @ other.dom, self.cod @ other.cod, get, put)


class Comarkov(Markov, MarkovCategory):
    """
    Lenses `(get, put)` over a `category` that is both Markov and comarkov
    form a Markov category: the copy of a pair `(x, x_)` copies `x` with
    `get`, while `put` discards the input and merges the copies of `x_`.
    Its discard, the case of no copy, discards `x` and puts the noise on
    `x_`, the unit of the merge.

    Read as reverse derivatives :cite:p:`CruttwellEtAl22`, the merge is the
    sum: the gradient of an activation sent to several layers is the sum of
    theirs, that of one sent to none is zero.

    Example
    -------
    >>> from discopy.hypergraph import Ty as T, Diagram
    >>> x, x_ = T("x"), T("x'")
    >>> X = Ty[T](x, x_)
    >>> copy = Comarkov.copy(X)
    >>> assert copy.dom == X and copy.cod == X @ X
    >>> assert copy.get == Diagram.copy(x)
    >>> assert copy.put == Diagram.discard(x) @ Diagram.merge(x_)
    >>> assert Comarkov.discard(X).put\\
    ...     == Diagram.discard(x) @ Diagram.noise(x_)
    >>> copy.comb().draw(doctest="docs/_static/lens/copy.svg")

    .. image:: /_static/lens/copy.svg
        :align: center

    Note
    ----
    The default category is the free hypergraph category, the first of the
    hierarchy with both a copy and a merge: its spiders fuse, which is more
    than the laws of a Markov category ask for.
    """
    category = hypergraph.Diagram

    @classmethod
    def assert_iscomarkov(cls):
        """ Assert that :attr:`category` has merge and noise. """
        cls.assert_ismarkov()
        if not issubclass(cls.category, ComarkovCategory):
            raise AxiomError(messages.NOT_COMARKOV.format(
                factory_name(cls.category)))

    @classmethod
    def copy(cls, x: Ty, n: int = 2) -> Markov:
        """
        The copy of a pair `n` times: `get` copies its positive half, `put`
        discards the input and merges the `n` copies of its negative half.

        Parameters:
            x : The pair to copy.
            n : The number of copies.
        """
        cls.assert_iscomarkov()
        return cls.lift(
            cls.category.copy(x.positive, n),
            cls.category.merge(
                x.negative, n))  # ty: ignore[invalid-argument-type]


class Prism(Symmetric):
    """
    A prism from `dom` to `cod` over a comarkov `category` is a morphism
    `match : dom.positive -> dom.negative @ cod.positive` and a morphism
    `build : cod.negative -> dom.negative`, i.e. the symmetric lens with
    `dom.negative` as residual, the output of `match` when it fails, merged
    with that of `build`, see :cite:t:`ClarkeEtAl20` and
    `nLab <https://ncatlab.org/nlab/show/prism>`_.

    It is the dual of :class:`Markov`: a prism over `category` is a Markov
    lens over its opposite :class:`op.Markov <discopy.op.Markov>` between
    the pairs with their halves swapped, with `build` as its `get` and
    `match` as its `put`, which is how prisms compose, see :meth:`to_lens`.

    Parameters:
        dom (Ty) : The domain of the prism.
        cod (Ty) : The codomain of the prism.
        match (category) :
            The morphism ``dom.positive -> dom.negative @ cod.positive``.
        build (category) : The morphism ``cod.negative -> dom.negative``.

    Example
    -------
    Prisms over :class:`additive.Function <discopy.python.additive.Function>`
    are the constructors of sum types: `match` reads a case, `build` writes
    it. The prism on the first case of `int + str`:

    >>> from discopy.python import additive
    >>> S, A = Ty[additive.Ty]((int, str), (int, str)), Ty[additive.Ty](
    ...     (int, ), (int, ))
    >>> left = Prism[additive.Function](S, A,
    ...     additive.Function(lambda obj, tag: (obj, 2 if tag == 0 else 1),
    ...                       (int, str), (int, str, int)),
    ...     additive.Function(lambda obj: (obj, 0), (int, ), (int, str)))
    >>> left.match(1, 0)
    (1, 2)
    >>> left.match("b", 1)
    ('b', 1)
    >>> left.build(2)
    (2, 0)

    It is well-behaved, i.e. it satisfies the two prism laws: matching what
    it builds succeeds, and building what it matches gives it back.

    >>> assert left.match(*left.build(2)) == (2, 2)
    >>> assert left.build(left.match(1, 0)[0]) == (1, 0)

    Its forward leg is `match` with the residual on the right, its backward
    leg `build` merged with the residual:

    >>> assert left.forward(1, 0) == (1, 0)
    >>> assert left.forward("b", 1) == ("b", 2)
    >>> assert left.backward("b", 1) == ("b", 1)
    >>> assert left.backward(2, 2) == (2, 0)

    Over the free comarkov category:

    >>> from discopy.comarkov import Ty as T, Box, Diagram
    >>> x, x_, y, y_ = map(T, ["x", "x'", "y", "y'"])
    >>> f = Prism(Ty(x, x_), Ty(y, y_),
    ...           Box("match", x, x_ @ y), Box("build", y_, x_))
    >>> assert f.residual == x_
    >>> assert f.backward == x_ @ f.build >> Diagram.merge(x_)
    >>> f.comb().draw(doctest="docs/_static/lens/prism.svg")

    .. image:: /_static/lens/prism.svg
        :align: center

    Note
    ----
    As for :class:`Markov`, the identity is a unit and composition is
    associative only up to the naturality of merge and noise, i.e. when
    `build` is deterministic, as every morphism of a cocartesian category
    is.

    .. admonition:: Summary

        .. autosummary::

            to_lens
            from_lens
            lift
            then
            tensor
    """
    category = comarkov.Diagram

    def __init__(self, dom: Ty, cod: Ty, match: category, build: category):
        self.assert_iscomarkov()
        assert_isinstance(dom, self.ob)
        assert_isinstance(cod, self.ob)
        assert_isinstance(match, self.category)
        assert_isinstance(build, self.category)
        identity, merge = self.category.id, self.category.merge
        negative = dom.negative
        forward = match >> self.category.swap(negative, cod.positive)
        backward = identity(negative) @ build >> merge(negative)
        self.match, self.build = match, build
        super().__init__(dom, cod, forward, backward, negative)

    unitality = Symmetric.unitality.failing(messages.PRISM_NATURALITY)
    twist_sliding = Symmetric.twist_sliding.failing(
        messages.PRISM_NATURALITY)
    associativity = Symmetric.associativity.failing(
        messages.PRISM_NATURALITY)
    tensor_whiskering = Symmetric.tensor_whiskering.failing(
        messages.PRISM_NATURALITY)
    braid_sliding = Symmetric.braid_sliding.failing(
        messages.PRISM_BRAID_NATURALITY)

    @classmethod
    def assert_iscomarkov(cls):
        """ Assert that :attr:`category` has merge and noise. """
        if not issubclass(cls.category, ComarkovCategory):
            raise AxiomError(messages.NOT_COMARKOV.format(
                factory_name(cls.category)))

    @classmethod
    def lenses(cls) -> type:
        """ The Markov lenses over the opposite of :attr:`category`. """
        cls.assert_iscomarkov()
        return Markov[op.Markov[cls.category]]

    def to_lens(self) -> Markov:
        """
        The Markov lens over the opposite of the category, from `-dom` to
        `-cod`, with `build` as its `get` and `match` as its `put`.

        >>> from discopy.comarkov import Ty as T, Box
        >>> x, x_, y, y_ = map(T, ["x", "x'", "y", "y'"])
        >>> f = Prism(Ty(x, x_), Ty(y, y_),
        ...           Box("match", x, x_ @ y), Box("build", y_, x_))
        >>> assert f.to_lens().dom == Ty(x_, x)
        >>> assert f.to_lens().get.inside == f.build
        >>> assert f.to_lens().put.inside == f.match
        >>> assert Prism.from_lens(f.to_lens()) == f
        """
        arrow = op.Markov[self.category]
        return self.lenses()(
            -self.dom, -self.cod, arrow(self.build), arrow(self.match))

    @classmethod
    def from_lens(cls, lens: Markov) -> Prism:
        """
        The prism of a Markov lens over the opposite of the category, the
        inverse of :meth:`to_lens`.

        Parameters:
            lens : The Markov lens to read backwards.
        """
        match, build = lens.put.inside, lens.get.inside
        return cls(-lens.dom, -lens.cod,
                   match, build)  # ty: ignore[invalid-argument-type]

    @classmethod
    def strategy(cls, *, dom=None, cod=None, **params):
        """
        Generate prisms: Markov lenses over the opposite of the category,
        read backwards.
        """
        return cls.lenses().strategy(
            dom=None if dom is None else -dom,
            cod=None if cod is None else -cod, **params).map(cls.from_lens)

    def __repr__(self):
        factory, category = map(
            factory_name, (get_origin(type(self)), self.category))
        return f"{factory}[{category}]"\
            f"({self.dom!r}, {self.cod!r}, {self.match!r}, {self.build!r})"

    @classmethod
    def lift(
            cls, forward: category,
            backward: category = None,  # ty: ignore[invalid-parameter-default]
    ) -> Prism:
        """
        A morphism `x -> y` of the underlying category as a prism from
        `(x, x_)` to `(y, y_)` whose `match` never fails, i.e. puts the
        noise on `x_`, with the `backward` morphism `y_ -> x_` as `build`,
        the identity on the unit by default: the dual of
        :meth:`Markov.lift`.

        Parameters:
            forward : The morphism to lift on the positive halves.
            backward : The morphism to lift on the negative halves.
        """
        if backward is None:
            backward = cls.category.id(cls.category.ob())
        arrow = op.Markov[cls.category]
        return cls.from_lens(
            cls.lenses().lift(arrow(backward), arrow(forward)))

    @unbiased
    def then(self, other: Prism) -> Prism:
        """
        Sequential composition, i.e. :meth:`Markov.then` over the opposite
        category: `match` matches with `self` then `other`, builds what
        `other` fails on with `self.build` and merges it with what `self`
        fails on, `build` builds with `other` then `self`.

        Parameters:
            other : The prism to compose with.

        Example
        -------
        >>> from discopy.comarkov import Ty as T, Box, Diagram
        >>> x, x_, y, y_, z, z_ = map(T, ["x", "x'", "y", "y'", "z", "z'"])
        >>> f = Prism(Ty(x, x_), Ty(y, y_),
        ...           Box("f", x, x_ @ y), Box("f'", y_, x_))
        >>> g = Prism(Ty(y, y_), Ty(z, z_),
        ...           Box("g", y, y_ @ z), Box("g'", z_, y_))
        >>> assert (f >> g).build == g.build >> f.build
        >>> assert (f >> g).match == f.match >> x_ @ g.match\\
        ...     >> x_ @ f.build @ z >> Diagram.merge(x_) @ z
        """
        assert_isinstance(other, type(self))
        assert_iscomposable(self, other)
        return self.from_lens(self.to_lens() >> other.to_lens())

    @unbiased
    def tensor(self, other: Prism) -> Prism:
        """
        Parallel composition, i.e. :meth:`Markov.tensor` over the opposite
        category: `match` swaps the output of `self` past the failure of
        `other`.

        Parameters:
            other : The prism to compose in parallel.
        """
        assert_isinstance(other, type(self))
        return self.from_lens(self.to_lens() @ other.to_lens())
