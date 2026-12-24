# -*- coding: utf-8 -*-

"""
The category of parametric maps over a symmetric underlying `category`.

A parametric map from `x` to `y` with parameter space `p` is a morphism
`x @ p -> y` in the underlying category. Composition tensors the parameters
and tensor routes them to the right with a swap. Parametric maps first
appeared in the study of supervised learning :cite:p:`FongEtAl19`.

Summary
-------

.. autosummary::
    :template: class.rst
    :nosignatures:
    :toctree:

    Symmetric
    Traced
    Markov
    Comarkov
    Closed
    Feedback
    Compact
    Hypergraph
    Functor

.. admonition:: Functions

    .. autosummary::
        :template: function.rst
        :nosignatures:
        :toctree:

        Para
        levels
        origin

Example
-------

Parametric maps compose like layers of a neural network, e.g. over
:class:`Function <discopy.python.Function>` with weight and bias parameters:

>>> from discopy.python import Function, Ty as PyTy
>>> layer = Symmetric[Function](PyTy(float), PyTy(float),
...     Function(lambda x, w, b: w * x + b, PyTy(float) ** 3, PyTy(float)),
...     param=PyTy(float, float))
>>> network = layer >> layer
>>> assert network.param == PyTy(float) ** 4
>>> network.inside(2., 3., 1., .5, 0.)
3.5
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Self, overload

from discopy import (
    cat, symmetric, copydiscard, comarkov, closed, compact, hypergraph,
    messages)
from discopy.feedback import copydiscard as feedback_markov
from discopy.feedback import symmetric as traced
from discopy.testable import (
    Equation, Equation as AbstractEquation, TestableGeneric, quotient)
from discopy.abc import (
    ClosedSymmetricCategory, ClosedMarkovCategory, ComarkovCategory,
    CompactCategory,
    FeedbackCategory, SymmetricFeedbackCategory,
    HypergraphCategory, MarkovCategory, SymmetricCategory, TracedCategory)
from discopy.utils import (
    assert_iscomposable, assert_isinstance, classproperty, factory_name,
    from_tree, get_origin, resolve_factory, unbiased)


@dataclass(unsafe_hash=True)
class Symmetric[category](
        SymmetricCategory[symmetric.Ty, "Symmetric"], TestableGeneric):
    """
    A parametric map from `dom` to `cod` with parameter space `param` is a
    morphism `inside : dom @ param -> cod` in an underlying `category`,
    optionally with a coparameter space `copar` on the codomain, i.e.
    `inside : dom @ param -> cod @ copar`.

    Parameters:
        dom (category.ob) : The domain of the parametric map.
        cod (category.ob) : The codomain of the parametric map.
        inside (category) : The morphism ``dom @ param -> cod @ copar``.
        param (category.ob) : The parameter space, empty by default.
        copar (category.ob) : The coparameter space, empty by default.

    .. admonition:: Summary

        .. autosummary::

            lift
            id
            then
            tensor
            swap
            reparam
            recopar

    .. rubric:: Composition and tensor

    Composition tensors the parameter spaces:

    >>> from discopy.symmetric import Ty, Box, Diagram
    >>> x, y, z, w, p, q = map(Ty, "xyzwpq")
    >>> f = Symmetric(x, y, Box("f", x @ p, y), p)
    >>> g = Symmetric(y, z, Box("g", y @ q, z), q)
    >>> assert (f >> g).param == p @ q
    >>> assert (f >> g).inside == f.inside @ q >> g.inside
    >>> (f >> g).inside.draw(doctest="docs/_static/para/then.svg")

    .. image:: /_static/para/then.svg
        :align: center

    So does the tensor, with a swap routing the parameters to the right:

    >>> h = Symmetric(z, w, Box("h", z @ q, w), q)
    >>> assert (f @ h).param == p @ q
    >>> assert (f @ h).inside\\
    ...     == x @ Diagram.swap(z, p) @ q >> f.inside @ h.inside
    >>> (f @ h).inside.draw(doctest="docs/_static/para/tensor.svg")

    .. image:: /_static/para/tensor.svg
        :align: center

    .. rubric:: Reparametrisation

    Reparametrisation precomposes the parameters, contravariantly:

    >>> p_, p__ = Ty("p'"), Ty("p''")
    >>> r, s = Box("r", p_, p), Box("s", p__, p_)
    >>> assert f.reparam(r).param == p_
    >>> assert f.reparam(s >> r) == f.reparam(r).reparam(s)

    The identity and swap of :class:`Symmetric` are those of the underlying
    category, with the empty parameter space:

    >>> assert Symmetric.id(x) == Symmetric.lift(Diagram.id(x))
    >>> assert Symmetric.swap(x, y) == Symmetric.lift(Diagram.swap(x, y))
    >>> from discopy.feedback import symmetric
    >>> a, b, c, r = map(symmetric.Ty, "abcr")
    >>> t = Traced(a @ b, c @ b, symmetric.Box("t", a @ b @ r, c @ b), r)
    >>> assert t.trace().dom == a and t.trace().param == r

    .. rubric:: Extra structure

    The construction preserves each level of the hierarchy below symmetric:
    :class:`Traced`, :class:`Markov`, :class:`Comarkov`, :class:`Closed`,
    :class:`Feedback`, :class:`Compact` and :class:`Hypergraph` lift the extra
    structure of their underlying category with the empty parameter space, e.g.

    >>> from discopy import hypergraph
    >>> X = hypergraph.Ty("x")
    >>> assert Hypergraph.spiders(1, 2, X)\\
    ...     == Hypergraph.lift(hypergraph.Diagram.spiders(1, 2, X))

    while the operations on morphisms swap the parameters out of the way,
    the same as :meth:`Traced.trace`:

    >>> from discopy import closed
    >>> a, b, c, P = map(closed.copydiscard.Ty, "abcP")
    >>> k = Closed(a @ b, c, closed.copydiscard.Box("k", a @ b @ P, c), P)
    >>> assert k.curry(left=True).cod == c << b
    >>> assert k.curry(left=False).cod == a >> c

    .. rubric:: Coparameters

    A map may also carry a coparameter space `copar` on the codomain, i.e.
    `inside : dom @ param -> cod @ copar`, empty by default — the type of one
    time step of a stateful morphism sequence :cite:p:`DiLavoreEtAl22`, i.e. of
    a :class:`Stream <discopy.stream.Stream>` with the delay forgotten.
    Composition and tensor accumulate the hidden objects on both sides:

    >>> m, n = Ty("m"), Ty("n")
    >>> t = Symmetric(x, y, Box("t", x @ p, y @ m), p, m)
    >>> u = Symmetric(y, z, Box("u", y @ q, z @ n), q, n)
    >>> assert (t >> u).param == p @ q and (t >> u).copar == m @ n
    >>> (t >> u).inside.draw(doctest="docs/_static/para/stateful-then.svg")

    .. image:: /_static/para/stateful-then.svg
        :align: center

    Coparametric maps, studied in categorical cybernetics
    :cite:p:`CapucciEtAl21`, are the case of an empty `param`, composed by
    accumulating the coparameters in forward order:

    >>> f_ = Symmetric(x, y, Box("f'", x, y @ m), copar=m)
    >>> g_ = Symmetric(y, z, Box("g'", y, z @ n), copar=n)
    >>> assert (f_ >> g_).copar == m @ n
    >>> (f_ >> g_).inside.draw(doctest="docs/_static/para/copara-then.svg")

    .. image:: /_static/para/copara-then.svg
        :align: center

    Recoparametrisation post-composes the coparameters, covariantly where
    :meth:`Symmetric.reparam` is contravariant:

    >>> assert t.recopar(Box("c", m, n)).copar == n

    and the diagonal `param == copar` is closed under composition: it is the
    free category with feedback of :cite:t:`KatisEtAl02`.

    >>> s = Ty("s")
    >>> v = Symmetric(x, y, Box("v", x @ s, y @ s), s, s)
    >>> w = Symmetric(y, z, Box("w", y @ s, z @ s), s, s)
    >>> assert (v >> w).param == (v >> w).copar == s @ s

    This is not the state monad: para(copara(C)) is *not* the same as
    State(C, S): in the first case the composition of two maps tensors their
    co/parameters while in the second it chains them through. Each map above
    brings its own hidden space and `v >> w` carries `s @ s`, where the state
    category of maps `x @ s -> y @ s` in the underlying category chains one
    fixed `s` through, `w` reading the state `v` wrote:

    >>> state = v.inside >> w.inside
    >>> assert state.dom == x @ s and state.cod == z @ s

    Iterating a map on its own memory is the feedback operator of
    :mod:`~discopy.feedback`, which :mod:`~discopy.stream` unrolls by chaining
    the memory from one time step to the next.
    """
    @classmethod
    def checked_params(cls) -> tuple:
        """ The default underlying category, for the class itself. """
        return (cls.category, )

    @classmethod
    def levels(cls, category) -> tuple[type, ...]:
        """
        The other constructions whose level `category` has, when the class
        is the one :func:`Para` subscripts with it, so that ``Para(C)``
        declares exactly the levels of ``C``, see :func:`levels`.

        >>> from discopy.feedback import biproduct
        >>> assert issubclass(Feedback[biproduct.Diagram], Traced)
        >>> assert not issubclass(Traced[biproduct.Diagram], Feedback)
        """
        found = levels(category)
        return tuple(level for level in found if level is not cls)\
            if found and cls is origin(category) else ()

    category = symmetric.Diagram
    ob = classproperty(lambda cls: cls.category.ob)

    dom: ob  # ty: ignore[invalid-type-form]
    cod: ob  # ty: ignore[invalid-type-form]
    inside: category
    param: ob = None  # ty: ignore[invalid-type-form]
    copar: ob = None  # ty: ignore[invalid-type-form]

    interchanging = SymmetricCategory.interchanging.failing(
        messages.PARA_REPARAM)
    scalar_sliding = SymmetricCategory.scalar_sliding.failing(
        messages.PARA_REPARAM)
    braid_sliding = SymmetricCategory.braid_sliding.failing(
        messages.PARA_REPARAM)

    @classmethod
    def Equation(cls, *terms: Symmetric, **params) -> AbstractEquation:
        """
        The equation of a law, compared by the boundary and the hidden spaces
        of its terms and their inside up to the equation of the underlying
        category, e.g. its hypergraph, the parameters and coparameters being
        plain wires of it.

        Example
        -------
        >>> from discopy.symmetric import Ty, Box
        >>> x, p = Ty("x"), Ty("p")
        >>> f = Symmetric(x, x, Box("f", x @ p, x), p)
        >>> assert Symmetric.Equation(f, f >> Symmetric.id(x))
        """
        return Equation(*terms, **params, up_to=lambda para: (
            para.dom, para.cod, para.param, para.copar,
            quotient(cls.category, para.inside)))

    @classmethod
    def strategy(cls, *, dom=None, cod=None, **params):
        """
        Generate parametric maps: a parameter and a coparameter space, then
        an inside from the strategy of the underlying category, with the
        boundary it needs, the parameters passed to it.
        """
        from hypothesis import strategies as st

        @st.composite
        def maps(draw):
            source = draw(cls.ob.strategy()) if dom is None else dom
            target = draw(cls.ob.strategy()) if cod is None else cod
            param, copar = (draw(cls.ob.strategy()) for _ in range(2))
            inside = draw(cls.category.strategy(
                dom=source @ param, cod=target @ copar, **params))
            return cls(source, target, inside, param, copar)

        return maps()

    def __post_init__(self):
        if self.param is None:
            self.param = self.ob()
        if self.copar is None:
            self.copar = self.ob()
        for obj in (self.dom, self.cod, self.param, self.copar):
            assert_isinstance(obj, self.ob)
        assert_isinstance(self.inside, self.category)
        assert_iscomposable(
            self.category.id(self.dom @ self.param), self.inside)
        assert_iscomposable(
            self.inside, self.category.id(self.cod @ self.copar))

    def to_tree(self) -> dict:
        """
        Serialise a parametric map, with the name of its category.

        >>> from discopy.utils import dumps, loads
        >>> from discopy.symmetric import Ty, Box
        >>> x, y, p = map(Ty, "xyp")
        >>> f = Symmetric(x, y, Box("f", x @ p, y), p)
        >>> assert loads(dumps(f)) == f
        """
        return {
            "factory": factory_name(get_origin(type(self))),
            "category": factory_name(self.category),
            "dom": self.dom.to_tree(),
            "cod": self.cod.to_tree(),
            "inside": self.inside.to_tree(),
            "param": self.param.to_tree(),
            "copar": self.copar.to_tree()}

    @classmethod
    def from_tree(cls, tree: dict) -> Symmetric:
        """ Decode a serialised parametric map, see :meth:`to_tree`. """
        factory = cls[resolve_factory(tree["category"])]
        return factory(*map(from_tree, (
            tree[key] for key in ("dom", "cod", "inside", "param", "copar"))))

    @classmethod
    def lift(cls, inside) -> Self:
        """
        A morphism of the underlying category as a parametric map with the
        empty parameter space, i.e. the injection functor from a category
        into its category of parametric maps.

        Parameters:
            inside : The morphism to lift.
        """
        return cls(inside.dom, inside.cod, inside)

    @classmethod
    def id(cls, dom=None) -> Symmetric:
        """
        The identity parametric map on `dom`, with empty parameter space.

        Parameters:
            dom : The domain of the identity, also its codomain.
        """
        return cls.lift(cls.category.id(cls.ob() if dom is None else dom))

    @unbiased
    def then(self, other: Symmetric) -> Symmetric:
        """
        Sequential composition tensors the hidden spaces on both sides,
        i.e. `(p, f) >> (q, g) == (p @ q, f @ q >> g)` for empty
        coparameters and the routing of :meth:`Stream.then
        <discopy.stream.Stream.then>` in general.

        Parameters:
            other : The parametric map to compose with.
        """
        assert_isinstance(other, type(self))
        assert_iscomposable(self, other)
        inside = self.inside @ other.param\
            >> self.cod @ self.category.swap(self.copar, other.param)\
            >> other.inside @ self.copar\
            >> other.cod @ self.category.swap(other.copar, self.copar)
        return type(self)(self.dom, other.cod, inside,
                          self.param @ other.param,
                          self.copar @ other.copar)

    @unbiased
    def tensor(self, other: Symmetric) -> Symmetric:
        """
        Parallel composition tensors the hidden spaces on both sides, with
        swaps routing the parameters to the right of the domains and the
        coparameters to the right of the codomains.

        Parameters:
            other : The parametric map to tensor with.
        """
        assert_isinstance(other, type(self))
        inside = self.dom @ self.category.swap(other.dom, self.param)\
            @ other.param >> self.inside @ other.inside >> self.cod\
            @ self.category.swap(self.copar, other.cod) @ other.copar
        return type(self)(self.dom @ other.dom, self.cod @ other.cod,
                          inside, self.param @ other.param,
                          self.copar @ other.copar)

    @classmethod
    def swap(cls, left, right) -> Symmetric:
        """
        The swap of the underlying category, with empty parameter space.

        Parameters:
            left : The object on the left of the swap.
            right : The object on the right of the swap.
        """
        return cls.lift(cls.category.swap(left, right))

    @classmethod
    def permutation(cls, xs, doms) -> Symmetric:
        """
        The permutation of the underlying category, with empty parameter
        space, e.g. a native permutation box of a free symmetric category.

        Parameters:
            xs : The image of each position.
            doms : The objects to permute.

        Example
        -------
        >>> from discopy.symmetric import Ty, Diagram, Permutation
        >>> x, y = Ty("x"), Ty("y")
        >>> perm = Symmetric[Diagram].permutation([1, 0], (x, y))
        >>> assert isinstance(perm.inside, Permutation)
        """
        return cls.lift(cls.category.permutation(xs, doms))

    def reparam(self, other: category) -> Symmetric:
        """
        Precompose the parameter space with `other : q -> param`, i.e. the
        2-cells of :class:`Symmetric`, kept as a method of the 1-cells the same
        way as :meth:`interchange <discopy.monoidal.Diagram.interchange>`.

        Parameters:
            other : The reparametrisation, a morphism into ``param``.

        Example
        -------
        >>> from discopy.symmetric import Ty, Box
        >>> x, y, p, q = map(Ty, "xypq")
        >>> f = Symmetric(x, y, Box("f", x @ p, y), p)
        >>> r = Box("r", q, p)
        >>> f.reparam(r).inside.draw(doctest="docs/_static/para/reparam.svg")

        .. image:: /_static/para/reparam.svg
            :align: center
        """
        assert_iscomposable(self.dom @ other, self.inside)
        return type(self)(self.dom, self.cod,
                          self.dom @ other >> self.inside,
                          other.dom, self.copar)

    def recopar(self, other: category) -> Symmetric:
        """
        Post-compose the coparameter space with `other : copar -> q`,
        covariantly where :meth:`reparam` is contravariant.

        Parameters:
            other : The recoparametrisation, a morphism out of ``copar``.
        """
        assert_iscomposable(self.inside, self.cod @ other)
        return type(self)(self.dom, self.cod,
                          self.inside >> self.cod @ other,
                          self.param, other.cod)


class Traced(Symmetric, TracedCategory):
    """
    Parametric maps over a traced symmetric underlying `category` form a
    traced category, with the parameters swapped out of the way.
    """
    category = traced.Diagram
    looping_left = TracedCategory.looping_left.failing(
        messages.PARA_REPARAM)
    looping_right = TracedCategory.looping_right.failing(
        messages.PARA_REPARAM)
    looping = TracedCategory.looping.failing(
        messages.PARA_REPARAM)

    def trace(self, n: int = 1, left: bool = False) -> Traced:
        """
        The trace of a parametric map is the trace of the underlying
        morphism, with the parameters swapped out of the way.

        Parameters:
            n : The number of objects to trace over.
            left : Whether to trace the wires on the left or right.
        """
        if n == 0:
            return self
        if left:
            return type(self)(self.dom[n:], self.cod[n:],
                              self.inside.trace(n, left=True),
                              self.param, self.copar)
        inside = self.dom[:-n] @ self.category.swap(
            self.param, self.dom[-n:]) >> self.inside >> self.cod[:-n]\
            @ self.category.swap(self.cod[-n:], self.copar)
        return type(self)(self.dom[:-n], self.cod[:-n],
                          inside.trace(n), self.param, self.copar)


class Markov(Symmetric, MarkovCategory):
    """
    Parametric maps over a Markov underlying `category` form a Markov
    category, with the copy of the underlying category as :meth:`copy`.
    """
    category = copydiscard.Diagram

    @classmethod
    def copy(cls, x: Symmetric.ob, n: int = 2) -> Markov:
        """
        The copy of the underlying category, with empty parameter space.

        Parameters:
            x : The object to copy.
            n : The number of copies.
        """
        return cls.lift(cls.category.copy(x, n))


class Comarkov(Symmetric, ComarkovCategory):
    """
    Parametric maps over a comarkov underlying `category` form a comarkov
    category, with the merge of the underlying category as :meth:`merge`.
    """
    category = comarkov.Diagram

    @classmethod
    def merge(cls, x: Symmetric.ob, n: int = 2) -> Comarkov:
        """
        The merge of the underlying category, with empty parameter space.

        Parameters:
            x : The object to merge.
            n : The number of copies.
        """
        return cls.lift(cls.category.merge(x, n))


class Closed(Markov, ClosedMarkovCategory):
    """
    Parametric maps over a closed underlying `category` form a closed
    category, currying with the parameters swapped out of the way.
    """
    braid_unitarity = ClosedMarkovCategory.braid_unitarity.inapplicable(
        messages.NO_DESIGNATED_DAGGER)
    curry_left = ClosedSymmetricCategory\
        .curry_left.failing(messages.PARA_CURRY)
    curry_right = ClosedSymmetricCategory\
        .curry_right.failing(messages.PARA_CURRY)
    currying_left = ClosedSymmetricCategory\
        .currying_left.failing(messages.FREE_CURRY)
    currying_right = ClosedSymmetricCategory\
        .currying_right.failing(messages.FREE_CURRY)
    currying_eta_left = ClosedSymmetricCategory\
        .currying_eta_left.failing(messages.FREE_CURRY)
    currying_eta_right = ClosedSymmetricCategory\
        .currying_eta_right.failing(messages.FREE_CURRY)
    currying_naturality_left = ClosedSymmetricCategory\
        .currying_naturality_left.failing(messages.FREE_CURRY)
    currying_naturality_right = ClosedSymmetricCategory\
        .currying_naturality_right.failing(messages.FREE_CURRY)
    currying_symmetry = ClosedSymmetricCategory.currying_symmetry.failing(
        messages.FREE_CURRY)
    category = closed.copydiscard.Diagram

    @classmethod
    def ev(cls, base: Symmetric.ob, exponent: Symmetric.ob, left: bool = True
           ) -> Closed:
        """
        The evaluation of the underlying category, with empty parameters.

        Parameters:
            base : The base of the exponential type.
            exponent : The exponent of the exponential type.
            left : Whether to take the left or right evaluation.
        """
        return cls.lift(cls.category.ev(base, exponent, left))

    def curry(self, n: int = 1, left: bool = True) -> Closed:
        """
        Curry the last `n` objects of the domain if `left` else the first,
        i.e. everything but the parameters, which a left currying swaps out
        of the way the same as :meth:`Traced.trace`.

        Parameters:
            n : The number of objects to curry.
            left : Whether to curry into a left or right exponential.

        Currying no object is the identity, as for every other curry.

        >>> from discopy import closed
        >>> a, P = closed.copydiscard.Ty("a"), closed.copydiscard.Ty("P")
        >>> k = Closed(a, a, closed.copydiscard.Box("k", a @ P, a), P)
        >>> assert k.curry(0) == k == k.curry(0, left=False)
        """
        if n < 0 or n > len(self.dom):
            raise ValueError(messages.NOT_SPLITTABLE.format(n, self.dom))
        if not n:
            return self
        if self.copar:
            raise ValueError(messages.PARA_CURRY_COPAR.format(self.copar))
        if not left:
            inside = self.inside.curry(n, left=False)
            return type(self)(self.dom[n:], inside.cod, inside, self.param)
        inside = self.dom[:-n] @ self.category.swap(
            self.param, self.dom[-n:]) >> self.inside
        inside = inside.curry(n, left=True)
        return type(self)(self.dom[:-n], inside.cod, inside, self.param)


class Feedback(Symmetric, SymmetricFeedbackCategory):
    """
    Parametric maps over a symmetric feedback underlying `category` form a
    symmetric feedback category, with :meth:`delay` applied to all five
    components.
    """
    joining = FeedbackCategory.joining.failing(
        messages.FREE_FEEDBACK)
    looping = FeedbackCategory.looping.failing(
        messages.FREE_FEEDBACK)
    strength = FeedbackCategory.strength.failing(
        messages.FREE_FEEDBACK)
    tightening = FeedbackCategory.tightening.failing(
        messages.FREE_FEEDBACK)
    wait_naturality = FeedbackCategory.wait_naturality.failing(
        messages.FREE_WAIT)
    category = feedback_markov.Diagram

    def delay(self, n_steps: int = 1) -> Feedback:
        """
        Delay a parametric map by delaying its underlying morphism together
        with its domain, codomain, parameter and coparameter spaces.

        Parameters:
            n_steps : The number of time steps to delay.
        """
        return type(self)(*(x.delay(n_steps) for x in (
            self.dom, self.cod, self.inside, self.param, self.copar)))

    def feedback(self, n: int | None = None, left: bool = False, *,
                 dom: Symmetric.ob = None, cod: Symmetric.ob = None,
                 mem: Symmetric.ob = None) -> Feedback:
        """
        The feedback of the underlying category, with the parameters
        swapped out of the way the same as :meth:`Traced.trace`, in either
        form of :meth:`~discopy.abc.FeedbackCategory.feedback`.

        Parameters:
            n : The number of objects to feed back.
            left : Feeding back on the left, which is not implemented.
            dom : The domain of the feedback.
            cod : The codomain of the feedback.
            mem : The memory type to trace over.
        """
        if left:
            raise NotImplementedError
        dom, cod, mem = self.split_memory(
            n, left, dom=dom, cod=cod, mem=mem)
        inside = dom @ self.category.swap(self.param, mem.delay())\
            >> self.inside >> cod @ self.category.swap(mem, self.copar)
        return type(self)(
            dom, cod,
            inside.feedback(
                dom=dom @ self.param, cod=cod @ self.copar, mem=mem),
            self.param, self.copar)


class Compact(Traced, CompactCategory):
    """
    Parametric maps over a compact underlying `category` form a compact
    category, with the cups and caps of the underlying category.
    """
    adjunction = CompactCategory.adjunction.inapplicable(
        messages.NO_ROTATION)
    rotate_contravariance = CompactCategory.rotate_contravariance\
        .inapplicable(messages.NO_ROTATION)
    transpose_contravariance = CompactCategory.transpose_contravariance\
        .failing(messages.PARA_REPARAM)
    atomic_inverse_twist = CompactCategory.atomic_inverse_twist.inapplicable(
        messages.NO_DAGGER)
    braid_unitarity, cup_dagger = (
        law.inapplicable(messages.NO_DESIGNATED_DAGGER) for law in (
            CompactCategory.braid_unitarity, CompactCategory.cup_dagger))
    category = compact.Diagram

    @classmethod
    def cups(cls, left: Symmetric.ob, right: Symmetric.ob) -> Compact:
        """
        The cups of the underlying category, with empty parameter space.

        Parameters:
            left : The left-hand side of the cups.
            right : Its adjoint, i.e. the right-hand side of the cups.
        """
        return cls.lift(cls.category.cups(left, right))

    @classmethod
    def caps(cls, left: Symmetric.ob, right: Symmetric.ob) -> Compact:
        """
        The caps of the underlying category, with empty parameter space.

        Parameters:
            left : The left-hand side of the caps.
            right : Its adjoint, i.e. the right-hand side of the caps.
        """
        return cls.lift(cls.category.caps(left, right))

    ev = classmethod(Closed.ev.__func__)


class Hypergraph(Compact, Markov, Comarkov, HypergraphCategory):
    """
    Parametric maps over a hypergraph underlying `category` form a
    hypergraph category, with the spiders of the underlying category.
    """
    category = hypergraph.Diagram

    @classmethod
    def spiders(cls, n_legs_in: int, n_legs_out: int, typ: Symmetric.ob
                ) -> Hypergraph:
        """
        The spiders of the underlying category, with empty parameters.

        Parameters:
            n_legs_in : The number of legs in for each spider.
            n_legs_out : The number of legs out for each spider.
            typ : The type of the spiders.
        """
        return cls.lift(cls.category.spiders(n_legs_in, n_legs_out, typ))


CONSTRUCTIONS = (
    Hypergraph, Compact, Closed, Feedback, Markov, Comarkov, Traced)


def levels(category: type) -> tuple[type[Symmetric], ...]:
    """
    The most derived constructions of parametric maps whose level the
    underlying `category` has, i.e. whose abstract base classes it subclasses,
    in the order of :data:`CONSTRUCTIONS`.

    Parameters:
        category : A symmetric category, i.e. an arrow type.

    Example
    -------
    >>> from discopy import compact, copydiscard
    >>> assert levels(copydiscard.Diagram) == (Markov, )
    >>> assert levels(compact.Diagram) == (Compact, Feedback)
    """
    found = [construction for construction in CONSTRUCTIONS if all(
        issubclass(category, base) for base in construction.mro()
        if base.__module__ == "discopy.abc")]
    return tuple(construction for construction in found if not any(
        other is not construction and issubclass(other, construction)
        for other in found))


def origin(category: type) -> type[Symmetric]:
    """
    The construction :func:`Para` subscripts with `category`: the first of
    its :func:`levels` whose default category it is not, since a class
    subscripted by its default category is the class itself, which declares
    no other level, else its only level, or :class:`Symmetric` when it has
    none.

    Parameters:
        category : A symmetric category, i.e. an arrow type.

    Example
    -------
    >>> from discopy import compact
    >>> assert origin(compact.Diagram) is Feedback
    """
    found = levels(category)
    return next((
        construction for construction in found
        if construction.category is not category),
        found[0] if found else Symmetric)


class Functor(cat.Functor):
    """
    The action of :func:`Para` on a functor ``F : C -> D`` between symmetric
    categories, i.e. the functor ``Para(F) : Para(C) -> Para(D)`` applying
    ``F`` to the boundary, the hidden spaces and the inside of a map.

    Parameters:
        functor : The functor ``F`` between symmetric categories.

    Example
    -------
    >>> from discopy.copydiscard import Ty, Box, Diagram, Functor as F
    >>> x, p = Ty("x"), Ty("p")
    >>> G = F({x: p, p: x}, {Box("f", x @ p, x): Box("g", p @ x, p)},
    ...       cod=Diagram)
    >>> f = Markov(x, x, Box("f", x @ p, x), p)
    >>> assert Para(G)(f) == Markov(p, p, Box("g", p @ x, p), x)
    """
    def __init__(self, functor: cat.Functor):
        assert_isinstance(functor, cat.Functor)
        self.functor = functor
        super().__init__(self, self,
                         dom=Para(functor.dom), cod=Para(functor.cod))

    @classmethod
    def id(cls, dom: type[Symmetric] | None = None) -> Functor:
        """
        The identity on parametric maps over a free category, the action of
        the identity functor on it.

        Parameters:
            dom : The category of parametric maps, :class:`Symmetric` by
                default.

        Example
        -------
        >>> from discopy.symmetric import Ty, Box
        >>> x, p = Ty("x"), Ty("p")
        >>> f = Symmetric(x, x, Box("f", x @ p, x), p)
        >>> assert Functor.id()(f) == f
        """
        category = (dom or Symmetric).category
        return cls(category.Functor.id(category))

    @unbiased
    def then(self, other: Functor) -> Functor:
        """
        The composition of the actions of two functors, the action of their
        composite: ``Para(F) >> Para(G) == Para(F >> G)``. Any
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
        if isinstance(other, self.dom):
            return self.cod(*map(self.functor, (
                other.dom, other.cod, other.inside, other.param,
                other.copar)))
        if isinstance(other, self.dom.ob):
            return self.functor(other)
        raise TypeError(messages.TYPE_ERROR.format(
            Symmetric, factory_name(type(other))))

    def __eq__(self, other):
        return type(self) is type(other) and self.functor == other.functor

    def __repr__(self):
        return f"{factory_name(type(self))}({self.functor!r})"

    def to_tree(self) -> dict:
        """
        Serialise the action of a functor as the tree of the functor.

        >>> from discopy.copydiscard import Ty, Diagram, Functor as F
        >>> from discopy.utils import dumps, loads
        >>> x = Ty("x")
        >>> G = Para(F({x: x}, {}, cod=Diagram))
        >>> assert loads(dumps(G)) == G
        """
        return {"factory": factory_name(type(self)),
                "functor": self.functor.to_tree()}

    @classmethod
    def from_tree(cls, tree: dict) -> Functor:
        """ Decode a serialised action of a functor, see :meth:`to_tree`. """
        return cls(from_tree(tree["functor"]))


@overload
def Para(category: cat.Functor) -> Functor: ...


@overload
def Para(category: type) -> type[Symmetric]: ...


def Para(category: type | cat.Functor) -> type[Symmetric] | Functor:
    """
    The category of parametric maps over a symmetric `category`, declaring
    exactly the levels it has, i.e. the subscript of its :func:`origin`
    subclassing its other :func:`levels`, and its action on a functor
    between two of them, a :class:`Functor`.

    Parameters:
        category : A symmetric category, i.e. an arrow type, or a functor
            between two of them.

    Raises:
        TypeError : When `category` is not a symmetric category, or a functor
            whose domain or codomain is not.

    Example
    -------
    >>> from discopy import copydiscard, monoidal
    >>> from discopy.feedback import biproduct
    >>> assert Para(copydiscard.Diagram) is Markov
    >>> assert all(issubclass(Para(biproduct.Diagram), construction)
    ...            for construction in (Feedback, Markov, Comarkov, Traced))
    >>> Para(monoidal.Diagram)
    Traceback (most recent call last):
    ...
    TypeError: monoidal.Diagram is not a symmetric category.
    """
    if isinstance(category, cat.Functor):
        return Functor(category)
    if not isinstance(category, type)\
            or not issubclass(category, SymmetricCategory):
        raise TypeError(messages.NOT_SYMMETRIC_CATEGORY.format(
            factory_name(category) if isinstance(category, type)
            else category))
    return origin(category)[category]
