# -*- coding: utf-8 -*-

"""
Finite groups as normal forms, built from cyclic and symmetric groups by
direct and wreath products, and their actions on finite sets; compact groups
with their Haar measure, the orthogonal groups among them, homomorphisms and
linear actions on arrays.

A group is a :class:`~discopy.abc.Group`, i.e. a groupoid with one object:
its elements are its arrows, ``g >> h`` multiplies them in diagrammatic
order, first ``g`` then ``h``, and ``g.dagger()`` is the inverse. A
:class:`FiniteGroup` comes with its :meth:`FiniteGroup.generators`, the
:meth:`FiniteGroup.word` of each element in them, its
:meth:`FiniteGroup.order`, its :meth:`FiniteGroup.elements` and a uniform
:meth:`FiniteGroup.sample`, each computed from the normal form of its
elements, a pair for a product and a tuple and an element of the top group
for a wreath product, so that a group with a trillion elements is as cheap
as its factors.

An :class:`Action` of a group on ``range(size)`` is a functor into
:class:`~discopy.python.finset.Permutation`, given by the images of the
generators and extended along words. Each group acts on a set of its own,
:meth:`FiniteGroup.action`, and a product or a wreath product acts through
actions of its factors. The :meth:`Action.orbits` are computed from the
generators alone: those of the :meth:`Action.tensor` of two actions, on
pairs, are what an equivariant linear map between them is constant on.

Summary
-------

.. autosummary::
    :template: class.rst
    :nosignatures:
    :toctree:

    CompactGroup
    FiniteGroup
    Cyclic
    Symmetric
    Product
    Wreath
    Orthogonal
    Action
    Homomorphism
    LinearAction

.. admonition:: Functions

    .. autosummary::
        :template: function.rst
        :nosignatures:
        :toctree:

        kronecker
        gram_schmidt

Example
-------
The symmetries of a sudoku grid permute the rows within each band of three
and the bands themselves, likewise the columns, transpose the grid and
relabel the digits independently. The rows form the wreath product
:math:`S_3 \\wr S_3` acting on the nine lines, the cells its wreath
product with :math:`C_2` acting on pairs of lines, which the transposition
exchanges.

>>> lines = Wreath[Symmetric[3], Symmetric[3]]
>>> cells = Wreath[lines, Cyclic[2]]
>>> sudoku = Product[cells, Symmetric[9]]
>>> sudoku.order()
1218998108160
>>> action = Product[cells, Symmetric[9]].action(
...     cells.action(power=True), Symmetric[9].action())
>>> action.size, len(action.orbits())
(729, 1)
"""

from __future__ import annotations

import functools
import itertools
import math
import random
from abc import abstractmethod
from inspect import isabstract
from collections.abc import Iterator
from collections.abc import Callable
from dataclasses import dataclass
from typing import ClassVar, Self

import numpy

from discopy import abc
from discopy.testable import Serialisable, TestableGeneric
from discopy.python.finset import Permutation
from discopy.utils import assert_ismember, factory_name


NO_TREE = "A group has no tree: utils.resolve_factory reads one class "\
    "as the parameter of a class, not an integer nor several groups."


def kronecker(left: Permutation, right: Permutation) -> Permutation:
    """
    The permutation of the pairs ``(i, j)``, numbered ``i * len(right) +
    j``, sending each to ``(left[i], right[j])``, i.e. the Kronecker product
    of permutation matrices.

    Parameters:
        left : The permutation of the first coordinate.
        right : The permutation of the second coordinate.

    Example
    -------
    >>> kronecker(Permutation((1, 0)), Permutation((1, 2, 0)))
    python.finset.Permutation((4, 5, 3, 1, 2, 0))
    """
    m = len(right)
    return Permutation(
        (left[i] * m + right[j] for i in range(len(left)) for j in range(m)),
        len(left) * m)


class CompactGroup(abc.Group):
    """
    A compact group, which comes with its Haar measure: the one probability
    measure on its elements that each element leaves invariant, by
    :meth:`sample`. A finite group is compact, its Haar measure uniform.

    Example
    -------
    >>> assert issubclass(FiniteGroup, CompactGroup)
    >>> assert issubclass(Orthogonal[2], CompactGroup)
    >>> Cyclic[3].sample(random.Random(0))
    Cyclic[3](1)
    """
    @classmethod
    @abstractmethod
    def sample(cls, rng: random.Random) -> Self:
        """ An element drawn from the Haar measure. """


class FiniteGroup(Serialisable, CompactGroup):
    """
    A finite group whose elements are normal forms.

    A concrete group implements :meth:`multiply`, :meth:`dagger`,
    :meth:`generators`, :meth:`word`, :meth:`order`, :meth:`elements`,
    :meth:`sample` and :meth:`action`; :meth:`tensor`, i.e. ``>>`` and
    ``@``, folds :meth:`multiply` and the elements Hypothesis generates are
    samples.
    """
    inside: tuple

    @abstractmethod
    def multiply(self, other: Self) -> Self:
        """ The product of two elements, first ``self`` then ``other``. """

    def tensor(self, *others: Self) -> Self:
        result = self
        for other in others:
            assert_ismember(other, type(self))
            result = result.multiply(other)
        return result

    @classmethod
    @abstractmethod
    def generators(cls) -> tuple[Self, ...]:
        """ The generators of the group, in a fixed order. """

    @abstractmethod
    def word(self) -> tuple[int, ...]:
        """
        The indices of :meth:`generators` whose product, in order, is the
        element: an :class:`Action` maps it along its word.
        """

    @classmethod
    @abstractmethod
    def order(cls) -> int:
        """ The number of elements of the group. """

    @classmethod
    @abstractmethod
    def elements(cls) -> Iterator[Self]:
        """ The elements of the group, each one once. """

    @classmethod
    @abstractmethod
    def sample(cls, rng: random.Random) -> Self:
        """ An element drawn uniformly at random. """

    @classmethod
    @abstractmethod
    def action(cls) -> Action:
        """ The action of the group on a set of its own. """

    @classmethod
    def strategy(cls, dom=None, cod=None):
        """
        Generate elements by :meth:`sample`, from a random generator under
        the control of Hypothesis. The only object, :obj:`None`, is the
        domain and codomain of each. An abstract group has no elements to
        sample, so it has no strategy.
        """
        from hypothesis import strategies as st

        if isabstract(cls):
            raise NotImplementedError
        if (dom, cod) != (None, None):
            raise ValueError("A group has a single object, None.")
        return st.randoms(use_true_random=False).map(cls.sample)

    def __repr__(self):
        return f"{type(self).__name__}({', '.join(map(repr, self.inside))})"

    def __eq__(self, other):
        return type(self) is type(other) and self.inside == other.inside

    def __hash__(self):
        return hash(self.inside)

    serialisation = Serialisable.serialisation.inapplicable(NO_TREE)


class Cyclic[n](FiniteGroup, TestableGeneric):
    """
    The cyclic group of order ``n``, i.e. the integers modulo ``n`` under
    addition, generated by one and acting on ``range(n)`` by rotation.

    Parameters:
        k : The integer, reduced modulo ``n``.

    Example
    -------
    >>> Cyclic[4](3) >> Cyclic[4](2)
    Cyclic[4](1)
    >>> Cyclic[4](3).dagger(), Cyclic[4](3).word()
    (Cyclic[4](1), (0, 0, 0))
    """
    @classmethod
    def checked_params(cls) -> tuple:
        """ The cyclic group of order four. """
        return (4, )

    n: ClassVar[int]

    def __init__(self, k: int = 0):
        if self.n is None:
            raise TypeError(
                f"Expected a subscript, e.g. {type(self).__name__}[2].")
        if self.n < 1:
            raise ValueError(f"Expected a positive order, got {self.n}.")
        self.inside = (k % self.n, )

    @property
    def k(self) -> int:
        """ The integer modulo ``n``. """
        return self.inside[0]

    def multiply(self, other):
        return type(self)(self.k + other.k)

    def dagger(self):
        return type(self)(-self.k)

    @classmethod
    def generators(cls):
        return (cls(1), )

    def word(self):
        return self.k * (0, )

    @classmethod
    def order(cls):
        return cls.n

    @classmethod
    def elements(cls):
        return map(cls, range(cls.n))

    @classmethod
    def sample(cls, rng):
        return cls(rng.randrange(cls.n))

    @classmethod
    @functools.cache
    def action(cls):
        rotation = Permutation(((i + 1) % cls.n for i in range(cls.n)), cls.n)
        return Action(cls, cls.n, (rotation, ))


class Symmetric[n](FiniteGroup, TestableGeneric):
    """
    The symmetric group on ``range(n)``, i.e. its permutations, generated by
    the transpositions of neighbours and acting on ``range(n)`` itself.

    Parameters:
        inside : The permutation, the identity by default.

    Example
    -------
    >>> g = Symmetric[3]((1, 2, 0))
    >>> g.word()
    (1, 0)
    >>> s0, s1 = Symmetric[3].generators()
    >>> assert g == s1 >> s0 and s0 == Symmetric[3]((1, 0, 2))
    """
    @classmethod
    def checked_params(cls) -> tuple:
        """ The symmetric group on four points. """
        return (4, )

    n: ClassVar[int]

    def __init__(self, inside: tuple[int, ...] | None = None):
        if self.n is None:
            raise TypeError(
                f"Expected a subscript, e.g. {type(self).__name__}[2].")
        inside = (  # ty: ignore[invalid-assignment]
            range(self.n) if inside is None else inside)
        self.inside = (  # ty: ignore[invalid-assignment]
            Permutation(inside, self.n))

    def __repr__(self):
        return f"{type(self).__name__}({tuple(self.inside)!r})"

    def multiply(self, other):
        return type(self)(self.inside.then(other.inside))

    def dagger(self):
        return type(self)(self.inside.dagger())

    @classmethod
    def generators(cls):
        return tuple(
            cls(Permutation.from_transpositions(
                [(i, i + 1)],
                cls.n))  # ty: ignore[invalid-argument-type]
            for i in range(cls.n - 1))

    def word(self):
        """
        Bubble sort the permutation into the identity: each swap of
        neighbours ``i, i + 1`` is a transposition composed on the left,
        and the swaps in the order they are made multiply back to it.
        """
        inside, word = list(self.inside), []
        for end in range(self.n - 1, 0, -1):
            for i in range(end):
                if inside[i] > inside[i + 1]:
                    inside[i], inside[i + 1] = inside[i + 1], inside[i]
                    word.append(i)
        return tuple(word)

    @classmethod
    def order(cls):
        return math.factorial(cls.n)

    @classmethod
    def elements(cls):
        return map(cls, itertools.permutations(range(cls.n)))

    @classmethod
    def sample(cls, rng):
        return cls(rng.sample(range(cls.n), cls.n))

    @classmethod
    @functools.cache
    def action(cls):
        return Action(cls, cls.n, tuple(g.inside for g in cls.generators()))


class Product[left, right](FiniteGroup, TestableGeneric):
    """
    The direct product of two groups, i.e. their pairs multiplied
    componentwise, generated by the generators of each factor and acting
    on the pairs of points.

    Parameters:
        inside : An element of each factor, the identities by default.

    Example
    -------
    >>> G = Product[Cyclic[2], Symmetric[3]]
    >>> g = G(Cyclic[2](1), Symmetric[3]((1, 2, 0)))
    >>> g.word(), g >> g == G(Cyclic[2](0), Symmetric[3]((2, 0, 1)))
    ((0, 2, 1), True)
    >>> G.order(), G.action().size
    (12, 6)
    """
    @classmethod
    def checked_params(cls) -> tuple:
        """ The product of a cyclic and a symmetric group. """
        return ((Cyclic[2], Symmetric[3]), )  # ty: ignore[invalid-type-form]

    left: ClassVar[type[FiniteGroup]]
    right: ClassVar[type[FiniteGroup]]

    def __init__(self, *inside: FiniteGroup):
        if self.left is None:
            raise TypeError(
                f"Expected subscripts, e.g. {type(self).__name__}[G, H].")
        self.inside = inside or (self.left(), self.right())
        if len(self.inside) != 2:
            raise ValueError("Expected an element of each factor.")
        for element, group in zip(self.inside, (self.left, self.right)):
            assert_ismember(element, group)

    def multiply(self, other):
        return type(self)(*(
            x >> y for x, y in zip(self.inside, other.inside)))

    def dagger(self):
        return type(self)(*(x.dagger() for x in self.inside))

    @classmethod
    def generators(cls):
        return tuple(cls(g, cls.right()) for g in cls.left.generators())\
            + tuple(cls(cls.left(), h) for h in cls.right.generators())

    def word(self):
        g, h = self.inside
        shift = len(self.left.generators())
        return g.word() + tuple(shift + i for i in h.word())

    @classmethod
    def order(cls):
        return cls.left.order() * cls.right.order()

    @classmethod
    def elements(cls):
        return itertools.starmap(cls, itertools.product(
            cls.left.elements(), cls.right.elements()))

    @classmethod
    def sample(cls, rng):
        return cls(cls.left.sample(rng), cls.right.sample(rng))

    @classmethod
    @functools.cache
    def action(cls, left: Action | None = None,
               right: Action | None = None) -> Action:
        """
        The action on the pairs of points of an action of each factor, the
        action of the factor on a set of its own by default.

        Parameters:
            left : An action of the left factor.
            right : An action of the right factor.
        """
        left = cls.left.action() if left is None else left
        right = cls.right.action() if right is None else right
        if (left.group, right.group) != (cls.left, cls.right):
            raise TypeError(f"Expected actions of {cls.left}, {cls.right}.")
        return Action(cls, left.size * right.size, tuple(
            kronecker(p, Permutation.id(right.size)) for p in left.images
        ) + tuple(
            kronecker(Permutation.id(left.size), p) for p in right.images))


class Wreath[base, top](FiniteGroup, TestableGeneric):
    """
    The wreath product of a group ``base`` by a group ``top`` acting on
    ``range(k)`` by its own :meth:`FiniteGroup.action`, i.e. a ``k``-tuple of
    elements of ``base`` followed by an element of ``top`` permuting them:
    the semidirect product of the ``k``-th power of ``base`` by ``top``.

    The pair ``(f, h)`` followed by ``(f', h')`` is ``(f'', h >> h')``
    where ``f''[j] == f[j] >> f'[p[j]]`` and ``p`` is the permutation
    ``h`` acts by. It is generated by the generators of ``base`` at each
    position and those of ``top``.

    Parameters:
        inside : A ``k``-tuple of elements of ``base`` and an element of
            ``top``, the identities by default.

    Example
    -------
    The hyperoctahedral group, i.e. the signed permutations or the
    symmetries of a cube, is the wreath product of the cyclic group of
    order two by a symmetric group.

    >>> G = Wreath[Cyclic[2], Symmetric[3]]
    >>> G.order()
    48
    >>> one, zero = Cyclic[2](1), Cyclic[2](0)
    >>> g = G((one, zero, zero), Symmetric[3]((1, 2, 0)))
    >>> (g >> g).inside
    ((Cyclic[2](1), Cyclic[2](0), Cyclic[2](1)), Symmetric[3]((2, 0, 1)))
    >>> g >> g.dagger() == G()
    True
    """
    @classmethod
    def checked_params(cls) -> tuple:
        """ The wreath product of a symmetric by a cyclic group. """
        return ((Symmetric[3], Cyclic[2]), )  # ty: ignore[invalid-type-form]

    base: ClassVar[type[FiniteGroup]]
    top: ClassVar[type[FiniteGroup]]

    def __init__(self, base: tuple[FiniteGroup, ...] | None = None,
                 top: FiniteGroup | None = None):
        if self.base is None:
            raise TypeError(
                f"Expected subscripts, e.g. {type(self).__name__}[G, H].")
        base = self.degree() * (self.base(), ) if base is None else base
        top = self.top() if top is None else top
        if len(base) != self.degree():
            raise ValueError(f"Expected {self.degree()} elements of base.")
        for element in base:
            assert_ismember(element, self.base)
        assert_ismember(top, self.top)
        self.inside = (tuple(base), top)

    def __repr__(self):
        base, top = self.inside
        return f"{type(self).__name__}({base!r}, {top!r})"

    @classmethod
    def degree(cls) -> int:
        """ The number of copies of ``base``, which ``top`` permutes. """
        return cls.top.action().size

    def permutation(self) -> Permutation:
        """ The permutation of the copies of ``base`` the element makes. """
        return self.top.action()(self.inside[1])

    def multiply(self, other):
        (f, h), (g, k), p = self.inside, other.inside, self.permutation()
        return type(self)(
            tuple(f[j] >> g[p[j]] for j in range(len(f))), h >> k)

    def dagger(self):
        (f, h), p = self.inside, self.permutation().dagger()
        return type(self)(tuple(f[p[i]].dagger() for i in range(len(f))),
                          h.dagger())

    @classmethod
    def generators(cls):
        unit = cls.degree() * (cls.base(), )
        return tuple(
            cls(unit[:j] + (g, ) + unit[j + 1:])
            for j in range(cls.degree()) for g in cls.base.generators()
        ) + tuple(cls(unit, h) for h in cls.top.generators())

    def word(self):
        (f, h), shift = self.inside, len(self.base.generators())
        return sum((tuple(j * shift + i for i in x.word())
                    for j, x in enumerate(f)), ())\
            + tuple(len(f) * shift + i for i in h.word())

    @classmethod
    def order(cls):
        return cls.base.order() ** cls.degree() * cls.top.order()

    @classmethod
    def elements(cls):
        bases = itertools.product(*cls.degree() * [list(cls.base.elements())])
        return itertools.starmap(
            cls, itertools.product(bases, cls.top.elements()))

    @classmethod
    def sample(cls, rng):
        return cls(tuple(cls.base.sample(rng) for _ in range(cls.degree())),
                   cls.top.sample(rng))

    @classmethod
    @functools.cache
    def action(cls, base: Action | None = None, power: bool = False) -> Action:
        """
        An action of the wreath product given an action of ``base`` on
        ``range(n)``, the action of ``base`` on a set of its own by default.

        It is imprimitive by default, i.e. on the ``k`` blocks of ``n``
        points, numbered ``j * n + x``: the element ``(f, h)`` acts on the
        ``j``-th block by ``f[j]`` then moves it to the block ``h`` sends
        ``j`` to. The power action, on the ``k``-tuples of points numbered
        in base ``n``, acts on the ``j``-th coordinate by ``f[j]`` then
        moves it to the coordinate ``h`` sends ``j`` to.

        Parameters:
            base : An action of ``base``.
            power : Whether to take the power action.

        Example
        -------
        >>> G = Wreath[Symmetric[2], Cyclic[2]]
        >>> G.action().size, G.action(power=True).size
        (4, 4)
        >>> pairs = G.action().tensor(G.action())
        >>> len(G.action().orbits()), len(pairs.orbits())
        (1, 3)
        """
        base = cls.base.action() if base is None else base
        if base.group is not cls.base:
            raise TypeError(f"Expected an action of {cls.base}.")
        n, k = base.size, cls.degree()

        def on_blocks(element):
            (f, _), p = element.inside, element.permutation()
            images = [base(x) for x in f]  # ty: ignore[call-non-callable]
            return Permutation(
                (p[j] * n + images[j][x] for j in range(k) for x in range(n)),
                n * k)

        def on_tuples(element):
            (f, _), p = element.inside, element.permutation()
            images = [base(x) for x in f]  # ty: ignore[call-non-callable]
            result = []
            for point in itertools.product(range(n), repeat=k):
                target = k * [0]
                for j, x in enumerate(point):
                    target[p[j]] = images[j][x]
                result.append(sum(x * n ** (k - 1 - j)
                                  for j, x in enumerate(target)))
            return Permutation(result, n ** k)

        image = on_tuples if power else on_blocks
        return Action(cls, n ** k if power else n * k,
                      tuple(map(image, cls.generators())))


def gram_schmidt(z):
    """
    The Gram-Schmidt orthonormalisation of the columns of a square matrix,
    i.e. the orthogonal factor ``q`` of its QR decomposition with the
    diagonal of ``r`` made positive, batched over leading axes and computed
    in the framework of ``z``: NumPy, PyTorch or JAX. Applied to a matrix of
    standard normal entries, it draws from the Haar measure of the
    orthogonal group :cite:p:`Mezzadri07`, section 5: without the signs the
    QR decomposition of LAPACK is biased.

    Parameters:
        z : A square matrix, or a batch of them, of full rank.

    Example
    -------
    The first column is normalised, the second made orthogonal to it:

    >>> q = gram_schmidt(numpy.array([[3., 1.], [4., 2.]]))
    >>> assert numpy.allclose(q, [[.6, -.8], [.8, .6]])
    """
    framework = type(z).__module__.partition(".")[0]
    xp = {"torch": "torch", "jax": "jax.numpy", "jaxlib": "jax.numpy"}.get(
        framework, "numpy")
    xp = __import__(xp, fromlist=["linalg"])
    q, r = xp.linalg.qr(z)
    return q * xp.sign(xp.linalg.diagonal(r))[..., None, :]


class Orthogonal[d](CompactGroup, TestableGeneric):
    """
    The orthogonal group of the matrices ``q`` with ``q.T @ q`` the
    identity, each acting on :math:`\\mathbb{R}^d` by multiplication on the
    left: ``g >> h`` is the matrix ``h.matrix @ g.matrix``, first ``g`` then
    ``h``, as for :class:`Action`. Its Haar measure is :func:`gram_schmidt`
    of a matrix of standard normal entries.

    Parameters:
        inside : The rows of the matrix, the identity by default.

    Note
    ----
    The entries are floats, so a product equals another only up to rounding:
    the group is not enrolled in the property tests, its laws being checked
    with ``numpy.allclose`` instead.

    Example
    -------
    >>> rng = random.Random(0)
    >>> g, h = Orthogonal[3].sample(rng), Orthogonal[3].sample(rng)
    >>> assert numpy.allclose((g >> h).matrix, h.matrix @ g.matrix)
    >>> assert numpy.allclose((g >> g.dagger()).matrix, numpy.eye(3))
    """
    @classmethod
    def checked_params(cls) -> tuple:
        """ None: its products are equal up to rounding only. """
        return ()

    d: ClassVar[int]

    def __init__(self, inside=None):
        if self.d is None:
            raise TypeError(
                f"Expected a subscript, e.g. {type(self).__name__}[2].")
        matrix = numpy.eye(self.d) if inside is None\
            else numpy.asarray(inside, dtype=float)
        if matrix.shape != (self.d, self.d):
            raise ValueError(
                f"Expected a {self.d} x {self.d} matrix, got {matrix.shape}.")
        if not numpy.allclose(matrix.T @ matrix, numpy.eye(self.d)):
            raise ValueError("Expected an orthogonal matrix.")
        self.inside = tuple(map(tuple, matrix.tolist()))

    def __repr__(self):
        return f"{factory_name(type(self))}({self.inside!r})"

    def __eq__(self, other):
        return type(self) is type(other) and self.inside == other.inside

    def __hash__(self):
        return hash(self.inside)

    @property
    def matrix(self) -> numpy.ndarray:
        """ The matrix of the element, as a NumPy array. """
        return numpy.array(self.inside)

    def tensor(self, *others: Self) -> Self:
        result = self
        for other in others:
            assert_ismember(other, type(self))
            result = type(self)(other.matrix @ result.matrix)
        return result

    def dagger(self):
        return type(self)(self.matrix.T)

    @classmethod
    def sample(cls, rng):
        z = numpy.array([[rng.gauss(0., 1.) for _ in range(cls.d)]
                         for _ in range(cls.d)])
        return cls(gram_schmidt(z))


@dataclass(frozen=True)
class Action:
    """
    An action of a group on ``range(size)``, i.e. a functor from the group
    to :class:`~discopy.python.finset.Permutation`, given by the images of
    its generators: an element acts by the product of the images along its
    :meth:`FiniteGroup.word`. It is a functor exactly when the images satisfy
    the relations between the generators.

    Parameters:
        group : The group acting.
        size : The number of points acted on.
        images : The permutation each generator acts by.

    Example
    -------
    >>> action = Cyclic[4].action()
    >>> action
    Action(group.Cyclic[4], 4, ((1, 2, 3, 0),))
    >>> action(Cyclic[4](3))
    python.finset.Permutation((3, 0, 1, 2))
    >>> action.orbits(), action.tensor(action).orbits()[0]
    (((0, 1, 2, 3),), (0, 5, 10, 15))
    """
    group: type[FiniteGroup]
    size: int
    images: tuple[Permutation, ...]

    def __post_init__(self):
        object.__setattr__(self, "images", tuple(
            Permutation(p, self.size) for p in self.images))
        if len(self.images) != len(self.group.generators()):
            raise ValueError(
                f"Expected an image for each generator of {self.group}.")

    def __repr__(self):
        return f"Action({factory_name(self.group)}, {self.size}, "\
            f"{tuple(map(tuple, self.images))!r})"

    def __call__(self, element: FiniteGroup) -> Permutation:
        assert_ismember(element, self.group)
        result = Permutation.id(self.size)
        for i in element.word():
            result = result.then(self.images[i])
        return result

    def matrix(self, element: FiniteGroup) -> numpy.ndarray:
        """
        The permutation matrix of an element, sending the basis vector ``i``
        to ``self(element)[i]``: the action on :math:`\\mathbb{R}^{size}`
        permuting coordinates, which :class:`LinearAction` extends to arrays.

        Parameters:
            element : The element of the group acting.

        Example
        -------
        >>> action = Cyclic[3].action()
        >>> action.matrix(Cyclic[3](1)) @ numpy.array([1., 2., 3.])
        array([3., 1., 2.])
        """
        matrix = numpy.zeros((self.size, self.size))
        matrix[list(self(element)), range(self.size)] = 1.
        return matrix

    def tensor(self, *others: Action) -> Action:
        """
        The action on the tuples of points, acting on each coordinate, i.e.
        the tensor of permutation representations, numbered as in
        :func:`kronecker`.

        Parameters:
            others : Other actions of the same group.
        """
        result = self
        for other in others:
            if other.group is not self.group:
                raise TypeError(f"Expected an action of {self.group}.")
            result = Action(self.group, result.size * other.size, tuple(
                map(kronecker, result.images, other.images)))
        return result

    def orbits(self) -> tuple[tuple[int, ...], ...]:
        """
        The orbits of the points, each in increasing order and the orbits
        in the order of their least point, computed from the images of the
        generators by :meth:`Permutation.coequalizer`.
        """
        quotient = Permutation.id(self.size).coequalizer(*self.images)
        orbits = {}
        for point in range(self.size):
            orbits.setdefault(quotient[point], []).append(point)
        return tuple(map(tuple, orbits.values()))


@dataclass(frozen=True)
class Homomorphism:
    """
    A homomorphism from a finite group to a group, i.e. a functor between
    one-object categories, given by the images of the generators of its
    domain and extended along words, as an :class:`Action` is. It is a
    homomorphism exactly when the images satisfy the relations between the
    generators, which :meth:`is_homomorphism` checks on every pair.

    Parameters:
        dom : The finite group it maps from.
        cod : The group it maps into.
        images : The image of each generator of ``dom``.

    Example
    -------
    The cyclic group of order four is the rotations among the permutations of
    four points: the cosets of its image are the :math:`4! / 4 = 6` ways of
    placing four points on a circle.

    >>> rotate = Homomorphism(
    ...     Cyclic[4], Symmetric[4], (Symmetric[4]((1, 2, 3, 0)), ))
    >>> assert rotate.is_homomorphism()
    >>> rotate(Cyclic[4](2))
    Symmetric[4]((2, 3, 0, 1))
    >>> len(rotate.cosets()), len(Homomorphism.trivial(Symmetric[4]).cosets())
    (6, 24)
    """
    dom: type[FiniteGroup]
    cod: type[abc.Group]
    images: tuple

    def __post_init__(self):
        object.__setattr__(self, "images", tuple(self.images))
        if len(self.images) != len(self.dom.generators()):
            raise ValueError(
                f"Expected an image for each generator of {self.dom}.")
        for image in self.images:
            assert_ismember(image, self.cod)

    @classmethod
    def trivial(cls, cod: type[abc.Group]) -> Homomorphism:
        """
        The homomorphism from the trivial group ``Cyclic[1]``, along which
        symmetrising makes any map equivariant.

        Parameters:
            cod : The group it maps into.
        """
        return cls(
            Cyclic[1], cod, (cod(), ))  # ty: ignore[invalid-type-form]

    def __call__(self, element: FiniteGroup):
        assert_ismember(element, self.dom)
        result = self.cod()
        for i in element.word():
            result = result >> self.images[i]
        return result

    def is_homomorphism(self) -> bool:
        """ Whether the image of every product is the product of images. """
        images = {g: self(g) for g in self.dom.elements()}
        return all(images[g >> h] == images[g] >> images[h]
                   for g in images for h in images)

    def cosets(self) -> tuple[tuple, ...]:
        """
        The left cosets of the image in a finite codomain, i.e. the classes
        of ``g`` under ``g ~ self(h) >> g``, ``g`` acting after ``self(h)``:
        each in the order of the codomain's elements, its first element the
        section of the coset map, and the cosets in the order of their first
        element.
        """
        image = {self(h) for h in self.dom.elements()}
        cosets, first = {}, {}
        for g in self.cod.elements():
            if g not in first:
                for x in (h >> g for h in image):
                    first[x] = g
            cosets.setdefault(first[g], []).append(g)
        return tuple(map(tuple, cosets.values()))


@dataclass(frozen=True)
class LinearAction:
    """
    A linear action on arrays of a group of orthogonal matrices, such as
    :class:`Orthogonal` or the permutation matrices of an :class:`Action`:
    ``act(g, x)`` is :math:`g \\cdot x`, where ``g`` is a matrix and both
    may carry leading batch axes; :attr:`both_sides` takes a pair, as a
    tuple or as an array stacking the two on its third axis from the end.
    The inverse acts by the transposes.

    Parameters:
        name : The name of the action.
        act : The function from a matrix and an array to an array.

    Example
    -------
    The orthogonal group acts on covariance matrices by conjugation, and its
    square on the matrices to invert from both sides
    :cite:p:`Cornish24`, section 7.3:

    >>> rng = random.Random(0)
    >>> q, r = (Orthogonal[3].sample(rng).matrix for _ in range(2))
    >>> a = numpy.arange(9.).reshape(3, 3) + numpy.eye(3)
    >>> assert numpy.allclose(LinearAction.conjugate.inverse(
    ...     q, LinearAction.conjugate(q, a)), a)
    >>> assert numpy.allclose(
    ...     numpy.linalg.inv(LinearAction.both_sides((q, r), a)),
    ...     LinearAction.both_sides((r, q), numpy.linalg.inv(a)))
    """
    name: str
    act: Callable

    left: ClassVar[LinearAction]
    conjugate: ClassVar[LinearAction]
    both_sides: ClassVar[LinearAction]

    def __repr__(self):
        return f"LinearAction.{self.name}"

    def __call__(self, g, x):
        return self.act(g, x)

    def inverse(self, g, x):
        """
        The action of the inverse, i.e. of the transposes.

        Parameters:
            g : A matrix, or a tuple of them.
            x : The array acted on.
        """
        transpose = tuple(m.swapaxes(-1, -2) for m in g)\
            if isinstance(g, tuple) else g.swapaxes(-1, -2)
        return self.act(transpose, x)


LinearAction.left = LinearAction("left", lambda g, x: g @ x)
""" :math:`q \\cdot a = q a`, e.g. on the columns of a sample. """
LinearAction.conjugate = LinearAction(
    "conjugate", lambda g, x: g @ x @ g.swapaxes(-1, -2))
""" :math:`q \\cdot a = q a q^T`, e.g. on a covariance matrix. """
LinearAction.both_sides = LinearAction(
    "both_sides", lambda g, x: (g[0] @ x @ g[1].swapaxes(-1, -2))
    if isinstance(g, tuple)
    else g[..., 0, :, :] @ x @ g[..., 1, :, :].swapaxes(-1, -2))
""" :math:`(q, r) \\cdot a = q a r^T`, e.g. on a matrix to invert. """
