# -*- coding: utf-8 -*-

"""
The free biproduct category, i.e. a symmetric category whose tensor is a
`biproduct <https://ncatlab.org/nlab/show/biproduct>`_, both a product and a
coproduct, see :cite:t:`Selinger10` §6.3: a Markov and a comarkov category
where copy, discard, merge and noise are natural.

Summary
-------

.. autosummary::
    :template: class.rst
    :nosignatures:
    :toctree:

    Ty
    Nat
    Layer
    Diagram
    Box
    Matrix
    Swap
    Permutation
    Copy
    Discard
    Merge
    Noise
    Sum
    Functor
    Paths
    Equation
    TermBase
    Variable
    Constant
    Application
    Kappa
    Let

Plumbing
--------

The plumbing of a biproduct diagram is a :class:`Matrix` of natural numbers:
entry ``(i, j)`` counts the paths from input ``i`` to output ``j``. It is
copies, then a permutation, then merges, so that a
:class:`~discopy.copydiscard.Cofunction` is a matrix with one ``1`` in each
column and a :class:`~discopy.mergenoise.Function` one with one ``1`` in each
row. Composing plumbing multiplies its matrices, which
:meth:`~discopy.monoidal.Diagram.foliation` does: a merge then a copy is the
matrix of ones, the bialgebra law.

>>> X = Ty("X")
>>> copy, merge = Copy(X), Merge(X)
>>> assert (merge >> copy).foliation() == Matrix(
...     X @ X, X @ X, [[1, 1], [1, 1]])
>>> assert (copy >> merge).foliation() == Matrix(X, X, [[2]])

Note
----
An :class:`Equation` compares the :class:`Paths` of its diagrams, the
normal form of :cite:t:`Selinger10`'s Theorem 6.3: a box ``f`` is the
matrix of its components, from each of its inputs to each of its outputs,
and a diagram the matrix of the formal sums of the paths of components from
each input to each output.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from operator import index
from typing import ClassVar

from discopy import (
    copydiscard, mergenoise, matrix, messages, monoidal, symmetric)
from discopy.abc import (
    BiproductCategory, Category, MonoidalCategory)

from discopy.cat import category, kappa_calculus
from discopy.testable import FUEL
from discopy.monoidal import (  # noqa: F401  pylint: disable=unused-import
    Wire)
from discopy.python import finset
from discopy.utils import (
    export, classproperty,
    AxiomError, assert_isatomic, assert_iscomposable,
    factory_key, factory_name, from_tree)


class Layer(copydiscard.Layer, mergenoise.Layer):
    """
    A tensor product of generators and non-empty plumbing, where plumbing is
    a type when it is the identity and a :class:`Matrix` otherwise.

    Parameters:
        inside : Generators and plumbing, with at least one generator or one
                 matrix other than the identity.

    Example
    -------
    >>> X, Y = map(Ty, "XY")
    >>> f = Box("f", X, Y)
    >>> assert Layer(Copy(X), Y, f, Merge(Y)).boxes_or_types == (
    ...     Matrix(X @ Y, X @ X @ Y, [[1, 1, 0], [0, 0, 1]]), f, Merge(Y))
    """


class _BoxKey:
    """
    Hashable key wrapping a box whose ``data`` is unhashable, reading its
    attributes as the box's.

    >>> f = Box("f", Ty("X"), Ty("X"), data=[1])
    >>> key = _box_key(f)
    >>> assert key == f and key.name == "f" and key.data == [1]
    >>> assert repr(key) == f"_BoxKey({f!r})"
    """
    __slots__ = ("box", )

    def __init__(self, box):
        self.box = box

    def __getattr__(self, attr):
        if attr == "box":  # unset, e.g. while unpickling
            raise AttributeError(attr)
        return getattr(self.box, attr)

    def __eq__(self, other):
        return self.box == (other.box if isinstance(other, _BoxKey) else other)

    def __hash__(self):
        return hash((
            factory_key(type(self.box)), self.box.name, self.box.dom,
            self.box.cod, self.box.is_dagger, self.box.method))

    def dagger(self):
        """ The key of the daggered box, for :meth:`Paths.conjugate`. """
        return _box_key(self.box.dagger())

    def __repr__(self):
        return f"_BoxKey({self.box!r})"


def _box_key(box):
    try:
        hash(box)
    except TypeError:
        return _BoxKey(box)
    return box


class Paths(Counter):
    """
    A formal sum of paths, i.e. a multiset of tuples of components
    ``(box, i, j)`` from input ``i`` to output ``j`` of a box: the entries of
    the normal form of a biproduct diagram, see :meth:`Diagram.to_paths`.
    They form a semiring: the sum of formal sums is their union, the product
    the concatenation of each of their paths, and a natural number ``n`` is
    ``n`` times the path of length zero, so that a
    :class:`~discopy.matrix.Matrix` of paths has the identity and the
    plumbing of a matrix of natural numbers.

    Example
    -------
    >>> X = Ty("X")
    >>> f, g = Box("f", X, X), Box("g", X, X)
    >>> F, G = Paths({((f, 0, 0), ): 1}), Paths({((g, 0, 0), ): 2})
    >>> assert F * G == Paths({((f, 0, 0), (g, 0, 0)): 2})
    >>> assert F + G == Paths({((f, 0, 0), ): 1, ((g, 0, 0), ): 2})
    >>> assert 2 * F + 0 == F + F and Paths() == 0 and Paths({(): 1}) == 1
    """
    __hash__ = None

    @classmethod
    def cast(cls, other) -> Paths:
        """
        A formal sum of paths, ``n`` times the empty path for ``n``.

        >>> assert Paths.cast(2) == Paths({(): 2}) and Paths.cast(0) == Paths()
        """
        if isinstance(other, cls):
            return other
        if isinstance(other, bool):
            raise TypeError(messages.TYPE_ERROR.format("Paths or int", other))
        n = index(other)
        if n < 0:
            raise ValueError(messages.NEGATIVE_PATHS.format(n))
        return cls({(): n} if n else {})

    def __eq__(self, other):
        try:
            other = Paths.cast(other)
        except (TypeError, ValueError):
            return NotImplemented
        return Counter.__eq__(self, other)

    def __add__(self, other):
        try:
            other = Paths.cast(other)
        except TypeError:
            return NotImplemented
        return Paths(Counter.__add__(self, other))

    __radd__ = __add__

    def __mul__(self, other):
        try:
            other = Paths.cast(other)
        except TypeError:
            return NotImplemented
        result = Paths()
        for path, m in self.items():
            for other_path, n in other.items():
                result[path + other_path] += m * n
        return result

    def __rmul__(self, other):
        try:
            other = Paths.cast(other)
        except TypeError:
            return NotImplemented
        return other * self

    def conjugate(self) -> Paths:
        """
        The dagger of each path, its components daggered in reverse order,
        which :meth:`~discopy.matrix.Matrix.dagger` takes entrywise.

        >>> X = Ty("X")
        >>> f, g = Box("f", X, X @ X), Box("g", X, X)
        >>> assert Paths({((f, 0, 1), (g, 0, 0)): 2}).conjugate() == Paths(
        ...     {((g.dagger(), 0, 0), (f.dagger(), 1, 0)): 2})
        """
        return Paths({
            tuple((box.dagger(), j, i) for box, i, j in path[::-1]): n
            for path, n in self.items()})


@category
class Diagram(copydiscard.Diagram, mergenoise.Diagram, BiproductCategory):
    """
    A biproduct diagram is a Markov and a comarkov diagram, whose plumbing is
    a :class:`Matrix` of natural numbers.

    Parameters:
        inside(Layer) : The layers inside the diagram.
        dom (monoidal.Ty) : The domain of the diagram, i.e. its input.
        cod (monoidal.Ty) : The codomain of the diagram, i.e. its output.

    Example
    -------
    The sum of two boxes is a copy, the two boxes side by side, then a merge:

    >>> X = Ty("X")
    >>> f, g = Box("f", X, X), Box("g", X, X)
    >>> assert Equation(f + g, Copy(X) >> f @ g >> Merge(X))

    Every box is natural for copy, discard, merge and noise, so that a box
    with no input is noise and one with no output a discard: the unit is a
    zero object.

    >>> assert Equation(Box("s", Ty(), X), Noise(X))
    >>> assert Equation(Box("e", X, Ty()), Discard(X))
    """
    Matrix: ClassVar[type["Matrix"]]
    Copy: ClassVar[type["Copy"]]
    Discard: ClassVar[type["Discard"]]
    Merge: ClassVar[type["Merge"]]
    Noise: ClassVar[type["Noise"]]
    Cofunction = Function = classproperty(lambda cls: cls.Matrix)
    Layer = Layer

    dagger_involution = Category.dagger_involution
    dagger_contravariance = Category.dagger_contravariance
    dagger_monoidality = MonoidalCategory.dagger_monoidality
    str_transparency = monoidal.Diagram.str_transparency
    hypergraph_section = monoidal.Diagram.hypergraph_section

    @classmethod
    def quotient_strategy(cls, *, dom=None, cod=None, fuel=FUEL):
        """
        Sample biproduct diagrams through their normal form: a matrix of
        paths into at most ``fuel + 1`` boxes side by side, then a matrix of
        paths out of them, with at most two paths between any two wires.
        """
        from hypothesis import strategies as st

        def paths(dom, cod):
            return st.tuples(*(st.tuples(*(
                st.integers(0, 2) if dom[i:i + 1] == cod[j:j + 1]
                else st.just(0) for j in range(len(cod))))
                for i in range(len(dom))))

        @st.composite
        def diagrams(draw):
            source = draw(cls.ob.strategy()) if dom is None else dom
            target = draw(cls.ob.strategy()) if cod is None else cod
            boxes = draw(st.lists(
                cls.generator_strategy(), max_size=fuel + 1))
            middle = cls.id().tensor(*boxes)
            return cls.from_matrix(
                draw(paths(source, middle.dom)), source, middle.dom)\
                >> middle >> cls.from_matrix(
                    draw(paths(middle.cod, target)), middle.cod, target)
        return diagrams()

    @classmethod
    def Spider(cls, n_legs_in, n_legs_out, typ, phase=None):
        """
        The merge of ``n_legs_in`` copies of an atomic type then its copy
        into ``n_legs_out``, i.e. the matrix of ones.

        >>> X = Ty("X")
        >>> assert Diagram.Spider(0, 1, X) == Noise(X)
        >>> assert Diagram.Spider(2, 2, X) == Matrix(
        ...     X @ X, X @ X, [[1, 1], [1, 1]])
        """
        if phase is not None:
            raise ValueError(messages.NO_SUCH_SPIDER.format(
                factory_name(cls), "copies and merges"))
        return cls.from_matrix(
            [[1] * n_legs_out] * n_legs_in, typ ** n_legs_in,
            typ ** n_legs_out)

    @classmethod
    def matrix(cls, array, doms, cods) -> Diagram:
        """
        The plumbing with ``array[i][j]`` paths from ``doms[i]`` to
        ``cods[j]``, one block each: the matrix on their wires by
        :meth:`from_matrix`, with ``array[i][j]`` times the identity as the
        block from ``doms[i]`` to ``cods[j]``, so a native :class:`Matrix`
        box when the category has one.

        Parameters:
            array : The number of paths from each input to each output.
            doms : The types of the inputs.
            cods : The types of the outputs.

        Example
        -------
        >>> X, Y = map(Ty, "XY")
        >>> assert Diagram.matrix([[1, 2]], [X @ Y], [X @ Y, X @ Y])\\
        ...     == Matrix(X @ Y, X @ Y @ X @ Y, [[1, 0, 2, 0], [0, 1, 0, 2]])

        The blocks are checked as :meth:`Matrix.check` checks wires, even
        those with no wire:

        >>> Diagram.matrix([[1, 1]], [X], [X])
        Traceback (most recent call last):
            ...
        ValueError: Expected 1 rows of 1 entries, got [[1, 1]] instead.
        >>> Diagram.matrix([[-1]], [Ty()], [Ty()])
        Traceback (most recent call last):
            ...
        ValueError: Expected a natural number of paths, got -1 instead.
        """
        doms, cods = list(doms), list(cods)
        rows = Matrix.check(doms, cods, array)
        ins = [(i, k) for i, x in enumerate(doms) for k in range(len(x))]
        outs = [(j, k) for j, x in enumerate(cods) for k in range(len(x))]
        return cls.from_matrix(
            [[rows[i][j] * (k == m) for j, m in outs] for i, k in ins],
            cls.ob().tensor(*doms), cls.ob().tensor(*cods))

    @classmethod
    def from_matrix(cls, array, dom: monoidal.Ty, cod: monoidal.Ty
                    ) -> Diagram:
        """
        A native :class:`Matrix` box when the category has a matching matrix
        factory, its factorisation by
        :meth:`~discopy.abc.BiproductCategory.matrix` otherwise.

        Parameters:
            array : The number of paths from each input to each output.
            dom : The domain, i.e. the wires to copy.
            cod : The codomain, i.e. the wires to merge into.

        Example
        -------
        >>> X = Ty("X")
        >>> assert Diagram.from_matrix([[1, 1]], X, X @ X) == Copy(X)

        A box class builds the matrix of its category:

        >>> f = Box("f", X @ X, X @ X)
        >>> assert Box.from_matrix([[1, 1]], X, X @ X) == Copy(X)
        >>> assert Equation(f.merge(X @ X), Diagram.merge(X @ X))
        """
        if cls.Matrix.ar is cls.ar:
            return cls.Matrix(dom, cod, array)
        return super().matrix(array, [dom[i:i + 1] for i in range(len(dom))],
                              [cod[j:j + 1] for j in range(len(cod))])

    @classmethod
    def from_cofunction(cls, cofunc, dom: monoidal.Ty) -> Diagram:
        """
        The matrix of a cofunction, with one path into each output.

        >>> X, Y = map(Ty, "XY")
        >>> f = Diagram.from_cofunction([1, 0, 0], X @ Y)
        >>> assert f == Matrix(X @ Y, Y @ X @ X, [[0, 1, 1], [1, 0, 0]])
        >>> Diagram.from_cofunction([-1], X @ Y)
        Traceback (most recent call last):
            ...
        ValueError: Expected indices below 2, got [-1] instead.
        """
        cofunc = [index(i) for i in cofunc]
        if any(not 0 <= i < len(dom) for i in cofunc):
            raise ValueError(messages.OUT_OF_RANGE.format(len(dom), cofunc))
        cod = dom[:0].tensor(*(dom[i] for i in cofunc))
        return cls.from_matrix([[int(i == k) for k in cofunc]
                                for i in range(len(dom))], dom, cod)

    @classmethod
    def from_function(cls, func, cod: monoidal.Ty) -> Diagram:
        """
        The matrix of a function, with one path out of each input.

        >>> X, Y = map(Ty, "XY")
        >>> f = Diagram.from_function([1, 0, 0], X @ Y)
        >>> assert f == Matrix(Y @ X @ X, X @ Y, [[0, 1], [1, 0], [1, 0]])
        """
        func = [index(j) for j in func]
        if any(not 0 <= j < len(cod) for j in func):
            raise ValueError(messages.OUT_OF_RANGE.format(len(cod), func))
        dom = cod[:0].tensor(*(cod[j] for j in func))
        return cls.from_matrix([[int(j == k) for j in range(len(cod))]
                                for k in func], dom, cod)

    def to_paths(self) -> tuple:
        """
        The normal form of a biproduct diagram: its domain, its codomain and
        its image under the :class:`Functor` into the
        :class:`~discopy.matrix.Matrix` of :class:`Paths` sending each box to
        the paths of length one from each of its inputs to each of its
        outputs, which two diagrams share if and only if they are equal in
        every biproduct category, see :cite:t:`Selinger10` Theorem 6.3.

        >>> X = Ty("X")
        >>> f = Box("f", X, X)
        >>> _, _, paths = (Copy(X) >> f @ f >> Merge(X)).to_paths()
        >>> assert paths == matrix.Matrix[Paths](
        ...     [Paths({((f, 0, 0), ): 2})], 1, 1)
        """
        cod = matrix.Matrix[Paths]
        with matrix.backend("numpy"):
            result = Functor(len, lambda box: cod(
                [Paths({((_box_key(box), i, j), ): 1})
                 for i in range(len(box.dom)) for j in range(len(box.cod))],
                len(box.dom), len(box.cod)), cod=cod)(self)
            return self.dom, self.cod, result.map(Paths.cast, dtype=Paths)


@Diagram.factory
class Matrix(Diagram.Box):
    """
    A matrix of natural numbers as plumbing: ``array[i][j]`` is the number of
    paths from input ``i`` to output ``j``, which needs ``dom[i] == cod[j]``
    when it is not zero. It holds a :class:`~discopy.matrix.Matrix` of
    integers, an arrow of the free biproduct category on one object.
    Composing and tensoring plumbing is composing and tensoring its matrices,
    and its dagger is the transpose.

    A :class:`Layer` stores it as plumbing rather than as a generator. A
    permutation matrix constructs a :class:`Permutation`, a row of ones on
    one wire a :class:`Copy` and a column of ones a :class:`Merge`.

    Parameters:
        dom : The domain, i.e. the wires to copy.
        cod : The codomain, i.e. the wires to merge into.
        array : The number of paths from each input to each output.

    Examples
    --------
    >>> X, Y = map(Ty, "XY")
    >>> f = Matrix(X @ Y, X @ Y @ X, [[2, 0, 1], [0, 1, 0]])
    >>> assert f.array == matrix.Matrix[int]([[2, 0, 1], [0, 1, 0]], 2, 3)
    >>> assert Matrix(X, X @ X, [[1, 1]]) == Copy(X)
    >>> assert Matrix(X @ Y, Y @ X, [[0, 1], [1, 0]]) == Swap(X, Y)
    >>> assert f.dagger() == Matrix(X @ Y @ X, X @ Y, [[2, 0], [0, 1], [1, 0]])
    >>> assert Copy(X) @ Merge(Y) == Matrix(
    ...     X @ Y @ Y, X @ X @ Y, [[1, 1, 0], [0, 0, 1], [0, 0, 1]])
    >>> f.draw(doctest="docs/_static/biproduct/matrix.svg")

    .. image:: /_static/biproduct/matrix.svg
        :align: center
    """
    serialised_attrs = ("dom", "cod", "array")

    def __new__(cls, dom: monoidal.Ty | None = None,
                cod: monoidal.Ty | None = None, array=None):
        if dom is None or cod is None or cls is not cls.ar.Matrix:
            return super().__new__(cls)
        rows = cls.check(dom, cod, array)
        columns = [[row[j] for row in rows] for j in range(len(cod))]
        if all(sorted(line) == [0] * (len(line) - 1) + [1]
               for line in rows + columns):
            return cls.ar.from_permutation(
                [column.index(1) for column in columns], dom)
        if len(dom) == 1 and rows == [[1] * len(cod)]:
            return cls.ar.Copy(dom, len(cod))
        if len(cod) == 1 and rows == [[1]] * len(dom):
            return cls.ar.Merge(cod, len(dom))
        return super().__new__(cls)

    def __init__(self, dom: monoidal.Ty, cod: monoidal.Ty, array):
        rows = self.check(dom, cod, array)
        self.array = matrix.Matrix[int](rows, len(dom), len(cod))
        Diagram.Box.__init__(self, f"Matrix({rows})", dom, cod)

    @staticmethod
    def check(dom: monoidal.Ty | Sequence[monoidal.Ty],
              cod: monoidal.Ty | Sequence[monoidal.Ty],
              array) -> list[list[int]]:
        """
        The rows of a matrix of paths from ``dom`` to ``cod``, checked: from
        each wire to each wire, or from each block to each block, see
        :meth:`Diagram.matrix`.

        >>> X, Y = map(Ty, "XY")
        >>> Matrix(X, Y, [[1]])
        Traceback (most recent call last):
            ...
        discopy.utils.AxiomError: There is no path from X to Y.
        """
        array = getattr(array, "array", array)
        rows = [[index(n) for n in row] for row in getattr(
            array, "tolist", lambda: array)()]
        if len(rows) != len(dom) or any(len(row) != len(cod) for row in rows):
            raise ValueError(messages.MATRIX_SHAPE.format(
                len(dom), len(cod), rows))
        for i, row in enumerate(rows):
            for j, n in enumerate(row):
                if n < 0:
                    raise ValueError(messages.NEGATIVE_PATHS.format(n))
                if n and dom[i:i + 1] != cod[j:j + 1]:
                    raise AxiomError(messages.ILL_TYPED_PATH.format(
                        dom[i:i + 1], cod[j:j + 1]))
        return rows

    def __getnewargs__(self):
        """
        The arguments of :meth:`__new__`, which a pickle reads.

        >>> from pickle import dumps, loads
        >>> X = Ty("X")
        >>> assert loads(dumps(Matrix(X, X, [[2]]))) == Matrix(X, X, [[2]])
        """
        return self.dom, self.cod, self.rows

    @classmethod
    # pylint: disable-next=arguments-differ  # drawn with no boundary
    def strategy(cls, *, types=None):
        """
        Generate a matrix of paths between types of at most three wires,
        other than a permutation, copy or merge, which construct their own
        box.

        Parameters:
            types : The strategy to draw the types from, see
                :meth:`atomic_strategy`.

        >>> from hypothesis import strategies as st
        >>> assert isinstance(Matrix.strategy(), st.SearchStrategy)
        """
        from hypothesis import strategies as st

        atoms = st.lists(cls.atomic_strategy(types), max_size=3).map(
            lambda xs: cls.ob().tensor(*xs))

        @st.composite
        def matrices(draw):
            dom, cod = draw(atoms), draw(atoms)
            rows = [
                [draw(st.integers(0, 2)) if dom[i:i + 1] == cod[j:j + 1]
                 else 0 for j in range(len(cod))]
                for i in range(len(dom))]
            return cls(dom, cod, rows)

        return matrices().filter(lambda m: type(m) is cls)

    @property
    def rows(self) -> list[list[int]]:
        """ The number of paths from each input to each output, as lists. """
        return self.array.array.reshape(
            len(self.dom), len(self.cod)).tolist()

    @property
    def is_identity(self) -> bool:
        """ Whether the matrix is the identity. """
        return self.dom == self.cod and self.rows == [
            [int(i == j) for j in range(len(self.cod))]
            for i in range(len(self.dom))]

    @property
    def size(self) -> int:
        """
        The number of copies and merges the matrix fuses, i.e. of its inputs
        and outputs with other than one path, so that a permutation counts
        zero.

        >>> X = Ty("X")
        >>> assert Copy(X).size == Merge(X).size == 1
        >>> assert Matrix(X, X, [[2]]).size == 2
        """
        rows = self.rows
        columns = [[row[j] for row in rows] for j in range(len(self.cod))]
        return sum(sum(line) != 1 for line in rows + columns)

    def setoid(self):
        if self.is_identity:
            return (), self.dom, self.cod
        return factory_key(type(self)), self.dom, self.cod, tuple(
            map(tuple, self.rows))

    def to_drawing(self):
        """ Draw the copies of each input, a permutation, then the merges. """
        from discopy.drawing import string
        rows = self.rows
        paths = [(i, j) for i, row in enumerate(rows)
                 for j, n in enumerate(row) for _ in range(n)]
        _, perm = finset.Function(
            [j for _, j in paths], finset.Nat(len(paths)),
            finset.Nat(len(self.cod))).factorise()
        copies = string.Diagram.id().tensor(*(
            self.Copy(self.dom[i:i + 1], sum(row)).to_drawing()
            if sum(row) != 1
            else string.Diagram.id(self.dom[i:i + 1].to_drawing())
            for i, row in enumerate(rows)))
        merges = string.Diagram.id().tensor(*(
            self.Merge(self.cod[j:j + 1], n).to_drawing() if n != 1
            else string.Diagram.id(self.cod[j:j + 1].to_drawing())
            for j, n in enumerate(map(sum, zip(*rows)) if rows
                                  else [0] * len(self.cod))))
        return copies >> string.Diagram.permutation(perm.dagger(), [
            self.dom[i:i + 1].to_drawing() for i, _ in paths]) >> merges

    def to_tree(self) -> dict:
        """
        Serialise a matrix, see :func:`~discopy.utils.dumps`.

        >>> from discopy.utils import dumps, loads
        >>> X = Ty("X")
        >>> for f in (Matrix(X, X, [[2]]), Copy(X), Noise(X)):
        ...     assert loads(dumps(f)) == f
        """
        return dict(factory=factory_name(type(self)), dom=self.dom.to_tree(),
                    cod=self.cod.to_tree(), array=self.rows)

    @classmethod
    def from_tree(cls, tree: dict) -> Diagram:
        return cls.ar.Matrix(
            from_tree(tree["dom"]), from_tree(tree["cod"]), tree["array"])

    def dagger(self) -> Diagram:
        """ The transpose, i.e. the paths the other way round. """
        return self.ar.from_matrix(
            [list(column) for column in zip(*self.rows)]
            if self.dom else [[]] * len(self.cod), self.cod, self.dom)

    def fuse(self, other: Matrix) -> Diagram:
        """
        The composite with another matrix as one matrix, i.e. the product of
        their arrays.

        Parameters:
            other : The matrix to compose with.

        >>> X = Ty("X")
        >>> assert Merge(X).fuse(Copy(X)) == Matrix(
        ...     X @ X, X @ X, [[1, 1], [1, 1]])
        """
        assert_iscomposable(self, other)
        return self.ar.from_matrix(
            (self.array >> other.array).array.tolist(), self.dom, other.cod)

    def tensor(self, *others):
        """
        Tensoring plumbing with plumbing gives one wider matrix, the direct
        sum of their arrays, from which point the layers are those of an
        ordinary :meth:`~discopy.monoidal.Diagram.tensor`.

        >>> X, Y = map(Ty, "XY")
        >>> assert Copy(X).tensor(Y, Noise(X)) == Matrix(
        ...     X @ Y, X @ X @ Y @ X, [[1, 1, 0, 0], [0, 0, 1, 0]])
        """
        arrays, dom, cod, plumbing = [self.array], self.dom, self.cod, 0
        while plumbing < len(others) and (
                isinstance(others[plumbing], monoidal.Ty)
                or self.ar.Layer.is_plumbing_box(others[plumbing])
                or isinstance(others[plumbing], Diagram)
                and not others[plumbing].inside):
            other, plumbing = others[plumbing], plumbing + 1
            if isinstance(other, monoidal.Ty) or not other.inside:
                other = other if isinstance(other, monoidal.Ty) else other.dom
                arrays.append(matrix.Matrix[int].id(len(other)))
                dom, cod = dom @ other, cod @ other
                continue
            arrays.append(other.array)
            dom, cod = dom @ other.dom, cod @ other.cod
        result = self if len(arrays) == 1 else self.ar.from_matrix(
            arrays[0].tensor(*arrays[1:]).array.reshape(
                len(dom), len(cod)).tolist(), dom, cod)
        rest = others[plumbing:]
        return result if not rest else result.ar.tensor(result, *rest)

    def __rmatmul__(self, other):
        if not isinstance(other, monoidal.Ty):
            return super().__rmatmul__(other)
        array = matrix.Matrix[int].id(len(other)) @ self.array
        return self.ar.from_matrix(array.array.reshape(
            len(other @ self.dom), len(other @ self.cod)).tolist(),
            other @ self.dom, other @ self.cod)

    def __repr__(self):
        return f"{factory_name(type(self))}"\
            f"({self.dom!r}, {self.cod!r}, {self.rows})"

    def __str__(self):
        return f"Matrix({self.dom}, {self.cod}, {self.rows})"


Layer.plumbing = (monoidal.Ty, Matrix)


@Diagram.extend
class Permutation:
    """
    A permutation in a biproduct category, i.e. a permutation
    :class:`Matrix`, registered as a virtual subclass so that it keeps the
    constructor of :class:`~discopy.symmetric.Permutation`.

    Parameters:
        dom (monoidal.Ty) : The domain, i.e. the wires to permute.
        perm : The permutation as a :class:`finset.Permutation` or a list.

    Example
    -------
    >>> X, Y = map(Ty, "XY")
    >>> assert isinstance(Swap(X, Y), Matrix)
    >>> assert Swap(X, Y).rows == [[0, 1], [1, 0]]
    >>> assert Swap(X, Y) @ Copy(X) == Matrix(
    ...     X @ Y @ X, Y @ X @ X @ X,
    ...     [[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 1, 1]])
    """
    array = property(lambda self: matrix.Matrix[int](
        [[int(k == i) for k in self.perm] for i in range(len(self.dom))],
        len(self.dom), len(self.cod)))
    rows, fuse, tensor = Matrix.rows, Matrix.fuse, Matrix.tensor


Matrix.register(Diagram.Permutation)


@Diagram.extend
class Copy(Matrix):
    """
    The copy of an atomic type :code:`x` some :code:`n` number of times,
    i.e. the :class:`Matrix` of one row of ``n`` ones.

    Parameters:
        x : The type to copy.
        n : The number of copies.

    Example
    -------
    >>> X = Ty("X")
    >>> assert Copy(X, 3).rows == [[1, 1, 1]] and Copy(X, 0) == Discard(X)
    """
    serialised_attrs = ()

    def __new__(cls, x: monoidal.Ty, n=2, array=None):
        if array is not None:  # rebuilt from the fields of a matrix
            return cls.ar.Matrix(x, n, array)
        return super().__new__(cls) if index(n) else\
            cls.Discard.__new__(cls.Discard, x)

    def __init__(self, x: monoidal.Ty, n=2, array=None):
        if array is not None:  # constructed by Matrix.__new__
            return
        assert_isatomic(x, monoidal.Ty)
        if index(n) < 0:
            raise ValueError(messages.NEGATIVE_PATHS.format(n))
        name = f"Copy({x}" + ("" if n == 2 else f", {n}") + ")" if n\
            else f"Discard({x})"
        Diagram.Box.__init__(self, name, dom=x, cod=x ** n,
                             draw_as_spider=True, color="black",
                             drawing_name="")

    def __getnewargs__(self):
        """
        The arguments of :meth:`__new__`, which a pickle needs.

        >>> from pickle import dumps, loads
        >>> X = Ty("X")
        >>> assert loads(dumps(Copy(X))) == Copy(X)
        >>> assert loads(dumps(Discard(X))) == Discard(X)
        """
        return self.dom, len(self.cod)

    @classmethod
    # pylint: disable-next=arguments-differ  # drawn with no boundary
    def strategy(cls, *, types=None):
        """
        Generate two or three copies of an atomic type.

        Parameters:
            types : The strategy to draw the types from, see
                :meth:`atomic_strategy`.

        >>> from hypothesis import strategies as st
        >>> assert isinstance(Copy.strategy(), st.SearchStrategy)
        """
        from hypothesis import strategies as st

        return st.builds(
            cls, cls.atomic_strategy(types), st.sampled_from((2, 3)))

    array = property(lambda self: matrix.Matrix[int](
        [[1] * len(self.cod)], 1, len(self.cod)))

    def to_drawing(self):
        return super(Matrix, self).to_drawing()

    def __repr__(self):
        return f"{factory_name(type(self))}({self.dom!r}, {len(self.cod)})"

    def __str__(self):
        return self.name


@Diagram.extend
class Discard(Copy):
    """
    The discard of an atomic type :code:`x`, i.e. the matrix with one row
    and no column.

    Parameters:
        x : The type to discard.

    Example
    -------
    >>> X = Ty("X")
    >>> assert Discard(X).dagger() == Noise(X)
    """
    def __init__(self, x: monoidal.Ty, n=0, array=None):
        super().__init__(x, n, array)
        if self.cod:
            raise ValueError(messages.NEGATIVE_PATHS.format(len(self.cod)))

    @classmethod
    # pylint: disable-next=arguments-differ  # drawn with no boundary
    def strategy(cls, *, types=None):
        """
        Generate the discard of an atomic type.

        Parameters:
            types : The strategy to draw the types from, see
                :meth:`atomic_strategy`.

        >>> from hypothesis import strategies as st
        >>> assert isinstance(Discard.strategy(), st.SearchStrategy)
        """
        return cls.atomic_strategy(types).map(cls)


@Diagram.extend
class Merge(Matrix):
    """
    The merge of :code:`n` copies of an atomic type :code:`x`, i.e. the
    :class:`Matrix` of one column of ``n`` ones.

    Parameters:
        x : The type to merge.
        n : The number of copies.

    Example
    -------
    >>> X = Ty("X")
    >>> assert Merge(X, 3).rows == [[1], [1], [1]] and Merge(X, 0) == Noise(X)
    """
    serialised_attrs = ()

    def __new__(cls, x: monoidal.Ty, n=2, array=None):
        if array is not None:  # rebuilt from the fields of a matrix
            return cls.ar.Matrix(x, n, array)
        return super().__new__(cls) if index(n) else\
            cls.Noise.__new__(cls.Noise, x)

    def __init__(self, x: monoidal.Ty, n=2, array=None):
        if array is not None:  # constructed by Matrix.__new__
            return
        assert_isatomic(x, monoidal.Ty)
        if index(n) < 0:
            raise ValueError(messages.NEGATIVE_PATHS.format(n))
        name = f"Merge({x}" + ("" if n == 2 else f", {n}") + ")" if n\
            else f"Noise({x})"
        Diagram.Box.__init__(self, name, dom=x ** n, cod=x,
                             draw_as_spider=True, color="black",
                             drawing_name="")

    def __getnewargs__(self):
        """
        The arguments of :meth:`__new__`, which a pickle needs.

        >>> from pickle import dumps, loads
        >>> X = Ty("X")
        >>> assert loads(dumps(Merge(X))) == Merge(X)
        >>> assert loads(dumps(Noise(X))) == Noise(X)
        """
        return self.cod, len(self.dom)

    @classmethod
    # pylint: disable-next=arguments-differ  # drawn with no boundary
    def strategy(cls, *, types=None):
        """
        Generate the merge of two or three copies of an atomic type.

        Parameters:
            types : The strategy to draw the types from, see
                :meth:`atomic_strategy`.

        >>> from hypothesis import strategies as st
        >>> assert isinstance(Merge.strategy(), st.SearchStrategy)
        """
        from hypothesis import strategies as st

        return st.builds(
            cls, cls.atomic_strategy(types), st.sampled_from((2, 3)))

    array = property(lambda self: matrix.Matrix[int](
        [[1]] * len(self.dom), len(self.dom), 1))
    to_drawing, __str__ = Copy.to_drawing, Copy.__str__

    def __repr__(self):
        return f"{factory_name(type(self))}({self.cod!r}, {len(self.dom)})"


@Diagram.extend
class Noise(Merge):
    """
    The noise on an atomic type :code:`x`, i.e. the matrix with no row and
    one column: the zero of a biproduct category.

    Parameters:
        x : The type of the noise.

    Example
    -------
    >>> X = Ty("X")
    >>> assert Equation(Noise(X) >> Box("f", X, X), Noise(X))
    """
    def __init__(self, x: monoidal.Ty, n=0, array=None):
        super().__init__(x, n, array)
        if self.dom:
            raise ValueError(messages.NEGATIVE_PATHS.format(len(self.dom)))

    @classmethod
    # pylint: disable-next=arguments-differ  # drawn with no boundary
    def strategy(cls, *, types=None):
        """
        Generate the noise on an atomic type.

        Parameters:
            types : The strategy to draw the types from, see
                :meth:`atomic_strategy`.

        >>> from hypothesis import strategies as st
        >>> assert isinstance(Noise.strategy(), st.SearchStrategy)
        """
        return cls.atomic_strategy(types).map(cls)


@Diagram.extend
class Functor(copydiscard.Functor, mergenoise.Functor):
    """
    A biproduct functor is a Markov and a comarkov functor, which sends a
    :class:`Matrix` to the matrix of the images of its wires.

    Parameters:
        ob_map (Mapping[monoidal.Ty, monoidal.Ty]) :
            Map from :class:`monoidal.Ty` to :code:`cod.ob`.
        ar_map (Mapping[Box, Diagram]) : Map from :class:`Box` to :code:`cod`.
        cod (~discopy.abc.Category) : The codomain, :code:`Diagram` by default.

    Example
    -------
    Into integer matrices, a box ``f`` goes to the matrix of its components
    and plumbing to its matrix of paths:

    >>> X = Ty("X")
    >>> f = Box("f", X, X)
    >>> F = Functor({X: 1}, {f: [[3]]}, cod=matrix.Matrix[int])
    >>> assert F(Copy(X) >> f @ X >> Merge(X)) == matrix.Matrix[int](
    ...     [[4]], 1, 1)
    >>> G = Functor({X: X @ X}, {f: Matrix(X @ X, X @ X, [[1, 1], [0, 1]])})
    >>> assert G(Matrix(X, X, [[2]])) == Matrix(
    ...     X @ X, X @ X, [[2, 0], [0, 2]])
    """
    dom = cod = Diagram
    requires = BiproductCategory

    def __call__(self, other):
        if not isinstance(other, Matrix)\
                or isinstance(other, symmetric.Permutation):
            return super().__call__(other)
        return self.cod.matrix(
            other.rows, list(map(self, other.dom)), list(map(self, other.cod)))


Id = Diagram.id


@Diagram.extend
class Equation(symmetric.Equation):
    """
    The :class:`symmetric.Equation` of biproduct diagrams, compared by their
    :meth:`Diagram.to_paths`.

    >>> X = Ty("X")
    >>> f = Box("f", X, X)
    >>> assert Equation(Noise(X) >> f, Noise(X))
    >>> assert not Equation(Copy(X) >> Merge(X), Id(X))
    """
    up_to = staticmethod(Diagram.to_paths)


TermBase = kappa_calculus(Diagram)


def rewire(cls, box: Diagram.Box, arguments: list) -> list:
    """
    A matrix with one path into each output, i.e. the matrix of a
    cofunction, see :meth:`Diagram.from_cofunction`, is read as its inputs,
    copied and discarded, as a cofunction is in :mod:`~discopy.copydiscard`.

    >>> X = Ty("X")
    >>> term = (Copy(X) >> Box("f", X @ X, X)).to_term()
    >>> print(term)
    X(lambda x0: f(x0, x0))
    """
    if isinstance(box, Matrix):
        columns = [[row[j] for row in box.rows] for j in range(len(box.cod))]
        if all(sum(column) == 1 for column in columns):  # natural numbers
            return [arguments[column.index(1)] for column in columns]
    return copydiscard.TermBase.rewire.__func__(cls, box, arguments)


TermBase.rewire = classmethod(rewire)
Term = TermBase.Variable | TermBase.Constant | TermBase.Application\
    | TermBase.Kappa | TermBase.Let


Bubble = Diagram.Box.from_args

export(__name__)
